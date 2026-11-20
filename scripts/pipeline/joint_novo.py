import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    MAX_SPECTRA,
    batch_to,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_arrays, spectrum_features
from enveda_casmi.inference.generation import rank_by_count
from enveda_casmi.kaggle import discover_data_root
from enveda_casmi.modular.fingerprints import MoleculeSpectra, mist_fingerprints
from enveda_casmi.modular.formulas import FORMULA_TOP, encoder_formulas
from enveda_casmi.modular.joint import JointModel, blend, load_memory
from enveda_casmi.modular.structures import sample_structures
from enveda_casmi.training.runs import compile_denoiser

MOLECULE_BATCH = 16
MIST_BATCH = 512
UNKNOWN_STRUCTURE = -2
CHECKPOINT = "joint.pt"
CONFIG = "config.yaml"


class JointNovoCLI(CLISettings):
    model_config = describe(
        "De novo lists of the joint model (encoder, fine-tuned MIST and decoder) for "
        "the test molecules: kNN memory from the export's bank embeddings, formula "
        "list from the encoder's count head and kNN votes, fingerprint = mean of the "
        "encoder's bits and MIST's formula-mixed probabilities, the given number of "
        "decoder samples, every unique candidate in count order; one share of the "
        "molecules per process, to split over GPUs; writes group (index in the test "
        "order), molecule_id, novo_smiles, novo_counts and samples"
    )

    joint: Path = Field(
        description="Folder of scripts.pipeline.export_joint (joint.pt, config.yaml, "
        "bank embeddings and owners, prepared/ structures)"
    )
    output: Path = Field(description="Parquet to write")
    data_root: Path | None = Field(
        default=None,
        description="Directory of test.parquet; defaults to the Kaggle input mount",
    )
    samples: int = Field(default=256, description="Decoder samples per molecule")
    mist_weight: float = Field(
        default=0.5, description="Weight of MIST in the fingerprint blend"
    )
    device: str = Field(default="cuda", description="Torch device")
    part: int = Field(default=0, description="Share of the molecules to run (index)")
    parts: int = Field(default=1, description="Number of shares (one per GPU)")

    def cli_cmd(self) -> None:
        run(self)


def joint_config(folder: Path) -> ExperimentConfig:
    resolved = yaml.safe_load((folder / CONFIG).read_text())
    resolved["paths"]["data_root"] = str(folder)
    resolved["trainer"]["num_workers"] = 0
    return ExperimentConfig.model_validate(resolved)


def run(cli: JointNovoCLI) -> None:
    device = torch.device(cli.device)
    timings, started = {}, time.perf_counter()
    config = joint_config(cli.joint)
    joint = JointModel.load(cli.joint / CHECKPOINT, config, False)
    joint.to(device).eval()
    load_memory(joint, cli.joint, cli.joint / CHECKPOINT, device)
    timings["memory"] = time.perf_counter() - started
    data_root = cli.data_root or discover_data_root()
    spectra = spectrum_features(
        pl.read_parquet(
            data_root / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
        )
    )
    arrays = spectrum_arrays(spectra, config.spectra)
    groups = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position").head(MAX_SPECTRA), pl.col("neutral_mass").median())
        .with_row_index("group")
        .filter(pl.col("group") % cli.parts == cli.part)
    )
    started = time.perf_counter()
    means, log_variances, votes, bits = [], [], [], []
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
        for part in groups.iter_slices(MOLECULE_BATCH):
            positions = part["position"].to_list()
            indices = np.concatenate(positions)
            batch = batch_to(spectrum_tensors(arrays, indices, indices), device)
            owners = np.repeat(
                np.arange(len(positions)), [len(item) for item in positions]
            )
            batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
            batch |= token_layout(arrays.counts[indices], owners, len(positions))
            batch["spectrum_structures"] = torch.full(
                (len(indices),), UNKNOWN_STRUCTURE, device=device
            )
            outputs = joint.formula(batch)
            means.append(outputs.mean.float().cpu().numpy())
            log_variances.append(outputs.log_variance.float().cpu().numpy())
            votes.extend(outputs.votes)
            bits.append(outputs.bits.float())
    masses = groups["neutral_mass"].to_numpy().astype(np.float64)
    lists = encoder_formulas(
        np.concatenate(means),
        np.concatenate(log_variances),
        masses,
        votes,
        config.generation.mass_tolerance_ppm,
        FORMULA_TOP,
    )
    positions = np.concatenate([np.array(item) for item in groups["position"]])
    owners = np.repeat(
        np.arange(groups.height), [len(item) for item in groups["position"]]
    )
    mzs = arrays.mzs[positions]
    molecule_spectra = MoleculeSpectra(
        owners=owners,
        mzs=mzs + arrays.peak_shifts[positions][:, None] * (mzs > 0),
        heights=arrays.intensities[positions],
        counts=arrays.counts[positions].astype(np.int64),
        precursors=arrays.precursors[positions].astype(np.float64),
        adducts=arrays.adducts[positions].astype(np.int64),
    )
    fingerprints = mist_fingerprints(
        joint.fingerprint, molecule_spectra, lists, MIST_BATCH, device
    )
    probabilities = blend(
        torch.cat(bits), torch.from_numpy(fingerprints).to(device), cli.mist_weight
    )
    timings["encode"] = time.perf_counter() - started
    started = time.perf_counter()
    compile_denoiser(joint.model)
    torch.manual_seed(config.seed)
    random = np.random.default_rng(config.seed)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
        results = sample_structures(
            joint.model, joint.tokens(probabilities), lists, cli.samples, config, random
        )
    timings["samples"] = time.perf_counter() - started
    ranked = [rank_by_count(item.candidates, len(item.candidates)) for item in results]
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "group": groups["group"],
            "molecule_id": groups["molecule_id"],
            "novo_smiles": [[item.smiles for item in part] for part in ranked],
            "novo_counts": [[item.count for item in part] for part in ranked],
            "samples": [item.samples for item in results],
        },
        schema_overrides={
            "novo_smiles": pl.List(pl.String),
            "novo_counts": pl.List(pl.Int64),
        },
    ).write_parquet(cli.output)
    print(json.dumps({name: round(value, 1) for name, value in timings.items()}))


if __name__ == "__main__":
    CliApp.run(JointNovoCLI)
