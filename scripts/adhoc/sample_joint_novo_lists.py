import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import STRUCTURES, MoleculeDataset
from enveda_casmi.evaluation.metrics import reciprocal_rank
from enveda_casmi.inference.generation import rank_by_count
from enveda_casmi.mist.annotation import annotate
from enveda_casmi.mist.model import Mist
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modular.fingerprints import mist_fingerprints, mist_fragments
from enveda_casmi.modular.formulas import FORMULA_TOP, FormulaList, encoder_formulas
from enveda_casmi.modular.joint import FragmentStates, JointModel, blend
from enveda_casmi.modular.refiner import BitRefiner, refined_fingerprints
from enveda_casmi.modular.structures import sample_structures
from enveda_casmi.training.lightning import bank_rows, role_rows
from enveda_casmi.training.runs import compile_denoiser, configure_process
from scripts.adhoc.evaluate_joint_pipeline import (
    GUESSES,
    MIST_BATCH,
    chosen_groups,
    encoded,
    molecule_spectra,
    molecule_table,
)

MOLECULES = 2048


class SampleCLI(CLISettings):
    model_config = describe(
        "De novo lists of a joint model (train_joint_pipeline.py checkpoint) for the "
        "candidate-table chain: the fold-0 validation molecules of the tables "
        "(validation.molecules 2048, every structure and library), formula list, "
        "MIST mixture and decoder as evaluate_joint_pipeline.py, the given sample "
        "counts drawn independently, candidates ranked by count; writes "
        "novo-<samples>.parquet (structure, library, novo_keys, novo_counts, "
        "novo_smiles, samples), scored-<samples>.parquet (per row: found, "
        "truth_rate, reciprocal_rank of the top 25, novel, msg_train), "
        "summary-<samples>.json (means over all, novel, relative, outside "
        "MassSpecGym train), fingerprints.npz (molecules: row index, structures, "
        "fingerprints: the probabilities the decoder read, rows x bits) and "
        "timings.json"
    )

    checkpoint: Path = Field(description="Joint checkpoint")
    output: Path = Field(description="Directory to write")
    encoder: Path = Field(
        default=Path(
            "outputs/training/encoder-screen-512-gems-3p/fold-0/checkpoints/last.ckpt"
        ),
        description="Encoder screen checkpoint (config)",
    )
    samples: tuple[int, ...] = Field(default=(16, 64), description="Sample counts")
    molecules: int | None = Field(
        default=None,
        description="Evenly spaced subset of distinct structures instead of every row",
    )
    mist_weight: float = Field(
        default=0.5,
        description="Weight of MIST in the fingerprint blend with the encoder (0: encoder only)",
    )
    prior_only: bool = Field(
        default=False,
        description="Encoder fingerprint = its kNN prior alone (a --prior-only run)",
    )
    refiner: Path | None = Field(
        default=None,
        description="refiner.pt of train_bit_refiner.py: the decoder reads the refined "
        "fingerprint (top-1 formula of each list) in place of the blend",
    )
    fingerprints: Path | None = Field(
        default=None,
        description="npz as the fingerprints.npz this script writes, same rows: the "
        "decoder reads these probabilities in place of the blend",
    )
    seed: int | None = Field(
        default=None, description="Sampling seed (default: the config's)"
    )
    formula_judge: Path | None = Field(
        default=None,
        description="finetune_mist_judge.py checkpoint: each top-4 formula list is "
        "re-weighted by the mean judge logit over the molecule's spectra",
    )

    def cli_cmd(self) -> None:
        run(self)


def encoder_config(path: Path) -> ExperimentConfig:
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    resolved = saved["hyper_parameters"]["config"]
    resolved["validation"]["molecules"] = MOLECULES
    resolved["trainer"]["num_workers"] = 0
    return ExperimentConfig.model_validate(resolved)


def synced() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def scored(ranked, results, answers, molecules, output: Path, count: int) -> None:
    rows = molecules.select("molecule", "structure", "novel", "msg_train").with_columns(
        found=pl.Series(
            [
                float(any(item.key == key for item in part))
                for part, key in zip(ranked, answers, strict=True)
            ]
        ),
        truth_rate=pl.Series(
            [
                sum(item.count for item in part if item.key == key)
                / max(result.samples, 1)
                for part, result, key in zip(ranked, results, answers, strict=True)
            ]
        ),
        reciprocal_rank=pl.Series(
            [
                reciprocal_rank([item.key for item in part[:GUESSES]], key)
                for part, key in zip(ranked, answers, strict=True)
            ]
        ),
    )
    rows.write_parquet(output / f"scored-{count}.parquet")
    slices = {
        "all": pl.lit(True),
        "novel": pl.col("novel"),
        "relative": ~pl.col("novel"),
        "outside MassSpecGym train": ~pl.col("msg_train"),
    }
    summary = {
        name: {
            "molecules": part.height,
            **{
                column: round(part[column].mean(), 4)
                for column in ("found", "truth_rate", "reciprocal_rank")
            },
        }
        for name, mask in slices.items()
        for part in [rows.filter(mask)]
    }
    (output / f"summary-{count}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def given_fingerprints(path: Path, structures: np.ndarray) -> torch.Tensor:
    saved = np.load(path)
    if not np.array_equal(saved["molecules"], np.arange(len(structures))):
        raise ValueError(f"{path}: molecules are not the rows 0..{len(structures) - 1}")
    if not np.array_equal(saved["structures"], structures):
        raise ValueError(f"{path}: structures differ from the rows")
    return torch.from_numpy(saved["fingerprints"]).float()


@torch.inference_mode()
def judged_lists(path: Path, lists: list, spectra, device) -> list[FormulaList]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = Mist.load(path, device).eval()
    judge = torch.nn.Linear(model.settings["hidden"], 1)
    judge.load_state_dict(saved["judge"])
    judge = judge.to(device).eval()
    rows, formulas, owners = [], [], []
    for molecule, formula_list in enumerate(lists):
        mine = np.flatnonzero(spectra.owners == molecule)
        for slot, formula in enumerate(formula_list.formulas):
            rows.append(mine)
            formulas.append(np.repeat(formula[None], len(mine), axis=0))
            owners.append(np.full(len(mine), molecule * FORMULA_TOP + slot))
    rows, owners = np.concatenate(rows), np.concatenate(owners)
    tokens, intensities = annotate(
        np.concatenate(formulas),
        spectra.adducts[rows],
        spectra.mzs[rows],
        spectra.heights[rows],
        spectra.counts[rows],
        spectra.precursors[rows],
    )
    logits = np.zeros(len(tokens), np.float32)
    with torch.autocast(device.type, torch.bfloat16):
        for start in range(0, len(tokens), MIST_BATCH):
            part = slice(start, start + MIST_BATCH)
            hidden = model.encode(
                torch.from_numpy(tokens[part]).to(device),
                torch.from_numpy(intensities[part].astype(np.float32)).to(device),
                torch.from_numpy(spectra.adducts[rows][part]).to(device),
            )[0]
            logits[part] = judge(hidden).squeeze(-1).float().cpu().numpy()
    sums = np.bincount(owners, logits, minlength=len(lists) * FORMULA_TOP)
    counts = np.bincount(owners, minlength=len(lists) * FORMULA_TOP)
    means = (sums / np.maximum(counts, 1)).reshape(len(lists), FORMULA_TOP)
    found = []
    for index, item in enumerate(lists):
        scores = (
            np.log(item.probabilities + 1e-300) + means[index, : len(item.formulas)]
        )
        order = np.argsort(-scores, kind="stable")
        weights = np.exp(scores[order] - scores.max()) if len(scores) else scores
        found.append(
            FormulaList(item.formulas[order], weights / max(weights.sum(), 1e-300))
        )
    del model, judge
    torch.cuda.empty_cache()
    return found


def run(cli: SampleCLI) -> None:
    configure_process(4)
    device = torch.device("cuda")
    cli.output.mkdir(parents=True, exist_ok=True)
    timings = {}
    started = synced()
    config = encoder_config(cli.encoder)
    joint = JointModel.load(cli.checkpoint, config, cli.prior_only)
    joint.to(device).eval()
    _, validation, held = role_rows(config)
    bank = MoleculeDataset(bank_rows(config, held), config, training=False)
    with torch.inference_mode():
        refresh_memory(joint.model.encoder, bank)
    del bank
    torch.cuda.empty_cache()
    dataset = MoleculeDataset(validation, config, training=False)
    groups = (
        np.arange(len(dataset.group_structures))
        if cli.molecules is None
        else chosen_groups(dataset, cli.molecules)
    )
    items = [dataset[int(group)] for group in groups]
    spectra = molecule_spectra(dataset, items, config)
    structures = dataset.group_structures[groups].astype(np.int64)
    timings["load"] = synced() - started
    started = synced()
    *formula_outputs, bits = encoded(joint, dataset, items, device)
    lists = encoder_formulas(
        *formula_outputs, config.generation.mass_tolerance_ppm, FORMULA_TOP
    )
    if cli.formula_judge is not None:
        lists = judged_lists(cli.formula_judge, lists, spectra, device)
    fingerprints = mist_fingerprints(
        joint.fingerprint, spectra, lists, MIST_BATCH, device
    )
    if cli.fingerprints is not None:
        probabilities = given_fingerprints(cli.fingerprints, structures).to(device)
    elif cli.refiner is None:
        probabilities = blend(
            bits, torch.from_numpy(fingerprints).to(device), cli.mist_weight
        )
    else:
        refiner = BitRefiner.load(cli.refiner, device)
        probabilities = refined_fingerprints(
            refiner,
            bits,
            torch.from_numpy(fingerprints),
            lists,
            mist_fragments(joint.fingerprint, spectra, lists, MIST_BATCH, device)
            if refiner.settings["fragments"]
            else None,
        )
    fragments = None
    if joint.fragments is not None:
        fragments = FragmentStates(
            *mist_fragments(joint.fingerprint, spectra, lists, MIST_BATCH, device)
        )
    timings["encode"] = synced() - started
    np.savez(
        cli.output / "fingerprints.npz",
        molecules=np.arange(len(groups)),
        structures=structures,
        fingerprints=probabilities.float().cpu().numpy(),
    )
    compile_denoiser(joint.model)
    molecules = molecule_table(config, dataset, groups)
    answers = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key"]
    )["metric_key"].gather(structures)
    libraries = [dataset.group_libraries[group] for group in groups]
    seed = config.seed if cli.seed is None else cli.seed
    for count in cli.samples:
        started = synced()
        torch.manual_seed(seed)
        random = np.random.default_rng(seed)
        with (
            torch.inference_mode(),
            torch.autocast(device.type, torch.bfloat16),
        ):
            results = sample_structures(
                joint.model,
                joint.tokens(probabilities, fragments),
                lists,
                count,
                config,
                random,
            )
        timings[f"samples {count}"] = synced() - started
        ranked = [
            rank_by_count(item.candidates, len(item.candidates)) for item in results
        ]
        pl.DataFrame(
            {
                "structure": structures,
                "library": libraries,
                "novo_keys": [[item.key for item in part] for part in ranked],
                "novo_counts": [[item.count for item in part] for part in ranked],
                "novo_smiles": [[item.smiles for item in part] for part in ranked],
                "samples": [item.samples for item in results],
            },
            schema_overrides={
                "novo_keys": pl.List(pl.String),
                "novo_counts": pl.List(pl.Int64),
                "novo_smiles": pl.List(pl.String),
            },
        ).write_parquet(cli.output / f"novo-{count}.parquet")
        scored(ranked, results, answers, molecules, cli.output, count)
        print(f"{count} samples: {timings[f'samples {count}']:.1f} s", flush=True)
        (cli.output / "timings.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    CliApp.run(SampleCLI)
