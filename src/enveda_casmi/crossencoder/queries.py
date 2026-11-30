from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml
from tqdm import tqdm

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.crossencoder.store import ENCODER_TOKENS
from enveda_casmi.crossencoder.worlds import Exclusion
from enveda_casmi.data.dataset import (
    INTENSITIES,
    MAX_SPECTRA,
    MZS,
    batch_to,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import SpectrumArrays, mass_corrections
from enveda_casmi.modular.fingerprints import (
    MoleculeSpectra,
    blended_mist_fingerprints,
    group_spectra,
)
from enveda_casmi.modular.formulas import FORMULA_TOP, formula_state
from enveda_casmi.modular.joint import (
    EncoderOutputs,
    JointModel,
    load_memory,
    strip_removed_config,
)

CHECKPOINT = "joint.pt"
CONFIG = "config.yaml"
MOLECULE_BATCH = 16
MIST_BATCH = 512


def joint_config(folder: Path) -> ExperimentConfig:
    resolved = strip_removed_config(yaml.safe_load((folder / CONFIG).read_text()))
    resolved["paths"]["data_root"] = str(folder)
    resolved["trainer"]["num_workers"] = 0
    return ExperimentConfig.model_validate(resolved)


def load_joint(
    folder: Path, device: torch.device
) -> tuple[JointModel, ExperimentConfig]:
    config = joint_config(folder)
    joint = JointModel.load(folder / CHECKPOINT, config, False)
    joint.to(device).eval()
    load_memory(joint, folder, folder / CHECKPOINT, device)
    return joint, config


def bit_embedding(joint: JointModel) -> dict[str, np.ndarray]:
    predictor = joint.model.encoder.predictor
    return {
        "weight": predictor.embedding.weight.detach().float().cpu().numpy(),
        "strength_weight": predictor.strength.weight.detach()
        .float()
        .cpu()
        .numpy()[:, 0],
        "strength_bias": predictor.strength.bias.detach().float().cpu().numpy(),
    }


@dataclass
class Encoded:
    bits: torch.Tensor
    lists: list
    queries: torch.Tensor | None
    owners: torch.Tensor | None
    masses: np.ndarray
    spectra: MoleculeSpectra
    has_mist: np.ndarray


def encode_batch(
    joint: JointModel, batch: dict, searched: bool
) -> tuple[EncoderOutputs, object, torch.Tensor | None]:
    encoder = joint.model.encoder
    spectrum, own_logits, logits, votes, retrieval = encoder.encode_molecule(batch)
    state = formula_state(joint.model, spectrum, joint.tolerance_ppm)
    outputs = EncoderOutputs(
        state, retrieval, votes, logits, logits.float().sigmoid(), own_logits
    )
    if not searched:
        return outputs, spectrum, None
    queries = joint.model.encoder.memory.encode(encoder.backbone_tokens(batch)[3])
    return outputs, spectrum, queries.float()


def blended_bits(
    joint: JointModel,
    spectra: pl.DataFrame,
    arrays,
    molecule_ids: list[str],
    truths: np.ndarray,
    exclusion: Exclusion | None,
    device: torch.device,
    tolerance: float,
    peaks: np.ndarray | None,
    counts: np.ndarray | None,
    searched: bool,
) -> Encoded:
    groups = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position").head(MAX_SPECTRA), pl.col("neutral_mass").median())
    )
    if groups["molecule_id"].to_list() != molecule_ids:
        raise ValueError("spectra and molecules differ")
    lists, bits, queries, query_owners = [], [], [], []
    slices = list(groups.iter_slices(MOLECULE_BATCH))
    context = (
        exclusion.installed(joint.model.encoder.memory)
        if exclusion is not None
        else nullcontext()
    )
    with (
        context,
        torch.inference_mode(),
        torch.autocast(device.type, dtype=torch.float16),
    ):
        for first, part in enumerate(tqdm(slices, desc="encode")):
            positions = part["position"].to_list()
            indices = np.concatenate(positions)
            raw = spectrum_tensors(arrays, indices, indices)
            filtered_counts = (raw["mzs"] > 0).sum(dim=1).numpy()
            batch = batch_to(raw, device)
            sizes = [len(item) for item in positions]
            owners = np.repeat(np.arange(len(positions)), sizes)
            batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
            batch |= token_layout(filtered_counts, owners, len(positions))
            start = first * MOLECULE_BATCH
            own = truths[start : start + len(positions)]
            batch["spectrum_structures"] = torch.from_numpy(own[owners]).to(device)
            outputs, spectrum, found_queries = encode_batch(joint, batch, searched)
            if searched:
                queries.append(found_queries)
                query_owners.append(batch["spectrum_molecule"] + start)
            part_masses = torch.tensor(
                part["neutral_mass"].to_numpy(), dtype=torch.float64, device=device
            )
            state = replace(outputs.formula, tolerance_ppm=tolerance)
            lists.extend(state.lists(part_masses, outputs.votes, FORMULA_TOP))
            bits.append(outputs.bits.float())
            if peaks is not None:
                kept = spectrum.values[:, :ENCODER_TOKENS]
                peaks[start : start + len(kept), : kept.shape[1]] = (
                    kept.half().cpu().numpy()
                )
                counts[start : start + len(kept)] = (
                    (~spectrum.padding[:, :ENCODER_TOKENS]).sum(dim=1).cpu().numpy()
                )
    found = group_spectra(arrays, groups["position"])
    encoder_bits = torch.cat(bits)
    mixed, has_mist = blended_mist_fingerprints(
        joint.fingerprint,
        found,
        lists,
        encoder_bits,
        MIST_BATCH,
        device,
    )
    masses = groups["neutral_mass"].to_numpy().astype(np.float64)
    return Encoded(
        mixed,
        lists,
        torch.cat(queries) if searched else None,
        torch.cat(query_owners) if searched else None,
        masses,
        found,
        has_mist,
    )


def cached_arrays(rows: pl.DataFrame, config: ExperimentConfig) -> SpectrumArrays:
    rows = mass_corrections(rows)
    directory = config.spectra_dir
    shifts = rows["precursor_shift"].to_numpy()
    return SpectrumArrays(
        mzs=np.load(directory / MZS, mmap_mode="r"),
        intensities=np.load(directory / INTENSITIES, mmap_mode="r"),
        counts=rows["count"].to_numpy(),
        precursors=(rows["precursor_mz"].to_numpy() + shifts).astype(np.float32),
        energies=rows["energy"].to_numpy(),
        energy_spans=rows["energy_span"].to_numpy(),
        signal_levels=rows["signal_level"].to_numpy(),
        timstof=rows["timstof"].to_numpy(),
        adducts=rows["adduct_id"].to_numpy(),
        peak_shifts=rows["peak_shift"].to_numpy(),
    )
