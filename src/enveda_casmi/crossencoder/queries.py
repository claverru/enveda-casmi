from contextlib import nullcontext
from dataclasses import dataclass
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
from enveda_casmi.modeling.encoder import PRIOR_RANGE
from enveda_casmi.modeling.model import LOG_VARIANCE_RANGE
from enveda_casmi.modular.fingerprints import MoleculeSpectra, mist_fingerprints
from enveda_casmi.modular.formulas import FORMULA_TOP, encoder_formulas
from enveda_casmi.modular.joint import EncoderOutputs, JointModel, blend, load_memory

CHECKPOINT = "joint.pt"
CONFIG = "config.yaml"
MOLECULE_BATCH = 16
MIST_BATCH = 512
UNKNOWN_STRUCTURE = -2
MIST_WEIGHT = 0.5


def joint_config(folder: Path) -> ExperimentConfig:
    resolved = yaml.safe_load((folder / CONFIG).read_text())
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


def encode_batch(
    joint: JointModel, batch: dict, searched: bool
) -> tuple[EncoderOutputs, object, torch.Tensor | None]:
    encoder = joint.model.encoder
    tokens, padding, strengths, precursor = encoder.backbone_tokens(batch)
    spectrum, readout = encoder.mixed_memory(
        tokens,
        padding,
        strengths,
        batch["spectrum_molecule"],
        batch["molecules"],
        batch["token_width"],
    )
    mean, log_variance = joint.model.formula(spectrum.summary()).chunk(2, dim=-1)
    log_variance = log_variance.clamp(*LOG_VARIANCE_RANGE)
    prior, votes, retrieval = encoder.neighbour_prior(batch, precursor)
    logits = encoder.predictor.logits(
        readout,
        padding,
        batch["spectrum_molecule"],
        torch.logit(prior.clamp(*PRIOR_RANGE)),
        batch["peak_tokens"],
        spectrum,
    )
    outputs = EncoderOutputs(
        mean, log_variance, retrieval, votes, logits, logits.float().sigmoid()
    )
    if not searched:
        return outputs, spectrum, None
    plain = batch | {"timstof": torch.zeros_like(batch["timstof"])}
    queries = joint.model.encoder.memory.encode(encoder.backbone_tokens(plain)[3])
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
    means, log_variances, votes, bits, queries, query_owners = [], [], [], [], [], []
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
            batch = batch_to(spectrum_tensors(arrays, indices, indices), device)
            sizes = [len(item) for item in positions]
            owners = np.repeat(np.arange(len(positions)), sizes)
            batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
            batch |= token_layout(arrays.counts[indices], owners, len(positions))
            start = first * MOLECULE_BATCH
            own = truths[start : start + len(positions)]
            batch["spectrum_structures"] = torch.from_numpy(own[owners]).to(device)
            outputs, spectrum, found_queries = encode_batch(joint, batch, searched)
            if searched:
                queries.append(found_queries)
                query_owners.append(batch["spectrum_molecule"] + start)
            means.append(outputs.mean.float().cpu().numpy())
            log_variances.append(outputs.log_variance.float().cpu().numpy())
            votes.extend(outputs.votes)
            bits.append(outputs.bits.float())
            if peaks is not None:
                kept = spectrum.values[:, :ENCODER_TOKENS]
                peaks[start : start + len(kept), : kept.shape[1]] = (
                    kept.half().cpu().numpy()
                )
                counts[start : start + len(kept)] = (
                    (~spectrum.padding[:, :ENCODER_TOKENS]).sum(dim=1).cpu().numpy()
                )
    masses = groups["neutral_mass"].to_numpy().astype(np.float64)
    lists = encoder_formulas(
        np.concatenate(means),
        np.concatenate(log_variances),
        masses,
        votes,
        tolerance,
        FORMULA_TOP,
    )
    positions = np.concatenate([np.array(item) for item in groups["position"]])
    owners = np.repeat(
        np.arange(groups.height), [len(item) for item in groups["position"]]
    )
    mzs = arrays.mzs[positions]
    found = MoleculeSpectra(
        owners=owners,
        mzs=mzs + arrays.peak_shifts[positions][:, None] * (mzs > 0),
        heights=arrays.intensities[positions],
        counts=arrays.counts[positions].astype(np.int64),
        precursors=arrays.precursors[positions].astype(np.float64),
        adducts=arrays.adducts[positions].astype(np.int64),
    )
    fingerprints = mist_fingerprints(
        joint.fingerprint, found, lists, MIST_BATCH, device
    )
    mixed = blend(
        torch.cat(bits), torch.from_numpy(fingerprints).to(device), MIST_WEIGHT
    )
    return Encoded(
        mixed,
        lists,
        torch.cat(queries) if searched else None,
        torch.cat(query_owners) if searched else None,
        masses,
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
