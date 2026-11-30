import multiprocessing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from enveda_casmi.chemistry import FORMULA_ELEMENTS
from enveda_casmi.config import ExperimentConfig, load_config
from enveda_casmi.data.dataset import (
    MAX_SPECTRA,
    batch_to,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_arrays, spectrum_features
from enveda_casmi.formulas import FORMULA_SCALE
from enveda_casmi.inference.fragments import explained_share, spectrum_peaks
from enveda_casmi.inference.generation import generate, rank_by_count
from enveda_casmi.inference.ranking import (
    MoleculeInputs,
    MoleculeLists,
    StructureSources,
)
from enveda_casmi.inference.retrieval import (
    PRERANKER,
    PoolIndex,
    Preranker,
    RetrievalPool,
    SpectralIndex,
)
from enveda_casmi.modeling.model import LOG_VARIANCE_RANGE, MoleculeModel
from enveda_casmi.modeling.tokens import ConditionedTokens
from enveda_casmi.modular.formulas import formula_state
from enveda_casmi.training.runs import compile_denoiser

MOLECULE_BATCH = 16
STRUCTURES = "structures.parquet"
FINGERPRINT_DEPTH = 100
FRAGMENT_WORKERS = 4
UNKNOWN_STRUCTURE = -2


@dataclass
class Candidates:
    config: ExperimentConfig
    molecule_ids: list[str]
    inputs: list[MoleculeInputs]
    lists: list[MoleculeLists]


@torch.inference_mode()
def formula_moments(
    model: MoleculeModel,
    tokens: ConditionedTokens,
    masses: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(model, "formula"):
        means, log_variances = model.predict_formula(tokens)
        return means.float().cpu().numpy(), log_variances.float().cpu().numpy()
    ranked = formula_state(model, tokens.spectrum, tolerance).ranked(
        torch.tensor(masses, dtype=torch.float64), tokens.votes
    )
    if not ranked:
        empty = np.zeros((0, len(FORMULA_ELEMENTS)), dtype=np.float32)
        return empty, empty.copy()
    floor = np.exp(LOG_VARIANCE_RANGE[0])
    means, log_variances = [], []
    for formulas, scores in ranked:
        if len(formulas) == 0:
            means.append(np.zeros(len(FORMULA_ELEMENTS), dtype=np.float32))
            log_variances.append(np.zeros(len(FORMULA_ELEMENTS), dtype=np.float32))
            continue
        weights = np.exp(scores - scores.max())
        weights = weights / max(weights.sum(), 1e-300)
        scaled = formulas.astype(np.float64) / FORMULA_SCALE
        mean = (weights[:, None] * scaled).sum(axis=0)
        variance = (weights[:, None] * (scaled - mean) ** 2).sum(axis=0)
        means.append(mean.astype(np.float32))
        log_variances.append(
            np.log(np.maximum(variance, floor))
            .clip(*LOG_VARIANCE_RANGE)
            .astype(np.float32)
        )
    return np.stack(means), np.stack(log_variances)


def molecule_candidates(
    bundle: Path,
    data_root: Path,
    pool_dir: Path,
    retrieval_dir: Path,
    device: torch.device,
) -> Candidates:
    config = load_config(bundle / "config.yaml")
    spectra = spectrum_features(
        pl.read_parquet(
            data_root / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
        )
    )
    arrays = spectrum_arrays(spectra, config.spectra)
    model = MoleculeModel(config)
    model.load_state_dict(
        torch.load(bundle / "model.pt", map_location="cpu", weights_only=True)
    )
    model.to(device).eval()
    memory = model.encoder.memory
    memory.embeddings = memory.embeddings.half()
    if device.type == "cuda":
        compile_denoiser(model)
    random = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    groups = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position").head(MAX_SPECTRA), pl.col("neutral_mass").median())
    )
    masses = groups["neutral_mass"].to_numpy().astype(np.float64)
    guesses = config.generation.guesses
    tolerance = config.generation.mass_tolerance_ppm
    logits, means, log_variances, queries, query_owners, results = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    with torch.inference_mode():
        for first, part in enumerate(groups.iter_slices(MOLECULE_BATCH)):
            positions = part["position"].to_list()
            indices = np.concatenate(positions)
            raw = spectrum_tensors(arrays, indices, indices)
            filtered_counts = (raw["mzs"] > 0).sum(dim=1).numpy()
            batch = batch_to(raw, device)
            owners = np.repeat(
                np.arange(len(positions)), [len(item) for item in positions]
            )
            batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
            batch |= token_layout(filtered_counts, owners, len(positions))
            batch["spectrum_structures"] = torch.full(
                (len(indices),), UNKNOWN_STRUCTURE, device=device
            )
            part_masses = part["neutral_mass"].to_numpy().astype(np.float64)
            with torch.autocast(device.type, dtype=torch.float16):
                tokens = model.encoder(batch)
                queries.append(memory.encode(model.encoder.backbone_tokens(batch)[3]))
                query_owners.append(batch["spectrum_molecule"] + first * MOLECULE_BATCH)
                results.extend(
                    generate(
                        model,
                        tokens,
                        part_masses.tolist(),
                        config.generation.samples,
                        config,
                        random,
                        tokens.votes,
                    )
                )
            mean, log_variance = formula_moments(model, tokens, part_masses, tolerance)
            means.append(mean)
            log_variances.append(log_variance)
            logits.append(tokens.logits.float().sigmoid())
        probabilities = torch.cat(logits)
        spectral = SpectralIndex(memory, tolerance).lists(
            torch.cat(queries), torch.cat(query_owners), masses, guesses
        )
        pool = RetrievalPool(pool_dir, retrieval_dir, config.fingerprint.bits, device)
        index = PoolIndex(
            pool, tolerance, Preranker.load(bundle / PRERANKER, device), bundle
        )
        fingerprint = index.lists(memory, probabilities, masses, FINGERPRINT_DEPTH)
    structures = pl.read_parquet(bundle / STRUCTURES)
    sources = StructureSources(
        memory,
        structures["metric_key"].to_list(),
        structures["smiles"].to_list(),
        bundle,
        pool,
    )
    labelled = sources.labelled_structures(
        np.array(
            [item for ids, _ in [*spectral, *fingerprint] for item in ids if item >= 0],
            dtype=np.int64,
        )
    )
    pooled = sources.pool_structures(
        np.array(
            [-1 - item for ids, _ in fingerprint for item in ids if item < 0],
            dtype=np.int64,
        )
    )
    probabilities = probabilities.cpu().numpy()
    means = np.concatenate(means)
    log_variances = np.concatenate(log_variances)
    inputs, lists, items, owners = [], [], [], []
    for index, result in enumerate(results):
        molecule = MoleculeInputs(
            probabilities[index], means[index], log_variances[index], masses[index]
        )
        ids, scores = spectral[index]
        spectral_list = []
        for item, score in zip(ids, scores, strict=True):
            record = labelled[item]
            molecule.structures[record.key] = record
            spectral_list.append((record.key, score))
        fingerprint_list = []
        seen_fingerprint = set()
        for item in fingerprint[index][0]:
            record = labelled[item] if item >= 0 else pooled.get(-1 - item)
            if record is not None and record.key not in seen_fingerprint:
                seen_fingerprint.add(record.key)
                molecule.structures.setdefault(record.key, record)
                fingerprint_list.append(record.key)
        novo_list = []
        for candidate in rank_by_count(result.candidates, guesses):
            record = sources.generated(candidate)
            if record is not None:
                molecule.structures.setdefault(record.key, record)
                novo_list.append((record.key, candidate.count))
        positions = np.array(groups["position"][index])
        peaks = spectrum_peaks(arrays, positions, positions)
        for key, record in molecule.structures.items():
            items.append((record.smiles, peaks))
            owners.append((index, key))
        inputs.append(molecule)
        lists.append(
            MoleculeLists(spectral_list, fingerprint_list, novo_list, result.samples)
        )
    with multiprocessing.get_context("spawn").Pool(FRAGMENT_WORKERS) as workers:
        shares = workers.map(explained_share, items, chunksize=32)
    for (index, key), share in zip(owners, shares, strict=True):
        inputs[index].explained[key] = share
    return Candidates(config, groups["molecule_id"].to_list(), inputs, lists)
