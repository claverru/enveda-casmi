from dataclasses import dataclass

import numpy as np
import torch

from enveda_casmi.chemistry import TEST_ADDUCT_IDS
from enveda_casmi.mist.annotation import FRAGMENTS, TOKENS, annotate, merged
from enveda_casmi.mist.model import FINAL_BITS, Mist, predict

FRAGMENT_SPECTRA = 4


@dataclass(frozen=True)
class MoleculeSpectra:
    owners: np.ndarray
    mzs: np.ndarray
    heights: np.ndarray
    counts: np.ndarray
    precursors: np.ndarray
    adducts: np.ndarray


def group_spectra(
    arrays, group_positions, filter_adducts: bool = True
) -> MoleculeSpectra:
    items = [np.asarray(item, dtype=np.int64) for item in group_positions]
    positions = np.concatenate(items) if items else np.zeros(0, dtype=np.int64)
    owners = np.repeat(
        np.arange(len(items), dtype=np.int64), [len(item) for item in items]
    )
    if filter_adducts:
        kept = np.isin(arrays.adducts[positions], TEST_ADDUCT_IDS)
        positions, owners = positions[kept], owners[kept]
    mzs = arrays.mzs[positions]
    return MoleculeSpectra(
        owners=owners,
        mzs=mzs + arrays.peak_shifts[positions][:, None] * (mzs > 0),
        heights=arrays.intensities[positions],
        counts=arrays.counts[positions].astype(np.int64),
        precursors=arrays.precursors[positions].astype(np.float64),
        adducts=arrays.adducts[positions].astype(np.int64),
    )


def filter_mist_spectra(spectra: MoleculeSpectra) -> MoleculeSpectra:
    kept = np.isin(spectra.adducts, TEST_ADDUCT_IDS)
    if kept.all():
        return spectra
    return MoleculeSpectra(
        owners=spectra.owners[kept],
        mzs=spectra.mzs[kept],
        heights=spectra.heights[kept],
        counts=spectra.counts[kept],
        precursors=spectra.precursors[kept],
        adducts=spectra.adducts[kept],
    )


def filtered_mist_fingerprints(
    model: Mist,
    spectra: MoleculeSpectra,
    lists: list,
    batch: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    filtered = filter_mist_spectra(spectra)
    has_adduct = (
        np.bincount(filtered.owners.astype(np.int64, copy=False), minlength=len(lists))
        > 0
    )
    has_formulas = np.array([len(item.formulas) > 0 for item in lists], dtype=bool)
    has_mist = has_adduct & has_formulas
    fingerprints = mist_fingerprints(model, filtered, lists, batch, device)
    return fingerprints, has_mist


def apply_blend(
    encoder_bits: torch.Tensor,
    fingerprints: np.ndarray | torch.Tensor,
    has_mist: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    from enveda_casmi.modular.joint import blend

    device = encoder_bits.device
    mist_tensor = (
        fingerprints.to(device)
        if isinstance(fingerprints, torch.Tensor)
        else torch.from_numpy(fingerprints).to(device)
    )
    mask = (
        has_mist.to(device=device, dtype=torch.bool)
        if isinstance(has_mist, torch.Tensor)
        else torch.from_numpy(np.asarray(has_mist, dtype=bool)).to(device)
    )
    return torch.where(
        mask[:, None], blend(encoder_bits, mist_tensor), encoder_bits.float()
    )


def blended_mist_fingerprints(
    model: Mist,
    spectra: MoleculeSpectra,
    lists: list,
    encoder_bits: torch.Tensor,
    batch: int,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray]:
    fingerprints, has_mist = filtered_mist_fingerprints(
        model, spectra, lists, batch, device
    )
    return apply_blend(encoder_bits, fingerprints, has_mist), has_mist


@dataclass(frozen=True)
class MistRows:
    forms: np.ndarray
    intensities: np.ndarray
    adducts: np.ndarray
    weights: np.ndarray
    owners: np.ndarray
    spectra: np.ndarray
    slots: np.ndarray
    annotated: np.ndarray


def mist_rows(model: Mist, spectra: MoleculeSpectra, lists: list) -> MistRows | None:
    model.require_annotation_rule()
    spectrum_counts = np.bincount(spectra.owners, minlength=len(lists))
    by_molecule = np.argsort(spectra.owners, kind="stable")
    starts = np.concatenate([[0], np.cumsum(spectrum_counts)])
    rows, formulas, weights, owners, slots = [], [], [], [], []
    for molecule, formula_list in enumerate(lists):
        mine = by_molecule[starts[molecule] : starts[molecule + 1]]
        if not len(mine):
            continue
        for slot, (formula, probability) in enumerate(
            zip(formula_list.formulas, formula_list.probabilities, strict=True)
        ):
            rows.append(mine)
            formulas.append(np.repeat(formula[None], len(mine), axis=0))
            weights.append(np.full(len(mine), probability / len(mine)))
            owners.append(np.full(len(mine), molecule))
            slots.append(np.full(len(mine), slot))
    if not rows:
        return None
    rows = np.concatenate(rows)
    slots = np.concatenate(slots)
    owners = np.concatenate(owners)
    weights = np.concatenate(weights)
    formulas = np.concatenate(formulas)
    adducts = spectra.adducts[rows]
    annotated = annotate(
        formulas,
        adducts,
        spectra.mzs[rows],
        spectra.heights[rows],
        spectra.counts[rows],
        spectra.precursors[rows],
        model.settings["merged_fragments"] if model.settings["merged"] else FRAGMENTS,
    )
    single = annotated[1]
    if model.settings["merged"]:
        keys = np.concatenate([owners[:, None], adducts[:, None], formulas], axis=1)
        _, first, inputs = np.unique(
            keys, axis=0, return_index=True, return_inverse=True
        )
        inputs = inputs.reshape(-1)
        annotated = merged(
            *annotated, inputs, len(first), model.settings["merged_fragments"]
        )
        weights = np.bincount(inputs, weights)
        owners, adducts = owners[first], adducts[first]
    return MistRows(
        *annotated, adducts, weights.astype(np.float32), owners, rows, slots, single
    )


def molecule_sums(values: np.ndarray, rows: MistRows, molecules: int) -> np.ndarray:
    found = np.zeros((molecules, values.shape[1]), np.float32)
    weighted = values * rows.weights[:, None]
    order = np.argsort(rows.owners, kind="stable")
    owners, weighted = rows.owners[order], weighted[order]
    present = np.flatnonzero(np.diff(np.concatenate([[-1], owners])))
    found[owners[present]] = np.add.reduceat(weighted, present, axis=0)
    return found


def mist_fingerprints(
    model: Mist,
    spectra: MoleculeSpectra,
    lists: list,
    batch: int,
    device: torch.device,
) -> np.ndarray:
    rows = mist_rows(model, spectra, lists)
    if rows is None:
        return np.zeros((len(lists), FINAL_BITS), np.float32)
    probabilities = predict(
        model, rows.forms, rows.intensities, rows.adducts, batch, device
    )
    return molecule_sums(probabilities, rows, len(lists))


@torch.inference_mode()
def mist_fragments(
    model: Mist,
    spectra: MoleculeSpectra,
    lists: list,
    batch: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    model.require_annotation_rule()
    by_molecule = np.argsort(spectra.owners, kind="stable")
    by_molecule = by_molecule[np.isin(spectra.adducts[by_molecule], TEST_ADDUCT_IDS)]
    owners = spectra.owners[by_molecule]
    starts = np.flatnonzero(np.diff(np.concatenate([[-1], owners])))
    slots = np.arange(len(owners)) - np.repeat(starts, np.diff([*starts, len(owners)]))
    kept = (slots < FRAGMENT_SPECTRA) & np.array(
        [len(lists[owner].formulas) > 0 for owner in owners], bool
    )
    rows, owners, slots = by_molecule[kept], owners[kept], slots[kept]
    if not len(rows):
        return (
            torch.zeros(0, TOKENS, model.settings["hidden"], device=device),
            torch.zeros(0, TOKENS, device=device),
            torch.zeros(0, dtype=torch.int64, device=device),
            torch.zeros(0, dtype=torch.int64, device=device),
        )
    tokens, intensities = annotate(
        np.stack([lists[owner].formulas[0] for owner in owners]),
        spectra.adducts[rows],
        spectra.mzs[rows],
        spectra.heights[rows],
        spectra.counts[rows],
        spectra.precursors[rows],
    )
    states = []
    for start in range(0, len(rows), batch):
        part = slice(start, start + batch)
        states.append(
            model.encode(
                torch.from_numpy(tokens[part]).to(device),
                torch.from_numpy(intensities[part].astype(np.float32)).to(device),
                torch.from_numpy(spectra.adducts[rows][part].astype(np.int64)).to(
                    device
                ),
            )[1].float()
        )
    return (
        torch.cat(states),
        torch.from_numpy(intensities.astype(np.float32)).to(device),
        torch.from_numpy(owners.astype(np.int64)).to(device),
        torch.from_numpy(slots.astype(np.int64)).to(device),
    )
