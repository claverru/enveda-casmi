from dataclasses import dataclass

import numpy as np
import torch

from enveda_casmi.mist.annotation import FRAGMENTS, annotate, merged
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


def mist_fingerprints(
    model: Mist,
    spectra: MoleculeSpectra,
    lists: list,
    batch: int,
    device: torch.device,
) -> np.ndarray:
    spectrum_counts = np.bincount(spectra.owners, minlength=len(lists))
    by_molecule = np.argsort(spectra.owners, kind="stable")
    starts = np.concatenate([[0], np.cumsum(spectrum_counts)])
    rows, formulas, weights, owners = [], [], [], []
    for molecule, formula_list in enumerate(lists):
        mine = by_molecule[starts[molecule] : starts[molecule + 1]]
        if not len(mine):
            continue
        for formula, probability in zip(
            formula_list.formulas, formula_list.probabilities, strict=True
        ):
            rows.append(mine)
            formulas.append(np.repeat(formula[None], len(mine), axis=0))
            weights.append(np.full(len(mine), probability / len(mine)))
            owners.append(np.full(len(mine), molecule))
    found = np.zeros((len(lists), FINAL_BITS), np.float32)
    if not rows:
        return found
    rows = np.concatenate(rows)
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
    probabilities = predict(model, *annotated, adducts, batch, device)
    probabilities *= weights.astype(np.float32)[:, None]
    order = np.argsort(owners, kind="stable")
    owners, probabilities = owners[order], probabilities[order]
    present = np.flatnonzero(np.diff(np.concatenate([[-1], owners])))
    found[owners[present]] = np.add.reduceat(probabilities, present, axis=0)
    return found


@torch.inference_mode()
def mist_fragments(
    model: Mist,
    spectra: MoleculeSpectra,
    lists: list,
    batch: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    by_molecule = np.argsort(spectra.owners, kind="stable")
    owners = spectra.owners[by_molecule]
    starts = np.flatnonzero(np.diff(np.concatenate([[-1], owners])))
    slots = np.arange(len(owners)) - np.repeat(starts, np.diff([*starts, len(owners)]))
    kept = (slots < FRAGMENT_SPECTRA) & np.array(
        [len(lists[owner].formulas) > 0 for owner in owners], bool
    )
    rows, owners, slots = by_molecule[kept], owners[kept], slots[kept]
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
