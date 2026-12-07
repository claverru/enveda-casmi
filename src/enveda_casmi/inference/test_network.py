import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from rdkit import Chem

from enveda_casmi.chemistry import morgan_generator
from enveda_casmi.data.spectra import (
    NEGATIVE_ADDUCT_IDS,
    POSITIVE_ADDUCT_IDS,
    spectrum_features,
)
from enveda_casmi.inference.ranker_iceberg import RankedList

TOLERANCE = 0.01
MASS_WINDOW = 200.0
PRECURSOR_GAP = 1.5
PEAKS = 100
SPECTRA_PER_MOLECULE = 16
MIN_MATCHES = 6
MIN_SIMILARITY = 0.60
POWER = 4
OFF_EDIT = 0.5
SAME_MASS = 0.02
IDENTICAL = 0.999
NEIGHBORS = 10
CANDIDATES = 25
PROPAGATED = 5
STEPS = 2
STRENGTH = 0.25
SATURATION = 0.5
CONFIDENCE = (0.05, 1.0)
Z_CLIP = 3.0
FLAT = 1e-4
EPSILON = 1e-8
PAIR_CHUNK = 1024
RADIUS = 2
BITS = 2048
CHEM_EDIT_MASSES = np.array(
    [
        2.015650,
        14.015650,
        15.994915,
        18.010565,
        27.994915,
        28.031300,
        30.010565,
        42.010565,
        42.046950,
        43.989829,
        56.062600,
        58.005479,
        68.062600,
        72.021129,
        79.956815,
        79.966331,
        86.036779,
        132.042259,
        146.057909,
        162.052823,
        176.032088,
        15.010899,
        17.026549,
        33.961028,
    ]
)


class Spectra(NamedTuple):
    owners: np.ndarray
    polarity: np.ndarray
    mz: np.ndarray
    weight: np.ndarray


def merged(mz: np.ndarray, height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(mz, kind="stable")
    mz, height = mz[order], height[order]
    if len(mz) < 2:
        return mz, height
    group = np.concatenate([[0], np.cumsum(np.diff(mz) > TOLERANCE)])
    total = np.bincount(group, height)
    return np.bincount(group, height * mz) / total, total


def prepared_spectra(work: Path, names: list[str]) -> Spectra:
    place = dict(zip(names, range(len(names)), strict=True))
    frame = spectrum_features(pl.read_parquet(work / "test.parquet")).select(
        "molecule_id",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "precursor_mz",
        "adduct_id",
    )
    kept = []
    for name, mzs, heights, precursor, adduct in frame.iter_rows():
        if name not in place or mzs is None or heights is None:
            continue
        mz = np.asarray(mzs, np.float64)
        height = np.asarray(heights, np.float64)
        keep = (mz > 0) & (height > 0)
        if precursor is not None:
            keep &= mz < precursor - PRECURSOR_GAP
        mz, height = merged(mz[keep], height[keep])
        top = np.argsort(-height, kind="stable")[:PEAKS]
        mz, height = mz[top], np.sqrt(height[top])
        norm = np.linalg.norm(height)
        if len(mz) < MIN_MATCHES or norm == 0:
            continue
        polarity = (
            1
            if adduct in POSITIVE_ADDUCT_IDS
            else 2
            if adduct in NEGATIVE_ADDUCT_IDS
            else 0
        )
        kept.append((place[name], polarity, mz, height / norm))
    kept.sort(key=lambda item: (item[0], -len(item[2])))
    chosen, seen = [], {}
    for item in kept:
        seen[item[0]] = seen.get(item[0], 0) + 1
        if seen[item[0]] <= SPECTRA_PER_MOLECULE:
            chosen.append(item)
    size = len(chosen)
    mz = np.full((size, PEAKS), np.nan, np.float32)
    weight = np.zeros((size, PEAKS), np.float32)
    for row, item in enumerate(chosen):
        mz[row, : len(item[2])] = item[2]
        weight[row, : len(item[3])] = item[3]
    return Spectra(
        np.array([item[0] for item in chosen], np.int64),
        np.array([item[1] for item in chosen], np.int64),
        mz,
        weight,
    )


def spectrum_pairs(
    spectra: Spectra, masses: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    owners = spectra.owners
    first, second = [], []
    for row in range(len(owners) - 1):
        others = np.arange(row + 1, len(owners))
        keep = (
            (owners[others] != owners[row])
            & (spectra.polarity[others] == spectra.polarity[row])
            & (np.abs(masses[owners[others]] - masses[owners[row]]) <= MASS_WINDOW)
        )
        first.append(np.full(int(keep.sum()), row, np.int64))
        second.append(others[keep])
    if not first:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(first), np.concatenate(second)


def matches(
    mz_a: torch.Tensor, mz_b: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    difference = mz_a.unsqueeze(-1) - mz_b.unsqueeze(-2)
    shifted = ((difference - delta[..., None, None]).abs() <= TOLERANCE) & (
        delta.abs() > 2 * TOLERANCE
    )[..., None, None]
    return (difference.abs() <= TOLERANCE) | shifted


def plausible_pairs(
    spectra: Spectra,
    masses: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    mz = torch.from_numpy(spectra.mz).to(device)
    weight = torch.from_numpy(spectra.weight).to(device)
    shifts = torch.from_numpy(
        (masses[spectra.owners[first]] - masses[spectra.owners[second]]).astype(
            np.float32
        )
    ).to(device)
    left = torch.from_numpy(first).to(device)
    right = torch.from_numpy(second).to(device)
    kept = []
    for start in range(0, len(first), PAIR_CHUNK):
        a, b = left[start : start + PAIR_CHUNK], right[start : start + PAIR_CHUNK]
        hit = matches(mz[a], mz[b], shifts[start : start + PAIR_CHUNK])
        product = torch.where(
            hit, weight[a].unsqueeze(-1) * weight[b].unsqueeze(-2), 0.0
        )
        bound = torch.minimum(product.amax(2).sum(1), product.amax(1).sum(1))
        enough = (hit.any(2).sum(1) >= MIN_MATCHES) & (hit.any(1).sum(1) >= MIN_MATCHES)
        kept.append(
            (torch.nonzero(enough & (bound >= MIN_SIMILARITY)).squeeze(1) + start).cpu()
        )
    return torch.cat(kept).numpy() if kept else np.zeros(0, np.int64)


def greedy_cosine(
    mz_a: np.ndarray,
    weight_a: np.ndarray,
    mz_b: np.ndarray,
    weight_b: np.ndarray,
    delta: float,
) -> tuple[float, int]:
    hit = matches(
        torch.from_numpy(mz_a), torch.from_numpy(mz_b), torch.tensor(delta)
    ).numpy()
    rows, columns = np.nonzero(hit)
    product = weight_a[rows] * weight_b[columns]
    used_a = np.zeros(len(mz_a), bool)
    used_b = np.zeros(len(mz_b), bool)
    score, count = 0.0, 0
    for index in np.argsort(-product, kind="stable"):
        row, column = rows[index], columns[index]
        if used_a[row] or used_b[column]:
            continue
        used_a[row] = used_b[column] = True
        score += float(product[index])
        count += 1
    return score, count


def molecule_similarity(
    spectra: Spectra, masses: np.ndarray, device: torch.device
) -> tuple[np.ndarray, int]:
    size = len(masses)
    similarity = np.zeros((size, size), np.float64)
    first, second = spectrum_pairs(spectra, masses)
    if not len(first):
        return similarity, 0
    for index in plausible_pairs(spectra, masses, first, second, device):
        a, b = first[index], second[index]
        i, j = spectra.owners[a], spectra.owners[b]
        score, count = greedy_cosine(
            spectra.mz[a],
            spectra.weight[a],
            spectra.mz[b],
            spectra.weight[b],
            np.float32(masses[i] - masses[j]),
        )
        if count >= MIN_MATCHES and score >= MIN_SIMILARITY:
            similarity[i, j] = similarity[j, i] = max(similarity[i, j], score)
    return similarity, len(first)


def edge_weights(similarity: np.ndarray, masses: np.ndarray) -> np.ndarray:
    gaps = np.abs(masses[:, None] - masses[None, :])
    edits = np.abs(gaps[..., None] - CHEM_EDIT_MASSES).min(axis=-1) <= SAME_MASS
    chemistry = np.where((gaps <= SAME_MASS) | edits, 1.0, OFF_EDIT)
    weights = similarity**POWER * chemistry
    np.fill_diagonal(weights, 0.0)
    if weights.shape[0] > NEIGHBORS:
        cut = np.partition(weights, -NEIGHBORS, axis=1)[:, -NEIGHBORS][:, None]
        weights = np.where(weights >= cut, weights, 0.0)
    return weights


def fingerprints(smiles: list[str]) -> np.ndarray:
    generator = morgan_generator(RADIUS, BITS)
    bits = np.zeros((len(smiles), BITS), np.float32)
    for row, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is not None:
            bits[row] = generator.GetFingerprintAsNumPy(molecule)
    return bits


def tanimoto(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    shared = left @ right.T
    union = left.sum(1)[:, None] + right.sum(1)[None, :] - shared
    return np.where(union > 0, shared / np.maximum(union, 1.0), 0.0)


def locked_order(scores: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], 1 + np.argsort(-scores[1:], kind="stable")]).astype(
        np.int64
    )


def build_molecular_graph(work: Path, device: torch.device) -> tuple:
    molecules = pl.read_parquet(work / "molecules.parquet")
    names = molecules["molecule_id"].to_list()
    masses = molecules["mass"].fill_null(0.0).to_numpy().astype(np.float64)
    spectra = prepared_spectra(work, names)
    similarity, compared = molecule_similarity(spectra, masses, device)
    weights = edge_weights(similarity, masses)
    return names, masses, spectra, similarity, compared, weights


def network_lists(
    work: Path,
    ranked: dict[str, RankedList],
    device: torch.device,
    record: dict | None = None,
    graph: tuple | None = None,
) -> dict[str, list[str]]:
    if graph is None:
        names, masses, spectra, similarity, compared, weights = build_molecular_graph(
            work, device
        )
    else:
        names, masses, spectra, similarity, compared, weights = graph
    lists = [
        ranked[name].smiles[:CANDIDATES] if name in ranked else [] for name in names
    ]
    base = [
        ranked[name].scores[:CANDIDATES].astype(np.float64)
        if name in ranked
        else np.zeros(0)
        for name in names
    ]
    totals = [ranked[name].logsumexp if name in ranked else 0.0 for name in names]
    unique = sorted({text for items in lists for text in items})
    row_of = dict(zip(unique, range(len(unique)), strict=True))
    bits = fingerprints(unique)
    rows = [np.array([row_of[text] for text in items], np.int64) for items in lists]
    current = [scores.copy() for scores in base]
    for _ in range(STEPS):
        tops, beliefs, confidences = [], [], []
        for scores, items, total in zip(current, rows, totals, strict=True):
            if not len(scores):
                tops.append(items)
                beliefs.append(np.zeros(0))
                confidences.append(0.0)
                continue
            order = locked_order(scores)[:PROPAGATED]
            mass = np.exp(scores[order] - total)
            held = mass.sum()
            tops.append(items[order])
            beliefs.append(
                mass / held if held > 0 else np.full(len(order), 1.0 / len(order))
            )
            confidences.append(float(np.clip(held, *CONFIDENCE)))
        updated = []
        for i, scores in enumerate(base):
            neighbours = np.flatnonzero(weights[i])
            neighbours = neighbours[[len(tops[j]) > 0 for j in neighbours]]
            if len(scores) < 2 or not len(neighbours):
                updated.append(scores)
                continue
            reach = weights[i, neighbours] * np.array(
                [confidences[j] for j in neighbours]
            )
            support = np.zeros(len(scores))
            for j, strength in zip(neighbours, reach, strict=True):
                similar = tanimoto(bits[rows[i]], bits[tops[j]])
                if abs(masses[i] - masses[j]) > SAME_MASS:
                    similar = np.where(similar >= IDENTICAL, 0.0, similar)
                support += strength * (similar @ beliefs[j])
            support /= reach.sum() + EPSILON
            spread = support.std()
            if spread < FLAT:
                updated.append(scores)
                continue
            standard = np.clip((support - support.mean()) / spread, -Z_CLIP, Z_CLIP)
            gate = min(1.0, weights[i, neighbours].sum() / SATURATION)
            updated.append(scores + STRENGTH * scores.std() * gate * standard)
        current = updated
    found, changed = {}, 0
    for name, items, scores in zip(names, lists, current, strict=True):
        if not items:
            continue
        if record is not None:
            record[name] = (locked_order(scores), scores)
        reordered = [items[index] for index in locked_order(scores)]
        changed += reordered != items
        found[name] = reordered
    connected = int((weights > 0).any(axis=1).sum())
    print(
        json.dumps(
            {
                "network": {
                    "molecules": len(names),
                    "spectra": len(spectra.owners),
                    "spectrum_pairs": compared,
                    "edges": int(np.count_nonzero(np.triu(similarity, 1))),
                    "connected": connected,
                    "rank1_changed": 0,
                    "lists_changed": int(changed),
                }
            }
        ),
        flush=True,
    )
    return found
