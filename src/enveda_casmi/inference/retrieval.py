import functools
import json
import multiprocessing
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from enveda_casmi.chemistry import graph_names_of
from enveda_casmi.data.dataset import (
    ATOM_COUNTS,
    BIT_GAPS,
    FORMULAS,
    GRAPH_CODES,
    HYDROGENS,
    PARENT_CODES,
    STRUCTURES,
    BitGaps,
    CompactGraphs,
    run_positions,
)
from enveda_casmi.formulas import EXACT_MASSES

STRUCTURE_CHUNK = 2_000_000
CANDIDATE_CHUNK = 32_768
MOLECULE_BATCH = 64
GRAPH_CHUNK = 1024
DECODE_WORKERS = max(1, min(8, (os.cpu_count() or 1) - 2))
DECODING = {}
EPSILON = 1e-6
MISSING_CID = 9.5
PRERANKER = "preranker.json"
PRIOR_FILES = ("coconut.npy", "cids.npy", "substances.npy", "articles.npy")
ROWS = "rows"
POOL_PRIORS = "pool"
LABELLED_PRIORS = "labelled"
MASSES = "masses.npy"
PRERANK_FEATURES = (
    "cosine",
    "bernoulli",
    "mass_error",
    "coconut",
    "log_cid",
    "substances",
    "articles",
)


@functools.cache
def resident(path: Path) -> np.ndarray:
    return np.load(path)


def window(sorted_masses: np.ndarray, masses: np.ndarray, ppm: float):
    tolerance = masses * ppm * 1e-6
    lows = np.searchsorted(sorted_masses, masses - tolerance, side="left")
    highs = np.searchsorted(sorted_masses, masses + tolerance, side="right")
    return lows, highs


def formula_masses(formulas: torch.Tensor) -> torch.Tensor:
    masses = torch.from_numpy(EXACT_MASSES).to(formulas.device)
    return formulas.double() @ masses


@torch.inference_mode()
def pool_masses(directory: Path, device: torch.device) -> np.ndarray:
    codes = np.load(directory / GRAPH_CODES, mmap_mode="r")
    counts = np.load(directory / ATOM_COUNTS)
    hydrogens = np.load(directory / HYDROGENS)
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    heavy = len(EXACT_MASSES) - 1
    found = []
    for start in range(0, len(counts), STRUCTURE_CHUNK):
        end = min(start + STRUCTURE_CHUNK, len(counts))
        piece = torch.from_numpy(
            np.array(codes[offsets[start] : offsets[end]], copy=True)
        )
        elements = piece.to(device).long() // PARENT_CODES
        sizes = torch.from_numpy(counts[start:end].astype(np.int64)).to(device)
        owners = torch.repeat_interleave(
            torch.arange(end - start, device=device), sizes, output_size=len(elements)
        )
        formulas = torch.zeros(end - start, heavy + 1, dtype=torch.int64, device=device)
        formulas[:, 0] = torch.from_numpy(hydrogens[start:end].astype(np.int64)).to(
            device
        )
        formulas[:, 1:] = torch.bincount(
            owners * heavy + elements, minlength=(end - start) * heavy
        ).view(-1, heavy)
        found.append(formula_masses(formulas).cpu().numpy())
    return np.concatenate(found)


class SpectralIndex:
    def __init__(self, memory, ppm: float):
        owners = memory.owners.long()
        rows = torch.nonzero(owners >= 0).squeeze(1)
        order = torch.argsort(owners[rows], stable=True)
        self.rows = rows[order]
        counts = torch.bincount(owners[self.rows], minlength=len(memory.formulas))
        self.starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        masses = formula_masses(memory.formulas).cpu().numpy()
        self.order = np.argsort(masses, kind="stable")
        self.sorted_masses = masses[self.order]
        self.embeddings = memory.embeddings
        self.ppm = ppm

    @torch.inference_mode()
    def lists(self, queries, molecules, masses, listed) -> list[tuple[list, list]]:
        lows, highs = window(self.sorted_masses, masses, self.ppm)
        device = queries.device
        found = []
        for index in range(len(masses)):
            structures = torch.from_numpy(self.order[lows[index] : highs[index]]).to(
                device
            )
            sizes = self.starts[structures + 1] - self.starts[structures]
            keep = sizes > 0
            structures, sizes = structures[keep], sizes[keep]
            if len(structures) == 0:
                found.append(([], []))
                continue
            total = int(sizes.sum())
            segment = torch.repeat_interleave(
                torch.arange(len(structures), device=device), sizes, output_size=total
            )
            offsets = torch.arange(total, device=device) - torch.repeat_interleave(
                sizes.cumsum(0) - sizes, sizes, output_size=total
            )
            rows = self.rows[self.starts[structures][segment] + offsets]
            own = queries[molecules == index]
            if len(own) == 0:
                found.append(([], []))
                continue
            scores = (own @ self.embeddings[rows].float().T).max(dim=0).values
            best = torch.full((len(structures),), -torch.inf, device=device)
            best = best.scatter_reduce(0, segment, scores, "amax")
            top = best.topk(min(listed, len(best)))
            found.append((structures[top.indices].tolist(), top.values.tolist()))
        return found


def merged_top(best, listed, values, candidate_masses, mass, reach, names):
    outside = (candidate_masses.unsqueeze(0) - mass).abs() > reach
    values = values.masked_fill(outside, -torch.inf)
    scores = torch.cat([best[0], values], dim=1)
    ids = torch.cat([best[1], names.unsqueeze(0).expand_as(values)], dim=1)
    kept = scores.topk(min(listed, scores.shape[1]), dim=1)
    return kept.values, ids.gather(1, kept.indices)


def raw_priors(directory: Path, ids: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [resident(directory / name)[ids].astype(np.float64) for name in PRIOR_FILES]
    )


def prior_features(raw: np.ndarray) -> np.ndarray:
    coconut, cids, substances, articles = raw.T
    return np.column_stack(
        [
            coconut,
            np.where(cids > 0, np.log10(np.maximum(cids, 1)), MISSING_CID),
            np.log1p(substances),
            np.log1p(articles),
        ]
    )


def prior_columns(directory: Path, ids: np.ndarray) -> np.ndarray:
    return prior_features(raw_priors(directory, ids))


def pool_formulas(directory: Path, ids: np.ndarray) -> np.ndarray:
    codes = np.load(directory / GRAPH_CODES, mmap_mode="r")
    counts = np.load(directory / ATOM_COUNTS)
    hydrogens = np.load(directory / HYDROGENS, mmap_mode="r")
    starts = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    heavy = len(EXACT_MASSES) - 1
    sizes = counts[ids].astype(np.int64)
    order = np.argsort(ids, kind="stable")
    positions = run_positions(starts[ids[order]], sizes[order])
    elements = np.asarray(codes[positions]).astype(np.int64) // PARENT_CODES
    owners = np.repeat(order, sizes[order])
    found = np.zeros((len(ids), heavy + 1), dtype=np.float32)
    found[:, 0] = np.asarray(hydrogens[ids])
    found[:, 1:] = np.bincount(
        owners * heavy + elements, minlength=len(ids) * heavy
    ).reshape(len(ids), heavy)
    return found


class RetrievalPool:
    def __init__(
        self, directory: Path, retrieval: Path, bits: int, device: torch.device
    ):
        self.directory = directory
        self.extension = retrieval / ROWS
        self.pool_priors = retrieval / POOL_PRIORS
        self.graphs = CompactGraphs(directory, bits)
        self.graphs.gaps = resident(directory / BIT_GAPS)
        self.extra_bits = BitGaps(self.extension, bits)
        self.extra_bits.gaps = resident(self.extension / BIT_GAPS)
        self.extra_formulas = np.load(self.extension / FORMULAS)
        self.extra_rows = pl.read_parquet(
            self.extension / STRUCTURES, columns=["metric_key", "smiles"]
        )
        self.size = len(self.graphs)
        self.masses = np.concatenate(
            [pool_masses(directory, device), np.load(self.extension / MASSES)]
        )

    def joined(self, ids: np.ndarray, graph_part, extra_part) -> np.ndarray:
        inside = ids < self.size
        first = graph_part(ids[inside])
        second = extra_part(ids[~inside] - self.size)
        found = np.empty((len(ids), *first.shape[1:]), dtype=first.dtype)
        found[inside] = first
        found[~inside] = second
        return found

    def fingerprints(self, ids: np.ndarray) -> np.ndarray:
        return self.joined(ids, self.graphs.fingerprints, self.extra_bits.fingerprints)

    def fingerprints_uint8(self, ids: np.ndarray) -> np.ndarray:
        return self.joined(
            ids, self.graphs.fingerprints_uint8, self.extra_bits.fingerprints_uint8
        )

    def formulas(self, ids: np.ndarray) -> np.ndarray:
        return self.joined(
            ids,
            lambda part: pool_formulas(self.directory, part),
            lambda part: self.extra_formulas[part].astype(np.float32),
        )

    def priors(self, ids: np.ndarray) -> np.ndarray:
        return self.joined(
            ids,
            lambda part: raw_priors(self.pool_priors, part),
            lambda part: raw_priors(self.extension, part),
        )

    def names(self, ids: np.ndarray) -> list[tuple[str | None, str | None]]:
        inside = ids < self.size
        graph = iter(graph_names(self.graphs, ids[inside]))
        extra = self.extra_rows[(ids[~inside] - self.size).tolist()]
        rows = iter(zip(extra["smiles"], extra["metric_key"], strict=True))
        return [next(graph) if flag else next(rows) for flag in inside.tolist()]


@dataclass
class Preranker:
    mean: torch.Tensor
    scale: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "Preranker":
        values = json.loads(path.read_text())
        if values["features"] != list(PRERANK_FEATURES):
            raise ValueError(f"{path} was fitted on other features")
        return cls(
            *(
                torch.tensor(values[name], dtype=torch.float32, device=device)
                for name in ("mean", "scale", "weights")
            )
        )

    def scores(self, unit, log_odds, log_rest, bits, masses, mass, priors):
        on = bits.sum(dim=1)
        cosine = (unit @ bits.T) / on.sqrt().clamp(min=1e-9)
        bernoulli = log_odds @ bits.T + log_rest
        error = ((masses.unsqueeze(0) - mass).abs() / mass * 1e6).float()
        columns = [cosine, bernoulli, error] + [
            column.unsqueeze(0).expand_as(cosine) for column in priors.T
        ]
        stacked = torch.stack(columns, dim=-1)
        return ((stacked - self.mean) / self.scale) @ self.weights


class PoolIndex:
    def __init__(
        self,
        pool: RetrievalPool,
        ppm: float,
        preranker: Preranker,
        labelled_priors: Path,
    ):
        self.pool = pool
        self.masses = pool.masses
        self.order = np.argsort(self.masses, kind="stable")
        self.sorted_masses = self.masses[self.order]
        self.ppm = ppm
        self.preranker = preranker
        self.labelled_priors = labelled_priors

    @torch.inference_mode()
    def lists(self, memory, probabilities, masses, listed) -> list[tuple[list, list]]:
        device = probabilities.device
        probabilities = probabilities.float().clamp(EPSILON, 1 - EPSILON)
        unit = probabilities / probabilities.norm(dim=1, keepdim=True)
        log_odds = probabilities.log() - (1 - probabilities).log()
        log_rest = (1 - probabilities).log().sum(dim=1, keepdim=True)
        labelled_masses = formula_masses(memory.formulas).cpu().numpy()
        labelled_order = np.argsort(labelled_masses, kind="stable")
        pool_lows, pool_highs = window(self.sorted_masses, masses, self.ppm)
        own_lows, own_highs = window(labelled_masses[labelled_order], masses, self.ppm)
        found = [None] * len(masses)
        batches = np.argsort(masses, kind="stable")
        for start in range(0, len(batches), MOLECULE_BATCH):
            chosen = batches[start : start + MOLECULE_BATCH]
            mass = torch.from_numpy(masses[chosen]).to(device).unsqueeze(1)
            reach = mass * self.ppm * 1e-6
            best = (
                torch.full((len(chosen), 0), -torch.inf, device=device),
                torch.zeros((len(chosen), 0), dtype=torch.int64, device=device),
            )
            sources = (
                (
                    labelled_order,
                    own_lows,
                    own_highs,
                    lambda ids: memory.unpack(torch.from_numpy(ids).to(device)),
                    labelled_masses,
                    lambda ids: prior_columns(self.labelled_priors, ids),
                    1,
                ),
                (
                    self.order,
                    pool_lows,
                    pool_highs,
                    lambda ids: torch.from_numpy(self.pool.fingerprints(ids)).to(
                        device
                    ),
                    self.masses,
                    lambda ids: prior_features(self.pool.priors(ids)),
                    -1,
                ),
            )
            for order, lows, highs, decode, source_masses, prior_of, sign in sources:
                ids_all = np.unique(
                    np.concatenate([order[lows[item] : highs[item]] for item in chosen])
                )
                for first in range(0, len(ids_all), CANDIDATE_CHUNK):
                    ids = ids_all[first : first + CANDIDATE_CHUNK]
                    candidate_masses = torch.from_numpy(source_masses[ids]).to(device)
                    priors = torch.from_numpy(prior_of(ids)).float().to(device)
                    values = self.preranker.scores(
                        unit[chosen],
                        log_odds[chosen],
                        log_rest[chosen],
                        decode(ids).float(),
                        candidate_masses,
                        mass,
                        priors,
                    )
                    names = torch.from_numpy(ids).to(device)
                    best = merged_top(
                        best,
                        listed,
                        values,
                        candidate_masses,
                        mass,
                        reach,
                        names if sign > 0 else -1 - names,
                    )
            for row, item in enumerate(chosen):
                keep = torch.isfinite(best[0][row])
                found[item] = (best[1][row][keep].tolist(), best[0][row][keep].tolist())
        return found


def graph_arrays(
    graphs: CompactGraphs, ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tensors = graphs.tensors(ids)
    return (
        tensors["atoms"].numpy().astype(np.int16),
        tensors["atom_mask"].numpy(),
        tensors["bonds"].numpy().astype(np.int16),
    )


def decoded_chunk(ids: np.ndarray) -> list[tuple[str | None, str | None]]:
    return graph_names_of(graph_arrays(DECODING["graphs"], ids))


def graph_names(graphs: CompactGraphs, ids: np.ndarray) -> list[tuple]:
    unique, inverse = np.unique(ids, return_inverse=True)
    chunks = [
        unique[start : start + GRAPH_CHUNK]
        for start in range(0, len(unique), GRAPH_CHUNK)
    ]
    workers = min(DECODE_WORKERS, len(chunks))
    if workers > 1:
        parts = []
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            for start in range(0, len(chunks), 2 * workers):
                parts.extend(
                    pool.map(
                        graph_names_of,
                        [
                            graph_arrays(graphs, chunk)
                            for chunk in chunks[start : start + 2 * workers]
                        ],
                    )
                )
    else:
        parts = [graph_names_of(graph_arrays(graphs, chunk)) for chunk in chunks]
    names = [item for part in parts for item in part]
    return [names[index] for index in inverse]


def graph_smiles(graphs: CompactGraphs, ids: np.ndarray) -> list[str | None]:
    return [smiles for smiles, _ in graph_names(graphs, ids)]
