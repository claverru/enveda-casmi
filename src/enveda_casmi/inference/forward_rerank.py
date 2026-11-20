import json
import multiprocessing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from enveda_casmi.data.spectra import PEAK_COLUMNS, clean_peaks, spectrum_features
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.training import (
    ConditionedGlacier,
    instrument_class,
    predict_conditioned,
)
from enveda_casmi.iceberg.model import Iceberg
from enveda_casmi.iceberg.model import predict_spectra as iceberg_spectra
from enveda_casmi.inference.challenge import GUESSES, RankOneJudge, challenged_list
from enveda_casmi.inference.formula_pool import PRIOR_TERMS, FormulaPool, smiles_key
from enveda_casmi.inference.mist_features import MistFeatures
from enveda_casmi.inference.ranking import FEATURES

TOLERANCE = 0.01
DECIMALS = 4
STRONG = 16
WEIGHTS = "glacier.pt"
SETTINGS = "rerank.json"
JUDGE = "judge.json"
FLAG_NAMES = ("spectral", "spectral_cosine", "coconut")
FEATURE_WORKERS = 4
CHUNK = 65536
STATISTICS = (
    "entropy",
    "cosine",
    "predicted_matched",
    "measured_explained",
    "strong_absent",
)
EMPTY = (0.0, 0.0, 0.0, 0.0, 1.0)
MIST_NAMES = ("mist_cosine", "blend_cosine")
MEMBERS = "members.parquet"
DATABASE_NAMES = ("chebi", "pubchemlite", "annotations")
ABSENT = (0.0, 0.0, 0.0)
SHARD = 100_000
ICEBERG_WEIGHTS = "iceberg.pt"
ICEBERG_ADDUCT = "[M+H]+"
ICEBERG_INSTRUMENTS = ("Orbitrap", "QTOF")
WARMUP = "CC(=O)Nc1ccc(O)cc1"


def weighted(values: np.ndarray) -> np.ndarray:
    total = values.sum()
    if total <= 0:
        return values
    share = values / total
    kept = share[share > 0]
    entropy = -(kept * np.log(kept)).sum()
    if entropy < 3:
        share = share ** (0.25 + 0.25 * entropy)
        share = share / share.sum()
    return share


def nearest_hits(
    sorted_mzs: np.ndarray, mzs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    grid = np.append(sorted_mzs, np.inf)
    place = np.searchsorted(grid, mzs).clip(1, len(grid) - 1)
    near = np.where(
        np.abs(mzs - grid[place - 1]) <= np.abs(mzs - grid[place]), place - 1, place
    )
    return near, np.abs(mzs - grid[near]) <= TOLERANCE


def match_statistics(
    query_mzs: np.ndarray,
    query_heights: np.ndarray,
    mzs: np.ndarray,
    heights: np.ndarray,
) -> tuple[float, ...]:
    if not len(query_mzs) or not len(mzs):
        return EMPTY
    near, hit = nearest_hits(query_mzs, mzs)
    matched = np.bincount(near[hit], weights=heights[hit], minlength=len(query_mzs) + 1)
    matched = matched[:-1]
    rest = heights[~hit]
    norm = np.sqrt((query_heights**2).sum() * ((matched**2).sum() + (rest**2).sum()))
    cosine = float((query_heights * matched).sum() / norm) if norm > 0 else 0.0
    left = weighted(query_heights)
    right = weighted(np.concatenate([matched, rest]))[: len(matched)]
    both = (left > 0) & (right > 0)
    left, right = left[both], right[both]
    total = left + right
    entropy = float(
        (total * np.log2(total) - left * np.log2(left) - right * np.log2(right)).sum()
        / 2
    )
    predicted_matched = float(heights[hit].sum() / max(heights.sum(), 1e-12))
    _, explained = nearest_hits(np.sort(mzs), query_mzs)
    measured_explained = float(
        query_heights[explained].sum() / max(query_heights.sum(), 1e-12)
    )
    strong_absent = float((~hit[np.argsort(-heights)[:STRONG]]).mean())
    return entropy, cosine, predicted_matched, measured_explained, strong_absent


def entropy_similarity(
    query_mzs: np.ndarray,
    query_heights: np.ndarray,
    mzs: np.ndarray,
    heights: np.ndarray,
) -> float:
    return match_statistics(query_mzs, query_heights, mzs, heights)[0]


def merged(mzs: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kept = heights > 0
    keys, inverse = np.unique(np.round(mzs[kept], DECIMALS), return_inverse=True)
    return keys, np.bincount(inverse, weights=heights[kept], minlength=len(keys))


def query_spectrum(
    mzs: np.ndarray, heights: np.ndarray, energy: float, adduct: str, instrument: str
) -> tuple:
    order = np.argsort(mzs)
    return (
        mzs[order].astype(np.float64),
        heights[order].astype(np.float64),
        float(energy),
        adduct,
        instrument,
    )


def measured_queries(
    data_root: Path, molecule_ids: list[str], config, adducts: tuple[str, ...]
) -> list[list[tuple]]:
    rows = spectrum_features(
        pl.read_parquet(
            data_root / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
        ).filter(pl.col("adduct").is_in(adducts))
    )
    mzs, heights, counts = clean_peaks(rows, config.spectra)
    found = {name: [] for name in molecule_ids}
    for index, (name, energy, adduct, instrument, timstof) in enumerate(
        zip(
            rows["molecule_id"],
            rows["energy"],
            rows["adduct"],
            rows["instrument_type"],
            rows["timstof"],
            strict=True,
        )
    ):
        if counts[index] and name in found:
            found[name].append(
                query_spectrum(
                    mzs[index, : counts[index]],
                    heights[index, : counts[index]],
                    energy,
                    adduct,
                    instrument_class(instrument, bool(timstof)),
                )
            )
    return [found[name] for name in molecule_ids]


def predicted_spectra(
    model: ConditionedGlacier,
    requests: list[tuple[str, str, str]],
    energies: tuple[float, ...],
    batch: int,
    device: torch.device,
    workers: int = FEATURE_WORKERS,
    progress: bool = False,
) -> dict[tuple[str, str, str], list[tuple[np.ndarray, np.ndarray]]]:
    order = sorted(set(requests))
    texts = sorted({text for text, _, _ in order})
    found = {}
    bar = tqdm(total=len(order), desc="glacier", disable=not progress)
    for start in range(0, len(texts), CHUNK):
        chunk = set(texts[start : start + CHUNK])
        part = [item for item in order if item[0] in chunk]
        rows = [(*item, energy) for item in part for energy in energies]
        mzs, heights = predict_conditioned(
            model,
            [text for text, _, _, _ in rows],
            [energy for _, _, _, energy in rows],
            [adduct for _, adduct, _, _ in rows],
            [instrument for _, _, instrument, _ in rows],
            batch,
            device,
            workers=workers,
        )
        for position, item in enumerate(part):
            spectra = []
            for offset in range(len(energies)):
                index = position * len(energies) + offset
                count = int((heights[index] > 0).sum())
                spectra.append(
                    (
                        mzs[index, :count].astype(np.float64),
                        heights[index, :count].astype(np.float64),
                    )
                )
            found[item] = spectra
        bar.update(len(part))
    bar.close()
    return found


def candidate_statistics(
    queries: list[tuple], predictions: dict, canonical: str, grid: np.ndarray
) -> np.ndarray:
    total = np.zeros(len(STATISTICS))
    for query_mzs, query_heights, energy, adduct, instrument in queries:
        spectra = predictions[(canonical, adduct, instrument)]
        if energy > 0:
            chosen = spectra[int(np.abs(grid - energy).argmin())]
        else:
            chosen = merged(
                np.concatenate([item[0] for item in spectra]),
                np.concatenate([item[1] for item in spectra]),
            )
        total += match_statistics(query_mzs, query_heights, *chosen)
    return total / len(queries)


def canonical_map(texts: list[str], workers: int) -> dict[str, str | None]:
    if workers > 1 and len(texts) > CHUNK:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            found = pool.map(canonical_smiles, texts, chunksize=512)
    else:
        found = [canonical_smiles(text) for text in texts]
    return dict(zip(texts, found, strict=True))


@dataclass
class DatabaseMembers:
    values: dict[str, tuple[float, float, float]]

    @classmethod
    def load(cls, path: Path) -> "DatabaseMembers":
        frame = pl.read_parquet(path, columns=["metric_key", *DATABASE_NAMES])
        return cls({key: tuple(rest) for key, *rest in frame.iter_rows()})

    def columns(self, keys: list[str]) -> np.ndarray:
        return np.array([self.values.get(key, ABSENT) for key in keys])


@dataclass
class IcebergChannel:
    model: Iceberg
    share: float
    confident: float
    energies: tuple[float, ...]
    depth: int
    batch: int

    @classmethod
    def load(
        cls, directory: Path, settings: dict, device: torch.device
    ) -> "IcebergChannel":
        found = cls(
            Iceberg.load(directory / ICEBERG_WEIGHTS, device),
            settings["iceberg_share"],
            settings["iceberg_confident"],
            tuple(settings["energies"]),
            settings["depth"],
            settings["iceberg_batch"],
        )
        _, heights = iceberg_spectra(
            found.model,
            [WARMUP] * len(found.energies),
            list(found.energies),
            [ICEBERG_ADDUCT] * len(found.energies),
            ["QTOF"] * len(found.energies),
            found.batch,
        )
        if not (heights > 0).any(axis=1).all():
            raise RuntimeError("ICEBERG warm-up predicted an empty spectrum")
        return found

    def reordered(
        self,
        lists: list[tuple[int, list[str], np.ndarray, float]],
        queries: list[list[tuple]],
        found: list[list[str]],
        progress: bool = False,
    ) -> None:
        plans = []
        for molecule, texts, scores, entropy_weight in lists:
            spectra = [
                (
                    query_mzs,
                    query_heights,
                    energy,
                    instrument if instrument in ICEBERG_INSTRUMENTS else "Orbitrap",
                )
                for query_mzs, query_heights, energy, adduct, instrument in queries[
                    molecule
                ]
                if adduct == ICEBERG_ADDUCT
            ]
            if spectra:
                head = texts[: self.depth]
                plans.append(
                    (
                        molecule,
                        head,
                        [canonical_smiles(text) for text in head],
                        scores[: len(head)],
                        scores,
                        entropy_weight,
                        spectra,
                    )
                )
        requests = sorted(
            {
                (text, instrument)
                for _, _, canonical, _, _, _, spectra in plans
                for text in canonical
                if text is not None
                for _, _, _, instrument in spectra
            }
        )
        rows = [
            (text, instrument, energy)
            for text, instrument in requests
            for energy in self.energies
        ]
        mzs, heights = iceberg_spectra(
            self.model,
            [text for text, _, _ in rows],
            [energy for _, _, energy in rows],
            [ICEBERG_ADDUCT] * len(rows),
            [instrument for _, instrument, _ in rows],
            self.batch,
            progress,
        )
        predictions = {}
        for index, (text, instrument, _) in enumerate(rows):
            count = int((heights[index] > 0).sum())
            predictions.setdefault((text, instrument), []).append(
                (
                    mzs[index, :count].astype(np.float64),
                    heights[index, :count].astype(np.float64),
                )
            )
        grid = np.array(self.energies)
        for (
            molecule,
            head,
            canonical,
            head_scores,
            scores,
            entropy_weight,
            spectra,
        ) in plans:
            similarity = np.zeros(len(head))
            for position, text in enumerate(canonical):
                if text is None:
                    continue
                total = 0.0
                for query_mzs, query_heights, energy, instrument in spectra:
                    predicted = predictions[(text, instrument)]
                    if energy > 0:
                        chosen = predicted[int(np.abs(grid - energy).argmin())]
                    else:
                        chosen = merged(
                            np.concatenate([item[0] for item in predicted]),
                            np.concatenate([item[1] for item in predicted]),
                        )
                    total += entropy_similarity(query_mzs, query_heights, *chosen)
                similarity[position] = total / len(spectra)
            fused = head_scores + self.share * entropy_weight * similarity
            pinned = 1.0 / np.exp(scores - scores[0]).sum() >= self.confident
            start = int(pinned)
            order = start + np.argsort(-fused[start:], kind="stable")
            found[molecule] = [
                *head[:start],
                *(head[index] for index in order),
                *found[molecule][len(head) :],
            ]


def candidate_flags(row: np.ndarray) -> tuple[float, float, float]:
    return (
        float(row[FEATURES.index("in_spectral")]),
        float(row[FEATURES.index("spectral_cosine")]),
        float(row[FEATURES.index("coconut")] > 0),
    )


@dataclass
class ForwardReranker:
    model: ConditionedGlacier
    mist: MistFeatures
    iceberg: IcebergChannel
    formulas: FormulaPool
    databases: DatabaseMembers
    depth: int
    weights: dict[str, float]
    union_weights: dict[str, float]
    gate: float
    adducts: tuple[str, ...]
    mist_adducts: tuple[str, ...]
    mist_spectra: int
    energies: tuple[float, ...]
    batch: int
    device: torch.device
    judge: RankOneJudge

    @classmethod
    def load(
        cls,
        directory: Path,
        device: torch.device,
        bundle: Path,
        names_dir: Path,
        retrieval_dir: Path,
    ) -> "ForwardReranker":
        settings = json.loads((directory / SETTINGS).read_text())
        return cls(
            ConditionedGlacier.load(directory / WEIGHTS, device),
            MistFeatures.load(directory, settings["mist_batch"], device),
            IcebergChannel.load(directory, settings, device),
            FormulaPool.load(
                bundle, directory, names_dir, retrieval_dir, settings["cap"]
            ),
            DatabaseMembers.load(directory / MEMBERS),
            settings["depth"],
            settings["weights"],
            settings["union_weights"],
            settings["gate"],
            tuple(settings["adducts"]),
            tuple(settings["mist_adducts"]),
            settings["mist_spectra"],
            tuple(settings["energies"]),
            settings["batch"],
            device,
            RankOneJudge.load(directory / JUDGE),
        )

    def reranks(self, features: np.ndarray) -> bool:
        return bool(len(features)) and (
            features[0, FEATURES.index("spectral_top")] < self.gate
        )

    def statistics(
        self,
        shortlists: list[list[str]],
        queries: list[list[tuple]],
        workers: int = FEATURE_WORKERS,
        progress: bool = False,
    ) -> list[np.ndarray]:
        texts = canonical_map(
            sorted(
                {
                    text
                    for shortlist, spectra in zip(shortlists, queries, strict=True)
                    if spectra
                    for text in shortlist
                }
            ),
            workers,
        )
        requests = [
            (texts[text], query[3], query[4])
            for shortlist, spectra in zip(shortlists, queries, strict=True)
            for text in shortlist
            if spectra and texts[text] is not None
            for query in spectra
        ]
        predictions = predicted_spectra(
            self.model,
            requests,
            self.energies,
            self.batch,
            self.device,
            workers,
            progress,
        )
        grid = np.array(self.energies)
        found = []
        for shortlist, spectra in zip(shortlists, queries, strict=True):
            values = np.tile(np.array(EMPTY), (len(shortlist), 1))
            for position, text in enumerate(shortlist):
                if spectra and texts[text] is not None:
                    values[position] = candidate_statistics(
                        spectra, predictions, texts[text], grid
                    )
            found.append(values)
        return found

    def fused(self, scores: np.ndarray, statistics: np.ndarray) -> np.ndarray:
        return self.weights["score"] * scores + statistics @ np.array(
            [self.weights[name] for name in STATISTICS]
        )

    def unions(
        self,
        plans: list[tuple],
        members: dict[int, list[tuple[str, str, float, float]]],
    ) -> list[tuple]:
        found = []
        for keys, values, features, head, smiles, formula in plans:
            places = {key: index for index, key in enumerate(keys)}
            listed = {keys[index] for index in head}
            extra = []
            for text, key, prior, coconut in members.get(formula, []):
                if key not in listed:
                    listed.add(key)
                    extra.append((text, key, prior, coconut))
            scores = np.concatenate(
                [
                    values[head],
                    [
                        values[places[key]] if key in places else np.nan
                        for _, key, _, _ in extra
                    ],
                ]
            )
            unscored = np.isnan(scores)
            scores[unscored] = scores[~unscored].min()
            terms = features[head][:, [FEATURES.index(name) for name in PRIOR_TERMS]]
            priors = np.concatenate(
                [self.formulas.prior(terms), [prior for _, _, prior, _ in extra]]
            )
            flags = np.array(
                [
                    *(candidate_flags(features[index]) for index in head),
                    *(
                        candidate_flags(features[places[key]])
                        if key in places
                        else (0.0, 0.0, coconut)
                        for _, key, _, coconut in extra
                    ),
                ]
            )
            found.append(
                (
                    [*smiles, *(text for text, _, _, _ in extra)],
                    [
                        *(keys[index] for index in head),
                        *(key for _, key, _, _ in extra),
                    ],
                    np.column_stack([scores, unscored.astype(np.float64), priors]),
                    flags,
                )
            )
        return found

    def challenged(
        self,
        order: np.ndarray,
        values: np.ndarray,
        columns: dict[str, np.ndarray],
        flags: np.ndarray,
        texts: list[str],
        head: int,
        formula: int,
        features: np.ndarray,
    ) -> np.ndarray:
        formulas = np.full(len(texts), formula, dtype=np.int64)
        for index in order[:GUESSES]:
            if index < head:
                formulas[index] = smiles_key(texts[index])
        return challenged_list(
            self.judge,
            order,
            values,
            columns | dict(zip(FLAG_NAMES, flags.T, strict=True)),
            formulas,
            float(features[0, FEATURES.index("spectral_top")]),
        )

    def reordered(
        self,
        scores: list[np.ndarray],
        tables: list[tuple[list[str], np.ndarray]],
        smiles: list[list[str]],
        chosen: list[bool],
        queries: list[list[tuple]],
        probabilities: list[np.ndarray],
        spectra: list[list[tuple]],
        progress: bool = False,
    ) -> list[list[str]]:
        orders = [np.argsort(-values, kind="stable") for values in scores]
        heads = [order[: self.depth] for order in orders]
        queries = [
            measured if flag else []
            for measured, flag in zip(queries, chosen, strict=True)
        ]
        heads_smiles = [
            [texts[index] for index in head]
            for texts, head in zip(smiles, heads, strict=True)
        ]
        statistics = self.statistics(heads_smiles, queries, progress=progress)
        found = [
            [texts[index] for index in order]
            for texts, order in zip(smiles, orders, strict=True)
        ]
        plans, fused_lists = [], []
        for molecule, (values, head, close, measured) in enumerate(
            zip(scores, heads, statistics, queries, strict=True)
        ):
            if not measured:
                continue
            local = np.argsort(-self.fused(values[head], close), kind="stable")
            formula = smiles_key(heads_smiles[molecule][local[0]])
            if formula < 0:
                found[molecule] = [
                    *(heads_smiles[molecule][index] for index in local),
                    *found[molecule][self.depth :],
                ]
                fused_lists.append(
                    (
                        molecule,
                        found[molecule],
                        self.fused(values[head], close)[local],
                        self.weights["entropy"],
                    )
                )
                continue
            plans.append((molecule, formula))
        if not plans:
            self.iceberg.reordered(fused_lists, queries, found, progress)
            return found
        members = self.formulas.members(np.array([formula for _, formula in plans]))
        shards, current, size = [], [], 0
        for molecule, formula in plans:
            current.append((molecule, formula))
            size += len(members[formula]) * len(queries[molecule])
            if size >= SHARD:
                shards.append(current)
                current, size = [], 0
        if current:
            shards.append(current)
        names = (
            "score",
            "unscored",
            "prior",
            *STATISTICS,
            *MIST_NAMES,
            *DATABASE_NAMES,
        )
        weights = np.array([self.union_weights[name] for name in names])
        for shard in tqdm(shards, desc="union shards", disable=not progress):
            built = self.unions(
                [
                    (
                        tables[molecule][0],
                        scores[molecule],
                        tables[molecule][1],
                        heads[molecule],
                        heads_smiles[molecule],
                        formula,
                    )
                    for molecule, formula in shard
                ],
                members,
            )
            extra = self.statistics(
                [
                    texts[len(heads[molecule]) :]
                    for (molecule, _), (texts, *_) in zip(shard, built, strict=True)
                ],
                [queries[molecule] for molecule, _ in shard],
                progress=progress,
            )
            mist = self.mist.features(
                [probabilities[molecule] for molecule, _ in shard],
                [spectra[molecule] for molecule, _ in shard],
                [texts for texts, *_ in built],
                FEATURE_WORKERS,
            )
            for (molecule, formula), (texts, keys, columns, flags), more, close in zip(
                shard, built, extra, mist, strict=True
            ):
                inputs = np.column_stack(
                    [
                        columns,
                        np.concatenate([statistics[molecule], more]),
                        close,
                        self.databases.columns(keys),
                    ]
                )
                union_scores = inputs @ weights
                order = self.challenged(
                    np.argsort(-union_scores, kind="stable"),
                    union_scores,
                    dict(zip(names, inputs.T, strict=True)),
                    flags,
                    texts,
                    len(heads[molecule]),
                    formula,
                    tables[molecule][1],
                )
                listed = set(keys)
                found[molecule] = [
                    *(texts[index] for index in order),
                    *(
                        smiles[molecule][index]
                        for index in orders[molecule][self.depth :]
                        if tables[molecule][0][index] not in listed
                    ),
                ]
                fused_lists.append(
                    (
                        molecule,
                        found[molecule],
                        union_scores[order],
                        self.union_weights["entropy"],
                    )
                )
        self.iceberg.reordered(fused_lists, queries, found, progress)
        return found
