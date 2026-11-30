from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.iceberg.model import Iceberg
from enveda_casmi.iceberg.model import predict_spectra as iceberg_spectra
from enveda_casmi.inference.forward_rerank import (
    match_statistics,
    measured_queries,
    merged,
)

ICEBERG_RANGE = (1.0, 376.0)
MERGED_ENERGIES = (20.0, 40.0)
ICEBERG_INSTRUMENTS = ("Orbitrap", "QTOF")
WARMUP = "CC(=O)Nc1ccc(O)cc1"
ICEBERG_ADDUCTS = (
    "[M+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H2O+H]+",
    "[M+NH4]+",
    "[M-2H2O+H]+",
    "[M+CH2O2-H]-",
    "[M-H]-",
    "[M+Cl]-",
    "[M-H2O-H]-",
)
SHARE = 0.5
CONFIDENT = 0.5
DEPTH = 25
GATE = 0.9


class RankedList(NamedTuple):
    smiles: list[str]
    scores: np.ndarray
    vote: np.ndarray | None
    logsumexp: float
    spectral_top: float


def own_energies(energy: float) -> tuple[float, ...]:
    if energy > 0:
        return (float(np.clip(np.round(energy), *ICEBERG_RANGE)),)
    return MERGED_ENERGIES


def combined(
    spectra: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    if len(spectra) == 1:
        return spectra[0]
    return merged(
        np.concatenate([item[0] for item in spectra]),
        np.concatenate([item[1] for item in spectra]),
    )


@dataclass
class RankerIceberg:
    model: Iceberg
    batch: int

    @classmethod
    def load(cls, path: Path, batch: int, device: torch.device) -> "RankerIceberg":
        found = cls(Iceberg.load(path, device), batch)
        rows = [
            (adduct, energy)
            for adduct in ICEBERG_ADDUCTS
            for energy in (*MERGED_ENERGIES, 60.0, 80.0)
        ]
        _, heights = iceberg_spectra(
            found.model,
            [WARMUP] * len(rows),
            [energy for _, energy in rows],
            [adduct for adduct, _ in rows],
            ["QTOF"] * len(rows),
            batch,
        )
        if not (heights > 0).any(axis=1).all():
            raise RuntimeError("ICEBERG warm-up predicted an empty spectrum")
        return found

    def reordered(
        self, data_root: Path, config, ranked: dict[str, RankedList]
    ) -> tuple[dict[str, list[str]], dict]:
        names = [name for name, item in ranked.items() if item.spectral_top < GATE]
        queries = measured_queries(data_root, names, config, ICEBERG_ADDUCTS)
        plans = []
        for name, spectra in zip(names, queries, strict=True):
            texts = ranked[name].smiles
            spectra = [
                (
                    mzs,
                    heights,
                    energy,
                    adduct,
                    instrument if instrument in ICEBERG_INSTRUMENTS else "Orbitrap",
                )
                for mzs, heights, energy, adduct, instrument in spectra
            ]
            if spectra and len(texts) > 1:
                head = texts[:DEPTH]
                plans.append(
                    (name, head, [canonical_smiles(text) for text in head], spectra)
                )
        rows = sorted(
            {
                (text, adduct, instrument, value)
                for _, _, canonical, spectra in plans
                for text in canonical
                if text is not None
                for _, _, energy, adduct, instrument in spectra
                for value in own_energies(energy)
            }
        )
        mzs, heights = iceberg_spectra(
            self.model,
            [text for text, _, _, _ in rows],
            [energy for _, _, _, energy in rows],
            [adduct for _, adduct, _, _ in rows],
            [instrument for _, _, instrument, _ in rows],
            self.batch,
            True,
        )
        predictions = {}
        for index, item in enumerate(rows):
            count = int((heights[index] > 0).sum())
            predictions[item] = (
                mzs[index, :count].astype(np.float64),
                heights[index, :count].astype(np.float64),
            )
        found = {name: item.smiles for name, item in ranked.items()}
        doses = []
        counts = {
            "keys": len(rows),
            "lists": len(ranked),
            "in_scope": len(plans),
            "locked": 0,
            "unscored": 0,
            "top1_changed": 0,
            "positions_changed": 0,
        }
        for name, head, canonical, spectra in plans:
            item = ranked[name]
            logits = np.asarray(item.scores[: len(head)], np.float64)
            vote = (
                logits
                if item.vote is None
                else np.asarray(item.vote[: len(head)], np.float64)
            )
            scored = np.array(
                [
                    text is not None
                    and all(
                        len(predictions[(text, adduct, instrument, value)][0]) > 0
                        for _, _, energy, adduct, instrument in spectra
                        for value in own_energies(energy)
                    )
                    for text in canonical
                ]
            )
            entropy = np.zeros(len(head))
            for position, text in enumerate(canonical):
                if scored[position]:
                    entropy[position] = np.mean(
                        [
                            match_statistics(
                                query_mzs,
                                query_heights,
                                *combined(
                                    [
                                        predictions[(text, adduct, instrument, value)]
                                        for value in own_energies(energy)
                                    ]
                                ),
                            )[0]
                            for query_mzs, query_heights, energy, adduct, instrument in spectra
                        ]
                    )
            standard = np.zeros(len(head))
            spread = 0.0
            if scored.sum() > 1 and entropy[scored].std() > 0:
                values = entropy[scored]
                standard[scored] = (values - values.mean()) / values.std()
                spread = float(vote[scored].std())
            if logits.std() > 0:
                doses.append(float(vote.std() / logits.std()))
            fused = logits + SHARE / (1 - SHARE) * spread * standard
            locked = np.exp(logits[0] - item.logsumexp) >= CONFIDENT
            start = int(locked)
            order = start + np.argsort(-fused[start:], kind="stable")
            reordered = [*head[:start], *(head[index] for index in order)]
            counts["locked"] += int(locked)
            counts["unscored"] += int((~scored).sum())
            counts["top1_changed"] += int(reordered[0] != head[0])
            counts["positions_changed"] += sum(
                a != b for a, b in zip(reordered, head, strict=True)
            )
            found[name] = [*reordered, *found[name][len(head) :]]
        if doses:
            counts["dose_quartiles"] = [
                round(float(value), 4) for value in np.percentile(doses, [25, 50, 75])
            ]
        return found, counts
