import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.spectra import clean_peaks, spectrum_features
from enveda_casmi.evaluation.metrics import MAX_GUESSES, parse_guesses, reciprocal_rank
from enveda_casmi.ranking.cleavage import cleavage_of
from enveda_casmi.ranking.dataset import (
    MAX_SPECTRA,
    SPECTRA,
    assemble,
    collate,
    heavy_signature,
)
from enveda_casmi.ranking.model import CleavageRanker, RankerSettings
from scripts.adhoc.eval_merge import _warm_key_cache

TEAM = Path("outputs/experiments/team-merge")
FORWARD = Path("outputs/experiments/forward-rerank-v2")
BENCHES = {
    "main": (TEAM / "bench-main", TEAM / "s98-bench-main"),
    "ead": (TEAM / "bench-ead-confirm", TEAM / "s98-bench-ead"),
}
UNITS = 5
BASELINES = {
    "iceberg_hybrid": ("iceberg_scores_{}.parquet", "hybrid_spec_ent"),
    "gsegnn": ("gsegnn_scores_{}.parquet", "gs_ent"),
    "metfrag": ("metfrag_scores_{}.parquet", "mf_ent"),
}
LISTS_PER_BATCH = 8
SWAP_FLAG = 0.08


def bench_spectra(test: Path) -> dict[str, dict[str, np.ndarray]]:
    frame = spectrum_features(pl.read_parquet(test))
    mzs, intensities, counts = clean_peaks(frame, SPECTRA)
    arrays = {
        "mzs": mzs,
        "intensities": intensities,
        "precursors": np.nan_to_num(
            frame["precursor_mz"].to_numpy().astype(np.float32)
        ),
        "adducts": frame["adduct_id"].to_numpy().astype(np.int8),
        "energies": frame["energy"].to_numpy().astype(np.float32),
        "spans": frame["energy_span"].to_numpy().astype(np.float32),
    }
    found = {}
    ids = frame["molecule_id"].to_list()
    rows: dict[str, list[int]] = {}
    for row, molecule in enumerate(ids):
        if counts[row] > 0:
            rows.setdefault(molecule, []).append(row)
    for molecule, picked in rows.items():
        picked = np.array(picked[:MAX_SPECTRA])
        part = {name: values[picked] for name, values in arrays.items()}
        width = max(1, int((part["mzs"] > 0).sum(axis=1).max()))
        part["mzs"] = part["mzs"][:, :width]
        part["intensities"] = part["intensities"][:, :width]
        found[molecule] = part
    return found


def s98_logprobs(run: Path) -> dict[str, list[tuple[dict[str, float], float]]]:
    found: dict[str, list[tuple[dict[str, float], float]]] = {}
    for unit in range(UNITS):
        scored = pl.read_parquet(
            run / "scored" / f"scored-{unit}.parquet",
            columns=["molecule_id", "keys", "scores", "logsumexp"],
        )
        for mid, structures, scores, total in scored.iter_rows():
            values = np.asarray(scores, np.float64) - total
            found.setdefault(str(mid), []).append(
                (
                    dict(zip(structures, values.tolist(), strict=True)),
                    float(values.min()),
                )
            )
    return found


def s98_score(units: list[tuple[dict[str, float], float]], key: str | None) -> float:
    return float(np.mean([table.get(key, floor) for table, floor in units]))


def rank_of(scores: np.ndarray, truth: int) -> int:
    value = scores[truth]
    if not np.isfinite(value):
        return len(scores)
    others = np.delete(scores, truth)
    return 1 + int((others > value).sum() + (others == value).sum())


def baseline_value(mapping: dict, mid: str, smiles: str) -> float:
    value = mapping.get((mid, smiles))
    return -np.inf if value is None or not np.isfinite(value) else float(value)


class EvalCleavageRanker(CLISettings):
    model_config = describe(
        "Score S98's bench top-25 lists with a cleavage ranker: within the truth's "
        "same-formula group, top-1 and MRR@25 against S98's own order and the ICEBERG, "
        "GS-EGNN and MetFrag-lite scores, the swapped-spectrum top-1, and the RRF k=0 "
        "fusions -alpha ln(rank) + lambda c and mean S98 unit log-probability + "
        "lambda c, c the cleavage logits centred within every same-formula group of "
        "the top 25 (lambda grid fixed before reading Gate 4; lambda 0 of the rank "
        "family reproduces S98)"
    )

    weights: Path = Field(description="cleavage-ranker.pt")
    output: Path = Field(description="Report JSON")
    alpha: float = Field(default=1.0, gt=0, description="Weight of -ln(S98 rank)")
    lambdas: tuple[float, ...] = Field(
        default=(0.25, 0.5, 1.0, 2.0), description="Centred cleavage logit weights"
    )

    def model(self, device: torch.device) -> CleavageRanker:
        saved = torch.load(self.weights, map_location="cpu", weights_only=False)
        options = RankerSettings.model_validate(saved["settings"]["model"])
        model = CleavageRanker(options, pretrained=False)
        model.load_state_dict(saved["state_dict"])
        return model.to(device).eval()

    def score_lists(self, model, lists: list[tuple], device) -> list[np.ndarray]:
        found = []
        for start in range(0, len(lists), LISTS_PER_BATCH):
            chunk = lists[start : start + LISTS_PER_BATCH]
            generator = np.random.default_rng(0)
            items = [
                assemble(cleavages, spectra, 0, False, generator)
                for cleavages, spectra in chunk
            ]
            batch = {
                name: value.to(device) if torch.is_tensor(value) else value
                for name, value in collate(items).items()
            }
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(batch)
            for row, (cleavages, _) in enumerate(chunk):
                found.append(logits[row, : len(cleavages)].float().cpu().numpy())
        return found

    def bench(self, name: str, model, device) -> dict:
        folder, run = BENCHES[name]
        submission = run / "submission-s98.csv"
        logprobs = s98_logprobs(run)
        meta = pl.read_parquet(folder / "metadata.parquet")
        spectra = bench_spectra(folder / "test.parquet")
        guesses = {
            str(mid): parse_guesses(smiles or "")[:MAX_GUESSES]
            for mid, smiles in pl.read_csv(
                submission, schema_overrides={"molecule_id": pl.String}
            ).iter_rows()
        }
        keys: dict[str, str | None] = {}
        _warm_key_cache(
            {s for items in guesses.values() for s in items} | set(meta["smiles"]),
            keys,
        )
        cleavages: dict[str, object] = {}

        def cleavage(smiles: str):
            if smiles not in cleavages:
                cleavages[smiles] = cleavage_of(smiles)
            return cleavages[smiles]

        order = meta["molecule_id"].to_list()
        groups, lists, owners = [], [], []
        for place, row in enumerate(meta.iter_rows(named=True)):
            mid = str(row["molecule_id"])
            if mid not in spectra:
                continue
            swapped_id = order[(place + 1) % len(order)]
            members: dict[tuple, list[int]] = {}
            for seat, smiles in enumerate(guesses.get(mid, [])):
                found = cleavage(smiles)
                if found is not None:
                    members.setdefault(heavy_signature(found.graph), []).append(seat)
            for seats in members.values():
                if len(seats) < 2:
                    continue
                group = [cleavage(guesses[mid][s]) for s in seats]
                groups.append((mid, seats))
                lists.append((group, spectra[mid]))
                owners.append(("real", len(groups) - 1))
                if swapped_id in spectra:
                    lists.append((group, spectra[swapped_id]))
                    owners.append(("swapped", len(groups) - 1))
        scored = self.score_lists(model, lists, device)
        real = [None] * len(groups)
        swapped = [None] * len(groups)
        for (kind, group), values in zip(owners, scored, strict=True):
            (real if kind == "real" else swapped)[group] = values
        baselines = {
            label: pl.read_parquet(FORWARD / pattern.format(name)).select(
                "molecule_id", "smiles", column
            )
            for label, (pattern, column) in BASELINES.items()
        }
        baseline_maps = {
            label: {
                (str(mid), smiles): value for mid, smiles, value in frame.iter_rows()
            }
            for label, frame in baselines.items()
        }
        rows = []
        truth_keys = {
            str(r["molecule_id"]): r.get("metric_key_rdkit26") or keys.get(r["smiles"])
            for r in meta.iter_rows(named=True)
        }
        for index, (mid, seats) in enumerate(groups):
            seat_keys = [keys.get(guesses[mid][s]) for s in seats]
            answer = truth_keys[mid]
            if answer not in seat_keys:
                continue
            truth = seat_keys.index(answer)
            size = len(seats)
            record = {"molecule_id": mid, "size": size}
            systems = {
                "cleavage": real[index],
                "s98": -np.arange(size, dtype=np.float64),
                **{
                    label: np.array(
                        [baseline_value(mapping, mid, guesses[mid][s]) for s in seats]
                    )
                    for label, mapping in baseline_maps.items()
                },
            }
            for label, scores in systems.items():
                rank = rank_of(np.asarray(scores, np.float64), truth)
                record[f"{label}_top1"] = float(rank == 1)
                record[f"{label}_rr"] = 1.0 / rank
            if swapped[index] is not None:
                rank = rank_of(swapped[index].astype(np.float64), truth)
                record["swapped_top1"] = float(rank == 1)
            rows.append(record)
        within = meta.select(
            pl.col("molecule_id").cast(pl.String),
            "true_zero_leak",
            "coconut",
            "stratum",
        ).join(pl.DataFrame(rows), on="molecule_id")
        fusion = self.fusion(meta, guesses, keys, truth_keys, groups, real, logprobs)
        return {"within_group": self.within_report(within), "fusion": fusion}

    def within_report(self, frame: pl.DataFrame) -> dict:
        slices = {
            "all": frame,
            "true_zero_leak": frame.filter(pl.col("true_zero_leak")),
            "true_zero_leak_coconut": frame.filter(
                pl.col("true_zero_leak") & pl.col("coconut")
            ),
        }
        report = {}
        for label, part in slices.items():
            if part.height == 0:
                continue
            entry = {
                "molecules": part.height,
                "chance_top1": float((1 / part["size"]).mean()),
            }
            for column in part.columns:
                if column.endswith(("_top1", "_rr")):
                    entry[column] = float(part[column].drop_nulls().mean())
            entry["swapped_flag"] = entry.get("swapped_top1", 0.0) > SWAP_FLAG
            report[label] = entry
        return report

    def fusion(self, meta, guesses, keys, truth_keys, groups, real, logprobs) -> dict:
        by_molecule: dict[str, list[tuple[list[int], np.ndarray]]] = {}
        for (mid, seats), values in zip(groups, real, strict=True):
            by_molecule.setdefault(mid, []).append((seats, values))
        strata = meta.select(
            pl.col("molecule_id").cast(pl.String),
            "true_zero_leak",
            "coconut",
            "stratum",
        )
        results = {}
        for family, weight in [
            (family, weight)
            for family in ("rank", "logprob")
            for weight in (0.0, *self.lambdas)
        ]:
            rr = []
            for mid in strata["molecule_id"].to_list():
                listed = list(guesses.get(mid, []))
                reordered = list(listed)
                for seats, values in by_molecule.get(mid, []):
                    centred = values.astype(np.float64) - values.mean()
                    if family == "rank":
                        base = -self.alpha * np.log(np.array(seats) + 1.0)
                    else:
                        base = np.array(
                            [
                                s98_score(logprobs[mid], keys.get(listed[s]))
                                for s in seats
                            ]
                        )
                    fused = base + weight * centred
                    order = np.argsort(-fused, kind="stable")
                    for seat, chosen in zip(seats, order.tolist(), strict=True):
                        reordered[seat] = listed[seats[chosen]]
                rr.append(
                    reciprocal_rank([keys.get(s) for s in reordered], truth_keys[mid])
                )
            frame = strata.with_columns(rr=pl.Series(rr))
            results[f"{family}_lambda_{weight}"] = {
                "all": float(frame["rr"].mean()),
                "true_zero_leak": float(
                    frame.filter(pl.col("true_zero_leak"))["rr"].mean()
                ),
                "true_zero_leak_coconut": float(
                    frame.filter(pl.col("true_zero_leak") & pl.col("coconut"))[
                        "rr"
                    ].mean()
                ),
                "class1": float(
                    frame.filter(pl.col("stratum").str.starts_with("class1"))[
                        "rr"
                    ].mean()
                ),
                "molecules": frame.height,
            }
        return results

    def cli_cmd(self) -> None:
        device = torch.device("cuda")
        model = self.model(device)
        report = {
            "weights": str(self.weights),
            "alpha": self.alpha,
            "lambdas": list(self.lambdas),
            **{name: self.bench(name, model, device) for name in BENCHES},
        }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    CliApp.run(EvalCleavageRanker)
