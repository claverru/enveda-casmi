import json
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from scipy.stats import spearmanr

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.spectra import clean_peaks, spectrum_features
from enveda_casmi.evaluation.metrics import MAX_GUESSES, parse_guesses, reciprocal_rank
from enveda_casmi.ranking.cleavage import cleavage_of
from enveda_casmi.ranking.dataset import (
    KEY_LENGTH,
    LIST_SIZE,
    MAX_SPECTRA,
    NO_RANK,
    SPECTRA,
    VALIDATION_ROOT,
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
FOLD0_READ = Path(
    "outputs/experiments/one-model-ranker/reads/angle-b/s94-fp055.parquet"
)
FOLD0_SUITES = {
    "fold0_class2": (1, False, "zero_lib_class2"),
    "fold0_class3_deriv": (2, True, "zero_lib_class3"),
}
UNITS = 5
BASELINES = {
    "iceberg_hybrid": ("iceberg_scores_{}.parquet", "hybrid_spec_ent"),
    "gsegnn": ("gsegnn_scores_{}.parquet", "gs_ent"),
    "metfrag": ("metfrag_scores_{}.parquet", "mf_ent"),
}
MODES = ("real", "swapped", "blind", "blind_no_molecule")
LISTS_PER_BATCH = 8
SWAP_FLAG = 0.08
GO_TOP1 = {"main": 0.30, "ead": 0.28}
ICEBERG_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0)
SCALINGS = ("centred", "zscore")
SLICES = (
    "all",
    "true_zero_leak",
    "true_zero_leak_coconut",
    "class1",
    "class2",
    "class3",
)


def bench_spectra(
    test: Path, molecules: list[str] | None = None
) -> dict[str, dict[str, np.ndarray]]:
    frame = pl.scan_parquet(test)
    if molecules is not None:
        frame = frame.filter(pl.col("molecule_id").cast(pl.String).is_in(molecules))
    frame = spectrum_features(
        frame.collect().with_columns(pl.col("molecule_id").cast(pl.String))
    )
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


def blind(spectra: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    empty = np.zeros((len(spectra["precursors"]), 1), np.float32)
    return spectra | {"mzs": empty, "intensities": empty}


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


def centred(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(len(values))
    return np.where(finite, values - values[finite].mean(), 0.0)


def scaled(values: np.ndarray, scaling: str) -> np.ndarray:
    found = centred(values)
    if scaling == "centred":
        return found
    spread = found.std()
    return found / spread if spread > 0 else np.zeros(len(found))


def slice_masks(frame: pl.DataFrame) -> dict[str, pl.Expr]:
    return {
        "all": pl.lit(True),
        "true_zero_leak": pl.col("true_zero_leak"),
        "true_zero_leak_coconut": pl.col("true_zero_leak") & pl.col("coconut"),
        "class1": pl.col("stratum").str.starts_with("class1"),
        "class2": pl.col("stratum") == "zero_lib_class2",
        "class3": pl.col("stratum") == "zero_lib_class3",
    }


class EvalCleavageRanker(CLISettings):
    model_config = describe(
        "Score S98's bench top-25 lists (bench-main, Gate 4) and S94's fold-0 "
        "out-of-fold top-25 lists (class 2 without derivatives, class 3 with a "
        "derivative truth) with a cleavage ranker inside every same-formula group: "
        "top-1 and MRR@25 against S98's order and the "
        "ICEBERG, GS-EGNN and MetFrag-lite scores; swapped, spectrum-blind and "
        "blind-without-molecule-embedding top-1 against chance; fusions of S98 (-alpha "
        "ln(rank) or mean unit log-probability) with lambda x centred cleavage logits "
        "(raw-centred or list z-scored) and mu x ICEBERG, weights picked on bench-main "
        "and checked on the other suites; P(truth > S98's best rival) on S98-wrong "
        "and S98-right groups; "
        "correlations, win/loss breakdowns against S98 and timings. Writes the report "
        "JSON and a per-group parquet beside it"
    )

    weights: Path = Field(description="cleavage-ranker.pt")
    output: Path = Field(description="Report JSON")
    alpha: float = Field(default=1.0, gt=0, description="Weight of -ln(S98 rank)")
    lambdas: tuple[float, ...] = Field(
        default=(0.05, 0.10, 0.15, 0.25, 0.50),
        description="Cleavage logit weights (centred or list z-scored)",
    )

    def model(self, device: torch.device) -> CleavageRanker:
        saved = torch.load(self.weights, map_location="cpu", weights_only=False)
        options = RankerSettings.model_validate(saved["settings"]["model"])
        model = CleavageRanker(options, pretrained=False)
        model.load_state_dict(saved["state_dict"])
        return model.to(device).eval()

    def score_lists(
        self, model, lists: list[tuple], device, hide_molecule: bool
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        dim = model.graph.config.dim

        def drop_molecule(_, inputs):
            values = inputs[0].clone()
            values[:, :dim] = 0
            values[:, 2 * dim :] = 0
            return (values,)

        hook = (
            model.global_in.register_forward_pre_hook(drop_molecule)
            if (hide_molecule)
            else None
        )
        logits_found, shares, seconds = [], [], 0.0
        for start in range(0, len(lists), LISTS_PER_BATCH):
            chunk = lists[start : start + LISTS_PER_BATCH]
            items = [
                assemble(
                    cleavages,
                    spectra,
                    0,
                    False,
                    np.full(len(cleavages), NO_RANK, np.int32),
                )
                for cleavages, spectra in chunk
            ]
            batch = {
                name: value.to(device) if torch.is_tensor(value) else value
                for name, value in collate(items).items()
            }
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(batch)
            torch.cuda.synchronize()
            seconds += time.perf_counter() - started
            for row, (cleavages, _) in enumerate(chunk):
                logits_found.append(logits[row, : len(cleavages)].float().cpu().numpy())
                item = items[row]
                weight = item["peak_score"][: item["peak_count"]] ** 2
                explained = item["physics"][:, : item["peak_count"], 0]
                total = weight.sum()
                shares.append(
                    (explained * weight).sum(axis=1) / total
                    if total > 0
                    else np.zeros(len(cleavages))
                )
        if hook is not None:
            hook.remove()
        return logits_found, shares, seconds

    def bench(self, name: str, model, device) -> dict:
        folder, run = BENCHES[name]
        logprobs = s98_logprobs(run)
        meta = pl.read_parquet(folder / "metadata.parquet").with_columns(
            pl.col("molecule_id").cast(pl.String)
        )
        spectra = bench_spectra(folder / "test.parquet")
        guesses = {
            str(mid): parse_guesses(smiles or "")[:MAX_GUESSES]
            for mid, smiles in pl.read_csv(
                run / "submission-s98.csv", schema_overrides={"molecule_id": pl.String}
            ).iter_rows()
        }
        keys: dict[str, str | None] = {}
        _warm_key_cache(
            {s for items in guesses.values() for s in items} | set(meta["smiles"]),
            keys,
        )
        seat_keys = {
            mid: [keys.get(s) for s in items] for mid, items in guesses.items()
        }
        seat_logprobs = {
            mid: [s98_score(logprobs[mid], key) for key in found]
            for mid, found in seat_keys.items()
            if mid in logprobs
        }
        baseline_maps = {
            label: {
                (str(mid), smiles): value
                for mid, smiles, value in pl.read_parquet(
                    FORWARD / pattern.format(name)
                )
                .select("molecule_id", "smiles", column)
                .iter_rows()
            }
            for label, (pattern, column) in BASELINES.items()
        }
        baselines = {
            label: {
                mid: [baseline_value(mapping, mid, s) for s in items]
                for mid, items in guesses.items()
            }
            for label, mapping in baseline_maps.items()
        }
        truth_keys = {
            r["molecule_id"]: r.get("metric_key_rdkit26") or keys.get(r["smiles"])
            for r in meta.iter_rows(named=True)
        }
        return self.suite(
            name,
            model,
            device,
            meta,
            spectra,
            guesses,
            seat_keys,
            truth_keys,
            seat_logprobs,
            baselines,
        )

    def fold0(self, name: str, model, device) -> dict:
        world, derivative_truth, stratum = FOLD0_SUITES[name]
        rows = pl.read_parquet(FOLD0_READ).filter(pl.col("world") == world)
        if not derivative_truth:
            rows = rows.filter(~pl.col("deriv"))
        wanted = rows.filter(
            pl.col("truth") & (pl.col("deriv") == derivative_truth)
        ).select("molecule")
        structures = pl.read_parquet(
            VALIDATION_ROOT / "structures.parquet", columns=["sid", "smiles", "key"]
        )
        rows = (
            rows.join(wanted, on="molecule", how="semi")
            .with_columns(top=pl.col("score").max().over("molecule"))
            .with_columns(
                logprob=pl.col("score")
                - pl.col("top")
                - (pl.col("score") - pl.col("top")).exp().sum().over("molecule").log()
            )
            .sort(["molecule", "score"], descending=[False, True])
            .with_columns(seat=pl.int_range(pl.len()).over("molecule"))
            .join(structures, on="sid")
            .with_columns(key=pl.col("key").cast(pl.String).str.slice(0, KEY_LENGTH))
        )
        molecules = (
            pl.read_parquet(
                VALIDATION_ROOT / "molecules.parquet",
                columns=["molecule_id", "coconut"],
            )
            .with_row_index("molecule")
            .with_columns(
                pl.col("molecule").cast(pl.Int32),
                pl.col("molecule_id").cast(pl.String),
            )
        )
        rows = rows.join(molecules, on="molecule").sort("molecule", "seat")
        truth_keys = dict(
            rows.filter("truth")
            .select("molecule_id", "key")
            .unique("molecule_id")
            .iter_rows()
        )
        listed = (
            rows.filter(pl.col("seat") < LIST_SIZE)
            .group_by("molecule_id", maintain_order=True)
            .agg("smiles", "key", "logprob")
        )
        guesses = {mid: items for mid, items, _, _ in listed.iter_rows()}
        seat_keys = {mid: found for mid, _, found, _ in listed.iter_rows()}
        seat_logprobs = {mid: found for mid, _, _, found in listed.iter_rows()}
        meta = molecules.filter(pl.col("molecule_id").is_in(list(guesses))).select(
            "molecule_id",
            "coconut",
            true_zero_leak=pl.lit(True),
            stratum=pl.lit(stratum),
        )
        spectra = bench_spectra(VALIDATION_ROOT / "test.parquet", list(guesses))
        return self.suite(
            name,
            model,
            device,
            meta,
            spectra,
            guesses,
            seat_keys,
            truth_keys,
            seat_logprobs,
            {},
        )

    def suite(
        self,
        name: str,
        model,
        device,
        meta: pl.DataFrame,
        spectra: dict,
        guesses: dict[str, list[str]],
        seat_keys: dict[str, list[str | None]],
        truth_keys: dict[str, str | None],
        seat_logprobs: dict[str, list[float]],
        baselines: dict[str, dict[str, list[float]]],
    ) -> dict:
        cleavages: dict[str, object] = {}
        started = time.perf_counter()
        for items in guesses.values():
            for smiles in items:
                if smiles not in cleavages:
                    cleavages[smiles] = cleavage_of(smiles)
        cleave_seconds = time.perf_counter() - started
        order = meta["molecule_id"].to_list()
        groups, lists = [], {mode: [] for mode in MODES}
        for place, mid in enumerate(order):
            if mid not in spectra:
                continue
            other = next(
                (
                    candidate
                    for step in range(1, len(order))
                    if (candidate := order[(place + step) % len(order)]) in spectra
                    and truth_keys.get(candidate) != truth_keys.get(mid)
                ),
                None,
            )
            members: dict[tuple, list[int]] = {}
            for seat, smiles in enumerate(guesses.get(mid, [])):
                found = cleavages[smiles]
                if found is not None:
                    members.setdefault(heavy_signature(found.graph), []).append(seat)
            for seats in members.values():
                if len(seats) < 2 or other not in spectra:
                    continue
                group = [cleavages[guesses[mid][s]] for s in seats]
                groups.append((mid, seats))
                lists["real"].append((group, spectra[mid]))
                lists["swapped"].append((group, spectra[other]))
                lists["blind"].append((group, blind(spectra[mid])))
                lists["blind_no_molecule"].append((group, blind(spectra[mid])))
        scored, shares, gpu_seconds = {}, None, 0.0
        for mode in MODES:
            values, found_shares, seconds = self.score_lists(
                model, lists[mode], device, mode == "blind_no_molecule"
            )
            scored[mode] = values
            if mode == "real":
                shares, gpu_seconds = found_shares, seconds
        records = []
        for index, (mid, seats) in enumerate(groups):
            found = [seat_keys[mid][s] for s in seats]
            truth = found.index(truth_keys[mid]) if truth_keys.get(mid) in found else -1
            records.append(
                {
                    "bench": name,
                    "molecule_id": mid,
                    "seats": seats,
                    "size": len(seats),
                    "truth": truth,
                    **{mode: scored[mode][index].tolist() for mode in MODES},
                    "explained_share": shares[index].tolist(),
                    "s98_logprob": [seat_logprobs[mid][s] for s in seats],
                    **{
                        label: [
                            baselines[label][mid][s] if label in baselines else -np.inf
                            for s in seats
                        ]
                        for label in BASELINES
                    },
                }
            )
        frame = pl.DataFrame(records).join(
            meta.select("molecule_id", "true_zero_leak", "coconut", "stratum"),
            on="molecule_id",
        )
        molecules = meta.select(
            "molecule_id", "true_zero_leak", "coconut", "stratum"
        ).with_columns(
            listed=pl.Series([list(guesses.get(m, [])) for m in order]),
            keys=pl.Series([list(seat_keys.get(m, [])) for m in order]),
            truth_key=pl.Series([truth_keys.get(m) for m in order]),
        )
        timing = {
            "candidates": len(cleavages),
            "cleave_seconds": cleave_seconds,
            "lists": len(groups),
            "candidates_scored": int(frame["size"].sum()),
            "gpu_seconds": gpu_seconds,
        }
        return {
            "groups": frame,
            "molecules": molecules,
            "timing": timing,
            "iceberg": bool(baselines),
        }

    def pairwise(self, frame: pl.DataFrame) -> dict:
        rows = []
        for record in frame.filter(pl.col("truth") >= 0).iter_rows(named=True):
            truth, seats, logits = record["truth"], record["seats"], record["real"]
            others = [i for i in range(record["size"]) if i != truth]
            rival = min(others, key=lambda i: seats[i])
            rows.append(
                {
                    "molecule_id": record["molecule_id"],
                    "s98_wrong": seats[rival] < seats[truth],
                    "prefers": float(logits[truth] > logits[rival]),
                }
            )
        found = (
            frame.select("molecule_id", "true_zero_leak", "coconut", "stratum")
            .unique("molecule_id")
            .join(pl.DataFrame(rows), on="molecule_id")
        )
        report = {}
        for label, mask in slice_masks(found).items():
            part = found.filter(mask)
            report[label] = {
                kind: {
                    "groups": part.filter(pl.col("s98_wrong") == wrong).height,
                    "truth_over_s98_rival": part.filter(pl.col("s98_wrong") == wrong)[
                        "prefers"
                    ].mean(),
                }
                for kind, wrong in (("s98_wrong", True), ("s98_right", False))
            }
        return report

    def within(self, frame: pl.DataFrame) -> pl.DataFrame:
        rows = []
        for record in frame.filter(pl.col("truth") >= 0).iter_rows(named=True):
            truth = record["truth"]
            systems = {
                "cleavage": record["real"],
                "s98": -np.arange(record["size"], dtype=np.float64),
                "s98_logprob": record["s98_logprob"],
                **{
                    label: record[label]
                    for label in BASELINES
                    if np.isfinite(record[label]).any()
                },
                **{mode: record[mode] for mode in MODES[1:]},
            }
            row = {
                "molecule_id": record["molecule_id"],
                "size": record["size"],
                "spread": float(np.std(record["real"])),
                "truth_share": record["explained_share"][truth],
                "share_margin": record["explained_share"][truth]
                - max(v for i, v in enumerate(record["explained_share"]) if i != truth),
            }
            for label, scores in systems.items():
                rank = rank_of(np.asarray(scores, np.float64), truth)
                row[f"{label}_top1"] = float(rank == 1)
                row[f"{label}_rr"] = 1.0 / rank
            rows.append(row)
        return (
            frame.select("molecule_id", "true_zero_leak", "coconut", "stratum")
            .unique("molecule_id")
            .join(pl.DataFrame(rows), on="molecule_id")
        )

    def within_report(self, frame: pl.DataFrame) -> dict:
        report = {}
        for label, mask in slice_masks(frame).items():
            part = frame.filter(mask)
            if part.height == 0:
                continue
            entry = {
                "molecules": part.height,
                "chance_top1": float((1 / part["size"]).mean()),
            }
            for column in part.columns:
                if column.endswith(("_top1", "_rr")):
                    entry[column] = float(part[column].mean())
            for mode in MODES[1:]:
                entry[f"{mode}_minus_chance"] = (
                    entry[f"{mode}_top1"] - entry["chance_top1"]
                )
            entry["swapped_flag"] = entry["swapped_top1"] > SWAP_FLAG
            report[label] = entry
        return report

    def fused_rr(
        self,
        data: dict,
        family: str,
        scaling: str,
        weight: float,
        iceberg: float,
        iceberg_scale: float,
    ) -> pl.DataFrame:
        groups: dict[str, list[dict]] = {}
        for record in data["groups"].iter_rows(named=True):
            groups.setdefault(record["molecule_id"], []).append(record)
        rr = []
        for record in data["molecules"].iter_rows(named=True):
            listed = record["listed"]
            reordered = list(range(len(listed)))
            for group in groups.get(record["molecule_id"], []):
                seats = group["seats"]
                if family == "rank":
                    base = -self.alpha * np.log(np.array(seats) + 1.0)
                else:
                    base = np.array(group["s98_logprob"])
                fused = (
                    base
                    + weight * scaled(np.array(group["real"]), scaling)
                    + iceberg
                    * centred(np.array(group["iceberg_hybrid"]))
                    / iceberg_scale
                )
                order = np.argsort(-fused, kind="stable")
                for seat, chosen in zip(seats, order.tolist(), strict=True):
                    reordered[seat] = seats[chosen]
            rr.append(
                reciprocal_rank(
                    [record["keys"][i] for i in reordered], record["truth_key"]
                )
            )
        return (
            data["molecules"]
            .select("true_zero_leak", "coconut", "stratum")
            .with_columns(rr=pl.Series(rr))
        )

    def fusion_table(self, data: dict, scale: float) -> list[dict]:
        rows = []
        weights = ICEBERG_WEIGHTS if data["iceberg"] else (0.0,)
        grid = product(("rank", "logprob"), SCALINGS, (0.0, *self.lambdas), weights)
        for family, scaling, weight, iceberg in grid:
            frame = self.fused_rr(data, family, scaling, weight, iceberg, scale)
            values = {
                label: frame.filter(mask)["rr"].mean()
                for label, mask in slice_masks(frame).items()
            }
            rows.append(
                {
                    "family": family,
                    "scaling": scaling,
                    "lambda": weight,
                    "mu": iceberg,
                    **{k: float(v) for k, v in values.items() if v is not None},
                }
            )
        return rows

    def correlations(
        self, frame: pl.DataFrame, within: pl.DataFrame, iceberg: bool
    ) -> dict:
        names = {"cleavage": "real", "s98": "s98_logprob"}
        if iceberg:
            names["iceberg"] = "iceberg_hybrid"
        found = {}
        for (a, column_a), (b, column_b) in combinations(names.items(), 2):
            values = []
            for record in frame.filter(pl.col("size") >= 3).iter_rows(named=True):
                x, y = np.array(record[column_a]), np.array(record[column_b])
                keep = np.isfinite(x) & np.isfinite(y)
                if keep.sum() >= 3 and np.ptp(x[keep]) > 0 and np.ptp(y[keep]) > 0:
                    values.append(spearmanr(x[keep], y[keep]).statistic)
            found[f"spearman_{a}_{b}"] = {
                "mean": float(np.mean(values)),
                "groups": len(values),
            }
        tops = {
            label: within[f"{column}_top1"].to_numpy()
            for label, column in (
                ("cleavage", "cleavage"),
                ("s98", "s98"),
                ("iceberg", "iceberg_hybrid"),
            )
            if label in names
        }
        for a, b in combinations(tops, 2):
            x, y = tops[a], tops[b]
            found[f"top1_{a}_{b}"] = {
                "both_right": float((x * y).mean()),
                "only_" + a: float((x * (1 - y)).mean()),
                "only_" + b: float(((1 - x) * y).mean()),
                "phi": float(np.corrcoef(x, y)[0, 1]),
            }
        return found

    def breakdown(self, within: pl.DataFrame) -> dict:
        frame = within.with_columns(
            delta=pl.col("cleavage_rr") - pl.col("s98_rr"),
            size_bin=pl.col("size").cut([2, 4, 9], labels=["2", "3-4", "5-9", "10+"]),
            spread_bin=pl.col("spread").qcut(3, labels=["low", "mid", "high"]),
            share_bin=pl.col("truth_share").cut(
                [0.25, 0.5], labels=["<.25", ".25-.5", ">=.5"]
            ),
            margin_sign=pl.when(pl.col("share_margin") > 0)
            .then(pl.lit("truth explains most"))
            .otherwise(pl.lit("a rival explains as much or more")),
        )
        found = {}
        for column in (
            "stratum",
            "coconut",
            "size_bin",
            "spread_bin",
            "share_bin",
            "margin_sign",
        ):
            found[column] = (
                frame.group_by(column)
                .agg(
                    molecules=pl.len(),
                    cleavage_top1=pl.col("cleavage_top1").mean(),
                    s98_top1=pl.col("s98_top1").mean(),
                    wins=(pl.col("delta") > 0).sum(),
                    losses=(pl.col("delta") < 0).sum(),
                    mean_rr_delta=pl.col("delta").mean(),
                    swapped_top1=pl.col("swapped_top1").mean(),
                    blind_top1=pl.col("blind_top1").mean(),
                    chance=(1 / pl.col("size")).mean(),
                )
                .sort(column)
                .with_columns(pl.col(column).cast(pl.String))
                .to_dicts()
            )
        return found

    def decision(self, benches: dict, report: dict) -> dict:
        scale = float(
            np.std(
                np.concatenate(
                    [
                        centred(np.array(v))
                        for v in benches["main"]["groups"]["iceberg_hybrid"]
                    ]
                )
            )
        )
        tables = {
            name: self.fusion_table(data, scale) for name, data in benches.items()
        }

        def pick(rows: list[dict], allowed) -> dict:
            return max((r for r in rows if allowed(r)), key=lambda r: r["all"])

        def lookup(rows: list[dict], chosen: dict) -> dict | None:
            return next(
                (
                    r
                    for r in rows
                    if (r["family"], r["scaling"], r["lambda"], r["mu"])
                    == (
                        chosen["family"],
                        chosen["scaling"],
                        chosen["lambda"],
                        chosen["mu"],
                    )
                ),
                None,
            )

        picks = {
            "s98_cleavage": pick(
                tables["main"], lambda r: r["lambda"] > 0 and r["mu"] == 0
            ),
            "s98_iceberg": pick(
                tables["main"], lambda r: r["lambda"] == 0 and r["mu"] > 0
            ),
            "s98_cleavage_iceberg": pick(
                tables["main"], lambda r: r["lambda"] > 0 and r["mu"] > 0
            ),
        }
        bases = {
            label: {
                "family": chosen["family"],
                "scaling": chosen["scaling"],
                "lambda": 0.0,
                "mu": 0.0,
            }
            for label, chosen in picks.items()
        }
        bases["s98_cleavage_iceberg"]["mu"] = picks["s98_cleavage_iceberg"]["mu"]
        fusion = {
            "iceberg_scale": scale,
            **{
                f"s98_{family}": {
                    name: lookup(
                        rows,
                        {
                            "family": family,
                            "scaling": SCALINGS[0],
                            "lambda": 0.0,
                            "mu": 0.0,
                        },
                    )
                    for name, rows in tables.items()
                }
                for family in ("rank", "logprob")
            },
            **{
                label: {
                    "weights": {
                        k: chosen[k] for k in ("family", "scaling", "lambda", "mu")
                    },
                    "compared_with": bases[label],
                    **{
                        name: found
                        for name, rows in tables.items()
                        if (found := lookup(rows, chosen)) is not None
                    },
                }
                for label, chosen in picks.items()
            },
            "grid": tables,
        }
        gains = {
            label: {
                name: {
                    k: fusion[label][name][k] - base[k]
                    for k in SLICES
                    if k in fusion[label][name] and k in base
                }
                for name, rows in tables.items()
                if name in fusion[label]
                and (base := lookup(rows, bases[label])) is not None
            }
            for label in picks
        }
        go = {
            "top1": {
                name: {
                    "cleavage_true_zero_leak_top1": report[name]["within_group"][
                        "true_zero_leak"
                    ]["cleavage_top1"],
                    "bar": GO_TOP1[name],
                    "pass": report[name]["within_group"]["true_zero_leak"][
                        "cleavage_top1"
                    ]
                    >= GO_TOP1[name],
                }
                for name in BENCHES
            },
            "swapped_minus_chance": {
                name: report[name]["within_group"]["all"]["swapped_minus_chance"]
                for name in benches
            },
            "fusion_positive_both": all(
                gains["s98_cleavage"][name]["all"] > 0 for name in BENCHES
            ),
        }
        return {
            "fusion": fusion,
            "gains": gains,
            "go_bar": go,
        }

    def cli_cmd(self) -> None:
        device = torch.device("cuda")
        model = self.model(device)
        benches = {name: self.bench(name, model, device) for name in BENCHES}
        benches |= {name: self.fold0(name, model, device) for name in FOLD0_SUITES}
        report: dict = {
            "weights": str(self.weights),
            "checkpoint_mb": self.weights.stat().st_size / 2**20,
            "alpha": self.alpha,
            "lambdas": list(self.lambdas),
        }
        for name, data in benches.items():
            within = self.within(data["groups"])
            report[name] = {
                "within_group": self.within_report(within),
                "pairwise": self.pairwise(data["groups"]),
                "correlations": self.correlations(
                    data["groups"], within, data["iceberg"]
                ),
                "breakdown": self.breakdown(within),
                "timing": data["timing"],
            }
        report |= self.decision(benches, report)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(report, indent=2) + "\n")
        pl.concat([data["groups"] for data in benches.values()]).write_parquet(
            self.output.with_name(self.output.stem + "-groups.parquet")
        )
        print(json.dumps({k: v for k, v in report.items() if k != "fusion"}, indent=2))


if __name__ == "__main__":
    CliApp.run(EvalCleavageRanker)
