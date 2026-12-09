import json
import math
import time
from itertools import product
from pathlib import Path

import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import MAX_GUESSES, reciprocal_rank
from enveda_casmi.ranking.cleavage import cleavage_of
from enveda_casmi.ranking.dataset import (
    KEY_LENGTH,
    VALIDATION_ROOT,
    heavy_signature,
    molecule_spectra,
)
from scripts.adhoc.eval_merge import _warm_key_cache
from scripts.pipeline.cleavage_rerank import (
    Candidate,
    Gates,
    Molecule,
    apply,
    load_model,
    molecules,
    score_groups,
    train_keys,
    unit_meta,
    unit_tables,
)

TEAM = Path("outputs/experiments/team-merge")
BENCHES = {"main": "bench-main", "ead": "bench-ead-confirm"}
RUNS = {"main": "s98-bench-main", "ead": "s98-bench-ead"}
FOLD0_READ = Path(
    "outputs/experiments/one-model-ranker/reads/angle-b/s94-fp055.parquet"
)
SLICES = (
    "all",
    "true_zero_leak",
    "true_zero_leak_coconut",
    "class1",
    "class2",
    "class3",
)
LAMBDAS = (0.10, 0.15, 0.25)
TAUS = (0.5, 1.0, 1.5)
LOCKED = ("keep", "tail")
SCALINGS = ("centred", "zscore")


def bench(
    name: str, e180: set[str], trained: set[str]
) -> tuple[list[Molecule], dict, pl.DataFrame]:
    run, folder = TEAM / RUNS[name], TEAM / BENCHES[name]
    submission = pl.read_csv(
        run / "submission-s98.csv",
        schema_overrides={"molecule_id": pl.String, "smiles": pl.String},
    )
    tables, keys_of = unit_tables(
        [run / "scored" / f"scored-{k}.parquet" for k in range(5)]
    )
    found = molecules(
        submission,
        tables,
        keys_of,
        unit_meta([run / f"work-{k}" for k in range(5)]),
        e180,
        trained,
    )
    meta = pl.read_parquet(folder / "metadata.parquet").with_columns(
        pl.col("molecule_id").cast(pl.String)
    )
    cache: dict[str, str | None] = {}
    _warm_key_cache(
        {c.smiles for m in found for c in m.candidates} | set(meta["smiles"]), cache
    )
    truths = {
        r["molecule_id"]: r["metric_key_rdkit26"] or cache.get(r["smiles"])
        for r in meta.iter_rows(named=True)
    }
    slices = meta.select(
        "molecule_id",
        all=pl.lit(True),
        true_zero_leak=pl.col("true_zero_leak"),
        true_zero_leak_coconut=pl.col("true_zero_leak") & pl.col("coconut"),
        class1=pl.col("stratum").str.starts_with("class1"),
        class2=pl.col("stratum") == "zero_lib_class2",
        class3=pl.col("stratum") == "zero_lib_class3",
    )
    keyed = {c.smiles: cache.get(c.smiles) for m in found for c in m.candidates}
    return (
        found,
        {
            "truths": truths,
            "keys": keyed,
            "spectra": molecule_spectra(folder / "test.parquet"),
        },
        slices,
    )


def fold0(
    e180: set[str], trained: set[str]
) -> tuple[list[Molecule], dict, pl.DataFrame]:
    rows = pl.read_parquet(FOLD0_READ).filter(pl.col("world") == 2)
    wanted = rows.filter(pl.col("truth") & pl.col("deriv")).select("molecule")
    structures = pl.read_parquet(
        VALIDATION_ROOT / "structures.parquet",
        columns=["sid", "smiles", "key", "coconut", "labelled"],
    )
    molecule_ids = pl.read_parquet(
        VALIDATION_ROOT / "molecules.parquet", columns=["molecule_id", "metric_key"]
    ).with_row_index("molecule")
    held = set(molecule_ids["metric_key"].drop_nulls().to_list())
    e180, trained = e180 - held, trained - held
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
        .filter(pl.col("seat") < MAX_GUESSES)
        .join(structures, on="sid")
        .join(
            molecule_ids.with_columns(pl.col("molecule").cast(pl.Int32)), on="molecule"
        )
        .with_columns(
            key=pl.col("key").str.slice(0, KEY_LENGTH),
            molecule_id=pl.col("molecule_id").cast(pl.String),
        )
        .sort("molecule", "seat")
    )
    truths = dict(rows.filter("truth").select("molecule_id", "key").iter_rows())
    cleavages: dict[str, object] = {}
    found, keyed = [], {}
    for (mid,), group in rows.group_by(["molecule_id"], maintain_order=True):
        candidates = [
            Candidate(s, k, lp, d, c > 0, lab >= 0, k in e180, k in trained)
            for s, k, lp, d, c, lab in group.select(
                "smiles", "key", "logprob", "deriv", "coconut", "labelled"
            ).iter_rows()
        ]
        members: dict[tuple, list[int]] = {}
        for seat, c in enumerate(candidates):
            keyed[c.smiles] = c.key
            if c.smiles not in cleavages:
                cleavages[c.smiles] = cleavage_of(c.smiles)
            if cleavages[c.smiles] is not None:
                members.setdefault(
                    heavy_signature(cleavages[c.smiles].graph), []
                ).append(seat)
        rivals = [c.logprob for c in candidates[1:]]
        found.append(
            Molecule(
                mid,
                ";".join(c.smiles for c in candidates),
                candidates,
                5,
                candidates[0].logprob - max(rivals) if rivals else math.inf,
                0.0,
                [s for s in members.values() if len(s) >= 2],
                [cleavages[c.smiles] for c in candidates],
            )
        )
    slices = pl.DataFrame({"molecule_id": [m.mid for m in found]}).with_columns(
        all=pl.lit(True),
        true_zero_leak=pl.lit(True),
        true_zero_leak_coconut=pl.lit(False),
        class1=pl.lit(False),
        class2=pl.lit(False),
        class3=pl.lit(True),
    )
    spectra = molecule_spectra(VALIDATION_ROOT / "test.parquet", [m.mid for m in found])
    return found, {"truths": truths, "keys": keyed, "spectra": spectra}, slices


def reciprocal(listed: list[str], keys: dict, truth: str | None) -> float:
    return reciprocal_rank([keys.get(s) for s in listed], truth) if truth else 0.0


def read(found, inputs, slices, logits, gates) -> dict:
    changed, stats = apply(found, logits, gates)
    keys, truths = inputs["keys"], inputs["truths"]
    rows, wins, losses = [], 0, 0
    for m in found:
        before = [c.smiles for c in m.candidates]
        after = changed[m.mid].split(";")[:MAX_GUESSES] if m.mid in changed else before
        truth = truths.get(m.mid)
        rows.append(
            (m.mid, reciprocal(before, keys, truth), reciprocal(after, keys, truth))
        )
        if after[0] != before[0]:
            wins += keys.get(after[0]) == truth
            losses += keys.get(before[0]) == truth
    frame = pl.DataFrame(
        rows, schema=["molecule_id", "base", "new"], orient="row"
    ).join(slices, on="molecule_id")
    out = {}
    for name in SLICES:
        part = frame.filter(pl.col(name))
        out[name] = {
            "n": int(part.height),
            "s98": round(float(part["base"].mean()), 5) if part.height else None,
            "delta": round(float((part["new"] - part["base"]).mean()), 5)
            if part.height
            else None,
            "regressions": int((part["new"] < part["base"]).sum()),
            "gains": int((part["new"] > part["base"]).sum()),
        }
    precision = wins / (wins + losses) if wins + losses else None
    return {
        "mrr": out,
        "rank1_wins": wins,
        "rank1_losses": losses,
        "rank1_precision": precision,
        "stats": stats,
    }


class EvalCleavageRerank(CLISettings):
    model_config = describe(
        "Replay cleavage_rerank.py's gated reorder on bench-main, bench-ead-confirm and fold-0 class-3 derivative "
        "truths: groups scored once, then a grid of lambda, tau_deriv, locked-list mode, and scaling (rank base); MRR@25 "
        "deltas by slice, rank-1 win/loss and precision, Enveda-180 and tier breach counters"
    )

    weights: Path = Field(description="Packaged cleavage-ranker.pt with graph_config")
    experiment: Path = Field(
        default=Path("configs/baseline.yaml"), description="Spectrum backbone config"
    )
    train: Path = Field(
        default=Path("data/raw/train.parquet"), description="Competition train.parquet"
    )
    output: Path = Field(description="Report JSON")

    def cli_cmd(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        e180, trained = train_keys(self.train)
        model = load_model(self.weights, self.experiment, device)
        suites, report = {}, {"weights": str(self.weights), "grid": {}}
        for name, build in (
            ("main", lambda: bench("main", e180, trained)),
            ("ead", lambda: bench("ead", e180, trained)),
            ("fold0_class3_deriv", lambda: fold0(e180, trained)),
        ):
            found, inputs, slices = build()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            logits = score_groups(
                model,
                [m for m in found if m.groups and m.mid in inputs["spectra"]],
                inputs["spectra"],
                device,
            )
            report[f"{name}_score_s"] = round(time.perf_counter() - started, 2)
            report[f"{name}_peak_vram_gib"] = round(
                torch.cuda.max_memory_allocated() / 2**30, 2
            )
            suites[name] = (found, inputs, slices, logits)
            print(
                name,
                len(found),
                "molecules",
                len(logits),
                "groups",
                report[f"{name}_score_s"],
                "s",
                flush=True,
            )
        for lam, tau, locked, scaling in product(LAMBDAS, TAUS, LOCKED, SCALINGS):
            gates = Gates(lam, tau, 0.85, 5, 2.0, locked, scaling)
            report["grid"][f"lam{lam}-tau{tau}-{locked}-{scaling}"] = {
                name: read(*suites[name], gates) for name in suites
            }
        self.output.write_text(json.dumps(report, indent=1))
        print("wrote", self.output)


if __name__ == "__main__":
    CliApp.run(EvalCleavageRerank)
