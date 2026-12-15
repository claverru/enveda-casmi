from collections import Counter
from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe

LIBRARY = ("class1_timstof", "extlib_hit")
SUBSETS = {
    "all": pl.lit(True),
    "library on both sides": pl.col("home") == "library on both sides",
    "truth in our bank only": pl.col("home") == "truth in our bank only",
    "no library either side": pl.col("home") == "no library either side",
    "no library, COCONUT": (pl.col("home") == "no library either side")
    & pl.col("coconut"),
}


def reciprocal(column: str) -> pl.Expr:
    return (1.0 / pl.col(column)).fill_null(0.0)


def position(found: list[str], keys: set[str]) -> int | None:
    return next((place for place, item in enumerate(found, 1) if item in keys), None)


def vote(base: list[str], scored: list[dict[str, float]], constant: int) -> list[str]:
    base = list(dict.fromkeys(base))
    ranks = [
        {
            key: place
            for place, key in enumerate(sorted(table, key=table.get, reverse=True), 1)
        }
        for table in scored
    ]
    means = {key: [table[key] for table in ranks if key in table] for key in base}
    order = sorted(
        (key for key in base if means[key]),
        key=lambda key: sum(means[key]) / len(means[key]),
    )
    ours = {key: place for place, key in enumerate(order, 1)}
    kept = [key for key in base if means[key]]
    fused = iter(
        key
        for _, key in sorted(
            enumerate(kept, 1),
            key=lambda item: (
                -(1 / (constant + item[0]) + 1 / (constant + ours[item[1]]))
            ),
        )
    )
    return [next(fused) if means[key] else key for key in base]


class ReviewCLI(CLISettings):
    model_config = describe(
        "CPU only: review the team-merge bench. Per stratum, which of our sources lists "
        "the truth (bank, pool, de novo, derivatives) and both systems' MRR@25; then the "
        "mechanics of two merge rules against the baseline list: seat 2 (our leader to "
        "rank 2 when enough units agree and it is outside the baseline's top 2) and "
        "override (our leader to rank 1 when every unit scores it above the baseline's "
        "leader), with fires, delta, the delta if our leader were never right, and "
        "whether the baseline's leader is among our scored rows; last, equal vote (the "
        "baseline's rows that our units scored, reordered among their own seats by "
        "reciprocal rank fusion of its order and our units' mean rank; unscored rows "
        "keep their seat and no candidate is added)"
    )

    root: Path = Field(
        default=Path("outputs/experiments/team-merge"), description="Team-merge outputs"
    )
    baseline: Path = Field(
        default=Path("sweeps-516-no-gl5/sub-baseline_ab.csv"),
        description="Baseline submission under the root",
    )
    ours: Path = Field(
        default=Path("s98-bench-main"), description="Our run under the root"
    )
    votes: int = Field(default=4, description="Units that must share our leader")
    constant: int = Field(default=10, description="Equal vote's fusion constant")

    def lists(self, path: Path, keys: dict[str, str]) -> dict[str, list[str]]:
        frame = pl.read_csv(
            path, schema_overrides={"molecule_id": pl.String, "smiles": pl.String}
        )
        found = {}
        for molecule, text in frame.select("molecule_id", "smiles").iter_rows():
            items = [item for item in (text or "").split(";") if item][:25]
            for item in items:
                if item not in keys:
                    keys[item] = metric_key(item) or f"raw:{item}"
            found[molecule] = [keys[item] for item in items]
        return found

    def sources(self, meta: pl.DataFrame) -> pl.DataFrame:
        work = self.root / self.ours / "work-0"
        molecules = pl.read_parquet(work / "molecules.parquet").with_row_index(
            "molecule"
        )
        candidates = pl.read_parquet(work / "packs/joint/candidates-class2.parquet")
        candidates = candidates.join(
            molecules.select(
                pl.col("molecule").cast(candidates["molecule"].dtype), "molecule_id"
            ),
            on="molecule",
        ).join(
            pl.read_parquet(work / "structures.parquet").select("sid", "key"), on="sid"
        )
        pool = (pl.col("spectral_rank") >= 0) | (pl.col("fingerprint_rank") >= 0)
        truth = (
            candidates.join(
                meta.select("molecule_id", "metric_key", "metric_key_rdkit26"),
                on="molecule_id",
            )
            .filter(
                (pl.col("key") == pl.col("metric_key"))
                | (pl.col("key") == pl.col("metric_key_rdkit26"))
            )
            .group_by("molecule_id")
            .agg(
                bank=pl.col("bank").any(),
                pool=pool.any(),
                novo=(pl.col("novo_rank") >= 0).any(),
                deriv=(pl.col("deriv_rank") >= 0).any(),
            )
        )
        only = (
            candidates.filter((pl.col("novo_rank") >= 0) & ~pl.col("bank") & ~pool)
            .group_by("molecule_id")
            .agg(novo_only_keys=pl.col("key").unique())
        )
        return (
            meta.join(truth, on="molecule_id", how="left")
            .join(only, on="molecule_id", how="left")
            .with_columns(pl.col("bank", "pool", "novo", "deriv").fill_null(False))
        )

    def cli_cmd(self) -> None:
        keys = dict(pl.read_parquet(self.root / "key_cache.parquet").iter_rows())
        meta = self.sources(pl.read_parquet(self.root / "bench-main/metadata.parquet"))
        theirs = self.lists(self.root / self.baseline, keys)
        mine = self.lists(self.root / self.ours / "submission-s98.csv", keys)
        units = []
        for unit in range(5):
            frame = pl.read_parquet(
                self.root / self.ours / f"scored/scored-{unit}.parquet"
            )
            table = {}
            for molecule, names, scores in frame.select(
                "molecule_id", "keys", "scores"
            ).iter_rows():
                if names:
                    table[molecule] = dict(zip(names, scores, strict=True))
            units.append(table)
        rows = []
        for record in meta.iter_rows(named=True):
            molecule = record["molecule_id"]
            truth = {record["metric_key"], record["metric_key_rdkit26"]}
            base = theirs.get(molecule, [])
            scored = [table[molecule] for table in units if molecule in table]
            leaders = Counter(max(table, key=table.get) for table in scored)
            leader, votes = leaders.most_common(1)[0] if leaders else ("", 0)
            first = base[0] if base else ""
            seen = sum(first in table for table in scored)
            above = sum(
                first in table and leader in table and table[leader] > table[first]
                for table in scored
            )
            voted = vote(base, scored, self.constant)
            rows.append(
                {
                    "molecule_id": molecule,
                    "vote_rank": position(voted, truth),
                    "vote_changed": bool(voted) and voted[0] != first,
                    "vote_scored": sum(
                        any(key in table for table in scored) for key in set(base)
                    ),
                    "vote_rows": len(set(base)),
                    "base_rank": position(base, truth),
                    "ours_rank": position(mine.get(molecule, []), truth),
                    "votes": votes,
                    "differs": bool(leader) and leader != first,
                    "leader_right": leader in truth,
                    "leader_in_top2": leader in base[:2],
                    "leader_novo_only": leader in (record["novo_only_keys"] or []),
                    "his_leader_scored": seen,
                    "units_above": above,
                }
            )
        frame = meta.drop("novo_only_keys", "smiles").join(
            pl.DataFrame(rows), on="molecule_id"
        )
        frame = frame.with_columns(
            home=pl.when(pl.col("stratum").is_in(LIBRARY))
            .then(pl.lit("library on both sides"))
            .when(pl.col("bank"))
            .then(pl.lit("truth in our bank only"))
            .otherwise(pl.lit("no library either side"))
        )
        pl.Config.set_tbl_rows(60)
        pl.Config.set_tbl_cols(30)
        pl.Config.set_tbl_width_chars(250)
        print(
            frame.group_by("stratum", "home")
            .agg(
                molecules=pl.len(),
                bank=pl.col("bank").sum(),
                pool=pl.col("pool").sum(),
                novo=pl.col("novo").sum(),
                deriv=pl.col("deriv").sum(),
                novo_only=(pl.col("novo") & ~pl.col("bank") & ~pl.col("pool")).sum(),
                baseline_mrr=reciprocal("base_rank").mean().round(3),
                ours_mrr=reciprocal("ours_rank").mean().round(3),
            )
            .sort("stratum", "home")
        )
        seat = (
            (pl.col("votes") >= self.votes)
            & pl.col("differs")
            & ~pl.col("leader_in_top2")
        )
        unanimous = (pl.col("votes") == 5) & pl.col("differs")
        rules = {
            f"seat 2, {self.votes}+ units": (seat, 2, 2),
            "override, 5 units, any margin": (unanimous, 1, 1),
            "override, 5 units all above his scored leader": (
                unanimous & (pl.col("units_above") == 5),
                1,
                1,
            ),
        }
        for name, (fire, seat_rank, floor) in rules.items():
            pushed = (
                pl.when(fire & (pl.col("base_rank") >= floor))
                .then(pl.col("base_rank") + 1)
                .otherwise(pl.col("base_rank"))
            )
            moved = (
                pl.when(fire & pl.col("leader_right")).then(seat_rank).otherwise(pushed)
            )
            print(f"\n{name}")
            for subset, condition in SUBSETS.items():
                part = frame.filter(condition).with_columns(
                    fire=fire, moved=moved, pushed=pushed
                )
                gain = reciprocal("moved") - reciprocal("base_rank")
                fired = part.filter(pl.col("fire"))
                summary = part.select(
                    delta=gain.mean(),
                    never=(reciprocal("pushed") - reciprocal("base_rank")).mean(),
                    wins=(gain > 1e-9).sum(),
                    losses=(gain < -1e-9).sum(),
                ).row(0, named=True)
                print(
                    f"  {subset:24s} fires {fired.height:3d}/{part.height:3d} "
                    f"delta {summary['delta']:+.4f} never-right {summary['never']:+.4f} "
                    f"W/L {summary['wins']}/{summary['losses']} | "
                    f"ours right {fired['leader_right'].sum()}, "
                    f"his rank 1 right {(fired['base_rank'] == 1).sum()}, "
                    f"his rank 2 right {(fired['base_rank'] == 2).sum()}, "
                    f"his leader unscored by us {(fired['his_leader_scored'] == 0).sum()}, "
                    f"our leader de novo only {fired['leader_novo_only'].sum()}"
                )

        print(f"\nequal vote, constant {self.constant}")
        gain = reciprocal("vote_rank") - reciprocal("base_rank")
        for subset, condition in SUBSETS.items():
            part = frame.filter(condition)
            changed = part.filter(pl.col("vote_changed"))
            print(
                f"  {subset:24s} {part.height:3d} molecules "
                f"scored {part['vote_scored'].sum() / part['vote_rows'].sum():.2f} "
                f"delta {part.select(gain.mean()).item():+.4f} "
                f"W/L {part.select((gain > 1e-9).sum()).item()}/"
                f"{part.select((gain < -1e-9).sum()).item()} | "
                f"leader changed {changed.height}, "
                f"W/L {changed.select((gain > 1e-9).sum()).item()}/"
                f"{changed.select((gain < -1e-9).sum()).item()}"
            )


if __name__ == "__main__":
    CliApp.run(ReviewCLI)
