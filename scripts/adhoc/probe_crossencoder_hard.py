import json
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

GUESSES = 25
WORLD = 1
CLOSE = 0.8


class HardCLI(CLISettings):
    model_config = describe(
        "Does the graph family help where flags cannot separate the truth? Held-out "
        "class-2 lists of a cross-encoder set, MRR@25 of several score files on all "
        "molecules and on the hard subsets: the truth's closest other candidate at "
        "Tanimoto >= .8 (4,096 bits), or another candidate of the truth's formula"
    )

    root: Path = Field(description="Cross-encoder set directory")
    scores: tuple[Path, ...] = Field(description="Score parquets, as a JSON list")
    output: Path = Field(description="JSON report to write")

    def cli_cmd(self) -> None:
        run(self)


def hard_flags(
    candidates: pl.DataFrame, fingerprints: np.ndarray, formulas
) -> pl.DataFrame:
    found = []
    for (molecule,), part in candidates.group_by("molecule"):
        sids = part["sid"].to_numpy()
        truth = part["truth"].to_numpy()
        if not truth.any() or len(sids) < 2:
            continue
        bits = np.unpackbits(fingerprints[sids], axis=1).astype(np.float32)
        own = bits[truth][0]
        shared = bits @ own
        union = bits.sum(axis=1) + own.sum() - shared
        similarity = np.where(truth, -1.0, shared / np.maximum(union, 1))
        same = (formulas[sids] == formulas[sids[truth][0]]) & ~truth
        found.append((molecule, float(similarity.max()), bool(same.any())))
    return pl.DataFrame(
        found, schema=["molecule", "closest", "same_formula"], orient="row"
    ).with_columns(pl.col("molecule").cast(pl.Int64))


def reciprocal(frame: pl.DataFrame) -> pl.DataFrame:
    truth = frame.filter(pl.col("truth")).select(
        "molecule", pl.col("score").alias("own")
    )
    return (
        frame.join(truth, on="molecule")
        .group_by("molecule")
        .agg(
            ((pl.col("score") >= pl.col("own")) & ~pl.col("truth")).sum().alias("above")
        )
        .select(
            "molecule",
            pl.when(pl.col("above") < GUESSES)
            .then(1 / (pl.col("above") + 1))
            .otherwise(0.0)
            .alias("rr"),
        )
    )


def run(cli: HardCLI) -> None:
    molecules = pl.read_parquet(cli.root / "molecules.parquet").with_row_index(
        "molecule"
    )
    held = molecules.filter(pl.col("split") == "heldout").select(
        pl.col("molecule").cast(pl.Int64), "novel"
    )
    candidates = (
        pl.read_parquet(cli.root / "candidates-class2.parquet")
        .with_columns(pl.col("molecule").cast(pl.Int64))
        .join(held.select("molecule"), on="molecule")
    )
    structures = pl.read_parquet(cli.root / "structures.parquet")
    fingerprints = np.load(cli.root / "fingerprints.npy", mmap_mode="r")
    formulas = structures.sort("sid")["formula"].to_numpy()
    flags = hard_flags(candidates, fingerprints, formulas).join(held, on="molecule")
    subsets = {
        "all with truth listed": pl.lit(True),
        "closest competitor Tanimoto >= .8": pl.col("closest") >= CLOSE,
        "same-formula competitor": pl.col("same_formula"),
        "novel, closest >= .8": pl.col("novel") & (pl.col("closest") >= CLOSE),
    }
    report = {}
    for path in cli.scores:
        scores = pl.read_parquet(path).filter(pl.col("world") == WORLD)
        frame = candidates.join(
            scores.select(pl.col("molecule").cast(pl.Int64), "sid", "score"),
            on=["molecule", "sid"],
        )
        rows = flags.join(reciprocal(frame), on="molecule", how="left").with_columns(
            pl.col("rr").fill_null(0.0)
        )
        report[path.stem] = {
            name: {
                "molecules": rows.filter(mask).height,
                "mrr": round(float(rows.filter(mask)["rr"].mean()), 4),
            }
            for name, mask in subsets.items()
        }
    cli.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(HardCLI)
