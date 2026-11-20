import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.inference.forward_rerank import STATISTICS
from scripts.adhoc import probe_bet4_mist_rerank as bet4
from scripts.adhoc import probe_database_priors as priors
from scripts.adhoc import probe_forward_rerank as rerank

DATABASES = ("chebi", "pubchemlite", "annotations")
V4 = (*bet4.UNION, *bet4.MIST_FEATURES)
V5 = (*V4, *DATABASES)
WEIGHTS = {"old": (0.22, 0.325, 0.455), "new": (0.17, 0.45, 0.38)}
BOARD = {
    "no rerank": 0.329,
    "version 1": 0.323,
    "version 2": 0.364,
    "version 3": 0.368,
    "version 5": 0.369,
}
COCONUT_SHARE = 0.8
RESAMPLES = 1000


class BoardSplitCLI(CLISettings):
    model_config = describe(
        "Per-row reciprocal ranks of the GLACIER rerank versions on the 990 "
        "validation molecules outside MassSpecGym (no rerank, versions 1-5, version 3 "
        "+ bet 4, version 4 and 5 with the joint 64-sample de novo list), refitted "
        "5-fold by structure on the probes' cached inputs, split by the truth's "
        "COCONUT membership, and candidate board-mimicking metrics (class weights, "
        "class 2 restricted or reweighted to COCONUT truths) against the public board"
    )

    rerank: Path = Field(
        description="Output folder of probe_forward_rerank.py, version 1"
    )
    wide: Path = Field(description="Output folder of probe_formula_wide_rerank.py")
    bet4: Path = Field(description="Output folder of probe_bet4_mist_rerank.py")
    joint: Path = Field(description="v4-64 folder of probe_joint_novo_rerank.py")
    members: Path = Field(description="members.parquet of build_database_members.py")
    coconut: Path = Field(description="coconut.npy of the labelled retrieval priors")
    output: Path = Field(description="Directory to write")

    def cli_cmd(self) -> None:
        run(self)


def version_1(cli: BoardSplitCLI) -> pl.DataFrame:
    frame = pl.read_parquet(cli.rerank / "scored.parquet")
    outside = pl.read_parquet(cli.rerank / "molecules.parquet").filter(
        ~pl.col("msg_train").fill_null(False)
    )
    structures = frame["structure"].unique().sort().to_numpy()
    fold_of = dict(
        zip(structures.tolist(), (np.arange(len(structures)) % rerank.FOLDS).tolist())
    )
    frame = frame.join(
        outside.select("structure", "library"), on=["structure", "library"]
    ).with_columns(
        place=pl.col("score").rank("ordinal", descending=True).over("row"),
        fold=pl.col("structure").replace_strict(fold_of, return_dtype=pl.Int64),
    )
    joined = frame.join(
        pl.read_parquet(cli.rerank / "candidates.parquet").select(
            "row", "key", *STATISTICS
        ),
        on=["row", "key"],
        how="left",
    )
    held = []
    for fold in range(rerank.FOLDS):
        weights = rerank.fit_linear(joined.filter(pl.col("fold") != fold), rerank.DEPTH)
        held.append(
            rerank.ranks(rerank.fused(joined, rerank.DEPTH, weights), "fused").filter(
                pl.col("fold") == fold
            )
        )
    return pl.concat(held)


def union(folder: Path, members: pl.DataFrame) -> pl.DataFrame:
    return (
        pl.read_parquet(folder / "union.parquet")
        .filter(pl.col("regime") == "open")
        .join(
            pl.read_parquet(folder / "mist_features.parquet"),
            on=["structure", "library", "smiles"],
            how="left",
        )
        .with_columns(pl.col(name).fill_null(0.0) for name in bet4.MIST_FEATURES)
        .pipe(priors.membership, members)
    )


def refits(
    wide: Path, folder: Path, members: pl.DataFrame, variants: dict
) -> tuple[pl.DataFrame, dict]:
    found = pl.read_parquet(wide / "reranked.parquet").with_columns(
        version_3=pl.when(pl.col("regime") == "matched")
        .then(pl.col("score"))
        .otherwise(pl.col("fused"))
    )
    extended = union(folder, members)
    kept = rerank.ranks(
        found.filter(~pl.col("row").is_in(extended["row"].unique().implode())),
        "version_3",
    )
    results = {}
    for name, names in variants.items():
        ranked, _ = bet4.held_out(extended, names)
        results[name] = pl.concat([ranked, kept])
        print(name, json.dumps(rerank.summary(results[name], "reciprocal")), flush=True)
    return found, results


def groups(rows: pl.DataFrame) -> dict:
    novel = pl.col("novel")
    second = pl.col("class") == "class 2"
    undocumented = ~pl.col("documented")
    coconut = pl.col("coconut")
    return {
        "class 1, novel": novel & (pl.col("class") == "class 1"),
        "class 3, novel": novel & (pl.col("class") == "class 3"),
        "class 2, novel undocumented": novel & second & undocumented,
        "class 2, novel undocumented, COCONUT": novel & second & undocumented & coconut,
        "class 2, novel undocumented, not COCONUT": novel
        & second
        & undocumented
        & ~coconut,
        "class 2, novel, COCONUT": novel & second & coconut,
        "class 2, COCONUT": second & coconut,
        "class 2, not COCONUT": second & ~coconut,
    }


def means(rows: pl.DataFrame, versions: list[str]) -> dict:
    return {
        name: {
            "rows": rows.filter(mask).height,
            **{
                version: float(rows.filter(mask)[version].mean())
                for version in versions
            },
        }
        for name, mask in groups(rows).items()
    }


def metrics(table: dict, version: str) -> dict:
    first = table["class 1, novel"][version]
    third = table["class 3, novel"][version]
    board = table["class 2, novel undocumented"][version]
    yes = table["class 2, novel undocumented, COCONUT"][version]
    no = table["class 2, novel undocumented, not COCONUT"][version]
    mixed = COCONUT_SHARE * yes + (1 - COCONUT_SHARE) * no
    every = table["class 2, COCONUT"][version]
    novel = table["class 2, novel, COCONUT"][version]
    found = {}
    for label, (w1, w2, w3) in WEIGHTS.items():
        found[f"{label} weights, board-like class 2"] = (
            w1 * first + w2 * board + w3 * third
        )
        found[f"{label} weights, class 2 novel undocumented COCONUT"] = (
            w1 * first + w2 * yes + w3 * third
        )
        found[f"{label} weights, class 2 80% COCONUT"] = (
            w1 * first + w2 * mixed + w3 * third
        )
        found[f"{label} weights, class 2 novel COCONUT"] = (
            w1 * first + w2 * novel + w3 * third
        )
        found[f"{label} weights, class 2 all COCONUT"] = (
            w1 * first + w2 * every + w3 * third
        )
    return found


def spread(rows: pl.DataFrame, first: str, second: str) -> dict:
    generator = np.random.default_rng(0)
    structures = rows["structure"].unique().sort().to_numpy()
    index = {value: position for position, value in enumerate(structures)}
    owner = np.array([index[value] for value in rows["structure"].to_list()])
    draws = []
    for _ in range(RESAMPLES):
        counts = np.bincount(
            generator.integers(0, len(structures), len(structures)),
            minlength=len(structures),
        )
        sample = rows.with_columns(weight=pl.Series(counts[owner].astype(np.float64)))
        table = {}
        for name, mask in groups(sample).items():
            part = sample.filter(mask)
            table[name] = {
                version: float(
                    (part[version] * part["weight"]).sum()
                    / max(part["weight"].sum(), 1)
                )
                for version in (first, second)
            }
        low, high = metrics(table, first), metrics(table, second)
        draws.append([high[name] - low[name] for name in low])
    return dict(zip(metrics(table, first), np.std(draws, axis=0).tolist(), strict=True))


def run(cli: BoardSplitCLI) -> None:
    torch.set_num_threads(4)
    cli.output.mkdir(parents=True, exist_ok=True)
    members = pl.read_parquet(cli.members)
    found, main = refits(
        cli.wide,
        cli.bet4,
        members,
        {"version 3 + bet 4": bet4.UNION, "version 4": V4, "version 5": V5},
    )
    _, joint = refits(
        cli.joint / "wide",
        cli.joint / "bet4",
        members,
        {"version 4 + joint list": V4, "version 5 + joint list": V5},
    )
    columns = {
        "no rerank": rerank.ranks(found, "score"),
        "version 1": version_1(cli),
        "version 2": rerank.ranks(found, "fused"),
        "version 3": rerank.ranks(found, "version_3"),
        **main,
        **joint,
    }
    coconut = np.load(cli.coconut)
    rows = (
        columns["no rerank"]
        .select("row", "structure", "class", "novel", "documented", "fold")
        .with_columns(
            coconut=pl.col("structure").map_batches(
                lambda values: pl.Series(coconut[values.to_numpy()] > 0)
            )
        )
    )
    for name, frame in columns.items():
        rows = rows.join(
            frame.select("row", pl.col("reciprocal").alias(name)), on="row", how="left"
        )
    rows = rows.sort("row")
    rows.write_parquet(cli.output / "rows.parquet")
    versions = list(columns)
    table = means(rows, versions)
    report = {
        "groups": table,
        "metrics": {version: metrics(table, version) for version in versions},
        "board": BOARD,
        "bootstrap sd of version 5 - version 3": spread(rows, "version 3", "version 5"),
        "bootstrap sd of version 4 + joint list - version 4": spread(
            rows, "version 4", "version 4 + joint list"
        ),
    }
    (cli.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(BoardSplitCLI)
