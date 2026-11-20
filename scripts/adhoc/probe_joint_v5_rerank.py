import json
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc import probe_bet4_mist_rerank as bet4
from scripts.adhoc import probe_board_split as split
from scripts.adhoc import probe_forward_rerank as rerank

COCONUT_METRIC = "new weights, class 2 novel undocumented COCONUT"


class JointV5CLI(CLISettings):
    model_config = describe(
        "Version 5 (version 4 plus ChEBI, PubChemLite and log annotation-count "
        "membership) refitted 5-fold by structure on the open-regime union of each "
        "probe_joint_novo_rerank.py folder (wide/ and bet4/), on the molecules "
        "outside MassSpecGym training: board-like, the COCONUT metric (.17/.45/.38, "
        "class 2 = novel undocumented COCONUT truths, probe_board_split.py), novel "
        "and class means, and the bootstrap sd over structures of each run's gap to "
        "the first run (same rows required); writes rows.parquet and report.json"
    )

    runs: list[Path] = Field(description="probe_joint_novo_rerank.py output folders")
    members: Path = Field(description="members.parquet of build_database_members.py")
    coconut: Path = Field(description="coconut.npy of the labelled retrieval priors")
    output: Path = Field(description="Directory to write")

    def cli_cmd(self) -> None:
        run(self)


def version_5(folder: Path, members: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    found = pl.read_parquet(folder / "wide" / "reranked.parquet").with_columns(
        version_3=pl.when(pl.col("regime") == "matched")
        .then(pl.col("score"))
        .otherwise(pl.col("fused"))
    )
    extended = split.union(folder / "bet4", members)
    kept = rerank.ranks(
        found.filter(~pl.col("row").is_in(extended["row"].unique().implode())),
        "version_3",
    )
    ranked, weights = bet4.held_out(extended, split.V5)
    return pl.concat([ranked, kept]), weights


def run(cli: JointV5CLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=True)
    members = pl.read_parquet(cli.members)
    coconut = np.load(cli.coconut)
    names = [folder.name for folder in cli.runs]
    rows, weights = None, {}
    for name, folder in zip(names, cli.runs, strict=True):
        ranked, weights[name] = version_5(folder, members)
        if rows is None:
            rows = ranked.select(
                "row", "structure", "class", "novel", "documented", "fold"
            ).with_columns(
                coconut=pl.col("structure").map_batches(
                    lambda values: pl.Series(coconut[values.to_numpy()] > 0)
                )
            )
        joined = rows.join(
            ranked.select(
                "row", "structure", "class", pl.col("reciprocal").alias(name)
            ),
            on="row",
            how="full",
            coalesce=False,
        )
        if (
            joined.height != rows.height
            or joined["structure"].ne_missing(joined["structure_right"]).any()
        ):
            raise ValueError(f"{name} rows differ from {names[0]}")
        rows = joined.drop("row_right", "structure_right", "class_right")
    rows = rows.sort("row")
    rows.write_parquet(cli.output / "rows.parquet")
    table = split.means(rows, names)
    novel = pl.col("novel")
    report = {
        name: {
            **rerank.summary(rows.rename({name: "reciprocal"}), "reciprocal"),
            "coconut metric": split.metrics(table, name)[COCONUT_METRIC],
            "novel": float(rows.filter(novel)[name].mean()),
            "novel rows": rows.filter(novel).height,
            "groups": {group: values[name] for group, values in table.items()},
            "weights, all rows": weights[name],
        }
        for name in names
    }
    for name in names[1:]:
        sd = split.spread(rows, names[0], name)
        report[name][f"bootstrap sd of the gap to {names[0]}"] = {
            "board-like": sd["old weights, board-like class 2"],
            "coconut metric": sd[COCONUT_METRIC],
        }
    (cli.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    for name in names:
        print(
            name,
            json.dumps(
                {
                    key: value
                    for key, value in report[name].items()
                    if key not in ("groups", "weights, all rows")
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    CliApp.run(JointV5CLI)
