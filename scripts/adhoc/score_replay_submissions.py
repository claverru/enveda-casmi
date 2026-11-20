import json
from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import parse_guesses, reciprocal_rank


class ScoreCLI(CLISettings):
    model_config = describe(
        "MRR@25 of kernel submission files on a replay set with answers "
        "(solution.csv and molecules.parquet with class, novel, documented): per "
        "class, novel and novel undocumented, top-1, and molecules each file wins "
        "or loses against the first; writes a JSON report"
    )

    root: Path = Field(description="Replay set directory")
    submissions: tuple[Path, ...] = Field(description="submission.csv files, JSON list")
    output: Path = Field(description="JSON report to write")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: ScoreCLI) -> None:
    molecules = pl.read_parquet(cli.root / "molecules.parquet")
    solution = pl.read_csv(cli.root / "solution.csv")
    keys = {}

    def key(text: str):
        if text not in keys:
            keys[text] = metric_key(text)
        return keys[text]

    answers = {name: key(text) for name, text in solution.iter_rows()}
    frame = molecules.select("molecule_id", "class", "novel", "documented")
    for path in cli.submissions:
        guesses = dict(pl.read_csv(path).iter_rows())
        frame = frame.with_columns(
            pl.Series(
                path.stem,
                [
                    reciprocal_rank(
                        [key(item) for item in parse_guesses(guesses.get(name, ""))],
                        answers[name],
                    )
                    for name in frame["molecule_id"]
                ],
            )
        )
    names = [path.stem for path in cli.submissions]
    subsets = {
        "all": pl.lit(True),
        "class 2": pl.col("class") == "class 2",
        "class 3": pl.col("class") == "class 3",
        "class 2 novel": (pl.col("class") == "class 2") & pl.col("novel"),
        "class 2 novel undocumented": (pl.col("class") == "class 2")
        & pl.col("novel")
        & ~pl.col("documented"),
    }
    report = {}
    for label, mask in subsets.items():
        part = frame.filter(mask)
        if part.height == 0:
            continue
        report[label] = {
            "molecules": part.height,
            **{name: round(float(part[name].mean()), 4) for name in names},
            **{
                f"{name} top-1": round(float((part[name] == 1).mean()), 4)
                for name in names
            },
        }
    first = names[0]
    report["against " + first] = {
        name: {
            "better": int((frame[name] > frame[first]).sum()),
            "worse": int((frame[name] < frame[first]).sum()),
        }
        for name in names[1:]
    }
    cli.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(ScoreCLI)
