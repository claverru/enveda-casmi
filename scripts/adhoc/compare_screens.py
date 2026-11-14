from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.training.lightning import RELATIVE_SIMILARITY

ROWS = (
    ("true mass ↑", "true_mass", "all"),
    ("true mass, novel ↑", "true_mass", "novel"),
    ("bit recall ↑", "bit_recall", "all"),
    ("bit recall, novel ↑", "bit_recall", "novel"),
    ("bit precision, novel ↑", "bit_precision", "novel"),
    ("false-token strength, novel ↓", "strength_false", "novel"),
    ("formula top-1 ↑", "formula_top1", "all"),
)
ISOMERS = (("all", None), ("novel", "novel"), ("relative", "relative"))


class CompareCLI(CLISettings):
    model_config = describe(
        "Pairs two encoder-only screens by molecule (library, structure) at one epoch "
        "of their fold-0 validation rows: true mass, novel bit recall, precision and "
        "false-token strength, formula top-1 and the logged val/retrieval; with "
        "--reads, the isomer reciprocal rank of two validate_rank_baseline.py runs "
        "(all, novel, relative). Prints a markdown table"
    )

    base: str = Field(description="Run id of the reference screen")
    new: str = Field(description="Run id of the compared screen")
    epoch: int = Field(default=4, description="Epoch to compare")
    reads: tuple[str, ...] = Field(
        default=(), description="Two validate_rank_baseline.py run ids, base then new"
    )

    def cli_cmd(self) -> None:
        run(self)


def subset(frame: pl.DataFrame, part: str | None) -> pl.DataFrame:
    if part == "novel":
        return frame.filter(pl.col("nearest") < RELATIVE_SIMILARITY)
    if part == "relative":
        return frame.filter(pl.col("nearest") >= RELATIVE_SIMILARITY)
    return frame


def paired(frame: pl.DataFrame, column: str) -> str:
    first = frame[column].cast(pl.Float64).to_numpy()
    second = frame[f"{column}_new"].cast(pl.Float64).to_numpy()
    keep = ~(np.isnan(first) | np.isnan(second))
    difference = second[keep] - first[keep]
    error = difference.std() / np.sqrt(max(len(difference), 1))
    return (
        f"{first[keep].mean():.3f} | {second[keep].mean():.3f} | "
        f"{difference.mean():+.3f} ± {error:.3f}"
    )


def last_rows(run_id: str) -> pl.DataFrame:
    files = sorted(
        Path(f"outputs/training/{run_id}/validation").glob("epoch-*.parquet")
    )
    return pl.read_parquet(files[-1]).filter(pl.col("rank_candidates") > 1)


def run(cli: CompareCLI) -> None:
    keys = ["library", "structure"]
    frames = [
        pl.read_parquet(
            f"outputs/training/{run_id}/fold-0/validation/epoch-{cli.epoch}.parquet"
        )
        for run_id in (cli.base, cli.new)
    ]
    joined = frames[0].join(frames[1], on=keys, suffix="_new")
    print(f"{joined.height} molecules paired, epoch {cli.epoch}\n")
    print(f"| Metric | {cli.base} | {cli.new} | paired |\n|---|---|---|---|")
    for name, column, part in ROWS:
        print(f"| {name} | {paired(subset(joined, part), column)} |")
    values = []
    for run_id in (cli.base, cli.new):
        logged = pl.read_csv(
            f"outputs/training/{run_id}/fold-0/metrics/metrics.csv",
            infer_schema_length=0,
        ).filter(pl.col("val/retrieval").is_not_null())
        values.append(float(logged["val/retrieval"][cli.epoch]))
    print(f"| retrieval loss ↓ | {values[0]:.4f} | {values[1]:.4f} | |")
    if len(cli.reads) == 2:
        reads = [last_rows(run_id) for run_id in cli.reads]
        isomers = reads[0].join(reads[1], on=keys, suffix="_new")
        for name, part in ISOMERS:
            part_rows = subset(isomers, part)
            print(
                f"| isomer reciprocal rank, {name} ({part_rows.height}) ↑ | "
                f"{paired(part_rows, 'fingerprint_rr')} |"
            )


if __name__ == "__main__":
    CliApp.run(CompareCLI)
