import json
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.store import (
    GUESSES,
    MOLECULES,
    READ_FOLD,
    WORLDS,
    candidate_file,
    pack_directory,
)
from enveda_casmi.evaluation.metrics import CLASS_PRIOR, CLASSES, board_like_mrr

BASE = "base"
TIMSTOF = 0.5
UNSURE = 0.9
KEYS = ["molecule", "world"]
SLICES = {
    "all": pl.lit(True),
    "timsTOF": pl.col("timstof_share") > TIMSTOF,
    f"best spectral score under {UNSURE}": pl.col("best_spectral") < UNSURE,
}
NOVEL = pl.col("novel") & ~pl.col("massspecgym_train")
GROUPS = {
    "Class 1 novel MRR@25 ↑": (0, NOVEL),
    "Class 1 novel, exact copy MRR@25 ↑": (0, NOVEL & pl.col("exact_copy")),
    "Class 1 novel, no exact copy MRR@25 ↑": (
        0,
        NOVEL & ~pl.col("exact_copy"),
    ),
    "Class 2 novel undocumented MRR@25 ↑": (
        1,
        NOVEL & ~pl.col("documented"),
    ),
    "Class 2 novel MRR@25 ↑": (1, NOVEL),
    "Class 3 novel MRR@25 ↑": (2, NOVEL),
}
BOARD = "Board-like MRR@25 ↑"


def reciprocals(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    target = frame.filter("truth").select(*KEYS, target=pl.col(column))
    return (
        frame.join(target, on=KEYS, how="left")
        .group_by(KEYS)
        .agg(
            truths=pl.col("truth").sum(),
            finite=pl.col("target").first().is_finite(),
            rank=1 + ((pl.col(column) >= pl.col("target")) & ~pl.col("truth")).sum(),
        )
        .select(
            *KEYS,
            "truths",
            listed=pl.col("truths") > 0,
            rr=pl.when(
                (pl.col("truths") > 0) & pl.col("finite") & (pl.col("rank") <= GUESSES)
            )
            .then(1 / pl.col("rank"))
            .otherwise(0.0),
        )
    )


def paired(part: pl.DataFrame, run: str, against: str) -> tuple[float, float]:
    gain = (part[run] - part[against]).to_numpy()
    error = gain.std(ddof=1) / np.sqrt(len(gain)) if len(gain) > 1 else float("nan")
    return float(100 * gain.mean()), float(100 * error)


def board_paired(kept: pl.DataFrame, run: str, against: str) -> tuple[float, float]:
    weights = dict(zip(CLASSES, CLASS_PRIOR, strict=True))
    influence = (
        kept.with_columns(gain=pl.col(run) - pl.col(against))
        .with_columns(
            share=pl.col("class").replace_strict(weights, return_dtype=pl.Float64)
            / pl.len().over("class"),
            centred=pl.col("gain") - pl.col("gain").mean().over("class"),
        )
        .group_by("molecule")
        .agg(part=(pl.col("share") * pl.col("centred")).sum())
    )
    gain = board_like_mrr(kept, run) - board_like_mrr(kept, against)
    return float(100 * gain), float(100 * np.sqrt((influence["part"] ** 2).sum()))


def shared_lists(runs: dict[str, Path]) -> pl.DataFrame:
    found = [
        pl.read_parquet(path, columns=[*KEYS, "sid"])
        .with_columns(pl.col("molecule").cast(pl.Int32))
        .group_by(KEYS)
        .agg(pl.col("sid").sort())
        for path in runs.values()
    ]
    common = found[0]
    for other in found[1:]:
        common = (
            common.join(other, on=KEYS, suffix="_other")
            .filter(pl.col("sid") == pl.col("sid_other"))
            .drop("sid_other")
        )
    dropped = (
        pl.concat([item.select(KEYS) for item in found])
        .unique()
        .join(common, on=KEYS, how="anti")
    )
    print(
        "lists dropped by world:",
        dict(dropped.group_by("world").len().sort("world").iter_rows()),
        flush=True,
    )
    return common.select(KEYS)


class FoldReadCLI(CLISettings):
    model_config = describe(
        "Fold-0 decision read of the one-model ranker on train_crossencoder.py score "
        "--split heldout --fold k output: per (molecule, world) the reciprocal rank of "
        "the truth in the whole scored list (a list without the truth scores 0, ties "
        "counted against it, rank > 25 scores 0) for every labelled scores file and "
        "for the base order (the candidates' Bernoulli score, joined onto the same "
        "scored rows, so the gain is paired by molecule); reports board-like (novel, "
        "class 2 undocumented, board class weights) and the novel class rows (class 1 "
        "with and without exact copy, class 2 undocumented and all, class 3) on all "
        "fold molecules, on timsTOF ones (timstof_share > .5) and on lists whose best "
        "spectral-list score is under .9, with the truth-listed "
        "share, each run's gain over the base and over the first run in points ± the "
        "standard error by molecule; prints markdown tables and writes JSON"
    )

    runs: dict[str, Path] = Field(
        description='Scores parquets by label, as JSON: {"fold0-full-e4": "path", ...}'
    )
    root: Path = Field(description="Set directory (fold0/holdout)")
    pack: str = Field(description="Joint pack name the scores were made with")
    fold: int = Field(default=READ_FOLD, description="Inner fold the scores read")
    common_lists: bool = Field(
        default=False,
        description="Keep only the (molecule, world) lists whose scored candidates are "
        "the same in every run, for runs whose lists differ in a few lists "
        "(--reference-peaks); prints the lists dropped by world",
    )
    output: Path | None = Field(default=None, description="JSON report to write")

    def cli_cmd(self) -> None:
        if BASE in self.runs:
            raise ValueError(f"label {BASE} is the reference")
        molecules = (
            pl.read_parquet(self.root / MOLECULES)
            .with_row_index("molecule")
            .select(
                pl.col("molecule").cast(pl.Int32),
                "inner_fold",
                "novel",
                "massspecgym_train",
                "documented",
                "exact_copy",
                "timstof_share",
            )
        )
        held = molecules.filter(pl.col("inner_fold") == self.fold).select("molecule")
        pack = pack_directory(self.root, self.pack)
        labels = list(self.runs)
        common = None
        if self.common_lists:
            common = shared_lists(self.runs)
        lists = None
        rows = None
        for label, path in self.runs.items():
            scores = pl.read_parquet(
                path, columns=["molecule", "world", "sid", "truth", "score"]
            ).with_columns(pl.col("molecule").cast(pl.Int32))
            if common is not None:
                scores = scores.join(common, on=KEYS, how="semi")
            outside = scores.join(held, on="molecule", how="anti").height
            if outside:
                raise ValueError(f"{label}: {outside} rows outside fold {self.fold}")
            order = scores.select(*KEYS, "sid").sort(*KEYS, "sid")
            if lists is None:
                lists = order
                bernoulli = pl.concat(
                    pl.scan_parquet(pack / candidate_file(world))
                    .join(held.lazy(), on="molecule", how="semi")
                    .select(
                        "molecule",
                        pl.lit(world, pl.Int8).alias("world"),
                        "sid",
                        "bernoulli",
                        "spectral_score",
                    )
                    .collect()
                    for world in range(len(WORLDS))
                )
                based = scores.join(bernoulli, on=[*KEYS, "sid"], how="left")
                if based["bernoulli"].null_count():
                    raise ValueError("scored rows without a candidate row")
                rows = (
                    reciprocals(based, "bernoulli")
                    .rename({"rr": BASE})
                    .join(
                        based.group_by(KEYS).agg(
                            best_spectral=pl.col("spectral_score").max()
                        ),
                        on=KEYS,
                    )
                )
                if rows["truths"].max() > 1:
                    raise ValueError("a list holds more than one truth")
                rows = rows.drop("truths")
            elif not order.equals(lists):
                raise ValueError(f"{label} scored other lists than {labels[0]}")
            found = reciprocals(scores, "score").select(
                *KEYS, pl.col("rr").alias(label)
            )
            rows = rows.join(found, on=KEYS, how="left")
        rows = rows.join(molecules, on="molecule").with_columns(
            pl.col("world")
            .replace_strict(dict(enumerate(WORLDS)), return_dtype=pl.String)
            .alias("class")
        )
        columns = [BASE, *labels]
        report = {
            "fold": self.fold,
            "pack": self.pack,
            "runs": {k: str(v) for k, v in self.runs.items()},
        }
        for name, mask in SLICES.items():
            part = rows.filter(mask)
            entry = {}
            kept = part.filter(
                NOVEL & ((pl.col("class") != WORLDS[1]) | ~pl.col("documented"))
            )
            counts = {c: kept.filter(pl.col("class") == c).height for c in CLASSES}
            board = {
                "molecules": int(kept["molecule"].n_unique()),
                "rows": counts,
                "listed": board_like_mrr(
                    kept.with_columns(pl.col("listed").cast(pl.Float64)), "listed"
                )
                if all(counts.values())
                else None,
            }
            if all(counts.values()):
                for column in columns:
                    board[column] = board_like_mrr(kept, column)
                for label in labels:
                    board[f"{label} - {BASE}"] = board_paired(kept, label, BASE)
                    if label != labels[0]:
                        board[f"{label} - {labels[0]}"] = board_paired(
                            kept, label, labels[0]
                        )
            entry[BOARD] = board
            for row, (world, condition) in GROUPS.items():
                group = part.filter(pl.col("world") == world, condition)
                cell = {"rows": group.height}
                if group.height:
                    cell["listed"] = float(group["listed"].mean())
                    for column in columns:
                        cell[column] = float(group[column].mean())
                    for label in labels:
                        cell[f"{label} - {BASE}"] = paired(group, label, BASE)
                        cell[f"{label} - {labels[0]}"] = (
                            paired(group, label, labels[0])
                            if label != labels[0]
                            else None
                        )
                entry[row] = cell
            report[name] = entry
            print(table(name, entry, labels), flush=True)
        text = json.dumps(report, indent=2)
        if self.output is not None:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(text)


def table(name: str, entry: dict, labels: list[str]) -> str:
    head = ["Row", "Rows", "Listed ↑", f"{BASE} (reference)"]
    head += [f"{label} (vs {BASE})" for label in labels]
    head += [f"{label} − {labels[0]}" for label in labels[1:]]
    lines = [f"\n{name}", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row, cell in entry.items():
        size = cell["rows"]
        size = (
            f"{sum(size.values()):,} ({cell['molecules']:,} molecules)"
            if isinstance(size, dict)
            else f"{size:,}"
        )
        if BASE not in cell:
            lines.append(
                f"| {row} | {size} | " + " | ".join(["—"] * (len(head) - 2)) + " |"
            )
            continue
        values = [row, size, f"{cell['listed']:.3f}", f"{cell[BASE]:.3f}"]
        for label in labels:
            gain, error = cell[f"{label} - {BASE}"]
            values.append(f"{cell[label]:.3f} ({gain:+.1f} ± {error:.1f})")
        for label in labels[1:]:
            gain, error = cell[f"{label} - {labels[0]}"]
            values.append(f"{gain:+.1f} ± {error:.1f}")
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    CliApp.run(FoldReadCLI)
