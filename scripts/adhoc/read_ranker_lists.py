import json
from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.store import (
    GUESSES,
    MATCHED_MINIMUM,
    STRUCTURES,
    WORLDS,
    candidate_file,
    pack_directory,
)

DEPTHS = (100, 200, 250)
DOCUMENTATION = (
    "coconut",
    "substances",
    "articles",
    "chebi",
    "pubchemlite",
    "annotations",
)


def kept(frame: pl.DataFrame, depth: int) -> pl.DataFrame:
    return frame.filter(
        ((pl.col("fingerprint_rank") >= 0) & (pl.col("fingerprint_rank") < depth))
        | (pl.col("spectral_rank") >= 0)
        | (pl.col("novo_rank") >= 0)
    )


def read_world(
    root: Path, pack: Path, world: int, members: pl.DataFrame, depth: int
) -> dict:
    frame = kept(pl.read_parquet(pack / candidate_file(world)), depth)
    if world == 0:
        members = members.join(
            frame.select("molecule").unique(), on="molecule", how="semi"
        )
    if not members.height:
        return {"molecules": 0}
    structures = pl.read_parquet(root / STRUCTURES, columns=["sid", *DOCUMENTATION])
    frame = frame.join(structures, on="sid", how="left").with_columns(
        documentation=sum(pl.col(name).fill_null(0.0) for name in DOCUMENTATION),
        place=pl.col("bernoulli").rank("max", descending=True).over("molecule"),
    )
    truths = frame.filter("truth").select(
        "molecule",
        "place",
        "novo",
        truth_documentation="documentation",
        truth_bernoulli="bernoulli",
    )
    sizes = frame.group_by("molecule").agg(
        pl.len().alias("size"),
        (pl.col("spectral_rank") >= 0).sum().alias("spectral"),
        pl.col("novo").sum().alias("novo_found"),
    )
    decoys = (
        frame.join(truths.select("molecule", "truth_documentation"), on="molecule")
        .filter(
            ~pl.col("truth")
            & (pl.col("documentation") >= pl.col("truth_documentation"))
        )
        .group_by("molecule")
        .len()
        .rename({"len": "matched"})
    )
    table = (
        members.join(sizes, on="molecule", how="left")
        .join(truths, on="molecule", how="left")
        .join(decoys, on="molecule", how="left")
        .with_columns(
            pl.col("size", "spectral", "novo_found", "matched").fill_null(0),
            listed=pl.col("place").is_not_null(),
        )
        .with_columns(
            rr=pl.when(pl.col("place") <= GUESSES)
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .fill_null(0.0)
        )
    )
    return {
        "molecules": table.height,
        "truth_listed": float(table["listed"].mean()),
        "truth_listed_novel": float(table.filter("novel")["listed"].mean())
        if table.filter("novel").height
        else None,
        "truth_in_novo": float(table["novo"].fill_null(False).mean()),
        "bernoulli_mrr25": float(table["rr"].mean()),
        "bernoulli_mrr25_novel": float(table.filter("novel")["rr"].mean())
        if table.filter("novel").height
        else None,
        "list_size_mean": float(table["size"].mean()),
        "spectral_candidates_mean": float(table["spectral"].mean()),
        "novo_candidates_mean": float(table["novo_found"].mean()),
        "lists_with_matched_decoys": float(
            (table.filter("listed")["matched"] >= MATCHED_MINIMUM).mean()
        )
        if table["listed"].any()
        else None,
    }


class ListsCLI(CLISettings):
    model_config = describe(
        "Stage 0a of the one-model ranker (CPU, polars only): per set, split and "
        "world, truth coverage of the pack's candidate lists at fingerprint-cut depths "
        "100, 200 and 250 (spectral and de novo candidates always listed), the plain "
        "Bernoulli base-score MRR@25 of those lists (ties against the truth), list "
        "sizes, de novo and spectral candidates, and the share of lists with at least "
        "4 decoys as documented as the truth (the prior-matched lists). Run on the "
        "tier A set (held-out and train splits) and on the validation set with the "
        "same pack to read the tier A against validation gap; writes the report as JSON"
    )

    sets: tuple[Path, ...] = Field(
        description="Set directories with the pack built, as a JSON list"
    )
    pack: str = Field(description="Joint pack name")
    splits: tuple[str, ...] = Field(
        default=("heldout", "validation"),
        description="Molecule splits as a JSON list (train lists without the "
        "truth are dropped by construction, so its coverage is inflated)",
    )
    output: Path = Field(description="JSON report to write")

    def cli_cmd(self) -> None:
        report = {}
        for root in self.sets:
            molecules = (
                pl.read_parquet(root / "molecules.parquet")
                .with_row_index("molecule")
                .with_columns(pl.col("molecule").cast(pl.Int32))
            )
            pack = pack_directory(root, self.pack)
            for split in self.splits:
                members = molecules.filter(pl.col("split") == split).select(
                    "molecule", "novel"
                )
                if not members.height:
                    continue
                for depth in DEPTHS:
                    for world, name in enumerate(WORLDS):
                        report[f"{root.name}/{split}/{name}/depth {depth}"] = (
                            read_world(root, pack, world, members, depth)
                        )
        text = json.dumps(report, indent=2)
        print(text, flush=True)
        self.output.write_text(text)


if __name__ == "__main__":
    CliApp.run(ListsCLI)
