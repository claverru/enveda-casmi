from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

ROOT = Path("outputs/experiments/one-model-ranker/fold0/holdout")
DEPOSITORS = Path("data/prepared/depositors-v2/depositors.parquet")
CLASSES = (
    "natural_products",
    "wikidata",
    "metabolomes",
    "spectral",
    "exposome",
    "medchem",
    "patents",
    "literature",
    "vendors",
    "depositors",
)
EXISTING = ("coconut", "chebi", "pubchemlite", "substances", "articles", "old_cid")
FEATURES = CLASSES + EXISTING
FLAGS = ("coconut", "chebi", "pubchemlite")


SLICES = {
    "all": pl.lit(True),
    "novel undocumented": pl.col("novel") & ~pl.col("documented"),
    "coconut": pl.col("coconut_molecule"),
    "not enamine": ~pl.col("enamine"),
    "np examples": pl.col("np_examples"),
    "gnps, massbank, mona": pl.col("library").is_in(["gnps", "massbank", "mona"]),
    "enveda-180": pl.col("library") == "enveda-180",
}


def auc(name: str, flag: bool) -> pl.Expr:
    truth, decoy = pl.col(f"{name}_truth"), pl.col(name)
    if flag:
        truth, decoy = truth > 0, decoy > 0
    return ((truth > decoy).cast(pl.Float64) + 0.5 * (truth == decoy)).alias(name)


class ReadCLI(CLISettings):
    model_config = describe(
        "Coverage of the depositor classes on fold-0 class-2 candidate lists and "
        "within-list truth against same-formula decoy separation on counts and on "
        "presence flags, raw, with the SID-count bin held fixed, and with the bin "
        "and the COCONUT, ChEBI and PubChemLite flags held fixed"
    )

    root: Path = Field(default=ROOT, description="Fold-0 hold-out ranker root")
    depositors: Path = Field(default=DEPOSITORS, description="Depositor table")
    pack: str = Field(default="roles", description="Joint pack name")
    world: int = Field(default=2, description="Candidate table class (1, 2 or 3)")
    fold: int = Field(default=0, description="Inner fold to read")

    def cli_cmd(self) -> None:
        pl.Config.set_tbl_rows(40)
        pl.Config.set_tbl_cols(20)
        pl.Config.set_tbl_width_chars(250)
        structures = (
            pl.scan_parquet(self.root / "structures.parquet")
            .select(
                "sid",
                "key",
                "formula",
                "coconut",
                "chebi",
                "pubchemlite",
                "substances",
                "articles",
                old_cid=-pl.col("log_cid"),
            )
            .join(pl.scan_parquet(self.depositors), on="key", how="left")
            .with_columns(pl.col(name).fill_null(0) for name in CLASSES)
            .with_columns(
                (
                    pl.col(name).cast(pl.Float32).log1p()
                    if name in CLASSES
                    else pl.col(name)
                )
                for name in FEATURES
            )
        )
        molecules = (
            pl.read_parquet(self.root / "molecules.parquet")
            .with_row_index("molecule")
            .with_columns(pl.col("molecule").cast(pl.Int32))
            .rename({"coconut": "coconut_molecule"})
            .filter(pl.col("inner_fold") == self.fold)
        )
        candidates = (
            pl.scan_parquet(
                self.root
                / "packs"
                / self.pack
                / f"candidates-class{self.world}.parquet"
            )
            .select("molecule", "sid", "truth")
            .join(molecules.lazy().select("molecule"), on="molecule")
            .join(structures, on="sid")
            .collect(engine="streaming")
        )
        truths = candidates.filter("truth").drop("truth", "sid", "key")
        decoys = candidates.filter(~pl.col("truth")).join(
            truths.select(
                "molecule",
                "formula",
                *[pl.col(name).alias(f"{name}_truth") for name in FEATURES],
            ),
            on=["molecule", "formula"],
        )
        molecules = molecules.filter(
            pl.col("molecule").is_in(decoys["molecule"].unique().implode())
        )
        print(
            f"class {self.world} lists, fold {self.fold}: {candidates['molecule'].n_unique():,}"
            f" lists, {candidates.height:,} candidates, {truths.height:,} truths,"
            f" {molecules.height:,} lists with a truth and same-formula decoys,"
            f" {decoys.height:,} decoys"
        )
        coverage = pl.DataFrame(
            {
                "feature": list(CLASSES),
                "candidates": [float((candidates[n] > 0).mean()) for n in CLASSES],
                "truths": [float((truths[n] > 0).mean()) for n in CLASSES],
                "same-formula decoys": [float((decoys[n] > 0).mean()) for n in CLASSES],
            }
        )
        print("share with the class (> 0 depositors)")
        print(coverage)
        sids = pl.col("substances").round(0) == pl.col("substances_truth").round(0)
        held = pl.all_horizontal(
            sids, *[pl.col(flag) == pl.col(f"{flag}_truth") for flag in FLAGS]
        )
        modes = (("raw", pl.lit(True)), ("sids", sids), ("held", held))
        for flag in (False, True):
            rows = []
            for label, condition in SLICES.items():
                chosen = molecules.filter(condition).select("molecule")
                for mode, keep in modes:
                    frame = (
                        decoys.join(chosen, on="molecule")
                        .filter(keep)
                        .select("molecule", *[auc(name, flag) for name in FEATURES])
                        .group_by("molecule")
                        .mean()
                    )
                    rows.append(
                        {
                            "slice": label,
                            "pairs": mode,
                            "lists": frame.height,
                            **{name: frame[name].mean() for name in FEATURES},
                        }
                    )
            print(
                "within-list AUC on presence (> 0)"
                if flag
                else "within-list AUC on counts",
                "truth against same-formula decoys, mean over lists",
            )
            print(pl.DataFrame(rows).with_columns(pl.col(FEATURES).round(3)))
        for name, frame in (("truth", truths), ("same-formula decoy", decoys)):
            rows = frame.join(molecules, on="molecule")
            print(f"{name} share with the class, by slice")
            print(
                pl.concat(
                    [
                        rows.filter(condition).select(
                            slice=pl.lit(label),
                            rows=pl.len(),
                            **{
                                feature: (pl.col(feature) > 0).mean().round(3)
                                for feature in CLASSES
                            },
                        )
                        for label, condition in SLICES.items()
                    ]
                )
            )


if __name__ == "__main__":
    CliApp.run(ReadCLI)
