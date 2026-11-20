import json
from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import KEYS, STRUCTURES
from enveda_casmi.data.structures import key_codes
from enveda_casmi.inference.retrieval import ROWS
from scripts.adhoc import probe_bet4_mist_rerank as bet4
from scripts.adhoc import probe_forward_rerank as rerank

SOURCES = ("chebi", "lipidmaps", "pubchemlite")
MEMBERS = (*SOURCES, "annotations")
CODES = ["k1", "k2"]


class PriorsCLI(CLISettings):
    model_config = describe(
        "Audit and refit of database membership priors on the version 4 open-regime "
        "union (990 validation molecules outside MassSpecGym, 5-fold by structure, "
        "board weighting): ChEBI, LIPID MAPS and PubChemLite membership by metric key "
        "and the PubChemLite annotation-type count as extra features of the "
        "conditional logit, plus how often each truth is a member and how often it "
        "is absent from the pool, labelled and retrieval rows"
    )

    config: Path = Field(description="Experiment YAML file")
    wide: Path = Field(description="Output folder of probe_formula_wide_rerank.py")
    bet4: Path = Field(description="Output folder of probe_bet4_mist_rerank.py")
    members: Path = Field(description="members.parquet of build_database_members.py")
    output: Path = Field(description="Directory to write")

    def cli_cmd(self) -> None:
        run(self)


def membership(frame: pl.DataFrame, members: pl.DataFrame) -> pl.DataFrame:
    return frame.join(
        members.select("metric_key", *MEMBERS),
        left_on="key",
        right_on="metric_key",
        how="left",
    ).with_columns(
        *[pl.col(name).fill_null(False).cast(pl.Float64) for name in SOURCES],
        annotations=pl.col("annotations").fill_null(0).cast(pl.Float64).log1p(),
    )


def audit(config, found: pl.DataFrame, members: pl.DataFrame) -> dict:
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key"]
    ).with_row_index("structure")
    truths = (
        found.select("row", "structure", "class", "novel", "documented")
        .unique("row")
        .join(
            structures.with_columns(pl.col("structure").cast(pl.Int32)),
            on="structure",
        )
    )
    keys = pl.concat(
        [
            pl.read_parquet(config.pretraining_dir / KEYS),
            key_codes(
                pl.read_parquet(config.retrieval_dir / ROWS / STRUCTURES)["metric_key"]
            ),
        ]
    ).unique()
    truths = pl.concat(
        [truths, key_codes(truths["metric_key"])], how="horizontal"
    ).join(keys.with_columns(known=pl.lit(True)), on=CODES, how="left")
    truths = truths.join(
        members.select("metric_key", *SOURCES), on="metric_key", how="left"
    ).with_columns(
        *[pl.col(name).fill_null(False) for name in SOURCES],
        known=pl.col("known").fill_null(False),
    )
    board = truths.filter(
        pl.col("novel") & ((pl.col("class") != "class 2") | ~pl.col("documented"))
    )
    report = {}
    for name, part in (("all rows", truths), ("board rows", board)):
        report[name] = {
            "rows": part.height,
            "absent from pool and rows": int((~part["known"]).sum()),
            **{f"member {source}": int(part[source].sum()) for source in SOURCES},
            "member of any": int(
                part.select(pl.any_horizontal(*SOURCES)).to_series().sum()
            ),
            "absent but member of any": int(
                part.filter(~pl.col("known"))
                .select(pl.any_horizontal(*SOURCES))
                .to_series()
                .sum()
            ),
        }
    member_keys = (
        members.with_columns(key_codes(members["metric_key"]))
        .join(keys, on=CODES, how="anti")
        .join(structures, on="metric_key", how="anti")
    )
    report["member keys absent from pool and rows"] = {
        source: int(member_keys[source].sum()) for source in SOURCES
    }
    return report


def run(cli: PriorsCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=True)
    config = load_config(cli.config, overrides={"validation": {"molecules": 2048}})
    members = pl.read_parquet(cli.members)
    found = pl.read_parquet(cli.wide / "reranked.parquet").with_columns(
        version_3=pl.when(pl.col("regime") == "matched")
        .then(pl.col("score"))
        .otherwise(pl.col("fused"))
    )
    report = {"audit": audit(config, found, members)}
    print(json.dumps(report["audit"]), flush=True)
    union = (
        pl.read_parquet(cli.bet4 / "union.parquet")
        .filter(pl.col("regime") == "open")
        .join(
            pl.read_parquet(cli.bet4 / "mist_features.parquet"),
            on=["structure", "library", "smiles"],
            how="left",
        )
        .with_columns(pl.col(name).fill_null(0.0) for name in bet4.MIST_FEATURES)
        .pipe(membership, members)
    )
    truth = union.filter(pl.col("truth"))
    report["open union"] = {
        "candidates": union.height,
        **{
            f"{name} share, candidates / truths": [
                float(union[name].mean()),
                float(truth[name].mean()),
            ]
            for name in SOURCES
        },
        "mean log annotations, candidates / truths": [
            float(union["annotations"].mean()),
            float(truth["annotations"].mean()),
        ],
    }
    extended = union["row"].unique().implode()
    kept = rerank.ranks(found.filter(~pl.col("row").is_in(extended)), "version_3")
    v4 = (*bet4.UNION, *bet4.MIST_FEATURES)
    variants = {
        "version 4": v4,
        "version 4 + memberships": (*v4, *SOURCES),
        "version 4 + PubChemLite": (*v4, "pubchemlite", "annotations"),
        "version 4 + memberships + annotations": (*v4, *MEMBERS),
        "version 4 + ChEBI + PubChemLite": (*v4, "chebi", "pubchemlite", "annotations"),
    }
    for name, names in variants.items():
        ranked, weights = bet4.held_out(union, names)
        report[name] = rerank.summary(pl.concat([ranked, kept]), "reciprocal") | {
            "weights, all rows": weights
        }
        print(name, json.dumps(report[name]), flush=True)
    (cli.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    CliApp.run(PriorsCLI)
