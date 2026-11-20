import os
from pathlib import Path

import polars as pl

from enveda_casmi.chemistry import metric_key
from scripts.adhoc import probe_gbdt_class2 as probe

SOURCE = Path("outputs/experiments/gbdt-class2")
NOVO = Path("outputs/experiments/novo-refresh")
OUTPUT = Path("outputs/experiments/gbdt-novo")
GUESSES = 25
NAMES = ("in_novo", "novo_share", "novo_reciprocal", "novo_top_share")


def novo_lists() -> pl.DataFrame:
    validation = pl.read_parquet(NOVO / "validation" / "novo-64.parquet").select(
        molecule=pl.format("v{}-{}", "structure", "library"),
        keys=pl.col("novo_keys").list.head(GUESSES),
        counts=pl.col("novo_counts").list.head(GUESSES),
        samples="samples",
    )
    e180 = pl.read_parquet(NOVO / "e180.parquet")
    keys = [
        [key for key in (metric_key(text) for text in texts[:GUESSES])]
        for texts in e180["novo_smiles"].to_list()
    ]
    e180 = e180.select(
        molecule="molecule_id",
        keys=pl.Series(keys, dtype=pl.List(pl.String)),
        counts=pl.col("novo_counts").list.head(GUESSES),
        samples="samples",
    )
    return pl.concat([validation, e180])


def refreshed(table: pl.DataFrame, lists: pl.DataFrame) -> pl.DataFrame:
    exploded = (
        lists.with_columns(rank=pl.int_ranges(pl.col("keys").list.len()))
        .explode("keys", "counts", "rank")
        .drop_nulls("keys")
        .unique(["molecule", "keys"], keep="first")
        .select(
            "molecule",
            key="keys",
            new_share=pl.col("counts") / pl.col("samples"),
            new_reciprocal=1 / (pl.col("rank") + 1),
        )
    )
    tops = lists.select(
        "molecule",
        new_top=pl.col("counts").list.first().fill_null(0) / pl.col("samples"),
    )
    covered = lists["molecule"].unique()
    joined = table.join(exploded, on=["molecule", "key"], how="left").join(
        tops, on="molecule", how="left"
    )
    inside = pl.col("molecule").is_in(covered.implode())
    return joined.with_columns(
        in_novo=pl.when(inside)
        .then(pl.col("new_share").is_not_null().cast(pl.Float64))
        .otherwise(pl.col("in_novo")),
        novo_share=pl.when(inside)
        .then(pl.col("new_share").fill_null(0.0))
        .otherwise(pl.col("novo_share")),
        novo_reciprocal=pl.when(inside)
        .then(pl.col("new_reciprocal").fill_null(0.0))
        .otherwise(pl.col("novo_reciprocal")),
        novo_top_share=pl.when(inside)
        .then(pl.col("new_top").fill_null(0.0))
        .otherwise(pl.col("novo_top_share")),
    ).drop("new_share", "new_reciprocal", "new_top")


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    lists = novo_lists()
    for name in ("table-plain.parquet", "table-pool.parquet"):
        table = pl.read_parquet(SOURCE / name)
        found = refreshed(table, lists)
        print(
            name,
            "rows covered",
            found.filter(pl.col("molecule").is_in(lists["molecule"].implode()))[
                "row"
            ].n_unique(),
            "truths in the new lists",
            found.filter(pl.col("truth") & (pl.col("in_novo") > 0))["row"].n_unique(),
            flush=True,
        )
        found.select(table.columns).write_parquet(OUTPUT / name)
    for name in ("scores-plain.parquet", "scores-pool.parquet"):
        target = OUTPUT / name
        if target.exists():
            os.remove(target)
    probe.ARMS = ("s15", "gbdt_all")
    cli = probe.GbdtCLI.model_construct(
        **(
            probe.GbdtCLI.model_construct().model_dump()
            | {"stage": "scorer", "output": OUTPUT, "workers": 4}
        )
    )
    probe.scorer_stage(cli)


if __name__ == "__main__":
    main()
