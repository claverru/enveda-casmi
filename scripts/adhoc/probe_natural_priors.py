import multiprocessing
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from rdkit import Chem, RDConfig, RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import metric_key
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import KEYS, STRUCTURES, CompactGraphs
from enveda_casmi.data.structures import key_codes
from enveda_casmi.evaluation.metrics import CLASS_PRIOR, CLASSES, board_like_mrr
from enveda_casmi.inference.ranking import FEATURES
from enveda_casmi.inference.retrieval import ROWS, graph_names
from scripts.tools.fit_candidate_scorer import THREADS, cross_validated

sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
import npscorer

WORKERS = max(1, (os.cpu_count() or 1) - 4)
NATURAL = ("np_score", "coconut_collections", "coconut_organism", "coconut_annotation")
MODEL = {}


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Do natural-product priors help the candidate scorer? CPU "
            "only, on validation tables of probe_candidate_tables.py: recovers each "
            "candidate's SMILES (labelled structures, retrieval rows, pool graphs, de "
            "novo lists of --unified), adds RDKit NP-likeness and COCONUT collection "
            "count, organism flag and annotation level, and compares the 5-fold linear "
            "scorer with and without them (per class, weighted, board-like)"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    tables: Path = Field(description="Validation tables.parquet")
    unified: Path = Field(description="Run folder whose rows.parquet has novo_smiles")


def np_score(smiles: str | None) -> float:
    RDLogger.DisableLog("rdApp.*")
    if "model" not in MODEL:
        MODEL["model"] = npscorer.readNPModel()
    molecule = None if smiles is None else Chem.MolFromSmiles(smiles)
    return np.nan if molecule is None else npscorer.scoreMol(molecule, MODEL["model"])


def keyed(smiles: str) -> str | None:
    RDLogger.DisableLog("rdApp.*")
    return metric_key(smiles)


def candidate_smiles(config, keys: pl.Series, unified: Path) -> pl.DataFrame:
    wanted = pl.DataFrame({"key": keys.unique()})
    labelled = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
    )
    rows = pl.read_parquet(
        config.retrieval_dir / ROWS / STRUCTURES, columns=["metric_key", "smiles"]
    )
    novo = (
        pl.read_parquet(unified / "rows.parquet", columns=["novo_keys", "novo_smiles"])
        .explode("novo_keys", "novo_smiles")
        .drop_nulls()
        .rename({"novo_keys": "metric_key", "novo_smiles": "smiles"})
    )
    known = pl.concat([labelled, rows, novo]).unique("metric_key", keep="first")
    found = wanted.join(known.rename({"metric_key": "key"}), on="key", how="left")
    missing = found.filter(pl.col("smiles").is_null())["key"]
    pool = pl.read_parquet(config.pretraining_dir / KEYS).with_row_index("pool")
    located = pl.concat(
        [pl.DataFrame({"key": missing}), key_codes(missing)], how="horizontal"
    )
    located = located.join(pool, on=["k1", "k2"])
    graphs = CompactGraphs(config.pretraining_dir, config.fingerprint.bits)
    decoded = graph_names(graphs, located["pool"].to_numpy().astype(np.int64))
    pooled = pl.DataFrame(
        {"key": located["key"], "decoded": [smiles for smiles, _ in decoded]}
    )
    return found.join(pooled, on="key", how="left").select(
        "key", smiles=pl.coalesce("smiles", "decoded")
    )


def coconut_table(config) -> pl.DataFrame:
    with (
        zipfile.ZipFile(config.paths.coconut) as archive,
        archive.open(archive.namelist()[0]) as file,
    ):
        table = pl.read_csv(
            file.read(),
            columns=[
                "canonical_smiles",
                "collections",
                "organisms",
                "annotation_level",
            ],
            infer_schema_length=0,
        ).drop_nulls("canonical_smiles")
    with multiprocessing.Pool(WORKERS) as workers:
        keys = list(
            tqdm(
                workers.imap(keyed, table["canonical_smiles"].to_list(), chunksize=512),
                total=table.height,
                desc="coconut keys",
            )
        )
    return (
        table.with_columns(key=pl.Series(keys))
        .drop_nulls("key")
        .group_by("key")
        .agg(
            coconut_collections=pl.col("collections")
            .str.split("|")
            .flatten()
            .drop_nulls()
            .n_unique()
            .cast(pl.Float64),
            coconut_organism=pl.col("organisms").is_not_null().any().cast(pl.Float64),
            coconut_annotation=pl.col("annotation_level")
            .cast(pl.Float64)
            .max()
            .add(1.0),
        )
    )


def summary(ranks: pl.DataFrame) -> list[float]:
    means = [
        ranks.filter(pl.col("class") == name)["reciprocal"].mean() for name in CLASSES
    ]
    return [
        *means,
        float(np.dot(CLASS_PRIOR, means)),
        board_like_mrr(ranks, "reciprocal"),
    ]


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    torch.set_num_threads(THREADS)
    frame = pl.read_parquet(args.tables).sort("row")
    smiles = candidate_smiles(config, frame["key"], args.unified)
    with multiprocessing.Pool(WORKERS) as workers:
        scores = list(
            tqdm(
                workers.imap(np_score, smiles["smiles"].to_list(), chunksize=256),
                total=smiles.height,
                desc="np score",
            )
        )
    natural = smiles.with_columns(np_score=pl.Series(scores)).join(
        coconut_table(config), on="key", how="left"
    )
    missing = natural["np_score"].is_nan().sum() + natural["np_score"].is_null().sum()
    mean = float(natural["np_score"].fill_nan(None).mean())
    natural = natural.with_columns(
        pl.col("np_score").fill_nan(None).fill_null(mean),
        *(pl.col(name).fill_null(0.0) for name in NATURAL[1:]),
    )
    frame = frame.join(natural.drop("smiles"), on="key", how="left")
    truths = (
        frame.filter("truth")
        .group_by("class")
        .agg(pl.col("np_score").mean())
        .sort("class")
    )
    others = frame.filter(~pl.col("truth")).select(pl.col("np_score").mean()).item()
    lines = [
        "# Natural-product priors",
        "",
        f"tables {args.tables}; candidate keys {smiles.height:,}, without SMILES or score "
        f"{missing:,}; mean NP-likeness of truths by class "
        + ", ".join(f"{name} {value:.2f}" for name, value in truths.iter_rows())
        + f", of other candidates {others:.2f}",
        "",
        "| Features | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | board-like ↑ |",
        "|---|---|---|---|---|---|",
    ]
    for label, names in (
        ("current", list(FEATURES)),
        ("+ NP-likeness", [*FEATURES, "np_score"]),
        ("+ COCONUT fields", [*FEATURES, *NATURAL[1:]]),
        ("+ both", [*FEATURES, *NATURAL]),
    ):
        inputs = frame.select(names).to_numpy().astype(np.float64)
        ranks = cross_validated(frame, inputs, CLASS_PRIOR)
        lines.append(
            f"| {label} | "
            + " | ".join(f"{value:.3f}" for value in summary(ranks))
            + " |"
        )
        print(lines[-1], flush=True)
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
