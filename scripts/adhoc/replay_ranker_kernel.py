import json
from pathlib import Path

import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder import batches, matching
from enveda_casmi.crossencoder.batches import TOKEN_BUDGET
from enveda_casmi.crossencoder.store import (
    DEPTH_LISTED,
    MEASURED_SPECTRA,
    MOLECULES,
)
from scripts.pipeline.predict_ranker import (
    PredictRankerCLI,
    checkpoint_options,
    ranker_lists,
)

TIMSTOF = Path("data/prepared/timstof-eval")
KERNEL_NOVO = Path("outputs/kaggle/ranker-inference/held-full-e4/result-check")
PREFIX = "tims_"
GUESSES = 25


class ReplayCLI(CLISettings):
    model_config = describe(
        "Local stand-in for the ranker check kernel on the pseudo-hidden tims_ molecules "
        "(data/prepared/timstof-eval): builds the truth-less test set and runs "
        "predict_ranker.py's stages once on CPU (set, references, encode, pool, the "
        "kernel's own joint_novo lists, candidates, GLACIER peaks), then scores each "
        "checkpoint's class-2 lists and reads truth first and MRR@25 by source "
        "(plant and plasma spike-ins, np-examples) against solution.csv. Writes "
        "replay.json"
    )

    checkpoints: dict[str, Path] = Field(description="Run name to ranker checkpoint")
    spectra: dict[str, int] = Field(
        default_factory=dict,
        description="Measured spectra a block per run name (training setting); the "
        "tree's MEASURED_SPECTRA when absent",
    )
    molecules: tuple[str, ...] = Field(
        default=(), description="timstof-eval molecule ids to keep; all when empty"
    )
    work: Path = Field(description="Directory for the replay set and its caches")
    joint: Path = Field(
        default=Path("outputs/kaggle/joint-novo-v4/dataset"),
        description="Folder of scripts.pipeline.export_joint",
    )
    glacier: Path = Field(
        default=Path("outputs/kaggle/glacier-rerank-v14/dataset/glacier.pt"),
        description="Fine-tuned ten-adduct GLACIER glacier.pt",
    )
    references: Path = Field(
        default=Path("outputs/kaggle/ranker-inference/bank-references"),
        description="Bank measured-peak store folder (bank-references)",
    )
    priors: Path = Field(
        default=Path("outputs/experiments/one-model-ranker/priors"),
        description="Folder with depositors.parquet and adducts.npz for candidate priors",
    )
    novo: tuple[Path, ...] = Field(
        default=(
            KERNEL_NOVO / "joint-novo-0.parquet",
            KERNEL_NOVO / "joint-novo-1.parquet",
        ),
        description="Kernel joint_novo.py outputs holding the tims_ molecules",
    )
    threads: int = Field(default=8, description="Torch threads")
    workers: int = Field(default=8, description="Decoding and featurization processes")

    def cli_cmd(self) -> None:
        run(self)


def staged(cli: ReplayCLI) -> Path:
    data = cli.work / "data"
    run_dir = cli.work / "run"
    if (run_dir / MOLECULES).exists():
        return run_dir
    data.mkdir(parents=True, exist_ok=True)
    keep = set(cli.molecules)
    test = pl.read_parquet(TIMSTOF / "test.parquet")
    if keep:
        test = test.filter(pl.col("molecule_id").is_in(list(keep)))
    names = test["molecule_id"].unique(maintain_order=True)
    test.with_columns(molecule_id=pl.lit(PREFIX) + pl.col("molecule_id")).write_parquet(
        data / "test.parquet"
    )
    pl.read_csv(TIMSTOF / "sample_submission.csv").filter(
        pl.col("molecule_id").is_in(names.implode())
    ).with_columns(molecule_id=pl.lit(PREFIX) + pl.col("molecule_id")).write_csv(
        data / "sample_submission.csv"
    )
    prefixed = (PREFIX + names).to_list()
    novo = []
    for index, path in enumerate(cli.novo):
        target = cli.work / f"novo-{index}.parquet"
        pl.read_parquet(path).filter(
            pl.col("molecule_id").is_in(prefixed)
        ).write_parquet(target)
        novo.append(target)
    first = next(iter(cli.checkpoints.values()))
    PredictRankerCLI(
        _cli_parse_args=False,
        joint=cli.joint,
        checkpoint=first,
        novo=tuple(novo),
        glacier=cli.glacier,
        references=cli.references,
        priors=cli.priors,
        output=cli.work / "submission-first.csv",
        work=run_dir,
        data_root=data,
        device="cpu",
        threads=cli.threads,
        workers=cli.workers,
    ).cli_cmd()
    return run_dir


def run(cli: ReplayCLI) -> None:
    torch.set_num_threads(cli.threads)
    run_dir = staged(cli)
    solution = pl.read_csv(TIMSTOF / "solution.csv").with_columns(
        molecule_id=pl.lit(PREFIX) + pl.col("molecule_id")
    )
    sources = pl.read_parquet(TIMSTOF / "molecules.parquet").select(
        molecule_id=pl.lit(PREFIX) + pl.col("molecule_id"), source="source"
    )
    present = set(pl.read_parquet(run_dir / MOLECULES)["molecule_id"].to_list())
    answers = {
        name: metric_key(smiles)
        for name, smiles in solution.iter_rows()
        if name in present
    }
    keys = {}
    summary = {}
    rows = []
    for name, checkpoint in cli.checkpoints.items():
        batches.MEASURED_SPECTRA = matching.MEASURED_SPECTRA = cli.spectra.get(
            name, MEASURED_SPECTRA
        )
        options = checkpoint_options(checkpoint)
        depth = options.get("depth", DEPTH_LISTED)
        ranked = ranker_lists(
            run_dir, checkpoint, options, depth, TOKEN_BUDGET, torch.device("cpu")
        )
        for molecule, answer in answers.items():
            item = ranked.get(molecule)
            guesses = []
            for smiles in (item.smiles if item is not None else [])[:GUESSES]:
                if smiles not in keys:
                    keys[smiles] = metric_key(smiles)
                guesses.append(keys[smiles])
            rank = guesses.index(answer) + 1 if answer in guesses else 0
            rows.append({"run": name, "molecule_id": molecule, "rank": rank})
    batches.MEASURED_SPECTRA = matching.MEASURED_SPECTRA = MEASURED_SPECTRA
    table = (
        pl.DataFrame(rows)
        .join(sources, on="molecule_id")
        .with_columns(
            reciprocal=pl.when(pl.col("rank") > 0)
            .then(1 / pl.col("rank"))
            .otherwise(0.0),
            first=(pl.col("rank") == 1).cast(pl.Float64),
        )
    )
    table.write_parquet(cli.work / "replay-ranks.parquet")
    grouped = (
        pl.concat(
            [
                table.with_columns(source=pl.lit("all")),
                table.with_columns(
                    source=pl.when(pl.col("source").str.contains("spike"))
                    .then(pl.lit("spike-ins"))
                    .otherwise(pl.col("source"))
                ),
            ]
        )
        .group_by("run", "source")
        .agg(
            molecules=pl.len(),
            mrr=pl.col("reciprocal").mean(),
            first=pl.col("first").mean(),
        )
        .sort("source", "run")
    )
    for record in grouped.iter_rows(named=True):
        summary.setdefault(record["run"], {})[record["source"]] = {
            "molecules": record["molecules"],
            "mrr": record["mrr"],
            "first": record["first"],
        }
    (cli.work / "replay.json").write_text(json.dumps(summary, indent=2))
    with pl.Config(tbl_rows=40, tbl_width_chars=160, float_precision=3):
        print(grouped)


if __name__ == "__main__":
    CliApp.run(ReplayCLI)
