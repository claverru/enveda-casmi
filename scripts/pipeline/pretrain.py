import gzip
import zipfile
from collections.abc import Iterator

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
import yaml
from pydantic import ConfigDict, Field
from pytorch_lightning.callbacks import ModelCheckpoint

from enveda_casmi.config import (
    ConfigOptions,
    ExperimentConfig,
    load_config,
    parse_experiment_arguments,
)
from enveda_casmi.data.dataset import MANIFEST, STRUCTURES
from enveda_casmi.training.pretraining import DecoderPretraining
from enveda_casmi.training.runs import keep_metrics, run_trainer, write_run
from scripts.pipeline.prepare import describe_missing, store_dir, write_from_store

WEIGHTS = "decoder.pt"
SAMPLE_BATCH = 5_000_000
CHECKPOINT_STEPS = 100_000


class PretrainOptions(ConfigOptions):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Pretrain the graph decoder from fingerprints alone on "
            "COCONUT and a PubChem sample absent from the labelled data, shared by "
            "every fold"
        }
    )
    run_id: str = Field(description="Run name under the output root")
    processes: int = Field(default=16, description="Worker processes for the cache")
    resume: bool = Field(
        default=False,
        description="Continue the named run from its last checkpoint with the run's "
        "saved config; a larger --pretraining.epochs extends a finished run",
    )


def coconut_smiles(config: ExperimentConfig) -> list[str]:
    path = config.paths.coconut
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as file:
        table = pl.read_csv(file.read(), columns=["canonical_smiles"])
    return table["canonical_smiles"].drop_nulls().to_list()


def pubchem_batches(config: ExperimentConfig) -> Iterator[pl.Series]:
    with gzip.open(config.paths.pubchem, "rt") as lines:
        total = sum(1 for _ in lines)
    wanted = min(config.pretraining.pubchem_molecules, total)
    random = np.random.default_rng(config.seed)
    chosen = np.zeros(total, dtype=bool)
    order = random.choice(total, total, replace=False, shuffle=False)
    chosen[order[total - wanted :]] = True
    del order
    batch = []
    with gzip.open(config.paths.pubchem, "rt") as lines:
        for index, line in enumerate(lines):
            if chosen[index]:
                batch.append(line.rstrip("\n").split("\t", 1)[1])
                if len(batch) == SAMPLE_BATCH:
                    yield pl.Series("smiles", batch, dtype=pl.String)
                    batch = []
    yield pl.Series("smiles", batch, dtype=pl.String)


def pretraining_batches(config: ExperimentConfig) -> Iterator[pl.Series]:
    yield pl.Series("smiles", coconut_smiles(config), dtype=pl.String)
    yield from pubchem_batches(config)


def pretraining_smiles(config: ExperimentConfig) -> pl.Series:
    return pl.concat(list(pretraining_batches(config)), rechunk=False)


def labelled_keys(config: ExperimentConfig) -> set[str]:
    labelled = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key"]
    )
    return set(labelled["metric_key"].to_list())


def build_cache(config: ExperimentConfig, processes: int) -> None:
    if (config.pretraining_dir / MANIFEST).exists():
        return
    smiles = pretraining_smiles(config)
    store = store_dir(config)
    describe_missing(store, smiles, config, processes)
    write_from_store(
        store,
        smiles.to_frame().lazy(),
        config.pretraining_dir,
        config,
        labelled_keys(config),
    )


def main() -> None:
    args, overrides = parse_experiment_arguments(PretrainOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    if args.resume:
        config = load_config(run_dir / "config.yaml", overrides=overrides)
        keep_metrics(run_dir)
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
        )
    else:
        build_cache(config, args.processes)
        run_dir.mkdir(parents=True, exist_ok=False)
        write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    resolved = config.model_dump(mode="json")
    L.seed_everything(config.seed, workers=True)
    module = DecoderPretraining(resolved)
    checkpoints = run_dir / "checkpoints"
    trainer = run_trainer(
        run_dir,
        config.trainer.precision,
        config.pretraining.epochs,
        [
            ModelCheckpoint(
                dirpath=checkpoints,
                filename="last",
                every_n_train_steps=CHECKPOINT_STEPS,
                enable_version_counter=False,
            )
        ],
    )
    trainer.fit(module, ckpt_path=checkpoints / "last.ckpt" if args.resume else None)
    torch.save(module.decoder_state(), run_dir / WEIGHTS)


if __name__ == "__main__":
    main()
