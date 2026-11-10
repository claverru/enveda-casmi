import polars as pl
import pytorch_lightning as L
import torch
import yaml
from pydantic import Field
from pytorch_lightning.callbacks import ModelCheckpoint

from enveda_casmi.cli import describe
from enveda_casmi.config import (
    ConfigOptions,
    ExperimentConfig,
    load_config,
    parse_experiment_arguments,
)
from enveda_casmi.data.dataset import MANIFEST
from enveda_casmi.data.sources import labelled_keys, pretraining_batches
from enveda_casmi.data.structures import describe_missing, write_from_store
from enveda_casmi.training.pretraining import DecoderPretraining
from enveda_casmi.training.runs import keep_metrics, run_trainer, write_run

WEIGHTS = "decoder.pt"
CHECKPOINT_STEPS = 100_000


class PretrainOptions(ConfigOptions):
    model_config = describe(
        "Pretrain the graph decoder from fingerprints alone on "
        "COCONUT and a PubChem sample absent from the labelled data, shared by "
        "every fold"
    )
    run_id: str = Field(description="Run name under the output root")
    processes: int = Field(default=16, description="Worker processes for the cache")
    resume: bool = Field(
        default=False,
        description="Continue the named run from its last checkpoint with the run's "
        "saved config; a larger --pretraining.epochs extends a finished run",
    )


def build_cache(config: ExperimentConfig, processes: int) -> None:
    if (config.pretraining_dir / MANIFEST).exists():
        return
    smiles = pl.concat(list(pretraining_batches(config)), rechunk=False)
    store = config.described_dir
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
