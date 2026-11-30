from pathlib import Path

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
from enveda_casmi.evaluation.decoder_read import READS, DecoderReads
from enveda_casmi.training.pretraining import DecoderPretraining
from enveda_casmi.training.runs import (
    keep_metrics,
    resumed_step,
    run_trainer,
    write_run,
)

WEIGHTS = "decoder.pt"
CHECKPOINT_STEPS = 100_000


class PretrainOptions(ConfigOptions):
    model_config = describe(
        "Pretrain the graph decoder from fingerprints alone on "
        "COCONUT and a PubChem sample absent from the labelled data, shared by "
        "every fold; --cooldown-from anneals a run's checkpoint to zero. Every "
        "100k steps and at the end, de novo p̂ with the true fingerprint and formula "
        "on the role table's deciding slice goes to decoder-reads.jsonl"
    )
    run_id: str = Field(description="Run name under the output root")
    processes: int = Field(default=16, description="Worker processes for the cache")
    resume: bool = Field(
        default=False,
        description="Continue the named run from its last checkpoint with the run's "
        "saved config; a larger --pretraining.epochs extends a finished run",
    )
    cooldown_from: Path | None = Field(
        default=None,
        description="Lightning checkpoint of a decoder pretraining run; when set, "
        "start from its weights with a fresh optimizer, a fresh sampler seed and "
        "anneal linearly to zero",
    )
    cooldown_steps: int = Field(
        default=80_000, gt=0, description="Steps of the cooldown anneal"
    )
    cooldown_rate: float = Field(
        default=2e-4, gt=0, description="Learning rate the cooldown starts from"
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
    if (
        args.resume
        and args.cooldown_from is not None
        and resumed_step(run_dir / "checkpoints" / "last.ckpt") >= args.cooldown_steps
    ):
        raise ValueError(
            "--resume with --cooldown-from must continue a cooldown run before "
            "--cooldown-steps"
        )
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
    seed = config.seed + (args.cooldown_from is not None)
    if args.resume:
        seed += resumed_step(run_dir / "checkpoints" / "last.ckpt") + 1
    L.seed_everything(seed, workers=True)
    module = DecoderPretraining(resolved)
    limits = {}
    if args.cooldown_from is not None:
        state = torch.load(args.cooldown_from, map_location="cpu", weights_only=False)
        module.on_load_checkpoint(state)
        module.load_state_dict(state["state_dict"])
        module.cooldown = (args.cooldown_steps, args.cooldown_rate)
        limits["max_steps"] = args.cooldown_steps
    checkpoints = run_dir / "checkpoints"
    reads = DecoderReads(config, CHECKPOINT_STEPS, run_dir / READS)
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
            ),
            reads,
        ],
        **limits,
    )
    trainer.fit(module, ckpt_path=checkpoints / "last.ckpt" if args.resume else None)
    torch.save(module.decoder_state(), run_dir / WEIGHTS)
    reads.record(module, trainer.global_step)


if __name__ == "__main__":
    main()
