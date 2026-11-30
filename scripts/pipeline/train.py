from pathlib import Path

import pytorch_lightning as L
from pydantic import Field
from pytorch_lightning.callbacks import ModelCheckpoint

from enveda_casmi.cli import describe
from enveda_casmi.config import (
    ConfigOptions,
    load_config,
    merge,
    parse_experiment_arguments,
)
from enveda_casmi.evaluation.encoder_ood import EncoderOODCallback
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule
from enveda_casmi.training.runs import (
    COOLDOWN_SEED,
    LOADER_THREADS,
    configure_process,
    cooldown_start,
    cooldown_steps,
    keep_metrics,
    resumed_step,
    run_trainer,
    write_run,
)


class TrainOptions(ConfigOptions):
    model_config = describe(
        "Train on the role table's training role (--fold selects 0..fold_count-1, "
        "default 0) into a fresh named run at a constant "
        "rate after trainer.warmup_steps, reading the read fold and writing a full "
        "checkpoint (weights and AdamW state) every epoch; --cooldown-from branches a "
        "linear decay to zero from one of them into the run's cooldown/ folder, then "
        "reads it; a dotted flag overrides that field of the YAML"
    )

    run_id: str = Field(description="Run name under the output root")
    resume: bool = Field(
        default=False,
        description="Continue the named run from its last checkpoint with "
        "the run's saved config",
    )
    cooldown_from: Path | None = Field(
        default=None,
        description="Epoch checkpoint of the named run to branch a cooldown from",
    )
    cooldown_fraction: float = Field(
        default=0.1, gt=0, description="Cooldown length as a fraction of an epoch"
    )
    fold: int | None = Field(
        default=None,
        ge=0,
        description="Validation fold held out (0..fold_count-1); overrides validation.fold",
    )
    ood_val: bool = Field(
        default=False,
        description="Validate the encoder per epoch on the external OOD suites "
        "(bench-multims2, reframe-timstof, massbank-2026-np) in place of the read "
        "fold, stopping after 2 epochs below the best ood/score (mean of formula "
        "top-1 and bit recall); needs model.formula_head listfree",
    )


def main() -> None:
    configure_process(LOADER_THREADS)
    args, overrides = parse_experiment_arguments(TrainOptions)
    if args.fold is not None:
        overrides = merge(overrides, {"validation": {"fold": args.fold}})
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    if args.resume or args.cooldown_from is not None:
        config = load_config(run_dir / "config.yaml", overrides=overrides)
        resolved = config.model_dump(mode="json")
        resolved["paths"]["decoder_weights"] = None
        resolved["paths"]["encoder_weights"] = None
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        resolved = config.model_dump(mode="json")
        write_run(run_dir, args.config, overrides, resolved)
    if args.cooldown_from is not None:
        cool(args, config, resolved, run_dir)
        return
    checkpoint = run_dir / "checkpoints" / "last.ckpt" if args.resume else None
    seed = config.seed
    if args.resume:
        seed += resumed_step(checkpoint) + 1
    L.seed_everything(seed, workers=True)
    callbacks = [
        ModelCheckpoint(
            dirpath=run_dir / "checkpoints",
            filename="epoch-{epoch}",
            save_top_k=-1,
            save_last="link",
            enable_version_counter=False,
        )
    ]
    if args.ood_val:
        callbacks.append(EncoderOODCallback(config, run_dir, patience=2))
    trainer = run_trainer(
        run_dir,
        config.trainer.precision,
        config.trainer.epochs,
        callbacks,
        limit_train_batches=config.trainer.limit_train_batches,
        limit_val_batches=0 if args.ood_val else config.trainer.limit_val_batches,
        num_sanity_val_steps=0,
    )
    if args.resume:
        keep_metrics(run_dir)
    trainer.fit(
        MoleculeModule(resolved), MoleculeDataModule(config), ckpt_path=checkpoint
    )


def cool(args: TrainOptions, config, resolved: dict, run_dir: Path) -> None:
    L.seed_everything(config.seed + COOLDOWN_SEED, workers=True)
    branch = run_dir / "cooldown" / args.cooldown_from.stem
    branch.mkdir(parents=True, exist_ok=False)
    data = MoleculeDataModule(config)
    data.setup("fit")
    per_epoch = len(data.train_dataloader())
    steps = cooldown_steps(per_epoch, args.cooldown_fraction)
    module = MoleculeModule(resolved)
    state, module.step_offset = cooldown_start(module, args.cooldown_from)
    module.cooldown = (steps, state)
    callbacks = [EncoderOODCallback(config, branch, patience=999)] if args.ood_val else []
    trainer = run_trainer(
        branch,
        config.trainer.precision,
        -1,
        callbacks,
        max_steps=steps,
        limit_val_batches=0 if args.ood_val else config.trainer.limit_val_batches,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, data)
    if not args.ood_val:
        trainer.validate(module, data)
    trainer.save_checkpoint(branch / "final.ckpt")


if __name__ == "__main__":
    main()
