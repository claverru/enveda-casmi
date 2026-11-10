import pytorch_lightning as L
from pydantic import ConfigDict, Field
from pytorch_lightning.callbacks import ModelCheckpoint

from enveda_casmi.config import ConfigOptions, load_config, parse_experiment_arguments
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule
from enveda_casmi.training.runs import keep_metrics, run_trainer, write_run


class TrainOptions(ConfigOptions):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Train the YAML's folds into a fresh named run; a dotted "
            "flag overrides that field of the YAML"
        }
    )

    run_id: str = Field(description="Run name under the output root")
    resume: bool = Field(
        default=False,
        description="Continue the named run from each fold's last checkpoint with "
        "the run's saved config",
    )


def main() -> None:
    args, overrides = parse_experiment_arguments(TrainOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    if args.resume:
        config = load_config(run_dir / "config.yaml")
        resolved = config.model_dump(mode="json")
        resolved["paths"]["decoder_weights"] = None
        resolved["paths"]["encoder_weights"] = None
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        resolved = config.model_dump(mode="json")
        write_run(run_dir, args.config, overrides, resolved)
    for fold in config.validation.folds:
        L.seed_everything(config.seed + fold, workers=True)
        fold_dir = run_dir / f"fold-{fold}"
        trainer = run_trainer(
            fold_dir,
            config.trainer.precision,
            config.trainer.epochs,
            [
                ModelCheckpoint(
                    dirpath=fold_dir / "checkpoints",
                    filename="last",
                    enable_version_counter=False,
                )
            ],
            limit_train_batches=config.trainer.limit_train_batches,
            limit_val_batches=config.trainer.limit_val_batches,
            num_sanity_val_steps=0,
        )
        checkpoint = fold_dir / "checkpoints" / "last.ckpt" if args.resume else None
        if args.resume:
            keep_metrics(fold_dir)
        trainer.fit(
            MoleculeModule(resolved),
            MoleculeDataModule(config, fold),
            ckpt_path=checkpoint,
        )


if __name__ == "__main__":
    main()
