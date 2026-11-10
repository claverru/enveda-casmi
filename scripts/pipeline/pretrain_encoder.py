import torch
from pydantic import Field
from pytorch_lightning.callbacks import ModelCheckpoint

from enveda_casmi.cli import describe
from enveda_casmi.config import ConfigOptions, load_config, parse_experiment_arguments
from enveda_casmi.data.gems import GemsSpectra, gems_loader
from enveda_casmi.training.encoder_pretraining import EncoderPretrainingModule
from enveda_casmi.training.runs import run_trainer, write_run

CHECKPOINT_STEPS = 20_000
WEIGHTS = "encoder.pt"


class EncoderPretrainOptions(ConfigOptions):
    model_config = describe(
        "Pretrain the spectrum encoder's peak transformer and context "
        "on unlabelled GeMS spectra by replaced-peak detection (ELECTRA with donor "
        "peaks); saves encoder.pt for paths.encoder_weights in the fine-tune"
    )

    run_id: str = Field(description="Run name under the output root")


def main() -> None:
    args, overrides = parse_experiment_arguments(EncoderPretrainOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    torch.manual_seed(config.seed)
    dataset = GemsSpectra(config.paths.gems, config.spectra.min_peaks)
    loader = gems_loader(
        dataset, config.encoder_pretraining.batch_size, config.trainer.num_workers
    )
    module = EncoderPretrainingModule(resolved)
    trainer = run_trainer(
        run_dir,
        config.trainer.precision,
        config.encoder_pretraining.epochs,
        [
            ModelCheckpoint(
                dirpath=run_dir / "checkpoints",
                filename="last",
                every_n_train_steps=CHECKPOINT_STEPS,
                enable_version_counter=False,
            )
        ],
    )
    trainer.fit(module, loader)
    torch.save(module.encoder_state(), run_dir / WEIGHTS)


if __name__ == "__main__":
    main()
