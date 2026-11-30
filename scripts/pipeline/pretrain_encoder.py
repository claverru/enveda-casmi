from pathlib import Path

import torch
from pydantic import Field
from pytorch_lightning.callbacks import ModelCheckpoint

from enveda_casmi.cli import describe
from enveda_casmi.config import ConfigOptions, load_config, parse_experiment_arguments
from enveda_casmi.data.gems import GemsSpectra, gems_loader
from enveda_casmi.training.encoder_pretraining import EncoderPretrainingModule
from enveda_casmi.training.runs import resumed_step, run_trainer, write_run

CHECKPOINT_STEPS = 20_000
WEIGHTS = "encoder.pt"


class EncoderPretrainOptions(ConfigOptions):
    model_config = describe(
        "Pretrain the spectrum encoder's peak transformer and context by "
        "replaced-peak detection (ELECTRA with donor peaks) on unlabelled GeMS "
        "spectra; saves encoder.pt for paths.encoder_weights in the fine-tune"
    )

    run_id: str = Field(description="Run name under the output root")
    cooldown_from: Path | None = Field(
        default=None,
        description="Lightning checkpoint of an encoder pretraining run; when set, "
        "start from its weights with a fresh optimizer and anneal linearly to zero",
    )
    cooldown_steps: int = Field(
        default=8192, gt=0, description="Steps of the cooldown anneal"
    )
    cooldown_rate: float = Field(
        default=1e-4, gt=0, description="Learning rate the cooldown starts from"
    )
    continue_from: Path | None = Field(
        default=None,
        description="Lightning checkpoint of an encoder pretraining run (such as "
        "checkpoints/pass-1.ckpt) to continue with its optimizer and schedule; a "
        "larger --encoder-pretraining.epochs adds passes",
    )


def main() -> None:
    args, overrides = parse_experiment_arguments(EncoderPretrainOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    if (
        args.cooldown_from is not None
        and args.continue_from is not None
        and resumed_step(args.continue_from) >= args.cooldown_steps
    ):
        raise ValueError(
            "--continue-from with --cooldown-from must be a checkpoint of that "
            "cooldown, before --cooldown-steps"
        )
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    state = None
    seed = config.seed
    if args.cooldown_from is not None:
        state = torch.load(args.cooldown_from, map_location="cpu", weights_only=False)
        seed += int(state["global_step"]) + 1
    if args.continue_from is not None:
        seed += resumed_step(args.continue_from) + 1
    torch.manual_seed(seed)
    dataset = GemsSpectra(config.paths.gems, config.spectra.min_peaks)
    loader = gems_loader(
        dataset, config.encoder_pretraining.batch_size, config.trainer.num_workers
    )
    module = EncoderPretrainingModule(resolved)
    limits = {}
    if state is not None:
        module.load_state_dict(state["state_dict"])
        module.cooldown = (args.cooldown_steps, args.cooldown_rate)
        limits["max_steps"] = args.cooldown_steps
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
        **limits,
    )
    trainer.fit(module, loader, ckpt_path=args.continue_from)
    torch.save(module.encoder_state(), run_dir / WEIGHTS)


if __name__ == "__main__":
    main()
