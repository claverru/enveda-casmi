from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments


class ValidateOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Run one Lightning validation pass on fold 0 for a fine-tuned "
            "checkpoint with the current code and the YAML plus dotted overrides (e.g. "
            "--validation.molecules 2048 --generation.validation-samples 32); writes "
            "fold-0/metrics/ and fold-0/validation/ under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")


def main() -> None:
    import pytorch_lightning as L
    import torch

    from enveda_casmi.data.dataset import load_bond_marginals
    from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule
    from enveda_casmi.training.runs import run_trainer, write_run

    args, overrides = parse_experiment_arguments(ValidateOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved = checkpoint["hyper_parameters"]["config"]["validation"]
    held_out = saved.get("held_out", saved["molecules"])
    if held_out < config.validation.molecules:
        raise ValueError(
            f"the checkpoint held out {held_out} molecules, fewer than the "
            f"{config.validation.molecules} requested"
        )
    L.seed_everything(config.seed, workers=True)
    module = MoleculeModule(resolved)
    loaded = module.load_state_dict(checkpoint["state_dict"], strict=False)
    if loaded.unexpected_keys:
        raise ValueError(f"unknown weights: {loaded.unexpected_keys[:5]}")
    module.model.encoder.memory.load_structures(config.structures_dir)
    module.model.diffusion.marginals.copy_(load_bond_marginals(config.structures_dir))
    trainer = run_trainer(
        run_dir / "fold-0",
        config.trainer.precision,
        1,
        [],
        limit_val_batches=config.trainer.limit_val_batches,
    )
    trainer.validate(module, MoleculeDataModule(config, 0))


if __name__ == "__main__":
    main()
