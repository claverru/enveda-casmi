from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.training.lightning import fold_rows


class ConvertCLI(CLISettings):
    model_config = describe(
        "Lightning checkpoint in a fine-tune's layout holding a joint model's "
        "MoleculeModel and its bank (from build_joint_retrieval_bundle.py's model.pt) "
        "with the fold-0 held-out structures masked from the bank, so the validation "
        "table scripts (probe_unified_list, probe_preranker, ...) read the joint "
        "encoder through pool_prior.load_module; hyper-parameters come from the "
        "fine-tune whose config those scripts check"
    )

    bundle: Path = Field(description="build_joint_retrieval_bundle.py output folder")
    finetune: Path = Field(description="Fine-tune checkpoint giving the config")
    config: Path = Field(description="Config of the validation table scripts")
    output: Path = Field(description="Checkpoint to write")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: ConvertCLI) -> None:
    config = load_config(cli.config)
    finetune = torch.load(cli.finetune, map_location="cpu", weights_only=False)
    model = torch.load(cli.bundle / "model.pt", map_location="cpu", weights_only=True)
    weights = {"model." + name: value for name, value in model.items()}
    expected = finetune["state_dict"]
    if set(weights) != set(expected):
        raise ValueError(f"weights differ: {sorted(set(weights) ^ set(expected))[:5]}")
    for name, value in weights.items():
        if value.shape != expected[name].shape:
            raise ValueError(f"{name}: shape {tuple(value.shape)}")
    _, _, held = fold_rows(config, 0)
    owners = weights["model.encoder.memory.owners"].clone()
    hidden = torch.from_numpy(held["structure"].unique().to_numpy()).to(owners.dtype)
    masked = torch.isin(owners, hidden)
    owners[masked] = -1
    weights["model.encoder.memory.owners"] = owners
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": weights,
            "hyper_parameters": finetune["hyper_parameters"],
            "global_step": 0,
        },
        cli.output,
    )
    print(
        f"{len(weights)} tensors -> {cli.output}; bank {int((owners >= 0).sum()):,} "
        f"rows, {int(masked.sum()):,} held-out rows masked",
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(ConvertCLI)
