from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.modular.joint import REBUILT_BUFFERS

UNAVERAGED = (
    *REBUILT_BUFFERS,
    "diffusion.alphas",
    "diffusion.alpha_bars",
    "diffusion.marginals",
)


def should_average(name: str, value: torch.Tensor) -> bool:
    return value.is_floating_point() and not name.endswith(UNAVERAGED)


class AverageEncoderCLI(CLISettings):
    model_config = describe(
        "Uniform weight average of train.py epoch checkpoints along one constant-rate "
        "run: learned float tensors averaged, bank and fixed buffers, other tensors, "
        "the hyperparameters and the optimizer state taken from the last checkpoint, so "
        "validate_encoder.py reads it and train.py --cooldown-from branches from it"
    )

    checkpoints: tuple[Path, ...] = Field(description="Epoch checkpoints to average")
    output: Path = Field(description="Averaged checkpoint to write")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: AverageEncoderCLI) -> None:
    if not cli.checkpoints:
        raise ValueError("pass at least one checkpoint")
    expected = None
    total = None
    state = None
    for path in cli.checkpoints:
        state = None
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        weights = loaded["state_dict"]
        keys = set(weights)
        if expected is None:
            expected = keys
            total = {
                name: value.double()
                for name, value in weights.items()
                if should_average(name, value)
            }
        else:
            if keys != expected:
                missing = sorted(expected - keys)
                extra = sorted(keys - expected)
                raise ValueError(
                    f"{path}: state_dict keys differ (missing={missing[:5]}, extra={extra[:5]})"
                )
            for name, accumulator in total.items():
                accumulator += weights[name].double()
        state = loaded
        del loaded, weights
    count = len(cli.checkpoints)
    averaged = {
        name: total[name].div_(count).to(value.dtype) if name in total else value
        for name, value in state["state_dict"].items()
    }
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state | {"state_dict": averaged}, cli.output)


if __name__ == "__main__":
    CliApp.run(AverageEncoderCLI)
