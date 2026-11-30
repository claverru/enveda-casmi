import json
from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe


class AverageCLI(CLISettings):
    model_config = describe(
        "Weighted average of GLACIER weights: finetune_glacier.py checkpoints and, with "
        "the name 'released', the released weights (WiSE-FT style interpolation). Writes a "
        "weights-only checkpoint that load_finetuned and read_glacier_lists.py read, plus "
        "its recipe beside it"
    )

    released: Path = Field(description="Released GLACIER best.ckpt")
    parts: list[tuple[str, float]] = Field(
        description="(checkpoint path or 'released', weight) pairs; weights are normalised"
    )
    output: Path = Field(description="Checkpoint to write")

    def cli_cmd(self) -> None:
        total = sum(weight for _, weight in self.parts)
        found = {}
        for name, weight in self.parts:
            if name == "released":
                state = torch.load(
                    self.released, map_location="cpu", weights_only=True
                )["state_dict"]
            else:
                state = {
                    key.removeprefix("model."): value
                    for key, value in torch.load(
                        name, map_location="cpu", weights_only=False
                    )["state_dict"].items()
                    if key.startswith("model.")
                }
            for key, value in state.items():
                share = value.double() * (weight / total)
                found[key] = found[key] + share if key in found else share
        reference = torch.load(self.released, map_location="cpu", weights_only=True)[
            "state_dict"
        ]
        averaged = {
            f"model.{key}": value.to(reference[key].dtype)
            for key, value in found.items()
        }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": averaged}, self.output)
        self.output.with_suffix(".json").write_text(
            json.dumps({"parts": self.parts}, indent=2)
        )


if __name__ == "__main__":
    CliApp.run(AverageCLI)
