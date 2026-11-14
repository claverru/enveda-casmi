from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc.build_warm_start import current_adducts

ADDUCT_KEY = "backbone.adduct.weight"


class RemapCLI(CLISettings):
    model_config = describe(
        "Make an encoder-pretraining checkpoint from before the dimer adducts "
        "resumable by the current code: the adduct embedding and its AdamW moments "
        "get one row per dimer copied from its monomer, the other-adduct row moved last "
        "(build_warm_start.current_adducts)"
    )

    checkpoint: Path = Field(description="Lightning checkpoint to read")
    output: Path = Field(description="Checkpoint to write")

    def cli_cmd(self) -> None:
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        old = checkpoint["state_dict"][ADDUCT_KEY]
        checkpoint["state_dict"][ADDUCT_KEY] = current_adducts(old)
        moments = [
            state
            for optimiser in checkpoint["optimizer_states"]
            for state in optimiser["state"].values()
            if state["exp_avg"].shape == old.shape
        ]
        if len(moments) != 1:
            raise ValueError(f"{len(moments)} optimiser states match the adduct table")
        for name in ("exp_avg", "exp_avg_sq"):
            moments[0][name] = current_adducts(moments[0][name])
        self.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, self.output)


if __name__ == "__main__":
    CliApp.run(RemapCLI)
