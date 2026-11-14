from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.inference.analogues import write_references

OWNERS = "encoder.memory.owners"


class ReferencesCLI(CLISettings):
    model_config = describe(
        "Write a bundle's analogue references (analogues/: one bank spectrum per "
        "structure and polarity, timsTOF first, then most peaks, as the analogue search "
        "reads them) from its model's bank and its config's spectra cache"
    )

    bundle: Path = Field(description="Bundle directory")

    def cli_cmd(self) -> None:
        config = load_config(self.bundle / "config.yaml")
        state = torch.load(
            self.bundle / "model.pt", map_location="cpu", weights_only=True, mmap=True
        )
        write_references(self.bundle, config.spectra_dir, state[OWNERS].numpy())


if __name__ == "__main__":
    CliApp.run(ReferencesCLI)
