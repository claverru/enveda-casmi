import json
from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import load_bond_marginals
from enveda_casmi.evaluation.decoder_read import DecoderRead
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.training.pretraining import DECODER_PREFIXES
from enveda_casmi.training.runs import compile_denoiser, configure_process


class DecoderNovoCLI(CLISettings):
    model_config = describe(
        "Read decoder weight files (decoder.pt) the way decoder pretraining reads itself: "
        "de novo p̂ and found with the true fingerprint and formula, 16 samples, on up to "
        "1,024 structures of the role table's deciding slice; one JSON line per decoder"
    )

    config: Path = Field(description="Experiment YAML file (architecture and data)")
    decoders: tuple[Path, ...] = Field(description="decoder.pt files to read")
    output: Path = Field(description="JSON lines file to append to")
    threads: int = Field(default=1, description="Torch CPU threads")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        config = load_config(self.config)
        device = torch.device(self.device)
        marginals = load_bond_marginals(config.pretraining_dir)
        read = DecoderRead(config)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        for path in self.decoders:
            model = MoleculeModel(config)
            state = torch.load(path, map_location="cpu", weights_only=True)
            if not all(name.startswith(DECODER_PREFIXES) for name in state):
                raise ValueError(f"not a decoder file: {path}")
            loaded = model.load_state_dict(state, strict=False)
            if loaded.unexpected_keys:
                raise ValueError(
                    f"unknown weights in {path}: {loaded.unexpected_keys[:5]}"
                )
            model.diffusion.marginals.copy_(marginals)
            model.to(device)
            if device.type == "cuda":
                compile_denoiser(model)
            found = {"decoder": str(path)} | read.measure(model, device)
            with self.output.open("a") as file:
                file.write(json.dumps(found) + "\n")
            print(json.dumps(found), flush=True)


if __name__ == "__main__":
    CliApp.run(DecoderNovoCLI)
