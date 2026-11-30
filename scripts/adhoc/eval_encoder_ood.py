import json
from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import MoleculeDataset
from enveda_casmi.evaluation.encoder_ood import EncoderOODEvaluator
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modular.joint import REBUILT_BUFFERS, strip_removed_config
from enveda_casmi.training.runs import LOADER_THREADS, configure_process
from enveda_casmi.training.splits import bank_rows, role_rows


class EvalEncoderOODCLI(CLISettings):
    model_config = describe(
        "Evaluate an encoder checkpoint on the 1,375 pure external OOD molecules "
        "(bench-multims2 + reframe-timstof + massbank-2026-np): formula top-1, "
        "bit recall, BCE, and live reframe-timstof W0_MRR / W1_Hit@100"
    )

    checkpoint: Path = Field(description="train.py encoder checkpoint")
    device: str = Field(default="cuda", description="Torch device")
    output: Path | None = Field(default=None, description="Optional JSON output path")

    def cli_cmd(self) -> None:
        configure_process(LOADER_THREADS)
        device = torch.device(self.device)
        saved = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        resolved = strip_removed_config(saved["hyper_parameters"]["config"])
        config = ExperimentConfig.model_validate(resolved)
        model = MoleculeModel(config)
        state = {
            k.removeprefix("model."): v
            for k, v in saved["state_dict"].items()
            if k.startswith("model.") and not k.endswith(REBUILT_BUFFERS)
        }
        loaded = model.load_state_dict(state, strict=False)
        missing = [
            name for name in loaded.missing_keys if not name.endswith(REBUILT_BUFFERS)
        ]
        if missing or loaded.unexpected_keys:
            raise ValueError(
                f"weights differ: {missing[:5]} {loaded.unexpected_keys[:5]}"
            )
        model.to(device).eval()
        model.encoder.memory.load_structures(config.structures_dir)
        _, _, held = role_rows(config)
        bank_set = MoleculeDataset(bank_rows(config, held), config, training=False)
        refresh_memory(model.encoder, bank_set)
        evaluator = EncoderOODEvaluator(config)
        metrics = evaluator.evaluate(model, device)
        text = json.dumps({"checkpoint": str(self.checkpoint)} | metrics, indent=2)
        print(text, flush=True)
        if self.output is not None:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(text)


if __name__ == "__main__":
    CliApp.run(EvalEncoderOODCLI)
