import os
from pathlib import Path

import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.modular.bundles import (
    BATCH_SPECTRA,
    BATCH_TOKENS,
    PREPARED,
    bank_memory,
    copy_code,
    link_structures,
    save_memory_arrays,
    token_batches,
)
from enveda_casmi.modular.joint import (
    JointModel,
    strip_removed_config,
)
from enveda_casmi.provenance import sha256_file, write_manifest
from scripts.pipeline.joint_novo import CHECKPOINT, CONFIG

__all__ = [
    "BATCH_SPECTRA",
    "BATCH_TOKENS",
    "PREPARED",
    "ExportJointCLI",
    "bank_memory",
    "copy_code",
    "token_batches",
]


class ExportJointCLI(CLISettings):
    model_config = describe(
        "Package a joint checkpoint for scripts.pipeline.joint_novo: the checkpoint "
        "(hard link), the encoder screen's resolved config, the bank's kNN memory (every labelled spectrum "
        "embedded by the joint encoder in float16, with its owners), the structures "
        "cache (hard links) and the code"
    )

    checkpoint: Path = Field(description="Joint checkpoint (final.ckpt)")
    encoder: Path = Field(description="Encoder screen checkpoint (config)")
    output: Path = Field(description="New dataset directory")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        saved = torch.load(
            self.encoder, map_location="cpu", weights_only=False, mmap=True
        )
        resolved = strip_removed_config(saved["hyper_parameters"]["config"])
        config = ExperimentConfig.model_validate(
            resolved | {"trainer": resolved["trainer"] | {"num_workers": 0}}
        )
        device = torch.device(self.device)
        joint = JointModel.load(self.checkpoint, config, False)
        joint.fingerprint.require_annotation_rule()
        denoiser_mixers = joint.model.denoiser.mixers is not None
        encoder_mixers = joint.model.encoder.peaks.mixers is not None
        if denoiser_mixers != encoder_mixers:
            raise ValueError(
                f"mismatched cross_residuals: denoiser={denoiser_mixers}, encoder={encoder_mixers}"
            )
        resolved["model"] = resolved["model"] | {
            "cross_residuals": denoiser_mixers,
            "cross_own": joint.model.encoder.predictor.cross_own is not None,
        }
        joint.to(device).eval()
        bank_memory(joint, config, device)
        self.output.mkdir(parents=True)
        memory = joint.model.encoder.memory
        save_memory_arrays(memory, self.output)
        os.link(self.checkpoint, self.output / CHECKPOINT)
        (self.output / CONFIG).write_text(yaml.safe_dump(resolved, sort_keys=False))
        link_structures(config, self.output)
        copy_code(self.output / "code")
        write_manifest(
            self.output,
            "joint",
            {
                "checkpoint_sha256": sha256_file(self.checkpoint),
                "structures": config.structures_dir.name,
                "spectra": config.spectra_dir.name,
                "bank_spectra": int((memory.owners >= 0).sum()),
                "annotation_rule_version": joint.fingerprint.settings[
                    "annotation_rule_version"
                ],
            },
            [
                str(self.checkpoint.expanduser().resolve()),
                str(self.encoder.expanduser().resolve()),
            ],
        )


if __name__ == "__main__":
    CliApp.run(ExportJointCLI)
