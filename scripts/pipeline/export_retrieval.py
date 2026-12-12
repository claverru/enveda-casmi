import shutil
from pathlib import Path

import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modular.bundles import (
    bank_memory,
    copy_code,
    link_structures,
    save_memory_arrays,
)
from enveda_casmi.modular.joint import (
    REBUILT_BUFFERS,
    RETRIEVAL_OMITTED_PREFIXES,
    JointModel,
    mist_weights,
    strip_removed_config,
)
from enveda_casmi.provenance import sha256_file, write_manifest
from enveda_casmi.training.pretraining import DECODER_PREFIXES
from scripts.pipeline.joint_novo import CHECKPOINT, CONFIG


class ExportRetrievalCLI(CLISettings):
    model_config = describe(
        "Package a standalone Clean Spectrum Encoder + fine-tuned MIST checkpoint "
        "into a decoupled retrieval bundle compatible with Encode, Pool, "
        "export_bank_extra.py and predict_ranker.py (no decoder training needed): "
        "writes joint.pt (retrieval_only), memory_embeddings.npy, "
        "memory_owners.npy, config.yaml, prepared/structures, code/ and manifest.json"
    )

    encoder: Path = Field(description="Standalone encoder Lightning checkpoint")
    mist: Path = Field(description="Fine-tuned MIST checkpoint")
    output: Path = Field(description="New dataset directory")
    bit_embedding_from: Path | None = Field(
        default=None,
        description="Optional joint checkpoint whose trained predictor.embedding and predictor.strength weights are copied for ranker bit tokens",
    )
    oof_refiner: Path | None = Field(
        default=None,
        description="Optional 5-fold nested oof-refiner.pt copied into the export directory",
    )
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        saved = torch.load(
            self.encoder, map_location="cpu", weights_only=False, mmap=True
        )
        resolved = strip_removed_config(saved["hyper_parameters"]["config"])
        paths = resolved.get("paths", {})
        if (
            paths.get("data_root")
            and not Path(paths["data_root"]).exists()
            and Path("data").exists()
        ):
            paths["data_root"] = str(Path("data").resolve())
        if (
            paths.get("output_root")
            and not Path(paths["output_root"]).exists()
            and Path("outputs").exists()
        ):
            paths["output_root"] = str((Path("outputs") / "training").resolve())
        prefix = (
            "joint.model."
            if any(name.startswith("joint.model.") for name in saved["state_dict"])
            else "model."
        )
        saved_model = resolved.get("model") or {}
        cross_residuals = saved_model.get("cross_residuals")
        if cross_residuals is None:
            cross_residuals = any(
                name.startswith(prefix) and ".mixers." in name
                for name in saved["state_dict"]
            )
        cross_own = saved_model.get("cross_own")
        if cross_own is None:
            cross_own = any(
                ".predictor.cross_own." in name for name in saved["state_dict"]
            )
        resolved["model"] = resolved["model"] | {
            "cross_residuals": bool(cross_residuals),
            "cross_own": bool(cross_own),
        }
        config = ExperimentConfig.model_validate(
            resolved | {"trainer": resolved["trainer"] | {"num_workers": 0}}
        )
        model = MoleculeModel(config)
        omitted = (
            RETRIEVAL_OMITTED_PREFIXES if prefix == "joint.model." else DECODER_PREFIXES
        )
        encoder_state = {
            name.removeprefix(prefix): value
            for name, value in saved["state_dict"].items()
            if name.startswith(prefix)
            and not name.removeprefix(prefix).startswith(omitted)
            and not name.endswith(REBUILT_BUFFERS)
        }
        loaded = model.load_state_dict(encoder_state, strict=False)
        missing = [
            name
            for name in loaded.missing_keys
            if not name.startswith(DECODER_PREFIXES)
            and not name.startswith(RETRIEVAL_OMITTED_PREFIXES)
            and not name.endswith(REBUILT_BUFFERS)
        ]
        if missing or loaded.unexpected_keys:
            raise ValueError(
                f"encoder weights differ: {missing[:5]} {loaded.unexpected_keys[:5]}"
            )
        if self.bit_embedding_from is not None:
            ref = torch.load(
                self.bit_embedding_from, map_location="cpu", weights_only=False
            )["state_dict"]
            bit_keys = (
                "encoder.predictor.embedding.weight",
                "encoder.predictor.strength.weight",
                "encoder.predictor.strength.bias",
            )
            copied = {}
            for key in bit_keys:
                src = f"joint.model.{key}" if f"joint.model.{key}" in ref else f"model.{key}"
                copied[key] = ref[src]
            model.load_state_dict(copied, strict=False)
        model.encoder.memory.load_structures(config.structures_dir)
        mist = mist_weights(self.mist)
        mist.require_annotation_rule()
        resolved["model"] = resolved["model"] | {
            "cross_residuals": model.encoder.peaks.mixers is not None,
            "cross_own": model.encoder.predictor.cross_own is not None,
        }
        device = torch.device(self.device)
        joint = JointModel(model, mist, prior_only=False, fragment_tokens=False)
        joint.to(device).eval()
        bank_memory(joint, config, device)
        self.output.mkdir(parents=True)
        memory = joint.model.encoder.memory
        save_memory_arrays(memory, self.output)
        state_dict = {
            f"joint.{name}": value.cpu()
            for name, value in joint.state_dict().items()
            if not name.removeprefix("model.").startswith(RETRIEVAL_OMITTED_PREFIXES)
            and not name.endswith(REBUILT_BUFFERS)
        }
        checkpoint_path = self.output / CHECKPOINT
        torch.save(
            {
                "state_dict": state_dict,
                "fingerprint_settings": mist.settings,
                "hyper_parameters": {"config": resolved},
                "retrieval_only": True,
            },
            checkpoint_path,
        )
        (self.output / CONFIG).write_text(yaml.safe_dump(resolved, sort_keys=False))
        link_structures(config, self.output)
        copy_code(self.output / "code")
        manifest_meta = {
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "structures": config.structures_dir.name,
            "spectra": config.spectra_dir.name,
            "bank_spectra": int((memory.owners >= 0).sum()),
            "annotation_rule_version": mist.settings["annotation_rule_version"],
        }
        manifest_inputs = [
            str(self.encoder.expanduser().resolve()),
            str(self.mist.expanduser().resolve()),
        ]
        if self.oof_refiner is not None:
            refiner_dst = self.output / "oof-refiner.pt"
            shutil.copy2(self.oof_refiner, refiner_dst)
            manifest_meta["oof_refiner_sha256"] = sha256_file(refiner_dst)
            manifest_inputs.append(str(self.oof_refiner.expanduser().resolve()))
        write_manifest(
            self.output,
            "retrieval-joint",
            manifest_meta,
            manifest_inputs,
        )


if __name__ == "__main__":
    CliApp.run(ExportRetrievalCLI)
