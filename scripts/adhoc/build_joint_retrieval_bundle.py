import json
import os
from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

MODEL = "model.pt"
PREFIX = "joint.model."


class BundleCLI(CLISettings):
    model_config = describe(
        "Gated bundle whose retrieval model is a joint model's MoleculeModel: "
        "model.pt holds the joint checkpoint's encoder and decoder weights, the "
        "bank memory export_joint.py wrote, and the gate's structure fingerprints "
        "and formulas; every other bundle file is hard-linked from the gate bundle"
    )

    gate: Path = Field(description="Gated bundle to copy")
    joint: Path = Field(description="export_joint.py folder (joint.pt, memory)")
    output: Path = Field(description="New bundle directory")

    def cli_cmd(self) -> None:
        run(self)


def linked(source: Path, target: Path) -> None:
    for path in source.rglob("*"):
        if path.is_dir() or path.name in (MODEL, "manifest.json"):
            continue
        destination = target / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.link(path, destination)


def run(cli: BundleCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=False)
    gate = torch.load(cli.gate / MODEL, map_location="cpu", weights_only=True)
    saved = torch.load(cli.joint / "joint.pt", map_location="cpu", weights_only=False)
    weights = {
        name[len(PREFIX) :]: value
        for name, value in saved["state_dict"].items()
        if name.startswith(PREFIX)
    }
    if set(weights) | {name for name in gate if ".memory." in name} != set(gate):
        raise ValueError("joint model and gate model differ in their weights")
    for name, value in weights.items():
        if value.shape != gate[name].shape:
            raise ValueError(
                f"{name}: {tuple(value.shape)} against {tuple(gate[name].shape)}"
            )
    embeddings = torch.from_numpy(np.load(cli.joint / "memory_embeddings.npy"))
    owners = torch.from_numpy(np.load(cli.joint / "memory_owners.npy"))
    weights |= {
        "encoder.memory.embeddings": embeddings.to(
            gate["encoder.memory.embeddings"].dtype
        ),
        "encoder.memory.owners": owners.to(gate["encoder.memory.owners"].dtype),
        "encoder.memory.fingerprints": gate["encoder.memory.fingerprints"],
        "encoder.memory.formulas": gate["encoder.memory.formulas"],
    }
    torch.save(weights, cli.output / MODEL)
    linked(cli.gate, cli.output)
    manifest = json.loads((cli.gate / "manifest.json").read_text())
    manifest |= {
        "retrieval_model": str(cli.joint / "joint.pt"),
        "joint_manifest": json.loads((cli.joint / "manifest.json").read_text()),
        "bank_rows": len(owners),
    }
    (cli.output / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(
        f"{cli.output}: {len(weights)} tensors, bank {len(owners):,} rows", flush=True
    )


if __name__ == "__main__":
    CliApp.run(BundleCLI)
