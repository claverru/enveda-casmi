from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.dataset import MoleculeDataset
from enveda_casmi.modular.fingerprints import mist_fingerprints
from enveda_casmi.modular.formulas import FORMULA_TOP, encoder_formulas
from enveda_casmi.modular.joint import JointModel, blend
from enveda_casmi.training.lightning import fold_rows
from scripts.adhoc.evaluate_joint_pipeline import MIST_BATCH, encoded, molecule_spectra
from scripts.adhoc.sample_joint_novo_lists import encoder_config


class ValidationFusedCLI(CLISettings):
    model_config = describe(
        "The fingerprints a joint model with a learned fusion (joint-fusion code "
        "copy on PYTHONPATH) passes to the decoder and to retrieval, for the fold-0 "
        "validation molecules: its fusion of the encoder's bits and MIST under the "
        "joint encoder's top-4 formulas, the export's bank minus the held-out "
        "structures; keyed by each molecule's sorted spectrum rows (column mist) so "
        "the fused hook can replace any validation script's probabilities"
    )

    joint: Path = Field(description="export_joint.py folder (joint.pt, bank memory)")
    encoder: Path = Field(description="Encoder checkpoint the joint run started from")
    output: Path = Field(description="npz to write")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: ValidationFusedCLI) -> None:
    torch.set_num_threads(6)
    device = torch.device(cli.device)
    config = encoder_config(cli.encoder)
    joint = JointModel.load(cli.joint / "joint.pt", config, False)
    _, validation, held = fold_rows(config, 0)
    memory = joint.model.encoder.memory
    memory.embeddings = torch.from_numpy(
        np.load(cli.joint / "memory_embeddings.npy")
    ).to(memory.embeddings.dtype)
    owners = torch.from_numpy(np.load(cli.joint / "memory_owners.npy")).long()
    hidden = torch.from_numpy(np.unique(held["structure"].to_numpy())).long()
    owners[torch.isin(owners, hidden)] = -1
    memory.owners.copy_(owners.to(memory.owners.dtype))
    joint.to(device).eval()
    dataset = MoleculeDataset(validation, config, training=False)
    items = [dataset[index] for index in range(len(dataset.group_structures))]
    spectra = molecule_spectra(dataset, items, config)
    *formula_outputs, packed = encoded(joint, dataset, items, device)
    lists = encoder_formulas(
        *formula_outputs, config.generation.mass_tolerance_ppm, FORMULA_TOP
    )
    mist = mist_fingerprints(joint.fingerprint, spectra, lists, MIST_BATCH, device)
    with torch.no_grad():
        mist = (
            blend(packed.to(device), torch.from_numpy(mist).to(device), 0.5)
            .float()
            .cpu()
            .numpy()
        )
    keys = [
        ",".join(map(str, np.sort(dataset.row_positions[item["spectra"]])))
        for item in items
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("two validation molecules share their spectrum rows")
    np.savez(cli.output, keys=np.array(keys), mist=mist.astype(np.float32))
    print(f"{len(keys)} molecules -> {cli.output}", flush=True)


if __name__ == "__main__":
    CliApp.run(ValidationFusedCLI)
