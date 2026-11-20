from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import CliApp

import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_same_molecule as same
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from scripts.adhoc.probe_candidate_tables import molecule_outputs


class ExportCLI(CLISettings):
    model_config = describe(
        "The encoder outputs that probe_candidate_tables.py computes, saved for the "
        "CPU rebuild of candidate tables (probe_joint_novo_tables.py): levers code "
        "copy on PYTHONPATH, the fine-tune's encoder with its kNN memory rebuilt on "
        "the training bank (not saved), the fold-0 validation molecules; writes "
        "bit probabilities, formula mean and log variance and neutral mass per "
        "molecule (structure, library) to one npz"
    )

    config: Path = Field(description="Resolved config.yaml of the candidate tables")
    checkpoint: Path = Field(description="Lightning checkpoint of the fine-tune")
    output: Path = Field(description="npz to write")
    workers: int = Field(default=4, description="Data loader processes")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: ExportCLI) -> None:
    from enveda_casmi.training.lightning import MoleculeDataModule

    torch.set_num_threads(4)
    config = load_config(
        cli.config, overrides={"trainer": {"num_workers": cli.workers}}
    )
    resolved = config.model_dump(mode="json")
    device = torch.device("cuda")
    module = pool_prior.load_module(
        cli.checkpoint, resolved, config.validation.molecules
    )
    module.to(device)
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    module.model.encoder.memory.load_structures(config.structures_dir)
    with torch.no_grad():
        same.build_banks(module.model.encoder, data.bank_set)
    torch.cuda.empty_cache()
    found = molecule_outputs(module, data.validation_set, data.val_dataloader(), device)
    names = sorted(found)
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cli.output,
        structures=np.array([name[0] for name in names], dtype=np.int64),
        libraries=np.array([name[1] for name in names]),
        probabilities=np.stack([found[name][1] for name in names]).astype(np.float32),
        means=np.stack([found[name][2] for name in names]).astype(np.float32),
        variances=np.stack([found[name][3] for name in names]).astype(np.float32),
        masses=np.array([found[name][4] for name in names], dtype=np.float64),
    )
    print(f"{len(names)} molecules -> {cli.output}", flush=True)


if __name__ == "__main__":
    CliApp.run(ExportCLI)
