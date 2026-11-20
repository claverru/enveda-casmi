import json
from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import CliApp
from torch import nn

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.dataset import MoleculeDataset
from enveda_casmi.mist.model import FINAL_BITS, Mist
from enveda_casmi.modular.fingerprints import mist_fingerprints
from enveda_casmi.modular.formulas import FORMULA_TOP, encoder_formulas
from enveda_casmi.modular.joint import JointModel
from enveda_casmi.training.lightning import fold_rows
from scripts.adhoc.evaluate_joint_pipeline import MIST_BATCH, encoded, molecule_spectra
from scripts.adhoc.finetune_mist import TopologyHeads
from scripts.adhoc.sample_joint_novo_lists import encoder_config

TOP = (1, 5, 10)


class HeadOutputsCLI(CLISettings):
    model_config = describe(
        "Topology heads of a finetune_mist.py --topology checkpoint on the fold-0 "
        "validation molecules, through the joint pipeline's MIST path (the joint "
        "encoder's top-4 formulas, merged inputs, formula-weighted average): per "
        "molecule the ring-system label probabilities, expected counts and pathway "
        "probabilities keyed by spectrum rows, and their accuracy against the targets "
        "(ring-system recall at 1/5/10, count MAE against the training mean, pathway "
        "accuracy where known)"
    )

    joint: Path = Field(description="export_joint.py folder (joint.pt, bank memory)")
    encoder: Path = Field(description="Encoder checkpoint the joint run started from")
    mist: Path = Field(description="finetune_mist.py --topology final.ckpt")
    targets: Path = Field(description="build_topology_targets.py folder")
    output: Path = Field(description="Directory to write")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        run(self)


class HeadReadout(nn.Module):
    def __init__(self, mist: Mist, heads: TopologyHeads):
        super().__init__()
        self.mist = mist
        self.heads = heads
        self.settings = mist.settings

    def forward(self, forms, intensities, adducts):
        hidden = self.mist.encode(forms, intensities, adducts)[0]
        rings, counts, pathways = self.heads(hidden)
        values = torch.cat(
            [
                rings.float().sigmoid(),
                counts.float().exp(),
                pathways.float().softmax(-1),
            ],
            dim=-1,
        )
        return [torch.nn.functional.pad(values, (0, FINAL_BITS - values.shape[1]))]


def run(cli: HeadOutputsCLI) -> None:
    torch.set_num_threads(6)
    device = torch.device(cli.device)
    report = json.loads((cli.targets / "report.json").read_text())
    labels, count_names, pathways = (
        report["ring labels"],
        report["counts"],
        report["pathways"],
    )
    saved = torch.load(cli.mist, map_location="cpu", weights_only=False)
    mist = Mist.load(cli.mist, device)
    heads = TopologyHeads(
        mist.settings["hidden"], labels, len(count_names), len(pathways)
    )
    heads.load_state_dict(saved["topology"])
    readout = HeadReadout(mist, heads.to(device).eval()).eval()
    config = encoder_config(cli.encoder)
    joint = JointModel.load(cli.joint / "joint.pt", config, False)
    train, validation, held = fold_rows(config, 0)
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
    *formula_outputs, _ = encoded(joint, dataset, items, device)
    lists = encoder_formulas(
        *formula_outputs, config.generation.mass_tolerance_ppm, FORMULA_TOP
    )
    with torch.inference_mode():
        values = mist_fingerprints(readout, spectra, lists, MIST_BATCH, device)
    rings = values[:, :labels]
    counts = values[:, labels : labels + len(count_names)]
    pathway = values[
        :, labels + len(count_names) : labels + len(count_names) + len(pathways)
    ]
    structures = np.array(
        [int(dataset.group_structures[item["group"]]) for item in items]
    )
    keys = [
        ",".join(map(str, np.sort(dataset.row_positions[item["spectra"]])))
        for item in items
    ]
    truth_rings = np.unpackbits(np.load(cli.targets / "rings.npy")[structures], axis=1)[
        :, :labels
    ]
    all_counts = np.load(cli.targets / "counts.npy")
    truth_counts = all_counts[structures].astype(np.float32)
    truth_pathway = np.load(cli.targets / "pathway.npy")[structures]
    training = np.unique(train["structure"].to_numpy())
    mean_counts = all_counts[training].astype(np.float32).mean(axis=0)
    named = truth_rings[:, : labels - 1]
    has = named.sum(1) > 0
    order = np.argsort(-rings[:, : labels - 1], axis=1)
    found = {
        "molecules": len(items),
        "molecules with a named ring system": int(has.sum()),
    }
    for k in TOP:
        hits = np.take_along_axis(named, order[:, :k], axis=1).sum(1)
        found[f"ring-system recall at {k}"] = round(
            float((hits[has] / np.minimum(named[has].sum(1), k)).mean()), 4
        )
    found["count MAE, heads"] = {
        name: round(
            float(np.abs(np.round(counts[:, i]) - truth_counts[:, i]).mean()), 3
        )
        for i, name in enumerate(count_names)
    }
    found["count MAE, training mean"] = {
        name: round(
            float(np.abs(np.round(mean_counts[i]) - truth_counts[:, i]).mean()), 3
        )
        for i, name in enumerate(count_names)
    }
    known = truth_pathway >= 0
    found["pathway accuracy"] = {
        "molecules": int(known.sum()),
        "heads": round(
            float((pathway[known].argmax(1) == truth_pathway[known]).mean()), 4
        ),
        "majority": round(
            float(
                (
                    truth_pathway[known] == np.bincount(truth_pathway[known]).argmax()
                ).mean()
            ),
            4,
        ),
    }
    cli.output.mkdir(parents=True, exist_ok=True)
    np.savez(
        cli.output / "heads.npz",
        keys=np.array(keys),
        structures=structures,
        rings=rings.astype(np.float32),
        counts=counts.astype(np.float32),
        pathway=pathway.astype(np.float32),
    )
    (cli.output / "report.json").write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps(found, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(HeadOutputsCLI)
