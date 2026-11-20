import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.dataset import MoleculeDataset
from enveda_casmi.evaluation.similarity import nearest_similarity
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modular.fingerprints import mist_fingerprints
from enveda_casmi.modular.formulas import FORMULA_TOP, encoder_formulas
from enveda_casmi.modular.joint import JointModel, blend
from enveda_casmi.training.lightning import RELATIVE_SIMILARITY, bank_rows, fold_rows
from scripts.adhoc.evaluate_joint_pipeline import MIST_BATCH, encoded, molecule_spectra
from scripts.adhoc.probe_same_molecule import rank_fingerprints
from scripts.adhoc.sample_joint_novo_lists import encoder_config

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


class MistRetrievalCLI(CLISettings):
    model_config = describe(
        "Class-2 fingerprint match of a joint model's fingerprint sources on the "
        "fold-0 validation molecules: the truth's rank among every labelled structure "
        "fingerprint (as probe_same_molecule part b) for the encoder bits, MIST under "
        "the top-1 formula, and blends of the two. Writes rows.parquet and summary.json"
    )

    checkpoint: Path = Field(description="train_joint_pipeline.py checkpoint")
    encoder: Path = Field(description="Encoder checkpoint the joint run started from")
    output: Path = Field(description="Directory to write")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: MistRetrievalCLI) -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda")
    cli.output.mkdir(parents=True, exist_ok=True)
    config = encoder_config(cli.encoder)
    joint = JointModel.load(cli.checkpoint, config, False)
    joint.to(device).eval()
    train, validation, held = fold_rows(config, 0)
    bank = MoleculeDataset(bank_rows(config, held), config, training=False)
    with torch.inference_mode():
        refresh_memory(joint.model.encoder, bank)
    del bank
    torch.cuda.empty_cache()
    dataset = MoleculeDataset(validation, config, training=False)
    groups = np.arange(len(dataset.group_structures))
    items = [dataset[int(group)] for group in groups]
    spectra = molecule_spectra(dataset, items, config)
    structures = dataset.group_structures[groups].astype(np.int64)
    *formula_outputs, bits = encoded(joint, dataset, items, device)
    lists = encoder_formulas(
        *formula_outputs, config.generation.mass_tolerance_ppm, FORMULA_TOP
    )
    mist = torch.from_numpy(
        mist_fingerprints(joint.fingerprint, spectra, lists, MIST_BATCH, device)
    ).to(device)
    memory = joint.model.encoder.memory
    memory.load_structures(config.structures_dir)
    fingerprints = dataset.graphs.fingerprints
    trained = np.sort(train["structure"].unique().to_numpy())
    novel = (
        nearest_similarity(
            np.array(fingerprints[structures]), np.array(fingerprints[trained]), device
        )
        < RELATIVE_SIMILARITY
    )
    frame = {"structure": structures, "novel": novel}
    summary = {}
    for weight in WEIGHTS:
        probabilities = blend(bits.to(device), mist, weight).clamp(1e-6, 1 - 1e-6)
        found = rank_fingerprints(memory, torch.logit(probabilities), structures)
        label = f"mist {weight:.2f}"
        for score in ("cosine", "likelihood", "tanimoto"):
            ranks = found[f"{score}_rank"]
            frame[f"{label} {score}"] = ranks
            for subset, mask in (("all", np.ones_like(novel)), ("novel", novel)):
                part = ranks[mask]
                summary[f"{label} {score} {subset}"] = {
                    "hit@1": round(float((part <= 1).mean()), 4),
                    "hit@10": round(float((part <= 10).mean()), 4),
                    "hit@100": round(float((part <= 100).mean()), 4),
                    "median rank": float(np.median(part)),
                    "molecules": int(mask.sum()),
                }
        print(
            json.dumps({k: v for k, v in summary.items() if k.startswith(label)}),
            flush=True,
        )
    pl.DataFrame(frame).write_parquet(cli.output / "rows.parquet")
    (cli.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    CliApp.run(MistRetrievalCLI)
