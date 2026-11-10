import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import STRUCTURES
from enveda_casmi.evaluation.metrics import reciprocal_rank
from enveda_casmi.inference.generation import generate, rank_by_score
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule

checkpoint_path = Path(sys.argv[1])
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
resolved = checkpoint["hyper_parameters"]["config"]
resolved["trainer"]["num_workers"] = 4
config = ExperimentConfig.model_validate(resolved)
module = MoleculeModule(resolved)
module.load_state_dict(checkpoint["state_dict"])
device = torch.device("cuda")
module.to(device).eval()
model = module.model
data = MoleculeDataModule(config, 0)
data.setup("fit")
dataset = data.validation_set
structures = pl.read_parquet(config.structures_dir / STRUCTURES, columns=["smiles"])
smiles = structures["smiles"].to_list()
generation = config.generation
with torch.autocast("cuda", dtype=torch.bfloat16):
    refresh_memory(model.encoder, data.train_set)

rows = []
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for batch_index, batch in enumerate(data.val_dataloader()):
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        tokens = model.encoder(batch)
        results = generate(
            model,
            tokens,
            batch["neutral_masses"].tolist(),
            generation.validation_samples,
            config,
            np.random.default_rng([config.seed, batch_index]),
            tokens.votes,
        )
        truths = batch["formulas"].cpu().numpy()
        truth_bits = batch["fingerprints"].cpu().numpy()
        groups = batch["groups"].tolist()
        owners = batch["spectrum_molecule"].cpu().numpy()
        spectrum_adducts = batch["adducts"].cpu().numpy()
        predicted = (
            torch.sigmoid(model.predict_fingerprint(tokens)).float().cpu().numpy()
        )
        for row, (group, truth, result) in enumerate(
            zip(groups, truths, results, strict=True)
        ):
            matches = np.flatnonzero((result.formulas == truth).all(axis=1))
            structure = int(dataset.group_structures[group])
            answer = data.metric_keys[structure]
            ranked = [
                item.key
                for item in rank_by_score(result.candidates, generation.guesses)
            ]
            best = 0.0
            if result.candidates:
                bits = np.stack([item.bits for item in result.candidates])
                shared = (bits * truth_bits[row]).sum(axis=1)
                union = bits.sum(axis=1) + truth_bits[row].sum() - shared
                best = float((shared / np.maximum(union, 1)).max())
            top = np.argsort(-predicted[row])[:64]
            rows.append(
                {
                    "structure": structure,
                    "smiles": smiles[structure],
                    "library": dataset.group_libraries[group],
                    "nearest": data.nearest[structure],
                    "atoms": int(
                        np.diff(dataset.graphs.atom_offsets[structure : structure + 2])[
                            0
                        ]
                    ),
                    "spectra": int((owners == row).sum()),
                    "adducts": sorted(
                        {
                            ADDUCTS[item]
                            for item in spectrum_adducts[owners == row].tolist()
                        }
                    ),
                    "mass": float(batch["neutral_masses"][row]),
                    "formula_rank": int(matches[0]) if len(matches) else -1,
                    "found": answer in {item.key for item in result.candidates},
                    "reciprocal_rank": reciprocal_rank(ranked, answer),
                    "candidates": len(result.candidates),
                    "samples": result.samples,
                    "valid": result.valid,
                    "matched": result.matched,
                    "best_tanimoto": best,
                    "bit_precision": float(truth_bits[row][top].mean()),
                }
            )
output = checkpoint_path.parent.parent / "validation_molecules.parquet"
pl.DataFrame(rows).write_parquet(output)
print(f"wrote {len(rows)} molecules to {output}")
