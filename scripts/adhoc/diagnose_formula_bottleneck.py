import sys

import numpy as np
import polars as pl
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from enveda_casmi.chemistry import metric_key
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import STRUCTURES
from enveda_casmi.inference.generation import (
    atom_tensors,
    collect_candidates,
    generate,
    sample_bonds,
)
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule

SAMPLES = 64
checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
resolved = checkpoint["hyper_parameters"]["config"]
resolved["trainer"]["num_workers"] = 2
config = ExperimentConfig.model_validate(resolved)
module = MoleculeModule(resolved)
module.load_state_dict(checkpoint["state_dict"])
device = torch.device("cuda")
module.to(device).eval()
data = MoleculeDataModule(config, 0)
data.setup("validate")
smiles = pl.read_parquet(config.prepared_dir / STRUCTURES, columns=["smiles"])["smiles"]
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprint(text):
    return generator.GetFingerprint(Chem.MolFromSmiles(text))


def summarise(generation, truth_key, truth_fingerprint):
    guesses = [item for item in generation.candidates if item.formula_match]
    best = max(
        (
            DataStructs.TanimotoSimilarity(fingerprint(item.smiles), truth_fingerprint)
            for item in guesses
        ),
        default=0.0,
    )
    return {
        "hit": any(item.key == truth_key for item in generation.candidates),
        "best_tanimoto": best,
        "valid": generation.valid / max(generation.samples, 1),
        "matched": generation.matched / max(generation.samples, 1),
    }


rows = []
random = np.random.default_rng(config.seed)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for batch in data.val_dataloader():
        batch = {key: value.to(device) for key, value in batch.items()}
        latents = module.model.encoder(batch)
        queries = module.model.predict_fingerprint(latents).float().sigmoid()
        for index, group in enumerate(batch["groups"].tolist()):
            structure = data.validation_set.group_structures[group]
            answer = smiles[int(structure)]
            truth_key = metric_key(answer)
            truth_fingerprint = fingerprint(answer)
            predicted = generate(
                module.model,
                latents[index : index + 1],
                batch["neutral_masses"][index].item(),
                SAMPLES,
                config,
                random,
            )
            formula = batch["formulas"][index].cpu().numpy().astype(np.int16)
            drawn = np.repeat(formula[None], SAMPLES, axis=0)
            atoms, mask, tensors = atom_tensors(drawn, device)
            expanded = latents[index : index + 1].expand(SAMPLES, -1, -1)
            bonds = sample_bonds(module.model, expanded, atoms, mask, tensors)
            known = collect_candidates(
                atoms.cpu().numpy(),
                mask.cpu().numpy(),
                bonds.cpu().numpy(),
                drawn,
                queries[index].cpu().numpy(),
                config,
            )
            rows.append(
                {
                    "heavy_atoms": int(formula[1:].sum()),
                    **{
                        f"predicted_{name}": value
                        for name, value in summarise(
                            predicted, truth_key, truth_fingerprint
                        ).items()
                    },
                    **{
                        f"known_{name}": value
                        for name, value in summarise(
                            known, truth_key, truth_fingerprint
                        ).items()
                    },
                }
            )
results = pl.DataFrame(rows)
print(results.drop("heavy_atoms").mean().to_dicts()[0])
print(
    results.with_columns(size=(pl.col("heavy_atoms") // 10 * 10))
    .group_by("size")
    .agg(
        pl.len(),
        pl.col("known_hit").mean().round(3),
        pl.col("known_matched").mean().round(3),
        pl.col("known_best_tanimoto").mean().round(3),
    )
    .sort("size")
    .to_dicts()
)
