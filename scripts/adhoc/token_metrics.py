import sys

import polars as pl
import torch
from tqdm import tqdm

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.modeling.bits import TOP_BITS
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule

RARE_BIT = 0.05

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
resolved = checkpoint["hyper_parameters"]["config"]
resolved["trainer"]["num_workers"] = 4
config = ExperimentConfig.model_validate(resolved)
module = MoleculeModule(resolved)
loaded = module.load_state_dict(checkpoint["state_dict"], strict=False)
if loaded.unexpected_keys:
    raise ValueError(f"unknown weights: {loaded.unexpected_keys[:5]}")
device = torch.device("cuda")
module.to(device).eval()
encoder = module.model.encoder
data = MoleculeDataModule(config, 0)
data.setup("fit")
encoder.memory.load_structures(config.structures_dir)
with torch.autocast("cuda", dtype=torch.bfloat16):
    refresh_memory(encoder, data.train_set)
rare = (encoder.memory.marginal() < RARE_BIT).float()
rows, seen = [], set()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for batch in tqdm(data.val_dataloader(), desc="encode"):
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        probabilities = encoder(batch).logits.float().sigmoid()
        fingerprints = batch["fingerprints"].float()
        chosen = probabilities.topk(TOP_BITS, dim=1).indices
        hits = fingerprints.gather(1, chosen)
        strengths = probabilities.gather(1, chosen)
        on_bits = fingerprints.sum(dim=1).clamp(min=1)
        rare_bits = (fingerprints * rare).sum(dim=1)
        metrics = {
            "bit_precision": hits.mean(dim=1),
            "bit_recall": hits.sum(dim=1) / on_bits,
            "rare_recall": (hits * rare[chosen]).sum(dim=1) / rare_bits.clamp(min=1),
            "rare_bits": rare_bits,
            "strength_true": (strengths * hits).sum(dim=1)
            / hits.sum(dim=1).clamp(min=1),
            "strength_false": (strengths * (1 - hits)).sum(dim=1)
            / (1 - hits).sum(dim=1).clamp(min=1),
            "mass_ratio": probabilities.sum(dim=1) / on_bits,
        }
        for row, group in enumerate(batch["groups"].tolist()):
            if group in seen:
                continue
            seen.add(group)
            rows.append({name: float(value[row]) for name, value in metrics.items()})
results = pl.DataFrame(rows)
summary = {
    name: results[name].mean()
    for name in (
        "bit_precision",
        "bit_recall",
        "strength_true",
        "strength_false",
        "mass_ratio",
    )
}
summary["rare_recall"] = results.filter(pl.col("rare_bits") > 0)["rare_recall"].mean()
print(
    f"{sys.argv[1]}  molecules {results.height}  "
    + "  ".join(f"{name} {value:.3f}" for name, value in summary.items()),
    flush=True,
)
