import sys

import numpy as np
import torch
import torch.nn.functional as F

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import load_graphs
from enveda_casmi.formulas import FORMULA_SCALE
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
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
graphs = load_graphs(config.prepared_dir)
packed = np.array(graphs.fingerprints[::5])
marginal = (
    torch.from_numpy(np.unpackbits(packed, axis=1).mean(axis=0)).float().to(device)
)
print("mean bits per structure", round(marginal.sum().item(), 1))
constant = torch.logit(marginal.clamp(1e-6, 1 - 1e-6))


def overlap(logits, targets):
    results = []
    for row, target in zip(logits, targets, strict=True):
        count = int(target.sum())
        top = row.topk(max(count, 1)).indices
        results.append(target[top].mean().item())
    return results


def scores(logits, targets):
    return (
        F.binary_cross_entropy_with_logits(logits, targets).item(),
        float(np.mean(overlap(logits, targets))),
    )


def measure(loader, batches):
    values = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for number, batch in enumerate(loader):
            if number == batches:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            targets = batch["fingerprints"]
            formulas = batch["formulas"] / FORMULA_SCALE
            no_peaks = dict(batch)
            no_peaks["counts"] = torch.zeros_like(batch["counts"])
            latents = model.encoder(batch)
            stripped = model.encoder(no_peaks)
            cases = {
                "model": latents,
                "no peaks": stripped,
                "shuffled": latents.roll(1, dims=0),
            }
            for name, memory in cases.items():
                logits = model.predict_fingerprint(memory).float()
                mean, _ = model.predict_formula(memory)
                error = (mean.float() - formulas).abs().mean().item() * FORMULA_SCALE
                values.setdefault(name, []).append((*scores(logits, targets), error))
            base = constant.expand_as(targets)
            values.setdefault("constant", []).append((*scores(base, targets), 0.0))
            variation = latents.std(dim=0).mean().item()
            values.setdefault("latent spread", []).append((variation, 0.0, 0.0))
    return values


for label, loader in (
    ("train", data.train_dataloader()),
    ("validation", data.val_dataloader()),
):
    print(label)
    for name, rows in measure(loader, 4).items():
        bce, bits, error = np.mean(rows, axis=0)
        print(
            f"  {name:<14s}bce {bce:.4f}  top bits correct {bits:.3f}  "
            f"formula mean abs error {error:.3f}"
        )
