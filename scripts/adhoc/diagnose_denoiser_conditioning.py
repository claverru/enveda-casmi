import csv
import sys

import torch
import torch.nn.functional as F

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule

with open(sys.argv[2]) as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    if row.get("train/graph_epoch"):
        print(
            "epoch",
            row["epoch"],
            "train graph",
            round(float(row["train/graph_epoch"]), 4),
            "formula",
            round(float(row["train/formula_epoch"]), 3),
            "fingerprint",
            round(float(row["train/fingerprint_epoch"]), 4),
        )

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
print("marginals", model.diffusion.marginals.tolist())
print(
    "alpha_bar",
    [round(model.diffusion.alpha_bars[s].item(), 3) for s in (1, 5, 10, 25, 40, 50)],
)


def measure(loader, batches):
    totals = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for number, batch in enumerate(loader):
            if number == batches:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            latents = model.encoder(batch)
            shuffled = latents.roll(1, dims=0)
            mask = batch["atom_mask"]
            pairs = model.diffusion.pair_mask(mask).triu(1)
            target = batch["bonds"][pairs]
            for step in (1, 5, 10, 25, 40, 50):
                steps = torch.full((len(mask),), step, device=device)
                noisy = model.diffusion.noise(batch["bonds"], steps, mask)
                for name, memory in (("true", latents), ("wrong", shuffled)):
                    logits = model.denoiser(
                        batch["atoms"],
                        noisy,
                        steps / 50,
                        batch["formulas"],
                        memory,
                        mask,
                    )[pairs]
                    entry = totals.setdefault((step, name), [0.0, 0, 0, 0, 0, 0])
                    predicted = logits.argmax(-1)
                    bonded = target > 0
                    entry[0] += F.cross_entropy(
                        logits.float(), target, reduction="sum"
                    ).item()
                    entry[1] += len(target)
                    entry[2] += (predicted[bonded] == target[bonded]).sum().item()
                    entry[3] += bonded.sum().item()
                    entry[4] += (predicted > 0).sum().item()
                    whole = torch.zeros_like(batch["bonds"], dtype=torch.bool)
                    whole[pairs] = predicted != target
                    entry[5] += (~whole.flatten(1).any(1)).sum().item()
            totals.setdefault("molecules", [0])[0] += len(mask)
    return totals


for label, loader in (
    ("train", data.train_dataloader()),
    ("validation", data.val_dataloader()),
):
    totals = measure(loader, 4)
    molecules = totals.pop("molecules")[0]
    print(label, "molecules", molecules)
    for (step, name), entry in sorted(totals.items()):
        print(
            f"  t={step:<3d}{name:<6s}ce {entry[0] / entry[1]:.4f}  "
            f"bond recall {entry[2] / entry[3]:.3f}  "
            f"predicted bonds per true {entry[4] / entry[3]:.3f}  "
            f"graphs exact {entry[5] / molecules:.3f}"
        )
