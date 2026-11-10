import sys

import numpy as np
import torch

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.evaluation.metrics import reciprocal_rank
from enveda_casmi.inference.generation import generate, rank_by_score
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.training.lightning import SOURCES, MoleculeDataModule, MoleculeModule

FRIGID_SAMPLES = 16

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
resolved = checkpoint["hyper_parameters"]["config"]
resolved["trainer"]["num_workers"] = 4
module = MoleculeModule(resolved)
module.load_state_dict(checkpoint["state_dict"])
device = torch.device("cuda")
module.to(device).eval()
model = module.model
base = ExperimentConfig.model_validate(resolved)
data = MoleculeDataModule(base, 0)
data.setup("fit")
dataset = data.validation_set
with torch.autocast("cuda", dtype=torch.bfloat16):
    refresh_memory(model.encoder, data.train_set)
settings = {
    "graph and FRIGID": base.model_copy(
        update={
            "generation": base.generation.model_copy(
                update={"frigid_samples": FRIGID_SAMPLES}
            )
        }
    ),
}
for name, config in settings.items():
    found = dict.fromkeys(SOURCES, 0)
    total = reciprocal = molecules = 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for index, batch in enumerate(data.val_dataloader()):
            batch = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            torch.manual_seed(index)
            tokens = model.encoder(batch)
            results = generate(
                model,
                tokens,
                batch["neutral_masses"].tolist(),
                config.generation.validation_samples,
                config,
                np.random.default_rng([config.seed, index]),
                tokens.votes,
            )
            for group, result in zip(batch["groups"].tolist(), results, strict=True):
                answer = data.metric_keys[int(dataset.group_structures[group])]
                ranked = rank_by_score(result.candidates, config.generation.guesses)
                reciprocal += reciprocal_rank([item.key for item in ranked], answer)
                hits = [item for item in result.candidates if item.key == answer]
                total += bool(hits)
                for source in SOURCES:
                    found[source] += any(source in item.sources for item in hits)
                molecules += 1
    by_source = "  ".join(f"{s} {v / molecules:.1%}" for s, v in found.items())
    print(
        f"{name:17s} molecules {molecules}  found {total / molecules:.1%}  "
        f"mrr {reciprocal / molecules:.4f}  by source: {by_source}"
    )
