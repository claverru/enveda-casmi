import sys
from pathlib import Path

import numpy as np
import torch

from enveda_casmi.chemistry import ELEMENTS, MAX_VALENCES, VALENCES
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.inference import generation
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule

HYPERVALENT = {ELEMENTS.index("P"): 2, ELEMENTS.index("S"): 4}
FLOOR = 1e-9


def constrained_bonds(
    atoms: np.ndarray, probabilities: np.ndarray, hydrogens: int
) -> np.ndarray:
    size = len(atoms)
    limits = MAX_VALENCES[atoms]
    target = round((np.array(VALENCES)[atoms].sum() - hydrogens) / 2)
    slack = sum(HYPERVALENT.get(int(atom), 0) for atom in atoms) // 2
    scores = np.log(probabilities.clip(FLOOR))
    upper = np.triu(np.ones((size, size), dtype=bool), 1)
    bonds = np.zeros((size, size), dtype=np.int64)
    used = np.zeros(size, dtype=np.int64)
    joined = np.zeros(size, dtype=bool)
    joined[0] = True
    gain = scores[..., 1] - scores[..., 0]
    for _ in range(size - 1):
        open_ = used < limits
        allowed = np.outer(joined & open_, ~joined & open_)
        if not allowed.any():
            break
        first, second = np.unravel_index(
            np.where(allowed, gain, -np.inf).argmax(), gain.shape
        )
        bonds[first, second] = bonds[second, first] = 1
        used[[first, second]] += 1
        joined[second] = True
    total = int(np.triu(bonds, 1).sum())
    while total < target + slack:
        open_ = used < limits
        orders = bonds
        room = (orders < 3) & np.outer(open_, open_) & upper
        if not room.any():
            break
        nxt = np.take_along_axis(scores, (orders + 1).clip(max=3)[..., None], -1)[
            ..., 0
        ]
        now = np.take_along_axis(scores, orders[..., None], -1)[..., 0]
        step = np.where(room, nxt - now, -np.inf)
        if total >= target and step.max() < 0:
            break
        first, second = np.unravel_index(step.argmax(), step.shape)
        bonds[first, second] += 1
        bonds[second, first] += 1
        used[[first, second]] += 1
        total += 1
    return bonds


def collect_constrained(collectors, owners, formulas, atoms, mask, bonds, clean):
    atoms = atoms.cpu().numpy()
    sizes = mask.sum(dim=1).cpu().numpy()
    clean = clean.float().cpu().numpy()
    for row, size in enumerate(sizes):
        graph = constrained_bonds(
            atoms[row, :size], clean[row, :size, :size], int(formulas[row][0])
        )
        collectors[owners[row]].add(atoms[row, :size], graph, formulas[row])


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
with torch.autocast("cuda", dtype=torch.bfloat16):
    refresh_memory(model.encoder, data.train_set)
standard = generation.collect_graphs


def denoise_full(model, tokens, atoms, mask, formulas, bonds, start):
    diffusion = model.diffusion
    for step in range(start, 0, -1):
        time = torch.full((len(atoms),), step / diffusion.steps, device=atoms.device)
        logits = model.denoiser(atoms, bonds, time, formulas, tokens, mask)
        clean = logits.float().softmax(-1)
        bonds = diffusion.previous(bonds, clean, step, mask)
    return bonds, clean


def collect_standard(collectors, owners, formulas, atoms, mask, bonds, clean):
    confidence = clean.gather(-1, bonds.unsqueeze(-1)).squeeze(-1)
    standard(collectors, owners, formulas, atoms, mask, bonds, confidence)


generation.denoise_bonds = denoise_full
totals = {}
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for batch_index, batch in enumerate(data.val_dataloader()):
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        tokens = model.encoder(batch)
        groups = batch["groups"].tolist()
        for name, collector in (
            ("standard", collect_standard),
            ("constrained", collect_constrained),
        ):
            generation.collect_graphs = collector
            torch.manual_seed(batch_index)
            results = generation.generate(
                model,
                tokens,
                batch["neutral_masses"].tolist(),
                config.generation.validation_samples,
                config,
                np.random.default_rng([config.seed, batch_index]),
                tokens.votes,
            )
            entry = totals.setdefault(name, [0, 0, 0, 0, 0, 0.0])
            for group, result in zip(groups, results, strict=True):
                answer = data.metric_keys[int(dataset.group_structures[group])]
                ranked = [
                    item.key
                    for item in generation.rank_by_score(
                        result.candidates, config.generation.guesses
                    )
                ]
                entry[0] += answer in {item.key for item in result.candidates}
                entry[1] += result.valid
                entry[2] += result.matched
                entry[3] += result.samples
                entry[4] += 1
                entry[5] += next(
                    (
                        1 / (rank + 1)
                        for rank, key in enumerate(ranked)
                        if key == answer
                    ),
                    0.0,
                )
        generation.collect_graphs = standard
for name, (found, valid, matched, samples, molecules, reciprocal) in totals.items():
    print(
        f"{name:12s} molecules {molecules}  found {found / molecules:.1%}  "
        f"mrr {reciprocal / molecules:.4f}  valid {valid / samples:.1%}  "
        f"formula match {matched / samples:.1%}"
    )
