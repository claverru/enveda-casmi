import multiprocessing
import sys

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem

from enveda_casmi.chemistry import molecule_from_graph
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.inference.generation import Collector, collect_graphs, denoise_bonds
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.training.lightning import (
    LARGE_ATOMS,
    SMALL_ATOMS,
    MoleculeDataModule,
    MoleculeModule,
)

SAMPLES = 16
PAIR_BUDGET = 128 * 80 * 80
WORKERS = 16
TOP_BITS = 64
LOSS_STEPS = (5, 10, 15, 20, 30)
SAMPLE_STEPS = ((10, False), (20, False), (20, True), (50, False))

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
resolved = checkpoint["hyper_parameters"]["config"]
resolved["trainer"]["num_workers"] = 4
config = ExperimentConfig.model_validate(resolved)
describer = Collector(np.zeros(0), config)


def describe_graph(graph):
    molecule = molecule_from_graph(*graph)
    if molecule is None:
        return None
    smiles = Chem.MolToSmiles(molecule)
    return smiles, None if implausible(molecule) else describer.describe(smiles)


pool = multiprocessing.get_context("fork").Pool(WORKERS)
module = MoleculeModule(resolved)
module.load_state_dict(checkpoint["state_dict"])
device = torch.device("cuda")
module.to(device).eval()
model = module.model
data = MoleculeDataModule(config, 0)
data.setup("fit")
dataset = data.validation_set
diffusion = model.diffusion


def tanimoto(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    shared = (first * second).sum(axis=1)
    return shared / np.maximum(first.sum(axis=1) + second.sum() - shared, 1)


def chunks(widths):
    first = 0
    while first < len(widths):
        last = first + 1
        while (
            last < len(widths) and (last + 1 - first) * widths[last] ** 2 <= PAIR_BUDGET
        ):
            last += 1
        yield first, last
        first = last


def sample(batch, tokens, start, wrong, caches):
    size = len(batch["atoms"])
    sizes = batch["atom_mask"].sum(dim=1).cpu().numpy()
    owners = np.repeat(np.arange(size), SAMPLES)
    owners = owners[np.argsort(sizes[owners], kind="stable")]
    truths = batch["formulas"].cpu().numpy()
    collectors = [Collector(truths[index : index + 1], config) for index in range(size)]
    for collector, cache in zip(collectors, caches, strict=True):
        collector.parsed = cache
    conditioned = (
        tokens.select(torch.arange(size, device=device).roll(1)) if wrong else tokens
    )
    jobs = []
    for first, last in chunks(sizes[owners]):
        part = owners[first:last]
        width = int(sizes[part].max())
        owned = torch.from_numpy(part).to(device)
        atoms = batch["atoms"][owned, :width]
        mask = batch["atom_mask"][owned, :width]
        formulas = batch["formulas"][owned]
        if start == diffusion.steps:
            noisy = diffusion.prior(mask)
        else:
            steps = torch.full((len(part),), start, device=device)
            noisy = diffusion.noise(batch["bonds"][owned, :width, :width], steps, mask)
        bonds = denoise_bonds(
            model, conditioned.select(owned), atoms, mask, formulas, noisy, start
        ).cpu()
        atoms, mask = atoms.cpu(), mask.cpu()
        graphs = [
            (atoms[row, :count].numpy(), bonds[row, :count, :count].numpy())
            for row, count in enumerate(sizes[part])
        ]
        jobs.append((part, atoms, mask, bonds, pool.map_async(describe_graph, graphs)))
    for part, atoms, mask, bonds, job in jobs:
        for owner, described in zip(part, job.get(), strict=True):
            if described is not None:
                caches[owner].setdefault(*described)
        collect_graphs(
            collectors,
            part,
            truths[part].astype(np.int64),
            atoms,
            mask,
            bonds,
            "graph",
        )
    return [collector.result() for collector in collectors]


totals = {}
losses = {}
hits = shown = 0
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    seen = 0
    for batch in data.val_dataloader():
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        tokens = model.encoder(batch)
        seen += len(batch["atoms"])
        truth = batch["fingerprints"].float()
        top = tokens.logits.topk(TOP_BITS, dim=-1).indices
        hits += truth.gather(1, top).sum().item()
        shown += top.numel()
        mask = batch["atom_mask"]
        pairs = diffusion.pair_mask(mask).triu(1)
        target = batch["bonds"][pairs]
        rolled = tokens.select(torch.arange(len(mask), device=device).roll(1))
        for step in LOSS_STEPS:
            times = torch.full((len(mask),), step, device=device)
            noisy = diffusion.noise(batch["bonds"], times, mask)
            for name, memory in (("right", tokens), ("wrong", rolled)):
                logits, _ = model.denoiser(
                    batch["atoms"],
                    noisy,
                    times / diffusion.steps,
                    batch["formulas"],
                    memory,
                    mask,
                )
                logits = logits[pairs]
                entry = losses.setdefault((step, name), [0.0, 0])
                entry[0] += F.cross_entropy(
                    logits.float(), target, reduction="sum"
                ).item()
                entry[1] += len(target)
        structures = dataset.group_structures[batch["groups"].cpu().numpy()]
        truth = truth.cpu().numpy()
        atoms = batch["atom_mask"].sum(dim=1).cpu().numpy()
        medium = (atoms >= SMALL_ATOMS) & (atoms < LARGE_ATOMS)
        caches = [{} for _ in atoms]
        for start, wrong in SAMPLE_STEPS:
            entry = totals.setdefault((start, wrong), [0, 0, 0, 0.0, 0, 0, 0])
            for row, result in enumerate(sample(batch, tokens, start, wrong, caches)):
                answer = data.metric_keys[int(structures[row])]
                found = any(item.key == answer for item in result.candidates)
                entry[0] += found
                entry[5] += found and medium[row]
                entry[6] += medium[row]
                entry[1] += result.valid
                entry[2] += result.samples
                if result.candidates:
                    bits = np.stack([item.bits for item in result.candidates])
                    entry[3] += float(tanimoto(bits, truth[row]).max())
                entry[4] += 1

print(f"molecules {seen}  top-bit precision {hits / shown:.3f}")
for step in LOSS_STEPS:
    right = losses[step, "right"]
    wrong = losses[step, "wrong"]
    right = right[0] / right[1]
    wrong = wrong[0] / wrong[1]
    print(
        f"paired loss t={step:<3d} right {right:.4f} wrong {wrong:.4f} "
        f"gap {(wrong - right) / wrong:.2%}"
    )
for (start, wrong), entry in totals.items():
    print(
        f"from t={start:<3d} {'wrong' if wrong else 'right'} "
        f"found {entry[0] / entry[4]:.1%}  valid {entry[1] / entry[2]:.1%}  "
        f"best tanimoto {entry[3] / entry[4]:.3f}  "
        f"medium found {entry[5] / max(entry[6], 1):.1%} of {entry[6]}"
    )
