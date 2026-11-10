import multiprocessing
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from tqdm import tqdm

from enveda_casmi.chemistry import molecule_from_graph
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.inference.generation import Collector, sample_graphs
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.modeling.bits import TOP_BITS
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modeling.tokens import SpectrumTokens
from enveda_casmi.training.lightning import (
    LARGE_ATOMS,
    SMALL_ATOMS,
    MoleculeDataModule,
    MoleculeModule,
)

SAMPLES = 16
SIZES = ("small", "medium", "large")
PAIR_BUDGET = 128 * 80 * 80
WORKERS = 16
ROWS_DIRECTORY = Path("outputs/benchmark/rows")


class Recorder:
    def __init__(self, owner: int, graphs: list):
        self.owner = owner
        self.graphs = graphs

    def add(self, atoms, bonds, formula, source) -> None:
        self.graphs.append((self.owner, atoms, bonds, formula, source))


def describe_graph(graph):
    molecule = molecule_from_graph(*graph)
    if molecule is None:
        return None
    smiles = Chem.MolToSmiles(molecule)
    return smiles, None if implausible(molecule) else describer.describe(smiles)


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


def size_class(atoms: int) -> str:
    return SIZES[(atoms >= SMALL_ATOMS) + (atoms >= LARGE_ATOMS)]


def condition_tokens(name: str, probabilities: torch.Tensor, truths: torch.Tensor):
    if name == "true":
        indices = truths.topk(TOP_BITS, dim=1).indices
    elif name == "recall-oracle":
        indices = (2 * truths + probabilities).topk(TOP_BITS, dim=1).indices
    else:
        indices = probabilities.topk(TOP_BITS, dim=1).indices
    true = truths.gather(1, indices)
    strengths = probabilities.gather(1, indices)
    padding = torch.zeros_like(true, dtype=torch.bool)
    if name == "true":
        strengths = true
        padding = true == 0
    elif name == "pred-clean":
        padding = true == 0
    elif name == "strength-oracle":
        strengths = true
    return indices, strengths, padding, true


paths = [Path(argument) for argument in sys.argv[1:]]
checkpoint = torch.load(paths[0], map_location="cpu", weights_only=False)
resolved = checkpoint["hyper_parameters"]["config"]
resolved["trainer"]["num_workers"] = 4
config = ExperimentConfig.model_validate(resolved)
describer = Collector(np.zeros(0), config)
pool = multiprocessing.get_context("fork").Pool(WORKERS)
module = MoleculeModule(resolved)
loaded = module.load_state_dict(checkpoint["state_dict"], strict=False)
if loaded.unexpected_keys:
    raise ValueError(f"unknown weights: {loaded.unexpected_keys[:5]}")
device = torch.device("cuda")
module.to(device).eval()
model = module.model
data = MoleculeDataModule(config, 0)
data.setup("fit")
dataset = data.validation_set
model.encoder.memory.load_structures(config.structures_dir)
model.diffusion.marginals.copy_(data.bond_marginals.to(device))
with torch.autocast("cuda", dtype=torch.bfloat16):
    refresh_memory(model.encoder, data.train_set)

structures, formulas, truths, predictions, spectra = [], [], [], [], []
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for batch in tqdm(data.val_dataloader(), desc="encode"):
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        tokens = model.encoder(batch)
        probabilities = tokens.logits.float().sigmoid()
        for row, group in enumerate(batch["groups"].tolist()):
            structure = int(dataset.group_structures[group])
            if structure in structures:
                continue
            structures.append(structure)
            formulas.append(batch["formulas"][row].cpu().numpy())
            truths.append(batch["fingerprints"][row].float().cpu())
            predictions.append(probabilities[row].cpu())
            keep = ~tokens.spectrum.padding[row]
            spectra.append(tokens.spectrum.values[row][keep].float().cpu())
formulas = np.stack(formulas).astype(np.int64)
truths = torch.stack(truths).to(device)
predictions = torch.stack(predictions).to(device)
width = max(len(values) for values in spectra)
spectrum_values = torch.zeros(len(spectra), width, spectra[0].shape[1], device=device)
spectrum_padding = torch.ones(len(spectra), width, dtype=torch.bool, device=device)
for row, values in enumerate(spectra):
    spectrum_values[row, : len(values)] = values.to(device)
    spectrum_padding[row, : len(values)] = False
answers = [data.metric_keys[structure] for structure in structures]
sizes = [size_class(int(counts[1:].sum())) for counts in formulas]
truth_count = truths.sum(dim=1).long().cpu().numpy()
print(
    f"molecules {len(structures)}  sizes "
    + "  ".join(f"{name} {sizes.count(name)}" for name in SIZES),
    flush=True,
)
order = np.argsort(np.repeat(formulas[:, 1:].sum(axis=1), SAMPLES), kind="stable")
owners = np.repeat(np.arange(len(structures)), SAMPLES)[order]
widths = formulas[owners, 1:].sum(axis=1)
caches = [{} for _ in structures]
predictor = model.encoder.predictor
ROWS_DIRECTORY.mkdir(parents=True, exist_ok=True)
for condition in ("pred", "pred-clean", "strength-oracle", "recall-oracle", "true"):
    torch.manual_seed(config.seed)
    collectors = [Collector(formula[None], config) for formula in formulas]
    jobs = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        indices, strengths, padding, true = condition_tokens(
            condition, predictions, truths
        )
        bits = predictor.embedding(indices) + predictor.strength(
            strengths.unsqueeze(-1)
        )
        bits = bits.float() * (~padding).unsqueeze(-1)
        tokens = SpectrumTokens(
            torch.cat([spectrum_values, bits], dim=1),
            torch.cat([spectrum_padding, padding], dim=1),
        )
        for first, last in tqdm(list(chunks(widths)), desc=condition, mininterval=10):
            graphs = []
            recorders = [Recorder(index, graphs) for index in range(len(formulas))]
            part = owners[first:last]
            sample_graphs(model, tokens, recorders, part, formulas[part])
            described = pool.map_async(
                describe_graph, [(atoms, bonds) for _, atoms, bonds, _, _ in graphs]
            )
            jobs.append((graphs, described))
    for graphs, described in jobs:
        for (owner, atoms, bonds, formula, source), entry in zip(
            graphs, described.get(), strict=True
        ):
            if entry is not None:
                caches[owner].setdefault(*entry)
            collectors[owner].parsed = caches[owner]
            collectors[owner].add(atoms, bonds, formula, source)
    results = [collector.result() for collector in collectors]
    found = np.array(
        [
            any(item.key == answer for item in result.candidates)
            for result, answer in zip(results, answers, strict=True)
        ]
    )
    samples = sum(result.samples for result in results)
    valid = sum(result.valid for result in results)
    used = (~padding).sum(dim=1).cpu().numpy()
    true_tokens = (true * (~padding)).sum(dim=1).long().cpu().numpy()
    slices = "  ".join(
        f"{name} {found[[size == name for size in sizes]].mean():.1%}" for name in SIZES
    )
    print(
        f"{condition:>16s}  found {found.mean():.1%}  valid {valid / samples:.1%}  "
        f"tokens {used.mean():.1f}  true tokens {true_tokens.mean():.1f}  "
        f"found by size: {slices}",
        flush=True,
    )
    pl.DataFrame(
        {
            "structure": structures,
            "size": sizes,
            "truth_count": truth_count,
            "tokens": used,
            "true_tokens": true_tokens,
            "found": found,
            "valid": [result.valid / max(result.samples, 1) for result in results],
        }
    ).write_parquet(ROWS_DIRECTORY / f"probe-knngrad-{condition}.parquet")
