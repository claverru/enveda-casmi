import copy
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from tqdm import tqdm

from enveda_casmi.chemistry import molecule_from_graph
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import STRUCTURES
from enveda_casmi.inference.generation import Collector, sample_graphs
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.modeling.bits import TOP_BITS
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modeling.tokens import SpectrumTokens
from enveda_casmi.training.lightning import (
    LARGE_ATOMS,
    NATURAL_PRODUCT_LIBRARY,
    SMALL_ATOMS,
    MoleculeDataModule,
    MoleculeModule,
)
from enveda_casmi.training.pretraining import DECODER_PREFIXES

MOLECULES = 1024
SAMPLES = 16
LARGE_RING = 7
SIZES = ("small", "medium", "large")
PAIR_BUDGET = 128 * 80 * 80
SPECTRUM_MOLECULES = 1280
SELECTION_FOLD = 1
ENCODER_FOLD = 0
WORKERS = 16
ROWS_DIRECTORY = Path("outputs/benchmark/rows")


def load_strict(model: torch.nn.Module, state: dict) -> None:
    loaded = model.load_state_dict(state, strict=False)
    if loaded.unexpected_keys:
        raise ValueError(f"unknown weights: {loaded.unexpected_keys[:5]}")


def decoder_state(path: Path) -> dict:
    if path.suffix != ".ckpt":
        return torch.load(path, map_location="cpu", weights_only=True)
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    return {
        name.removeprefix("model."): value
        for name, value in state.items()
        if name.removeprefix("model.").startswith(DECODER_PREFIXES)
    }


def probability_tokens(model, probabilities: torch.Tensor) -> SpectrumTokens:
    predictor = model.encoder.predictor
    ranked = probabilities.topk(TOP_BITS, dim=1)
    padding = ranked.values == 0
    padding[:, 0] = False
    values = predictor.embedding(ranked.indices)
    values = values + predictor.strength(ranked.values.unsqueeze(-1))
    return SpectrumTokens(values * (~padding).unsqueeze(-1), padding)


def ring_flags(smiles: str) -> tuple[bool, bool]:
    molecule = Chem.MolFromSmiles(smiles)
    rings = molecule.GetRingInfo().AtomRings()
    large = any(len(ring) >= LARGE_RING for ring in rings)
    return large, rdMolDescriptors.CalcNumBridgeheadAtoms(molecule) > 0


def size_class(atoms: int) -> str:
    return SIZES[(atoms >= SMALL_ATOMS) + (atoms >= LARGE_ATOMS)]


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


predicted_mode = "--predicted" in sys.argv
paths = [Path(argument) for argument in sys.argv[2:] if argument != "--predicted"]
checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
resolved = checkpoint["hyper_parameters"]["config"]
resolved["trainer"]["num_workers"] = 4
if not predicted_mode:
    resolved["validation"]["molecules"] = SPECTRUM_MOLECULES
config = ExperimentConfig.model_validate(resolved)
describer = Collector(np.zeros(0), config)
pool = multiprocessing.get_context("fork").Pool(WORKERS)
module = MoleculeModule(resolved)
load_strict(
    module,
    {
        name: value
        for name, value in checkpoint["state_dict"].items()
        if not name.removeprefix("model.").startswith(DECODER_PREFIXES)
    },
)
device = torch.device("cuda")
module.to(device).eval()
reference = module.model
fold = ENCODER_FOLD if predicted_mode else SELECTION_FOLD
data = MoleculeDataModule(config, fold)
data.setup("fit")
dataset = data.validation_set
smiles = pl.read_parquet(config.structures_dir / STRUCTURES, columns=["smiles"])[
    "smiles"
].to_list()
if predicted_mode:
    reference.encoder.memory.load_structures(config.structures_dir)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        refresh_memory(reference.encoder, data.train_set)

structures, formulas, truths, predictions = [], [], [], []
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for batch in data.val_dataloader():
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        predicted = torch.zeros_like(batch["fingerprints"], dtype=torch.float32)
        if predicted_mode:
            predicted = reference.encoder(batch).logits.float().sigmoid()
        for row, group in enumerate(batch["groups"].tolist()):
            structure = int(dataset.group_structures[group])
            if structure in structures:
                continue
            structures.append(structure)
            formulas.append(batch["formulas"][row].cpu().numpy())
            truths.append(batch["fingerprints"][row].float().cpu())
            predictions.append(predicted[row].cpu())
        if len(structures) >= MOLECULES:
            break
formulas = np.stack(formulas[:MOLECULES]).astype(np.int64)
truths = torch.stack(truths[:MOLECULES]).to(device)
predictions = torch.stack(predictions[:MOLECULES]).to(device)
structures = structures[:MOLECULES]
answers = [data.metric_keys[structure] for structure in structures]
sizes = [size_class(int(counts[1:].sum())) for counts in formulas]
natural_structures = {
    int(dataset.group_structures[group])
    for group, library in enumerate(dataset.group_libraries)
    if library == NATURAL_PRODUCT_LIBRARY
}
natural = np.array([structure in natural_structures for structure in structures])
true_rings = np.array([ring_flags(smiles[structure]) for structure in structures])
print(
    f"fold {fold}  molecules {len(structures)}  truth: large rings {true_rings[:, 0].mean():.1%}  "
    f"bridged {true_rings[:, 1].mean():.1%}  sizes "
    + "  ".join(f"{name} {sizes.count(name)}" for name in SIZES)
    + f"  natural products {natural.sum()}",
    flush=True,
)
order = np.argsort(np.repeat(formulas[:, 1:].sum(axis=1), SAMPLES), kind="stable")
owners = np.repeat(np.arange(len(structures)), SAMPLES)[order]
widths = formulas[owners, 1:].sum(axis=1)
truth_bits = truths.cpu().numpy()
caches = [{} for _ in structures]

binarised = torch.zeros_like(predictions).scatter_(
    1, predictions.topk(TOP_BITS, dim=1).indices, 1.0
)
conditions = [("true", truths)] + (
    [("predicted", predictions), ("binarised", binarised)] if predicted_mode else []
)
ROWS_DIRECTORY.mkdir(parents=True, exist_ok=True)
for path in paths:
    label = path.parents[2].name if path.suffix == ".ckpt" else path.parent.name
    model = copy.deepcopy(reference)
    load_strict(model, decoder_state(path))
    for condition, fingerprints in conditions:
        torch.manual_seed(config.seed)
        collectors = [Collector(formula[None], config) for formula in formulas]
        jobs = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = probability_tokens(model, fingerprints)
            for first, last in tqdm(
                list(chunks(widths)), desc=f"{label} {condition}", mininterval=10
            ):
                graphs = []
                recorders = [Recorder(index, graphs) for index in range(len(formulas))]
                part = owners[first:last]
                sample_graphs(model, tokens, recorders, part, formulas[part])
                described = pool.map_async(
                    describe_graph,
                    [(atoms, bonds) for _, atoms, bonds, _, _ in graphs],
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
        kept = sum(result.matched for result in results)
        similarity, rings, counted = [], np.zeros(2), 0
        for row, result in enumerate(results):
            if not result.candidates:
                similarity.append(0.0)
                continue
            bits = np.stack([item.bits for item in result.candidates])
            shared = (bits * truth_bits[row]).sum(axis=1)
            union = bits.sum(axis=1) + truth_bits[row].sum() - shared
            similarity.append(float((shared / np.maximum(union, 1)).max()))
            for item in result.candidates:
                rings += item.count * np.array(ring_flags(item.smiles))
                counted += item.count
        slices = "  ".join(
            f"{name} {found[[size == name for size in sizes]].mean():.1%}"
            for name in SIZES
        )
        print(
            f"{label:>20s} {condition:>9s}  found {found.mean():.1%}  "
            f"valid {valid / samples:.1%}  kept {kept / max(valid, 1):.1%}  "
            f"tanimoto {np.mean(similarity):.3f}  "
            f"large rings {rings[0] / max(counted, 1):.1%}  "
            f"bridged {rings[1] / max(counted, 1):.1%}  found by size: {slices}  "
            f"natural products: found {found[natural].mean():.1%} "
            f"tanimoto {np.mean(np.array(similarity)[natural]):.3f}  "
            f"others: found {found[~natural].mean():.1%} "
            f"tanimoto {np.mean(np.array(similarity)[~natural]):.3f}",
            flush=True,
        )
        valid_rows = [result.valid / max(result.samples, 1) for result in results]
        pl.DataFrame(
            {
                "structure": structures,
                "found": found,
                "tanimoto": similarity,
                "valid": valid_rows,
            }
        ).write_parquet(ROWS_DIRECTORY / f"{label}-{condition}.parquet")
