import multiprocessing
import os
from dataclasses import dataclass
from functools import cache, partial
from multiprocessing.pool import Pool
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from enveda_casmi.chemistry import (
    ELEMENT_IDS,
    canonical_molecule,
    formula_counts,
    graph_hydrogens,
    graph_of,
    molecule_from_graph,
    molecule_key,
    packed_fingerprint,
)
from enveda_casmi.config import ExperimentConfig, FingerprintConfig
from enveda_casmi.data.dataset import pad_graphs
from enveda_casmi.formulas import (
    EXACT_MASSES,
    candidate_formulas,
    formula_keys,
    formula_scores,
)
from enveda_casmi.inference.constraints import solve_bonds
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.modeling.frigid import FrigidDecoder
from enveda_casmi.modeling.graph import CrossCondition
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modeling.tokens import SpectrumTokens

FALLBACK_SMILES = "C"
VOTE_WEIGHT = 2.0
VOTE_FLOOR = 1e-3
MASS_ERROR_PPM = 2.0
FRIGID_THRESHOLD = 0.187
WORKERS = min(16, os.cpu_count())
FULL_BATCH_ATOMS = 60


@dataclass
class Candidate:
    smiles: str
    key: str
    count: int
    formula_match: bool
    bits: np.ndarray
    sources: set[str]


@dataclass
class Generation:
    candidates: list[Candidate]
    formulas: np.ndarray
    samples: int
    valid: int
    matched: int


def describe(
    smiles: str, fingerprint: FingerprintConfig
) -> tuple[str, np.ndarray] | None:
    canonical = canonical_molecule(smiles)
    key = None if canonical is None else molecule_key(canonical)
    if key is None:
        return None
    bits = np.unpackbits(packed_fingerprint(canonical, fingerprint))
    return key, bits[: fingerprint.bits].astype(np.float32)


def read_graph(graph: tuple[np.ndarray, np.ndarray]) -> tuple | None:
    molecule = molecule_from_graph(*graph)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule), formula_counts(molecule), implausible(molecule)


@cache
def graph_pool() -> Pool:
    return multiprocessing.get_context("spawn").Pool(WORKERS)


class Collector:
    def __init__(self, formulas: np.ndarray, config: ExperimentConfig):
        self.formulas = formulas
        self.config = config
        self.parsed = {}
        self.found = {}
        self.samples = 0
        self.valid = 0
        self.matched = 0

    def describe(self, smiles: str) -> tuple[str, np.ndarray] | None:
        return describe(smiles, self.config.fingerprint)

    def add(
        self, atoms: np.ndarray, bonds: np.ndarray, formula: np.ndarray, source: str
    ) -> None:
        self.add_molecule(molecule_from_graph(atoms, bonds), formula, source)

    def add_molecule(
        self, molecule: Chem.Mol | None, formula: np.ndarray, source: str
    ) -> None:
        if molecule is None:
            self.record(None, None, formula, source)
            return
        smiles = Chem.MolToSmiles(molecule)
        if smiles not in self.parsed:
            self.parsed[smiles] = (
                None if implausible(molecule) else self.describe(smiles)
            )
        self.record(smiles, formula_counts(molecule), formula, source)

    def record(
        self,
        smiles: str | None,
        counts: np.ndarray | None,
        formula: np.ndarray,
        source: str,
    ) -> None:
        self.samples += 1
        described = None if smiles is None else self.parsed[smiles]
        if described is None:
            return
        key, bits = described
        match = bool((counts == formula).all())
        self.valid += 1
        self.matched += match
        if key in self.found:
            self.found[key].count += 1
            self.found[key].formula_match |= match
            self.found[key].sources.add(source)
        else:
            self.found[key] = Candidate(smiles, key, 1, match, bits, {source})

    def result(self) -> Generation:
        return Generation(
            list(self.found.values()),
            self.formulas,
            self.samples,
            self.valid,
            self.matched,
        )


class Recorder:
    def __init__(self, owner: int, graphs: list):
        self.owner = owner
        self.graphs = graphs

    def add(
        self, atoms: np.ndarray, bonds: np.ndarray, formula: np.ndarray, source: str
    ) -> None:
        self.graphs.append((self.owner, atoms, bonds, formula, source))


class GraphReader:
    def __init__(self, collectors: list[Collector], fingerprint: FingerprintConfig):
        self.collectors = collectors
        self.describer = partial(describe, fingerprint=fingerprint)
        self.pool = graph_pool()
        self.graphs = []
        self.recorders = [
            Recorder(owner, self.graphs) for owner in range(len(collectors))
        ]
        self.reads = []
        self.checked = 0
        self.described = {}

    def submit(self) -> None:
        if self.graphs:
            graphs = self.graphs.copy()
            self.graphs.clear()
            handle = self.pool.map_async(
                read_graph, [(atoms, bonds) for _, atoms, bonds, _, _ in graphs]
            )
            self.reads.append((graphs, handle))
        self.describe(wait=False)

    def describe(self, wait: bool) -> None:
        while self.checked < len(self.reads):
            _, handle = self.reads[self.checked]
            if not wait and not handle.ready():
                return
            fresh = list(
                dict.fromkeys(
                    entry[0]
                    for entry in handle.get()
                    if entry is not None
                    and not entry[2]
                    and entry[0] not in self.described
                )
            )
            if fresh:
                job = self.pool.map_async(self.describer, fresh)
                for position, smiles in enumerate(fresh):
                    self.described[smiles] = (job, position)
            self.checked += 1

    def drain(self) -> None:
        self.submit()
        self.describe(wait=True)
        for graphs, handle in self.reads:
            for (owner, _, _, formula, source), entry in zip(
                graphs, handle.get(), strict=True
            ):
                collector = self.collectors[owner]
                if entry is None:
                    collector.record(None, None, formula, source)
                    continue
                smiles, counts, rejected = entry
                if smiles not in collector.parsed:
                    collector.parsed[smiles] = None if rejected else self.lookup(smiles)
                collector.record(smiles, counts, formula, source)
        self.reads.clear()
        self.checked = 0

    def lookup(self, smiles: str) -> tuple[str, np.ndarray] | None:
        job, position = self.described[smiles]
        return job.get()[position]


def vote_shares(
    formulas: np.ndarray, voters: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    keys = formula_keys(voters)
    unique = np.unique(np.append(keys, -1))
    sums = ((unique[:, None] == keys) * weights).sum(axis=1)
    wanted = formula_keys(formulas)
    found = np.searchsorted(unique, wanted).clip(max=len(unique) - 1)
    return np.where(unique[found] == wanted, sums[found], sums.dtype.type(0))


def ranked_formulas(
    mean: np.ndarray,
    log_variance: np.ndarray,
    mass: float,
    tolerance_ppm: float,
    votes: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    formulas = candidate_formulas(mass, tolerance_ppm)
    scores = formula_scores(formulas, mean, log_variance)
    errors = (formulas @ EXACT_MASSES - mass) / mass * 1e6
    scores = scores - 0.5 * (errors / MASS_ERROR_PPM) ** 2
    if votes is not None:
        scores = scores + VOTE_WEIGHT * np.log(
            vote_shares(formulas, *votes) + VOTE_FLOOR
        )
    order = np.argsort(-scores, kind="stable")
    return formulas[order], scores[order]


def draw_formulas(
    formulas: np.ndarray,
    scores: np.ndarray,
    samples: int,
    temperature: float,
    random: np.random.Generator,
) -> np.ndarray:
    weights = scores / temperature
    weights = np.exp(weights - weights.max())
    return formulas[random.choice(len(formulas), samples, p=weights / weights.sum())]


def atom_tensors(
    formulas: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    heavy = formulas[:, 1:]
    sizes = heavy.sum(axis=1)
    atoms = np.zeros((len(formulas), sizes.max()), dtype=np.int64)
    mask = np.zeros(atoms.shape, dtype=bool)
    for index, counts in enumerate(heavy):
        values = np.repeat(np.arange(len(counts)), counts)
        atoms[index, : len(values)] = values
        mask[index, : len(values)] = True
    return (
        torch.from_numpy(atoms).to(device),
        torch.from_numpy(mask).to(device),
        torch.from_numpy(formulas.astype(np.float32)).to(device),
    )


@torch.inference_mode()
def denoise_bonds(
    model: MoleculeModel,
    condition: CrossCondition,
    atoms: torch.Tensor,
    mask: torch.Tensor,
    formulas: torch.Tensor,
    bonds: torch.Tensor,
    hydrogens: torch.Tensor,
    start: int,
) -> torch.Tensor:
    diffusion = model.diffusion
    for step in range(start, 0, -1):
        time = torch.full((len(atoms),), step / diffusion.steps, device=atoms.device)
        logits, hydrogen_logits = model.denoiser(
            atoms, bonds, hydrogens, time, formulas, condition, mask
        )
        clean = logits.float().softmax(-1)
        bonds = diffusion.previous(bonds, clean, step, mask)
        hydrogens = diffusion.previous_hydrogens(
            hydrogens, hydrogen_logits.float().softmax(-1), atoms, step, mask
        )
    return solve_bonds(clean, hydrogen_logits, atoms, mask, formulas[:, 0].long())


def collect_graphs(
    collectors: list[Collector],
    owners: np.ndarray,
    formulas: np.ndarray,
    atoms: torch.Tensor,
    mask: torch.Tensor,
    bonds: torch.Tensor,
    source: str,
) -> None:
    atoms = atoms.cpu().numpy()
    sizes = mask.sum(dim=1).cpu().numpy()
    bonds = bonds.to(torch.uint8).cpu().numpy()
    for row, size in enumerate(sizes):
        collectors[owners[row]].add(
            atoms[row, :size], bonds[row, :size, :size], formulas[row], source
        )


def sample_graphs(
    model: MoleculeModel,
    tokens: SpectrumTokens,
    collectors: list[Collector],
    owners: np.ndarray,
    formulas: np.ndarray,
) -> None:
    device = tokens.values.device
    atoms, mask, tensors = atom_tensors(formulas, device)
    owned = torch.from_numpy(owners).to(device)
    bonds = denoise_bonds(
        model,
        model.denoiser.prepare(tokens.select(owned)),
        atoms,
        mask,
        tensors,
        model.diffusion.prior(mask),
        model.diffusion.prior_hydrogens(atoms, mask),
        model.diffusion.steps,
    )
    collect_graphs(collectors, owners, formulas, atoms, mask, bonds, "graph")


def draft_tensors(
    drafts: list[Chem.Mol], config: ExperimentConfig, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    graphs = []
    for draft in drafts:
        elements, edges = graph_of(draft, config.graph)
        graphs.append(
            (
                np.frombuffer(elements, dtype=np.uint8),
                np.frombuffer(edges, dtype=np.uint8).reshape(-1, 3),
            )
        )
    atoms, mask, bonds = pad_graphs(graphs)
    return (
        torch.from_numpy(atoms).to(device),
        torch.from_numpy(mask).to(device),
        torch.from_numpy(bonds).to(device),
    )


def refinable(
    draft: Chem.Mol | None, formula: np.ndarray, config: ExperimentConfig
) -> bool:
    if draft is None or graph_of(draft, config.graph) is None:
        return False
    return bool((formula_counts(draft)[1:] == formula[1:]).all())


def refine_drafts(
    model: MoleculeModel,
    tokens: SpectrumTokens,
    collectors: list[Collector],
    owners: np.ndarray,
    formulas: np.ndarray,
    drafts: list[Chem.Mol | None],
    config: ExperimentConfig,
) -> None:
    kept = [
        row
        for row, draft in enumerate(drafts)
        if refinable(draft, formulas[row], config)
    ]
    if not kept:
        return
    device = tokens.values.device
    formulas = formulas[kept]
    owners = owners[kept]
    atoms, mask, clean = draft_tensors([drafts[row] for row in kept], config, device)
    start = config.generation.refine_start
    steps = torch.full((len(kept),), start, device=device)
    totals = [formula_counts(drafts[row])[0] for row in kept]
    hydrogens = graph_hydrogens(
        atoms.cpu().numpy(), clean.cpu().numpy(), mask.cpu().numpy(), totals
    )
    hydrogens = torch.from_numpy(hydrogens).to(device)
    bonds = denoise_bonds(
        model,
        model.denoiser.prepare(tokens.select(torch.from_numpy(owners).to(device))),
        atoms,
        mask,
        torch.from_numpy(formulas.astype(np.float32)).to(device),
        model.diffusion.noise(clean, steps, mask),
        model.diffusion.noise_hydrogens(hydrogens, atoms, steps, mask),
        start,
    )
    collect_graphs(collectors, owners, formulas, atoms, mask, bonds, "repair")


def frigid_molecule(smiles: str) -> Chem.Mol | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    molecule = Chem.RemoveHs(molecule)
    for atom in molecule.GetAtoms():
        if atom.GetSymbol() not in ELEMENT_IDS or atom.GetFormalCharge():
            return None
    return molecule


@cache
def frigid_decoder(
    checkpoint: Path, tokenizer: Path, lengths: Path, device: str
) -> FrigidDecoder:
    return FrigidDecoder(checkpoint, tokenizer, lengths, device)


def sample_frigid(
    model: MoleculeModel,
    tokens: SpectrumTokens,
    collectors: list[Collector],
    owners: np.ndarray,
    formulas: np.ndarray,
    config: ExperimentConfig,
) -> None:
    paths = config.paths
    device = tokens.values.device
    decoder = frigid_decoder(
        paths.frigid_checkpoint,
        paths.frigid_tokenizer,
        paths.frigid_lengths,
        str(device),
    )
    bits = model.predict_fingerprint(tokens).float().sigmoid() > FRIGID_THRESHOLD
    owned = torch.from_numpy(owners).to(device)
    smiles = decoder.sample(
        bits[owned],
        torch.from_numpy(formulas.astype(np.int64)),
        1,
        batch_size=config.generation.sample_batch,
    )
    drafts = []
    for owner, formula, rows in zip(owners, formulas, smiles, strict=True):
        draft = frigid_molecule(rows[0]) if rows else None
        collectors[owner].add_molecule(draft, formula, "frigid")
        drafts.append(draft)
    refine_drafts(model, tokens, collectors, owners, formulas, drafts, config)


def sample_chunks(sizes: np.ndarray, batch: int) -> list[slice]:
    budget = batch * FULL_BATCH_ATOMS**2
    chunks = []
    start = 0
    while start < len(sizes):
        count = min(batch, len(sizes) - start)
        while count > 1 and count * int(sizes[start + count - 1]) ** 2 > budget:
            count = max(1, budget // int(sizes[start + count - 1]) ** 2)
        chunks.append(slice(start, start + count))
        start += count
    return chunks


def generate(
    model: MoleculeModel,
    tokens: SpectrumTokens,
    masses: list[float],
    samples: int,
    config: ExperimentConfig,
    random: np.random.Generator,
    votes: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[Generation]:
    settings = config.generation
    means, log_variances = model.predict_formula(tokens)
    means = means.float().cpu().numpy()
    log_variances = log_variances.float().cpu().numpy()
    collectors = []
    ranked = []
    drawn = []
    owners = []
    for index, mass in enumerate(masses):
        formulas, scores = ranked_formulas(
            means[index],
            log_variances[index],
            mass,
            settings.mass_tolerance_ppm,
            None if votes is None else votes[index],
        )
        collectors.append(Collector(formulas, config))
        ranked.append((formulas, scores))
        if len(formulas):
            drawn.append(
                draw_formulas(
                    formulas, scores, samples, settings.formula_temperature, random
                )
            )
            owners.append(np.full(samples, index))
    reader = GraphReader(collectors, config.fingerprint)
    if drawn:
        all_formulas = np.concatenate(drawn)
        all_owners = np.concatenate(owners)
        sizes = all_formulas[:, 1:].sum(axis=1)
        order = np.argsort(sizes, kind="stable")
        for chosen in sample_chunks(sizes[order], settings.sample_batch):
            chosen = order[chosen]
            part = all_formulas[chosen]
            owned = all_owners[chosen]
            sample_graphs(model, tokens, reader.recorders, owned, part)
            reader.submit()
    reader.drain()
    if settings.frigid_samples:
        draws = [
            (
                index,
                draw_formulas(
                    formulas,
                    scores,
                    settings.frigid_samples,
                    settings.formula_temperature,
                    random,
                ),
            )
            for index, (formulas, scores) in enumerate(ranked)
            if len(formulas)
        ]
        if draws:
            sample_frigid(
                model,
                tokens,
                collectors,
                np.concatenate([np.full(len(part), index) for index, part in draws]),
                np.concatenate([part for _, part in draws]),
                config,
            )
    return [collector.result() for collector in collectors]


def rank_by_count(candidates: list[Candidate], guesses: int) -> list[Candidate]:
    return sorted(
        candidates,
        key=lambda item: (item.formula_match, item.count),
        reverse=True,
    )[:guesses]
