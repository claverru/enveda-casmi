from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger

from enveda_casmi.chemistry import ADDUCTS, OTHER_ADDUCT, graph_hydrogens, graph_of
from enveda_casmi.config import GraphConfig
from enveda_casmi.formulas import EXACT_MASSES

RDLogger.DisableLog("rdApp.*")

GRAPH = GraphConfig(max_atoms=80)
MIN_ATOMS = 6
HYDROGEN = float(EXACT_MASSES[0])
HEAVY_MASSES = np.asarray(EXACT_MASSES[1:], dtype=np.float64)
PROTON = 1.007276
SODIUM = 22.989218
POTASSIUM = 38.963158
CHLORIDE = 34.969402
PEAKS = 64
PRECURSOR_GAP = 2.0
PPM = 20.0
MIN_TOLERANCE = 0.015
HYDROGEN_SHIFTS = np.arange(-2, 3)
BRIDGE, RING_PAIR, BRIDGE_PAIR = 0, 1, 2
CUT_KINDS = 3
UNEXPLAINED_ORDER = 3
PHYSICS = 14
GRAPH_SCALARS = 9
PPM_CLIP = 5.0
MASS_SCALE = 500.0
LABEL_SALT = np.uint64(0x9E3779B97F4A7C15)
NO_CUT = -1


def fragment_shifts() -> np.ndarray:
    table = np.full((OTHER_ADDUCT + 1, 2), np.nan)
    for index, name in enumerate(ADDUCTS):
        table[index, 0] = PROTON if name.endswith("+") else -PROTON
        if "Na" in name:
            table[index, 1] = SODIUM
        elif "K]" in name:
            table[index, 1] = POTASSIUM
        elif "Cl" in name:
            table[index, 1] = CHLORIDE
    table[OTHER_ADDUCT] = (PROTON, -PROTON)
    return table


SHIFTS = fragment_shifts()


@dataclass(frozen=True)
class Graph:
    atoms: np.ndarray
    bonds: np.ndarray
    hydrogens: np.ndarray


@dataclass(frozen=True)
class Cleavage:
    graph: Graph
    ring: np.ndarray
    members: np.ndarray
    masses: np.ndarray
    kinds: np.ndarray
    cuts: np.ndarray
    ions: np.ndarray
    ion_fragments: np.ndarray
    ion_shifts: np.ndarray


@dataclass(frozen=True)
class Peaks:
    mzs: np.ndarray
    scores: np.ndarray
    spectra: np.ndarray
    positions: np.ndarray
    shifts: np.ndarray


@dataclass(frozen=True)
class Match:
    explained: np.ndarray
    fragments: np.ndarray
    hydrogen_shifts: np.ndarray
    ppm: np.ndarray
    multiplicity: np.ndarray


def molecule_graph(molecule: Chem.Mol | None) -> Graph | None:
    found = None if molecule is None else graph_of(molecule, GRAPH)
    if found is None or len(found[0]) < MIN_ATOMS:
        return None
    atoms = np.frombuffer(found[0], np.uint8)
    triples = np.frombuffer(found[1], np.uint8).reshape(-1, 3).astype(np.int16)
    size = len(atoms)
    dense = np.zeros((1, size, size), np.int64)
    dense[0, triples[:, 0], triples[:, 1]] = triples[:, 2]
    dense[0, triples[:, 1], triples[:, 0]] = triples[:, 2]
    total = sum(atom.GetTotalNumHs() for atom in molecule.GetAtoms())
    hydrogens = graph_hydrogens(
        atoms[None].astype(np.int64), dense, np.ones((1, size), bool), [total]
    )[0]
    return Graph(atoms, triples, hydrogens.astype(np.int8))


def smiles_graph(smiles: str) -> Graph | None:
    return molecule_graph(Chem.MolFromSmiles(smiles))


def cleavage_of(smiles: str) -> "Cleavage | None":
    graph = smiles_graph(smiles)
    found = None if graph is None else cleave(graph)
    return found if found is not None and len(found.masses) else None


def labels_of(count: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = np.arange(1, count + 1, dtype=np.uint64) * LABEL_SALT
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return (z ^ (z >> np.uint64(31))) | np.uint64(1)


def spanning_tree(
    size: int, bonds: np.ndarray
) -> tuple[list[int], np.ndarray, np.ndarray]:
    neighbours: list[list[tuple[int, int]]] = [[] for _ in range(size)]
    for index, (first, second, _) in enumerate(bonds.tolist()):
        neighbours[first].append((second, index))
        neighbours[second].append((first, index))
    parent = np.full(size, -1, np.int64)
    via = np.full(size, -1, np.int64)
    seen = [False] * size
    seen[0] = True
    order = [0]
    for atom in order:
        for other, bond in neighbours[atom]:
            if not seen[other]:
                seen[other] = True
                parent[other] = atom
                via[other] = bond
                order.append(other)
    return order, parent, via


def pair_indices(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(groups, kind="stable")
    ordered = groups[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    sizes = np.diff(np.r_[starts, len(ordered)])
    firsts, seconds = [], []
    for start, size in zip(starts.tolist(), sizes.tolist(), strict=True):
        if size > 1:
            left, right = np.triu_indices(size, 1)
            firsts.append(order[start + left])
            seconds.append(order[start + right])
    if not firsts:
        empty = np.zeros(0, np.int64)
        return empty, empty
    return np.concatenate(firsts), np.concatenate(seconds)


def cleave(graph: Graph) -> Cleavage:
    size, bonds = len(graph.atoms), graph.bonds
    count = len(bonds)
    order, parent, via = spanning_tree(size, bonds)
    ancestors = np.eye(size, dtype=bool)
    for atom in order[1:]:
        ancestors[atom] |= ancestors[parent[atom]]
    subtree = ancestors.T
    children = np.asarray(order[1:], np.int64)
    tree = np.zeros(count, bool)
    tree[via[children]] = True
    child = np.full(count, -1, np.int64)
    child[via[children]] = children
    loose = np.flatnonzero(~tree)
    labels = np.zeros(count, np.uint64)
    labels[loose] = labels_of(len(loose))
    first, second = bonds[:, 0].astype(np.int64), bonds[:, 1].astype(np.int64)
    if len(loose):
        crosses = subtree[:, first[loose]] ^ subtree[:, second[loose]]
        crossing = np.where(crosses, labels[loose], np.uint64(0))
        labels[tree] = np.bitwise_xor.reduce(crossing, axis=1)[child[tree]]
    bridge = tree & (labels == 0)
    sides = np.zeros((count, size), bool)
    sides[tree] = subtree[child[tree]]
    bridges = np.flatnonzero(bridge)
    rings = np.flatnonzero(~bridge)
    left, right = pair_indices(labels[rings])
    ring_first, ring_second = rings[left], rings[right]
    ring_sides = sides[ring_first] ^ sides[ring_second]
    one, two = np.triu_indices(len(bridges), 1)
    bridge_first, bridge_second = bridges[one], bridges[two]
    outer, inner = sides[bridge_first], sides[bridge_second]
    first_holds = outer[np.arange(len(one)), child[bridge_second]]
    second_holds = inner[np.arange(len(one)), child[bridge_first]]
    middles = np.where(
        first_holds[:, None],
        outer & ~inner,
        np.where(second_holds[:, None], inner & ~outer, ~(outer | inner)),
    )
    members = np.concatenate(
        [sides[bridges], ~sides[bridges], ring_sides, ~ring_sides, middles]
    )
    kinds = np.concatenate(
        [
            np.full(2 * len(bridges), BRIDGE, np.int8),
            np.full(2 * len(ring_first), RING_PAIR, np.int8),
            np.full(len(middles), BRIDGE_PAIR, np.int8),
        ]
    )
    cuts = np.concatenate(
        [
            np.stack([bridges, np.full(len(bridges), NO_CUT)], axis=1),
            np.stack([bridges, np.full(len(bridges), NO_CUT)], axis=1),
            np.stack([ring_first, ring_second], axis=1),
            np.stack([ring_first, ring_second], axis=1),
            np.stack([bridge_first, bridge_second], axis=1),
        ]
    ).astype(np.int16)
    sizes = members.sum(axis=1)
    keep = (sizes > 0) & (sizes < size)
    members, kinds, cuts = members[keep], kinds[keep], cuts[keep]
    packed = np.packbits(members, axis=1)
    _, unique = np.unique(
        packed.view(np.dtype((np.void, packed.shape[1]))).ravel(), return_index=True
    )
    unique = np.sort(unique)
    members, kinds, cuts = members[unique], kinds[unique], cuts[unique]
    rank = graph.bonds[:, 2].astype(np.int64) * 2 + ~bridge
    paired = cuts[:, 1] >= 0
    first_rank = rank[cuts[:, 0]]
    second_rank = np.where(paired, rank[np.maximum(cuts[:, 1], 0)], -1)
    swap = paired & (second_rank > first_rank)
    cuts[swap] = cuts[swap][:, ::-1]
    atom_masses = HEAVY_MASSES[graph.atoms] + graph.hydrogens * HYDROGEN
    masses = members.astype(np.float64) @ atom_masses
    neutral = (masses[:, None] + HYDROGEN_SHIFTS * HYDROGEN).ravel()
    ion_order = np.argsort(neutral, kind="stable")
    return Cleavage(
        graph=graph,
        ring=~bridge,
        members=members,
        masses=masses,
        kinds=kinds,
        cuts=cuts,
        ions=neutral[ion_order],
        ion_fragments=(ion_order // len(HYDROGEN_SHIFTS)).astype(np.int32),
        ion_shifts=HYDROGEN_SHIFTS[ion_order % len(HYDROGEN_SHIFTS)].astype(np.int8),
    )


def tolerance(mzs: np.ndarray) -> np.ndarray:
    return np.maximum(PPM * 1e-6 * mzs, MIN_TOLERANCE)


def query_peaks(
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursors: np.ndarray,
    adducts: np.ndarray,
    count: int = PEAKS,
) -> Peaks:
    base = np.maximum(intensities.max(axis=1, keepdims=True), 1e-12)
    valid = (mzs > 0) & (mzs < precursors[:, None] - PRECURSOR_GAP)
    spectra, positions = np.nonzero(valid)
    values = mzs[spectra, positions].astype(np.float64)
    scores = np.sqrt(intensities[spectra, positions] / base[spectra, 0])
    negative = np.isin(adducts[spectra], NEGATIVE_IDS)
    order = np.lexsort((values, negative))
    values, scores, spectra, positions, negative = (
        part[order] for part in (values, scores, spectra, positions, negative)
    )
    if not len(values):
        return Peaks(
            mzs=values,
            scores=scores.astype(np.float32),
            spectra=spectra,
            positions=positions,
            shifts=np.zeros((0, 2)),
        )
    breaks = np.r_[
        True,
        (np.diff(values) > tolerance(values[1:])) | (negative[1:] != negative[:-1]),
    ]
    clusters = np.cumsum(breaks) - 1
    best = np.lexsort((-scores, clusters))
    keep = best[np.r_[True, clusters[best][1:] != clusters[best][:-1]]]
    keep = keep[np.argsort(-scores[keep], kind="stable")[:count]]
    return Peaks(
        mzs=values[keep],
        scores=scores[keep].astype(np.float32),
        spectra=spectra[keep],
        positions=positions[keep],
        shifts=SHIFTS[adducts[spectra[keep]].astype(np.int64)],
    )


NEGATIVE_IDS = np.array(
    [index for index, name in enumerate(ADDUCTS) if name.endswith("-")], np.int64
)


def match(cleavage: Cleavage, peaks: Peaks) -> Match:
    count = len(peaks.mzs)
    known = ~np.isnan(peaks.shifts)
    targets = np.where(known, peaks.mzs[:, None] - np.nan_to_num(peaks.shifts), -1e9)
    width = tolerance(peaks.mzs)[:, None]
    low = np.searchsorted(cleavage.ions, targets - width, "left")
    high = np.searchsorted(cleavage.ions, targets + width, "right")
    sizes = (high - low).ravel()
    multiplicity = (high - low).sum(axis=1)
    explained = multiplicity > 0
    fragments = np.full(count, -1, np.int64)
    hydrogen_shifts = np.zeros(count, np.int8)
    ppm = np.zeros(count, np.float32)
    total = int(sizes.sum())
    if total:
        cells = np.repeat(np.arange(sizes.size), sizes)
        starts = np.repeat(low.ravel(), sizes)
        offsets = np.arange(total) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        positions = starts + offsets
        rows = cells // 2
        shift = np.nan_to_num(peaks.shifts).ravel()[cells]
        theory = cleavage.ions[positions] + shift
        error = (peaks.mzs[rows] - theory) / theory * 1e6
        frags = cleavage.ion_fragments[positions]
        hydro = cleavage.ion_shifts[positions]
        ranked = np.lexsort((np.abs(error), np.abs(hydro), cleavage.kinds[frags], rows))
        first = ranked[np.r_[True, rows[ranked][1:] != rows[ranked][:-1]]]
        fragments[rows[first]] = frags[first]
        hydrogen_shifts[rows[first]] = hydro[first]
        ppm[rows[first]] = error[first]
    return Match(explained, fragments, hydrogen_shifts, ppm, multiplicity)


def fragment_scalars(cleavage: Cleavage, fragments: np.ndarray) -> np.ndarray:
    valid = fragments >= 0
    picked = np.where(valid, fragments, 0)
    kinds = cleavage.kinds[picked]
    cuts = cleavage.cuts[picked].astype(np.int64)
    cut_valid = (cuts >= 0) & valid[:, None]
    cut_index = np.where(cut_valid, cuts, 0)
    orders = np.where(cut_valid, cleavage.graph.bonds[cut_index, 2] / 3.0, 0.0)
    rings = np.where(cut_valid, cleavage.ring[cut_index], False)
    size = len(cleavage.graph.atoms)
    scalars = np.zeros((len(fragments), GRAPH_SCALARS), np.float32)
    scalars[np.arange(len(fragments)), kinds] = 1.0
    scalars[:, 3] = cleavage.members[picked].sum(axis=1) / size
    scalars[:, 4:6] = orders
    scalars[:, 6:8] = rings
    scalars[:, 8] = cleavage.masses[picked] / MASS_SCALE
    return np.where(valid[:, None], scalars, 0.0).astype(np.float32)


def cut_endpoints(cleavage: Cleavage, fragments: np.ndarray) -> np.ndarray:
    valid = fragments >= 0
    cuts = cleavage.cuts[np.where(valid, fragments, 0)].astype(np.int64)
    cut_valid = (cuts >= 0) & valid[:, None]
    ends = cleavage.graph.bonds[np.where(cut_valid, cuts, 0)][..., :2].astype(np.int64)
    members = cleavage.members[np.where(valid, fragments, 0)]
    inside = np.take_along_axis(members, ends[..., 0].reshape(len(ends), -1), axis=1)
    inside = inside.reshape(ends.shape[:-1])
    ends = np.where(inside[..., None], ends, ends[..., ::-1])
    return np.where(cut_valid[..., None], ends, NO_CUT)


def list_physics(cleavages: list[Cleavage], matches: list[Match]) -> np.ndarray:
    count, peaks = len(matches), len(matches[0].explained) if matches else 0
    physics = np.zeros((count, peaks, PHYSICS), np.float32)
    explained = np.stack([item.explained for item in matches])
    orders = np.full((count, peaks), UNEXPLAINED_ORDER, np.int64)
    for slot, (cleavage, found) in enumerate(zip(cleavages, matches, strict=True)):
        scalars = fragment_scalars(cleavage, found.fragments)
        rows = physics[slot]
        rows[:, 0] = found.explained
        rows[:, 1:4] = scalars[:, :3]
        rows[:, 4] = found.hydrogen_shifts / 2.0
        rows[:, 5] = np.where(
            found.explained, np.clip(found.ppm / PPM, -PPM_CLIP, PPM_CLIP), PPM_CLIP
        )
        rows[:, 6] = np.log1p(found.multiplicity)
        rows[:, 7] = scalars[:, 3]
        rows[:, 8:10] = scalars[:, 4:6]
        rows[:, 10:12] = scalars[:, 6:8]
        kinds = cleavage.kinds[np.where(found.explained, found.fragments, 0)]
        orders[slot] = np.where(found.explained, kinds, UNEXPLAINED_ORDER)
    physics[:, :, 12] = explained.mean(axis=0) if count else 0.0
    best = orders.min(axis=0)
    anyone = best < UNEXPLAINED_ORDER
    physics[:, :, 13] = np.where(anyone, (orders - best) / 2.0, 0.0)
    return physics


def lability_set(
    cleavage: Cleavage, peaks: Peaks, found: Match, size: int, generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = len(cleavage.masses)
    hits = np.zeros(total, bool)
    targets = peaks.mzs[:, None] - np.nan_to_num(peaks.shifts)
    width = tolerance(peaks.mzs)[:, None]
    known = ~np.isnan(peaks.shifts)
    low = np.searchsorted(cleavage.ions, targets - width, "left")
    high = np.searchsorted(cleavage.ions, targets + width, "right")
    for start, stop in zip(low[known].tolist(), high[known].tolist(), strict=True):
        hits[cleavage.ion_fragments[start:stop]] = True
    strength = np.zeros(total, np.float32)
    explained = found.fragments >= 0
    np.maximum.at(strength, found.fragments[explained], peaks.scores[explained])
    positives = np.flatnonzero(strength > 0)
    positives = positives[np.argsort(-strength[positives], kind="stable")][: size // 2]
    negatives = np.flatnonzero(~hits)
    negatives = generator.permutation(negatives)[: size - len(positives)]
    chosen = np.concatenate([positives, negatives])
    target = np.r_[np.ones(len(positives)), np.zeros(len(negatives))].astype(np.float32)
    weight = np.zeros(len(chosen), np.float32)
    if len(positives):
        weight[: len(positives)] = 0.5 * strength[positives] / strength[positives].sum()
    if len(negatives):
        weight[len(positives) :] = 0.5 / len(negatives)
    return chosen, target, weight
