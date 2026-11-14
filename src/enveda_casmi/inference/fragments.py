import itertools

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.chemistry import SHIFTS as ADDUCT_ION_SHIFTS

PROTON = 1.007276
HYDROGEN = 1.00782503207
SHIFTS = np.arange(-2, 3) * HYDROGEN
TOLERANCE_PPM = 10.0
TOLERANCE_DA = 0.005
MAX_BONDS = 120
LABEL_SEED = 20261113
ATOM_MASSES = {
    "C": 12.0,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "F": 18.99840322,
    "P": 30.97376163,
    "S": 31.972071,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "I": 126.904473,
}
ION_SHIFTS = np.array([ADDUCT_ION_SHIFTS[name] for name in ADDUCTS] + [PROTON])
POLARITIES = np.array([1.0 if name.endswith("+") else -1.0 for name in ADDUCTS] + [1.0])


def reached(neighbours: list[int], start: int) -> int:
    reach = frontier = 1 << start
    while frontier:
        grown = 0
        while frontier:
            low = frontier & -frontier
            grown |= neighbours[low.bit_length() - 1]
            frontier ^= low
        frontier = grown & ~reach
        reach |= frontier
    return reach


def mask_mass(mask: int, masses: list[float]) -> float:
    total = 0.0
    while mask:
        low = mask & -mask
        total += masses[low.bit_length() - 1]
        mask ^= low
    return total


def searched_parts(
    edges: list[tuple[int, int]], neighbours: list[int], cut: tuple
) -> list[int]:
    for index in cut:
        first, second = edges[index]
        neighbours[first] &= ~(1 << second)
        neighbours[second] &= ~(1 << first)
    covered = 0
    found = []
    for index in cut:
        for atom in edges[index]:
            if covered >> atom & 1:
                continue
            part = reached(neighbours, atom)
            covered |= part
            found.append(part)
    for index in cut:
        first, second = edges[index]
        neighbours[first] |= 1 << second
        neighbours[second] |= 1 << first
    return found


def ordered_parts(edges: list[tuple[int, int]], cut: tuple, pieces: list[int]) -> list:
    covered = 0
    found = []
    for index in cut:
        for atom in edges[index]:
            if covered >> atom & 1:
                continue
            part = next(piece for piece in pieces if piece >> atom & 1)
            covered |= part
            found.append(part)
    return found


def cut_parts(edges: list[tuple[int, int]], atoms: int) -> list[tuple[tuple, list]]:
    if not atoms:
        return []
    neighbours = [0] * atoms
    adjacency = [[] for _ in range(atoms)]
    for index, (first, second) in enumerate(edges):
        neighbours[first] |= 1 << second
        neighbours[second] |= 1 << first
        adjacency[first].append((second, index))
        adjacency[second].append((first, index))
    parents = [-1] * atoms
    seen = [False] * atoms
    order, stack = [], [0]
    seen[0] = True
    while stack:
        node = stack.pop()
        order.append(node)
        for other, index in adjacency[node]:
            if not seen[other]:
                seen[other] = True
                parents[other] = index
                stack.append(other)
    if len(order) != atoms:
        cuts = [(index,) for index in range(len(edges))]
        cuts += list(itertools.combinations(range(len(edges)), 2))
        return [(cut, searched_parts(edges, neighbours, cut)) for cut in cuts]
    full = (1 << atoms) - 1
    tree = set(parents)
    random = np.random.default_rng(LABEL_SEED)
    labels = [0] * len(edges)
    totals = [0] * atoms
    below = [1 << node for node in range(atoms)]
    for index, (first, second) in enumerate(edges):
        if index not in tree:
            label = int(random.integers(1, 2**63))
            labels[index] = label
            totals[first] ^= label
            totals[second] ^= label
    sides = {}
    for node in reversed(order):
        index = parents[node]
        if index < 0:
            continue
        first, second = edges[index]
        parent = first if second == node else second
        labels[index] = totals[node]
        totals[parent] ^= totals[node]
        below[parent] |= below[node]
        sides[index] = below[node]
    bridges = [index for index, label in enumerate(labels) if label == 0]
    groups = {}
    for index, label in enumerate(labels):
        if label:
            groups.setdefault(label, []).append(index)
    pairs = set(itertools.combinations(bridges, 2))
    for group in groups.values():
        pairs.update(itertools.combinations(group, 2))
    found = []
    for index in bridges:
        side = sides[index]
        found.append(((index,), ordered_parts(edges, (index,), [side, full ^ side])))
    for cut in sorted(pairs):
        first, second = cut
        if labels[first] or labels[second]:
            found.append((cut, searched_parts(edges, neighbours, cut)))
            continue
        one, two = sides[first], sides[second]
        if one & two == two:
            pieces = [two, one ^ two, full ^ one]
        elif one & two == one:
            pieces = [one, two ^ one, full ^ two]
        else:
            pieces = [one, two, full ^ one ^ two]
        found.append((cut, ordered_parts(edges, cut, pieces)))
    return found


def fragment_masses(smiles: str | None) -> np.ndarray | None:
    molecule = None if smiles is None else Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumBonds() > MAX_BONDS:
        return None
    masses = [
        ATOM_MASSES.get(atom.GetSymbol(), 0.0) + atom.GetTotalNumHs() * HYDROGEN
        for atom in molecule.GetAtoms()
    ]
    full = (1 << len(masses)) - 1
    edges = [
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds()
    ]
    fragments = {
        part
        for _, found in cut_parts(edges, len(masses))
        for part in found
        if part != full
    }
    found = {round(mask_mass(part, masses), 5) for part in fragments}
    found.add(round(sum(masses), 5))
    return np.array(sorted(found))


def spectrum_peaks(arrays, positions: np.ndarray, rows: np.ndarray) -> list[tuple]:
    peaks = []
    for position, row in zip(positions, rows, strict=True):
        count = int(arrays.counts[position])
        adduct = int(arrays.adducts[position])
        peaks.append(
            (
                np.asarray(arrays.mzs[row, :count], dtype=np.float64),
                np.asarray(arrays.intensities[row, :count], dtype=np.float64),
                float(ION_SHIFTS[adduct]),
                float(POLARITIES[adduct]),
            )
        )
    return peaks


def explained(fragments: np.ndarray, spectra: list[tuple]) -> float:
    shares = []
    for mzs, intensities, ion, polarity in spectra:
        weights = np.sqrt(intensities)
        options = (fragments[:, None] + SHIFTS[None]).ravel()
        options = np.sort(np.concatenate([options + PROTON * polarity, options + ion]))
        tolerance = np.maximum(mzs * TOLERANCE_PPM * 1e-6, TOLERANCE_DA)
        places = np.searchsorted(options, mzs)
        nearest = np.minimum(
            np.abs(options[np.clip(places, 0, len(options) - 1)] - mzs),
            np.abs(options[np.clip(places - 1, 0, len(options) - 1)] - mzs),
        )
        shares.append(
            float(weights[nearest <= tolerance].sum() / max(weights.sum(), 1e-9))
        )
    return float(np.mean(shares)) if shares else 0.0


def explained_share(item: tuple[str | None, list[tuple]]) -> float:
    smiles, spectra = item
    fragments = fragment_masses(smiles)
    if fragments is None or len(fragments) == 0:
        return 0.0
    return explained(fragments, spectra)


MATCH_FEATURES = (
    "matched",
    "intact",
    "one_cut",
    "two_cuts",
    "hydrogen_shift",
    "hydrogen_shift_size",
    "ring_cut",
    "aromatic_cut",
    "multiple_cut",
    "carbon_cuts",
    "hetero_cuts",
    "hetero_pair_cuts",
    "heavy_share",
    "options",
    "adduct_carrier",
)
TRAITS = 8


def bond_traits(bond) -> tuple[int, ...]:
    hetero = sum(
        atom.GetSymbol() != "C" for atom in (bond.GetBeginAtom(), bond.GetEndAtom())
    )
    aromatic = bond.GetIsAromatic()
    return (
        int(bond.IsInRing()),
        int(aromatic),
        int(bond.GetBondTypeAsDouble() > 1 and not aromatic),
        int(hetero == 0),
        int(hetero == 1),
        int(hetero == 2),
    )


def fragment_parts(
    molecule: Chem.Mol,
) -> tuple[np.ndarray, np.ndarray, list[int]] | None:
    if molecule.GetNumBonds() > MAX_BONDS:
        return None
    masses = [
        ATOM_MASSES.get(atom.GetSymbol(), 0.0) + atom.GetTotalNumHs() * HYDROGEN
        for atom in molecule.GetAtoms()
    ]
    if not masses:
        return None
    full = (1 << len(masses)) - 1
    bonds = list(molecule.GetBonds())
    edges = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in bonds]
    traits = [bond_traits(bond) for bond in bonds]
    parts = {}
    for cut, found in cut_parts(edges, len(masses)):
        for part in found:
            if part != full and part not in parts:
                parts[part] = cut
    found = {round(sum(masses), 5): ((0, 0, 0, 0, 0, 0, 0, 1.0), full)}
    for part, cut in parts.items():
        mass = round(mask_mass(part, masses), 5)
        if mass in found:
            continue
        summed = [sum(traits[index][column] for index in cut) for column in range(6)]
        found[mass] = (
            (
                len(cut),
                min(summed[0], 1),
                min(summed[1], 1),
                min(summed[2], 1),
                summed[3],
                summed[4],
                summed[5],
                part.bit_count() / len(masses),
            ),
            part,
        )
    ordered = sorted(found)
    return (
        np.array(ordered),
        np.array([found[mass][0] for mass in ordered], dtype=np.float32),
        [found[mass][1] for mass in ordered],
    )


def fragment_table(smiles: str | None) -> tuple[np.ndarray, np.ndarray] | None:
    molecule = None if smiles is None else Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    parts = fragment_parts(molecule)
    return None if parts is None else parts[:2]


def environment_masks(
    molecule: Chem.Mol, radius: int, bits: int
) -> dict[int, list[int]]:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    output = rdFingerprintGenerator.AdditionalOutput()
    output.AllocateBitInfoMap()
    generator.GetFingerprintAsNumPy(molecule, additionalOutput=output)
    found = {}
    for bit, environments in output.GetBitInfoMap().items():
        masks = []
        for atom, depth in environments:
            mask = 1 << atom
            for bond in Chem.FindAtomEnvironmentOfRadiusN(molecule, depth, atom):
                held = molecule.GetBondWithIdx(bond)
                mask |= 1 << held.GetBeginAtomIdx() | 1 << held.GetEndAtomIdx()
            masks.append(mask)
        found[bit] = masks
    return found


def inside_bits(mask: int, environments: dict[int, list[int]]) -> list[int]:
    return sorted(
        bit
        for bit, held in environments.items()
        if any(environment & ~mask == 0 for environment in held)
    )


def fragment_bits(
    smiles: str | None, radius: int, bits: int
) -> tuple[np.ndarray, np.ndarray, list[int], dict[int, list[int]]] | None:
    molecule = None if smiles is None else Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    parts = fragment_parts(molecule)
    if parts is None:
        return None
    masses, traits, masks = parts
    return masses, traits, masks, environment_masks(molecule, radius, bits)


def match_features(
    masses: np.ndarray,
    traits: np.ndarray,
    mzs: np.ndarray,
    ion: float,
    polarity: float,
) -> np.ndarray:
    carriers = np.array([PROTON * polarity, ion])
    options = masses[:, None, None] + SHIFTS[None, :, None] + carriers[None, None, :]
    fragments = np.broadcast_to(
        np.arange(len(masses))[:, None, None], options.shape
    ).ravel()
    shifts = np.broadcast_to(
        np.arange(-2, 3, dtype=np.float32)[None, :, None], options.shape
    ).ravel()
    adducted = np.broadcast_to(
        np.array([0.0, float(abs(ion - PROTON * polarity) > 1e-6)])[None, None, :],
        options.shape,
    ).ravel()
    cost = traits[fragments, 0] * 100 + np.abs(shifts) * 10 + adducted
    order = np.argsort(options.ravel(), kind="stable")
    sorted_options = options.ravel()[order]
    tolerance = np.maximum(mzs * TOLERANCE_PPM * 1e-6, TOLERANCE_DA)
    lows = np.searchsorted(sorted_options, mzs - tolerance, side="left")
    highs = np.searchsorted(sorted_options, mzs + tolerance, side="right")
    found = np.zeros((len(mzs), len(MATCH_FEATURES)), dtype=np.float32)
    for peak in np.flatnonzero(highs > lows):
        inside = order[lows[peak] : highs[peak]]
        best = inside[np.argmin(cost[inside])]
        cuts, ring, aromatic, multiple, carbon, hetero, pair, share = traits[
            fragments[best]
        ]
        found[peak] = (
            1.0,
            cuts == 0,
            cuts == 1,
            cuts == 2,
            shifts[best] / 2,
            abs(shifts[best]) / 2,
            ring,
            aromatic,
            multiple,
            carbon / 2,
            hetero / 2,
            pair / 2,
            share,
            min(np.log1p(len(np.unique(fragments[inside]))) / 3, 1.0),
            adducted[best],
        )
    return found
