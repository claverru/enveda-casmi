import re

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdPartialCharges
from rdkit.Chem.rdchem import BondStereo, BondType, ChiralType, HybridizationType
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ELEMENTS = (
    "C",
    "N",
    "P",
    "O",
    "S",
    "Si",
    "I",
    "H",
    "Cl",
    "F",
    "Br",
    "B",
    "Se",
    "Fe",
    "Co",
    "As",
    "Na",
    "K",
)
ELEMENT_GROUPS = {
    "C": 4,
    "N": 3,
    "P": 3,
    "O": 5,
    "S": 5,
    "Si": 4,
    "I": 6,
    "H": 0,
    "Cl": 6,
    "F": 6,
    "Br": 6,
    "B": 2,
    "Se": 5,
    "Fe": 7,
    "Co": 7,
    "As": 3,
    "Na": 1,
    "K": 1,
}
GROUP_DIM = len(set(ELEMENT_GROUPS.values()))
ATOM_NUMBERS = [Chem.Atom(symbol).GetAtomicNum() for symbol in ELEMENTS]
TABLE = Chem.GetPeriodicTable()
MASSES = {symbol: TABLE.GetMostCommonIsotopeMass(symbol) for symbol in ELEMENTS}
ELECTRON_MASS = 0.00054858
DEGREES = 8
PROTON_SHIFT = MASSES["H"] - ELECTRON_MASS
BOND_STEREO = (
    BondStereo.STEREONONE,
    BondStereo.STEREOANY,
    BondStereo.STEREOZ,
    BondStereo.STEREOE,
)
BOND_TYPES = (BondType.SINGLE, BondType.DOUBLE, BondType.TRIPLE, BondType.AROMATIC)
HYBRIDIZATIONS = (
    HybridizationType.SP,
    HybridizationType.SP2,
    HybridizationType.SP3,
    HybridizationType.SP3D,
    HybridizationType.SP3D2,
)
CHIRALITIES = (
    ChiralType.CHI_UNSPECIFIED,
    ChiralType.CHI_TETRAHEDRAL_CW,
    ChiralType.CHI_TETRAHEDRAL_CCW,
    ChiralType.CHI_OTHER,
)
MAX_HYDROGENS = 4
RING_SIZES = range(3, 9)
MAX_CHARGE = 2
MAX_DEGREE = 5
EDGE_FEATURES = (
    len(BOND_TYPES) + 1 + 2 + 2 + 2 * len(RING_SIZES) + 2 + len(BOND_STEREO) + 1
)
SPATIAL_MAX = 1024
UNREACHED = np.int16(32767)
FORMULA = re.compile(r"([A-Z][a-z]*)([0-9]*)")
INSTRUMENTS = {"Orbitrap": 0, "QTOF": 1}
MIN_ATOMS = 3
MAX_ATOMS = 100


def canonical_smiles(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    molecule = Chem.RemoveHs(molecule)
    if not MIN_ATOMS <= molecule.GetNumAtoms() <= MAX_ATOMS:
        return None
    if len(Chem.GetMolFrags(molecule)) > 1 or any(
        atom.GetSymbol() not in MASSES for atom in molecule.GetAtoms()
    ):
        return None
    return Chem.MolToSmiles(molecule)


def dense_formula(formula: str) -> np.ndarray:
    vector = np.zeros(len(ELEMENTS))
    for symbol, count in FORMULA.findall(formula):
        vector[ELEMENTS.index(symbol)] += 1 if count == "" else int(count)
    return vector


def ring_counts(molecule) -> tuple[list[int], dict]:
    atoms = [0] * molecule.GetNumAtoms()
    bonds = {
        tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))): 0
        for bond in molecule.GetBonds()
    }
    for ring in Chem.GetSymmSSSR(molecule):
        ring = list(ring)
        for atom in ring:
            atoms[atom] += 1
        for position, first in enumerate(ring):
            key = tuple(sorted((first, ring[(position + 1) % len(ring)])))
            if key in bonds:
                bonds[key] += 1
    return atoms, bonds


def atom_features(atom, rings: int) -> list[float]:
    number = atom.GetAtomicNum()
    features = [float(number == item) for item in ATOM_NUMBERS]
    features.append(float(number not in ATOM_NUMBERS))
    degree = atom.GetTotalDegree() - atom.GetTotalNumHs()
    features.extend(float(degree == item) for item in range(MAX_DEGREE + 1))
    features.append(float(degree > MAX_DEGREE))
    charge = atom.GetFormalCharge()
    features.extend(
        float(charge == item) for item in range(-MAX_CHARGE, MAX_CHARGE + 1)
    )
    features.append(float(abs(charge) > MAX_CHARGE))
    hybridization = atom.GetHybridization()
    features.extend(float(hybridization == item) for item in HYBRIDIZATIONS)
    features.append(float(hybridization not in HYBRIDIZATIONS))
    features.append(float(atom.GetIsAromatic()))
    hydrogens = atom.GetTotalNumHs()
    features.extend(float(hydrogens == item) for item in range(MAX_HYDROGENS + 1))
    features.append(float(hydrogens > MAX_HYDROGENS))
    in_ring = atom.IsInRing()
    features.extend([float(not in_ring), float(in_ring)])
    for size in RING_SIZES:
        features.extend(
            [float(atom.IsInRingSize(size)), float(not atom.IsInRingSize(size))]
        )
    features.extend([float(rings < 2), float(rings >= 2)])
    chirality = atom.GetChiralTag()
    features.extend(float(chirality == item) for item in CHIRALITIES)
    group = np.zeros(GROUP_DIM)
    if atom.GetSymbol() in ELEMENT_GROUPS:
        group[ELEMENT_GROUPS[atom.GetSymbol()]] = 1
    features.extend(group.tolist())
    try:
        partial = float(atom.GetProp("_GasteigerCharge"))
        if np.isnan(partial) or np.isinf(partial):
            partial = 0.0
    except KeyError:
        partial = 0.0
    features.append(partial)
    return features


def bond_features(bond, rings: int) -> list[float]:
    kind = bond.GetBondType()
    features = [float(kind == item) for item in BOND_TYPES]
    features.append(float(kind not in BOND_TYPES))
    conjugated = bond.GetIsConjugated()
    features.extend([float(not conjugated), float(conjugated)])
    in_ring = bond.IsInRing()
    features.extend([float(not in_ring), float(in_ring)])
    for size in RING_SIZES:
        features.extend(
            [float(bond.IsInRingSize(size)), float(not bond.IsInRingSize(size))]
        )
    features.extend([float(rings < 2), float(rings >= 2)])
    stereo = bond.GetStereo()
    features.extend(float(stereo == item) for item in BOND_STEREO)
    features.append(float(stereo not in BOND_STEREO))
    return features


def random_walk(adjacency: np.ndarray, steps: int) -> torch.Tensor:
    weights = torch.from_numpy(adjacency).float()
    walk = weights / (weights.sum(1, keepdim=True) + 1e-30)
    power = walk
    diagonals = [power.diagonal()]
    for _ in range(steps - 1):
        power = power @ walk
        diagonals.append(power.diagonal())
    return torch.stack(diagonals, dim=-1)


def shortest_paths(adjacency: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = len(adjacency)
    links = adjacency.astype(np.float32)
    distances = np.full((count, count), UNREACHED, dtype=np.int16)
    frontier = np.eye(count, dtype=bool)
    visited = frontier.copy()
    distances[frontier] = 0
    depth = 0
    while True:
        reached = ((frontier.astype(np.float32) @ links) > 0) & ~visited
        if not reached.any():
            break
        depth += 1
        distances[reached] = depth
        visited |= reached
        frontier = reached
    before = distances.astype(np.int32) - 1
    candidates = adjacency[None, :, :] & (
        distances[:, :, None].astype(np.int32) == before[:, None, :]
    )
    parents = candidates.argmax(axis=1).astype(np.int16)
    parents[distances == UNREACHED] = -1
    np.fill_diagonal(parents, np.arange(count, dtype=np.int16))
    return distances, parents


def hop_paths(
    distances: np.ndarray, parents: np.ndarray, edges: np.ndarray, max_hops: int
) -> np.ndarray:
    count = len(distances)
    paths = np.zeros((count, count, max_hops, EDGE_FEATURES), dtype=np.int8)
    reached = (distances != UNREACHED) & ~np.eye(count, dtype=bool)
    if not reached.any():
        return paths
    lengths = np.where(reached, distances, 0).astype(np.int64)
    longest = int(lengths.max())
    rows = np.arange(count)[:, None]
    chain = np.empty((longest + 1, count, count), dtype=np.int64)
    chain[0] = np.arange(count)[None, :]
    safe = np.where(parents < 0, 0, parents).astype(np.int64)
    for step in range(longest):
        chain[step + 1] = safe[rows, chain[step]]
    sources, targets = np.nonzero(reached)
    span = lengths[sources, targets]
    for hop in range(min(max_hops, longest)):
        kept = span > hop
        source, target, length = sources[kept], targets[kept], span[kept]
        first = chain[length - hop, source, target]
        second = chain[length - hop - 1, source, target]
        paths[source, target, hop] = edges[first, second]
    return paths


def graphormer_input(molecule, walk_steps: int, max_hops: int) -> dict:
    count = molecule.GetNumAtoms()
    try:
        rdPartialCharges.ComputeGasteigerCharges(molecule)
    except (RuntimeError, ValueError):
        pass
    atom_rings, bond_rings = ring_counts(molecule)
    x = torch.tensor(
        [
            atom_features(molecule.GetAtomWithIdx(index), atom_rings[index])
            for index in range(count)
        ],
        dtype=torch.float32,
    )
    degrees = [
        min(atom.GetTotalDegree() - atom.GetTotalNumHs(), DEGREES - 1)
        for atom in molecule.GetAtoms()
    ]
    walk = random_walk(Chem.GetAdjacencyMatrix(molecule, useBO=True), walk_steps)
    x = torch.cat((x, walk), -1).float()
    distances, parents = shortest_paths(
        Chem.GetAdjacencyMatrix(molecule, useBO=False).astype(np.bool_)
    )
    unreached = torch.from_numpy(distances >= SPATIAL_MAX)
    spatial = torch.from_numpy(np.clip(distances, 0, SPATIAL_MAX - 1)).long()
    edges = np.zeros((count, count, EDGE_FEATURES), dtype=np.int64)
    for bond in molecule.GetBonds():
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        values = bond_features(bond, bond_rings.get(tuple(sorted((first, second))), 0))
        edges[first, second] = edges[second, first] = values
    paths = hop_paths(distances, parents, edges, max_hops)
    attn_bias = F.pad(torch.where(unreached, -99999, 0.0), (1, 0, 1, 0), value=0.0)
    return {
        "x": x,
        "attn_bias": attn_bias,
        "spatial_pos": spatial,
        "degree": torch.tensor(degrees, dtype=torch.long),
        "edge_input": torch.from_numpy(paths),
    }


def featurize_safe(smiles: str, walk_steps: int, max_hops: int) -> dict | None:
    try:
        parsed = Chem.MolFromSmiles(smiles)
        if parsed is None:
            return None
        molecule = Chem.RemoveHs(parsed)
        if not MIN_ATOMS <= molecule.GetNumAtoms() <= MAX_ATOMS:
            return None
        if len(Chem.GetMolFrags(molecule)) > 1 or any(
            atom.GetSymbol() not in MASSES for atom in molecule.GetAtoms()
        ):
            return None
        kekule = Chem.Mol(parsed)
        Chem.Kekulize(kekule, clearAromaticFlags=True)
        symbols = [atom.GetSymbol() for atom in kekule.GetAtoms()]
        hydrogens = np.array(
            [
                atom.GetNumImplicitHs() + atom.GetNumExplicitHs()
                for atom in kekule.GetAtoms()
            ]
        )
        weights = np.array(
            [
                MASSES[symbol]
                if atom.GetIsotope() == 0
                else TABLE.GetMassForIsotope(symbol, atom.GetIsotope())
                for symbol, atom in zip(symbols, kekule.GetAtoms(), strict=True)
            ]
        )
        formula = re.findall(r"^([^\+,^\-]*)", CalcMolFormula(parsed))[0]
        return {
            "masses": torch.tensor(hydrogens * MASSES["H"] + weights, dtype=torch.float32),
            "root_form_vec": torch.from_numpy(dense_formula(formula)),
            "atom_form_vecs": torch.from_numpy(
                np.stack(
                    [
                        dense_formula(f"{symbol}H{count}")
                        for symbol, count in zip(symbols, hydrogens, strict=True)
                    ]
                )
            ),
            "adj_matrix": torch.from_numpy(
                Chem.GetAdjacencyMatrix(molecule, useBO=True)
            ).float(),
            "atom_hs": torch.tensor(hydrogens, dtype=torch.long),
            "total_hs": int(hydrogens.sum()),
            "graphormer_input": graphormer_input(
                Chem.RemoveHs(molecule), walk_steps, max_hops
            ),
        }
    except (ValueError, RuntimeError, KeyError, IndexError):
        return None


def featurize(smiles: str, walk_steps: int, max_hops: int) -> dict:
    parsed = Chem.MolFromSmiles(smiles)
    kekule = Chem.Mol(parsed)
    Chem.Kekulize(kekule, clearAromaticFlags=True)
    symbols = [atom.GetSymbol() for atom in kekule.GetAtoms()]
    hydrogens = np.array(
        [
            atom.GetNumImplicitHs() + atom.GetNumExplicitHs()
            for atom in kekule.GetAtoms()
        ]
    )
    weights = np.array(
        [
            MASSES[symbol]
            if atom.GetIsotope() == 0
            else TABLE.GetMassForIsotope(symbol, atom.GetIsotope())
            for symbol, atom in zip(symbols, kekule.GetAtoms(), strict=True)
        ]
    )
    molecule = Chem.RemoveHs(parsed)
    formula = re.findall(r"^([^\+,^\-]*)", CalcMolFormula(parsed))[0]
    return {
        "masses": torch.tensor(hydrogens * MASSES["H"] + weights, dtype=torch.float32),
        "root_form_vec": torch.from_numpy(dense_formula(formula)),
        "atom_form_vecs": torch.from_numpy(
            np.stack(
                [
                    dense_formula(f"{symbol}H{count}")
                    for symbol, count in zip(symbols, hydrogens, strict=True)
                ]
            )
        ),
        "adj_matrix": torch.from_numpy(
            Chem.GetAdjacencyMatrix(molecule, useBO=True)
        ).float(),
        "atom_hs": torch.tensor(hydrogens, dtype=torch.long),
        "total_hs": int(hydrogens.sum()),
        "graphormer_input": graphormer_input(
            Chem.RemoveHs(molecule), walk_steps, max_hops
        ),
    }


def padded_stack(tensors: list[torch.Tensor], value: float = 0) -> torch.Tensor:
    size = max(tensor.shape[0] for tensor in tensors)
    return torch.stack(
        [
            F.pad(
                tensor,
                (0, size - tensor.shape[0], 0, size - tensor.shape[0]),
                value=value,
            )
            for tensor in tensors
        ]
    )


def collate(items: list[dict], energies: list[float], instrument: str) -> dict:
    graphs = [item["graphormer_input"] for item in items]
    nodes = max(graph["x"].shape[0] for graph in graphs)
    hops = max(graph["edge_input"].shape[2] for graph in graphs)
    batch = len(items)
    x = torch.zeros(batch, nodes, graphs[0]["x"].shape[1])
    attn_bias = torch.full((batch, nodes + 1, nodes + 1), -99999.0)
    spatial = torch.zeros(batch, nodes, nodes, dtype=torch.long)
    degree = torch.zeros(batch, nodes, dtype=torch.long)
    edge_input = torch.zeros(batch, nodes, nodes, hops, EDGE_FEATURES, dtype=torch.int8)
    for index, graph in enumerate(graphs):
        count = graph["x"].shape[0]
        distance = graph["edge_input"].shape[2]
        x[index, :count] = graph["x"]
        attn_bias[index, : count + 1, : count + 1] = graph["attn_bias"]
        spatial[index, :count, :count] = graph["spatial_pos"]
        degree[index, :count] = graph["degree"]
        edge_input[index, :count, :count, :distance] = graph["edge_input"]
    return {
        "graphormer_input": {
            "x": x,
            "attn_bias": attn_bias,
            "spatial_pos": spatial,
            "degree": degree,
            "edge_input": edge_input,
        },
        "num_atoms": torch.tensor([graph["x"].shape[0] for graph in graphs]),
        "collision_engs": torch.tensor(energies, dtype=torch.float32),
        "instruments": torch.full((batch,), INSTRUMENTS[instrument], dtype=torch.long),
        "masses": torch.nn.utils.rnn.pad_sequence(
            [item["masses"] for item in items], batch_first=True
        ),
        "adduct_mass_shifts": torch.tensor(
            [[PROTON_SHIFT, -ELECTRON_MASS]] * batch, dtype=torch.float32
        ),
        "root_form_vecs": torch.stack([item["root_form_vec"] for item in items]),
        "atom_form_vecs": torch.cat([item["atom_form_vecs"] for item in items]),
        "adj_matrices": padded_stack([item["adj_matrix"] for item in items]),
        "atom_hs": torch.nn.utils.rnn.pad_sequence(
            [item["atom_hs"] for item in items], batch_first=True
        ),
        "total_hs": torch.tensor([item["total_hs"] for item in items]),
    }
