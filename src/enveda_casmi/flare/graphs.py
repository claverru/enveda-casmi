from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

from enveda_casmi.chemistry import ELEMENT_IDS, FORMULA_ELEMENTS

MAX_ATOMS = 128
ATOM_SIZES = (len(ELEMENT_IDS), 7, 5, 3, 2, 2)
BOND_KINDS = 8
BOND_CODES = {
    Chem.BondType.SINGLE: 0,
    Chem.BondType.DOUBLE: 1,
    Chem.BondType.TRIPLE: 2,
    Chem.BondType.AROMATIC: 3,
}
ATOMS = "graph_atoms.npy"
ATOM_OFFSETS = "graph_atom_offsets.npy"
BONDS = "graph_bonds.npy"
BOND_OFFSETS = "graph_bond_offsets.npy"


def graph_of(smiles: str) -> tuple[bytes, bytes, tuple[int, ...]] | None:
    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or not 2 <= molecule.GetNumAtoms() <= MAX_ATOMS:
        return None
    if len(Chem.GetMolFrags(molecule)) > 1:
        return None
    formula = [0] * len(FORMULA_ELEMENTS)
    atoms = np.zeros((molecule.GetNumAtoms(), len(ATOM_SIZES)), np.uint8)
    for index, atom in enumerate(molecule.GetAtoms()):
        element = ELEMENT_IDS.get(atom.GetSymbol())
        if element is None:
            return None
        hydrogens = atom.GetTotalNumHs()
        formula[element + 1] += 1
        formula[0] += hydrogens
        atoms[index] = (
            element,
            min(atom.GetDegree(), ATOM_SIZES[1] - 1),
            min(hydrogens, ATOM_SIZES[2] - 1),
            int(np.clip(atom.GetFormalCharge(), -1, 1)) + 1,
            atom.GetIsAromatic(),
            atom.IsInRing(),
        )
    bonds = np.zeros((molecule.GetNumBonds(), 3), np.uint8)
    for index, bond in enumerate(molecule.GetBonds()):
        kind = BOND_CODES.get(bond.GetBondType())
        if kind is None:
            return None
        bonds[index] = (
            bond.GetBeginAtomIdx(),
            bond.GetEndAtomIdx(),
            kind + 4 * bond.IsInRing(),
        )
    return atoms.tobytes(), bonds.tobytes(), tuple(formula)


def write_graphs(directory: Path, graphs: list[tuple[bytes, bytes]]) -> None:
    atom_sizes = np.array([len(item[0]) for item in graphs], np.int64)
    bond_sizes = np.array([len(item[1]) for item in graphs], np.int64)
    np.save(
        directory / ATOMS,
        np.frombuffer(b"".join(item[0] for item in graphs), np.uint8).reshape(
            -1, len(ATOM_SIZES)
        ),
    )
    np.save(
        directory / BONDS,
        np.frombuffer(b"".join(item[1] for item in graphs), np.uint8).reshape(-1, 3),
    )
    np.save(
        directory / ATOM_OFFSETS,
        np.concatenate(([0], np.cumsum(atom_sizes // len(ATOM_SIZES)))),
    )
    np.save(directory / BOND_OFFSETS, np.concatenate(([0], np.cumsum(bond_sizes // 3))))


def spans(offsets: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = offsets[ids]
    sizes = offsets[ids + 1] - starts
    ends = np.cumsum(sizes)
    inside = np.arange(ends[-1] if len(ends) else 0) - np.repeat(ends - sizes, sizes)
    return np.repeat(starts, sizes) + inside, sizes


class GraphStore:
    def __init__(self, directory: Path):
        self.directory = directory
        self.atom_offsets = np.load(directory / ATOM_OFFSETS)
        self.bond_offsets = np.load(directory / BOND_OFFSETS)
        self.atoms = None
        self.bonds = None

    def batch(self, ids: np.ndarray) -> dict[str, torch.Tensor]:
        if self.atoms is None:
            self.atoms = np.load(self.directory / ATOMS, mmap_mode="r")
            self.bonds = np.load(self.directory / BONDS, mmap_mode="r")
        atom_positions, atom_sizes = spans(self.atom_offsets, ids)
        bond_positions, bond_sizes = spans(self.bond_offsets, ids)
        return collate(
            np.asarray(self.atoms[atom_positions]),
            atom_sizes,
            np.asarray(self.bonds[bond_positions]),
            bond_sizes,
        )


def collate(
    atoms: np.ndarray, atom_sizes: np.ndarray, bonds: np.ndarray, bond_sizes: np.ndarray
) -> dict[str, torch.Tensor]:
    firsts = np.cumsum(atom_sizes) - atom_sizes
    owners = np.repeat(np.arange(len(atom_sizes)), atom_sizes)
    shift = np.repeat(firsts, bond_sizes)
    left = bonds[:, 0].astype(np.int64) + shift
    right = bonds[:, 1].astype(np.int64) + shift
    return {
        "atoms": torch.from_numpy(atoms.astype(np.int64)),
        "owners": torch.from_numpy(owners),
        "slots": torch.from_numpy(np.arange(len(owners)) - firsts[owners]),
        "sources": torch.from_numpy(np.concatenate([left, right])),
        "targets": torch.from_numpy(np.concatenate([right, left])),
        "kinds": torch.from_numpy(np.tile(bonds[:, 2].astype(np.int64), 2)),
    }
