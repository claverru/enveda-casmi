import hashlib
from functools import cache

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

from enveda_casmi.config import FingerprintConfig, GraphConfig

RDLogger.DisableLog("rdApp.*")
TAUTOMERS = rdMolStandardize.TautomerEnumerator()
ADDUCT_SHIFTS = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": -17.003289,
    "[M-2H2O+H]+": -35.013854,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H]-": -1.007276,
    "[M-H2O-H]-": -19.017841,
    "[M+CH2O2-H]-": 44.998203,
    "[M+Cl]-": 34.969402,
}
DIMER_SHIFTS = {"[2M+H]+": 1.007276, "[2M+Na]+": 22.989218, "[2M-H]-": -1.007276}
SHIFTS = ADDUCT_SHIFTS | DIMER_SHIFTS
ADDUCTS = tuple(SHIFTS)
MULTIPLES = {name: 2 if name in DIMER_SHIFTS else 1 for name in ADDUCTS}
TEST_ADDUCT_IDS = tuple(range(len(ADDUCT_SHIFTS)))
OTHER_ADDUCT = len(ADDUCTS)
SPLIT_HASH_BYTES = 4
ELEMENTS = ("C", "N", "O", "F", "P", "S", "Cl", "Br", "I")
ELEMENT_IDS = {element: index for index, element in enumerate(ELEMENTS)}
VALENCES = (4.0, 3.0, 2.0, 1.0, 3.0, 2.0, 1.0, 1.0, 1.0)
ALLOWED_VALENCES = ((4,), (3,), (2,), (1,), (3, 5), (2, 4, 6), (1,), (1,), (1, 3, 5))
MAX_VALENCES = np.array([max(options) for options in ALLOWED_VALENCES])
HYDROGEN_CLASSES = int(MAX_VALENCES.max()) + 1
UNREACHABLE = np.iinfo(np.int64).max // 2
VALENCE_OPTIONS = np.array(
    [[*options, *[UNREACHABLE] * (3 - len(options))] for options in ALLOWED_VALENCES]
)
HYDROGEN_MARGINALS = (
    (0.281, 0.338, 0.288, 0.093, 0.0, 0.0, 0.0),
    (0.687, 0.281, 0.032, 0.0, 0.0, 0.0, 0.0),
    (0.817, 0.183, 0.0, 0.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.998, 0.002, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.994, 0.006, 0.0, 0.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
)
FORMULA_ELEMENTS = ("H", *ELEMENTS)
BOND_TYPES = (
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
)
BOND_CLASSES = {bond: index + 1 for index, bond in enumerate(BOND_TYPES)}
BOND_ORDERS = (0.0, 1.0, 2.0, 3.0)


def graph_hydrogens(
    atoms: np.ndarray, bonds: np.ndarray, mask: np.ndarray, totals: np.ndarray
) -> np.ndarray:
    used = np.where(mask, bonds.sum(axis=-1), 0)
    options = VALENCE_OPTIONS[atoms]
    valences = np.where(options >= used[..., None], options, UNREACHABLE).min(axis=-1)
    hydrogens = np.where(mask, valences - used, 0)
    excess = np.asarray(totals, dtype=np.int64) - hydrogens.sum(axis=1)
    while (excess > 0).any():
        rows = np.flatnonzero(excess > 0)
        higher = np.where(
            options[rows] > valences[rows, :, None], options[rows], UNREACHABLE
        ).min(axis=-1)
        steps = higher - valences[rows]
        room = mask[rows] & (steps <= excess[rows, None])
        movable = room.any(axis=1)
        if not movable.any():
            break
        rows, room, steps = rows[movable], room[movable], steps[movable]
        chosen = room.argmax(axis=1)
        step = steps[np.arange(len(rows)), chosen]
        valences[rows, chosen] += step
        hydrogens[rows, chosen] += step
        excess[rows] -= step
    return hydrogens.clip(0, HYDROGEN_CLASSES - 1)


def canonical_molecule(smiles: str) -> Chem.Mol | None:
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except (ValueError, RuntimeError, TypeError):
        return None
    return None if molecule is None else canonical_tautomer(molecule)


def canonical_tautomer(molecule: Chem.Mol) -> Chem.Mol | None:
    try:
        Chem.RemoveStereochemistry(molecule)
        return TAUTOMERS.Canonicalize(molecule)
    except (ValueError, RuntimeError, TypeError):
        return None


def molecule_key(molecule: Chem.Mol) -> str | None:
    try:
        return Chem.MolToInchiKey(molecule)[:14] or None
    except (ValueError, RuntimeError, TypeError):
        return None


def metric_key(smiles: str) -> str | None:
    molecule = canonical_molecule(smiles)
    return None if molecule is None else molecule_key(molecule)


def split_hash(key: str) -> int:
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:SPLIT_HASH_BYTES], "big")


@cache
def morgan_generator(radius: int, bits: int):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)


def packed_fingerprint(molecule: Chem.Mol, config: FingerprintConfig) -> np.ndarray:
    generator = morgan_generator(config.radius, config.bits)
    return np.packbits(generator.GetFingerprintAsNumPy(molecule))


def formula_counts(molecule: Chem.Mol) -> np.ndarray:
    counts = np.zeros(len(FORMULA_ELEMENTS), dtype=np.int16)
    for atom in molecule.GetAtoms():
        counts[ELEMENT_IDS[atom.GetSymbol()] + 1] += 1
        counts[0] += atom.GetTotalNumHs()
    return counts


def graph_of(molecule: Chem.Mol, config: GraphConfig) -> tuple[bytes, bytes] | None:
    if molecule.GetNumAtoms() > config.max_atoms:
        return None
    if len(Chem.GetMolFrags(molecule)) != 1:
        return None
    for atom in molecule.GetAtoms():
        if (
            atom.GetSymbol() not in ELEMENT_IDS
            or atom.GetFormalCharge()
            or atom.GetNumRadicalElectrons()
            or atom.GetIsotope()
        ):
            return None
    kekulized = Chem.Mol(molecule)
    Chem.Kekulize(kekulized, clearAromaticFlags=True)
    bonds = []
    for bond in kekulized.GetBonds():
        if bond.GetBondType() not in BOND_CLASSES:
            return None
        bonds.append(
            (
                bond.GetBeginAtomIdx(),
                bond.GetEndAtomIdx(),
                BOND_CLASSES[bond.GetBondType()],
            )
        )
    atoms = [ELEMENT_IDS[atom.GetSymbol()] for atom in molecule.GetAtoms()]
    return bytes(atoms), bytes(value for bond in bonds for value in bond)


def describe_canonical(
    molecule: Chem.Mol, fingerprint: FingerprintConfig, graph: GraphConfig
) -> tuple[str, str, float, bytes, bytes, bytes, bytes] | None:
    key = molecule_key(molecule)
    if key is None:
        return None
    return (
        key,
        Chem.MolToSmiles(molecule),
        Descriptors.ExactMolWt(molecule),
        packed_fingerprint(molecule, fingerprint).tobytes(),
        formula_counts(molecule).tobytes(),
        *(graph_of(molecule, graph) or (b"", b"")),
    )


def molecule_from_graph(atoms: np.ndarray, bonds: np.ndarray) -> Chem.Mol | None:
    molecule = Chem.RWMol()
    for atom in atoms:
        molecule.AddAtom(Chem.Atom(ELEMENTS[atom]))
    for first, second in zip(*np.nonzero(np.triu(bonds, 1)), strict=True):
        first, second = int(first), int(second)
        molecule.AddBond(first, second, BOND_TYPES[bonds[first, second] - 1])
    try:
        Chem.SanitizeMol(molecule)
    except (ValueError, RuntimeError):
        return None
    if len(Chem.GetMolFrags(molecule)) != 1:
        return None
    return molecule.GetMol()


def candidate_key(smiles: str | None) -> str | None:
    molecule = None if smiles is None else canonical_molecule(smiles)
    return None if molecule is None else molecule_key(molecule)


def graph_names_of(
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> list[tuple[str | None, str | None]]:
    found = []
    for atoms, mask, bonds in zip(*arrays, strict=True):
        molecule = molecule_from_graph(atoms[mask], bonds[mask][:, mask])
        smiles = None if molecule is None else Chem.MolToSmiles(molecule)
        found.append((smiles, candidate_key(smiles)))
    return found
