from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger

from enveda_casmi.chemistry import ADDUCT_SHIFTS, ELEMENTS
from enveda_casmi.formulas import EXACT_MASSES, formula_keys

RDLogger.DisableLog("rdApp.*")

MAX_ATOMS = 96
WIDTH_BUCKETS = (16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96)
OTHER_ELEMENT = len(ELEMENTS)
NUM_ELEMENTS = len(ELEMENTS) + 1
FORMAL_CHARGE_MIN = -2
FORMAL_CHARGE_MAX = 2
NUM_CHARGES = 5
NEUTRAL_CHARGE_ID = 2
HYDROGEN_CLASSES = 7

F_MAX = 512
MAX_FRAGMENTS = F_MAX + 1
K_ACT_MAX = 3072
MAX_CUTS = 3
CLUSTER_TOL_DA = 0.002
MIN_ION_MASS = 12.0
PRECURSOR_UPPER_MARGIN = 2.0

BRIDGE = 0
RING_PAIR = 1
BRIDGE_PAIR = 2
TRIPLE_CUT = 3
PRECURSOR_KIND = 4
NO_CUT = -1

H_MASS = float(EXACT_MASSES[0])
HEAVY_EXACT_MASSES = np.asarray(EXACT_MASSES[1:], dtype=np.float64)
PROTON_MASS = 1.007276466621
ELECTRON_MASS = 0.000548579909
SODIUM_MASS = 22.989218
POTASSIUM_MASS = 38.963158
CHLORIDE_MASS = float(EXACT_MASSES[7]) + ELECTRON_MASS
H2O_MASS = 2.0 * float(EXACT_MASSES[0]) + float(EXACT_MASSES[3])
NH4_MASS = float(EXACT_MASSES[2]) + 4.0 * float(EXACT_MASSES[0]) - ELECTRON_MASS
FORMATE_MASS = (
    float(EXACT_MASSES[1])
    + float(EXACT_MASSES[0])
    + 2.0 * float(EXACT_MASSES[3])
    + ELECTRON_MASS
)

ELEM_ORDER = ("H", *ELEMENTS)
ELEM_MASS_MAP = {e: float(m) for e, m in zip(ELEM_ORDER, EXACT_MASSES, strict=True)}
ELEMENT_TO_ID = {e: i for i, e in enumerate(ELEMENTS)}
PERIODIC_TABLE = Chem.GetPeriodicTable()
BOND_TYPES = (
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
)
BOND_CLASSES = {b: i + 1 for i, b in enumerate(BOND_TYPES)}

TEST_ADDUCTS = tuple(ADDUCT_SHIFTS.keys())
ADDUCT_TO_ID = {name: idx for idx, name in enumerate(TEST_ADDUCTS)}
NUM_ADDUCTS = len(TEST_ADDUCTS)
ADDUCT_IS_POS = np.array([name.endswith("+") for name in TEST_ADDUCTS], dtype=bool)
PRECURSOR_SHIFT_TABLE = np.array(
    [ADDUCT_SHIFTS[name] for name in TEST_ADDUCTS], dtype=np.float64
)

INSTRUMENT_CLASSES = ("Orbitrap", "QTOF_timsTOF", "Unknown")
INSTRUMENT_TO_ID = {name: i for i, name in enumerate(INSTRUMENT_CLASSES)}
NUM_INSTRUMENTS = len(INSTRUMENT_CLASSES)

ACTIVATION_CLASSES = ("CID", "EAD")
ACTIVATION_TO_ID = {name: i for i, name in enumerate(ACTIVATION_CLASSES)}
NUM_ACTIVATIONS = len(ACTIVATION_CLASSES)

MAX_CARRIERS = 3
DH_VALUES = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=np.int8)
NUM_DH = len(DH_VALUES)

ADDUCT_CARRIERS = {
    0: ((PROTON_MASS, 0),),
    1: ((PROTON_MASS, 0), (NH4_MASS, 0)),
    2: ((PROTON_MASS, 0), (PROTON_MASS - H2O_MASS, 1)),
    3: (
        (PROTON_MASS, 0),
        (PROTON_MASS - H2O_MASS, 1),
        (PROTON_MASS - 2.0 * H2O_MASS, 2),
    ),
    4: ((PROTON_MASS, 0), (SODIUM_MASS, 0)),
    5: ((PROTON_MASS, 0), (POTASSIUM_MASS, 0)),
    6: ((-PROTON_MASS, 0),),
    7: ((-PROTON_MASS, 0), (-PROTON_MASS - H2O_MASS, 1)),
    8: ((-PROTON_MASS, 0), (FORMATE_MASS, 0)),
    9: ((-PROTON_MASS, 0), (CHLORIDE_MASS, 0)),
}

CARRIER_SHIFTS = np.zeros((NUM_ADDUCTS, MAX_CARRIERS), dtype=np.float64)
CARRIER_VALID_MASK = np.zeros((NUM_ADDUCTS, MAX_CARRIERS), dtype=bool)
CARRIER_H2O_LOSS = np.zeros((NUM_ADDUCTS, MAX_CARRIERS), dtype=np.int16)
CARRIER_DEPROT_H = np.zeros((NUM_ADDUCTS, MAX_CARRIERS), dtype=np.int16)
for _aid, _entries in ADDUCT_CARRIERS.items():
    for _cid, (_sh, _h2o) in enumerate(_entries):
        CARRIER_SHIFTS[_aid, _cid] = _sh
        CARRIER_VALID_MASK[_aid, _cid] = True
        CARRIER_H2O_LOSS[_aid, _cid] = _h2o
        if not ADDUCT_IS_POS[_aid] and (_cid == 0 or _h2o > 0):
            CARRIER_DEPROT_H[_aid, _cid] = 1

NL_SPECS = (
    (
        "H2O",
        {"H": 2, "O": 1},
        "any",
        (
            "[CX4][OX2H]",
            "[CX3](=O)[OX2H]",
            "[OX2H][c][c][OX2H]",
            "[OX2H][c][c][CX3]=[OX1]",
            "[OX2H][c][c][CX4H]",
        ),
    ),
    ("2H2O", {"H": 4, "O": 2}, "count_ge_2", ("[OX2H]",)),
    (
        "CO",
        {"C": 1, "O": 1},
        "any",
        (
            "[CX3]=[OX1]",
            "[c][OX2H]",
            "[c]o[c]",
            "[c][OX2][CH3]",
        ),
    ),
    ("CO2", {"C": 1, "O": 2}, "any", ("[CX3](=O)[OX2]", "[c](=O)o")),
    (
        "H2O+CO",
        {"C": 1, "H": 2, "O": 2},
        "carbonyl_and_oh",
        (
            "[CX3]=[OX1]",
            "[OX2H]",
        ),
    ),
    (
        "NH3",
        {"N": 1, "H": 3},
        "any",
        (
            "[NX3;H2,H1;!$(NC=O)]",
            "[CX3](=O)[NX3H2]",
            "[NX4;H3,H2]",
        ),
    ),
    ("CH3OH", {"C": 1, "H": 4, "O": 1}, "any", ("[OX2][CH3]",)),
    (
        "CH2CO",
        {"C": 2, "H": 2, "O": 1},
        "any",
        (
            "[CH3][CX3](=O)[OX2,NX3]",
            "[CH2][CX3](=O)",
        ),
    ),
    (
        "HCOOH",
        {"C": 1, "H": 2, "O": 2},
        "any",
        (
            "[CX3](=O)[OX2H]",
            "[CH1](=O)[OX2]",
        ),
    ),
    ("CH3COOH", {"C": 2, "H": 4, "O": 2}, "any", ("[CH3][CX3](=O)[OX2]",)),
    ("SO3", {"S": 1, "O": 3}, "any", ("[SX4](=O)(=O)[OX2]",)),
    ("HPO3", {"P": 1, "H": 1, "O": 3}, "any", ("[PX4](=O)([OX2])[OX2]",)),
    (
        "hexose",
        {"C": 6, "H": 10, "O": 5},
        "any",
        ("[OX2]1[CH1]([CH2][OX2])[CH1]([OX2])[CH1]([OX2])[CH1]([OX2])[CH1]1",),
    ),
    (
        "deoxyhexose",
        {"C": 6, "H": 10, "O": 4},
        "any",
        ("[OX2]1[CH1]([CH3])[CH1]([OX2])[CH1]([OX2])[CH1]([OX2])[CH1]1",),
    ),
    (
        "pentose",
        {"C": 5, "H": 8, "O": 4},
        "any",
        (
            "[OX2]1[CH2][CH1]([OX2])[CH1]([OX2])[CH1]([OX2])[CH1]1",
            "[OX2]1[CH1]([CH2][OX2])[CH1]([OX2])[CH1]([OX2])[CH1]1",
        ),
    ),
    (
        "glucuronide",
        {"C": 6, "H": 8, "O": 6},
        "any",
        ("[OX2]1[CH1]([CX3](=[OX1])[OX2])[CH1]([OX2])[CH1]([OX2])[CH1]([OX2])[CH1]1",),
    ),
    (
        "coumaroyl",
        {"C": 9, "H": 6, "O": 2},
        "any",
        (
            "[OX2H]c1ccc([CH1]=[CH1][CX3](=[OX1])[OX2,NX3])cc1",
            "[OX2H]c1cccc([CH1]=[CH1][CX3](=[OX1])[OX2,NX3])c1",
            "[OX2H]c1ccccc1[CH1]=[CH1][CX3](=[OX1])[OX2,NX3]",
        ),
    ),
    (
        "caffeoyl",
        {"C": 9, "H": 6, "O": 3},
        "any",
        (
            "[OX2H]c1ccc([CH1]=[CH1][CX3](=[OX1])[OX2,NX3])cc1[OX2H]",
            "[OX2H]c1cc([CH1]=[CH1][CX3](=[OX1])[OX2,NX3])ccc1[OX2H]",
        ),
    ),
    ("SO2", {"S": 1, "O": 2}, "any", ("[SX4](=[OX1])(=[OX1])[#6,#7,#8]",)),
    ("HF", {"H": 1, "F": 1}, "any", ("[#9]",)),
    ("HCl", {"H": 1, "Cl": 1}, "any", ("[#17]",)),
    ("HBr", {"H": 1, "Br": 1}, "any", ("[#35]",)),
    (
        "HCN",
        {"C": 1, "H": 1, "N": 1},
        "any",
        ("[#6]#[#7]", "[c][n][c]", "[#6]=[#7][#6]"),
    ),
    (
        "NO",
        {"N": 1, "O": 1},
        "any",
        ("[NX3+](=O)[O-]", "[NX3](=O)=O", "[#7][OX2]"),
    ),
    ("NO2", {"N": 1, "O": 2}, "any", ("[NX3+](=O)[O-]", "[NX3](=O)=O")),
    (
        "C2H4",
        {"C": 2, "H": 4},
        "any",
        ("[!R;CH2][CH3]", "[OX2,NX3][!R;CH2][!R;CH2]"),
    ),
    (
        "CH2O",
        {"C": 1, "H": 2, "O": 1},
        "any",
        ("[OX2][CH2][OX2]", "[OX2H][CH2]", "[c][OX2][CH3]"),
    ),
    ("CH3", {"C": 1, "H": 3}, "any", ("[c][OX2][CH3]", "[c][NX3][CH3]")),
)

NUM_PRIMARY_NL = 18
NUM_NL = len(NL_SPECS)
ADDUCT_DISSOC_NL_IDX = 1 + NUM_NL
NUM_NL_SLOTS = 2 + NUM_NL
TRIPLE_CUT_ALLOWED_NL = frozenset(
    ("H2O", "2H2O", "CO", "CO2", "NH3", "SO2", "HF", "HCl", "HBr")
)
TRIPLE_CUT_NL_MASK = np.array(
    [
        True,
        *(name in TRIPLE_CUT_ALLOWED_NL for name, _, _, _ in NL_SPECS),
        False,
    ],
    dtype=bool,
)

NL_NAMES = ("direct", *(name for name, _, _, _ in NL_SPECS), "adduct_dissoc")
NL_FORMULA_VECS = np.zeros((NUM_NL_SLOTS, len(ELEM_ORDER)), dtype=np.int16)
NL_MASSES = np.zeros(NUM_NL_SLOTS, dtype=np.float64)
NL_MODES = ("direct", *(mode for _, _, mode, _ in NL_SPECS), "adduct_dissoc")
NL_COMPILED_SMARTS = [()]
for _nl_idx, (_, _fdict, _, _smarts) in enumerate(NL_SPECS, start=1):
    for _e, _cnt in _fdict.items():
        NL_FORMULA_VECS[_nl_idx, ELEM_ORDER.index(_e)] = _cnt
    NL_MASSES[_nl_idx] = float(
        sum(ELEM_MASS_MAP[_e] * _cnt for _e, _cnt in _fdict.items())
    )
    NL_COMPILED_SMARTS.append(tuple(Chem.MolFromSmarts(_s) for _s in _smarts))
NL_COMPILED_SMARTS.append(())

PRIMARY_DISSOC_ADDUCTS = frozenset((1, 8, 9))

FRAG_SCALARS_DIM = 13
LABEL_SALT = np.uint64(0x9E3779B97F4A7C15)
H2O_FORMULA = np.array([2, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.int16)


def bucket_width(num_atoms: int) -> int:
    for width in WIDTH_BUCKETS:
        if num_atoms <= width:
            return width
    return MAX_ATOMS


@dataclass(frozen=True)
class MolGraph:
    mol: Chem.Mol | None
    atoms: np.ndarray
    charges: np.ndarray
    hydrogens: np.ndarray
    exact_hydrogens: np.ndarray
    atom_exact_masses: np.ndarray
    atom_formula: np.ndarray
    atom_other: np.ndarray
    bonds: np.ndarray
    bond_aromatic: np.ndarray
    neutral_mass: float
    parent_formula: np.ndarray
    parent_has_other: bool


@dataclass(frozen=True)
class CleavedMol:
    graph: MolGraph
    ring_bonds: np.ndarray
    members: np.ndarray
    masses: np.ndarray
    kinds: np.ndarray
    cuts: np.ndarray
    scalars: np.ndarray
    frag_formula: np.ndarray
    frag_has_other: np.ndarray
    m_nl: np.ndarray


@dataclass(frozen=True)
class ChannelCVocab:
    frag_formulas: np.ndarray
    nl_formulas: np.ndarray
    frag_masses: np.ndarray
    nl_masses: np.ndarray

    @property
    def num_frags(self) -> int:
        return len(self.frag_formulas)

    @property
    def num_nls(self) -> int:
        return len(self.nl_formulas)

    @property
    def total_vocab(self) -> int:
        return self.num_frags + self.num_nls


@dataclass(frozen=True)
class SparseSpecLayout:
    active_frag_idx: np.ndarray
    active_nl_idx: np.ndarray
    active_is_prec: np.ndarray
    ab_scatter_idx: np.ndarray
    ab_valid_mask: np.ndarray
    c_vocab_idx: np.ndarray
    c_scatter_idx: np.ndarray
    bin_mz: np.ndarray
    prec_bin_idx: int
    eff_parent_formula: np.ndarray
    parent_has_other: bool


def _atom_exact_mass(atom: Chem.Atom, sym: str) -> float:
    iso = atom.GetIsotope()
    z = atom.GetAtomicNum()
    if iso > 0:
        mass = float(PERIODIC_TABLE.GetMassForIsotope(z, iso))
        if mass > 0:
            return mass
    if sym in ELEM_MASS_MAP:
        return ELEM_MASS_MAP[sym]
    mass = float(PERIODIC_TABLE.GetMostCommonIsotopeMass(z))
    if mass > 0:
        return mass
    return float(atom.GetMass())


def featurize_molecule(smiles: str) -> MolGraph | None:
    try:
        raw = Chem.MolFromSmiles(smiles)
    except (ValueError, RuntimeError, TypeError):
        return None
    if raw is None:
        return None
    try:
        mol = Chem.RemoveHs(raw)
    except (ValueError, RuntimeError, TypeError):
        return None
    n_atoms = mol.GetNumAtoms()
    if n_atoms < 1 or n_atoms > MAX_ATOMS:
        return None
    if len(Chem.GetMolFrags(mol)) != 1:
        return None
    has_arom = any(b.GetIsAromatic() for b in mol.GetBonds())
    if has_arom:
        kek = Chem.Mol(mol)
        try:
            Chem.KekulizeIfPossible(kek, clearAromaticFlags=True)
        except (ValueError, RuntimeError):
            kek = mol
    else:
        kek = mol

    atoms = np.empty(n_atoms, dtype=np.int64)
    charges = np.empty(n_atoms, dtype=np.int64)
    hydrogens = np.empty(n_atoms, dtype=np.int64)
    exact_hydrogens = np.empty(n_atoms, dtype=np.int16)
    atom_exact_masses = np.empty(n_atoms, dtype=np.float32)
    atom_formula = np.zeros((n_atoms, len(ELEM_ORDER)), dtype=np.int16)
    atom_other = np.zeros(n_atoms, dtype=bool)
    neutral_mass = 0.0

    for idx, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        eid = ELEMENT_TO_ID.get(sym, OTHER_ELEMENT)
        atoms[idx] = eid
        fc = int(atom.GetFormalCharge())
        charges[idx] = (
            int(np.clip(fc, FORMAL_CHARGE_MIN, FORMAL_CHARGE_MAX)) - FORMAL_CHARGE_MIN
        )
        total_h = int(atom.GetTotalNumHs())
        exact_hydrogens[idx] = total_h
        hydrogens[idx] = int(np.clip(total_h, 0, HYDROGEN_CLASSES - 1))
        heavy_m = _atom_exact_mass(atom, sym)
        atom_exact_masses[idx] = np.float32(heavy_m)
        neutral_mass += heavy_m + total_h * H_MASS
        atom_formula[idx, 0] = total_h
        if eid < OTHER_ELEMENT:
            atom_formula[idx, eid + 1] = 1
        else:
            atom_other[idx] = True

    bond_rows = []
    bond_arom = []
    for orig_bond, kek_bond in zip(mol.GetBonds(), kek.GetBonds(), strict=True):
        b_order = BOND_CLASSES.get(kek_bond.GetBondType(), 1)
        bond_rows.append(
            (orig_bond.GetBeginAtomIdx(), orig_bond.GetEndAtomIdx(), b_order)
        )
        bond_arom.append(bool(orig_bond.GetIsAromatic()))

    bonds = (
        np.asarray(bond_rows, dtype=np.int16)
        if bond_rows
        else np.zeros((0, 3), dtype=np.int16)
    )
    bond_aromatic = (
        np.asarray(bond_arom, dtype=bool) if bond_arom else np.zeros(0, dtype=bool)
    )
    parent_formula = atom_formula.sum(axis=0).astype(np.int16)
    return MolGraph(
        mol=mol,
        atoms=atoms,
        charges=charges,
        hydrogens=hydrogens,
        exact_hydrogens=exact_hydrogens,
        atom_exact_masses=atom_exact_masses,
        atom_formula=atom_formula,
        atom_other=atom_other,
        bonds=bonds,
        bond_aromatic=bond_aromatic,
        neutral_mass=float(neutral_mass),
        parent_formula=parent_formula,
        parent_has_other=bool(atom_other.any()),
    )


def _labels_of(count: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = np.arange(1, count + 1, dtype=np.uint64) * LABEL_SALT
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return (z ^ (z >> np.uint64(31))) | np.uint64(1)


def _spanning_tree(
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


def _pair_indices(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def _extract_nl_mask(
    mol: Chem.Mol,
    members: np.ndarray,
    frag_formula: np.ndarray,
    frag_masses: np.ndarray,
    kinds: np.ndarray | None = None,
) -> np.ndarray:
    num_frags, num_atoms = members.shape
    m_nl = np.zeros((num_frags, NUM_NL_SLOTS), dtype=bool)
    m_nl[:, 0] = True
    is_triple = kinds == TRIPLE_CUT if kinds is not None else None

    for nl_idx in range(1, 1 + NUM_NL):
        pats = NL_COMPILED_SMARTS[nl_idx]
        mode = NL_MODES[nl_idx]
        nl_vec = NL_FORMULA_VECS[nl_idx]
        nl_mass = NL_MASSES[nl_idx]

        feas = np.all(frag_formula >= nl_vec[None, :], axis=1) & (
            frag_masses - nl_mass > MIN_ION_MASS
        )
        if is_triple is not None and not TRIPLE_CUT_NL_MASK[nl_idx]:
            feas &= ~is_triple
        if not feas.any():
            continue

        if mode == "count_ge_2":
            matches = mol.GetSubstructMatches(pats[0])
            oh_atoms = sorted({m[0] for m in matches if m[0] < num_atoms})
            if len(oh_atoms) < 2:
                continue
            oh_cnt = members[:, oh_atoms].sum(axis=1)
            m_nl[:, nl_idx] = feas & (oh_cnt >= 2)
        elif mode == "carbonyl_and_oh":
            carb_matches = [
                m
                for m in mol.GetSubstructMatches(pats[0])
                if all(i < num_atoms for i in m)
            ]
            oh_atoms = sorted(
                {m[0] for m in mol.GetSubstructMatches(pats[1]) if m[0] < num_atoms}
            )
            if not carb_matches or not oh_atoms:
                continue
            has_carb = np.zeros(num_frags, dtype=bool)
            for m in carb_matches:
                has_carb |= members[:, list(m)].all(axis=1)
            has_oh = members[:, oh_atoms].any(axis=1)
            m_nl[:, nl_idx] = feas & has_carb & has_oh
        else:
            matches = []
            for p in pats:
                if p is not None:
                    for m in mol.GetSubstructMatches(p):
                        if all(i < num_atoms for i in m):
                            matches.append(m)
            if not matches:
                continue
            has_motif = np.zeros(num_frags, dtype=bool)
            for m in matches:
                has_motif |= members[:, list(m)].all(axis=1)
            m_nl[:, nl_idx] = feas & has_motif

    return m_nl


def cleave_lability_sorted(graph: MolGraph) -> CleavedMol:
    size = len(graph.atoms)
    bonds = graph.bonds
    count = len(bonds)

    if count == 0 or size < 2:
        members = np.ones((1, size), dtype=bool)
        masses = np.array([graph.neutral_mass], dtype=np.float64)
        kinds = np.array([PRECURSOR_KIND], dtype=np.int8)
        cuts = np.full((1, MAX_CUTS, 2), NO_CUT, dtype=np.int16)
        scalars = np.zeros((1, FRAG_SCALARS_DIM), dtype=np.float32)
        scalars[0, PRECURSOR_KIND] = 1.0
        scalars[0, 5] = 1.0
        scalars[0, 12] = float(graph.neutral_mass) / 500.0
        frag_formula = graph.parent_formula[None, :].astype(np.int16)
        frag_has_other = np.array([graph.parent_has_other], dtype=bool)
        m_nl = _extract_nl_mask(graph.mol, members, frag_formula, masses, kinds)
        return CleavedMol(
            graph=graph,
            ring_bonds=np.zeros(count, dtype=bool),
            members=members,
            masses=masses,
            kinds=kinds,
            cuts=cuts,
            scalars=scalars,
            frag_formula=frag_formula,
            frag_has_other=frag_has_other,
            m_nl=m_nl,
        )

    order, parent, via = _spanning_tree(size, bonds)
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
    labels[loose] = _labels_of(len(loose))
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
    left, right = _pair_indices(labels[rings])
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

    parts_members = []
    parts_kinds = []
    parts_cuts = []
    if len(bridges):
        parts_members.extend([sides[bridges], ~sides[bridges]])
        parts_kinds.extend(
            [
                np.full(len(bridges), BRIDGE, np.int8),
                np.full(len(bridges), BRIDGE, np.int8),
            ]
        )
        b_cuts = np.stack(
            [bridges, np.full(len(bridges), NO_CUT), np.full(len(bridges), NO_CUT)],
            axis=1,
        )
        parts_cuts.extend([b_cuts, b_cuts])
    if len(ring_first):
        parts_members.extend([ring_sides, ~ring_sides])
        parts_kinds.extend(
            [
                np.full(len(ring_first), RING_PAIR, np.int8),
                np.full(len(ring_first), RING_PAIR, np.int8),
            ]
        )
        r_cuts = np.stack(
            [ring_first, ring_second, np.full(len(ring_first), NO_CUT)], axis=1
        )
        parts_cuts.extend([r_cuts, r_cuts])
    if len(middles):
        parts_members.append(middles)
        parts_kinds.append(np.full(len(middles), BRIDGE_PAIR, np.int8))
        parts_cuts.append(
            np.stack(
                [bridge_first, bridge_second, np.full(len(middles), NO_CUT)], axis=1
            )
        )

    bond_orders = bonds[:, 2].astype(np.int64)
    bond_arom = graph.bond_aromatic.astype(np.int64)
    rank = bond_orders * 2 + (~bridge).astype(np.int64)

    t3_members_list: list[np.ndarray] = []
    t3_cuts_list: list[np.ndarray] = []
    if len(rings) >= 3:
        ord_r = np.lexsort((rings, rank[rings], labels[rings]))
        r_ids = rings[ord_r]
        r_lbl = labels[r_ids]
        r_sid = sides[r_ids]
        ri, rj = np.triu_indices(len(r_ids), 1)
        tgt = r_lbl[ri] ^ r_lbl[rj]
        nz = tgt != 0
        if nz.any():
            ri, rj, tgt = ri[nz], rj[nz], tgt[nz]
            lo = np.maximum(np.searchsorted(r_lbl, tgt, side="left"), rj + 1)
            hi = np.searchsorted(r_lbl, tgt, side="right")
            hit = lo < hi
            if hit.any():
                lo_h, hi_h = lo[hit], hi[hit]
                cnt_h = hi_h - lo_h
                i_h = np.repeat(ri[hit], cnt_h)
                j_h = np.repeat(rj[hit], cnt_h)
                k_h = (
                    lo_h
                    if cnt_h.max() == 1
                    else np.concatenate(
                        [
                            np.arange(a, b, dtype=np.int64)
                            for a, b in zip(lo_h.tolist(), hi_h.tolist(), strict=True)
                        ]
                    )
                )
                mx = r_sid[i_h] ^ r_sid[j_h] ^ r_sid[k_h]
                xc = np.stack([r_ids[i_h], r_ids[j_h], r_ids[k_h]], axis=1)
                t3_members_list.extend([mx, ~mx])
                t3_cuts_list.extend([xc, xc])

    b_ord = (
        np.lexsort((bridges, rank[bridges])) if len(bridges) else np.zeros(0, np.int64)
    )
    b_sub = bridges[b_ord[:20]]
    if len(b_sub) and len(ring_first):
        rp_bo = bond_orders[ring_first] + bond_orders[ring_second]
        rp_ar = bond_arom[ring_first] + bond_arom[ring_second]
        rp_sz = ring_sides.sum(axis=1)
        rp_ms = np.minimum(rp_sz, size - rp_sz)
        rp_ord = np.lexsort((ring_second, ring_first, -rp_ms, rp_ar, rp_bo))[:24]
        rf_sub, rs_sub = ring_first[rp_ord], ring_second[rp_ord]
        a_sub = ring_sides[rp_ord]
        u_b = child[b_sub]
        h_in = sides[b_sub]
        h_out = ~h_in
        has_ub = a_sub[:, u_b].T
        r_sub = np.where(has_ub[:, :, None], ~a_sub[None, :, :], a_sub[None, :, :])
        in_hin = np.any(r_sub & h_in[:, None, :], axis=-1)
        h_host = np.where(in_hin[:, :, None], h_in[:, None, :], h_out[:, None, :])
        m_rb = (h_host & (~r_sub)).reshape(-1, size)
        c_rb = np.stack(
            [
                np.repeat(b_sub, len(rp_ord)),
                np.tile(rf_sub, len(b_sub)),
                np.tile(rs_sub, len(b_sub)),
            ],
            axis=1,
        )
        t3_members_list.append(m_rb)
        t3_cuts_list.append(c_rb)

    if len(b_sub) >= 3:
        nb = len(b_sub)
        u_sub = child[b_sub]
        holds = sides[b_sub][:, u_sub]
        tri = np.array(
            [
                (i, j, k)
                for i in range(nb)
                for j in range(i + 1, nb)
                for k in range(j + 1, nb)
            ],
            dtype=np.int64,
        )
        ti, tj, tk = tri[:, 0], tri[:, 1], tri[:, 2]
        star = (
            (holds[ti, tj] == holds[ti, tk])
            & (holds[tj, ti] == holds[tj, tk])
            & (holds[tk, ti] == holds[tk, tj])
        )
        if star.any():
            vi, vj, vk = ti[star], tj[star], tk[star]
            s_sub = sides[b_sub]
            si = np.where(holds[vi, vj][:, None], s_sub[vi], ~s_sub[vi])
            sj = np.where(holds[vj, vi][:, None], s_sub[vj], ~s_sub[vj])
            sk = np.where(holds[vk, vi][:, None], s_sub[vk], ~s_sub[vk])
            t3_members_list.append(si & sj & sk)
            t3_cuts_list.append(np.stack([b_sub[vi], b_sub[vj], b_sub[vk]], axis=1))

    if parts_members:
        raw_members = np.concatenate(parts_members, axis=0)
        raw_kinds = np.concatenate(parts_kinds, axis=0)
        raw_cuts = np.concatenate(parts_cuts, axis=0).astype(np.int16)
        raw_sizes = raw_members.sum(axis=1)
        keep = (raw_sizes > 0) & (raw_sizes < size)
        raw_members = raw_members[keep]
        raw_kinds = raw_kinds[keep]
        raw_cuts = raw_cuts[keep]
        raw_sizes = raw_sizes[keep]
    else:
        raw_members = np.zeros((0, size), dtype=bool)
        raw_kinds = np.zeros(0, dtype=np.int8)
        raw_cuts = np.zeros((0, MAX_CUTS), dtype=np.int16)
        raw_sizes = np.zeros(0, dtype=np.int64)

    packed_12_keys = np.zeros(0, dtype=np.dtype((np.void, max(1, (size + 7) // 8))))
    if len(raw_members):
        paired = raw_cuts[:, 1] >= 0
        c0 = raw_cuts[:, 0].astype(np.int64)
        c1 = raw_cuts[:, 1].astype(np.int64)
        c1_safe = np.maximum(c1, 0)

        r0 = rank[c0]
        r1 = np.where(paired, rank[c1_safe], -1)
        swap = paired & ((r1 < r0) | ((r1 == r0) & (c1_safe < c0)))
        raw_cuts[swap, :2] = raw_cuts[swap, :2][:, ::-1]

        c0 = raw_cuts[:, 0].astype(np.int64)
        c1 = raw_cuts[:, 1].astype(np.int64)
        c1_safe = np.maximum(c1, 0)
        sum_bo = bond_orders[c0] + np.where(paired, bond_orders[c1_safe], 0)
        arom_sum = bond_arom[c0] + np.where(paired, bond_arom[c1_safe], 0)
        min_side = np.minimum(raw_sizes, size - raw_sizes)

        sort_idx = np.lexsort((c1, c0, -min_side, arom_sum, sum_bo, raw_kinds))
        raw_members = raw_members[sort_idx]
        raw_kinds = raw_kinds[sort_idx]
        raw_cuts = raw_cuts[sort_idx]

        packed = np.packbits(raw_members, axis=1)
        pkeys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
        uniq_keys, unique = np.unique(pkeys, return_index=True)
        unique = np.sort(unique)
        packed_12_keys = np.sort(uniq_keys)
        m12 = raw_members[unique]
        k12 = raw_kinds[unique]
        c12 = raw_cuts[unique]
    else:
        m12 = np.zeros((0, size), dtype=bool)
        k12 = np.zeros(0, dtype=np.int8)
        c12 = np.zeros((0, MAX_CUTS), dtype=np.int16)

    if t3_members_list:
        raw3_m = np.concatenate(t3_members_list, axis=0)
        raw3_c = np.concatenate(t3_cuts_list, axis=0).astype(np.int16)
        raw3_sz = raw3_m.sum(axis=1)
        keep3 = (raw3_sz > 0) & (raw3_sz < size)
        raw3_m = raw3_m[keep3]
        raw3_c = raw3_c[keep3]
        raw3_sz = raw3_sz[keep3]
    else:
        raw3_m = np.zeros((0, size), dtype=bool)
        raw3_c = np.zeros((0, MAX_CUTS), dtype=np.int16)
        raw3_sz = np.zeros(0, dtype=np.int64)

    if len(raw3_m):
        ord_rk = rank[raw3_c.astype(np.int64)] * np.int64(count + 1) + raw3_c.astype(
            np.int64
        )
        col_ord = np.argsort(ord_rk, axis=1)
        raw3_c = np.take_along_axis(raw3_c, col_ord, axis=1)
        t_bo = bond_orders[raw3_c.astype(np.int64)].sum(axis=1)
        t_ar = bond_arom[raw3_c.astype(np.int64)].sum(axis=1)
        t_ms = np.minimum(raw3_sz, size - raw3_sz)
        s3 = np.lexsort(
            (
                raw3_c[:, 2],
                raw3_c[:, 1],
                raw3_c[:, 0],
                -t_ms,
                t_ar,
                t_bo,
            )
        )
        raw3_m = raw3_m[s3]
        raw3_c = raw3_c[s3]
        packed3 = np.packbits(raw3_m, axis=1)
        pkeys3 = packed3.view(np.dtype((np.void, packed3.shape[1]))).ravel()
        _, u3 = np.unique(pkeys3, return_index=True)
        u3 = np.sort(u3)
        raw3_m, raw3_c = raw3_m[u3], raw3_c[u3]
        pkeys3_u = pkeys3[u3]
        if len(packed_12_keys):
            pos3 = np.searchsorted(packed_12_keys, pkeys3_u)
            clipped3 = np.minimum(pos3, len(packed_12_keys) - 1)
            novel3 = ~(
                (pos3 < len(packed_12_keys)) & (packed_12_keys[clipped3] == pkeys3_u)
            )
            raw3_m, raw3_c = raw3_m[novel3], raw3_c[novel3]
    else:
        raw3_m = np.zeros((0, size), dtype=bool)
        raw3_c = np.zeros((0, MAX_CUTS), dtype=np.int16)

    n3 = min(128, len(raw3_m))
    n12 = min(F_MAX - n3, len(m12))
    frag_members = (
        np.concatenate([m12[:n12], raw3_m[:n3]], axis=0)
        if (n12 + n3) > 0
        else np.zeros((0, size), dtype=bool)
    )
    frag_kinds = (
        np.concatenate([k12[:n12], np.full(n3, TRIPLE_CUT, dtype=np.int8)], axis=0)
        if (n12 + n3) > 0
        else np.zeros(0, dtype=np.int8)
    )
    frag_cuts = (
        np.concatenate([c12[:n12], raw3_c[:n3]], axis=0)
        if (n12 + n3) > 0
        else np.zeros((0, MAX_CUTS), dtype=np.int16)
    )

    prec_member = np.ones((1, size), dtype=bool)
    all_members = np.concatenate([prec_member, frag_members], axis=0)
    all_kinds = np.concatenate([np.array([PRECURSOR_KIND], dtype=np.int8), frag_kinds])
    all_cut_bonds = np.concatenate(
        [np.full((1, MAX_CUTS), NO_CUT, dtype=np.int16), frag_cuts], axis=0
    )

    num_f = len(all_members)
    cut_valid = all_cut_bonds >= 0
    cut_safe = np.where(cut_valid, all_cut_bonds, 0).astype(np.int64)
    ends = bonds[cut_safe][..., :2].astype(np.int64)
    row_idx = np.arange(num_f)[:, None]
    inside = all_members[row_idx, ends[..., 0]]
    oriented_ends = np.where(inside[..., None], ends, ends[..., ::-1])
    cuts = np.where(cut_valid[..., None], oriented_ends, NO_CUT).astype(np.int16)

    atom_masses = graph.atom_exact_masses.astype(np.float64) + (
        graph.exact_hydrogens.astype(np.float64) * H_MASS
    )
    masses = all_members.astype(np.float64) @ atom_masses
    masses[0] = graph.neutral_mass

    frag_formula = (all_members.astype(np.int16) @ graph.atom_formula).astype(np.int16)
    frag_has_other = (all_members @ graph.atom_other).astype(bool)

    scalars = np.zeros((num_f, FRAG_SCALARS_DIM), dtype=np.float32)
    scalars[np.arange(num_f), all_kinds] = 1.0
    scalars[:, 5] = all_members.sum(axis=1) / float(size)
    scalars[:, 6:9] = np.where(cut_valid, bonds[cut_safe, 2] / 3.0, 0.0)
    scalars[:, 9:12] = np.where(cut_valid, (~bridge)[cut_safe], 0.0)
    scalars[:, 12] = masses.astype(np.float32) / 500.0

    m_nl = _extract_nl_mask(graph.mol, all_members, frag_formula, masses, all_kinds)
    return CleavedMol(
        graph=graph,
        ring_bonds=~bridge,
        members=all_members,
        masses=masses,
        kinds=all_kinds,
        cuts=cuts,
        scalars=scalars,
        frag_formula=frag_formula,
        frag_has_other=frag_has_other,
        m_nl=m_nl,
    )


def build_sparse_layout(
    cleaved: CleavedMol,
    adduct_id: int,
    activation_id: int,
    vocab_c: ChannelCVocab | None = None,
) -> SparseSpecLayout:
    f_arr, k_arr = np.nonzero(cleaved.m_nl)
    is_prec = (f_arr == 0) & (k_arr == 0)
    is_direct = (f_arr > 0) & (k_arr == 0)
    is_prec_nl = (f_arr == 0) & (k_arr >= 1) & (k_arr <= NUM_NL)
    is_primary_nl = (f_arr > 0) & (k_arr >= 1) & (k_arr <= NUM_PRIMARY_NL)
    is_secondary_nl = (f_arr > 0) & (k_arr > NUM_PRIMARY_NL) & (k_arr <= NUM_NL)

    prec_idx = np.flatnonzero(is_prec)
    if adduct_id in PRIMARY_DISSOC_ADDUCTS:
        dissoc_f = np.array([0], dtype=np.int64)
        dissoc_k = np.array([ADDUCT_DISSOC_NL_IDX], dtype=np.int64)
        rest_order = np.concatenate(
            [
                np.flatnonzero(is_prec_nl),
                np.flatnonzero(is_direct),
                np.flatnonzero(is_primary_nl),
                np.flatnonzero(is_secondary_nl),
            ]
        )
        active_frag_idx = np.concatenate(
            [f_arr[prec_idx], dissoc_f, f_arr[rest_order]]
        )[:K_ACT_MAX].astype(np.int16)
        active_nl_idx = np.concatenate([k_arr[prec_idx], dissoc_k, k_arr[rest_order]])[
            :K_ACT_MAX
        ].astype(np.int16)
    else:
        order = np.concatenate(
            [
                prec_idx,
                np.flatnonzero(is_prec_nl),
                np.flatnonzero(is_direct),
                np.flatnonzero(is_primary_nl),
                np.flatnonzero(is_secondary_nl),
            ]
        )[:K_ACT_MAX]
        active_frag_idx = f_arr[order].astype(np.int16)
        active_nl_idx = k_arr[order].astype(np.int16)
    active_is_prec = (active_frag_idx == 0) & (active_nl_idx == 0)

    k_act = len(active_frag_idx)
    precursor_mz = cleaved.graph.neutral_mass + float(PRECURSOR_SHIFT_TABLE[adduct_id])
    max_mz = precursor_mz + PRECURSOR_UPPER_MARGIN

    base_masses = cleaved.masses[active_frag_idx] - NL_MASSES[active_nl_idx]
    base_forms = cleaved.frag_formula[active_frag_idx] - NL_FORMULA_VECS[active_nl_idx]
    base_has_other = cleaved.frag_has_other[active_frag_idx]

    c_shifts = CARRIER_SHIFTS[adduct_id]
    c_valid_base = CARRIER_VALID_MASK[adduct_id]
    c_h2o = CARRIER_H2O_LOSS[adduct_id]
    c_deprot = CARRIER_DEPROT_H[adduct_id]
    prec_h2o = 2 if adduct_id == 3 else (1 if adduct_id in (2, 7) else 0)
    eff_parent_fc = np.maximum(
        cleaved.graph.parent_formula - prec_h2o * H2O_FORMULA, 0
    ).astype(np.int16)

    h2o_req = c_h2o[None, :, None] * H2O_FORMULA[None, None, :]
    carrier_ok = c_valid_base[None, :] & np.all(
        base_forms[:, None, :] >= h2o_req, axis=-1
    )
    if prec_h2o > 0:
        is_prec_nl = (active_frag_idx == 0) & (active_nl_idx > 0)
        carrier_ok &= (~is_prec_nl[:, None]) | (c_h2o[None, :] >= prec_h2o)
        net_heavy = (
            base_forms[:, None, 1:] - c_h2o[None, :, None] * H2O_FORMULA[None, None, 1:]
        )
        carrier_ok &= np.all(net_heavy <= eff_parent_fc[None, None, 1:], axis=-1)

    is_pos = bool(ADDUCT_IS_POS[adduct_id])
    is_cid = activation_id == 0
    if is_cid and is_pos:
        dh_allowed = np.abs(DH_VALUES) <= 2
    else:
        dh_allowed = np.ones(NUM_DH, dtype=bool)

    rem_h = base_forms[:, None, 0] - 2 * c_h2o[None, :]
    h_after_dh = rem_h[:, :, None] + DH_VALUES[None, None, :]
    dh_ok = (
        carrier_ok[:, :, None]
        & dh_allowed[None, None, :]
        & (h_after_dh >= c_deprot[None, :, None])
        & (h_after_dh <= int(eff_parent_fc[0]))
    )

    mzs = (
        base_masses[:, None, None]
        + c_shifts[None, :, None]
        + DH_VALUES[None, None, :].astype(np.float64) * H_MASS
    )
    ab_valid = dh_ok & (mzs > MIN_ION_MASS) & (mzs <= max_mz)
    ab_valid[0, :, :] = False
    dh0_idx = int(np.flatnonzero(DH_VALUES == 0)[0])
    if precursor_mz > MIN_ION_MASS:
        ab_valid[0, 0, dh0_idx] = True
        mzs[0, 0, dh0_idx] = precursor_mz
        ab_valid[1:] &= np.abs(mzs[1:] - precursor_mz) > CLUSTER_TOL_DA
    if (
        adduct_id in PRIMARY_DISSOC_ADDUCTS
        and k_act > 1
        and int(active_nl_idx[1]) == ADDUCT_DISSOC_NL_IDX
    ):
        ab_valid[1, :, :] = False
        dissoc_mz = cleaved.graph.neutral_mass + float(c_shifts[0])
        if MIN_ION_MASS < dissoc_mz <= max_mz and int(eff_parent_fc[0]) >= int(
            c_deprot[0]
        ):
            ab_valid[1, 0, dh0_idx] = True
            mzs[1, 0, dh0_idx] = dissoc_mz

    ab_keys_sorted = np.zeros(0, dtype=np.int64)
    if vocab_c is not None and vocab_c.total_vocab > 0:
        ab_key_parts: list[np.ndarray] = []
        if not cleaved.graph.parent_has_other:
            p_form = cleaved.graph.parent_formula.copy()
            if adduct_id == 2:
                p_form = p_form - H2O_FORMULA
            elif adduct_id == 3:
                p_form = p_form - 2 * H2O_FORMULA
            elif adduct_id == 7:
                p_form = p_form - H2O_FORMULA
            if np.all(p_form >= 0):
                pk = formula_keys(p_form[None, :])
                if pk[0] >= 0:
                    ab_key_parts.append(pk)

        prim_mask = ab_valid[1:, 0, :] & (~base_has_other[1:, None])
        if prim_mask.any():
            ai, di = np.nonzero(prim_mask)
            prim_forms = base_forms[1:][ai].copy()
            prim_forms[:, 0] += DH_VALUES[di].astype(np.int16)
            pk = formula_keys(prim_forms)
            pk = pk[pk >= 0]
            if len(pk):
                ab_key_parts.append(pk)

        if k_act > 1 and (c_h2o > 0).any():
            for cid in range(1, MAX_CARRIERS):
                if c_h2o[cid] <= 0:
                    continue
                sub_mask = ab_valid[1:, cid, :] & (~base_has_other[1:, None])
                if sub_mask.any():
                    ai, di = np.nonzero(sub_mask)
                    sub_forms = (
                        base_forms[1:][ai] - int(c_h2o[cid]) * H2O_FORMULA[None, :]
                    )
                    sub_forms[:, 0] += DH_VALUES[di].astype(np.int16)
                    pk = formula_keys(sub_forms)
                    pk = pk[pk >= 0]
                    if len(pk):
                        ab_key_parts.append(pk)

        if ab_key_parts:
            ab_keys_sorted = np.unique(np.concatenate(ab_key_parts))

    c_vocab_idx = np.zeros(0, dtype=np.int32)
    c_mzs = np.zeros(0, dtype=np.float64)
    if vocab_c is not None and vocab_c.total_vocab > 0:
        primary_shift = float(CARRIER_SHIFTS[adduct_id, 0])
        c_idx_parts = []
        c_mz_parts = []

        def not_in_ab(cand_keys: np.ndarray) -> np.ndarray:
            if len(ab_keys_sorted) == 0 or len(cand_keys) == 0:
                return np.ones(len(cand_keys), dtype=bool)
            pos = np.searchsorted(ab_keys_sorted, cand_keys)
            clipped = np.minimum(pos, len(ab_keys_sorted) - 1)
            hit = (
                (cand_keys >= 0)
                & (pos < len(ab_keys_sorted))
                & (ab_keys_sorted[clipped] == cand_keys)
            )
            return ~hit

        min_h = int(c_deprot[0])
        if vocab_c.num_frags > 0:
            ok_f = np.all(vocab_c.frag_formulas <= eff_parent_fc[None, :], axis=1) & (
                vocab_c.frag_formulas[:, 0] >= min_h
            )
            if ok_f.any():
                cand_idx = np.flatnonzero(ok_f)
                cand_keys = formula_keys(vocab_c.frag_formulas[cand_idx])
                cand_mzs = vocab_c.frag_masses[cand_idx] + primary_shift
                keep_f = (
                    (cand_mzs > MIN_ION_MASS)
                    & (cand_mzs <= max_mz)
                    & not_in_ab(cand_keys)
                )
                if keep_f.any():
                    c_idx_parts.append(cand_idx[keep_f].astype(np.int32))
                    c_mz_parts.append(cand_mzs[keep_f])

        if vocab_c.num_nls > 0:
            nl_parent_fc = eff_parent_fc
            nl_base_mass = cleaved.graph.neutral_mass - prec_h2o * H2O_MASS
            ok_nl = (
                np.all(cleaved.graph.parent_formula >= prec_h2o * H2O_FORMULA)
                & np.all(vocab_c.nl_formulas <= nl_parent_fc[None, :], axis=1)
                & ((nl_parent_fc[0] - vocab_c.nl_formulas[:, 0]) >= min_h)
            )
            if ok_nl.any():
                cand_idx = np.flatnonzero(ok_nl)
                cand_mzs = (nl_base_mass - vocab_c.nl_masses[cand_idx]) + primary_shift
                if cleaved.graph.parent_has_other:
                    novel_mask = np.ones(len(cand_idx), dtype=bool)
                else:
                    res_forms = nl_parent_fc[None, :] - vocab_c.nl_formulas[cand_idx]
                    cand_keys = formula_keys(res_forms)
                    novel_mask = not_in_ab(cand_keys)
                keep_nl = (cand_mzs > MIN_ION_MASS) & (cand_mzs <= max_mz) & novel_mask
                if keep_nl.any():
                    c_idx_parts.append(
                        (vocab_c.num_frags + cand_idx[keep_nl]).astype(np.int32)
                    )
                    c_mz_parts.append(cand_mzs[keep_nl])

        if c_idx_parts:
            c_vocab_idx = np.concatenate(c_idx_parts)
            c_mzs = np.concatenate(c_mz_parts)

    ab_flat_idx = np.flatnonzero(ab_valid.ravel())
    ab_mzs = mzs.ravel()[ab_flat_idx]
    all_mzs = np.concatenate([ab_mzs, c_mzs]) if len(c_mzs) else ab_mzs

    if len(all_mzs) == 0:
        bin_mz = np.array([max(precursor_mz, MIN_ION_MASS)], dtype=np.float32)
        ab_scatter_flat = np.full(k_act * MAX_CARRIERS * NUM_DH, -1, dtype=np.int32)
        c_scatter_idx = np.full(len(c_vocab_idx), -1, dtype=np.int32)
        prec_bin_idx = 0
    else:
        sort_order = np.argsort(all_mzs, kind="stable")
        sorted_mzs = all_mzs[sort_order]
        breaks = np.r_[True, np.diff(sorted_mzs) > CLUSTER_TOL_DA]
        cluster_ids_sorted = np.cumsum(breaks) - 1
        n_bins = int(cluster_ids_sorted[-1]) + 1
        bin_sums = np.bincount(cluster_ids_sorted, weights=sorted_mzs, minlength=n_bins)
        bin_counts = np.bincount(cluster_ids_sorted, minlength=n_bins)
        bin_mz = (bin_sums / np.maximum(bin_counts, 1)).astype(np.float32)

        inv_cluster = np.empty_like(cluster_ids_sorted, dtype=np.int32)
        inv_cluster[sort_order] = cluster_ids_sorted.astype(np.int32)

        n_ab = len(ab_mzs)
        ab_scatter_flat = np.full(k_act * MAX_CARRIERS * NUM_DH, -1, dtype=np.int32)
        ab_scatter_flat[ab_flat_idx] = inv_cluster[:n_ab]
        c_scatter_idx = inv_cluster[n_ab:]
        dh0 = int(np.flatnonzero(DH_VALUES == 0)[0])
        prec_bin_idx = max(int(ab_scatter_flat[dh0]), 0)

    return SparseSpecLayout(
        active_frag_idx=active_frag_idx,
        active_nl_idx=active_nl_idx,
        active_is_prec=active_is_prec,
        ab_scatter_idx=ab_scatter_flat.reshape(k_act, MAX_CARRIERS, NUM_DH),
        ab_valid_mask=ab_valid,
        c_vocab_idx=c_vocab_idx,
        c_scatter_idx=c_scatter_idx,
        bin_mz=bin_mz,
        prec_bin_idx=prec_bin_idx,
        eff_parent_formula=eff_parent_fc,
        parent_has_other=bool(cleaved.graph.parent_has_other),
    )
