from rdkit import Chem

HETERO = "[!#6;!#1]"
PATTERNS = tuple(
    Chem.MolFromSmarts(pattern)
    for pattern in (
        f"{HETERO}-[#8]-[#8]",
        "[#8]-[#7]-[#8]",
        f"[#7]({HETERO})({HETERO}){HETERO}",
        "[#16]-[#8]-[#8]",
        "[#8]~[#8]~[#8]",
        "[#6]#[#6]-[#7]",
        "[#6]=[#6]=[#8]",
        "[#6]=[#6]=[#16]",
        "[#8]-[#8]-[#6]=[#8]",
        "[#6]=[#6]=[#6]=[#6]",
        "[#15]~[#15]",
        "[F,Cl,Br,I]-[#8]",
    )
)
SMALL_ALLENE_RING = 9
SMALL_TRIPLE_RING = 8


def smallest_ring(info: Chem.RingInfo, bond: Chem.Bond) -> int:
    return min(
        (size for size in range(3, 32) if info.IsBondInRingOfSize(bond.GetIdx(), size)),
        default=0,
    )


def strained_rings(molecule: Chem.Mol) -> bool:
    info = molecule.GetRingInfo()
    rings = [set(ring) for ring in info.AtomRings()]
    three = [ring for ring in rings if len(ring) == 3]
    if any(len(a & b) == 2 for i, a in enumerate(three) for b in three[i + 1 :]):
        return True
    for ring, bonds in zip(info.AtomRings(), info.BondRings(), strict=True):
        elements = [molecule.GetAtomWithIdx(atom).GetAtomicNum() for atom in ring]
        doubles = sum(
            molecule.GetBondWithIdx(bond).GetBondType() == Chem.BondType.DOUBLE
            for bond in bonds
        )
        if len(ring) == 4 and doubles >= 2:
            return True
        if len(ring) == 3 and (elements.count(8) >= 2 or (8 in elements and doubles)):
            return True
    return False


def strained_multiple_bonds(molecule: Chem.Mol) -> bool:
    info = molecule.GetRingInfo()
    for bond in molecule.GetBonds():
        if (
            bond.GetBondType() == Chem.BondType.TRIPLE
            and bond.IsInRing()
            and smallest_ring(info, bond) < SMALL_TRIPLE_RING
        ):
            return True
    for atom in molecule.GetAtoms():
        doubles = [
            bond
            for bond in atom.GetBonds()
            if bond.GetBondType() == Chem.BondType.DOUBLE and bond.IsInRing()
        ]
        if len(doubles) >= 2 and (
            min(smallest_ring(info, bond) for bond in doubles) < SMALL_ALLENE_RING
        ):
            return True
    return False


def bare_pentavalent_phosphorus(molecule: Chem.Mol) -> bool:
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() != 15 or atom.GetTotalValence() != 5:
            continue
        if not any(
            bond.GetBondType() == Chem.BondType.DOUBLE
            and bond.GetOtherAtom(atom).GetAtomicNum() in (7, 8, 16)
            for bond in atom.GetBonds()
        ):
            return True
    return False


def implausible(molecule: Chem.Mol) -> bool:
    kekulized = Chem.Mol(molecule)
    try:
        Chem.Kekulize(kekulized, clearAromaticFlags=True)
    except Chem.KekulizeException:
        return True
    return (
        any(kekulized.HasSubstructMatch(pattern) for pattern in PATTERNS)
        or strained_rings(kekulized)
        or strained_multiple_bonds(kekulized)
        or bare_pentavalent_phosphorus(kekulized)
    )
