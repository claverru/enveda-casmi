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
PAT_RING_TRIPLE = Chem.MolFromSmarts("*#@*")
PAT_RING_CUMUL = Chem.MolFromSmarts("*(=@*)=@*")
PAT_P5 = Chem.MolFromSmarts("[#15v5]")
PAT_AROM = Chem.MolFromSmarts("[a]")


def smallest_ring(info: Chem.RingInfo, bond: Chem.Bond) -> int:
    return info.MinBondRingSize(bond.GetIdx())


def strained_rings(molecule: Chem.Mol) -> bool:
    info = molecule.GetRingInfo()
    atom_rings = info.AtomRings()
    if not any(len(ring) <= 4 for ring in atom_rings):
        return False
    three = [set(ring) for ring in atom_rings if len(ring) == 3]
    if len(three) >= 2 and any(
        len(a & b) == 2 for i, a in enumerate(three) for b in three[i + 1 :]
    ):
        return True
    for ring, bonds in zip(atom_rings, info.BondRings(), strict=True):
        n = len(ring)
        if n > 4:
            continue
        doubles = sum(
            molecule.GetBondWithIdx(bond).GetBondType() == Chem.BondType.DOUBLE
            for bond in bonds
        )
        if n == 4 and doubles >= 2:
            return True
        if n == 3:
            elements = [molecule.GetAtomWithIdx(atom).GetAtomicNum() for atom in ring]
            if elements.count(8) >= 2 or (8 in elements and doubles):
                return True
    return False


def strained_multiple_bonds(molecule: Chem.Mol) -> bool:
    has_tr = molecule.HasSubstructMatch(PAT_RING_TRIPLE)
    has_cm = molecule.HasSubstructMatch(PAT_RING_CUMUL)
    if not has_tr and not has_cm:
        return False
    info = molecule.GetRingInfo()
    if has_tr:
        for bond in molecule.GetBonds():
            if (
                bond.GetBondType() == Chem.BondType.TRIPLE
                and bond.IsInRing()
                and smallest_ring(info, bond) < SMALL_TRIPLE_RING
            ):
                return True
    if has_cm:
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
    if not molecule.HasSubstructMatch(PAT_P5):
        return False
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
    if molecule.HasSubstructMatch(PAT_AROM):
        kekulized = Chem.Mol(molecule)
        try:
            Chem.Kekulize(kekulized, clearAromaticFlags=True)
        except Chem.KekulizeException:
            return True
    else:
        kekulized = molecule
    return (
        any(kekulized.HasSubstructMatch(pattern) for pattern in PATTERNS)
        or strained_rings(kekulized)
        or strained_multiple_bonds(kekulized)
        or bare_pentavalent_phosphorus(kekulized)
    )
