import re

import numpy as np
from rdkit import Chem
from rdkit.Chem import BRICS

from enveda_casmi.modeling.msgpt import branch_numbers

ATOM = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9])"
)
DUMMY = re.compile(r"\[(\d+)\*\]")
BARE_CLOSURE = re.compile(r"\(((?:%\d{2}|\d)+)\)")
MAX_CLOSURE = 99
OPEN_SITES = 30
DECOY_SITES = 8
DECOY_SOME = 0.25
DECOY_ALL = 0.25


def closure(number: int) -> str:
    return str(number) if number < 10 else f"%{number}"


def tokens_of(text: str, vocabulary: dict[str, int]) -> list[int] | None:
    parts = ATOM.findall(text)
    if "".join(parts) != text or any(part not in vocabulary for part in parts):
        return None
    return [vocabulary[part] for part in parts]


def scaffold_atoms(molecule: Chem.Mol) -> set[int]:
    rings = {atom for ring in molecule.GetRingInfo().AtomRings() for atom in ring}
    kept = set(range(molecule.GetNumAtoms())) if rings else set()
    pruned = True
    while pruned:
        pruned = False
        for index in list(kept):
            if index in rings:
                continue
            atom = molecule.GetAtomWithIdx(index)
            if sum(n.GetIdx() in kept for n in atom.GetNeighbors()) <= 1:
                kept.discard(index)
                pruned = True
    for bond in molecule.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            ends = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if (ends[0] in kept) != (ends[1] in kept):
                kept.update(ends)
    return kept


def open_sites(molecule: Chem.Mol, sites: list[int], first: int) -> Chem.Mol | None:
    editable = Chem.RWMol(molecule)
    for label, site in enumerate(sites, first):
        dummy = Chem.Atom(0)
        dummy.SetIsotope(label)
        editable.AddBond(int(site), editable.AddAtom(dummy), Chem.BondType.SINGLE)
    try:
        Chem.SanitizeMol(editable)
    except (RuntimeError, ValueError):
        return None
    return editable.GetMol()


def free_sites(molecule: Chem.Mol, among: set[int] | None = None) -> list[int]:
    return [
        atom.GetIdx()
        for atom in molecule.GetAtoms()
        if atom.GetAtomicNum() > 0
        and atom.GetNumImplicitHs() > 0
        and (among is None or atom.GetIdx() in among)
    ]


def block_text(block: Chem.Mol) -> str:
    ranks = list(Chem.CanonicalRankAtoms(block))
    root = min(
        (a.GetIdx() for a in block.GetAtoms() if a.GetAtomicNum() > 0),
        key=lambda index: ranks[index],
    )
    return Chem.MolToSmiles(block, rootedAtAtom=root)


def numbered(blocks: list[str]) -> str | None:
    rings = [branch_numbers(DUMMY.sub("", block)) for block in blocks]
    base = max((number for found in rings for number in found), default=0)
    labels = sorted({int(label) for block in blocks for label in DUMMY.findall(block)})
    if base + len(labels) > MAX_CLOSURE:
        return None
    names = {label: closure(base + place + 1) for place, label in enumerate(labels)}
    text = ".".join(
        DUMMY.sub(lambda match: names[int(match.group(1))], block) for block in blocks
    )
    return BARE_CLOSURE.sub(r"\1", text)


def scaffold_prefix(scaffold: Chem.Mol, random: np.random.Generator) -> str | None:
    sites = free_sites(scaffold)
    if len(sites) > OPEN_SITES:
        sites = sorted(random.choice(sites, OPEN_SITES, replace=False).tolist())
    opened = open_sites(scaffold, sites, 1) if sites else None
    if opened is None:
        return None
    text = numbered([block_text(opened)])
    return None if text is None else f"{text}."


def scaffold_first(molecule: Chem.Mol, random: np.random.Generator) -> str | None:
    core = scaffold_atoms(molecule)
    cuts = [
        bond.GetIdx()
        for bond in molecule.GetBonds()
        if (bond.GetBeginAtomIdx() in core) != (bond.GetEndAtomIdx() in core)
    ]
    cuts += [
        molecule.GetBondBetweenAtoms(first, second).GetIdx()
        for (first, second), _ in BRICS.FindBRICSBonds(molecule)
        if first not in core
        and second not in core
        and molecule.GetBondBetweenAtoms(first, second).GetBondType()
        == Chem.BondType.SINGLE
    ]
    if not cuts:
        return Chem.MolToSmiles(molecule)
    labels = [(number, number) for number in range(1, len(cuts) + 1)]
    cut = Chem.FragmentOnBonds(molecule, cuts, dummyLabels=labels)
    members: list[tuple[int, ...]] = []
    blocks = list(
        Chem.GetMolFrags(
            cut, asMols=True, fragsMolAtomMapping=members, sanitizeFrags=True
        )
    )
    first = next(
        (place for place, atoms in enumerate(members) if core.intersection(atoms)),
        None,
    )
    order = [place for place in random.permutation(len(blocks)) if place != first]
    texts = []
    if first is not None:
        block = blocks[first]
        draw = random.random()
        if draw < DECOY_SOME + DECOY_ALL:
            inside = {
                place for place, atom in enumerate(members[first]) if atom in core
            }
            sites = free_sites(block, inside)
            room = OPEN_SITES - len(cuts)
            if draw < DECOY_SOME:
                room = min(room, int(random.integers(1, DECOY_SITES + 1)))
            if len(sites) > room:
                sites = random.choice(sites, max(room, 0), replace=False).tolist()
            opened = open_sites(block, sorted(sites), len(cuts) + 1) if sites else None
            block = block if opened is None else opened
        texts.append(block_text(block))
    texts += [block_text(blocks[place]) for place in order]
    return numbered(texts)
