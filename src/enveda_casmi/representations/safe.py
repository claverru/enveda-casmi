import re
from collections import Counter

import numpy as np
from rdkit import Chem
from rdkit.Chem import BRICS

ATTACHMENT = re.compile(r"(\[\d+\*\]|!\[[^:]*:\d+\])")
RING_LABEL = re.compile(r"\[[^\]]+\]|%\((\d+)\)|%(\d{2})|(\d+)")
BARE_ATTACHMENT = re.compile(r"(?<!%)\((%\(\d+\)|[\%\d]*)\)")
BONDED_ATTACHMENT = re.compile(r"\(([=-@#\/\\]{0,2})(%\(\d+\)|%?\d{1,2})\)")
OPEN_DUMMY = Chem.MolFromSmarts("[$([#0]!-!:*);$([#0;D1])]")
DUMMY = Chem.MolFromSmiles("*")
CARBON = Chem.MolFromSmiles("C")
HYDROGEN = Chem.MolFromSmiles("[H]", sanitize=False)


def ring_labels(text: str) -> list[int]:
    labels = []
    for match in RING_LABEL.finditer(text):
        extended, double, singles = match.groups()
        if extended:
            labels.append(int(extended))
        elif double:
            labels.append(int(double))
        elif singles:
            labels.extend(int(digit) for digit in singles)
    return labels


def ring_label(number: int) -> str:
    if number < 10:
        return str(number)
    if number < 100:
        return f"%{number}"
    return f"%({number})"


def encode(molecule: Chem.Mol, random: np.random.Generator | None = None) -> str:
    molecule = Chem.Mol(molecule)
    Chem.RemoveStereochemistry(molecule)
    text = Chem.MolToSmiles(molecule, isomericSmiles=False)
    labels = ring_labels(text)
    molecule = Chem.MolFromSmiles(text)
    cuts = [
        molecule.GetBondBetweenAtoms(*match[0]).GetIdx()
        for match in BRICS.FindBRICSBonds(molecule)
    ]
    if cuts:
        molecule = Chem.FragmentOnBonds(
            molecule,
            cuts,
            dummyLabels=[(index + 1, index + 1) for index in range(len(cuts))],
        )
    fragments = list(Chem.GetMolFrags(molecule, asMols=True))
    if random is None:
        fragments.sort(key=lambda item: item.GetNumAtoms(), reverse=True)
    else:
        fragments = [fragments[index] for index in random.permutation(len(fragments))]
    parts = []
    for fragment in fragments:
        rooted = next(
            atom.GetIdx() for atom in fragment.GetAtoms() if atom.GetAtomicNum() != 0
        )
        parts.append(Chem.MolToSmiles(fragment, canonical=True, rootedAtAtom=rooted))
    scaffold = ".".join(parts)
    labels = ring_labels(scaffold) + labels
    number = max(labels, default=0) + 1
    for attachment in sorted(set(ATTACHMENT.findall(scaffold))):
        scaffold = scaffold.replace(attachment, ring_label(number))
        number += 1
    scaffold = BARE_ATTACHMENT.sub(r"\g<1>", scaffold)
    return BONDED_ATTACHMENT.sub(r"\g<1>\g<2>", scaffold)


def close_open_rings(text: str) -> str:
    counts = Counter(ring_labels(text))
    missing = [
        f"[*:{label}]{ring_label(label)}"
        for label, count in counts.items()
        if count % 2 != 0
    ]
    return ".".join([text, *missing])


def decode(text: str) -> Chem.Mol | None:
    molecule = Chem.MolFromSmiles(close_open_rings(text))
    if molecule is None:
        return None
    if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
        molecule = Chem.ReplaceSubstructs(molecule, OPEN_DUMMY, CARBON, True)[0]
        molecule = Chem.ReplaceSubstructs(molecule, DUMMY, HYDROGEN, True)[0]
        try:
            molecule = Chem.RemoveHs(molecule)
        except Chem.MolSanitizeException:
            return None
    return molecule
