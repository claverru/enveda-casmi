from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from enveda_casmi.chemistry import ELEMENT_IDS

MOTIF_SPECS: tuple[tuple[str, str], ...] = (
    ("OMe", "[*]OC"),
    ("COOH", "[*]C(=O)O"),
    ("CH2OH", "[*]CO"),
    ("Et", "[*]CC"),
    ("Pr", "[*]CCC"),
    ("iPr", "[*]C(C)C"),
    ("Ac", "[*]C(=O)C"),
    ("OAc", "[*]OC(=O)C"),
    ("COOMe", "[*]C(=O)OC"),
    ("CHO", "[*]C=O"),
    ("Prenyl", "[*]CC=C(C)C"),
    ("Ph", "[*]c1ccccc1"),
    ("pOHPh", "[*]c1ccc(O)cc1"),
    ("Bz", "[*]C(=O)c1ccccc1"),
    ("Hex", "[*]C1OC(CO)C(O)C(O)C1O"),
    ("OHex", "[*]OC1OC(CO)C(O)C(O)C1O"),
    ("ODeoxyHex", "[*]OC1OC(C)C(O)C(O)C1O"),
    ("OPent", "[*]OC1OCC(O)C(O)C1O"),
    ("OGlcA", "[*]OC1OC(C(=O)O)C(O)C(O)C1O"),
    ("DeoxyHex", "[*]C1OC(C)C(O)C(O)C1O"),
    ("Pent", "[*]C1OCC(O)C(O)C1O"),
    ("GlcA", "[*]C1OC(C(=O)O)C(O)C(O)C1O"),
    ("OBz", "[*]OC(=O)c1ccccc1"),
    ("Galloyl", "[*]C(=O)c1cc(O)c(O)c(O)c1"),
    ("OGalloyl", "[*]OC(=O)c1cc(O)c(O)c(O)c1"),
    ("Coumaroyl", "[*]C(=O)C=Cc1ccc(O)cc1"),
    ("Caffeoyl", "[*]C(=O)C=Cc1ccc(O)c(O)c1"),
    ("Feruloyl", "[*]C(=O)C=Cc1ccc(O)c(OC)c1"),
    ("Geranyl", "[*]CC=C(C)CCC=C(C)C"),
    ("OEt", "[*]OCC"),
    ("NMe2", "[*]N(C)C"),
    ("NHAc", "[*]NC(=O)C"),
)

NUM_MOTIFS = len(MOTIF_SPECS)
MAX_MOTIF_N = 16
V0_HEAVY = (4, 3, 2, 1, 3, 2, 1, 1, 1)


@dataclass(frozen=True)
class MotifDef:
    mid: int
    name: str
    atoms: np.ndarray
    bonds: np.ndarray
    hydrogens_attached: np.ndarray
    f_heavy: np.ndarray
    ihd: int


def _build_motifs() -> tuple[MotifDef, ...]:
    out: list[MotifDef] = []
    for mid, (name, smi) in enumerate(MOTIF_SPECS):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"invalid motif smiles: {name}")
        Chem.Kekulize(mol, clearAromaticFlags=True)
        dummy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummy) != 1:
            raise ValueError(f"motif must have 1 attachment point: {name}")
        d_idx = dummy[0]
        nbrs = [b.GetOtherAtomIdx(d_idx) for b in mol.GetAtomWithIdx(d_idx).GetBonds()]
        if len(nbrs) != 1:
            raise ValueError(f"motif dummy must have deg 1: {name}")
        root = nbrs[0]
        order = [root] + [
            i for i in range(mol.GetNumAtoms()) if i != d_idx and i != root
        ]
        remap = {old: new for new, old in enumerate(order)}
        k = len(order)
        atoms = np.array(
            [ELEMENT_IDS[mol.GetAtomWithIdx(old).GetSymbol()] for old in order],
            dtype=np.uint8,
        )
        bonds = np.zeros((k, k), dtype=np.uint8)
        bsum_tot = 0
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if u == d_idx or v == d_idx:
                continue
            bo = round(b.GetBondTypeAsDouble())
            ru, rv = remap[u], remap[v]
            bonds[ru, rv] = bo
            bonds[rv, ru] = bo
            bsum_tot += bo
        bsum_atom = bonds.sum(axis=1).astype(np.int32)
        bsum_atom[0] += 1
        h_att = np.array(
            [V0_HEAVY[int(atoms[i])] - int(bsum_atom[i]) for i in range(k)],
            dtype=np.int8,
        )
        if np.any(h_att < 0):
            raise ValueError(f"negative H in motif: {name}")
        f_heavy = np.bincount(atoms, minlength=9).astype(np.int16)
        ihd = int(bsum_tot + 1 - k)
        out.append(
            MotifDef(
                mid=mid,
                name=name,
                atoms=atoms,
                bonds=bonds,
                hydrogens_attached=h_att,
                f_heavy=f_heavy,
                ihd=ihd,
            )
        )
    return tuple(out)


MOTIFS: tuple[MotifDef, ...] = _build_motifs()
MOTIF_N = np.ascontiguousarray([len(m.atoms) for m in MOTIFS], dtype=np.int16)
MOTIF_IHD = np.ascontiguousarray([m.ihd for m in MOTIFS], dtype=np.int16)
MOTIF_ROOT_ELEM = np.ascontiguousarray([int(m.atoms[0]) for m in MOTIFS], dtype=np.uint8)
MOTIF_F_HEAVY = np.ascontiguousarray(
    np.stack([m.f_heavy for m in MOTIFS], axis=0), dtype=np.int16
)


def _build_motif_fp_bits(fp_size: int = 4096) -> tuple[np.ndarray, ...]:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fp_size)
    out: list[np.ndarray] = []
    for _, smi in MOTIF_SPECS:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        rw = Chem.RWMol(mol)
        d_idx = next(a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0)
        rw.GetAtomWithIdx(d_idx).SetAtomicNum(6)
        capped = rw.GetMol()
        Chem.SanitizeMol(capped)
        ao = rdFingerprintGenerator.AdditionalOutput()
        ao.AllocateBitInfoMap()
        gen.GetFingerprint(capped, additionalOutput=ao)
        bmap = ao.GetBitInfoMap()
        kept = [
            int(bit)
            for bit, envs in bmap.items()
            if any(center != d_idx for center, _ in envs)
        ]
        out.append(np.asarray(sorted(set(kept)), dtype=np.int64))
    return tuple(out)


MOTIF_FP_BITS: tuple[np.ndarray, ...] = _build_motif_fp_bits()
MOTIF_FP_MAT = np.zeros((NUM_MOTIFS, 4096), dtype=np.float32)
for _m_i, _bits in enumerate(MOTIF_FP_BITS):
    if len(_bits) > 0:
        MOTIF_FP_MAT[_m_i, _bits] = 1.0 / float(len(_bits))
