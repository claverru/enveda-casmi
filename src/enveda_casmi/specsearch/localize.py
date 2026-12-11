import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
BERN_EPS = 1e-5


def bernoulli_log_odds(pred_fp: np.ndarray) -> np.ndarray:
    p = np.clip(pred_fp.astype(np.float64), BERN_EPS, 1.0 - BERN_EPS)
    return np.log(p) - np.log(1.0 - p)


def r12_atom_blame(mol: Chem.Mol, pred_fp: np.ndarray) -> list[float]:
    n_at = mol.GetNumAtoms()
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    _ = MORGAN_GEN.GetFingerprint(mol, additionalOutput=ao)
    br = np.zeros(n_at, dtype=np.float64)
    bc = np.zeros(n_at, dtype=np.float64)
    for bit, envs in ao.GetBitInfoMap().items():
        err = 1.0 - float(pred_fp[bit])
        for center, rad in envs:
            if rad == 0:
                continue
            atoms_in = {center}
            for bidx in Chem.FindAtomEnvironmentOfRadiusN(mol, rad, center):
                bo = mol.GetBondWithIdx(bidx)
                atoms_in.add(bo.GetBeginAtomIdx())
                atoms_in.add(bo.GetEndAtomIdx())
            for a in atoms_in:
                br[a] += err
                bc[a] += 1.0
    return (br / np.maximum(bc, 1.0)).tolist()


def score_mol_fp(
    mol: Chem.Mol,
    pred_fp: np.ndarray,
    pnorm: float,
    log_odds: np.ndarray,
) -> tuple[float, float]:
    fp = MORGAN_GEN.GetFingerprint(mol)
    on = np.fromiter(fp.GetOnBits(), dtype=np.int64)
    if len(on) == 0:
        return 0.0, -1e9
    cos = float(pred_fp[on].sum()) / (pnorm * float(np.sqrt(len(on))))
    bern = float(log_odds[on].sum())
    return cos, bern
