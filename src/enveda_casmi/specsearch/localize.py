import math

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
    adj: list[list[int]] = [[] for _ in range(n_at)]
    for bo in mol.GetBonds():
        u = bo.GetBeginAtomIdx()
        v = bo.GetEndAtomIdx()
        adj[u].append(v)
        adj[v].append(u)
    br = [0.0] * n_at
    bc = [0] * n_at
    fp_list = pred_fp.tolist()
    for bit, envs in ao.GetBitInfoMap().items():
        err = 1.0 - fp_list[bit]
        for center, rad in envs:
            if rad == 0:
                continue
            atoms_in = {center}
            n1 = adj[center]
            atoms_in.update(n1)
            if rad >= 2:
                for nb in n1:
                    atoms_in.update(adj[nb])
            for a in atoms_in:
                br[a] += err
                bc[a] += 1
    return [br[i] / bc[i] if bc[i] > 0 else 0.0 for i in range(n_at)]


def score_mol_fp(
    mol: Chem.Mol,
    pred_fp: np.ndarray | list[float],
    pnorm: float,
    log_odds: np.ndarray | list[float],
) -> tuple[float, float]:
    fp = MORGAN_GEN.GetFingerprint(mol)
    on = fp.GetOnBits()
    n_on = len(on)
    if n_on == 0:
        return 0.0, -1e9
    if isinstance(pred_fp, list) or isinstance(log_odds, list):
        cos_s = 0.0
        bern_s = 0.0
        for b in on:
            cos_s += pred_fp[b]
            bern_s += log_odds[b]
        return float(cos_s) / (pnorm * math.sqrt(n_on)), float(bern_s)
    on_arr = np.fromiter(on, dtype=np.int64, count=n_on)
    cos = float(pred_fp[on_arr].sum()) / (pnorm * math.sqrt(n_on))
    bern = float(log_odds[on_arr].sum())
    return cos, bern
