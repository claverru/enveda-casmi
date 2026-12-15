import ctypes
import math
import threading

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from enveda_casmi.rl.env import GraphState, _load_lib
from enveda_casmi.rl.motifs import MOTIF_FP_MAT, NUM_MOTIFS

FP_BITS = 4096
FP_MISS_K = 64
FP_ATOM_DIM = 7
FP_EDGE_DIM = 3
FP_GLOBAL_DIM = 3
FP_MOTIF_DIM = 2
FP_MISS_MIN_P = 0.15
FP_EPS = 1e-4
FP_INVALID_BERN = -1000.0

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
_FP_TLS = threading.local()


def _get_morgan_gen():
    gen = getattr(_FP_TLS, "gen", None)
    if gen is None:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
        _FP_TLS.gen = gen
    return gen


def perturb_fp_probs(
    probs: np.ndarray,
    rng: np.random.Generator,
    noise_prob: float = 0.75,
    logit_std: float = 0.35,
    ood_prob: float = 0.25,
) -> np.ndarray:
    u = float(rng.random())
    if u >= noise_prob:
        return probs
    p = np.clip(probs.astype(np.float32), FP_EPS, 1.0 - FP_EPS)
    logits = np.log(p / (1.0 - p))
    if u < ood_prob:
        temp = float(rng.uniform(0.45, 0.78))
        logits = logits * temp + rng.normal(0.0, logit_std * 1.4, size=logits.shape).astype(
            np.float32
        )
        hi = np.flatnonzero(p > 0.5)
        if len(hi) > 0:
            drop_k = round(len(hi) * float(rng.uniform(0.20, 0.45)))
            if drop_k > 0:
                drop_idx = rng.choice(hi, size=min(drop_k, len(hi)), replace=False)
                logits[drop_idx] = rng.uniform(-3.0, -1.1, size=len(drop_idx)).astype(
                    np.float32
                )
        lo_i = np.flatnonzero(p < 0.2)
        if len(lo_i) > 0:
            add_k = int(rng.integers(8, 28))
            add_idx = rng.choice(lo_i, size=min(add_k, len(lo_i)), replace=False)
            logits[add_idx] = rng.uniform(0.4, 2.2, size=len(add_idx)).astype(np.float32)
    else:
        logits += rng.normal(0.0, logit_std, size=logits.shape).astype(np.float32)
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))).astype(np.float32)


def compute_fp_features(
    state: GraphState,
    pred_fp: np.ndarray | None,
    mol: Chem.Mol | None = None,
) -> dict[str, np.ndarray | bool]:
    n = state.n
    m = state.m
    if pred_fp is None:
        return {
            "fp_valid": False,
            "fp_atom": np.zeros((n, FP_ATOM_DIM), dtype=np.float32),
            "fp_edge": np.zeros((m, FP_EDGE_DIM), dtype=np.float32),
            "fp_miss_bits": np.zeros(FP_MISS_K, dtype=np.int64),
            "fp_miss_probs": np.zeros(FP_MISS_K, dtype=np.float32),
            "fp_miss_valid": np.zeros(FP_MISS_K, dtype=bool),
            "fp_global": np.zeros(FP_GLOBAL_DIM, dtype=np.float32),
            "fp_motif": np.zeros((NUM_MOTIFS, FP_MOTIF_DIM), dtype=np.float32),
            "fp_bern": 0.0,
        }
    if mol is None:
        mol = state.to_rdkit_mol()
    if mol is None or mol.GetNumAtoms() != n:
        return {
            "fp_valid": False,
            "fp_atom": np.zeros((n, FP_ATOM_DIM), dtype=np.float32),
            "fp_edge": np.zeros((m, FP_EDGE_DIM), dtype=np.float32),
            "fp_miss_bits": np.zeros(FP_MISS_K, dtype=np.int64),
            "fp_miss_probs": np.zeros(FP_MISS_K, dtype=np.float32),
            "fp_miss_valid": np.zeros(FP_MISS_K, dtype=bool),
            "fp_global": np.zeros(FP_GLOBAL_DIM, dtype=np.float32),
            "fp_motif": np.zeros((NUM_MOTIFS, FP_MOTIF_DIM), dtype=np.float32),
            "fp_bern": FP_INVALID_BERN,
        }

    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    fp = _get_morgan_gen().GetFingerprint(mol, additionalOutput=ao)
    bmap = ao.GetBitInfoMap()
    on_bits = np.fromiter(fp.GetOnBits(), dtype=np.int64)
    n_on = len(on_bits)

    p = np.asarray(pred_fp, dtype=np.float32)
    on_p = np.clip(p[on_bits], FP_EPS, 1.0 - FP_EPS) if n_on else np.zeros(0, np.float32)
    on_lo = (
        (np.log(on_p) - np.log(1.0 - on_p)) if n_on else np.zeros(0, np.float32)
    )
    bit_to_pl = {
        int(b): (float(pb), float(lo))
        for b, pb, lo in zip(on_bits.tolist(), on_p.tolist(), on_lo.tolist(), strict=True)
    }

    centers: list[int] = []
    rads: list[int] = []
    pbs: list[float] = []
    los: list[float] = []
    for bit, envs in bmap.items():
        pl = bit_to_pl.get(bit)
        if pl is None:
            continue
        pb, lo = pl
        for center, rad in envs:
            centers.append(center)
            rads.append(rad)
            pbs.append(pb)
            los.append(lo)

    atom_fp = np.zeros((n, FP_ATOM_DIM), dtype=np.float32)
    edge_fp = np.zeros((m, FP_EDGE_DIM), dtype=np.float32)
    lib = _load_lib()
    eu_c = np.ascontiguousarray(state.edge_u, dtype=np.int16)
    ev_c = np.ascontiguousarray(state.edge_v, dtype=np.int16)
    c_arr = np.asarray(centers, dtype=np.int32)
    r_arr = np.asarray(rads, dtype=np.int32)
    pb_arr = np.asarray(pbs, dtype=np.float32)
    lo_arr = np.asarray(los, dtype=np.float32)
    i16p = ctypes.POINTER(ctypes.c_int16)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.fp_aggregate_c(
        n,
        m,
        eu_c.ctypes.data_as(i16p),
        ev_c.ctypes.data_as(i16p),
        len(c_arr),
        c_arr.ctypes.data_as(i32p),
        r_arr.ctypes.data_as(i32p),
        pb_arr.ctypes.data_as(f32p),
        lo_arr.ctypes.data_as(f32p),
        atom_fp.ctypes.data_as(f32p),
        edge_fp.ctypes.data_as(f32p),
    )

    cand_p = p.copy()
    if n_on:
        cand_p[on_bits] = 0.0
    top_k_idx = np.argpartition(cand_p, -FP_MISS_K)[-FP_MISS_K:]
    top_k_probs = cand_p[top_k_idx]
    order = np.argsort(-top_k_probs)
    miss_bits = top_k_idx[order].astype(np.int64)
    miss_probs = top_k_probs[order].astype(np.float32)
    miss_valid = miss_probs > FP_MISS_MIN_P
    miss_bits = np.where(miss_valid, miss_bits, 0)
    miss_probs = np.where(miss_valid, miss_probs, 0.0)

    p_norm = float(np.linalg.norm(p)) + 1e-8
    if n_on > 0:
        cos_sim = float(p[on_bits].sum()) / (p_norm * math.sqrt(n_on))
        fp_bern = float(on_lo.sum())
        bern_mean = float(np.clip((fp_bern / n_on) / 5.0, -3.0, 3.0))
    else:
        cos_sim = 0.0
        fp_bern = FP_INVALID_BERN
        bern_mean = -2.0
    high_mask = p > 0.5
    n_high = int(high_mask.sum())
    if n_high > 0 and n_on > 0:
        recall_high = float(high_mask[on_bits].sum()) / float(n_high)
    else:
        recall_high = 0.0
    fp_global = np.array([cos_sim, bern_mean, recall_high], dtype=np.float32)
    p_clip = np.clip(p, FP_EPS, 1.0 - FP_EPS)
    all_lo = np.clip(np.log(p_clip / (1.0 - p_clip)), -8.0, 8.0).astype(np.float32)
    all_lo_miss = all_lo.copy()
    all_lo_on = np.zeros_like(all_lo)
    if n_on:
        all_lo_miss[on_bits] = 0.0
        all_lo_on[on_bits] = all_lo[on_bits]
    fp_motif = np.empty((NUM_MOTIFS, FP_MOTIF_DIM), dtype=np.float32)
    fp_motif[:, 0] = (MOTIF_FP_MAT @ all_lo_miss) * 0.2
    fp_motif[:, 1] = (MOTIF_FP_MAT @ all_lo_on) * 0.2

    return {
        "fp_valid": True,
        "fp_atom": atom_fp,
        "fp_edge": edge_fp,
        "fp_miss_bits": miss_bits,
        "fp_miss_probs": miss_probs,
        "fp_miss_valid": miss_valid,
        "fp_global": fp_global,
        "fp_motif": fp_motif,
        "fp_bern": fp_bern,
    }
