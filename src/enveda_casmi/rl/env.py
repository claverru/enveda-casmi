import ctypes
import hashlib
import os
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from enveda_casmi.chemistry import (
    canonical_tautomer,
    graph_of,
    molecule_from_graph,
    molecule_key,
)
from enveda_casmi.ranking.cleavage import (
    FRAGMENTS,
    GRAPH,
    GRAPH_SCALARS,
    HEAVY_MASSES,
    HYDROGEN,
    MIN_ATOMS,
    Cleavage,
    Graph,
)
from enveda_casmi.rl.motifs import (
    MOTIF_F_HEAVY,
    MOTIF_IHD,
    MOTIF_N,
    MOTIF_ROOT_ELEM,
    MOTIFS,
    NUM_MOTIFS,
    V0_HEAVY,
)

RDLogger.DisableLog("rdApp.*")

MAX_N = 80
MAX_E = 240
BRANCH_STOP = 0
BRANCH_TRANSFER = 1
BRANCH_SWITCH = 2
BRANCH_HYPER = 3
BRANCH_UNIT = 4
BRANCH_WAVESWAP = 5
BRANCH_XFORM = 6
NUM_BRANCHES = 7

HYP_VAL_INC = 0
HYP_VAL_DEC = 1
HYP_OX_INSERT = 2
HYP_RED_EXTRUDE = 3

UNIT_SLIDE = 0
UNIT_INSERT = 1
UNIT_EXTRUDE = 2

WS_ATOM_SWAP = 0
WS_CONJ_SHIFT = 1
WS_DBL_TRANSFER = 2

XF_ADD_LEAF = 0
XF_ADD_INSERT = 1
XF_DEL_LEAF = 2
XF_DEL_CONTRACT = 3
XF_MUTATE = 4
XF_BOND_INC = 5
XF_BOND_DEC = 6
XF_ADD_MOTIF = 7
XF_DEL_MOTIF = 8
NUM_XF_SUBS = 9
XFORM_GLOBAL_DIM = 14
XFORM_MS2_ATOM_DIM = 5

_LIB: ctypes.CDLL | None = None
_MOTIF_HASHES: np.ndarray | None = None
_PAIR_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_TLS = threading.local()
_V0_ARR = np.asarray(V0_HEAVY, dtype=np.int32)
_V0_M2 = _V0_ARR - 2


def _get_analyze_bufs():
    bufs = getattr(_TLS, "analyze", None)
    if bufs is None:
        max_pairs = MAX_N * (MAX_N - 1) // 2
        bufs = (
            np.empty(MAX_E, dtype=np.int16),
            np.empty(MAX_E, dtype=np.int16),
            np.empty(MAX_E, dtype=np.uint8),
            np.empty(MAX_E, dtype=np.uint8),
            np.empty(MAX_E, dtype=np.uint64),
            np.empty(MAX_E, dtype=np.uint64),
            np.empty(MAX_E, dtype=np.uint8),
            np.empty(MAX_E * max_pairs, dtype=np.uint8),
            np.empty((16384, 6), dtype=np.int16),
            np.empty((2048, 4), dtype=np.int16),
            np.empty((8192, 6), dtype=np.int16),
            np.empty((8192, 12), dtype=np.int16),
            np.empty((16384, 5), dtype=np.int16),
            np.empty(7, dtype=np.int32),
        )
        _TLS.analyze = bufs
    return bufs


def _get_cleave_bufs():
    bufs = getattr(_TLS, "cleave", None)
    if bufs is None:
        max_frags = 8192
        bufs = (
            np.empty(MAX_E, dtype=np.uint8),
            np.empty(max_frags * MAX_N, dtype=np.uint8),
            np.empty(max_frags, dtype=np.float64),
            np.empty(max_frags, dtype=np.int8),
            np.empty((max_frags, 2), dtype=np.int16),
            np.empty(max_frags, dtype=np.int16),
            np.empty(max_frags * 5, dtype=np.float64),
            np.empty(max_frags * 5, dtype=np.int32),
            np.empty(max_frags * 5, dtype=np.int8),
            np.empty((FRAGMENTS, 2, 2), dtype=np.int64),
            np.empty((FRAGMENTS, GRAPH_SCALARS), dtype=np.float32),
        )
        _TLS.cleave = bufs
    return bufs


def _load_lib() -> ctypes.CDLL:
    global _LIB, _MOTIF_HASHES
    if _LIB is not None:
        return _LIB
    here = Path(__file__).resolve().parent
    src = here / "_ops.c"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    tmp_dir = Path(tempfile.gettempdir())
    so = tmp_dir / f"_enveda_rl_ops_{digest}.so"
    if not so.exists():
        tmp = tmp_dir / f"_ops.{os.getpid()}.tmp.so"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i8p = ctypes.POINTER(ctypes.c_int8)
    i16p = ctypes.POINTER(ctypes.c_int16)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    i32p = ctypes.POINTER(ctypes.c_int)
    i64p = ctypes.POINTER(ctypes.c_int64)
    f32p = ctypes.POINTER(ctypes.c_float)
    f64p = ctypes.POINTER(ctypes.c_double)
    lib.compute_hydrogens_c.argtypes = [ctypes.c_int, u8p, u8p, i8p, i8p]
    lib.compute_hydrogens_c.restype = ctypes.c_int
    lib.wl_kekule_invariant_c.argtypes = [
        ctypes.c_int,
        u8p,
        u8p,
        i8p,
        u64p,
        u64p,
    ]
    lib.wl_kekule_invariant_c.restype = ctypes.c_uint64
    lib.rooted_wl_hash_c.argtypes = [
        ctypes.c_int,
        u8p,
        u8p,
        i8p,
        ctypes.c_int,
    ]
    lib.rooted_wl_hash_c.restype = ctypes.c_uint64
    lib.wl2_jaccard_c.argtypes = [ctypes.c_int, u64p, ctypes.c_int, u64p]
    lib.wl2_jaccard_c.restype = ctypes.c_double
    lib.analyze_and_enumerate_c.argtypes = [
        ctypes.c_int,
        u8p,
        u8p,
        i8p,
        i16p,
        i16p,
        u8p,
        u8p,
        u64p,
        u64p,
        u8p,
        u8p,
        u8p,
        i16p,
        ctypes.c_int,
        i16p,
        ctypes.c_int,
        i16p,
        ctypes.c_int,
        i16p,
        ctypes.c_int,
        ctypes.c_int,
        i16p,
        ctypes.c_int,
        ctypes.c_int,
        i16p,
        i16p,
        u8p,
        i16p,
        u64p,
        i16p,
        ctypes.c_int,
        i32p,
    ]
    lib.analyze_and_enumerate_c.restype = ctypes.c_int
    lib.cleave_c.argtypes = [
        ctypes.c_int,
        u8p,
        i8p,
        ctypes.c_int,
        i16p,
        i16p,
        u8p,
        f64p,
        ctypes.c_double,
        ctypes.c_int,
        u8p,
        u8p,
        f64p,
        i8p,
        i16p,
        i16p,
        f64p,
        i32p,
        i8p,
        i64p,
        f32p,
    ]
    lib.cleave_c.restype = ctypes.c_int
    lib.fp_aggregate_c.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        i16p,
        i16p,
        ctypes.c_int,
        i32p,
        i32p,
        f32p,
        f32p,
        f32p,
        f32p,
    ]
    lib.fp_aggregate_c.restype = None
    hashes = np.empty(NUM_MOTIFS, dtype=np.uint64)
    for m in MOTIFS:
        ma = np.ascontiguousarray(m.atoms, dtype=np.uint8)
        mb = np.ascontiguousarray(m.bonds, dtype=np.uint8)
        mh = np.ascontiguousarray(m.hydrogens_attached, dtype=np.int8)
        hashes[m.mid] = lib.rooted_wl_hash_c(
            len(ma),
            ma.ctypes.data_as(u8p),
            mb.ctypes.data_as(u8p),
            mh.ctypes.data_as(i8p),
            0,
        )
    _MOTIF_HASHES = hashes
    _LIB = lib
    return lib


def pair_tables(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cached = _PAIR_CACHE.get(n)
    if cached is not None:
        return cached
    xs, ys = np.triu_indices(n, 1)
    xs = xs.astype(np.int16)
    ys = ys.astype(np.int16)
    lut = np.full((n, n), -1, dtype=np.int32)
    idx = np.arange(len(xs), dtype=np.int32)
    lut[xs, ys] = idx
    lut[ys, xs] = idx
    res = (xs, ys, lut)
    _PAIR_CACHE[n] = res
    return res


def canon_pair(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def canon_pairs(pairs: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(canon_pair(a, b) for a, b in pairs))


def compute_formula_invariants(
    atoms: np.ndarray, total_h: int
) -> tuple[np.ndarray, int]:
    f_heavy = np.bincount(atoms, minlength=9).astype(np.int16)
    ihd_eff = (2 + int(np.dot(_V0_M2, f_heavy.astype(np.int32))) - int(total_h)) // 2
    return f_heavy, ihd_eff


def target_formula_to_invariants(f_vec_10: np.ndarray) -> tuple[np.ndarray, int]:
    th = int(f_vec_10[0])
    fh = np.asarray(f_vec_10[1:10], dtype=np.int16)
    ihd_eff = (2 + int(np.dot(_V0_M2, fh.astype(np.int32))) - th) // 2
    return fh, ihd_eff


def formula_target_h(f_heavy: np.ndarray, ihd_eff: int) -> int:
    return 2 + int(np.dot(_V0_M2, f_heavy.astype(np.int32))) - 2 * int(ihd_eff)


def formula_delta_mass(state: "GraphState") -> float:
    if state.is_exact_formula:
        return 0.0
    target_h = formula_target_h(state.target_f_heavy, state.target_ihd_eff)
    dh = target_h - state.total_h
    return float(
        np.dot(state.df_heavy.astype(np.float64), HEAVY_MASSES)
        + float(dh) * float(HYDROGEN)
    )


def formula_residual_vec(
    df_heavy: np.ndarray,
    dihd: int,
    is_exact_formula: bool,
    exp_int_unsh: float = 0.0,
    exp_int_dm_sh: float = 0.0,
    exp_int_sub_sh: float = 0.0,
) -> np.ndarray:
    out = np.zeros(XFORM_GLOBAL_DIM, dtype=np.float32)
    out[:9] = np.clip(df_heavy.astype(np.float32) * 0.25, -4.0, 4.0)
    out[9] = float(np.clip(float(dihd) * 0.25, -4.0, 4.0))
    out[10] = 1.0 if is_exact_formula else 0.0
    out[11] = float(exp_int_unsh)
    out[12] = float(exp_int_dm_sh)
    out[13] = float(exp_int_sub_sh)
    return out


@dataclass(frozen=True)
class Action:
    branch: int
    sub: int
    dec: tuple[tuple[int, int], ...]
    inc: tuple[tuple[int, int], ...]
    center: int = -1
    arg1: int = -1
    arg2: int = -1

    def inverse(self) -> "Action":
        if self.branch == BRANCH_STOP:
            return STOP_ACTION
        if self.branch == BRANCH_TRANSFER:
            return Action(BRANCH_TRANSFER, 0, self.inc, self.dec)
        if self.branch == BRANCH_SWITCH:
            return Action(BRANCH_SWITCH, 0, self.inc, self.dec)
        if self.branch == BRANCH_HYPER:
            inv_sub = {
                HYP_VAL_INC: HYP_VAL_DEC,
                HYP_VAL_DEC: HYP_VAL_INC,
                HYP_OX_INSERT: HYP_RED_EXTRUDE,
                HYP_RED_EXTRUDE: HYP_OX_INSERT,
            }[self.sub]
            return Action(BRANCH_HYPER, inv_sub, self.inc, self.dec, self.center)
        if self.branch == BRANCH_UNIT:
            if self.sub == UNIT_SLIDE:
                return Action(BRANCH_UNIT, UNIT_SLIDE, self.inc, self.dec, self.center)
            inv_sub = UNIT_EXTRUDE if self.sub == UNIT_INSERT else UNIT_INSERT
            return Action(BRANCH_UNIT, inv_sub, self.inc, self.dec, self.center)
        if self.branch == BRANCH_WAVESWAP:
            if self.sub == WS_ATOM_SWAP:
                return self
            if self.sub == WS_CONJ_SHIFT:
                return Action(
                    BRANCH_WAVESWAP,
                    WS_CONJ_SHIFT,
                    self.inc,
                    self.dec,
                    self.arg1,
                    self.center,
                    -1,
                )
            return Action(
                BRANCH_WAVESWAP,
                WS_DBL_TRANSFER,
                self.inc,
                self.dec,
                self.center,
                self.arg2,
                self.arg1,
            )
        if self.branch == BRANCH_XFORM:
            if self.sub == XF_MUTATE:
                return Action(
                    BRANCH_XFORM, XF_MUTATE, (), (), self.center, self.arg2, self.arg1
                )
            if self.sub == XF_BOND_INC:
                return Action(BRANCH_XFORM, XF_BOND_DEC, self.inc, ())
            if self.sub == XF_BOND_DEC:
                return Action(BRANCH_XFORM, XF_BOND_INC, (), self.dec)
        raise ValueError(f"size-changing action inverse requires state: {self}")

    def mutated_atoms(self) -> frozenset[int]:
        out: set[int] = set()
        for a, b in self.dec:
            out.add(a)
            out.add(b)
        for a, b in self.inc:
            out.add(a)
            out.add(b)
        if self.center >= 0:
            out.add(self.center)
        if self.branch == BRANCH_WAVESWAP:
            if self.sub in (WS_ATOM_SWAP, WS_CONJ_SHIFT) and self.arg1 >= 0:
                out.add(self.arg1)
            elif self.sub == WS_DBL_TRANSFER:
                if self.arg1 >= 0:
                    out.add(self.arg1)
                if self.arg2 >= 0:
                    out.add(self.arg2)
        elif (
            self.branch == BRANCH_XFORM
            and self.sub == XF_DEL_MOTIF
            and self.arg2 >= 0
        ):
            out.add(self.arg2)
        return frozenset(out)

    def permute(self, inv_perm: np.ndarray) -> "Action":
        if self.branch == BRANCH_STOP:
            return STOP_ACTION
        dec = canon_pairs(
            tuple((int(inv_perm[a]), int(inv_perm[b])) for a, b in self.dec)
        )
        inc = canon_pairs(
            tuple((int(inv_perm[a]), int(inv_perm[b])) for a, b in self.inc)
        )
        center = int(inv_perm[self.center]) if self.center >= 0 else -1
        if self.branch == BRANCH_WAVESWAP:
            if self.sub == WS_ATOM_SWAP:
                nu, nv = canon_pair(int(inv_perm[self.center]), int(inv_perm[self.arg1]))
                return Action(BRANCH_WAVESWAP, WS_ATOM_SWAP, (), (), nu, nv, -1)
            if self.sub == WS_CONJ_SHIFT:
                return Action(
                    BRANCH_WAVESWAP,
                    WS_CONJ_SHIFT,
                    dec,
                    inc,
                    center,
                    int(inv_perm[self.arg1]),
                    -1,
                )
            return Action(
                BRANCH_WAVESWAP,
                WS_DBL_TRANSFER,
                dec,
                inc,
                center,
                int(inv_perm[self.arg1]),
                int(inv_perm[self.arg2]),
            )
        if self.branch == BRANCH_XFORM:
            if self.sub == XF_DEL_MOTIF:
                return Action(
                    BRANCH_XFORM,
                    XF_DEL_MOTIF,
                    dec,
                    inc,
                    center,
                    self.arg1,
                    int(inv_perm[self.arg2]),
                )
            return Action(
                BRANCH_XFORM, self.sub, dec, inc, center, self.arg1, self.arg2
            )
        return Action(self.branch, self.sub, dec, inc, center, self.arg1, self.arg2)


STOP_ACTION = Action(BRANCH_STOP, 0, (), (), -1, -1, -1)


def pack_action(act: Action) -> np.ndarray:
    row = np.full(23, -1, dtype=np.int16)
    row[0] = act.branch
    row[1] = act.sub
    row[2] = act.center
    row[3] = act.arg1
    row[4] = act.arg2
    row[5] = len(act.dec)
    row[6] = len(act.inc)
    for i, (a, b) in enumerate(act.dec[:4]):
        row[7 + 2 * i] = a
        row[8 + 2 * i] = b
    for i, (a, b) in enumerate(act.inc[:4]):
        row[15 + 2 * i] = a
        row[16 + 2 * i] = b
    return row


def unpack_action(row: np.ndarray) -> Action:
    vals = [int(x) for x in row.tolist()]
    br = vals[0]
    if br == BRANCH_STOP:
        return STOP_ACTION
    n_dec = vals[5]
    n_inc = vals[6]
    dec = tuple((vals[7 + 2 * i], vals[8 + 2 * i]) for i in range(n_dec))
    inc = tuple((vals[15 + 2 * i], vals[16 + 2 * i]) for i in range(n_inc))
    return Action(br, vals[1], dec, inc, vals[2], vals[3], vals[4])


def compute_hydrogens(
    atoms: np.ndarray, bonds: np.ndarray
) -> tuple[int, np.ndarray] | None:
    lib = _load_lib()
    n = len(atoms)
    a_c = np.ascontiguousarray(atoms, dtype=np.uint8)
    b_c = np.ascontiguousarray(bonds, dtype=np.uint8)
    h_out = np.empty(n, dtype=np.int8)
    total = lib.compute_hydrogens_c(
        n,
        a_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        None,
    )
    if total < 0:
        return None
    return int(total), h_out


def wl_kekule_invariant(
    atoms: np.ndarray, bonds: np.ndarray, hydrogens: np.ndarray
) -> tuple[int, np.ndarray, np.ndarray]:
    lib = _load_lib()
    n = len(atoms)
    a_c = np.ascontiguousarray(atoms, dtype=np.uint8)
    b_c = np.ascontiguousarray(bonds, dtype=np.uint8)
    h_c = np.ascontiguousarray(hydrogens, dtype=np.int8)
    wl2 = np.empty(n, dtype=np.uint64)
    wl3 = np.empty(n, dtype=np.uint64)
    gh = lib.wl_kekule_invariant_c(
        n,
        a_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        wl2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        wl3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    return int(gh), wl2, wl3


def wl2_jaccard(wl2_a: np.ndarray, wl2_b: np.ndarray) -> float:
    lib = _load_lib()
    a_c = np.ascontiguousarray(wl2_a, dtype=np.uint64)
    b_c = np.ascontiguousarray(wl2_b, dtype=np.uint64)
    return float(
        lib.wl2_jaccard_c(
            len(a_c),
            a_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            len(b_c),
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
    )


def apply_action_bonds(bonds: np.ndarray, action: Action) -> np.ndarray:
    out = bonds.copy()
    step = 2 if (action.branch == BRANCH_WAVESWAP and action.sub == WS_DBL_TRANSFER) else 1
    for a, b in action.dec:
        out[a, b] -= step
        out[b, a] -= step
    for a, b in action.inc:
        out[a, b] += step
        out[b, a] += step
    return out


def apply_action_with_inverse(
    atoms: np.ndarray, bonds: np.ndarray, action: Action
) -> tuple[np.ndarray, np.ndarray, Action]:
    if action.branch == BRANCH_STOP:
        return atoms, bonds, STOP_ACTION
    if action.branch in (BRANCH_TRANSFER, BRANCH_SWITCH, BRANCH_HYPER, BRANCH_UNIT):
        return atoms, apply_action_bonds(bonds, action), action.inverse()
    if action.branch == BRANCH_WAVESWAP:
        if action.sub == WS_ATOM_SWAP:
            na = atoms.copy()
            na[action.center], na[action.arg1] = atoms[action.arg1], atoms[action.center]
            return na, bonds, action
        return atoms, apply_action_bonds(bonds, action), action.inverse()
    if action.branch == BRANCH_XFORM:
        n = len(atoms)
        sub = action.sub
        if sub == XF_ADD_LEAF:
            u, el, bo = action.center, action.arg1, action.arg2
            na = np.empty(n + 1, dtype=np.uint8)
            na[:n] = atoms
            na[n] = el
            nb = np.zeros((n + 1, n + 1), dtype=np.uint8)
            nb[:n, :n] = bonds
            nb[u, n] = bo
            nb[n, u] = bo
            inv = Action(BRANCH_XFORM, XF_DEL_LEAF, (), (), n, el, bo)
            return na, nb, inv
        if sub == XF_ADD_INSERT:
            (u, v) = action.dec[0]
            el = action.arg1
            na = np.empty(n + 1, dtype=np.uint8)
            na[:n] = atoms
            na[n] = el
            nb = np.zeros((n + 1, n + 1), dtype=np.uint8)
            nb[:n, :n] = bonds
            nb[u, v] = 0
            nb[v, u] = 0
            nb[u, n] = 1
            nb[n, u] = 1
            nb[v, n] = 1
            nb[n, v] = 1
            inv = Action(BRANCH_XFORM, XF_DEL_CONTRACT, (), (), n, el, -1)
            return na, nb, inv
        if sub == XF_DEL_LEAF:
            v = action.center
            nbrs = np.flatnonzero(bonds[v])
            u = int(nbrs[0])
            bo = int(bonds[u, v])
            el = int(atoms[v])
            keep = [i for i in range(n) if i != v]
            na = atoms[keep].copy()
            nb = bonds[np.ix_(keep, keep)].copy()
            u_new = u - 1 if u > v else u
            inv = Action(BRANCH_XFORM, XF_ADD_LEAF, (), (), u_new, el, bo)
            return na, nb, inv
        if sub == XF_DEL_CONTRACT:
            w = action.center
            nbrs = np.flatnonzero(bonds[w])
            a, b = int(nbrs[0]), int(nbrs[1])
            el = int(atoms[w])
            nb_tmp = bonds.copy()
            nb_tmp[a, b] = 1
            nb_tmp[b, a] = 1
            keep = [i for i in range(n) if i != w]
            na = atoms[keep].copy()
            nb = nb_tmp[np.ix_(keep, keep)].copy()
            a_new = a - 1 if a > w else a
            b_new = b - 1 if b > w else b
            inv = Action(
                BRANCH_XFORM, XF_ADD_INSERT, (canon_pair(a_new, b_new),), (), -1, el, -1
            )
            return na, nb, inv
        if sub == XF_MUTATE:
            na = atoms.copy()
            na[action.center] = action.arg1
            return na, bonds, action.inverse()
        if sub in (XF_BOND_INC, XF_BOND_DEC):
            return atoms, apply_action_bonds(bonds, action), action.inverse()
        if sub == XF_ADD_MOTIF:
            u = action.center
            mdef = MOTIFS[action.arg1]
            mk = len(mdef.atoms)
            na = np.empty(n + mk, dtype=np.uint8)
            na[:n] = atoms
            na[n:] = mdef.atoms
            nb = np.zeros((n + mk, n + mk), dtype=np.uint8)
            nb[:n, :n] = bonds
            nb[n:, n:] = mdef.bonds
            nb[u, n] = 1
            nb[n, u] = 1
            inv = Action(
                BRANCH_XFORM,
                XF_DEL_MOTIF,
                (canon_pair(u, n),),
                (),
                n,
                action.arg1,
                u,
            )
            return na, nb, inv
        if sub == XF_DEL_MOTIF:
            root = action.center
            anc = action.arg2
            removed = {root}
            stack = [root]
            while stack:
                cur = stack.pop()
                for nb_i in np.flatnonzero(bonds[cur]).tolist():
                    if nb_i != anc and nb_i not in removed:
                        removed.add(nb_i)
                        stack.append(nb_i)
            keep = [i for i in range(n) if i not in removed]
            old_to_new = {old: idx for idx, old in enumerate(keep)}
            na = atoms[keep].copy()
            nb = bonds[np.ix_(keep, keep)].copy()
            inv = Action(
                BRANCH_XFORM, XF_ADD_MOTIF, (), (), old_to_new[anc], action.arg1, -1
            )
            return na, nb, inv
    raise ValueError(f"unsupported action: {action}")


def apply_action(
    atoms: np.ndarray, bonds: np.ndarray, action: Action
) -> tuple[np.ndarray, np.ndarray]:
    na, nb, _ = apply_action_with_inverse(atoms, bonds, action)
    return na, nb


def formula_and_ihd(
    atoms: np.ndarray, bonds: np.ndarray
) -> tuple[np.ndarray, int] | None:
    res = compute_hydrogens(atoms, bonds)
    if res is None:
        return None
    total_h, _ = res
    return compute_formula_invariants(
        np.ascontiguousarray(atoms, dtype=np.uint8), total_h
    )


def apply_action_hash(
    atoms: np.ndarray, bonds: np.ndarray, action: Action
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    na, nb = apply_action(atoms, bonds, action)
    res = compute_hydrogens(na, nb)
    if res is None:
        return None
    _, nh = res
    gh, wl2, wl3 = wl_kekule_invariant(na, nb, nh)
    return gh, wl2, wl3, na, nb


@dataclass
class GraphState:
    atoms: np.ndarray
    bonds: np.ndarray
    hydrogens: np.ndarray
    total_h: int
    f_heavy: np.ndarray
    ihd_eff: int
    target_f_heavy: np.ndarray
    target_ihd_eff: int
    df_heavy: np.ndarray
    dihd: int
    is_exact_formula: bool
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_ord: np.ndarray
    bridge: np.ndarray
    sides_lo: np.ndarray
    sides_hi: np.ndarray
    dists: np.ndarray
    transfer_dec_valid: np.ndarray
    transfer_inc_mask: np.ndarray
    switches: np.ndarray
    hypers: np.ndarray
    units: np.ndarray
    waveswaps: np.ndarray
    xforms: np.ndarray
    n_transfers: int
    wl3_ki: int
    wl2_sorted: np.ndarray
    wl3_colors: np.ndarray
    _edge_lut: dict[tuple[int, int], int] | None = None
    _switch_lut: dict[tuple[int, int, int, int, int, int], int] | None = None
    _hyper_lut: dict[tuple[int, int, int, int], int] | None = None
    _unit_lut: dict[tuple, int] | None = None
    _ws_lut: dict[tuple, int] | None = None
    _xf_lut: dict[tuple, int] | None = None

    @property
    def n(self) -> int:
        return len(self.atoms)

    @property
    def m(self) -> int:
        return len(self.edge_u)

    @property
    def formula_l1(self) -> int:
        return int(np.abs(self.df_heavy).sum()) + abs(int(self.dihd))

    def branch_mask(self) -> tuple[bool, bool, bool, bool, bool, bool, bool]:
        edits = (
            self.n_transfers > 0,
            len(self.switches) > 0,
            len(self.hypers) > 0,
            len(self.units) > 0,
            len(self.waveswaps) > 0,
            len(self.xforms) > 0,
        )
        can_stop = self.is_exact_formula or not any(edits)
        return (can_stop, *edits)

    def _ensure_luts(self) -> None:
        if self._edge_lut is None:
            self._edge_lut = {
                (int(u), int(v)): i
                for i, (u, v) in enumerate(
                    zip(self.edge_u.tolist(), self.edge_v.tolist(), strict=True)
                )
            }
        if self._switch_lut is None:
            lut: dict[tuple[int, int, int, int, int, int], int] = {}
            for i, row in enumerate(self.switches.tolist()):
                e1, e2, a1u, a1v, a2u, a2v = row
                p1 = canon_pair(a1u, a1v)
                p2 = canon_pair(a2u, a2v)
                if p2 < p1:
                    p1, p2 = p2, p1
                lut[(e1, e2, p1[0], p1[1], p2[0], p2[1])] = i
            self._switch_lut = lut
        if self._hyper_lut is None:
            hlut: dict[tuple[int, int, int, int], int] = {}
            for i, row in enumerate(self.hypers.tolist()):
                sub, p, x, y = row
                if sub == HYP_VAL_INC or sub == HYP_VAL_DEC:
                    hlut[(sub, p, x, -1)] = i
                else:
                    a, b = canon_pair(x, y)
                    hlut[(sub, p, a, b)] = i
            self._hyper_lut = hlut
        if self._unit_lut is None:
            ulut: dict[tuple, int] = {}
            for i, row in enumerate(self.units.tolist()):
                sub, u, p1, p2, q1, q2 = row
                if sub == UNIT_SLIDE:
                    a, b = canon_pair(p1, p2)
                    c, d = canon_pair(q1, q2)
                    ulut[(UNIT_SLIDE, u, a, b, c, d)] = i
                elif sub == UNIT_INSERT:
                    c, d = canon_pair(q1, q2)
                    ulut[(UNIT_INSERT, u, p1, -1, c, d)] = i
                else:
                    a, b = canon_pair(p1, p2)
                    ulut[(UNIT_EXTRUDE, u, a, b, q1, -1)] = i
            self._unit_lut = ulut
        if self._ws_lut is None:
            wlut: dict[tuple, int] = {}
            for i, row in enumerate(self.waveswaps.tolist()):
                sub = row[0]
                if sub == WS_ATOM_SWAP:
                    u, v = canon_pair(row[1], row[2])
                    wlut[(WS_ATOM_SWAP, u, v)] = i
                elif sub == WS_CONJ_SHIFT:
                    k = row[1]
                    pts = row[2 : 2 + 2 * k + 1]
                    dec = canon_pairs(
                        tuple((pts[2 * j], pts[2 * j + 1]) for j in range(k))
                    )
                    inc = canon_pairs(
                        tuple((pts[2 * j + 1], pts[2 * j + 2]) for j in range(k))
                    )
                    wlut[(WS_CONJ_SHIFT, pts[0], pts[-1], dec, inc)] = i
                else:
                    wlut[(WS_DBL_TRANSFER, row[1], row[2], row[3])] = i
            self._ws_lut = wlut
        if self._xf_lut is None:
            xlut: dict[tuple, int] = {}
            for i, row in enumerate(self.xforms.tolist()):
                sub, a0, a1, a2, _ = row
                if sub == XF_ADD_LEAF:
                    xlut[(XF_ADD_LEAF, a0, a1, a2)] = i
                elif sub == XF_ADD_INSERT:
                    u, v = canon_pair(a0, a1)
                    xlut[(XF_ADD_INSERT, u, v, a2)] = i
                elif sub == XF_DEL_LEAF:
                    xlut[(XF_DEL_LEAF, a0)] = i
                elif sub == XF_DEL_CONTRACT:
                    xlut[(XF_DEL_CONTRACT, a0)] = i
                elif sub == XF_MUTATE:
                    xlut[(XF_MUTATE, a0, a1)] = i
                elif sub == XF_BOND_INC:
                    u, v = canon_pair(a0, a1)
                    xlut[(XF_BOND_INC, u, v)] = i
                elif sub == XF_BOND_DEC:
                    u, v = canon_pair(a0, a1)
                    xlut[(XF_BOND_DEC, u, v)] = i
                elif sub == XF_ADD_MOTIF:
                    xlut[(XF_ADD_MOTIF, a0, a1)] = i
                elif sub == XF_DEL_MOTIF:
                    xlut[(XF_DEL_MOTIF, a0, a1, a2)] = i
            self._xf_lut = xlut

    def action_from_transfer(self, e_idx: int, p_idx: int) -> Action:
        xs, ys, _ = pair_tables(self.n)
        u, v = int(self.edge_u[e_idx]), int(self.edge_v[e_idx])
        x, y = int(xs[p_idx]), int(ys[p_idx])
        return Action(BRANCH_TRANSFER, 0, ((u, v),), ((x, y),))

    def action_from_switch(self, sw_idx: int) -> Action:
        e1, e2, a1u, a1v, a2u, a2v = self.switches[sw_idx].tolist()
        dec = canon_pairs(
            (
                (int(self.edge_u[e1]), int(self.edge_v[e1])),
                (int(self.edge_u[e2]), int(self.edge_v[e2])),
            )
        )
        inc = canon_pairs(((a1u, a1v), (a2u, a2v)))
        return Action(BRANCH_SWITCH, 0, dec, inc)

    def action_from_hyper(self, h_idx: int) -> Action:
        sub, p, x, y = self.hypers[h_idx].tolist()
        if sub == HYP_VAL_INC:
            return Action(BRANCH_HYPER, sub, (), (canon_pair(p, x),), p)
        if sub == HYP_VAL_DEC:
            return Action(BRANCH_HYPER, sub, (canon_pair(p, x),), (), p)
        if sub == HYP_OX_INSERT:
            return Action(
                BRANCH_HYPER,
                sub,
                (canon_pair(x, y),),
                canon_pairs(((p, x), (p, y))),
                p,
            )
        return Action(
            BRANCH_HYPER,
            sub,
            canon_pairs(((p, x), (p, y))),
            (canon_pair(x, y),),
            p,
        )

    def action_from_unit(self, u_idx: int) -> Action:
        sub, u, p1, p2, q1, q2 = self.units[u_idx].tolist()
        if sub == UNIT_SLIDE:
            dec = canon_pairs(((p1, u), (p2, u), (q1, q2)))
            inc = canon_pairs(((p1, p2), (q1, u), (q2, u)))
            return Action(BRANCH_UNIT, UNIT_SLIDE, dec, inc, u)
        if sub == UNIT_INSERT:
            dec = canon_pairs(((p1, u), (q1, q2)))
            inc = canon_pairs(((q1, u), (q2, u)))
            return Action(BRANCH_UNIT, UNIT_INSERT, dec, inc, u)
        dec = canon_pairs(((p1, u), (p2, u)))
        inc = canon_pairs(((p1, p2), (q1, u)))
        return Action(BRANCH_UNIT, UNIT_EXTRUDE, dec, inc, u)

    def action_from_waveswap(self, w_idx: int) -> Action:
        row = self.waveswaps[w_idx].tolist()
        sub = row[0]
        if sub == WS_ATOM_SWAP:
            return Action(BRANCH_WAVESWAP, WS_ATOM_SWAP, (), (), row[1], row[2], -1)
        if sub == WS_CONJ_SHIFT:
            k = row[1]
            pts = row[2 : 2 + 2 * k + 1]
            dec = canon_pairs(tuple((pts[2 * j], pts[2 * j + 1]) for j in range(k)))
            inc = canon_pairs(tuple((pts[2 * j + 1], pts[2 * j + 2]) for j in range(k)))
            return Action(BRANCH_WAVESWAP, WS_CONJ_SHIFT, dec, inc, pts[0], pts[-1], -1)
        x, a, c = row[1], row[2], row[3]
        return Action(
            BRANCH_WAVESWAP,
            WS_DBL_TRANSFER,
            (canon_pair(a, x),),
            (canon_pair(c, x),),
            x,
            a,
            c,
        )

    def action_from_xform(self, x_idx: int) -> Action:
        sub, a0, a1, a2, a3 = self.xforms[x_idx].tolist()
        if sub == XF_ADD_LEAF:
            return Action(BRANCH_XFORM, XF_ADD_LEAF, (), (), a0, a1, a2)
        if sub == XF_ADD_INSERT:
            return Action(BRANCH_XFORM, XF_ADD_INSERT, (canon_pair(a0, a1),), (), -1, a2, -1)
        if sub == XF_DEL_LEAF:
            return Action(BRANCH_XFORM, XF_DEL_LEAF, (), (), a0, a2, a3)
        if sub == XF_DEL_CONTRACT:
            return Action(BRANCH_XFORM, XF_DEL_CONTRACT, (), (), a0, a3, -1)
        if sub == XF_MUTATE:
            return Action(BRANCH_XFORM, XF_MUTATE, (), (), a0, a1, a2)
        if sub == XF_BOND_INC:
            return Action(BRANCH_XFORM, XF_BOND_INC, (), (canon_pair(a0, a1),))
        if sub == XF_BOND_DEC:
            return Action(BRANCH_XFORM, XF_BOND_DEC, (canon_pair(a0, a1),), ())
        if sub == XF_ADD_MOTIF:
            return Action(BRANCH_XFORM, XF_ADD_MOTIF, (), (), a0, a1, -1)
        return Action(
            BRANCH_XFORM, XF_DEL_MOTIF, (canon_pair(a0, a1),), (), a0, a2, a1
        )

    def locate_action(self, action: Action) -> tuple[int, int, int] | None:
        if action.branch == BRANCH_STOP:
            return (BRANCH_STOP, 0, 0) if self.branch_mask()[BRANCH_STOP] else None
        self._ensure_luts()
        assert self._edge_lut is not None
        assert self._switch_lut is not None
        assert self._hyper_lut is not None
        assert self._unit_lut is not None
        assert self._ws_lut is not None
        assert self._xf_lut is not None
        if action.branch == BRANCH_TRANSFER:
            if len(action.dec) != 1 or len(action.inc) != 1:
                return None
            e_idx = self._edge_lut.get(canon_pair(*action.dec[0]))
            if e_idx is None:
                return None
            _, _, plut = pair_tables(self.n)
            x, y = action.inc[0]
            p_idx = int(plut[x, y])
            if (
                p_idx < 0
                or e_idx >= self.transfer_inc_mask.shape[0]
                or p_idx >= self.transfer_inc_mask.shape[1]
                or self.transfer_inc_mask[e_idx, p_idx] == 0
            ):
                return None
            return (BRANCH_TRANSFER, e_idx, p_idx)
        if action.branch == BRANCH_SWITCH:
            if len(action.dec) != 2 or len(action.inc) != 2:
                return None
            e1 = self._edge_lut.get(canon_pair(*action.dec[0]))
            e2 = self._edge_lut.get(canon_pair(*action.dec[1]))
            if e1 is None or e2 is None or e1 == e2:
                return None
            if e2 < e1:
                e1, e2 = e2, e1
            p1, p2 = canon_pairs(action.inc)
            sw_idx = self._switch_lut.get((e1, e2, p1[0], p1[1], p2[0], p2[1]))
            return None if sw_idx is None else (BRANCH_SWITCH, sw_idx, 0)
        if action.branch == BRANCH_HYPER:
            p = action.center
            if action.sub == HYP_VAL_INC:
                if len(action.inc) != 1:
                    return None
                a, b = action.inc[0]
                other = b if a == p else (a if b == p else -1)
                h_idx = self._hyper_lut.get((HYP_VAL_INC, p, other, -1))
                return None if h_idx is None else (BRANCH_HYPER, h_idx, 0)
            if action.sub == HYP_VAL_DEC:
                if len(action.dec) != 1:
                    return None
                a, b = action.dec[0]
                other = b if a == p else (a if b == p else -1)
                h_idx = self._hyper_lut.get((HYP_VAL_DEC, p, other, -1))
                return None if h_idx is None else (BRANCH_HYPER, h_idx, 0)
            if action.sub == HYP_OX_INSERT:
                if len(action.dec) != 1:
                    return None
                x, y = canon_pair(*action.dec[0])
                h_idx = self._hyper_lut.get((HYP_OX_INSERT, p, x, y))
                return None if h_idx is None else (BRANCH_HYPER, h_idx, 0)
            if action.sub == HYP_RED_EXTRUDE:
                if len(action.inc) != 1:
                    return None
                x, y = canon_pair(*action.inc[0])
                h_idx = self._hyper_lut.get((HYP_RED_EXTRUDE, p, x, y))
                return None if h_idx is None else (BRANCH_HYPER, h_idx, 0)
        if action.branch == BRANCH_UNIT:
            u = action.center
            if action.sub == UNIT_SLIDE:
                ab_list = [p for p in action.inc if u not in p]
                cd_list = [p for p in action.dec if u not in p]
                if len(ab_list) != 1 or len(cd_list) != 1:
                    return None
                a, b = canon_pair(*ab_list[0])
                c, d = canon_pair(*cd_list[0])
                u_idx = self._unit_lut.get((UNIT_SLIDE, u, a, b, c, d))
                return None if u_idx is None else (BRANCH_UNIT, u_idx, 0)
            if action.sub == UNIT_INSERT:
                cd_list = [p for p in action.dec if u not in p]
                au_list = [p for p in action.dec if u in p]
                if len(cd_list) != 1 or len(au_list) != 1:
                    return None
                anc = au_list[0][1] if au_list[0][0] == u else au_list[0][0]
                c, d = canon_pair(*cd_list[0])
                u_idx = self._unit_lut.get((UNIT_INSERT, u, anc, -1, c, d))
                return None if u_idx is None else (BRANCH_UNIT, u_idx, 0)
            if action.sub == UNIT_EXTRUDE:
                ab_list = [p for p in action.inc if u not in p]
                cu_list = [p for p in action.inc if u in p]
                if len(ab_list) != 1 or len(cu_list) != 1:
                    return None
                c = cu_list[0][1] if cu_list[0][0] == u else cu_list[0][0]
                a, b = canon_pair(*ab_list[0])
                u_idx = self._unit_lut.get((UNIT_EXTRUDE, u, a, b, c, -1))
                return None if u_idx is None else (BRANCH_UNIT, u_idx, 0)
        if action.branch == BRANCH_WAVESWAP:
            if action.sub == WS_ATOM_SWAP:
                u, v = canon_pair(action.center, action.arg1)
                w_idx = self._ws_lut.get((WS_ATOM_SWAP, u, v))
                return None if w_idx is None else (BRANCH_WAVESWAP, w_idx, 0)
            if action.sub == WS_CONJ_SHIFT:
                w_idx = self._ws_lut.get(
                    (
                        WS_CONJ_SHIFT,
                        action.center,
                        action.arg1,
                        canon_pairs(action.dec),
                        canon_pairs(action.inc),
                    )
                )
                return None if w_idx is None else (BRANCH_WAVESWAP, w_idx, 0)
            if action.sub == WS_DBL_TRANSFER:
                w_idx = self._ws_lut.get(
                    (WS_DBL_TRANSFER, action.center, action.arg1, action.arg2)
                )
                return None if w_idx is None else (BRANCH_WAVESWAP, w_idx, 0)
        if action.branch == BRANCH_XFORM:
            sub = action.sub
            key: tuple
            if sub == XF_ADD_LEAF:
                key = (XF_ADD_LEAF, action.center, action.arg1, action.arg2)
            elif sub == XF_ADD_INSERT:
                if len(action.dec) != 1:
                    return None
                u, v = canon_pair(*action.dec[0])
                key = (XF_ADD_INSERT, u, v, action.arg1)
            elif sub == XF_DEL_LEAF:
                key = (XF_DEL_LEAF, action.center)
            elif sub == XF_DEL_CONTRACT:
                key = (XF_DEL_CONTRACT, action.center)
            elif sub == XF_MUTATE:
                key = (XF_MUTATE, action.center, action.arg1)
            elif sub == XF_BOND_INC:
                if len(action.inc) != 1:
                    return None
                u, v = canon_pair(*action.inc[0])
                key = (XF_BOND_INC, u, v)
            elif sub == XF_BOND_DEC:
                if len(action.dec) != 1:
                    return None
                u, v = canon_pair(*action.dec[0])
                key = (XF_BOND_DEC, u, v)
            elif sub == XF_ADD_MOTIF:
                key = (XF_ADD_MOTIF, action.center, action.arg1)
            elif sub == XF_DEL_MOTIF:
                key = (XF_DEL_MOTIF, action.center, action.arg2, action.arg1)
            else:
                return None
            x_idx = self._xf_lut.get(key)
            return None if x_idx is None else (BRANCH_XFORM, x_idx, 0)
        return None

    def is_legal(self, action: Action) -> bool:
        return self.locate_action(action) is not None

    def apply(self, action: Action) -> "GraphState":
        if action.branch == BRANCH_STOP:
            return self
        na, nb = apply_action(self.atoms, self.bonds, action)
        return analyze_state(
            na,
            nb,
            target_f_heavy=self.target_f_heavy,
            target_ihd=self.target_ihd_eff,
        )

    def to_cleavage_graph(self) -> Graph:
        triples = np.stack(
            [self.edge_u, self.edge_v, self.edge_ord.astype(np.int16)], axis=1
        )
        return Graph(self.atoms, triples, self.hydrogens)

    def to_rdkit_mol(self) -> Chem.Mol | None:
        return molecule_from_graph(self.atoms, self.bonds)

    def metric_key(self) -> str | None:
        mol = self.to_rdkit_mol()
        return None if mol is None else molecule_key(mol)

    def canonical_metric_key(self) -> str | None:
        mol = self.to_rdkit_mol()
        if mol is None:
            return None
        cmol = canonical_tautomer(mol)
        return molecule_key(cmol) if cmol is not None else molecule_key(mol)


def analyze_state(
    atoms: np.ndarray,
    bonds: np.ndarray,
    target_f_heavy: np.ndarray | None = None,
    target_ihd: int | None = None,
    unconstrained_xform: bool = False,
    score_only: bool = False,
    precomputed_wl: tuple[int, np.ndarray, np.ndarray] | None = None,
) -> GraphState:
    lib = _load_lib()
    assert _MOTIF_HASHES is not None
    n = len(atoms)
    a_c = np.ascontiguousarray(atoms, dtype=np.uint8)
    b_c = np.ascontiguousarray(bonds, dtype=np.uint8)
    hydrogens = np.empty(n, dtype=np.int8)
    dists = np.empty((n, n), dtype=np.uint8)
    n_pairs = n * (n - 1) // 2

    u8p = ctypes.POINTER(ctypes.c_uint8)
    i8p = ctypes.POINTER(ctypes.c_int8)
    i16p = ctypes.POINTER(ctypes.c_int16)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    i32p = ctypes.POINTER(ctypes.c_int)

    pre_h = lib.compute_hydrogens_c(
        n,
        a_c.ctypes.data_as(u8p),
        b_c.ctypes.data_as(u8p),
        hydrogens.ctypes.data_as(i8p),
        None,
    )
    if pre_h < 0:
        raise ValueError(f"invalid graph hydrogens code={pre_h}")
    f_heavy, ihd_eff = compute_formula_invariants(a_c, pre_h)
    if target_f_heavy is None or target_ihd is None:
        tf = f_heavy.copy()
        ti = ihd_eff
    else:
        tf = np.ascontiguousarray(target_f_heavy, dtype=np.int16)
        ti = int(target_ihd)
    df_heavy = np.ascontiguousarray(tf - f_heavy, dtype=np.int16)
    dihd = ti - ihd_eff
    is_exact_formula = bool(np.all(df_heavy == 0) and dihd == 0)
    if score_only:
        has_xform = -1
    elif unconstrained_xform:
        has_xform = 2
    elif not is_exact_formula:
        has_xform = 1
    else:
        has_xform = 0

    (
        edge_u,
        edge_v,
        edge_ord,
        bridge,
        sides_lo,
        sides_hi,
        transfer_dec_valid,
        transfer_inc_mask,
        switches,
        hypers,
        units,
        waveswaps,
        xforms,
        counts,
    ) = _get_analyze_bufs()
    max_sw = len(switches)
    max_hyp = len(hypers)
    max_u = len(units)
    max_ws = len(waveswaps)
    max_xf = len(xforms)

    def _run_c(sw_b, hyp_b, u_b, ws_b, xf_b):
        return lib.analyze_and_enumerate_c(
            n,
            a_c.ctypes.data_as(u8p),
            b_c.ctypes.data_as(u8p),
            hydrogens.ctypes.data_as(i8p),
            edge_u.ctypes.data_as(i16p),
            edge_v.ctypes.data_as(i16p),
            edge_ord.ctypes.data_as(u8p),
            bridge.ctypes.data_as(u8p),
            sides_lo.ctypes.data_as(u64p),
            sides_hi.ctypes.data_as(u64p),
            dists.ctypes.data_as(u8p),
            transfer_dec_valid.ctypes.data_as(u8p),
            transfer_inc_mask.ctypes.data_as(u8p),
            sw_b.ctypes.data_as(i16p),
            len(sw_b),
            hyp_b.ctypes.data_as(i16p),
            len(hyp_b),
            u_b.ctypes.data_as(i16p),
            len(u_b),
            ws_b.ctypes.data_as(i16p),
            len(ws_b),
            has_xform,
            df_heavy.ctypes.data_as(i16p),
            int(dihd),
            NUM_MOTIFS,
            MOTIF_N.ctypes.data_as(i16p),
            MOTIF_IHD.ctypes.data_as(i16p),
            MOTIF_ROOT_ELEM.ctypes.data_as(u8p),
            MOTIF_F_HEAVY.ctypes.data_as(i16p),
            _MOTIF_HASHES.ctypes.data_as(u64p),
            xf_b.ctypes.data_as(i16p),
            len(xf_b),
            counts.ctypes.data_as(i32p),
        )

    total_h = _run_c(switches, hypers, units, waveswaps, xforms)
    if total_h < 0:
        raise ValueError(f"invalid graph state code={total_h}")
    m, n_tr, n_sw, n_hyp, n_u, n_ws, n_xf = [int(x) for x in counts.tolist()]
    if (
        n_sw > max_sw
        or n_hyp > max_hyp
        or n_u > max_u
        or n_ws > max_ws
        or n_xf > max_xf
    ):
        switches = np.empty((max(max_sw, n_sw), 6), dtype=np.int16)
        hypers = np.empty((max(max_hyp, n_hyp), 4), dtype=np.int16)
        units = np.empty((max(max_u, n_u), 6), dtype=np.int16)
        waveswaps = np.empty((max(max_ws, n_ws), 12), dtype=np.int16)
        xforms = np.empty((max(max_xf, n_xf), 5), dtype=np.int16)
        total_h = _run_c(switches, hypers, units, waveswaps, xforms)
        if total_h < 0:
            raise ValueError(f"invalid graph state code={total_h}")
    if precomputed_wl is not None:
        wl3_ki, wl2_sorted, wl3_colors = precomputed_wl
    else:
        wl3_ki, wl2_sorted, wl3_colors = wl_kekule_invariant(a_c, b_c, hydrogens)
    if score_only:
        tr_dec = np.zeros(0, dtype=np.uint8)
        tr_inc = np.zeros((0, 0), dtype=np.uint8)
        sw_arr = np.zeros((0, 6), dtype=np.int16)
        hy_arr = np.zeros((0, 4), dtype=np.int16)
        u_arr = np.zeros((0, 6), dtype=np.int16)
        ws_arr = np.zeros((0, 12), dtype=np.int16)
        xf_arr = np.zeros((0, 5), dtype=np.int16)
    else:
        tr_dec = transfer_dec_valid[:m].copy()
        tr_inc = transfer_inc_mask[: m * n_pairs].reshape(m, n_pairs).copy()
        sw_arr = switches[:n_sw].copy()
        hy_arr = hypers[:n_hyp].copy()
        u_arr = units[:n_u].copy()
        ws_arr = waveswaps[:n_ws].copy()
        xf_arr = xforms[:n_xf].copy()
    return GraphState(
        atoms=a_c,
        bonds=b_c,
        hydrogens=hydrogens,
        total_h=int(total_h),
        f_heavy=f_heavy,
        ihd_eff=ihd_eff,
        target_f_heavy=tf,
        target_ihd_eff=ti,
        df_heavy=df_heavy,
        dihd=dihd,
        is_exact_formula=is_exact_formula,
        edge_u=edge_u[:m].copy(),
        edge_v=edge_v[:m].copy(),
        edge_ord=edge_ord[:m].copy(),
        bridge=bridge[:m].copy(),
        sides_lo=sides_lo[:m].copy(),
        sides_hi=sides_hi[:m].copy(),
        dists=dists,
        transfer_dec_valid=tr_dec,
        transfer_inc_mask=tr_inc,
        switches=sw_arr,
        hypers=hy_arr,
        units=u_arr,
        waveswaps=ws_arr,
        xforms=xf_arr,
        n_transfers=n_tr,
        wl3_ki=wl3_ki,
        wl2_sorted=wl2_sorted,
        wl3_colors=wl3_colors,
    )


def graph_arrays_from_mol(
    mol: Chem.Mol | None,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    if mol is None:
        return None
    found = graph_of(mol, GRAPH)
    if found is None or len(found[0]) < MIN_ATOMS or len(found[0]) > MAX_N:
        return None
    atoms = np.frombuffer(found[0], dtype=np.uint8).copy()
    triples = np.frombuffer(found[1], dtype=np.uint8).reshape(-1, 3)
    n = len(atoms)
    bonds = np.zeros((n, n), dtype=np.uint8)
    bonds[triples[:, 0], triples[:, 1]] = triples[:, 2]
    bonds[triples[:, 1], triples[:, 0]] = triples[:, 2]
    rd_h = sum(atom.GetTotalNumHs() for atom in mol.GetAtoms())
    res = compute_hydrogens(atoms, bonds)
    if res is None or res[0] != rd_h:
        return None
    return atoms, bonds, rd_h


def graph_arrays_from_smiles(
    smiles: str,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    return graph_arrays_from_mol(Chem.MolFromSmiles(smiles))


def state_from_smiles(
    smiles: str,
    target_f_heavy: np.ndarray | None = None,
    target_ihd: int | None = None,
    score_only: bool = False,
) -> GraphState | None:
    arr = graph_arrays_from_smiles(smiles)
    if arr is None:
        return None
    atoms, bonds, _ = arr
    try:
        return analyze_state(
            atoms,
            bonds,
            target_f_heavy=target_f_heavy,
            target_ihd=target_ihd,
            score_only=score_only,
        )
    except ValueError:
        return None


def augment_kekule_6rings(
    atoms: np.ndarray, bonds: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    n = len(atoms)
    if n < 6:
        return bonds
    out = bonds.copy()
    dbl_edges: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if out[i, j] == 2:
                dbl_edges.append((i, j))
    if len(dbl_edges) < 3:
        return out
    used = np.zeros(n, dtype=bool)
    order = rng.permutation(len(dbl_edges))
    for idx in order.tolist():
        a, b = dbl_edges[idx]
        if used[a] or used[b] or out[a, b] != 2:
            continue
        if rng.random() >= 0.5:
            continue
        found_cycle: tuple[int, int, int, int, int, int] | None = None
        for c in np.flatnonzero(out[b] == 1).tolist():
            if c == a or used[c]:
                continue
            for d in np.flatnonzero(out[c] == 2).tolist():
                if d in (a, b) or used[d]:
                    continue
                for e in np.flatnonzero(out[d] == 1).tolist():
                    if e in (a, b, c) or used[e]:
                        continue
                    for f in np.flatnonzero(out[e] == 2).tolist():
                        if f in (a, b, c, d) or used[f]:
                            continue
                        if out[f, a] == 1:
                            found_cycle = (a, b, c, d, e, f)
                            break
                    if found_cycle is not None:
                        break
                if found_cycle is not None:
                    break
            if found_cycle is not None:
                break
        if found_cycle is not None:
            cyc = found_cycle
            for k in range(6):
                u_i, v_i = cyc[k], cyc[(k + 1) % 6]
                new_bo = 1 if (k % 2 == 0) else 2
                out[u_i, v_i] = new_bo
                out[v_i, u_i] = new_bo
                used[u_i] = True
    return out


def permute_graph(
    atoms: np.ndarray, bonds: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(atoms)
    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n, dtype=np.int64)
    return atoms[perm].copy(), bonds[np.ix_(perm, perm)].copy(), inv_perm


def tautomer_wl3_hashes(smiles: str, max_tautomers: int = 16) -> set[int]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()
    hashes: set[int] = set()
    arr = graph_arrays_from_mol(mol)
    if arr is not None:
        a, b, _ = arr
        res = compute_hydrogens(a, b)
        if res is not None:
            hashes.add(wl_kekule_invariant(a, b, res[1])[0])
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetMaxTautomers(max_tautomers)
    enumerator.SetMaxTransforms(max_tautomers)
    try:
        tauts = enumerator.Enumerate(mol)
    except (ValueError, RuntimeError):
        return hashes
    for t in tauts:
        t_arr = graph_arrays_from_mol(t)
        if t_arr is None:
            continue
        ta, tb, _ = t_arr
        t_res = compute_hydrogens(ta, tb)
        if t_res is not None:
            hashes.add(wl_kekule_invariant(ta, tb, t_res[1])[0])
    return hashes


def motif_in_table_frac(wl2_sorted: np.ndarray, motif_table: np.ndarray | None) -> float:
    if motif_table is None or len(motif_table) == 0:
        return 1.0
    idx = np.searchsorted(motif_table, wl2_sorted)
    valid = idx < len(motif_table)
    safe = np.where(valid, idx, 0)
    hits = valid & (motif_table[safe] == wl2_sorted)
    return float(hits.mean())


def _in_conjugated_ring(atoms: np.ndarray, bonds: np.ndarray, c: int) -> bool:
    row = bonds[c]
    dbls = np.flatnonzero((row == 2) & ((atoms == 0) | (atoms == 1)))
    sgl_cand = np.flatnonzero(
        (row == 1)
        & ((atoms == 0) | (atoms == 1) | (atoms == 2) | (atoms == 5))
    )
    if len(dbls) == 0 or len(sgl_cand) == 0:
        return False
    sgls = [s for s in sgl_cand.tolist() if int((bonds[s] > 0).sum()) >= 2]
    if not sgls:
        return False
    for d in dbls.tolist():
        for s in sgls:
            d_nbrs = np.flatnonzero(bonds[d] > 0)
            s_nbrs = np.flatnonzero(bonds[s] > 0)
            for dn in d_nbrs.tolist():
                if dn == c:
                    continue
                if bonds[dn, s] > 0:
                    return True
                for sn in s_nbrs.tolist():
                    if sn == c or sn == dn:
                        continue
                    if bonds[dn, sn] > 0:
                        return True
                    for dn2 in np.flatnonzero(bonds[dn] > 0).tolist():
                        if dn2 not in (d, c) and bonds[dn2, sn] > 0:
                            return True
    return False


def _is_unstable_local(
    atoms: np.ndarray, bonds: np.ndarray, touched: tuple[int, ...]
) -> bool:
    n = len(atoms)
    for i in touched:
        if i < 0 or i >= n:
            continue
        ai = int(atoms[i])
        row = bonds[i]
        nbrs = np.flatnonzero(row)
        if ai == 2:
            for j in nbrs:
                aj = int(atoms[j])
                if aj in (2, 3, 6, 7, 8):
                    return True
            if len(nbrs) == 1 and row[nbrs[0]] == 1:
                c = int(nbrs[0])
                if atoms[c] == 0:
                    crow = bonds[c]
                    if np.any((crow == 2) & (atoms == 0)) and not _in_conjugated_ring(
                        atoms, bonds, c
                    ):
                        return True
                    oh_cnt = 0
                    for k in np.flatnonzero(crow == 1):
                        if atoms[k] == 2 and int((bonds[k] > 0).sum()) == 1:
                            oh_cnt += 1
                    if oh_cnt >= 2:
                        return True
        elif ai == 0:
            if np.any((row == 2) & (atoms == 0)) and not _in_conjugated_ring(
                atoms, bonds, i
            ):
                for j in nbrs:
                    if row[j] == 1 and atoms[j] == 2 and int((bonds[j] > 0).sum()) == 1:
                        return True
            oh_cnt = 0
            for j in nbrs:
                if row[j] == 1 and atoms[j] == 2 and int((bonds[j] > 0).sum()) == 1:
                    oh_cnt += 1
            if oh_cnt >= 2:
                return True
        elif ai in (3, 6, 7, 8):
            for j in nbrs:
                if atoms[j] == 2:
                    return True
    return n > MAX_N


def _compute_side_bit(lo: int, hi: int, atom: int) -> int:
    if atom < 64:
        return (lo >> atom) & 1
    return (hi >> (atom - 64)) & 1


def _filter_candidate_actions(
    truth: GraphState,
    cands: list[Action],
    rng: np.random.Generator,
    max_take: int,
    motif_table: np.ndarray | None,
    seen_hashes: set[int],
    min_motif: float = 0.75,
) -> list[Action]:
    if not cands:
        return []
    order = rng.permutation(len(cands))[:max_take]
    out: list[Action] = []
    for idx in order.tolist():
        act = cands[idx]
        res = apply_action_hash(truth.atoms, truth.bonds, act)
        if res is None:
            continue
        gh, wl2, _, na, nb = res
        if gh in seen_hashes:
            continue
        touched = tuple(i for i in act.mutated_atoms() if i < len(na))
        if _is_unstable_local(na, nb, touched):
            continue
        if motif_table is not None and motif_in_table_frac(wl2, motif_table) < min_motif:
            continue
        seen_hashes.add(gh)
        out.append(act)
    return out


def enumerate_tier1a_pools(
    truth: GraphState,
    rng: np.random.Generator,
    motif_table: np.ndarray | None = None,
    tautomer_hashes: set[int] | None = None,
) -> dict[int, list[Action]]:
    n = truth.n
    xs, ys, lut = pair_tables(n)
    tr_cands: list[Action] = []
    for e in range(truth.m):
        if truth.transfer_dec_valid[e] == 0:
            continue
        u = int(truth.edge_u[e])
        v = int(truth.edge_v[e])
        bo = int(truth.edge_ord[e])
        mask_e = truth.transfer_inc_mask[e]
        if bo == 1 and truth.bridge[e] == 1:
            lo = int(truth.sides_lo[e])
            hi = int(truth.sides_hi[e])
            side_size = lo.bit_count() + hi.bit_count()
            if side_size <= 12 or (n - side_size) <= 12:
                u_side = _compute_side_bit(lo, hi, u)
                if side_size <= n - side_size:
                    mover = u if u_side == 1 else v
                    anchor = v if u_side == 1 else u
                else:
                    mover = v if u_side == 1 else u
                    anchor = u if u_side == 1 else v
                for target in range(n):
                    if target == mover or target == anchor:
                        continue
                    if truth.bonds[mover, target] != 0:
                        continue
                    p_idx = int(lut[mover, target])
                    if mask_e[p_idx]:
                        tr_cands.append(
                            Action(
                                BRANCH_TRANSFER,
                                0,
                                (canon_pair(u, v),),
                                (canon_pair(mover, target),),
                            )
                        )
        elif bo == 1 and truth.bridge[e] == 0:
            ps = np.flatnonzero(mask_e)
            if len(ps) > 0:
                pick_ps = ps if len(ps) <= 12 else rng.choice(ps, size=12, replace=False)
                for p_idx in pick_ps.tolist():
                    x = int(xs[p_idx])
                    y = int(ys[p_idx])
                    d_min = min(
                        int(truth.dists[u, x]),
                        int(truth.dists[u, y]),
                        int(truth.dists[v, x]),
                        int(truth.dists[v, y]),
                    )
                    if d_min <= 3:
                        tr_cands.append(
                            Action(BRANCH_TRANSFER, 0, (canon_pair(u, v),), ((x, y),))
                        )
        elif bo == 2:
            ps = np.flatnonzero(mask_e)
            for p_idx in ps.tolist():
                x = int(xs[p_idx])
                y = int(ys[p_idx])
                d_min = min(
                    int(truth.dists[u, x]),
                    int(truth.dists[u, y]),
                    int(truth.dists[v, x]),
                    int(truth.dists[v, y]),
                )
                if d_min <= 3:
                    tr_cands.append(
                        Action(BRANCH_TRANSFER, 0, (canon_pair(u, v),), ((x, y),))
                    )

    sw_cands: list[Action] = []
    if len(truth.switches) > 0:
        sw_indices = rng.permutation(len(truth.switches))[:96]
        for sw_i in sw_indices.tolist():
            _, _, a1u, a1v, a2u, a2v = truth.switches[sw_i].tolist()
            if (
                truth.bonds[a1u, a1v] == 0
                and truth.bonds[a2u, a2v] == 0
                and (
                    int(truth.dists[a1u, a1v]) <= 4
                    or int(truth.dists[a2u, a2v]) <= 4
                )
            ):
                sw_cands.append(truth.action_from_switch(sw_i))

    unit_cands: list[Action] = []
    if len(truth.units) > 0:
        u_indices = rng.permutation(len(truth.units))[:96]
        for ui in u_indices.tolist():
            unit_cands.append(truth.action_from_unit(ui))

    ws_cands: list[Action] = []
    if len(truth.waveswaps) > 0:
        subs = truth.waveswaps[:, 0]
        for sub_id, cap in ((WS_ATOM_SWAP, 32), (WS_CONJ_SHIFT, 32), (WS_DBL_TRANSFER, 32)):
            idxs = np.flatnonzero(subs == sub_id)
            if len(idxs) > 0:
                pick = idxs if len(idxs) <= cap else rng.choice(idxs, size=cap, replace=False)
                for wi in pick.tolist():
                    ws_cands.append(truth.action_from_waveswap(wi))

    seen_hashes: set[int] = {truth.wl3_ki}
    if tautomer_hashes:
        seen_hashes |= tautomer_hashes
    return {
        BRANCH_TRANSFER: _filter_candidate_actions(
            truth, tr_cands, rng, 64, motif_table, seen_hashes
        ),
        BRANCH_SWITCH: _filter_candidate_actions(
            truth, sw_cands, rng, 48, motif_table, seen_hashes
        ),
        BRANCH_UNIT: _filter_candidate_actions(
            truth, unit_cands, rng, 48, motif_table, seen_hashes
        ),
        BRANCH_WAVESWAP: _filter_candidate_actions(
            truth, ws_cands, rng, 48, motif_table, seen_hashes
        ),
    }


def enumerate_tier1a_actions(
    truth: GraphState,
    rng: np.random.Generator,
    max_candidates: int = 96,
    motif_table: np.ndarray | None = None,
    tautomer_hashes: set[int] | None = None,
) -> list[Action]:
    pools = enumerate_tier1a_pools(
        truth, rng, motif_table=motif_table, tautomer_hashes=tautomer_hashes
    )
    out: list[Action] = []
    for acts in pools.values():
        out.extend(acts)
    if len(out) > max_candidates:
        order = rng.permutation(len(out))[:max_candidates]
        out = [out[i] for i in order.tolist()]
    return out


def expand_symmetry_targets(
    state: GraphState,
    base_targets: list[Action],
    max_targets: int = 16,
) -> list[Action]:
    by_color: dict[int, list[int]] = {}
    for i, c in enumerate(state.wl3_colors.tolist()):
        by_color.setdefault(c, []).append(i)
    result: list[Action] = []
    seen: set[Action] = set()
    for act in base_targets:
        if act not in seen and state.is_legal(act):
            seen.add(act)
            result.append(act)
    if len(result) >= max_targets:
        return result[:max_targets]
    for act in list(result):
        if act.branch == BRANCH_STOP:
            continue
        base_res = apply_action_hash(state.atoms, state.bonds, act)
        if base_res is None:
            continue
        target_hash = base_res[0]
        mutated = sorted(act.mutated_atoms())
        orbits = [by_color[int(state.wl3_colors[a])] for a in mutated]
        total_combos = 1
        for orb in orbits:
            total_combos *= len(orb)
            if total_combos > 64:
                break
        if total_combos <= 1 or total_combos > 64:
            continue
        k = len(mutated)
        idx_map = {a: idx for idx, a in enumerate(mutated)}
        choices = [0] * k
        while True:
            assigned = [orbits[j][choices[j]] for j in range(k)]
            if len(set(assigned)) == k:
                dec = canon_pairs(
                    tuple(
                        (assigned[idx_map[a]], assigned[idx_map[b]])
                        for a, b in act.dec
                    )
                )
                inc = canon_pairs(
                    tuple(
                        (assigned[idx_map[a]], assigned[idx_map[b]])
                        for a, b in act.inc
                    )
                )
                center = assigned[idx_map[act.center]] if act.center >= 0 else -1
                if act.branch == BRANCH_WAVESWAP:
                    if act.sub == WS_ATOM_SWAP:
                        nu, nv = canon_pair(
                            assigned[idx_map[act.center]],
                            assigned[idx_map[act.arg1]],
                        )
                        cand = Action(BRANCH_WAVESWAP, WS_ATOM_SWAP, (), (), nu, nv, -1)
                    elif act.sub == WS_CONJ_SHIFT:
                        cand = Action(
                            BRANCH_WAVESWAP,
                            WS_CONJ_SHIFT,
                            dec,
                            inc,
                            center,
                            assigned[idx_map[act.arg1]],
                            -1,
                        )
                    else:
                        cand = Action(
                            BRANCH_WAVESWAP,
                            WS_DBL_TRANSFER,
                            dec,
                            inc,
                            center,
                            assigned[idx_map[act.arg1]],
                            assigned[idx_map[act.arg2]],
                        )
                elif act.branch == BRANCH_XFORM:
                    if act.sub == XF_DEL_MOTIF:
                        cand = Action(
                            BRANCH_XFORM,
                            XF_DEL_MOTIF,
                            dec,
                            inc,
                            center,
                            act.arg1,
                            assigned[idx_map[act.arg2]],
                        )
                    else:
                        cand = Action(
                            BRANCH_XFORM,
                            act.sub,
                            dec,
                            inc,
                            center,
                            act.arg1,
                            act.arg2,
                        )
                else:
                    cand = Action(
                        act.branch, act.sub, dec, inc, center, act.arg1, act.arg2
                    )
                if cand not in seen and state.is_legal(cand):
                    res = apply_action_hash(state.atoms, state.bonds, cand)
                    if res is not None and res[0] == target_hash:
                        seen.add(cand)
                        result.append(cand)
                        if len(result) >= max_targets:
                            return result
            pos = k - 1
            while pos >= 0:
                choices[pos] += 1
                if choices[pos] < len(orbits[pos]):
                    break
                choices[pos] = 0
                pos -= 1
            if pos < 0:
                break
    return result


def sample_tier1a_example(
    truth: GraphState,
    rng: np.random.Generator,
    motif_table: np.ndarray | None = None,
    tautomer_hashes: set[int] | None = None,
    max_targets: int = 16,
) -> tuple[GraphState, list[Action], float] | None:
    pools = enumerate_tier1a_pools(
        truth, rng, motif_table=motif_table, tautomer_hashes=tautomer_hashes
    )
    weights_map = {
        BRANCH_TRANSFER: 0.35,
        BRANCH_SWITCH: 0.20,
        BRANCH_UNIT: 0.22,
        BRANCH_WAVESWAP: 0.23,
    }
    avail_br = [br for br, acts in pools.items() if acts]
    if not avail_br:
        return None
    probs = np.array([weights_map[br] for br in avail_br], dtype=np.float64)
    probs /= probs.sum()
    chosen_br = avail_br[int(rng.choice(len(avail_br), p=probs))]
    pool = pools[chosen_br]
    if chosen_br == BRANCH_WAVESWAP:
        by_sub: dict[int, list[Action]] = {}
        for a in pool:
            by_sub.setdefault(a.sub, []).append(a)
        sub_keys = list(by_sub.keys())
        sub_pool = by_sub[sub_keys[int(rng.integers(len(sub_keys)))]]
        act = sub_pool[int(rng.integers(len(sub_pool)))]
    else:
        act = pool[int(rng.integers(len(pool)))]
    na, nb, inv = apply_action_with_inverse(truth.atoms, truth.bonds, act)
    try:
        start = analyze_state(na, nb)
    except ValueError:
        return None
    if not start.is_legal(inv):
        return None
    targets = expand_symmetry_targets(start, [inv], max_targets=max_targets)
    if not targets:
        return None
    prox = wl2_jaccard(start.wl2_sorted, truth.wl2_sorted)
    pa, pb, inv_perm = permute_graph(start.atoms, start.bonds, rng)
    p_state = analyze_state(pa, pb)
    p_targets = [t.permute(inv_perm) for t in targets]
    p_targets = [t for t in p_targets if p_state.is_legal(t)]
    if not p_targets:
        return None
    return p_state, p_targets, prox


def _sample_random_legal_actions(
    state: GraphState,
    rng: np.random.Generator,
    n_samples: int = 48,
) -> list[Action]:
    out: list[Action] = []
    valid_e = np.flatnonzero(state.transfer_dec_valid)
    n_tr_want = int(n_samples * 0.36)
    n_sw_want = int(n_samples * 0.18)
    n_u_want = int(n_samples * 0.22)
    n_ws_want = int(n_samples * 0.20)
    n_hy_want = max(2, n_samples - n_tr_want - n_sw_want - n_u_want - n_ws_want)
    if len(valid_e) > 0:
        for _ in range(n_tr_want):
            e = int(valid_e[int(rng.integers(len(valid_e)))])
            ps = np.flatnonzero(state.transfer_inc_mask[e])
            if len(ps) > 0:
                p = int(ps[int(rng.integers(len(ps)))])
                out.append(state.action_from_transfer(e, p))
    if len(state.switches) > 0:
        k = min(n_sw_want, len(state.switches))
        idxs = rng.choice(len(state.switches), size=k, replace=False)
        for i in idxs.tolist():
            out.append(state.action_from_switch(i))
    if len(state.units) > 0:
        k = min(n_u_want, len(state.units))
        idxs = rng.choice(len(state.units), size=k, replace=False)
        for i in idxs.tolist():
            out.append(state.action_from_unit(i))
    if len(state.waveswaps) > 0:
        k = min(n_ws_want, len(state.waveswaps))
        idxs = rng.choice(len(state.waveswaps), size=k, replace=False)
        for i in idxs.tolist():
            out.append(state.action_from_waveswap(i))
    if len(state.hypers) > 0:
        k = min(n_hy_want, len(state.hypers))
        idxs = rng.choice(len(state.hypers), size=k, replace=False)
        for i in idxs.tolist():
            out.append(state.action_from_hyper(i))
    return out


def sample_tier2_example(
    truth: GraphState,
    depth: int,
    rng: np.random.Generator,
    motif_table: np.ndarray | None = None,
    tautomer_hashes: set[int] | None = None,
    beta: float = 6.0,
    max_targets: int = 16,
) -> tuple[GraphState, list[Action], float, int] | None:
    cur = truth
    visited: set[int] = {truth.wl3_ki}
    if tautomer_hashes:
        visited |= tautomer_hashes
    history_invs: list[Action] = []
    history_muts: list[frozenset[int]] = []
    for _ in range(depth):
        cands = _sample_random_legal_actions(cur, rng, n_samples=48)
        if not cands:
            break
        scored_acts: list[Action] = []
        scored_w: list[float] = []
        for act in cands:
            res = apply_action_hash(cur.atoms, cur.bonds, act)
            if res is None:
                continue
            gh, wl2, _, na, nb = res
            if gh in visited:
                continue
            frac = motif_in_table_frac(wl2, motif_table)
            pen = 0.0
            if _is_unstable_local(na, nb, tuple(act.mutated_atoms())):
                pen = -2.5
            scored_acts.append(act)
            scored_w.append(beta * frac + pen)
        if not scored_acts:
            break
        logits = np.asarray(scored_w, dtype=np.float64)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        pick = int(rng.choice(len(scored_acts), p=probs))
        chosen = scored_acts[pick]
        na, nb, inv_act = apply_action_with_inverse(cur.atoms, cur.bonds, chosen)
        try:
            nxt = analyze_state(na, nb)
        except ValueError:
            break
        visited.add(nxt.wl3_ki)
        history_invs.append(inv_act)
        history_muts.append(chosen.mutated_atoms())
        cur = nxt
    actual_d = len(history_invs)
    if actual_d == 0:
        return None
    base_targets: list[Action] = []
    touched_later: set[int] = set()
    for k in range(actual_d - 1, -1, -1):
        mut_k = history_muts[k]
        if k == actual_d - 1 or mut_k.isdisjoint(touched_later):
            inv_k = history_invs[k]
            if cur.is_legal(inv_k):
                base_targets.append(inv_k)
        touched_later |= mut_k
    if not base_targets:
        return None
    targets = expand_symmetry_targets(cur, base_targets, max_targets=max_targets)
    if not targets:
        return None
    prox = wl2_jaccard(cur.wl2_sorted, truth.wl2_sorted)
    pa, pb, inv_perm = permute_graph(cur.atoms, cur.bonds, rng)
    p_state = analyze_state(pa, pb)
    p_targets = [t.permute(inv_perm) for t in targets]
    p_targets = [t for t in p_targets if p_state.is_legal(t)]
    if not p_targets:
        return None
    return p_state, p_targets, prox, actual_d


def _xform_step_delta(
    atoms: np.ndarray, bonds: np.ndarray, act: Action
) -> tuple[np.ndarray, int]:
    na, nb = apply_action(atoms, bonds, act)
    r0 = compute_hydrogens(atoms, bonds)
    r1 = compute_hydrogens(na, nb)
    if r0 is None or r1 is None:
        return np.zeros(9, dtype=np.int16), 0
    f0, i0 = compute_formula_invariants(atoms, r0[0])
    f1, i1 = compute_formula_invariants(na, r1[0])
    return (f1 - f0).astype(np.int16), i1 - i0


def sample_xform_example(
    truth: GraphState,
    depth: int,
    rng: np.random.Generator,
    motif_table: np.ndarray | None = None,
    tautomer_hashes: set[int] | None = None,
    beta: float = 5.0,
    max_targets: int = 16,
) -> tuple[GraphState, list[Action], float, int] | None:
    tf = truth.f_heavy.copy()
    ti = truth.ihd_eff
    cur_a = truth.atoms.copy()
    cur_b = truth.bonds.copy()
    visited: set[int] = {truth.wl3_ki}
    if tautomer_hashes:
        visited |= tautomer_hashes
    dir_f = np.zeros(9, dtype=np.int16)
    dir_ihd = 0
    last_inv: Action | None = None
    actual_d = 0

    for step_i in range(depth):
        do_within = step_i > 0 and rng.random() < 0.25
        try:
            st_u = analyze_state(
                cur_a, cur_b, unconstrained_xform=(not do_within)
            )
        except ValueError:
            break
        if do_within:
            cands = _sample_random_legal_actions(st_u, rng, n_samples=32)
        else:
            if len(st_u.xforms) == 0:
                break
            subs = st_u.xforms[:, 0]
            sub_priors = (
                (XF_DEL_MOTIF, 0.24, 16),
                (XF_ADD_MOTIF, 0.14, 16),
                (XF_DEL_LEAF, 0.11, 16),
                (XF_DEL_CONTRACT, 0.07, 16),
                (XF_ADD_LEAF, 0.10, 16),
                (XF_ADD_INSERT, 0.06, 16),
                (XF_MUTATE, 0.10, 16),
                (XF_BOND_INC, 0.06, 16),
                (XF_BOND_DEC, 0.12, 16),
            )
            avail = []
            avail_w = []
            for s_id, w_s, cap in sub_priors:
                idxs = np.flatnonzero(subs == s_id)
                if len(idxs) > 0:
                    avail.append((s_id, idxs, cap))
                    avail_w.append(w_s)
            if not avail:
                break
            pw = np.asarray(avail_w, dtype=np.float64)
            pw /= pw.sum()
            pick_s = int(rng.choice(len(avail), p=pw))
            s_id, idxs, cap = avail[pick_s]
            if s_id in (XF_ADD_LEAF, XF_ADD_INSERT, XF_MUTATE):
                el_col = st_u.xforms[idxs, 2] if s_id != XF_ADD_INSERT else st_u.xforms[idxs, 3]
                common_mask = (el_col == 0) | (el_col == 1) | (el_col == 2) | (el_col == 5)
                if common_mask.any() and rng.random() < 0.85:
                    idxs = idxs[common_mask]
            elif s_id == XF_BOND_DEC:
                eu_c = st_u.xforms[idxs, 1]
                ev_c = st_u.xforms[idxs, 2]
                ring_open = st_u.bonds[eu_c, ev_c] == 1
                if ring_open.any() and rng.random() < 0.65:
                    idxs = idxs[ring_open]
            if s_id in (XF_DEL_MOTIF, XF_ADD_MOTIF) and len(idxs) > cap:
                mid_col = st_u.xforms[idxs, 3] if s_id == XF_DEL_MOTIF else st_u.xforms[idxs, 2]
                mw = np.sqrt(np.maximum(MOTIF_N[mid_col].astype(np.float64), 1.0))
                mw /= mw.sum()
                pick = rng.choice(idxs, size=cap, replace=False, p=mw)
            else:
                pick = idxs if len(idxs) <= cap else rng.choice(idxs, size=cap, replace=False)
            cands = [st_u.action_from_xform(int(xi)) for xi in pick.tolist()]
        if not cands:
            break
        scored_acts: list[Action] = []
        scored_w: list[float] = []
        for act in cands:
            res = apply_action_hash(cur_a, cur_b, act)
            if res is None:
                continue
            gh, wl2, _, na, nb = res
            if gh in visited:
                continue
            if act.branch == BRANCH_XFORM:
                df_step, di_step = _xform_step_delta(cur_a, cur_b, act)
                if np.any(dir_f * df_step < 0):
                    continue
                if dir_ihd * di_step < 0:
                    continue
            frac = motif_in_table_frac(wl2, motif_table)
            pen = 0.0
            touched = tuple(i for i in act.mutated_atoms() if i < len(na))
            if _is_unstable_local(na, nb, touched):
                pen = -3.0
            if act.branch == BRANCH_XFORM and act.sub in (XF_ADD_MOTIF, XF_DEL_MOTIF):
                pen += 0.6
            scored_acts.append(act)
            scored_w.append(beta * frac + pen)
        if not scored_acts:
            break
        logits = np.asarray(scored_w, dtype=np.float64)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        chosen = scored_acts[int(rng.choice(len(scored_acts), p=probs))]
        if chosen.branch == BRANCH_XFORM:
            df_step, di_step = _xform_step_delta(cur_a, cur_b, chosen)
            dir_f = dir_f + df_step
            dir_ihd += di_step
        na, nb, inv_act = apply_action_with_inverse(cur_a, cur_b, chosen)
        hres = compute_hydrogens(na, nb)
        if hres is None:
            break
        gh, _, _ = wl_kekule_invariant(na, nb, hres[1])
        visited.add(gh)
        cur_a, cur_b = na, nb
        last_inv = inv_act
        actual_d += 1

    if actual_d == 0 or last_inv is None:
        return None
    try:
        start = analyze_state(cur_a, cur_b, target_f_heavy=tf, target_ihd=ti)
    except ValueError:
        return None
    if start.is_exact_formula or not start.is_legal(last_inv):
        return None
    targets = expand_symmetry_targets(start, [last_inv], max_targets=max_targets)
    if not targets:
        return None
    prox = wl2_jaccard(start.wl2_sorted, truth.wl2_sorted)
    pa, pb, inv_perm = permute_graph(start.atoms, start.bonds, rng)
    p_state = analyze_state(pa, pb, target_f_heavy=tf, target_ihd=ti)
    p_targets = [t.permute(inv_perm) for t in targets]
    p_targets = [t for t in p_targets if p_state.is_legal(t)]
    if not p_targets:
        return None
    return p_state, p_targets, prox, actual_d


def sample_tier0_example(
    truth: GraphState,
    rng: np.random.Generator,
    kekule_aug: bool = True,
) -> tuple[GraphState, list[Action], float]:
    tb = augment_kekule_6rings(truth.atoms, truth.bonds, rng) if kekule_aug else truth.bonds
    pa, pb, _ = permute_graph(truth.atoms, tb, rng)
    return analyze_state(pa, pb), [STOP_ACTION], 1.0


_HEAVY_MASSES_C = np.ascontiguousarray(HEAVY_MASSES, dtype=np.float64)


def cleave_fast(graph: Graph) -> Cleavage:
    lib = _load_lib()
    n = len(graph.atoms)
    m = len(graph.bonds)
    a_c = np.ascontiguousarray(graph.atoms, dtype=np.uint8)
    h_c = np.ascontiguousarray(graph.hydrogens, dtype=np.int8)
    eu = np.ascontiguousarray(graph.bonds[:, 0], dtype=np.int16)
    ev = np.ascontiguousarray(graph.bonds[:, 1], dtype=np.int16)
    eo = np.ascontiguousarray(graph.bonds[:, 2], dtype=np.uint8)
    (
        ring_out,
        members_out,
        masses_out,
        kinds_out,
        cuts_out,
        bcost_out,
        ions_out,
        ion_frags_out,
        ion_shifts_out,
        frag_ends_128,
        frag_scalars_128,
    ) = _get_cleave_bufs()
    max_frags = len(masses_out)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i8p = ctypes.POINTER(ctypes.c_int8)
    i16p = ctypes.POINTER(ctypes.c_int16)
    i32p = ctypes.POINTER(ctypes.c_int)
    i64p = ctypes.POINTER(ctypes.c_int64)
    f32p = ctypes.POINTER(ctypes.c_float)
    f64p = ctypes.POINTER(ctypes.c_double)
    nf = lib.cleave_c(
        n,
        a_c.ctypes.data_as(u8p),
        h_c.ctypes.data_as(i8p),
        m,
        eu.ctypes.data_as(i16p),
        ev.ctypes.data_as(i16p),
        eo.ctypes.data_as(u8p),
        _HEAVY_MASSES_C.ctypes.data_as(f64p),
        float(HYDROGEN),
        max_frags,
        ring_out.ctypes.data_as(u8p),
        members_out.ctypes.data_as(u8p),
        masses_out.ctypes.data_as(f64p),
        kinds_out.ctypes.data_as(i8p),
        cuts_out.ctypes.data_as(i16p),
        bcost_out.ctypes.data_as(i16p),
        ions_out.ctypes.data_as(f64p),
        ion_frags_out.ctypes.data_as(i32p),
        ion_shifts_out.ctypes.data_as(i8p),
        frag_ends_128.ctypes.data_as(i64p),
        frag_scalars_128.ctypes.data_as(f32p),
    )
    if nf < 0:
        raise ValueError(f"cleave_c failed code={nf}")
    chosen = min(nf, FRAGMENTS)
    n_ions = nf * 5
    return Cleavage(
        graph=graph,
        ring=ring_out[:m].astype(bool),
        members=members_out[: nf * n].reshape(nf, n).astype(bool),
        masses=masses_out[:nf].copy(),
        kinds=kinds_out[:nf].copy(),
        cuts=cuts_out[:nf].copy(),
        ions=ions_out[:n_ions].copy(),
        ion_fragments=ion_frags_out[:n_ions].copy(),
        ion_shifts=ion_shifts_out[:n_ions].copy(),
        bcost=bcost_out[:nf].copy(),
        frag_ends_128=frag_ends_128[:chosen].copy()
        if chosen
        else np.empty((0, 2, 2), np.int64),
        frag_scalars_128=frag_scalars_128[:chosen].copy()
        if chosen
        else np.empty((0, GRAPH_SCALARS), np.float32),
    )
