from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from scipy import sparse

from enveda_casmi.chemistry import ELEMENT_IDS, formula_counts
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.specsearch.grammar import PEROXIDE_ALLENE_KETENE, has_bredt_violation
from enveda_casmi.specsearch.localize import bernoulli_log_odds

RDLogger.DisableLog("rdApp.*")

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)

BAD_BOND_PAIRS = frozenset(
    {
        (8, 8),
        (8, 16),
        (16, 8),
        (8, 7),
        (7, 8),
        (16, 16),
        (7, 16),
        (16, 7),
    }
)


def _extract_rgroups_chunk(smiles_list: list[str]) -> Counter:
    RDLogger.DisableLog("rdApp.*")
    counts: Counter = Counter()
    for smi in smiles_list:
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumHeavyAtoms() > 60:
            continue
        for b in m.GetBonds():
            if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
                continue
            try:
                frag = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
                pieces = Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False)
            except (ValueError, RuntimeError):
                continue
            if len(pieces) != 2:
                continue
            for p in pieces:
                nh = p.GetNumHeavyAtoms()
                if 1 <= nh <= 16:
                    try:
                        psmi = Chem.MolToSmiles(p, isomericSmiles=False, canonical=True)
                        counts[psmi] += 1
                    except (ValueError, RuntimeError):
                        pass
    return counts


def _rgroup_rh_meta(rg_smi: str) -> tuple[tuple[int, ...], int, bool, np.ndarray] | None:
    m = Chem.MolFromSmiles(rg_smi)
    if m is None:
        return None
    em = Chem.RWMol(m)
    dummies = [a.GetIdx() for a in em.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        return None
    d = dummies[0]
    nbrs = [n.GetIdx() for n in em.GetAtomWithIdx(d).GetNeighbors()]
    if len(nbrs) != 1:
        return None
    att_idx = nbrs[0]
    att_atom = em.GetAtomWithIdx(att_idx)
    att_z = int(att_atom.GetAtomicNum())
    att_carbonyl = False
    if att_z == 6:
        for b in att_atom.GetBonds():
            other = b.GetOtherAtom(att_atom)
            if other.GetAtomicNum() == 8 and b.GetBondType() == Chem.BondType.DOUBLE:
                att_carbonyl = True
                break
    em.RemoveAtom(d)
    mol_rh = em.GetMol()
    try:
        Chem.SanitizeMol(mol_rh)
    except (ValueError, RuntimeError):
        return None
    rf = tuple(int(v) for v in formula_counts(mol_rh))
    bv = _MORGAN_GEN.GetFingerprint(mol_rh)
    bits = np.asarray(list(bv.GetOnBits()), dtype=np.int32)
    return rf, att_z, att_carbonyl, bits


def _bridge_component_formulas(mol: Chem.Mol) -> list[tuple[int, int, int, np.ndarray, np.ndarray]]:
    n = mol.GetNumAtoms()
    if n < 2:
        return []
    atom_f = np.zeros((n, 10), dtype=np.int32)
    for i, a in enumerate(mol.GetAtoms()):
        sym = a.GetSymbol()
        eid = ELEMENT_IDS.get(sym, -1)
        if eid < 0:
            return []
        atom_f[i, 0] = a.GetTotalNumHs()
        atom_f[i, eid + 1] = 1
    tot_f = atom_f.sum(axis=0)

    adj: list[list[tuple[int, int, bool]]] = [[] for _ in range(n)]
    bridges: list[tuple[int, int, int]] = []
    for b in mol.GetBonds():
        u = b.GetBeginAtomIdx()
        v = b.GetEndAtomIdx()
        bidx = b.GetIdx()
        is_br = (not b.IsInRing()) and (b.GetBondType() == Chem.BondType.SINGLE)
        adj[u].append((v, bidx, is_br))
        adj[v].append((u, bidx, is_br))
        if is_br:
            bridges.append((bidx, u, v))
    if not bridges:
        return []

    visited = [False] * n
    parent = [-1] * n
    parent_bond = [-1] * n
    order: list[int] = []
    stack = [0]
    visited[0] = True
    while stack:
        u = stack.pop()
        order.append(u)
        for v, bidx, _ in adj[u]:
            if not visited[v]:
                visited[v] = True
                parent[v] = u
                parent_bond[v] = bidx
                stack.append(v)

    if len(order) != n:
        return []

    sub_f = atom_f.copy()
    for u in reversed(order):
        p = parent[u]
        if p >= 0:
            sub_f[p] += sub_f[u]

    bridge_set = {bidx for bidx, _, _ in bridges}
    out: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    for v in order:
        bidx = parent_bond[v]
        if bidx in bridge_set:
            f_v = sub_f[v]
            f_u = tot_f - f_v
            out.append((bidx, parent[v], v, f_u, f_v))
    return out


def _is_ester_or_acid_o(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 8:
        return False
    for n in atom.GetNeighbors():
        if n.GetAtomicNum() == 6:
            for b in n.GetBonds():
                if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(n).GetAtomicNum() == 8:
                    return True
    return False


def _graft_core_and_rgroup(core_smi: str, rg_smi: str) -> tuple[str, Chem.Mol] | None:
    mc = Chem.MolFromSmiles(core_smi)
    mr = Chem.MolFromSmiles(rg_smi)
    if mc is None or mr is None:
        return None
    comb = Chem.CombineMols(mc, mr)
    em = Chem.RWMol(comb)
    dummies = [a.GetIdx() for a in em.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 2:
        return None
    d1, d2 = dummies[0], dummies[1]
    n1 = [n.GetIdx() for n in em.GetAtomWithIdx(d1).GetNeighbors()]
    n2 = [n.GetIdx() for n in em.GetAtomWithIdx(d2).GetNeighbors()]
    if len(n1) != 1 or len(n2) != 1:
        return None
    em.AddBond(n1[0], n2[0], Chem.BondType.SINGLE)
    for d in sorted((d1, d2), reverse=True):
        em.RemoveAtom(d)
    mol = em.GetMol()
    try:
        Chem.SanitizeMol(mol)
        smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        return smi, mol
    except (ValueError, RuntimeError):
        return None


class RGroupIndex:
    def __init__(
        self,
        by_formula: dict[tuple[int, ...], list[tuple[float, str, int, bool, np.ndarray, float]]],
    ) -> None:
        self.by_formula = by_formula

    @classmethod
    def build_from_smiles(
        cls,
        smiles_list: list[str],
        min_count: int = 2,
        workers: int = 4,
        stride: int = 1,
    ) -> "RGroupIndex":
        sample = smiles_list[::stride] if stride > 1 else smiles_list
        rg_counts: Counter = Counter()
        if workers <= 1:
            rg_counts.update(_extract_rgroups_chunk(sample))
        else:
            chunks = [sample[i::workers] for i in range(workers)]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for c in ex.map(_extract_rgroups_chunk, chunks):
                    rg_counts.update(c)

        by_formula: dict[tuple[int, ...], list[tuple[float, str, int, bool, np.ndarray, float]]] = {}
        for rg_smi, cnt in rg_counts.most_common():
            if cnt < min_count:
                break
            meta = _rgroup_rh_meta(rg_smi)
            if meta is None:
                continue
            rf, att_z, att_carb, bits = meta
            inv_n = 1.0 / np.sqrt(max(len(bits), 1))
            by_formula.setdefault(rf, []).append(
                (float(np.log1p(cnt)), rg_smi, att_z, att_carb, bits, float(inv_n))
            )
        return cls(by_formula)

    def save(self, path: Path) -> None:
        smis: list[str] = []
        formulas: list[tuple[int, ...]] = []
        log_cnts: list[float] = []
        att_zs: list[int] = []
        att_carbs: list[bool] = []
        bits_flat: list[np.ndarray] = []
        offsets = [0]
        for rf, items in self.by_formula.items():
            for log_cnt, smi, att_z, att_carb, bits, _ in items:
                smis.append(smi)
                formulas.append(rf)
                log_cnts.append(log_cnt)
                att_zs.append(att_z)
                att_carbs.append(att_carb)
                bits_flat.append(bits)
                offsets.append(offsets[-1] + len(bits))
        np.savez_compressed(
            path,
            smiles=np.asarray(smis, dtype=str),
            formulas=np.asarray(formulas, dtype=np.int16),
            log_cnts=np.asarray(log_cnts, dtype=np.float32),
            att_zs=np.asarray(att_zs, dtype=np.uint8),
            att_carbs=np.asarray(att_carbs, dtype=np.bool_),
            bits=np.concatenate(bits_flat).astype(np.int16) if bits_flat else np.zeros(0, np.int16),
            offsets=np.asarray(offsets, dtype=np.int32),
        )

    @classmethod
    def load(cls, path: Path) -> "RGroupIndex":
        d = np.load(path, allow_pickle=True)
        smis = d["smiles"].tolist()
        formulas = d["formulas"]
        log_cnts = d["log_cnts"]
        att_zs = d["att_zs"]
        att_carbs = d["att_carbs"]
        bits = d["bits"].astype(np.int32)
        offsets = d["offsets"]
        by_formula: dict[tuple[int, ...], list[tuple[float, str, int, bool, np.ndarray, float]]] = {}
        for i, smi in enumerate(smis):
            rf = tuple(int(v) for v in formulas[i])
            b = bits[offsets[i] : offsets[i + 1]]
            inv_n = 1.0 / np.sqrt(max(len(b), 1))
            by_formula.setdefault(rf, []).append(
                (float(log_cnts[i]), str(smi), int(att_zs[i]), bool(att_carbs[i]), b, float(inv_n))
            )
        return cls(by_formula)


def retrieve_any_formula_donors_batched(
    mat: sparse.csr_matrix,
    inv_norms: np.ndarray,
    counts_ref: np.ndarray,
    valid_mask: np.ndarray,
    ref_smi: list[str],
    pred_fps: list[np.ndarray],
    k_cos: int = 16,
    k_rec: int = 12,
    k_bern: int = 8,
    chunk_size: int = 64,
) -> list[list[tuple[str, str]]]:
    n_q = len(pred_fps)
    results: list[list[tuple[str, str]]] = [[] for _ in range(n_q)]
    if n_q == 0:
        return results
    rec_denom = np.power(np.maximum(counts_ref, 1.0), 0.25).astype(np.float32)
    inv_rec = np.where(valid_mask & (counts_ref > 0), 1.0 / rec_denom, 0.0).astype(np.float32)
    inv_n_v = np.where(valid_mask, inv_norms, 0.0).astype(np.float32)

    def topk_col(col: np.ndarray, k: int) -> np.ndarray:
        if k <= 0 or len(col) == 0:
            return np.empty(0, dtype=np.int64)
        kk = min(k, len(col))
        part = np.argpartition(-col, kk - 1)[:kk]
        return part[np.argsort(-col[part])]

    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        p_mat = np.stack(pred_fps[start:end], axis=1).astype(np.float32)
        p_norms = np.linalg.norm(p_mat, axis=0) + 1e-8
        dots = np.asarray(mat @ p_mat, dtype=np.float32)
        berns = None
        if k_bern > 0:
            lo_mat = np.stack(
                [bernoulli_log_odds(p).astype(np.float32) for p in pred_fps[start:end]], axis=1
            )
            berns = np.asarray(mat @ lo_mat, dtype=np.float32)
            berns[~valid_mask, :] = -1e9

        for j in range(end - start):
            dcol = dots[:, j]
            cos_col = (dcol / p_norms[j]) * inv_n_v
            rec_col = dcol * inv_rec
            donors: list[tuple[str, str]] = []
            seen: set[str] = set()
            streams = [
                ("rg_cos", topk_col(cos_col, k_cos)),
                ("rg_rec", topk_col(rec_col, k_rec)),
            ]
            if berns is not None:
                streams.append(("rg_bern", topk_col(berns[:, j], k_bern)))
            for tag, idxs in streams:
                for ridx in idxs:
                    s = ref_smi[int(ridx)]
                    if s not in seen:
                        seen.add(s)
                        donors.append((s, tag))
            results[start + j] = donors
    return results


def expand_rgroup_graft_one(
    donors: list[tuple[str, str]],
    pf0: tuple[int, ...],
    target_mf: str,
    pred_fp: np.ndarray,
    rg_index: RGroupIndex,
    seed_set: set[str],
    top_rgs_per_cut: int = 6,
    max_out: int = 24,
) -> list[dict]:
    pnorm = float(np.linalg.norm(pred_fp)) + 1e-8
    punit = (pred_fp / pnorm).astype(np.float32)
    lo = bernoulli_log_odds(pred_fp).astype(np.float32)
    pf_arr = np.asarray(pf0, dtype=np.int32)
    by_f = rg_index.by_formula

    cands: dict[str, dict] = {}
    seen_cores: set[str] = set()

    for dsmi, dsrc in donors:
        dm = Chem.MolFromSmiles(dsmi)
        if dm is None:
            continue
        br_list = _bridge_component_formulas(dm)
        if not br_list:
            continue
        for bidx, u, v, f_u, f_v in br_list:
            matches: list[tuple[int, tuple[int, ...]]] = []
            for side_atom, f_side in ((u, f_u), (v, f_v)):
                if int(f_side[1:].sum()) < 6:
                    continue
                rf_need = pf_arr - f_side
                rf_need[0] += 1
                if rf_need.min() < 0 or int(rf_need[1:].sum()) == 0:
                    continue
                rf_t = tuple(int(x) for x in rf_need)
                if rf_t in by_f:
                    matches.append((side_atom, rf_t))
            if not matches:
                continue

            try:
                frag = Chem.FragmentOnBonds(dm, [bidx], addDummies=True, dummyLabels=[(u, v)])
                frags_idx = Chem.GetMolFrags(frag, asMols=False)
                pieces = Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False)
            except (ValueError, RuntimeError):
                continue
            if len(pieces) != 2:
                continue

            for side_atom, rf_t in matches:
                piece = pieces[0] if side_atom in frags_idx[0] else pieces[1]
                for a in piece.GetAtoms():
                    if a.GetAtomicNum() == 0:
                        a.SetIsotope(0)
                try:
                    Chem.SanitizeMol(piece)
                    core_smi = Chem.MolToSmiles(piece, isomericSmiles=False, canonical=True)
                except (ValueError, RuntimeError):
                    continue
                if core_smi in seen_cores:
                    continue
                seen_cores.add(core_smi)

                att_core = dm.GetAtomWithIdx(side_atom)
                core_z = int(att_core.GetAtomicNum())
                core_ester_o = _is_ester_or_acid_o(att_core)

                rlist = by_f[rf_t]
                c_bv = _MORGAN_GEN.GetFingerprint(piece)
                c_on = set(c_bv.GetOnBits())

                scored_rgs: list[tuple[float, str]] = []
                for log_cnt, rg_smi, att_z, att_carb, rg_bits, inv_n in rlist:
                    if (core_z, att_z) in BAD_BOND_PAIRS:
                        continue
                    if core_ester_o and att_carb:
                        continue
                    res_sum = 0.0
                    res_lo = 0.0
                    n_new = 0
                    for bi in rg_bits:
                        bii = int(bi)
                        if bii not in c_on:
                            res_sum += float(pred_fp[bii])
                            res_lo += float(lo[bii])
                            n_new += 1
                    sc_r = (
                        (res_lo / max(n_new, 1))
                        + 0.45 * log_cnt
                        + 2.5 * (res_sum * inv_n)
                    )
                    scored_rgs.append((sc_r, rg_smi))
                scored_rgs.sort(reverse=True)

                for _, rg_smi in scored_rgs[:top_rgs_per_cut]:
                    g = _graft_core_and_rgroup(core_smi, rg_smi)
                    if g is None:
                        continue
                    gsmi, gmol = g
                    if gsmi in seed_set:
                        continue
                    entry = cands.get(gsmi)
                    if entry is not None:
                        entry["parents"].add(dsmi)
                        continue
                    if rdMolDescriptors.CalcMolFormula(gmol) != target_mf:
                        continue
                    if implausible(gmol):
                        continue
                    if any(gmol.HasSubstructMatch(pat) for pat in PEROXIDE_ALLENE_KETENE):
                        continue
                    if has_bredt_violation(gmol):
                        continue
                    gbv = _MORGAN_GEN.GetFingerprint(gmol)
                    on = np.asarray(list(gbv.GetOnBits()), dtype=np.int32)
                    if len(on) == 0:
                        continue
                    gcos = float(punit[on].sum() / np.sqrt(len(on)))
                    if gcos < 0.45:
                        continue
                    gbern = float(lo[on].sum())
                    cands[gsmi] = {
                        "smiles": gsmi,
                        "src": dsrc,
                        "op": "rgroup_graft",
                        "sub": "bridge_graft",
                        "fp_cos": gcos,
                        "fp_bern": gbern,
                        "parents": {dsmi},
                    }

    ranked = sorted(cands.values(), key=lambda r: (-r["fp_bern"], -r["fp_cos"]))
    out = []
    for rec in ranked[:max_out]:
        rec["n_seeds"] = len(rec.pop("parents"))
        out.append(rec)
    return out
