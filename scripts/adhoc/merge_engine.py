import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import MAX_GUESSES, SEPARATOR, parse_guesses
from scripts.adhoc.eval_merge import (
    DEFAULT_KEY_CACHE_PATH,
    compare_pair,
    score_submission,
    summarize,
)

RDLogger.DisableLog("rdApp.*")


def _ik(smiles: str, cache: dict[str, str]) -> str:
    if smiles not in cache:
        k = metric_key(smiles)
        cache[smiles] = k if k else f"raw:{smiles.strip()}"
    return cache[smiles]


def _formula(smiles: str, cache: dict[str, str]) -> str:
    if smiles not in cache:
        m = Chem.MolFromSmiles(smiles)
        cache[smiles] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
    return cache[smiles]


def load_sub_map(path: Path) -> dict[str, list[str]]:
    df = pl.read_csv(path, schema_overrides={"molecule_id": pl.String, "smiles": pl.String})
    return {mid: parse_guesses(raw)[:MAX_GUESSES] for mid, raw in df.select("molecule_id", "smiles").iter_rows()}


def load_s98_units(scored_dir: Path, n_units: int = 5) -> list[dict[str, dict]]:
    units = []
    for u in range(n_units):
        p = scored_dir / f"scored-{u}.parquet"
        if not p.exists():
            continue
        df = pl.read_parquet(p)
        umap = {}
        for mid, keys, smiles, scores, lse in df.select(
            "molecule_id", "keys", "smiles", "scores", "logsumexp"
        ).iter_rows():
            sc = np.asarray(scores, dtype=np.float64)
            if len(sc) == 0:
                continue
            mu = float(sc.mean())
            sd = max(float(sc.std(ddof=0)), 1e-6)
            floor_z = float((sc.min() - mu) / sd)
            k_to_z = {}
            k_to_rank = {}
            k_to_smi = {}
            for idx, (k, smi, s) in enumerate(zip(keys, smiles, sc, strict=True), start=1):
                kk = k if k else f"raw:{smi}"
                if kk not in k_to_z:
                    k_to_z[kk] = float((s - mu) / sd)
                    k_to_rank[kk] = idx
                    k_to_smi[kk] = smi
            margin_z = float((sc[0] - sc[1]) / sd) if len(sc) >= 2 else 0.0
            r1_k = keys[0] if keys[0] else f"raw:{smiles[0]}"
            umap[str(mid)] = {
                "r1_key": r1_k,
                "r1_smi": smiles[0],
                "margin_z": margin_z,
                "floor_z": floor_z,
                "k_to_z": k_to_z,
                "k_to_rank": k_to_rank,
                "k_to_smi": k_to_smi,
                "lse": float(lse),
            }
        units.append(umap)
    return units


def load_s98_novo(s98_dir: Path, n_units: int = 5) -> dict[str, list[dict]]:
    per_mol_raw: dict[str, dict[str, dict]] = {}
    for u in range(n_units):
        p = s98_dir / f"work-{u}" / "packs" / "joint" / "novo-masked-test.parquet"
        if not p.exists():
            continue
        df = pl.read_parquet(p)
        for mid, smis, cnts in df.select("molecule_id", "novo_smiles", "novo_counts").iter_rows():
            mid_s = str(mid)
            bucket = per_mol_raw.setdefault(mid_s, {})
            for smi, cnt in zip(smis or [], cnts or [], strict=True):
                if not smi:
                    continue
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                Chem.RemoveStereochemistry(m)
                ik = Chem.MolToInchiKey(m)[:14]
                if not ik:
                    continue
                rec = bucket.setdefault(ik, {"smiles": smi, "units": set(), "draws": 0})
                rec["units"].add(u)
                rec["draws"] += int(cnt)
    out = {}
    for mid, bucket in per_mol_raw.items():
        merged: dict[str, dict] = {}
        for v in bucket.values():
            if len(v["units"]) < 2:
                continue
            k = metric_key(v["smiles"])
            if not k:
                continue
            rec = merged.setdefault(k, {"key": k, "smiles": v["smiles"], "units": set(), "draws": 0})
            rec["units"].update(v["units"])
            rec["draws"] += v["draws"]
        items = [
            {
                "key": v["key"],
                "smiles": v["smiles"],
                "n_units": len(v["units"]),
                "draws": v["draws"],
            }
            for v in merged.values()
        ]
        items.sort(key=lambda x: (-x["n_units"], -x["draws"], x["key"]))
        out[mid] = items
    return out


def load_glacier5(path: Path | None) -> dict[str, dict[str, float]]:
    if path is None or not path.exists():
        return {}
    df = pl.read_parquet(path)
    out: dict[str, dict[str, float]] = {}
    for mid, mk, ent in df.select("molecule_id", "metric_key", "entropy").iter_rows():
        if mk and ent is not None and math.isfinite(float(ent)):
            d = out.setdefault(str(mid), {})
            prev = d.get(mk)
            if prev is None or float(ent) > prev:
                d[mk] = float(ent)
    return out


def s98_molecule_summary(
    mid: str, units: list[dict[str, dict]]
) -> dict:
    r1_counts: dict[str, int] = {}
    r1_smi: dict[str, str] = {}
    margins = []
    for u in units:
        rec = u.get(mid)
        if not rec:
            continue
        k = rec["r1_key"]
        r1_counts[k] = r1_counts.get(k, 0) + 1
        r1_smi.setdefault(k, rec["r1_smi"])
        margins.append(rec["margin_z"])
    if not r1_counts:
        return {"top_key": "", "top_smi": "", "c1": 0, "mean_margin_z": 0.0}
    top_k = max(r1_counts, key=lambda k: r1_counts[k])
    return {
        "top_key": top_k,
        "top_smi": r1_smi[top_k],
        "c1": r1_counts[top_k],
        "mean_margin_z": float(np.mean(margins)) if margins else 0.0,
    }


def s98_delta_z(mid: str, k_a: str, k_b: str, units: list[dict[str, dict]]) -> float:
    diffs = []
    for u in units:
        rec = u.get(mid)
        if not rec:
            continue
        za = rec["k_to_z"].get(k_a, rec["floor_z"])
        zb = rec["k_to_z"].get(k_b, rec["floor_z"])
        diffs.append(za - zb)
    return float(np.mean(diffs)) if diffs else 0.0


def s98_best_rank(mid: str, key: str, s98_list: list[str], ik_cache: dict[str, str]) -> int:
    for r, s in enumerate(s98_list, start=1):
        if _ik(s, ik_cache) == key:
            return r
    return 999


def fuse_ab_base(
    la: list[str],
    lb: list[str],
    is_weak: bool,
    ik_cache: dict[str, str],
    wa: float = 0.55,
    wb: float = 0.45,
    k_rrf: float = 2.0,
    keep_a: int = 7,
    nwb: bool = True,
) -> list[str]:
    scores: dict[str, float] = {}
    rep: dict[str, str] = {}
    for r, s in enumerate(la, 1):
        key = _ik(s, ik_cache)
        rep.setdefault(key, s)
        scores[key] = scores.get(key, 0.0) + wa / (k_rrf + r)
    for r, s in enumerate(lb, 1):
        key = _ik(s, ik_cache)
        rep.setdefault(key, s)
        scores[key] = scores.get(key, 0.0) + wb / (k_rrf + r)
    tail = [rep[key] for key, _ in sorted(scores.items(), key=lambda x: -x[1])]

    if keep_a >= 2 and la:
        ka = [_ik(s, ik_cache) for s in la]
        kb = [_ik(s, ik_cache) for s in lb]
        sb = set(kb)
        pins: dict[int, str] = {}
        for r, key in enumerate(ka, 1):
            if 2 <= r <= keep_a and key not in sb and key not in pins.values():
                pins[r] = key
        if pins:
            pk = set(pins.values())
            rest = [s for s in tail if _ik(s, ik_cache) not in pk]
            out: list[str] = []
            i, pos = 0, 1
            while len(out) < MAX_GUESSES and (i < len(rest) or any(p >= pos for p in pins)):
                if pos in pins:
                    out.append(rep[pins[pos]])
                elif i < len(rest):
                    out.append(rest[i])
                    i += 1
                else:
                    pos = min(p for p in pins if p >= pos)
                    out.append(rep[pins[pos]])
                pos += 1
            tail = out

    fused = tail[:MAX_GUESSES] or la[:MAX_GUESSES] or ["CCO"]
    if nwb and not is_weak and len(fused) >= 2 and len(la) >= 2 and len(lb) >= 2:
        a1, a2 = _ik(la[0], ik_cache), _ik(la[1], ik_cache)
        b1, b2 = _ik(lb[0], ik_cache), _ik(lb[1], ik_cache)
        if (
            a1 != b1
            and a1 == b2
            and b1 == a2
            and _ik(fused[0], ik_cache) == a1
            and _ik(fused[1], ik_cache) == b1
        ):
            fused[0], fused[1] = fused[1], fused[0]
    return fused


def merge_molecule(
    mid: str,
    la: list[str],
    lb: list[str],
    ls: list[str],
    lib_max: float,
    ext_r1_moved: bool,
    is_weak: bool,
    is_non_mh: bool,
    units: list[dict[str, dict]],
    novo_items: list[dict],
    gl5_map: dict[str, float],
    ik_cache: dict[str, str],
    fm_cache: dict[str, str],
    mode: str,
    cfg: dict,
) -> list[str]:
    if mode == "baseline_ab":
        return fuse_ab_base(la, lb, is_weak, ik_cache)

    wa = float(cfg.get("wa", 0.55))
    wb = float(cfg.get("wb", 0.45))
    k_rrf = float(cfg.get("k_rrf", 2.0))
    keep_a = int(cfg.get("keep_a", 7))
    lib_shield = float(cfg.get("lib_shield", 0.825))
    protected = (lib_max >= lib_shield) or ext_r1_moved

    base_fused = fuse_ab_base(la, lb, is_weak, ik_cache, wa=wa, wb=wb, k_rrf=k_rrf, keep_a=keep_a, nwb=True)
    if not la or not lb:
        return base_fused

    a1_k = _ik(la[0], ik_cache)
    b1_k = _ik(lb[0], ik_cache)
    s_info = s98_molecule_summary(mid, units)

    ws = 0.0
    if not protected:
        if mode.startswith("m1"):
            ws = float(cfg.get("ws_tail", 0.20))
        elif mode.startswith(("m2", "hybrid")):
            ws_max = float(cfg.get("ws_max", 0.25))
            sig = 1.0 / (1.0 + math.exp(-(s_info["mean_margin_z"] - 1.0)))
            ws = ws_max * (s_info["c1"] / max(len(units), 1)) * sig

    chosen_r1_smi = base_fused[0]
    chosen_r1_key = _ik(chosen_r1_smi, ik_cache)

    if not protected and a1_k != b1_k:
        if mode in ("m1_arb", "m1_full"):
            k_arb = int(cfg.get("k_arb", 5))
            ra = s98_best_rank(mid, a1_k, ls, ik_cache)
            rb = s98_best_rank(mid, b1_k, ls, ik_cache)
            if ra < rb and ra <= k_arb:
                chosen_r1_smi, chosen_r1_key = la[0], a1_k
            elif rb < ra and rb <= k_arb:
                chosen_r1_smi, chosen_r1_key = lb[0], b1_k
        elif mode in ("m2_arb", "m2_full", "hybrid_m3b_m2", "hybrid_m3b_m2_m4"):
            tau_arb = float(cfg.get("tau_arb", 0.35))
            dz = s98_delta_z(mid, a1_k, b1_k, units)
            if dz > tau_arb:
                chosen_r1_smi, chosen_r1_key = la[0], a1_k
            elif dz < -tau_arb:
                chosen_r1_smi, chosen_r1_key = lb[0], b1_k

        if mode in ("m3b_arb", "hybrid_m3b_m2", "hybrid_m3b_m2_m4") and gl5_map:
            fa = _formula(la[0], fm_cache)
            fb = _formula(lb[0], fm_cache)
            if fa and fa == fb and a1_k in gl5_map and b1_k in gl5_map:
                tau_gl = float(cfg.get("tau_gl", 0.03))
                dgl = gl5_map[a1_k] - gl5_map[b1_k]
                if dgl > tau_gl:
                    chosen_r1_smi, chosen_r1_key = la[0], a1_k
                elif dgl < -tau_gl:
                    chosen_r1_smi, chosen_r1_key = lb[0], b1_k

    if not protected and cfg.get("s98_r1_min_c1"):
        min_c1 = int(cfg["s98_r1_min_c1"])
        min_dz = float(cfg.get("s98_r1_min_dz", 1.5))
        sk = s_info["top_key"]
        if sk and sk != chosen_r1_key and s_info["c1"] >= min_c1:
            dz_s = s98_delta_z(mid, sk, chosen_r1_key, units)
            only_t2 = bool(cfg.get("s98_r1_only_in_top2", False))
            in_top2 = len(base_fused) >= 2 and _ik(base_fused[1], ik_cache) == sk
            if dz_s > min_dz and ((not only_t2) or in_top2):
                chosen_r1_smi, chosen_r1_key = s_info["top_smi"], sk

    scores: dict[str, float] = {}
    rep: dict[str, str] = {chosen_r1_key: chosen_r1_smi}
    for r, s in enumerate(la, 1):
        key = _ik(s, ik_cache)
        rep.setdefault(key, s)
        scores[key] = scores.get(key, 0.0) + wa / (k_rrf + r)
    for r, s in enumerate(lb, 1):
        key = _ik(s, ik_cache)
        rep.setdefault(key, s)
        scores[key] = scores.get(key, 0.0) + wb / (k_rrf + r)
    if ws > 0.0:
        for r, s in enumerate(ls, 1):
            key = _ik(s, ik_cache)
            rep.setdefault(key, s)
            scores[key] = scores.get(key, 0.0) + ws / (k_rrf + r)

    rest_keys = [k for k, _ in sorted(scores.items(), key=lambda x: -x[1]) if k != chosen_r1_key]
    tail = [chosen_r1_smi] + [rep[k] for k in rest_keys]

    if keep_a >= 2 and la:
        ka = [_ik(s, ik_cache) for s in la]
        kb = [_ik(s, ik_cache) for s in lb]
        sb = set(kb)
        pins: dict[int, str] = {}
        for r, key in enumerate(ka, 1):
            if 2 <= r <= keep_a and key != chosen_r1_key and key not in sb and key not in pins.values():
                pins[r] = key
        if pins:
            pk = set(pins.values())
            rest = [s for s in tail[1:] if _ik(s, ik_cache) not in pk]
            out = [chosen_r1_smi]
            i, pos = 0, 2
            while len(out) < MAX_GUESSES and (i < len(rest) or any(p >= pos for p in pins)):
                if pos in pins:
                    out.append(rep[pins[pos]])
                elif i < len(rest):
                    out.append(rest[i])
                    i += 1
                else:
                    pos = min(p for p in pins if p >= pos)
                    out.append(rep[pins[pos]])
                pos += 1
            tail = out

    fused = tail[:MAX_GUESSES]

    if not protected and cfg.get("r2_hedge", False) and s_info["c1"] >= int(cfg.get("r2_min_c1", 4)):
        sk = s_info["top_key"]
        if sk and sk != chosen_r1_key and len(fused) >= 2 and _ik(fused[1], ik_cache) != sk:
            fused = [fused[0], s_info["top_smi"]] + [s for s in fused[1:] if _ik(s, ik_cache) != sk]
            fused = fused[:MAX_GUESSES]

    if not protected and mode in ("m4_novo", "hybrid_m3b_m2_m4") and novo_items:
        have = {_ik(s, ik_cache) for s in fused}
        min_u = int(cfg.get("novo_min_units", 2))
        max_ins = int(cfg.get("novo_max_ins", 2))
        ins_at = int(cfg.get("novo_at", 3))
        picked = []
        for item in novo_items:
            if len(picked) >= max_ins:
                break
            if item["key"] in have:
                continue
            if item["n_units"] < min_u:
                continue
            if gl5_map and item["key"] in gl5_map:
                tail_gl = [gl5_map[_ik(s, ik_cache)] for s in fused[2:10] if _ik(s, ik_cache) in gl5_map]
                if tail_gl and gl5_map[item["key"]] < float(np.median(tail_gl)):
                    continue
            picked.append(item["smiles"])
            have.add(item["key"])
        if picked:
            pos = min(ins_at - 1, len(fused))
            fused = (fused[:pos] + picked + fused[pos:])[:MAX_GUESSES]

    if not protected and mode in ("m3b_iso", "m3b_arb", "hybrid_m3b_m2", "hybrid_m3b_m2_m4") and gl5_map and cfg.get("iso_rerank", False):
        only_non_mh = bool(cfg.get("iso_only_non_mh", True))
        if (not only_non_mh) or is_non_mh:
            w_gl = float(cfg.get("w_gl", 0.5))
            lock_top = int(cfg.get("iso_lock", 0))
            n = len(fused)
            fms = [_formula(s, fm_cache) for s in fused]
            base = np.array([1.0 / (i + 1) for i in range(n)], dtype=np.float64)
            order = list(range(n))
            for fm in sorted(set(fms)):
                if not fm:
                    continue
                slots = [i for i, f in enumerate(fms) if f == fm and i >= lock_top]
                if len(slots) < 2:
                    continue
                vals = np.array([gl5_map.get(_ik(fused[i], ik_cache), np.nan) for i in slots], dtype=np.float64)
                ok = np.isfinite(vals)
                if ok.sum() < 2:
                    continue
                sd = float(vals[ok].std(ddof=1))
                if sd < 1e-8:
                    continue
                b_sub = np.array([base[i] for i in slots], dtype=np.float64)
                b_sd = float(b_sub.std(ddof=1))
                zb = (b_sub - b_sub.mean()) / b_sd if b_sd > 1e-8 else np.zeros(len(slots), dtype=np.float64)
                zg = np.zeros(len(slots), dtype=np.float64)
                zg[ok] = (vals[ok] - vals[ok].mean()) / sd
                sc = zb + w_gl * zg
                new_slots = [slots[j] for j in np.argsort(-sc, kind="stable")]
                for oi, ni in zip(slots, new_slots, strict=True):
                    order[oi] = ni
            fused = [fused[i] for i in order]

    deduped, seen = [], set()
    for s in fused:
        k = _ik(s, ik_cache)
        if k not in seen:
            seen.add(k)
            deduped.append(s)
    return deduped[:MAX_GUESSES] or ["CCO"]


class MergeEngineCLI(CLISettings):
    model_config = describe("Run and evaluate non-naive merge sweeps on bench-main")

    bench: Path = Field(default=Path("outputs/experiments/team-merge/bench-main"))
    branch_a: Path = Field(description="Branch A submission CSV")
    branch_b: Path = Field(description="Branch B submission CSV")
    s98_dir: Path = Field(description="Directory containing submission-s98.csv, scored/, work-{0..4}")
    evidence: Path = Field(description="frozen_candidate_evidence.parquet from CentralyDS")
    glacier5: Path | None = Field(default=None, description="Optional 5-fold GLACIER scores parquet")
    ext_pre: Path | None = Field(default=None, description="Optional submission_pre_apex_extlib.csv")
    ext_post: Path | None = Field(default=None, description="Optional submission_before_vt.csv")
    output_dir: Path = Field(description="Directory to write sweep submissions and reports")

    def cli_cmd(self) -> None:
        out_dir = self.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = pl.read_parquet(self.bench / "metadata.parquet")
        la_map = load_sub_map(self.branch_a)
        lb_map = load_sub_map(self.branch_b)
        ls_map = load_sub_map(self.s98_dir / "submission-s98.csv")
        units = load_s98_units(self.s98_dir / "scored")
        novo_map = load_s98_novo(self.s98_dir)
        gl5_all = load_glacier5(self.glacier5)

        ev = pl.read_parquet(self.evidence, columns=["molecule_id", "library_max"])
        libmax_map = dict(
            ev.with_columns(pl.col("molecule_id").cast(pl.String))
            .group_by("molecule_id")
            .agg(pl.col("library_max").max())
            .iter_rows()
        )
        ext_pre_map = load_sub_map(self.ext_pre) if self.ext_pre and self.ext_pre.exists() else {}
        ext_post_map = load_sub_map(self.ext_post) if self.ext_post and self.ext_post.exists() else {}

        ik_cache: dict[str, str] = {}
        if DEFAULT_KEY_CACHE_PATH.is_file():
            for s, k in pl.read_parquet(DEFAULT_KEY_CACHE_PATH).select("smiles", "key").iter_rows():
                ik_cache[str(s)] = str(k) if k else f"raw:{str(s).strip()}"
        fm_cache: dict[str, str] = {}
        mids = meta["molecule_id"].to_list()
        pos_only_map = dict(meta.select("molecule_id", "is_pos_only").iter_rows())
        adducts_map = dict(meta.select("molecule_id", "adducts").iter_rows())

        arms = [
            ("baseline_ab", "baseline_ab", {}),
            ("m1_arb_k5_ws020", "m1_full", {"k_arb": 5, "ws_tail": 0.20, "r2_hedge": False}),
            ("m1_arb_k5_r2hedge", "m1_full", {"k_arb": 5, "ws_tail": 0.20, "r2_hedge": True, "r2_min_c1": 4}),
            ("m2_arb_t035_ws025", "m2_full", {"tau_arb": 0.35, "ws_max": 0.25, "r2_hedge": False}),
            ("m2_arb_t050_ws020", "m2_full", {"tau_arb": 0.50, "ws_max": 0.20, "r2_hedge": False}),
            ("m2_arb_t035_r2hedge", "m2_full", {"tau_arb": 0.35, "ws_max": 0.25, "r2_hedge": True, "r2_min_c1": 4}),
            ("m2_t12_c4_dz10", "m2_full", {"tau_arb": 0.35, "ws_max": 0.20, "r2_hedge": True, "r2_min_c1": 4, "s98_r1_min_c1": 4, "s98_r1_min_dz": 1.0, "s98_r1_only_in_top2": True}),
            ("m2_r1_c5_dz20", "m2_full", {"tau_arb": 0.35, "ws_max": 0.20, "r2_hedge": True, "r2_min_c1": 4, "s98_r1_min_c1": 5, "s98_r1_min_dz": 2.0, "s98_r1_only_in_top2": False}),
            ("m3b_arb_only", "m3b_arb", {"tau_gl": 0.03, "iso_rerank": False}),
            ("m3b_arb_nonmh_iso", "m3b_arb", {"tau_gl": 0.03, "iso_rerank": True, "iso_only_non_mh": True, "w_gl": 0.5, "iso_lock": 0}),
            ("m3b_all_iso_05", "m3b_arb", {"tau_gl": 0.03, "iso_rerank": True, "iso_only_non_mh": False, "w_gl": 0.5, "iso_lock": 0}),
            ("m3b_all_iso_r2only", "m3b_arb", {"tau_gl": 0.03, "iso_rerank": True, "iso_only_non_mh": False, "w_gl": 0.5, "iso_lock": 1}),
            ("m4_novo_u2_at3", "m4_novo", {"novo_min_units": 2, "novo_max_ins": 2, "novo_at": 3}),
            ("hybrid_m3b_m2", "hybrid_m3b_m2", {"tau_arb": 0.35, "ws_max": 0.25, "tau_gl": 0.03, "iso_rerank": True, "iso_only_non_mh": True, "w_gl": 0.5, "iso_lock": 0}),
            ("hybrid_m3b_m2_m4", "hybrid_m3b_m2_m4", {"tau_arb": 0.35, "ws_max": 0.25, "tau_gl": 0.03, "iso_rerank": True, "iso_only_non_mh": True, "w_gl": 0.5, "iso_lock": 0, "novo_min_units": 2, "novo_max_ins": 2, "novo_at": 3}),
        ]

        key_cache: dict[str, str | None] = {}
        base_scored = None
        results = {}
        for name, mode, cfg in arms:
            rows = []
            for mid in mids:
                la = la_map.get(mid, [])
                lb = lb_map.get(mid, [])
                ls = ls_map.get(mid, [])
                lm = float(libmax_map.get(mid, 0.0) or 0.0)
                epre = ext_pre_map.get(mid, [])
                epost = ext_post_map.get(mid, [])
                ext_moved = bool(epre and epost and _ik(epre[0], ik_cache) != _ik(epost[0], ik_cache))
                is_weak = (lm < 0.825) and (not ext_moved) and bool(pos_only_map.get(mid, False))
                is_non_mh = "[M+H]+" not in str(adducts_map.get(mid, ""))
                fused = merge_molecule(
                    mid, la, lb, ls, lm, ext_moved, is_weak, is_non_mh,
                    units, novo_map.get(mid, []), gl5_all.get(mid, {}),
                    ik_cache, fm_cache, mode, cfg,
                )
                rows.append((mid, SEPARATOR.join(fused)))
            sub_p = out_dir / f"sub-{name}.csv"
            pl.DataFrame(rows, schema=["molecule_id", "smiles"], orient="row").write_csv(sub_p)
            sc_df = score_submission(meta, sub_p, key_cache)
            if name == "baseline_ab":
                base_scored = sc_df
            rec = {"summary": summarize(sc_df)}
            if base_scored is not None and name != "baseline_ab":
                rec["paired"] = compare_pair(base_scored, sc_df)
            results[name] = rec
            sz = rec["summary"]["strict_zero_all"]["mrr25"]
            c1 = rec["summary"]["by_stratum"]["class1_timstof"]["mrr25"]
            ov = rec["summary"]["overall"]["mrr25"]
            print(f"[{name:22s}] overall={ov:.5f} | strict_zero={sz:.5f} | class1_tims={c1:.5f}", flush=True)

        (out_dir / "sweep_report.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    CliApp.run(MergeEngineCLI)
