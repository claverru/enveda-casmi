from __future__ import annotations

import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from enveda_casmi.chemistry import ELEMENTS, formula_counts
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.specsearch.grammar import metric_and_ik14

ALLOWED_SYMBOLS = frozenset(ELEMENTS)
CRV2_BATCH = 1
SEED_BASE = 4308
HASH_CHUNK = 8 * 1024 * 1024


def row_seed(seed: int, fold: int, mid: str, kind: str, index: int) -> int:
    return int(
        hashlib.sha256(f"{seed}:{fold}:{mid}:{kind}:{index}".encode()).hexdigest()[:7],
        16,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(text: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _check_deadline(deadline: float | None, stage: str) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.time()
    if remaining <= 5.0:
        raise TimeoutError(f"phase4_specsearch: deadline reached before {stage} ({remaining:.1f}s left)")
    return remaining


def _ensure_specflux_import(specflux_dir: Path) -> None:
    spec = importlib.util.find_spec("enveda_casmi.specflux")
    if spec is not None:
        if not os.environ.get("ENVEDA_SPECFLUX_PKG") and spec.submodule_search_locations:
            os.environ["ENVEDA_SPECFLUX_PKG"] = str(
                Path(next(iter(spec.submodule_search_locations))).parent.resolve()
            )
        return
    import enveda_casmi

    candidates = [
        specflux_dir / "code" / "enveda_casmi",
        specflux_dir.parent / "code" / "enveda_casmi",
    ]
    for cand in candidates:
        if (cand / "specflux").is_dir():
            cand_s = str(cand.resolve())
            if cand_s not in enveda_casmi.__path__:
                enveda_casmi.__path__.append(cand_s)
            os.environ["ENVEDA_SPECFLUX_PKG"] = cand_s
            return
    raise ModuleNotFoundError(
        f"phase4_specsearch: enveda_casmi.specflux not found in sys.path or {specflux_dir}/code/enveda_casmi"
    )


def _heavy_formula_key(mol: Chem.Mol) -> tuple[tuple[int, int], ...]:
    cnt = Counter(a.GetAtomicNum() for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    return tuple(sorted(cnt.items()))


def _formula_str_from_vec(vec: np.ndarray) -> str:
    elems = ("H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I")
    m = {e: int(v) for e, v in zip(elems, vec, strict=True) if int(v) > 0}
    if "C" in m:
        order = ("C", "H", "Br", "Cl", "F", "I", "N", "O", "P", "S")
    else:
        order = ("Br", "Cl", "F", "H", "I", "N", "O", "P", "S")
    return "".join(f"{e}{m[e] if m[e] > 1 else ''}" for e in order if e in m)


def _safe_formula_counts(mol: Chem.Mol) -> tuple[int, ...] | None:
    if any(a.GetSymbol() not in ALLOWED_SYMBOLS for a in mol.GetAtoms()):
        return None
    try:
        return tuple(int(v) for v in formula_counts(mol).tolist())
    except KeyError:
        return None


def _load_specflux_queries(test_parquet: Path, wanted: set[str]) -> dict[str, list[dict]]:
    import polars as pl

    sc = pl.scan_parquet(test_parquet)
    names = set(sc.collect_schema().names())
    cols = [
        c
        for c in (
            "molecule_id",
            "adduct",
            "precursor_mz",
            "instrument_type",
            "collision_energy_ev",
            "collision_energy_orig",
            "ms2_mzs",
            "ms2_normalized_intensities",
        )
        if c in names
    ]
    spec_df = (
        sc.select(cols)
        .with_columns(pl.col("molecule_id").cast(pl.String))
        .filter(pl.col("molecule_id").is_in(sorted(wanted)))
        .collect()
    )
    q_by_mid: dict[str, list[dict]] = {}
    for row in spec_df.iter_rows(named=True):
        mid = str(row["molecule_id"])
        add = row.get("adduct") or "[M+H]+"
        raw_pmz = row.get("precursor_mz")
        if raw_pmz is None:
            continue
        pmz = float(raw_pmz)
        if not math.isfinite(pmz) or pmz <= 0.0:
            continue
        raw_mzs = row.get("ms2_mzs")
        raw_ints = row.get("ms2_normalized_intensities")
        if raw_mzs is None or raw_ints is None:
            continue
        mzs = np.asarray(raw_mzs, dtype=np.float32)
        ints = np.asarray(raw_ints, dtype=np.float32)
        if mzs.ndim != 1 or ints.ndim != 1 or len(mzs) == 0 or len(mzs) != len(ints):
            continue
        fin = np.isfinite(mzs) & np.isfinite(ints)
        if not bool(fin.any()):
            continue
        mzs = mzs[fin]
        ints = ints[fin]
        inst = str(row.get("instrument_type") or "")
        ce_ev = row.get("collision_energy_ev") or []
        ce_orig = str(row.get("collision_energy_orig") or "")
        act = "EAD" if ("EAD" in ce_orig.upper() or "EAD" in inst.upper()) else "CID"
        q_by_mid.setdefault(mid, []).append(
            {
                "adduct": add,
                "activation": act,
                "instrument": inst,
                "timstof": "tims" in inst.lower(),
                "precursor_mz": pmz,
                "mzs": mzs,
                "intensities": ints,
                "ce_steps": list(ce_ev),
            }
        )
    return q_by_mid


def _load_crv2_fold(checkpoint: Path, experiment: Path, device):
    import torch

    from enveda_casmi.ranking.model import CleavageRanker, RankerSettings

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = dict(saved["settings"])
    cfg["experiment"] = str(experiment)
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save({"config": saved["graph_config"]}, tmp.name)
        cfg["graph_weights"] = tmp.name
        options = RankerSettings.model_validate(cfg)
        model = CleavageRanker(options, pretrained=False)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()


def _score_groups_crv2(
    groups: list[dict],
    spec_map: dict,
    crv2_dir: Path,
    folds: tuple[int, ...],
    device,
) -> tuple[dict[tuple[str, int], list[float]], int, float, float]:
    import torch

    from enveda_casmi.ranking.dataset import NO_RANK, assemble, collate, heavy_signature

    t0 = time.perf_counter()
    items = []
    valid_groups = []
    for g in groups:
        mid = g["mid"]
        if mid not in spec_map:
            continue
        cleavages = g["cleavages"]
        if any(c is None for c in cleavages):
            continue
        if len({heavy_signature(c.graph) for c in cleavages}) != 1:
            continue
        items.append(
            assemble(
                cleavages,
                spec_map[mid],
                0,
                False,
                np.full(len(cleavages), NO_RANK, np.int32),
            )
        )
        valid_groups.append(g)

    if not items:
        return {}, 0, 0.0, 0.0

    experiment = crv2_dir / "config" / "baseline.yaml"
    acc = [np.zeros(len(g["smiles"]), dtype=np.float64) for g in valid_groups]
    nonfinite = 0
    infer_s = 0.0

    for fold in folds:
        model = _load_crv2_fold(
            crv2_dir / f"fold{fold}" / "cleavage-ranker.pt", experiment, device
        )
        t_inf = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, len(items), CRV2_BATCH):
                chunk = items[start : start + CRV2_BATCH]
                batch = {
                    k: (v.to(device) if torch.is_tensor(v) else v)
                    for k, v in collate(chunk).items()
                }
                vals, _ = model(batch)
                for offset in range(len(chunk)):
                    g_idx = start + offset
                    k_len = len(valid_groups[g_idx]["smiles"])
                    arr = vals[offset, :k_len].float().cpu().numpy()
                    if not np.all(np.isfinite(arr)):
                        nonfinite += int((~np.isfinite(arr)).sum())
                    acc[g_idx] += arr / float(len(folds))
        infer_s += time.perf_counter() - t_inf
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    scores = {
        (g["mid"], g["group_id"]): acc[idx].tolist()
        for idx, g in enumerate(valid_groups)
    }
    return scores, nonfinite, round(time.perf_counter() - t0, 2), round(infer_s, 2)


def _resolve_pc_weights(weights: Path, expected_sha: str = "") -> list[Path]:
    if weights.is_dir():
        paths = sorted(p for p in weights.glob("*.pt") if p.is_file())
        if not paths:
            raise FileNotFoundError(f"phase4_specsearch: no .pt files in {weights}")
    elif weights.is_file():
        paths = [weights]
    else:
        raise FileNotFoundError(f"phase4_specsearch: missing pc_weights: {weights}")
    if expected_sha:
        sha_map = {p.name: _sha256_file(p) for p in paths}
        if "=" in expected_sha:
            want: dict[str, str] = {}
            for tok in expected_sha.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                k, v = tok.split("=", 1)
                want[k.strip()] = v.strip()
            if set(want.keys()) != set(sha_map.keys()):
                raise RuntimeError(
                    f"phase4_specsearch: pc weights set mismatch: {sorted(sha_map.keys())} != {sorted(want.keys())}"
                )
            for k, v in want.items():
                if sha_map[k] != v:
                    raise RuntimeError(
                        f"phase4_specsearch: pc weights sha mismatch for {k}: {sha_map[k]} != {v}"
                    )
        else:
            if len(paths) != 1:
                raise RuntimeError("phase4_specsearch: single pc_expected_sha for multi-fold weights")
            only = paths[0].name
            if sha_map[only] != expected_sha:
                raise RuntimeError(
                    f"phase4_specsearch: pc weights sha mismatch: {sha_map[only]} != {expected_sha}"
                )
    return paths


def _score_tasks_pc(
    tasks: list[tuple[tuple, list, dict]],
    weights: Path,
    experiment: Path,
    device,
    expected_sha: str = "",
    batch_size: int = 2,
    deadline: float | None = None,
) -> tuple[dict[tuple, list[float]], int, float, float, int]:
    import torch

    from enveda_casmi.ranking.contrastive import ContrastiveSettings, PointwiseCleavageScorer
    from enveda_casmi.ranking.contrastive_data import assemble_pointwise, collate_eval
    from enveda_casmi.ranking.model import listed

    paths = _resolve_pc_weights(weights, expected_sha)
    if not tasks:
        return {}, 0, 0.0, 0.0, len(paths)
    t0 = time.perf_counter()
    models = []
    for p in paths:
        saved = torch.load(p, map_location="cpu", weights_only=False)
        opts = ContrastiveSettings.model_validate(saved["settings"]["model"]).model_copy(
            update={"experiment": experiment}
        )
        model = PointwiseCleavageScorer(opts, pretrained=False, graph_config=saved.get("graph_config"))
        model.load_state_dict(saved["state_dict"], strict=True)
        models.append(model.to(device).eval())
        del saved

    out: dict[tuple, list[float]] = {}
    nonfinite = 0
    n_folds = float(len(models))
    t_inf = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(tasks), max(1, batch_size)):
            _check_deadline(deadline, "pointwise_cleavage")
            chunk = tasks[start : start + max(1, batch_size)]
            items = [assemble_pointwise(clvs, sp, 0, False) for _, clvs, sp in chunk]
            batch = {
                k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in collate_eval(items).items()
            }
            n_items, slots = batch["candidate_valid"].shape
            rows = batch["valid_rows"]
            owner = batch["valid_owner"]
            grid_sum = np.zeros((n_items, slots), dtype=np.float64)
            for model in models:
                spec = model.encode_spectra(batch)
                _, atoms, edges, z_m = model.encode_graphs(
                    batch["atoms"], batch["bonds"], batch["hydrogens"], batch["atom_mask"]
                )
                flat_sc, _, _ = model.score_from_encoded(spec, owner, batch, atoms, edges, z_m)
                grid_f = listed(flat_sc, rows, n_items, slots).float().cpu().numpy()
                for idx, (_, clvs, _) in enumerate(chunk):
                    arr_f = grid_f[idx, : len(clvs)]
                    if not np.all(np.isfinite(arr_f)):
                        nonfinite += int((~np.isfinite(arr_f)).sum())
                grid_sum += grid_f.astype(np.float64)
            grid_mean = grid_sum / n_folds
            for idx, (key, clvs, _) in enumerate(chunk):
                arr = grid_mean[idx, : len(clvs)]
                if nonfinite == 0 and not np.all(np.isfinite(arr)):
                    nonfinite += int((~np.isfinite(arr)).sum())
                out[key] = arr.astype(np.float64).tolist()
    infer_s = time.perf_counter() - t_inf
    del models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, nonfinite, round(time.perf_counter() - t0, 2), round(infer_s, 2), len(paths)


def _build_pc_single_group(
    cand_smi: str,
    base_smis: list[str],
    clv_cache: dict[str, object],
    exclude_cand: bool = False,
) -> tuple[list, int] | None:
    from enveda_casmi.ranking.cleavage import cleavage_of
    from enveda_casmi.ranking.dataset import heavy_signature

    if cand_smi not in clv_cache:
        clv_cache[cand_smi] = cleavage_of(cand_smi)
    cand_cl = clv_cache[cand_smi]
    if cand_cl is None:
        return None
    csig = heavy_signature(cand_cl.graph)
    cand_rk = None
    if exclude_cand:
        cm = Chem.MolFromSmiles(cand_smi)
        if cm is not None:
            try:
                cand_rk = Chem.MolToInchiKey(cm)[:14]
            except (ValueError, RuntimeError, TypeError):
                cand_rk = None
    db_clvs = []
    for bs in base_smis[:25]:
        if exclude_cand and bs == cand_smi:
            continue
        if exclude_cand and cand_rk:
            bm = Chem.MolFromSmiles(bs)
            if bm is not None:
                try:
                    if Chem.MolToInchiKey(bm)[:14] == cand_rk:
                        continue
                except (ValueError, RuntimeError, TypeError):
                    pass
        if bs not in clv_cache:
            clv_cache[bs] = cleavage_of(bs)
        bcl = clv_cache[bs]
        if bcl is not None and heavy_signature(bcl.graph) == csig:
            db_clvs.append(bcl)
    if not db_clvs:
        return None
    return db_clvs + [cand_cl], len(db_clvs)


def _build_joint_groups(
    mids: list[str],
    base_lists: dict[str, list[str]],
    ss_by_mid: dict[str, list[dict]],
    e180_only: frozenset[str],
    min_sf_delta: float,
    min_sf_raw: float,
    min_d_bern: float,
    min_db_rivals: int,
    max_ss_per_group: int = 8,
    centroid_min_seeds: int = 4,
    centroid_min_s98: int = 2,
    centroid_min_w_inv: float = 0.90,
    centroid_sf_min: float = -0.05,
    centroid_sf_raw_min: float = 0.90,
) -> tuple[list[dict], int, float]:
    from enveda_casmi.ranking.cleavage import cleavage_of
    from enveda_casmi.ranking.dataset import heavy_signature

    t0 = time.perf_counter()
    joint_groups: list[dict] = []
    nonfinite_sf = 0
    key_cache: dict[str, tuple[str | None, str | None]] = {}

    def cached_keys(smi: str) -> tuple[str | None, str | None]:
        got = key_cache.get(smi)
        if got is None:
            got = metric_and_ik14(smi)
            key_cache[smi] = got
        return got

    for mid in mids:
        passing: list[dict] = []
        for c in ss_by_mid.get(mid, ()):
            if c.get("op") == "rgroup_graft":
                continue
            sf_d = float(c.get("sf_delta", float("nan")))
            sf_r = float(c.get("sf_raw", float("nan")))
            d_b = float(c.get("d_bern_max", float("nan")))
            n_s = int(c.get("n_seeds", 0))
            n_s98 = int(c.get("n_s98", 0))
            w_inv = float(c.get("w_inv", 0.0))
            if not (math.isfinite(sf_d) and math.isfinite(sf_r) and math.isfinite(d_b)):
                nonfinite_sf += 1
                continue
            ok_a = sf_d >= min_sf_delta and sf_r >= min_sf_raw
            ok_b = (
                centroid_min_seeds > 0
                and n_s >= centroid_min_seeds
                and n_s98 >= centroid_min_s98
                and w_inv >= centroid_min_w_inv
                and sf_d >= centroid_sf_min
                and sf_r >= centroid_sf_raw_min
            )
            if (ok_a or ok_b) and d_b >= min_d_bern:
                passing.append(c)
        if not passing:
            continue
        passing.sort(
            key=lambda c: (
                -float(c["sf_delta"]),
                -float(c["sf_raw"]),
                -float(c["d_bern_max"]),
                str(c["smiles"]),
            )
        )
        cand_mfs: set[str] = set()
        cand_parsed: list[tuple[dict, str | None, str, str]] = []
        for cand in passing:
            csmi = str(cand["smiles"])
            mk, rk = cached_keys(csmi)
            if not rk or (mk and mk in e180_only) or rk in e180_only:
                continue
            mol = Chem.MolFromSmiles(csmi)
            if mol is None:
                continue
            mf_str = rdMolDescriptors.CalcMolFormula(mol)
            cand_mfs.add(mf_str)
            cand_parsed.append((cand, mk, rk, mf_str))
        if not cand_parsed:
            continue

        smis = base_lists.get(mid, [])
        existing_raw: set[str] = set()
        db_by_f_sig: dict[tuple[str, tuple], list[tuple[int, str, object]]] = {}
        for pos, smi in enumerate(smis):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            try:
                rk_fast = Chem.MolToInchiKey(mol)[:14]
            except (ValueError, RuntimeError, TypeError):
                rk_fast = None
            if rk_fast:
                existing_raw.add(rk_fast)
            mf_str = rdMolDescriptors.CalcMolFormula(mol)
            if mf_str not in cand_mfs:
                continue
            cl = cleavage_of(smi)
            if cl is None:
                continue
            sig = heavy_signature(cl.graph)
            db_by_f_sig.setdefault((mf_str, sig), []).append((pos, smi, cl))

        novel_by_f_sig: dict[tuple[str, tuple], list[tuple[dict, object]]] = {}
        seen_novel: set[str] = set()
        seen_novel_mk: set[str] = set()
        for cand, mk, rk, mf_str in cand_parsed:
            if rk in existing_raw:
                continue
            if rk in seen_novel or (mk and mk in seen_novel_mk):
                continue
            cl = cleavage_of(str(cand["smiles"]))
            if cl is None:
                continue
            sig = heavy_signature(cl.graph)
            if len(db_by_f_sig.get((mf_str, sig), ())) < min_db_rivals:
                continue
            seen_novel.add(rk)
            if mk:
                seen_novel_mk.add(mk)
            lst = novel_by_f_sig.setdefault((mf_str, sig), [])
            if len(lst) < max_ss_per_group:
                rec = dict(cand)
                rec["key"] = mk or rk
                rec["raw_ik14"] = rk
                lst.append((rec, cl))

        gid = 0
        for (mf_str, sig), ss_pairs in sorted(novel_by_f_sig.items()):
            db_rows = db_by_f_sig[(mf_str, sig)]
            db_slice = db_rows[:24]
            if len(db_slice) < min_db_rivals:
                continue
            db_smis = [s for _, s, _ in db_slice]
            db_clvs = [cl for _, _, cl in db_slice]
            for cand_rec, cand_cl in ss_pairs:
                joint_groups.append(
                    {
                        "mid": mid,
                        "group_id": gid,
                        "mf": mf_str,
                        "n_db": len(db_slice),
                        "smiles": db_smis + [cand_rec["smiles"]],
                        "cleavages": db_clvs + [cand_cl],
                        "ss_meta": [cand_rec],
                    }
                )
                gid += 1
    return joint_groups, nonfinite_sf, round(time.perf_counter() - t0, 2)


def _is_base_tautomer_dup(
    cand: dict,
    base_smis: list[str],
    key_cache: dict[str, tuple[str | None, str | None]],
) -> bool:
    csmi = str(cand["smiles"])
    cmol = Chem.MolFromSmiles(csmi)
    if cmol is None:
        return True
    cmk = cand.get("key")
    crk = cand.get("raw_ik14")
    if not crk or not cmk:
        got = key_cache.get(csmi)
        if got is None:
            got = metric_and_ik14(csmi)
            key_cache[csmi] = got
        cmk, crk = got
    if not crk:
        return True
    chkey = _heavy_formula_key(cmol)
    for s in base_smis:
        om = Chem.MolFromSmiles(s)
        if om is None:
            continue
        try:
            ork = Chem.MolToInchiKey(om)[:14]
        except (ValueError, RuntimeError, TypeError):
            ork = None
        if ork and ork == crk:
            return True
        if _heavy_formula_key(om) == chkey:
            got = key_cache.get(s)
            if got is None:
                got = metric_and_ik14(s)
                key_cache[s] = got
            omk, ork2 = got
            if (cmk and omk and omk == cmk) or (ork2 and ork2 == crk):
                return True
    return False


def _pick_best_candidate(
    rows: list[dict],
    sf_min: float,
    sf_raw_min: float,
    d_bern_min: float,
    cr_rel_tau: float,
    min_db_rivals: int,
    centroid_min_seeds: int = 4,
    centroid_min_s98: int = 2,
    centroid_min_w_inv: float = 0.90,
    centroid_sf_min: float = -0.05,
    centroid_sf_raw_min: float = 0.90,
    centroid_cr_rel_tau: float = -1.00,
    base_smis: list[str] | None = None,
    key_cache: dict[str, tuple[str | None, str | None]] | None = None,
    pc_rank_w: float = 0.0,
    pc_rel_min: float | None = None,
) -> dict | None:
    def rank_key(r: dict) -> tuple:
        pc_term = (
            pc_rank_w * float(r["pc_rel"])
            if (pc_rank_w != 0.0 and r.get("pc_rel") is not None and math.isfinite(float(r["pc_rel"])))
            else 0.0
        )
        return (
            -(
                float(r["rel_margin"])
                + pc_term
                + 6.0 * float(r["sf_delta"])
                + 0.1 * float(r["d_bern_max"])
            ),
            -float(r["sf_raw"]),
            -int(r.get("n_seeds", 0)),
            str(r["smiles"]),
        )

    def pc_ok(c: dict) -> bool:
        if pc_rel_min is None:
            return True
        v = c.get("pc_rel")
        return v is not None and math.isfinite(float(v)) and float(v) >= pc_rel_min

    kc = key_cache if key_cache is not None else {}

    def first_novel(pool: list[dict], branch: str) -> dict | None:
        pool.sort(key=rank_key)
        for cand in pool:
            if base_smis is not None and _is_base_tautomer_dup(cand, base_smis, kc):
                continue
            best = dict(cand)
            best["branch"] = branch
            return best
        return None

    pool_a = [
        c
        for c in rows
        if c.get("op") != "rgroup_graft"
        and int(c.get("n_db", 0)) >= min_db_rivals
        and float(c["sf_delta"]) >= sf_min
        and float(c["sf_raw"]) >= sf_raw_min
        and float(c["d_bern_max"]) >= d_bern_min
        and float(c["rel_margin"]) >= cr_rel_tau
        and pc_ok(c)
    ]
    if pool_a:
        got = first_novel(pool_a, "A")
        if got is not None:
            return got

    if centroid_min_seeds > 0:
        pool_b = [
            c
            for c in rows
            if c.get("op") != "rgroup_graft"
            and int(c.get("n_db", 0)) >= min_db_rivals
            and int(c.get("n_seeds", 0)) >= centroid_min_seeds
            and int(c.get("n_s98", 0)) >= centroid_min_s98
            and float(c.get("w_inv", 0.0)) >= centroid_min_w_inv
            and float(c["sf_delta"]) >= centroid_sf_min
            and float(c["sf_raw"]) >= centroid_sf_raw_min
            and float(c["d_bern_max"]) >= d_bern_min
            and float(c["rel_margin"]) >= centroid_cr_rel_tau
            and pc_ok(c)
        ]
        if pool_b:
            got = first_novel(pool_b, "B")
            if got is not None:
                return got

    return None


def _read_submission(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    order: list[str] = []
    lists: dict[str, list[str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, strict=True):
            mid = str(row["molecule_id"])
            smis = [s for s in row["smiles"].split(";") if s]
            if not smis:
                raise ValueError(f"phase4_specsearch: empty submission list for {mid}")
            order.append(mid)
            lists[mid] = smis
    return order, lists


def _write_submission(order: list[str], lists: dict[str, list[str]], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["molecule_id", "smiles"])
        for mid in order:
            w.writerow([mid, ";".join(lists[mid])])
    os.replace(tmp, dst)


class Phase4SpecSearchCLI(CLISettings):
    model_config = describe(
        "Standalone Phase-4 SpecSearch runner with 3-modality guard, parent-first arbitration, and OFF parity"
    )

    test: Path = Field(description="Path to test.parquet")
    submission_in: Path = Field(description="Input submission CSV (post-E-288)")
    submission_out: Path = Field(description="Output submission CSV")
    audit_in: Path = Field(description="Input common25_audit.csv with library_max")
    fpmax_npz: Path = Field(description="Input E-288 safe_inputs.npz with 5-fold FP-Max probs and formulas")
    e180_keys: Path = Field(description="JSON list of Enveda-180-only keys")
    ref_dir: Path = Field(description="Path to class3-index-v1 directory")
    specflux_dir: Path = Field(description="Path to specflux-w4-5fold dataset directory")
    crv2_dir: Path = Field(description="Path to cleavage-ranker-v2-5fold dataset directory")
    out: Path = Field(description="Output directory for audit CSV and status JSON")
    parent_audit_in: Path | None = Field(default=None, description="Optional E-288 phase4_safe_audit.csv for parent-first arbitration")
    enabled: bool = Field(default=True, description="Disable with --no-enabled for exact byte-for-byte parity")
    deadline: float | None = Field(default=None, description="Optional Unix timestamp deadline")
    lib_tau: float = Field(default=0.825, description="C1 library lock threshold")
    smoke_max_mols: int = Field(default=50, ge=0, description="Run GPU smoke on all active mols when <= this")
    folds: tuple[int, ...] = Field(default=(0, 1, 2, 3, 4), min_length=1, description="SpecFlux and CRv2 folds")
    workers: int = Field(default=4, ge=1, le=8, description="CPU worker processes")
    threads: int = Field(default=4, ge=1, description="Torch CPU threads")
    seed: int = Field(default=SEED_BASE, description="Deterministic base seed")
    s98_max_seeds: int = Field(default=6, ge=1, le=25, description="Max same-formula S98 seeds expanded per molecule")
    d1_budget: int = Field(default=40, ge=8, le=120, description="Max depth-1 candidates scored by SpecFlux per molecule")
    bo_quota: int = Field(default=8, ge=0, le=32, description="Max bond-order candidates in depth-1 budget")
    alt_quota: int = Field(default=5, ge=0, le=16, description="Max alt-formula candidates in depth-1 budget")
    top_k_out: int = Field(default=8, ge=1, le=12, description="Finalists kept after fold-0 SpecFlux")
    pf1_min_prob: float = Field(default=0.05, ge=0.0, le=1.0, description="Minimum FP-Max formula probability for alt seeds")
    sf_min: float = Field(default=0.0, description="Minimum 5-fold SpecFlux delta vs base seeds (Branch A)")
    sf_raw_min: float = Field(default=0.50, description="Minimum 5-fold SpecFlux raw score (Branch A)")
    d_bern_min: float = Field(default=-12.0, description="Minimum FP-Max Bernoulli log-odds delta vs base seeds")
    cr_rel_tau: float = Field(default=0.05, description="Minimum 5-fold CRv2 margin vs best same-formula DB rival (Branch A)")
    centroid_min_seeds: int = Field(default=4, ge=0, description="Minimum independent seeds for Branch B graph-centroid consensus (0 disables)")
    centroid_min_s98: int = Field(default=2, ge=0, description="Minimum distinct S98 seeds for Branch B")
    centroid_min_w_inv: float = Field(default=0.90, ge=0.0, description="Minimum inverse-rank S98 weight for Branch B")
    centroid_sf_min: float = Field(default=-0.05, description="Minimum 5-fold SpecFlux delta for Branch B")
    centroid_sf_raw_min: float = Field(default=0.90, description="Minimum 5-fold SpecFlux raw score for Branch B")
    centroid_cr_rel_tau: float = Field(default=-1.00, description="Minimum 5-fold CRv2 margin for Branch B")
    parent_both_min_count: int = Field(default=8, ge=0, description="Minimum E-288 pooled draw count for Branch C SAFE+DiGress consensus (0 disables)")
    parent_both_min_folds: int = Field(default=4, ge=1, description="Minimum E-288 distinct folds for Branch C SAFE+DiGress consensus")
    parent_triple_cr_rel_tau: float = Field(default=-1.50, description="Minimum 5-fold CRv2 margin for Branch C+ triple-generator consensus")
    min_db_rivals: int = Field(default=2, ge=1, description="Minimum same-formula same-signature DB rivals")
    r1_tau: float | None = Field(default=None, description="Optional Branch-A CRv2 margin to promote to Rank 1")
    r1_cr5_min: float = Field(default=0.0, description="Minimum absolute 5-fold CRv2 logit for Branch-A Rank-1 promotion")
    r2_tau: float | None = Field(default=None, description="Optional Branch-A CRv2 margin to promote to Rank 2 (None locks Ranks 1-2)")
    parent_r1_tau: float | None = Field(default=None, description="Optional parent E-288 CRv2 margin to promote live R3 fires to Rank 1")
    parent_r1_cr5_min: float = Field(default=0.0, description="Minimum absolute 5-fold CRv2 logit for parent Rank-1 promotion")
    parent_r2_tau: float | None = Field(default=None, description="Optional parent E-288 CRv2 margin to promote live R3 fires to Rank 2")
    pc_weights: Path | None = Field(default=None, description="Optional PointwiseCleavageScorer weights path")
    pc_expected_sha: str = Field(default="", description="Optional expected sha256 for pc_weights")
    pc_rank_w: float = Field(default=0.25, description="Weight on pc_rel inside SpecSearch rank_key when pc_weights is set")
    pc_rel_min: float | None = Field(default=None, description="Minimum pc_rel margin for SpecSearch and parent R1/R2 promotions")
    pc_batch_size: int = Field(default=2, ge=1, le=16, description="Batch size for PointwiseCleavageScorer")

    def cli_cmd(self) -> None:
        status = run_phase4_specsearch(self)
        print(json.dumps(status, indent=2), flush=True)


def run_phase4_specsearch(cfg: Phase4SpecSearchCLI) -> dict:
    t_start = time.perf_counter()
    RDLogger.DisableLog("rdApp.*")
    np.random.seed(cfg.seed)

    cfg.out.mkdir(parents=True, exist_ok=True)
    if not cfg.submission_in.is_file():
        raise FileNotFoundError(f"phase4_specsearch: missing submission_in: {cfg.submission_in}")

    if not cfg.enabled:
        _atomic_copy(cfg.submission_in, cfg.submission_out)
        sha_in = _sha256_file(cfg.submission_in)
        sha_out = _sha256_file(cfg.submission_out)
        if sha_in != sha_out:
            raise RuntimeError("phase4_specsearch: OFF parity copy SHA-256 mismatch")
        status = {
            "ok": True,
            "enabled": False,
            "parity_sha256": sha_out,
            "live_inserted": 0,
            "seconds": round(time.perf_counter() - t_start, 2),
        }
        _atomic_write_text(
            json.dumps(status, indent=2) + "\n", cfg.out / "phase4_specsearch_status.json"
        )
        return status

    import polars as pl
    import torch

    from enveda_casmi.ranking.dataset import molecule_spectra

    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)

    for p in (
        cfg.test,
        cfg.audit_in,
        cfg.fpmax_npz,
        cfg.e180_keys,
        cfg.ref_dir / "reference.parquet",
        cfg.ref_dir / "formulas.npy",
        cfg.ref_dir / "bits.npy",
        cfg.ref_dir / "offsets.npy",
        cfg.crv2_dir / "config" / "baseline.yaml",
    ):
        if not p.is_file():
            raise FileNotFoundError(f"phase4_specsearch: missing required input: {p}")

    _ensure_specflux_import(cfg.specflux_dir)
    from enveda_casmi.specflux.inference import SpecFluxPredictor
    from enveda_casmi.specsearch.localize import bernoulli_log_odds, score_mol_fp
    from enveda_casmi.specsearch.search import (
        CORE_DELTAS,
        FastRefIndex,
        create_specsearch_pool,
        rescore_finalists_multifold,
        run_specsearch_batch,
        score_molecules_specflux_batched,
    )

    e180_raw = json.loads(cfg.e180_keys.read_text(encoding="utf-8"))
    e180_only = frozenset(str(x) for x in e180_raw)
    if len(e180_only) < 100_000:
        raise RuntimeError(f"phase4_specsearch: suspiciously small e180_only set ({len(e180_only)})")

    sub_order, sub_lists = _read_submission(cfg.submission_in)

    lib_max: dict[str, float] = {}
    with cfg.audit_in.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, strict=True):
            mid = str(row["molecule_id"])
            try:
                lib_max[mid] = float(row["library_max"])
            except (ValueError, TypeError):
                lib_max[mid] = float("nan")

    for _fname, _fval in (
        ("r1_tau", cfg.r1_tau),
        ("r1_cr5_min", cfg.r1_cr5_min),
        ("r2_tau", cfg.r2_tau),
        ("parent_r1_tau", cfg.parent_r1_tau),
        ("parent_r1_cr5_min", cfg.parent_r1_cr5_min),
        ("parent_r2_tau", cfg.parent_r2_tau),
        ("pc_rank_w", cfg.pc_rank_w),
        ("pc_rel_min", cfg.pc_rel_min),
    ):
        if _fval is not None and not math.isfinite(float(_fval)):
            raise ValueError(f"phase4_specsearch: {_fname} must be finite, got {_fval!r}")
    pc_n_folds = 0
    if cfg.pc_weights is not None:
        pc_n_folds = len(_resolve_pc_weights(cfg.pc_weights, cfg.pc_expected_sha))

    parent_fired: set[str] = set()
    parent_fired_meta: dict[str, dict] = {}
    parent_both: dict[str, dict] = {}
    if cfg.parent_audit_in is not None:
        if not cfg.parent_audit_in.is_file():
            raise FileNotFoundError(f"phase4_specsearch: missing parent_audit_in: {cfg.parent_audit_in}")
        pb_min_rel = (
            min(cfg.centroid_cr_rel_tau, cfg.parent_triple_cr_rel_tau)
            if cfg.centroid_min_seeds > 0
            else cfg.centroid_cr_rel_tau
        )
        with cfg.parent_audit_in.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f, strict=True):
                mid = str(row["molecule_id"])
                wi = int(row.get("would_insert") or 0)
                al = int(row.get("applied_live") or 0)
                if wi > 0 or al > 0:
                    parent_fired.add(mid)
                    parent_both.pop(mid, None)
                    try:
                        p_cr5 = float(row["best_cr5"])
                        p_rel = float(row["best_rel_margin"])
                    except (KeyError, ValueError, TypeError):
                        p_cr5 = float("nan")
                        p_rel = float("nan")
                    parent_fired_meta[mid] = {
                        "smiles": str(row.get("best_smiles") or "").strip(),
                        "src": str(row.get("best_src") or "").strip(),
                        "cr_val": p_cr5,
                        "rel_margin": p_rel,
                        "would_insert": wi,
                        "applied_live": al,
                    }
                    continue
                if cfg.parent_both_min_count <= 0:
                    continue
                if str(row.get("best_src") or "").strip() != "both":
                    continue
                bsmi = str(row.get("best_smiles") or "").strip()
                if not bsmi:
                    continue
                try:
                    cnt = int(row.get("best_count") or 0)
                    nf = int(row.get("best_n_folds") or 0)
                    cr5 = float(row["best_cr5"])
                    db_cr5 = float(row["db_best_cr5"])
                    rel_m = float(row["best_rel_margin"])
                except (KeyError, ValueError, TypeError):
                    continue
                if (
                    cnt >= cfg.parent_both_min_count
                    and nf >= cfg.parent_both_min_folds
                    and math.isfinite(cr5)
                    and math.isfinite(db_cr5)
                    and math.isfinite(rel_m)
                    and rel_m >= pb_min_rel
                ):
                    parent_both[mid] = {
                        "smiles": bsmi,
                        "count": cnt,
                        "n_folds": nf,
                        "cr_val": cr5,
                        "db_best_cr": db_cr5,
                        "rel_margin": rel_m,
                    }

    active_order = [m for m in sub_order if m in lib_max]
    open_ids = [
        m
        for m in active_order
        if not (math.isfinite(lib_max[m]) and lib_max[m] >= cfg.lib_tau)
    ]
    open_set = set(open_ids)
    is_smoke = len(active_order) <= cfg.smoke_max_mols
    eligible_ids = [m for m in open_ids if m not in parent_fired]
    run_ids = list(active_order) if is_smoke else list(eligible_ids)

    def _parent_target_seat(pm: dict) -> int:
        rel = float(pm["rel_margin"])
        cr5 = float(pm["cr_val"])
        if (
            cfg.parent_r1_tau is not None
            and math.isfinite(rel)
            and math.isfinite(cr5)
            and rel >= cfg.parent_r1_tau
            and cr5 >= cfg.parent_r1_cr5_min
        ):
            return 1
        if cfg.parent_r2_tau is not None and math.isfinite(rel) and rel >= cfg.parent_r2_tau:
            return 2
        return 3

    def _apply_parent_promotions(
        out_map: dict[str, list[str]],
        parent_pc_rel: dict[str, float] | None = None,
    ) -> tuple[dict[str, int], int, int, int, int, int, int]:
        promoted_seat: dict[str, int] = {}
        live_r1 = 0
        live_r2 = 0
        would_r1 = 0
        would_r2 = 0
        vetoed_r1 = 0
        vetoed_r2 = 0
        for mid in sub_order:
            pm = parent_fired_meta.get(mid)
            if pm is None:
                continue
            target_seat = _parent_target_seat(pm)
            if target_seat in (1, 2) and cfg.pc_weights is not None and cfg.pc_rel_min is not None:
                pcr = None if parent_pc_rel is None else parent_pc_rel.get(mid)
                if pcr is None or not math.isfinite(float(pcr)) or float(pcr) < cfg.pc_rel_min:
                    if mid in open_set and pm["applied_live"] > 0:
                        if target_seat == 1:
                            vetoed_r1 += 1
                        else:
                            vetoed_r2 += 1
                    target_seat = 3
            if pm["would_insert"] > 0:
                if target_seat == 1:
                    would_r1 += 1
                elif target_seat == 2:
                    would_r2 += 1
            if mid not in open_set or pm["applied_live"] <= 0 or target_seat not in (1, 2):
                continue
            smi = pm["smiles"]
            if not smi or "." in smi:
                raise RuntimeError(f"phase4_specsearch: invalid parent smiles for {mid}")
            mk, rk = metric_and_ik14(smi)
            if not rk or (mk and mk in e180_only) or rk in e180_only:
                continue
            old = out_map[mid]
            cur_idx = next((i for i in range(min(3, len(old))) if old[i] == smi), None)
            if cur_idx is None:
                raise RuntimeError(f"phase4_specsearch: parent applied_live smiles missing in top-3 for {mid}")
            target_idx = target_seat - 1
            if target_idx < cur_idx:
                rest = old[:cur_idx] + old[cur_idx + 1 :]
                out_map[mid] = (rest[:target_idx] + [smi] + rest[target_idx:])[:25]
                promoted_seat[mid] = target_seat
                if target_seat == 1:
                    live_r1 += 1
                else:
                    live_r2 += 1
        return promoted_seat, live_r1, live_r2, would_r1, would_r2, vetoed_r1, vetoed_r2

    if not run_ids:
        parent_pc_empty: dict[str, float] = {}
        pc_nf_empty = 0
        pc_wall_e = 0.0
        pc_inf_e = 0.0
        if cfg.pc_weights is not None and cfg.pc_rel_min is not None:
            cand_pmids = [
                m for m, pm in parent_fired_meta.items() if _parent_target_seat(pm) in (1, 2)
            ]
            if cand_pmids:
                _check_deadline(cfg.deadline, "pointwise_cleavage")
                dev_e = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                sp_e = molecule_spectra(cfg.test, molecules=sorted(set(cand_pmids)))
                clv_c: dict[str, object] = {}
                ptasks: list[tuple[tuple, list, dict]] = []
                p_ndb: dict[str, int] = {}
                for m in cand_pmids:
                    if m not in sp_e:
                        continue
                    built = _build_pc_single_group(
                        parent_fired_meta[m]["smiles"], sub_lists.get(m, []), clv_c, exclude_cand=True
                    )
                    if built is not None:
                        clvs_m, ndb_m = built
                        ptasks.append((("parent", m), clvs_m, sp_e[m]))
                        p_ndb[m] = ndb_m
                psc, pc_nf_empty, pc_wall_e, pc_inf_e, pc_n_folds = _score_tasks_pc(
                    ptasks,
                    cfg.pc_weights,
                    cfg.crv2_dir / "config" / "baseline.yaml",
                    dev_e,
                    expected_sha=cfg.pc_expected_sha,
                    batch_size=cfg.pc_batch_size,
                    deadline=cfg.deadline,
                )
                if pc_nf_empty != 0:
                    raise RuntimeError(f"phase4_specsearch: non-finite logits in PC ({pc_nf_empty})")
                for m, ndb_m in p_ndb.items():
                    arr = psc.get(("parent", m))
                    if arr is not None and len(arr) > ndb_m:
                        parent_pc_empty[m] = float(arr[ndb_m] - max(arr[:ndb_m]))
        out_empty = {m: list(sub_lists[m]) for m in sub_order}
        p_seat, p_r1, p_r2, pw_r1, pw_r2, pv_r1, pv_r2 = _apply_parent_promotions(
            out_empty, parent_pc_empty if cfg.pc_weights is not None else None
        )
        if p_seat:
            _write_submission(sub_order, out_empty, cfg.submission_out)
        else:
            _atomic_copy(cfg.submission_in, cfg.submission_out)
        status = {
            "ok": True,
            "enabled": True,
            "is_smoke": is_smoke,
            "molecules": len(sub_order),
            "open_mols": len(open_ids),
            "parent_skipped": len(open_set & parent_fired),
            "run_mols": 0,
            "live_inserted": 0,
            "smoke_would_insert": 0,
            "parent_promoted_r1": p_r1,
            "parent_promoted_r2": p_r2,
            "parent_vetoed_r1": pv_r1,
            "parent_vetoed_r2": pv_r2,
            "smoke_parent_would_r1": pw_r1,
            "smoke_parent_would_r2": pw_r2,
            "ss_inserted_r1": 0,
            "ss_inserted_r2": 0,
            "ss_inserted_r3": 0,
            "smoke_ss_would_r1": 0,
            "smoke_ss_would_r2": 0,
            "r12_changed": 0,
            "r1_changed": 0,
            "c1_changed": 0,
            "parent_changed": 0,
            "dup_viol": 0,
            "e180_viol": 0,
            "nonfinite_fp": 0,
            "nonfinite_sf": 0,
            "nonfinite_crv2": 0,
            "nonfinite_pc": pc_nf_empty,
            "seconds": round(time.perf_counter() - t_start, 2),
            "stages": {
                "pc_guard": {
                    "enabled": cfg.pc_weights is not None,
                    "n_folds": pc_n_folds,
                    "wall_s": pc_wall_e,
                    "infer_s": pc_inf_e,
                    "groups_scored": len(parent_pc_empty),
                    "parent_scored": len(parent_pc_empty),
                    "nonfinite": pc_nf_empty,
                }
            },
        }
        _atomic_write_text(
            json.dumps(status, indent=2) + "\n", cfg.out / "phase4_specsearch_status.json"
        )
        return status

    stages: dict[str, dict | float] = {}
    _check_deadline(cfg.deadline, "load_inputs")
    t_load = time.perf_counter()

    inp = np.load(cfg.fpmax_npz, allow_pickle=True)
    inp_mids = [str(x) for x in inp["molecule_ids"]]
    inp_pos = {m: i for i, m in enumerate(inp_mids)}
    raw_probs = inp["refiner_probs"].astype(np.float32)
    fp_5f = raw_probs.mean(axis=0) if raw_probs.ndim == 3 else raw_probs
    f_arr = inp["formulas"]
    f_probs = inp["formula_probs"]

    ref = pl.read_parquet(cfg.ref_dir / "reference.parquet")
    ref_f = np.load(cfg.ref_dir / "formulas.npy")
    ref_bits = np.load(cfg.ref_dir / "bits.npy")
    ref_off = np.load(cfg.ref_dir / "offsets.npy")
    ref_idx = FastRefIndex(
        ref_f,
        ref_bits,
        ref_off,
        ref["smiles"].to_list(),
        ref["ik14"].to_list(),
        ref["metric_key"].to_list(),
        set(),
    )
    q_sf = _load_specflux_queries(cfg.test, set(run_ids))
    stages["load_inputs_s"] = round(time.perf_counter() - t_load, 2)

    _check_deadline(cfg.deadline, "prepare_specs")
    if not cfg.folds:
        raise ValueError("phase4_specsearch: folds must be non-empty")

    t_prep = time.perf_counter()
    run_seed = row_seed(cfg.seed, 0, f"{len(run_ids)}:{run_ids[0]}", "specsearch", 0)
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)
    specs: list[dict] = []
    mol_seeds: dict[str, int] = {}
    nonfinite_fp = 0
    for idx_m, mid in enumerate(run_ids):
        mol_seeds[mid] = row_seed(cfg.seed, 0, mid, "specsearch", idx_m)
        pos = inp_pos.get(mid)
        if pos is None:
            continue
        p_vec = fp_5f[pos]
        if not np.all(np.isfinite(p_vec)):
            nonfinite_fp += 1
            continue
        s98_list = sub_lists.get(mid, [])
        if not s98_list:
            continue
        pf0_t: tuple[int, ...] | None = None
        target_mf = ""
        m0 = Chem.MolFromSmiles(s98_list[0])
        if m0 is not None:
            pf0_t = _safe_formula_counts(m0)
            if pf0_t is not None:
                target_mf = rdMolDescriptors.CalcMolFormula(m0)
        if pf0_t is None:
            pf0_vec = f_arr[pos][0]
            pf0_t = tuple(int(v) for v in pf0_vec.tolist())
            target_mf = _formula_str_from_vec(pf0_vec)
        if not target_mf or sum(pf0_t) <= 0:
            continue

        excl_smis: list[str] = []
        same_seeds: list[tuple[str, str]] = []
        seen_s: set[str] = set()
        seen_ik14: set[str] = set()
        for s in s98_list:
            cm = Chem.MolFromSmiles(s)
            if cm is None:
                continue
            Chem.RemoveStereochemistry(cm)
            cs = Chem.MolToSmiles(cm, isomericSmiles=False)
            excl_smis.append(cs)
            try:
                ik14 = Chem.MolToInchiKey(cm)[:14]
            except (ValueError, RuntimeError, TypeError):
                ik14 = ""
            if ik14:
                seen_ik14.add(ik14)
            if (
                len(same_seeds) < cfg.s98_max_seeds
                and rdMolDescriptors.CalcMolFormula(cm) == target_mf
                and cs not in seen_s
            ):
                same_seeds.append((cs, "s98_list"))
                seen_s.add(cs)
        if not same_seeds:
            for s in ref_idx.top_same(p_vec, pf0_t, 2):
                dm = Chem.MolFromSmiles(s)
                if dm is None:
                    continue
                Chem.RemoveStereochemistry(dm)
                ds = Chem.MolToSmiles(dm, isomericSmiles=False)
                if ds in seen_s:
                    continue
                try:
                    dik = Chem.MolToInchiKey(dm)[:14]
                except (ValueError, RuntimeError, TypeError):
                    dik = ""
                if dik and dik in seen_ik14:
                    continue
                same_seeds.append((ds, "db_same"))
                seen_s.add(ds)
                if dik:
                    seen_ik14.add(dik)

        delta_seeds = ref_idx.select_per_delta(
            p_vec, pf0_t, per_delta_cos=2, per_delta_bern=2
        )
        alt_same_seeds: list[str] = []
        for s in s98_list[:4]:
            cm = Chem.MolFromSmiles(s)
            if cm is None:
                continue
            Chem.RemoveStereochemistry(cm)
            cs = Chem.MolToSmiles(cm, isomericSmiles=False)
            if cs not in seen_s and cs not in alt_same_seeds:
                alt_same_seeds.append(cs)
        alt_delta_seeds: list[tuple[str, str, str]] = []
        alt_seen_t: set[tuple[int, ...]] = {pf0_t}
        for k_alt in range(min(3, len(f_arr[pos]))):
            fp_k = float(f_probs[pos][k_alt])
            if not math.isfinite(fp_k) or fp_k < cfg.pf1_min_prob:
                continue
            cand_t = tuple(int(v) for v in f_arr[pos][k_alt].tolist())
            if cand_t in alt_seen_t or sum(cand_t) == 0:
                continue
            alt_seen_t.add(cand_t)
            cand_mf = _formula_str_from_vec(f_arr[pos][k_alt])
            if len(alt_seen_t) <= 3:
                for s_alt in ref_idx.top_same(p_vec, cand_t, 4):
                    if s_alt not in seen_s and s_alt not in alt_same_seeds:
                        alt_same_seeds.append(s_alt)
                for dsmi, dname in ref_idx.select_per_delta(
                    p_vec,
                    cand_t,
                    per_delta_cos=2,
                    per_delta_bern=2,
                    sec_cos=0,
                    sec_bern=0,
                    deltas=CORE_DELTAS,
                ):
                    alt_delta_seeds.append((dsmi, dname, cand_mf))

        specs.append(
            {
                "mid": mid,
                "target_mf": target_mf,
                "pf0": pf0_t,
                "pred_fp": p_vec,
                "queries": q_sf.get(mid, []),
                "same_seeds": same_seeds,
                "excl_smis": excl_smis,
                "base_bern_smis": s98_list[:6],
                "alt_same_seeds": alt_same_seeds,
                "delta_seeds": delta_seeds,
                "alt_delta_seeds": alt_delta_seeds,
            }
        )
    stages["prepare_specs_s"] = round(time.perf_counter() - t_prep, 2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds_list = list(cfg.folds)
    sf_paths = [cfg.specflux_dir / f"fold-{k}.pt" for k in folds_list]
    for p in sf_paths:
        if not p.is_file():
            raise FileNotFoundError(f"phase4_specsearch: missing SpecFlux weight: {p}")

    _check_deadline(cfg.deadline, "specsearch_d1_sf")
    sf_pred = SpecFluxPredictor.load(sf_paths, device=device, use_fp16=True)
    t_pool = time.perf_counter()
    ss_cache: dict[str, tuple[object, object]] = {}
    sf0_cache: dict[str, dict[str, float]] = {}
    d1_centroids: dict[str, set[str]] = {}
    ss_pool = create_specsearch_pool(sf_pred, workers=cfg.workers, rg_index=None)
    stages["pool_init_s"] = round(time.perf_counter() - t_pool, 2)
    try:
        ss_out, ss_stats = run_specsearch_batch(
            specs,
            sf_pred,
            workers=cfg.workers,
            d1_budget=cfg.d1_budget,
            bo_quota=cfg.bo_quota,
            alt_quota=cfg.alt_quota,
            graft_quota=0,
            top_k_out=cfg.top_k_out,
            use_missing_token=True,
            rg_index=None,
            executor=ss_pool,
            parsed_cache=ss_cache,
            min_d_bern=cfg.d_bern_min,
            sf0_cache=sf0_cache,
            d1_centroids=d1_centroids,
            centroid_min_seeds=cfg.centroid_min_seeds,
            centroid_min_s98=cfg.centroid_min_s98,
            centroid_min_w_inv=cfg.centroid_min_w_inv,
        )
        stages["specsearch_d1"] = ss_stats

        _check_deadline(cfg.deadline, "specflux_5fold")
        sf5_n, sf5_cpu_s, sf5_gpu_s = rescore_finalists_multifold(
            specs,
            ss_out,
            sf_pred,
            model_indices=list(range(len(folds_list))),
            min_sf1_delta=min(cfg.sf_min - 0.05, -0.05),
            workers=cfg.workers,
            use_missing_token=True,
            min_sf1_raw=max(0.0, cfg.sf_raw_min - 0.05),
            min_d_bern=cfg.d_bern_min,
            graft_sf1_min=min(cfg.sf_min - 0.05, -0.05),
            centroid_min_seeds=cfg.centroid_min_seeds,
            centroid_min_s98=cfg.centroid_min_s98,
            centroid_min_w_inv=cfg.centroid_min_w_inv,
            centroid_min_sf1_delta=min(cfg.centroid_sf_min - 0.03, -0.08),
            centroid_min_sf1_raw=max(0.0, cfg.centroid_sf_raw_min - 0.05),
            executor=ss_pool,
            parsed_cache=ss_cache,
            sf0_cache=sf0_cache,
        )

        parent_both_scored: dict[str, dict] = {}
        pb_cpu_s = 0.0
        pb_gpu_s = 0.0
        pb_nonfinite_sf = 0
        pb_mol_cands: list[tuple[str, list[str], list[dict]]] = []
        pb_meta: dict[str, tuple[int, dict]] = {}
        if parent_both:
            _check_deadline(cfg.deadline, "parent_both_specflux")
            spec_by_mid = {ms["mid"]: ms for ms in specs}
            pb_kc: dict[str, tuple[str | None, str | None]] = {}
            for mid in run_ids:
                if mid in parent_fired:
                    continue
                pb = parent_both.get(mid)
                ms = spec_by_mid.get(mid)
                if pb is None or ms is None or not ms["queries"]:
                    continue
                cm = Chem.MolFromSmiles(pb["smiles"])
                if cm is None:
                    continue
                Chem.RemoveStereochemistry(cm)
                cs = Chem.MolToSmiles(cm, isomericSmiles=False)
                if "." in cs:
                    continue
                is_triple = (
                    cfg.centroid_min_seeds > 0
                    and cs in d1_centroids.get(mid, ())
                    and float(pb["rel_margin"]) >= cfg.parent_triple_cr_rel_tau
                )
                if not is_triple and float(pb["rel_margin"]) < cfg.centroid_cr_rel_tau:
                    continue
                mk, rk = metric_and_ik14(cs)
                if not rk or (mk and mk in e180_only) or rk in e180_only:
                    continue
                cand_rec = {
                    "smiles": cs,
                    "key": mk or rk,
                    "raw_ik14": rk,
                }
                if _is_base_tautomer_dup(cand_rec, sub_lists[mid], pb_kc):
                    continue
                cand_mf = rdMolDescriptors.CalcMolFormula(cm)
                same_base: list[str] = []
                seen_base: set[str] = set()
                for s in sub_lists[mid]:
                    bm = Chem.MolFromSmiles(s)
                    if bm is None or rdMolDescriptors.CalcMolFormula(bm) != cand_mf:
                        continue
                    Chem.RemoveStereochemistry(bm)
                    bs = Chem.MolToSmiles(bm, isomericSmiles=False)
                    if bs not in seen_base:
                        same_base.append(bs)
                        seen_base.add(bs)
                        if len(same_base) >= 6:
                            break
                if len(same_base) < cfg.min_db_rivals:
                    continue
                p_vec = ms["pred_fp"]
                pnorm = float(np.linalg.norm(p_vec)) + 1e-8
                lo = bernoulli_log_odds(p_vec)
                base_fp_bern = -1e9
                for bs in ms["base_bern_smis"][:6]:
                    bm = Chem.MolFromSmiles(bs)
                    if bm is not None:
                        _, b_bern = score_mol_fp(bm, p_vec, pnorm, lo)
                        base_fp_bern = max(base_fp_bern, b_bern)
                if base_fp_bern <= -1e8:
                    if not is_triple:
                        continue
                    d_bern = -1e9
                else:
                    _, c_bern = score_mol_fp(cm, p_vec, pnorm, lo)
                    d_bern = float(c_bern - base_fp_bern)
                    if not math.isfinite(d_bern) or (not is_triple and d_bern < cfg.d_bern_min):
                        continue
                pb_mol_cands.append((mid, same_base + [cs], ms["queries"]))
                pb_meta[mid] = (
                    len(same_base),
                    {
                        "smiles": cs,
                        "key": mk or rk,
                        "raw_ik14": rk,
                        "op": "parent_triple" if is_triple else "parent_both",
                        "src": "both",
                        "branch": "C",
                        "n_seeds": int(pb["count"]),
                        "n_s98": int(pb["n_folds"]),
                        "w_inv": 0.0,
                        "n_db": len(same_base),
                        "d_bern_max": d_bern,
                        "cr_val": float(pb["cr_val"]),
                        "db_best_cr": float(pb["db_best_cr"]),
                        "rel_margin": float(pb["rel_margin"]),
                    },
                )
            if pb_mol_cands:
                pb_raw_map, pb_scored_mids, pb_cpu_s, pb_gpu_s = score_molecules_specflux_batched(
                    sf_pred,
                    pb_mol_cands,
                    workers=cfg.workers,
                    use_missing_token=True,
                    model_indices=list(range(len(folds_list))),
                    executor=ss_pool,
                    parsed_cache=ss_cache,
                )
                for mid, (n_base, rec) in pb_meta.items():
                    if mid not in pb_scored_mids:
                        continue
                    arr = pb_raw_map[mid]
                    nf_cnt = int((~np.isfinite(arr)).sum())
                    if nf_cnt > 0:
                        pb_nonfinite_sf += nf_cnt
                        continue
                    base_sl = arr[:n_base]
                    base_valid = base_sl[base_sl > -1e8]
                    c_val = float(arr[n_base])
                    if len(base_valid) == 0 or c_val <= -1e8:
                        continue
                    sf_d = float(c_val - float(np.max(base_valid)))
                    if sf_d >= cfg.centroid_sf_min and c_val >= cfg.centroid_sf_raw_min:
                        rec["sf_raw"] = c_val
                        rec["sf_delta"] = sf_d
                        parent_both_scored[mid] = rec
    finally:
        if ss_pool is not None:
            ss_pool.shutdown(wait=True)
    stages["specflux_multifold"] = {
        "mols": sf5_n,
        "cpu_s": round(sf5_cpu_s, 2),
        "gpu_s": round(sf5_gpu_s, 2),
    }
    stages["parent_both_specflux"] = {
        "candidates": len(pb_mol_cands),
        "passed": len(parent_both_scored),
        "nonfinite_sf": pb_nonfinite_sf,
        "cpu_s": round(pb_cpu_s, 2),
        "gpu_s": round(pb_gpu_s, 2),
    }

    del sf_pred
    ss_cache.clear()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    _check_deadline(cfg.deadline, "build_joint_groups")
    joint_groups, nonfinite_sf, grp_s = _build_joint_groups(
        run_ids,
        sub_lists,
        ss_out,
        e180_only,
        min_sf_delta=cfg.sf_min,
        min_sf_raw=cfg.sf_raw_min,
        min_d_bern=cfg.d_bern_min,
        min_db_rivals=cfg.min_db_rivals,
        max_ss_per_group=cfg.top_k_out,
        centroid_min_seeds=cfg.centroid_min_seeds,
        centroid_min_s98=cfg.centroid_min_s98,
        centroid_min_w_inv=cfg.centroid_min_w_inv,
        centroid_sf_min=cfg.centroid_sf_min,
        centroid_sf_raw_min=cfg.centroid_sf_raw_min,
    )
    stages["prepare_joint_crv2"] = {
        "wall_s": grp_s,
        "joint_groups": len(joint_groups),
        "nonfinite_sf": nonfinite_sf,
    }

    _check_deadline(cfg.deadline, "crv2_5fold")
    cr_scores: dict[tuple[str, int], list[float]] = {}
    nonfinite_crv2 = 0
    cr_wall_s = 0.0
    cr_inf_s = 0.0
    spec_map: dict[str, dict] = {}
    if joint_groups:
        needed_mids = sorted({g["mid"] for g in joint_groups})
        spec_map = molecule_spectra(cfg.test, molecules=needed_mids)
        cr_scores, nonfinite_crv2, cr_wall_s, cr_inf_s = _score_groups_crv2(
            joint_groups, spec_map, cfg.crv2_dir, cfg.folds, device
        )
    if nonfinite_crv2 != 0:
        raise RuntimeError(f"phase4_specsearch: non-finite logits in CRv2 ({nonfinite_crv2})")
    stages["crv2_multifold"] = {
        "wall_s": cr_wall_s,
        "infer_s": cr_inf_s,
        "groups_scored": len(cr_scores),
        "nonfinite": nonfinite_crv2,
    }

    pc_scores: dict[tuple, list[float]] = {}
    parent_pc_rel: dict[str, float] = {}
    nonfinite_pc = 0
    pc_wall_s = 0.0
    pc_inf_s = 0.0
    if cfg.pc_weights is not None:
        _check_deadline(cfg.deadline, "pointwise_cleavage")
        parent_prom_mids = [
            m
            for m, pm in parent_fired_meta.items()
            if _parent_target_seat(pm) in (1, 2)
        ]
        extra_mids = sorted(
            (set(parent_both_scored.keys()) | set(parent_prom_mids)) - set(spec_map.keys())
        )
        if extra_mids:
            spec_map.update(molecule_spectra(cfg.test, molecules=extra_mids))
        pc_tasks: list[tuple[tuple, list, dict]] = []
        for g in joint_groups:
            mid = g["mid"]
            if (mid, g["group_id"]) not in cr_scores or mid not in spec_map:
                continue
            pc_tasks.append((("ss", mid, g["group_id"]), g["cleavages"], spec_map[mid]))
        pc_clv_cache: dict[str, object] = {}
        pb_ndb: dict[str, int] = {}
        for mid, rec in parent_both_scored.items():
            if mid not in spec_map:
                continue
            built = _build_pc_single_group(rec["smiles"], sub_lists[mid], pc_clv_cache, exclude_cand=False)
            if built is not None:
                clvs_m, ndb_m = built
                pc_tasks.append((("pb", mid), clvs_m, spec_map[mid]))
                pb_ndb[mid] = ndb_m
        pm_ndb: dict[str, int] = {}
        for mid in parent_prom_mids:
            if mid not in spec_map:
                continue
            built = _build_pc_single_group(
                parent_fired_meta[mid]["smiles"], sub_lists.get(mid, []), pc_clv_cache, exclude_cand=True
            )
            if built is not None:
                clvs_m, ndb_m = built
                pc_tasks.append((("parent", mid), clvs_m, spec_map[mid]))
                pm_ndb[mid] = ndb_m
        if pc_tasks:
            pc_scores, nonfinite_pc, pc_wall_s, pc_inf_s, pc_n_folds = _score_tasks_pc(
                pc_tasks,
                cfg.pc_weights,
                cfg.crv2_dir / "config" / "baseline.yaml",
                device,
                expected_sha=cfg.pc_expected_sha,
                batch_size=cfg.pc_batch_size,
                deadline=cfg.deadline,
            )
        if nonfinite_pc != 0:
            raise RuntimeError(f"phase4_specsearch: non-finite logits in PC ({nonfinite_pc})")
        for mid, ndb_m in pb_ndb.items():
            arr = pc_scores.get(("pb", mid))
            if arr is not None and len(arr) > ndb_m:
                db_b = float(max(arr[:ndb_m]))
                cv = float(arr[ndb_m])
                parent_both_scored[mid]["pc_val"] = cv
                parent_both_scored[mid]["db_best_pc"] = db_b
                parent_both_scored[mid]["pc_rel"] = cv - db_b
        for mid, ndb_m in pm_ndb.items():
            arr = pc_scores.get(("parent", mid))
            if arr is not None and len(arr) > ndb_m:
                parent_pc_rel[mid] = float(arr[ndb_m] - max(arr[:ndb_m]))
    stages["pc_guard"] = {
        "enabled": cfg.pc_weights is not None,
        "n_folds": pc_n_folds,
        "wall_s": pc_wall_s,
        "infer_s": pc_inf_s,
        "groups_scored": len(pc_scores),
        "parent_scored": len(parent_pc_rel),
        "nonfinite": nonfinite_pc,
    }

    by_mid: dict[str, list[dict]] = {}
    for g in joint_groups:
        sc = cr_scores.get((g["mid"], g["group_id"]))
        if sc is None:
            continue
        n_db = int(g["n_db"])
        db_best = float(max(sc[:n_db]))
        pc_sc = pc_scores.get(("ss", g["mid"], g["group_id"]))
        pc_db_best = float(max(pc_sc[:n_db])) if (pc_sc is not None and n_db > 0 and len(pc_sc) >= n_db) else None
        for off, meta in enumerate(g["ss_meta"]):
            cr_val = float(sc[n_db + off])
            rec = dict(meta)
            rec["n_db"] = n_db
            rec["cr_val"] = cr_val
            rec["db_best_cr"] = db_best
            rec["rel_margin"] = cr_val - db_best
            if pc_sc is not None and pc_db_best is not None and (n_db + off) < len(pc_sc):
                pc_v = float(pc_sc[n_db + off])
                rec["pc_val"] = pc_v
                rec["db_best_pc"] = pc_db_best
                rec["pc_rel"] = pc_v - pc_db_best
            by_mid.setdefault(g["mid"], []).append(rec)

    out_lists = {m: list(sub_lists[m]) for m in sub_order}
    (
        parent_promoted_seat,
        parent_promoted_r1,
        parent_promoted_r2,
        smoke_parent_would_r1,
        smoke_parent_would_r2,
        parent_vetoed_r1,
        parent_vetoed_r2,
    ) = _apply_parent_promotions(
        out_lists, parent_pc_rel if cfg.pc_weights is not None else None
    )
    inserted_smiles: dict[str, str] = {}
    inserted_pos: dict[str, int] = {}
    inserted_seat: dict[str, int] = {}
    inserted_branch: dict[str, str] = {}
    audit_rows: list[dict] = []
    live_inserted = 0
    smoke_would_insert = 0
    ss_inserted_r1 = 0
    ss_inserted_r2 = 0
    ss_inserted_r3 = 0
    smoke_ss_would_r1 = 0
    smoke_ss_would_r2 = 0

    pick_key_cache: dict[str, tuple[str | None, str | None]] = {}
    for mid in run_ids:
        rows_m = by_mid.get(mid, [])
        pick = _pick_best_candidate(
            rows_m,
            sf_min=cfg.sf_min,
            sf_raw_min=cfg.sf_raw_min,
            d_bern_min=cfg.d_bern_min,
            cr_rel_tau=cfg.cr_rel_tau,
            min_db_rivals=cfg.min_db_rivals,
            centroid_min_seeds=cfg.centroid_min_seeds,
            centroid_min_s98=cfg.centroid_min_s98,
            centroid_min_w_inv=cfg.centroid_min_w_inv,
            centroid_sf_min=cfg.centroid_sf_min,
            centroid_sf_raw_min=cfg.centroid_sf_raw_min,
            centroid_cr_rel_tau=cfg.centroid_cr_rel_tau,
            base_smis=sub_lists[mid],
            key_cache=pick_key_cache,
            pc_rank_w=cfg.pc_rank_w if cfg.pc_weights is not None else 0.0,
            pc_rel_min=cfg.pc_rel_min if cfg.pc_weights is not None else None,
        )
        if pick is None and mid in parent_both_scored:
            pb_cand = parent_both_scored[mid]
            pb_pcr = pb_cand.get("pc_rel")
            pb_pc_ok = (
                cfg.pc_weights is None
                or cfg.pc_rel_min is None
                or (pb_pcr is not None and math.isfinite(float(pb_pcr)) and float(pb_pcr) >= cfg.pc_rel_min)
            )
            if pb_pc_ok:
                pick = dict(pb_cand)
        best_any = None
        if pick is None and rows_m:
            for cand in sorted(rows_m, key=lambda r: -float(r["rel_margin"])):
                if not _is_base_tautomer_dup(cand, sub_lists[mid], pick_key_cache):
                    best_any = cand
                    break
        is_open = mid in open_set
        is_parent_fired = mid in parent_fired
        would_insert = pick is not None and not is_parent_fired
        applied_live = False
        seat = 0
        if would_insert:
            smoke_would_insert += 1
            planned_seat = 3
            if pick.get("branch") == "A":
                if (
                    cfg.r1_tau is not None
                    and float(pick["rel_margin"]) >= cfg.r1_tau
                    and float(pick["cr_val"]) >= cfg.r1_cr5_min
                ):
                    planned_seat = 1
                elif cfg.r2_tau is not None and float(pick["rel_margin"]) >= cfg.r2_tau:
                    planned_seat = 2
            if planned_seat == 1:
                smoke_ss_would_r1 += 1
            elif planned_seat == 2:
                smoke_ss_would_r2 += 1
            if is_open:
                seat = planned_seat
                old = out_lists[mid]
                ins_idx = min(seat - 1, len(old))
                out_lists[mid] = (old[:ins_idx] + [pick["smiles"]] + old[ins_idx:])[:25]
                inserted_smiles[mid] = str(pick["smiles"])
                inserted_pos[mid] = ins_idx
                inserted_seat[mid] = seat
                inserted_branch[mid] = str(pick.get("branch", ""))
                applied_live = True
                live_inserted += 1
                if seat == 1:
                    ss_inserted_r1 += 1
                elif seat == 2:
                    ss_inserted_r2 += 1
                else:
                    ss_inserted_r3 += 1

        show = pick if pick is not None else best_any
        audit_rows.append(
            {
                "molecule_id": mid,
                "row_seed": mol_seeds.get(mid, 0),
                "is_open": int(is_open),
                "parent_fired": int(is_parent_fired),
                "library_max": ""
                if not math.isfinite(lib_max.get(mid, float("nan")))
                else round(lib_max[mid], 5),
                "n_scored": len(rows_m),
                "best_key": show["key"] if show else "",
                "best_raw_ik14": show["raw_ik14"] if show else "",
                "best_smiles": show["smiles"] if show else "",
                "best_op": show["op"] if show else "",
                "best_src": show["src"] if show else "",
                "best_branch": pick.get("branch", "") if pick is not None else "",
                "best_n_seeds": int(show.get("n_seeds", 0)) if show else 0,
                "best_n_s98": int(show.get("n_s98", 0)) if show else 0,
                "best_w_inv": round(float(show.get("w_inv", 0.0)), 4) if show else "",
                "best_n_db": int(show["n_db"]) if show else 0,
                "best_sf_raw": round(float(show["sf_raw"]), 4) if show else "",
                "best_sf_delta": round(float(show["sf_delta"]), 4) if show else "",
                "best_d_bern_max": round(float(show["d_bern_max"]), 3) if show else "",
                "best_cr5": round(float(show["cr_val"]), 4) if show else "",
                "db_best_cr5": round(float(show["db_best_cr"]), 4) if show else "",
                "best_rel_margin": round(float(show["rel_margin"]), 4) if show else "",
                "best_pc": round(float(show["pc_val"]), 4) if (show and show.get("pc_val") is not None) else "",
                "db_best_pc": round(float(show["db_best_pc"]), 4) if (show and show.get("db_best_pc") is not None) else "",
                "best_pc_rel": round(float(show["pc_rel"]), 4) if (show and show.get("pc_rel") is not None) else "",
                "would_insert": int(would_insert),
                "applied_live": int(applied_live),
                "insert_seat": seat,
            }
        )

    r12_changed = 0
    r1_changed = 0
    c1_changed = 0
    parent_changed = 0
    dup_viol = 0
    e180_viol = 0
    for mid in sub_order:
        old = sub_lists[mid]
        new = out_lists[mid]
        ins_smi = inserted_smiles.get(mid)
        expected_len = min(25, len(old) + (1 if ins_smi else 0))
        if len(new) != expected_len:
            raise RuntimeError(
                f"phase4_specsearch: list length mismatch for {mid}: {len(old)} -> {len(new)} (expected {expected_len})"
            )
        allowed_r1 = (parent_promoted_seat.get(mid) == 1) or (
            inserted_branch.get(mid) == "A" and inserted_seat.get(mid) == 1
        )
        allowed_r2 = allowed_r1 or (parent_promoted_seat.get(mid) == 2) or (
            inserted_branch.get(mid) == "A" and inserted_seat.get(mid) == 2
        )
        if (not allowed_r1) and new[:1] != old[:1]:
            r1_changed += 1
        if (not allowed_r2) and new[: min(2, len(old))] != old[: min(2, len(old))]:
            r12_changed += 1
        if mid not in open_set and new != old:
            c1_changed += 1
        if mid in parent_fired and mid not in parent_promoted_seat and new != old:
            parent_changed += 1
        if ins_smi is not None:
            ins_mol = Chem.MolFromSmiles(ins_smi)
            ins_mk, ins_rk = metric_and_ik14(ins_smi)
            if ins_mol is None or not ins_rk or "." in ins_smi:
                raise RuntimeError(f"phase4_specsearch: invalid inserted smiles for {mid}")
            if (ins_mk and ins_mk in e180_only) or ins_rk in e180_only:
                e180_viol += 1
            ins_hkey = _heavy_formula_key(ins_mol)
            ins_pos = inserted_pos[mid]
            for j_pos, s in enumerate(new):
                if j_pos == ins_pos:
                    continue
                om = Chem.MolFromSmiles(s)
                if om is None:
                    continue
                try:
                    ork = Chem.MolToInchiKey(om)[:14]
                except (ValueError, RuntimeError, TypeError):
                    ork = None
                if ork and ork == ins_rk:
                    dup_viol += 1
                    break
                if _heavy_formula_key(om) == ins_hkey:
                    omk, ork2 = metric_and_ik14(s)
                    if (ins_mk and omk == ins_mk) or (ork2 and ork2 == ins_rk):
                        dup_viol += 1
                        break

    if r1_changed or r12_changed or c1_changed or parent_changed or dup_viol or e180_viol:
        raise RuntimeError(
            f"phase4_specsearch invariant violation: r1={r1_changed} r12={r12_changed} "
            f"c1={c1_changed} parent={parent_changed} dup={dup_viol} e180={e180_viol}"
        )

    _write_submission(sub_order, out_lists, cfg.submission_out)

    audit_path = cfg.out / "phase4_specsearch_audit.csv"
    tmp_aud = audit_path.with_name(f".{audit_path.name}.tmp")
    with tmp_aud.open("w", newline="", encoding="utf-8") as f:
        cols = list(audit_rows[0].keys())
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(audit_rows)
    os.replace(tmp_aud, audit_path)

    status = {
        "ok": True,
        "enabled": True,
        "is_smoke": is_smoke,
        "molecules": len(sub_order),
        "open_mols": len(open_ids),
        "parent_skipped": len(open_set & parent_fired),
        "run_mols": len(run_ids),
        "live_inserted": live_inserted,
        "smoke_would_insert": smoke_would_insert,
        "parent_promoted_r1": parent_promoted_r1,
        "parent_promoted_r2": parent_promoted_r2,
        "parent_vetoed_r1": parent_vetoed_r1,
        "parent_vetoed_r2": parent_vetoed_r2,
        "smoke_parent_would_r1": smoke_parent_would_r1,
        "smoke_parent_would_r2": smoke_parent_would_r2,
        "ss_inserted_r1": ss_inserted_r1,
        "ss_inserted_r2": ss_inserted_r2,
        "ss_inserted_r3": ss_inserted_r3,
        "smoke_ss_would_r1": smoke_ss_would_r1,
        "smoke_ss_would_r2": smoke_ss_would_r2,
        "r1_changed": r1_changed,
        "r12_changed": r12_changed,
        "c1_changed": c1_changed,
        "parent_changed": parent_changed,
        "dup_viol": dup_viol,
        "e180_viol": e180_viol,
        "nonfinite_fp": nonfinite_fp,
        "nonfinite_sf": nonfinite_sf + pb_nonfinite_sf,
        "nonfinite_crv2": nonfinite_crv2,
        "nonfinite_pc": nonfinite_pc,
        "config": {
            "lib_tau": cfg.lib_tau,
            "s98_max_seeds": cfg.s98_max_seeds,
            "d1_budget": cfg.d1_budget,
            "bo_quota": cfg.bo_quota,
            "alt_quota": cfg.alt_quota,
            "top_k_out": cfg.top_k_out,
            "sf_min": cfg.sf_min,
            "sf_raw_min": cfg.sf_raw_min,
            "d_bern_min": cfg.d_bern_min,
            "cr_rel_tau": cfg.cr_rel_tau,
            "centroid_min_seeds": cfg.centroid_min_seeds,
            "centroid_min_s98": cfg.centroid_min_s98,
            "centroid_min_w_inv": cfg.centroid_min_w_inv,
            "centroid_sf_min": cfg.centroid_sf_min,
            "centroid_sf_raw_min": cfg.centroid_sf_raw_min,
            "centroid_cr_rel_tau": cfg.centroid_cr_rel_tau,
            "parent_both_min_count": cfg.parent_both_min_count,
            "parent_both_min_folds": cfg.parent_both_min_folds,
            "parent_triple_cr_rel_tau": cfg.parent_triple_cr_rel_tau,
            "min_db_rivals": cfg.min_db_rivals,
            "r1_tau": cfg.r1_tau,
            "r1_cr5_min": cfg.r1_cr5_min,
            "r2_tau": cfg.r2_tau,
            "parent_r1_tau": cfg.parent_r1_tau,
            "parent_r1_cr5_min": cfg.parent_r1_cr5_min,
            "parent_r2_tau": cfg.parent_r2_tau,
            "pc_enabled": cfg.pc_weights is not None,
            "pc_rank_w": cfg.pc_rank_w,
            "pc_rel_min": cfg.pc_rel_min,
        },
        "seconds": round(time.perf_counter() - t_start, 2),
        "stages": stages,
    }
    _atomic_write_text(
        json.dumps(status, indent=2) + "\n", cfg.out / "phase4_specsearch_status.json"
    )
    return status


if __name__ == "__main__":
    CliApp.run(Phase4SpecSearchCLI)
