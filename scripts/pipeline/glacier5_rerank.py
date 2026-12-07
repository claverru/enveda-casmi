import gc
import json
import multiprocessing
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import SpectraConfig
from enveda_casmi.crossencoder.peaks import merged_peaks
from enveda_casmi.crossencoder.store import WIDE_EACH, WIDE_ENERGIES
from enveda_casmi.crossencoder.wide_match_gpu import condition_features_gpu
from enveda_casmi.data.spectra import PEAK_COLUMNS, clean_peaks, spectrum_features
from enveda_casmi.glacier.features import featurize_safe
from enveda_casmi.glacier.model import batch_to, heavy_atoms, replicas
from enveda_casmi.glacier.training import (
    ADDUCT_POSITIONS,
    ConditionedGlacier,
    conditioned_collate,
    instrument_class,
)

_WCFG: dict = {}


def _init_worker(walk_steps: int, max_hops: int) -> None:
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(1)
    _WCFG["walk_steps"] = walk_steps
    _WCFG["max_hops"] = max_hops


def _feat_to_numpy(feat: dict | None) -> dict | None:
    if feat is None:
        return None
    out = {}
    for k, v in feat.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.numpy()
        elif isinstance(v, dict):
            out[k] = {sk: sv.numpy() if isinstance(sv, torch.Tensor) else sv for sk, sv in v.items()}
        else:
            out[k] = v
    return out


def _feat_to_torch(feat: dict) -> dict:
    out = {}
    for k, v in feat.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(v)
        elif isinstance(v, dict):
            out[k] = {sk: torch.from_numpy(sv) if isinstance(sv, np.ndarray) else sv for sk, sv in v.items()}
        else:
            out[k] = v
    return out


def _featurize_batch(texts: list[str]) -> list[tuple[str, dict | None]]:
    ws = _WCFG["walk_steps"]
    mh = _WCFG["max_hops"]
    return [(t, _feat_to_numpy(featurize_safe(t, ws, mh))) for t in texts]


def _strongest_gpu(mzs: torch.Tensor, heights: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    order = torch.argsort(-heights, dim=1, stable=True)[:, :count]
    top = torch.gather(heights, 1, order)
    peaks = torch.where(top > 0, torch.gather(mzs, 1, order), 0.0)
    norm = top.max(dim=1, keepdim=True).values.clamp(min=1e-12)
    return peaks, top / norm


def _amp_dtype(name: str) -> torch.dtype | None:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return None
    raise ValueError(f"Unsupported amp_dtype: {name}")


def build_query_conditions(
    test_parquet: Path,
    wanted_mids: set[str],
    instrument_override: str = "",
) -> dict[str, list[tuple[str, str, np.ndarray, np.ndarray]]]:
    raw = pl.read_parquet(test_parquet, columns=["molecule_id", *PEAK_COLUMNS]).filter(
        pl.col("molecule_id").cast(pl.String).is_in(list(wanted_mids))
    )
    if raw.height == 0:
        return {}
    spectra = spectrum_features(raw)
    mzs, heights, counts = clean_peaks(
        spectra,
        SpectraConfig(max_peaks=100, precursor_margin=2.0, min_peaks=5, max_precursor_error_ppm=20.0),
    )
    mids = spectra["molecule_id"].cast(pl.String).to_list()
    adducts = spectra["adduct"].to_list()
    inst_raw = spectra["instrument_type"].to_list()
    timstof = spectra["timstof"].to_numpy()

    grouped: dict[tuple[str, str, str], list[int]] = {}
    for idx, (mid, add, itxt, tf) in enumerate(zip(mids, adducts, inst_raw, timstof, strict=True)):
        if add not in ADDUCT_POSITIONS:
            continue
        inst = instrument_override if instrument_override else instrument_class(itxt, bool(tf))
        grouped.setdefault((mid, add, inst), []).append(idx)

    out: dict[str, list[tuple[str, str, np.ndarray, np.ndarray]]] = {}
    for (mid, add, inst), pos in grouped.items():
        if not pos:
            continue
        mz_parts, h_parts = [], []
        for i in pos:
            c = int(counts[i])
            if c <= 0:
                continue
            hi = heights[i, :c].astype(np.float64, copy=False)
            hmax = float(hi.max()) if hi.size else 0.0
            if hmax <= 0.0 or not np.isfinite(hmax):
                continue
            mz_parts.append(mzs[i, :c])
            h_parts.append(hi / hmax)
        if not mz_parts:
            continue
        cat_mz = np.concatenate(mz_parts)
        cat_h = np.concatenate(h_parts)
        pmz, ph = merged_peaks(cat_mz, cat_h)
        if not len(pmz):
            continue
        order = np.argsort(pmz)
        out.setdefault(mid, []).append((add, inst, pmz[order].astype(np.float64), ph[order].astype(np.float64)))
    return out


def _resolve_amp(amp_dtype: str, slot_amp_dtype: str) -> tuple[str, str]:
    if amp_dtype != "auto" and slot_amp_dtype != "auto":
        return amp_dtype, slot_amp_dtype
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        def_amp, def_slot = ("bf16", "bf16") if major >= 8 else ("fp16", "bf16")
    else:
        def_amp, def_slot = ("fp32", "fp32")
    return (def_amp if amp_dtype == "auto" else amp_dtype), (
        def_slot if slot_amp_dtype == "auto" else slot_amp_dtype
    )


def score_candidates_5fold(
    test_parquet: Path,
    candidates_by_mid: dict[str, list[str]],
    glacier_paths: list[Path],
    instrument_override: str = "",
    amp_dtype: str = "auto",
    slot_amp_dtype: str = "auto",
    emb_amp_dtype: str = "fp32",
    batch_pairs: int = 32,
    workers: int = 4,
    threads: int = 4,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict]:
    t0 = time.perf_counter()
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(threads)

    saved0 = torch.load(glacier_paths[0], map_location="cpu", weights_only=True)
    state0 = saved0["state_dict"]
    base_cpu = ConditionedGlacier(
        saved0["hyper_parameters"],
        {k: tuple(v.shape) for k, v in state0.items()},
    )
    walk_steps = int(base_cpu.walk_steps)
    max_hops = int(base_cpu.max_hops)
    unit_states = [state0]
    for gp in glacier_paths[1:]:
        unit_states.append(torch.load(gp, map_location="cpu", weights_only=True)["state_dict"])
    del saved0, state0

    q_conds = build_query_conditions(test_parquet, set(candidates_by_mid), instrument_override)

    pair_set: set[tuple[str, str, str]] = set()
    uniq_smiles: set[str] = set()
    mid_cond_list: list[tuple[str, str, str, int]] = []
    q_mzs_list, q_hs_list, q_lens_list = [], [], []
    max_q = 1
    pair_to_queries: dict[tuple[str, str, str], list[tuple[str, str, int]]] = {}

    for mid, cands in candidates_by_mid.items():
        conds = q_conds.get(mid)
        if not conds:
            continue
        c_dedup = list(dict.fromkeys(s for s in cands if s))
        for add, inst, qmz, qh in conds:
            qi = len(q_mzs_list)
            q_mzs_list.append(qmz)
            q_hs_list.append(qh)
            q_lens_list.append(len(qmz))
            max_q = max(max_q, len(qmz))
            mid_cond_list.append((mid, add, inst, qi))
            for smi in c_dedup:
                uniq_smiles.add(smi)
                pk = (smi, add, inst)
                pair_set.add(pk)
                pair_to_queries.setdefault(pk, []).append((mid, smi, qi))

    if not pair_set:
        return {}, {"n_smiles": 0, "n_pairs": 0, "elapsed_s": round(time.perf_counter() - t0, 2)}

    t_f0 = time.perf_counter()
    smiles_list = sorted(uniq_smiles)
    ctx = multiprocessing.get_context("fork")
    feats_map: dict[str, dict] = {}
    with ctx.Pool(max(1, workers), initializer=_init_worker, initargs=(walk_steps, max_hops)) as pool:
        batches = [smiles_list[i : i + 128] for i in range(0, len(smiles_list), 128)]
        for res in pool.imap_unordered(_featurize_batch, batches):
            for smi, feat in res:
                if feat is not None:
                    feats_map[smi] = feat
    feat_s = time.perf_counter() - t_f0

    valid_pairs = [pk for pk in pair_set if pk[0] in feats_map]
    valid_pairs.sort(key=lambda pk: (heavy_atoms(pk[0]), pk[0], pk[1], pk[2]))

    q_mzs_cpu = torch.zeros((len(q_mzs_list), max_q), dtype=torch.float64)
    q_hs_cpu = torch.zeros((len(q_hs_list), max_q), dtype=torch.float64)
    for qi, (qmz, qh) in enumerate(zip(q_mzs_list, q_hs_list, strict=True)):
        q_mzs_cpu[qi, : len(qmz)] = torch.from_numpy(qmz)
        q_hs_cpu[qi, : len(qh)] = torch.from_numpy(qh)
    q_lens_cpu = torch.tensor(q_lens_list, dtype=torch.int64)

    resolved_amp, resolved_slot = _resolve_amp(amp_dtype, slot_amp_dtype)
    cast_dt = _amp_dtype(resolved_amp)
    slot_dt = _amp_dtype(resolved_amp if resolved_slot == "same" else resolved_slot)
    emb_dt = _amp_dtype(emb_amp_dtype)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_cpu.load_state_dict(unit_states[0])
    base_gpu = base_cpu.to(device).eval().requires_grad_(False)
    model_replicas = replicas(base_gpu, device)
    n_gpus = len(model_replicas)
    q_devs = {dev: (q_mzs_cpu.to(dev), q_hs_cpu.to(dev), q_lens_cpu.to(dev)) for _, dev in model_replicas}

    n_folds = len(unit_states)
    n_e = len(WIDE_ENERGIES)

    pair_batches = [valid_pairs[i : i + batch_pairs] for i in range(0, len(valid_pairs), batch_pairs)]
    prepared_batches = []
    for pb in pair_batches:
        items = [_feat_to_torch(feats_map[smi]) for smi, _, _ in pb for _ in WIDE_ENERGIES]
        engs = [e for _ in pb for e in WIDE_ENERGIES]
        adds = [add for _, add, _ in pb for _ in WIDE_ENERGIES]
        insts = [inst for _, _, inst in pb for _ in WIDE_ENERGIES]
        q_idx_flat = []
        p_local_idx = []
        targets = []
        for li, pk in enumerate(pb):
            for mid, smi, qi in pair_to_queries[pk]:
                q_idx_flat.append(qi)
                p_local_idx.append(li)
                targets.append((mid, smi, qi))
        prepared_batches.append((conditioned_collate(items, engs, adds, insts), len(pb), q_idx_flat, p_local_idx, targets))

    acc: dict[tuple[str, str], dict[str, list[float]]] = {}
    t_g0 = time.perf_counter()

    for f_idx, state in enumerate(unit_states):
        if f_idx > 0:
            for rep, _ in model_replicas:
                rep.load_state_dict(state)

        def run_gpu(
            slot_idx: int,
            replicas_ref=model_replicas,
            q_devs_ref=q_devs,
            batches_ref=prepared_batches,
        ) -> list[tuple[list[tuple[str, str, int]], np.ndarray]]:
            rep, dev = replicas_ref[slot_idx]
            if dev.type == "cuda":
                torch.cuda.set_device(dev)
            qm_d, qh_d, ql_d = q_devs_ref[dev]
            local_out = []
            with torch.inference_mode():
                for bi in range(slot_idx, len(batches_ref), n_gpus):
                    batch, bsz, q_idx_flat, p_local_idx, targets = batches_ref[bi]
                    pmz, ph = rep.predict_tensors(
                        batch_to(batch, dev),
                        amp_dtype=cast_dt,
                        slot_amp_dtype=slot_dt,
                        emb_amp_dtype=emb_dt,
                    )
                    top_mz, top_h = _strongest_gpu(pmz, ph, WIDE_EACH)
                    top_mz = top_mz.view(bsz, n_e * WIDE_EACH)
                    top_h = top_h.view(bsz, n_e * WIDE_EACH)
                    qi_t = torch.tensor(q_idx_flat, dtype=torch.long, device=dev)
                    pl_t = torch.tensor(p_local_idx, dtype=torch.long, device=dev)
                    feats = condition_features_gpu(
                        qm_d[qi_t], qh_d[qi_t], ql_d[qi_t], top_mz[pl_t], top_h[pl_t]
                    )
                    local_out.append((targets, feats.cpu().numpy()))
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            return local_out

        if n_gpus > 1:
            with ThreadPoolExecutor(max_workers=n_gpus) as ex:
                parts = list(ex.map(run_gpu, range(n_gpus)))
        else:
            parts = [run_gpu(0)]

        fold_cond_scores: dict[tuple[str, str], list[np.ndarray]] = {}
        for part in parts:
            for targets, f_arr in part:
                for row_i, (mid, smi, _qi) in enumerate(targets):
                    fold_cond_scores.setdefault((mid, smi), []).append(f_arr[row_i])

        for key, vecs in fold_cond_scores.items():
            mat = np.stack(vecs, axis=0)
            ent = float(mat[:, 0].mean())
            cos = float(mat[:, 1].mean())
            exp_m = float(mat[:, 3].mean())
            bmax = float(mat[:, 5:].max(axis=1).mean())
            rec = acc.setdefault(key, {"ent": [], "cos": [], "exp": [], "bmax": [], "n_conds": [len(vecs)]})
            rec["ent"].append(ent)
            rec["cos"].append(cos)
            rec["exp"].append(exp_m)
            rec["bmax"].append(bmax)

    gpu_s = time.perf_counter() - t_g0
    del model_replicas, base_gpu, q_devs, prepared_batches
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results: dict[str, dict[str, dict[str, float]]] = {}
    for (mid, smi), rec in acc.items():
        ent_arr = np.asarray(rec["ent"], dtype=np.float64)
        results.setdefault(mid, {})[smi] = {
            "entropy": float(ent_arr.mean()),
            "entropy_std": float(ent_arr.std(ddof=0)),
            "cosine": float(np.mean(rec["cos"])),
            "explained": float(np.mean(rec["exp"])),
            "band_max_entropy": float(np.mean(rec["bmax"])),
            "n_conds": int(rec["n_conds"][0]),
            "n_folds": len(ent_arr),
        }

    stats = {
        "n_mols": len(candidates_by_mid),
        "n_mols_scored": len(results),
        "n_smiles": len(smiles_list),
        "n_smiles_valid": len(feats_map),
        "n_pairs": len(valid_pairs),
        "n_folds": n_folds,
        "instrument_override": instrument_override or "native",
        "amp_dtype": resolved_amp,
        "slot_amp_dtype": resolved_slot,
        "feat_s": round(feat_s, 2),
        "gpu_s": round(gpu_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return results, stats


def same_formula_rerank(
    cands: list[str],
    gl_scores: dict[str, float | None],
    weight: float = 0.5,
    lock_top: int = 0,
) -> list[str]:
    n = len(cands)
    if n <= max(1, lock_top):
        return list(cands)
    RDLogger.DisableLog("rdApp.*")
    forms = []
    for s in cands:
        m = Chem.MolFromSmiles(s)
        forms.append(rdMolDescriptors.CalcMolFormula(m) if m is not None else "")
    base = np.array([1.0 / (i + 1) for i in range(n)], dtype=np.float64)
    order = list(range(n))
    for f in sorted(set(forms)):
        if not f:
            continue
        slots = [i for i, fm in enumerate(forms) if fm == f and i >= lock_top]
        if len(slots) < 2:
            continue
        raw = np.array([np.nan if gl_scores.get(cands[i]) is None else float(gl_scores[cands[i]]) for i in slots])
        ok = np.isfinite(raw)
        if ok.sum() < 2:
            continue
        sd = float(raw[ok].std(ddof=0))
        if sd < 1e-8:
            continue
        z = np.zeros(len(slots), dtype=np.float64)
        z[ok] = (raw[ok] - raw[ok].mean()) / sd
        sc = np.array([base[i] + weight * z[k] for k, i in enumerate(slots)])
        new_slots = [slots[k] for k in np.argsort(-sc, kind="stable")]
        for old_i, new_i in zip(slots, new_slots, strict=True):
            order[old_i] = new_i
    return [cands[i] for i in order]


def _mk_chunk(smis: list[str]) -> list[tuple[str, str | None]]:
    RDLogger.DisableLog("rdApp.*")
    return [(s, metric_key(s)) for s in smis]


def _batch_metric_keys(smis: set[str], workers: int) -> dict[str, str | None]:
    items = sorted(smis)
    if not items:
        return {}
    if len(items) <= 128 or workers <= 1:
        return {s: metric_key(s) for s in items}
    chunks = [items[i : i + 64] for i in range(0, len(items), 64)]
    out: dict[str, str | None] = {}
    with multiprocessing.get_context("fork").Pool(min(workers, len(chunks))) as pool:
        for part in pool.imap_unordered(_mk_chunk, chunks):
            for s, k in part:
                out[s] = k
    return out


class Glacier5RerankCLI(CLISettings):
    model_config = describe("Score candidate lists with 5-fold fine-tuned 10-adduct ConditionedGlacier")

    test_parquet: Path = Field(description="Path to test.parquet")
    submissions: tuple[Path, ...] = Field(description="One or more submission CSVs whose union of top-K to score")
    glaciers: tuple[Path, ...] = Field(description="Paths to 5 fold glacier.pt checkpoints")
    output: Path = Field(description="Output parquet with per-(molecule_id, smiles) 5-fold GLACIER scores")
    top_k: int = Field(default=25)
    instrument_override: str = Field(default="")
    amp_dtype: str = Field(default="bf16")
    slot_amp_dtype: str = Field(default="bf16")
    batch_pairs: int = Field(default=32)
    workers: int = Field(default=6)
    threads: int = Field(default=6)

    def cli_cmd(self) -> None:
        raw_lists: list[tuple[str, list[str]]] = []
        all_smis: set[str] = set()
        for sp in self.submissions:
            df = pl.read_csv(sp, schema_overrides={"molecule_id": pl.String, "smiles": pl.String})
            for mid, raw in df.select("molecule_id", "smiles").iter_rows():
                toks = [x.strip() for x in raw.split(";") if x.strip()][: self.top_k]
                raw_lists.append((mid, toks))
                all_smis.update(toks)
        mk_map = _batch_metric_keys(all_smis, self.workers)

        cands_by_mid: dict[str, list[str]] = {}
        seen_keys: dict[str, set[str]] = {}
        for mid, toks in raw_lists:
            bucket = cands_by_mid.setdefault(mid, [])
            sk = seen_keys.setdefault(mid, set())
            for smi in toks:
                k = mk_map.get(smi) or f"raw:{smi}"
                if k not in sk:
                    sk.add(k)
                    bucket.append(smi)

        results, stats = score_candidates_5fold(
            self.test_parquet,
            cands_by_mid,
            list(self.glaciers),
            instrument_override=self.instrument_override,
            amp_dtype=self.amp_dtype,
            slot_amp_dtype=self.slot_amp_dtype,
            batch_pairs=self.batch_pairs,
            workers=self.workers,
            threads=self.threads,
        )
        rows = []
        for mid, smap in results.items():
            for smi, rec in smap.items():
                rows.append({"molecule_id": mid, "smiles": smi, "metric_key": mk_map.get(smi) or "", **rec})
        out_df = pl.DataFrame(rows) if rows else pl.DataFrame(schema={"molecule_id": pl.String, "smiles": pl.String})
        self.output.parent.mkdir(parents=True, exist_ok=True)
        out_df.write_parquet(self.output)
        stats["rows_written"] = out_df.height
        self.output.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    CliApp.run(Glacier5RerankCLI)
