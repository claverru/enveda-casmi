import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import resource
import sys
import tempfile
import time
import types
import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_features
from enveda_casmi.evaluation.metrics import (
    MAX_GUESSES,
    SEPARATOR,
    parse_guesses,
    validate_submission,
)
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.training import instrument_class
from enveda_casmi.iceberg.model import Iceberg, predict_spectra, root_graph
from enveda_casmi.inference.generation import FALLBACK_SMILES
from enveda_casmi.inference.isomer_rerank import (
    extract_s98_base_scores,
    rerank_isomers,
)
from enveda_casmi.inference.ranker_iceberg import (
    ICEBERG_ADDUCTS,
    ICEBERG_INSTRUMENTS,
    ICEBERG_RANGE,
    combined,
)

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SUM_CE = (20.0, 40.0, 60.0)
LOG4 = math.log(4.0)
FIORA_ADDUCTS = {"[M+H]+", "[M-H]-"}


def _ce_bucket(energy: float) -> float | None:
    if energy <= 0 or not math.isfinite(energy):
        return None
    val = float(np.round(energy / 5.0) * 5.0)
    return float(np.clip(max(val, 5.0), *ICEBERG_RANGE))


def _prep_query(
    mz: np.ndarray,
    it: np.ndarray,
    floor: float = 0.002,
    topk: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    if len(mz) == 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    mx = float(it.max())
    if mx <= 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    keep = np.flatnonzero(it >= floor * mx)
    if len(keep) == 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    if len(keep) > topk:
        keep = np.sort(keep[np.argsort(it[keep])[-topk:]])
    om = mz[keep].astype(np.float64)
    oi = it[keep].astype(np.float64)
    p = oi / float(oi.sum())
    pos = p > 0
    ent = -float((p[pos] * np.log(p[pos])).sum())
    if ent < 3.0:
        p = np.power(p, 0.25 + 0.25 * ent)
        s2 = float(p.sum())
        if s2 > 0:
            p = p / s2
    return om, p


def _entropy_sim_20ppm(
    qm: np.ndarray,
    qp: np.ndarray,
    cm: np.ndarray,
    cp: np.ndarray,
    tol: float = 0.01,
    ppm: float = 20.0,
) -> float:
    n = len(qm)
    m = len(cm)
    if n == 0 or m == 0:
        return 0.0
    sa = -float((qp[qp > 0] * np.log(qp[qp > 0])).sum())
    sb = -float((cp[cp > 0] * np.log(cp[cp > 0])).sum())
    sab = 0.0
    i = 0
    j = 0
    while i < n and j < m:
        t = max(tol, qm[i] * ppm * 1e-6)
        d = qm[i] - cm[j]
        if d < -t:
            v = qp[i] * 0.5
            i += 1
        elif d > t:
            v = cp[j] * 0.5
            j += 1
        else:
            v = (qp[i] + cp[j]) * 0.5
            i += 1
            j += 1
        if v > 0:
            sab -= v * math.log(v)
    while i < n:
        v = qp[i] * 0.5
        if v > 0:
            sab -= v * math.log(v)
        i += 1
    while j < m:
        v = cp[j] * 0.5
        if v > 0:
            sab -= v * math.log(v)
        j += 1
    s = 1.0 - (2.0 * sab - sa - sb) / LOG4
    if s < 1e-9:
        return 0.0
    if s > 1.0:
        return 1.0
    return float(s)


def _clean_query(
    mz_raw: np.ndarray,
    it_raw: np.ndarray,
    prec: float,
    floor: float = 0.001,
    topk: int = 512,
    max_over_prec: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    valid = (
        (mz_raw > 0)
        & (mz_raw <= prec + max_over_prec)
        & np.isfinite(mz_raw)
        & np.isfinite(it_raw)
        & (it_raw > 0)
    )
    mz = mz_raw[valid]
    it = it_raw[valid]
    if len(mz) == 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    mx = float(it.max())
    if mx <= 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    keep = np.flatnonzero(it >= floor * mx)
    if len(keep) > topk:
        keep = keep[np.argsort(it[keep])[-topk:]]
    om = mz[keep].astype(np.float64)
    oi = (it[keep] / mx).astype(np.float64)
    order = np.argsort(om)
    return _prep_query(om[order], oi[order], 0.002, 256)


def _smi_props_worker(smis: list[str]) -> list[tuple[str, str, str | None, str | None, int]]:
    out = []
    for s in smis:
        mol = Chem.MolFromSmiles(s)
        fm = rdmd.CalcMolFormula(mol) if mol is not None else ""
        cs = canonical_smiles(s)
        mk = metric_key(s)
        g = root_graph(cs) if cs else None
        na = len(g[0].h) if g is not None else 0
        out.append((s, fm, cs, mk, na))
    return out


def _compute_smi_props(
    smis: list[str], workers: int
) -> tuple[dict[str, str], dict[str, str | None], dict[str, str | None], dict[str, int]]:
    fcache: dict[str, str] = {}
    cscache: dict[str, str | None] = {}
    mkcache: dict[str, str | None] = {}
    nacache: dict[str, int] = {}
    if workers > 1 and len(smis) > 128:
        chunks = [smis[i : i + 64] for i in range(0, len(smis), 64)]
        with mp.get_context("spawn").Pool(min(workers, len(chunks))) as pool:
            for part in pool.imap_unordered(_smi_props_worker, chunks):
                for s, fm, cs, mk, na in part:
                    fcache[s] = fm
                    cscache[s] = cs
                    mkcache[s] = mk
                    if cs:
                        nacache[cs] = na
    else:
        for s, fm, cs, mk, na in _smi_props_worker(smis):
            fcache[s] = fm
            cscache[s] = cs
            mkcache[s] = mk
            if cs:
                nacache[cs] = na
    return fcache, cscache, mkcache, nacache


def _set_gpu_env(gpu_idx: int, worker_count: int) -> None:
    if worker_count > 1:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible:
            devs = [x.strip() for x in visible.split(",") if x.strip()]
            if len(devs) > gpu_idx:
                os.environ["CUDA_VISIBLE_DEVICES"] = devs[gpu_idx]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def _iceberg_worker(
    gpu_idx: int,
    worker_count: int,
    weights_s: str,
    keys: list[tuple[str, str, str, float]],
    batch: int,
    atoms: int,
    out_path: str,
) -> None:
    _set_gpu_env(gpu_idx, worker_count)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Iceberg.load(Path(weights_s), device)
    mzs, heights = predict_spectra(
        model,
        [k[0] for k in keys],
        [k[3] for k in keys],
        [k[1] for k in keys],
        [k[2] for k in keys],
        batch,
        False,
        atoms=atoms,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    out: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for idx, k in enumerate(keys):
        cnt = int((heights[idx] > 0).sum())
        mz = mzs[idx, :cnt].astype(np.float64)
        ht = heights[idx, :cnt].astype(np.float64)
        if cnt > 0:
            order = np.argsort(mz)
            mz, ht = mz[order], ht[order]
        pm, pp = _prep_query(mz, ht, 0.002, 256)
        out[k] = (mz, ht, pm, pp)
    with open(out_path, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _run_iceberg(
    weights: Path,
    keys: list[tuple[str, str, str, float]],
    nacache: dict[str, int],
    batch: int,
    atoms: int,
    parts: int,
    tmp_dir: Path,
    tag: str,
) -> dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if not keys:
        return {}
    sorted_keys = sorted(keys, key=lambda k: (nacache.get(k[0], 0), k))
    n_workers = min(parts, len(sorted_keys))
    if n_workers <= 1:
        out_p = tmp_dir / f"ice_{tag}_0.pkl"
        _iceberg_worker(0, 1, str(weights), sorted_keys, batch, atoms, str(out_p))
        with open(out_p, "rb") as f:
            return pickle.load(f)
    ctx = mp.get_context("spawn")
    procs = []
    paths = []
    for g in range(n_workers):
        out_p = tmp_dir / f"ice_{tag}_{g}.pkl"
        paths.append(out_p)
        p = ctx.Process(
            target=_iceberg_worker,
            args=(g, n_workers, str(weights), sorted_keys[g::n_workers], batch, atoms, str(out_p)),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"ICEBERG worker failed with exit {p.exitcode}")
    merged: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for out_p in paths:
        with open(out_p, "rb") as f:
            merged.update(pickle.load(f))
    return merged


def _init_fiora_worker(fiora_pkg_dir: str) -> None:
    if fiora_pkg_dir and fiora_pkg_dir not in sys.path:
        sys.path.insert(0, fiora_pkg_dir)


def _build_fiora_mol(smiles: str) -> tuple[str, dict | None]:
    try:
        from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
        from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
        from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
        from fiora.MOL.constants import DEFAULT_MODE_MAP
        from fiora.MOL.Metabolite import Metabolite

        node_enc = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
        bond_enc = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
        n_modes = len(DEFAULT_MODE_MAP)
        met = Metabolite(smiles)
        if not met.is_single_connected_structure():
            return smiles, None
        met.create_molecular_structure_graph()
        met.compute_graph_attributes(node_enc, bond_enc)
        met.add_metadata({}, None, None)
        met.rt_setup_features = torch.zeros(1, 0, dtype=torch.float32)
        met.fragment_MOL(depth=1)
        data = met.as_geometric_data(with_labels=False)
        edge_tuples = list(met.edges_as_tuples)
        if not edge_tuples:
            return smiles, None
        edge_map = met.fragmentation_tree.edge_map
        prec = edge_map[None]
        events = []
        for i, edge in enumerate(edge_tuples):
            if edge[0] > edge[1]:
                continue
            frags = edge_map.get(edge)
            if not frags:
                continue
            lf = frags.get("left")
            if lf is not None:
                for mode, idx in DEFAULT_MODE_MAP.items():
                    events.append((i, idx, float(lf.mz[mode])))
            rf = frags.get("right")
            if rf is not None:
                for mode, idx in DEFAULT_MODE_MAP.items():
                    ridx = (idx + n_modes) % (2 * n_modes)
                    events.append((i, ridx, float(rf.mz[mode])))
        return smiles, {
            "weight": float(met.ExactMolWeight),
            "n_edges": len(edge_tuples),
            "prec_mzs": {k: float(v) for k, v in prec.mz.items()},
            "events": events,
            "elem_comp": CovariateFeatureEncoder.get_element_composition(met.Graph).numpy(),
            "data_np": {k: v.numpy() for k, v in data.to_dict().items()},
        }
    except (
        ArithmeticError,
        AssertionError,
        AttributeError,
        LookupError,
        NotImplementedError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        return smiles, None


def _patch_fiora_batching(model: object) -> None:
    def _fixed_concat(self, X, batch):
        src, dst = batch["edge_index"]
        node_pairs = torch.cat([X[src], X[dst]], dim=1)
        if self.subgraph_features:
            num_edges = batch.edge_index.size(1)
            edge_batch_map = batch.batch[src]
            raw_l = batch.subgraph_idx_left
            raw_r = batch.subgraph_idx_right
            offset = batch.ptr[edge_batch_map].unsqueeze(1)
            left_mask = (raw_l != -1).flatten()
            right_mask = (raw_r != -1).flatten()
            left_flat = (raw_l + offset).flatten()
            right_flat = (raw_r + offset).flatten()
            left_batch_vec = torch.arange(num_edges, device=X.device).repeat_interleave(raw_l.size(1))
            right_batch_vec = torch.arange(num_edges, device=X.device).repeat_interleave(raw_r.size(1))
            pooled_left = torch.zeros(num_edges, X.size(1), device=X.device)
            pooled_right = torch.zeros(num_edges, X.size(1), device=X.device)
            if left_mask.any():
                pooled_left = self.pooling_func(
                    X[left_flat[left_mask]], left_batch_vec[left_mask], size=num_edges
                )
            if right_mask.any():
                pooled_right = self.pooling_func(
                    X[right_flat[right_mask]], right_batch_vec[right_mask], size=num_edges
                )
            node_pairs = torch.cat(
                [node_pairs, torch.cat([pooled_left, pooled_right], dim=1), batch["edge_elem_comp"]],
                dim=1,
            )
        return node_pairs

    model.edge_module.concat_node_pairs = types.MethodType(_fixed_concat, model.edge_module)


def _encode_covariate(
    setup_enc: object,
    ce: float,
    mw: float,
    precursor_mode: str,
    elem_comp: torch.Tensor,
) -> torch.Tensor:
    vec = torch.zeros(1, setup_enc.encoding_dim, dtype=torch.float32)
    vec[:, setup_enc.one_hot_mapper["collision_energy"]] = max(0.0, min(1.0, float(ce) / 100.0))
    vec[:, setup_enc.one_hot_mapper["molecular_weight"]] = max(0.0, min(1.0, float(mw) / 1000.0))
    vec[:, setup_enc.one_hot_mapper["precursor_mode"][precursor_mode]] = 1.0
    vec[:, setup_enc.one_hot_mapper["instrument"]["HCD"]] = 1.0
    start = min(setup_enc.one_hot_mapper["element_composition"].values())
    vec[:, start : start + len(elem_comp)] = elem_comp.unsqueeze(0)
    return vec


def _simulate_from_probs(
    mol_info: dict,
    probs: torch.Tensor,
    precursor_mode: str,
    n_modes: int,
    min_intensity: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    mzs = [mol_info["prec_mzs"][precursor_mode]]
    ints = [float(probs[-1].item())]
    edge_probs = probs[:-2].unflatten(-1, sizes=(-1, n_modes * 2)).tolist()
    for ei, ci, mz in mol_info["events"]:
        val = edge_probs[ei][ci]
        if val > min_intensity:
            mzs.append(mz)
            ints.append(float(val))
    arr_mz = np.asarray(mzs, dtype=np.float64)
    arr_it = np.asarray(ints, dtype=np.float64)
    keep = arr_it > 0
    if not keep.any():
        return np.empty(0, np.float64), np.empty(0, np.float64)
    k = np.round(arr_mz[keep], 4)
    u, inv = np.unique(k, return_inverse=True)
    w = np.bincount(inv, weights=arr_it[keep])
    mx = float(w.max())
    if mx <= 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    w = w / mx
    order = np.argsort(u)
    return u[order], w[order]


def _fiora_gpu_worker(
    gpu_idx: int,
    worker_count: int,
    fiora_pkg_dir: str,
    weights_s: str,
    in_pkl: str,
    out_pkl: str,
    batch_size: int,
) -> None:
    _set_gpu_env(gpu_idx, worker_count)
    if fiora_pkg_dir not in sys.path:
        sys.path.insert(0, fiora_pkg_dir)
    import torch_geometric as geom
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
    from fiora.GNN.FioraModel import FioraModel
    from fiora.MOL.constants import DEFAULT_MODE_MAP

    with open(in_pkl, "rb") as f:
        jobs, sub_cache = pickle.load(f)

    mol_objs: dict[str, dict] = {}
    for smi, info in sub_cache.items():
        mol_objs[smi] = {
            "weight": info["weight"],
            "n_edges": info["n_edges"],
            "prec_mzs": info["prec_mzs"],
            "events": info["events"],
            "elem_comp": torch.from_numpy(info["elem_comp"]),
            "data": geom.data.Data(**{k: torch.from_numpy(v) for k, v in info["data_np"].items()}),
        }

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    params = json.loads((Path(weights_s).parent / "fiora_OS_v1.0.0_params.json").read_text())
    model = FioraModel(params)
    model.load_state_dict(torch.load(weights_s, map_location="cpu", weights_only=True))
    model = model.eval().to(dev)
    _patch_fiora_batching(model)
    setup_enc = CovariateFeatureEncoder(
        feature_list=[
            "collision_energy",
            "molecular_weight",
            "precursor_mode",
            "instrument",
            "element_composition",
        ],
        sets_overwrite=params["setup_features_categorical_set"],
    )
    setup_enc.normalize_features["collision_energy"]["max"] = 100.0
    setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    n_modes = len(DEFAULT_MODE_MAP)

    preds: dict[tuple[str, str, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start : start + batch_size]
        data_list = []
        for smi, adduct, ce in chunk:
            info = mol_objs[smi]
            d = info["data"].clone()
            cov_g = _encode_covariate(setup_enc, ce, info["weight"], adduct, info["elem_comp"])
            d.static_graph_features = cov_g
            d.static_edge_features = cov_g.expand(info["n_edges"], -1)
            data_list.append(d)
        batch = geom.data.Batch.from_data_list(data_list).to(dev)
        with torch.no_grad():
            out = model(batch, with_RT=False, with_CCS=False)
        probs = out["fragment_probs"].cpu()
        ptrs = out["segment_ptr"].cpu().tolist()
        for idx, (smi, adduct, ce) in enumerate(chunk):
            info = mol_objs[smi]
            p_slice = probs[ptrs[idx] : ptrs[idx + 1]]
            mz, ht = _simulate_from_probs(info, p_slice, adduct, n_modes, 0.001)
            pm, pp = _prep_query(mz, ht, 0.002, 256)
            preds[(smi, adduct, ce)] = (mz, ht, pm, pp)
    if dev == "cuda:0":
        torch.cuda.synchronize()
    with open(out_pkl, "wb") as f:
        pickle.dump(preds, f, protocol=pickle.HIGHEST_PROTOCOL)
    del model
    gc.collect()
    if dev == "cuda:0":
        torch.cuda.empty_cache()


def _run_fiora(
    fiora_pkg_dir: Path,
    weights: Path,
    fiora_smis: list[str],
    fiora_jobs: list[tuple[str, str, float]],
    batch_size: int,
    workers: int,
    parts: int,
    tmp_dir: Path,
) -> dict[tuple[str, str, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if not fiora_smis or not fiora_jobs:
        return {}
    mol_cache: dict[str, dict | None] = {}
    if workers > 1 and len(fiora_smis) > 32:
        with mp.get_context("spawn").Pool(
            min(workers, len(fiora_smis)),
            initializer=_init_fiora_worker,
            initargs=(str(fiora_pkg_dir),),
        ) as ex:
            for smi, info in ex.imap_unordered(_build_fiora_mol, fiora_smis, chunksize=32):
                mol_cache[smi] = info
    else:
        _init_fiora_worker(str(fiora_pkg_dir))
        for smi in fiora_smis:
            _, info = _build_fiora_mol(smi)
            mol_cache[smi] = info

    jobs = sorted(j for j in fiora_jobs if mol_cache.get(j[0]) is not None)
    if not jobs:
        return {}

    n_workers = min(parts, len(jobs))
    if n_workers <= 1:
        in_p = tmp_dir / "fiora_in_0.pkl"
        out_p = tmp_dir / "fiora_out_0.pkl"
        sub_cache = {j[0]: mol_cache[j[0]] for j in jobs}
        with open(in_p, "wb") as f:
            pickle.dump((jobs, sub_cache), f, protocol=pickle.HIGHEST_PROTOCOL)
        _fiora_gpu_worker(0, 1, str(fiora_pkg_dir), str(weights), str(in_p), str(out_p), batch_size)
        with open(out_p, "rb") as f:
            return pickle.load(f)

    ctx = mp.get_context("spawn")
    procs = []
    out_paths = []
    for g in range(n_workers):
        shard = jobs[g::n_workers]
        sub_cache = {j[0]: mol_cache[j[0]] for j in shard}
        in_p = tmp_dir / f"fiora_in_{g}.pkl"
        out_p = tmp_dir / f"fiora_out_{g}.pkl"
        out_paths.append(out_p)
        with open(in_p, "wb") as f:
            pickle.dump((shard, sub_cache), f, protocol=pickle.HIGHEST_PROTOCOL)
        p = ctx.Process(
            target=_fiora_gpu_worker,
            args=(g, n_workers, str(fiora_pkg_dir), str(weights), str(in_p), str(out_p), batch_size),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"FIORA worker failed with exit {p.exitcode}")
    preds: dict[tuple[str, str, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for out_p in out_paths:
        with open(out_p, "rb") as f:
            preds.update(pickle.load(f))
    return preds


def _score_ice_spec(
    qm: np.ndarray,
    qp: np.ndarray,
    adduct: str,
    inst: str,
    ce: float,
    cs: str,
    preds: dict,
) -> float | None:
    eb = _ce_bucket(ce)
    if eb is not None:
        rec = preds.get((cs, adduct, inst, eb))
        if rec is None or len(rec[2]) == 0:
            return None
        return _entropy_sim_20ppm(qm, qp, rec[2], rec[3])
    raw_parts = []
    for ev in SUM_CE:
        rec = preds.get((cs, adduct, inst, ev))
        if rec is not None and len(rec[0]) > 0:
            raw_parts.append((rec[0], rec[1] / max(float(rec[1].max()), 1e-12)))
    if len(raw_parts) != len(SUM_CE):
        return None
    cm, ch = combined(raw_parts)
    ch = ch / max(float(ch.max()), 1e-12)
    ord_c = np.argsort(cm)
    pm, pp = _prep_query(cm[ord_c], ch[ord_c], 0.002, 256)
    return _entropy_sim_20ppm(qm, qp, pm, pp) if len(pm) > 0 else None


def _score_fiora_spec(
    qm: np.ndarray,
    qp: np.ndarray,
    adduct: str,
    ce: float,
    smi: str,
    preds: dict,
) -> float | None:
    eb = _ce_bucket(ce)
    if eb is not None:
        rec = preds.get((smi, adduct, float(eb)))
        if rec is None or len(rec[2]) == 0:
            return None
        return _entropy_sim_20ppm(qm, qp, rec[2], rec[3])
    parts = [preds.get((smi, adduct, float(ev))) for ev in SUM_CE]
    if any(p is None or len(p[0]) == 0 for p in parts):
        return None
    m_cat = np.concatenate([p[0] for p in parts])
    h_cat = np.concatenate([p[1] for p in parts])
    u_k, inv = np.unique(np.round(m_cat, 4), return_inverse=True)
    w_sum = np.bincount(inv, weights=h_cat)
    w_sum = w_sum / max(float(w_sum.max()), 1e-12)
    ord_u = np.argsort(u_k)
    pm, pp = _prep_query(u_k[ord_u], w_sum[ord_u], 0.002, 256)
    return _entropy_sim_20ppm(qm, qp, pm, pp) if len(pm) > 0 else None


def _spectral_top_from_works(works: tuple[Path, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for w in works:
        sp = w / "packs" / "joint" / "spectral-class2.parquet"
        if not sp.is_file():
            continue
        df = pl.read_parquet(sp, columns=["molecule_id", "spectral_scores"])
        for mid, sc_list in df.iter_rows():
            top = float(max(sc_list)) if sc_list else 0.0
            mid_s = str(mid)
            if top > out.get(mid_s, 0.0):
                out[mid_s] = top
    return out


class FastIsomerRerankCLI(CLISettings):
    model_config = describe(
        "Same-formula top-25 ICEBERG + FIORA OS v1.0.0 isomer reranker for fast S98 inference"
    )

    data_root: Path = Field(description="Directory containing test.parquet and sample_submission.csv")
    input_sub: Path = Field(description="Input S98 submission CSV")
    output_sub: Path = Field(description="Output reranked submission CSV")
    scored_dir: Path = Field(description="Directory containing scored-{0..4}.parquet")
    rerank_dir: Path = Field(description="Staged forward-rerank dataset directory")
    works: tuple[Path, ...] = Field(default=(), description="Optional unit work directories")
    w_ice: float = Field(default=0.15)
    w_fiora: float = Field(default=0.15)
    tau: float = Field(default=0.03)
    lock_mode: Literal["none", "spec90", "spec90_or_p1_80", "always"] = Field(default="none")
    top_n: int = Field(default=MAX_GUESSES)
    ice_batch: int = Field(default=64)
    ice_atoms: int = Field(default=1536)
    fiora_batch: int = Field(default=64)
    workers: int = Field(default=4)
    parts: int = Field(default=0)

    def cli_cmd(self) -> None:
        t0 = time.perf_counter()
        n_gpus = self.parts if self.parts > 0 else max(torch.cuda.device_count(), 1)
        sample_df = pl.read_csv(self.data_root / "sample_submission.csv")
        in_df = pl.read_csv(
            self.input_sub, schema_overrides={"molecule_id": pl.String, "smiles": pl.String}
        )
        guesses: dict[str, list[str]] = {
            str(mid): parse_guesses(raw or "")[:MAX_GUESSES]
            for mid, raw in in_df.select("molecule_id", "smiles").iter_rows()
        }
        all_smis = sorted({s for lst in guesses.values() for s in lst})
        fcache, cscache, mkcache, nacache = _compute_smi_props(all_smis, self.workers)

        cands_by_mid: dict[str, list[str]] = {}
        multi_smis_all: set[str] = set()
        for mid, lst in guesses.items():
            sl = lst[: self.top_n]
            fc: dict[str, int] = {}
            for s in sl:
                fm = fcache.get(s, "")
                if fm:
                    fc[fm] = fc.get(fm, 0) + 1
            m_smis = [s for s in sl if fc.get(fcache.get(s, ""), 0) >= 2]
            if m_smis:
                cands_by_mid[mid] = m_smis
                multi_smis_all.update(m_smis)

        rows = spectrum_features(
            pl.read_parquet(
                self.data_root / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
            ).filter(pl.col("adduct").is_in(ICEBERG_ADDUCTS))
        )
        queries: dict[str, list[tuple[np.ndarray, np.ndarray, float, str, str]]] = {}
        for mid, mzs_raw, hts_raw, prec, energy, adduct, inst_raw, tims in zip(
            rows["molecule_id"].to_list(),
            rows["ms2_mzs"].to_list(),
            rows["ms2_normalized_intensities"].to_list(),
            rows["precursor_mz"].to_list(),
            rows["energy"].to_list(),
            rows["adduct"].to_list(),
            rows["instrument_type"].to_list(),
            rows["timstof"].to_list(),
            strict=True,
        ):
            mid_s = str(mid)
            if mid_s not in cands_by_mid or mzs_raw is None or hts_raw is None or prec is None:
                continue
            qm, qp = _clean_query(
                np.asarray(mzs_raw, np.float64),
                np.asarray(hts_raw, np.float64),
                float(prec),
            )
            if len(qm) == 0:
                continue
            inst = instrument_class(inst_raw, bool(tims))
            if inst not in ICEBERG_INSTRUMENTS:
                inst = "Orbitrap"
            ev_q = float(energy) if energy is not None else -1.0
            queries.setdefault(mid_s, []).append((qm, qp, ev_q, str(adduct), inst))

        rel_keys: set[tuple[str, str, str, float]] = set()
        ft_keys: set[tuple[str, str, str, float]] = set()
        fiora_jobs: set[tuple[str, str, float]] = set()
        fiora_smis: set[str] = set()
        for mid_s, qs in queries.items():
            smis = cands_by_mid.get(mid_s, [])
            if not smis:
                continue
            for _qm, _qp, ce, ad, inst in qs:
                eb = _ce_bucket(ce)
                ces = (eb,) if eb is not None else SUM_CE
                for smi in smis:
                    cs = cscache.get(smi) or ""
                    if self.w_ice != 0.0 and cs:
                        if ad == "[M+H]+":
                            for ev in ces:
                                rel_keys.add((cs, ad, inst, ev))
                        else:
                            for ev in ces:
                                ft_keys.add((cs, ad, inst, ev))
                    if self.w_fiora != 0.0 and ad in FIORA_ADDUCTS:
                        fiora_smis.add(smi)
                        for ev in ces:
                            fiora_jobs.add((smi, ad, float(ev)))

        with tempfile.TemporaryDirectory(prefix="rerank_") as td:
            tmp_dir = Path(td)
            t_ice = time.perf_counter()
            rel_preds = (
                _run_iceberg(
                    self.rerank_dir / "iceberg-released.pt",
                    sorted(rel_keys),
                    nacache,
                    self.ice_batch,
                    self.ice_atoms,
                    n_gpus,
                    tmp_dir,
                    "rel",
                )
                if self.w_ice != 0.0
                else {}
            )
            ft_preds = (
                _run_iceberg(
                    self.rerank_dir / "iceberg-finetuned.pt",
                    sorted(ft_keys),
                    nacache,
                    self.ice_batch,
                    self.ice_atoms,
                    n_gpus,
                    tmp_dir,
                    "ft",
                )
                if self.w_ice != 0.0
                else {}
            )
            ice_s = time.perf_counter() - t_ice

            t_fio = time.perf_counter()
            fiora_preds = (
                _run_fiora(
                    self.rerank_dir / "fiora_pkg",
                    self.rerank_dir / "fiora_OS_v1.0.0_state.pt",
                    sorted(fiora_smis),
                    sorted(fiora_jobs),
                    self.fiora_batch,
                    self.workers,
                    n_gpus,
                    tmp_dir,
                )
                if self.w_fiora != 0.0
                else {}
            )
            fiora_s = time.perf_counter() - t_fio

        ice_scores: dict[str, dict[str, float | None]] = {}
        fiora_scores: dict[str, dict[str, float | None]] = {}
        for mid_s, qs in queries.items():
            smis = cands_by_mid.get(mid_s, [])
            if not smis or not qs:
                continue
            ib: dict[str, float | None] = {}
            fb: dict[str, float | None] = {}
            for smi in smis:
                cs = cscache.get(smi) or ""
                mk = mkcache.get(smi)
                ice_vals = []
                fio_vals = []
                for qm, qp, ce, ad, inst in qs:
                    if self.w_ice != 0.0 and cs:
                        v = (
                            _score_ice_spec(qm, qp, ad, inst, ce, cs, rel_preds)
                            if ad == "[M+H]+"
                            else _score_ice_spec(qm, qp, ad, inst, ce, cs, ft_preds)
                        )
                        if v is None and ad != "[M+H]+":
                            v = _score_ice_spec(qm, qp, ad, inst, ce, cs, rel_preds)
                        if v is not None:
                            ice_vals.append(v)
                    if self.w_fiora != 0.0 and ad in FIORA_ADDUCTS:
                        fv = _score_fiora_spec(qm, qp, ad, ce, smi, fiora_preds)
                        if fv is not None:
                            fio_vals.append(fv)
                iv = float(np.mean(ice_vals)) if ice_vals else None
                fvv = float(np.mean(fio_vals)) if fio_vals else None
                ib[smi] = iv
                fb[smi] = fvv
                if mk:
                    ib[mk] = iv
                    fb[mk] = fvv
            ice_scores[mid_s] = ib
            fiora_scores[mid_s] = fb

        n_units = max(len(self.works), 5)
        s98_meta = extract_s98_base_scores(
            self.scored_dir,
            work_root=None,
            n_units=n_units,
            top_k_names=guesses,
            key_cache=mkcache,
        )
        sp_map = _spectral_top_from_works(self.works)
        for mid_s, sp_top in sp_map.items():
            if mid_s in s98_meta and sp_top > s98_meta[mid_s].get("spectral_top", 0.0):
                s98_meta[mid_s]["spectral_top"] = sp_top

        changed_r1 = 0
        reranked: dict[str, list[str]] = {}
        for mid_s, smis in guesses.items():
            if len(smis) < 2:
                reranked[mid_s] = list(smis)
                continue
            m_info = s98_meta.get(mid_s)
            if self.lock_mode == "always":
                lock_r1 = True
            elif self.lock_mode == "spec90" and m_info:
                lock_r1 = float(m_info.get("spectral_top", 0.0)) >= 0.90
            elif self.lock_mode == "spec90_or_p1_80" and m_info:
                lock_r1 = float(m_info.get("spectral_top", 0.0)) >= 0.90 or float(m_info.get("p1", 0.0)) >= 0.80
            else:
                lock_r1 = False

            table = m_info["z"] if m_info else {}
            floor_v = min(table.values()) if table else -10.0
            base_scores = []
            for i, s in enumerate(smis):
                mk = mkcache.get(s) or f"raw:{s}"
                v = table.get(mk)
                base_scores.append(float(v) if v is not None else floor_v - 1e-3 * (i + 1))

            forms = [fcache.get(s, "") for s in smis]
            terms = []
            if self.w_ice != 0.0:
                terms.append((ice_scores.get(mid_s, {}), self.w_ice, self.tau))
            if self.w_fiora != 0.0:
                terms.append((fiora_scores.get(mid_s, {}), self.w_fiora, self.tau))
            order = rerank_isomers(
                smis,
                base_scores,
                forms,
                terms,
                mkcache,
                top_n=self.top_n,
                min_covered=2,
                lock_r1=lock_r1,
                base_tau=0.0,
            )
            new_smis = [smis[i] for i in order]
            reranked[mid_s] = new_smis
            if new_smis[0] != smis[0]:
                changed_r1 += 1

        out_df = pl.DataFrame(
            [
                (
                    str(mid),
                    SEPARATOR.join(reranked.get(str(mid)) or guesses.get(str(mid)) or [FALLBACK_SMILES]),
                )
                for mid in sample_df["molecule_id"].to_list()
            ],
            schema=["molecule_id", "smiles"],
            orient="row",
        )
        validate_submission(out_df, sample_df)
        self.output_sub.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = self.output_sub.with_suffix(".csv.tmp")
        out_df.write_csv(tmp_out)
        os.replace(tmp_out, self.output_sub)

        stats = {
            "molecules": out_df.height,
            "multi_isomer_mols": len(cands_by_mid),
            "multi_isomer_unique_smis": len(multi_smis_all),
            "ice_rel_keys": len(rel_keys),
            "ice_ft_keys": len(ft_keys),
            "fiora_jobs": len(fiora_jobs),
            "changed_r1": changed_r1,
            "ice_s": round(ice_s, 2),
            "fiora_s": round(fiora_s, 2),
            "total_s": round(time.perf_counter() - t0, 2),
            "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
        }
        (self.scored_dir / "rerank-stats.json").write_text(json.dumps(stats, indent=1))
        print("fast_isomer_rerank", stats, flush=True)


if __name__ == "__main__":
    CliApp.run(FastIsomerRerankCLI)
