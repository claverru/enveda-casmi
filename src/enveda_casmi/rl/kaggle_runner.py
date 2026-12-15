from __future__ import annotations

import contextlib
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from enveda_casmi.chemistry import ELEMENTS, canonical_tautomer, molecule_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.ranking.contrastive import (
    ContrastiveSettings,
    PointwiseCleavageScorer,
)
from enveda_casmi.ranking.contrastive_data import assemble_pointwise, collate_eval
from enveda_casmi.ranking.dataset import (
    NO_RANK,
    assemble,
    collate,
    heavy_signature,
    molecule_spectra,
)
from enveda_casmi.ranking.model import CleavageRanker, RankerSettings, listed
from enveda_casmi.rl.bench133 import MaskedClass3RefIndex, _formula_str_from_vec
from enveda_casmi.rl.env import (
    GraphState,
    _load_lib,
    state_from_smiles,
    target_formula_to_invariants,
)
from enveda_casmi.rl.guarded_replay import (
    _MG,
    OpenSearchTask,
    _bernoulli_log_odds,
    _cand_guard_features,
    _fast_cleave_smi,
    _fp_bern,
    _fp_bern_taut_aware,
    _heavy_formula_key,
    _is_base_tautomer_dup_fast,
    _metric_and_ik14,
    _passes_guard_floors,
    _predict_prob,
    _prepare_base_index,
    _preselect_archive_hashes,
    _raw_ik14,
    _safe_formula_counts,
    _stage15_scores,
    search_open_molecules_with_analog_beam,
    select_pass2_candidates,
)
from enveda_casmi.rl.model import CleavageRLModel, load_pointwise_v7
from enveda_casmi.rl.motifs import MOTIF_F_HEAVY
from enveda_casmi.rl.rerank import FEATURE_SCALE_FLOORS, load_reranker_config

RDLogger.DisableLog("rdApp.*")

ALLOWED_SYMBOLS = frozenset(ELEMENTS)
CRV2_BATCH = 1
HASH_CHUNK = 8 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(text: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _check_deadline(deadline: float | None, stage: str) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.time()
    if remaining <= 5.0:
        raise TimeoutError(
            f"phase4_rl: deadline reached before {stage} ({remaining:.1f}s left)"
        )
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
        Path("../enveda-CASMI-specflux/src/enveda_casmi"),
    ]
    for cand in candidates:
        if (cand / "specflux").is_dir():
            cand_s = str(cand.resolve())
            if cand_s not in enveda_casmi.__path__:
                enveda_casmi.__path__.append(cand_s)
            os.environ["ENVEDA_SPECFLUX_PKG"] = cand_s
            return
    raise ModuleNotFoundError(
        f"phase4_rl: enveda_casmi.specflux not found in sys.path or {specflux_dir}/code/enveda_casmi"
    )


def _ensure_specsearch_import(specflux_dir: Path) -> None:
    if importlib.util.find_spec("enveda_casmi.specsearch") is not None:
        return
    import enveda_casmi

    candidates = [
        Path("src/enveda_casmi"),
        specflux_dir.parent / "code" / "enveda_casmi",
    ]
    for cand in candidates:
        if (cand / "specsearch").is_dir():
            cand_s = str(cand.resolve())
            if cand_s not in enveda_casmi.__path__:
                enveda_casmi.__path__.append(cand_s)
            return
    raise ModuleNotFoundError("phase4_rl: enveda_casmi.specsearch not found in sys.path")


def _read_submission(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    order: list[str] = []
    lists: dict[str, list[str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, strict=True):
            mid = str(row["molecule_id"])
            smis = [s for s in row["smiles"].split(";") if s]
            order.append(mid)
            lists[mid] = smis
    return order, lists


def _write_submission(
    order: list[str], lists: dict[str, list[str]], dst: Path
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["molecule_id", "smiles"])
        for mid in order:
            w.writerow([mid, ";".join(lists[mid][:25])])
    os.replace(tmp, dst)


def _load_specflux_queries(
    test_parquet: Path, wanted: set[str]
) -> dict[str, list[dict]]:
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


def _resolve_pc_weights(weights: Path, expected_sha: str = "") -> list[Path]:
    if weights.is_dir():
        paths = sorted(p for p in weights.glob("*.pt") if p.is_file())
        if not paths:
            raise FileNotFoundError(f"phase4_rl: no .pt files in {weights}")
    elif weights.is_file():
        paths = [weights]
    else:
        raise FileNotFoundError(f"phase4_rl: missing pc_weights: {weights}")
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
                    f"phase4_rl: pc weights set mismatch: {sorted(sha_map.keys())} != {sorted(want.keys())}"
                )
            for k, v in want.items():
                if sha_map[k] != v:
                    raise RuntimeError(
                        f"phase4_rl: pc weights sha mismatch for {k}: {sha_map[k]} != {v}"
                    )
        else:
            if len(paths) != 1:
                raise RuntimeError("phase4_rl: single pc_expected_sha for multi-fold weights")
            only = paths[0].name
            if sha_map[only] != expected_sha:
                raise RuntimeError(
                    f"phase4_rl: pc weights sha mismatch: {sha_map[only]} != {expected_sha}"
                )
    return paths


def export_compact_rl_checkpoint(
    rl_ckpt: Path,
    out_path: Path,
    scorer_override: Path | None = None,
) -> dict:
    ckpt = torch.load(rl_ckpt, map_location="cpu", weights_only=False)
    scorer_path = (
        scorer_override if scorer_override is not None else Path(ckpt["scorer_ckpt"])
    )
    scorer, scorer_saved = load_pointwise_v7(scorer_path, device="cpu")
    model = CleavageRLModel(scorer, freeze_scorer=True)
    if ckpt.get("scorer_included", False) and scorer_override is None:
        model.load_state_dict(ckpt["state_dict"], strict=True)
    else:
        sd_pol = {
            k: v for k, v in ckpt["state_dict"].items() if not k.startswith("scorer.")
        }
        missing, unexpected = model.load_state_dict(sd_pol, strict=False)
        bad_missing = [k for k in missing if not k.startswith("scorer.")]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"export_compact_rl_checkpoint: mismatch missing={bad_missing} unexpected={unexpected}"
            )
    model_cfg = ContrastiveSettings.model_validate(scorer_saved["settings"]["model"])
    scorer_settings_json = json.loads(model_cfg.model_dump_json())
    sd_fp16 = {
        k: (
            v.detach().cpu().to(torch.float16)
            if v.is_floating_point()
            else v.detach().cpu()
        )
        for k, v in model.state_dict().items()
    }
    payload = {
        "format": "cleavage_rl_v4_compact_fp16",
        "scorer_model_settings": scorer_settings_json,
        "scorer_graph_config": scorer_saved["graph_config"],
        "state_dict": sd_fp16,
        "meta": {
            "source_rl_ckpt": rl_ckpt.name,
            "source_scorer_ckpt": scorer_path.name,
            "rl_meta": ckpt.get("meta", {}),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return {
        "path": str(out_path),
        "mib": round(out_path.stat().st_size / (1024 * 1024), 2),
        "sha256": _sha256_file(out_path),
        "n_tensors": len(sd_fp16),
    }


def load_compact_rl_checkpoint(
    path: Path,
    experiment: Path,
    device: torch.device,
    expected_sha: str = "",
) -> CleavageRLModel:
    if not path.is_file():
        raise FileNotFoundError(f"phase4_rl: missing rl_ckpt: {path}")
    if expected_sha:
        got = _sha256_file(path)
        if got != expected_sha:
            raise RuntimeError(
                f"phase4_rl: rl_ckpt sha mismatch: {got} != {expected_sha}"
            )
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("format") == "cleavage_rl_v4_compact_fp16":
        opts = ContrastiveSettings.model_validate(
            saved["scorer_model_settings"]
        ).model_copy(update={"experiment": experiment})
        scorer = PointwiseCleavageScorer(
            opts, pretrained=False, graph_config=saved["scorer_graph_config"]
        )
        model = CleavageRLModel(scorer, freeze_scorer=True)
        sd_fp32 = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in saved["state_dict"].items()
        }
        model.load_state_dict(sd_fp32, strict=True)
        return model.to(device).eval()

    scorer_path = Path(saved["scorer_ckpt"])
    sc_saved = torch.load(scorer_path, map_location="cpu", weights_only=False)
    opts = ContrastiveSettings.model_validate(
        sc_saved["settings"]["model"]
    ).model_copy(update={"experiment": experiment})
    scorer = PointwiseCleavageScorer(
        opts, pretrained=False, graph_config=sc_saved["graph_config"]
    )
    scorer.load_state_dict(sc_saved["state_dict"], strict=True)
    model = CleavageRLModel(scorer, freeze_scorer=True)
    if saved.get("scorer_included", False):
        model.load_state_dict(saved["state_dict"], strict=True)
    else:
        sd_pol = {
            k: v for k, v in saved["state_dict"].items() if not k.startswith("scorer.")
        }
        missing, unexpected = model.load_state_dict(sd_pol, strict=False)
        bad_missing = [k for k in missing if not k.startswith("scorer.")]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"phase4_rl: rl_ckpt mismatch missing={bad_missing} unexpected={unexpected}"
            )
    return model.to(device).eval()


def _load_crv2_fold(
    checkpoint: Path, experiment: Path, device: torch.device
) -> CleavageRanker:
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


def _score_crv2_5fold_kaggle(
    groups: list[dict],
    spec_map: dict[str, dict],
    crv2_dir: Path,
    folds: tuple[int, ...],
    device: torch.device,
    deadline: float | None = None,
) -> tuple[dict[tuple[str, int], list[float]], int, float]:
    t0 = time.perf_counter()
    items = []
    valid_groups = []
    for g in groups:
        mid = g["mid"]
        if mid not in spec_map:
            continue
        clvs = g["cleavages"]
        if any(c is None or len(c.masses) == 0 for c in clvs):
            continue
        if len({heavy_signature(c.graph) for c in clvs}) != 1:
            continue
        items.append(
            assemble(clvs, spec_map[mid], 0, False, np.full(len(clvs), NO_RANK, np.int32))
        )
        valid_groups.append(g)
    if not items:
        return {}, 0, 0.0
    experiment = crv2_dir / "config" / "baseline.yaml"
    acc = [np.zeros(len(g["smiles"]), dtype=np.float64) for g in valid_groups]
    nonfinite = 0
    for fold in folds:
        _check_deadline(deadline, f"crv2_fold{fold}")
        model = _load_crv2_fold(
            crv2_dir / f"fold{fold}" / "cleavage-ranker.pt", experiment, device
        )
        with torch.inference_mode():
            for start in range(0, len(items), CRV2_BATCH):
                _check_deadline(deadline, "crv2_infer")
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
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    out = {
        (g["mid"], g["group_id"]): acc[idx].tolist()
        for idx, g in enumerate(valid_groups)
    }
    return out, nonfinite, round(time.perf_counter() - t0, 2)


def _score_pc_5fold_kaggle(
    tasks: list[tuple[tuple, list, dict]],
    weights: Path,
    experiment: Path,
    device: torch.device,
    expected_sha: str = "",
    batch_size: int = 2,
    deadline: float | None = None,
) -> tuple[dict[tuple, list[float]], int, float, int]:
    paths = _resolve_pc_weights(weights, expected_sha)
    if not tasks:
        return {}, 0, 0.0, len(paths)
    t0 = time.perf_counter()
    models = []
    for p in paths:
        _check_deadline(deadline, f"pc_load_{p.name}")
        saved = torch.load(p, map_location="cpu", weights_only=False)
        opts = ContrastiveSettings.model_validate(saved["settings"]["model"]).model_copy(
            update={"experiment": experiment}
        )
        model = PointwiseCleavageScorer(
            opts, pretrained=False, graph_config=saved.get("graph_config")
        )
        model.load_state_dict(saved["state_dict"], strict=True)
        models.append(model.to(device).eval())
        del saved

    out: dict[tuple, list[float]] = {}
    nonfinite = 0
    n_folds = float(len(models))
    with torch.inference_mode():
        for start in range(0, len(tasks), max(1, batch_size)):
            _check_deadline(deadline, "pc_infer")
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
                    batch["atoms"],
                    batch["bonds"],
                    batch["hydrogens"],
                    batch["atom_mask"],
                )
                flat_sc, _, _ = model.score_from_encoded(
                    spec, owner, batch, atoms, edges, z_m
                )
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
    del models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, nonfinite, round(time.perf_counter() - t0, 2), len(paths)


def _metric_ik14_and_ct_bits(
    smi: str,
    mol: Chem.Mol | None,
    key_cache: dict[str, tuple[str | None, str | None]],
    ct_bits_cache: dict[str, np.ndarray | None],
) -> tuple[str | None, str | None, np.ndarray | None]:
    if smi in key_cache and smi in ct_bits_cache:
        mk, rk = key_cache[smi]
        return mk, rk, ct_bits_cache[smi]
    m = mol if mol is not None else Chem.MolFromSmiles(smi)
    if m is None:
        key_cache[smi] = (None, None)
        ct_bits_cache[smi] = None
        return None, None, None
    rk = _raw_ik14(m)
    mk = None
    ct_bits = None
    with contextlib.suppress(ValueError, RuntimeError, TypeError):
        ct = canonical_tautomer(Chem.Mol(m))
        if ct is not None:
            k = molecule_key(ct)
            mk = k[:14] if k else None
            on = _MG.GetFingerprint(ct).GetOnBits()
            ct_bits = (
                np.fromiter(on, dtype=np.int64, count=len(on))
                if len(on) > 0
                else np.empty(0, dtype=np.int64)
            )
        else:
            k = molecule_key(m)
            mk = k[:14] if k else None
    key_cache[smi] = (mk, rk)
    ct_bits_cache[smi] = ct_bits
    return mk, rk, ct_bits


def _set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _run_shard_inference(
    cfg: Phase4RLCLI,
    shard_ids: list[str],
    pre_sub_lists: dict[str, list[str]],
    parent_all: dict[str, dict],
    ss_fired_mids: set[str],
    e180_only: frozenset[str],
    mask_keys: set[str],
    device: torch.device,
) -> dict:
    _ensure_specflux_import(cfg.specflux_dir)
    _ensure_specsearch_import(cfg.specflux_dir)
    from enveda_casmi.specflux.inference import SpecFluxPredictor
    from enveda_casmi.specsearch.search import score_molecules_specflux_batched

    _set_deterministic(cfg.seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    stages: dict[str, object] = {}
    _check_deadline(cfg.deadline, "shard_load_inputs")
    t_prep = time.perf_counter()

    rr_weights, rr_floors = (
        load_reranker_config(cfg.rerank_weights)
        if cfg.rerank_weights.is_file()
        else (
            {
                "v7": 0.271,
                "fp_bern": 0.565,
                "exact": 0.412,
                "prox": 0.314,
                "motif": 0.185,
            },
            dict(FEATURE_SCALE_FLOORS),
        )
    )
    motif_table = np.load(cfg.motif_hashes)

    inp = np.load(cfg.fpmax_npz, allow_pickle=True)
    inp_mids = [str(x) for x in inp["molecule_ids"]]
    inp_pos = {m: i for i, m in enumerate(inp_mids)}
    raw_probs = inp["refiner_probs"].astype(np.float32)
    fp_5f = raw_probs.mean(axis=0) if raw_probs.ndim == 3 else raw_probs
    f_arr = inp["formulas"]
    f_probs = inp["formula_probs"]

    ref_idx = MaskedClass3RefIndex(cfg.ref_dir, mask_keys)
    wanted = set(shard_ids)
    spec_map = molecule_spectra(cfg.test, molecules=sorted(wanted))
    sf_queries = _load_specflux_queries(cfg.test, wanted)

    key_cache: dict[str, tuple[str | None, str | None]] = {}
    ct_bits_cache: dict[str, np.ndarray | None] = {}
    clv_cache: dict[str, object] = {}
    rl_tasks: list[OpenSearchTask] = []
    mol_meta: dict[str, dict] = {}
    nonfinite_fp = 0

    for mid in shard_ids:
        pos = inp_pos.get(mid)
        sp = spec_map.get(mid)
        if pos is None or sp is None:
            continue
        p_vec = fp_5f[pos]
        if not np.all(np.isfinite(p_vec)):
            nonfinite_fp += 1
            continue
        s98_list = pre_sub_lists.get(mid, [])
        if not s98_list:
            continue
        lo_f64 = _bernoulli_log_odds(p_vec)
        base_berns = []
        for s in s98_list[:6]:
            bm = Chem.MolFromSmiles(s)
            if bm is not None:
                base_berns.append(_fp_bern_taut_aware(bm, lo_f64))
        base_fp_bern = max(base_berns) if base_berns else -1e9

        pf0_t = None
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
        pf0_arr = np.asarray(pf0_t, dtype=np.int16)
        pf0_fh, pf0_ihd = target_formula_to_invariants(pf0_arr)

        same_s98: list[str] = []
        seen_ik: set[str] = set()
        seed_raw: list[tuple[str, str, int, np.ndarray | None, int | None]] = []
        for s in s98_list[:25]:
            cm = Chem.MolFromSmiles(s)
            if cm is None:
                continue
            Chem.RemoveStereochemistry(cm)
            if rdMolDescriptors.CalcMolFormula(cm) != target_mf:
                continue
            ik = _raw_ik14(cm)
            if ik and ik in seen_ik:
                continue
            cs = Chem.MolToSmiles(cm, isomericSmiles=False)
            if ik:
                seen_ik.add(ik)
            same_s98.append(cs)
            if len(same_s98) <= cfg.max_s98_seeds:
                seed_raw.append((cs, "s98_pf0", len(same_s98), pf0_fh, pf0_ihd))

        ref_added = 0
        for s in ref_idx.top_same(p_vec, pf0_t, max(16, cfg.max_ref_seeds * 2)):
            dm = Chem.MolFromSmiles(s)
            if dm is None:
                continue
            Chem.RemoveStereochemistry(dm)
            ik = _raw_ik14(dm)
            if ik and (ik in seen_ik or ik in mask_keys):
                continue
            cs = Chem.MolToSmiles(dm, isomericSmiles=False)
            if ik:
                seen_ik.add(ik)
            seed_raw.append((cs, "ref_pf0", 0, pf0_fh, pf0_ihd))
            ref_added += 1
            if ref_added >= cfg.max_ref_seeds:
                break

        if cfg.max_analog_seeds > 0:
            ana_added = 0
            for s in ref_idx.top_analogs(
                p_vec,
                pf0_arr,
                k=max(16, cfg.max_analog_seeds * 2),
                max_heavy_l1=13,
                motif_deltas=MOTIF_F_HEAVY,
                max_atomic_l1=3,
            ):
                dm = Chem.MolFromSmiles(s)
                if dm is None:
                    continue
                Chem.RemoveStereochemistry(dm)
                ik = _raw_ik14(dm)
                if ik and (ik in seen_ik or ik in mask_keys):
                    continue
                cs = Chem.MolToSmiles(dm, isomericSmiles=False)
                if ik:
                    seen_ik.add(ik)
                seed_raw.append((cs, "analog_pf0", 0, pf0_fh, pf0_ihd))
                ana_added += 1
                if ana_added >= cfg.max_analog_seeds:
                    break

        pa_row = parent_all.get(mid)
        if pa_row is not None:
            psmi = str(pa_row.get("best_smiles") or "").strip()
            if psmi:
                pm = Chem.MolFromSmiles(psmi)
                if pm is not None:
                    Chem.RemoveStereochemistry(pm)
                    if rdMolDescriptors.CalcMolFormula(pm) == target_mf:
                        ik = _raw_ik14(pm)
                        cs = Chem.MolToSmiles(pm, isomericSmiles=False)
                        if not ik or (ik not in seen_ik and ik not in mask_keys):
                            if ik:
                                seen_ik.add(ik)
                            seed_raw.append((cs, "parent_best", 0, pf0_fh, pf0_ihd))

        pf1_same_seeds: list[str] = []
        if cfg.include_pf1:
            for pf_k, min_p, cap_r in ((1, cfg.pf1_min_prob, 4), (2, 0.03, 2)):
                if f_arr.shape[1] <= pf_k or float(f_probs[pos][pf_k]) < min_p:
                    continue
                pfk_vec = f_arr[pos][pf_k]
                pfk_t = tuple(int(v) for v in pfk_vec.tolist())
                if pfk_t == pf0_t or sum(pfk_t) <= 0:
                    continue
                pfk_mf = _formula_str_from_vec(pfk_vec)
                pfk_fh, pfk_ihd = target_formula_to_invariants(pfk_vec)
                pfk_s98_n = 0
                for s in s98_list[:25]:
                    cm = Chem.MolFromSmiles(s)
                    if cm is None:
                        continue
                    Chem.RemoveStereochemistry(cm)
                    if rdMolDescriptors.CalcMolFormula(cm) != pfk_mf:
                        continue
                    ik = _raw_ik14(cm)
                    cs = Chem.MolToSmiles(cm, isomericSmiles=False)
                    if ik and ik in seen_ik:
                        continue
                    if ik:
                        seen_ik.add(ik)
                    pf1_same_seeds.append(cs)
                    if pfk_s98_n < cap_r:
                        seed_raw.append((cs, f"s98_pf{pf_k}", 0, pfk_fh, pfk_ihd))
                        pfk_s98_n += 1
                pfk_ref_n = 0
                for s in ref_idx.top_same(p_vec, pfk_t, cap_r * 2):
                    dm = Chem.MolFromSmiles(s)
                    if dm is None:
                        continue
                    Chem.RemoveStereochemistry(dm)
                    ik = _raw_ik14(dm)
                    if ik and (ik in seen_ik or ik in mask_keys):
                        continue
                    cs = Chem.MolToSmiles(dm, isomericSmiles=False)
                    if ik:
                        seen_ik.add(ik)
                    pf1_same_seeds.append(cs)
                    seed_raw.append((cs, f"ref_pf{pf_k}", 0, pfk_fh, pfk_ihd))
                    pfk_ref_n += 1
                    if pfk_ref_n >= cap_r:
                        break

        seed_entries: list[tuple[GraphState, str, int, int]] = []
        seen_h: set[tuple[int, tuple[int, ...], int]] = set()
        for idx_s, (cs, orig, s98_r, tfh, tihd) in enumerate(seed_raw):
            st = state_from_smiles(cs, target_f_heavy=tfh, target_ihd=tihd)
            if st is None:
                continue
            s_key = (
                st.wl3_ki,
                tuple(st.target_f_heavy.tolist()),
                int(st.target_ihd_eff),
            )
            if s_key in seen_h:
                continue
            seen_h.add(s_key)
            seed_entries.append((st, orig, idx_s, s98_r))

        if not seed_entries:
            continue
        rl_tasks.append(
            OpenSearchTask(
                mid=mid,
                seed_entries=seed_entries,
                spectra=sp,
                pred_fp=p_vec,
            )
        )
        mol_meta[mid] = {
            "target_mf": target_mf,
            "same_s98": same_s98[:6] if same_s98 else s98_list[:6],
            "pf1_same_seeds": pf1_same_seeds[:8],
            "base_fp_bern": base_fp_bern,
            "lo_f64": lo_f64,
            "base_idx": _prepare_base_index(s98_list),
        }

    del ref_idx, inp
    gc.collect()
    stages["prep_s"] = round(time.perf_counter() - t_prep, 2)
    stages["tasks"] = len(rl_tasks)

    if not rl_tasks:
        return {
            "cands_by_mid": {},
            "nonfinite_fp": nonfinite_fp,
            "nonfinite_rl": 0,
            "nonfinite_sf": 0,
            "nonfinite_crv2": 0,
            "nonfinite_pc": 0,
            "pc_n_folds": len(_resolve_pc_weights(cfg.pc_weights, cfg.pc_expected_sha)),
            "peak_vram_gib": 0.0,
            "stages": stages,
        }

    _check_deadline(cfg.deadline, "rl_search")
    experiment = cfg.crv2_dir / "config" / "baseline.yaml"
    rl_model = load_compact_rl_checkpoint(
        cfg.rl_ckpt,
        experiment=experiment,
        device=device,
        expected_sha=cfg.rl_expected_sha,
    )
    ana_elig = {t.mid for t in rl_tasks if t.mid not in ss_fired_mids}
    archives, r_seeds, r_s98, eval_cnts, rl_sec = (
        search_open_molecules_with_analog_beam(
            rl_model,
            rl_tasks,
            device,
            motif_table=motif_table,
            analog_eligible_mids=ana_elig,
            beam_width=cfg.beam_width,
            analog_beam_width=8,
            branch_k=cfg.branch_k,
            steps=cfg.steps,
            mol_batch=16,
            min_sw=cfg.min_sw,
            min_hyp=cfg.min_hyp,
            min_unit=cfg.min_unit,
            min_ws=cfg.min_ws,
            min_xf=cfg.min_xf,
            diverse_sim=cfg.diverse_sim,
            diverse_pen=cfg.diverse_pen,
        )
    )
    del rl_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    nonfinite_rl = 0
    for arch in archives:
        for cand in arch.values():
            for fv in (
                cand.stage1,
                cand.v7,
                cand.fp_bern,
                cand.exact,
                cand.prox,
                cand.motif,
                cand.exp_int,
            ):
                if not math.isfinite(float(fv)):
                    nonfinite_rl += 1

    t_filt = time.perf_counter()
    pass1_by_mid: dict[str, list[dict]] = {}
    for task, arch, rs_map, r98_map in zip(
        rl_tasks, archives, r_seeds, r_s98, strict=True
    ):
        mid = task.mid
        meta = mol_meta[mid]
        base_raw_rks = {ork for _, ork, _ in meta["base_idx"] if ork}
        short_ghs = _preselect_archive_hashes(
            arch, rs_map, r98_map, rr_weights, rr_floors, cap_total=110
        )
        by_rk: dict[str, dict] = {}
        for gh in short_ghs:
            cand = arch[gh]
            mol = cand.state.to_rdkit_mol()
            if mol is None or implausible(mol):
                continue
            Chem.RemoveStereochemistry(mol)
            rk = _raw_ik14(mol)
            if not rk or rk in e180_only or rk in base_raw_rks:
                continue
            csmi = Chem.MolToSmiles(mol, isomericSmiles=False)
            chkey = _heavy_formula_key(mol)
            mf_str = rdMolDescriptors.CalcMolFormula(mol)
            s_set = set(rs_map.get(gh, ()))
            s98_set = set(r98_map.get(gh, ()))
            d_v7_p = (
                float(cand.v7 - cand.parent_v7) if cand.parent_v7 != 0.0 else 0.0
            )
            d_ei_p = (
                float(cand.exp_int - cand.parent_exp_int)
                if cand.parent_exp_int != 0.0
                else 0.0
            )
            prev = by_rk.get(rk)
            if prev is None:
                by_rk[rk] = {
                    "smiles": csmi,
                    "key": rk,
                    "raw_ik14": rk,
                    "mf": mf_str,
                    "is_pf1": mf_str != meta["target_mf"],
                    "origin": cand.origin,
                    "step": cand.step,
                    "stage1": float(cand.stage1),
                    "v7": float(cand.v7),
                    "fp_bern": float(cand.fp_bern),
                    "exact": float(cand.exact),
                    "prox": float(cand.prox),
                    "motif": float(cand.motif),
                    "exp_int": round(float(cand.exp_int), 5),
                    "d_v7_parent": round(d_v7_p, 5),
                    "d_exp_int": round(d_ei_p, 5),
                    "_mol": mol,
                    "_chkey": chkey,
                    "_seeds": s_set,
                    "_s98": s98_set,
                }
            else:
                prev["_seeds"].update(s_set)
                prev["_s98"].update(s98_set)
                prev["step"] = min(prev["step"], cand.step)
                if cand.stage1 > prev["stage1"]:
                    prev["smiles"] = csmi
                    prev["mf"] = mf_str
                    prev["is_pf1"] = mf_str != meta["target_mf"]
                    prev["stage1"] = float(cand.stage1)
                    prev["v7"] = float(cand.v7)
                    prev["fp_bern"] = float(cand.fp_bern)
                    prev["exact"] = float(cand.exact)
                    prev["prox"] = float(cand.prox)
                    prev["motif"] = float(cand.motif)
                    prev["exp_int"] = round(float(cand.exp_int), 5)
                    prev["d_v7_parent"] = round(d_v7_p, 5)
                    prev["d_exp_int"] = round(d_ei_p, 5)
                    prev["origin"] = cand.origin
                    prev["_mol"] = mol
                    prev["_chkey"] = chkey

        all_novel = list(by_rk.values())
        for rec in all_novel:
            rec["n_seeds"] = len(rec.pop("_seeds"))
            s98_r = sorted(rec.pop("_s98"))
            rec["n_s98"] = len(s98_r)
            rec["w_inv"] = round(sum(1.0 / float(r) for r in s98_r), 4)

        if all_novel:
            s15 = _stage15_scores(all_novel, rr_weights, rr_floors)
            for rec, v15 in zip(all_novel, s15.tolist(), strict=True):
                rec["stage15"] = round(float(v15), 5)

        s1_ord = sorted(all_novel, key=lambda r: (-r["stage1"], r["raw_ik14"]))
        s15_ord = sorted(all_novel, key=lambda r: (-r["stage15"], r["raw_ik14"]))
        ex_ord = sorted(all_novel, key=lambda r: (-r["exact"], r["raw_ik14"]))
        cleav_ord = sorted(
            all_novel, key=lambda r: (-(r["v7"] + 2.0 * r["motif"]), r["raw_ik14"])
        )
        s1_rank = {r["raw_ik14"]: i + 1 for i, r in enumerate(s1_ord)}
        s15_rank = {r["raw_ik14"]: i + 1 for i, r in enumerate(s15_ord)}
        conv_ord = sorted(
            [r for r in all_novel if r["n_seeds"] >= 2],
            key=lambda r: (
                -r["n_seeds"],
                -r["n_s98"],
                -r["w_inv"],
                -r["stage15"],
                r["raw_ik14"],
            ),
        )

        ana_ord = sorted(
            [r for r in all_novel if r["origin"] == "analog_pf0"],
            key=lambda r: (-r["stage15"], -r["exact"], r["raw_ik14"]),
        )

        picked: list[dict] = []
        seen_pk_mk: set[str] = set()
        seen_pk_rk: set[str] = set()
        rejected_rk: set[str] = set()
        for bucket, cap in (
            (s15_ord, 14),
            (ex_ord, 8),
            (cleav_ord, 6),
            (conv_ord, 6),
            (ana_ord, 6),
        ):
            if len(picked) >= cfg.pass1_budget:
                break
            cnt_b = 0
            for rec in bucket:
                if len(picked) >= cfg.pass1_budget or cnt_b >= cap:
                    break
                rk_i = rec["raw_ik14"]
                if rk_i in seen_pk_rk or rk_i in rejected_rk:
                    continue
                mk, rk2, ct_bits = _metric_ik14_and_ct_bits(
                    rec["smiles"], rec["_mol"], key_cache, ct_bits_cache
                )
                rk_u = rk2 or rk_i
                dedup_k = mk or rk_u
                if (
                    not rk_u
                    or rk_u in e180_only
                    or (mk and mk in e180_only)
                    or dedup_k in seen_pk_mk
                    or _is_base_tautomer_dup_fast(
                        mk, rk_u, rec["_chkey"], meta["base_idx"], key_cache
                    )
                ):
                    rejected_rk.add(rk_i)
                    continue
                seen_pk_rk.add(rk_i)
                seen_pk_mk.add(dedup_k)
                if meta["base_fp_bern"] > -1e8:
                    s_raw = _fp_bern(rec["_mol"], meta["lo_f64"])
                    if ct_bits is not None and len(ct_bits) > 0:
                        s_ct = float(meta["lo_f64"][ct_bits].sum())
                        s_best = max(s_raw, s_ct)
                    else:
                        s_best = s_raw
                    d_bern_val = float(s_best - meta["base_fp_bern"])
                else:
                    d_bern_val = -1e9
                clean_rec = {k: v for k, v in rec.items() if not k.startswith("_")}
                clean_rec["d_bern_max"] = d_bern_val
                clean_rec["key"] = dedup_k
                clean_rec["raw_ik14"] = rk_u
                clean_rec["s1_rank"] = s1_rank[rk_i]
                clean_rec["s15_rank"] = s15_rank[rk_i]
                picked.append(clean_rec)
                cnt_b += 1
        pass1_by_mid[mid] = picked

    del archives, r_seeds, r_s98, rl_tasks
    stages["rl_search"] = {
        "wall_s": round(rl_sec, 2),
        "filt_s": round(time.perf_counter() - t_filt, 2),
        "mean_evals": round(float(np.mean(eval_cnts)) if eval_cnts else 0.0, 1),
        "p1_cands": sum(len(v) for v in pass1_by_mid.values()),
        "nonfinite": nonfinite_rl,
    }

    _check_deadline(cfg.deadline, "specflux")
    t_sf = time.perf_counter()
    folds_list = list(cfg.folds)
    sf_paths = [cfg.specflux_dir / f"fold-{k}.pt" for k in folds_list]
    for p in sf_paths:
        if not p.is_file():
            raise FileNotFoundError(f"phase4_rl: missing SpecFlux weight: {p}")
    sf_predictor = SpecFluxPredictor.load(sf_paths, device=device, use_fp16=True)
    sf_parsed_cache: dict[str, tuple[object, object]] = {}
    nonfinite_sf = 0

    mol_cands_p1: list[tuple[str, list[str], list[dict]]] = []
    ref_lens: dict[str, tuple[int, int]] = {}
    for mid, cands in pass1_by_mid.items():
        if not cands or not sf_queries.get(mid):
            continue
        meta = mol_meta[mid]
        refs_pf0 = list(meta["same_s98"])
        refs_pf1 = list(meta["pf1_same_seeds"])
        all_smis = refs_pf0 + refs_pf1 + [c["smiles"] for c in cands]
        mol_cands_p1.append((mid, all_smis, sf_queries[mid]))
        ref_lens[mid] = (len(refs_pf0), len(refs_pf1))

    sf0_res: dict[str, np.ndarray] = {}
    if mol_cands_p1:
        sf0_res, _, _, _ = score_molecules_specflux_batched(
            sf_predictor,
            mol_cands_p1,
            workers=1,
            base_graph_batch=128,
            use_missing_token=True,
            model_indices=[0],
            parsed_cache=sf_parsed_cache,
        )

    pass2_by_mid: dict[str, list[dict]] = {}
    for mid, cands in pass1_by_mid.items():
        arr = sf0_res.get(mid)
        if arr is None:
            continue
        nf0 = int((~np.isfinite(arr)).sum())
        if nf0 > 0:
            nonfinite_sf += nf0
        n0, n1 = ref_lens[mid]
        ref_pf0_vals = [
            float(x) for x in arr[:n0] if math.isfinite(float(x)) and x > -1e8
        ]
        ref_pf1_vals = [
            float(x)
            for x in arr[n0 : n0 + n1]
            if math.isfinite(float(x)) and x > -1e8
        ]
        if not ref_pf0_vals and not ref_pf1_vals:
            continue
        ref_base_pf0 = max(ref_pf0_vals) if ref_pf0_vals else max(ref_pf1_vals)
        ref_base_pf1 = max(ref_pf0_vals + ref_pf1_vals)
        off = n0 + n1
        scored_ok = []
        for j, rec in enumerate(cands):
            sc0 = float(arr[off + j])
            if not math.isfinite(sc0) or sc0 <= -1e8:
                continue
            rb0 = ref_base_pf1 if rec["is_pf1"] else ref_base_pf0
            rec["sf0_raw"] = round(sc0, 5)
            rec["sf0_delta"] = round(sc0 - rb0, 5)
            scored_ok.append(rec)
        pass2_by_mid[mid] = select_pass2_candidates(scored_ok, cfg.pass2_k)

    _check_deadline(cfg.deadline, "specflux_5fold")
    mol_cands_p2: list[tuple[str, list[str], list[dict]]] = []
    ref_lens_p2: dict[str, tuple[int, int]] = {}
    for mid, cands in pass2_by_mid.items():
        if not cands or not sf_queries.get(mid):
            continue
        meta = mol_meta[mid]
        refs_pf0 = list(meta["same_s98"])
        refs_pf1 = list(meta["pf1_same_seeds"])
        all_smis = refs_pf0 + refs_pf1 + [c["smiles"] for c in cands]
        mol_cands_p2.append((mid, all_smis, sf_queries[mid]))
        ref_lens_p2[mid] = (len(refs_pf0), len(refs_pf1))

    sf5_res: dict[str, np.ndarray] = {}
    if mol_cands_p2:
        sf5_res, _, _, _ = score_molecules_specflux_batched(
            sf_predictor,
            mol_cands_p2,
            workers=1,
            base_graph_batch=128,
            use_missing_token=True,
            model_indices=list(range(len(folds_list))),
            parsed_cache=sf_parsed_cache,
        )

    for mid, cands in pass2_by_mid.items():
        arr = sf5_res.get(mid)
        if arr is None:
            continue
        nf5 = int((~np.isfinite(arr)).sum())
        if nf5 > 0:
            nonfinite_sf += nf5
        n0, n1 = ref_lens_p2[mid]
        ref_pf0_vals = [
            float(x) for x in arr[:n0] if math.isfinite(float(x)) and x > -1e8
        ]
        ref_pf1_vals = [
            float(x)
            for x in arr[n0 : n0 + n1]
            if math.isfinite(float(x)) and x > -1e8
        ]
        if not ref_pf0_vals and not ref_pf1_vals:
            continue
        ref_base_pf0 = max(ref_pf0_vals) if ref_pf0_vals else max(ref_pf1_vals)
        ref_base_pf1 = max(ref_pf0_vals + ref_pf1_vals)
        off = n0 + n1
        for j, rec in enumerate(cands):
            sc5 = float(arr[off + j])
            if not math.isfinite(sc5) or sc5 <= -1e8:
                continue
            rb5 = ref_base_pf1 if rec["is_pf1"] else ref_base_pf0
            rec["sf_raw"] = round(sc5, 5)
            rec["sf_delta"] = round(sc5 - rb5, 5)

    sf_parsed_cache.clear()
    del sf_predictor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    stages["specflux"] = {
        "wall_s": round(time.perf_counter() - t_sf, 2),
        "p2_cands": sum(len(v) for v in pass2_by_mid.values()),
        "nonfinite": nonfinite_sf,
    }

    _check_deadline(cfg.deadline, "build_verifier_groups")
    cr_groups: list[dict] = []
    pc_tasks: list[tuple[tuple, list, dict]] = []
    pc_n_db_map: dict[tuple, int] = {}
    pc_cand_refs: list[tuple[tuple, dict]] = []

    for mid, cands in pass2_by_mid.items():
        passing = []
        for c in cands:
            if "sf_raw" not in c or c["sf_raw"] <= -1e8:
                continue
            ok_a = c["sf_delta"] >= -0.14 and c["sf_raw"] >= 0.40
            ok_b = c["n_seeds"] >= 2 and c["sf_delta"] >= -0.18 and c["sf_raw"] >= 0.55
            if ok_a or ok_b:
                c["sf_passed"] = True
                passing.append(c)
        if not passing or mid not in spec_map:
            continue
        s98_list = pre_sub_lists.get(mid, [])
        db_by_fsig: dict[tuple[str, tuple], list[tuple[str, object]]] = {}
        want_mfs = {c["mf"] for c in passing}
        for s in s98_list[:25]:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            mf = rdMolDescriptors.CalcMolFormula(m)
            if mf not in want_mfs:
                continue
            cl = _fast_cleave_smi(s, clv_cache)
            if cl is None or len(cl.masses) == 0:
                continue
            db_by_fsig.setdefault((mf, heavy_signature(cl.graph)), []).append((s, cl))

        gid = 0
        for c in passing:
            c_cl = _fast_cleave_smi(c["smiles"], clv_cache)
            if c_cl is None or len(c_cl.masses) == 0:
                continue
            fsig = (c["mf"], heavy_signature(c_cl.graph))
            db_rows = db_by_fsig.get(fsig, [])[:24]
            c["n_db"] = len(db_rows)
            db_smis = [s for s, _ in db_rows]
            db_clvs = [cl for _, cl in db_rows]
            pc_key = (mid, gid)
            pc_tasks.append((pc_key, db_clvs + [c_cl], spec_map[mid]))
            pc_n_db_map[pc_key] = len(db_rows)
            pc_cand_refs.append((pc_key, c))
            if len(db_rows) >= 2:
                cr_groups.append(
                    {
                        "mid": mid,
                        "group_id": gid,
                        "n_db": len(db_rows),
                        "smiles": db_smis + [c["smiles"]],
                        "cleavages": db_clvs + [c_cl],
                        "cand": c,
                    }
                )
            gid += 1

    _check_deadline(cfg.deadline, "crv2_5fold")
    cr_scores, nonfinite_crv2, cr_s = _score_crv2_5fold_kaggle(
        cr_groups, spec_map, cfg.crv2_dir, cfg.folds, device, deadline=cfg.deadline
    )
    for grp in cr_groups:
        sc = cr_scores.get((grp["mid"], grp["group_id"]))
        if sc is None:
            continue
        n_db = grp["n_db"]
        arr_sc = np.asarray(sc, dtype=np.float64)
        if not np.all(np.isfinite(arr_sc)):
            continue
        db_best = float(np.max(arr_sc[:n_db]))
        c_val = float(arr_sc[n_db])
        grp["cand"]["cr_val"] = round(c_val, 5)
        grp["cand"]["db_best_cr"] = round(db_best, 5)
        grp["cand"]["rel_margin"] = round(c_val - db_best, 5)
        grp["cleavages"] = []
    stages["crv2"] = {
        "wall_s": cr_s,
        "groups": len(cr_groups),
        "nonfinite": nonfinite_crv2,
    }

    _check_deadline(cfg.deadline, "pc_5fold")
    pc_scores, nonfinite_pc, pc_s, pc_n_folds = _score_pc_5fold_kaggle(
        pc_tasks,
        cfg.pc_weights,
        experiment,
        device,
        expected_sha=cfg.pc_expected_sha,
        batch_size=cfg.pc_batch_size,
        deadline=cfg.deadline,
    )
    pc_tasks.clear()
    for pk, cand_ref in pc_cand_refs:
        n_db = pc_n_db_map.get(pk, 0)
        arr = pc_scores.get(pk)
        if arr is None or len(arr) <= n_db:
            continue
        a = np.asarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(a)):
            continue
        cand_ref["pc5_val"] = round(float(a[n_db]), 5)
        if n_db > 0:
            db_b = float(np.max(a[:n_db]))
            cand_ref["db_best_pc5"] = round(db_b, 5)
            cand_ref["pc5_rel"] = round(float(a[n_db] - db_b), 5)
    stages["pc_5fold"] = {
        "wall_s": pc_s,
        "n_folds": pc_n_folds,
        "tasks": len(pc_cand_refs),
        "nonfinite": nonfinite_pc,
    }

    peak_vram = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )
    cands_out = {
        mid: [c for c in cands if c.get("sf_passed", False)]
        for mid, cands in pass2_by_mid.items()
    }
    return {
        "cands_by_mid": cands_out,
        "nonfinite_fp": nonfinite_fp,
        "nonfinite_rl": nonfinite_rl,
        "nonfinite_sf": nonfinite_sf,
        "nonfinite_crv2": nonfinite_crv2,
        "nonfinite_pc": nonfinite_pc,
        "pc_n_folds": pc_n_folds,
        "peak_vram_gib": peak_vram,
        "stages": stages,
    }


def _resolve_devices(devices_arg: str) -> list[str]:
    if devices_arg.strip():
        return [d.strip() for d in devices_arg.split(",") if d.strip()]
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        return [f"cuda:{i}" for i in range(max(1, n))]
    return ["cpu"]


class Phase4RLCLI(CLISettings):
    model_config = describe(
        "Kaggle Phase-4 CleavageRL v4 additive + consensus seat-promotion runner."
    )

    enabled: bool = Field(default=True)
    test: Path = Field(...)
    submission_in: Path = Field(...)
    submission_pre_ss: Path | None = Field(default=None)
    submission_out: Path = Field(...)
    audit_in: Path = Field(...)
    e180_keys: Path = Field(...)
    fpmax_npz: Path = Field(...)
    parent_audit_in: Path | None = Field(default=None)
    ss_audit_in: Path | None = Field(default=None)
    ref_dir: Path = Field(...)
    specflux_dir: Path = Field(...)
    crv2_dir: Path = Field(...)
    pc_weights: Path = Field(...)
    pc_expected_sha: str = Field(default="")
    rl_ckpt: Path = Field(...)
    rl_expected_sha: str = Field(default="")
    motif_hashes: Path = Field(...)
    rerank_weights: Path = Field(...)
    guard_config: Path = Field(...)
    out: Path = Field(...)
    mask_keys_json: Path | None = Field(default=None)
    folds: tuple[int, ...] = Field(default=(0, 1, 2, 3, 4))
    lib_tau: float = Field(default=0.825)
    max_s98_seeds: int = Field(default=8, ge=1)
    max_ref_seeds: int = Field(default=8, ge=0)
    max_analog_seeds: int = Field(default=8, ge=0)
    include_pf1: bool = Field(default=True)
    pf1_min_prob: float = Field(default=0.05)
    beam_width: int = Field(default=12, ge=1)
    branch_k: int = Field(default=14, ge=1)
    steps: int = Field(default=4, ge=1)
    min_sw: int = Field(default=2, ge=0)
    min_hyp: int = Field(default=0, ge=0)
    min_unit: int = Field(default=2, ge=0)
    min_ws: int = Field(default=2, ge=0)
    min_xf: int = Field(default=4, ge=0)
    diverse_sim: float = Field(default=0.90, ge=0.0, le=1.0)
    diverse_pen: float = Field(default=1.5, ge=0.0)
    pass1_budget: int = Field(default=40, ge=4)
    pass2_k: int = Field(default=8, ge=4)
    pc_batch_size: int = Field(default=2, ge=1)
    smoke_max_mols: int = Field(default=50, ge=0)
    seed: int = Field(default=42)
    devices: str = Field(default="")
    deadline: float | None = Field(default=None)
    shard_ids_json: Path | None = Field(default=None)
    shard_out_json: Path | None = Field(default=None)

    def cli_cmd(self) -> None:
        run_phase4_rl(self)


def run_phase4_rl(cfg: Phase4RLCLI) -> dict:
    t_start = time.perf_counter()
    cfg.out.mkdir(parents=True, exist_ok=True)

    if not cfg.enabled:
        _atomic_copy(cfg.submission_in, cfg.submission_out)
        status = {
            "ok": True,
            "enabled": False,
            "live_inserted": 0,
            "promoted_r1": 0,
            "promoted_r2": 0,
            "r1_changed": 0,
            "r12_changed": 0,
            "c1_changed": 0,
            "parent_changed": 0,
            "dup_viol": 0,
            "e180_viol": 0,
            "nonfinite_fp": 0,
            "nonfinite_rl": 0,
            "nonfinite_sf": 0,
            "nonfinite_crv2": 0,
            "nonfinite_pc": 0,
            "seconds": round(time.perf_counter() - t_start, 2),
        }
        _atomic_write_text(
            json.dumps(status, indent=2) + "\n", cfg.out / "phase4_rl_status.json"
        )
        return status

    e180_raw = json.loads(cfg.e180_keys.read_text(encoding="utf-8"))
    e180_only = frozenset(str(x) for x in e180_raw)
    if len(e180_only) < 100_000:
        raise RuntimeError(
            f"phase4_rl: suspiciously small e180_only set ({len(e180_only)})"
        )

    mask_keys: set[str] = set()
    if cfg.mask_keys_json is not None and cfg.mask_keys_json.is_file():
        mask_keys = {
            str(x) for x in json.loads(cfg.mask_keys_json.read_text(encoding="utf-8"))
        }

    sub_order, sub_lists = _read_submission(cfg.submission_in)
    pre_path = cfg.submission_pre_ss if cfg.submission_pre_ss is not None else cfg.submission_in
    _, pre_sub_lists = _read_submission(pre_path)

    parent_all: dict[str, dict] = {}
    parent_fired: set[str] = set()
    if cfg.parent_audit_in is not None:
        if not cfg.parent_audit_in.is_file():
            raise FileNotFoundError(
                f"phase4_rl: missing parent_audit_in: {cfg.parent_audit_in}"
            )
        with cfg.parent_audit_in.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f, strict=True):
                mid = str(row["molecule_id"])
                parent_all[mid] = row
                wi = int(row.get("would_insert") or 0)
                al = int(row.get("applied_live") or 0)
                if wi > 0 or al > 0:
                    parent_fired.add(mid)

    ss_live: dict[str, dict] = {}
    if cfg.ss_audit_in is not None and cfg.ss_audit_in.is_file():
        with cfg.ss_audit_in.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f, strict=True):
                mid = str(row["molecule_id"])
                al = int(row.get("applied_live") or 0)
                wi = int(row.get("would_insert") or 0)
                seat = int(row.get("insert_seat") or 0)
                if al > 0 or wi > 0:
                    smi = str(row.get("best_smiles") or "").strip()
                    rk = str(row.get("best_raw_ik14") or "").strip()
                    if not rk and smi:
                        m = Chem.MolFromSmiles(smi)
                        if m is not None:
                            rk = _raw_ik14(m) or ""
                    ss_live[mid] = {
                        "smiles": smi,
                        "raw_ik14": rk,
                        "applied_live": al,
                        "would_insert": wi,
                        "insert_seat": seat,
                    }
    ss_fired_mids = {
        m for m, info in ss_live.items() if info["applied_live"] > 0 or info["would_insert"] > 0
    }

    if cfg.shard_ids_json is not None and cfg.shard_out_json is not None:
        shard_ids = [
            str(x) for x in json.loads(cfg.shard_ids_json.read_text(encoding="utf-8"))
        ]
        devs = _resolve_devices(cfg.devices)
        dev = torch.device(devs[0])
        res = _run_shard_inference(
            cfg,
            shard_ids,
            pre_sub_lists,
            parent_all,
            ss_fired_mids,
            e180_only,
            mask_keys,
            dev,
        )
        _atomic_write_text(json.dumps(res) + "\n", cfg.shard_out_json)
        return res

    lib_max: dict[str, float] = {}
    with cfg.audit_in.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, strict=True):
            mid = str(row["molecule_id"])
            try:
                lib_max[mid] = float(row["library_max"])
            except (ValueError, TypeError):
                lib_max[mid] = float("nan")

    active_order = [m for m in sub_order if m in lib_max]
    open_ids = [
        m
        for m in active_order
        if not (math.isfinite(lib_max[m]) and lib_max[m] >= cfg.lib_tau)
    ]
    open_set = set(open_ids)
    is_smoke = len(active_order) <= cfg.smoke_max_mols

    eligible_ids = [
        m
        for m in open_ids
        if m not in parent_fired
        and not (
            m in ss_live
            and ss_live[m]["applied_live"] > 0
            and ss_live[m]["insert_seat"] in (1, 2)
        )
    ]
    run_ids = list(active_order) if is_smoke else list(eligible_ids)

    guard_cfg = json.loads(cfg.guard_config.read_text(encoding="utf-8"))
    w_full = np.asarray(guard_cfg["weights"], dtype=np.float64)
    b_full = float(guard_cfg["bias"])
    mu_full = np.asarray(guard_cfg["mean"], dtype=np.float64)
    sd_full = np.asarray(guard_cfg["std"], dtype=np.float64)
    tau_r1 = float(guard_cfg["tau_r1"])
    tau_r2 = float(guard_cfg["tau_r2"])
    tau_r3 = float(guard_cfg.get("tau_r3", tau_r2))
    for _nm, _fv in (("tau_r1", tau_r1), ("tau_r2", tau_r2), ("tau_r3", tau_r3)):
        if not math.isfinite(_fv):
            raise ValueError(f"phase4_rl: {_nm} must be finite, got {_fv!r}")

    pc_n_folds = len(_resolve_pc_weights(cfg.pc_weights, cfg.pc_expected_sha))
    if not run_ids:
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
            "promoted_r1": 0,
            "promoted_r2": 0,
            "rl_inserted_r1": 0,
            "rl_inserted_r2": 0,
            "rl_inserted_r3": 0,
            "smoke_would_insert": 0,
            "smoke_would_promote": 0,
            "r1_changed": 0,
            "r12_changed": 0,
            "c1_changed": 0,
            "parent_changed": 0,
            "dup_viol": 0,
            "e180_viol": 0,
            "nonfinite_fp": 0,
            "nonfinite_rl": 0,
            "nonfinite_sf": 0,
            "nonfinite_crv2": 0,
            "nonfinite_pc": 0,
            "pc_n_folds": pc_n_folds,
            "peak_vram_gib": 0.0,
            "seconds": round(time.perf_counter() - t_start, 2),
            "stages": {},
        }
        _atomic_write_text(
            json.dumps(status, indent=2) + "\n", cfg.out / "phase4_rl_status.json"
        )
        return status

    devices = _resolve_devices(cfg.devices)
    if len(devices) >= 2 and len(run_ids) >= 8:
        _load_lib()
        n_dev = len(devices)
        shards = [run_ids[i::n_dev] for i in range(n_dev)]
        procs: list[tuple[int, subprocess.Popen, Path, Path, Path]] = []
        base_args = [
            sys.executable,
            "-m",
            "enveda_casmi.rl.kaggle_runner",
            "--test",
            str(cfg.test),
            "--submission-in",
            str(cfg.submission_in),
            "--submission-out",
            str(cfg.submission_out),
            "--audit-in",
            str(cfg.audit_in),
            "--e180-keys",
            str(cfg.e180_keys),
            "--fpmax-npz",
            str(cfg.fpmax_npz),
            "--ref-dir",
            str(cfg.ref_dir),
            "--specflux-dir",
            str(cfg.specflux_dir),
            "--crv2-dir",
            str(cfg.crv2_dir),
            "--pc-weights",
            str(cfg.pc_weights),
            "--rl-ckpt",
            str(cfg.rl_ckpt),
            "--motif-hashes",
            str(cfg.motif_hashes),
            "--rerank-weights",
            str(cfg.rerank_weights),
            "--guard-config",
            str(cfg.guard_config),
            "--out",
            str(cfg.out),
            f"--lib-tau={cfg.lib_tau!r}",
            f"--max-s98-seeds={cfg.max_s98_seeds}",
            f"--max-ref-seeds={cfg.max_ref_seeds}",
            f"--max-analog-seeds={cfg.max_analog_seeds}",
            "--include-pf1" if cfg.include_pf1 else "--no-include-pf1",
            f"--pf1-min-prob={cfg.pf1_min_prob!r}",
            f"--beam-width={cfg.beam_width}",
            f"--branch-k={cfg.branch_k}",
            f"--steps={cfg.steps}",
            f"--min-sw={cfg.min_sw}",
            f"--min-hyp={cfg.min_hyp}",
            f"--min-unit={cfg.min_unit}",
            f"--min-ws={cfg.min_ws}",
            f"--min-xf={cfg.min_xf}",
            f"--diverse-sim={cfg.diverse_sim!r}",
            f"--diverse-pen={cfg.diverse_pen!r}",
            f"--pass1-budget={cfg.pass1_budget}",
            f"--pass2-k={cfg.pass2_k}",
            f"--pc-batch-size={cfg.pc_batch_size}",
            f"--seed={cfg.seed}",
            "--folds",
            json.dumps(list(cfg.folds)),
        ]
        if cfg.submission_pre_ss is not None:
            base_args.extend(["--submission-pre-ss", str(cfg.submission_pre_ss)])
        if cfg.parent_audit_in is not None:
            base_args.extend(["--parent-audit-in", str(cfg.parent_audit_in)])
        if cfg.ss_audit_in is not None:
            base_args.extend(["--ss-audit-in", str(cfg.ss_audit_in)])
        if cfg.pc_expected_sha:
            base_args.extend(["--pc-expected-sha", cfg.pc_expected_sha])
        if cfg.rl_expected_sha:
            base_args.extend(["--rl-expected-sha", cfg.rl_expected_sha])
        if cfg.mask_keys_json is not None:
            base_args.extend(["--mask-keys-json", str(cfg.mask_keys_json)])
        if cfg.deadline is not None:
            base_args.extend(["--deadline", repr(float(cfg.deadline))])

        try:
            for idx_d, dev_s in enumerate(devices):
                ids_p = cfg.out / f".rl_shard_{idx_d}_ids.json"
                out_p = cfg.out / f".rl_shard_{idx_d}_out.json"
                log_p = cfg.out / f"phase4_rl_shard_{idx_d}.log"
                _atomic_write_text(json.dumps(shards[idx_d]) + "\n", ids_p)
                shard_dev = "cuda:0" if dev_s.startswith("cuda:") else dev_s
                cmd = base_args + [
                    f"--devices={shard_dev}",
                    "--shard-ids-json",
                    str(ids_p),
                    "--shard-out-json",
                    str(out_p),
                ]
                env = dict(os.environ)
                if dev_s.startswith("cuda:"):
                    dev_idx = int(dev_s.split(":", 1)[1])
                    existing_vis = env.get("CUDA_VISIBLE_DEVICES", "").strip()
                    vis_list = (
                        [x.strip() for x in existing_vis.split(",") if x.strip()]
                        if existing_vis
                        else []
                    )
                    env["CUDA_VISIBLE_DEVICES"] = (
                        vis_list[dev_idx] if dev_idx < len(vis_list) else str(dev_idx)
                    )
                env["ENVEDA_RL_CPU_WORKERS"] = "0"
                env["OMP_NUM_THREADS"] = "2"
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                lf = log_p.open("w", encoding="utf-8")
                try:
                    p = subprocess.Popen(
                        cmd,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        env=env,
                    )
                finally:
                    lf.close()
                procs.append((idx_d, p, ids_p, out_p, log_p))

            while True:
                if cfg.deadline is not None and (cfg.deadline - time.time()) <= 5.0:
                    raise TimeoutError("phase4_rl: deadline reached waiting for shards")
                done = True
                for idx_d, p, _, _, log_p in procs:
                    rc = p.poll()
                    if rc is None:
                        done = False
                    elif rc != 0:
                        tail = log_p.read_text(errors="replace").splitlines()[-25:]
                        raise RuntimeError(
                            f"phase4_rl: shard {idx_d} exit {rc}: {' | '.join(tail)[-1500:]}"
                        )
                if done:
                    break
                time.sleep(0.5)
        except Exception:
            for _, p, _, _, _ in procs:
                if p.poll() is None:
                    with contextlib.suppress(Exception):
                        p.kill()
                    with contextlib.suppress(Exception):
                        p.wait(timeout=10)
            raise

        cands_by_mid: dict[str, list[dict]] = {}
        nonfinite_fp = nonfinite_rl = nonfinite_sf = nonfinite_crv2 = nonfinite_pc = 0
        peak_vram = 0.0
        shard_stages: list[dict] = []
        for idx_d, _, ids_p, out_p, _ in procs:
            sr = json.loads(out_p.read_text(encoding="utf-8"))
            cands_by_mid.update(sr["cands_by_mid"])
            nonfinite_fp += int(sr["nonfinite_fp"])
            nonfinite_rl += int(sr["nonfinite_rl"])
            nonfinite_sf += int(sr["nonfinite_sf"])
            nonfinite_crv2 += int(sr["nonfinite_crv2"])
            nonfinite_pc += int(sr["nonfinite_pc"])
            pc_n_folds = int(sr["pc_n_folds"])
            peak_vram = max(peak_vram, float(sr["peak_vram_gib"]))
            shard_stages.append({"shard": idx_d, "stages": sr["stages"]})
            with contextlib.suppress(OSError):
                ids_p.unlink()
            with contextlib.suppress(OSError):
                out_p.unlink()
        stages_summary: dict[str, object] = {
            "sharded": True,
            "devices": devices,
            "shards": shard_stages,
        }
    else:
        dev = torch.device(devices[0])
        sr = _run_shard_inference(
            cfg,
            run_ids,
            pre_sub_lists,
            parent_all,
            ss_fired_mids,
            e180_only,
            mask_keys,
            dev,
        )
        cands_by_mid = sr["cands_by_mid"]
        nonfinite_fp = int(sr["nonfinite_fp"])
        nonfinite_rl = int(sr["nonfinite_rl"])
        nonfinite_sf = int(sr["nonfinite_sf"])
        nonfinite_crv2 = int(sr["nonfinite_crv2"])
        nonfinite_pc = int(sr["nonfinite_pc"])
        pc_n_folds = int(sr["pc_n_folds"])
        peak_vram = float(sr["peak_vram_gib"])
        stages_summary = {"sharded": False, "devices": devices, **sr["stages"]}

    if (
        nonfinite_fp != 0
        or nonfinite_rl != 0
        or nonfinite_sf != 0
        or nonfinite_crv2 != 0
        or nonfinite_pc != 0
    ):
        raise RuntimeError(
            f"phase4_rl: nonfinite outputs fp={nonfinite_fp} rl={nonfinite_rl} "
            f"sf={nonfinite_sf} crv2={nonfinite_crv2} pc={nonfinite_pc}"
        )

    out_lists = {m: list(sub_lists[m]) for m in sub_order}
    inserted_smiles: dict[str, str] = {}
    inserted_pos: dict[str, int] = {}
    inserted_seat: dict[str, int] = {}
    promoted_seat: dict[str, int] = {}
    audit_rows: list[dict] = []

    live_inserted = 0
    rl_inserted_r1 = 0
    rl_inserted_r2 = 0
    rl_inserted_r3 = 0
    promoted_r1 = 0
    promoted_r2 = 0
    smoke_would_insert = 0
    smoke_would_promote = 0

    key_cache_chk: dict[str, tuple[str | None, str | None]] = {}

    for mid in run_ids:
        cands = cands_by_mid.get(mid, [])
        best_c = None
        best_p = -1.0
        for c in cands:
            if not _passes_guard_floors(c, guard_cfg):
                continue
            f = _cand_guard_features(c)
            if f is None:
                continue
            pr = _predict_prob(f, w_full, b_full, mu_full, sd_full)
            if pr > best_p or (
                pr == best_p
                and best_c is not None
                and str(c.get("raw_ik14", "")) < str(best_c.get("raw_ik14", ""))
            ):
                best_p = pr
                best_c = c

        is_open = mid in open_set
        is_parent_fired = mid in parent_fired
        ss_info = ss_live.get(mid)
        ss_live_flag = ss_info is not None and ss_info["applied_live"] > 0
        ss_seat = ss_info["insert_seat"] if ss_info is not None else 0

        action = "none"
        applied_live = False
        seat = 0

        if not is_parent_fired:
            if ss_info is not None and (ss_live_flag or ss_info["would_insert"] > 0):
                if (
                    (ss_seat == 3 or (not ss_live_flag and ss_info["would_insert"] > 0))
                    and best_c is not None
                    and best_p >= tau_r2
                    and ss_info["raw_ik14"]
                    and best_c.get("raw_ik14") == ss_info["raw_ik14"]
                ):
                    target_seat = 1 if best_p >= tau_r1 else 2
                    smoke_would_promote += 1
                    if is_open and ss_live_flag and ss_seat == 3:
                        ss_smi = ss_info["smiles"]
                        old = out_lists[mid]
                        cur_idx = next(
                            (i for i in range(min(3, len(old))) if old[i] == ss_smi),
                            None,
                        )
                        if cur_idx is None:
                            raise RuntimeError(
                                f"phase4_rl: specsearch applied_live smiles missing in top-3 for {mid}"
                            )
                        target_idx = target_seat - 1
                        if target_idx < cur_idx:
                            rest = old[:cur_idx] + old[cur_idx + 1 :]
                            out_lists[mid] = (
                                rest[:target_idx] + [ss_smi] + rest[target_idx:]
                            )[:25]
                            promoted_seat[mid] = target_seat
                            seat = target_seat
                            applied_live = True
                            action = f"promote_r{target_seat}"
                            if target_seat == 1:
                                promoted_r1 += 1
                            else:
                                promoted_r2 += 1
            elif best_c is not None and best_p >= tau_r3:
                planned_seat = 1 if best_p >= tau_r1 else (2 if best_p >= tau_r2 else 3)
                smi = str(best_c["smiles"])
                smi_m = Chem.MolFromSmiles(smi)
                smi_ok = smi_m is not None and "." not in smi
                if smi_ok and is_open:
                    old = out_lists[mid]
                    if old != pre_sub_lists.get(mid, []):
                        c_mk, c_rk = _metric_and_ik14(smi, key_cache_chk)
                        smi_ok = not _is_base_tautomer_dup_fast(
                            c_mk,
                            c_rk,
                            _heavy_formula_key(smi_m),
                            _prepare_base_index(old),
                            key_cache_chk,
                        )
                if smi_ok:
                    smoke_would_insert += 1
                    if is_open:
                        old = out_lists[mid]
                        ins_idx = min(planned_seat - 1, len(old))
                        out_lists[mid] = (old[:ins_idx] + [smi] + old[ins_idx:])[:25]
                        inserted_smiles[mid] = smi
                        inserted_pos[mid] = ins_idx
                        inserted_seat[mid] = planned_seat
                        seat = planned_seat
                        applied_live = True
                        action = f"insert_r{planned_seat}"
                        live_inserted += 1
                        if planned_seat == 1:
                            rl_inserted_r1 += 1
                        elif planned_seat == 2:
                            rl_inserted_r2 += 1
                        else:
                            rl_inserted_r3 += 1

        audit_rows.append(
            {
                "molecule_id": mid,
                "is_open": int(is_open),
                "parent_fired": int(is_parent_fired),
                "ss_seat": ss_seat,
                "n_scored": len(cands),
                "best_prob": round(float(best_p), 5) if best_c is not None else "",
                "best_raw_ik14": best_c.get("raw_ik14", "") if best_c else "",
                "best_smiles": best_c.get("smiles", "") if best_c else "",
                "best_origin": best_c.get("origin", "") if best_c else "",
                "best_step": int(best_c.get("step", 0)) if best_c else 0,
                "best_n_seeds": int(best_c.get("n_seeds", 0)) if best_c else 0,
                "best_sf_raw": best_c.get("sf_raw", "") if best_c else "",
                "best_sf_delta": best_c.get("sf_delta", "") if best_c else "",
                "best_cr_rel": best_c.get("rel_margin", "") if best_c else "",
                "best_pc5_rel": best_c.get("pc5_rel", "") if best_c else "",
                "best_exact": round(float(best_c.get("exact", 0.0)), 4) if best_c else "",
                "action": action,
                "applied_live": int(applied_live),
                "seat": seat,
            }
        )

    r1_changed = 0
    r12_changed = 0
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
                f"phase4_rl: list length mismatch for {mid}: {len(old)} -> {len(new)} (expected {expected_len})"
            )
        allowed_r1 = (promoted_seat.get(mid) == 1) or (inserted_seat.get(mid) == 1)
        allowed_r2 = (
            allowed_r1
            or (promoted_seat.get(mid) == 2)
            or (inserted_seat.get(mid) == 2)
        )
        if (not allowed_r1) and new[:1] != old[:1]:
            r1_changed += 1
        if (not allowed_r2) and new[: min(2, len(old))] != old[: min(2, len(old))]:
            r12_changed += 1
        if mid not in open_set and new != old:
            c1_changed += 1
        if mid in parent_fired and new != old:
            parent_changed += 1
        if ins_smi is not None:
            ins_mol = Chem.MolFromSmiles(ins_smi)
            ins_mk, ins_rk = _metric_and_ik14(ins_smi, key_cache_chk)
            if ins_mol is None or not ins_rk or "." in ins_smi:
                raise RuntimeError(f"phase4_rl: invalid inserted smiles for {mid}")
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
                ork = _raw_ik14(om)
                if ork and ork == ins_rk:
                    dup_viol += 1
                    break
                if _heavy_formula_key(om) == ins_hkey:
                    omk, ork2 = _metric_and_ik14(s, key_cache_chk)
                    if (ins_mk and omk == ins_mk) or (ork2 and ork2 == ins_rk):
                        dup_viol += 1
                        break

    if r1_changed or r12_changed or c1_changed or parent_changed or dup_viol or e180_viol:
        raise RuntimeError(
            f"phase4_rl invariant violation: r1={r1_changed} r12={r12_changed} "
            f"c1={c1_changed} parent={parent_changed} dup={dup_viol} e180={e180_viol}"
        )

    _write_submission(sub_order, out_lists, cfg.submission_out)

    if audit_rows:
        audit_path = cfg.out / "phase4_rl_audit.csv"
        tmp_aud = audit_path.with_name(f".{audit_path.name}.{os.getpid()}.tmp")
        with tmp_aud.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()), lineterminator="\n")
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
        "rl_inserted_r1": rl_inserted_r1,
        "rl_inserted_r2": rl_inserted_r2,
        "rl_inserted_r3": rl_inserted_r3,
        "promoted_r1": promoted_r1,
        "promoted_r2": promoted_r2,
        "smoke_would_insert": smoke_would_insert,
        "smoke_would_promote": smoke_would_promote,
        "r1_changed": r1_changed,
        "r12_changed": r12_changed,
        "c1_changed": c1_changed,
        "parent_changed": parent_changed,
        "dup_viol": dup_viol,
        "e180_viol": e180_viol,
        "nonfinite_fp": nonfinite_fp,
        "nonfinite_rl": nonfinite_rl,
        "nonfinite_sf": nonfinite_sf,
        "nonfinite_crv2": nonfinite_crv2,
        "nonfinite_pc": nonfinite_pc,
        "pc_n_folds": pc_n_folds,
        "peak_vram_gib": peak_vram,
        "config": {
            "steps": cfg.steps,
            "beam_width": cfg.beam_width,
            "branch_k": cfg.branch_k,
            "pass1_budget": cfg.pass1_budget,
            "pass2_k": cfg.pass2_k,
            "tau_r1": tau_r1,
            "tau_r2": tau_r2,
            "tau_r3": tau_r3,
            "seed": cfg.seed,
        },
        "seconds": round(time.perf_counter() - t_start, 2),
        "stages": stages_summary,
    }
    _atomic_write_text(
        json.dumps(status, indent=2) + "\n", cfg.out / "phase4_rl_status.json"
    )
    return status


if __name__ == "__main__":
    CliApp.run(Phase4RLCLI)
