import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "code"
if CODE_DIR.is_dir() and str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from enveda_casmi.ranking.cleavage import cleavage_of
from enveda_casmi.ranking.contrastive import ContrastiveSettings, PointwiseCleavageScorer
from enveda_casmi.ranking.contrastive_data import assemble_pointwise, collate_eval
from enveda_casmi.ranking.dataset import heavy_signature, molecule_spectra
from enveda_casmi.ranking.model import listed


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def resolve_weights(weights_arg: str, expected_sha: str) -> tuple[list[Path], dict[str, str]]:
    raw_parts = [p.strip() for p in weights_arg.split(",") if p.strip()]
    paths: list[Path] = []
    for raw in raw_parts:
        p = Path(raw)
        if p.is_dir():
            found = sorted(x for x in p.glob("*.pt") if x.is_file())
            if not found:
                raise FileNotFoundError(f"pc_c25: no .pt files in {p}")
            paths.extend(found)
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"pc_c25: missing weights path: {p}")
    if not paths:
        raise ValueError("pc_c25: empty weights list")
    sha_map = {p.name: sha256_file(p) for p in paths}
    if expected_sha:
        if "=" in expected_sha:
            want: dict[str, str] = {}
            for tok in expected_sha.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                k, v = tok.split("=", 1)
                want[k.strip()] = v.strip()
            if set(want.keys()) != set(sha_map.keys()):
                raise ValueError(
                    f"pc_c25: weights file set mismatch: {sorted(sha_map.keys())} != {sorted(want.keys())}"
                )
            for k, v in want.items():
                if sha_map[k] != v:
                    raise ValueError(f"pc_c25: sha256 mismatch for {k}: {sha_map[k]} != {v}")
        else:
            if len(paths) != 1:
                raise ValueError("pc_c25: single expected_sha passed for multi-fold weights")
            only = paths[0].name
            if sha_map[only] != expected_sha:
                raise ValueError(f"pc_c25: weights sha256 mismatch: {sha_map[only]} != {expected_sha}")
    return paths, sha_map


def load_pointwise(weights: Path, experiment: Path, device: torch.device) -> PointwiseCleavageScorer:
    saved = torch.load(weights, map_location="cpu", weights_only=False)
    opts = ContrastiveSettings.model_validate(saved["settings"]["model"]).model_copy(
        update={"experiment": experiment}
    )
    model = PointwiseCleavageScorer(opts, pretrained=False, graph_config=saved.get("graph_config"))
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()


def score_groups_pointwise(
    models: list[PointwiseCleavageScorer],
    tasks: list[tuple[str, int, list[int], list, dict]],
    device: torch.device,
    batch_size: int = 8,
    deadline: float | None = None,
) -> dict[tuple[str, int], np.ndarray]:
    out: dict[tuple[str, int], np.ndarray] = {}
    n_folds = float(len(models))
    with torch.inference_mode():
        for start in range(0, len(tasks), batch_size):
            if deadline is not None and time.time() > deadline:
                raise TimeoutError(f"pc_c25: deadline exceeded at group {start}/{len(tasks)}")
            chunk = tasks[start : start + batch_size]
            items = [assemble_pointwise(clvs, sp, 0, False) for _, _, _, clvs, sp in chunk]
            batch = {
                k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in collate_eval(items).items()
            }
            n_items, slots = batch["candidate_valid"].shape
            rows = batch["valid_rows"]
            owner = batch["valid_owner"]
            grid_sum = np.zeros((n_items, slots), dtype=np.float64)
            for fold_i, model in enumerate(models):
                spec = model.encode_spectra(batch)
                _, atoms, edges, z_m = model.encode_graphs(
                    batch["atoms"], batch["bonds"], batch["hydrogens"], batch["atom_mask"]
                )
                flat_sc, _, _ = model.score_from_encoded(spec, owner, batch, atoms, edges, z_m)
                grid_f = listed(flat_sc, rows, n_items, slots).float().cpu().numpy()
                for idx, (mid, gid, _, clvs, _) in enumerate(chunk):
                    if not np.isfinite(grid_f[idx, : len(clvs)]).all():
                        raise RuntimeError(
                            f"pc_c25: non-finite logits for {mid} group {gid} fold {fold_i}"
                        )
                grid_sum += grid_f.astype(np.float64)
            grid_mean = grid_sum / n_folds
            for idx, (mid, gid, _, clvs, _) in enumerate(chunk):
                arr = grid_mean[idx, : len(clvs)].astype(np.float64)
                if not np.isfinite(arr).all():
                    raise RuntimeError(f"pc_c25: non-finite ensemble logits for {mid} group {gid}")
                out[(mid, gid)] = arr
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crv2-in", required=True)
    ap.add_argument("--crv2-out", required=True)
    ap.add_argument("--lists", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--weight", type=float, required=True)
    ap.add_argument("--expected-sha", default="")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    t0 = time.perf_counter()

    crv2_in = Path(a.crv2_in)
    crv2_out = Path(a.crv2_out)
    status_path = Path(a.status)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    crv2_out.parent.mkdir(parents=True, exist_ok=True)

    if not math.isfinite(a.weight) or a.weight < 0.0:
        raise ValueError(f"pc_c25: invalid weight {a.weight!r}")

    if a.weight == 0.0:
        tmp = crv2_out.with_suffix(".csv.tmp")
        tmp.write_bytes(crv2_in.read_bytes())
        os.replace(tmp, crv2_out)
        status = {
            "ok": True,
            "enabled": False,
            "weight": 0.0,
            "parity_sha256": sha256_file(crv2_out),
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print("[pc_c25] " + json.dumps(status), flush=True)
        return

    weight_paths, sha_map = resolve_weights(a.weights, a.expected_sha)
    experiment_path = Path(a.experiment)

    torch.set_num_threads(a.threads)
    device = torch.device(a.device if (a.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    lists_by_mol: dict[str, dict[int, str]] = {}
    with Path(a.lists).open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, strict=True):
            lists_by_mol.setdefault(str(r["molecule_id"]), {})[int(r["position"])] = str(r["smiles"])

    with crv2_in.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, strict=True)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    expected_header = ["molecule_id", "position", "group_id", "group_size", "raw_logit", "centred_logit"]
    if header != expected_header:
        raise ValueError(f"pc_c25: unexpected header {header}")

    groups_idx: dict[tuple[str, int], list[int]] = {}
    for i, r in enumerate(rows):
        groups_idx.setdefault((str(r["molecule_id"]), int(r["group_id"])), []).append(i)

    needed_mids = sorted({m for m, _ in groups_idx})
    spec_map = molecule_spectra(Path(a.test), molecules=needed_mids) if needed_mids else {}

    clv_cache: dict[str, object] = {}
    tasks: list[tuple[str, int, list[int], list, dict]] = []
    skipped_no_spec = 0
    skipped_invalid = 0
    for (mid, gid), idxs in sorted(groups_idx.items()):
        sp = spec_map.get(mid)
        if sp is None:
            skipped_no_spec += 1
            continue
        pos_map = lists_by_mol.get(mid, {})
        clvs = []
        ok = True
        for row_i in idxs:
            smi = pos_map.get(int(rows[row_i]["position"]))
            if not smi:
                ok = False
                break
            if smi not in clv_cache:
                clv_cache[smi] = cleavage_of(smi)
            c = clv_cache[smi]
            if c is None:
                ok = False
                break
            clvs.append(c)
        if not ok or len(clvs) < 2 or len({heavy_signature(c.graph) for c in clvs}) != 1:
            skipped_invalid += 1
            continue
        tasks.append((mid, gid, idxs, clvs, sp))

    t_load = time.perf_counter()
    models = [load_pointwise(p, experiment_path, device) for p in weight_paths]
    load_s = time.perf_counter() - t_load

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_score = time.perf_counter()
    pc_map = score_groups_pointwise(
        models, tasks, device, batch_size=max(1, int(a.batch_size)), deadline=a.deadline
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    score_s = time.perf_counter() - t_score

    batch_inv = None
    if tasks:
        probe = tasks[: min(4, len(tasks))]
        ref_map = score_groups_pointwise(models, probe, device, batch_size=1, deadline=None)
        diffs = [float(np.abs(pc_map[(m, g)] - ref_map[(m, g)]).max()) for m, g, _, _, _ in probe]
        batch_inv = max(diffs)
        if not (math.isfinite(batch_inv) and batch_inv <= 1e-3):
            raise RuntimeError(f"pc_c25: batch invariance failed ({batch_inv})")

    peak_vram = round(torch.cuda.max_memory_allocated(device) / (2**30), 3) if device.type == "cuda" else 0.0
    del models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    blended_groups = 0
    blended_pairs = 0
    cr_stds: list[float] = []
    pc_stds: list[float] = []
    bl_stds: list[float] = []
    corrs: list[float] = []
    for mid, gid, idxs, _, _ in tasks:
        pc_arr = pc_map[(mid, gid)]
        cr_arr = np.array([float(rows[i]["raw_logit"]) for i in idxs], dtype=np.float64)
        bl_arr = cr_arr + a.weight * pc_arr
        if not np.isfinite(bl_arr).all():
            raise RuntimeError(f"pc_c25: non-finite blended logits for {mid} group {gid}")
        bl_mean = float(bl_arr.mean())
        for row_i, rv in zip(idxs, bl_arr.tolist(), strict=True):
            rows[row_i]["raw_logit"] = repr(float(rv))
            rows[row_i]["centred_logit"] = repr(float(rv - bl_mean))
        blended_groups += 1
        blended_pairs += len(idxs)
        cs = float(cr_arr.std())
        ps = float(pc_arr.std())
        bs = float(bl_arr.std())
        cr_stds.append(cs)
        pc_stds.append(ps)
        bl_stds.append(bs)
        if len(idxs) >= 3 and cs > 1e-8 and ps > 1e-8:
            c = float(np.corrcoef(cr_arr, pc_arr)[0, 1])
            if math.isfinite(c):
                corrs.append(c)

    if groups_idx and blended_groups == 0:
        raise RuntimeError("pc_c25: zero groups blended")

    tmp = crv2_out.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=expected_header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, crv2_out)

    status = {
        "ok": True,
        "enabled": True,
        "n_folds": len(weight_paths),
        "weight": float(a.weight),
        "weights_sha256": sha_map,
        "device": str(device),
        "peak_vram_gib": peak_vram,
        "groups_total": len(groups_idx),
        "groups_blended": blended_groups,
        "pairs_blended": blended_pairs,
        "skipped_no_spec": skipped_no_spec,
        "skipped_invalid": skipped_invalid,
        "batch_invariance": round(batch_inv, 7) if batch_inv is not None else None,
        "cr_std_med": round(float(np.median(cr_stds)), 4) if cr_stds else None,
        "pc_std_med": round(float(np.median(pc_stds)), 4) if pc_stds else None,
        "blend_std_med": round(float(np.median(bl_stds)), 4) if bl_stds else None,
        "cr_pc_corr_mean": round(float(np.mean(corrs)), 4) if corrs else None,
        "load_s": round(load_s, 2),
        "score_s": round(score_s, 2),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print("[pc_c25] " + json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
