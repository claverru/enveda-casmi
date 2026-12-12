import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from enveda_casmi.config import load_config
from enveda_casmi.evaluation.glacier_ood import (
    E180,
    E180_MOLECULES,
    PACK,
    PREPARED,
    SEED,
    WEIGHTS,
    GlacierOODEvaluator,
    load_entries,
    metrics,
)
from enveda_casmi.glacier.training import load_finetuned
from enveda_casmi.training.splits import fold_roles


def _pack_reads(suites: dict, reads: dict) -> tuple[dict, dict[str, np.ndarray]]:
    meta = {}
    arrays: dict[str, np.ndarray] = {}
    for name, entries in suites.items():
        items = reads[name]
        suite_meta = []
        flat_scores = []
        for entry, (strict, conds) in zip(entries, items, strict=True):
            assert bool(entry.strict) == bool(strict)
            assert len(conds) == len(entry.queries)
            adducts = []
            coverages = []
            lengths = []
            for (q_adduct, _, _, _), (c_adduct, sc, cov) in zip(
                entry.queries, conds, strict=True
            ):
                assert q_adduct == c_adduct
                arr = np.asarray(sc, dtype=np.float64)
                assert len(arr) == len(entry.texts)
                flat_scores.append(arr)
                adducts.append(str(c_adduct))
                coverages.append(float(cov))
                lengths.append(len(arr))
            suite_meta.append(
                {
                    "metric_key": str(entry.metric_key),
                    "strict": bool(strict),
                    "n_cand": len(entry.texts),
                    "adducts": adducts,
                    "coverages": coverages,
                    "lengths": lengths,
                }
            )
        meta[name] = suite_meta
        arrays[f"{name}__scores"] = (
            np.concatenate(flat_scores)
            if flat_scores
            else np.zeros(0, dtype=np.float64)
        )
    return meta, arrays


def _unpack_reads(npz_path: Path, suite_names: tuple[str, ...]) -> dict:
    with np.load(npz_path, allow_pickle=False) as data:
        meta = json.loads(bytes(data["meta_json"]).decode("utf-8"))
        out = {}
        for name in suite_names:
            flat = np.asarray(data[f"{name}__scores"], dtype=np.float64)
            pos = 0
            entries = []
            for item in meta[name]:
                conds = []
                for adduct, cov, n in zip(
                    item["adducts"], item["coverages"], item["lengths"], strict=True
                ):
                    sc = flat[pos : pos + n].copy()
                    pos += n
                    conds.append((adduct, sc, float(cov)))
                entries.append((bool(item["strict"]), conds))
            assert pos == len(flat)
            out[name] = entries
    return out


def _score_summary(reads: dict, prefix: str, add_glacier_score: bool) -> dict:
    out = {}
    for pfx, strict in ((prefix, False), (f"{prefix}/strict", True)):
        found = metrics(reads, strict)
        if add_glacier_score:
            found["ood/glacier_score"] = float(
                sum(w * found[f"ood/{n}_mrr"] for n, w in WEIGHTS.items())
            )
        out |= {k.replace("ood/", f"{pfx}/", 1): v for k, v in found.items()}
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(Path("configs/baseline.yaml"))
    roles = fold_roles(cfg, 0)
    evaluator = GlacierOODEvaluator(
        roles,
        PACK,
        PREPARED,
        E180,
        v14_held_out=Path(
            "outputs/experiments/forward-models/glacier-finetune-all-adducts-tail/held_out.parquet"
        ),
        e180_molecules=E180_MOLECULES,
        seed=SEED,
        batch=256,
        workers=6,
        peaks=100,
        energies=(20.0, 40.0, 60.0),
        power=0.5,
    )
    ead_suites = {
        "ead": load_entries(PREPARED / "bench-ead", pl.lit(True), PACK, evaluator.seen)
    }

    gl_ckpt = Path(
        "outputs/experiments/forward-models/glacier-fold0-fixed/cooldown/step-42281-0.5/checkpoints/final.ckpt"
    )
    gl_rel = Path("outputs/experiments/forward-models/weights/glacier-msg/best.ckpt")
    model = load_finetuned(gl_ckpt, gl_rel, device)
    gl_ood_reads = evaluator.suite_reads(evaluator.suites, model, device)
    gl_ead_reads = evaluator.suite_reads(ead_suites, model, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    all_suites = {**evaluator.suites, **ead_suites}
    all_reads = {**gl_ood_reads, **gl_ead_reads}
    meta, arrays = _pack_reads(all_suites, all_reads)
    out_path = Path("outputs/experiments/specflux-v2/glacier_f0_ref.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_bytes = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    np.savez(out_path, meta_json=meta_bytes, **arrays)

    reloaded_ood = _unpack_reads(
        out_path, ("reframe_timstof", "ext_np", "e180_timstof")
    )
    reloaded_ead = _unpack_reads(out_path, ("ead",))
    m_ood = _score_summary(reloaded_ood, "ood", add_glacier_score=True)
    m_ead = _score_summary(reloaded_ead, "ead", add_glacier_score=False)

    assert abs(m_ood["ood/glacier_score"] - 0.603527) < 5e-4, m_ood["ood/glacier_score"]
    assert abs(m_ood["ood/strict/glacier_score"] - 0.588240) < 5e-4, m_ood[
        "ood/strict/glacier_score"
    ]
    assert abs(m_ead["ead/ead_mrr"] - 0.452897) < 5e-4, m_ead["ead/ead_mrr"]
    assert abs(m_ead["ead/strict/ead_mrr"] - 0.490981) < 5e-4, m_ead[
        "ead/strict/ead_mrr"
    ]

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "path": str(out_path),
        "size_mb": round(out_path.stat().st_size / (1024**2), 3),
        "ood": m_ood,
        "ead": m_ead,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
