import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import polars as pl
from pydantic import BaseModel, Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.store import GUESSES, MOLECULES, READ_FOLD, STRUCTURES

DEFAULT_ROOT = Path("outputs/experiments/one-model-ranker/fold0/holdout")
DEFAULT_E180_ROOT = Path(
    "outputs/experiments/one-model-ranker/external/e180-replay-roles"
)
DEFAULT_VAL_ROOT = Path("outputs/experiments/one-model-ranker/validation")
DEFAULT_GLACIER_HELDOUT = Path(
    "outputs/experiments/forward-models/glacier-finetune-all-adducts-tail/held_out.parquet"
)
DEFAULT_ROLES = Path("data/prepared/roles-v1-b3578b55c159/roles.parquet")
DEFAULT_S53_SCORES = Path(
    "outputs/experiments/one-model-ranker/runs/fold0-priors-e4/scores-fold0.parquet"
)
DEFAULT_S53_E180 = Path(
    "outputs/experiments/one-model-ranker/external/e180-replay-roles/scores/sub53-priors-e4.parquet"
)
DEFAULT_S53_CKPT = Path(
    "outputs/kaggle/ranker-roles/dataset-fold0-priors-e4-bank-extra/ranker.ckpt"
)
BLK_TOKENS = ("layers.", "blocks.", "transformer.", "self_attn", "cross_attn", "ffn")
THRESHOLDS = {
    "shared_clean_w1_mrr": (">=", 0.885),
    "e180_w1_listed_mrr": (">=", 0.705),
    "e180_w1_overconf": ("<=", 0.064),
    "e180_w1_ent_wrong": (">=", 1.78),
    "e180_w1_nll": ("<=", 1.91),
    "e180_w1_z_coc": (">=", 0.60),
    "hoW0c_roll_t_gap": ("<=", 13.6),
    "blk_norm": ("<=", 102.0),
    "f0_w0_exact_mrr": (">=", 0.95),
}


class RunSpec(BaseModel):
    fold0: Path
    e180: Path | None = None
    checkpoint: Path | None = None
    root: Path | None = None
    e180_root: Path | None = None
    timstof_eval: Path | None = None
    timstof_eval_root: Path | None = None


def load_scores(path: Path) -> tuple[pl.DataFrame, bool]:
    schema = pl.read_parquet_schema(path)
    has_score = "score" in schema
    cols = [
        c
        for c in ("molecule", "world", "sid", "truth", "score", "rolled", "rank")
        if c in schema
    ]
    df = pl.read_parquet(path, columns=cols).with_columns(
        pl.col("molecule").cast(pl.Int32),
        pl.col("world").cast(pl.Int8),
        pl.col("sid").cast(pl.Int32),
    )
    if not has_score:
        if "rank" not in df.columns:
            raise ValueError(f"{path} must contain 'score' or 'rank'")
        df = df.with_columns((-pl.col("rank").cast(pl.Float32)).alias("score"))
    return df, has_score


def per_molecule_metrics(
    df: pl.DataFrame,
    world: int,
    molecule_ids: set[int] | None = None,
    has_logits: bool = True,
) -> dict[str, Any]:
    sub = df.filter(pl.col("world") == world)
    if molecule_ids is not None:
        sub = sub.filter(pl.col("molecule").is_in(list(molecule_ids)))
    if sub.is_empty():
        return {
            "n_scored": 0,
            "n_listed": 0,
            "mrr_by_mol": {},
            "r1_by_mol": {},
            "mrr_listed": float("nan"),
            "mrr_scored": float("nan"),
            "r1_listed": float("nan"),
            "r1_scored": float("nan"),
            "nll": float("nan"),
            "overconf": float("nan"),
            "ent_wrong": float("nan"),
            "roll_t_gap": float("nan"),
        }
    sub = sub.sort("molecule")
    mols = sub["molecule"].to_numpy()
    sc = sub["score"].to_numpy().astype(np.float64)
    tr = sub["truth"].to_numpy().astype(bool)
    rl = (
        sub["rolled"].to_numpy().astype(np.float64)
        if has_logits and "rolled" in sub.columns
        else None
    )
    starts = np.flatnonzero(np.r_[True, mols[1:] != mols[:-1]])
    ends = np.r_[starts[1:], len(mols)]
    mrr_by_mol: dict[int, float] = {}
    r1_by_mol: dict[int, float] = {}
    rrs_listed: list[float] = []
    r1s_listed: list[float] = []
    nlls: list[float] = []
    ovcs: list[float] = []
    ent_w: list[float] = []
    rtg: list[float] = []
    for s, e in zip(starts, ends, strict=True):
        mid = int(mols[s])
        x = sc[s:e]
        t = tr[s:e]
        if not t.any():
            mrr_by_mol[mid] = 0.0
            r1_by_mol[mid] = 0.0
            continue
        ti = int(np.argmax(t))
        if not np.isfinite(x[ti]):
            mrr_by_mol[mid] = 0.0
            r1_by_mol[mid] = 0.0
            continue
        rk = 1 + int(((x >= x[ti]) & ~t).sum())
        rr = 1.0 / rk if rk <= GUESSES else 0.0
        h1 = 1.0 if rk == 1 else 0.0
        mrr_by_mol[mid] = rr
        r1_by_mol[mid] = h1
        if (e - s) < 2:
            continue
        rrs_listed.append(rr)
        r1s_listed.append(h1)
        if has_logits:
            mx = float(x.max())
            ex = np.exp(x - mx)
            p = ex / ex.sum()
            nlls.append(mx + float(np.log(ex.sum())) - float(x[ti]))
            ovcs.append(float(p.max()) - h1)
            if rk > 1:
                ent_w.append(-float(np.sum(p * np.log(np.clip(p, 1e-15, 1.0)))))
            if rl is not None and not np.isnan(rl[s + ti]):
                rtg.append(float(x[ti] - rl[s + ti]))
    all_rr = list(mrr_by_mol.values())
    all_r1 = list(r1_by_mol.values())
    return {
        "n_scored": len(all_rr),
        "n_listed": len(rrs_listed),
        "mrr_by_mol": mrr_by_mol,
        "r1_by_mol": r1_by_mol,
        "mrr_listed": float(np.mean(rrs_listed)) if rrs_listed else float("nan"),
        "mrr_scored": float(np.mean(all_rr)) if all_rr else float("nan"),
        "r1_listed": float(np.mean(r1s_listed)) if r1s_listed else float("nan"),
        "r1_scored": float(np.mean(all_r1)) if all_r1 else float("nan"),
        "nll": float(np.mean(nlls)) if nlls else float("nan"),
        "overconf": float(np.mean(ovcs)) if ovcs else float("nan"),
        "ent_wrong": float(np.mean(ent_w)) if ent_w else float("nan"),
        "roll_t_gap": float(np.mean(rtg)) if rtg else float("nan"),
    }


def decoy_z_bias(
    scores: pl.DataFrame,
    root: Path,
    world: int,
    molecule_groups: dict[str, set[int]],
) -> dict[str, float]:
    st = pl.read_parquet(root / STRUCTURES, columns=["sid", "key", "coconut"])
    priors_path = root / "priors" / STRUCTURES
    has_np = priors_path.exists()
    if has_np:
        dep = pl.read_parquet(priors_path, columns=["key", "natural_products"])
        st = st.join(dep, on="key", how="left").with_columns(
            pl.col("natural_products").fill_null(0)
        )
    sub = scores.filter(pl.col("world") == world).select(
        "molecule", "sid", "truth", "score"
    )
    stats = sub.group_by("molecule").agg(
        mn=pl.col("score").mean(),
        sd=pl.col("score").std().clip(lower_bound=1e-6),
    )
    joined = (
        sub.join(stats, on="molecule")
        .with_columns(z=(pl.col("score") - pl.col("mn")) / pl.col("sd"))
        .filter(~pl.col("truth"))
        .join(st.drop("key"), on="sid", how="left")
    )
    out: dict[str, float] = {}
    for gname, mids in molecule_groups.items():
        part = (
            joined
            if mids is None
            else joined.filter(pl.col("molecule").is_in(list(mids)))
        )
        c1 = part.filter(pl.col("coconut") > 0)["z"].mean()
        c0 = part.filter(pl.col("coconut") <= 0)["z"].mean()
        out[f"{gname}_z_coc"] = (
            float(c1 - c0) if c1 is not None and c0 is not None else float("nan")
        )
        if has_np:
            n1 = part.filter(pl.col("natural_products") > 0)["z"].mean()
            n0 = part.filter(pl.col("natural_products") <= 0)["z"].mean()
            out[f"{gname}_z_np"] = (
                float(n1 - n0) if n1 is not None and n0 is not None else float("nan")
            )
    return out


def checkpoint_blk_norm(path: Path) -> float:
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    sq = 0.0
    for k, v in sd.items():
        if torch.is_floating_point(v) and any(tok in k for tok in BLK_TOKENS):
            sq += float(v.float().pow(2).sum())
    return math.sqrt(sq)


def load_fold_metadata(
    root: Path,
    fold: int,
    val_root: Path,
    glacier_heldout: Path,
    roles_path: Path,
) -> pl.DataFrame:
    mol = (
        pl.read_parquet(root / MOLECULES)
        .with_row_index("molecule")
        .with_columns(pl.col("molecule").cast(pl.Int32))
    )
    if "timstof_share" in mol.columns:
        mol = mol.with_columns(
            (pl.col("timstof_share").fill_null(0.0) > 0.5).alias("timstof")
        )
    elif roles_path.exists():
        roles = pl.read_parquet(roles_path, columns=["metric_key", "timstof"]).unique(
            subset=["metric_key"]
        )
        mol = mol.join(roles, on="metric_key", how="left").with_columns(
            pl.col("timstof").fill_null(False)
        )
    else:
        mol = mol.with_columns(pl.lit(False).alias("timstof"))
    if "inner_fold" in mol.columns:
        mol = mol.filter(pl.col("inner_fold") == fold)
    v14_keys = (
        set(
            pl.read_parquet(glacier_heldout, columns=["metric_key"])[
                "metric_key"
            ].to_list()
        )
        if glacier_heldout.exists()
        else set()
    )
    val_pairs = (
        pl.read_parquet(
            val_root / MOLECULES, columns=["metric_key", "library"]
        ).unique()
        if (val_root / MOLECULES).exists()
        else pl.DataFrame(schema={"metric_key": pl.String, "library": pl.String})
    )
    shared = (
        mol.join(val_pairs, on=["metric_key", "library"], how="semi")[
            "molecule"
        ].to_list()
        if val_pairs.height
        else []
    )
    mol = mol.with_columns(
        is_clean=pl.col("metric_key").is_in(list(v14_keys))
        & ~pl.col("massspecgym_train"),
        is_shared_val=pl.col("molecule").is_in(shared),
    ).with_columns(is_shared_clean=pl.col("is_clean") & pl.col("is_shared_val"))
    return mol


def np_draws_summary(
    mrr_by_mol: dict[int, float],
    np_table: pl.DataFrame,
    draws: int,
    draw_size: int,
    seed: int,
) -> dict[str, float]:
    ordered = np_table.sort("metric_key", "library", "molecule")
    mids = ordered["molecule"].to_numpy()
    vals = np.array([mrr_by_mol.get(int(m), 0.0) for m in mids], dtype=np.float64)
    novel_mask = ordered["novel"].to_numpy().astype(bool)
    n = len(mids)
    if n == 0:
        return {
            "n_full": 0,
            "full": float("nan"),
            "n_novel": 0,
            "novel": float("nan"),
            "draw_mean": float("nan"),
            "draw_std": float("nan"),
            "draws": [],
        }
    k = min(draw_size, n)
    rng = np.random.default_rng(seed)
    draw_means = []
    for _ in range(draws):
        idx = rng.choice(n, size=k, replace=False)
        draw_means.append(float(vals[idx].mean()))
    return {
        "n_full": n,
        "full": float(vals.mean()),
        "n_novel": int(novel_mask.sum()),
        "novel": float(vals[novel_mask].mean()) if novel_mask.any() else float("nan"),
        "draw_mean": float(np.mean(draw_means)),
        "draw_std": float(np.std(draw_means, ddof=1)) if len(draw_means) > 1 else 0.0,
        "draws": draw_means,
    }


def evaluate_run(
    spec: RunSpec,
    fold: int = READ_FOLD,
    default_root: Path = DEFAULT_ROOT,
    default_e180_root: Path = DEFAULT_E180_ROOT,
    val_root: Path = DEFAULT_VAL_ROOT,
    glacier_heldout: Path = DEFAULT_GLACIER_HELDOUT,
    roles_path: Path = DEFAULT_ROLES,
    draws: int = 5,
    draw_size: int = 400,
    seed: int = 20261126,
) -> dict[str, Any]:
    root = spec.root or default_root
    e180_root = spec.e180_root or default_e180_root
    mol = load_fold_metadata(root, fold, val_root, glacier_heldout, roles_path)
    scores, has_logits = load_scores(spec.fold0)

    clean_ids = set(mol.filter("is_clean")["molecule"].to_list())
    shared_ids = set(mol.filter("is_shared_clean")["molecule"].to_list())
    np_table = mol.filter(pl.col("coconut") & (pl.col("library") != "enveda-180"))
    np_ids = set(np_table["molecule"].to_list())
    non_coc_pub_ids = set(
        mol.filter(~pl.col("coconut") & (pl.col("library") != "enveda-180"))[
            "molecule"
        ].to_list()
    )
    exact_ids = set(mol.filter("exact_copy")["molecule"].to_list())
    exact_novel_ids = set(
        mol.filter(
            pl.col("exact_copy") & pl.col("novel") & ~pl.col("massspecgym_train")
        )["molecule"].to_list()
    )
    t1_ids = set(mol.filter("timstof")["molecule"].to_list())
    t0_ids = set(mol.filter(~pl.col("timstof"))["molecule"].to_list())

    w1_np = per_molecule_metrics(scores, 1, np_ids, has_logits=has_logits)
    w2_np = per_molecule_metrics(scores, 2, np_ids, has_logits=has_logits)
    w1_non_coc_pub = per_molecule_metrics(
        scores, 1, non_coc_pub_ids, has_logits=has_logits
    )
    np_w1 = np_draws_summary(w1_np["mrr_by_mol"], np_table, draws, draw_size, seed)
    np_w2 = np_draws_summary(w2_np["mrr_by_mol"], np_table, draws, draw_size, seed)

    sc_w1 = per_molecule_metrics(scores, 1, shared_ids, has_logits=has_logits)
    w0_clean = per_molecule_metrics(scores, 0, clean_ids, has_logits=has_logits)
    w0_exact = per_molecule_metrics(scores, 0, exact_ids, has_logits=has_logits)
    w0_exact_nov = per_molecule_metrics(
        scores, 0, exact_novel_ids, has_logits=has_logits
    )

    f0_zb = (
        decoy_z_bias(scores, root, 1, {"t1": t1_ids, "t0": t0_ids})
        if has_logits
        else {"t1_z_coc": float("nan"), "t0_z_coc": float("nan")}
    )

    result: dict[str, Any] = {
        "fold": fold,
        "has_logits": has_logits,
        "gate1": {
            "np_w1_draw400_mean": np_w1["draw_mean"],
            "np_w1_draw400_std": np_w1["draw_std"],
            "np_w1_draws": np_w1["draws"],
            "np_w1_full": np_w1["full"],
            "np_w1_n": np_w1["n_full"],
            "np_w1_novel": np_w1["novel"],
            "np_w1_novel_n": np_w1["n_novel"],
            "np_w2_draw400_mean": np_w2["draw_mean"],
            "np_w2_draw400_std": np_w2["draw_std"],
            "np_w2_draws": np_w2["draws"],
            "np_w2_full": np_w2["full"],
            "np_w2_n": np_w2["n_full"],
            "np_w2_novel": np_w2["novel"],
            "np_w2_novel_n": np_w2["n_novel"],
            "non_coc_public_w1_mrr": w1_non_coc_pub["mrr_scored"],
            "non_coc_public_w1_n": w1_non_coc_pub["n_scored"],
            "shared_clean_w1_mrr": sc_w1["mrr_listed"],
            "shared_clean_w1_all0": (
                sum(sc_w1["mrr_by_mol"].values()) / len(shared_ids)
                if shared_ids
                else float("nan")
            ),
            "shared_clean_w1_n_listed": sc_w1["n_listed"],
            "shared_clean_w1_n_total": len(shared_ids),
            "e180_w1_listed_mrr": float("nan"),
            "e180_w1_all_mrr": float("nan"),
        },
        "gate2": {
            "e180_w1_overconf": float("nan"),
            "e180_w1_ent_wrong": float("nan"),
            "e180_w1_nll": float("nan"),
            "e180_w1_z_coc": float("nan"),
            "e180_w1_z_np": float("nan"),
            "hoW0c_roll_t_gap": w0_clean["roll_t_gap"],
            "f0_t1_z_coc": f0_zb.get("t1_z_coc", float("nan")),
            "f0_t0_z_coc": f0_zb.get("t0_z_coc", float("nan")),
            "f0_t1_minus_t0_z_coc": (
                f0_zb.get("t1_z_coc", float("nan"))
                - f0_zb.get("t0_z_coc", float("nan"))
            ),
            "f0_t1_z_np": f0_zb.get("t1_z_np", float("nan")),
            "f0_t0_z_np": f0_zb.get("t0_z_np", float("nan")),
            "blk_norm": (
                checkpoint_blk_norm(spec.checkpoint)
                if spec.checkpoint is not None
                else float("nan")
            ),
        },
        "gate3": {
            "f0_w0_exact_n": w0_exact["n_scored"],
            "f0_w0_exact_mrr": w0_exact["mrr_scored"],
            "f0_w0_exact_r1": w0_exact["r1_scored"],
            "f0_w0_exact_novel_n": w0_exact_nov["n_scored"],
            "f0_w0_exact_novel_mrr": w0_exact_nov["mrr_scored"],
            "f0_w0_exact_novel_r1": w0_exact_nov["r1_scored"],
        },
    }

    if spec.e180 is not None:
        e180_df, e180_logits = load_scores(spec.e180)
        e180_m = per_molecule_metrics(e180_df, 1, None, has_logits=e180_logits)
        result["gate1"]["e180_w1_listed_mrr"] = e180_m["mrr_listed"]
        result["gate1"]["e180_w1_all_mrr"] = e180_m["mrr_scored"]
        result["gate2"]["e180_w1_overconf"] = e180_m["overconf"]
        result["gate2"]["e180_w1_ent_wrong"] = e180_m["ent_wrong"]
        result["gate2"]["e180_w1_nll"] = e180_m["nll"]
        if e180_logits:
            e180_zb = decoy_z_bias(e180_df, e180_root, 1, {"e180": None})
            result["gate2"]["e180_w1_z_coc"] = e180_zb.get("e180_z_coc", float("nan"))
            result["gate2"]["e180_w1_z_np"] = e180_zb.get("e180_z_np", float("nan"))

    if spec.timstof_eval is not None:
        te_df, te_logits = load_scores(spec.timstof_eval)
        te_w0 = per_molecule_metrics(te_df, 0, None, has_logits=te_logits)
        te_w1 = per_molecule_metrics(te_df, 1, None, has_logits=te_logits)
        te_w2 = per_molecule_metrics(te_df, 2, None, has_logits=te_logits)
        result["timstof_eval"] = {
            "w0_n": te_w0["n_scored"],
            "w0_mrr": te_w0["mrr_scored"],
            "w0_r1": te_w0["r1_scored"],
            "w1_n": te_w1["n_scored"],
            "w1_mrr": te_w1["mrr_scored"],
            "w1_r1": te_w1["r1_scored"],
            "w2_n": te_w2["n_scored"],
            "w2_mrr": te_w2["mrr_scored"],
            "w2_r1": te_w2["r1_scored"],
        }

    checks: dict[str, str] = {}
    flat = {**result["gate1"], **result["gate2"], **result["gate3"]}
    for key, (op, limit) in THRESHOLDS.items():
        val = flat.get(key, float("nan"))
        if val is None or (isinstance(val, float) and math.isnan(val)):
            checks[key] = "skip"
        elif (op == ">=" and val >= limit) or (op == "<=" and val <= limit):
            checks[key] = "PASS"
        else:
            checks[key] = "FAIL"
    result["checks"] = checks
    return result


def fmt(val: float, digits: int = 3, signed: bool = False) -> str:
    if val is None or math.isnan(val):
        return "—"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def render_tables(results: dict[str, dict[str, Any]], baseline: str) -> str:
    lines: list[str] = []
    base = results[baseline]

    lines.append("### Gate 1 — Skill Floor (Unseen NPs + Shared Clean + e180)")
    h1 = [
        "Run",
        "NP W1 (5×400)",
        "NP W1 full/nov",
        "NP W2 (5×400)",
        "NP W2 full/nov",
        "NonCoc Pub W1",
        "356 Clean W1 ↑",
        "e180 W1 list ↑",
        "ΔNP W1",
        "Δ356",
    ]
    lines.append("| " + " | ".join(h1) + " |")
    lines.append("|" + "---|" * len(h1))
    for name, r in results.items():
        g1 = r["gate1"]
        bg1 = base["gate1"]
        d_np = g1["np_w1_draw400_mean"] - bg1["np_w1_draw400_mean"]
        d_sc = g1["shared_clean_w1_mrr"] - bg1["shared_clean_w1_mrr"]
        row = [
            name,
            f"{fmt(g1['np_w1_draw400_mean'])} ± {fmt(g1['np_w1_draw400_std'])}",
            f"{fmt(g1['np_w1_full'])} / {fmt(g1['np_w1_novel'])}",
            f"{fmt(g1['np_w2_draw400_mean'])} ± {fmt(g1['np_w2_draw400_std'])}",
            f"{fmt(g1['np_w2_full'])} / {fmt(g1['np_w2_novel'])}",
            fmt(g1["non_coc_public_w1_mrr"]),
            fmt(g1["shared_clean_w1_mrr"]),
            fmt(g1["e180_w1_listed_mrr"]),
            "—" if name == baseline else fmt(d_np, 4, signed=True),
            "—" if name == baseline else fmt(d_sc, 4, signed=True),
        ]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("\n### Gate 2 — timsTOF Calibration & Anti-Inversion")
    h2 = [
        "Run",
        "e180 ovc ↓",
        "e180 entW ↑",
        "e180 NLL ↓",
        "e180 zCoc ↑",
        "e180 zNP ↑",
        "hoW0c rtg ↓",
        "f0 t1 zCoc ↑",
        "f0 t0 zCoc",
        "blk_norm ↓",
    ]
    lines.append("| " + " | ".join(h2) + " |")
    lines.append("|" + "---|" * len(h2))
    for name, r in results.items():
        g2 = r["gate2"]
        row = [
            name,
            fmt(g2["e180_w1_overconf"]),
            fmt(g2["e180_w1_ent_wrong"]),
            fmt(g2["e180_w1_nll"]),
            fmt(g2["e180_w1_z_coc"], 3, signed=True),
            fmt(g2["e180_w1_z_np"], 3, signed=True),
            fmt(g2["hoW0c_roll_t_gap"], 2),
            fmt(g2["f0_t1_z_coc"], 3, signed=True),
            fmt(g2["f0_t0_z_coc"], 3, signed=True),
            fmt(g2["blk_norm"], 2),
        ]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("\n### Gate 3 — Class 1 Exact-Copy Safety")
    h3 = [
        "Run",
        "W0 Exact MRR ↑",
        "W0 Exact R1 ↑",
        "ΔExact MRR",
        "W0 Exact Nov MRR",
        "W0 Exact Nov R1",
        "Gate Failures",
    ]
    lines.append("| " + " | ".join(h3) + " |")
    lines.append("|" + "---|" * len(h3))
    for name, r in results.items():
        g3 = r["gate3"]
        bg3 = base["gate3"]
        d_ex = g3["f0_w0_exact_mrr"] - bg3["f0_w0_exact_mrr"]
        fails = [k for k, v in r["checks"].items() if v == "FAIL"]
        row = [
            name,
            fmt(g3["f0_w0_exact_mrr"]),
            fmt(g3["f0_w0_exact_r1"]),
            "—" if name == baseline else fmt(d_ex, 4, signed=True),
            fmt(g3["f0_w0_exact_novel_mrr"]),
            fmt(g3["f0_w0_exact_novel_r1"]),
            ", ".join(fails) if fails else "none",
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def read_runs_text(runs: str) -> str:
    if runs.lstrip().startswith("{"):
        return runs
    try:
        path = Path(runs)
        if path.exists():
            return path.read_text()
    except OSError:
        pass
    return runs


class ThreeGatesCLI(CLISettings):
    model_config = describe(
        "Reusable 3-Gate pre-submission evaluator (CPU only, 5-fold aware): evaluates "
        "saved ranker score parquets or post-processed ranked lists against s53 across "
        "Gate 1 (5x400 unseen NP W1/W2 draws + novel subset + 356 shared clean W1 + "
        "e180 W1 listed MRR), Gate 2 (e180 overconf/ent_wrong/NLL/decoy z-bias + fold0 "
        "hoW0c_roll_t_gap + timsTOF vs non-timsTOF COCONUT decoy z-bias + blk_norm), "
        "and Gate 3 (fold0 W0 exact_copy MRR@25 and rank-1)"
    )

    runs: str | None = Field(
        default=None,
        description="JSON string or path mapping label -> RunSpec dict or fold0 scores path",
    )
    name: str = Field(default="candidate", description="Label when using --scores")
    scores: Path | None = Field(
        default=None, description="Candidate fold0 scores parquet"
    )
    e180_scores: Path | None = Field(
        default=None, description="Candidate e180-replay-roles scores parquet"
    )
    checkpoint: Path | None = Field(
        default=None, description="Candidate ranker checkpoint for blk_norm"
    )
    timstof_eval_scores: Path | None = Field(
        default=None, description="Optional timstof-eval scores parquet"
    )
    reference_scores: Path = Field(
        default=DEFAULT_S53_SCORES, description="Reference s53 fold0 scores parquet"
    )
    reference_e180: Path | None = Field(
        default=DEFAULT_S53_E180, description="Reference s53 e180 scores parquet"
    )
    reference_checkpoint: Path | None = Field(
        default=DEFAULT_S53_CKPT, description="Reference s53 checkpoint"
    )
    baseline: str | None = Field(
        default=None, description="Baseline label for deltas (default s53 or first run)"
    )
    root: Path = Field(default=DEFAULT_ROOT, description="Fold holdout set directory")
    e180_root: Path = Field(
        default=DEFAULT_E180_ROOT, description="External e180-replay-roles directory"
    )
    validation_root: Path = Field(
        default=DEFAULT_VAL_ROOT,
        description="Validation set directory for shared clean",
    )
    glacier_heldout: Path = Field(
        default=DEFAULT_GLACIER_HELDOUT,
        description="GLACIER v14 held_out.parquet for clean subset",
    )
    roles: Path = Field(default=DEFAULT_ROLES, description="Role table parquet")
    fold: int = Field(default=READ_FOLD, description="Inner fold index (0..4)")
    draws: int = Field(default=5, description="Number of fixed-seed NP draws")
    draw_size: int = Field(default=400, description="Molecules per unseen NP draw")
    seed: int = Field(default=20261126, description="Base RNG seed for NP draws")
    output: Path | None = Field(default=None, description="JSON report path")

    def cli_cmd(self) -> None:
        specs: dict[str, RunSpec] = {}
        if self.runs is not None:
            raw = json.loads(read_runs_text(self.runs))
            for label, item in raw.items():
                specs[label] = (
                    RunSpec(fold0=Path(item))
                    if isinstance(item, str)
                    else RunSpec.model_validate(item)
                )
        elif self.scores is not None:
            specs["s53"] = RunSpec(
                fold0=self.reference_scores,
                e180=self.reference_e180
                if self.reference_e180 and self.reference_e180.exists()
                else None,
                checkpoint=(
                    self.reference_checkpoint
                    if self.reference_checkpoint and self.reference_checkpoint.exists()
                    else None
                ),
                root=DEFAULT_ROOT,
                e180_root=DEFAULT_E180_ROOT,
            )
            specs[self.name] = RunSpec(
                fold0=self.scores,
                e180=self.e180_scores,
                checkpoint=self.checkpoint,
                timstof_eval=self.timstof_eval_scores,
            )
        else:
            raise ValueError("provide either --runs or --scores")

        baseline = self.baseline or ("s53" if "s53" in specs else next(iter(specs)))
        if baseline not in specs:
            raise ValueError(f"baseline {baseline!r} not in runs {list(specs)}")

        results = {
            label: evaluate_run(
                spec,
                fold=self.fold,
                default_root=self.root,
                default_e180_root=self.e180_root,
                val_root=self.validation_root,
                glacier_heldout=self.glacier_heldout,
                roles_path=self.roles,
                draws=self.draws,
                draw_size=self.draw_size,
                seed=self.seed,
            )
            for label, spec in specs.items()
        }
        print(render_tables(results, baseline), flush=True)
        if self.output is not None:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    CliApp.run(ThreeGatesCLI)
