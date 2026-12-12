import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from enveda_casmi.modular.fp_union import (
    ADDUCT_SHARES,
    BitRefiner,
    ContextGate,
    base_logits,
    clipped_logit,
)
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.mist.model import Mist
from enveda_casmi.modular.bundles import bank_memory
from enveda_casmi.modular.joint import JointModel

sys.path.insert(0, str(Path(__file__).parent))
from eval_fp_max import (
    Encoded,
    FpSuites,
    bench_dump,
    checkpoint_config,
    static_arm,
)
from finetune_mist import validate_manifest_fold
from train_fp_max_stage_b import (
    CACHE,
    REFINER_BATCH,
    REFINER_EPOCHS,
    REFINER_LEARNING_RATE,
    REFINER_PATIENCE,
    SCALE_FLOOR,
    SEED,
    SHARES,
    gate_inputs,
    stage_b_molecules,
    stage_b_set,
)

FOLDS = 5
NON_ENAMINE_WEIGHT = 3.0
ENAMINE_WEIGHT = 1.0
COSINE_WEIGHT = 1.0
TANIMOTO_WEIGHT = 0.25
BCE_WEIGHT = 1.0
REFINER_DECAY = 2e-2
FIXED_ALPHA = 0.65
FIXED_GAMMA = 0.25


class OofRefinerCLI(CLISettings):
    model_config = describe(
        "5-fold out-of-fold BitRefiner on a frozen Stage-A encoder + MIST checkpoint: "
        "caches strict-bank predictions on ~30k leak-free fold-0 hold-out novel "
        "structures (0 block overlap with novel_coconut, novel_other, bench133, "
        "bench-main, bench-ead-confirm and Stage A), freezes ContextGate at clean "
        "balanced 2-scalar MIST Platt calibration (no synthetic B1 sharpening), and "
        "trains 5 block-disjoint BitRefiner folds with balanced non-enamine/enamine "
        "(3.0 / 1.0) BCE-calibrated loss (1.0 cosine + 0.25 soft Tanimoto + 1.0 BCE). "
        "Writes 100% OOF-clean hold-out logits (oof_logits.npz), 5-fold ensemble "
        "weights (oof-refiner.pt), and strict-bank eval/report.json + eval/bench133.npz "
        "comparing base, static, and oof_refiner"
    )

    checkpoint: Path = Field(description="Stage-A encoder final_cooldown.ckpt")
    annotations: Path = Field(description="Stage-A build_joint_annotations.py folder")
    mist: Path | None = Field(
        default=None,
        description="Standalone Mist.load checkpoint to replace joint.fingerprint",
    )
    output: Path = Field(description="Folder to write")
    limit: int | None = Field(default=None, description="Smoke molecule limit")
    fold: int = Field(
        default=0, ge=0, description="Validation fold held out (0..fold_count-1)"
    )

    def cli_cmd(self) -> None:
        run(self)


def block_folds(kept: pl.DataFrame) -> np.ndarray:
    if "inner_fold" not in kept.columns:
        raise ValueError("hold-out molecules table missing inner_fold column")
    assigned = kept["inner_fold"].to_numpy().astype(np.int64)
    counts = np.bincount(assigned, minlength=FOLDS)
    if (assigned < 0).any() or (assigned >= FOLDS).any() or (counts < 2).any():
        raise ValueError(f"invalid inner_fold counts: {counts.tolist()}")
    blocks_per_fold = [
        set(
            kept.filter(pl.Series(assigned == k))
            .select(pl.col("blocks").explode().drop_nulls())["blocks"]
            .to_list()
        )
        for k in range(FOLDS)
    ]
    for i in range(FOLDS):
        for j in range(i + 1, FOLDS):
            overlap = blocks_per_fold[i] & blocks_per_fold[j]
            if overlap:
                raise ValueError(f"inner_fold {i}/{j} share {len(overlap)} blocks")
    return assigned


def inner_split(
    kept: pl.DataFrame, train_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    keys = kept["metric_key"].str.slice(0, 14).to_list()
    is_inner_val = np.array(
        [
            int.from_bytes(keys[i].encode()[-4:], "little") % 10 == 0
            for i in train_indices
        ],
        dtype=bool,
    )
    if not is_inner_val.any() or is_inner_val.all():
        cut = max(1, len(train_indices) // 10)
        is_inner_val = np.zeros(len(train_indices), dtype=bool)
        is_inner_val[:cut] = True
    return train_indices[~is_inner_val], train_indices[is_inner_val]


def weighted_fp_loss(
    logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    probs = logits.float().sigmoid()
    cos = 1.0 - F.cosine_similarity(probs, target, dim=-1, eps=1e-8)
    inter = (probs * target).sum(dim=-1)
    union = (probs + target - probs * target).sum(dim=-1)
    tanimoto = 1.0 - inter / union.clamp_min(1e-8)
    bce = F.binary_cross_entropy_with_logits(
        logits.float(), target, reduction="none"
    ).mean(dim=-1)
    per_row = COSINE_WEIGHT * cos + TANIMOTO_WEIGHT * tanimoto + BCE_WEIGHT * bce
    w = weight.float()
    return (per_row * w).sum() / w.sum().clamp_min(1e-8)


def fit_balanced_platt(
    mist: torch.Tensor,
    truth: torch.Tensor,
    has_mist: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[float, float]:
    valid = torch.nonzero(has_mist.bool(), as_tuple=False).flatten()
    total_w = weight[valid].float().sum().clamp_min(1e-8)
    scale = torch.tensor(0.69, device=mist.device, requires_grad=True)
    shift = torch.tensor(-0.35, device=mist.device, requires_grad=True)
    opt = torch.optim.LBFGS([scale, shift], lr=0.5, max_iter=30)

    def closure():
        opt.zero_grad()
        total = torch.zeros((), device=mist.device)
        for part in valid.split(4096):
            raw = clipped_logit(mist[part].float())
            bce = F.binary_cross_entropy_with_logits(
                scale * raw + shift, truth[part].float(), reduction="none"
            ).mean(dim=-1)
            loss = (bce * weight[part].float()).sum() / total_w
            loss.backward()
            total = total + loss.detach()
        return total

    opt.step(closure)
    return float(scale.detach().clamp(0.3, 1.5)), float(shift.detach().clamp(-2.0, 2.0))


def frozen_clean_gate(
    mean: torch.Tensor,
    scale: torch.Tensor,
    mist_scale: float,
    mist_shift: float,
    device: torch.device,
) -> ContextGate:
    gate = ContextGate(mean, scale).to(device)
    with torch.no_grad():
        gate.encoder_scale.fill_(1.0)
        gate.encoder_shift.fill_(0.0)
        gate.mist_scale.fill_(mist_scale)
        gate.mist_shift.fill_(mist_shift)
        gate.gate[-1].weight.zero_()
        gate.gate[-1].bias.copy_(
            torch.tensor(
                [
                    math.log(FIXED_ALPHA / (1.0 - FIXED_ALPHA)),
                    math.log(FIXED_GAMMA / (1.0 - FIXED_GAMMA)),
                ],
                device=device,
            )
        )
    gate.requires_grad_(False)
    gate.eval()
    return gate


def refiner_forward(
    gate: ContextGate, refiner: BitRefiner, cache: dict, index: torch.Tensor
) -> torch.Tensor:
    with torch.no_grad():
        one, encoder, mist = gate(*gate_inputs(cache, index))
    with torch.autocast(one.device.type, dtype=torch.bfloat16):
        return refiner(
            one,
            encoder,
            mist,
            cache["formula"][index].float(),
            gate.normalized(cache["context"][index].float()),
        ).float()


@torch.no_grad()
def balanced_val_score(
    gate: ContextGate,
    refiner: BitRefiner,
    cache: dict,
    rows: torch.Tensor,
    non_enamine: torch.Tensor,
) -> tuple[float, float, float]:
    refiner.eval()
    parts = [
        F.cosine_similarity(
            refiner_forward(gate, refiner, cache, part).sigmoid(),
            cache["truth"][part].float(),
            dim=-1,
        )
        for part in rows.split(REFINER_BATCH * 4)
    ]
    cos = torch.cat(parts)
    ne = non_enamine[rows]
    ne_cos = float(cos[ne].mean()) if ne.any() else float(cos.mean())
    en_cos = float(cos[~ne].mean()) if (~ne).any() else float(cos.mean())
    return 0.65 * ne_cos + 0.35 * en_cos, ne_cos, en_cos


def train_fold_refiner(
    fold: int,
    gate: ContextGate,
    shares: torch.Tensor,
    marginal: torch.Tensor,
    cache: dict,
    weights: torch.Tensor,
    non_enamine: torch.Tensor,
    train_rows: torch.Tensor,
    val_rows: torch.Tensor,
    device: torch.device,
) -> tuple[BitRefiner, dict]:
    torch.manual_seed(SEED + fold)
    refiner = BitRefiner(shares, marginal).to(device)
    opt = torch.optim.AdamW(
        refiner.parameters(),
        lr=REFINER_LEARNING_RATE,
        weight_decay=REFINER_DECAY,
        fused=True,
    )
    gen = torch.Generator(device=device).manual_seed(SEED + fold)
    start_sc, start_ne, start_en = balanced_val_score(
        gate, refiner, cache, val_rows, non_enamine
    )
    best, best_ne, best_en, best_epoch, stale = start_sc, start_ne, start_en, 0, 0
    best_state = {k: v.detach().clone() for k, v in refiner.state_dict().items()}
    for epoch in tqdm(range(1, REFINER_EPOCHS + 1), desc=f"fold{fold}"):
        refiner.train()
        order = train_rows[
            torch.randperm(len(train_rows), device=device, generator=gen)
        ]
        for part in order.split(REFINER_BATCH):
            opt.zero_grad(set_to_none=True)
            logits = refiner_forward(gate, refiner, cache, part)
            loss = weighted_fp_loss(logits, cache["truth"][part].float(), weights[part])
            loss.backward()
            opt.step()
        sc, ne_c, en_c = balanced_val_score(gate, refiner, cache, val_rows, non_enamine)
        if sc > best:
            best, best_ne, best_en, best_epoch, stale = sc, ne_c, en_c, epoch, 0
            best_state = {
                k: v.detach().clone() for k, v in refiner.state_dict().items()
            }
        else:
            stale += 1
            if stale >= REFINER_PATIENCE:
                break
    refiner.load_state_dict(best_state)
    refiner.eval()
    return refiner, {
        "fold": fold,
        "start_score": round(start_sc, 5),
        "best_score": round(best, 5),
        "start_non_enamine": round(start_ne, 5),
        "best_non_enamine": round(best_ne, 5),
        "start_enamine": round(start_en, 5),
        "best_enamine": round(best_en, 5),
        "best_epoch": best_epoch,
    }


@torch.no_grad()
def predict_ensemble(
    gates: list[ContextGate],
    refiners: list[BitRefiner],
    encoded: Encoded,
    device: torch.device,
) -> torch.Tensor:
    n = len(encoded.encoder_logits)
    acc = torch.zeros_like(encoded.encoder_logits, dtype=torch.float32, device=device)
    for gate, refiner in zip(gates, refiners, strict=True):
        gate.eval()
        refiner.eval()
        parts = []
        for start in range(0, n, REFINER_BATCH * 4):
            stop = min(start + REFINER_BATCH * 4, n)
            one, enc, mist = gate(
                encoded.encoder_logits[start:stop].to(device),
                encoded.mist[start:stop].to(device),
                encoded.context[start:stop].to(device),
                encoded.has_mist[start:stop].to(device),
            )
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = refiner(
                    one,
                    enc,
                    mist,
                    encoded.formula[start:stop].to(device).float(),
                    gate.normalized(encoded.context[start:stop].to(device)),
                ).float()
            parts.append(logits)
        acc.add_(torch.cat(parts))
    return (acc / len(refiners)).sigmoid()


def run(cli: OofRefinerCLI) -> None:
    started = time.perf_counter()
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    config = checkpoint_config(cli.checkpoint)
    if config.validation.fold != cli.fold:
        raise ValueError(
            f"{cli.checkpoint} was trained for fold {config.validation.fold}, not {cli.fold}"
        )
    validate_manifest_fold(cli.annotations, cli.fold)
    joint = JointModel.load(cli.checkpoint, config, False)
    joint.model.denoiser = None
    joint.model.diffusion = None
    if cli.mist is not None:
        joint.fingerprint = Mist.load(cli.mist, device)
    joint.to(device).eval()
    suites = FpSuites(config, fold=cli.fold)
    kept, stats = stage_b_molecules(
        config, suites, cli.annotations, cli.limit, fold=cli.fold
    )
    folds_np = block_folds(kept)
    non_enamine_np = ~kept["enamine"].to_numpy()
    stats["non_enamine_rows"] = int(non_enamine_np.sum())
    stats["enamine_rows"] = int((~non_enamine_np).sum())
    print(json.dumps(stats), flush=True)
    bank_memory(joint, config, device, suites.excluded)
    suite_encoded, suite_masked = suites.masked_encoded(joint, device)
    molecules = stage_b_set(config, suites, kept, fold=cli.fold)
    encoding = time.perf_counter()
    encoded, masked = molecules.masked_encoded(joint, device)
    encode_seconds = time.perf_counter() - encoding
    marginal = joint.model.encoder.memory.marginal().float().cpu()
    shares = torch.from_numpy(np.load(SHARES)).float()
    cli.output.mkdir(parents=True, exist_ok=True)
    cache = {
        "encoder_logits": encoded.encoder_logits.half(),
        "mist": encoded.mist,
        "context": encoded.context,
        "formula": encoded.formula,
        "has_mist": encoded.has_mist,
        "truth": molecules.truth.to(device).bool(),
    }
    np.savez(
        cli.output / CACHE,
        fold=folds_np,
        non_enamine=non_enamine_np,
        mids=np.array(molecules.mids),
        structures=kept["structure"].to_numpy(),
        **{name: value.cpu().numpy() for name, value in cache.items()},
    )
    del joint, encoded
    torch.cuda.empty_cache()
    non_enamine_t = torch.from_numpy(non_enamine_np).to(device)
    weights_t = torch.where(
        non_enamine_t,
        torch.tensor(NON_ENAMINE_WEIGHT, device=device),
        torch.tensor(ENAMINE_WEIGHT, device=device),
    )
    oof_logits = torch.empty(
        cache["encoder_logits"].shape, dtype=torch.float16, device="cpu"
    )
    gates, refiners, fold_reports = [], [], []
    for fold in range(FOLDS):
        outer_val_np = np.flatnonzero(folds_np == fold)
        outer_train_np = np.flatnonzero(folds_np != fold)
        fit_np, inner_val_np = inner_split(kept, outer_train_np)
        outer_val = torch.from_numpy(outer_val_np).to(device)
        outer_train = torch.from_numpy(outer_train_np).to(device)
        fit_rows = torch.from_numpy(fit_np).to(device)
        inner_val = torch.from_numpy(inner_val_np).to(device)
        ctx = cache["context"][outer_train].float()
        mean = ctx.mean(dim=0).cpu()
        scale = ctx.std(dim=0).clamp_min(SCALE_FLOOR).cpu()
        mean[:ADDUCT_SHARES] = 0.0
        scale[:ADDUCT_SHARES] = 1.0
        m_scale, m_shift = fit_balanced_platt(
            cache["mist"][outer_train],
            cache["truth"][outer_train],
            cache["has_mist"][outer_train],
            weights_t[outer_train],
        )
        gate = frozen_clean_gate(mean, scale, m_scale, m_shift, device)
        refiner, f_rep = train_fold_refiner(
            fold,
            gate,
            shares,
            marginal,
            cache,
            weights_t,
            non_enamine_t,
            fit_rows,
            inner_val,
            device,
        )
        oof_sc, oof_ne, oof_en = balanced_val_score(
            gate, refiner, cache, outer_val, non_enamine_t
        )
        f_rep["oof_score"] = round(oof_sc, 5)
        f_rep["oof_non_enamine"] = round(oof_ne, 5)
        f_rep["oof_enamine"] = round(oof_en, 5)
        f_rep["mist_scale"] = round(m_scale, 4)
        f_rep["mist_shift"] = round(m_shift, 4)
        fold_reports.append(f_rep)
        print(json.dumps(f_rep), flush=True)
        with torch.no_grad():
            parts = [
                refiner_forward(gate, refiner, cache, part).half().cpu()
                for part in outer_val.split(REFINER_BATCH * 4)
            ]
            oof_logits[outer_val.cpu()] = torch.cat(parts)
        gates.append(gate)
        refiners.append(refiner)
    np.savez(
        cli.output / "oof_logits.npz",
        mids=np.array(molecules.mids),
        structures=kept["structure"].to_numpy(),
        fold=folds_np,
        logits=oof_logits.numpy(),
    )
    torch.save(
        {
            "fold": cli.fold,
            "folds": FOLDS,
            "gates": [g.state_dict() for g in gates],
            "refiners": [r.state_dict() for r in refiners],
            "means": [g.mean.cpu() for g in gates],
            "scales": [g.scale.cpu() for g in gates],
            "shares": shares,
            "marginal": marginal,
            "fold_reports": fold_reports,
        },
        cli.output / "oof-refiner.pt",
    )
    enc_probs = suite_encoded.encoder_logits.float().sigmoid()
    mist_filled = torch.where(
        suite_encoded.has_mist[:, None], suite_encoded.mist.float(), enc_probs
    )
    blend = torch.where(
        suite_encoded.has_mist[:, None],
        0.5 * enc_probs + 0.5 * suite_encoded.mist.float(),
        enc_probs,
    )
    base = base_logits(
        suite_encoded.encoder_logits, suite_encoded.mist, suite_encoded.has_mist
    ).sigmoid()
    static, static_params = static_arm(suites, suite_encoded)
    oof_ens = predict_ensemble(gates, refiners, suite_encoded, device)
    arms = {
        "enc": enc_probs,
        "mist": mist_filled,
        "blend": blend,
        "base": base,
        "static": static,
        "oof_refiner": oof_ens,
    }
    eval_dir = cli.output / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    suite_report = {
        name: suites.report(probs, suite_encoded.lists) for name, probs in arms.items()
    }
    bench_dump(eval_dir / "bench133.npz", suites, suite_encoded, arms)
    eval_payload = {
        "checkpoint": str(cli.checkpoint),
        "mist": None if cli.mist is None else str(cli.mist),
        "masked": suite_masked,
        "static_params": static_params,
        "arms": suite_report,
    }
    (eval_dir / "report.json").write_text(json.dumps(eval_payload, indent=2))
    report = {
        "fold": cli.fold,
        "checkpoint": str(cli.checkpoint),
        "mist": None if cli.mist is None else str(cli.mist),
        "molecules": stats,
        "bank_spectra_masked": masked,
        "encode_seconds": round(encode_seconds, 1),
        "folds": fold_reports,
        "seconds": round(time.perf_counter() - started, 1),
    }
    (cli.output / "report.json").write_text(json.dumps(report, indent=2))
    for name in ("base", "static", "oof_refiner"):
        s = suite_report[name]
        print(
            f"eval {name:12s} | coc={s['novel_coconut']['cos']:.4f} "
            f"nfr={s['novel_coconut/N_free']['cos']:.4f} "
            f"hknn={s['novel_coconut/hard_knn']['cos']:.4f} "
            f"oth={s['novel_other']['cos']:.4f} "
            f"b133={s['bench133']['cos']:.4f} "
            f"out86={s['bench133/out86_tz']['cos']:.4f} "
            f"lnp={s[f'bench133/f{cli.fold}_large_np']['cos']:.4f} "
            f"bce_c={s['novel_coconut']['bce']:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    CliApp.run(OofRefinerCLI)
