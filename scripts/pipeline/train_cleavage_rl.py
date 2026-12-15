import gc
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from torch.utils.data import DataLoader

from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.ranking.contrastive import binary_auroc
from enveda_casmi.ranking.contrastive_data import EXCLUDED_FILE
from enveda_casmi.ranking.model import CleavageRanker, RankerSettings
from enveda_casmi.rl.bench133 import (
    load_bench133_tasks,
    run_bench133_search,
)
from enveda_casmi.rl.data import (
    CompactRLCache,
    RLSFTDataset,
    WidthBucketSFTBatchSampler,
    collate_sft_batch,
    prepare_rl_cache,
)
from enveda_casmi.rl.env import (
    BRANCH_HYPER,
    BRANCH_STOP,
    BRANCH_SWITCH,
    BRANCH_UNIT,
    BRANCH_WAVESWAP,
    BRANCH_XFORM,
)
from enveda_casmi.rl.exit_loop import (
    ExItConfig,
    ExItRoundData,
    RealSeedPool,
    _val_bench_overlap_idxs,
    collect_exit_round,
    eval_paired_500,
    load_paired_500_eval_tasks,
    run_exit_update_epoch,
)
from enveda_casmi.rl.guarded_replay import (
    DEFAULT_CRV2_DIR,
    DEFAULT_E180_PATH,
    DEFAULT_REF_DIR,
    DEFAULT_RERANK_WEIGHTS,
    DEFAULT_SPECFLUX_DIR,
    build_4bench_replay_cache,
    build_val_c3_guard_cache,
    evaluate_calibrated_guard,
    evaluate_replay_policy,
    fit_calibrated_guard,
)
from enveda_casmi.rl.mitm import harvest_real_seeds_and_mitm
from enveda_casmi.rl.model import (
    CleavageRLModel,
    load_pointwise_v7,
    run_scorer_with_evidence,
)
from enveda_casmi.rl.rerank import (
    DEFAULT_SPECFLUX_CKPT,
    build_stage2_features,
    filter_plausible_top,
    fit_stage2_weights,
    load_reranker_config,
    load_specflux_predictor,
    save_reranker_config,
    score_top_crv2,
    score_top_specflux,
    spectra_dict_to_specflux_queries,
)
from enveda_casmi.rl.search import (
    build_suite_tasks,
    is_exact_match,
    move_batch_to_device,
    run_policy_beam_search,
    run_zero_rl_beam_search,
)
from enveda_casmi.rl.verifier_refresh import (
    mine_rl_hard_negatives,
    run_verifier_refresh,
)

DEFAULT_DATA_V2 = Path("outputs/experiments/cleavage-contrastive/data-v2")
DEFAULT_CACHE = Path("outputs/experiments/cleavage-rl/cache-v2")
DEFAULT_SCORER_CKPT = Path(
    "outputs/training/cleavage-contrastive-v7-rl-v1/cleavage-contrastive.pt"
)
DEFAULT_CRV2_CKPT = Path("outputs/training/cleavage-ranker-v2/cleavage-ranker.pt")


def _load_crv2(path: Path, device: torch.device) -> CleavageRanker:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    options = RankerSettings.model_validate(saved["settings"]["model"])
    cr = CleavageRanker(options, pretrained=False)
    cr.load_state_dict(saved["state_dict"])
    return cr.to(device).eval()


def _configure_runtime(threads: int = 4) -> None:
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _save_rl_checkpoint(
    path: Path,
    model: CleavageRLModel,
    scorer_ckpt: Path,
    meta: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    include_scorer = model.scorer_modified or not model.freeze_scorer
    if not include_scorer:
        sd = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if not k.startswith("scorer.")
        }
    else:
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "scorer_ckpt": str(scorer_ckpt),
            "scorer_included": include_scorer,
            "state_dict": sd,
            "meta": meta,
        },
        path,
    )


_V6_NEW_PREFIXES = (
    "w_prod_g.",
    "anom_to_g.",
    "anom_to_exact.",
    "anom_to_val.",
    "anom_to_prox.",
    "xf_post_atom.",
    "xf_post_pair.",
    "xf_post_dmot.",
    "xf_dmot_sub.",
)


def _load_rl_checkpoint(
    path: Path,
    device: torch.device,
    freeze_scorer: bool = True,
    scorer_override: Path | None = None,
    allow_new_v6: bool = False,
) -> tuple[CleavageRLModel, Path, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    scorer_ckpt = (
        scorer_override if scorer_override is not None else Path(ckpt["scorer_ckpt"])
    )
    scorer, _ = load_pointwise_v7(scorer_ckpt, device="cpu")
    model = CleavageRLModel(scorer, freeze_scorer=freeze_scorer)
    if ckpt.get("scorer_included", False) and scorer_override is None and not allow_new_v6:
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.scorer_modified = True
    else:
        sd = {
            k: v for k, v in ckpt["state_dict"].items() if not k.startswith("scorer.")
        }
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad_missing = [
            k
            for k in missing
            if not k.startswith("scorer.")
            and not (allow_new_v6 and k.startswith(_V6_NEW_PREFIXES))
        ]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"checkpoint mismatch missing={bad_missing} unexpected={unexpected}"
            )
    return model.to(device), scorer_ckpt, ckpt.get("meta", {})


@torch.no_grad()
def evaluate_sft_val(
    model: CleavageRLModel,
    cache_dir: Path,
    device: torch.device,
    mode: str = "real",
    max_batches: int = 12,
    max_depth: int = 2,
    use_fp: bool = True,
    seed: int = 1001,
) -> dict:
    model.eval()
    ds = RLSFTDataset(
        cache_dir,
        split="val",
        max_depth=max_depth,
        tier0_prob=0.10,
        tier1a_prob=0.30,
        rival_neg_prob=0.0,
        xform_prob=0.30,
        mitm_prob=0.0,
        fp_dropout=0.0,
        use_fp=use_fp,
        mode=mode,
    )
    rng = np.random.default_rng(seed)
    n_val = len(ds)
    bc_losses: list[float] = []
    val_losses: list[float] = []
    prox_maes: list[float] = []
    exact_logits: list[torch.Tensor] = []
    exact_targets: list[torch.Tensor] = []
    top1_hits = 0
    top5_hits = 0
    branch_hits = 0
    total_non_t0 = 0
    within_top1 = 0
    total_within = 0
    xform_top1 = 0
    total_xform = 0
    stop_hits = 0
    total_t0 = 0

    bs = 32
    val_frame = pl.read_parquet(cache_dir / "val_items.parquet")
    excl_val = _val_bench_overlap_idxs(CompactRLCache(cache_dir), val_frame)
    avail = np.array([i for i in range(n_val) if i not in excl_val], dtype=np.int64)
    chosen = rng.choice(avail, size=min(len(avail), max_batches * bs), replace=False)
    order = chosen[np.argsort(ds.atoms[chosen])]
    n_chosen = len(order)
    for b_i in range(0, n_chosen, bs):
        idxs = order[b_i : b_i + bs].tolist()
        if not idxs:
            break
        seeds = rng.integers(0, 2**31 - 1, size=len(idxs)).tolist()
        raw = [ds[(i, sd)] for i, sd in zip(idxs, seeds, strict=True)]
        batch = move_batch_to_device(collate_sft_batch(raw), device)
        with torch.amp.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            spec_cache = model.encode_spectra(batch["spectra_batch"])
            out = model.forward_trunk(spec_cache, batch)
            res = model.compute_sft_loss(out, batch)
            tk = model.topk_actions(out, batch, k=5, top_dec_edges=None)
        bc_losses.append(float(res["bc_loss"].item()))
        val_losses.append(float(res["val_loss"].item()))
        prox_maes.append(
            float((out.prox - batch["target_prox"]).abs().mean().item())
        )
        ex_m = (batch["delta_f"][:, 10] > 0.5).cpu()
        if ex_m.any():
            exact_logits.append(out.exact_logit.detach().cpu()[ex_m])
            exact_targets.append(batch["target_exact"].detach().cpu()[ex_m])

        t_b = batch["target_b"].cpu().tolist()
        t_br = batch["target_branch"].cpu().tolist()
        t_i1 = batch["target_idx1"].cpu().tolist()
        t_i2 = batch["target_idx2"].cpu().tolist()
        sw_off = batch["sw_offsets"].cpu().tolist()
        hy_off = batch["hyp_offsets"].cpu().tolist()
        un_off = batch["unit_offsets"].cpu().tolist()
        ws_off = batch["ws_offsets"].cpu().tolist()
        xf_off = batch["xf_offsets"].cpu().tolist()
        off_by_br = {
            BRANCH_SWITCH: sw_off,
            BRANCH_HYPER: hy_off,
            BRANCH_UNIT: un_off,
            BRANCH_WAVESWAP: ws_off,
            BRANCH_XFORM: xf_off,
        }
        target_sets: list[set[tuple[int, int, int]]] = [
            set() for _ in range(len(idxs))
        ]
        target_branches: list[set[int]] = [set() for _ in range(len(idxs))]
        for bi, br, i1, i2 in zip(t_b, t_br, t_i1, t_i2, strict=True):
            target_branches[bi].add(br)
            offs = off_by_br.get(br)
            if offs is not None:
                target_sets[bi].add((br, i1 - offs[bi], 0))
            else:
                target_sets[bi].add((br, i1, i2))

        tiers = batch["tier"].cpu().tolist()
        for bi in range(len(idxs)):
            preds = [(br, i1, i2) for _, br, i1, i2 in tk[bi]]
            tset = target_sets[bi]
            if not preds or not tset:
                continue
            if tiers[bi] == 0:
                total_t0 += 1
                if preds[0][0] == BRANCH_STOP:
                    stop_hits += 1
            else:
                total_non_t0 += 1
                hit1 = preds[0] in tset
                if preds[0][0] in target_branches[bi]:
                    branch_hits += 1
                if hit1:
                    top1_hits += 1
                if any(p in tset for p in preds[:5]):
                    top5_hits += 1
                if tiers[bi] == 4:
                    total_xform += 1
                    if hit1:
                        xform_top1 += 1
                else:
                    total_within += 1
                    if hit1:
                        within_top1 += 1

    auroc = 0.5
    if exact_logits:
        el = torch.cat(exact_logits)
        et = torch.cat(exact_targets)
        if (et > 0.5).any() and (et <= 0.5).any():
            auroc = float(binary_auroc(el[et > 0.5], el[et <= 0.5]))
    return {
        "mode": mode,
        "bc_loss": float(np.mean(bc_losses)),
        "val_loss": float(np.mean(val_losses)),
        "prox_mae": float(np.mean(prox_maes)),
        "exact_auroc": auroc,
        "t0_stop_acc": stop_hits / max(1, total_t0),
        "edit_branch_acc": branch_hits / max(1, total_non_t0),
        "edit_top1": top1_hits / max(1, total_non_t0),
        "edit_top5": top5_hits / max(1, total_non_t0),
        "within_top1": within_top1 / max(1, total_within),
        "xform_top1": xform_top1 / max(1, total_xform),
        "n_edit": total_non_t0,
        "n_within": total_within,
        "n_xform": total_xform,
        "n_t0": total_t0,
    }


class Prepare(BaseModel):
    model_config = describe(
        "Build compact mmap RL graph cache, WL-2 motif prior, and val suites."
    )
    data: Path = Field(default=DEFAULT_DATA_V2)
    out: Path = Field(default=DEFAULT_CACHE)
    max_train_rivals: int = Field(default=4, ge=1)
    max_val_rivals: int = Field(default=16, ge=1)
    motif_sample: int = Field(default=600_000, ge=10_000)
    motif_min_count: int = Field(default=5, ge=1)
    workers: int = Field(default=4, ge=1, le=8)
    seed: int = Field(default=42)

    def cli_cmd(self) -> None:
        t0 = time.perf_counter()
        manifest = prepare_rl_cache(
            self.data,
            self.out,
            max_train_rivals=self.max_train_rivals,
            max_val_rivals=self.max_val_rivals,
            motif_sample=self.motif_sample,
            motif_min_count=self.motif_min_count,
            workers=self.workers,
            seed=self.seed,
        )
        manifest["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        manifest["peak_rss_gb"] = round(_rss_gb(), 2)
        print(json.dumps(manifest, indent=2), flush=True)


class HarvestMITM(BaseModel):
    model_config = describe(
        "Harvest real same-formula + cross-formula seeds and exact MITM shortest paths."
    )
    cache: Path = Field(default=DEFAULT_CACHE)
    ref_dir: Path = Field(default=DEFAULT_REF_DIR)
    n_mols: int = Field(default=16000, ge=32)
    n_real_mols: int = Field(default=50000, ge=0)
    workers: int = Field(default=6, ge=1, le=8)
    seed: int = Field(default=42)

    def cli_cmd(self) -> None:
        summary = harvest_real_seeds_and_mitm(
            self.cache,
            self.cache,
            ref_dir=self.ref_dir,
            n_mols=self.n_mols,
            workers=self.workers,
            seed=self.seed,
        )
        if self.n_real_mols > 0:
            from enveda_casmi.rl.mitm import rebuild_real_seeds_inference_order

            summary["real_seeds"] = rebuild_real_seeds_inference_order(
                self.cache,
                ref_dir=self.ref_dir,
                n_mols=self.n_real_mols,
                workers=self.workers,
                seed=self.seed + 2026,
                exclude_mitm=True,
            )
        summary["peak_rss_gb"] = round(_rss_gb(), 2)
        print(json.dumps(summary, indent=2), flush=True)


class EvalBaseline(BaseModel):
    model_config = describe(
        "Run Milestone 1 zero-RL verifier-only beam search baseline."
    )
    cache: Path = Field(default=DEFAULT_CACHE)
    scorer_ckpt: Path = Field(default=DEFAULT_SCORER_CKPT)
    output: Path = Field(
        default=Path("outputs/experiments/cleavage-rl/baseline-v7-zero-rl.json")
    )
    suites: str = Field(default="tier1a,tier1b,tier2_d1,tier2_d2,tier3")
    max_items: int = Field(default=128, ge=8)
    beam_width: int = Field(default=8, ge=1)
    branch_k: int = Field(default=12, ge=1)
    steps: int = Field(default=4, ge=1)

    def cli_cmd(self) -> None:
        _configure_runtime()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cache = CompactRLCache(self.cache)
        val_frame = pl.read_parquet(self.cache / "val_items.parquet")
        scorer, _ = load_pointwise_v7(self.scorer_ckpt, device=device)
        scorer.eval()
        report: dict = {
            "scorer_ckpt": str(self.scorer_ckpt),
            "beam_width": self.beam_width,
            "branch_k": self.branch_k,
            "steps": self.steps,
            "max_items": self.max_items,
            "results": {},
        }
        for sname in [s.strip() for s in self.suites.split(",") if s.strip()]:
            tasks_real = build_suite_tasks(
                cache, val_frame, sname, mode="real", max_items=self.max_items
            )
            res_real = run_zero_rl_beam_search(
                scorer,
                tasks_real,
                cache.motif_table,
                device,
                beam_width=self.beam_width,
                branch_k=self.branch_k,
                steps=self.steps,
            )
            report["results"][f"{sname}_real"] = res_real
            print(f"[baseline {sname} real]", json.dumps(res_real), flush=True)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved {self.output}", flush=True)


class Profile(BaseModel):
    model_config = describe(
        "Profile v4 SFT and ExIt speed, VRAM, RSS, gradients, and scorer parity."
    )
    cache: Path = Field(default=DEFAULT_CACHE)
    scorer_ckpt: Path = Field(default=DEFAULT_SCORER_CKPT)
    output: Path = Field(
        default=Path("outputs/experiments/cleavage-rl/profile-v5.json")
    )
    sft_steps: int = Field(default=12, ge=4)
    max_depth: int = Field(default=4, ge=1)
    exit_mols: int = Field(default=64, ge=16)
    workers: int = Field(default=6, ge=0, le=8)
    unfreeze_scorer: bool = Field(default=False)

    def cli_cmd(self) -> None:
        _configure_runtime()
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(device)
        scorer, _ = load_pointwise_v7(self.scorer_ckpt, device=device)
        model = CleavageRLModel(scorer, freeze_scorer=True).to(device)
        if self.unfreeze_scorer:
            model.set_scorer_graph_trainable(True)
        n_total = sum(p.numel() for p in model.parameters())
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

        ds = RLSFTDataset(self.cache, split="train", max_depth=self.max_depth)
        sampler = WidthBucketSFTBatchSampler(
            ds.atoms, ds.weight, steps_per_epoch=self.sft_steps + 4, seed=42
        )
        loader = DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=self.workers,
            collate_fn=collate_sft_batch,
            pin_memory=True,
            multiprocessing_context="spawn" if self.workers > 0 else None,
        )

        it = iter(loader)
        first_batch = move_batch_to_device(next(it), device)
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sc = model.encode_spectra(first_batch["spectra_batch"])
            _, ae, ee, zm = model.scorer.encode_graphs(
                first_batch["atoms"],
                first_batch["bonds"],
                first_batch["hydrogens"],
                first_batch["atom_mask"],
            )
            ev = run_scorer_with_evidence(
                model.scorer, sc, first_batch["spec_idx"], first_batch, ae, ee, zm
            )
            s_ref, _, _ = model.scorer.score_from_encoded(
                sc, first_batch["spec_idx"], first_batch, ae, ee, zm
            )
        parity_err = float((ev.score - s_ref).abs().max().item())

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=3e-4,
            weight_decay=0.01,
        )
        model.train()
        step_times: list[float] = []
        losses: list[float] = []
        grad_seen: set[str] = set()
        for step_i in range(self.sft_steps):
            t0 = time.perf_counter()
            batch = move_batch_to_device(next(it), device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sc = model.encode_spectra(batch["spectra_batch"])
                out = model.forward_trunk(sc, batch)
                res = model.compute_sft_loss(out, batch)
                loss = res["loss"]
            assert torch.isfinite(loss), f"non-finite SFT loss at step {step_i}"
            loss.backward()
            for name, p in model.named_parameters():
                if (
                    p.requires_grad
                    and p.grad is not None
                    and p.grad.abs().max().item() > 0
                ):
                    grad_seen.add(name)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if step_i >= 2:
                step_times.append(dt)
            losses.append(float(loss.item()))

        sft_peak_vram_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        sft_ms = float(np.mean(step_times)) * 1000.0
        missing_grads = [
            name
            for name, p in model.named_parameters()
            if p.requires_grad
            and name not in grad_seen
            and not name.startswith("hyp_")
            and not name.startswith("scorer.graph.layers.")
        ]

        exit_report: dict = {}
        if (self.cache / "real_seeds_v5.npz").exists():
            torch.cuda.reset_peak_memory_stats(device)
            cache = CompactRLCache(self.cache)
            train_frame = pl.read_parquet(self.cache / "train_items.parquet")
            seed_pool = RealSeedPool(self.cache)
            cfg = ExItConfig(
                mols_per_round=self.exit_mols,
                beam_width=8,
                branch_k=12,
                steps=5,
                mol_batch=64,
                update_steps_per_round=6,
            )
            rng = np.random.default_rng(99)
            r_data, c_stats = collect_exit_round(
                model, cache, train_frame, seed_pool, cfg, device, rng
            )
            u_stats = run_exit_update_epoch(
                model, opt, r_data, cache, train_frame, None, cfg, device, rng
            )
            exit_vram_gb = torch.cuda.max_memory_allocated(device) / 1024**3
            exit_report = {
                "collect_stats": c_stats,
                "update_stats": u_stats,
                "eta_5000_mols_collect_min": round(
                    c_stats["sec_per_mol"] * 5000.0 / 60.0, 2
                ),
                "eta_600_update_steps_min": round(
                    u_stats.get("elapsed_sec", 0.0) * 100.0 / 60.0, 2
                ),
                "exit_peak_vram_gb": round(exit_vram_gb, 3),
            }

        report = {
            "params_total": n_total,
            "params_trainable": n_train,
            "scorer_parity_max_err": parity_err,
            "sft_losses": [round(x, 4) for x in losses],
            "sft_ms_per_step": round(sft_ms, 2),
            "sft_eta_9000_steps_min": round(sft_ms * 9000.0 / 60000.0, 2),
            "sft_peak_vram_gb": round(sft_peak_vram_gb, 3),
            "sft_missing_grads": missing_grads,
            "exit_profile": exit_report,
            "peak_rss_gb": round(_rss_gb(), 2),
        }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


class FitSFT(BaseModel):
    model_config = describe(
        "Train v4 multi-target SFT policy (within-formula + cross-formula + real-seed MITM + value)."
    )
    cache: Path = Field(default=DEFAULT_CACHE)
    scorer_ckpt: Path = Field(default=DEFAULT_SCORER_CKPT)
    run_dir: Path = Field(default=Path("outputs/training/cleavage-rl-sft-v5"))
    max_steps: int = Field(default=9000, ge=50)
    val_every: int = Field(default=1500, ge=50)
    lr: float = Field(default=3e-4, gt=0)
    scorer_lr: float = Field(default=3e-5, gt=0)
    warmup_steps: int = Field(default=300, ge=10)
    weight_decay: float = Field(default=0.01, ge=0)
    workers: int = Field(default=6, ge=0, le=8)
    unfreeze_scorer: bool = Field(default=False)
    unfreeze_after: int = Field(default=0, ge=0)
    use_fp: bool = Field(default=True)
    fp_dropout: float = Field(default=0.30, ge=0.0, le=1.0)
    mitm_prob: float = Field(default=0.22, ge=0.0, le=0.8)
    xform_prob: float = Field(default=0.22, ge=0.0, le=0.8)
    init_ckpt: Path | None = Field(default=None)
    curriculum_steps: str = Field(default="0:1,1200:2,3000:4,5500:6")
    seed: int = Field(default=42)

    def _depth_for_step(self, step: int, schedule: list[tuple[int, int]]) -> int:
        d = schedule[0][1]
        for s_thr, depth in schedule:
            if step >= s_thr:
                d = depth
        return d

    def cli_cmd(self) -> None:
        _configure_runtime()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = torch.device("cuda")
        self.run_dir.mkdir(parents=True, exist_ok=True)

        want_unfreeze_now = self.unfreeze_scorer and self.unfreeze_after == 0
        if self.init_ckpt is not None:
            model, scorer_path, _ = _load_rl_checkpoint(
                self.init_ckpt,
                device,
                freeze_scorer=not want_unfreeze_now,
                scorer_override=self.scorer_ckpt,
                allow_new_v6=True,
            )
        else:
            scorer_path = self.scorer_ckpt
            scorer, _ = load_pointwise_v7(scorer_path, device=device)
            model = CleavageRLModel(
                scorer, freeze_scorer=not want_unfreeze_now
            ).to(device)
        if want_unfreeze_now:
            model.set_scorer_graph_trainable(True)

        def head_lr_mult(st: int) -> float:
            if st < self.warmup_steps:
                return float(st + 1) / float(self.warmup_steps)
            prog = float(st - self.warmup_steps) / float(
                max(1, self.max_steps - self.warmup_steps)
            )
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        def scorer_lr_mult(st: int) -> float:
            if st < self.unfreeze_after:
                return 0.0
            warm = max(1, min(300, self.warmup_steps))
            if st < self.unfreeze_after + warm:
                return float(st - self.unfreeze_after + 1) / float(warm)
            prog = float(st - self.unfreeze_after - warm) / float(
                max(1, self.max_steps - self.unfreeze_after - warm)
            )
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        base_head_params = [
            p
            for n, p in model.named_parameters()
            if not n.startswith("scorer.")
            and p.requires_grad
            and not (self.init_ckpt is not None and n.startswith(_V6_NEW_PREFIXES))
        ]
        new_v6_params = [
            p
            for n, p in model.named_parameters()
            if not n.startswith("scorer.")
            and p.requires_grad
            and self.init_ckpt is not None
            and n.startswith(_V6_NEW_PREFIXES)
        ]
        param_groups: list[dict] = [
            {"params": base_head_params, "lr": self.lr, "initial_lr": self.lr}
        ]
        lr_lambdas = [head_lr_mult]
        if new_v6_params:
            v6_lr = self.lr * 3.0
            param_groups.append(
                {"params": new_v6_params, "lr": v6_lr, "initial_lr": v6_lr}
            )
            lr_lambdas.append(head_lr_mult)
        if want_unfreeze_now:
            scorer_params = [
                p
                for n, p in model.named_parameters()
                if n.startswith("scorer.") and p.requires_grad
            ]
            param_groups.append(
                {
                    "params": scorer_params,
                    "lr": self.scorer_lr,
                    "initial_lr": self.scorer_lr,
                }
            )
            lr_lambdas.append(scorer_lr_mult)
            opt = torch.optim.AdamW(param_groups, weight_decay=self.weight_decay)
        else:
            opt = torch.optim.AdamW(
                param_groups, weight_decay=self.weight_decay, fused=True
            )
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambdas)
        curriculum = [
            (int(p.split(":")[0]), int(p.split(":")[1]))
            for p in self.curriculum_steps.split(",")
            if p.strip()
        ]
        curriculum.sort()

        cache = CompactRLCache(self.cache)
        val_frame = pl.read_parquet(self.cache / "val_items.parquet")
        excl = _val_bench_overlap_idxs(cache, val_frame)
        tasks_t1b = build_suite_tasks(
            cache, val_frame, "tier1b", mode="real", max_items=128, use_fp=self.use_fp, exclude_item_idxs=excl
        )
        tasks_t2d4 = build_suite_tasks(
            cache, val_frame, "tier2_d4", mode="real", max_items=112, use_fp=self.use_fp, exclude_item_idxs=excl
        )
        tasks_t3 = build_suite_tasks(
            cache, val_frame, "tier3", mode="real", max_items=128, use_fp=self.use_fp, exclude_item_idxs=excl
        )
        tasks_xf1 = build_suite_tasks(
            cache, val_frame, "xform_d1", mode="real", max_items=100, use_fp=self.use_fp, exclude_item_idxs=excl
        )
        tasks_xf2 = build_suite_tasks(
            cache, val_frame, "xform_d2", mode="real", max_items=100, use_fp=self.use_fp, exclude_item_idxs=excl
        )

        log_path = self.run_dir / "metrics.jsonl"
        best_metric = -1.0
        cur_depth = -1
        loader = None
        loader_iter = None
        epoch_i = 0
        unfrozen_done = want_unfreeze_now
        t_start = time.perf_counter()
        running_loss: list[float] = []
        running_bc: list[float] = []
        running_val: list[float] = []
        running_ex: list[float] = []

        for step in range(1, self.max_steps + 1):
            if (
                self.unfreeze_scorer
                and not unfrozen_done
                and self.unfreeze_after > 0
                and step > self.unfreeze_after
            ):
                model.set_scorer_graph_trainable(True)
                scorer_params = [
                    p
                    for n, p in model.named_parameters()
                    if n.startswith("scorer.") and p.requires_grad
                ]
                opt.add_param_group(
                    {
                        "params": scorer_params,
                        "lr": self.scorer_lr,
                        "initial_lr": self.scorer_lr,
                        "weight_decay": self.weight_decay,
                    }
                )
                sched = torch.optim.lr_scheduler.LambdaLR(
                    opt, [head_lr_mult, scorer_lr_mult], last_epoch=step - 1
                )
                unfrozen_done = True
                print(
                    f"[step={step}] Unfroze scorer graph/cleavage layers at lr={self.scorer_lr:.1e}",
                    flush=True,
                )

            want_depth = self._depth_for_step(step - 1, curriculum)
            if want_depth != cur_depth or loader_iter is None:
                if loader_iter is not None:
                    loader_iter = None
                    loader = None
                    gc.collect()
                cur_depth = want_depth
                ds = RLSFTDataset(
                    self.cache,
                    split="train",
                    max_depth=cur_depth,
                    tier0_prob=0.08,
                    tier1a_prob=0.20,
                    rival_neg_prob=0.06,
                    xform_neg_prob=0.06,
                    xform_prob=self.xform_prob,
                    mitm_prob=self.mitm_prob,
                    fp_dropout=self.fp_dropout,
                    use_fp=self.use_fp,
                )
                sampler = WidthBucketSFTBatchSampler(
                    ds.atoms,
                    ds.weight,
                    steps_per_epoch=self.val_every,
                    seed=self.seed + epoch_i * 97,
                )
                loader = DataLoader(
                    ds,
                    batch_sampler=sampler,
                    num_workers=self.workers,
                    collate_fn=collate_sft_batch,
                    pin_memory=True,
                    persistent_workers=self.workers > 0,
                    prefetch_factor=4 if self.workers > 0 else None,
                    multiprocessing_context="spawn" if self.workers > 0 else None,
                )
                loader_iter = iter(loader)
                epoch_i += 1
            try:
                batch_cpu = next(loader_iter)
            except StopIteration:
                sampler.set_epoch(epoch_i)
                epoch_i += 1
                loader_iter = iter(loader)
                batch_cpu = next(loader_iter)

            batch = move_batch_to_device(batch_cpu, device)
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sc = model.encode_spectra(batch["spectra_batch"])
                out = model.forward_trunk(sc, batch)
                res = model.compute_sft_loss(out, batch)
                loss = res["loss"]
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                opt.step()
            sched.step()

            running_loss.append(float(loss.item()))
            running_bc.append(float(res["bc_loss"].item()))
            running_val.append(float(res["val_loss"].item()))
            running_ex.append(float(res["exact_loss"].item()))

            if step % 100 == 0:
                elapsed = time.perf_counter() - t_start
                ms_step = elapsed / step * 1000.0
                eta_min = (self.max_steps - step) * ms_step / 60000.0
                print(
                    f"step={step}/{self.max_steps} d={cur_depth} "
                    f"loss={np.mean(running_loss):.4f} bc={np.mean(running_bc):.4f} "
                    f"val={np.mean(running_val):.4f} ex={np.mean(running_ex):.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} ms={ms_step:.1f} eta={eta_min:.1f}m",
                    flush=True,
                )
                running_loss.clear()
                running_bc.clear()
                running_val.clear()
                running_ex.clear()

            if step % self.val_every == 0 or step == self.max_steps:
                v_real = evaluate_sft_val(
                    model, self.cache, device, mode="real", max_depth=2, use_fp=self.use_fp
                )
                v_swap = evaluate_sft_val(
                    model, self.cache, device, mode="swapped", max_depth=2, use_fp=self.use_fp
                )
                s_t1b = run_policy_beam_search(
                    model, tasks_t1b, device, beam_width=6, branch_k=10, steps=3, motif_table=cache.motif_table
                )
                s_t2d4 = run_policy_beam_search(
                    model, tasks_t2d4, device, beam_width=6, branch_k=10, steps=4, motif_table=cache.motif_table
                )
                s_t3 = run_policy_beam_search(
                    model, tasks_t3, device, beam_width=6, branch_k=10, steps=3, motif_table=cache.motif_table
                )
                s_xf1 = run_policy_beam_search(
                    model, tasks_xf1, device, beam_width=6, branch_k=10, steps=3, motif_table=cache.motif_table
                )
                s_xf2 = run_policy_beam_search(
                    model, tasks_xf2, device, beam_width=6, branch_k=10, steps=4, motif_table=cache.motif_table
                )
                rec = {
                    "step": step,
                    "depth": cur_depth,
                    "val_real": v_real,
                    "val_swapped": v_swap,
                    "search_tier1b": s_t1b,
                    "search_tier2_d4": s_t2d4,
                    "search_tier3": s_t3,
                    "search_xform_d1": s_xf1,
                    "search_xform_d2": s_xf2,
                    "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                    "rss_gb": round(_rss_gb(), 2),
                }
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[VAL step={step}] top1={v_real['edit_top1']:.3f} (in={v_real['within_top1']:.3f} xf={v_real['xform_top1']:.3f}) "
                    f"swap={v_swap['edit_top1']:.3f} ex_auc={v_real['exact_auroc']:.3f} | "
                    f"t1b={s_t1b['hit1']:.3f}/{s_t1b['any_hit']:.3f} "
                    f"d4={s_t2d4['hit1']:.3f}/{s_t2d4['any_hit']:.3f} "
                    f"t3={s_t3['hit1']:.3f}/{s_t3['any_hit']:.3f} "
                    f"xf1={s_xf1['hit1']:.3f}/{s_xf1['any_hit']:.3f} "
                    f"xf2={s_xf2['hit1']:.3f}/{s_xf2['any_hit']:.3f}",
                    flush=True,
                )
                score_gate = (
                    s_t1b["hit1"]
                    + 0.5 * s_t1b["any_hit"]
                    + s_t2d4["hit1"]
                    + 0.5 * s_t2d4["any_hit"]
                    + 1.5 * s_t3["hit1"]
                    + s_t3["any_hit"]
                    + s_xf1["hit1"]
                    + 0.5 * s_xf1["any_hit"]
                    + 1.5 * s_xf2["hit1"]
                    + s_xf2["any_hit"]
                )
                if score_gate > best_metric:
                    best_metric = score_gate
                    _save_rl_checkpoint(
                        self.run_dir / "cleavage-rl-sft.pt",
                        model,
                        scorer_path,
                        {"step": step, "best_gate": best_metric, "val": rec},
                    )
        _save_rl_checkpoint(
            self.run_dir / "cleavage-rl-sft-last.pt",
            model,
            scorer_path,
            {"step": self.max_steps},
        )
        del loader_iter, loader, opt, sched, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        best_model, _, _ = _load_rl_checkpoint(
            self.run_dir / "cleavage-rl-sft.pt", device
        )
        paired_tasks = load_paired_500_eval_tasks(cache, val_frame, use_fp=self.use_fp)
        p500_rep, p500_vecs = eval_paired_500(best_model, paired_tasks, cache, device)
        (self.run_dir / "paired_500_eval.json").write_text(
            json.dumps({"report": p500_rep, "vectors": p500_vecs}, indent=2) + "\n"
        )
        print("[SFT PAIRED 500]", json.dumps(p500_rep), flush=True)


class FitExIt(BaseModel):
    model_config = describe(
        "Scaled Iterative Beam-Search Distillation (ExIt) + reachability value + listwise exact_head."
    )
    cache: Path = Field(default=DEFAULT_CACHE)
    init_ckpt: Path = Field(...)
    scorer_ckpt: Path | None = Field(default=None)
    run_dir: Path = Field(default=Path("outputs/training/cleavage-rl-exit-v5"))
    rounds: int = Field(default=3, ge=1)
    start_round: int = Field(default=1, ge=1)
    mols_per_round: int = Field(default=4000, ge=64)
    update_steps_per_round: int = Field(default=350, ge=20)
    lr: float = Field(default=2.5e-5, gt=0)
    beam_width: int = Field(default=8, ge=2)
    branch_k: int = Field(default=10, ge=4)
    steps: int = Field(default=6, ge=2)
    mol_batch: int = Field(default=256, ge=8)
    chunk_size: int = Field(default=512, ge=32)
    workers: int = Field(default=4, ge=0, le=8)
    use_fp: bool = Field(default=True)
    seed: int = Field(default=202)

    def cli_cmd(self) -> None:
        _configure_runtime()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = torch.device("cuda")
        self.run_dir.mkdir(parents=True, exist_ok=True)

        model, scorer_path, _ = _load_rl_checkpoint(
            self.init_ckpt,
            device,
            freeze_scorer=True,
            scorer_override=self.scorer_ckpt,
        )
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=self.lr,
            weight_decay=0.01,
            fused=True,
        )
        cache = CompactRLCache(self.cache)
        train_frame = pl.read_parquet(self.cache / "train_items.parquet")
        val_frame = pl.read_parquet(self.cache / "val_items.parquet")
        seed_pool = RealSeedPool(self.cache)
        rng = np.random.default_rng(self.seed)

        sft_ds = RLSFTDataset(
            self.cache,
            split="train",
            max_depth=6,
            tier0_prob=0.08,
            tier1a_prob=0.20,
            rival_neg_prob=0.06,
            xform_neg_prob=0.06,
            xform_prob=0.22,
            mitm_prob=0.22,
            use_fp=self.use_fp,
        )
        sft_sampler = WidthBucketSFTBatchSampler(
            sft_ds.atoms,
            sft_ds.weight,
            steps_per_epoch=self.update_steps_per_round,
            seed=self.seed + 7,
        )
        sft_loader = DataLoader(
            sft_ds,
            batch_sampler=sft_sampler,
            num_workers=self.workers,
            collate_fn=collate_sft_batch,
            pin_memory=True,
            persistent_workers=self.workers > 0,
            multiprocessing_context="spawn" if self.workers > 0 else None,
        )

        paired_tasks = load_paired_500_eval_tasks(cache, val_frame, use_fp=self.use_fp)
        r0_rep, base_vecs = eval_paired_500(model, paired_tasks, cache, device)
        print("[ExIt R0 init]", json.dumps(r0_rep), flush=True)

        best_score = (
            0.5 * r0_rep["hit1_z"] + 0.5 * r0_rep["hit25"] + r0_rep["any_hit"]
        )
        best_vecs = base_vecs
        _save_rl_checkpoint(
            self.run_dir / "cleavage-rl-exit.pt",
            model,
            scorer_path,
            {"round": self.start_round - 1, "score": best_score, "eval": r0_rep},
        )
        log_path = self.run_dir / "exit_metrics.jsonl"
        with log_path.open("a") as f:
            f.write(
                json.dumps({"round": self.start_round - 1, "eval": r0_rep}) + "\n"
            )

        prev_vecs = base_vecs
        used_items: set[int] = set()
        replay = ExItRoundData()
        total_rounds = self.start_round + self.rounds - 1
        for rd in range(self.start_round, total_rounds + 1):
            cur_lr = self.lr * (
                0.25
                + 0.75
                * 0.5
                * (1.0 + math.cos(math.pi * (rd - 1) / max(1, total_rounds)))
            )
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            cfg = ExItConfig(
                mols_per_round=self.mols_per_round,
                beam_width=self.beam_width,
                branch_k=self.branch_k,
                steps=self.steps,
                mol_batch=self.mol_batch,
                chunk_size=self.chunk_size,
                update_steps_per_round=self.update_steps_per_round,
                use_fp=self.use_fp,
            )
            r_data, c_stats = collect_exit_round(
                model,
                cache,
                train_frame,
                seed_pool,
                cfg,
                device,
                rng,
                used_items=used_items,
            )
            print(f"[ExIt R{rd} collect]", json.dumps(c_stats), flush=True)
            replay.distill_steps.extend(r_data.distill_steps)
            replay.neg_value_states.extend(r_data.neg_value_states)
            replay.archive_groups.extend(r_data.archive_groups)
            if len(replay.distill_steps) > 20000:
                replay.distill_steps = replay.distill_steps[-20000:]
            if len(replay.neg_value_states) > 30000:
                replay.neg_value_states = replay.neg_value_states[-30000:]
            if len(replay.archive_groups) > 12000:
                replay.archive_groups = replay.archive_groups[-12000:]

            sft_sampler.set_epoch(rd)
            u_stats = run_exit_update_epoch(
                model, opt, replay, cache, train_frame, sft_loader, cfg, device, rng
            )
            print(f"[ExIt R{rd} update]", json.dumps(u_stats), flush=True)

            ev_rep, cur_vecs = eval_paired_500(
                model, paired_tasks, cache, device, prev_vectors=prev_vecs
            )
            w0 = sum(
                1 for a, b in zip(base_vecs["hit1"], cur_vecs["hit1"], strict=True) if b > a
            )
            l0 = sum(
                1 for a, b in zip(base_vecs["hit1"], cur_vecs["hit1"], strict=True) if b < a
            )
            wa0 = sum(
                1 for a, b in zip(base_vecs["any"], cur_vecs["any"], strict=True) if b > a
            )
            la0 = sum(
                1 for a, b in zip(base_vecs["any"], cur_vecs["any"], strict=True) if b < a
            )
            ev_rep["paired_vs_r0"] = {
                "hit1_wins": w0,
                "hit1_losses": l0,
                "hit1_net": w0 - l0,
                "any_wins": wa0,
                "any_losses": la0,
                "any_net": wa0 - la0,
            }
            print(f"[ExIt R{rd} eval]", json.dumps(ev_rep), flush=True)

            _save_rl_checkpoint(
                self.run_dir / f"cleavage-rl-exit-r{rd}.pt",
                model,
                scorer_path,
                {"round": rd, "collect": c_stats, "update": u_stats, "eval": ev_rep},
            )
            cur_score = (
                0.5 * ev_rep["hit1_z"] + 0.5 * ev_rep["hit25"] + ev_rep["any_hit"]
            )
            if cur_score > best_score:
                best_score = cur_score
                best_vecs = cur_vecs
                _save_rl_checkpoint(
                    self.run_dir / "cleavage-rl-exit.pt",
                    model,
                    scorer_path,
                    {
                        "round": rd,
                        "score": best_score,
                        "collect": c_stats,
                        "update": u_stats,
                        "eval": ev_rep,
                    },
                )
            prev_vecs = cur_vecs
            with log_path.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "round": rd,
                            "lr": cur_lr,
                            "collect": c_stats,
                            "update": u_stats,
                            "eval": ev_rep,
                            "rss_gb": round(_rss_gb(), 2),
                        }
                    )
                    + "\n"
                )
        (self.run_dir / "best_paired_500_vecs.json").write_text(
            json.dumps(best_vecs) + "\n"
        )


class FitReranker(BaseModel):
    model_config = describe(
        "Calibrate Stage-2 orthogonal reranker strictly on disjoint val[128:] archives."
    )
    cache: Path = Field(default=DEFAULT_CACHE)
    ckpt: Path = Field(...)
    scorer_ckpt: Path | None = Field(default=None)
    output: Path = Field(
        default=Path("outputs/experiments/cleavage-rl/reranker-stage2-v2.json")
    )
    suites: str = Field(default="tier1b,tier3,xform_d2")
    exclude_first: int = Field(default=128, ge=0)
    beam_width: int = Field(default=8, ge=1)
    branch_k: int = Field(default=12, ge=1)
    steps: int = Field(default=4, ge=1)
    min_sw: int = Field(default=2, ge=0)
    min_hyp: int = Field(default=0, ge=0)
    min_unit: int = Field(default=2, ge=0)
    min_ws: int = Field(default=2, ge=0)
    min_xf: int = Field(default=4, ge=0)
    diverse_sim: float = Field(default=0.90, ge=0.0, le=1.0)
    diverse_pen: float = Field(default=1.5, ge=0.0)
    use_fp: bool = Field(default=True)
    use_specflux: bool = Field(default=True)
    specflux_ckpt: Path = Field(default=DEFAULT_SPECFLUX_CKPT)
    use_crv2: bool = Field(default=True)
    crv2_ckpt: Path = Field(default=DEFAULT_CRV2_CKPT)
    l2: float = Field(default=0.25, ge=0.0)
    seed: int = Field(default=42)

    def cli_cmd(self) -> None:
        _configure_runtime()
        t0 = time.perf_counter()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, scorer_path, _ = _load_rl_checkpoint(
            self.ckpt, device, scorer_override=self.scorer_ckpt
        )
        model.eval()
        sf_predictor = (
            load_specflux_predictor(self.specflux_ckpt, device)
            if self.use_specflux
            else None
        )
        cr_model = _load_crv2(self.crv2_ckpt, device) if self.use_crv2 else None
        cache = CompactRLCache(self.cache)
        val_frame = pl.read_parquet(self.cache / "val_items.parquet")

        bench_ov = _val_bench_overlap_idxs(cache, val_frame)
        eval_ids = set(bench_ov)
        if self.exclude_first > 0:
            for sname in (
                "tier1a",
                "tier1b",
                "tier2_d1",
                "tier2_d2",
                "tier2_d4",
                "tier3",
                "xform_d1",
                "xform_d2",
            ):
                kept = [row for row in cache.load_suite(sname) if int(row[0]) not in bench_ov]
                for row in kept[: self.exclude_first]:
                    eval_ids.add(int(row[0]))

        tasks = []
        for sname in [s.strip() for s in self.suites.split(",") if s.strip()]:
            tasks.extend(
                build_suite_tasks(
                    cache,
                    val_frame,
                    sname,
                    mode="real",
                    use_fp=self.use_fp,
                    start_idx=self.exclude_first,
                    exclude_item_idxs=eval_ids,
                )
            )
        summary, archives = run_policy_beam_search(
            model,
            tasks,
            device,
            beam_width=self.beam_width,
            branch_k=self.branch_k,
            steps=self.steps,
            motif_table=cache.motif_table,
            min_sw=self.min_sw,
            min_hyp=self.min_hyp,
            min_unit=self.min_unit,
            min_ws=self.min_ws,
            min_xf=self.min_xf,
            diverse_sim=self.diverse_sim,
            diverse_pen=self.diverse_pen,
            return_archives=True,
        )
        mats: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        s1_scores: list[np.ndarray] = []
        for task, arch in zip(tasks, archives, strict=True):
            s1 = sorted(arch.values(), key=lambda c: c.stage1, reverse=True)
            plaus = filter_plausible_top(s1)
            top = plaus[:25]
            sf_q = (
                spectra_dict_to_specflux_queries(task.spectra)
                if sf_predictor is not None
                else None
            )
            sf_raw = score_top_specflux(sf_predictor, top, sf_q)
            cr_raw = score_top_crv2(cr_model, top, task.spectra, device)
            x = build_stage2_features(
                top,
                sf_raw=sf_raw,
                cr_raw=cr_raw,
                has_fp=self.use_fp,
                has_motif=True,
            )
            mk = np.array(
                [
                    is_exact_match(c.state, task.truth_tauts, task.truth_metric_key)
                    for c in top
                ],
                dtype=bool,
            )
            mats.append(x)
            masks.append(mk)
            s1_scores.append(np.array([c.stage1 for c in top], dtype=np.float64))

        report = fit_stage2_weights(
            mats,
            masks,
            s1_scores,
            group_ids=[t.item_idx for t in tasks],
            l2=self.l2,
            n_folds=5,
            seed=self.seed,
        )
        report["ckpt"] = str(self.ckpt)
        report["scorer_ckpt"] = str(scorer_path)
        report["suites"] = self.suites
        report["exclude_first"] = self.exclude_first
        report["use_specflux"] = self.use_specflux
        report["use_crv2"] = self.use_crv2
        report["search_summary"] = summary
        report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        report["peak_rss_gb"] = round(_rss_gb(), 2)
        save_reranker_config(self.output, report)
        print(json.dumps(report, indent=2), flush=True)


class EvalSearch(BaseModel):
    model_config = describe(
        "Evaluate saved CleavageRL policy in batched beam search across suites."
    )
    cache: Path = Field(default=DEFAULT_CACHE)
    ckpt: Path = Field(...)
    scorer_ckpt: Path | None = Field(default=None)
    output: Path = Field(...)
    suites: str = Field(
        default="tier1a,tier1b,tier2_d1,tier2_d2,tier2_d4,tier3,xform_d1,xform_d2"
    )
    modes: str = Field(default="real,swapped,blind")
    max_items: int = Field(default=128, ge=8)
    beam_width: int = Field(default=8, ge=1)
    branch_k: int = Field(default=12, ge=1)
    steps: int = Field(default=4, ge=1)
    min_sw: int = Field(default=2, ge=0)
    min_hyp: int = Field(default=0, ge=0)
    min_unit: int = Field(default=2, ge=0)
    min_ws: int = Field(default=2, ge=0)
    min_xf: int = Field(default=4, ge=0)
    diverse_sim: float = Field(default=0.90, ge=0.0, le=1.0)
    diverse_pen: float = Field(default=1.5, ge=0.0)
    use_fp: bool = Field(default=True)
    use_crv2: bool = Field(default=False)
    crv2_ckpt: Path = Field(default=DEFAULT_CRV2_CKPT)
    use_specflux: bool = Field(default=False)
    specflux_ckpt: Path = Field(default=DEFAULT_SPECFLUX_CKPT)
    rerank_weights: Path | None = Field(default=None)

    def cli_cmd(self) -> None:
        _configure_runtime()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, scorer_path, meta = _load_rl_checkpoint(
            self.ckpt, device, scorer_override=self.scorer_ckpt
        )
        model.eval()
        cr_model = _load_crv2(self.crv2_ckpt, device) if self.use_crv2 else None
        sf_predictor = (
            load_specflux_predictor(self.specflux_ckpt, device)
            if self.use_specflux
            else None
        )
        rr_weights, rr_floors = (
            load_reranker_config(self.rerank_weights)
            if self.rerank_weights is not None
            else (None, None)
        )
        cache = CompactRLCache(self.cache)
        val_frame = pl.read_parquet(self.cache / "val_items.parquet")
        excl = _val_bench_overlap_idxs(cache, val_frame)
        report: dict = {
            "ckpt": str(self.ckpt),
            "scorer_ckpt": str(scorer_path),
            "meta": meta,
            "beam_width": self.beam_width,
            "branch_k": self.branch_k,
            "steps": self.steps,
            "results": {},
        }
        mode_list = [m.strip() for m in self.modes.split(",") if m.strip()]
        for sname in [s.strip() for s in self.suites.split(",") if s.strip()]:
            for mode in mode_list:
                limit = self.max_items if mode == "real" else min(64, self.max_items)
                tasks = build_suite_tasks(
                    cache,
                    val_frame,
                    sname,
                    mode=mode,
                    max_items=limit,
                    use_fp=self.use_fp,
                    exclude_item_idxs=excl,
                )
                res = run_policy_beam_search(
                    model,
                    tasks,
                    device,
                    beam_width=self.beam_width,
                    branch_k=self.branch_k,
                    steps=self.steps,
                    motif_table=None if mode == "blind" else cache.motif_table,
                    w_motif=0.0 if mode == "blind" else 2.0,
                    min_sw=self.min_sw,
                    min_hyp=self.min_hyp,
                    min_unit=self.min_unit,
                    min_ws=self.min_ws,
                    min_xf=self.min_xf,
                    diverse_sim=self.diverse_sim,
                    diverse_pen=self.diverse_pen,
                    cr_model=None if mode == "blind" else cr_model,
                    sf_predictor=None if mode == "blind" else sf_predictor,
                    rerank_weights=None if mode == "blind" else rr_weights,
                    rerank_floors=None if mode == "blind" else rr_floors,
                )
                report["results"][f"{sname}_{mode}"] = res
                print(f"[{sname} {mode}]", json.dumps(res), flush=True)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved {self.output}", flush=True)


class EvalBench133(BaseModel):
    model_config = describe(
        "Evaluate CleavageRL on leak-free bench133 Class-3 natural products."
    )
    cache: Path = Field(default=DEFAULT_CACHE)
    ckpt: Path = Field(...)
    scorer_ckpt: Path | None = Field(default=None)
    output: Path = Field(...)
    max_db_seeds: int = Field(default=8, ge=1)
    max_dec_seeds: int = Field(default=8, ge=0)
    max_analog_seeds: int = Field(default=64, ge=0)
    beam_width: int = Field(default=12, ge=1)
    analog_beam_width: int = Field(default=12, ge=0)
    branch_k: int = Field(default=14, ge=1)
    steps: int = Field(default=6, ge=1)
    w_fp: float = Field(default=0.15, ge=0.0)
    w_motif: float = Field(default=2.0, ge=0.0)
    w_exact: float = Field(default=0.25, ge=0.0)
    min_sw: int = Field(default=2, ge=0)
    min_hyp: int = Field(default=0, ge=0)
    min_unit: int = Field(default=2, ge=0)
    min_ws: int = Field(default=2, ge=0)
    min_xf: int = Field(default=4, ge=0)
    diverse_sim: float = Field(default=0.90, ge=0.0, le=1.0)
    diverse_pen: float = Field(default=1.5, ge=0.0)
    gumbel_temp: float = Field(default=0.0, ge=0.0)
    include_pf1: bool = Field(default=True)
    misses_only: bool = Field(default=False)
    use_crv2: bool = Field(default=True)
    crv2_ckpt: Path = Field(default=DEFAULT_CRV2_CKPT)
    cr_w: float = Field(default=0.6, ge=0.0)
    use_specflux: bool = Field(default=False)
    specflux_ckpt: Path = Field(default=DEFAULT_SPECFLUX_CKPT)
    rerank_weights: Path | None = Field(default=None)
    limit: int = Field(default=0, ge=0)
    seed: int = Field(default=42)

    def cli_cmd(self) -> None:
        _configure_runtime()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, scorer_path, meta = _load_rl_checkpoint(
            self.ckpt, device, scorer_override=self.scorer_ckpt
        )
        model.eval()
        cr_model = _load_crv2(self.crv2_ckpt, device) if self.use_crv2 else None
        sf_predictor = (
            load_specflux_predictor(self.specflux_ckpt, device)
            if self.use_specflux
            else None
        )
        rr_weights, rr_floors = (
            load_reranker_config(self.rerank_weights)
            if self.rerank_weights is not None
            else (None, None)
        )
        cache = CompactRLCache(self.cache)
        t_load = time.perf_counter()
        tasks = load_bench133_tasks(
            max_db_seeds=self.max_db_seeds,
            max_dec_seeds=self.max_dec_seeds,
            max_analog_seeds=self.max_analog_seeds,
            include_pf1=self.include_pf1,
            misses_only=self.misses_only,
            limit=self.limit,
        )
        load_s = round(time.perf_counter() - t_load, 2)
        n_seeds = [len(t.seed_states) for t in tasks]
        print(
            f"[bench133] loaded n={len(tasks)} (misses={sum(t.is_base_miss for t in tasks)}, "
            f"pf0_ok={sum(t.pf0_matches_truth for t in tasks)}, "
            f"mean_seeds={float(np.mean(n_seeds)):.1f}) in {load_s}s",
            flush=True,
        )
        res = run_bench133_search(
            model,
            tasks,
            device,
            motif_table=cache.motif_table,
            beam_width=self.beam_width,
            analog_beam_width=self.analog_beam_width,
            branch_k=self.branch_k,
            steps=self.steps,
            w_fp=self.w_fp,
            w_motif=self.w_motif,
            w_exact=self.w_exact,
            min_sw=self.min_sw,
            min_hyp=self.min_hyp,
            min_unit=self.min_unit,
            min_ws=self.min_ws,
            min_xf=self.min_xf,
            diverse_sim=self.diverse_sim,
            diverse_pen=self.diverse_pen,
            gumbel_temp=self.gumbel_temp,
            cr_model=cr_model,
            cr_w=self.cr_w,
            sf_predictor=sf_predictor,
            rerank_weights=rr_weights,
            rerank_floors=rr_floors,
            seed=self.seed,
        )
        report = {
            "ckpt": str(self.ckpt),
            "scorer_ckpt": str(scorer_path),
            "meta": meta,
            "load_s": load_s,
            "mean_seeds": round(float(np.mean(n_seeds)), 2),
            "results": res,
            "peak_rss_gb": round(_rss_gb(), 2),
        }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(report, indent=2) + "\n")
        for k, v in res.items():
            a = v["all"]
            m = v["misses_67"]
            print(
                f"[{k}] ALL({a['n']}): hit1={a['hit1']}/{a['n']}({a['hit1_rate']:.3f}) "
                f"hit8={a['hit8']} hit25={a['hit25']} any={a['any_hit']}({a['any_rate']:.3f}) "
                f"s0={a['step0_hits']} | "
                f"MISSES({m['n']}): hit1={m['hit1']} hit8={m['hit8']} hit25={m['hit25']} any={m['any_hit']} | "
                f"evals={v['mean_evals']} s/mol={v['sec_per_mol']}",
                flush=True,
            )
        print(f"Saved {self.output}", flush=True)


class MineNegatives(BaseModel):
    model_config = describe(
        "Mine plausible high-scoring failed CleavageRL search states on train molecules."
    )
    cache: Path = Field(default=DEFAULT_CACHE)
    data: Path = Field(default=DEFAULT_DATA_V2)
    ckpt: Path = Field(...)
    output: Path = Field(
        default=Path("outputs/experiments/cleavage-rl/mined-negatives-v2.parquet")
    )
    n_mols: int = Field(default=16000, ge=16)
    beam_width: int = Field(default=6, ge=1)
    branch_k: int = Field(default=10, ge=1)
    steps: int = Field(default=4, ge=1)
    mol_batch: int = Field(default=192, ge=4)
    max_keep: int = Field(default=10, ge=1)
    seed: int = Field(default=42)

    def cli_cmd(self) -> None:
        _configure_runtime()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _, _ = _load_rl_checkpoint(self.ckpt, device)
        model.eval()
        cache = CompactRLCache(self.cache)
        train_frame = pl.read_parquet(self.cache / "train_items.parquet")
        excl = {
            str(k)[:14]
            for k in pl.read_parquet(self.data / EXCLUDED_FILE)["key"].to_list()
        }
        df, stats = mine_rl_hard_negatives(
            model,
            cache,
            train_frame,
            excl,
            device,
            n_mols=self.n_mols,
            beam_width=self.beam_width,
            branch_k=self.branch_k,
            steps=self.steps,
            mol_batch=self.mol_batch,
            max_keep=self.max_keep,
            seed=self.seed,
        )
        self.output.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(self.output)
        stats["output"] = str(self.output)
        stats["peak_rss_gb"] = round(_rss_gb(), 2)
        (self.output.with_suffix(".json")).write_text(
            json.dumps(stats, indent=2) + "\n"
        )
        print(json.dumps(stats, indent=2), flush=True)


class RefreshVerifier(BaseModel):
    model_config = describe(
        "Offline Verifier Refresh: fine-tune copy of v7-full on data-v2 + mined RL hard negatives."
    )
    scorer_ckpt: Path = Field(default=DEFAULT_SCORER_CKPT)
    policy_ckpt: Path = Field(...)
    data: Path = Field(default=DEFAULT_DATA_V2)
    cache: Path = Field(default=DEFAULT_CACHE)
    mined: Path = Field(
        default=Path("outputs/experiments/cleavage-rl/mined-negatives-v2.parquet")
    )
    run_dir: Path = Field(
        default=Path("outputs/training/cleavage-contrastive-v7-rl-v2")
    )
    max_steps: int = Field(default=2500, ge=20)
    val_every: int = Field(default=500, ge=10)
    accumulate: int = Field(default=2, ge=1)
    head_lr: float = Field(default=6e-5, gt=0)
    graph_lr: float = Field(default=1.5e-5, gt=0)
    rl_neg_slots: int = Field(default=4, ge=1, le=8)
    rl_share: float = Field(default=0.55, ge=0.0, le=1.0)
    workers: int = Field(default=6, ge=0, le=10)
    seed: int = Field(default=42)

    def cli_cmd(self) -> None:
        _configure_runtime()
        summary = run_verifier_refresh(
            scorer_ckpt=self.scorer_ckpt,
            policy_ckpt=self.policy_ckpt,
            data_dir=self.data,
            cache_dir=self.cache,
            mined_path=self.mined,
            run_dir=self.run_dir,
            max_steps=self.max_steps,
            val_every=self.val_every,
            accumulate=self.accumulate,
            head_lr=self.head_lr,
            graph_lr=self.graph_lr,
            rl_neg_slots=self.rl_neg_slots,
            rl_share=self.rl_share,
            workers=self.workers,
            seed=self.seed,
            load_policy_fn=_load_rl_checkpoint,
        )
        summary["peak_rss_gb"] = round(_rss_gb(), 2)
        print(json.dumps(summary, indent=2), flush=True)


class Replay4Bench(BaseModel):
    model_config = describe(
        "Run leak-free 4-bench v4 CleavageRL unified & additive calibrated-guard replay."
    )
    cache: Path = Field(default=DEFAULT_CACHE)
    ckpt: Path | None = Field(default=None)
    scorer_ckpt: Path | None = Field(default=None)
    output: Path = Field(
        default=Path("outputs/experiments/cleavage-rl/replay4b-v4-cache.json")
    )
    benches: str = Field(
        default="bench57_c3,bench57_c2,bench_main_450,bench_ead_153"
    )
    rerank_weights: Path = Field(default=DEFAULT_RERANK_WEIGHTS)
    specflux_dir: Path = Field(default=DEFAULT_SPECFLUX_DIR)
    crv2_dir: Path = Field(default=DEFAULT_CRV2_DIR)
    e180_path: Path = Field(default=DEFAULT_E180_PATH)
    ref_dir: Path = Field(default=DEFAULT_REF_DIR)
    lib_tau: float = Field(default=0.825)
    max_s98_seeds: int = Field(default=8, ge=1)
    max_ref_seeds: int = Field(default=8, ge=0)
    max_analog_seeds: int = Field(default=8, ge=0)
    include_pf1: bool = Field(default=True)
    beam_width: int = Field(default=12, ge=1)
    branch_k: int = Field(default=14, ge=1)
    steps: int = Field(default=6, ge=1)
    min_sw: int = Field(default=2, ge=0)
    min_hyp: int = Field(default=0, ge=0)
    min_unit: int = Field(default=2, ge=0)
    min_ws: int = Field(default=2, ge=0)
    min_xf: int = Field(default=4, ge=0)
    diverse_sim: float = Field(default=0.90, ge=0.0, le=1.0)
    diverse_pen: float = Field(default=1.5, ge=0.0)
    pass1_budget: int = Field(default=40, ge=4)
    pass2_k: int = Field(default=16, ge=4)
    eval_only: bool = Field(default=False)

    def cli_cmd(self) -> None:
        _configure_runtime()
        if self.eval_only:
            if not self.output.exists():
                raise FileNotFoundError(f"missing replay cache: {self.output}")
            payload = json.loads(self.output.read_text())
        else:
            if self.ckpt is None:
                raise ValueError("--ckpt is required unless --eval-only is set")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            cache = CompactRLCache(self.cache)
            b_list = tuple(b.strip() for b in self.benches.split(",") if b.strip())
            payload = build_4bench_replay_cache(
                rl_ckpt=self.ckpt,
                motif_table=cache.motif_table,
                device=device,
                load_rl_fn=_load_rl_checkpoint,
                output_path=self.output,
                benches=b_list,
                scorer_override=self.scorer_ckpt,
                rerank_weights_path=self.rerank_weights,
                specflux_dir=self.specflux_dir,
                crv2_dir=self.crv2_dir,
                e180_path=self.e180_path,
                ref_dir=self.ref_dir,
                lib_tau=self.lib_tau,
                max_s98_seeds=self.max_s98_seeds,
                max_ref_seeds=self.max_ref_seeds,
                max_analog_seeds=self.max_analog_seeds,
                include_pf1=self.include_pf1,
                beam_width=self.beam_width,
                branch_k=self.branch_k,
                steps=self.steps,
                min_sw=self.min_sw,
                min_hyp=self.min_hyp,
                min_unit=self.min_unit,
                min_ws=self.min_ws,
                min_xf=self.min_xf,
                diverse_sim=self.diverse_sim,
                diverse_pen=self.diverse_pen,
                pass1_budget=self.pass1_budget,
                pass2_k=self.pass2_k,
            )

        kc: dict = {}
        loaded: dict = {}
        summary_out: dict = {
            "meta": payload.get("meta", {}),
            "guards": {},
            "policies": {},
        }

        base_policies = [
            (
                "E-309_baseline",
                {
                    "use_rl": False,
                    "pc_field": None,
                    "pc_rel_min": None,
                    "pc_rank_w": 0.0,
                },
            ),
            (
                "E-310_v7_5f_baseline",
                {
                    "use_rl": False,
                    "pc_field": "pc5_rel",
                    "pc_rel_min": -1.25,
                    "pc_rank_w": 0.25,
                },
            ),
        ]
        for pname, kw in base_policies:
            res = evaluate_replay_policy(
                payload, pname, key_cache=kc, loaded_benches=loaded, **kw
            )
            summary_out["policies"][pname] = res["benches"]
            parts = [
                f"{bn}: h25={bd['hit25']}/{bd['n']} mrr={bd['mrr']:.6f} "
                f"(ss={bd['ss_hits']}/{bd['ss_fires']} r1ff={bd['all_r1_ffs']})"
                for bn, bd in res["benches"].items()
            ]
            print(f"[{pname}] " + " | ".join(parts), flush=True)

        guard_c2me = fit_calibrated_guard(
            payload,
            calib_benches=("bench57_c2", "bench_main_450", "bench_ead_153"),
        )
        c3_b = payload["benches"].get("bench57_c3", {})
        c3_mids = set(c3_b.get("open_ids", ()))
        c3_gkeys = set(c3_b.get("mol_group_keys", {}).values())
        guard_disjoint = fit_calibrated_guard(
            payload,
            calib_benches=("bench_main_450", "bench_ead_153"),
            exclude_mids=c3_mids,
            exclude_group_keys=c3_gkeys,
        )
        summary_out["guards"]["c2me"] = guard_c2me
        summary_out["guards"]["disjoint"] = guard_disjoint
        print(
            f"[CalGuard c2me] n={guard_c2me['n_samples']} pos={guard_c2me['n_pos']} "
            f"tau_r1={guard_c2me['tau_r1']} tau_r2={guard_c2me['tau_r2']}",
            flush=True,
        )
        print(
            f"[CalGuard disjoint] n={guard_disjoint['n_samples']} pos={guard_disjoint['n_pos']} "
            f"tau_r1={guard_disjoint['tau_r1']} tau_r2={guard_disjoint['tau_r2']}",
            flush=True,
        )

        for pname, gcfg, rmode in (
            ("Uni_RL_v4_CalGuard_c2me", guard_c2me, "unified_rl_only"),
            ("Uni_RL_v4_CalGuard_disjoint", guard_disjoint, "unified_rl_only"),
            ("Add_RL_v4_CalGuard_c2me", guard_c2me, "additive"),
            ("Add_RL_v4_CalGuard_disjoint", guard_disjoint, "additive"),
        ):
            res = evaluate_calibrated_guard(
                payload,
                gcfg,
                pname,
                rl_mode=rmode,
                key_cache=kc,
                loaded_benches=loaded,
            )
            summary_out["policies"][pname] = res["benches"]
            parts = [
                f"{bn}: h25={bd['hit25']}/{bd['n']} mrr={bd['mrr']:.6f} "
                f"(rl={bd['rl_hits']}/{bd['rl_fires']} ff={bd['rl_ffs']} r1ff={bd['all_r1_ffs']})"
                for bn, bd in res["benches"].items()
            ]
            print(f"[{pname}] " + " | ".join(parts), flush=True)

        sum_path = self.output.with_name(self.output.stem + "_summary.json")
        sum_path.write_text(json.dumps(summary_out, indent=2) + "\n")
        print(f"Saved {self.output} and {sum_path} (rss={_rss_gb():.2f}G)", flush=True)


class FitGuard(BaseModel):
    model_config = describe(
        "Build bench-disjoint val_c3_200 calibration cache, fit 3-seat OOF guard, and evaluate held-out on 4 benches."
    )
    cache: Path = Field(default=DEFAULT_CACHE)
    ckpt: Path = Field(...)
    replay_cache: Path = Field(
        default=Path("outputs/experiments/cleavage-rl/replay4b-v4-cache.json")
    )
    val_cache_out: Path = Field(
        default=Path("outputs/experiments/cleavage-rl/val-c3-200-guard-cache.json")
    )
    guard_out: Path = Field(
        default=Path("outputs/experiments/cleavage-rl/guard-v4.json")
    )
    rerank_weights: Path = Field(
        default=Path("outputs/experiments/cleavage-rl/reranker-stage2-v2.json")
    )
    n_mols: int = Field(default=200, ge=32)
    steps: int = Field(default=4, ge=2)
    pass2_k: int = Field(default=8, ge=4)
    l2: float = Field(default=3.0, ge=0.0)
    reuse_val_cache: bool = Field(default=False)

    def cli_cmd(self) -> None:
        _configure_runtime()
        if self.reuse_val_cache and self.val_cache_out.exists():
            val_payload = json.loads(self.val_cache_out.read_text())
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            val_payload = build_val_c3_guard_cache(
                cache_dir=self.cache,
                rl_ckpt=self.ckpt,
                device=device,
                load_rl_fn=_load_rl_checkpoint,
                output_path=self.val_cache_out,
                n_mols=self.n_mols,
                rerank_weights_path=self.rerank_weights,
                steps=self.steps,
                pass2_k=self.pass2_k,
            )
        replay_payload = json.loads(self.replay_cache.read_text())
        merged = {
            "meta": replay_payload.get("meta", {}),
            "benches": {
                **replay_payload["benches"],
                **val_payload["benches"],
            },
        }
        c3_b = replay_payload["benches"].get("bench57_c3", {})
        c3_mids = set(c3_b.get("open_ids", ()))
        c3_gkeys = set(c3_b.get("mol_group_keys", {}).values())
        guard = fit_calibrated_guard(
            merged,
            calib_benches=("val_c3_200", "bench_main_450", "bench_ead_153"),
            exclude_mids=c3_mids,
            exclude_group_keys=c3_gkeys,
            l2=self.l2,
        )
        self.guard_out.parent.mkdir(parents=True, exist_ok=True)
        self.guard_out.write_text(json.dumps(guard, indent=2) + "\n")
        r4_ms = guard.get("r4_ms", {})
        print(
            f"[Guard v4] n={guard['n_samples']} pos={guard['n_pos']} "
            f"tau_r1={guard['tau_r1']} tau_r2={guard['tau_r2']} tau_r3={guard['tau_r3']} "
            f"tau_r4={guard.get('tau_r4')} | r4_ms n={r4_ms.get('n_samples', 0)} "
            f"pos={r4_ms.get('n_pos', 0)} tau={r4_ms.get('tau', 0.99)}",
            flush=True,
        )
        w_pairs = [
            f"{k}={w:+.3f}"
            for k, w in zip(guard["feature_names"], guard["weights"], strict=True)
        ]
        print("[Guard weights] " + " ".join(w_pairs), flush=True)
        if r4_ms.get("weights"):
            w4_pairs = [
                f"{k}={w:+.3f}"
                for k, w in zip(r4_ms["feature_names"], r4_ms["weights"], strict=True)
            ]
            print("[Guard r4_ms weights] " + " ".join(w4_pairs), flush=True)

        kc: dict = {}
        loaded: dict = {}
        for pname, rmode, use_r4 in (
            ("Uni_RL_v4_HeldOutGuard_R13", "unified_rl_only", False),
            ("Add_RL_v4_HeldOutGuard_R13", "additive", False),
            ("Uni_RL_v4_HeldOutGuard_R14", "unified_rl_only", True),
            ("Add_RL_v4_HeldOutGuard_R14", "additive", True),
        ):
            res = evaluate_calibrated_guard(
                replay_payload,
                guard,
                pname,
                rl_mode=rmode,
                enable_r4=use_r4,
                key_cache=kc,
                loaded_benches=loaded,
            )
            parts = [
                f"{bn}: h1={bd['hit1']} h25={bd['hit25']}/{bd['n']} mrr={bd['mrr']:.6f} "
                f"(ss={bd['ss_hits']}/{bd['ss_fires']} rl={bd['rl_hits']}/{bd['rl_fires']} "
                f"r4={bd['rl_r4_hits']}/{bd['rl_r4_fires']}[a={bd['rl_r4a_hits']},b={bd['rl_r4b_hits']}] "
                f"ff={bd['rl_ffs']} r1ff={bd['all_r1_ffs']})"
                for bn, bd in res["benches"].items()
            ]
            print(f"[{pname}] " + " | ".join(parts), flush=True)


class TrainCleavageRLCLI(CLISettings):
    model_config = describe(
        "CleavageRL v4: spectrum-grounded SFT, ExIt distillation, and unified guarded search."
    )

    prepare: CliSubCommand[Prepare] = command(Prepare)
    harvest_mitm: CliSubCommand[HarvestMITM] = command(HarvestMITM)
    eval_baseline: CliSubCommand[EvalBaseline] = command(EvalBaseline)
    profile: CliSubCommand[Profile] = command(Profile)
    fit_sft: CliSubCommand[FitSFT] = command(FitSFT)
    fit_exit: CliSubCommand[FitExIt] = command(FitExIt)
    fit_reranker: CliSubCommand[FitReranker] = command(FitReranker)
    fit_guard: CliSubCommand[FitGuard] = command(FitGuard)
    eval_search: CliSubCommand[EvalSearch] = command(EvalSearch)
    eval_bench133: CliSubCommand[EvalBench133] = command(EvalBench133)
    replay_4bench: CliSubCommand[Replay4Bench] = command(Replay4Bench)
    mine_negatives: CliSubCommand[MineNegatives] = command(MineNegatives)
    refresh_verifier: CliSubCommand[RefreshVerifier] = command(RefreshVerifier)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(TrainCleavageRLCLI)
