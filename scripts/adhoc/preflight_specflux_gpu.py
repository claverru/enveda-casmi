import gc
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import CliApp
from torch.utils.data import DataLoader

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.specflux.data import (
    BucketedBundleSampler,
    Stage1BundleDataset,
    collate_stage1,
    load_channel_c_vocab,
    load_fold_training_bundles,
    split_val_bundles,
    width_scaled_batch_size,
)
from enveda_casmi.specflux.inference import SpecFluxPredictor
from enveda_casmi.specflux.model import SpecFluxConfig
from enveda_casmi.specflux.trainer import (
    SpecFluxLightningModule,
    SpecFluxTrainSettings,
)
from enveda_casmi.training.runs import configure_process
from scripts.pipeline.eval_specflux import (
    _eval_entries,
    evaluate_specflux_report,
    load_eval_suites,
    load_glacier_ref,
)


def _proc_tree_rss_gb(root_pid: int) -> tuple[float, int]:
    out = subprocess.check_output(["ps", "-eo", "pid,ppid,rss"], text=True)
    children: dict[int, list[int]] = {}
    rss_kb: dict[int, int] = {}
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) != 3:
            continue
        pid, ppid, rss = int(parts[0]), int(parts[1]), int(parts[2])
        rss_kb[pid] = rss
        children.setdefault(ppid, []).append(pid)
    seen = set()
    stack = [root_pid]
    total_kb = 0
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        total_kb += rss_kb.get(cur, 0)
        stack.extend(children.get(cur, []))
    return total_kb / (1024.0**2), len(seen)


def _mem_avail_swap_gb() -> tuple[float, float]:
    info: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            info[parts[0].rstrip(":")] = int(parts[1])
    avail = float(info.get("MemAvailable", 0)) / (1024.0**2)
    swap_used = float(info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / (1024.0**2)
    return avail, swap_used


def _move(batch: dict, device: torch.device) -> dict:
    return {
        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
        for k, v in batch.items()
    }


def _worst_width_batch(store, vocab_c, width: int, bs: int) -> dict:
    lo = 1 if width <= 16 else width - 7
    sorted_b = sorted(
        [b for b in store.bundles if lo <= int(b["num_atoms"]) <= width],
        key=lambda b: -int(b["num_atoms"]),
    )
    if not sorted_b:
        sorted_b = sorted(
            [b for b in store.bundles if int(b["num_atoms"]) <= width],
            key=lambda b: -int(b["num_atoms"]),
        )
    heavy = sorted_b[:bs]
    assert heavy, f"No bundles found for width={width}"
    ds = Stage1BundleDataset(store, vocab_c=vocab_c, dropout_rate=0.0, seed=42)
    idx_map = {id(b): i for i, b in enumerate(store.bundles)}
    items = [ds[idx_map[id(b)]] for b in heavy]
    while len(items) < bs:
        items.append(items[len(items) % len(heavy)])
    batch = collate_stage1(items)
    b_sz = batch["atoms"].shape[0]
    n_cur = batch["atoms"].shape[1]
    if n_cur < width:
        pad_n = width - n_cur
        batch["atoms"] = torch.nn.functional.pad(batch["atoms"], (0, pad_n), value=0)
        batch["charges"] = torch.nn.functional.pad(
            batch["charges"], (0, pad_n), value=2
        )
        batch["hydrogens"] = torch.nn.functional.pad(
            batch["hydrogens"], (0, pad_n), value=0
        )
        batch["atom_exact_masses"] = torch.nn.functional.pad(
            batch["atom_exact_masses"], (0, pad_n), value=0.0
        )
        batch["bonds"] = torch.nn.functional.pad(
            batch["bonds"], (0, pad_n, 0, pad_n), value=0
        )
        batch["atom_mask"] = torch.nn.functional.pad(
            batch["atom_mask"], (0, pad_n), value=False
        )
        batch["frag_members"] = torch.nn.functional.pad(
            batch["frag_members"], (0, pad_n), value=0.0
        )
    f_cur = batch["frag_mask"].shape[1]
    if f_cur < 520:
        pad_f = 520 - f_cur
        batch["frag_members"] = torch.nn.functional.pad(
            batch["frag_members"], (0, 0, 0, pad_f), value=0.0
        )
        batch["frag_cuts"] = torch.nn.functional.pad(
            batch["frag_cuts"], (0, 0, 0, 0, 0, pad_f), value=-1
        )
        batch["frag_scalars"] = torch.nn.functional.pad(
            batch["frag_scalars"], (0, 0, 0, pad_f), value=0.0
        )
        batch["frag_formula"] = torch.nn.functional.pad(
            batch["frag_formula"], (0, 0, 0, pad_f), value=0.0
        )
        batch["comp_formula"] = torch.nn.functional.pad(
            batch["comp_formula"], (0, 0, 0, pad_f), value=0.0
        )
        batch["frag_has_other"] = torch.nn.functional.pad(
            batch["frag_has_other"], (0, pad_f), value=0.0
        )
        batch["frag_mask"] = torch.nn.functional.pad(
            batch["frag_mask"], (0, pad_f), value=False
        )
    k_cur = batch["active_mask"].shape[1]
    if k_cur < 3072:
        pad_k = 3072 - k_cur
        max_p = int(batch["max_p"])
        batch["active_frag_idx"] = torch.nn.functional.pad(
            batch["active_frag_idx"], (0, pad_k), value=0
        )
        batch["active_nl_idx"] = torch.nn.functional.pad(
            batch["active_nl_idx"], (0, pad_k), value=0
        )
        batch["active_is_prec"] = torch.nn.functional.pad(
            batch["active_is_prec"], (0, pad_k), value=False
        )
        batch["active_mask"] = torch.nn.functional.pad(
            batch["active_mask"], (0, pad_k), value=False
        )
        batch["ab_scatter_idx"] = torch.nn.functional.pad(
            batch["ab_scatter_idx"], (0, 0, 0, 0, 0, pad_k), value=max_p
        )
        batch["ab_valid_mask"] = torch.nn.functional.pad(
            batch["ab_valid_mask"], (0, 0, 0, 0, 0, pad_k), value=False
        )
    s_cur = batch["spec_mask"].shape[1]
    if s_cur < 4:
        pad_s = 4 - s_cur
        e_cur = batch["ce_vals"].shape[2]
        o_cur = batch["obs_mz"].shape[2]
        batch["ce_vals"] = torch.nn.functional.pad(
            batch["ce_vals"], (0, 0, 0, pad_s), value=-1.0
        )
        batch["ce_mask"] = torch.nn.functional.pad(
            batch["ce_mask"], (0, 0, 0, pad_s), value=False
        )
        batch["spec_mask"] = torch.nn.functional.pad(
            batch["spec_mask"], (0, pad_s), value=False
        )
        batch["obs_mz"] = torch.nn.functional.pad(
            batch["obs_mz"], (0, 0, 0, pad_s), value=0.0
        )
        batch["obs_prob"] = torch.nn.functional.pad(
            batch["obs_prob"], (0, 0, 0, pad_s), value=0.0
        )
        batch["obs_mask"] = torch.nn.functional.pad(
            batch["obs_mask"], (0, 0, 0, pad_s), value=False
        )
        batch["prec_surv"] = torch.nn.functional.pad(
            batch["prec_surv"], (0, pad_s), value=0.0
        )
        batch["tau_m"] = torch.nn.functional.pad(batch["tau_m"], (0, pad_s), value=1.0)
        assert b_sz == bs and e_cur >= 1 and o_cur >= 1
    e_cur = batch["ce_vals"].shape[2]
    if e_cur < 5:
        pad_e = 5 - e_cur
        batch["ce_vals"] = torch.nn.functional.pad(
            batch["ce_vals"], (0, pad_e), value=40.0
        )
        batch["ce_mask"] = torch.nn.functional.pad(
            batch["ce_mask"], (0, pad_e), value=True
        )
    return batch


class PreflightSpecFluxCLI(CLISettings):
    model_config = describe(
        "Pre-flight RTX 3090 verification for SpecFlux: width=96 peak VRAM, 100-step Stage-1 profile + worker RSS + optimizer moments, and fp32 OOD+blend callback"
    )

    fold: int = Field(default=0, ge=0, le=4)
    data_root: Path = Field(default=Path("data"))
    outputs_root: Path = Field(default=Path("outputs"))
    prep_dir: Path = Field(default=Path("outputs/experiments/specflux-v2/prep-fold0"))
    graph_weights: Path = Field(
        default=Path("outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt")
    )
    glacier_ref: Path = Field(
        default=Path("outputs/experiments/specflux-v2/glacier_f0_ref.npz")
    )
    batch_size: int = Field(default=96, gt=0)
    workers: int = Field(default=6, ge=0)
    steps: int = Field(default=100, gt=20)
    grad_checkpointing: bool = Field(default=False)

    def cli_cmd(self) -> None:
        configure_process(4)
        assert torch.cuda.is_available(), "Requires CUDA"
        torch.cuda.set_per_process_memory_fraction(0.88, 0)
        device = torch.device("cuda:0")
        pid = os.getpid()

        vocab_c = load_channel_c_vocab(self.prep_dir / "vocab_c.npz")
        store = load_fold_training_bundles(
            self.fold, self.data_root, outputs_root=self.outputs_root
        )
        train_store, _ = split_val_bundles(store)

        model_cfg = SpecFluxConfig(
            graph_weights=self.graph_weights,
            vocab_c_size=max(1, vocab_c.total_vocab),
            grad_checkpointing=self.grad_checkpointing,
        )
        train_cfg = SpecFluxTrainSettings(
            model=model_cfg,
            stage=1,
            warmup_steps=50,
            total_steps=34_690,
            freeze_c_steps=20,
            precision="bf16-mixed",
        )
        mod = SpecFluxLightningModule(train_cfg, pretrained=True).to(device).train()
        mod.model.set_channel_c_vocab(vocab_c)
        opt = mod.configure_optimizers()["optimizer"]

        for w in (32, 48, 96):
            bs_w = width_scaled_batch_size(w, self.batch_size)
            w_cpu = _worst_width_batch(train_store, vocab_c, w, bs_w)
            w_gpu = _move(w_cpu, device)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            t_w = time.perf_counter()
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss_w, _ = mod.stage1_step(w_gpu, freeze_c=False)
                assert torch.isfinite(loss_w)
                loss_w.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
            torch.cuda.synchronize()
            vram_w = torch.cuda.max_memory_allocated(device) / (1024.0**3)
            print(
                f"[Preflight width={w}] bs={bs_w} F={w_cpu['frag_mask'].shape[1]} "
                f"K={w_cpu['active_mask'].shape[1]} C={w_cpu['c_valid_mask'].shape[1]} "
                f"S={w_cpu['spec_mask'].shape[1]} E={w_cpu['ce_vals'].shape[2]} | "
                f"3 steps in {time.perf_counter() - t_w:.2f}s | peak_vram={vram_w:.2f} GiB"
            )
            assert vram_w <= 20.0, f"width={w} peak VRAM {vram_w:.2f} > 20.0 GiB"
            del w_cpu, w_gpu
            torch.cuda.empty_cache()

        train_ds = Stage1BundleDataset(
            train_store, vocab_c=vocab_c, dropout_rate=0.15, seed=42
        )
        sampler = BucketedBundleSampler(
            train_store, batch_size=self.batch_size, epoch_bundles=250_000, seed=42
        )
        loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            num_workers=self.workers,
            collate_fn=collate_stage1,
            pin_memory=True,
            persistent_workers=self.workers > 0,
        )
        _avail0, swap0 = _mem_avail_swap_gb()
        torch.cuda.reset_peak_memory_stats(device)
        it = iter(loader)
        t_wait = 0.0
        step_times = []
        losses = []
        for step in range(self.steps):
            tw0 = time.perf_counter()
            b_cpu = next(it)
            tw1 = time.perf_counter()
            t_wait += tw1 - tw0
            b_gpu = _move(b_cpu, device)
            ts0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, m = mod.stage1_step(b_gpu, freeze_c=(step < 20))
            assert torch.isfinite(loss), f"Non-finite loss at step {step}"
            loss.backward()
            for n, p in mod.model.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad on {n}"
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            step_times.append(time.perf_counter() - ts0)
            losses.append(float(loss.detach()))
            if step in (19, 50, self.steps - 1):
                rss_gb, n_proc = _proc_tree_rss_gb(pid)
                avail_gb, swap_gb = _mem_avail_swap_gb()
                print(
                    f"  step={step + 1}/{self.steps} loss={losses[-1]:.4f} "
                    f"top100_mass={float(m['p_sqrt_top100_mass']):.3f} "
                    f"c_sqrt={float(m['c_sqrt_mass']):.4f} eff={float(m['eff_peaks']):.1f} | "
                    f"rss={rss_gb:.2f} GiB ({n_proc} procs) avail={avail_gb:.1f}G swap_delta={swap_gb - swap0:+.2f}G"
                )

        mean_total = (sum(step_times) + t_wait) / float(self.steps)
        it_per_s = 1.0 / max(mean_total, 1e-6)
        vram_100 = torch.cuda.max_memory_allocated(device) / (1024.0**3)
        rss_gb, n_proc = _proc_tree_rss_gb(pid)
        avail1, swap1 = _mem_avail_swap_gb()

        submodules = (
            "backbone",
            "frag_init",
            "frag_xattn",
            "frag_transformer",
            "channel_ab",
            "channel_c",
            "energy_enc",
        )
        moment_stats = {}
        for sub in submodules:
            m_obj = getattr(mod.model, sub)
            max_m = 0.0
            for p in m_obj.parameters():
                st = opt.state.get(p)
                if st and "exp_avg" in st:
                    max_m = max(max_m, float(st["exp_avg"].abs().max()))
            assert max_m > 0.0, f"Zero Adam exp_avg moment on {sub}"
            moment_stats[sub] = round(max_m, 6)
        lr_group_moments: dict[float, float] = {}
        for pg in opt.param_groups:
            lr_val = float(pg["lr"])
            m_val = 0.0
            for p in pg["params"]:
                st = opt.state.get(p)
                if st and "exp_avg" in st:
                    m_val = max(m_val, float(st["exp_avg"].abs().max()))
            lr_group_moments[lr_val] = max(lr_group_moments.get(lr_val, 0.0), m_val)
        assert len(lr_group_moments) == 3 and all(
            v > 0.0 for v in lr_group_moments.values()
        ), f"Unexpected LR group moments: {lr_group_moments}"
        named_p = dict(mod.model.named_parameters())
        for vec_name in ("cut_in_bias", "cut_out_bias"):
            st = opt.state.get(named_p[vec_name])
            assert st and "exp_avg" in st and (st["exp_avg"].abs() > 0.0).all(), (
                f"Zero element in exp_avg for {vec_name}"
            )
        for prefix in (
            "backbone.cond_node_mod",
            "backbone.cond_edge_mod",
            "backbone.cond_glob_mod",
            "channel_ab.nl_gate",
            "channel_ab.nl_comp_in",
            "channel_ab.nl_comp_out",
            "channel_ab.basis_proj",
            "channel_c.pre_query",
            "channel_c.c_formula_embedder",
            "channel_c.delta_head",
            "channel_c.basis_head",
            "energy_enc.missing_mlp",
            "energy_enc.ab_weights",
            "energy_enc.ab_film",
            "energy_enc.ab_head",
            "energy_enc.c_weights",
        ):
            m_val = max(
                float(opt.state[p]["exp_avg"].abs().max())
                for n, p in named_p.items()
                if n.startswith(prefix) and p in opt.state and "exp_avg" in opt.state[p]
            )
            assert m_val > 0.0, f"Zero Adam exp_avg moment on {prefix}"

        del loader, it
        gc.collect()
        torch.cuda.empty_cache()

        mod.eval()
        predictor = SpecFluxPredictor(
            [mod.model], [vocab_c], device=device, use_fp16=False
        )
        suites, ead_suites = load_eval_suites(
            self.data_root,
            self.fold,
            Path(
                "outputs/experiments/forward-models/glacier-finetune-all-adducts-tail/held_out.parquet"
            ),
            Path("outputs/experiments/one-model-ranker/external/e180-replay-roles"),
            include_ead=True,
        )
        glacier_ref_data = load_glacier_ref(self.glacier_ref)
        t_ood0 = time.perf_counter()
        avail_before_ood, _ = _mem_avail_swap_gb()
        report = evaluate_specflux_report(
            predictor,
            suites,
            ead_suites=ead_suites,
            batch_size=64,
            entry_chunk_size=120,
            swapped=False,
            check_batch_invariance=False,
            glacier_ref_data=glacier_ref_data,
        )
        dt_ood = time.perf_counter() - t_ood0
        avail_after_ood, _ = _mem_avail_swap_gb()

        probe = suites["reframe_timstof"][:8]
        torch.set_float32_matmul_precision("highest")
        r1 = _eval_entries(predictor, probe, 1, activation="CID", cand_cache=None)
        r64 = _eval_entries(predictor, probe, 64, activation="CID", cand_cache=None)
        inv_diff = max(
            float(np.max(np.abs(rs - as_)))
            for (_, rc), (_, ac) in zip(r1, r64, strict=True)
            for (_, rs, _), (_, as_, _) in zip(rc, ac, strict=True)
        )
        assert inv_diff <= 1e-4, f"Batch invariance failed: {inv_diff}"

        steps_10ep = len(sampler) * 10
        eta_min = (steps_10ep / max(it_per_s, 1e-6) + 5.0 * dt_ood) / 60.0
        print(
            f"[Preflight Summary] {it_per_s:.2f} it/s | loader_wait={t_wait:.2f}s/{self.steps}st | "
            f"vram_100={vram_100:.2f} GiB | rss={rss_gb:.2f} GiB | availRAM={avail1:.1f}G | "
            f"OOD_cb={dt_ood:.1f}s (ram_delta={avail_before_ood - avail_after_ood:+.2f}G) | "
            f"batch_inv={inv_diff:.2e} | moments={moment_stats} | "
            f"10-epoch ETA={eta_min:.1f} min ({steps_10ep:,} steps + 5 OOD evals)"
        )
        with tempfile.TemporaryDirectory() as td:
            assert Path(td).exists()
        assert avail1 >= 20.0, f"Low avail RAM after 100 steps: {avail1:.2f} GiB"
        assert swap1 - swap0 < 1.0, f"Swap grew by {swap1 - swap0:.2f} GiB"
        assert report["gl_ent_sqrt/ood/glacier_score"] >= 0.0


if __name__ == "__main__":
    CliApp.run(PreflightSpecFluxCLI)
