import time
from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import CliApp
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

import enveda_casmi.modeling.graph as modeling_graph
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.specflux.chemistry import (
    ChannelCVocab,
)
from enveda_casmi.specflux.data import (
    BucketedBundleSampler,
    Stage1BundleDataset,
    Stage2BucketedSampler,
    _bundle_item_dict,
    banned_keys_for_fold,
    collate_stage1,
    collate_stage2,
    load_fold_training_bundles,
    mine_channel_c_vocab,
    width_scaled_batch_size,
)
from enveda_casmi.specflux.inference import SpecFluxPredictor
from enveda_casmi.specflux.losses import stage1_loss, stage2_loss
from enveda_casmi.specflux.model import SpecFluxConfig, SpecFluxModel
from enveda_casmi.specflux.scoring import resolve_batch_energies, score_candidate_bundle
from enveda_casmi.specflux.trainer import _compute_gt_c_hit
from enveda_casmi.training.runs import configure_process


def _move_batch(batch: dict, device: torch.device) -> dict:
    return {
        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
        for k, v in batch.items()
    }


def _pick_bucket_bundles(bundles: list[dict], width: int, count: int) -> list[dict]:
    lo = 1 if width <= 16 else width - 7
    exact = [b for b in bundles if lo <= int(b["num_atoms"]) <= width]
    if not exact:
        exact = sorted(bundles, key=lambda b: abs(int(b["num_atoms"]) - width))[:count]
    out = []
    for i in range(count):
        out.append(exact[i % len(exact)])
    return out


def _sync_ms(ev0: torch.cuda.Event, ev1: torch.cuda.Event) -> float:
    return float(ev0.elapsed_time(ev1))


def _profile_stage1_bucket(
    model: SpecFluxModel,
    opt: torch.optim.Optimizer,
    batch_cpu: dict,
    width: int,
    grad_checkpointing: bool,
    device: torch.device,
) -> dict:
    model.train()
    model.config = model.config.model_copy(
        update={"grad_checkpointing": grad_checkpointing}
    )
    model.backbone.grad_checkpointing = grad_checkpointing

    batch = _move_batch(batch_cpu, device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    n_warm = 2
    n_iter = 5
    timings = {
        k: []
        for k in (
            "backbone",
            "cond_upper",
            "frag_init_xattn",
            "frag_transformer",
            "heads_ab_c",
            "evaluate_energies",
            "stage1_loss",
            "backward_opt",
            "total",
        )
    }

    for it in range(n_warm + n_iter):
        opt.zero_grad(set_to_none=True)
        e_tot0 = torch.cuda.Event(enable_timing=True)
        e_bb0 = torch.cuda.Event(enable_timing=True)
        e_cf0 = torch.cuda.Event(enable_timing=True)
        e_sp0 = torch.cuda.Event(enable_timing=True)
        e_ft0 = torch.cuda.Event(enable_timing=True)
        e_hd0 = torch.cuda.Event(enable_timing=True)
        e_ev0 = torch.cuda.Event(enable_timing=True)
        e_ls0 = torch.cuda.Event(enable_timing=True)
        e_bw0 = torch.cuda.Event(enable_timing=True)
        e_end = torch.cuda.Event(enable_timing=True)

        e_tot0.record()
        ce_vals, ce_weights = resolve_batch_energies(
            batch["ce_vals"],
            batch["ce_mask"],
            batch["activation_id"],
            has_missing_ce=batch.get("has_missing_ce"),
            use_missing_token=True,
        )
        gt_c_hit = _compute_gt_c_hit(
            batch["bin_mz"],
            batch["c_scatter_idx"],
            batch["c_valid_mask"],
            batch["obs_mz"],
            batch["obs_mask"],
            batch["spec_mask"],
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e_bb0.record()
            globals_l, nodes_l, edges_l = model.encode_candidates(
                batch["atoms"],
                batch["charges"],
                batch["bonds"],
                batch["hydrogens"],
                batch["atom_exact_masses"],
                batch["atom_mask"],
            )
            e_cf0.record()
            _, nodes, edges, alpha, h_charge, g_cf, cond = (
                model.backbone.encode_conditioned(
                    globals_l,
                    nodes_l,
                    edges_l,
                    batch["adduct_id"],
                    batch["activation_id"],
                    batch["instrument_id"],
                    batch["atom_mask"],
                )
            )
            e_sp0.record()
            frag_states = model.frag_init(
                nodes,
                alpha,
                edges,
                g_cf,
                batch["frag_members"],
                batch["frag_cuts"],
                batch["frag_scalars"],
                batch["frag_formula"],
                batch["comp_formula"],
                batch["frag_has_other"],
                batch["atom_mask"],
                batch["frag_mask"],
            )
            dual_mask = model._build_dual_mask(
                batch["frag_members"],
                batch["frag_cuts"],
                batch["atom_mask"],
                g_cf.dtype,
            )
            for layer in model.frag_xattn:
                if grad_checkpointing:
                    frag_states = checkpoint(
                        layer,
                        frag_states,
                        nodes,
                        dual_mask,
                        batch["frag_mask"],
                        use_reentrant=False,
                    )
                else:
                    frag_states = layer(
                        frag_states, nodes, dual_mask, batch["frag_mask"]
                    )
            e_ft0.record()
            for layer in model.frag_transformer:
                if grad_checkpointing:
                    frag_states = checkpoint(
                        layer, frag_states, batch["frag_mask"], use_reentrant=False
                    )
                else:
                    frag_states = layer(frag_states, batch["frag_mask"])
            e_hd0.record()
            ab_params = model.channel_ab(
                frag_states,
                g_cf,
                cond,
                batch["active_frag_idx"],
                batch["active_nl_idx"],
                batch["active_mask"],
            )
            c_params = model.channel_c(
                nodes,
                batch["atom_mask"],
                g_cf,
                h_charge,
                cond,
                batch["c_vocab_idx"],
                batch["c_scatter_idx"],
                batch["c_valid_mask"],
                batch["eff_parent_formula"],
                batch["parent_has_other"],
                gt_c_hit=gt_c_hit,
            )
            e_ev0.record()
            preds = model.evaluate_energies(
                ab_params, c_params, batch, ce_vals, ce_weights, use_channel_c=True
            )
            e_ls0.record()
            loss, _ = stage1_loss(preds, batch, c_mass_weight=0.02, gt_c_hit=gt_c_hit)
        e_bw0.record()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        e_end.record()
        torch.cuda.synchronize()
        assert torch.isfinite(loss), f"Non-finite loss at N={width}"

        if it >= n_warm:
            timings["backbone"].append(_sync_ms(e_bb0, e_cf0))
            timings["cond_upper"].append(_sync_ms(e_cf0, e_sp0))
            timings["frag_init_xattn"].append(_sync_ms(e_sp0, e_ft0))
            timings["frag_transformer"].append(_sync_ms(e_ft0, e_hd0))
            timings["heads_ab_c"].append(_sync_ms(e_hd0, e_ev0))
            timings["evaluate_energies"].append(_sync_ms(e_ev0, e_ls0))
            timings["stage1_loss"].append(_sync_ms(e_ls0, e_bw0))
            timings["backward_opt"].append(_sync_ms(e_bw0, e_end))
            timings["total"].append(_sync_ms(e_tot0, e_end))

    bs = int(batch["atoms"].shape[0])
    total_ms = float(np.mean(timings["total"]))
    out = {k: round(float(np.mean(v)), 2) for k, v in timings.items()}
    out["bs"] = bs
    out["width"] = int(batch["atoms"].shape[1])
    out["bundles_per_s"] = round(bs * 1000.0 / max(total_ms, 1e-6), 1)
    out["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
    return out


def _profile_stage2_bucket(
    model: SpecFluxModel,
    opt: torch.optim.Optimizer,
    stage2_cpu: dict,
    device: torch.device,
) -> dict:
    model.train()
    model.config = model.config.model_copy(update={"grad_checkpointing": True})
    model.backbone.grad_checkpointing = True
    tau = torch.tensor(0.15, device=device)

    batch = _move_batch(stage2_cpu, device)
    batch["graph_batch"] = _move_batch(stage2_cpu["graph_batch"], device)
    gb = batch["graph_batch"]
    owner = batch["cand_owner"]
    slot = batch["cand_slot"]
    q_count, k_max = batch["cand_valid"].shape

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for it in range(5):
        opt.zero_grad(set_to_none=True)
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ce_vals_b = batch["ce_vals"][owner]
            ce_mask_b = batch["ce_mask"][owner]
            obs_mz_b = batch["obs_mz"][owner]
            obs_prob_b = batch["obs_prob"][owner]
            obs_mask_b = batch["obs_mask"][owner]
            prec_surv_b = batch["prec_surv"][owner]
            spec_mask_b = batch["spec_mask"][owner]
            precursor_mz_b = batch["precursor_mz"][owner]
            resolved_ce, resolved_w = resolve_batch_energies(
                ce_vals_b,
                ce_mask_b,
                gb["activation_id"],
                has_missing_ce=batch.get("has_missing_ce"),
                use_missing_token=True,
            )
            gt_c_hit_b = _compute_gt_c_hit(
                gb["bin_mz"],
                gb["c_scatter_idx"],
                gb["c_valid_mask"],
                obs_mz_b,
                obs_mask_b,
                spec_mask_b,
            )
            preds = model(
                gb,
                resolved_ce,
                resolved_w,
                freeze_channel_c=False,
                gt_c_hit=None,
            )
            flat_scores = score_candidate_bundle(
                preds,
                gb["bin_mz"],
                gb["bin_valid"],
                obs_mz_b,
                obs_prob_b,
                obs_mask_b,
                prec_surv_b,
                ce_vals_b,
                ce_mask_b,
                spec_mask_b,
                precursor_mz=precursor_mz_b,
                has_multi_ce=batch.get("has_multi_ce"),
            )
            score_grid = torch.full(
                (q_count, k_max), -1e4, dtype=torch.float32, device=device
            )
            score_grid[owner, slot] = flat_scores
            truth_mask = slot == 0
            truth_preds = {
                k: v[truth_mask]
                for k, v in preds.items()
                if torch.is_tensor(v) and v.shape[0] == len(truth_mask)
            }
            truth_gb = {
                "bin_mz": gb["bin_mz"][truth_mask],
                "bin_valid": gb["bin_valid"][truth_mask],
                "c_valid_mask": gb["c_valid_mask"][truth_mask],
                "obs_mz": batch["obs_mz"],
                "obs_prob": batch["obs_prob"],
                "obs_mask": batch["obs_mask"],
                "precursor_mz": batch["precursor_mz"],
                "tau_m": batch["tau_m"],
                "spec_mask": batch["spec_mask"],
                "prec_surv": batch["prec_surv"],
                "ce_vals": batch["ce_vals"],
                "ce_mask": batch["ce_mask"],
            }
            t_s1, _ = stage1_loss(
                truth_preds,
                truth_gb,
                c_mass_weight=0.02,
                gt_c_hit=gt_c_hit_b[truth_mask],
                c_top_k=model.config.c_top_k,
            )
            loss, _ = stage2_loss(score_grid, batch["cand_valid"], tau, t_s1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        t1.record()
        torch.cuda.synchronize()
        assert torch.isfinite(loss)
        if it >= 2:
            times.append(_sync_ms(t0, t1))

    mean_ms = float(np.mean(times))
    return {
        "queries": q_count,
        "graphs": int(gb["atoms"].shape[0]),
        "width": int(gb["atoms"].shape[1]),
        "ms_step": round(mean_ms, 2),
        "queries_per_s": round(q_count * 1000.0 / max(mean_ms, 1e-6), 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
    }


def _profile_inference(
    model: SpecFluxModel,
    vocab_c: ChannelCVocab,
    bundles: list[dict],
    store,
    device: torch.device,
) -> None:
    small_large = sorted(bundles, key=lambda b: -int(b["num_atoms"]))[:128]
    mid = bundles[:: max(1, len(bundles) // 384)][:384]
    mol_bundles = (small_large + mid)[:512]
    smis = [b["smiles"] for b in mol_bundles]

    pred_fp16 = SpecFluxPredictor([model], [vocab_c], device=device, use_fp16=True)
    pred_fp32 = SpecFluxPredictor([model], [vocab_c], device=device, use_fp16=False)

    orig_fused = modeling_graph.fused_edge_attn
    fused_calls = [0]

    def counted_fused(*args, **kwargs):
        fused_calls[0] += 1
        return orig_fused(*args, **kwargs)

    modeling_graph.fused_edge_attn = counted_fused
    try:
        parsed = pred_fp16.parse_unique_smiles(smis)
        graphs = [p[1] for p in parsed["parsed"]]
        _ = pred_fp16.encode_unique_molecules(graphs[:64], batch_size=64)
        for bs in (64, 128):
            fused_calls[0] = 0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            cache16 = pred_fp16.encode_unique_molecules(graphs, batch_size=bs)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            vram = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"Infer encode fp16 bs={bs}: {len(graphs)} mols in {dt:.3f}s "
                f"({dt * 1000 / max(len(graphs), 1):.2f} ms/mol) | "
                f"vram={vram:.2f} GB | fused_edge_attn calls={fused_calls[0]}"
            )
            assert fused_calls[0] >= 4, "Expected Triton fused_edge_attn under fp16"

        cache32 = pred_fp32.encode_unique_molecules(graphs[:64], batch_size=64)
        mg_diffs = [
            float((a[0].float() - b[0].float()).abs().max())
            for a, b in zip(cache16[0][:64], cache32[0], strict=True)
        ]
        assert all(np.isfinite(mg_diffs)), "Non-finite fp16 encode outputs"

        q_bundles = bundles[:20]
        cands = [b["smiles"] for b in bundles[:25]]
        t_q0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        all_z = []
        for qb in q_bundles:
            queries = []
            for sp in qb["spectra"]:
                pm, pi = store.get_spectrum_peaks(
                    sp["source"], sp["row"], sp.get("peak_shift", 0.0)
                )
                queries.append(
                    {
                        "mzs": pm,
                        "intensities": pi,
                        "ce_steps": sp["ce_steps"],
                        "adduct": (
                            "[M+H]+",
                            "[M+NH4]+",
                            "[M-H2O+H]+",
                            "[M-2H2O+H]+",
                            "[M+Na]+",
                            "[M+K]+",
                            "[M-H]-",
                            "[M-H2O-H]-",
                            "[M+CH2O2-H]-",
                            "[M+Cl]-",
                        )[qb["adduct_id"]],
                        "activation": ("CID", "EAD")[qb["activation_id"]],
                        "instrument": ("Orbitrap", "timsTOF", "Unknown")[
                            qb["instrument_id"]
                        ],
                        "timstof": qb["instrument_id"] == 1,
                        "precursor_mz": sp["precursor_mz"],
                    }
                )
            _, zs = pred_fp16.score_smiles_against_queries(
                cands, queries, batch_size=32
            )
            assert np.all(np.isfinite(zs))
            all_z.append(zs)
        torch.cuda.synchronize()
        dt_q = time.perf_counter() - t_q0
        vram_q = torch.cuda.max_memory_allocated(device) / (1024**3)
        print(
            f"Infer score fp16 (20 x 25-cand queries): {dt_q:.3f}s "
            f"({20.0 / max(dt_q, 1e-6):.1f} queries/s) | vram={vram_q:.2f} GB | "
            f"fp16_vs_fp32_max_diff={max(mg_diffs):.4f}"
        )
    finally:
        modeling_graph.fused_edge_attn = orig_fused


class ProfileSpecFluxGPUCLI(CLISettings):
    model_config = describe(
        "GPU profiler for SpecFlux v2 Stage 1, Stage 2, DataLoader throughput, and fp16 inference on RTX 3090"
    )

    data_root: Path = Field(default=Path("data"), description="Data root")
    outputs_root: Path = Field(default=Path("outputs"), description="Outputs root")
    graph_weights: Path = Field(
        default=Path(
            "outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt"
        ),
        description="GraphEncoder checkpoint",
    )
    skip_dataloader: bool = Field(
        default=False, description="Skip DataLoader worker sweep"
    )
    skip_no_ckpt: bool = Field(
        default=False, description="Skip grad_checkpointing=False Stage-1 comparison"
    )

    def cli_cmd(self) -> None:
        configure_process(4)
        assert torch.cuda.is_available(), "GPU profiler requires CUDA"
        device = torch.device("cuda:0")
        print(
            f"Device: {torch.cuda.get_device_name(device)} | "
            f"VRAM={torch.cuda.get_device_properties(device).total_memory / (1024**3):.2f} GB"
        )

        banned = banned_keys_for_fold(0, self.data_root, outputs_root=self.outputs_root)
        store = load_fold_training_bundles(
            0,
            self.data_root,
            max_raw_rows=100_000,
            outputs_root=self.outputs_root,
            banned=banned,
        )
        vocab_c = mine_channel_c_vocab(
            0,
            self.data_root,
            max_spectra=1500,
            seed=42,
            outputs_root=self.outputs_root,
            banned=banned,
        )
        cfg = SpecFluxConfig(
            graph_weights=self.graph_weights,
            vocab_c_size=max(1, vocab_c.total_vocab),
            grad_checkpointing=True,
        )
        model = SpecFluxModel(cfg, pretrained=True).to(device)
        model.set_channel_c_vocab(vocab_c)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)

        print("\n=== Stage 1 Bucket Profile (bf16-mixed, grad_checkpointing=True) ===")
        for w in (32, 48, 64, 80, 96):
            bs = width_scaled_batch_size(w, 96)
            picked = _pick_bucket_bundles(store.bundles, w, bs)
            items = [
                _bundle_item_dict(store, b, b["instrument_id"], False, vocab_c)
                for b in picked
            ]
            b_cpu = collate_stage1(items)
            res = _profile_stage1_bucket(model, opt, b_cpu, w, True, device)
            print(f"S1 N={w} ckpt=True : {res}")

        if not self.skip_no_ckpt:
            print(
                "\n=== Stage 1 Bucket Profile (bf16-mixed, grad_checkpointing=False) ==="
            )
            for w in (32, 48, 64, 80, 96):
                bs = width_scaled_batch_size(w, 96)
                picked = _pick_bucket_bundles(store.bundles, w, bs)
                items = [
                    _bundle_item_dict(store, b, b["instrument_id"], False, vocab_c)
                    for b in picked
                ]
                b_cpu = collate_stage1(items)
                try:
                    res = _profile_stage1_bucket(model, opt, b_cpu, w, False, device)
                    print(f"S1 N={w} ckpt=False: {res}")
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"S1 N={w} ckpt=False: OOM at bs={bs}")

        print("\n=== Stage 2 Bucket Profile (bf16-mixed, K=9 candidates/query) ===")
        for w in (32, 48, 64, 80, 96):
            qb = Stage2BucketedSampler._queries_for_width(w, 16)
            picked = _pick_bucket_bundles(store.bundles, w, qb)
            s2_items = []
            for b in picked:
                truth_item = _bundle_item_dict(
                    store, b, b["instrument_id"], False, vocab_c
                )
                cands = [
                    {
                        "graph": truth_item["graph"],
                        "cleaved": truth_item["cleaved"],
                        "layout": truth_item["layout"],
                        "adduct_id": b["adduct_id"],
                        "activation_id": b["activation_id"],
                        "instrument_id": b["instrument_id"],
                    }
                ]
                for _ in range(8):
                    cands.append(dict(cands[0]))
                s2_items.append(
                    {
                        "candidates": cands,
                        "obs_mzs": truth_item["obs_mzs"],
                        "obs_probs": truth_item["obs_probs"],
                        "ce_steps": truth_item["ce_steps"],
                        "prec_surv": truth_item["prec_surv"],
                        "tau_m": truth_item["tau_m"],
                        "precursor_mz": truth_item["precursor_mz"],
                    }
                )
            s2_cpu = collate_stage2(s2_items)
            res = _profile_stage2_bucket(model, opt, s2_cpu, device)
            print(f"S2 N={w}: {res}")

        if not self.skip_dataloader:
            print("\n=== Stage 1 DataLoader Throughput (20 batches) ===")
            ds = Stage1BundleDataset(store, vocab_c=vocab_c, dropout_rate=0.15, seed=42)
            for nw in (4, 8, 12):
                sampler = BucketedBundleSampler(
                    store, batch_size=96, epoch_bundles=4000, seed=42
                )
                loader = DataLoader(
                    ds,
                    batch_sampler=sampler,
                    num_workers=nw,
                    collate_fn=collate_stage1,
                    pin_memory=True,
                    persistent_workers=False,
                )
                n_b = 0
                n_samples = 0
                it_l = iter(loader)
                _ = next(it_l)
                t0 = time.perf_counter()
                for _ in range(20):
                    try:
                        b_l = next(it_l)
                    except StopIteration:
                        break
                    n_b += 1
                    n_samples += int(b_l["atoms"].shape[0])
                dt = time.perf_counter() - t0
                print(
                    f"DataLoader workers={nw}: {n_b} batches ({n_samples} bundles) in {dt:.2f}s "
                    f"({n_b / max(dt, 1e-6):.2f} batch/s, {n_samples / max(dt, 1e-6):.1f} bundles/s)"
                )

        print("\n=== Inference GPU Profile ===")
        _profile_inference(model, vocab_c, store.bundles, store, device)


if __name__ == "__main__":
    CliApp.run(ProfileSpecFluxGPUCLI)
