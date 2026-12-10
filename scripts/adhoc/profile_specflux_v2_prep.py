import multiprocessing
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
from rdkit import Chem

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.modeling.graph_encoder import load_graph_encoder
from enveda_casmi.specflux.chemistry import (
    ADDUCT_TO_ID,
    MIN_ION_MASS,
    NL_NAMES,
    build_sparse_layout,
    cleave_lability_sorted,
    featurize_molecule,
)
from enveda_casmi.specflux.data import (
    Stage1BundleDataset,
    Stage2ListDataset,
    banned_keys_for_fold,
    collate_stage1,
    collate_stage2,
    find_prepared_dir,
    load_fold_training_bundles,
    mine_channel_c_vocab,
)
from enveda_casmi.specflux.inference import SpecFluxPredictor
from enveda_casmi.specflux.model import SpecFluxConfig, SpecFluxModel
from enveda_casmi.specflux.scoring import (
    fit_energy_depth_classifier,
    resolve_batch_energies,
)
from enveda_casmi.specflux.trainer import SpecFluxLightningModule, SpecFluxTrainSettings

os_env_guard = True


def _worker_prep(args: tuple[str, int, int]) -> tuple[bool, int, int, float, int]:
    smiles, adduct_id, activation_id = args
    t0 = time.perf_counter()
    g = featurize_molecule(smiles)
    if g is None:
        return False, 0, 0, time.perf_counter() - t0, 0
    cl = cleave_lability_sorted(g)
    ly = build_sparse_layout(cl, adduct_id, activation_id, None)
    dt = time.perf_counter() - t0
    return True, len(ly.active_frag_idx), len(ly.bin_mz), dt, int(g.parent_has_other)


def _check_smarts_specificity() -> dict[str, list[str]]:
    probes = {
        "thp_ether": "C1CCOCC1",
        "thp_phenyl_ether": "c1ccccc1OC1CCCCO1",
        "ethanol": "CCO",
        "phenol": "Oc1ccccc1",
    }
    matched: dict[str, list[str]] = {}
    for name, smi in probes.items():
        g = featurize_molecule(smi)
        assert g is not None, f"Failed to featurize {name}"
        cl = cleave_lability_sorted(g)
        precursor_nls = [
            NL_NAMES[k] for k in range(1, cl.m_nl.shape[1]) if bool(cl.m_nl[0, k])
        ]
        matched[name] = precursor_nls
    assert matched["thp_ether"] == [], (
        f"THP ether false positives: {matched['thp_ether']}"
    )
    assert matched["thp_phenyl_ether"] == [], (
        f"THP phenyl ether false positives: {matched['thp_phenyl_ether']}"
    )
    for bad in ("CH3OH", "CO", "H2O+CO", "2H2O", "CH2CO", "HCOOH", "CH3COOH"):
        assert bad not in matched["ethanol"], f"Ethanol false positive: {bad}"
    for bad in ("H2O", "2H2O", "H2O+CO", "CO2", "CH3OH", "coumaroyl", "caffeoyl"):
        assert bad not in matched["phenol"], f"Phenol false positive: {bad}"
    return matched


def _check_dehydrated_carriers(
    data_root: Path, banned: set[str], max_specs: int = 200
) -> dict[str, float]:
    spec_dir = find_prepared_dir(data_root, "spectra-v3")
    struct_dir = find_prepared_dir(data_root, "structures-v2")
    roles_dir = find_prepared_dir(data_root, "roles-v2")
    roles = pl.read_parquet(
        roles_dir / "roles.parquet",
        columns=["structure", "metric_key", "smiles", "role"],
    ).filter(pl.col("role") == "training")
    labels = pl.read_parquet(
        struct_dir / "labels.parquet", columns=["normalized_smiles", "structure"]
    )
    h2o_ids = [ADDUCT_TO_ID["[M-H2O+H]+"], ADDUCT_TO_ID["[M-2H2O+H]+"]]
    spec = (
        pl.read_parquet(spec_dir / "spectra.parquet")
        .filter(pl.col("adduct_id").is_in(h2o_ids), pl.col("count") >= 5)
        .join(labels, on="normalized_smiles", how="inner")
        .join(roles, on="structure", how="inner")
        .filter(~pl.col("metric_key").str.slice(0, 14).is_in(list(banned)))
    )
    if spec.height > max_specs:
        spec = spec.sample(n=max_specs, seed=42)
    mzs_mm = np.load(spec_dir / "mzs.npy", mmap_mode="r")
    ints_mm = np.load(spec_dir / "intensities.npy", mmap_mode="r")

    shares: list[float] = []
    dehyd_shares: list[float] = []
    for r in spec.iter_rows(named=True):
        g = featurize_molecule(r["smiles"])
        if g is None:
            continue
        cl = cleave_lability_sorted(g)
        aid = int(r["adduct_id"])
        ly = build_sparse_layout(cl, aid, 0, None)
        row_idx = int(r["row"])
        m = mzs_mm[row_idx].astype(np.float64)
        v = ints_mm[row_idx].astype(np.float64)
        prec_mz = float(r["precursor_mz"])
        keep = (m > MIN_ION_MASS) & (v > 0) & (m < prec_mz - 2.0)
        if not keep.any():
            continue
        m, v = m[keep], v[keep]
        tols = np.maximum(15e-6 * m, 0.010)

        valid_mzs = np.sort(ly.bin_mz.astype(np.float64))
        lo = np.searchsorted(valid_mzs, m - tols, side="left")
        hi = np.searchsorted(valid_mzs, m + tols, side="right")
        matched = hi > lo
        shares.append(float(v[matched].sum() / max(v.sum(), 1e-12)))

        dehyd_mask = ly.ab_valid_mask[:, 1:, :].any(axis=(1, 2))
        if dehyd_mask.any():
            dehyd_bins = np.unique(
                ly.ab_scatter_idx[:, 1:, :][ly.ab_valid_mask[:, 1:, :]]
            )
            dehyd_bins = dehyd_bins[dehyd_bins >= 0]
            if len(dehyd_bins):
                dmzs = np.sort(ly.bin_mz[dehyd_bins].astype(np.float64))
                lo_d = np.searchsorted(dmzs, m - tols, side="left")
                hi_d = np.searchsorted(dmzs, m + tols, side="right")
                dehyd_shares.append(float(v[hi_d > lo_d].sum() / max(v.sum(), 1e-12)))

    return {
        "n_spectra": float(len(shares)),
        "mean_total_explained": float(np.mean(shares)) if shares else 0.0,
        "mean_dehyd_carrier_share": float(np.mean(dehyd_shares))
        if dehyd_shares
        else 0.0,
    }


def _check_coconut_mw500_dropout(
    data_root: Path, n_samples: int = 500
) -> dict[str, float]:
    roles_dir = find_prepared_dir(data_root, "roles-v2")
    roles = pl.read_parquet(
        roles_dir / "roles.parquet", columns=["smiles", "mass", "coconut"]
    ).filter(pl.col("coconut") & (pl.col("mass") >= 500.0))
    if roles.height > n_samples:
        roles = roles.sample(n=n_samples, seed=42)
    connected = 0
    kept = 0
    other_cnt = 0
    charged_cnt = 0
    for smi in roles["smiles"].to_list():
        raw = Chem.MolFromSmiles(smi)
        if raw is None:
            continue
        mol = Chem.RemoveHs(raw)
        if len(Chem.GetMolFrags(mol)) != 1:
            continue
        connected += 1
        g = featurize_molecule(smi)
        if g is not None:
            kept += 1
            if g.parent_has_other:
                other_cnt += 1
            if bool((g.charges != 2).any()):
                charged_cnt += 1
    dropout = 1.0 - (kept / max(connected, 1))
    return {
        "connected": float(connected),
        "kept": float(kept),
        "dropout_rate": float(dropout),
        "with_other_element": float(other_cnt),
        "with_formal_charge": float(charged_cnt),
    }


def _run_e2e_cpu_checks(store, vocab_c, graph_weights: Path) -> None:
    t0 = time.perf_counter()
    energy_clf = fit_energy_depth_classifier(store, max_samples=2000, epochs=5, seed=42)

    ref_enc = load_graph_encoder(graph_weights, device="cpu").eval()
    cfg = SpecFluxConfig(
        graph_weights=graph_weights,
        vocab_c_size=max(1, vocab_c.total_vocab),
        grad_checkpointing=False,
    )
    model = SpecFluxModel(cfg, pretrained=True).eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"E2E [1/6] SpecFluxModel total params: {total_params:,}")
    assert 23_500_000 <= total_params <= 25_000_000, (
        f"Unexpected param count {total_params}"
    )

    neutral_smiles = ["COc1ccc(C(=O)O)cc1", "CC1OC(O)C(O)C(O)C1O"]
    neutral_items = []
    for smi in neutral_smiles:
        g = featurize_molecule(smi)
        assert g is not None
        cl = cleave_lability_sorted(g)
        ly = build_sparse_layout(cl, 0, 0, vocab_c)
        neutral_items.append(
            {
                "graph": g,
                "cleaved": cl,
                "layout": ly,
                "adduct_id": 0,
                "activation_id": 0,
                "instrument_id": 0,
                "obs_mzs": [np.array([105.0335], dtype=np.float32)],
                "obs_probs": [np.array([1.0], dtype=np.float32)],
                "ce_steps": [[30.0]],
                "prec_surv": [0.1],
                "tau_m": [0.01],
                "precursor_mz": g.neutral_mass + 1.007276,
            }
        )
    nb = collate_stage1(neutral_items)
    with torch.no_grad():
        mg_ref, nd_ref, ed_ref = ref_enc(
            nb["atoms"], nb["bonds"], nb["hydrogens"], nb["atom_mask"]
        )
        mg_sf, nd_sf, ed_sf = model.encode_candidates(
            nb["atoms"],
            nb["charges"],
            nb["bonds"],
            nb["hydrogens"],
            nb["atom_exact_masses"],
            nb["atom_mask"],
        )
    drift_g = float((mg_ref - mg_sf).abs().max())
    drift_n = float((nd_ref - nd_sf).abs().max())
    drift_e = float((ed_ref - ed_sf).abs().max())
    print(
        f"E2E [1/6] Warm-start neutral drift: global={drift_g:.2e}, nodes={drift_n:.2e}, edges={drift_e:.2e}"
    )
    assert max(drift_g, drift_n, drift_e) < 1e-5, (
        f"Warm-start drift too high: {drift_g}, {drift_n}, {drift_e}"
    )

    multi_ce_idx = [i for i, b in enumerate(store.bundles) if len(b["spectra"]) >= 2][
        :4
    ]
    other_idx = [i for i, b in enumerate(store.bundles) if i not in multi_ce_idx][:4]
    picked_idx = (multi_ce_idx + other_idx)[:8]
    ds1 = Stage1BundleDataset(store, vocab_c=vocab_c, dropout_rate=0.0, seed=42)
    items8 = [ds1[i] for i in picked_idx]
    b8 = collate_stage1(items8)

    s1_mod = SpecFluxLightningModule(
        SpecFluxTrainSettings(model=cfg, stage=1),
        pretrained=True,
        energy_clf=energy_clf,
    ).train()

    def _check_grads(
        mod: torch.nn.Module, freeze_c: bool, check_raw_tau: bool = False
    ) -> None:
        layer_grad_sums: dict[str, float] = {}
        for n, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            if freeze_c and n.startswith("model.channel_c."):
                assert p.grad is None or float(p.grad.abs().sum()) == 0.0, (
                    f"Frozen Channel C grad nonzero on {n}"
                )
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), (
                f"Missing/non-finite grad on {n}"
            )
            gsum = float(p.grad.abs().sum())
            if n.startswith("model.backbone.encoder.layers."):
                layer_key = ".".join(n.split(".")[:5])
                layer_grad_sums[layer_key] = layer_grad_sums.get(layer_key, 0.0) + gsum
            elif n.startswith(
                (
                    "model.backbone.atom_ext",
                    "model.backbone.charge_emb",
                    "model.channel_c.vocab_",
                )
            ) or not n.startswith("model.backbone.encoder."):
                assert gsum > 0.0, f"Zero grad on {n}"
        for lkey, lsum in layer_grad_sums.items():
            assert lsum > 0.0, f"Zero total grad on {lkey}"
        if check_raw_tau:
            assert (
                mod.raw_tau.grad is not None and torch.isfinite(mod.raw_tau.grad).all()
            )
            assert float(mod.raw_tau.grad.abs()) > 0.0

    s1_mod.zero_grad(set_to_none=True)
    loss_frozen, _ = s1_mod.stage1_step(b8, freeze_c=True)
    assert torch.isfinite(loss_frozen), f"Stage 1 frozen loss not finite: {loss_frozen}"
    loss_frozen.backward()
    _check_grads(s1_mod, freeze_c=True)
    print(
        f"E2E [2/6] Stage-1 (A_C=0) loss={float(loss_frozen):.4f}, non-C grads 100% finite & nonzero"
    )

    s1_mod.zero_grad(set_to_none=True)
    loss_unfrozen, _ = s1_mod.stage1_step(b8, freeze_c=False)
    assert torch.isfinite(loss_unfrozen), (
        f"Stage 1 unfrozen loss not finite: {loss_unfrozen}"
    )
    loss_unfrozen.backward()
    _check_grads(s1_mod, freeze_c=False)

    rand_mod = SpecFluxLightningModule(
        SpecFluxTrainSettings(model=cfg, stage=1),
        pretrained=False,
        energy_clf=energy_clf,
    ).train()
    rand_mod.zero_grad(set_to_none=True)
    loss_rand, _ = rand_mod.stage1_step(b8, freeze_c=False)
    assert torch.isfinite(loss_rand)
    loss_rand.backward()
    for n, p in rand_mod.model.named_parameters():
        assert (
            p.grad is not None
            and torch.isfinite(p.grad).all()
            and float(p.grad.abs().sum()) > 0.0
        ), f"Random-init missing/zero grad on {n}"
    print(
        f"E2E [3/6] Stage-1 (A_C unfrozen) loss={float(loss_unfrozen):.4f}, ALL 100% params finite & nonzero grad (verified on pretrained & random-init)"
    )

    synth_lists = [
        (
            idx,
            [
                store.bundles[picked_idx[(j + 1) % len(picked_idx)]]["smiles"]
                for _ in range(3)
            ],
        )
        for j, idx in enumerate(picked_idx[:2])
    ]
    ds2 = Stage2ListDataset(
        store, synth_lists, vocab_c=vocab_c, dropout_rate=0.0, seed=42
    )
    b2 = collate_stage2([ds2[0], ds2[1]])
    s2_mod = SpecFluxLightningModule(
        SpecFluxTrainSettings(model=cfg, stage=2),
        pretrained=False,
        energy_clf=energy_clf,
    ).train()
    s2_mod.model.load_state_dict(s1_mod.model.state_dict(), strict=True)
    s2_mod.zero_grad(set_to_none=True)
    loss_s2, _ = s2_mod.stage2_step(b2)
    assert torch.isfinite(loss_s2) and float(s2_mod.current_tau()) >= 0.03
    loss_s2.backward()
    _check_grads(s2_mod, freeze_c=False, check_raw_tau=True)
    print(
        f"E2E [4/6] Stage-2 loss={float(loss_s2):.4f}, tau={float(s2_mod.current_tau()):.4f}, ALL grads finite & nonzero"
    )

    eval_items = items8[:4]
    s1_mod.eval()
    with torch.no_grad():
        b_full = collate_stage1(eval_items)
        ce_f, cw_f = resolve_batch_energies(
            b_full["ce_vals"],
            b_full["ce_mask"],
            b_full["instrument_id"],
            b_full["obs_mz"],
            b_full["obs_prob"],
            b_full["obs_mask"],
            b_full["precursor_mz"],
            b_full["prec_surv"],
            energy_clf=energy_clf,
        )
        out_b4 = s1_mod.model(b_full, ce_f, cw_f, freeze_channel_c=False)

        max_pad_diff = 0.0
        for bs in (1, 2):
            for start in range(0, 4, bs):
                sub_b = collate_stage1(eval_items[start : start + bs])
                ce_s, cw_s = resolve_batch_energies(
                    sub_b["ce_vals"],
                    sub_b["ce_mask"],
                    sub_b["instrument_id"],
                    sub_b["obs_mz"],
                    sub_b["obs_prob"],
                    sub_b["obs_mask"],
                    sub_b["precursor_mz"],
                    sub_b["prec_surv"],
                    energy_clf=energy_clf,
                )
                out_s = s1_mod.model(sub_b, ce_s, cw_s, freeze_channel_c=False)
                for j in range(bs):
                    g_idx = start + j
                    n_p = int(sub_b["bin_valid"][j].sum())
                    n_sp = int(sub_b["spec_mask"][j].sum())
                    for key in ("p_lin", "p_sqrt", "p_exist"):
                        diff = float(
                            (
                                out_s[key][j, :n_sp, :n_p]
                                - out_b4[key][g_idx, :n_sp, :n_p]
                            )
                            .abs()
                            .max()
                        )
                        max_pad_diff = max(max_pad_diff, diff)
    print(
        f"E2E [5/6] Batch-padding drift (batch=1,2 vs 4): max_abs_diff={max_pad_diff:.2e}"
    )
    assert max_pad_diff < 1e-5, f"Batch padding drift {max_pad_diff}"

    tmp_dir = Path(tempfile.mkdtemp(prefix="specflux_smoke_"))
    try:
        raw_ckpt = tmp_dir / "stage2.pt"
        export_dir = tmp_dir / "exported"
        torch.save(
            {
                "config": cfg.model_dump(mode="json"),
                "state_dict": s2_mod.model.state_dict(),
                "energy_clf": energy_clf.state_dict(),
                "vocab_c": {
                    "frag_formulas": vocab_c.frag_formulas,
                    "nl_formulas": vocab_c.nl_formulas,
                    "frag_masses": vocab_c.frag_masses,
                    "nl_masses": vocab_c.nl_masses,
                },
                "tau_learn": float(s2_mod.current_tau().item()),
            },
            raw_ckpt,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.pipeline.export_specflux",
                "--checkpoints",
                str(raw_ckpt),
                "--output-dir",
                str(export_dir),
                "--fp16",
                "--verify",
            ],
            check=True,
        )
        predictor = SpecFluxPredictor.load(
            [export_dir / "fold-0.pt"], device="cpu", use_fp16=False
        )
        cands = [store.bundles[i]["smiles"] for i in picked_idx[:4]]
        real_q = [
            {
                "mzs": items8[0]["obs_mzs"][0],
                "intensities": items8[0]["obs_probs"][0],
                "ce_steps": items8[0]["ce_steps"][0],
                "adduct": list(ADDUCT_TO_ID.keys())[items8[0]["adduct_id"]],
                "activation": "CID",
                "instrument": "timsTOF",
                "timstof": True,
                "precursor_mz": items8[0]["precursor_mz"],
            }
        ]
        swap_q = [
            {
                "mzs": items8[3]["obs_mzs"][0],
                "intensities": items8[3]["obs_probs"][0],
                "ce_steps": items8[3]["ce_steps"][0],
                "adduct": list(ADDUCT_TO_ID.keys())[items8[0]["adduct_id"]],
                "activation": "CID",
                "instrument": "timsTOF",
                "timstof": True,
                "precursor_mz": items8[0]["precursor_mz"],
            }
        ]
        raw_r, z_r = predictor.score_smiles_against_queries(cands, real_q, batch_size=2)
        raw_s, z_s = predictor.score_smiles_against_queries(cands, swap_q, batch_size=2)
        assert np.all(np.isfinite(raw_r)) and np.all(np.isfinite(z_r))
        assert np.all(np.isfinite(raw_s)) and np.all(np.isfinite(z_s))
        assert abs(float(z_r.mean())) < 1e-5 and abs(float(z_r.std()) - 1.0) < 1e-4
        print(
            f"E2E [6/6] Export fp16 + reload + scorer round-trip OK in {time.perf_counter() - t0:.2f}s | "
            f"real_z={np.round(z_r, 3).tolist()} swapped_z={np.round(z_s, 3).tolist()}"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class ProfileSpecFluxPrepCLI(CLISettings):
    model_config = describe(
        "CPU-only SpecFlux v2 prep profiler: checks COCONUT MW>=500 dropout, SMARTS specificity, sparse layout budgets, dehydrated carriers, multi-core throughput, and zero-leak fold isolation"
    )

    data_root: Path = Field(default=Path("data"), description="Data root directory")
    fold: int = Field(default=0, ge=0, le=4, description="Validation fold")
    workers: int = Field(default=4, ge=1, le=4, description="CPU worker processes")
    samples: int = Field(
        default=1000, ge=100, description="Stratified molecules to profile"
    )
    verify_e2e: bool = Field(
        default=False,
        description="Run CPU end-to-end warm-start, Stage 1/2 grad, batch-invariance, and export checks",
    )
    graph_weights: Path = Field(
        default=Path(
            "outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt"
        ),
        description="Pretrained GraphEncoder checkpoint",
    )

    def cli_cmd(self) -> None:
        t0 = time.perf_counter()
        smarts_res = _check_smarts_specificity()
        print("SMARTS specificity check:", smarts_res)

        coc_res = _check_coconut_mw500_dropout(self.data_root, n_samples=500)
        print("COCONUT MW>=500 dropout check:", coc_res)
        assert coc_res["dropout_rate"] == 0.0, f"Unexpected dropout: {coc_res}"

        banned = banned_keys_for_fold(self.fold, self.data_root)
        dehyd_res = _check_dehydrated_carriers(self.data_root, banned, max_specs=200)
        print("Dehydrated carrier check ([M-H2O+H]+ / [M-2H2O+H]+):", dehyd_res)

        store = load_fold_training_bundles(
            self.fold,
            self.data_root,
            include_multiplex=True,
            include_multims2=True,
            max_raw_rows=100_000,
        )
        print(
            f"Loaded {len(store.bundles):,} fold-{self.fold} bundles (max_raw_rows=100k + multiplex + multims2); "
            f"e180 weight share={float(store.weights[[b['ingest_lib'] == 'enveda-180' for b in store.bundles]].sum()):.4f}"
        )

        rng = np.random.default_rng(42)
        pick = rng.choice(
            len(store.bundles),
            size=min(self.samples, len(store.bundles)),
            replace=False,
        )
        tasks = [
            (
                store.bundles[int(i)]["smiles"],
                store.bundles[int(i)]["adduct_id"],
                store.bundles[int(i)]["activation_id"],
            )
            for i in pick
        ]

        if self.workers > 1:
            with multiprocessing.get_context("spawn").Pool(self.workers) as pool:
                pool.map(_worker_prep, tasks[: self.workers], chunksize=1)
                t_prep = time.perf_counter()
                out = pool.map(_worker_prep, tasks, chunksize=64)
        else:
            t_prep = time.perf_counter()
            out = [_worker_prep(t) for t in tasks]
        wall_ms_per_mol = (time.perf_counter() - t_prep) * 1000.0 / max(len(tasks), 1)

        ok_rows = [r for r in out if r[0]]
        k_acts = np.array([r[1] for r in ok_rows])
        p_cands = np.array([r[2] for r in ok_rows])
        print(
            f"Stratified n={len(tasks)} ok={len(ok_rows)}/{len(tasks)} | "
            f"K_act p50={np.median(k_acts):.0f} p90={np.percentile(k_acts, 90):.0f} max={k_acts.max()} | "
            f"P_cand p50={np.median(p_cands):.0f} p90={np.percentile(p_cands, 90):.0f} max={p_cands.max()} | "
            f"wall={wall_ms_per_mol:.3f} ms/mol ({self.workers} workers)"
        )

        vocab_c = mine_channel_c_vocab(
            self.fold, self.data_root, max_spectra=1000, seed=42
        )
        print(
            f"Channel C vocab smoke: frags={vocab_c.num_frags}, nls={vocab_c.num_nls}, "
            f"total_elapsed={time.perf_counter() - t0:.2f}s"
        )
        if self.verify_e2e:
            _run_e2e_cpu_checks(store, vocab_c, self.graph_weights)


if __name__ == "__main__":
    CliApp.run(ProfileSpecFluxPrepCLI)
