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

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.modeling.graph_encoder import load_graph_encoder
from enveda_casmi.specflux.chemistry import (
    ADDUCT_DISSOC_NL_IDX,
    ADDUCT_TO_ID,
    CARRIER_H2O_LOSS,
    DH_VALUES,
    MIN_ION_MASS,
    NL_FORMULA_VECS,
    NL_NAMES,
    PRECURSOR_SHIFT_TABLE,
    PROTON_MASS,
    build_sparse_layout,
    cleave_lability_sorted,
    featurize_molecule,
)
from enveda_casmi.specflux.data import (
    Stage1BundleDataset,
    Stage2BucketedSampler,
    Stage2ListDataset,
    _regioisomer_edits,
    banned_keys_for_fold,
    collate_stage1,
    collate_stage2,
    find_prepared_dir,
    load_fold_training_bundles,
    mine_channel_c_vocab,
    split_val_bundles,
    width_scaled_batch_size,
)
from enveda_casmi.specflux.inference import SpecFluxPredictor
from enveda_casmi.specflux.model import (
    MISSING_CE_GRID_EAD,
    SpecFluxConfig,
    SpecFluxModel,
)
from enveda_casmi.specflux.scoring import (
    resolve_batch_energies,
    score_spectrum_pair,
)
from enveda_casmi.specflux.trainer import (
    SpecFluxLightningModule,
    SpecFluxTrainSettings,
)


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
    for bad in ("C2H4", "CH2O", "CH3", "SO2", "HF", "HCl", "HBr"):
        assert bad not in matched["thp_ether"], f"THP ether false positive: {bad}"
        assert bad not in matched["thp_phenyl_ether"], (
            f"THP phenyl ether false positive: {bad}"
        )
    cage_probe = featurize_molecule("C12C3CC1C4C2CC34")
    assert cage_probe is not None
    cl_cage = cleave_lability_sorted(cage_probe)
    assert (cl_cage.kinds == 3).any(), "Expected 3-cut fragments on cubane cage"
    adj: list[list[int]] = [[] for _ in range(len(cage_probe.atoms))]
    for b_row in cage_probe.bonds:
        u, v = int(b_row[0]), int(b_row[1])
        adj[u].append(v)
        adj[v].append(u)
    for m_row in cl_cage.members[1:]:
        idx_s = np.flatnonzero(m_row)
        idx_c = np.flatnonzero(~m_row)
        for comp in (idx_s, idx_c):
            comp_set = set(comp.tolist())
            seen_bfs = {int(comp[0])}
            q_bfs = [int(comp[0])]
            for cur in q_bfs:
                for nxt in adj[cur]:
                    if nxt in comp_set and nxt not in seen_bfs:
                        seen_bfs.add(nxt)
                        q_bfs.append(nxt)
            assert len(seen_bfs) == len(comp_set), "Disconnected 3-cut fragment found"
    return matched


def _check_dehydrated_carriers(
    data_root: Path, fold: int, banned: set[str], max_specs: int = 200
) -> dict[str, float]:
    spec_dir = find_prepared_dir(data_root, "spectra-v3")
    struct_dir = find_prepared_dir(data_root, "structures-v2")
    roles_dir = find_prepared_dir(data_root, "roles-v2")
    roles_path = (
        roles_dir / "roles.parquet"
        if fold == 0
        else roles_dir / f"fold-{fold}" / "roles.parquet"
    )
    roles = pl.read_parquet(
        roles_path, columns=["structure", "metric_key", "smiles", "role"]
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
        "mean_dehyd_carrier_share": (
            float(np.mean(dehyd_shares)) if dehyd_shares else 0.0
        ),
    }


def _check_coconut_mw500_dropout(
    data_root: Path, fold: int, n_samples: int = 500
) -> dict[str, float]:
    roles_dir = find_prepared_dir(data_root, "roles-v2")
    roles_path = (
        roles_dir / "roles.parquet"
        if fold == 0
        else roles_dir / f"fold-{fold}" / "roles.parquet"
    )
    roles = pl.read_parquet(roles_path, columns=["smiles", "mass", "coconut"]).filter(
        pl.col("coconut") & (pl.col("mass") >= 500.0)
    )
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


def _check_p0_p1_regressions(
    store, vocab_c, data_root: Path, graph_weights: Path
) -> None:
    banned_f1 = banned_keys_for_fold(
        1, data_root, outputs_root=data_root.parent / "outputs"
    )
    store_f1 = load_fold_training_bundles(
        1,
        data_root,
        include_multiplex=True,
        include_multims2=False,
        max_raw_rows=10_000,
        outputs_root=data_root.parent / "outputs",
        banned=banned_f1,
    )
    for chk_banned, chk_store, fold_lbl in (
        (store.banned_keys, store, "fold-0"),
        (banned_f1, store_f1, "fold-1"),
    ):
        train_mks = {b["mk14"] for b in chk_store.bundles} | {
            b["inchikey14"] for b in chk_store.bundles
        }
        for bench in ("bench-ead", "bench-multims2", "bench-ext"):
            mp = data_root / "prepared" / bench / "molecules.parquet"
            for smi, mk in pl.read_parquet(
                mp, columns=["smiles", "metric_key"]
            ).iter_rows():
                assert mk[:14] not in train_mks, f"Leak {fold_lbl} {bench} {mk}"
                assert mk[:14] in chk_banned
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    ik = Chem.MolToInchiKey(mol)[:14]
                    assert ik not in train_mks, f"Leak {fold_lbl} {bench} raw {ik}"
        for tm in ("bench-main", "bench-ead-confirm"):
            mp = (
                data_root.parent
                / "outputs"
                / "experiments"
                / "team-merge"
                / tm
                / "metadata.parquet"
            )
            for mk, rik, mk26 in pl.read_parquet(
                mp, columns=["metric_key", "raw_ik14", "metric_key_rdkit26"]
            ).iter_rows():
                for v in (mk, rik, mk26):
                    if v and len(v) >= 14:
                        assert v[:14] not in train_mks, f"Leak {fold_lbl} {tm} {v}"
                        assert v[:14] in chk_banned

    tmp_miss = Path(tempfile.mkdtemp(prefix="specflux_miss_"))
    try:
        try:
            banned_keys_for_fold(0, data_root, outputs_root=tmp_miss)
            raise AssertionError("Expected FileNotFoundError on missing team-merge")
        except FileNotFoundError:
            pass
    finally:
        shutil.rmtree(tmp_miss, ignore_errors=True)

    banned = store.banned_keys

    for b in store.bundles[:100]:
        edits = _regioisomer_edits(b["smiles"], b["mk14"], banned, max_edits=2)
        g_orig = featurize_molecule(b["smiles"])
        assert g_orig is not None
        for es in edits:
            g_ed = featurize_molecule(es)
            assert g_ed is not None
            assert np.array_equal(g_ed.parent_formula, g_orig.parent_formula)
            emk = metric_key(es)
            assert emk is not None and emk[:14] not in banned

    gluc = featurize_molecule("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O")
    assert gluc is not None
    cl_gluc = cleave_lability_sorted(gluc)
    ly_nh4 = build_sparse_layout(cl_gluc, ADDUCT_TO_ID["[M+NH4]+"], 0, None)
    mh_pos = gluc.neutral_mass + PROTON_MASS
    assert np.min(np.abs(ly_nh4.bin_mz - mh_pos)) < 1e-4
    assert ly_nh4.active_nl_idx[1] == ADDUCT_DISSOC_NL_IDX
    assert not ly_nh4.active_is_prec[1]

    ly_cl = build_sparse_layout(cl_gluc, ADDUCT_TO_ID["[M+Cl]-"], 0, None)
    mh_neg = gluc.neutral_mass - PROTON_MASS
    assert np.min(np.abs(ly_cl.bin_mz - mh_neg)) < 1e-4
    assert ly_cl.active_nl_idx[1] == ADDUCT_DISSOC_NL_IDX
    assert not ly_cl.active_is_prec[1]

    ly_na = build_sparse_layout(cl_gluc, ADDUCT_TO_ID["[M+Na]+"], 0, None)
    ly_k = build_sparse_layout(cl_gluc, ADDUCT_TO_ID["[M+K]+"], 0, None)
    assert ADDUCT_DISSOC_NL_IDX not in ly_na.active_nl_idx
    assert ADDUCT_DISSOC_NL_IDX not in ly_k.active_nl_idx
    assert np.min(np.abs(ly_na.bin_mz - mh_pos)) > 1e-2
    assert np.min(np.abs(ly_k.bin_mz - mh_pos)) > 1e-2

    m_curve_test = SpecFluxModel(
        SpecFluxConfig(
            graph_weights=graph_weights,
            vocab_c_size=max(1, vocab_c.total_vocab),
            grad_checkpointing=False,
        ),
        pretrained=False,
    ).eval()
    m_curve_test.set_channel_c_vocab(vocab_c)
    item_nh4 = {
        "graph": gluc,
        "cleaved": cl_gluc,
        "layout": ly_nh4,
        "adduct_id": ADDUCT_TO_ID["[M+NH4]+"],
        "activation_id": 0,
        "instrument_id": 0,
        "obs_mzs": [np.array([mh_pos], dtype=np.float32)],
        "obs_probs": [np.array([1.0], dtype=np.float32)],
        "ce_steps": [[5.0, 60.0]],
        "prec_surv": [0.1],
        "tau_m": [0.01],
        "precursor_mz": gluc.neutral_mass
        + float(PRECURSOR_SHIFT_TABLE[ADDUCT_TO_ID["[M+NH4]+"]]),
    }
    b_nh4 = collate_stage1([item_nh4])
    with torch.no_grad():
        mg_d, nd_d, ed_d = m_curve_test.encode_candidates(
            b_nh4["atoms"],
            b_nh4["charges"],
            b_nh4["bonds"],
            b_nh4["hydrogens"],
            b_nh4["atom_exact_masses"],
            b_nh4["atom_mask"],
        )
        ab_d, c_d = m_curve_test.predict_condition_params(mg_d, nd_d, ed_d, b_nh4)
        out_low = m_curve_test.evaluate_energies(
            ab_d,
            c_d,
            b_nh4,
            torch.tensor([[[5.0]]]),
            torch.tensor([[[1.0]]]),
            use_channel_c=False,
        )
        out_hi = m_curve_test.evaluate_energies(
            ab_d,
            c_d,
            b_nh4,
            torch.tensor([[[60.0]]]),
            torch.tensor([[[1.0]]]),
            use_channel_c=False,
        )
    dh0_idx = int(np.flatnonzero(DH_VALUES == 0)[0])
    prec_bin = int(ly_nh4.prec_bin_idx)
    dissoc_bin = int(ly_nh4.ab_scatter_idx[1, 0, dh0_idx])
    assert prec_bin != dissoc_bin
    r_low = float(
        out_low["p_lin"][0, 0, dissoc_bin]
        / max(float(out_low["p_lin"][0, 0, prec_bin]), 1e-8)
    )
    r_hi = float(
        out_hi["p_lin"][0, 0, dissoc_bin]
        / max(float(out_hi["p_lin"][0, 0, prec_bin]), 1e-8)
    )
    assert abs(r_low - r_hi) > 1e-3, (
        f"Dissoc peak still locked to g0 ratio: {r_low} vs {r_hi}"
    )

    chol = featurize_molecule(
        "CC(C)CCC[C@@H](C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@@]21C"
    )
    assert chol is not None
    cl_chol = cleave_lability_sorted(chol)
    ly_form = build_sparse_layout(cl_chol, ADDUCT_TO_ID["[M+CH2O2-H]-"], 0, None)
    assert np.min(np.abs(ly_form.bin_mz - (chol.neutral_mass - PROTON_MASS))) < 1e-4

    benz = featurize_molecule("O=C(O)c1ccccc1")
    assert benz is not None
    cl_benz = cleave_lability_sorted(benz)
    ly_benz = build_sparse_layout(cl_benz, ADDUCT_TO_ID["[M-H]-"], 0, vocab_c)
    ai, ci, di = np.nonzero(ly_benz.ab_valid_mask)
    for a_i, c_i, d_i in zip(ai, ci, di, strict=True):
        if a_i == 0:
            continue
        f_i = ly_benz.active_frag_idx[a_i]
        k_i = ly_benz.active_nl_idx[a_i]
        rem_h = (
            int(cl_benz.frag_formula[f_i, 0])
            - int(NL_FORMULA_VECS[k_i, 0])
            - 2 * int(CARRIER_H2O_LOSS[ADDUCT_TO_ID["[M-H]-"], c_i])
            + int(DH_VALUES[d_i])
        )
        assert rem_h >= 1, f"Negative-H ion generated: rem_h={rem_h}"
    for vc_idx in ly_benz.c_vocab_idx:
        if vc_idx < vocab_c.num_frags:
            assert int(vocab_c.frag_formulas[vc_idx, 0]) >= 1
        else:
            nl_i = vc_idx - vocab_c.num_frags
            assert int(benz.parent_formula[0] - vocab_c.nl_formulas[nl_i, 0]) >= 1

    for w in (32, 48, 64, 80, 96):
        assert Stage2BucketedSampler._queries_for_width(
            w, 16
        ) * 9 <= width_scaled_batch_size(w, 96)

    tmp_dir = Path(tempfile.mkdtemp(prefix="specflux_load_chk_"))
    try:
        try:
            SpecFluxPredictor.load([tmp_dir], device="cpu", use_fp16=False)
            raise AssertionError("Expected FileNotFoundError on empty dir")
        except FileNotFoundError:
            pass
        run_ckpt = tmp_dir / "stage1.pt"
        cfg_chk = SpecFluxConfig(
            graph_weights=graph_weights,
            vocab_c_size=vocab_c.total_vocab,
            grad_checkpointing=False,
        )
        torch.save(
            {
                "config": cfg_chk.model_dump(mode="json"),
                "graph_config": m_curve_test.backbone.encoder.config.model_dump(
                    mode="json"
                ),
                "state_dict": m_curve_test.state_dict(),
                "vocab_c": {
                    "frag_formulas": torch.from_numpy(vocab_c.frag_formulas),
                    "nl_formulas": torch.from_numpy(vocab_c.nl_formulas),
                    "frag_masses": torch.from_numpy(vocab_c.frag_masses),
                    "nl_masses": torch.from_numpy(vocab_c.nl_masses),
                },
            },
            run_ckpt,
        )
        pred_dir = SpecFluxPredictor.load([tmp_dir], device="cpu", use_fp16=False)
        enc_cpu = pred_dir.encode_unique_molecules([gluc], batch_size=1)[0][0]
        assert enc_cpu[0].device.type == "cpu" and enc_cpu[1].device.type == "cpu"

        bad_ckpt = tmp_dir / "missing_vocab.pt"
        torch.save(
            {
                "config": cfg_chk.model_dump(mode="json"),
                "graph_config": m_curve_test.backbone.encoder.config.model_dump(
                    mode="json"
                ),
                "state_dict": m_curve_test.state_dict(),
                "vocab_c": None,
            },
            bad_ckpt,
        )
        try:
            SpecFluxPredictor.load([bad_ckpt], device="cpu", use_fp16=False)
            raise AssertionError("Expected ValueError on missing vocab_c")
        except ValueError:
            pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    pent = featurize_molecule("CCCCCO")
    assert pent is not None
    cl_pent = cleave_lability_sorted(pent)
    ly_pent = build_sparse_layout(cl_pent, ADDUCT_TO_ID["[M-H2O+H]+"], 0, vocab_c)
    assert np.sum(ly_pent.ab_scatter_idx[1:] == ly_pent.prec_bin_idx) == 0
    max_mz_pent = pent.neutral_mass + float(
        PRECURSOR_SHIFT_TABLE[ADDUCT_TO_ID["[M-H2O+H]+"]]
    )
    assert np.all(ly_pent.bin_mz <= max_mz_pent + 2.01)

    p_lin = torch.zeros((1, 60))
    p_lin[0, :10] = 0.08
    p_lin[0, 10:] = 0.004
    p_sqrt = (torch.sqrt(p_lin + 1e-12) - 1e-6).clamp(min=0.0)
    p_sqrt = p_sqrt / p_sqrt.sum(dim=-1, keepdim=True)
    pred_mz = torch.linspace(100.0, 218.0, 60).unsqueeze(0)
    pred_val = torch.ones((1, 60), dtype=torch.bool)
    obs_prob = torch.full((1, 10), 0.1)
    obs_val = torch.ones((1, 10), dtype=torch.bool)
    s_hit, _ = score_spectrum_pair(
        p_lin,
        p_sqrt,
        pred_mz,
        pred_val,
        pred_mz[:, :10],
        obs_prob,
        obs_val,
    )
    obs_all, _ = score_spectrum_pair(
        p_lin,
        p_sqrt,
        pred_mz,
        pred_val,
        pred_mz,
        torch.full((1, 60), 1.0 / 60.0),
        torch.ones((1, 60), dtype=torch.bool),
    )
    assert np.isfinite(float(obs_all)) and np.isfinite(float(s_hit))
    assert float(obs_all) > float(s_hit), (
        f"All-peak match should beat unmatched tail: {float(obs_all)} <= {float(s_hit)}"
    )
    p_sharp = torch.zeros((1, 60))
    p_sharp[0, :10] = 0.1
    p_sharp_sqrt = (torch.sqrt(p_sharp + 1e-12) - 1e-6).clamp(min=0.0)
    p_sharp_sqrt = p_sharp_sqrt / p_sharp_sqrt.sum(dim=-1, keepdim=True)
    s_sharp, _ = score_spectrum_pair(
        p_sharp,
        p_sharp_sqrt,
        pred_mz,
        pred_val,
        pred_mz[:, :10],
        obs_prob,
        obs_val,
    )
    assert float(s_sharp) > float(s_hit) + 0.25, (
        f"Sharp sparse spectrum should clearly beat noisy tail: {float(s_sharp)} vs {float(s_hit)}"
    )

    zero_sqrt = (torch.sqrt(torch.tensor([0.0]) + 1e-12) - 1e-6).clamp(min=0.0)
    assert float(zero_sqrt) < 1e-9

    ce_res, _ = resolve_batch_energies(
        torch.full((1, 1, 1), -1.0),
        torch.ones((1, 1, 1), dtype=torch.bool),
        torch.tensor([1]),
    )
    assert torch.allclose(ce_res[0, 0, :3], torch.tensor(MISSING_CE_GRID_EAD))

    m_16 = SpecFluxLightningModule(
        SpecFluxTrainSettings(stage=1, precision="16-mixed"), pretrained=False
    )
    opt_16 = m_16.configure_optimizers()["optimizer"]
    assert not opt_16.defaults.get("fused", False)
    print("E2E [0/6] All P0/P1 regression assertions PASSED")


def _run_e2e_cpu_checks(store, vocab_c, data_root: Path, graph_weights: Path) -> None:
    t0 = time.perf_counter()
    _check_p0_p1_regressions(store, vocab_c, data_root, graph_weights)
    train_store, val_store = split_val_bundles(store)
    assert len(val_store.bundles) > 0
    assert not (
        {b["mk14"] for b in train_store.bundles}
        & {b["mk14"] for b in val_store.bundles}
    )

    ref_enc = load_graph_encoder(graph_weights, device="cpu").eval()
    cfg = SpecFluxConfig(
        graph_weights=graph_weights,
        vocab_c_size=max(1, vocab_c.total_vocab),
        grad_checkpointing=False,
    )
    model = SpecFluxModel(cfg, pretrained=True).eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"E2E [1/6] SpecFluxModel total params: {total_params:,}")
    assert 25_000_000 <= total_params <= 30_000_000, (
        f"Unexpected param count {total_params}"
    )
    model.set_channel_c_vocab(vocab_c)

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
        gl_low, nd_low, ed_low = model.encode_candidates(
            nb["atoms"],
            nb["charges"],
            nb["bonds"],
            nb["hydrogens"],
            nb["atom_exact_masses"],
            nb["atom_mask"],
        )
        mg_sf, nd_sf, ed_sf, _, _, _, _ = model.backbone.encode_conditioned(
            gl_low,
            nd_low,
            ed_low,
            nb["adduct_id"],
            nb["activation_id"],
            nb["instrument_id"],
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

    multi_ce_idx = [
        i for i, b in enumerate(train_store.bundles) if len(b["spectra"]) >= 2
    ][:3]
    miss_ce_idx = [
        i
        for i, b in enumerate(train_store.bundles)
        if i not in multi_ce_idx
        and any(c < 0 for sp in b["spectra"] for c in sp["ce_steps"])
    ][:3]
    other_idx = [
        i
        for i, b in enumerate(train_store.bundles)
        if i not in multi_ce_idx and i not in miss_ce_idx
    ][:4]
    picked_idx = (multi_ce_idx + miss_ce_idx + other_idx)[:8]
    ds1 = Stage1BundleDataset(train_store, vocab_c=vocab_c, dropout_rate=0.0, seed=42)
    items8 = [ds1[i] for i in picked_idx]
    b8 = collate_stage1(items8)

    s1_mod = SpecFluxLightningModule(
        SpecFluxTrainSettings(model=cfg, stage=1, precision="32-true"),
        pretrained=True,
    ).train()
    s1_mod.model.set_channel_c_vocab(vocab_c)

    def _check_grads(
        mod: torch.nn.Module, freeze_c: bool, check_raw_tau: bool = False
    ) -> None:
        layer_grad_sums: dict[str, float] = {}
        for n, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            if freeze_c and n.startswith(
                ("model.channel_c.", "model.energy_enc.c_weights.")
            ):
                assert p.grad is None, f"Frozen Channel C grad not None on {n}"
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
        f"E2E [2/6] Stage-1 (A_C=0) loss={float(loss_frozen.detach()):.4f}, channel_c.grad=None & non-C grads finite"
    )

    s1_mod.zero_grad(set_to_none=True)
    loss_unfrozen, _ = s1_mod.stage1_step(b8, freeze_c=False)
    assert torch.isfinite(loss_unfrozen), (
        f"Stage 1 unfrozen loss not finite: {loss_unfrozen}"
    )
    loss_unfrozen.backward()
    _check_grads(s1_mod, freeze_c=False)

    rand_mod = SpecFluxLightningModule(
        SpecFluxTrainSettings(model=cfg, stage=1, precision="32-true"),
        pretrained=False,
    ).train()
    rand_mod.model.set_channel_c_vocab(vocab_c)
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
        f"E2E [3/6] Stage-1 (A_C unfrozen) loss={float(loss_unfrozen.detach()):.4f}, ALL 100% params finite & nonzero grad"
    )

    s2_idx = [picked_idx[0], miss_ce_idx[0] if miss_ce_idx else picked_idx[1]]
    synth_lists = [
        (
            train_store.bundles[idx]["bundle_key"],
            [
                train_store.bundles[picked_idx[(j + 1) % len(picked_idx)]]["smiles"]
                for _ in range(3)
            ],
        )
        for j, idx in enumerate(s2_idx)
    ]
    ds2 = Stage2ListDataset(
        train_store, synth_lists, vocab_c=vocab_c, dropout_rate=0.0, seed=42
    )
    b2 = collate_stage2([ds2[0], ds2[1]])
    s2_mod = SpecFluxLightningModule(
        SpecFluxTrainSettings(model=cfg, stage=2, precision="32-true"),
        pretrained=False,
    ).train()
    s2_mod.model.load_state_dict(s1_mod.model.state_dict(), strict=True)
    s2_mod.model.set_channel_c_vocab(vocab_c)
    s2_mod.zero_grad(set_to_none=True)
    loss_s2, _ = s2_mod.stage2_step(b2)
    tau_s2 = float(s2_mod.current_tau().detach())
    assert torch.isfinite(loss_s2) and tau_s2 >= 0.03
    loss_s2.backward()
    _check_grads(s2_mod, freeze_c=False, check_raw_tau=True)
    print(
        f"E2E [4/6] Stage-2 loss={float(loss_s2.detach()):.4f}, tau={tau_s2:.4f}, ALL grads finite & nonzero"
    )

    eval_items = items8[:4]
    s1_mod.eval()
    with torch.no_grad():
        b_full = collate_stage1(eval_items)
        ce_f, cw_f = resolve_batch_energies(
            b_full["ce_vals"],
            b_full["ce_mask"],
            b_full["activation_id"],
            has_missing_ce=b_full["has_missing_ce"],
        )
        out_b4 = s1_mod.model(b_full, ce_f, cw_f, freeze_channel_c=False)

        max_pad_diff = 0.0
        for bs in (1, 2):
            for start in range(0, 4, bs):
                sub_b = collate_stage1(eval_items[start : start + bs])
                ce_s, cw_s = resolve_batch_energies(
                    sub_b["ce_vals"],
                    sub_b["ce_mask"],
                    sub_b["activation_id"],
                    has_missing_ce=sub_b["has_missing_ce"],
                )
                out_s = s1_mod.model(sub_b, ce_s, cw_s, freeze_channel_c=False)
                for j in range(bs):
                    g_idx = start + j
                    n_p = int(sub_b["bin_valid"][j].sum())
                    n_sp = int(sub_b["spec_mask"][j].sum())
                    for key in ("p_lin", "p_sqrt"):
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
                "graph_config": s2_mod.model.backbone.encoder.config.model_dump(
                    mode="json"
                ),
                "state_dict": s2_mod.model.state_dict(),
                "vocab_c": {
                    "frag_formulas": torch.from_numpy(vocab_c.frag_formulas),
                    "nl_formulas": torch.from_numpy(vocab_c.nl_formulas),
                    "frag_masses": torch.from_numpy(vocab_c.frag_masses),
                    "nl_masses": torch.from_numpy(vocab_c.nl_masses),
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
        predictor = SpecFluxPredictor.load([export_dir], device="cpu", use_fp16=False)
        cands = [train_store.bundles[i]["smiles"] for i in picked_idx[:3]] + [
            "INVALID_SMILES"
        ]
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
                "adduct": list(ADDUCT_TO_ID.keys())[items8[3]["adduct_id"]],
                "activation": "CID",
                "instrument": "timsTOF",
                "timstof": True,
                "precursor_mz": items8[3]["precursor_mz"],
            }
        ]
        raw_r, z_r, cov_r = predictor.score_smiles_against_queries(
            cands, real_q, batch_size=2, return_truth_coverage=True
        )
        raw_s, z_s = predictor.score_smiles_against_queries(cands, swap_q, batch_size=2)
        assert np.all(np.isfinite(raw_r)) and np.all(np.isfinite(z_r))
        assert np.all(np.isfinite(raw_s)) and np.all(np.isfinite(z_s))
        assert z_r[-1] < float(np.min(z_r[:3])), (
            f"Invalid candidate z={z_r[-1]} not below valid min"
        )
        assert abs(float(z_r[:3].mean())) < 1e-5
        print(
            f"E2E [6/6] Export fp16 + weights_only + scorer round-trip OK in {time.perf_counter() - t0:.2f}s | "
            f"cov={cov_r:.3f} real_z={np.round(z_r, 3).tolist()} swapped_z={np.round(z_s, 3).tolist()}"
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

        coc_res = _check_coconut_mw500_dropout(self.data_root, self.fold, n_samples=500)
        print("COCONUT MW>=500 dropout check:", coc_res)
        assert coc_res["dropout_rate"] == 0.0, f"Unexpected dropout: {coc_res}"

        banned = banned_keys_for_fold(self.fold, self.data_root)
        dehyd_res = _check_dehydrated_carriers(
            self.data_root, self.fold, banned, max_specs=200
        )
        print("Dehydrated carrier check ([M-H2O+H]+ / [M-2H2O+H]+):", dehyd_res)

        store = load_fold_training_bundles(
            self.fold,
            self.data_root,
            include_multiplex=True,
            include_multims2=True,
            max_raw_rows=100_000,
            banned=banned,
        )
        print(
            f"Loaded {len(store.bundles):,} fold-{self.fold} bundles (strided 100k raw + multiplex + multims2); "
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
            self.fold, self.data_root, max_spectra=1000, seed=42, banned=banned
        )
        print(
            f"Channel C vocab smoke: frags={vocab_c.num_frags}, nls={vocab_c.num_nls}, "
            f"total_elapsed={time.perf_counter() - t0:.2f}s"
        )
        if self.verify_e2e:
            _run_e2e_cpu_checks(store, vocab_c, self.data_root, self.graph_weights)


if __name__ == "__main__":
    CliApp.run(ProfileSpecFluxPrepCLI)
