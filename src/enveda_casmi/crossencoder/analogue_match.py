import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from enveda_casmi.crossencoder.library_match import (
    BankPeaks,
    prepare_query_peaks,
)
from enveda_casmi.data.dataset import FINGERPRINTS as LABELLED_FINGERPRINTS
from enveda_casmi.inference.analogues import (
    ANALOGUES,
    DIMER_ADDUCT_IDS,
    OFFSET,
    SAME,
    TOLERANCE,
    UPPER,
    WINDOW,
)

ANALOGUE_MATCH_FILE = "analogue-match.parquet"
ANALOGUE_MATCH_BASE = (
    "ap3_for",
    "ap6_for",
    "ap1_for",
    "best_tan_for",
    "wmean_tan_for",
    "top1_tan_for",
    "chem_ap3_for",
    "chem_sim_for",
)
ANALOGUE_MATCH_WIDTH = len(ANALOGUE_MATCH_BASE) + 3
MIN_WINDOW = 0.05
CHEM_EDIT_TOL = 0.02
CHEM_EDIT_MASSES = np.array(
    [
        2.015650,
        14.015650,
        15.994915,
        18.010565,
        27.994915,
        28.031300,
        30.010565,
        42.010565,
        42.046950,
        43.989829,
        56.062600,
        58.005479,
        68.062600,
        72.021129,
        79.956815,
        79.966331,
        86.036779,
        132.042259,
        146.057909,
        162.052823,
        176.032088,
        15.010899,
        17.026549,
        33.961028,
    ],
    dtype=np.float32,
)
SEARCH_QUERIES = 16
BATCH_MOLS = 8
SPEC_CHUNK = 16
CAND_MOL_CHUNK = 512
INV_LN4 = float(1.0 / math.log(4.0))
SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)


def _is_chem_edit(dmz: np.ndarray) -> np.ndarray:
    diff = np.abs(np.abs(dmz)[..., None] - CHEM_EDIT_MASSES[None, ...])
    return diff.min(axis=-1) <= CHEM_EDIT_TOL


def _build_fast_index(
    coords: np.ndarray, weights: np.ndarray, device: torch.device
) -> dict:
    owners, places = np.nonzero(weights > 0)
    if len(owners) == 0:
        return {
            "starts": torch.zeros(3, dtype=torch.int32, device=device),
            "values": torch.zeros(0, dtype=torch.float32, device=device),
            "weights": torch.zeros(0, dtype=torch.float32, device=device),
            "entropy": torch.zeros(0, dtype=torch.float32, device=device),
            "owners": torch.zeros(0, dtype=torch.int32, device=device),
        }
    vals = coords[owners, places].astype(np.float32)
    keep = (vals >= -OFFSET) & (vals <= UPPER)
    owners = owners[keep]
    vals = vals[keep]
    w_raw = weights[owners, places[keep]]
    if len(vals) == 0:
        return {
            "starts": torch.zeros(3, dtype=torch.int32, device=device),
            "values": torch.zeros(0, dtype=torch.float32, device=device),
            "weights": torch.zeros(0, dtype=torch.float32, device=device),
            "entropy": torch.zeros(0, dtype=torch.float32, device=device),
            "owners": torch.zeros(0, dtype=torch.int32, device=device),
        }
    bins = np.floor((vals + OFFSET) / TOLERANCE).astype(np.int64)
    order = np.argsort(bins, kind="stable")
    bins = bins[order]
    w = w_raw[order].astype(np.float32)
    ent = (w * np.log(np.maximum(w, 1e-12))).astype(np.float32)
    return {
        "starts": torch.from_numpy(
            np.searchsorted(bins, np.arange(int(bins[-1]) + 3)).astype(np.int32)
        ).to(device),
        "values": torch.from_numpy(vals[order]).to(device),
        "weights": torch.from_numpy(w).to(device),
        "entropy": torch.from_numpy(ent).to(device),
        "owners": torch.from_numpy(owners[order].astype(np.int32)).to(device),
    }


def _score_specs(
    index: dict,
    ref_masses: torch.Tensor,
    q_vals: torch.Tensor,
    q_w: torch.Tensor,
    q_spec: torch.Tensor,
    q_mol_mass: torch.Tensor,
    n_specs: int,
    reach: int,
) -> torch.Tensor:
    starts = index["starts"]
    last = len(starts) - 1
    valid = (
        torch.isfinite(q_vals)
        & (q_vals >= -OFFSET - 2 * TOLERANCE)
        & (q_vals <= UPPER + 2 * TOLERANCE)
    )
    bins = torch.floor((torch.where(valid, q_vals, 0.0) + OFFSET) / TOLERANCE).long()
    low = starts[(bins - 1).clamp(0, last)].long()
    lengths = torch.where(
        valid, starts[(bins + 2).clamp(0, last)].long() - low, torch.zeros_like(low)
    )
    total = int(lengths.sum())
    out = torch.zeros((n_specs, reach), dtype=torch.float32, device=q_vals.device)
    if total == 0:
        return out
    n_peaks = len(q_vals)
    peak_idx = torch.repeat_interleave(
        torch.arange(n_peaks, device=q_vals.device, dtype=torch.int32),
        lengths,
        output_size=total,
    )
    pos = torch.repeat_interleave(
        low - torch.cumsum(lengths, 0) + lengths, lengths, output_size=total
    ) + torch.arange(total, device=q_vals.device)
    owners = index["owners"][pos].long()
    specs = q_spec[peak_idx.long()]
    dm = (ref_masses[owners] - q_mol_mass[specs]).abs()
    keep = (
        (dm >= MIN_WINDOW)
        & (dm <= WINDOW)
        & ((index["values"][pos] - q_vals[peak_idx.long()]).abs() <= TOLERANCE)
    )
    if not keep.any():
        return out
    peak_idx, pos, owners, specs = (
        peak_idx[keep].long(),
        pos[keep],
        owners[keep],
        specs[keep],
    )
    first = q_w[peak_idx]
    second = index["weights"][pos]
    s = first + second
    gain = (
        s * torch.log(s.clamp(min=1e-12))
        - first * torch.log(first.clamp(min=1e-12))
        - index["entropy"][pos]
    )
    qgain = 1048575 - (gain * 500000.0).clamp(0, 1048575).long()
    n_ref_peaks = len(index["values"])
    key1 = specs * n_ref_peaks + pos
    order = torch.argsort((key1 << 20) | qgain)
    key1, peak_idx, owners, specs, gain, qgain = (
        key1[order],
        peak_idx[order],
        owners[order],
        specs[order],
        gain[order],
        qgain[order],
    )
    single = torch.ones(len(key1), dtype=torch.bool, device=q_vals.device)
    single[1:] = key1[1:] != key1[:-1]
    peak_idx, owners, specs, gain, qgain = (
        peak_idx[single],
        owners[single],
        specs[single],
        gain[single],
        qgain[single],
    )
    key2 = peak_idx * reach + owners
    order = torch.argsort((key2 << 20) | qgain)
    key2, owners, specs, gain = (
        key2[order],
        owners[order],
        specs[order],
        gain[order],
    )
    single = torch.ones(len(key2), dtype=torch.bool, device=q_vals.device)
    single[1:] = key2[1:] != key2[:-1]
    owners, specs, gain = owners[single], specs[single], gain[single]
    flat = specs * reach + owners
    out.view(-1).index_add_(0, flat, gain)
    return out.mul_(INV_LN4)


def _build_rep_indices(
    bank: BankPeaks,
    extra: BankPeaks | None,
    struct_masses: np.ndarray,
    device: torch.device,
) -> dict[bool, dict]:
    sources = [bank] + ([] if extra is None else [extra])
    parts = []
    for s_i, src in enumerate(sources):
        n_st = len(src.offsets) - 1
        st_of = np.repeat(np.arange(n_st, dtype=np.int32), np.diff(src.offsets))
        counts = np.empty(len(st_of), dtype=np.int16)
        for c0 in range(0, len(st_of), 200_000):
            c1 = min(c0 + 200_000, len(st_of))
            counts[c0:c1] = (np.asarray(src.weights[c0:c1]) > 0).sum(axis=1)
        parts.append(
            pl.DataFrame(
                {
                    "src": np.full(len(st_of), s_i, np.int8),
                    "idx": np.arange(len(st_of), dtype=np.int32),
                    "structure": st_of,
                    "positive": src.positive,
                    "dimer": np.isin(src.adducts, DIMER_ADDUCT_IDS),
                    "count": counts,
                }
            )
        )
    picked = (
        pl.concat(parts)
        .sort(
            ["structure", "positive", "dimer", "count", "src", "idx"],
            descending=[False, False, False, True, False, False],
        )
        .unique(["structure", "positive"], keep="first", maintain_order=True)
    )
    src_arr = picked["src"].to_numpy()
    idx_arr = picked["idx"].to_numpy()
    st_arr = picked["structure"].to_numpy().astype(np.int32)
    pos_arr = picked["positive"].to_numpy()
    width = bank.mzs.shape[1]
    mzs = np.empty((len(st_arr), width), dtype=np.float32)
    weights = np.empty((len(st_arr), width), dtype=np.float32)
    precursors = np.empty(len(st_arr), dtype=np.float32)
    for s_i, src in enumerate(sources):
        mask = src_arr == s_i
        if not mask.any():
            continue
        ri = idx_arr[mask]
        order = np.argsort(ri, kind="stable")
        pos_out = np.flatnonzero(mask)[order]
        mzs[pos_out] = np.asarray(src.mzs[ri[order]], dtype=np.float32)
        weights[pos_out] = np.asarray(src.weights[ri[order]], dtype=np.float32)
        precursors[pos_out] = np.asarray(src.precursors[ri[order]], dtype=np.float32)
    masses = struct_masses[st_arr].astype(np.float32)
    indices = {}
    for pol in (True, False):
        mask = pos_arr == pol
        m, w, ms, pr, st = (
            mzs[mask],
            weights[mask],
            masses[mask],
            precursors[mask],
            st_arr[mask],
        )
        indices[pol] = {
            "masses": torch.from_numpy(ms).to(device),
            "masses_np": ms,
            "structs_np": st,
            "structs_t": torch.from_numpy(st).to(device),
            "direct": _build_fast_index(m, w, device),
            "loss": _build_fast_index(pr[:, None] - m, w, device),
        }
    return indices


def _unpack_fp(packed: torch.Tensor) -> torch.Tensor:
    bits = (packed.unsqueeze(-1) >> SHIFTS.to(packed.device)) & 1
    return bits.flatten(-2)


def _score_candidates(
    all_pairs: pl.DataFrame,
    ana_structs: np.ndarray,
    ana_sims: np.ndarray,
    ana_dmzs: np.ndarray,
    cand_fps: np.ndarray,
    bank_fps: np.ndarray,
    device: torch.device,
) -> pl.DataFrame:
    if all_pairs.height == 0:
        return pl.DataFrame(
            schema={
                "molecule": pl.Int32,
                "sid": pl.Int32,
                **{name: pl.Float32 for name in ANALOGUE_MATCH_BASE},
            }
        )
    pairs = all_pairs.sort(["molecule", "sid"])
    mol_ids = pairs["molecule"].to_numpy().astype(np.int32)
    sids = pairs["sid"].to_numpy().astype(np.int32)
    total = len(sids)
    out = np.zeros((total, len(ANALOGUE_MATCH_BASE)), dtype=np.float32)
    uniq_mols, starts = np.unique(mol_ids, return_index=True)
    ends = np.append(starts[1:], total)
    chem_mask_all = _is_chem_edit(ana_dmzs)
    with torch.inference_mode():
        for c0 in tqdm(
            range(0, len(uniq_mols), CAND_MOL_CHUNK),
            desc="analogue features",
            mininterval=10,
        ):
            c1 = min(c0 + CAND_MOL_CHUNK, len(uniq_mols))
            m_slice = uniq_mols[c0:c1]
            row_start = int(starts[c0])
            row_end = int(ends[c1 - 1])
            s_chunk = sids[row_start:row_end]
            a_st = ana_structs[m_slice]
            a_sim = ana_sims[m_slice]
            a_chem = chem_mask_all[m_slice]
            uniq_c, inv_c = np.unique(s_chunk, return_inverse=True)
            cfp = _unpack_fp(
                torch.from_numpy(np.asarray(cand_fps[uniq_c])).to(device)
            ).half()
            csum = cfp.float().sum(dim=1)
            flat_a = a_st.ravel()
            valid_a = flat_a >= 0
            uniq_a, inv_a = np.unique(flat_a[valid_a], return_inverse=True)
            afp_u = (
                _unpack_fp(
                    torch.from_numpy(np.asarray(bank_fps[uniq_a])).to(device)
                ).half()
                if len(uniq_a)
                else torch.zeros((0, 4096), dtype=torch.half, device=device)
            )
            asum_u = afp_u.float().sum(dim=1)
            afp_full = torch.zeros((len(flat_a), 4096), dtype=torch.half, device=device)
            asum_full = torch.zeros(len(flat_a), dtype=torch.float32, device=device)
            if len(uniq_a):
                v_idx = torch.from_numpy(np.flatnonzero(valid_a)).to(device)
                i_idx = torch.from_numpy(inv_a).to(device)
                afp_full[v_idx] = afp_u[i_idx]
                asum_full[v_idx] = asum_u[i_idx]
            afp_full = afp_full.view(len(m_slice), ANALOGUES, 4096)
            asum_full = asum_full.view(len(m_slice), ANALOGUES)
            sim_t = torch.from_numpy(a_sim).to(device)
            chem_t = torch.from_numpy(a_chem).to(device)
            local_starts = starts[c0:c1] - row_start
            local_ends = ends[c0:c1] - row_start
            inv_c_t = torch.from_numpy(inv_c).to(device)
            chunk_out = torch.zeros(
                (row_end - row_start, len(ANALOGUE_MATCH_BASE)),
                dtype=torch.float32,
                device=device,
            )
            for li in range(len(m_slice)):
                r0, r1 = int(local_starts[li]), int(local_ends[li])
                sim = sim_t[li]
                if not (sim > 0).any():
                    continue
                c_idx = inv_c_t[r0:r1]
                c_mat = cfp[c_idx]
                c_s = csum[c_idx].unsqueeze(1)
                a_mat = afp_full[li]
                a_s = asum_full[li].unsqueeze(0)
                shared = (c_mat @ a_mat.T).float()
                denom = (c_s + a_s - shared).clamp(min=1.0)
                tan = shared / denom
                valid_for = (sim > 0).unsqueeze(0) & (tan < SAME)
                s1 = sim.unsqueeze(0)
                s3 = s1 * s1 * s1
                s6 = s3 * s3
                tan_for = tan.masked_fill(~valid_for, 0.0)
                s1_for = s1.masked_fill(~valid_for, 0.0)
                s3_for = s3.masked_fill(~valid_for, 0.0)
                s6_for = s6.masked_fill(~valid_for, 0.0)
                ap3_for = (s3_for * tan_for).amax(dim=1)
                ap6_for = (s6_for * tan_for).amax(dim=1)
                ap1_for = (s1_for * tan_for).amax(dim=1)
                best_tan = tan_for.amax(dim=1)
                wmean = (s3_for * tan_for).sum(dim=1) / s3_for.sum(dim=1).clamp(
                    min=1e-8
                )
                top1_idx = valid_for.long().argmax(dim=1, keepdim=True)
                has_for = valid_for.any(dim=1)
                top1_tan = torch.where(
                    has_for, tan_for.gather(1, top1_idx).squeeze(1), 0.0
                )
                valid_chem = valid_for & chem_t[li].unsqueeze(0)
                chem_ap3 = (s3 * tan).masked_fill(~valid_chem, 0.0).amax(dim=1)
                chem_sim = s1.masked_fill(~valid_chem, 0.0).amax(dim=1)
                chunk_out[r0:r1] = torch.stack(
                    [
                        ap3_for,
                        ap6_for,
                        ap1_for,
                        best_tan,
                        wmean,
                        top1_tan,
                        chem_ap3,
                        chem_sim,
                    ],
                    dim=1,
                )
            out[row_start:row_end] = chunk_out.cpu().numpy()
    return pl.DataFrame(
        {
            "molecule": mol_ids,
            "sid": sids,
            **{name: out[:, idx] for idx, name in enumerate(ANALOGUE_MATCH_BASE)},
        }
    )


def write_analogue_match(
    root: Path,
    pack: Path,
    bank_peaks_path: Path,
    config,
    device: torch.device,
    extra_peaks_path: Path | None = None,
) -> None:
    from enveda_casmi.crossencoder.extra import EXTRA_FINGERPRINTS, EXTRA_STRUCTURES
    from enveda_casmi.crossencoder.store import FINGERPRINTS, candidate_file
    from enveda_casmi.crossencoder.worlds import query_frame

    bank = BankPeaks.load(bank_peaks_path, is_extra=False)
    extra = (
        BankPeaks.load(extra_peaks_path, is_extra=True)
        if extra_peaks_path is not None
        else None
    )
    base_structs = pl.read_parquet(
        config.structures_dir / "structures.parquet", columns=["mass"]
    )
    struct_masses = base_structs["mass"].to_numpy().astype(np.float64)
    bank_fps = np.load(config.structures_dir / LABELLED_FINGERPRINTS, mmap_mode="r")
    if extra_peaks_path is not None:
        extra_st = pl.read_parquet(
            extra_peaks_path / EXTRA_STRUCTURES, columns=["structure", "mass"]
        ).sort("structure")
        struct_masses = np.concatenate(
            [struct_masses, extra_st["mass"].to_numpy().astype(np.float64)]
        )
        extra_fps = np.load(extra_peaks_path / EXTRA_FINGERPRINTS)
        bank_fps = np.concatenate([np.asarray(bank_fps), extra_fps], axis=0)
    indices = _build_rep_indices(bank, extra, struct_masses, device)
    molecules, spectra = query_frame(root)
    query_peaks = prepare_query_peaks(spectra, config.spectra, SEARCH_QUERIES)
    clean_mzs, clean_w = query_peaks.mzs, query_peaks.weights
    q_pos = query_peaks.positive
    n_mols = molecules.height
    mol_queries = [
        query_peaks.by_molecule.get(name, np.zeros(0, np.int64))
        for name in molecules["molecule_id"].to_list()
    ]
    mol_masses = molecules["mass"].to_numpy().astype(np.float32)
    mol_truths = molecules["structure"].to_numpy().astype(np.int32)
    ana_structs = np.full((n_mols, ANALOGUES), -1, dtype=np.int32)
    ana_sims = np.zeros((n_mols, ANALOGUES), dtype=np.float32)
    ana_dmzs = np.zeros((n_mols, ANALOGUES), dtype=np.float32)
    with torch.inference_mode():
        for start in tqdm(
            range(0, n_mols, BATCH_MOLS), desc="analogue search", mininterval=10
        ):
            stop = min(start + BATCH_MOLS, n_mols)
            b_size = stop - start
            merged: list[dict[int, tuple[float, float]]] = [{} for _ in range(b_size)]
            for pol in (True, False):
                st = indices[pol]
                reach = len(st["masses"])
                if reach == 0:
                    continue
                spec_mols, spec_rows = [], []
                for li, m_i in enumerate(range(start, stop)):
                    q_rows = mol_queries[m_i]
                    if not len(q_rows):
                        continue
                    sub = q_rows[q_pos[q_rows] == pol]
                    for qr in sub:
                        spec_mols.append(li)
                        spec_rows.append(int(qr))
                if not spec_rows:
                    continue
                sm = np.asarray(spec_mols, np.int64)
                sr = np.asarray(spec_rows, np.int64)
                mol_best = torch.zeros(
                    (b_size, reach), dtype=torch.float32, device=device
                )
                for c0 in range(0, len(sr), SPEC_CHUNK):
                    c1 = min(c0 + SPEC_CHUNK, len(sr))
                    mzs_b = clean_mzs[sr[c0:c1]]
                    w_b = clean_w[sr[c0:c1]]
                    si, pi = np.nonzero(w_b > 0)
                    if not len(si):
                        continue
                    q_vals = torch.from_numpy(mzs_b[si, pi]).to(device)
                    q_w = torch.from_numpy(w_b[si, pi]).to(device)
                    q_spec = torch.from_numpy(si.astype(np.int64)).to(device)
                    q_mass = torch.from_numpy(mol_masses[start + sm[c0:c1]]).to(device)
                    q_prec = torch.from_numpy(
                        query_peaks.precursors[sr[c0:c1]].astype(np.float32)
                    ).to(device)
                    d = _score_specs(
                        st["direct"],
                        st["masses"],
                        q_vals,
                        q_w,
                        q_spec,
                        q_mass,
                        c1 - c0,
                        reach,
                    )
                    loss_s = _score_specs(
                        st["loss"],
                        st["masses"],
                        q_prec[q_spec] - q_vals,
                        q_w,
                        q_spec,
                        q_mass,
                        c1 - c0,
                        reach,
                    )
                    both = torch.maximum(d, loss_s)
                    mol_idx = (
                        torch.from_numpy(sm[c0:c1])
                        .to(device)
                        .unsqueeze(1)
                        .expand(-1, reach)
                    )
                    mol_best.scatter_reduce_(
                        0, mol_idx, both, "amax", include_self=True
                    )
                truths_b = torch.from_numpy(mol_truths[start:stop]).to(device)
                mask_truth = (truths_b >= 0).unsqueeze(1) & (
                    st["structs_t"].unsqueeze(0) == truths_b.unsqueeze(1)
                )
                mol_best.masked_fill_(mask_truth, 0.0)
                k_top = min(ANALOGUES, reach)
                top_v, top_i = torch.topk(mol_best, k=k_top, dim=1)
                top_v_np = top_v.cpu().numpy()
                top_i_np = top_i.cpu().numpy()
                st_np = st["structs_np"]
                ms_np = st["masses_np"]
                for li in range(b_size):
                    q_m = float(mol_masses[start + li])
                    bucket = merged[li]
                    for j in range(k_top):
                        val = float(top_v_np[li, j])
                        if val <= 0.0:
                            break
                        idx_r = int(top_i_np[li, j])
                        s_id = int(st_np[idx_r])
                        prev = bucket.get(s_id)
                        if prev is None or val > prev[0]:
                            bucket[s_id] = (min(val, 1.0), q_m - float(ms_np[idx_r]))
            for li, bucket in enumerate(merged):
                if not bucket:
                    continue
                ordered = sorted(bucket.items(), key=lambda kv: -kv[1][0])[:ANALOGUES]
                m_i = start + li
                for j, (s_id, (sim, dmz)) in enumerate(ordered):
                    ana_structs[m_i, j] = s_id
                    ana_sims[m_i, j] = sim
                    ana_dmzs[m_i, j] = dmz
    del indices
    torch.cuda.empty_cache()
    cand_fps = np.load(root / FINGERPRINTS, mmap_mode="r")
    pair_frames = []
    for w_idx in range(3):
        cp = pack / candidate_file(w_idx)
        if cp.exists():
            part = pl.read_parquet(cp, columns=["molecule", "sid"])
            if part.height:
                pair_frames.append(part)
    all_pairs = (
        pl.concat(pair_frames).unique()
        if pair_frames
        else pl.DataFrame(schema={"molecule": pl.Int32, "sid": pl.Int32})
    )
    result = _score_candidates(
        all_pairs,
        ana_structs,
        ana_sims,
        ana_dmzs,
        cand_fps,
        bank_fps,
        device,
    )
    staged = pack / f"{ANALOGUE_MATCH_FILE}.partial"
    result.write_parquet(staged)
    staged.rename(pack / ANALOGUE_MATCH_FILE)


def _list_gap_and_rr(
    molecules: pl.Series, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    has = values > 0
    ranked = pl.DataFrame(
        {
            "molecule": molecules,
            "score": np.where(has, values, np.nan),
        }
    ).with_columns(
        score=pl.when(pl.col("score").is_nan()).then(None).otherwise(pl.col("score"))
    )
    leaders = ranked.group_by("molecule").agg(
        first=pl.col("score").max(),
        second=pl.col("score").top_k(2).min(),
        count=pl.col("score").count(),
    )
    lead = ranked.join(leaders, on="molecule", how="left", maintain_order="left")
    first = lead["first"].fill_null(0.0).to_numpy()
    second = np.where(
        lead["count"].fill_null(0).to_numpy() > 1,
        lead["second"].fill_null(0.0).to_numpy(),
        0.0,
    )
    other = np.where(values >= first, second, first)
    gap = np.where(has, values - other, 0.0).astype(np.float32)
    ranks = (
        ranked.with_columns(
            r=pl.col("score")
            .rank(method="min", descending=True)
            .over("molecule")
            .fill_null(0.0)
        )["r"]
        .to_numpy()
        .astype(np.float32)
    )
    rr = np.where(has & (ranks > 0), 1.0 / np.maximum(ranks, 1.0), 0.0).astype(
        np.float32
    )
    return gap, rr


def analogue_match_features(
    frame: pl.DataFrame, match_table: pl.DataFrame
) -> np.ndarray:
    joined = frame.select("molecule", "sid").join(
        match_table, on=["molecule", "sid"], how="left", maintain_order="left"
    )
    base = [
        joined[name].fill_null(0.0).to_numpy().astype(np.float32)
        for name in ANALOGUE_MATCH_BASE
    ]
    ap3_gap, ap3_rr = _list_gap_and_rr(joined["molecule"], base[0])
    ap6_gap, _ = _list_gap_and_rr(joined["molecule"], base[1])
    return np.stack([*base, ap3_gap, ap6_gap, ap3_rr], axis=1).astype(np.float32)
