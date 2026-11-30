import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from enveda_casmi.chemistry import OTHER_ADDUCT
from enveda_casmi.data.dataset import INTENSITIES, MZS, SPECTRA
from enveda_casmi.data.spectra import clean_peaks, mass_corrections, spectrum_polarity
from enveda_casmi.inference.analogues import QUERIES, TOLERANCE, clean
from enveda_casmi.training.lightning import labelled_spectra

EXACTNESS_FLOOR = 0.001
BANK_PEAKS_DIR = "bank_peaks"
BANK_OFFSETS = "offsets.npy"
BANK_MZS = "mzs.npy"
BANK_WEIGHTS = "weights.npy"
BANK_PRECURSORS = "precursors.npy"
BANK_ADDUCTS = "adducts.npy"
BANK_ROWS = "rows.npy"
BANK_POSITIVE = "positive.npy"
BANK_PEAK_FILES = (
    BANK_OFFSETS,
    BANK_MZS,
    BANK_WEIGHTS,
    BANK_PRECURSORS,
    BANK_ADDUCTS,
    BANK_ROWS,
)
LIBRARY_MATCH_FILE = "library-match.parquet"
LIBRARY_MATCH_BASE = (
    "direct",
    "same_adduct",
    "shifted",
    "query_mean",
    "matched_peaks",
)
LIBRARY_MATCH_WIDTH = len(LIBRARY_MATCH_BASE) + 2
BUILD_CHUNK = 65_536
PAIR_BUDGET = 200_000
MATCH_PEAKS_SCALE = 4.0
LOG4 = math.log(4.0)


def merge_and_clean(
    mzs: np.ndarray, intensities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rows, width = mzs.shape
    if rows == 0:
        return np.zeros((0, width), np.float32), np.zeros((0, width), np.float32)
    raw_i = np.maximum(intensities.astype(np.float64), 0.0)
    raw_m = mzs.astype(np.float64)
    valid = (raw_i > 0) & (raw_m > 0)
    padded = np.where(valid, raw_m, np.inf)
    order = np.argsort(padded, axis=1, kind="stable")
    sorted_m = np.take_along_axis(padded, order, axis=1)
    sorted_i = np.take_along_axis(np.where(valid, raw_i, 0.0), order, axis=1)
    alive = sorted_i > 0
    sorted_m = np.where(alive, sorted_m, 0.0)
    diff = np.ones_like(alive)
    diff[:, 1:] = (~alive[:, 1:]) | ((sorted_m[:, 1:] - sorted_m[:, :-1]) > TOLERANCE)
    group = np.cumsum(diff, axis=1) - 1
    row_ids = np.broadcast_to(np.arange(rows, dtype=np.int64)[:, None], (rows, width))
    flat = (row_ids * width + group)[alive]
    total = rows * width
    merged_i = np.bincount(flat, weights=sorted_i[alive], minlength=total).reshape(
        rows, width
    )
    merged_mi = np.bincount(
        flat, weights=sorted_i[alive] * sorted_m[alive], minlength=total
    ).reshape(rows, width)
    merged_m = np.where(merged_i > 0, merged_mi / np.maximum(merged_i, 1e-12), 0.0)
    weights = clean(merged_i).astype(np.float32)
    kept = weights > 0
    padded_k = np.where(kept, merged_m, np.inf)
    order_k = np.argsort(padded_k, axis=1, kind="stable")
    final_m = np.take_along_axis(padded_k, order_k, axis=1)
    final_w = np.take_along_axis(weights, order_k, axis=1)
    final_m = np.where(final_w > 0, final_m, 0.0)
    return final_m.astype(np.float32), final_w.astype(np.float32)


def write_bank_peaks(
    output: Path,
    spectra_dir: Path,
    structures: np.ndarray,
    rows: np.ndarray,
    precursors: np.ndarray,
    adducts: np.ndarray,
    peak_shifts: np.ndarray,
    num_structures: int,
    positive: np.ndarray | None = None,
) -> None:
    folder = output / BANK_PEAKS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    order = np.lexsort((rows, structures))
    structures = structures[order]
    rows = rows[order]
    peak_shifts = peak_shifts[order].astype(np.float32)
    precursors = precursors[order].astype(np.float32)
    adducts = adducts[order].astype(np.int8)
    pos = (
        spectrum_polarity(adducts) if positive is None else positive[order].astype(bool)
    )
    total = len(rows)
    offsets = np.searchsorted(
        structures, np.arange(num_structures + 1, dtype=np.int64)
    ).astype(np.int64)
    src_mzs = np.load(spectra_dir / MZS, mmap_mode="r")
    src_ints = np.load(spectra_dir / INTENSITIES, mmap_mode="r")
    width = src_mzs.shape[1]
    out_mzs = np.lib.format.open_memmap(
        folder / BANK_MZS, mode="w+", dtype=np.float32, shape=(total, width)
    )
    out_weights = np.lib.format.open_memmap(
        folder / BANK_WEIGHTS, mode="w+", dtype=np.float16, shape=(total, width)
    )
    for start in tqdm(range(0, total, BUILD_CHUNK), desc="bank peaks"):
        stop = min(start + BUILD_CHUNK, total)
        part = rows[start:stop]
        read_order = np.argsort(part, kind="stable")
        sorted_rows = part[read_order]
        inv = np.empty_like(read_order)
        inv[read_order] = np.arange(len(part))
        raw_m = np.asarray(src_mzs[sorted_rows])[inv]
        raw_m = raw_m + peak_shifts[start:stop, None] * (raw_m > 0)
        raw_i = np.asarray(src_ints[sorted_rows])[inv]
        clean_m, clean_w = merge_and_clean(raw_m, raw_i)
        out_mzs[start:stop] = clean_m
        out_weights[start:stop] = clean_w.astype(np.float16)
    out_mzs.flush()
    out_weights.flush()
    np.save(folder / BANK_OFFSETS, offsets)
    np.save(folder / BANK_PRECURSORS, precursors)
    np.save(folder / BANK_ADDUCTS, adducts)
    np.save(folder / BANK_ROWS, rows.astype(np.int32))
    np.save(folder / BANK_POSITIVE, pos)


def build_bank_peaks(
    output: Path, config, owners: np.ndarray, num_structures: int
) -> None:
    meta = mass_corrections(labelled_spectra(config)).sort("row")
    meta = meta.filter(
        pl.Series((owners >= 0)[meta["row"].to_numpy()]), pl.col("count") > 0
    )
    rows = meta["row"].to_numpy().astype(np.int64)
    adducts = meta["adduct_id"].to_numpy()
    modes = (
        pl.scan_parquet(config.raw_dir / "train.parquet")
        .select("ionization_mode")
        .collect()["ionization_mode"]
        .gather(rows)
    )
    write_bank_peaks(
        output,
        config.spectra_dir,
        owners[rows].astype(np.int64),
        rows,
        meta["precursor_mz"].to_numpy().astype(np.float64)
        + meta["precursor_shift"].to_numpy(),
        adducts,
        meta["peak_shift"].to_numpy(),
        num_structures,
        positive=spectrum_polarity(adducts, modes),
    )


def build_extra_bank_peaks(extra_dir: Path, output: Path, num_structures: int) -> None:
    meta = pl.read_parquet(
        extra_dir / SPECTRA,
        columns=["row", "structure", "count", "precursor_mz", "adduct_id"],
    ).sort("row")
    keep = (meta["structure"].to_numpy() >= 0) & (meta["count"].to_numpy() > 0)
    sub = meta.filter(pl.Series(keep))
    write_bank_peaks(
        output,
        extra_dir,
        sub["structure"].to_numpy().astype(np.int64),
        sub["row"].to_numpy().astype(np.int64),
        sub["precursor_mz"].to_numpy(),
        sub["adduct_id"].to_numpy(),
        np.zeros(sub.height, np.float32),
        num_structures,
    )


@dataclass
class BankPeaks:
    offsets: np.ndarray
    mzs: np.ndarray
    weights: np.ndarray
    precursors: np.ndarray
    adducts: np.ndarray
    rows: np.ndarray
    positive: np.ndarray

    @classmethod
    def load(cls, folder: Path, is_extra: bool = False) -> "BankPeaks":
        base = folder / BANK_PEAKS_DIR if (folder / BANK_PEAKS_DIR).is_dir() else folder
        missing = [name for name in BANK_PEAK_FILES if not (base / name).exists()]
        if missing:
            raise ValueError(f"{base} misses bank peak files: {', '.join(missing)}")
        adducts = np.load(base / BANK_ADDUCTS)
        rows = (
            np.full(len(adducts), -1, np.int32)
            if is_extra
            else np.load(base / BANK_ROWS)
        )
        positive = (
            np.load(base / BANK_POSITIVE).astype(bool)
            if (base / BANK_POSITIVE).exists()
            else spectrum_polarity(adducts)
        )
        return cls(
            offsets=np.load(base / BANK_OFFSETS),
            mzs=np.load(base / BANK_MZS, mmap_mode="r"),
            weights=np.load(base / BANK_WEIGHTS, mmap_mode="r"),
            precursors=np.load(base / BANK_PRECURSORS),
            adducts=adducts,
            rows=rows,
            positive=positive,
        )

    @property
    def structures(self) -> int:
        return len(self.offsets) - 1

    def slice_of(self, structure: int) -> slice:
        if structure < 0 or structure >= self.structures:
            return slice(0, 0)
        return slice(int(self.offsets[structure]), int(self.offsets[structure + 1]))


def entropy(values: torch.Tensor) -> torch.Tensor:
    return -(values * torch.log(values.clamp(min=1e-12))).sum(dim=-1)


def loss_coordinates(
    mzs: torch.Tensor, weights: torch.Tensor, precursors: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = torch.where(
        weights > 0, (precursors.unsqueeze(1) - mzs).clamp(min=-100.0), torch.inf
    )
    order = torch.argsort(raw, dim=1)
    return raw.gather(1, order), weights.gather(1, order)


def entropy_similarity(
    q_mz: torch.Tensor,
    q_w: torch.Tensor,
    r_mz: torch.Tensor,
    r_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = r_mz.shape[1]
    ref = torch.where(r_w > 0, r_mz, torch.inf)
    qry = torch.where(q_w > 0, q_mz, -1e9)
    upper = torch.searchsorted(ref, qry.contiguous()).clamp(max=width - 1)
    lower = (upper - 1).clamp(min=0)
    above = (ref.gather(1, upper) - qry).abs()
    below = (ref.gather(1, lower) - qry).abs()
    closer = below <= above
    nearest = torch.where(closer, below, above)
    place = torch.where(closer, lower, upper)
    hit = (nearest <= TOLERANCE) & (q_w > 0) & (r_w.gather(1, place) > 0)
    onto = torch.zeros_like(r_w).scatter_add_(1, place, torch.where(hit, q_w, 0.0))
    rest = torch.where(hit, 0.0, q_w)
    joint = entropy((onto + r_w) * 0.5) + entropy(rest * 0.5)
    spread = entropy(onto) + entropy(rest) + entropy(r_w)
    sim = (1.0 - (2.0 * joint - spread) / LOG4).clamp(0.0, 1.0)
    valid = (q_w.sum(dim=1) > 0) & (r_w.sum(dim=1) > 0)
    sim = torch.where(valid, sim, 0.0)
    peaks = torch.where(valid, (onto > 0).sum(dim=1).float(), 0.0)
    return sim, peaks


def score_chunk(
    q_mzs: np.ndarray,
    q_weights: np.ndarray,
    q_precursors: np.ndarray,
    q_adducts: np.ndarray,
    r_mzs: np.ndarray,
    r_weights: np.ndarray,
    r_precursors: np.ndarray,
    r_adducts: np.ndarray,
    cand_indices: np.ndarray,
    q_locals: np.ndarray,
    num_candidates: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    direct_out = np.zeros(num_candidates, np.float32)
    same_out = np.zeros(num_candidates, np.float32)
    shifted_out = np.zeros(num_candidates, np.float32)
    mean_out = np.zeros(num_candidates, np.float32)
    peaks_out = np.zeros(num_candidates, np.float32)
    direct_peaks_out = np.zeros(num_candidates, np.float32)
    if len(cand_indices) == 0:
        return (
            direct_out,
            same_out,
            shifted_out,
            mean_out,
            peaks_out,
            direct_peaks_out,
        )
    with torch.inference_mode():
        qm = torch.from_numpy(q_mzs).to(device)
        qw = torch.from_numpy(q_weights).to(device)
        qp = torch.from_numpy(q_precursors).to(device)
        qa = torch.from_numpy(q_adducts).to(device)
        rm = torch.from_numpy(r_mzs).to(device)
        rw = torch.from_numpy(r_weights).float().to(device)
        rp = torch.from_numpy(r_precursors).to(device)
        ra = torch.from_numpy(r_adducts).to(device)
        cidx = torch.from_numpy(cand_indices).long().to(device)
        qloc = torch.from_numpy(q_locals).long().to(device)
        direct, d_peaks = entropy_similarity(qm, qw, rm, rw)
        qlm, qlw = loss_coordinates(qm, qw, qp)
        rlm, rlw = loss_coordinates(rm, rw, rp)
        shifted, s_peaks = entropy_similarity(qlm, qlw, rlm, rlw)
        same_mask = (qa == ra) & (qa != OTHER_ADDUCT)
        best = torch.maximum(direct, shifted)
        pair_peaks = torch.where(direct >= shifted, d_peaks, s_peaks)
        cand_direct = torch.zeros(num_candidates, device=device).scatter_reduce_(
            0, cidx, direct, "amax", include_self=True
        )
        cand_same = torch.zeros(num_candidates, device=device).scatter_reduce_(
            0, cidx, torch.where(same_mask, direct, 0.0), "amax", include_self=True
        )
        cand_shifted = torch.zeros(num_candidates, device=device).scatter_reduce_(
            0, cidx, shifted, "amax", include_self=True
        )
        cand_best = torch.maximum(cand_direct, cand_shifted)
        at_best = (best >= cand_best[cidx] - 1e-5) & (cand_best[cidx] > 0)
        cand_peaks = torch.zeros(num_candidates, device=device).scatter_reduce_(
            0, cidx, torch.where(at_best, pair_peaks, 0.0), "amax", include_self=True
        )
        at_direct = (direct >= cand_direct[cidx] - 1e-5) & (cand_direct[cidx] > 0)
        cand_direct_peaks = torch.zeros(num_candidates, device=device).scatter_reduce_(
            0, cidx, torch.where(at_direct, d_peaks, 0.0), "amax", include_self=True
        )
        slots = num_candidates * QUERIES
        q_key = cidx * QUERIES + qloc
        q_best = torch.full((slots,), -1.0, device=device).scatter_reduce_(
            0, q_key, best, "amax", include_self=True
        )
        q_best = q_best.view(num_candidates, QUERIES)
        q_seen = q_best >= 0
        cand_mean = torch.where(q_seen, q_best, 0.0).sum(dim=1) / q_seen.sum(
            dim=1
        ).clamp(min=1)
        direct_out = cand_direct.cpu().numpy()
        same_out = cand_same.cpu().numpy()
        shifted_out = cand_shifted.cpu().numpy()
        mean_out = cand_mean.cpu().numpy()
        peaks_out = cand_peaks.cpu().numpy()
        direct_peaks_out = cand_direct_peaks.cpu().numpy()
    return (
        direct_out,
        same_out,
        shifted_out,
        mean_out,
        peaks_out,
        direct_peaks_out,
    )


@dataclass(frozen=True)
class QueryPeaks:
    mzs: np.ndarray
    weights: np.ndarray
    precursors: np.ndarray
    adducts: np.ndarray
    positive: np.ndarray
    by_molecule: dict[str, np.ndarray]


def prepare_query_peaks(
    spectra: pl.DataFrame, spectra_config, max_queries: int = QUERIES
) -> QueryPeaks:
    raw_mzs, raw_ints, raw_counts = clean_peaks(spectra, spectra_config)
    clean_mzs, clean_w = merge_and_clean(raw_mzs, raw_ints)
    q_precursors = spectra["precursor_mz"].to_numpy().astype(np.float32)
    q_adducts = spectra["adduct_id"].to_numpy().astype(np.int8)
    q_pos = spectrum_polarity(
        q_adducts,
        spectra["ionization_mode"] if "ionization_mode" in spectra.columns else None,
    )
    grouped = (
        spectra.with_row_index("pos")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("pos"))
    )
    by_molecule: dict[str, np.ndarray] = {}
    for name, positions in zip(
        grouped["molecule_id"].to_list(), grouped["pos"].to_list(), strict=True
    ):
        arr = np.asarray(positions, np.int64)
        if len(arr) > max_queries:
            arr = arr[np.argsort(-raw_counts[arr], kind="stable")[:max_queries]]
        by_molecule[name] = arr
    return QueryPeaks(
        mzs=clean_mzs,
        weights=clean_w,
        precursors=q_precursors,
        adducts=q_adducts,
        positive=q_pos,
        by_molecule=by_molecule,
    )


def score_candidate_pairs(
    query_peaks: QueryPeaks,
    mol_queries: list[np.ndarray],
    mol_ids: np.ndarray,
    lab_ids: np.ndarray,
    sources: list[BankPeaks],
    device: torch.device,
    pair_budget: int = PAIR_BUDGET,
    banned: list[np.ndarray] | None = None,
    progress_desc: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    total = len(lab_ids)
    out_direct = np.zeros(total, np.float32)
    out_same = np.zeros(total, np.float32)
    out_shifted = np.zeros(total, np.float32)
    out_mean = np.zeros(total, np.float32)
    out_peaks = np.zeros(total, np.float32)
    out_direct_peaks = np.zeros(total, np.float32)
    start = 0
    pbar = (
        tqdm(total=total, desc=progress_desc, mininterval=10)
        if progress_desc is not None
        else None
    )
    while start < total:
        q_src_idx = [[] for _ in sources]
        qloc_src_idx = [[] for _ in sources]
        cand_src_idx = [[] for _ in sources]
        r_src_idx = [[] for _ in sources]
        pair_count = 0
        end = start
        while end < total:
            m = int(mol_ids[end])
            lab = int(lab_ids[end])
            q_rows = mol_queries[m]
            ban = (
                banned[m]
                if banned is not None and m < len(banned)
                else np.zeros(0, np.int64)
            )
            cand_q = [[] for _ in sources]
            cand_qloc = [[] for _ in sources]
            cand_r = [[] for _ in sources]
            cand_pairs = 0
            if len(q_rows):
                qp_mask = query_peaks.positive[q_rows]
                pos_q = np.flatnonzero(qp_mask)
                neg_q = np.flatnonzero(~qp_mask)
                for s_i, src in enumerate(sources):
                    sl = src.slice_of(lab)
                    if sl.start == sl.stop:
                        continue
                    r_idx = np.arange(sl.start, sl.stop, dtype=np.int64)
                    if s_i == 0 and len(ban):
                        r_idx = r_idx[~np.isin(src.rows[r_idx], ban)]
                    if not len(r_idx):
                        continue
                    rp_mask = src.positive[r_idx]
                    pos_r = r_idx[rp_mask]
                    neg_r = r_idx[~rp_mask]
                    for q_sub, r_sub in ((pos_q, pos_r), (neg_q, neg_r)):
                        if len(q_sub) and len(r_sub):
                            nq, nr = len(q_sub), len(r_sub)
                            cand_q[s_i].append(np.repeat(q_rows[q_sub], nr))
                            cand_qloc[s_i].append(np.repeat(q_sub, nr))
                            cand_r[s_i].append(np.tile(r_sub, nq))
                            cand_pairs += nq * nr
            if pair_count and pair_count + cand_pairs > pair_budget:
                break
            local_c = end - start
            if cand_pairs:
                for s_i in range(len(sources)):
                    if cand_r[s_i]:
                        qs = np.concatenate(cand_q[s_i])
                        q_src_idx[s_i].append(qs)
                        qloc_src_idx[s_i].append(np.concatenate(cand_qloc[s_i]))
                        r_src_idx[s_i].append(np.concatenate(cand_r[s_i]))
                        cand_src_idx[s_i].append(np.full(len(qs), local_c, np.int64))
            pair_count += cand_pairs
            end += 1
        chunk_cands = end - start
        if pair_count:
            q_parts, qloc_parts, c_parts = [], [], []
            r_m_parts, r_w_parts, r_p_parts, r_a_parts = [], [], [], []
            for s_i, src in enumerate(sources):
                if not r_src_idx[s_i]:
                    continue
                q_parts.append(np.concatenate(q_src_idx[s_i]))
                qloc_parts.append(np.concatenate(qloc_src_idx[s_i]))
                c_parts.append(np.concatenate(cand_src_idx[s_i]))
                ri = np.concatenate(r_src_idx[s_i])
                uniq, inv = np.unique(ri, return_inverse=True)
                r_m_parts.append(np.asarray(src.mzs[uniq])[inv])
                r_w_parts.append(np.asarray(src.weights[uniq])[inv])
                r_p_parts.append(src.precursors[uniq][inv])
                r_a_parts.append(src.adducts[uniq][inv])
            all_q = np.concatenate(q_parts)
            d, s, sh, mn, pk, dpk = score_chunk(
                query_peaks.mzs[all_q],
                query_peaks.weights[all_q],
                query_peaks.precursors[all_q],
                query_peaks.adducts[all_q],
                np.concatenate(r_m_parts, axis=0),
                np.concatenate(r_w_parts, axis=0),
                np.concatenate(r_p_parts, axis=0),
                np.concatenate(r_a_parts, axis=0),
                np.concatenate(c_parts),
                np.concatenate(qloc_parts),
                chunk_cands,
                device,
            )
            out_direct[start:end] = d
            out_same[start:end] = s
            out_shifted[start:end] = sh
            out_mean[start:end] = mn
            out_peaks[start:end] = pk
            out_direct_peaks[start:end] = dpk
        if pbar is not None:
            pbar.update(chunk_cands)
        start = end
    if pbar is not None:
        pbar.close()
    return (
        out_direct,
        out_same,
        out_shifted,
        out_mean,
        out_peaks,
        out_direct_peaks,
    )


def write_library_match(
    root: Path,
    pack: Path,
    bank_peaks_path: Path,
    config,
    device: torch.device,
    extra_peaks_path: Path | None = None,
) -> None:
    from enveda_casmi.crossencoder.store import STRUCTURES, candidate_file
    from enveda_casmi.crossencoder.worlds import BANNED, load_banned, query_frame

    bank = BankPeaks.load(bank_peaks_path, is_extra=False)
    extra = (
        BankPeaks.load(extra_peaks_path, is_extra=True)
        if extra_peaks_path is not None
        else None
    )
    molecules, spectra = query_frame(root)
    query_peaks = prepare_query_peaks(spectra, config.spectra, QUERIES)
    mol_queries = [
        query_peaks.by_molecule.get(name, np.zeros(0, np.int64))
        for name in molecules["molecule_id"].to_list()
    ]
    banned = load_banned(root / BANNED)
    labelled = pl.read_parquet(root / STRUCTURES, columns=["labelled"])[
        "labelled"
    ].to_numpy()
    frames = []
    for world in range(2):
        path = pack / candidate_file(world)
        if path.exists():
            part = pl.read_parquet(path, columns=["molecule", "sid", "bank"]).filter(
                "bank"
            )
            if part.height:
                frames.append(part.select("molecule", "sid"))
    if not frames:
        empty = pl.DataFrame(
            schema={
                "molecule": pl.Int32,
                "sid": pl.Int32,
                **{name: pl.Float32 for name in LIBRARY_MATCH_BASE},
            }
        )
        staged = pack / f"{LIBRARY_MATCH_FILE}.partial"
        empty.write_parquet(staged)
        staged.rename(pack / LIBRARY_MATCH_FILE)
        return
    pairs = pl.concat(frames).unique().sort(["molecule", "sid"])
    mol_ids = pairs["molecule"].to_numpy().astype(np.int64)
    sids = pairs["sid"].to_numpy().astype(np.int64)
    lab_ids = labelled[sids].astype(np.int64)
    keep = lab_ids >= 0
    mol_ids, sids, lab_ids = mol_ids[keep], sids[keep], lab_ids[keep]
    sources = [bank] + ([] if extra is None else [extra])
    out_direct, out_same, out_shifted, out_mean, out_peaks, _ = score_candidate_pairs(
        query_peaks,
        mol_queries,
        mol_ids,
        lab_ids,
        sources,
        device,
        pair_budget=PAIR_BUDGET,
        banned=banned,
        progress_desc="library match",
    )
    result = pl.DataFrame(
        {
            "molecule": mol_ids.astype(np.int32),
            "sid": sids.astype(np.int32),
            "direct": out_direct,
            "same_adduct": out_same,
            "shifted": out_shifted,
            "query_mean": out_mean,
            "matched_peaks": out_peaks,
        }
    )
    staged = pack / f"{LIBRARY_MATCH_FILE}.partial"
    result.write_parquet(staged)
    staged.rename(pack / LIBRARY_MATCH_FILE)


def library_match_features(
    frame: pl.DataFrame, match_table: pl.DataFrame
) -> np.ndarray:
    joined = frame.select("molecule", "sid", "bank").join(
        match_table, on=["molecule", "sid"], how="left", maintain_order="left"
    )
    bank = joined["bank"].to_numpy()
    direct = np.where(bank, joined["direct"].fill_null(0.0).to_numpy(), 0.0)
    same = np.where(bank, joined["same_adduct"].fill_null(0.0).to_numpy(), 0.0)
    shifted = np.where(bank, joined["shifted"].fill_null(0.0).to_numpy(), 0.0)
    query_mean = np.where(bank, joined["query_mean"].fill_null(0.0).to_numpy(), 0.0)
    peaks = np.where(
        bank,
        np.log1p(np.maximum(joined["matched_peaks"].fill_null(0.0).to_numpy(), 0.0))
        / MATCH_PEAKS_SCALE,
        0.0,
    )
    best = np.minimum(np.maximum(direct, shifted), 1.0)
    has_score = bank & (best > 0)
    exactness = np.where(has_score, -np.log10(1.0 - best + EXACTNESS_FLOOR) / 3.0, 0.0)
    ranked = pl.DataFrame(
        {
            "molecule": joined["molecule"],
            "score": np.where(has_score, best, np.nan),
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
    other = np.where(best >= first, second, first)
    gap = np.where(has_score, best - other, 0.0)
    return np.stack(
        [direct, same, shifted, query_mean, peaks, exactness, gap], axis=1
    ).astype(np.float32)
