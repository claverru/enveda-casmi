import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from enveda_casmi.chemistry import metric_key
from enveda_casmi.crossencoder.extra import EXTRA_STRUCTURES
from enveda_casmi.crossencoder.library_match import (
    BANK_PEAKS_DIR,
    BankPeaks,
    prepare_query_peaks,
    score_candidate_pairs,
)
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_features
from enveda_casmi.inference.analogues import QUERIES

GUESSES = 25
SHIELD_PAIR_BUDGET = 65_536
MASS_TOLERANCE_PPM = 10.0
MASS_FLOOR_DA = 1e-4
SHIELD_DIRECT = 0.995
SHIELD_MIN_PEAKS = 8


def load_bank_catalog(
    structures_dir: Path, extra_peaks_path: Path | None
) -> tuple[np.ndarray, list[str], list[str]]:
    main = (
        pl.read_parquet(
            structures_dir / "structures.parquet",
            columns=["structure", "metric_key", "smiles", "mass"],
        )
        .with_columns(pl.col("structure").cast(pl.Int64))
        .sort("structure")
    )
    if extra_peaks_path is not None and (extra_peaks_path / EXTRA_STRUCTURES).exists():
        extra = (
            pl.read_parquet(
                extra_peaks_path / EXTRA_STRUCTURES,
                columns=["structure", "metric_key", "smiles", "mass"],
            )
            .with_columns(pl.col("structure").cast(pl.Int64))
            .sort("structure")
        )
        table = pl.concat([main, extra]).sort("structure")
    else:
        table = main
    return (
        table["mass"].to_numpy().astype(np.float64),
        table["metric_key"].to_list(),
        table["smiles"].to_list(),
    )


def match_top_hits(
    data_root: Path,
    config,
    molecule_ids: list[str],
    bank_peaks_path: Path,
    device: torch.device,
    extra_peaks_path: Path | None = None,
    ppm: float = MASS_TOLERANCE_PPM,
    min_peaks: int = SHIELD_MIN_PEAKS,
) -> dict[str, dict]:
    if not molecule_ids:
        return {}
    bank = BankPeaks.load(bank_peaks_path, is_extra=False)
    has_extra = (
        extra_peaks_path is not None and (extra_peaks_path / BANK_PEAKS_DIR).is_dir()
    )
    extra = BankPeaks.load(extra_peaks_path, is_extra=True) if has_extra else None
    masses, keys, smiles = load_bank_catalog(
        config.structures_dir, extra_peaks_path if has_extra else None
    )
    active = np.zeros(len(masses), dtype=bool)
    active[: bank.structures] |= np.diff(bank.offsets) > 0
    if extra is not None:
        active[: extra.structures] |= np.diff(extra.offsets) > 0
    active_labs = np.flatnonzero(active)
    if not len(active_labs):
        return {}
    order = np.argsort(masses[active_labs])
    sorted_masses = masses[active_labs][order]
    sorted_labs = active_labs[order]

    wanted = set(molecule_ids)
    test_path = data_root / "test.parquet"
    schema = pl.read_parquet_schema(test_path)
    cols = ["molecule_id", *PEAK_COLUMNS]
    if "ionization_mode" in schema and "ionization_mode" not in cols:
        cols.append("ionization_mode")
    spectra = spectrum_features(
        pl.scan_parquet(test_path)
        .select(cols)
        .filter(pl.col("molecule_id").is_in(list(wanted)))
        .collect()
    )
    if spectra.is_empty():
        return {}
    mol_mass_df = spectra.group_by("molecule_id", maintain_order=True).agg(
        mass=pl.col("neutral_mass").median()
    )
    mol_masses = dict(
        zip(
            mol_mass_df["molecule_id"].to_list(),
            mol_mass_df["mass"].to_list(),
            strict=True,
        )
    )
    query_peaks = prepare_query_peaks(spectra, config.spectra, QUERIES)
    mol_queries = query_peaks.by_molecule
    del spectra
    gc.collect()

    present = [
        name
        for name in molecule_ids
        if name in mol_queries
        and mol_masses.get(name) is not None
        and np.isfinite(float(mol_masses[name]))
    ]
    cand_mols, cand_labs = [], []
    for m_idx, name in enumerate(present):
        mass = float(mol_masses[name])
        tol = max(mass * ppm * 1e-6, MASS_FLOOR_DA)
        lo = int(np.searchsorted(sorted_masses, mass - tol, side="left"))
        hi = int(np.searchsorted(sorted_masses, mass + tol, side="right"))
        if hi > lo:
            cand_mols.append(np.full(hi - lo, m_idx, dtype=np.int32))
            cand_labs.append(sorted_labs[lo:hi].astype(np.int64))
    if not cand_mols:
        return {}
    all_m = np.concatenate(cand_mols)
    all_l = np.concatenate(cand_labs)
    sources = [bank] + ([] if extra is None else [extra])
    out_d, out_s, out_sh, out_mn, _, out_pk = score_candidate_pairs(
        query_peaks,
        [mol_queries[name] for name in present],
        all_m,
        all_l,
        sources,
        device,
        pair_budget=SHIELD_PAIR_BUDGET,
    )

    positive = np.flatnonzero((out_d > 0) | (out_sh > 0))
    if not len(positive):
        return {}
    frame = pl.DataFrame(
        {
            "m_idx": all_m[positive],
            "lab": all_l[positive].astype(np.int32),
            "metric_key": [keys[int(i)] for i in all_l[positive]],
            "direct": out_d[positive],
            "same_adduct": out_s[positive],
            "shifted": out_sh[positive],
            "query_mean": out_mn[positive],
            "matched_peaks": out_pk[positive],
        }
    )
    agg = (
        frame.sort(
            ["m_idx", "metric_key", "direct", "query_mean", "matched_peaks"],
            descending=[False, False, True, True, True],
        )
        .group_by(["m_idx", "metric_key"], maintain_order=True)
        .agg(
            lab=pl.col("lab").first(),
            direct=pl.col("direct").max(),
            same_adduct=pl.col("same_adduct").max(),
            shifted=pl.col("shifted").max(),
            query_mean=pl.col("query_mean").max(),
            matched_peaks=pl.col("matched_peaks").first(),
        )
        .with_columns(best=pl.max_horizontal("direct", "shifted"))
        .sort(
            ["m_idx", "direct", "query_mean", "matched_peaks"],
            descending=[False, True, True, True],
        )
        .with_columns(rank=pl.int_range(1, pl.len() + 1).over("m_idx"))
    )
    top1 = agg.filter(pl.col("rank") == 1).drop("rank")
    top2 = agg.filter(pl.col("rank") == 2).select(
        "m_idx", sec_direct=pl.col("direct"), sec_best=pl.col("best")
    )
    joined = top1.join(top2, on="m_idx", how="left").with_columns(
        dir_gap=pl.col("direct") - pl.col("sec_direct").fill_null(0.0),
        best_gap=pl.col("best") - pl.col("sec_best").fill_null(0.0),
    )
    hits: dict[str, dict] = {}
    for row in joined.iter_rows(named=True):
        lab = int(row["lab"])
        hits[present[int(row["m_idx"])]] = {
            "labelled": lab,
            "metric_key": row["metric_key"],
            "smiles": smiles[lab],
            "from_extra": lab >= bank.structures,
            "direct": float(row["direct"]),
            "same_adduct": float(row["same_adduct"]),
            "shifted": float(row["shifted"]),
            "best": float(row["best"]),
            "query_mean": float(row["query_mean"]),
            "matched_peaks": float(row["matched_peaks"]),
            "dir_gap": float(row["dir_gap"]),
            "best_gap": float(row["best_gap"]),
        }
    return hits


def promote_rank1(item, hit_smiles: str, hit_key: str, direct: float) -> tuple[object, bool]:
    is_ranked = hasattr(item, "smiles")
    old_smiles = list(item.smiles) if is_ranked else list(item)
    old_keys = [metric_key(text) for text in old_smiles]
    if old_keys and old_keys[0] == hit_key:
        if not is_ranked:
            return old_smiles, False
        return (
            type(item)(
                old_smiles,
                np.asarray(item.scores, dtype=np.float32),
                None if item.vote is None else np.asarray(item.vote, dtype=np.float32),
                item.logsumexp,
                max(item.spectral_top, direct),
            ),
            False,
        )
    keep_idx = [i for i, k in enumerate(old_keys) if k != hit_key]
    new_smiles = [hit_smiles, *[old_smiles[i] for i in keep_idx]][:GUESSES]
    if not is_ranked:
        return new_smiles, True
    old_scores = np.asarray(item.scores, dtype=np.float32)
    old_vote = None if item.vote is None else np.asarray(item.vote, dtype=np.float32)
    top_score = float(old_scores[0]) + 10.0 if len(old_scores) else 10.0
    new_scores = np.asarray(
        [top_score, *[float(old_scores[i]) for i in keep_idx]], dtype=np.float32
    )[:GUESSES]
    new_vote = (
        None
        if old_vote is None
        else np.asarray(
            [0.0, *[float(old_vote[i]) for i in keep_idx]], dtype=np.float32
        )[:GUESSES]
    )
    new_lse = float(
        new_scores.max() + np.log(np.exp(new_scores - new_scores.max()).sum())
    )
    return (
        type(item)(
            new_smiles, new_scores, new_vote, new_lse, max(item.spectral_top, direct)
        ),
        True,
    )


def apply_library_shield(
    data_root: Path,
    config,
    ranked: dict,
    bank_peaks_path: Path,
    device: torch.device,
    extra_peaks_path: Path | None = None,
    min_direct: float = SHIELD_DIRECT,
    min_peaks: int = SHIELD_MIN_PEAKS,
    ppm: float = MASS_TOLERANCE_PPM,
) -> tuple[dict, dict]:
    hits = match_top_hits(
        data_root,
        config,
        list(ranked.keys()),
        bank_peaks_path,
        device,
        extra_peaks_path=extra_peaks_path,
        ppm=ppm,
        min_peaks=min_peaks,
    )
    updated = dict(ranked)
    stats = {
        "lists": len(ranked),
        "matched": len(hits),
        "r1_triggered": 0,
        "r1_changed": 0,
        "r1_from_extra": 0,
    }
    for name, item in ranked.items():
        hit = hits.get(name)
        if hit is None:
            continue
        if (
            hit["direct"] >= min_direct
            and hit["matched_peaks"] >= min_peaks
            and hit["dir_gap"] > 0
        ):
            stats["r1_triggered"] += 1
            if hit["from_extra"]:
                stats["r1_from_extra"] += 1
            new_item, changed = promote_rank1(
                item, hit["smiles"], hit["metric_key"], hit["direct"]
            )
            if changed:
                stats["r1_changed"] += 1
            updated[name] = new_item
    print(json.dumps({"library_shield": stats}), flush=True)
    return updated, stats
