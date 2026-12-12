import json
import math
import multiprocessing
import time
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from torch.utils.data import Dataset, Sampler

from enveda_casmi.chemistry import SHIFTS, metric_key, morgan_generator, split_hash
from enveda_casmi.crossencoder.derivatives import TRANSFORMS
from enveda_casmi.data.spectra import mass_corrections
from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.specflux.chemistry import (
    ACTIVATION_TO_ID,
    ADDUCT_TO_ID,
    ELEMENT_TO_ID,
    FRAG_SCALARS_DIM,
    INSTRUMENT_TO_ID,
    MAX_ATOMS,
    MAX_CARRIERS,
    MAX_CUTS,
    NUM_DH,
    OTHER_ELEMENT,
    PRECURSOR_SHIFT_TABLE,
    TEST_ADDUCTS,
    ChannelCVocab,
    CleavedMol,
    MolGraph,
    SparseSpecLayout,
    bucket_width,
    build_sparse_layout,
    cleave_lability_sorted,
    featurize_molecule,
)

MAX_BUNDLES_PER_EPOCH = 250_000
MAX_SPECTRA_PER_BUNDLE = 4
MAX_CE_STEPS = 5
MAX_OBS_PEAKS = 128
PRECURSOR_TOL_DA = 0.015
MIN_PEAKS = 3
MAX_PRECURSOR_PPM = 20.0
TOP_C_FRAGS = 2048
TOP_C_NLS = 1024
E180_MAX_SHARE = 0.20

REGIO_TRANSFORM_PAIRS = (
    (0, 1),
    (2, 3),
    (4, 5),
    (4, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
    (17, 18),
    (19, 20),
    (21, 22),
    (23, 24),
    (25, 26),
    (27, 28),
    (29, 30),
    (31, 32),
    (33, 34),
    (35, 36),
    (37, 38),
    (39, 40),
    (41, 42),
    (43, 44),
    (45, 46),
    (47, 48),
)


@cache
def _compiled_regio_pairs() -> tuple[tuple, ...]:
    return tuple(
        (
            AllChem.ReactionFromSmarts(TRANSFORMS[inv_idx][1]),
            AllChem.ReactionFromSmarts(TRANSFORMS[fwd_idx][1]),
        )
        for inv_idx, fwd_idx in REGIO_TRANSFORM_PAIRS
    )


def find_prepared_dir(data_root: Path, prefix: str) -> Path:
    prepared = data_root / "prepared"
    exact = prepared / prefix
    if exact.exists():
        return exact
    matches = sorted(prepared.glob(f"{prefix}-*"))
    if not matches:
        raise FileNotFoundError(
            f"Missing prepared directory matching {prefix} under {prepared}"
        )
    return matches[0]


def classify_instrument(instrument_type: str | None, timstof_flag: bool = False) -> int:
    if timstof_flag:
        return INSTRUMENT_TO_ID["QTOF_timsTOF"]
    text = (instrument_type or "").strip().lower()
    if not text:
        return INSTRUMENT_TO_ID["Unknown"]
    if any(tok in text for tok in ("tims", "qtof", "tof")):
        return INSTRUMENT_TO_ID["QTOF_timsTOF"]
    if any(tok in text for tok in ("orbitrap", "qft", "itft", "ft", "orbit")):
        return INSTRUMENT_TO_ID["Orbitrap"]
    return INSTRUMENT_TO_ID["Unknown"]


def _corrected_monomer_adducts(rows: pl.DataFrame, max_ppm: float) -> pl.DataFrame:
    shifts = np.array([SHIFTS[name] for name in TEST_ADDUCTS], dtype=np.float64)
    polarities = np.array([1 if name.endswith("+") else -1 for name in TEST_ADDUCTS])
    adducts = rows["adduct_id"].to_numpy().astype(np.int64)
    precursors = rows["precursor_mz"].to_numpy().astype(np.float64)
    masses = rows["mass"].to_numpy().astype(np.float64)
    known = (adducts >= 0) & (adducts < len(TEST_ADDUCTS))
    labelled = np.where(known, adducts, 0)
    implied = precursors[:, None] - shifts[None, :]
    errors = np.abs(implied - masses[:, None]) / np.maximum(masses[:, None], 1.0) * 1e6
    errors[polarities[None, :] != polarities[labelled][:, None]] = np.inf
    current = errors[np.arange(len(rows)), labelled]
    best = errors.argmin(axis=1)
    relabel = known & (current > max_ppm) & (errors.min(axis=1) <= max_ppm)
    adducts = np.where(relabel, best, adducts)
    chosen = np.where(known, adducts, 0)
    neutral = np.where(
        known, implied[np.arange(len(rows)), chosen], rows["neutral_mass"].to_numpy()
    )
    return rows.with_columns(
        adduct_id=pl.Series(adducts).cast(rows["adduct_id"].dtype),
        neutral_mass=pl.Series(neutral),
    )


TAUTOMER_ENUM = rdMolStandardize.TautomerEnumerator()
TAUTOMER_ENUM.SetMaxTautomers(64)
TAUTOMER_ENUM.SetMaxTransforms(64)


def _bounded_tautomer_ik14(mol: Chem.Mol) -> str | None:
    try:
        m_copy = Chem.Mol(mol)
        Chem.RemoveStereochemistry(m_copy)
        canon = TAUTOMER_ENUM.Canonicalize(m_copy)
        ik = Chem.MolToInchiKey(canon)
        return ik[:14] if ik and len(ik) >= 14 else None
    except (ValueError, RuntimeError, TypeError):
        return None


def banned_keys_for_fold(
    fold: int, data_root: Path, outputs_root: Path | None = None
) -> set[str]:
    if outputs_root is None:
        outputs_root = data_root.parent / "outputs"
    roles_dir = find_prepared_dir(data_root, "roles-v2")
    roles_path = (
        roles_dir / "roles.parquet"
        if fold == 0
        else roles_dir / f"fold-{fold}" / "roles.parquet"
    )
    roles = pl.read_parquet(roles_path, columns=["role", "metric_key", "raw_keys"])
    held = roles.filter(pl.col("role") == "hold-out")
    banned: set[str] = set()
    for mk in held["metric_key"].drop_nulls().to_list():
        if len(mk) >= 14:
            banned.add(mk[:14])
    for rk in held["raw_keys"].explode().drop_nulls().to_list():
        if len(rk) >= 14:
            banned.add(rk[:14])

    ood_path = find_prepared_dir(data_root, "bench-ood-keys") / "keys.parquet"
    if not ood_path.exists():
        raise FileNotFoundError(f"Missing required OOD keys file: {ood_path}")
    for ik in (
        pl.read_parquet(ood_path, columns=["ik14"])["ik14"].drop_nulls().to_list()
    ):
        if len(ik) >= 14:
            banned.add(ik[:14])

    precomputed_smis: dict[str, str] = {}
    for tm_bench in ("bench-main", "bench-ead-confirm"):
        meta_path = (
            outputs_root / "experiments" / "team-merge" / tm_bench / "metadata.parquet"
        )
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Missing required team-merge OOD metadata: {meta_path}"
            )
        meta = pl.read_parquet(
            meta_path,
            columns=["metric_key", "raw_ik14", "metric_key_rdkit26", "smiles"],
        )
        for mk, rik, mk26, smi in meta.iter_rows():
            for val in (mk, rik, mk26):
                if val and len(val) >= 14:
                    banned.add(val[:14])
            if smi and mk26 and len(mk26) >= 14:
                precomputed_smis[smi] = mk26[:14]

    for bench in ("bench-ead", "bench-multims2", "bench-ext"):
        mol_path = data_root / "prepared" / bench / "molecules.parquet"
        if not mol_path.exists():
            raise FileNotFoundError(f"Missing required OOD molecules file: {mol_path}")
        bmols = pl.read_parquet(mol_path, columns=["metric_key", "smiles"])
        for mk, smi in bmols.iter_rows():
            if mk and len(mk) >= 14:
                banned.add(mk[:14])
            if not smi:
                continue
            if smi in precomputed_smis:
                banned.add(precomputed_smis[smi])
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                try:
                    ik = Chem.MolToInchiKey(mol)
                    if ik and len(ik) >= 14:
                        banned.add(ik[:14])
                except (ValueError, RuntimeError):
                    pass
                if smi not in precomputed_smis:
                    tik = _bounded_tautomer_ik14(mol)
                    if tik is not None:
                        banned.add(tik)

    all_rows = roles.select(["metric_key", "raw_keys"]).to_dicts()
    while True:
        added = False
        for row in all_rows:
            mk = row["metric_key"] or ""
            rks = row["raw_keys"] or []
            row_keys = [k[:14] for k in [mk, *rks] if k and len(k) >= 14]
            if any(k in banned for k in row_keys):
                for k in row_keys:
                    if k not in banned:
                        banned.add(k)
                        added = True
        if not added:
            break
    return banned


def _parse_ce_list(raw_val: str) -> list[float]:
    cleaned = raw_val.strip().strip("[]")
    if not cleaned:
        return [-1.0]
    vals = []
    for part in cleaned.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            v = float(part)
            if np.isfinite(v) and v >= 0:
                vals.append(v)
        except ValueError:
            continue
    return vals[:MAX_CE_STEPS] if vals else [-1.0]


def _truncate_ce_steps(steps: list[float] | None, fallback: float) -> list[float]:
    valid = (
        [float(v) for v in steps if v is not None and np.isfinite(v) and v >= 0]
        if steps
        else []
    )
    if not valid:
        if np.isfinite(fallback) and fallback >= 0:
            return [float(fallback)]
        return [-1.0]
    if len(valid) <= MAX_CE_STEPS:
        return valid
    idx = np.linspace(0, len(valid) - 1, MAX_CE_STEPS, dtype=int)
    return [valid[i] for i in idx]


def load_multims2_mgf(
    mgf_path: Path, banned_keys: set[str]
) -> tuple[pl.DataFrame, list[np.ndarray], list[np.ndarray]]:
    if not mgf_path.exists():
        empty = pl.DataFrame(
            schema={
                "smiles": pl.String,
                "metric_key": pl.String,
                "inchikey14": pl.String,
                "adduct_id": pl.Int8,
                "activation_id": pl.Int8,
                "instrument_id": pl.Int8,
                "precursor_mz": pl.Float64,
                "ce_steps": pl.List(pl.Float64),
                "ingest_lib": pl.String,
                "coconut": pl.Boolean,
                "mass": pl.Float64,
            }
        )
        return empty, [], []

    smiles_cache: dict[str, tuple[str | None, float]] = {}
    records: list[dict] = []
    peak_mzs: list[np.ndarray] = []
    peak_ints: list[np.ndarray] = []

    meta: dict[str, str] = {}
    mzs_buf: list[float] = []
    ints_buf: list[float] = []
    in_ion = False

    def flush_ion() -> None:
        adduct = meta.get("ADDUCT", "").strip()
        if adduct not in ADDUCT_TO_ID:
            return
        frag_method = meta.get("FRAGMENTATION_METHOD", "").strip().upper()
        if frag_method not in ACTIVATION_TO_ID:
            return
        if len(mzs_buf) < MIN_PEAKS:
            return
        smi = meta.get("SMILES", "").strip()
        if not smi:
            return
        inchiaux = meta.get("INCHIAUX", "").strip()
        ik14 = inchiaux[:14] if len(inchiaux) >= 14 else ""
        if ik14 and ik14 in banned_keys:
            return
        if smi not in smiles_cache:
            mk = metric_key(smi)
            mol = Chem.MolFromSmiles(smi)
            mass_val = float(Descriptors.ExactMolWt(mol)) if mol is not None else 0.0
            canon_smi = (
                Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else smi
            )
            smiles_cache[smi] = (mk, mass_val, canon_smi)
        mk, mass_val, canon_smi = smiles_cache[smi]
        if mk is None or len(mk) < 14 or mk[:14] in banned_keys:
            return
        if not ik14:
            ik14 = mk[:14]
        try:
            prec_mz = float(meta.get("PRECURSOR_MZ", "0"))
        except ValueError:
            return
        if not np.isfinite(prec_mz) or prec_mz <= 0:
            return
        adduct_id = ADDUCT_TO_ID[adduct]
        implied_mass = prec_mz - float(PRECURSOR_SHIFT_TABLE[adduct_id])
        if mass_val > 0:
            ppm = abs(implied_mass - mass_val) / mass_val * 1e6
            if ppm > MAX_PRECURSOR_PPM:
                return
        mz_arr = np.asarray(mzs_buf, dtype=np.float32)
        in_arr = np.asarray(ints_buf, dtype=np.float32)
        keep = (
            np.isfinite(mz_arr)
            & np.isfinite(in_arr)
            & (mz_arr > 0)
            & (in_arr > 0)
            & (mz_arr <= prec_mz + 2.0)
        )
        if int(keep.sum()) < MIN_PEAKS:
            return
        mz_arr = mz_arr[keep]
        in_arr = in_arr[keep]
        in_arr = in_arr / max(float(in_arr.max()), 1e-12)
        if len(mz_arr) > MAX_OBS_PEAKS:
            top = np.argsort(-in_arr)[:MAX_OBS_PEAKS]
            top = top[np.argsort(mz_arr[top])]
            mz_arr = mz_arr[top]
            in_arr = in_arr[top]
        else:
            order = np.argsort(mz_arr)
            mz_arr = mz_arr[order]
            in_arr = in_arr[order]

        ce_steps = _parse_ce_list(meta.get("COLLISION_ENERGY", ""))
        inst_id = classify_instrument(
            meta.get("INSTRUMENT_TYPE", ""), timstof_flag=False
        )
        records.append(
            {
                "smiles": canon_smi,
                "metric_key": mk,
                "inchikey14": ik14,
                "adduct_id": adduct_id,
                "activation_id": ACTIVATION_TO_ID[frag_method],
                "instrument_id": inst_id,
                "precursor_mz": prec_mz,
                "ce_steps": ce_steps,
                "ingest_lib": f"multims2-{frag_method.lower()}",
                "coconut": False,
                "mass": mass_val if mass_val > 0 else implied_mass,
            }
        )
        peak_mzs.append(mz_arr)
        peak_ints.append(in_arr)

    with mgf_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line == "BEGIN IONS":
                meta = {}
                mzs_buf = []
                ints_buf = []
                in_ion = True
                continue
            if line == "END IONS":
                if in_ion:
                    flush_ion()
                in_ion = False
                continue
            if not in_ion:
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
            else:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        mzs_buf.append(float(parts[0]))
                        ints_buf.append(float(parts[1]))
                    except ValueError:
                        continue

    df = pl.DataFrame(
        records,
        schema={
            "smiles": pl.String,
            "metric_key": pl.String,
            "inchikey14": pl.String,
            "adduct_id": pl.Int8,
            "activation_id": pl.Int8,
            "instrument_id": pl.Int8,
            "precursor_mz": pl.Float64,
            "ce_steps": pl.List(pl.Float64),
            "ingest_lib": pl.String,
            "coconut": pl.Boolean,
            "mass": pl.Float64,
        },
    )
    return df, peak_mzs, peak_ints


@dataclass
class SpectrumBundleStore:
    bundles: list[dict]
    spec_mzs: np.ndarray
    spec_ints: np.ndarray
    mplex_mzs: np.ndarray | None
    mplex_ints: np.ndarray | None
    extra_mzs: list[np.ndarray]
    extra_ints: list[np.ndarray]
    weights: np.ndarray
    banned_keys: set[str]
    vocab_c: ChannelCVocab | None = None

    def get_spectrum_peaks(
        self, source: int, row_idx: int, peak_shift: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        if source == 0:
            m = self.spec_mzs[row_idx]
            i = self.spec_ints[row_idx]
            v = (m > 0) & (i > 0)
            mz = m[v].astype(np.float32)
            if peak_shift != 0.0:
                mz = mz + np.float32(peak_shift)
            return mz, i[v].astype(np.float32)
        if source == 1:
            m = self.mplex_mzs[row_idx]
            i = self.mplex_ints[row_idx]
            v = (m > 0) & (i > 0)
            return m[v].astype(np.float32), i[v].astype(np.float32)
        return self.extra_mzs[row_idx], self.extra_ints[row_idx]


def _filter_peaks_arr(
    mzs: np.ndarray, ints: np.ndarray, prec_mz: float
) -> tuple[np.ndarray, np.ndarray, float, float]:
    valid = (
        np.isfinite(mzs)
        & np.isfinite(ints)
        & (mzs > 0)
        & (ints > 0)
        & (mzs <= prec_mz + 2.0)
    )
    if not valid.any():
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            0.0,
            1.0,
        )
    m = mzs[valid].astype(np.float64)
    v = ints[valid].astype(np.float64)
    base = max(float(v.max()), 1e-12)
    v_rel = v / base

    if len(m) > MAX_OBS_PEAKS:
        top = np.argsort(-v_rel)[:MAX_OBS_PEAKS]
        top = top[np.argsort(m[top])]
        m = m[top]
        v_rel = v_rel[top]
    else:
        order = np.argsort(m)
        m = m[order]
        v_rel = v_rel[order]

    total_sum = max(float(v_rel.sum()), 1e-12)
    p_obs = v_rel / total_sum
    prec_mask = np.abs(m - prec_mz) <= PRECURSOR_TOL_DA
    prec_share = float(p_obs[prec_mask].sum()) if prec_mask.any() else 0.0
    tau_m = float(v_rel.min()) if len(v_rel) else 1.0
    return m.astype(np.float32), p_obs.astype(np.float32), prec_share, tau_m


def _compute_bundle_weights(bundles: list[dict]) -> np.ndarray:
    mk_counts: dict[str, int] = {}
    for b in bundles:
        mk_counts[b["mk14"]] = mk_counts.get(b["mk14"], 0) + 1

    weights = np.empty(len(bundles), dtype=np.float64)
    is_e180 = np.zeros(len(bundles), dtype=bool)
    for idx, b in enumerate(bundles):
        w = 1.0 / max(mk_counts[b["mk14"]], 1)
        if b["coconut"]:
            w *= 2.5
        if b["n_free"]:
            w *= 3.0
        if b["mass"] >= 450.0:
            w *= 2.0
        if b["adduct_id"] != 0:
            w *= 2.5
        if b["activation_id"] == 1:
            w *= 4.0
        weights[idx] = w
        is_e180[idx] = b["ingest_lib"] == "enveda-180"

    if is_e180.any() and (~is_e180).any():
        e180_sum = float(weights[is_e180].sum())
        other_sum = float(weights[~is_e180].sum())
        max_e180 = other_sum * (E180_MAX_SHARE / (1.0 - E180_MAX_SHARE))
        if e180_sum > max_e180 and e180_sum > 0:
            weights[is_e180] *= max_e180 / e180_sum

    if len(weights):
        weights /= float(weights.sum())
    return weights


def _build_bundles_from_rows(
    rows: list[dict], banned_keys: set[str]
) -> tuple[list[dict], np.ndarray]:
    grouped: dict[str, list[dict]] = {}
    for r in rows:
        mk14 = r["metric_key"][:14]
        ik14 = r["inchikey14"][:14]
        if mk14 in banned_keys or ik14 in banned_keys:
            continue
        bkey = (
            f"{mk14}|{int(r['adduct_id'])}|{r['ingest_lib']}|"
            f"{int(r['activation_id'])}|{int(r['instrument_id'])}"
        )
        grouped.setdefault(bkey, []).append(r)

    bundles: list[dict] = []
    for bkey in sorted(grouped.keys()):
        items = grouped[bkey]
        items_sorted = sorted(
            items,
            key=lambda x: (
                0 if any(c >= 0 for c in x["ce_steps"]) else 1,
                float(np.mean([c for c in x["ce_steps"] if c >= 0] or [0.0])),
                int(x["source"]),
                int(x["row"]),
            ),
        )
        if len(items_sorted) > MAX_SPECTRA_PER_BUNDLE:
            pick = np.linspace(
                0, len(items_sorted) - 1, MAX_SPECTRA_PER_BUNDLE, dtype=int
            )
            items = [items_sorted[i] for i in pick]
        else:
            items = items_sorted
        first = items[0]
        mk14 = first["metric_key"][:14]
        bundles.append(
            {
                "bundle_key": bkey,
                "smiles": first["smiles"],
                "metric_key": first["metric_key"],
                "mk14": mk14,
                "inchikey14": first["inchikey14"][:14],
                "adduct_id": int(first["adduct_id"]),
                "activation_id": int(first["activation_id"]),
                "instrument_id": int(first["instrument_id"]),
                "ingest_lib": str(first["ingest_lib"]),
                "coconut": bool(first["coconut"]),
                "n_free": bool(first["n_free"]),
                "mass": float(first["mass"]),
                "num_atoms": int(first["num_atoms"]),
                "precursor_mz": float(first["precursor_mz"]),
                "spectra": [
                    {
                        "source": int(it["source"]),
                        "row": int(it["row"]),
                        "ce_steps": list(it["ce_steps"]),
                        "precursor_mz": float(it["precursor_mz"]),
                        "peak_shift": float(it.get("peak_shift", 0.0)),
                    }
                    for it in items
                ],
            }
        )

    weights = _compute_bundle_weights(bundles)
    return bundles, weights


def split_val_bundles(
    store: SpectrumBundleStore,
    val_frac: float = 0.01,
    max_val: int = 1024,
) -> tuple[SpectrumBundleStore, SpectrumBundleStore]:
    all_mks = sorted({b["mk14"] for b in store.bundles})
    val_mks = {mk for mk in all_mks if (split_hash(mk) % 1000) < round(val_frac * 1000)}
    if len(val_mks) > max_val:
        val_mks = set(sorted(val_mks, key=split_hash)[:max_val])
    train_b = [b for b in store.bundles if b["mk14"] not in val_mks]
    val_b = [b for b in store.bundles if b["mk14"] in val_mks]
    train_store = SpectrumBundleStore(
        bundles=train_b,
        spec_mzs=store.spec_mzs,
        spec_ints=store.spec_ints,
        mplex_mzs=store.mplex_mzs,
        mplex_ints=store.mplex_ints,
        extra_mzs=store.extra_mzs,
        extra_ints=store.extra_ints,
        weights=_compute_bundle_weights(train_b),
        banned_keys=store.banned_keys,
        vocab_c=store.vocab_c,
    )
    val_store = SpectrumBundleStore(
        bundles=val_b,
        spec_mzs=store.spec_mzs,
        spec_ints=store.spec_ints,
        mplex_mzs=store.mplex_mzs,
        mplex_ints=store.mplex_ints,
        extra_mzs=store.extra_mzs,
        extra_ints=store.extra_ints,
        weights=_compute_bundle_weights(val_b),
        banned_keys=store.banned_keys,
        vocab_c=store.vocab_c,
    )
    return train_store, val_store


def load_fold_training_bundles(
    fold: int,
    data_root: Path,
    include_multiplex: bool = True,
    include_multims2: bool = True,
    max_raw_rows: int | None = None,
    outputs_root: Path | None = None,
    banned: set[str] | None = None,
) -> SpectrumBundleStore:
    if banned is None:
        banned = banned_keys_for_fold(fold, data_root, outputs_root=outputs_root)
    spec_dir = find_prepared_dir(data_root, "spectra-v3")
    struct_dir = find_prepared_dir(data_root, "structures-v2")
    roles_dir = find_prepared_dir(data_root, "roles-v2")
    roles_path = (
        roles_dir / "roles.parquet"
        if fold == 0
        else roles_dir / f"fold-{fold}" / "roles.parquet"
    )

    roles = (
        pl.read_parquet(
            roles_path,
            columns=[
                "structure",
                "metric_key",
                "smiles",
                "mass",
                "coconut",
                "role",
                "multiplex",
            ],
        )
        .filter((pl.col("role") == "training") & (~pl.col("multiplex")))
        .with_columns(pl.col("metric_key").str.slice(0, 14).alias("mk14"))
        .filter(~pl.col("mk14").is_in(list(banned)))
    )
    labels = pl.read_parquet(
        struct_dir / "labels.parquet", columns=["normalized_smiles", "structure"]
    )

    spec = pl.read_parquet(spec_dir / "spectra.parquet")
    if max_raw_rows is not None and max_raw_rows < len(spec):
        step = max(1, len(spec) // max_raw_rows)
        spec = spec.gather_every(step).head(max_raw_rows)
    raw_train = (
        pl.scan_parquet(data_root / "raw" / "train.parquet")
        .select(["inchikey14", "instrument_type", "collision_energy_ev"])
        .collect()
        .with_row_index("row")
        .with_columns(pl.col("row").cast(spec["row"].dtype))
    )

    joined = (
        spec.join(raw_train, on="row", how="inner")
        .join(labels, on="normalized_smiles", how="inner")
        .join(roles, on="structure", how="inner")
        .filter(
            pl.col("adduct_id").is_in(list(range(len(TEST_ADDUCTS)))),
            pl.col("count") >= MIN_PEAKS,
            ~pl.col("inchikey14").str.slice(0, 14).is_in(list(banned)),
        )
        .sort("row")
    )
    joined = mass_corrections(joined).with_columns(
        precursor_mz=(pl.col("precursor_mz") + pl.col("precursor_shift"))
    )
    joined = _corrected_monomer_adducts(joined, MAX_PRECURSOR_PPM).filter(
        pl.col("adduct_id").is_in(list(range(len(TEST_ADDUCTS)))),
        ((pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6)
        <= MAX_PRECURSOR_PPM,
    )

    peak_hashes_path = spec_dir / "peak_hashes.npy"
    if peak_hashes_path.exists():
        ph = np.load(peak_hashes_path, mmap_mode="r")[joined["row"].to_numpy()]
        joined = (
            joined.with_columns(pl.Series("peak_hash", ph))
            .unique(["structure", "peak_hash"], keep="first", maintain_order=True)
            .drop("peak_hash")
        )

    mol_info_cache: dict[str, tuple[int, bool, str]] = {}

    def mol_info(smi: str) -> tuple[int, bool, str]:
        if smi not in mol_info_cache:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                mol_info_cache[smi] = (0, False, "")
            else:
                raw_ik14 = ""
                try:
                    ik = Chem.MolToInchiKey(mol)
                    if ik and len(ik) >= 14:
                        raw_ik14 = ik[:14]
                except (ValueError, RuntimeError):
                    pass
                mol = Chem.RemoveHs(mol)
                n = mol.GetNumAtoms() if len(Chem.GetMolFrags(mol)) == 1 else 0
                n_free = all(a.GetAtomicNum() != 7 for a in mol.GetAtoms())
                mol_info_cache[smi] = (n, n_free, raw_ik14)
        return mol_info_cache[smi]

    rows: list[dict] = []
    for r in joined.select(
        [
            "row",
            "smiles",
            "metric_key",
            "inchikey14",
            "adduct_id",
            "instrument_type",
            "timstof",
            "energy",
            "collision_energy_ev",
            "ingest_lib",
            "coconut",
            "mass",
            "precursor_mz",
            "peak_shift",
        ]
    ).iter_rows(named=True):
        n_at, is_n_free, raw_ik14 = mol_info(r["smiles"])
        if n_at < 1 or n_at > 96 or (raw_ik14 and raw_ik14 in banned):
            continue
        rows.append(
            {
                "source": 0,
                "row": int(r["row"]),
                "smiles": r["smiles"],
                "metric_key": r["metric_key"],
                "inchikey14": r["inchikey14"] or r["metric_key"][:14],
                "adduct_id": int(r["adduct_id"]),
                "activation_id": 0,
                "instrument_id": classify_instrument(
                    r["instrument_type"], bool((r["timstof"] or 0.0) > 0.5)
                ),
                "ce_steps": _truncate_ce_steps(
                    r["collision_energy_ev"],
                    float(r["energy"] if r["energy"] is not None else -1.0),
                ),
                "ingest_lib": r["ingest_lib"],
                "coconut": bool(r["coconut"]),
                "n_free": is_n_free,
                "mass": float(r["mass"]),
                "num_atoms": n_at,
                "precursor_mz": float(r["precursor_mz"]),
                "peak_shift": float(r["peak_shift"]),
            }
        )

    mplex_mzs = None
    mplex_ints = None
    if include_multiplex:
        mplex_dir = find_prepared_dir(data_root, "multiplex-v2")
        mplex_mzs = np.load(mplex_dir / "mzs.npy", mmap_mode="r")
        mplex_ints = np.load(mplex_dir / "intensities.npy", mmap_mode="r")
        base_structs = pl.read_parquet(
            struct_dir / "structures.parquet",
            columns=["structure", "metric_key", "smiles"],
        ).with_columns(pl.col("structure").cast(pl.Int64))
        struct_offset = len(base_structs)
        mp_extra = pl.read_parquet(
            mplex_dir / "structures" / "structures.parquet",
            columns=["structure", "metric_key", "smiles"],
        ).with_columns(pl.col("structure").cast(pl.Int64) + struct_offset)
        stacked_structs = pl.concat([base_structs, mp_extra]).rename(
            {"metric_key": "struct_metric_key"}
        )
        mplex_all = pl.read_parquet(mplex_dir / "spectra.parquet").filter(
            pl.col("isomer_free")
        )
        mplex_joined = mplex_all.join(stacked_structs, on="structure", how="inner")
        assert len(mplex_joined) == len(mplex_all), (
            f"multiplex stacked join mismatch: {len(mplex_joined)} != {len(mplex_all)}"
        )
        assert int(
            (mplex_joined["metric_key"] == mplex_joined["struct_metric_key"]).sum()
        ) == len(mplex_joined), "multiplex stacked join metric_key mismatch"
        mplex = mplex_joined.filter(
            pl.col("adduct_id").is_in(list(range(len(TEST_ADDUCTS)))),
            pl.col("count") >= MIN_PEAKS,
            ~pl.col("metric_key").str.slice(0, 14).is_in(list(banned)),
            ~pl.col("struct_metric_key").str.slice(0, 14).is_in(list(banned)),
            ((pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6)
            <= MAX_PRECURSOR_PPM,
        ).sort("row")
        for r in mplex.select(
            [
                "row",
                "smiles",
                "metric_key",
                "adduct_id",
                "timstof",
                "energy",
                "ingest_lib",
                "mass",
                "precursor_mz",
            ]
        ).iter_rows(named=True):
            n_at, is_n_free, raw_ik14 = mol_info(r["smiles"])
            if n_at < 1 or n_at > 96 or (raw_ik14 and raw_ik14 in banned):
                continue
            rows.append(
                {
                    "source": 1,
                    "row": int(r["row"]),
                    "smiles": r["smiles"],
                    "metric_key": r["metric_key"],
                    "inchikey14": r["metric_key"][:14],
                    "adduct_id": int(r["adduct_id"]),
                    "activation_id": 0,
                    "instrument_id": classify_instrument(
                        "", bool((r["timstof"] or 0.0) > 0.5)
                    ),
                    "ce_steps": _truncate_ce_steps(
                        None, float(r["energy"] if r["energy"] is not None else -1.0)
                    ),
                    "ingest_lib": r["ingest_lib"],
                    "coconut": False,
                    "n_free": is_n_free,
                    "mass": float(r["mass"]),
                    "num_atoms": n_at,
                    "precursor_mz": float(r["precursor_mz"]),
                    "peak_shift": 0.0,
                }
            )

    extra_mzs: list[np.ndarray] = []
    extra_ints: list[np.ndarray] = []
    if include_multims2:
        mgf_path = (
            data_root
            / "external"
            / "multims2"
            / "zamboni-lab-MultiMS2-b6e1db2"
            / "data"
            / "multims2_spectra.mgf"
        )
        if mgf_path.exists():
            ms2_df, extra_mzs, extra_ints = load_multims2_mgf(mgf_path, banned)
            for idx, r in enumerate(ms2_df.iter_rows(named=True)):
                n_at, is_n_free, raw_ik14 = mol_info(r["smiles"])
                if n_at < 1 or n_at > 96 or (raw_ik14 and raw_ik14 in banned):
                    continue
                rows.append(
                    {
                        "source": 2,
                        "row": idx,
                        "smiles": r["smiles"],
                        "metric_key": r["metric_key"],
                        "inchikey14": r["inchikey14"],
                        "adduct_id": int(r["adduct_id"]),
                        "activation_id": int(r["activation_id"]),
                        "instrument_id": int(r["instrument_id"]),
                        "ce_steps": list(r["ce_steps"]),
                        "ingest_lib": r["ingest_lib"],
                        "coconut": False,
                        "n_free": is_n_free,
                        "mass": float(r["mass"]),
                        "num_atoms": n_at,
                        "precursor_mz": float(r["precursor_mz"]),
                        "peak_shift": 0.0,
                    }
                )

    bundles, weights = _build_bundles_from_rows(rows, banned)
    for b in bundles:
        assert b["mk14"] not in banned and b["inchikey14"] not in banned
    return SpectrumBundleStore(
        bundles=bundles,
        spec_mzs=np.load(spec_dir / "mzs.npy", mmap_mode="r"),
        spec_ints=np.load(spec_dir / "intensities.npy", mmap_mode="r"),
        mplex_mzs=mplex_mzs,
        mplex_ints=mplex_ints,
        extra_mzs=extra_mzs,
        extra_ints=extra_ints,
        weights=weights,
        banned_keys=banned,
    )


def _assign_bounded_subformula(
    target_mass: float, tol: float, parent_fc: np.ndarray
) -> np.ndarray | None:
    if target_mass <= 12.0:
        return None
    h_max = int(parent_fc[0]) + 3
    c_max = int(parent_fc[1])
    lims = [int(x) for x in parent_fc[2:]]
    non_c_combos = 1
    for l_val in lims:
        non_c_combos *= l_val + 1
    if non_c_combos > 16_384 or c_max < 1:
        return None

    e_masses = EXACT_MASSES[2:]
    e_rdbe = (1, 0, -1, 1, 0, -1, -1, -1)
    masses_nc = np.array([0.0], dtype=np.float64)
    rdbe_nc = np.array([0], dtype=np.int16)
    counts_nc = np.zeros((1, 8), dtype=np.int16)
    for idx, (lim, m_e, dv) in enumerate(zip(lims, e_masses, e_rdbe, strict=True)):
        if lim == 0:
            continue
        r = np.arange(lim + 1, dtype=np.int16)
        masses_nc = (masses_nc[:, None] + r[None, :] * m_e).ravel()
        rdbe_nc = (rdbe_nc[:, None] + r[None, :] * dv).ravel()
        new_c = np.repeat(counts_nc, lim + 1, axis=0)
        new_c[:, idx] = np.tile(r, len(counts_nc))
        counts_nc = new_c

    m_c = float(EXACT_MASSES[1])
    m_h = float(EXACT_MASSES[0])
    parent_2rdbe = (
        2
        + 2 * c_max
        + int(parent_fc[2])
        + int(parent_fc[5])
        - int(parent_fc[0])
        - int(parent_fc[4] + parent_fc[7] + parent_fc[8] + parent_fc[9])
    )
    max_2rdbe = parent_2rdbe + 8

    rem = target_mass - masses_nc
    c_lo = max(1, math.floor((rem.min() - h_max * m_h - tol) / m_c))
    c_hi = min(c_max, math.ceil((rem.max() + tol) / m_c))
    best_err = tol + 1.0
    best_vec = None
    for c in range(c_lo, c_hi + 1):
        rem_h = rem - c * m_c
        ok_h = (rem_h >= -tol) & (rem_h <= h_max * m_h + tol)
        if not ok_h.any():
            continue
        r_h = rem_h[ok_h]
        h = np.rint(r_h / m_h)
        err = np.abs(r_h - h * m_h)
        two_rdbe = 2 + 2 * c + rdbe_nc[ok_h] - h
        ok = (
            (err <= tol)
            & (h >= 0)
            & (h <= h_max)
            & (two_rdbe >= -3)
            & (two_rdbe <= max_2rdbe)
        )
        if ok.any():
            pos = int(np.argmin(err[ok]))
            e_val = float(err[ok][pos])
            if e_val < best_err:
                best_err = e_val
                nc_row = counts_nc[ok_h][ok][pos]
                best_vec = np.array(
                    [int(h[ok][pos]), c, *nc_row.tolist()], dtype=np.int16
                )
    return best_vec


def mine_channel_c_vocab(
    fold: int,
    data_root: Path,
    max_spectra: int = 12_000,
    seed: int = 42,
    outputs_root: Path | None = None,
    banned: set[str] | None = None,
) -> ChannelCVocab:
    from collections import Counter

    if banned is None:
        banned = banned_keys_for_fold(fold, data_root, outputs_root=outputs_root)
    spec_dir = find_prepared_dir(data_root, "spectra-v3")
    struct_dir = find_prepared_dir(data_root, "structures-v2")
    roles_dir = find_prepared_dir(data_root, "roles-v2")
    roles_path = (
        roles_dir / "roles.parquet"
        if fold == 0
        else roles_dir / f"fold-{fold}" / "roles.parquet"
    )
    roles = (
        pl.read_parquet(
            roles_path,
            columns=[
                "structure",
                "metric_key",
                "smiles",
                "mass",
                "coconut",
                "role",
                "multiplex",
            ],
        )
        .filter((pl.col("role") == "training") & (~pl.col("multiplex")))
        .filter(~pl.col("metric_key").str.slice(0, 14).is_in(list(banned)))
    )
    labels = pl.read_parquet(
        struct_dir / "labels.parquet", columns=["normalized_smiles", "structure"]
    )
    raw_ik = (
        pl.scan_parquet(data_root / "raw" / "train.parquet")
        .select(["inchikey14"])
        .collect()
        .with_row_index("row")
        .with_columns(pl.col("row").cast(pl.Int32))
    )
    spec = pl.read_parquet(
        spec_dir / "spectra.parquet",
        columns=[
            "row",
            "count",
            "normalized_smiles",
            "ingest_lib",
            "adduct_id",
            "precursor_mz",
            "neutral_mass",
        ],
    )
    joined = (
        spec.join(raw_ik, on="row", how="inner")
        .join(labels, on="normalized_smiles", how="inner")
        .join(roles, on="structure", how="inner")
        .filter(
            pl.col("adduct_id").is_in([0, 6]),
            pl.col("count") >= 5,
            pl.col("mass") >= 150,
            pl.col("mass") <= 750,
            ~pl.col("inchikey14").str.slice(0, 14).is_in(list(banned)),
        )
    )
    joined = mass_corrections(joined).with_columns(
        precursor_mz=(pl.col("precursor_mz") + pl.col("precursor_shift"))
    )
    joined = _corrected_monomer_adducts(joined, MAX_PRECURSOR_PPM).filter(
        pl.col("adduct_id").is_in([0, 6]),
        ((pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6)
        <= MAX_PRECURSOR_PPM,
    )
    coc = joined.filter(pl.col("coconut"))
    non = joined.filter(~pl.col("coconut"))
    half = max_spectra // 2
    s1 = coc.sample(n=min(half, coc.height), seed=seed) if coc.height else coc
    s2 = non.sample(n=min(half, non.height), seed=seed) if non.height else non
    samp = pl.concat([s1, s2]).sort("row")

    mzs_mm = np.load(spec_dir / "mzs.npy", mmap_mode="r")
    ints_mm = np.load(spec_dir / "intensities.npy", mmap_mode="r")
    h_mass = float(EXACT_MASSES[0])

    frag_counter: Counter[tuple[int, ...]] = Counter()
    nl_counter: Counter[tuple[int, ...]] = Counter()
    cleave_cache: dict[str, CleavedMol | None] = {}

    for r in samp.iter_rows(named=True):
        smi = r["smiles"]
        if smi not in cleave_cache:
            g = featurize_molecule(smi)
            cleave_cache[smi] = None if g is None else cleave_lability_sorted(g)
        cl = cleave_cache[smi]
        if cl is None or cl.graph.parent_has_other:
            continue
        row_idx = int(r["row"])
        m = mzs_mm[row_idx].astype(np.float64) + float(r["peak_shift"])
        v = ints_mm[row_idx].astype(np.float64)
        prec = float(r["precursor_mz"])
        keep = np.isfinite(m) & np.isfinite(v) & (m > 12.0) & (v > 0) & (m < prec - 2.0)
        if not keep.any():
            continue
        m, v = m[keep], v[keep]
        if len(m) > 20:
            top = np.argsort(-v)[:20]
            m = m[top]
        shift = float(PRECURSOR_SHIFT_TABLE[int(r["adduct_id"])])
        dh = np.arange(-2, 3, dtype=np.int16)
        ions = (cl.masses[1:, None] + dh[None, :] * h_mass).ravel()
        order = np.argsort(ions)
        ions_sorted = ions[order]
        targets = m - shift
        tols = np.maximum(10e-6 * m, 0.005)
        lo = np.searchsorted(ions_sorted, targets - tols, side="left")
        hi = np.searchsorted(ions_sorted, targets + tols, side="right")
        parent_fc = cl.graph.parent_formula
        for i in range(len(m)):
            if hi[i] > lo[i]:
                sl = ions_sorted[lo[i] : hi[i]]
                best_pos = int(lo[i]) + int(np.argmin(np.abs(sl - targets[i])))
                orig = int(order[best_pos])
                fi = 1 + (orig // len(dh))
                hs = int(dh[orig % len(dh)])
                if cl.frag_has_other[fi]:
                    continue
                fvec = cl.frag_formula[fi].copy()
                new_h = int(fvec[0]) + hs
                if new_h < 0:
                    continue
                fvec[0] = new_h
                frag_counter[tuple(fvec.tolist())] += 1
                nlvec = parent_fc - fvec
                if np.all(nlvec >= 0):
                    nl_counter[tuple(nlvec.tolist())] += 1
            else:
                sf = _assign_bounded_subformula(
                    float(targets[i]), float(tols[i]), parent_fc
                )
                if sf is not None:
                    frag_counter[tuple(sf.tolist())] += 3
                    nlvec = parent_fc - sf
                    if np.all(nlvec >= 0):
                        nl_counter[tuple(nlvec.tolist())] += 3

    top_frags = (
        np.array([f for f, _ in frag_counter.most_common(TOP_C_FRAGS)], dtype=np.int16)
        if frag_counter
        else np.zeros((0, 10), dtype=np.int16)
    )
    top_nls = (
        np.array([f for f, _ in nl_counter.most_common(TOP_C_NLS)], dtype=np.int16)
        if nl_counter
        else np.zeros((0, 10), dtype=np.int16)
    )
    frag_masses = (
        (top_frags.astype(np.float64) @ EXACT_MASSES)
        if len(top_frags)
        else np.zeros(0, dtype=np.float64)
    )
    nl_masses = (
        (top_nls.astype(np.float64) @ EXACT_MASSES)
        if len(top_nls)
        else np.zeros(0, dtype=np.float64)
    )
    return ChannelCVocab(
        frag_formulas=top_frags,
        nl_formulas=top_nls,
        frag_masses=frag_masses,
        nl_masses=nl_masses,
    )


def save_channel_c_vocab(vocab: ChannelCVocab, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frag_formulas=vocab.frag_formulas,
        nl_formulas=vocab.nl_formulas,
        frag_masses=vocab.frag_masses,
        nl_masses=vocab.nl_masses,
    )


def load_channel_c_vocab(path: Path) -> ChannelCVocab:
    data = np.load(path)
    return ChannelCVocab(
        frag_formulas=data["frag_formulas"],
        nl_formulas=data["nl_formulas"],
        frag_masses=data["frag_masses"],
        nl_masses=data["nl_masses"],
    )


def featurize_candidate_bundle(
    smiles: str,
    adduct_id: int,
    activation_id: int,
    instrument_id: int,
    vocab_c: ChannelCVocab | None,
) -> tuple[MolGraph, CleavedMol, SparseSpecLayout] | None:
    graph = featurize_molecule(smiles)
    if graph is None:
        return None
    cleaved = cleave_lability_sorted(graph)
    layout = build_sparse_layout(cleaved, adduct_id, activation_id, vocab_c)
    return graph, cleaved, layout


def _bundle_item_dict(
    store: SpectrumBundleStore,
    b: dict,
    inst_id: int,
    drop_ce: bool,
    vocab_c: ChannelCVocab | None,
) -> dict:
    built = featurize_candidate_bundle(
        b["smiles"], b["adduct_id"], b["activation_id"], inst_id, vocab_c
    )
    assert built is not None
    graph, cleaved, layout = built

    obs_mzs: list[np.ndarray] = []
    obs_probs: list[np.ndarray] = []
    ce_steps_list: list[list[float]] = []
    prec_survs: list[float] = []
    tau_ms: list[float] = []
    for sp in b["spectra"]:
        raw_m, raw_i = store.get_spectrum_peaks(
            sp["source"], sp["row"], sp.get("peak_shift", 0.0)
        )
        fm, fp, ps, tm = _filter_peaks_arr(raw_m, raw_i, sp["precursor_mz"])
        obs_mzs.append(fm)
        obs_probs.append(fp)
        ce_steps_list.append([-1.0] if drop_ce else list(sp["ce_steps"]))
        prec_survs.append(ps)
        tau_ms.append(tm)

    return {
        "graph": graph,
        "cleaved": cleaved,
        "layout": layout,
        "adduct_id": b["adduct_id"],
        "activation_id": b["activation_id"],
        "instrument_id": inst_id,
        "obs_mzs": obs_mzs,
        "obs_probs": obs_probs,
        "ce_steps": ce_steps_list,
        "prec_surv": prec_survs,
        "tau_m": tau_ms,
        "precursor_mz": b["precursor_mz"],
    }


class Stage1BundleDataset(Dataset):
    def __init__(
        self,
        store: SpectrumBundleStore,
        vocab_c: ChannelCVocab | None = None,
        dropout_rate: float = 0.15,
        seed: int = 0,
    ):
        self.store = store
        self.vocab_c = vocab_c
        self.dropout_rate = dropout_rate
        self.seed = seed

    def __len__(self) -> int:
        return len(self.store.bundles)

    def __getitem__(self, item_key: int | tuple[int, int]) -> dict:
        if isinstance(item_key, tuple):
            idx, draw_seed = item_key
        else:
            idx, draw_seed = int(item_key), int(item_key)
        b = self.store.bundles[idx]
        rng = np.random.default_rng(self.seed + draw_seed * 10007 + idx)
        inst_id = int(b["instrument_id"])
        drop_ce = False
        if self.dropout_rate > 0:
            if rng.random() < self.dropout_rate:
                inst_id = INSTRUMENT_TO_ID["Unknown"]
            if rng.random() < self.dropout_rate:
                drop_ce = True
        return _bundle_item_dict(self.store, b, inst_id, drop_ce, self.vocab_c)


def width_scaled_batch_size(width: int, base_batch: int) -> int:
    if width <= 32:
        return max(1, base_batch)
    if width <= 48:
        return max(1, round(base_batch * 0.75))
    if width <= 64:
        return max(1, base_batch // 2)
    if width <= 80:
        return max(1, base_batch // 3)
    return max(1, base_batch // 4)


class BucketedBundleSampler(Sampler[list[tuple[int, int]]]):
    def __init__(
        self,
        store: SpectrumBundleStore,
        batch_size: int = 64,
        epoch_bundles: int = MAX_BUNDLES_PER_EPOCH,
        seed: int = 0,
        deterministic: bool = False,
    ):
        self.store = store
        self.batch_size = batch_size
        self.epoch_bundles = len(store.bundles) if epoch_bundles <= 0 else epoch_bundles
        self.seed = seed
        self.deterministic = deterministic
        self.epoch = 0
        self._cached_epoch = -1
        self._cached_batches: list[list[tuple[int, int]]] = []

    def set_epoch(self, epoch: int) -> None:
        if epoch != self.epoch:
            self.epoch = epoch
            self._cached_epoch = -1

    def _plan_epoch(self, epoch: int) -> list[list[tuple[int, int]]]:
        if self._cached_epoch == epoch and self._cached_batches:
            return self._cached_batches
        n_total = len(self.store.bundles)
        if n_total == 0:
            self._cached_epoch = epoch
            self._cached_batches = []
            return []
        rng = np.random.default_rng(self.seed + epoch)
        if self.deterministic:
            chosen = np.arange(min(self.epoch_bundles, n_total), dtype=np.int64)
        else:
            chosen = rng.choice(
                n_total, size=self.epoch_bundles, replace=True, p=self.store.weights
            )
        buckets = np.array(
            [bucket_width(self.store.bundles[int(i)]["num_atoms"]) for i in chosen]
        )
        batches: list[list[tuple[int, int]]] = []
        step = 0
        for w in sorted(set(buckets.tolist())):
            pos = np.flatnonzero(buckets == w)
            if not self.deterministic:
                rng.shuffle(pos)
            bs = width_scaled_batch_size(w, self.batch_size)
            for s in range(0, len(pos), bs):
                chunk = chosen[pos[s : s + bs]]
                batches.append(
                    [
                        (int(idx), epoch * 100_000_000 + step * 1024 + j)
                        for j, idx in enumerate(chunk)
                    ]
                )
                step += 1
        if not self.deterministic:
            rng.shuffle(batches)
        self._cached_epoch = epoch
        self._cached_batches = batches
        return batches

    def __len__(self) -> int:
        return len(self._plan_epoch(self.epoch))

    def __iter__(self):
        batches = self._plan_epoch(self.epoch)
        yield from batches
        if not self.deterministic:
            self.epoch += 1


def collate_candidate_graphs(items: list[dict]) -> dict:
    b_size = len(items)
    max_n = bucket_width(max(len(x["graph"].atoms) for x in items))
    max_f = ((max(len(x["cleaved"].masses) for x in items) + 7) // 8) * 8
    max_k = max(len(x["layout"].active_frag_idx) for x in items)
    max_c = max((len(x["layout"].c_vocab_idx) for x in items), default=0)
    max_p = max(len(x["layout"].bin_mz) for x in items)

    atoms = torch.zeros((b_size, max_n), dtype=torch.long)
    charges = torch.full((b_size, max_n), 2, dtype=torch.long)
    hydrogens = torch.zeros((b_size, max_n), dtype=torch.long)
    atom_exact_masses = torch.zeros((b_size, max_n), dtype=torch.float32)
    bonds = torch.zeros((b_size, max_n, max_n), dtype=torch.long)
    atom_mask = torch.zeros((b_size, max_n), dtype=torch.bool)

    frag_members = torch.zeros((b_size, max_f, max_n), dtype=torch.float32)
    frag_cuts = torch.full((b_size, max_f, MAX_CUTS, 2), -1, dtype=torch.long)
    frag_scalars = torch.zeros((b_size, max_f, FRAG_SCALARS_DIM), dtype=torch.float32)
    frag_formula = torch.zeros((b_size, max_f, 10), dtype=torch.float32)
    comp_formula = torch.zeros((b_size, max_f, 10), dtype=torch.float32)
    frag_has_other = torch.zeros((b_size, max_f), dtype=torch.float32)
    eff_parent_formula = torch.zeros((b_size, 10), dtype=torch.float32)
    parent_has_other = torch.zeros(b_size, dtype=torch.float32)
    frag_mask = torch.zeros((b_size, max_f), dtype=torch.bool)

    active_frag_idx = torch.zeros((b_size, max_k), dtype=torch.long)
    active_nl_idx = torch.zeros((b_size, max_k), dtype=torch.long)
    active_is_prec = torch.zeros((b_size, max_k), dtype=torch.bool)
    active_mask = torch.zeros((b_size, max_k), dtype=torch.bool)
    ab_scatter_idx = torch.full(
        (b_size, max_k, MAX_CARRIERS, NUM_DH), max_p, dtype=torch.long
    )
    ab_valid_mask = torch.zeros((b_size, max_k, MAX_CARRIERS, NUM_DH), dtype=torch.bool)

    c_vocab_idx = torch.zeros((b_size, max(1, max_c)), dtype=torch.long)
    c_scatter_idx = torch.full((b_size, max(1, max_c)), max_p, dtype=torch.long)
    c_valid_mask = torch.zeros((b_size, max(1, max_c)), dtype=torch.bool)

    bin_mz = torch.zeros((b_size, max_p), dtype=torch.float32)
    bin_valid = torch.zeros((b_size, max_p), dtype=torch.bool)
    prec_bin_idx = torch.zeros(b_size, dtype=torch.long)
    adduct_id = torch.zeros(b_size, dtype=torch.long)
    activation_id = torch.zeros(b_size, dtype=torch.long)
    instrument_id = torch.zeros(b_size, dtype=torch.long)

    for b, it in enumerate(items):
        g: MolGraph = it["graph"]
        cl: CleavedMol = it["cleaved"]
        ly: SparseSpecLayout = it["layout"]
        n = len(g.atoms)
        f = len(cl.masses)
        k = len(ly.active_frag_idx)
        c = len(ly.c_vocab_idx)
        p = len(ly.bin_mz)

        atoms[b, :n] = torch.from_numpy(g.atoms)
        charges[b, :n] = torch.from_numpy(g.charges)
        hydrogens[b, :n] = torch.from_numpy(g.hydrogens)
        atom_exact_masses[b, :n] = torch.from_numpy(g.atom_exact_masses)
        atom_mask[b, :n] = True
        if len(g.bonds):
            u = torch.from_numpy(g.bonds[:, 0].astype(np.int64))
            v = torch.from_numpy(g.bonds[:, 1].astype(np.int64))
            o = torch.from_numpy(g.bonds[:, 2].astype(np.int64))
            bonds[b, u, v] = o
            bonds[b, v, u] = o

        frag_members[b, :f, :n] = torch.from_numpy(cl.members.astype(np.float32))
        frag_cuts[b, :f] = torch.from_numpy(cl.cuts.astype(np.int64))
        frag_scalars[b, :f] = torch.from_numpy(cl.scalars)
        frag_formula[b, :f] = torch.from_numpy(cl.frag_formula.astype(np.float32))
        comp_formula[b, :f] = torch.from_numpy(
            np.maximum(g.parent_formula[None, :] - cl.frag_formula, 0).astype(
                np.float32
            )
        )
        frag_has_other[b, :f] = torch.from_numpy(cl.frag_has_other.astype(np.float32))
        eff_parent_formula[b] = torch.from_numpy(
            ly.eff_parent_formula.astype(np.float32)
        )
        parent_has_other[b] = float(ly.parent_has_other)
        frag_mask[b, :f] = True

        active_frag_idx[b, :k] = torch.from_numpy(ly.active_frag_idx.astype(np.int64))
        active_nl_idx[b, :k] = torch.from_numpy(ly.active_nl_idx.astype(np.int64))
        active_is_prec[b, :k] = torch.from_numpy(ly.active_is_prec)
        active_mask[b, :k] = True

        sc = ly.ab_scatter_idx.copy()
        sc[sc < 0] = max_p
        ab_scatter_idx[b, :k] = torch.from_numpy(sc.astype(np.int64))
        ab_valid_mask[b, :k] = torch.from_numpy(ly.ab_valid_mask)

        if c > 0:
            c_vocab_idx[b, :c] = torch.from_numpy(ly.c_vocab_idx.astype(np.int64))
            csc = ly.c_scatter_idx.copy()
            csc[csc < 0] = max_p
            c_scatter_idx[b, :c] = torch.from_numpy(csc.astype(np.int64))
            c_valid_mask[b, :c] = torch.from_numpy(ly.c_scatter_idx >= 0)

        bin_mz[b, :p] = torch.from_numpy(ly.bin_mz)
        bin_valid[b, :p] = True
        prec_bin_idx[b] = min(max(ly.prec_bin_idx, 0), max(max_p - 1, 0))
        adduct_id[b] = int(it["adduct_id"])
        activation_id[b] = int(it["activation_id"])
        instrument_id[b] = int(it["instrument_id"])

    return {
        "atoms": atoms,
        "charges": charges,
        "hydrogens": hydrogens,
        "atom_exact_masses": atom_exact_masses,
        "bonds": bonds,
        "atom_mask": atom_mask,
        "frag_members": frag_members,
        "frag_cuts": frag_cuts,
        "frag_scalars": frag_scalars,
        "frag_formula": frag_formula,
        "comp_formula": comp_formula,
        "frag_has_other": frag_has_other,
        "eff_parent_formula": eff_parent_formula,
        "parent_has_other": parent_has_other,
        "frag_mask": frag_mask,
        "active_frag_idx": active_frag_idx,
        "active_nl_idx": active_nl_idx,
        "active_is_prec": active_is_prec,
        "active_mask": active_mask,
        "ab_scatter_idx": ab_scatter_idx,
        "ab_valid_mask": ab_valid_mask,
        "c_vocab_idx": c_vocab_idx,
        "c_scatter_idx": c_scatter_idx,
        "c_valid_mask": c_valid_mask,
        "bin_mz": bin_mz,
        "bin_valid": bin_valid,
        "prec_bin_idx": prec_bin_idx,
        "adduct_id": adduct_id,
        "activation_id": activation_id,
        "instrument_id": instrument_id,
        "max_p": max_p,
    }


def _collate_spectra_fields(items: list[dict]) -> dict:
    b_size = len(items)
    max_s = max(len(x["obs_mzs"]) for x in items)
    max_o = max(1, max((len(m) for x in items for m in x["obs_mzs"]), default=1))
    max_e = max(
        1,
        max(
            (min(MAX_CE_STEPS, len(st)) for x in items for st in x["ce_steps"]),
            default=1,
        ),
    )

    ce_vals = torch.full((b_size, max_s, max_e), -1.0, dtype=torch.float32)
    ce_mask = torch.zeros((b_size, max_s, max_e), dtype=torch.bool)
    spec_mask = torch.zeros((b_size, max_s), dtype=torch.bool)
    obs_mz = torch.zeros((b_size, max_s, max_o), dtype=torch.float32)
    obs_prob = torch.zeros((b_size, max_s, max_o), dtype=torch.float32)
    obs_mask = torch.zeros((b_size, max_s, max_o), dtype=torch.bool)
    prec_surv = torch.zeros((b_size, max_s), dtype=torch.float32)
    tau_m = torch.ones((b_size, max_s), dtype=torch.float32)
    precursor_mz = torch.tensor(
        [float(x["precursor_mz"]) for x in items], dtype=torch.float32
    )

    has_missing_ce = False
    has_multi_ce = False
    for b, it in enumerate(items):
        known_means: list[float] = []
        for s in range(len(it["obs_mzs"])):
            m = it["obs_mzs"][s]
            p = it["obs_probs"][s]
            o_n = len(m)
            spec_mask[b, s] = o_n > 0
            steps = it["ce_steps"][s][:MAX_CE_STEPS]
            spec_known = [v for v in steps if v >= 0.0]
            if not spec_known and o_n > 0:
                has_missing_ce = True
            elif spec_known:
                known_means.append(float(np.mean(spec_known)))
            for e_i, e_v in enumerate(steps):
                ce_vals[b, s, e_i] = float(e_v)
                ce_mask[b, s, e_i] = True
            if o_n > 0:
                obs_mz[b, s, :o_n] = torch.from_numpy(m)
                obs_prob[b, s, :o_n] = torch.from_numpy(p)
                obs_mask[b, s, :o_n] = True
            prec_surv[b, s] = float(it["prec_surv"][s])
            tau_m[b, s] = float(it["tau_m"][s])
        if len(known_means) >= 2 and (max(known_means) - min(known_means) > 1.0):
            has_multi_ce = True

    return {
        "ce_vals": ce_vals,
        "ce_mask": ce_mask,
        "spec_mask": spec_mask,
        "obs_mz": obs_mz,
        "obs_prob": obs_prob,
        "obs_mask": obs_mask,
        "prec_surv": prec_surv,
        "tau_m": tau_m,
        "precursor_mz": precursor_mz,
        "has_missing_ce": has_missing_ce,
        "has_multi_ce": has_multi_ce,
    }


def collate_stage1(items: list[dict]) -> dict:
    batch = collate_candidate_graphs(items)
    batch.update(_collate_spectra_fields(items))
    return batch


class Stage2ListDataset(Dataset):
    def __init__(
        self,
        store: SpectrumBundleStore,
        isomer_lists: list[tuple[str, list[str]]],
        vocab_c: ChannelCVocab | None = None,
        dropout_rate: float = 0.15,
        seed: int = 0,
    ):
        self.store = store
        by_key = {b["bundle_key"]: idx for idx, b in enumerate(store.bundles)}
        self.isomer_lists: list[tuple[int, str, list[str]]] = []
        for bkey, decoys in isomer_lists:
            if bkey not in by_key:
                continue
            b_idx = by_key[bkey]
            b = store.bundles[b_idx]
            assert b["mk14"] == bkey.split("|", 1)[0]
            self.isomer_lists.append((b_idx, bkey, decoys))
        self.vocab_c = vocab_c
        self.dropout_rate = dropout_rate
        self.seed = seed

    def max_atoms_at(self, idx: int) -> int:
        b_idx, _, _ = self.isomer_lists[idx]
        return int(self.store.bundles[b_idx]["num_atoms"])

    def __len__(self) -> int:
        return len(self.isomer_lists)

    def __getitem__(self, item_key: int | tuple[int, int]) -> dict:
        if isinstance(item_key, tuple):
            idx, draw_epoch = item_key
        else:
            idx, draw_epoch = int(item_key), 0
        b_idx, _, decoy_smiles = self.isomer_lists[idx]
        b = self.store.bundles[b_idx]
        rng = np.random.default_rng(self.seed + draw_epoch * 1_000_003 + idx)
        inst_id = int(b["instrument_id"])
        drop_ce = False
        if self.dropout_rate > 0:
            if rng.random() < self.dropout_rate:
                inst_id = INSTRUMENT_TO_ID["Unknown"]
            if rng.random() < self.dropout_rate:
                drop_ce = True

        truth_item = _bundle_item_dict(self.store, b, inst_id, drop_ce, self.vocab_c)
        candidates = [
            {
                "graph": truth_item["graph"],
                "cleaved": truth_item["cleaved"],
                "layout": truth_item["layout"],
                "adduct_id": b["adduct_id"],
                "activation_id": b["activation_id"],
                "instrument_id": inst_id,
            }
        ]
        for d_smi in decoy_smiles:
            built = featurize_candidate_bundle(
                d_smi, b["adduct_id"], b["activation_id"], inst_id, self.vocab_c
            )
            if built is not None:
                candidates.append(
                    {
                        "graph": built[0],
                        "cleaved": built[1],
                        "layout": built[2],
                        "adduct_id": b["adduct_id"],
                        "activation_id": b["activation_id"],
                        "instrument_id": inst_id,
                    }
                )

        return {
            "candidates": candidates,
            "obs_mzs": truth_item["obs_mzs"],
            "obs_probs": truth_item["obs_probs"],
            "ce_steps": truth_item["ce_steps"],
            "prec_surv": truth_item["prec_surv"],
            "tau_m": truth_item["tau_m"],
            "precursor_mz": truth_item["precursor_mz"],
        }


class Stage2BucketedSampler(Sampler[list[tuple[int, int]]]):
    def __init__(
        self,
        dataset: Stage2ListDataset,
        base_batch_size: int = 16,
        seed: int = 0,
        deterministic: bool = False,
    ):
        self.dataset = dataset
        self.base_batch_size = base_batch_size
        self.seed = seed
        self.deterministic = deterministic
        self.epoch = 0
        self._cached_epoch = -1
        self._cached_batches: list[list[tuple[int, int]]] = []

    @staticmethod
    def _queries_for_width(width: int, base_q: int) -> int:
        if width <= 32:
            return max(1, round(base_q * 0.625))
        if width <= 48:
            return max(1, base_q // 2)
        if width <= 64:
            return max(1, base_q // 3)
        if width <= 80:
            return max(1, base_q // 5)
        return max(1, base_q // 8)

    def set_epoch(self, epoch: int) -> None:
        if epoch != self.epoch:
            self.epoch = epoch
            self._cached_epoch = -1

    def _plan_epoch(self, epoch: int) -> list[list[tuple[int, int]]]:
        if self._cached_epoch == epoch and self._cached_batches:
            return self._cached_batches
        n = len(self.dataset)
        if n == 0:
            self._cached_epoch = epoch
            self._cached_batches = []
            return []
        rng = np.random.default_rng(self.seed + epoch)
        buckets = np.array(
            [bucket_width(self.dataset.max_atoms_at(i)) for i in range(n)]
        )
        batches: list[list[tuple[int, int]]] = []
        for w in sorted(set(buckets.tolist())):
            pos = np.flatnonzero(buckets == w)
            if not self.deterministic:
                rng.shuffle(pos)
            qb = self._queries_for_width(w, self.base_batch_size)
            for s in range(0, len(pos), qb):
                batches.append([(int(idx), epoch) for idx in pos[s : s + qb]])
        if not self.deterministic:
            rng.shuffle(batches)
        self._cached_epoch = epoch
        self._cached_batches = batches
        return batches

    def __len__(self) -> int:
        return len(self._plan_epoch(self.epoch))

    def __iter__(self):
        batches = self._plan_epoch(self.epoch)
        yield from batches
        if not self.deterministic:
            self.epoch += 1


def collate_stage2(items: list[dict]) -> dict:
    q_count = len(items)
    max_k_cand = max(len(x["candidates"]) for x in items)
    flat_cands: list[dict] = []
    cand_valid = torch.zeros((q_count, max_k_cand), dtype=torch.bool)
    cand_owner = []
    cand_slot = []
    for q_idx, it in enumerate(items):
        for s_idx, c in enumerate(it["candidates"]):
            cand_valid[q_idx, s_idx] = True
            flat_cands.append(c)
            cand_owner.append(q_idx)
            cand_slot.append(s_idx)

    graph_batch = collate_candidate_graphs(flat_cands)
    spec_fields = _collate_spectra_fields(items)
    out = {
        "graph_batch": graph_batch,
        "cand_valid": cand_valid,
        "cand_owner": torch.tensor(cand_owner, dtype=torch.long),
        "cand_slot": torch.tensor(cand_slot, dtype=torch.long),
    }
    out.update(spec_fields)
    return out


def _regioisomer_edits(
    smiles: str, mk14: str, banned: set[str], max_edits: int = 2
) -> list[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    out: list[str] = []
    seen = {mk14}
    for rxn_inv, rxn_fwd in _compiled_regio_pairs():
        prods = rxn_inv.RunReactants((mol,), maxProducts=12)
        for prod_tuple in prods:
            inter = prod_tuple[0]
            try:
                Chem.SanitizeMol(inter)
            except (ValueError, RuntimeError):
                continue
            re_prods = rxn_fwd.RunReactants((inter,), maxProducts=12)
            for rp_tuple in re_prods:
                cand = rp_tuple[0]
                try:
                    Chem.SanitizeMol(cand)
                except (ValueError, RuntimeError):
                    continue
                if len(Chem.GetMolFrags(cand)) != 1 or cand.GetNumAtoms() > 96:
                    continue
                try:
                    raw_ik = Chem.MolToInchiKey(cand)
                    raw_ik14 = raw_ik[:14] if raw_ik and len(raw_ik) >= 14 else ""
                except (ValueError, RuntimeError):
                    raw_ik14 = ""
                if raw_ik14 and (raw_ik14 in seen or raw_ik14 in banned):
                    continue
                cand_mk14 = _bounded_tautomer_ik14(cand)
                if cand_mk14 is None or cand_mk14 in seen or cand_mk14 in banned:
                    continue
                seen.add(cand_mk14)
                if raw_ik14:
                    seen.add(raw_ik14)
                out.append(Chem.MolToSmiles(cand, isomericSmiles=False))
                if len(out) >= max_edits:
                    return out
    return out


_POOL_BUCKETS: dict[int, list[tuple[str, str]]] = {}
_POOL_BANNED: set[str] = set()
_POOL_GEN = None
_POOL_FP_CACHE: dict[str, set[int]] = {}
_POOL_FORM_CACHE: dict[str, tuple[tuple[int, ...], bool] | None] = {}
_LAYOUT_VOCAB_C: ChannelCVocab | None = None


def _mol_formula_and_fp(
    smi: str,
) -> tuple[tuple[tuple[int, ...], bool] | None, set[int]]:
    if smi in _POOL_FORM_CACHE and smi in _POOL_FP_CACHE:
        return _POOL_FORM_CACHE[smi], _POOL_FP_CACHE[smi]
    try:
        raw = Chem.MolFromSmiles(smi)
    except (ValueError, RuntimeError, TypeError):
        raw = None
    if raw is None:
        _POOL_FORM_CACHE[smi] = None
        _POOL_FP_CACHE[smi] = set()
        return None, set()
    try:
        mol = Chem.RemoveHs(raw)
    except (ValueError, RuntimeError, TypeError):
        _POOL_FORM_CACHE[smi] = None
        _POOL_FP_CACHE[smi] = set()
        return None, set()
    n_atoms = mol.GetNumAtoms()
    if n_atoms < 1 or n_atoms > MAX_ATOMS or len(Chem.GetMolFrags(mol)) != 1:
        _POOL_FORM_CACHE[smi] = None
        _POOL_FP_CACHE[smi] = set()
        return None, set()
    counts = [0] * (1 + OTHER_ELEMENT)
    has_other = False
    for atom in mol.GetAtoms():
        counts[0] += int(atom.GetTotalNumHs())
        eid = ELEMENT_TO_ID.get(atom.GetSymbol(), OTHER_ELEMENT)
        if eid < OTHER_ELEMENT:
            counts[eid + 1] += 1
        else:
            has_other = True
    f_val = (tuple(counts), has_other)
    bits = set(_POOL_GEN.GetFingerprint(mol).GetOnBits())
    _POOL_FORM_CACHE[smi] = f_val
    _POOL_FP_CACHE[smi] = bits
    return f_val, bits


def _init_pool_worker(
    buckets: dict[int, list[tuple[str, str]]], banned: set[str]
) -> None:
    global _POOL_BUCKETS, _POOL_BANNED, _POOL_GEN, _POOL_FP_CACHE, _POOL_FORM_CACHE
    _POOL_BUCKETS = buckets
    _POOL_BANNED = banned
    _POOL_GEN = morgan_generator(2, 2048)
    _POOL_FP_CACHE = {}
    _POOL_FORM_CACHE = {}


def _mine_truth_pool_worker(
    task: tuple[str, str, float, int],
) -> tuple[tuple[str, str, float], list[str]]:
    truth_smi, mk14, mass, top_tanimoto = task
    mbin = math.floor(mass * 2000.0 + 0.5)
    pool = (
        _POOL_BUCKETS.get(mbin - 1, [])
        + _POOL_BUCKETS.get(mbin, [])
        + _POOL_BUCKETS.get(mbin + 1, [])
    )
    truth_form, truth_bits = _mol_formula_and_fp(truth_smi)
    if not truth_bits or truth_form is None:
        return (truth_smi, mk14, mass), []

    scored_pool: list[tuple[float, str]] = []
    seen_mk = {mk14}
    for cand_mk14, smi in pool:
        if cand_mk14 in seen_mk or cand_mk14 in _POOL_BANNED:
            continue
        cand_form, dbits = _mol_formula_and_fp(smi)
        if cand_form != truth_form or not dbits:
            continue
        seen_mk.add(cand_mk14)
        inter = len(truth_bits & dbits)
        union = len(truth_bits | dbits)
        tan = inter / union if union else 0.0
        scored_pool.append((tan, smi))
        if len(scored_pool) >= 256:
            break

    scored_pool.sort(key=lambda x: -x[0])
    cands = [smi for _, smi in scored_pool[:top_tanimoto]]
    for rs in _regioisomer_edits(truth_smi, mk14, _POOL_BANNED, max_edits=2):
        if rs not in cands:
            r_form, _ = _mol_formula_and_fp(rs)
            if r_form == truth_form:
                cands.append(rs)
    return (truth_smi, mk14, mass), cands


def _init_layout_worker(vocab_c: ChannelCVocab | None) -> None:
    global _LAYOUT_VOCAB_C
    _LAYOUT_VOCAB_C = vocab_c


def _featurize_layout_worker(
    task: tuple[str, list[tuple[int, int]]],
) -> tuple[
    str,
    MolGraph | None,
    CleavedMol | None,
    dict[tuple[int, int], SparseSpecLayout],
]:
    smi, cond_pairs = task
    g = featurize_molecule(smi)
    if g is None:
        return smi, None, None, {}
    cl = cleave_lability_sorted(g)
    layouts = {
        (aid, act_id): build_sparse_layout(cl, aid, act_id, _LAYOUT_VOCAB_C)
        for aid, act_id in cond_pairs
    }
    g_slim = replace(g, mol=None)
    cl_slim = replace(cl, graph=g_slim)
    return smi, g_slim, cl_slim, layouts


def mine_stage2_hard_isomers(
    store: SpectrumBundleStore,
    data_root: Path,
    predictor=None,
    max_bundles: int = 50_000,
    top_tanimoto: int = 32,
    keep_k: int = 8,
    seed: int = 42,
    workers: int = 12,
    chunk_size: int = 4_000,
) -> list[tuple[str, list[str]]]:
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    banned = store.banned_keys
    struct_dir = find_prepared_dir(data_root, "structures-v2")
    structs = (
        pl.read_parquet(
            struct_dir / "structures.parquet", columns=["metric_key", "smiles", "mass"]
        )
        .with_columns(
            (pl.col("mass") * 2000.0 + 0.5).floor().cast(pl.Int64).alias("mass_bin"),
            pl.col("metric_key").str.slice(0, 14).alias("mk14"),
        )
        .filter(~pl.col("mk14").is_in(list(banned)))
        .sort("metric_key")
    )

    buckets: dict[int, list[tuple[str, str]]] = {}
    for mk14, smi, mbin in structs.select("mk14", "smiles", "mass_bin").iter_rows():
        buckets.setdefault(int(mbin), []).append((mk14, smi))

    indices = np.arange(len(store.bundles))
    if len(indices) > max_bundles:
        indices = rng.choice(indices, size=max_bundles, replace=False, p=store.weights)

    sampled_bundles = [store.bundles[i] for i in indices.tolist()]
    truth_keys = sorted(
        {(b["smiles"], b["mk14"], float(b["mass"])) for b in sampled_bundles}
    )
    tasks_p1 = [(smi, mk14, mass, top_tanimoto) for smi, mk14, mass in truth_keys]

    cands_by_truth: dict[tuple[str, str, float], list[str]] = {}
    if workers > 1 and len(tasks_p1) > 1:
        with multiprocessing.get_context("spawn").Pool(
            workers, initializer=_init_pool_worker, initargs=(buckets, banned)
        ) as pool:
            for k, v in pool.map(_mine_truth_pool_worker, tasks_p1, chunksize=64):
                cands_by_truth[k] = v
    else:
        _init_pool_worker(buckets, banned)
        for task in tasks_p1:
            k, v = _mine_truth_pool_worker(task)
            cands_by_truth[k] = v

    pending: list[tuple[dict, list[str]]] = []
    for b in sampled_bundles:
        cands = cands_by_truth.get((b["smiles"], b["mk14"], float(b["mass"])), [])
        if cands:
            pending.append((b, cands))

    print(
        f"Stage-2 pool mining: {len(truth_keys):,} unique truths -> "
        f"{len(pending):,} non-empty bundles in {time.perf_counter() - t_start:.1f}s "
        f"({workers} workers)"
    )

    results: list[tuple[str, list[str]]] = []
    if predictor is None:
        for b, cands in pending:
            results.append((b["bundle_key"], cands[:keep_k]))
        return results

    vocab_c = predictor.vocabs[0]
    t_score_start = time.perf_counter()
    n_chunks = (len(pending) + chunk_size - 1) // chunk_size

    def score_chunk(p_chunk: list[tuple[dict, list[str]]], layout_pool, c_idx: int):
        t_c0 = time.perf_counter()
        smi_pairs: dict[str, set[tuple[int, int]]] = {}
        need_score = []
        for p_idx, (b, cands) in enumerate(p_chunk):
            if len(cands) > keep_k:
                need_score.append((p_idx, b, cands))
                pair = (int(b["adduct_id"]), int(b["activation_id"]))
                for smi in cands:
                    smi_pairs.setdefault(smi, set()).add(pair)

        if not need_score:
            for b, cands in p_chunk:
                results.append((b["bundle_key"], cands[:keep_k]))
            return

        l_tasks = [(smi, sorted(pairs)) for smi, pairs in smi_pairs.items()]
        if layout_pool is not None:
            l_out = layout_pool.map(_featurize_layout_worker, l_tasks, chunksize=32)
        else:
            l_out = [_featurize_layout_worker(t) for t in l_tasks]

        t_c1 = time.perf_counter()
        parsed_by_smi: dict[str, tuple[MolGraph, CleavedMol]] = {}
        layouts_by_key: dict[tuple[str, int, int], SparseSpecLayout] = {}
        enc_smis: list[str] = []
        enc_graphs: list[MolGraph] = []
        for smi, g_slim, cl_slim, lay_map in l_out:
            if g_slim is None or cl_slim is None:
                continue
            parsed_by_smi[smi] = (g_slim, cl_slim)
            enc_smis.append(smi)
            enc_graphs.append(g_slim)
            for (aid, act_id), ly in lay_map.items():
                layouts_by_key[(smi, aid, act_id)] = ly

        encoded_cache = (
            predictor.encode_unique_molecules(
                enc_graphs, batch_size=128, model_indices=[0]
            )[0]
            if enc_graphs
            else []
        )
        smi_to_enc_idx = {smi: i for i, smi in enumerate(enc_smis)}
        t_c2 = time.perf_counter()

        bundle_specs: list[dict] = []
        for _, b, cands in need_score:
            obs_mzs, obs_probs, prec_survs, tau_ms, ce_lists = [], [], [], [], []
            for sp in b["spectra"]:
                raw_m, raw_i = store.get_spectrum_peaks(
                    sp["source"], sp["row"], sp.get("peak_shift", 0.0)
                )
                fm, fp, ps, tm = _filter_peaks_arr(raw_m, raw_i, sp["precursor_mz"])
                obs_mzs.append(fm)
                obs_probs.append(fp)
                prec_survs.append(ps)
                tau_ms.append(tm)
                ce_lists.append(list(sp["ce_steps"][:MAX_CE_STEPS]))
            bundle_specs.append(
                {
                    "cands": cands,
                    "adduct_id": int(b["adduct_id"]),
                    "activation_id": int(b["activation_id"]),
                    "instrument_id": int(b["instrument_id"]),
                    "obs_mzs": obs_mzs,
                    "obs_probs": obs_probs,
                    "ce_steps": ce_lists,
                    "prec_surv": prec_survs,
                    "tau_m": tau_ms,
                    "precursor_mz": float(b["spectra"][0]["precursor_mz"]),
                }
            )

        scored_lists = predictor.score_bundles_batched(
            bundle_specs,
            parsed_by_smi,
            layouts_by_key,
            encoded_cache,
            smi_to_enc_idx,
            model_idx=0,
            base_graph_batch=128,
        )
        score_map = {
            p_idx: arr
            for (p_idx, _, _), arr in zip(need_score, scored_lists, strict=True)
        }
        for p_idx, (b, cands) in enumerate(p_chunk):
            if p_idx in score_map:
                order = np.argsort(-score_map[p_idx])[:keep_k]
                picked = [cands[i] for i in order]
            else:
                picked = cands[:keep_k]
            if picked:
                results.append((b["bundle_key"], picked))

        t_c3 = time.perf_counter()
        done_b = min(len(pending), (c_idx + 1) * chunk_size)
        elapsed_s = t_c3 - t_score_start
        eta_min = (elapsed_s * (len(pending) - done_b) / max(done_b, 1)) / 60.0
        print(
            f"Stage-2 score chunk {c_idx + 1}/{n_chunks} | {done_b:,}/{len(pending):,} | "
            f"cpu={t_c1 - t_c0:.1f}s enc={t_c2 - t_c1:.1f}s score={t_c3 - t_c2:.1f}s | ETA={eta_min:.1f}m"
        )

    if workers > 1 and pending:
        with multiprocessing.get_context("spawn").Pool(
            workers, initializer=_init_layout_worker, initargs=(vocab_c,)
        ) as layout_pool:
            for c_idx, c_start in enumerate(range(0, len(pending), chunk_size)):
                score_chunk(pending[c_start : c_start + chunk_size], layout_pool, c_idx)
    else:
        _init_layout_worker(vocab_c)
        for c_idx, c_start in enumerate(range(0, len(pending), chunk_size)):
            score_chunk(pending[c_start : c_start + chunk_size], None, c_idx)
    return results


def save_stage2_lists(lists: list[tuple[str, list[str]]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lists))


def load_stage2_lists(path: Path) -> list[tuple[str, list[str]]]:
    raw = json.loads(path.read_text())
    return [(str(bkey), list(cands)) for bkey, cands in raw]
