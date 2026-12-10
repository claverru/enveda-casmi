import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from torch.utils.data import Dataset, Sampler

from enveda_casmi.chemistry import (
    SHIFTS,
    metric_key,
    morgan_generator,
)
from enveda_casmi.crossencoder.derivatives import TRANSFORMS
from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.specflux.chemistry import (
    ACTIVATION_CLASSES,
    ACTIVATION_TO_ID,
    ADDUCT_TO_ID,
    FRAG_SCALARS_DIM,
    INSTRUMENT_CLASSES,
    INSTRUMENT_TO_ID,
    MAX_CARRIERS,
    NUM_DH,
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


def banned_keys_for_fold(fold: int, data_root: Path) -> set[str]:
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
    if ood_path.exists():
        for ik in (
            pl.read_parquet(ood_path, columns=["ik14"])["ik14"].drop_nulls().to_list()
        ):
            if len(ik) >= 14:
                banned.add(ik[:14])

    for bench in ("bench-ead", "bench-multims2", "bench-ext"):
        mol_path = data_root / "prepared" / bench / "molecules.parquet"
        if mol_path.exists():
            bmols = pl.read_parquet(mol_path, columns=["metric_key", "smiles"])
            for mk, smi in bmols.iter_rows():
                if mk and len(mk) >= 14:
                    banned.add(mk[:14])
                if smi:
                    m = Chem.MolFromSmiles(smi)
                    if m is not None:
                        try:
                            ik = Chem.MolToInchiKey(m)
                            if ik and len(ik) >= 14:
                                banned.add(ik[:14])
                        except (ValueError, RuntimeError):
                            pass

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
            mass_val = 0.0
            if mol is not None:
                from rdkit.Chem import Descriptors

                mass_val = float(Descriptors.ExactMolWt(mol))
            smiles_cache[smi] = (mk, mass_val)
        mk, mass_val = smiles_cache[smi]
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
        keep = (mz_arr > 0) & (in_arr > 0) & (mz_arr <= prec_mz + 2.0)
        if int(keep.sum()) < MIN_PEAKS:
            return
        mz_arr = mz_arr[keep]
        in_arr = in_arr[keep]
        in_arr = in_arr / max(float(in_arr.max()), 1e-12)
        order = np.argsort(mz_arr)
        if len(order) > MAX_OBS_PEAKS:
            top = np.argsort(-in_arr)[:MAX_OBS_PEAKS]
            top = top[np.argsort(mz_arr[top])]
            mz_arr = mz_arr[top]
            in_arr = in_arr[top]
        else:
            mz_arr = mz_arr[order]
            in_arr = in_arr[order]

        ce_steps = _parse_ce_list(meta.get("COLLISION_ENERGY", ""))
        inst_id = classify_instrument(
            meta.get("INSTRUMENT_TYPE", ""), timstof_flag=False
        )
        records.append(
            {
                "smiles": smi,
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
        self, source: int, row_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if source == 0:
            m = self.spec_mzs[row_idx]
            i = self.spec_ints[row_idx]
            v = (m > 0) & (i > 0)
            return m[v].astype(np.float32), i[v].astype(np.float32)
        if source == 1:
            m = self.mplex_mzs[row_idx]
            i = self.mplex_ints[row_idx]
            v = (m > 0) & (i > 0)
            return m[v].astype(np.float32), i[v].astype(np.float32)
        return self.extra_mzs[row_idx], self.extra_ints[row_idx]


def _filter_peaks_arr(
    mzs: np.ndarray, ints: np.ndarray, prec_mz: float
) -> tuple[np.ndarray, np.ndarray, float, float]:
    valid = (mzs > 0) & (ints > 0) & (mzs <= prec_mz + 2.0)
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

    prec_mask = np.abs(m - prec_mz) <= PRECURSOR_TOL_DA
    total_sum = max(float(v_rel.sum()), 1e-12)
    p_obs = v_rel / total_sum
    prec_share = float(p_obs[prec_mask].sum()) if prec_mask.any() else 0.0
    if len(m) > MAX_OBS_PEAKS:
        top = np.argsort(-p_obs)[:MAX_OBS_PEAKS]
        top = top[np.argsort(m[top])]
        m = m[top]
        v_rel = v_rel[top]
        p_obs = p_obs[top]
        p_obs = p_obs / max(float(p_obs.sum()), 1e-12)
    else:
        order = np.argsort(m)
        m = m[order]
        v_rel = v_rel[order]
        p_obs = p_obs[order]
    tau_m = float(v_rel.min()) if len(v_rel) else 1.0
    return m.astype(np.float32), p_obs.astype(np.float32), prec_share, tau_m


def _build_bundles_from_rows(
    rows: list[dict], banned_keys: set[str]
) -> tuple[list[dict], np.ndarray]:
    grouped: dict[tuple, list[dict]] = {}
    for r in rows:
        mk14 = r["metric_key"][:14]
        ik14 = r["inchikey14"][:14]
        if mk14 in banned_keys or ik14 in banned_keys:
            continue
        key = (
            mk14,
            int(r["adduct_id"]),
            str(r["ingest_lib"]),
            int(r["activation_id"]),
            int(r["instrument_id"]),
        )
        grouped.setdefault(key, []).append(r)

    bundles: list[dict] = []
    mk_counts: dict[str, int] = {}
    for items in grouped.values():
        items_sorted = sorted(
            items,
            key=lambda x: float(np.mean(x["ce_steps"])),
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
        mk_counts[mk14] = mk_counts.get(mk14, 0) + 1
        bundles.append(
            {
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
                    }
                    for it in items
                ],
            }
        )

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
    return bundles, weights


def load_fold_training_bundles(
    fold: int,
    data_root: Path,
    include_multiplex: bool = True,
    include_multims2: bool = True,
    max_raw_rows: int | None = None,
) -> SpectrumBundleStore:
    banned = banned_keys_for_fold(fold, data_root)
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
        .with_columns(
            pl.col("metric_key").str.slice(0, 14).alias("mk14"),
        )
        .filter(~pl.col("mk14").is_in(list(banned)))
    )
    labels = pl.read_parquet(
        struct_dir / "labels.parquet", columns=["normalized_smiles", "structure"]
    )

    spec = pl.read_parquet(spec_dir / "spectra.parquet")
    if max_raw_rows is not None:
        spec = spec.head(max_raw_rows)
    raw_train = (
        pl.scan_parquet(data_root / "raw" / "train.parquet")
        .select(["inchikey14", "instrument_type", "collision_energy_ev"])
        .head(len(spec))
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
    )
    joined = _corrected_monomer_adducts(joined, MAX_PRECURSOR_PPM).filter(
        pl.col("adduct_id").is_in(list(range(len(TEST_ADDUCTS)))),
        ((pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6)
        <= MAX_PRECURSOR_PPM,
    )

    mol_info_cache: dict[str, tuple[int, bool]] = {}

    def mol_info(smi: str) -> tuple[int, bool]:
        if smi not in mol_info_cache:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                mol_info_cache[smi] = (0, False)
            else:
                mol = Chem.RemoveHs(mol)
                n = mol.GetNumAtoms() if len(Chem.GetMolFrags(mol)) == 1 else 0
                n_free = all(a.GetAtomicNum() != 7 for a in mol.GetAtoms())
                mol_info_cache[smi] = (n, n_free)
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
        ]
    ).iter_rows(named=True):
        n_at, is_n_free = mol_info(r["smiles"])
        if n_at < 1 or n_at > 96:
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
            }
        )

    mplex_mzs = None
    mplex_ints = None
    if include_multiplex:
        mplex_dir = find_prepared_dir(data_root, "multiplex-v2")
        mplex_mzs = np.load(mplex_dir / "mzs.npy", mmap_mode="r")
        mplex_ints = np.load(mplex_dir / "intensities.npy", mmap_mode="r")
        mplex_structs = pl.read_parquet(
            mplex_dir / "structures" / "structures.parquet",
            columns=["structure", "smiles"],
        ).with_columns(pl.col("structure").cast(pl.Int64))
        mplex = (
            pl.read_parquet(mplex_dir / "spectra.parquet")
            .filter(
                pl.col("isomer_free"),
                pl.col("adduct_id").is_in(list(range(len(TEST_ADDUCTS)))),
                pl.col("count") >= MIN_PEAKS,
                ~pl.col("metric_key").str.slice(0, 14).is_in(list(banned)),
                ((pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6)
                <= MAX_PRECURSOR_PPM,
            )
            .join(mplex_structs, on="structure", how="inner")
        )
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
            n_at, is_n_free = mol_info(r["smiles"])
            if n_at < 1 or n_at > 96:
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
                n_at, is_n_free = mol_info(r["smiles"])
                if n_at < 1 or n_at > 96:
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


def mine_channel_c_vocab(
    fold: int,
    data_root: Path,
    max_spectra: int = 12_000,
    seed: int = 42,
) -> ChannelCVocab:
    from collections import Counter

    banned = banned_keys_for_fold(fold, data_root)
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
        columns=["row", "count", "normalized_smiles", "adduct_id", "precursor_mz"],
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
    coc = joined.filter(pl.col("coconut"))
    non = joined.filter(~pl.col("coconut"))
    half = max_spectra // 2
    s1 = coc.sample(n=min(half, coc.height), seed=seed) if coc.height else coc
    s2 = non.sample(n=min(half, non.height), seed=seed) if non.height else non
    samp = pl.concat([s1, s2])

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
        m = mzs_mm[row_idx].astype(np.float64)
        v = ints_mm[row_idx].astype(np.float64)
        prec = float(r["precursor_mz"])
        keep = (m > 0) & (v > 0) & (m < prec - 2.0)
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
                orig = int(order[lo[i]])
                fi = 1 + (orig // len(dh))
                hs = int(dh[orig % len(dh)])
                if cl.frag_has_other[fi]:
                    continue
                fvec = cl.frag_formula[fi].copy()
                fvec[0] = max(0, int(fvec[0]) + hs)
                frag_counter[tuple(fvec.tolist())] += 1
                nlvec = parent_fc - fvec
                if np.all(nlvec >= 0):
                    nl_counter[tuple(nlvec.tolist())] += 1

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

        built = featurize_candidate_bundle(
            b["smiles"], b["adduct_id"], b["activation_id"], inst_id, self.vocab_c
        )
        assert built is not None
        graph, cleaved, layout = built

        obs_mzs: list[np.ndarray] = []
        obs_probs: list[np.ndarray] = []
        ce_steps_list: list[list[float]] = []
        prec_survs: list[float] = []
        tau_ms: list[float] = []
        for sp in b["spectra"]:
            raw_m, raw_i = self.store.get_spectrum_peaks(sp["source"], sp["row"])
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


class BucketedBundleSampler(Sampler[list[tuple[int, int]]]):
    def __init__(
        self,
        store: SpectrumBundleStore,
        batch_size: int = 64,
        epoch_bundles: int = MAX_BUNDLES_PER_EPOCH,
        seed: int = 0,
    ):
        self.store = store
        self.batch_size = batch_size
        self.epoch_bundles = (
            min(epoch_bundles, len(store.bundles))
            if epoch_bundles <= 0
            else epoch_bundles
        )
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return max(1, (self.epoch_bundles + self.batch_size - 1) // self.batch_size)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        n_total = len(self.store.bundles)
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
            rng.shuffle(pos)
            for s in range(0, len(pos), self.batch_size):
                chunk = chosen[pos[s : s + self.batch_size]]
                batches.append(
                    [(int(idx), step * 1024 + j) for j, idx in enumerate(chunk)]
                )
                step += 1
        rng.shuffle(batches)
        self.epoch += 1
        yield from batches


def collate_candidate_graphs(items: list[dict]) -> dict:
    b_size = len(items)
    max_n = bucket_width(max(len(x["graph"].atoms) for x in items))
    max_f = max(len(x["cleaved"].masses) for x in items)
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
    frag_cuts = torch.full((b_size, max_f, 2, 2), -1, dtype=torch.long)
    frag_scalars = torch.zeros((b_size, max_f, FRAG_SCALARS_DIM), dtype=torch.float32)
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


def collate_stage1(items: list[dict]) -> dict:
    batch = collate_candidate_graphs(items)
    b_size = len(items)
    max_s = max(len(x["obs_mzs"]) for x in items)
    max_o = max((len(m) for x in items for m in x["obs_mzs"]), default=1)
    max_o = max(1, max_o)

    ce_vals = torch.full((b_size, max_s, MAX_CE_STEPS), -1.0, dtype=torch.float32)
    ce_mask = torch.zeros((b_size, max_s, MAX_CE_STEPS), dtype=torch.bool)
    spec_mask = torch.zeros((b_size, max_s), dtype=torch.bool)
    obs_mz = torch.zeros((b_size, max_s, max_o), dtype=torch.float32)
    obs_prob = torch.zeros((b_size, max_s, max_o), dtype=torch.float32)
    obs_mask = torch.zeros((b_size, max_s, max_o), dtype=torch.bool)
    prec_surv = torch.zeros((b_size, max_s), dtype=torch.float32)
    tau_m = torch.ones((b_size, max_s), dtype=torch.float32)
    precursor_mz = torch.tensor(
        [float(x["precursor_mz"]) for x in items], dtype=torch.float32
    )

    for b, it in enumerate(items):
        for s in range(len(it["obs_mzs"])):
            spec_mask[b, s] = True
            steps = it["ce_steps"][s][:MAX_CE_STEPS]
            for e_i, e_v in enumerate(steps):
                ce_vals[b, s, e_i] = float(e_v)
                ce_mask[b, s, e_i] = True
            m = it["obs_mzs"][s]
            p = it["obs_probs"][s]
            o_n = len(m)
            if o_n > 0:
                obs_mz[b, s, :o_n] = torch.from_numpy(m)
                obs_prob[b, s, :o_n] = torch.from_numpy(p)
                obs_mask[b, s, :o_n] = True
            prec_surv[b, s] = float(it["prec_surv"][s])
            tau_m[b, s] = float(it["tau_m"][s])

    batch.update(
        {
            "ce_vals": ce_vals,
            "ce_mask": ce_mask,
            "spec_mask": spec_mask,
            "obs_mz": obs_mz,
            "obs_prob": obs_prob,
            "obs_mask": obs_mask,
            "prec_surv": prec_surv,
            "tau_m": tau_m,
            "precursor_mz": precursor_mz,
        }
    )
    return batch


class Stage2ListDataset(Dataset):
    def __init__(
        self,
        store: SpectrumBundleStore,
        isomer_lists: list[tuple[int, list[str]]],
        vocab_c: ChannelCVocab | None = None,
        dropout_rate: float = 0.15,
        seed: int = 0,
    ):
        self.store = store
        self.isomer_lists = isomer_lists
        self.vocab_c = vocab_c
        self.dropout_rate = dropout_rate
        self.seed = seed

    def __len__(self) -> int:
        return len(self.isomer_lists)

    def __getitem__(self, idx: int) -> dict:
        bundle_idx, decoy_smiles = self.isomer_lists[idx]
        b = self.store.bundles[bundle_idx]
        rng = np.random.default_rng(self.seed + idx)
        inst_id = int(b["instrument_id"])
        drop_ce = False
        if self.dropout_rate > 0:
            if rng.random() < self.dropout_rate:
                inst_id = INSTRUMENT_TO_ID["Unknown"]
            if rng.random() < self.dropout_rate:
                drop_ce = True

        candidates = []
        truth_built = featurize_candidate_bundle(
            b["smiles"], b["adduct_id"], b["activation_id"], inst_id, self.vocab_c
        )
        assert truth_built is not None
        candidates.append(
            {
                "graph": truth_built[0],
                "cleaved": truth_built[1],
                "layout": truth_built[2],
                "adduct_id": b["adduct_id"],
                "activation_id": b["activation_id"],
                "instrument_id": inst_id,
            }
        )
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

        obs_mzs: list[np.ndarray] = []
        obs_probs: list[np.ndarray] = []
        ce_steps_list: list[list[float]] = []
        prec_survs: list[float] = []
        tau_ms: list[float] = []
        for sp in b["spectra"]:
            raw_m, raw_i = self.store.get_spectrum_peaks(sp["source"], sp["row"])
            fm, fp, ps, tm = _filter_peaks_arr(raw_m, raw_i, sp["precursor_mz"])
            obs_mzs.append(fm)
            obs_probs.append(fp)
            ce_steps_list.append([-1.0] if drop_ce else list(sp["ce_steps"]))
            prec_survs.append(ps)
            tau_ms.append(tm)

        return {
            "candidates": candidates,
            "obs_mzs": obs_mzs,
            "obs_probs": obs_probs,
            "ce_steps": ce_steps_list,
            "prec_surv": prec_survs,
            "tau_m": tau_ms,
            "precursor_mz": b["precursor_mz"],
        }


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

    max_s = max(len(x["obs_mzs"]) for x in items)
    max_o = max(1, max((len(m) for x in items for m in x["obs_mzs"]), default=1))
    ce_vals = torch.full((q_count, max_s, MAX_CE_STEPS), -1.0, dtype=torch.float32)
    ce_mask = torch.zeros((q_count, max_s, MAX_CE_STEPS), dtype=torch.bool)
    spec_mask = torch.zeros((q_count, max_s), dtype=torch.bool)
    obs_mz = torch.zeros((q_count, max_s, max_o), dtype=torch.float32)
    obs_prob = torch.zeros((q_count, max_s, max_o), dtype=torch.float32)
    obs_mask = torch.zeros((q_count, max_s, max_o), dtype=torch.bool)
    prec_surv = torch.zeros((q_count, max_s), dtype=torch.float32)
    tau_m = torch.ones((q_count, max_s), dtype=torch.float32)
    precursor_mz = torch.tensor(
        [float(x["precursor_mz"]) for x in items], dtype=torch.float32
    )

    for q_idx, it in enumerate(items):
        for s in range(len(it["obs_mzs"])):
            spec_mask[q_idx, s] = True
            steps = it["ce_steps"][s][:MAX_CE_STEPS]
            for e_i, e_v in enumerate(steps):
                ce_vals[q_idx, s, e_i] = float(e_v)
                ce_mask[q_idx, s, e_i] = True
            m = it["obs_mzs"][s]
            p = it["obs_probs"][s]
            o_n = len(m)
            if o_n > 0:
                obs_mz[q_idx, s, :o_n] = torch.from_numpy(m)
                obs_prob[q_idx, s, :o_n] = torch.from_numpy(p)
                obs_mask[q_idx, s, :o_n] = True
            prec_surv[q_idx, s] = float(it["prec_surv"][s])
            tau_m[q_idx, s] = float(it["tau_m"][s])

    return {
        "graph_batch": graph_batch,
        "cand_valid": cand_valid,
        "cand_owner": torch.tensor(cand_owner, dtype=torch.long),
        "cand_slot": torch.tensor(cand_slot, dtype=torch.long),
        "ce_vals": ce_vals,
        "ce_mask": ce_mask,
        "spec_mask": spec_mask,
        "obs_mz": obs_mz,
        "obs_prob": obs_prob,
        "obs_mask": obs_mask,
        "prec_surv": prec_surv,
        "tau_m": tau_m,
        "precursor_mz": precursor_mz,
    }


def _regioisomer_edits(
    smiles: str, mk14: str, banned: set[str], max_edits: int = 2
) -> list[str]:
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    out: list[str] = []
    seen = {mk14}
    for inv_idx in range(len(TRANSFORMS)):
        if inv_idx % 2 != 0:
            continue
        rxn_inv = AllChem.ReactionFromSmarts(TRANSFORMS[inv_idx][1])
        rxn_fwd = AllChem.ReactionFromSmarts(TRANSFORMS[inv_idx + 1][1])
        prods = rxn_inv.RunReactants((mol,))
        for prod_tuple in prods:
            inter = prod_tuple[0]
            try:
                Chem.SanitizeMol(inter)
            except (ValueError, RuntimeError):
                continue
            re_prods = rxn_fwd.RunReactants((inter,))
            for rp_tuple in re_prods:
                cand = rp_tuple[0]
                try:
                    Chem.SanitizeMol(cand)
                except (ValueError, RuntimeError):
                    continue
                if len(Chem.GetMolFrags(cand)) != 1 or cand.GetNumAtoms() > 96:
                    continue
                cand_smi = Chem.MolToSmiles(cand)
                cand_mk = metric_key(cand_smi)
                if (
                    cand_mk is not None
                    and cand_mk[:14] not in seen
                    and cand_mk[:14] not in banned
                ):
                    seen.add(cand_mk[:14])
                    out.append(cand_smi)
                    if len(out) >= max_edits:
                        return out
    return out


def mine_stage2_hard_isomers(
    store: SpectrumBundleStore,
    data_root: Path,
    predictor=None,
    max_bundles: int = 50_000,
    top_tanimoto: int = 32,
    keep_k: int = 8,
    seed: int = 42,
) -> list[tuple[int, list[str]]]:
    rng = np.random.default_rng(seed)
    banned = store.banned_keys
    struct_dir = find_prepared_dir(data_root, "structures-v2")
    structs = (
        pl.read_parquet(
            struct_dir / "structures.parquet", columns=["metric_key", "smiles", "mass"]
        )
        .with_columns(
            (pl.col("mass") * 2000.0).round(0).cast(pl.Int64).alias("mass_bin"),
            pl.col("metric_key").str.slice(0, 14).alias("mk14"),
        )
        .filter(~pl.col("mk14").is_in(list(banned)))
    )

    buckets: dict[int, list[tuple[str, str]]] = {}
    for mk14, smi, mbin in structs.select("mk14", "smiles", "mass_bin").iter_rows():
        buckets.setdefault(int(mbin), []).append((mk14, smi))

    indices = np.arange(len(store.bundles))
    if len(indices) > max_bundles:
        indices = rng.choice(indices, size=max_bundles, replace=False, p=store.weights)

    gen = morgan_generator(2, 2048)
    fp_cache: dict[str, set[int]] = {}

    def fp_bits(smi: str) -> set[int]:
        if smi not in fp_cache:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                fp_cache[smi] = set()
            else:
                fp_cache[smi] = set(gen.GetFingerprint(m).GetOnBits())
        return fp_cache[smi]

    results: list[tuple[int, list[str]]] = []
    formula_cache: dict[str, tuple[int, ...] | None] = {}

    def get_formula(smi: str) -> tuple[int, ...] | None:
        if smi not in formula_cache:
            g = featurize_molecule(smi)
            formula_cache[smi] = None if g is None else tuple(g.parent_formula.tolist())
        return formula_cache[smi]

    for b_idx in indices.tolist():
        b = store.bundles[b_idx]
        mbin = round(b["mass"] * 2000.0)
        pool = buckets.get(mbin, [])
        truth_bits = fp_bits(b["smiles"])
        truth_form = get_formula(b["smiles"])
        if not truth_bits or truth_form is None:
            continue
        scored_pool: list[tuple[float, str]] = []
        seen_mk = {b["mk14"]}
        for mk14, smi in pool[:256]:
            if mk14 in seen_mk:
                continue
            seen_mk.add(mk14)
            if get_formula(smi) != truth_form:
                continue
            dbits = fp_bits(smi)
            if not dbits:
                continue
            inter = len(truth_bits & dbits)
            union = len(truth_bits | dbits)
            tan = inter / union if union else 0.0
            scored_pool.append((tan, smi))
        scored_pool.sort(key=lambda x: -x[0])
        cands = [smi for _, smi in scored_pool[:top_tanimoto]]
        regio = _regioisomer_edits(b["smiles"], b["mk14"], banned, max_edits=2)
        for rs in regio:
            if rs not in cands and get_formula(rs) == truth_form:
                cands.append(rs)
        if not cands:
            continue
        if predictor is not None and len(cands) > keep_k:
            queries = []
            for sp in b["spectra"]:
                raw_m, raw_i = store.get_spectrum_peaks(sp["source"], sp["row"])
                queries.append(
                    {
                        "mzs": raw_m,
                        "intensities": raw_i,
                        "ce_steps": sp["ce_steps"],
                        "adduct": TEST_ADDUCTS[b["adduct_id"]],
                        "activation": ACTIVATION_CLASSES[b["activation_id"]],
                        "instrument": INSTRUMENT_CLASSES[b["instrument_id"]],
                        "timstof": b["instrument_id"] == 1,
                        "precursor_mz": sp["precursor_mz"],
                    }
                )
            cand_scores, _ = predictor.score_smiles_against_queries(cands, queries)
            order = np.argsort(-cand_scores)[:keep_k]
            picked = [cands[i] for i in order]
        else:
            picked = cands[:keep_k]
        if picked:
            results.append((b_idx, picked))
    return results


def save_stage2_lists(lists: list[tuple[int, list[str]]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lists))


def load_stage2_lists(path: Path) -> list[tuple[int, list[str]]]:
    raw = json.loads(path.read_text())
    return [(int(idx), list(cands)) for idx, cands in raw]
