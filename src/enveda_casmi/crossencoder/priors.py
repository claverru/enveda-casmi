import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl

from enveda_casmi.chemistry import ADDUCT_SHIFTS
from enveda_casmi.data.spectra import (
    ADDUCT_IDS,
    NEGATIVE_ADDUCT_IDS,
    OTHER_ADDUCT,
    POSITIVE_ADDUCT_IDS,
)

DEPOSITOR_CLASSES = (
    "spectral",
    "patents",
    "medchem",
    "vendors",
    "natural_products",
    "metabolomes",
)
ADDUCT_NAMES = tuple(ADDUCT_SHIFTS)
ADDUCT_POSITIVE = np.array([name.endswith("+") for name in ADDUCT_NAMES])
ADDUCT_TERMS = ("adduct_present", "adduct_absent")
V3_PRIORS = ("npx_v2", "e180_only_non_np")
V3_WIDTH = len(V3_PRIORS)
SPECTRA_COUNTS = ("positive_spectra", "negative_spectra")
LOGITS = tuple(f"logit_{index}" for index in range(len(ADDUCT_NAMES)))
PRIORS_DIR = "priors"
STRUCTURE_PRIORS = "structures.parquet"
MOLECULE_PRIORS = "molecules.parquet"
DEPOSITORS = "depositors.parquet"
ADDUCT_MODEL = "adducts.npz"
NPX_DIR = "npx_v2"
NPX_META = "npx_meta.json"
NPX_KEY_FOLDS = "key_folds.parquet"
E180_ONLY_NON_NP = "e180_only_non_np.parquet"
DEPOSITOR_SCALE = 5.0
ADDUCT_SCALE = 5.0
NPX_CLAMP = 5.0
PROBABILITY_FLOOR = 1e-3
CHUNK = 32_768


EXTRA_WIDTH = len(DEPOSITOR_CLASSES) + len(ADDUCT_TERMS)


def has_v3_priors(source: Path) -> bool:
    return (source / NPX_DIR).is_dir() and (source / E180_ONLY_NON_NP).exists()


def adduct_patterns(spectra: pl.DataFrame) -> pl.DataFrame:
    adduct = pl.col("adduct_id")
    tested = adduct < len(ADDUCT_NAMES)
    return spectra.group_by("molecule_id", maintain_order=True).agg(
        observed=pl.when(tested)
        .then(pl.lit(2, pl.Int64).pow(adduct.cast(pl.Int64)))
        .otherwise(0)
        .unique()
        .sum()
        .cast(pl.Int32),
        positive_spectra=adduct.is_in(POSITIVE_ADDUCT_IDS).sum().cast(pl.Int32),
        negative_spectra=adduct.is_in(NEGATIVE_ADDUCT_IDS).sum().cast(pl.Int32),
    )


def adduct_ids(spectra: pl.DataFrame) -> pl.DataFrame:
    return spectra.with_columns(
        adduct_id=pl.col("adduct")
        .replace_strict(ADDUCT_IDS, default=OTHER_ADDUCT, return_dtype=pl.Int16)
        .fill_null(OTHER_ADDUCT)
    )


def context_matrix(patterns: pl.DataFrame) -> np.ndarray:
    positive = patterns["positive_spectra"].to_numpy().astype(np.float32)
    negative = patterns["negative_spectra"].to_numpy().astype(np.float32)
    return np.stack(
        [positive > 0, negative > 0, np.log1p(positive), np.log1p(negative)], axis=1
    ).astype(np.float32)


def observed_mask(patterns: pl.DataFrame) -> np.ndarray:
    bits = patterns["observed"].to_numpy().astype(np.int64)
    return ((bits[:, None] >> np.arange(len(ADDUCT_NAMES))) & 1).astype(bool)


def measured_mask(patterns: pl.DataFrame) -> np.ndarray:
    positive = patterns["positive_spectra"].to_numpy() > 0
    negative = patterns["negative_spectra"].to_numpy() > 0
    return np.where(ADDUCT_POSITIVE, positive[:, None], negative[:, None])


def bit_logits(packed: np.ndarray, weight: np.ndarray) -> np.ndarray:
    found = np.zeros((len(packed), weight.shape[1]), np.float32)
    for start in range(0, len(packed), CHUNK):
        bits = np.unpackbits(np.asarray(packed[start : start + CHUNK]), axis=1)
        found[start : start + CHUNK] = bits.astype(np.float32) @ weight
    return found


class AdductModel:
    def __init__(self, weight: np.ndarray, context: np.ndarray, bias: np.ndarray):
        self.weight = weight.astype(np.float32)
        self.context = context.astype(np.float32)
        self.bias = bias.astype(np.float32)

    @classmethod
    def load(cls, path: Path) -> "AdductModel":
        saved = np.load(path)
        if tuple(saved["adducts"].tolist()) != ADDUCT_NAMES:
            raise ValueError(f"{path} was fitted on other adducts")
        return cls(saved["weight"], saved["context"], saved["bias"])

    def save(self, path: Path, **extra) -> None:
        np.savez(
            path,
            weight=self.weight,
            context=self.context,
            bias=self.bias,
            adducts=np.array(ADDUCT_NAMES),
            **extra,
        )

    def structure_logits(self, packed: np.ndarray) -> np.ndarray:
        return bit_logits(packed, self.weight)

    def context_logits(self, patterns: pl.DataFrame) -> np.ndarray:
        return context_matrix(patterns) @ self.context + self.bias


def log_likelihoods(
    logits: np.ndarray, observed: np.ndarray, measured: np.ndarray
) -> np.ndarray:
    probability = np.clip(
        1 / (1 + np.exp(-logits)), PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR
    )
    present = (np.log(probability) * observed).sum(axis=-1)
    absent = (np.log1p(-probability) * (measured & ~observed)).sum(axis=-1)
    return np.stack([present, absent], axis=-1).astype(np.float32)


def npx_v2_scores(keys: pl.DataFrame, packed: np.ndarray, npx_dir: Path) -> np.ndarray:
    import lightgbm as lgb

    meta = json.loads((npx_dir / NPX_META).read_text())
    folds = int(meta["folds"])
    mean = float(meta["mean"])
    std = max(float(meta["std"]), 1e-6)
    boosters = [
        lgb.Booster(model_file=str(npx_dir / f"fold-{fold}.txt"))
        for fold in range(folds)
    ]
    key_folds = pl.read_parquet(npx_dir / NPX_KEY_FOLDS)
    assigned = (
        keys.join(key_folds, on="key", how="left", maintain_order="left")["hash_fold"]
        .fill_null(-1)
        .to_numpy()
    )
    scores = np.empty(len(packed), np.float32)
    for start in range(0, len(packed), CHUNK):
        end = min(start + CHUNK, len(packed))
        bits = np.unpackbits(np.asarray(packed[start:end]), axis=1).astype(np.float32)
        chunk_folds = assigned[start:end]
        preds = np.stack(
            [booster.predict(bits, raw_score=True) for booster in boosters], axis=1
        )
        out = preds.mean(axis=1)
        in_fold = chunk_folds >= 0
        if in_fold.any():
            out[in_fold] = preds[in_fold, chunk_folds[in_fold]]
        scores[start:end] = np.clip((out - mean) / std, -NPX_CLAMP, NPX_CLAMP).astype(
            np.float32
        )
    return scores


def write_set_priors(root: Path, source: Path) -> None:
    from enveda_casmi.crossencoder.store import FINGERPRINTS, MOLECULES, STRUCTURES

    folder = root / PRIORS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    model = AdductModel.load(source / ADDUCT_MODEL)
    keys = pl.read_parquet(root / STRUCTURES, columns=["key"])
    depositors_path = source / DEPOSITORS
    staged_depositors = None
    if str(depositors_path.resolve()).startswith("/kaggle/input/"):
        staged_depositors = folder / f"{DEPOSITORS}.tmp"
        shutil.copyfile(depositors_path, staged_depositors)
        depositors_path = staged_depositors
    try:
        depositors = (
            pl.scan_parquet(depositors_path)
            .join(keys.lazy(), on="key", how="semi")
            .collect(engine="streaming")
        )
    finally:
        if staged_depositors is not None:
            staged_depositors.unlink(missing_ok=True)
    packed = np.load(root / FINGERPRINTS, mmap_mode="r")
    logits = model.structure_logits(packed)
    table = (
        keys.with_columns(
            pl.Series(name, logits[:, index]) for index, name in enumerate(LOGITS)
        )
        .join(depositors, on="key", how="left", maintain_order="left")
        .with_columns(pl.col(name).fill_null(0) for name in DEPOSITOR_CLASSES)
    )
    if has_v3_priors(source):
        npx = npx_v2_scores(keys, packed, source / NPX_DIR)
        e180_keys = pl.read_parquet(
            source / E180_ONLY_NON_NP, columns=["key"]
        ).with_columns(e180_only_non_np=pl.lit(1.0, pl.Float32))
        table = (
            table.with_columns(pl.Series("npx_v2", npx))
            .join(e180_keys, on="key", how="left", maintain_order="left")
            .with_columns(pl.col("e180_only_non_np").fill_null(0.0).cast(pl.Float32))
        )
    staged = folder / f"{STRUCTURE_PRIORS}.partial"
    table.write_parquet(staged)
    staged.rename(folder / STRUCTURE_PRIORS)
    names = pl.read_parquet(root / MOLECULES, columns=["molecule_id"])
    spectra = adduct_ids(
        pl.read_parquet(root / "test.parquet", columns=["molecule_id", "adduct"])
    )
    patterns = names.join(
        adduct_patterns(spectra), on="molecule_id", how="left", maintain_order="left"
    ).with_columns(pl.col("observed", *SPECTRA_COUNTS).fill_null(0))
    context = model.context_logits(patterns)
    molecules = patterns.with_columns(
        pl.Series(name, context[:, index]) for index, name in enumerate(LOGITS)
    )
    staged = folder / f"{MOLECULE_PRIORS}.partial"
    molecules.write_parquet(staged)
    staged.rename(folder / MOLECULE_PRIORS)
    shutil.copyfile(source / ADDUCT_MODEL, folder / ADDUCT_MODEL)


class SetPriors:
    def __init__(
        self,
        root: Path,
        structures: pl.DataFrame,
        molecules: pl.DataFrame,
        blind_counts: bool = False,
    ):
        folder = root / PRIORS_DIR
        table = structures.select("key").join(
            pl.read_parquet(folder / STRUCTURE_PRIORS),
            on="key",
            how="left",
            maintain_order="left",
        )
        rows = molecules.select("molecule_id").join(
            pl.read_parquet(folder / MOLECULE_PRIORS),
            on="molecule_id",
            how="left",
            maintain_order="left",
        )
        if table[LOGITS[0]].null_count() or rows[LOGITS[0]].null_count():
            raise ValueError(f"{folder} misses structures or molecules: rerun priors")
        self.depositors = (
            np.log1p(table.select(DEPOSITOR_CLASSES).to_numpy().astype(np.float32))
            / DEPOSITOR_SCALE
        )
        self.structure_logits = table.select(LOGITS).to_numpy().astype(np.float32)
        self.context_logits = (
            AdductModel.load(folder / ADDUCT_MODEL).context_logits(
                rows.with_columns(pl.col(*SPECTRA_COUNTS).clip(0, 1))
            )
            if blind_counts
            else rows.select(LOGITS).to_numpy().astype(np.float32)
        )
        self.observed = observed_mask(rows)
        self.measured = measured_mask(rows)
        self.has_v3 = all(name in table.columns for name in V3_PRIORS)
        if self.has_v3:
            self.npx_v2 = (
                table["npx_v2"].fill_null(0.0).to_numpy().astype(np.float32)[:, None]
            )
            self.e180_only_non_np = (
                table["e180_only_non_np"]
                .fill_null(0.0)
                .to_numpy()
                .astype(np.float32)[:, None]
            )
            self.width = EXTRA_WIDTH + V3_WIDTH
        else:
            self.width = EXTRA_WIDTH

    def rows(
        self,
        molecule: int,
        sids: np.ndarray,
        masked: np.ndarray,
        bank: np.ndarray | None = None,
    ) -> np.ndarray:
        depositors = self.depositors[sids].copy()
        depositors[masked] = 0.0
        logits = self.structure_logits[sids] + self.context_logits[molecule]
        adducts = (
            log_likelihoods(logits, self.observed[molecule], self.measured[molecule])
            / ADDUCT_SCALE
        )
        parts = [depositors, adducts]
        if self.has_v3:
            parts.append(self.npx_v2[sids])
            e180 = self.e180_only_non_np[sids].copy()
            hide = masked if bank is None else (masked | ~bank)
            e180[hide] = 0.0
            parts.append(e180)
        return np.concatenate(parts, axis=1)
