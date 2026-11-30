import json
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCT_SHIFTS, ADDUCTS, OTHER_ADDUCT, metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder import references
from enveda_casmi.crossencoder.store import (
    CONDITION_CLASSES,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    PAIR_ROWS,
    REFERENCE_DIR,
    REFERENCE_HEIGHT,
    REFERENCE_INSTRUMENT,
    REFERENCE_MZ,
    REFERENCE_SPECTRA,
)
from enveda_casmi.data.dataset import (
    FINGERPRINTS,
    FORMULAS,
    INTENSITIES,
    LABELS,
    MZS,
    SPECTRA,
    STRUCTURES,
)
from enveda_casmi.data.spectra import ADDUCT_IDS, clean_peaks, spectrum_features
from enveda_casmi.data.structures import key_codes, write_structures
from enveda_casmi.glacier.training import INSTRUMENT_IDS, instrument_class
from enveda_casmi.inference.retrieval import POOL_PRIORS, PRIOR_FILES, ROWS
from enveda_casmi.provenance import write_manifest
from enveda_casmi.training.lightning import corrected_adducts
from scripts.tools.build_multiplex_training import records as multiplex_records

SOURCES = ("multiplex", "massbank", "gnps", "e180_replay")
MASSBANK = Path("data/external/massbank-2026.03/MassBank_NISTformat.msp")
MULTIPLEX = Path("data/external/multiplex")
GNPS = Path("data/external/gnps-all/ALL_GNPS_NO_PROPOGATED.mgf")
E180_REPLAY = Path("data/prepared/e180-replay")
BASE_REFERENCES = Path(
    "outputs/kaggle/ranker-roles/dataset-fold0-full-e4/bank-references"
)
SIDE = "side"
KEY_PEAKS = 5
KEY_SCALE = 100.0
KEY_COLUMNS = tuple(f"k{place}" for place in range(KEY_PEAKS + 1))
CHUNK = 20_000
BANK_CHUNK = 200_000
MIN_RAW_PEAKS = 5
IN_SILICO_QUALITY = 4
MAX_ISOMERS = 5
PUTATIVE_LIBRARIES = ("GNPS-NIST14-MATCHES",)
NORMALIZED_REFERENCE = 500.0
MAX_ENERGY = 300.0
NUMBER = re.compile(r"\d+(?:\.\d+)?")
ION_SOURCES = ("LC-ESI-", "LC-APCI-", "LC-APPI-", "DI-ESI-", "ESI-", "APCI-", "N/A-")
ADDUCT_NAMES = {
    "M+H": "[M+H]+",
    "M+NH4": "[M+NH4]+",
    "M+Na": "[M+Na]+",
    "M+K": "[M+K]+",
    "M+H-H2O": "[M-H2O+H]+",
    "M-H2O+H": "[M-H2O+H]+",
    "M+H-2H2O": "[M-2H2O+H]+",
    "M-2H2O+H": "[M-2H2O+H]+",
    "M-H": "[M-H]-",
    "M-H2O-H": "[M-H2O-H]-",
    "M-H-H2O": "[M-H2O-H]-",
    "M+FA-H": "[M+CH2O2-H]-",
    "M+FA": "[M+CH2O2-H]-",
    "M+HCOO": "[M+CH2O2-H]-",
    "M+formate": "[M+CH2O2-H]-",
    "M+CH2O2-H": "[M+CH2O2-H]-",
    "M+HCOOH-H": "[M+CH2O2-H]-",
    "M+Cl": "[M+Cl]-",
    "2M+H": "[2M+H]+",
    "2M+Na": "[2M+Na]+",
    "2M-H": "[2M-H]-",
}
SCHEMA = {
    "source": pl.String,
    "library": pl.String,
    "spectrum_key": pl.String,
    "smiles": pl.String,
    "adduct": pl.String,
    "precursor_mz": pl.Float64,
    "collision_energy_ev": pl.List(pl.Float64),
    "instrument_type": pl.String,
    "base_peak_intensity": pl.Float64,
    "ms2_mzs": pl.List(pl.Float64),
    "ms2_normalized_intensities": pl.List(pl.Float64),
}


class BankExtraCLI(CLISettings):
    model_config = describe(
        "Build the outside bank rows for the ranker kernel (CPU): every Multiplex "
        "Synthesis Library record (all roles), MassBank 2026.03 MS2 records, the "
        "GNPS library without propagated annotations (in-silico quality and "
        "NIST14-match libraries left out), and the Bruker timsTOF spectra of "
        "data/prepared/e180-replay, cleaned by the spectra cache's rules "
        "(known adduct, peaks above 0 and up to precursor + margin, top 100, at "
        "least min_peaks, adduct relabelled and precursor error within the config's "
        "ppm against the structure mass), then deduplicated by the loose key "
        "(precursor and five most intense peaks rounded to 0.01) against every "
        "labelled spectrum, and against each other per structure in source order (a "
        "Multiplex spectrum listed under several candidate isomers keeps one row per "
        "isomer, and one listed under more than 5 structures is dropped); one "
        "structure a "
        "metric key, labelled keys keeping their id and the others ids after the "
        "labelled ones with fingerprints, formulas and the pool's database priors. "
        "Writes spectra.parquet, mzs.npy, intensities.npy, structures.parquet, "
        "fingerprints.npy, formulas.npy, the measured-peak store extended with the "
        "new (structure, adduct) blocks (reference/) and counts.json"
    )

    config: Path = Field(description="Experiment YAML file")
    output: Path = Field(description="Directory to write")
    base_references: Path = Field(
        default=BASE_REFERENCES,
        description="Folder holding the kernel's bank-references reference/",
    )
    processes: int = Field(default=4, description="Structure worker processes")

    def cli_cmd(self) -> None:
        RDLogger.DisableLog("rdApp.*")
        config = load_config(self.config)
        self.output.mkdir(parents=True, exist_ok=True)
        bank = bank_keys(config)
        counts = {name: Counter() for name in SOURCES}
        parts = []
        for name, frames in (
            ("multiplex", multiplex_frames()),
            ("massbank", massbank_frames(MASSBANK)),
            ("gnps", gnps_frames(GNPS)),
            ("e180_replay", e180_replay_frames(E180_REPLAY)),
        ):
            for frame in frames:
                parts.append(cleaned(frame, config, bank, counts[name]))
        rows = pl.concat([meta for meta, _, _ in parts])
        mzs = np.concatenate([part for _, part, _ in parts])
        intensities = np.concatenate([part for _, _, part in parts])
        del parts
        rows, structures = structured(rows, config, self.output, self.processes)
        rows = checked(rows, config)
        rows = rows.unique(
            [*KEY_COLUMNS, "structure"], keep="first", maintain_order=True
        )
        rows, capped = isomer_capped(rows, labelled_count(config))
        positions = rows["position"].to_numpy()
        rows = rows.with_columns(row=pl.int_range(pl.len(), dtype=pl.Int32))
        offset = labelled_count(config)
        rows, structures = renumbered(rows, structures, config, offset)
        write_rows(
            self.output, rows, mzs[positions], intensities[positions], structures
        )
        extend_store(
            self.output, self.base_references, rows, offset + structures.height
        )
        report = summary(rows, structures, counts, offset) | {"isomer cap": capped}
        (self.output / "counts.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report, indent=1), flush=True)
        write_manifest(
            self.output,
            "bank-extra",
            {
                "spectra": rows.height,
                "new_structures": structures.height,
                "structure_offset": offset,
                "structures": config.structures_dir.name,
                "spectra_cache": config.spectra_dir.name,
                "base_references": str(self.base_references),
            },
            [
                str(MASSBANK),
                str(GNPS),
                str(E180_REPLAY / "test.parquet"),
                *map(str, sorted(MULTIPLEX.glob("*.mgf"))),
            ],
            rule_version=2,
        )


def labelled_count(config) -> int:
    return np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r").shape[0]


def loose_columns(
    mzs: np.ndarray, intensities: np.ndarray, precursors: np.ndarray
) -> dict[str, np.ndarray]:
    order = np.lexsort((mzs, -intensities), axis=1)[:, :KEY_PEAKS]
    top = np.take_along_axis(mzs, order, axis=1)
    peaks = np.sort(
        np.rint(top.astype(np.float64) * KEY_SCALE).astype(np.int64), axis=1
    )
    columns = {
        KEY_COLUMNS[0]: np.rint(
            precursors.astype(np.float32).astype(np.float64) * KEY_SCALE
        ).astype(np.int64)
    }
    for place in range(KEY_PEAKS):
        columns[KEY_COLUMNS[place + 1]] = peaks[:, place]
    return columns


def bank_keys(config) -> pl.DataFrame:
    precursors = pl.read_parquet(
        config.spectra_dir / SPECTRA, columns=["precursor_mz"]
    )["precursor_mz"].to_numpy()
    mzs = np.load(config.spectra_dir / MZS, mmap_mode="r")
    intensities = np.load(config.spectra_dir / INTENSITIES, mmap_mode="r")
    parts = []
    for start in tqdm(range(0, len(mzs), BANK_CHUNK), desc="bank keys"):
        stop = start + BANK_CHUNK
        parts.append(
            pl.DataFrame(
                loose_columns(
                    np.asarray(mzs[start:stop]),
                    np.asarray(intensities[start:stop]),
                    precursors[start:stop],
                )
            )
        )
    return pl.concat(parts).unique()


def adduct_name(text: str | None) -> str | None:
    if not text:
        return None
    if text in ADDUCT_IDS:
        return text
    core = text.strip().strip("[").rstrip("+-").rstrip("]").replace(" ", "")
    return ADDUCT_NAMES.get(core)


def instrument_name(text: str | None) -> str | None:
    if not text:
        return None
    for prefix in ION_SOURCES:
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def massbank_energy(text: str | None, precursor: float | None) -> list[float] | None:
    if not text or precursor is None:
        return None
    lower = text.lower()
    values = [float(value) for value in NUMBER.findall(lower)][:2]
    if not values:
        return None
    if "%" in lower or "nce" in lower or "nominal" in lower:
        values = [value * precursor / NORMALIZED_REFERENCE for value in values]
    if not all(0 < value <= MAX_ENERGY for value in values):
        return None
    return values


def number(text: str) -> float | None:
    parts = text.strip().split(",")[0].split()
    try:
        return float(parts[0]) if parts else None
    except ValueError:
        return None


def record_frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=SCHEMA)


def peaks_entry(current: dict, mzs: list, heights: list) -> dict | None:
    if (
        current.get("adduct") is None
        or current.get("precursor_mz") is None
        or not current.get("smiles")
        or len(mzs) < MIN_RAW_PEAKS
    ):
        return None
    peaks = np.asarray(heights, np.float64)
    top = float(peaks.max())
    if top <= 0:
        return None
    return current | {
        "ms2_mzs": mzs,
        "ms2_normalized_intensities": (peaks / top).tolist(),
    }


def multiplex_frames():
    for frame in multiplex_records(sorted(MULTIPLEX.glob("*.mgf"))):
        yield frame.select(
            source=pl.lit("multiplex"),
            library=pl.lit("MULTIPLEX-SYNTHESIS-LIBRARY"),
            spectrum_key="spectrum_key",
            smiles="smiles",
            adduct="adduct",
            precursor_mz="precursor_mz",
            collision_energy_ev="collision_energy_ev",
            instrument_type="instrument_type",
            base_peak_intensity="base_peak_intensity",
            ms2_mzs="ms2_mzs",
            ms2_normalized_intensities="ms2_normalized_intensities",
        )


def massbank_frames(path: Path):
    rows = []
    current, mzs, heights, reading = {}, [], [], False

    def finish():
        if current.get("type") != "MS2":
            return
        entry = peaks_entry(current, mzs, heights)
        if entry is None:
            return
        rows.append(
            {
                "source": "massbank",
                "library": entry["id"].split("-")[1] if "id" in entry else None,
                "spectrum_key": entry.get("id"),
                "smiles": entry["smiles"],
                "adduct": entry["adduct"],
                "precursor_mz": entry["precursor_mz"],
                "collision_energy_ev": massbank_energy(
                    entry.get("energy"), entry["precursor_mz"]
                ),
                "instrument_type": entry.get("instrument"),
                "base_peak_intensity": None,
                "ms2_mzs": entry["ms2_mzs"],
                "ms2_normalized_intensities": entry["ms2_normalized_intensities"],
            }
        )

    with path.open(encoding="utf-8", errors="replace") as file:
        for line in tqdm(file, desc="massbank", mininterval=30):
            if line.startswith("Name:"):
                finish()
                if len(rows) >= CHUNK:
                    yield record_frame(rows)
                    rows = []
                current, mzs, heights, reading = {}, [], [], False
            elif reading and line[:1].isdigit():
                parts = line.split()
                mz, height = (number(part) for part in (parts + ["", ""])[:2])
                if mz is not None and height is not None:
                    mzs.append(mz)
                    heights.append(height)
            elif line.startswith("DB#:"):
                current["id"] = line[4:].strip()
            elif line.startswith("SMILES:"):
                current["smiles"] = line[7:].strip()
            elif line.startswith("Precursor_type:"):
                current["adduct"] = adduct_name(line[15:].strip())
            elif line.startswith("Spectrum_type:"):
                current["type"] = line[14:].strip()
            elif line.startswith("PrecursorMZ:"):
                current["precursor_mz"] = number(line[12:])
            elif line.startswith("Instrument_type:"):
                current["instrument"] = line[16:].strip()
            elif line.startswith("Collision_energy:"):
                current["energy"] = line[17:].strip()
            elif line.startswith("Num Peaks:"):
                reading = True
    finish()
    if rows:
        yield record_frame(rows)


def gnps_frames(path: Path):
    rows, seen = [], set()
    current, mzs, heights = {}, [], []
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in tqdm(file, desc="gnps", mininterval=30):
            if line.startswith("BEGIN IONS"):
                current, mzs, heights = {}, [], []
            elif line.startswith("END IONS"):
                key = current.get("spectrum_key")
                entry = peaks_entry(current, mzs, heights)
                if (
                    entry is None
                    or key in seen
                    or current.get("quality") == IN_SILICO_QUALITY
                    or current.get("library") in PUTATIVE_LIBRARIES
                ):
                    continue
                seen.add(key)
                rows.append(
                    {
                        "source": "gnps",
                        "library": entry.get("library"),
                        "spectrum_key": key,
                        "smiles": entry["smiles"],
                        "adduct": entry["adduct"],
                        "precursor_mz": entry["precursor_mz"],
                        "collision_energy_ev": None,
                        "instrument_type": entry.get("instrument"),
                        "base_peak_intensity": float(max(heights)),
                        "ms2_mzs": entry["ms2_mzs"],
                        "ms2_normalized_intensities": entry[
                            "ms2_normalized_intensities"
                        ],
                    }
                )
                if len(rows) == CHUNK:
                    yield record_frame(rows)
                    rows = []
            elif line[:1].isdigit():
                parts = line.split()
                mz, height = (number(part) for part in (parts + ["", ""])[:2])
                if mz is not None and height is not None:
                    mzs.append(mz)
                    heights.append(height)
            elif line.startswith("PEPMASS="):
                current["precursor_mz"] = number(line[8:])
            elif line.startswith("SMILES="):
                text = line[7:].strip()
                current["smiles"] = None if text in ("", "N/A", " ") else text
            elif line.startswith("NAME="):
                current["adduct"] = adduct_name(line.strip().rsplit(" ", 1)[-1])
            elif line.startswith("SOURCE_INSTRUMENT="):
                current["instrument"] = instrument_name(line[18:].strip())
            elif line.startswith("ORGANISM="):
                current["library"] = line[9:].strip()
            elif line.startswith("LIBRARYQUALITY="):
                current["quality"] = number(line[15:])
            elif line.startswith("SPECTRUMID="):
                current["spectrum_key"] = line[11:].strip()
    if rows:
        yield record_frame(rows)


def e180_replay_frames(path: Path):
    molecules = pl.read_parquet(
        path / "molecules.parquet", columns=["molecule_id", "smiles"]
    )
    spectra = pl.read_parquet(path / "test.parquet").join(molecules, on="molecule_id")
    yield spectra.select(
        source=pl.lit("e180_replay"),
        library=pl.lit("enveda-180-replay"),
        spectrum_key="spectrum_id",
        smiles="smiles",
        adduct="adduct",
        precursor_mz="precursor_mz",
        collision_energy_ev="collision_energy_ev",
        instrument_type="instrument_type",
        base_peak_intensity="base_peak_intensity",
        ms2_mzs="ms2_mzs",
        ms2_normalized_intensities="ms2_normalized_intensities",
    )


def cleaned(
    frame: pl.DataFrame, config, bank: pl.DataFrame, counts: Counter
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    counts["records"] += frame.height
    frame = spectrum_features(frame).filter(pl.col("adduct_id") != OTHER_ADDUCT)
    mzs, intensities, peaks = clean_peaks(frame, config.spectra)
    kept = peaks >= config.spectra.min_peaks
    counts["known adduct"] += frame.height
    counts["enough peaks"] += int(kept.sum())
    frame = frame.with_columns(pl.Series("count", peaks)).filter(pl.Series(kept))
    mzs, intensities = mzs[kept], intensities[kept]
    keys = pl.DataFrame(
        loose_columns(mzs, intensities, frame["precursor_mz"].to_numpy())
    ).with_row_index("place")
    fresh = keys.join(bank, on=KEY_COLUMNS, how="anti").sort("place")
    places = fresh["place"].to_numpy()
    counts["not in bank"] += len(places)
    meta = (
        pl.concat([frame, keys.drop("place")], how="horizontal")[places]
        .drop("ms2_mzs", "ms2_normalized_intensities")
        .with_columns(
            order=pl.col("source").replace_strict(
                {name: index for index, name in enumerate(SOURCES)},
                return_dtype=pl.Int32,
            )
        )
    )
    return meta, mzs[places], intensities[places]


def quiet_key(smiles: str) -> str | None:
    RDLogger.DisableLog("rdApp.*")
    return metric_key(smiles)


def structured(
    rows: pl.DataFrame, config, output: Path, processes: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = rows.with_columns(position=pl.int_range(pl.len(), dtype=pl.Int64))
    unique = rows["smiles"].unique().sort()
    with Pool(processes) as pool:
        keys = list(
            tqdm(
                pool.imap(quiet_key, unique.to_list(), chunksize=256),
                total=len(unique),
                desc="keys",
            )
        )
    keyed = pl.DataFrame({"smiles": unique, "metric_key": keys}).drop_nulls()
    labelled = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "metric_key", "mass"]
    ).with_columns(pl.col("structure").cast(pl.Int64))
    offset = labelled.height
    outside = keyed.join(labelled, on="metric_key", how="anti")
    side_dir = output / SIDE
    write_structures(outside["smiles"].to_list(), side_dir, config, processes, set())
    side = pl.read_parquet(side_dir / STRUCTURES).with_columns(
        pl.col("structure").cast(pl.Int64)
    )
    firsts = side.unique("metric_key", keep="first", maintain_order=True).join(
        labelled.select("metric_key"), on="metric_key", how="anti"
    )
    structures = firsts.select(
        structure=pl.int_range(pl.len(), dtype=pl.Int64) + offset,
        metric_key="metric_key",
        smiles="smiles",
        mass="mass",
        local="structure",
    )
    owner = pl.concat(
        [
            labelled.select("metric_key", "structure", "mass"),
            structures.select("metric_key", "structure", "mass"),
        ]
    )
    inputs = (
        pl.read_parquet(side_dir / LABELS)
        .rename({"normalized_smiles": "smiles"})
        .with_columns(pl.col("structure").cast(pl.Int64))
        .join(side.select("structure", "metric_key"), on="structure")
        .select("smiles", "metric_key")
    )
    mapping = (
        pl.concat(
            [
                keyed.join(labelled.select("metric_key"), on="metric_key"),
                inputs.join(keyed.select("smiles"), on="smiles"),
            ]
        )
        .unique("smiles", keep="first")
        .join(owner, on="metric_key")
    )
    return rows.join(mapping, on="smiles").sort("position"), structures


def renumbered(
    rows: pl.DataFrame, structures: pl.DataFrame, config, offset: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    used = rows.filter(pl.col("structure") >= offset)["structure"].unique().sort()
    kept = structures.join(pl.DataFrame({"structure": used}), on="structure").sort(
        "structure"
    )
    moved = kept.select(
        "structure", fresh=pl.int_range(pl.len(), dtype=pl.Int64) + offset
    )
    rows = (
        rows.join(moved, on="structure", how="left")
        .with_columns(structure=pl.coalesce("fresh", "structure"))
        .drop("fresh")
        .sort("row")
    )
    kept = (
        kept.join(moved, on="structure")
        .with_columns(structure="fresh")
        .drop("fresh")
        .sort("structure")
    )
    priors = pool_priors(config, kept["metric_key"])
    return rows, pl.concat([kept, priors], how="horizontal")


def pool_priors(config, keys: pl.Series) -> pl.DataFrame:
    wanted = key_codes(keys).with_row_index("place")
    pool = pl.read_parquet(config.pretraining_dir / "keys.parquet").with_row_index(
        "pool"
    )
    rows = key_codes(
        pl.read_parquet(config.retrieval_dir / ROWS / STRUCTURES)["metric_key"]
    ).with_row_index("extra")
    ids = {}
    for name, table, column in (("pool", pool, "pool"), ("rows", rows, "extra")):
        found = (
            table.join(wanted, on=["k1", "k2"], how="inner")
            .group_by("place")
            .agg(pl.col(column).min())
        )
        place = np.full(len(keys), -1, np.int64)
        place[found["place"].to_numpy()] = found[column].to_numpy()
        ids[name] = place
    values = {}
    for name in PRIOR_FILES:
        found = np.zeros(len(keys), np.float64)
        inside = np.load(config.retrieval_dir / POOL_PRIORS / name, mmap_mode="r")
        extra = np.load(config.retrieval_dir / ROWS / name, mmap_mode="r")
        first = ids["pool"] >= 0
        found[first] = np.asarray(inside[ids["pool"][first]])
        second = ~first & (ids["rows"] >= 0)
        found[second] = np.asarray(extra[ids["rows"][second]])
        values[name.removesuffix(".npy")] = found
    values["pooled"] = (ids["pool"] >= 0) | (ids["rows"] >= 0)
    return pl.DataFrame(values)


def isomer_capped(rows: pl.DataFrame, offset: int) -> tuple[pl.DataFrame, dict]:
    listed = pl.col("structure").n_unique().over(KEY_COLUMNS)
    rows = rows.with_columns(listed=listed)
    dropped = rows.filter(pl.col("listed") > MAX_ISOMERS)
    kept = rows.filter(pl.col("listed") <= MAX_ISOMERS).drop("listed")
    lost = dropped.join(kept.select("structure").unique(), on="structure", how="anti")
    report = {
        "max isomers per spectrum": MAX_ISOMERS,
        "spectra removed": dropped.height,
        "spectral keys removed": dropped.select(KEY_COLUMNS).unique().height,
        "structures losing every spectrum": lost["structure"].n_unique(),
        "new structures losing every spectrum": lost.filter(
            pl.col("structure") >= offset
        )["structure"].n_unique(),
        "spectra removed by source": dict(
            Counter(dropped["source"].to_list()).most_common()
        ),
    }
    return kept, report


def checked(rows: pl.DataFrame, config) -> pl.DataFrame:
    tolerance = config.spectra.max_precursor_error_ppm
    rows = corrected_adducts(rows, tolerance)
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    return rows.filter(pl.col("adduct_id") != OTHER_ADDUCT, error <= tolerance).sort(
        "order", "position"
    )


def write_rows(
    output: Path,
    rows: pl.DataFrame,
    mzs: np.ndarray,
    intensities: np.ndarray,
    structures: pl.DataFrame,
) -> None:
    np.save(output / MZS, mzs)
    np.save(output / INTENSITIES, intensities)
    rows.select(
        "row",
        "source",
        "library",
        "spectrum_key",
        "structure",
        "metric_key",
        "count",
        pl.col("precursor_mz").cast(pl.Float32),
        "neutral_mass",
        "mass",
        "energy",
        "energy_span",
        "signal_level",
        "timstof",
        "adduct_id",
        "instrument_type",
        *KEY_COLUMNS,
    ).write_parquet(output / SPECTRA)
    local = structures["local"].to_numpy()
    np.save(output / FINGERPRINTS, np.load(output / SIDE / FINGERPRINTS)[local])
    np.save(output / FORMULAS, np.load(output / SIDE / FORMULAS)[local])
    structures.drop("local").write_parquet(output / STRUCTURES)


def extend_store(output: Path, base: Path, rows: pl.DataFrame, structures: int) -> None:
    folder = base / REFERENCE_DIR
    pairs = np.load(folder / PAIR_ROWS)
    glacier = {ADDUCT_IDS[name]: place for place, name in enumerate(GLACIER_ADDUCTS)}
    rows = rows.filter(pl.col("adduct_id").is_in(list(glacier)))
    bank = rows.select(
        pl.col("row").cast(pl.Int64),
        pl.col("structure").cast(pl.Int64),
        pl.col("count").cast(pl.Int64),
        peak_shift=pl.lit(0.0, pl.Float32),
        adduct=pl.col("adduct_id")
        .cast(pl.Int64)
        .replace_strict(glacier, return_dtype=pl.Int64),
        spectrum_instrument=pl.Series(
            [
                INSTRUMENT_IDS[instrument_class(text, flag > 0)]
                for text, flag in zip(
                    rows["instrument_type"].to_list(),
                    rows["timstof"].to_list(),
                    strict=True,
                )
            ],
            dtype=pl.Int64,
        ),
    )
    width = len(INSTRUMENTS)
    grown = np.full((structures, CONDITION_CLASSES), -1, np.int32)
    grown[: len(pairs)] = pairs
    wanted = bank.select("structure", "adduct").unique().sort("structure", "adduct")
    columns = wanted["adduct"].to_numpy()[:, None] * width + np.arange(width)
    present = (grown[wanted["structure"].to_numpy()[:, None], columns] >= 0).any(1)
    wanted = wanted.filter(pl.Series(~present))
    shared = pl.DataFrame(
        {
            "block": np.arange(wanted.height * width),
            "structure": np.repeat(wanted["structure"].to_numpy(), width),
            "adduct": np.repeat(wanted["adduct"].to_numpy(), width),
            "instrument": np.tile(np.arange(width), wanted.height),
        }
    )
    references.MEASURED_SPECTRA = REFERENCE_SPECTRA
    chosen = references.chosen_spectra(shared, bank)
    mz, height, instrument = references.block_arrays(
        chosen, shared.height, shared["instrument"].to_numpy(), output
    )
    start = np.load(folder / REFERENCE_MZ, mmap_mode="r").shape[0]
    filled = np.zeros(shared.height, bool)
    filled[chosen["block"].to_numpy()] = True
    kept = shared.filter(pl.Series(filled))
    grown[
        kept["structure"].to_numpy(),
        kept["adduct"].to_numpy() * width + kept["instrument"].to_numpy(),
    ] = start + kept["block"].to_numpy()
    target = output / REFERENCE_DIR
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / PAIR_ROWS, grown)
    for name, extra in (
        (REFERENCE_MZ, mz),
        (REFERENCE_HEIGHT, height),
        (REFERENCE_INSTRUMENT, instrument),
    ):
        np.save(target / name, np.concatenate([np.load(folder / name), extra]))
    print(
        f"{wanted.height} new (structure, adduct) pairs, {shared.height} blocks, "
        f"{int(filled.sum())} with a spectrum",
        flush=True,
    )


def summary(
    rows: pl.DataFrame, structures: pl.DataFrame, counts: dict, offset: int
) -> dict:
    test = [ADDUCT_IDS[name] for name in ADDUCT_SHIFTS]
    names = {index: name for index, name in enumerate(ADDUCTS)}
    report = {"stages": {name: dict(value) for name, value in counts.items()}}
    for (source,), part in rows.group_by("source", maintain_order=True):
        new = part.filter(pl.col("structure") >= offset)
        report[source] = {
            "spectra": part.height,
            "structures": part["structure"].n_unique(),
            "spectra of new structures": new.height,
            "new structures": new["structure"].n_unique(),
            "new structures outside the pool": structures.filter(
                pl.col("structure").is_in(new["structure"].unique().implode()),
                ~pl.col("pooled"),
            ).height,
            "test-adduct spectra": part.filter(pl.col("adduct_id").is_in(test)).height,
            "by adduct": {
                names[key]: value
                for key, value in Counter(part["adduct_id"].to_list()).most_common()
            },
            "top libraries": dict(Counter(part["library"].to_list()).most_common(12)),
        }
    report["total"] = {
        "spectra": rows.height,
        "structures": rows["structure"].n_unique(),
        "new structures": structures.height,
        "test-adduct spectra": rows.filter(pl.col("adduct_id").is_in(test)).height,
    }
    return report


if __name__ == "__main__":
    CliApp.run(BankExtraCLI)
