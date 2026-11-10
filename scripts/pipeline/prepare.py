import json
import multiprocessing
import re
import shutil
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import ConfigDict, Field
from rdkit import Chem
from tqdm import tqdm

from enveda_casmi.chemistry import (
    BOND_ORDERS,
    ELEMENT_IDS,
    FORMULA_ELEMENTS,
    canonical_tautomer,
    describe_canonical,
    split_hash,
)
from enveda_casmi.config import (
    ConfigOptions,
    ExperimentConfig,
    FingerprintConfig,
    GraphConfig,
    load_config,
    parse_experiment_arguments,
    settings_hash,
)
from enveda_casmi.data.dataset import (
    ATOM_COUNTS,
    ATOM_OFFSETS,
    ATOMS,
    BIT_GAP_COUNTS,
    BIT_GAPS,
    BOND_KINDS,
    BOND_OFFSETS,
    BONDS,
    COMPACT,
    EXTRA_COUNTS,
    FINGERPRINTS,
    FORMULAS,
    GAP_STEP,
    GRAPH_CODES,
    GRAPH_EXTRAS,
    HYDROGENS,
    INDEX_BITS,
    INTENSITIES,
    LABELS,
    MANIFEST,
    MZS,
    PARENT_CODES,
    PARENT_REACH,
    SPECTRA,
    STRUCTURES,
)
from enveda_casmi.data.spectra import PEAK_COLUMNS, clean_peaks, spectrum_features
from enveda_casmi.provenance import git_revision

BATCH_ROWS = 100_000
BUCKET_ROWS = 1_000_000
KEY_BUCKETS = 16
MASS_BUCKETS = 64
ARRAY_COLUMNS = ["fingerprint", "formula", "atoms", "bonds"]
ENCODE_ROWS = 100_000
COPY_BYTES = 64 * 2**20
WRITE_CHUNK = 5_000_000
BOND_CHUNK = 50_000_000
KEY_LETTERS = 14
KEY_WEIGHTS = 26 ** np.arange(KEY_LETTERS - 3, -1, -1, dtype=np.uint64)
KEY_SPAN = -(-(26 ** (KEY_LETTERS - 2)) // KEY_BUCKETS)
STEREO_MARKS = re.compile(r"@+(?:(?:TH|AL|SP|TB|OH)\d+)?|[/\\]")
ISOCYANIDE = Chem.MolFromSmarts("[C-]#[NH+]")
KEKULIZABLE = {
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
}
METADATA_COLUMNS = ("normalized_smiles", "ingest_lib", "precursor_error_ppm")
DESCRIBED_SCHEMA = {
    "index": pl.Int64,
    "normalized_smiles": pl.String,
    "metric_key": pl.String,
    "smiles": pl.String,
    "mass": pl.Float64,
    "fingerprint": pl.Binary,
    "formula": pl.Binary,
    "atoms": pl.Binary,
    "bonds": pl.Binary,
}
STORE_SCHEMA = {
    name: dtype
    for name, dtype in DESCRIBED_SCHEMA.items()
    if name not in ("index", "smiles")
}
STORE_PARTS = "parts.json"


class PrepareOptions(ConfigOptions):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Build whichever of the structure and spectrum caches are "
            "missing for this config"
        }
    )

    processes: int = Field(default=30, gt=0, description="Structure worker processes")


def join_bytes(values: pl.Series, dtype: type) -> np.ndarray:
    return np.frombuffer(b"".join(values), dtype=dtype)


def offsets(sizes: pl.Series) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(sizes.to_numpy(), dtype=np.int64)))


def bond_class_counts(bonds: np.ndarray) -> np.ndarray:
    counts = np.zeros(len(BOND_ORDERS), dtype=np.int64)
    for start in range(0, len(bonds), BOND_CHUNK):
        counts += np.bincount(
            bonds[start : start + BOND_CHUNK, 2], minlength=len(counts)
        )
    return counts


def bond_marginals(atom_counts: np.ndarray, counts: np.ndarray) -> list[float]:
    atoms = atom_counts.astype(np.int64)
    pairs = int((atoms * (atoms - 1) // 2).sum())
    counts = counts.astype(np.float64)
    counts[0] = pairs - counts.sum()
    return (counts / counts.sum()).tolist()


def write_manifest(directory: Path, values: dict) -> None:
    (directory / MANIFEST).write_text(
        json.dumps({**values, "git_revision": git_revision()}, indent=2) + "\n"
    )


def build_structures(
    lazy: pl.LazyFrame, config: ExperimentConfig, processes: int
) -> None:
    smiles = (
        lazy.select("normalized_smiles")
        .unique()
        .sort("normalized_smiles")
        .collect()["normalized_smiles"]
        .to_list()
    )
    write_structures(smiles, config.structures_dir, config, processes, set())


def describe(
    smiles: str, fingerprint: FingerprintConfig, graph: GraphConfig
) -> tuple | None:
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except (ValueError, RuntimeError, TypeError):
        return None
    if molecule is None or molecule.GetNumAtoms() > graph.max_atoms:
        return None
    for atom in molecule.GetAtoms():
        if (
            atom.GetSymbol() not in ELEMENT_IDS
            or atom.GetIsotope()
            or atom.GetNumRadicalElectrons()
        ):
            return None
    if any(bond.GetBondType() not in KEKULIZABLE for bond in molecule.GetBonds()):
        return None
    if len(Chem.GetMolFrags(molecule)) != 1:
        return None
    charged = any(atom.GetFormalCharge() for atom in molecule.GetAtoms())
    if charged and not molecule.HasSubstructMatch(ISOCYANIDE):
        return None
    canonical = canonical_tautomer(molecule)
    if canonical is None:
        return None
    return describe_canonical(canonical, fingerprint, graph)


def describe_smiles(
    smiles: list[str],
    fingerprint: FingerprintConfig,
    graph: GraphConfig,
    processes: int,
) -> pl.DataFrame:
    work = partial(describe, fingerprint=fingerprint, graph=graph)
    keys = [STEREO_MARKS.sub("", item) for item in smiles]
    first = {}
    for item, key in zip(smiles, keys, strict=True):
        first.setdefault(key, item)
    with multiprocessing.Pool(processes) as pool:
        described = dict(
            zip(
                first,
                tqdm(pool.imap(work, first.values(), chunksize=256), total=len(first)),
                strict=True,
            )
        )
    parsed = [
        (index, item, *described[key])
        for index, (item, key) in enumerate(zip(smiles, keys, strict=True))
        if described[key] is not None
    ]
    return pl.DataFrame(parsed, schema=DESCRIBED_SCHEMA, orient="row")


def key_codes(keys: pl.Series) -> pl.DataFrame:
    if not keys.str.contains(f"^[A-Z]{{{KEY_LETTERS}}}$").all():
        raise ValueError("Metric keys must be uppercase InChIKey first blocks")
    letters = np.frombuffer("".join(keys.to_list()).encode(), dtype=np.uint8)
    letters = letters.reshape(-1, KEY_LETTERS).astype(np.uint64) - ord("A")
    return pl.DataFrame(
        {
            "k1": letters[:, :-2] @ KEY_WEIGHTS,
            "k2": (letters[:, -2] * 26 + letters[:, -1]).astype(np.uint16),
        }
    )


def excluded_mask(rows: pl.DataFrame, excluded: set[str]) -> pl.Series:
    codes = key_codes(pl.Series(sorted(excluded), dtype=pl.String))
    pairs = set(zip(codes["k1"].to_list(), codes["k2"].to_list(), strict=True))
    first = rows["k1"].to_numpy()
    second = rows["k2"].to_numpy()
    mask = np.isin(first, codes["k1"].to_numpy())
    candidates = np.flatnonzero(mask)
    mask[candidates] = [
        (int(first[position]), int(second[position])) in pairs
        for position in candidates
    ]
    return pl.Series(mask)


def part_keys(number: int, part: pl.LazyFrame) -> pl.DataFrame:
    frame = part.select(
        "index",
        "metric_key",
        "mass",
        atom_count=pl.col("atoms").bin.size().cast(pl.UInt16),
        bond_count=(pl.col("bonds").bin.size() // 3).cast(pl.UInt16),
    ).collect()
    return pl.concat(
        [
            frame.select(
                pl.col("index").cast(pl.UInt32),
                "mass",
                "atom_count",
                "bond_count",
                part=pl.lit(number, dtype=pl.UInt16),
                row=pl.int_range(pl.len(), dtype=pl.UInt32),
            ),
            key_codes(frame["metric_key"]),
        ],
        how="horizontal",
    )


def gather(
    parts: list[pl.LazyFrame], positions: pl.DataFrame, columns: list[str]
) -> pl.DataFrame:
    order = positions.with_row_index("position")
    pieces = []
    for number in order["part"].unique().sort().to_list():
        wanted = order.filter(pl.col("part") == number)
        values = parts[number].select(columns).collect()[wanted["row"]]
        pieces.append(values.with_columns(position=wanted["position"]))
    return pl.concat(pieces).sort("position").drop("position")


def write_chunked(
    path: Path,
    parts: list[pl.LazyFrame],
    positions: pl.DataFrame,
    columns: list[str],
    finish,
) -> None:
    chunks = path.parent / f".{path.name}.chunks"
    shutil.rmtree(chunks, ignore_errors=True)
    chunks.mkdir()
    files = []
    for start in range(0, positions.height, WRITE_CHUNK):
        chunk = positions.slice(start, WRITE_CHUNK)
        files.append(chunks / f"{start:012d}.parquet")
        finish(chunk, gather(parts, chunk, columns)).write_parquet(files[-1])
    pl.scan_parquet(files).sink_parquet(path)
    shutil.rmtree(chunks)


def byte_counts(values: np.ndarray) -> np.ndarray:
    if len(values) and values.max() > np.iinfo(np.uint8).max:
        raise ValueError(f"count {values.max()} does not fit uint8")
    return values.astype(np.uint8)


def encode_graphs(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    elements = join_bytes(frame["atoms"], np.uint8).astype(np.int64)
    atom_counts = frame["atoms"].bin.size().to_numpy().astype(np.int64)
    edges = join_bytes(frame["bonds"], np.uint8).reshape(-1, 3).astype(np.int64)
    owners = np.repeat(
        np.arange(frame.height), frame["bonds"].bin.size().to_numpy() // 3
    )
    low = edges[:, :2].min(axis=1)
    high = edges[:, :2].max(axis=1)
    kinds = edges[:, 2]
    children = (np.cumsum(atom_counts) - atom_counts)[owners] + high
    order = np.lexsort((low, children))
    last = np.ones(len(order), dtype=bool)
    last[:-1] = children[order][1:] != children[order][:-1]
    parents = order[last]
    tree = parents[high[parents] - low[parents] <= PARENT_REACH]
    codes = elements * PARENT_CODES
    codes[children[tree]] += (high[tree] - low[tree] - 1) * BOND_KINDS + kinds[tree]
    extra = np.ones(len(edges), dtype=bool)
    extra[tree] = False
    extras = low | high << INDEX_BITS | kinds << (2 * INDEX_BITS)
    return (
        codes.astype(np.uint8),
        extras[extra].astype(np.uint16),
        np.bincount(owners[extra], minlength=frame.height),
    )


def encode_bits(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, columns = np.nonzero(np.unpackbits(packed, axis=1))
    previous = np.empty_like(columns)
    previous[1:] = columns[:-1]
    first = np.ones(len(rows), dtype=bool)
    first[1:] = rows[1:] != rows[:-1]
    previous[first] = -1
    steps = columns - previous
    escapes = (steps - 1) // GAP_STEP
    lengths = escapes + 1
    gaps = np.zeros(int(lengths.sum()), dtype=np.uint8)
    gaps[np.cumsum(lengths) - 1] = steps - escapes * GAP_STEP
    return gaps, np.bincount(rows, weights=lengths, minlength=len(packed)).astype(
        np.int64
    )


def finish_raw(path: Path, raw: Path, dtype: type) -> None:
    header = {
        "descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
        "fortran_order": False,
        "shape": (raw.stat().st_size // np.dtype(dtype).itemsize,),
    }
    with path.open("wb") as target, raw.open("rb") as source:
        np.lib.format.write_array_header_1_0(target, header)
        shutil.copyfileobj(source, target, COPY_BYTES)
    raw.unlink()


def write_tables(
    parts: list[pl.LazyFrame],
    directory: Path,
    labels: pl.DataFrame,
    kept: pl.DataFrame,
) -> None:
    write_chunked(
        directory / LABELS,
        parts,
        labels,
        ["normalized_smiles"],
        lambda chunk, values: values.with_columns(structure=chunk["structure"]),
    )
    write_chunked(
        directory / STRUCTURES,
        parts,
        kept,
        ["metric_key", "smiles", "mass"],
        lambda chunk, values: values.select(
            structure=chunk["structure"],
            metric_key="metric_key",
            smiles="smiles",
            mass="mass",
            split_hash=pl.col("metric_key").map_elements(
                split_hash, return_dtype=pl.UInt32
            ),
        ),
    )


def key_buckets(parts: list[pl.LazyFrame], buckets: Path, excluded: set[str]) -> None:
    for number, part in enumerate(parts):
        rows = part_keys(number, part)
        rows = rows.filter(~excluded_mask(rows, excluded))
        for (bucket,), frame in (
            rows.with_columns(bucket=pl.col("k1") // KEY_SPAN)
            .partition_by("bucket", as_dict=True, include_key=False)
            .items()
        ):
            frame.write_parquet(buckets / f"keys-{bucket:03d}-{number:05d}.parquet")


def key_leaders(buckets: Path, labelled: bool) -> None:
    for bucket in range(KEY_BUCKETS):
        files = sorted(buckets.glob(f"keys-{bucket:03d}-*.parquet"))
        if not files:
            continue
        pl.read_parquet(files).sort("k1", "k2", "index").unique(
            ["k1", "k2"], keep="first", maintain_order=True
        ).drop("index").write_parquet(buckets / f"leaders-{bucket:03d}.parquet")
        if not labelled:
            for file in files:
                file.unlink()


def mass_buckets(buckets: Path) -> None:
    files = sorted(buckets.glob("leaders-*.parquet"))
    masses = np.concatenate(
        [pl.read_parquet(file, columns=["mass"])["mass"].to_numpy() for file in files]
    )
    edges = np.quantile(masses, np.linspace(0, 1, MASS_BUCKETS + 1)[1:-1])
    del masses
    for number, file in enumerate(files):
        frame = pl.read_parquet(file)
        frame = frame.with_columns(
            bucket=pl.Series(np.searchsorted(edges, frame["mass"].to_numpy()))
        )
        for (bucket,), piece in frame.partition_by(
            "bucket", as_dict=True, include_key=False
        ).items():
            piece.write_parquet(buckets / f"mass-{bucket:03d}-{number:03d}.parquet")
        file.unlink()


def kept_structures(buckets: Path, labelled: bool) -> pl.DataFrame:
    columns = ["part", "row", "atom_count", "bond_count"]
    if labelled:
        columns += ["k1", "k2"]
    pieces = []
    for bucket in range(MASS_BUCKETS):
        files = sorted(buckets.glob(f"mass-{bucket:03d}-*.parquet"))
        if not files:
            continue
        pieces.append(pl.read_parquet(files).sort("mass", "k1", "k2").select(columns))
        for file in files:
            file.unlink()
    kept = pl.concat(pieces).with_row_index("structure")
    return kept.with_columns(pl.col("structure").cast(pl.Int32))


def write_described(
    parts: list[pl.LazyFrame],
    directory: Path,
    config: ExperimentConfig,
    excluded: set[str],
    labelled: bool,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    buckets = directory / ".buckets"
    shutil.rmtree(buckets, ignore_errors=True)
    buckets.mkdir()
    key_buckets(parts, buckets, excluded)
    key_leaders(buckets, labelled)
    mass_buckets(buckets)
    kept = kept_structures(buckets, labelled)
    if labelled:
        labels = (
            pl.read_parquet(
                buckets / "keys-*.parquet", columns=["index", "part", "row", "k1", "k2"]
            )
            .join(kept.select("structure", "k1", "k2"), on=["k1", "k2"])
            .sort("index")
            .select("part", "row", "structure")
        )
        kept = kept.drop("k1", "k2")
        write_tables(parts, directory, labels, kept)
        del labels
    for number, part in enumerate(parts):
        selected = kept.filter(pl.col("part") == number)
        if selected.is_empty():
            continue
        values = (
            part.select(ARRAY_COLUMNS)
            .collect()[selected["row"]]
            .with_columns(
                structure=selected["structure"],
                bucket=selected["structure"] // BUCKET_ROWS,
            )
        )
        for (bucket,), frame in values.partition_by(
            "bucket", as_dict=True, include_key=False
        ).items():
            frame.write_parquet(buckets / f"{bucket:06d}-{number:05d}.parquet")
        del values
    frames = (
        pl.read_parquet(buckets / f"{start // BUCKET_ROWS:06d}-*.parquet").sort(
            "structure"
        )
        for start in range(0, kept.height, BUCKET_ROWS)
    )
    if labelled:
        counts = write_dense(directory, kept, frames, config)
    else:
        counts = write_compact(directory, kept, frames, buckets)
    shutil.rmtree(buckets)
    write_manifest(
        directory,
        {
            "fingerprint": config.fingerprint.model_dump(),
            "graph": config.graph.model_dump(),
            "structures": kept.height,
            "bond_marginals": bond_marginals(kept["atom_count"].to_numpy(), counts),
        }
        | ({} if labelled else {"format": COMPACT}),
    )


def write_dense(
    directory: Path, kept: pl.DataFrame, frames, config: ExperimentConfig
) -> np.ndarray:
    atom_offsets = offsets(kept["atom_count"])
    bond_offsets = offsets(kept["bond_count"])
    np.save(directory / ATOM_OFFSETS, atom_offsets)
    np.save(directory / BOND_OFFSETS, bond_offsets)
    arrays = {
        FORMULAS: (np.int16, (kept.height, len(FORMULA_ELEMENTS))),
        ATOMS: (np.uint8, (int(atom_offsets[-1]),)),
        BONDS: (np.uint8, (int(bond_offsets[-1]), 3)),
        FINGERPRINTS: (np.uint8, (kept.height, -(-config.fingerprint.bits // 8))),
    }
    written = {
        name: np.lib.format.open_memmap(
            directory / name, mode="w+", dtype=dtype, shape=shape
        )
        for name, (dtype, shape) in arrays.items()
    }
    start = 0
    for frame in frames:
        end = start + frame.height
        written[FINGERPRINTS][start:end] = join_bytes(
            frame["fingerprint"], np.uint8
        ).reshape(frame.height, -1)
        written[FORMULAS][start:end] = join_bytes(frame["formula"], np.int16).reshape(
            frame.height, -1
        )
        written[ATOMS][atom_offsets[start] : atom_offsets[end]] = join_bytes(
            frame["atoms"], np.uint8
        )
        written[BONDS][bond_offsets[start] : bond_offsets[end]] = join_bytes(
            frame["bonds"], np.uint8
        ).reshape(-1, 3)
        for array in written.values():
            array.flush()
        start = end
    return bond_class_counts(written[BONDS])


def write_compact(
    directory: Path, kept: pl.DataFrame, frames, buckets: Path
) -> np.ndarray:
    streams = {
        name: buckets / f"{name}.raw" for name in (GRAPH_CODES, GRAPH_EXTRAS, BIT_GAPS)
    }
    counts = {name: [] for name in (EXTRA_COUNTS, BIT_GAP_COUNTS, HYDROGENS)}
    kinds = np.zeros(len(BOND_ORDERS), dtype=np.int64)
    for frame in (
        piece for whole in frames for piece in whole.iter_slices(ENCODE_ROWS)
    ):
        formulas = join_bytes(frame["formula"], np.int16).reshape(frame.height, -1)
        codes, extras, extra_counts = encode_graphs(frame)
        elements = codes.astype(np.int64) // PARENT_CODES
        owners = np.repeat(
            np.arange(frame.height), frame["atoms"].bin.size().to_numpy()
        )
        heavy = np.bincount(
            owners * (len(FORMULA_ELEMENTS) - 1) + elements,
            minlength=frame.height * (len(FORMULA_ELEMENTS) - 1),
        ).reshape(frame.height, -1)
        if not np.array_equal(heavy, formulas[:, 1:]):
            raise ValueError("heavy-atom formula differs from the graph atoms")
        if formulas[:, 0].min() < 0:
            raise ValueError("negative hydrogen count")
        gaps, gap_counts = encode_bits(
            join_bytes(frame["fingerprint"], np.uint8).reshape(frame.height, -1)
        )
        for name, values in (
            (GRAPH_CODES, codes),
            (GRAPH_EXTRAS, extras),
            (BIT_GAPS, gaps),
        ):
            with streams[name].open("ab") as file:
                file.write(values.tobytes())
        counts[EXTRA_COUNTS].append(byte_counts(extra_counts))
        counts[BIT_GAP_COUNTS].append(byte_counts(gap_counts))
        counts[HYDROGENS].append(byte_counts(formulas[:, 0]))
        kinds += np.bincount(
            join_bytes(frame["bonds"], np.uint8).reshape(-1, 3)[:, 2],
            minlength=len(kinds),
        )
    for name, dtype in (
        (GRAPH_CODES, np.uint8),
        (GRAPH_EXTRAS, np.uint16),
        (BIT_GAPS, np.uint8),
    ):
        finish_raw(directory / name, streams[name], dtype)
    for name, values in counts.items():
        np.save(directory / name, np.concatenate(values))
    np.save(directory / ATOM_COUNTS, byte_counts(kept["atom_count"].to_numpy()))
    return kinds


def write_structures(
    smiles: list[str],
    directory: Path,
    config: ExperimentConfig,
    processes: int,
    excluded: set[str],
) -> None:
    if (directory / MANIFEST).exists():
        return
    table = describe_smiles(smiles, config.fingerprint, config.graph, processes)
    write_described([table.lazy()], directory, config, excluded, labelled=True)


def store_dir(config: ExperimentConfig) -> Path:
    settings = {
        "fingerprint": config.fingerprint.model_dump(),
        "graph": config.graph.model_dump(),
    }
    return config.prepared_root / f"described-{settings_hash(settings)}"


def store_parts(store: Path) -> list[dict]:
    path = store / STORE_PARTS
    return json.loads(path.read_text()) if path.exists() else []


def smiles_keys(smiles: pl.Series) -> pl.Series:
    return smiles.hash().alias("key")


def stored_keys(store: Path, public: bool) -> pl.Series:
    return pl.concat(
        [pl.Series("key", [], dtype=pl.UInt64)]
        + [
            smiles_keys(
                pl.read_parquet(store / part["name"], columns=["normalized_smiles"])[
                    "normalized_smiles"
                ]
            )
            for part in store_parts(store)
            if part["public"] or not public
        ]
    )


def is_known(keys: pl.Series, known: pl.Series) -> pl.Series:
    table = np.sort(known.to_numpy())
    values = keys.to_numpy()
    if not len(table):
        return pl.Series(np.zeros(len(values), dtype=bool))
    spots = np.searchsorted(table, values).clip(max=len(table) - 1)
    return pl.Series(table[spots] == values)


def unknown(smiles: pl.Series, known: pl.Series) -> pl.Series:
    return smiles.filter(~is_known(smiles_keys(smiles), known))


def rejected_rows(smiles: pl.Series) -> pl.DataFrame:
    return pl.DataFrame({"normalized_smiles": smiles}).with_columns(
        pl.lit(None, dtype=dtype).alias(name)
        for name, dtype in STORE_SCHEMA.items()
        if name != "normalized_smiles"
    )


def add_described(
    store: Path, rows: pl.DataFrame, public: bool, known: pl.Series
) -> pl.Series:
    fresh = rows.select(list(STORE_SCHEMA)).unique(
        "normalized_smiles", keep="first", maintain_order=True
    )
    fresh = fresh.filter(~is_known(smiles_keys(fresh["normalized_smiles"]), known))
    if fresh.is_empty():
        return known
    store.mkdir(parents=True, exist_ok=True)
    parts = store_parts(store)
    name = f"part-{len(parts):05d}.parquet"
    fresh.write_parquet(store / name)
    parts.append({"name": name, "rows": fresh.height, "public": public})
    (store / STORE_PARTS).write_text(json.dumps(parts, indent=2) + "\n")
    return pl.concat([known, smiles_keys(fresh["normalized_smiles"])])


def describe_missing(
    store: Path, smiles: pl.Series, config: ExperimentConfig, processes: int
) -> None:
    known = stored_keys(store, public=False)
    missing = unknown(smiles, known).unique(maintain_order=True)
    if missing.is_empty():
        return
    described = describe_smiles(
        missing.to_list(), config.fingerprint, config.graph, processes
    )
    known = add_described(store, described, True, known)
    add_described(store, rejected_rows(unknown(missing, known)), True, known)


def write_from_store(
    store: Path,
    smiles: pl.LazyFrame,
    directory: Path,
    config: ExperimentConfig,
    excluded: set[str],
) -> None:
    inputs = smiles.select(
        index=pl.int_range(pl.len(), dtype=pl.UInt32),
        first=pl.col("smiles").hash(0),
        second=pl.col("smiles").hash(1),
    ).collect(engine="streaming")
    names = [part["name"] for part in store_parts(store)]
    located = []
    found = 0
    for name in names:
        keys = (
            pl.read_parquet(store / name, columns=["normalized_smiles", "metric_key"])
            .select(
                first=pl.col("normalized_smiles").hash(0),
                second=pl.col("normalized_smiles").hash(1),
                accepted=pl.col("metric_key").is_not_null(),
            )
            .with_row_index("row")
        )
        matched = inputs.filter(pl.col("first").is_in(keys["first"].implode())).join(
            keys, on=["first", "second"]
        )
        found += matched.height
        located.append(matched.filter("accepted").select("row", "index"))
    if found != inputs.height:
        raise ValueError(f"{inputs.height - found} SMILES missing from {store}")
    del inputs
    parts = [
        pl.scan_parquet(store / name)
        .with_row_index("row")
        .join(rows.lazy(), on="row", maintain_order="left_right")
        for name, rows in zip(names, located, strict=True)
    ]
    write_described(parts, directory, config, excluded, labelled=False)


def build_spectra(lazy: pl.LazyFrame, config: ExperimentConfig) -> None:
    directory = config.spectra_dir
    if (directory / MANIFEST).exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    total = lazy.select(pl.len()).collect().item()
    shape = (total, config.spectra.max_peaks)
    mzs = np.lib.format.open_memmap(
        directory / MZS, mode="w+", dtype=np.float32, shape=shape
    )
    intensities = np.lib.format.open_memmap(
        directory / INTENSITIES, mode="w+", dtype=np.float32, shape=shape
    )
    tables = []
    for offset in tqdm(range(0, total, BATCH_ROWS)):
        frame = spectrum_features(
            lazy.slice(offset, BATCH_ROWS)
            .select(*PEAK_COLUMNS, *METADATA_COLUMNS)
            .collect()
        )
        stop = offset + frame.height
        mzs[offset:stop], intensities[offset:stop], counts = clean_peaks(
            frame, config.spectra
        )
        tables.append(
            frame.select(
                pl.int_range(offset, stop, dtype=pl.Int32).alias("row"),
                pl.Series("count", counts),
                "normalized_smiles",
                "ingest_lib",
                "precursor_error_ppm",
                pl.col("precursor_mz").cast(pl.Float32),
                "neutral_mass",
                "energy",
                "energy_span",
                "signal_level",
                "timstof",
                "adduct_id",
            )
        )
    mzs.flush()
    intensities.flush()
    pl.concat(tables).write_parquet(directory / SPECTRA)
    write_manifest(
        directory, {"spectra": config.spectra.model_dump(), "source_spectra": total}
    )


def main() -> None:
    args, overrides = parse_experiment_arguments(PrepareOptions)
    config = load_config(args.config, overrides=overrides)
    lazy = pl.scan_parquet(config.raw_dir / "train.parquet")
    build_structures(lazy, config, args.processes)
    build_spectra(lazy, config)


if __name__ == "__main__":
    main()
