import os
from pathlib import Path

import numpy as np
import polars as pl

from enveda_casmi.crossencoder.analogue_match import (
    ANALOGUE_MATCH_FILE,
    ANALOGUE_MATCH_WIDTH,
    analogue_match_features,
)
from enveda_casmi.crossencoder.derivatives import (
    DERIV_WIDTH,
    derivative_features,
)
from enveda_casmi.crossencoder.library_match import (
    LIBRARY_MATCH_FILE,
    LIBRARY_MATCH_WIDTH,
    library_match_features,
)
from enveda_casmi.crossencoder.priors import (
    EXTRA_WIDTH,
    V3_WIDTH,
    SetPriors,
    has_v3_priors,
)
from enveda_casmi.glacier.training import ADDUCT_POSITIONS, INSTRUMENT_IDS
from enveda_casmi.inference.forward_rerank import STATISTICS

BITS = 4096
PACKED = BITS // 8
TOP_BITS = 64
ENCODER_TOKENS = 128
ENCODER_WIDTH = 512
RAW_SPECTRA = 4
RAW_PEAKS_EACH = 32
RAW_PEAKS = RAW_SPECTRA * RAW_PEAKS_EACH
CONDITIONS = 3
ENERGIES = (20.0, 40.0)
PREDICTED_EACH = 16
PREDICTED_PEAKS = PREDICTED_EACH * len(ENERGIES)
REFERENCE_SPECTRA = len(ENERGIES)
MEASURED_SPECTRA = 1
GLACIER_ADDUCTS = tuple(ADDUCT_POSITIONS)
INSTRUMENTS = tuple(INSTRUMENT_IDS)
CONDITION_CLASSES = len(GLACIER_ADDUCTS) * len(INSTRUMENTS)
CONDITION_FEATURES = len(GLACIER_ADDUCTS) + 1 + len(INSTRUMENTS) + 6
BLINDED_FEATURES = [
    *range(len(GLACIER_ADDUCTS) + 1, len(GLACIER_ADDUCTS) + 1 + len(INSTRUMENTS) + 4),
    CONDITION_FEATURES - 1,
]
MATCH_TOLERANCE = 0.01
MATCH_PEAKS = 256
PRIORS = (
    "coconut",
    "log_cid",
    "substances",
    "articles",
    "chebi",
    "pubchemlite",
    "annotations",
    "bank",
)
SCALARS = (
    "in_spectral",
    "spectral_score",
    "spectral_reciprocal",
    "fingerprint_reciprocal",
    "in_novo",
    "novo_share",
    "novo_reciprocal",
    "mass_error",
    "formula_match",
    "neighbour",
)
ABSENT_PRIORS = (0.0, 9.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
PRIOR_SCALE = np.array([1.0, 10.0, 10.0, 10.0, 1.0, 1.0, 10.0, 1.0], np.float32)
DEFAULT_PRIOR_WIDTH = len(PRIORS) + EXTRA_WIDTH
FAMILIES = ("predicted", "flags", "encoder", "priors", "analogues")
PREDICTED_FAMILY = FAMILIES.index("predicted")
FLAGS_FAMILY = FAMILIES.index("flags")
ENCODER_FAMILY = FAMILIES.index("encoder")
PRIORS_FAMILY = FAMILIES.index("priors")
ANALOGUES_FAMILY = FAMILIES.index("analogues")
EXCLUDABLE = (
    *FAMILIES,
    "novo",
    "match",
    "library_match",
    "analogue_match",
    "derivatives",
)
MASS_ERROR_RANGE = 10.0
EXACTNESS_FLOOR = 0.001
MATCHED_SHARE = 0.3
MATCHED_MINIMUM = 4
STRUCTURES_DIR = Path("outputs/bundles/gate-512-b3-gated-full")
MEMBERS = Path("data/prepared/database-members-v1/members.parquet")
POLARITIES = 2
WORLDS = ("class 1", "class 2", "class 3")
BIT_WORLDS = (0, 1, 1)
CLASS_WEIGHTS = (0.17, 0.45, 0.38)
EXTRA_SPLIT = "multiplex"
EXTRA_WORLD = 1
READ_FOLD = 0
GUESSES = 25
DEPTH_LISTED = 100
OVERFETCH = 1.5
HARD_LIST = 64
HARD_NEAREST = 31
ANALOGUES = 8
ANALOGUE_HARD = 8
ANALOGUE_BANDS = 6
TOP_SPECTRAL = 5
ROLL_SIMILARITY = 0.7
EXACT_COPY_SHARE = 0.15

MOLECULES = "molecules.parquet"
STRUCTURES = "structures.parquet"
FINGERPRINTS = "fingerprints.npy"
REFERENCE = "reference.npy"
PARTNERS = "partners.npy"
RAW_MZ = "raw_mz.npy"
RAW_HEIGHT = "raw_height.npy"
RAW_RANK = "raw_rank.npy"
RAW_SLOT = "raw_slot.npy"
RAW_CLASS = "raw_class.npy"
MATCH_MZ = "match_mz.npy"
MATCH_HEIGHT = "match_height.npy"
MATCH_CLASS = "match_class.npy"
MATCH_BAND_MZ = "match_band_mz.npy"
MATCH_BAND_HEIGHT = "match_band_height.npy"
BAND_SPLIT = 30.0
CONDITION_SLOTS = "condition_slots.npy"
CONDITION_VECTOR = "condition_vector.npy"
PAIR_ROWS = "pair_rows.npy"
PREDICTED_MZ = "predicted_mz.npy"
PREDICTED_HEIGHT = "predicted_height.npy"
PREDICTED_DIR = "predicted"
WIDE_DIR = "predicted-wide"
WIDE_ENERGIES = (20.0, 40.0, 60.0)
WIDE_EACH = 100
WIDE_PEAKS = WIDE_EACH * len(WIDE_ENERGIES)
WIDE_TOKENS_DIR = "predicted-wide-tokens"
WIDE_TOKEN_PEAKS = PREDICTED_EACH * len(WIDE_ENERGIES)
WIDE_MATCH_FILE = "wide-match.parquet"
WIDE_MATCH_WIDTH = 2 * (len(STATISTICS) + len(WIDE_ENERGIES))
WIDE_MATCH_COLUMNS = tuple(f"wide_{index}" for index in range(WIDE_MATCH_WIDTH))
GLACIER = "glacier"
FORWARD_DIRS = {GLACIER: PREDICTED_DIR, "iceberg": "predicted-iceberg"}
FORWARD_SOURCES = tuple(FORWARD_DIRS)
PACKS = "packs"
PEAK_TOKENS = "peaks.npy"
PEAK_COUNTS = "peak_counts.npy"
PROBABILITIES = "probabilities.npy"
BIT_EMBEDDING = "bit-embedding.npz"
TOP_FORMULAS = "top_formulas.npy"
MEMORY_OWNERS = "memory_owners.npy"
ANALOGUE_BITS = "analogue_bits.npy"
ANALOGUE_NUMBERS = "analogue_numbers.npy"
ANALOGUE_PROGRESS = "analogue_progress.npy"
REFERENCE_DIR = "reference"
REFERENCE_MZ = "reference_mz.npy"
REFERENCE_HEIGHT = "reference_height.npy"
REFERENCE_INSTRUMENT = "reference_instrument.npy"
OWN_ROWS = "own_rows.npy"
GRAPH_EMBEDDINGS = "embeddings.npy"
GRAPH_KEYS = "keys.parquet"


def candidate_file(world: int) -> str:
    return f"candidates-class{world + 1}.parquet"


def spectral_file(world: int) -> str:
    return f"spectral-class{world + 1}.parquet"


def fingerprint_file(world: int) -> str:
    return f"fingerprint-class{world + 1}.parquet"


def novo_file(masked: bool, split: str) -> str:
    return f"novo-{'masked' if masked else 'class1'}-{split}.parquet"


def novo_files(pack: Path, masked: bool) -> list[Path]:
    return sorted(pack.glob(f"novo-{'masked' if masked else 'class1'}-*.parquet"))


def pack_directory(root: Path, name: str) -> Path:
    return root / PACKS / name


def condition_class(adduct, instrument):
    return adduct * len(INSTRUMENTS) + instrument


def prior_width_of(source: Path) -> int:
    return DEFAULT_PRIOR_WIDTH + (V3_WIDTH if has_v3_priors(source) else 0)


def validate_prior_width(available: int, required: int, source: str = "batch") -> None:
    if available < required:
        raise ValueError(
            f"{source} priors width {available} is smaller than ranker prior_width {required}"
        )


def validate_exclude(names, label: str = "exclude") -> tuple[str, ...]:
    resolved = tuple(names)
    unknown = [name for name in resolved if name not in EXCLUDABLE]
    if unknown:
        raise ValueError(f"unknown {label} entries: {', '.join(unknown)}")
    return resolved


def channel_enabled(enabled: bool, name: str, exclude: tuple[str, ...]) -> bool:
    return enabled and name not in exclude


def require_parquet(path: Path, stage: str) -> pl.DataFrame:
    if not path.exists():
        raise ValueError(f"{path} missing: run build_crossencoder_caches.py {stage}")
    return pl.read_parquet(path)


def wide_match_features(frame: pl.DataFrame, table: pl.DataFrame) -> np.ndarray:
    joined = frame.select(
        pl.col("molecule").cast(pl.Int64), pl.col("sid").cast(pl.Int64)
    ).join(table, on=["molecule", "sid"], how="left", maintain_order="left")
    missing = joined[WIDE_MATCH_COLUMNS[0]].null_count()
    if missing:
        raise ValueError(f"{missing} candidates missing from {WIDE_MATCH_FILE}")
    return joined.select(WIDE_MATCH_COLUMNS).to_numpy().astype(np.float16)


def check_analogues(pack: Path, molecules: int) -> None:
    progress = pack / ANALOGUE_PROGRESS
    done = int(np.load(progress)) if progress.exists() else 0
    if done != molecules:
        raise ValueError(
            f"{pack} analogues cover {done} of {molecules} molecules; "
            "finish the analogues stage"
        )


def referenced(polarity: np.ndarray, own: np.ndarray) -> np.ndarray:
    sides = (polarity[:, None] >> np.arange(POLARITIES)) & 1
    return ((own >= 0) & (sides == 1)).any(axis=1)


def unlabelled_truths(frame: pl.DataFrame, molecules: np.ndarray) -> pl.DataFrame:
    cleared = pl.col("truth") & pl.col("molecule").is_in(molecules.tolist())
    removed = frame.filter(cleared & (pl.col("spectral_rank") >= 0)).select(
        "molecule", removed=pl.col("spectral_rank")
    )
    return (
        frame.join(removed, on="molecule", how="left", maintain_order="left")
        .with_columns(
            spectral_rank=pl.when(cleared)
            .then(-1)
            .when(
                (pl.col("spectral_rank") > pl.col("removed"))
                & pl.col("removed").is_not_null()
            )
            .then(pl.col("spectral_rank") - 1)
            .otherwise(pl.col("spectral_rank")),
            spectral_score=pl.when(cleared)
            .then(0.0)
            .otherwise(pl.col("spectral_score")),
            bank=pl.col("bank") & ~cleared,
        )
        .drop("removed")
    )


def unreferenced_molecules(own_rows: np.ndarray, slots: np.ndarray) -> np.ndarray:
    valid = slots[..., 0] >= 0
    classes = np.where(valid, condition_class(slots[..., 0], slots[..., 1]), 0)
    own = np.take_along_axis(own_rows, classes.astype(np.int64), axis=1)
    return np.flatnonzero(~((own >= 0) & valid).any(axis=1))


class Lists:
    def __init__(
        self,
        pack: Path,
        world: int,
        molecules: int,
        depth: int,
        analogues: bool = False,
        margin: bool = False,
        unreferenced: np.ndarray | None = None,
        library_match: bool = False,
        analogue_match: bool = False,
        analogue_table: pl.DataFrame | None = None,
        derivatives: bool = False,
        library_table: pl.DataFrame | None = None,
        wide_table: pl.DataFrame | None = None,
    ):
        frame = pl.read_parquet(pack / candidate_file(world))
        if unreferenced is not None:
            frame = unlabelled_truths(frame, unreferenced)
        keep_expr = (
            ((pl.col("fingerprint_rank") >= 0) & (pl.col("fingerprint_rank") < depth))
            | (pl.col("spectral_rank") >= 0)
            | (pl.col("novo_rank") >= 0)
        )
        if "deriv_rank" in frame.columns:
            keep_expr = keep_expr | (pl.col("deriv_rank") >= 0)
        frame = frame.filter(keep_expr)
        owners = frame["molecule"].to_numpy()
        self.starts = np.searchsorted(owners, np.arange(molecules + 1))
        self.sids = frame["sid"].to_numpy()
        self.truth = frame["truth"].to_numpy()
        self.novo = frame["novo"].to_numpy()
        special_expr = (
            (frame["spectral_rank"] >= 0) | (frame["novo_rank"] >= 0) | frame["truth"]
        )
        if derivatives and world != 0 and "deriv_rank" in frame.columns:
            special_expr = special_expr | (
                (frame["deriv_rank"] >= 0) & (frame["deriv_rank"] < 4)
            )
        special = special_expr.to_numpy()
        spectral = frame["spectral_rank"].to_numpy().astype(np.float32)
        fingerprint = frame["fingerprint_rank"].to_numpy().astype(np.float32)
        novo_rank = frame["novo_rank"].to_numpy().astype(np.float32)
        self.scalars = np.stack(
            [
                spectral >= 0,
                frame["spectral_score"].to_numpy(),
                np.where(spectral >= 0, 1 / np.maximum(spectral + 1, 1), 0.0),
                np.where(
                    (fingerprint >= 0) & (fingerprint < depth),
                    1 / np.maximum(fingerprint + 1, 1),
                    0.0,
                ),
                novo_rank >= 0,
                frame["novo_share"].to_numpy(),
                np.where(novo_rank >= 0, 1 / np.maximum(novo_rank + 1, 1), 0.0),
                np.minimum(
                    np.nan_to_num(frame["mass_error"].to_numpy(), nan=np.inf)
                    / MASS_ERROR_RANGE,
                    1.0,
                ),
                frame["formula_match"].to_numpy(),
                frame["neighbour"].to_numpy(),
            ],
            axis=1,
        ).astype(np.float32)
        if margin:
            score = np.minimum(frame["spectral_score"].to_numpy(), 1.0)
            listed = spectral >= 0
            exact = np.where(listed, -np.log10(1 - score + EXACTNESS_FLOOR) / 3, 0.0)
            ranked = frame.select(
                "molecule",
                score=pl.when(pl.col("spectral_rank") >= 0).then(
                    pl.col("spectral_score").clip(upper_bound=1.0)
                ),
            )
            leaders = ranked.group_by("molecule").agg(
                first=pl.col("score").max(),
                second=pl.col("score").top_k(2).min(),
                count=pl.col("score").count(),
            )
            joined = ranked.join(
                leaders, on="molecule", how="left", maintain_order="left"
            )
            first = joined["first"].fill_null(0.0).to_numpy()
            second = np.where(
                joined["count"].fill_null(0).to_numpy() > 1,
                joined["second"].fill_null(0.0).to_numpy(),
                0.0,
            )
            other = np.where(score >= first, second, first)
            gap = np.where(listed, score - other, 0.0)
            self.scalars = np.concatenate(
                [self.scalars, np.stack([exact, gap], axis=1).astype(np.float32)],
                axis=1,
            )
        self.bernoulli = frame["bernoulli"].to_numpy()
        self.bank = frame["bank"].to_numpy()
        if analogues:
            self.analogue = frame["analogue"].to_numpy()
        if library_match:
            if library_table is None:
                library_table = require_parquet(
                    pack / LIBRARY_MATCH_FILE, "library-match"
                )
            self.library_match = library_match_features(frame, library_table)
        if analogue_match:
            if analogue_table is None:
                analogue_table = require_parquet(
                    pack / ANALOGUE_MATCH_FILE, "analogue-match"
                )
            self.analogue_match = analogue_match_features(frame, analogue_table)
        if derivatives:
            if "deriv_rank" not in frame.columns:
                raise ValueError(
                    f"{pack / candidate_file(world)} missing deriv_rank: rebuild candidates after derivatives"
                )
            self.derivatives = derivative_features(frame)
        if wide_table is not None:
            self.wide_match = wide_match_features(frame, wide_table)
        self.masked = frame["prior_masked"].to_numpy()
        self.special = special
        self.special_counts = np.bincount(
            owners, weights=special, minlength=molecules
        ).astype(np.int64)

    def span(self, molecule: int) -> slice:
        return slice(self.starts[molecule], self.starts[molecule + 1])

    def sizes(self) -> np.ndarray:
        return np.diff(self.starts)


class RowFile:
    def __init__(self, path: Path):
        self.descriptor = -1
        with open(path, "rb") as handle:
            version = np.lib.format.read_magic(handle)
            reader = (
                np.lib.format.read_array_header_1_0
                if version == (1, 0)
                else np.lib.format.read_array_header_2_0
            )
            self.shape, fortran, self.dtype = reader(handle)
            self.offset = handle.tell()
        if fortran:
            raise ValueError(f"{path} is Fortran-ordered")
        self.width = int(np.prod(self.shape[1:], dtype=np.int64)) * self.dtype.itemsize
        self.descriptor = os.open(path, os.O_RDONLY)
        os.posix_fadvise(self.descriptor, 0, 0, os.POSIX_FADV_RANDOM)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, index):
        if isinstance(index, tuple):
            first = self[index[0]]
            return first[(slice(None),) * np.ndim(index[0]) + index[1:]]
        index = np.asarray(index, dtype=np.int64)
        index = np.where(index < 0, index + self.shape[0], index)
        if index.size and (index.min() < 0 or index.max() >= self.shape[0]):
            raise IndexError(f"row out of range for {self.shape[0]} rows")
        unique, inverse = np.unique(index.ravel(), return_inverse=True)
        rows = np.empty((len(unique), *self.shape[1:]), self.dtype)
        if self.width:
            flat = rows.reshape(len(unique), self.width // self.dtype.itemsize)
            for place, row in enumerate(unique):
                got = os.preadv(
                    self.descriptor,
                    [flat[place].view(np.uint8)],
                    self.offset + int(row) * self.width,
                )
                if got != self.width:
                    raise OSError(f"short read: {got} of {self.width} bytes")
        return rows[inverse].reshape(*index.shape, *self.shape[1:])

    def close(self) -> None:
        if self.descriptor >= 0:
            os.close(self.descriptor)
            self.descriptor = -1

    def __del__(self) -> None:
        self.close()


class Cache:
    def __init__(
        self,
        root: Path,
        pack: Path,
        depth: int,
        exclude: tuple[str, ...] = (),
        analogues: bool = False,
        margin: bool = False,
        own_reference: bool = False,
        reference_peaks: bool = False,
        forward_models: tuple[str, ...] = ("glacier",),
        energy_bands: bool = False,
        library_match: bool = False,
        analogue_match: bool = False,
        derivatives: bool = False,
        wide_match: bool = False,
        blind_instrument: bool = False,
        wide_tokens: bool = False,
        worlds: tuple[int, ...] = tuple(range(len(WORLDS))),
        graph_embedding: Path | None = None,
    ):
        exclude = validate_exclude(exclude)
        if wide_match and "predicted" in exclude:
            raise ValueError("wide_match needs predicted peaks")
        if wide_tokens and (
            "predicted" in exclude
            or tuple(forward_models) != (GLACIER,)
            or reference_peaks
            or energy_bands
        ):
            raise ValueError(
                "wide_tokens needs GLACIER peaks alone, without reference_peaks or energy_bands"
            )
        if (
            reference_peaks
            and "predicted" not in exclude
            and GLACIER not in forward_models
        ):
            raise ValueError("reference_peaks needs GLACIER peaks")
        if not forward_models and "predicted" not in exclude:
            raise ValueError(
                "forward_models is empty but predicted peaks are not excluded"
            )
        self.forward_models = () if "predicted" in exclude else tuple(forward_models)
        self.predicted_family = "predicted" not in exclude or reference_peaks
        self.predicted_blocks = len(self.forward_models) or int(reference_peaks)
        self.root = root
        self.analogues = analogues
        self.own_reference = own_reference
        self.reference_peaks = reference_peaks
        self.energy_bands = energy_bands
        self.library_match = channel_enabled(library_match, "library_match", exclude)
        self.library_match_width = LIBRARY_MATCH_WIDTH
        self.analogue_match = channel_enabled(analogue_match, "analogue_match", exclude)
        self.analogue_match_width = ANALOGUE_MATCH_WIDTH
        self.derivatives = channel_enabled(derivatives, "derivatives", exclude)
        self.derivatives_width = DERIV_WIDTH
        self.wide_match = wide_match
        self.wide_tokens = wide_tokens
        if wide_tokens:
            for part in (PAIR_ROWS, PREDICTED_MZ, PREDICTED_HEIGHT):
                if not (root / WIDE_TOKENS_DIR / part).exists():
                    raise FileNotFoundError(
                        f"{root / WIDE_TOKENS_DIR / part} missing: run build_crossencoder_caches.py wide-tokens"
                    )
        self.predicted_peaks = WIDE_TOKEN_PEAKS if wide_tokens else PREDICTED_PEAKS
        self.pack = pack
        self.depth = depth
        self.exclude = exclude
        self.molecules = pl.read_parquet(root / MOLECULES)
        self.size = self.molecules.height
        if analogues or own_reference:
            check_analogues(pack, self.size)
        self.structures = pl.read_parquet(root / STRUCTURES)
        self.graph_embedding = graph_embedding
        self.graph_table = self.graph_rows = None
        self.graph_width = 0
        if graph_embedding is not None:
            self.graph_width = int(
                np.load(graph_embedding / GRAPH_EMBEDDINGS, mmap_mode="r").shape[1]
            )
            joined = self.structures.select("key").join(
                pl.read_parquet(graph_embedding / GRAPH_KEYS).with_columns(
                    pl.lit(True).alias("encoded")
                ),
                on="key",
                how="left",
                maintain_order="left",
            )
            self.graph_rows = joined["row"].fill_null(-1).to_numpy().astype(np.int64)
            graph_absent = ~joined["encoded"].fill_null(False).to_numpy()
        self.partners = np.load(root / PARTNERS)
        self.counts = None if "encoder" in self.exclude else np.load(pack / PEAK_COUNTS)
        self.reference = np.load(root / REFERENCE)
        self.slots = np.load(root / CONDITION_SLOTS)
        self.vectors = np.load(root / CONDITION_VECTOR)
        self.slots_valid = (self.slots[..., 0] >= 0).sum(axis=1)
        self.structure_of = self.molecules["structure"].to_numpy()
        self.labelled = self.structures["labelled"].to_numpy()
        self.own_rows = np.load(root / REFERENCE_DIR / OWN_ROWS)
        self.polarity = self.molecules["polarity"].to_numpy()
        self.formulas = self.structures["formula"].to_numpy()
        self.has_reference = referenced(self.polarity, np.where(self.reference, 1, -1))
        self.priors = (
            self.structures.select(
                [pl.col(name).fill_null(0.0) for name in PRIORS[:-1]]
            )
            .to_numpy()
            .astype(np.float32)
        )
        self.extra = (
            None
            if "priors" in self.exclude
            else SetPriors(root, self.structures, self.molecules, blind_instrument)
        )
        self.prior_width = (
            DEFAULT_PRIOR_WIDTH
            if self.extra is None
            else len(PRIORS) + self.extra.width
        )
        self.masses = self.structures["mass"].to_numpy()
        self.documentation = self.priors[:, [0, 2, 3, 4, 5, 6]].sum(axis=1)
        missing = unreferenced_molecules(self.own_rows, self.slots)
        self.same_adduct = ~np.isin(np.arange(self.size), missing)
        unreferenced = missing if reference_peaks else None
        library_table = (
            require_parquet(pack / LIBRARY_MATCH_FILE, "library-match")
            if self.library_match
            else None
        )
        analogue_table = (
            require_parquet(pack / ANALOGUE_MATCH_FILE, "analogue-match")
            if self.analogue_match
            else None
        )
        wide_table = (
            require_parquet(pack / WIDE_MATCH_FILE, "wide-match")
            if wide_match
            else None
        )
        self.lists = [
            Lists(
                pack,
                world,
                self.size,
                depth,
                analogues,
                margin,
                unreferenced if world == 0 else None,
                self.library_match,
                self.analogue_match,
                analogue_table,
                self.derivatives,
                library_table,
                wide_table,
            )
            if world in worlds
            else None
            for world in range(len(WORLDS))
        ]
        if graph_embedding is not None:
            listed = np.unique(
                np.concatenate(
                    [lists.sids for lists in self.lists if lists is not None]
                )
            )
            missing = int(graph_absent[listed].sum())
            if missing:
                raise ValueError(
                    f"{missing} listed structures of {root} have no entry in {graph_embedding / GRAPH_KEYS}"
                )
        self.opened = False

    def open(self) -> None:
        if not self.opened:
            root, pack = self.root, self.pack
            if "encoder" not in self.exclude:
                self.peaks = RowFile(pack / PEAK_TOKENS)
            self.probabilities = RowFile(pack / PROBABILITIES)
            self.fingerprints = RowFile(root / FINGERPRINTS)
            if self.graph_embedding is not None:
                self.graph_table = RowFile(self.graph_embedding / GRAPH_EMBEDDINGS)
            self.raw_mz = np.load(root / RAW_MZ, mmap_mode="r")
            self.raw_height = np.load(root / RAW_HEIGHT, mmap_mode="r")
            self.raw_rank = np.load(root / RAW_RANK, mmap_mode="r")
            self.raw_slot = np.load(root / RAW_SLOT, mmap_mode="r")
            self.raw_class = np.load(root / RAW_CLASS, mmap_mode="r")
            self.match_mz = np.load(root / MATCH_MZ, mmap_mode="r")
            self.match_height = np.load(root / MATCH_HEIGHT, mmap_mode="r")
            self.match_class = np.load(root / MATCH_CLASS, mmap_mode="r")
            self.match_band_mz = self.match_band_height = None
            if self.energy_bands:
                self.match_band_mz = np.load(root / MATCH_BAND_MZ, mmap_mode="r")
                self.match_band_height = np.load(
                    root / MATCH_BAND_HEIGHT, mmap_mode="r"
                )
            if self.forward_models:
                self.forward = [
                    tuple(
                        RowFile(
                            root
                            / (
                                WIDE_TOKENS_DIR
                                if self.wide_tokens
                                else FORWARD_DIRS[name]
                            )
                            / part
                        )
                        for part in (PAIR_ROWS, PREDICTED_MZ, PREDICTED_HEIGHT)
                    )
                    for name in self.forward_models
                ]
                self.pair_rows, self.predicted_mz, self.predicted_height = self.forward[
                    0
                ]
                for _, mz, height in self.forward:
                    if (
                        mz.shape[1:] != (self.predicted_peaks,)
                        or height.shape != mz.shape
                    ):
                        raise ValueError(
                            f"predicted peaks are {mz.shape[1:]} / {height.shape[1:]}, the cache expects {self.predicted_peaks}"
                        )
            if self.reference_peaks:
                folder = root / REFERENCE_DIR
                self.reference_rows = np.load(folder / PAIR_ROWS, mmap_mode="r")
                self.reference_mz = np.load(folder / REFERENCE_MZ, mmap_mode="r")
                self.reference_height = np.load(
                    folder / REFERENCE_HEIGHT, mmap_mode="r"
                )
                self.reference_instrument = np.load(
                    folder / REFERENCE_INSTRUMENT, mmap_mode="r"
                )
            if self.analogues or self.own_reference:
                self.analogue_bits = np.load(pack / ANALOGUE_BITS, mmap_mode="r")
                self.analogue_numbers = np.load(pack / ANALOGUE_NUMBERS, mmap_mode="r")
            self.opened = True

    def split(self, name: str) -> np.ndarray:
        return np.flatnonzero((self.molecules["split"] == name).to_numpy())

    def fold(self, number: int) -> np.ndarray:
        return np.flatnonzero((self.molecules["inner_fold"] == number).to_numpy())

    def outside(self, number: int) -> np.ndarray:
        if number < 0 or "inner_fold" not in self.molecules.columns:
            return np.arange(self.size, dtype=np.int64)
        return np.flatnonzero((self.molecules["inner_fold"] != number).to_numpy())

    def eligible(self, world: int, molecules: np.ndarray) -> np.ndarray:
        lists = self.lists[world]
        found = lists.sizes()[molecules] > 0
        if world == 0:
            found &= self.has_reference[molecules]
        return molecules[found]

    def trainable(self, world: int, molecules: np.ndarray) -> np.ndarray:
        lists = self.lists[world]
        if world == 0:
            molecules = molecules[self.has_reference[molecules]]
        if world == 0 and self.reference_peaks:
            molecules = molecules[self.same_adduct[molecules]]
        found = np.array(
            [lists.truth[lists.span(item)].any() for item in molecules], dtype=bool
        )
        return molecules[found]
