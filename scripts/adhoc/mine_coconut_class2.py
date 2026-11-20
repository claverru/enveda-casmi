import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import OTHER_ADDUCT, TEST_ADDUCT_IDS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import (
    FINGERPRINTS,
    MAX_SPECTRA,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_arrays, spectrum_features
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.analogues import (
    AnalogueIndex,
    molecule_analogues,
    query_spectra,
)
from enveda_casmi.inference.fragments import explained_share, spectrum_peaks
from enveda_casmi.inference.pipeline import (
    FINGERPRINT_DEPTH,
    MOLECULE_BATCH,
    UNKNOWN_STRUCTURE,
)
from enveda_casmi.inference.ranking import (
    FEATURES,
    MoleculeInputs,
    MoleculeLists,
    StructureSources,
    candidate_table,
)
from enveda_casmi.inference.retrieval import (
    PRERANKER,
    PoolIndex,
    Preranker,
    RetrievalPool,
    SpectralIndex,
    formula_masses,
)
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.training.lightning import RELATIVE_SIMILARITY, labelled_spectra

BUNDLE = Path("outputs/bundles/gate-512-b3-gated-full")
NO_GROUP = -2
SOURCE = Path("outputs/training/probe-isomer-negatives-20k/molecules.parquet")
HELD_OUT_SHARE = 0.12
SEED = 0
CHUNK = 256
REFERENCE_CHUNK = 32768
POOL_MASSES = "pool_masses.npy"
STRUCTURE_FILE = "structures.parquet"
MEMORY_ROWS = ("embeddings", "owners")


class MineCLI(CLISettings):
    model_config = describe(
        "Class-2 candidate tables built the way inference builds them "
        "(inference/pipeline.py of the GLACIER v8 overlay on the gated bundle, CPU, "
        "bf16): stage select picks the COCONUT-truth molecules of "
        "probe-isomer-negatives-20k (held out by the GLACIER and MIST fine-tunes) "
        "with test-adduct spectra, a held-out share by structure, novel and "
        "documented flags, and writes their raw spectra as a test.parquet; stage "
        "lists encodes them with the bundle and writes spectral and fingerprint "
        "lists, the truth's own structure excluded from the kNN prior and the "
        "spectral list when --exclude; stage tables adds fragments and analogue "
        "features (own structure out of the analogue store when --exclude) and "
        "writes tables.parquet, no de novo list"
    )

    stage: str = Field(description="select, encode, lists or tables")
    output: Path = Field(description="Directory to write")
    queries: Path | None = Field(
        default=None, description="Folder with test.parquet and molecules.parquet"
    )
    config: Path = Field(
        default=Path("outputs/kaggle/joint-list-refits/dataset/inputs/config.yaml"),
        description="Resolved config with local data paths",
    )
    bundle: Path = Field(default=BUNDLE, description="Gated bundle")
    pool: Path = Field(
        default=Path("data/prepared/pretraining-v1.1-da70167cce11"),
        description="Structure pool",
    )
    retrieval_dir: Path = Field(
        default=Path("data/prepared/retrieval-v1-62af54aa18f0"),
        description="Retrieval cache",
    )
    exclude: bool = Field(default=True, description="Simulate class 2 by exclusion")
    threads: int = Field(default=4, description="Torch threads")
    workers: int = Field(default=3, description="Fragment and analogue processes")
    limit: int | None = Field(default=None, description="First molecules, for checks")
    part: int = Field(default=0, description="Analogue shard of this process")
    parts: int = Field(default=1, description="Analogue shards")
    explained: Path | None = Field(
        default=None,
        description="Earlier tables.parquet of the same molecules: its explained "
        "share is reused per (molecule, key), only new candidates are fragmented",
    )

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        self.output.mkdir(parents=True, exist_ok=True)
        {
            "select": select,
            "encode": encode,
            "lists": lists,
            "analogues": analogue_search,
            "tables": tables,
        }[self.stage](self)


def nearest_other(config, structures: np.ndarray) -> np.ndarray:
    packed = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    shifts = torch.arange(8, dtype=torch.uint8)

    def bits(rows) -> torch.Tensor:
        values = torch.from_numpy(np.ascontiguousarray(packed[rows]))
        return ((values.unsqueeze(-1) >> shifts) & 1).flatten(1).to(torch.bfloat16)

    asked = bits(structures)
    counts = asked.float().sum(1, keepdim=True)
    nearest = torch.zeros(len(structures))
    own = torch.from_numpy(structures)
    for start in tqdm(range(0, len(packed), REFERENCE_CHUNK), desc="nearest"):
        rows = np.arange(start, min(start + REFERENCE_CHUNK, len(packed)))
        chunk = bits(rows)
        shared = (asked @ chunk.T).float()
        ratio = shared / (counts + chunk.float().sum(1) - shared).clamp(min=1)
        ratio[own.unsqueeze(1) == torch.from_numpy(rows).unsqueeze(0)] = 0.0
        nearest = torch.maximum(nearest, ratio.amax(1))
    return nearest.numpy()


def select(cli: MineCLI) -> None:
    config = load_config(cli.config)
    coconut = np.load(cli.retrieval_dir / "labelled" / "coconut.npy")
    articles = np.load(cli.retrieval_dir / "labelled" / "articles.npy")
    chosen = (
        pl.read_parquet(SOURCE)
        .filter(pl.col("structure").map_batches(lambda s: pl.Series(coconut[s] > 0)))
        .rename({"library": "ingest_lib"})
    )
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    spectra = (
        labelled_spectra(config)
        .filter(
            pl.col("adduct_id") != OTHER_ADDUCT,
            pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
            error <= config.spectra.max_precursor_error_ppm,
            error <= config.generation.mass_tolerance_ppm,
        )
        .join(chosen, on=["structure", "ingest_lib"])
        .select("row", "structure", "ingest_lib", "metric_key", "timstof")
        .sort("row")
    )
    molecules = (
        spectra.group_by("structure", "ingest_lib")
        .agg(
            pl.col("metric_key").first(),
            pl.len().alias("spectra"),
            (pl.col("timstof") > 0.5).any().alias("timstof"),
        )
        .sort("structure", "ingest_lib")
        .with_columns(
            molecule_id=pl.format("m{}-{}", "structure", "ingest_lib"),
            documented=pl.col("structure").map_batches(
                lambda s: pl.Series(articles[s] > 0)
            ),
        )
    )
    structures = molecules["structure"].unique().sort().to_numpy()
    nearest = dict(zip(structures, nearest_other(config, structures), strict=True))
    generator = np.random.default_rng(SEED)
    held = set(
        generator.choice(
            structures, round(HELD_OUT_SHARE * len(structures)), replace=False
        ).tolist()
    )
    molecules = molecules.with_columns(
        nearest=pl.col("structure").replace_strict(nearest, return_dtype=pl.Float64),
        held_out=pl.col("structure").is_in(sorted(held)),
    ).with_columns(novel=pl.col("nearest") < RELATIVE_SIMILARITY)
    wanted = spectra.join(
        molecules.select("structure", "ingest_lib", "molecule_id"),
        on=["structure", "ingest_lib"],
    )
    raw = (
        pl.scan_parquet(config.raw_dir / "train.parquet")
        .with_row_index("row")
        .filter(pl.col("row").is_in(wanted["row"].to_list()))
        .select(
            "row",
            *(name for name in PEAK_COLUMNS),
            "ionization_mode",
            "collision_energy_orig",
            "collision_energy_orig_units",
        )
        .collect(engine="streaming")
    )
    test = (
        wanted.select("row", "molecule_id")
        .join(raw.with_columns(pl.col("row").cast(pl.Int64)), on="row")
        .sort("molecule_id", "row")
        .with_columns(spectrum_id=pl.format("s{}", "row"))
        .drop("row")
    )
    test.write_parquet(cli.output / "test.parquet")
    molecules.rename({"ingest_lib": "library"}).write_parquet(
        cli.output / "molecules.parquet"
    )
    print(
        molecules.group_by("held_out").agg(
            pl.len(),
            pl.col("structure").n_unique(),
            pl.col("novel").sum(),
            pl.col("documented").sum(),
            pl.col("timstof").sum(),
            pl.col("spectra").sum(),
        ),
        flush=True,
    )


def load_model(cli: MineCLI, config) -> MoleculeModel:
    state = torch.load(
        cli.bundle / "model.pt", map_location="cpu", weights_only=True, mmap=True
    )
    small = config.model_copy(
        update={"model": config.model.model_copy(update={"memory_rows": 1})}
    )
    model = MoleculeModel(small)
    memory = model.encoder.memory
    for name in MEMORY_ROWS:
        setattr(memory, name, state.pop(f"encoder.memory.{name}"))
    model.load_state_dict(state, strict=False, assign=True)
    return model.eval()


def query_frame(cli: MineCLI) -> tuple[pl.DataFrame, pl.DataFrame]:
    molecules = pl.read_parquet(cli.queries / "molecules.parquet")
    if cli.limit is not None:
        molecules = molecules.head(cli.limit)
    spectra = spectrum_features(
        pl.read_parquet(cli.queries / "test.parquet").filter(
            pl.col("molecule_id").is_in(molecules["molecule_id"].implode())
        )
    )
    order = {name: index for index, name in enumerate(molecules["molecule_id"])}
    spectra = spectra.sort(
        pl.col("molecule_id").replace_strict(order, return_dtype=pl.Int64),
        maintain_order=True,
    )
    return molecules, spectra


def truth_ids(cli: MineCLI, config, molecules: pl.DataFrame) -> np.ndarray:
    if not cli.exclude:
        return np.full(molecules.height, UNKNOWN_STRUCTURE, dtype=np.int64)
    keys = pl.read_parquet(
        config.structures_dir / STRUCTURE_FILE, columns=["metric_key"]
    )
    place = dict(zip(keys["metric_key"], range(keys.height), strict=True))
    return np.array([place[key] for key in molecules["metric_key"]], dtype=np.int64)


def encode(cli: MineCLI) -> None:
    config = load_config(cli.bundle / "config.yaml")
    local = load_config(cli.config)
    molecules, spectra = query_frame(cli)
    truths = truth_ids(cli, local, molecules)
    arrays = spectrum_arrays(spectra, config.spectra)
    groups = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position").head(MAX_SPECTRA), pl.col("neutral_mass").median())
    )
    if groups["molecule_id"].to_list() != molecules["molecule_id"].to_list():
        raise ValueError("spectra and molecules differ")
    model = load_model(cli, config)
    memory = model.encoder.memory
    outputs, queries, query_owners = [], [], []
    slices = list(groups.iter_slices(MOLECULE_BATCH))
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        for first, part in enumerate(tqdm(slices, desc="encode")):
            positions = part["position"].to_list()
            indices = np.concatenate(positions)
            batch = spectrum_tensors(arrays, indices, indices)
            owners = np.repeat(
                np.arange(len(positions)), [len(item) for item in positions]
            )
            batch["spectrum_molecule"] = torch.from_numpy(owners)
            batch |= token_layout(arrays.counts[indices], owners, len(positions))
            own = truths[
                first * MOLECULE_BATCH : first * MOLECULE_BATCH + len(positions)
            ]
            batch["spectrum_structures"] = torch.from_numpy(own[owners])
            tokens = model.encoder(batch)
            means, log_variances = model.predict_formula(tokens)
            outputs.append(
                (
                    tokens.logits.float().sigmoid(),
                    means.float(),
                    log_variances.float(),
                )
            )
            plain = batch | {"timstof": torch.zeros_like(batch["timstof"])}
            queries.append(
                memory.encode(model.encoder.backbone_tokens(plain)[3]).float()
            )
            query_owners.append(batch["spectrum_molecule"] + first * MOLECULE_BATCH)
            del tokens, batch, plain
    probabilities, means, log_variances = (
        torch.cat([item[place] for item in outputs]) for place in range(3)
    )
    masses = groups["neutral_mass"].to_numpy().astype(np.float64)
    guesses = config.generation.guesses
    tolerance = config.generation.mass_tolerance_ppm
    with torch.inference_mode():
        spectral = SpectralIndex(memory, tolerance).lists(
            torch.cat(queries),
            torch.cat(query_owners),
            masses,
            guesses + int(cli.exclude),
        )
    spectral_frame = pl.DataFrame(
        {
            "molecule_id": molecules["molecule_id"],
            "spectral_ids": [
                [
                    item
                    for item, _ in zip(ids, scores, strict=True)
                    if item != truths[position]
                ][:guesses]
                for position, (ids, scores) in enumerate(spectral)
            ],
            "spectral_scores": [
                [
                    float(score)
                    for item, score in zip(ids, scores, strict=True)
                    if item != truths[position]
                ][:guesses]
                for position, (ids, scores) in enumerate(spectral)
            ],
        }
    )
    spectral_frame.write_parquet(cli.output / "spectral.parquet")
    np.savez(
        cli.output / "encoder.npz",
        molecule_ids=np.array(molecules["molecule_id"].to_list()),
        probabilities=probabilities.numpy().astype(np.float32),
        means=means.float().numpy().astype(np.float32),
        log_variances=log_variances.float().numpy().astype(np.float32),
        masses=masses,
    )
    print(f"encoded {len(masses)} molecules", flush=True)


def lists(cli: MineCLI) -> None:
    config = load_config(cli.bundle / "config.yaml")
    local = load_config(cli.config)
    spectral = pl.read_parquet(cli.output / "spectral.parquet")
    saved = dict(np.load(cli.output / "encoder.npz"))
    probabilities = torch.from_numpy(saved["probabilities"])
    masses = saved["masses"]
    tolerance = config.generation.mass_tolerance_ppm
    path = cli.output.parent / POOL_MASSES
    if path.exists():
        retrieval.pool_masses = lambda directory, device: np.load(path)
    pool = RetrievalPool(cli.pool, cli.retrieval_dir, config.fingerprint.bits, "cpu")
    if not path.exists():
        np.save(path, pool.masses[: pool.size])
    holder = structure_holder(local, config.fingerprint.bits)
    index = PoolIndex(
        pool, tolerance, Preranker.load(cli.bundle / PRERANKER, "cpu"), cli.bundle
    )
    fingerprint = []
    for start in tqdm(range(0, len(masses), CHUNK), desc="pool"):
        fingerprint.extend(
            index.lists(
                holder,
                probabilities[start : start + CHUNK],
                masses[start : start + CHUNK],
                FINGERPRINT_DEPTH,
            )
        )
    spectral.with_columns(
        fingerprint_ids=pl.Series([ids for ids, _ in fingerprint]),
        fingerprint_scores=pl.Series(
            [[float(value) for value in scores] for _, scores in fingerprint]
        ),
    ).write_parquet(cli.output / "lists.parquet")
    print(f"lists for {len(fingerprint)} molecules", flush=True)


class Structures:
    def __init__(self, fingerprints: torch.Tensor, formulas: torch.Tensor, bits: int):
        self.fingerprints = fingerprints
        self.formulas = formulas
        self.bits = bits
        self.shifts = torch.arange(7, -1, -1, dtype=torch.uint8)

    def unpack(self, structures: torch.Tensor) -> torch.Tensor:
        packed = self.fingerprints[structures].unsqueeze(-1)
        bits = (packed >> self.shifts) & 1
        return bits.flatten(-2)[..., : self.bits].float()


def structure_holder(config, bits: int) -> Structures:
    return Structures(
        torch.from_numpy(np.load(config.structures_dir / FINGERPRINTS)),
        torch.from_numpy(
            np.load(config.structures_dir / "formulas.npy").astype(np.int16)
        ),
        bits,
    )


def analogue_search(cli: MineCLI) -> None:
    config = load_config(cli.bundle / "config.yaml")
    local = load_config(cli.config)
    molecules, spectra = query_frame(cli)
    truths = truth_ids(cli, local, molecules)
    arrays = spectrum_arrays(spectra, config.spectra)
    groups = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position").head(MAX_SPECTRA))
    )
    masses = dict(np.load(cli.output / "encoder.npz"))["masses"]
    formulas = np.load(local.structures_dir / "formulas.npy").astype(np.int16)
    references = AnalogueIndex.load(
        cli.bundle, formula_masses(torch.from_numpy(formulas)).numpy()
    )
    if cli.exclude:
        references.state["groups"] = references.state["structures"]
    asked = [
        (
            float(masses[index]),
            query_spectra(arrays, positions, positions),
            int(truths[index]) if cli.exclude else NO_GROUP,
        )
        for index, positions in enumerate(
            np.array(item) for item in groups["position"].to_list()
        )
    ]
    share = np.array_split(np.arange(len(asked)), cli.parts)[cli.part]
    found = [
        molecule_analogues(references.state, asked[index])
        for index in tqdm(share, desc="analogues")
    ]
    pl.DataFrame(
        {
            "molecule_id": molecules["molecule_id"].gather(share),
            "ids": [ids.tolist() for ids, _ in found],
            "sims": [sims.tolist() for _, sims in found],
        },
        schema={
            "molecule_id": pl.String,
            "ids": pl.List(pl.Int64),
            "sims": pl.List(pl.Float64),
        },
    ).write_parquet(
        cli.output
        / ("analogues.parquet" if cli.parts == 1 else f"analogues-{cli.part}.parquet")
    )
    print(f"analogues for {len(found)} molecules", flush=True)


def tables(cli: MineCLI) -> None:
    config = load_config(cli.bundle / "config.yaml")
    local = load_config(cli.config)
    molecules, spectra = query_frame(cli)
    arrays = spectrum_arrays(spectra, config.spectra)
    groups = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position").head(MAX_SPECTRA))
    )
    found = pl.read_parquet(cli.output / "lists.parquet")
    saved = dict(np.load(cli.output / "encoder.npz"))
    if (
        found["molecule_id"].to_list()[: molecules.height]
        != molecules["molecule_id"].to_list()
    ):
        raise ValueError("lists and molecules differ")
    holder = structure_holder(local, config.fingerprint.bits)
    retrieval.pool_masses = lambda directory, device: np.zeros(0)
    retrieval.DECODE_WORKERS = cli.workers
    pool = RetrievalPool(cli.pool, cli.retrieval_dir, config.fingerprint.bits, "cpu")
    structures = pl.read_parquet(cli.bundle / STRUCTURE_FILE)
    sources = StructureSources(
        holder,
        structures["metric_key"].to_list(),
        structures["smiles"].to_list(),
        cli.bundle,
        pool,
    )
    spectral = found["spectral_ids"].to_list()
    fingerprint = found["fingerprint_ids"].to_list()
    labelled = sources.labelled_structures(
        np.array(
            [item for ids in [*spectral, *fingerprint] for item in ids if item >= 0],
            dtype=np.int64,
        )
    )
    pooled = sources.pool_structures(
        np.array(
            [-1 - item for ids in fingerprint for item in ids if item < 0],
            dtype=np.int64,
        )
    )
    inputs, items, owners, molecule_lists = [], [], [], []
    for index, row in enumerate(found.head(molecules.height).iter_rows(named=True)):
        molecule = MoleculeInputs(
            saved["probabilities"][index],
            saved["means"][index],
            saved["log_variances"][index],
            float(saved["masses"][index]),
        )
        spectral_list = []
        for item, score in zip(
            row["spectral_ids"], row["spectral_scores"], strict=True
        ):
            record = labelled[item]
            molecule.structures[record.key] = record
            spectral_list.append((record.key, score))
        fingerprint_list = []
        for item in row["fingerprint_ids"]:
            record = labelled[item] if item >= 0 else pooled.get(-1 - item)
            if record is not None:
                molecule.structures.setdefault(record.key, record)
                fingerprint_list.append(record.key)
        positions = np.array(groups["position"][index])
        peaks = spectrum_peaks(arrays, positions, positions)
        for key, record in molecule.structures.items():
            items.append((record.smiles, peaks))
            owners.append((index, key))
        inputs.append(molecule)
        molecule_lists.append(MoleculeLists(spectral_list, fingerprint_list, [], 1))
    known = {}
    if cli.explained is not None:
        earlier = pl.read_parquet(
            cli.explained, columns=["molecule_id", "key", "explained"]
        )
        known = {(name, key): share for name, key, share in earlier.iter_rows()}
    names = molecules["molecule_id"].to_list()
    missing = [
        place
        for place, (index, key) in enumerate(owners)
        if (names[index], key) not in known
    ]
    print(f"fragments: {len(missing):,} of {len(owners):,} pairs new", flush=True)
    with multiprocessing.get_context("spawn").Pool(cli.workers) as workers:
        fresh = list(
            tqdm(
                workers.imap(
                    explained_share, [items[place] for place in missing], chunksize=32
                ),
                total=len(missing),
                desc="fragments",
            )
        )
    found_shares = dict(zip(missing, fresh, strict=True))
    for place, (index, key) in enumerate(owners):
        inputs[index].explained[key] = found_shares.get(
            place, known.get((names[index], key))
        )
    path = cli.output / "analogues.parquet"
    if not path.exists():
        parts = sorted(
            cli.output.glob("analogues-*.parquet"),
            key=lambda item: int(item.stem.split("-")[1]),
        )
        pl.concat([pl.read_parquet(item) for item in parts]).write_parquet(path)
    analogues = pl.read_parquet(path)
    if analogues["molecule_id"].to_list() != molecules["molecule_id"].to_list():
        raise ValueError("analogues and molecules differ")
    for molecule, found_ids, similarities in zip(
        inputs, analogues["ids"].to_list(), analogues["sims"].to_list(), strict=True
    ):
        if len(found_ids):
            molecule.analogue_bits = (
                holder.unpack(torch.tensor(found_ids, dtype=torch.int64)).bool().numpy()
            )
        molecule.analogue_similarities = np.array(similarities, dtype=np.float64)
    parts = []
    for index, (molecule, lists_) in enumerate(
        tqdm(zip(inputs, molecule_lists, strict=True), total=len(inputs), desc="tables")
    ):
        keys, features = candidate_table(molecule, lists_)
        if not keys:
            continue
        answer = molecules["metric_key"][index]
        parts.append(
            pl.DataFrame(features, schema=list(FEATURES), orient="row").with_columns(
                molecule_id=pl.lit(molecules["molecule_id"][index]),
                key=pl.Series(keys),
                smiles=pl.Series([molecule.structures[key].smiles for key in keys]),
                truth=pl.Series([key == answer for key in keys]),
            )
        )
    frame = pl.concat(parts)
    frame.write_parquet(cli.output / "tables.parquet")
    print(
        f"{frame['molecule_id'].n_unique()} molecules, {frame.height} candidates, "
        f"truth listed {frame.filter('truth')['molecule_id'].n_unique()}",
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(MineCLI)
