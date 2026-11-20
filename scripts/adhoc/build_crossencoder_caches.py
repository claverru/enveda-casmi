from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from tqdm import tqdm

import scripts.adhoc.mine_coconut_class2 as mine
from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder import references
from enveda_casmi.crossencoder.candidates import (
    NamedPool,
    Registry,
    class_three,
    finished,
    formula_hash,
    load_members,
    parsed_novo,
    world_frame,
)
from enveda_casmi.crossencoder.lists import (
    pool_frame,
    pool_shards,
    spectral_frame,
)
from enveda_casmi.crossencoder.peaks import (
    assemble,
    glacier_predictor,
    iceberg_predictor,
    predict_missing,
    predicted_folder,
    query_arrays,
    wanted_pairs,
)
from enveda_casmi.crossencoder.queries import (
    bit_embedding,
    blended_bits,
    joint_config,
    load_joint,
)
from enveda_casmi.crossencoder.references import (
    bank_spectra,
    build_store,
    separation,
    separation_summary,
)
from enveda_casmi.crossencoder.sets import LOCAL_CONFIG
from enveda_casmi.crossencoder.store import (
    ANALOGUE_BITS,
    ANALOGUE_NUMBERS,
    ANALOGUE_PROGRESS,
    ANALOGUES,
    BIT_EMBEDDING,
    BIT_WORLDS,
    BITS,
    CONDITION_CLASSES,
    CONDITION_SLOTS,
    CONDITION_VECTOR,
    DEPTH_LISTED,
    ENCODER_TOKENS,
    ENCODER_WIDTH,
    FINGERPRINTS,
    INSTRUMENTS,
    MATCH_CLASS,
    MATCH_HEIGHT,
    MATCH_MZ,
    MEMBERS,
    MEMORY_OWNERS,
    MOLECULES,
    OVERFETCH,
    OWN_ROWS,
    PACKED,
    PARTNERS,
    PEAK_COUNTS,
    PEAK_TOKENS,
    PROBABILITIES,
    RAW_CLASS,
    RAW_HEIGHT,
    RAW_MZ,
    RAW_RANK,
    RAW_SLOT,
    REFERENCE,
    REFERENCE_DIR,
    REFERENCE_SPECTRA,
    STRUCTURES,
    STRUCTURES_DIR,
    TOP_FORMULAS,
    WORLDS,
    Cache,
    candidate_file,
    check_analogues,
    fingerprint_file,
    novo_files,
    pack_directory,
    referenced,
    spectral_file,
)
from enveda_casmi.crossencoder.worlds import (
    BANNED,
    Exclusion,
    banked_spectra,
    load_banned,
    own_references,
    query_frame,
    roll_partners,
)
from enveda_casmi.data.dataset import FINGERPRINTS as LABELLED_FINGERPRINTS
from enveda_casmi.data.dataset import MAX_SPECTRA
from enveda_casmi.data.spectra import spectrum_arrays
from enveda_casmi.glacier.training import load_finetuned
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.analogues import (
    AnalogueIndex,
    analogue_worlds,
    query_spectra,
)
from enveda_casmi.inference.ranking import StructureSources
from enveda_casmi.inference.retrieval import (
    PRERANKER,
    PoolIndex,
    Preranker,
    RetrievalPool,
    formula_masses,
)
from enveda_casmi.training.runs import configure_process

SEED = 20261116
POOL_MASSES = "pool_masses.npy"
POOL_SHARDS = "pool-shards"
POOL_NAMES = "pool-names"
ANALOGUE_CHUNK = 256
OWN_REFERENCE = "own_reference"
ROOT_ARRAYS = (
    RAW_MZ,
    RAW_HEIGHT,
    RAW_RANK,
    RAW_SLOT,
    RAW_CLASS,
    MATCH_MZ,
    MATCH_HEIGHT,
    MATCH_CLASS,
    CONDITION_SLOTS,
    CONDITION_VECTOR,
    REFERENCE,
)
PACK_ARRAYS = (PROBABILITIES, PEAK_TOKENS, PEAK_COUNTS, TOP_FORMULAS)
LINKED_ROOT = (POOL_MASSES, STRUCTURES, FINGERPRINTS)


class Common(BaseModel):
    output: Path = Field(
        description="Set directory built by build_crossencoder_lists.py"
    )
    config: Path = Field(
        default=LOCAL_CONFIG, description="Resolved config with local data paths"
    )
    threads: int = Field(default=4, description="Torch threads")


class Packed(Common):
    pack: str = Field(
        description="Joint pack name: the folder <output>/packs/<pack> holds everything "
        "that depends on the joint model"
    )

    def folder(self) -> Path:
        folder = pack_directory(self.output, self.pack)
        folder.mkdir(parents=True, exist_ok=True)
        return folder


class SetCaches(Common):
    model_config = describe(
        "Joint-independent query caches of a set (CPU): reference.npy (per molecule "
        "and polarity, an own bank spectrum outside banned.npz exists: class 1), the "
        "raw peak tokens (up to four spectra of the 32 strongest peaks, chosen so the best "
        "spectrum of every condition is among them: float32 m/z, intensity relative to "
        "the spectrum maximum, rank, spectrum slot and the peak's condition class, "
        "adduct x instrument), up to three (adduct, instrument class) conditions of "
        "GLACIER's ten adducts, the condition vector, and partners.npy (the seeded "
        "derangement of the rolled control among molecules with a labelled structure; "
        "the others are their own partner). Writes raw_mz.npy, raw_height.npy, "
        "raw_rank.npy, raw_slot.npy, raw_class.npy, condition_slots.npy, "
        "condition_vector.npy, reference.npy, partners.npy"
    )

    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")
    seed: int = Field(default=SEED, description="Random seed")

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        local = load_config(self.config)
        molecules, spectra = query_frame(self.output)
        for name, array in query_arrays(spectra, local, molecules.height).items():
            np.save(self.output / name, array)
        owners = np.load(self.joint / MEMORY_OWNERS)
        banked = banked_spectra(
            local, np.flatnonzero(owners >= 0), molecules["structure"]
        )
        grouped = {key[0]: frame for key, frame in banked.group_by("structure")}
        banned = load_banned(self.output / BANNED)
        own = np.stack(
            [
                own_references(grouped.get(structure), rows)
                for structure, rows in zip(
                    molecules["structure"].to_list(), banned, strict=True
                )
            ]
        )
        np.save(self.output / REFERENCE, own >= 0)
        labelled = np.load(local.structures_dir / LABELLED_FINGERPRINTS, mmap_mode="r")
        partners = np.arange(molecules.height)
        for name in molecules["split"].unique().to_list():
            members = np.flatnonzero((molecules["split"] == name).to_numpy())
            members = members[molecules["structure"].to_numpy()[members] >= 0]
            structures = molecules["structure"].to_numpy()[members]
            bits = np.unpackbits(np.asarray(labelled[structures]), axis=1)[:, :BITS]
            partners[members] = members[roll_partners(bits, structures, self.seed)]
        np.save(self.output / PARTNERS, partners)
        reference = referenced(
            molecules["polarity"].to_numpy(), np.where(own >= 0, 1, -1)
        )
        print(
            molecules.with_columns(class_one=pl.Series(reference))
            .group_by("split")
            .agg(pl.len().alias("molecules"), pl.col("class_one").sum()),
            flush=True,
        )


class Encode(Packed):
    model_config = describe(
        "Joint-model query caches of a pack (GPU): the blended merged-64 "
        "probabilities (encoder bits and MIST at .5) over the 4,096 bits per molecule "
        "and world (class 1 with the banned rows out of the kNN prior, class 2 with "
        "the own structure masked; class 3 reads class 2), the encoder's mixed peak "
        "tokens (at most 128 of width 512), the predictor's bit embedding, each "
        "world's top predicted formula (hash) and the spectral lists (class 1 with "
        "the banned rows out, class 2 with the truth out, top 25). Writes "
        "probabilities.npy, peaks.npy, peak_counts.npy, bit-embedding.npz, "
        "top_formulas.npy and spectral-class{1,2}.parquet to the pack"
    )

    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        device = torch.device(self.device)
        folder = self.folder()
        joint, config = load_joint(self.joint, device)
        molecules, spectra = query_frame(self.output)
        arrays = spectrum_arrays(spectra, config.spectra)
        size = molecules.height
        peaks = np.lib.format.open_memmap(
            folder / PEAK_TOKENS,
            mode="w+",
            dtype=np.float16,
            shape=(size, ENCODER_TOKENS, ENCODER_WIDTH),
        )
        counts = np.zeros(size, np.int16)
        tolerance = config.generation.mass_tolerance_ppm
        banned = load_banned(self.output / BANNED)
        exclusion = Exclusion(banned, device)
        ids = molecules["molecule_id"].to_list()
        structures = molecules["structure"].to_numpy().astype(np.int64)
        first = blended_bits(
            joint,
            spectra,
            arrays,
            ids,
            exclusion.ids(),
            exclusion,
            device,
            tolerance,
            peaks,
            counts,
            True,
        )
        second = blended_bits(
            joint,
            spectra,
            arrays,
            ids,
            structures,
            None,
            device,
            tolerance,
            None,
            None,
            False,
        )
        probabilities = np.lib.format.open_memmap(
            folder / PROBABILITIES,
            mode="w+",
            dtype=np.float16,
            shape=(size, 2, BITS),
        )
        probabilities[:, 0] = first.bits.float().cpu().numpy()
        probabilities[:, 1] = second.bits.float().cpu().numpy()
        probabilities.flush()
        peaks.flush()
        np.save(folder / PEAK_COUNTS, counts)
        np.savez(folder / BIT_EMBEDDING, **bit_embedding(joint))
        top = np.array(
            [
                [
                    formula_hash(item.formulas[0]) if len(item.formulas) else 0
                    for item in found.lists
                ]
                for found in (first, second)
            ]
        ).T
        np.save(folder / TOP_FORMULAS, top)
        memory = joint.model.encoder.memory
        for world, lost in ((0, banned), (1, None)):
            spectral_frame(
                memory,
                tolerance,
                first.queries,
                first.owners,
                first.masses,
                ids,
                structures,
                lost,
            ).write_parquet(folder / spectral_file(world))


class Pool(Packed):
    model_config = describe(
        "Fingerprint lists of a pack (GPU scoring, CPU decoding): the pool and labelled structures within the "
        "mass tolerance of each molecule, cut by the fast base's pre-ranker (preranker.json "
        "of --structures: cosine, Bernoulli log-likelihood of the fused fingerprint, mass "
        "error and the four priors) to 1.5 x --depth, with the "
        "score kept in order (candidates removes duplicate structures and keeps --depth "
        "of them, so a structure that is both a labelled and a pool row takes one "
        "slot). Both worlds are scored in one pass over molecules in mass order, "
        "so a candidate is decoded once; every 256 molecules is a shard in "
        "pool-shards/ that a restart skips. Writes pool-shards/ and "
        "fingerprint-class{1,2}.parquet to the pack"
    )

    depth: int = Field(
        default=DEPTH_LISTED, description="Distinct candidates kept per molecule"
    )
    workers: int = Field(default=3, description="Pool decoding processes")
    pool: Path = Field(
        default=Path("data/prepared/pretraining-v1.1-da70167cce11"),
        description="Structure pool",
    )
    retrieval_dir: Path = Field(
        default=Path("data/prepared/retrieval-v1-62af54aa18f0"),
        description="Retrieval cache",
    )
    structures: Path = Field(
        default=STRUCTURES_DIR,
        description="Folder with the labelled structure keys and prior arrays",
    )
    device: str = Field(default="cuda", description="Torch device for the scoring")

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        device = torch.device(self.device)
        retrieval.DECODE_WORKERS = self.workers
        folder = self.folder()
        local = load_config(self.config)
        molecules = pl.read_parquet(self.output / MOLECULES)
        saved = np.load(folder / PROBABILITIES, mmap_mode="r")
        masses = molecules["mass"].to_numpy().astype(np.float64)
        path = self.output / POOL_MASSES
        if path.exists():
            retrieval.pool_masses = lambda directory, device: np.load(path)
        pool = RetrievalPool(
            self.pool, self.retrieval_dir, local.fingerprint.bits, device
        )
        if not path.exists():
            np.save(path, pool.masses[: pool.size])
        holder = mine.structure_holder(local, local.fingerprint.bits)
        holder.fingerprints, holder.formulas, holder.shifts = (
            item.to(device)
            for item in (holder.fingerprints, holder.formulas, holder.shifts)
        )
        index = PoolIndex(
            pool,
            local.generation.mass_tolerance_ppm,
            Preranker.load(self.structures / PRERANKER, device),
            self.structures,
        )
        ids = molecules["molecule_id"].to_list()
        fetched = round(OVERFETCH * self.depth)
        shards = folder / f"{POOL_SHARDS}-{fetched}"
        pool_shards(index, holder, saved, masses, ids, fetched, shards, device)
        for world in range(2):
            pool_frame(shards, world).write_parquet(folder / fingerprint_file(world))


def nearest_analogues(
    state: dict, mass: float, spectra: list, blocked: list
) -> list[list[tuple[int, float, bool]]]:
    found: list[dict[int, tuple[float, bool]]] = [{} for _ in blocked]
    for positive in (True, False):
        part = [item for item in spectra if item[2] == positive]
        if not part:
            continue
        results = analogue_worlds(state, mass, part, blocked)
        for world, (structures, similarities) in zip(found, results, strict=True):
            for structure, similarity in zip(
                structures.tolist(), similarities.tolist(), strict=True
            ):
                if similarity > world.get(structure, (0.0, positive))[0]:
                    world[structure] = (similarity, positive)
    return [
        [
            (structure, *value)
            for structure, value in sorted(world.items(), key=lambda item: -item[1][0])[
                :ANALOGUES
            ]
        ]
        for world in found
    ]


def banned_groups(
    banned: list[np.ndarray], rows: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    pairs = []
    for molecule, lost in enumerate(banned):
        places = np.searchsorted(rows, lost)
        kept = places < len(rows)
        kept[kept] = rows[places[kept]] == lost[kept]
        pairs.append(
            np.stack([places[kept], np.full(int(kept.sum()), molecule)], axis=1)
        )
    pairs = np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    groups = np.full(len(rows), -1, np.int64)
    identifiers: dict[tuple[int, ...], int] = {}
    cuts = np.flatnonzero(np.diff(pairs[:, 0])) + 1
    claimed = []
    for part in np.split(pairs, cuts) if len(pairs) else []:
        owners = tuple(part[:, 1].tolist())
        group = identifiers.setdefault(owners, len(identifiers))
        groups[part[0, 0]] = group
        claimed.append((owners, group))
    excluded: list[set[int]] = [set() for _ in banned]
    for owners, group in claimed:
        for molecule in owners:
            excluded[molecule].add(group)
    return groups, [np.array(sorted(item), np.int64) for item in excluded]


class Analogues(Packed):
    model_config = describe(
        "The query's nearest library spectra by raw-peak similarity (CPU or GPU, "
        "whichever torch sees; arm D). Per molecule and bit world, the 8 reference "
        "structures with the highest entropy-similarity (direct and shifted) over the "
        "labelled bank, one bank spectrum per structure and polarity as "
        "mine_coconut_class2 reads them, searched per polarity of the query's spectra "
        "(the polarity of the better one is kept). Class 1 drops the molecule's banned "
        "rows (banned.npz; rows banned by the same molecules form one search group and "
        "each molecule drops its own groups) and only for molecules with a "
        "reference; class 2 drops the truth's structure, and class 3 reads class 2. "
        "Stores per analogue its similarity, mass shift (query minus analogue neutral "
        "mass) and positive polarity (analogue_numbers.npy, molecules x 2 x 8 x 3) and "
        "its packed fingerprint (analogue_bits.npy, molecules x 2 x 8 x 512); missing "
        "analogues are zero. Restartable in chunks of 256 molecules (analogue_progress.npy "
        "counts the molecules done; delete it to rebuild). Writes both files "
        "to the pack; rebuild `candidates` afterwards for the `analogue` column"
    )

    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        folder = self.folder()
        local = load_config(self.config)
        config = joint_config(self.joint)
        molecules, spectra = query_frame(self.output)
        arrays = spectrum_arrays(spectra, config.spectra)
        owners = np.load(self.joint / MEMORY_OWNERS)
        rows = np.flatnonzero(owners >= 0)
        structures = owners[rows].astype(np.int64)
        banned = load_banned(self.output / BANNED)
        groups, drops = banned_groups(banned, rows)
        formulas = np.load(local.structures_dir / "formulas.npy").astype(np.int16)
        structure_masses = formula_masses(torch.from_numpy(formulas)).numpy()
        index = AnalogueIndex.from_rows(
            local.spectra_dir, rows, structures, groups, structure_masses
        )
        group_ids = index.state["groups"]
        where = group_ids.device
        structure_ids = torch.from_numpy(index.state["structures"]).to(where)
        asked = (
            spectra.with_row_index("position")
            .group_by("molecule_id", maintain_order=True)
            .agg(pl.col("position").head(MAX_SPECTRA))
        )
        positions = dict(zip(asked["molecule_id"], asked["position"], strict=True))
        reference = np.load(self.output / REFERENCE)
        owned = referenced(molecules["polarity"].to_numpy(), np.where(reference, 1, -1))
        ids = molecules["molecule_id"].to_list()
        mass = molecules["mass"].to_numpy().astype(np.float64)
        truths = molecules["structure"].to_numpy().astype(np.int64)
        size = molecules.height
        labelled = np.load(local.structures_dir / LABELLED_FINGERPRINTS, mmap_mode="r")
        numbers_path, bits_path = folder / ANALOGUE_NUMBERS, folder / ANALOGUE_BITS
        progress_path = folder / ANALOGUE_PROGRESS
        if progress_path.exists():
            done = int(np.load(progress_path))
            mode = "r+"
        else:
            done = 0
            mode = "w+"
        numbers = np.lib.format.open_memmap(
            numbers_path, mode=mode, dtype=np.float32, shape=(size, 2, ANALOGUES, 3)
        )
        bits = np.lib.format.open_memmap(
            bits_path, mode=mode, dtype=np.uint8, shape=(size, 2, ANALOGUES, PACKED)
        )
        for chunk in range(done, size, ANALOGUE_CHUNK):
            top = min(chunk + ANALOGUE_CHUNK, size)
            for molecule in tqdm(range(chunk, top), desc="analogues", leave=False):
                found = positions.get(ids[molecule])
                if found is None:
                    continue
                spectra_of = query_spectra(arrays, np.array(found), np.array(found))
                with torch.inference_mode():
                    blocked = [structure_ids == int(truths[molecule])]
                    if owned[molecule]:
                        own = torch.from_numpy(drops[molecule]).to(where)
                        blocked.insert(0, torch.isin(group_ids, own))
                    results = nearest_analogues(
                        index.state, mass[molecule], spectra_of, blocked
                    )
                    if not owned[molecule]:
                        results.insert(0, [])
                for world, result in enumerate(results):
                    for place, (structure, similarity, positive) in enumerate(result):
                        numbers[molecule, world, place] = (
                            similarity,
                            mass[molecule] - structure_masses[structure],
                            positive,
                        )
                        bits[molecule, world, place] = labelled[structure]
            numbers.flush()
            bits.flush()
            np.save(progress_path, np.array(top))
        print(f"analogues for {size} molecules", flush=True)


def drawn(folder: Path, masked: bool) -> pl.DataFrame | None:
    files = novo_files(folder, masked)
    if not files:
        return None
    return pl.concat([pl.read_parquet(path) for path in files]).unique(
        "molecule_id", keep="first", maintain_order=True
    )


class Candidates(Packed):
    model_config = describe(
        "Candidate tables of a pack's three worlds over the set's structure registry "
        "(CPU): per molecule the spectral, fingerprint-cut and de novo candidates "
        "merged by structure key (whole lists, training lists without the truth "
        "dropped; a structure that is both a labelled and a pool row takes one "
        "fingerprint rank, ranks are dense over distinct structures and cut at 250; "
        "the de novo draws are read from every novo-<world>-<split>.parquet of the "
        "pack), the truth flagged; class 3 is class 2 with the truth removed "
        "unless the masked de novo draw found it, then with no priors and no bank "
        "flag. Every row gets its Bernoulli base score under its world's "
        "probabilities, the largest Tanimoto to the top five spectral candidates, "
        "the mass error and whether its formula is the top predicted one. The "
        "registry (structures.parquet, fingerprints.npy) is loaded and extended, so "
        "structure ids survive a joint swap. Writes candidates-class{1,2,3}.parquet "
        "to the pack and the registry to the set; when the pack has the `analogues` stage's "
        "files, a column `analogue` too (the largest sim^3 x Tanimoto to the query's "
        "8 analogues, identical structures zeroed)"
    )

    structures: Path = Field(
        default=STRUCTURES_DIR,
        description="Folder with the labelled structure keys and prior arrays",
    )
    pool: Path = Field(
        default=Path("data/prepared/pretraining-v1.1-da70167cce11"),
        description="Structure pool",
    )
    retrieval_dir: Path = Field(
        default=Path("data/prepared/retrieval-v1-62af54aa18f0"),
        description="Retrieval cache",
    )
    workers: int = Field(
        default=12, description="Pool decoding and de novo parsing processes"
    )
    members: Path = Field(
        default=MEMBERS, description="Database members parquet (ChEBI, PubChemLite)"
    )
    depth: int = Field(
        default=DEPTH_LISTED,
        description="Distinct fingerprint candidates kept per molecule (the pool stage "
        "must have fetched 1.5 x this)",
    )
    member_names: Path | None = Field(
        default=None,
        description="Stored member names (build_member_names.py) read in place of "
        "decoding the pool rows",
    )
    own_rows: str = Field(
        default="class1",
        description="Worlds the own-reference rows of a merged set join: class1 "
        "(class-1 lists only) or class23 (class-2 and class-3 lists only)",
    )

    def prepared(self):
        configure_process(self.threads)
        retrieval.DECODE_WORKERS = self.workers
        folder = self.folder()
        local = load_config(self.config)
        molecules = pl.read_parquet(self.output / MOLECULES)
        path = self.output / POOL_MASSES
        retrieval.pool_masses = lambda directory, device: np.load(path)
        pool = NamedPool(self.pool, self.retrieval_dir, local.fingerprint.bits, "cpu")
        reference = np.load(self.output / REFERENCE)
        owners_with = molecules.filter(
            pl.Series(
                referenced(molecules["polarity"].to_numpy(), np.where(reference, 1, -1))
            )
        )["molecule_id"]
        lists = []
        for world in range(2):
            found = pl.read_parquet(folder / spectral_file(world)).join(
                pl.read_parquet(folder / fingerprint_file(world)), on="molecule_id"
            )
            own = (
                molecules.filter(OWN_REFERENCE)["molecule_id"].implode()
                if OWN_REFERENCE in molecules.columns
                else pl.Series([], dtype=pl.String).implode()
            )
            if world == 0:
                found = found.filter(pl.col("molecule_id").is_in(owners_with.implode()))
                if self.own_rows == "class23":
                    found = found.filter(~pl.col("molecule_id").is_in(own))
            elif self.own_rows == "class1":
                found = found.filter(~pl.col("molecule_id").is_in(own))
            lists.append(found)
        merged = np.concatenate(
            [
                found["fingerprint_ids"].explode().drop_nulls().to_numpy()
                for found in lists
            ]
        )
        pool.remember(
            self.output
            / f"{POOL_NAMES}-{self.pool.name}-{self.retrieval_dir.name}.parquet",
            -1 - merged[merged < 0],
            self.member_names,
        )
        return folder, local, molecules, pool, lists

    def cli_cmd(self) -> None:
        folder, local, molecules, pool, lists = self.prepared()
        draws = [drawn(folder, masked) for masked in (False, True)]
        parsed = parsed_novo(draws, local, self.workers)
        keys = pl.read_parquet(self.structures / "structures.parquet")
        sources = StructureSources(
            mine.structure_holder(local, local.fingerprint.bits),
            keys["metric_key"].to_list(),
            keys["smiles"].to_list(),
            self.structures,
            pool,
        )
        registry = Registry.load(self.output)
        members = load_members(self.members)
        frames = [
            world_frame(
                molecules,
                found,
                draws[world],
                sources,
                registry,
                parsed,
                world,
                self.depth,
            )
            for world, found in enumerate(lists)
        ]
        frames.append(class_three(frames[1]))
        saved = np.load(folder / PROBABILITIES, mmap_mode="r")
        top = np.load(folder / TOP_FORMULAS)
        masses = molecules["mass"].to_numpy().astype(np.float64)
        registry.save(self.output, members)
        analogue_bits = analogue_numbers = None
        if (folder / ANALOGUE_NUMBERS).exists():
            check_analogues(folder, molecules.height)
            analogue_bits = np.load(folder / ANALOGUE_BITS, mmap_mode="r")
            analogue_numbers = np.load(folder / ANALOGUE_NUMBERS, mmap_mode="r")
        for world, frame in enumerate(frames):
            kind = BIT_WORLDS[world]
            finished(
                frame,
                registry,
                np.asarray(saved[:, kind]),
                masses,
                top[:, kind],
                None
                if analogue_bits is None
                else (
                    np.asarray(analogue_bits[:, kind]),
                    analogue_numbers[:, kind, :, 0],
                ),
            ).write_parquet(folder / f"{candidate_file(world)}.partial")
            (folder / f"{candidate_file(world)}.partial").rename(
                folder / candidate_file(world)
            )
        print(
            {
                name: frame["molecule"].n_unique()
                for name, frame in zip(WORLDS, frames, strict=True)
            },
            len(registry.keys),
            flush=True,
        )


class PoolNames(Candidates):
    model_config = describe(
        "The pool-name step of `candidates` alone (CPU): decodes the SMILES and keys of "
        "the pool rows in both worlds' fingerprint lists that are not yet in the set's "
        "pool-names file, so the decoding can run while the de novo draws are still "
        "on the GPU; `candidates` then finds them cached"
    )

    def cli_cmd(self) -> None:
        self.prepared()


class Predicted(Common):
    model_config = describe(
        "GLACIER predicted peaks for the set's registry (GPU): for every candidate of "
        "the --packs candidate tables and every condition of its molecule (up to "
        "three of the query's (adduct, instrument class) pairs, GLACIER's ten "
        "adducts), the 16 strongest peaks at 20 and 40 eV of the fine-tuned "
        "ten-adduct weights, m/z as float32 and intensity relative to the maximum. "
        "Only pairs missing from earlier chunks are predicted (chunks of 100,000 "
        "pairs, restartable), then predicted/pair_rows.npy, predicted_mz.npy and "
        "predicted_height.npy are assembled"
    )

    packs: tuple[str, ...] = Field(description="Pack names whose candidates are read")
    released: Path = Field(description="Released GLACIER best.ckpt")
    checkpoint: Path = Field(description="Fine-tuned GLACIER checkpoint")
    batch: int = Field(default=256, description="GLACIER batch")
    workers: int = Field(default=8, description="Featurization processes")
    device: str = Field(default="cuda", description="Torch device")
    shard: int = Field(default=0, ge=0, description="This process's share of pairs")
    shards: int = Field(
        default=1,
        gt=0,
        description="Processes splitting the pairs by structure (two on one 3090 run "
        "1.4x one, GLACIER being bound by its host side); with more than one, run "
        "once more with --shards 1 to assemble",
    )

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        device = torch.device(self.device)
        table = pl.read_parquet(self.output / "structures.parquet", columns=["smiles"])
        candidates = [
            pl.read_parquet(
                pack_directory(self.output, name) / candidate_file(world),
                columns=["molecule", "sid"],
            )
            for name in self.packs
            for world in range(len(WORLDS))
        ]
        slots = np.load(self.output / "condition_slots.npy")
        pairs = wanted_pairs(candidates, slots, table.height)
        folder = predicted_folder(self.output)
        model = load_finetuned(self.checkpoint, self.released, device)
        added = predict_missing(
            folder,
            pairs,
            table["smiles"].to_list(),
            glacier_predictor(model, self.batch, self.workers, device),
            "glacier",
            self.shard,
            self.shards,
        )
        if self.shards > 1:
            print(f"shard {self.shard}: {added} predicted", flush=True)
            return
        assemble(folder, table.height)
        print(f"{len(pairs)} pairs wanted, {added} predicted", flush=True)


class IcebergPredicted(Common):
    model_config = describe(
        "ICEBERG predicted peaks for the set's registry (GPU), in the GLACIER store's "
        "layout and pairs (every candidate of the --packs tables x its molecule's "
        "condition classes, the 16 strongest peaks at 20 and 40 eV) through the "
        "plain-torch port and --weights, into predicted-iceberg/; chunks of 100,000 "
        "pairs, restartable, then assembled"
    )

    packs: tuple[str, ...] = Field(description="Pack names whose candidates are read")
    weights: Path = Field(description="iceberg.pt of the port")
    batch: int = Field(default=32, description="Structures per ICEBERG forward pass")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        from enveda_casmi.iceberg.model import Iceberg

        configure_process(self.threads)
        table = pl.read_parquet(self.output / "structures.parquet", columns=["smiles"])
        candidates = [
            pl.read_parquet(
                pack_directory(self.output, name) / candidate_file(world),
                columns=["molecule", "sid"],
            )
            for name in self.packs
            for world in range(len(WORLDS))
        ]
        slots = np.load(self.output / "condition_slots.npy")
        pairs = wanted_pairs(candidates, slots, table.height)
        folder = predicted_folder(self.output, "iceberg")
        model = Iceberg.load(self.weights, torch.device(self.device))
        added = predict_missing(
            folder,
            pairs,
            table["smiles"].to_list(),
            iceberg_predictor(model, self.batch),
            "iceberg",
        )
        assemble(folder, table.height)
        print(f"{len(pairs)} pairs wanted, {added} predicted", flush=True)


class References(Common):
    model_config = describe(
        "Measured peaks of labelled candidates (CPU; reference-peaks arm): per bank "
        "structure of the registry and condition class asked by the --packs "
        "candidates, the two spectra of that adduct with the most peaks, the class's "
        "instrument first, 16 strongest peaks each (intensity relative to the "
        "spectrum maximum), in the predicted store's layout, and per molecule and "
        "condition class the same block from the truth's rows outside banned.npz. "
        "Writes reference/pair_rows.npy (labelled structures x classes), "
        "reference_mz.npy, reference_height.npy, reference_instrument.npy (the "
        "instrument class of each of the two spectra) and own_rows.npy (molecules x "
        "classes), then prints R4-1 on the held-out split (validation if none): the "
        "share of class-1 truths with an own block and the hit shares of the "
        "truth's block against the labelled decoys', in class 1 and class 2"
    )

    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")
    packs: tuple[str, ...] = Field(description="Pack names whose candidates are read")

    def cli_cmd(self) -> None:
        local = load_config(self.config)
        table = pl.read_parquet(
            self.output / "structures.parquet", columns=["labelled"]
        )
        candidates = [
            pl.read_parquet(
                pack_directory(self.output, name) / candidate_file(world),
                columns=["molecule", "sid"],
            )
            for name in self.packs
            for world in range(len(WORLDS))
        ]
        slots = np.load(self.output / "condition_slots.npy")
        wanted = wanted_pairs(candidates, slots, table.height)
        molecules = pl.read_parquet(self.output / MOLECULES)
        structures = len(
            np.load(local.structures_dir / LABELLED_FINGERPRINTS, mmap_mode="r")
        )
        build_store(
            self.output,
            local,
            np.load(self.joint / MEMORY_OWNERS),
            wanted,
            table["labelled"].to_numpy(),
            structures,
            molecules,
            slots,
            load_banned(self.output / BANNED),
        )
        cache = Cache(
            self.output,
            pack_directory(self.output, self.packs[0]),
            DEPTH_LISTED,
            reference_peaks=True,
        )
        split = "heldout" if (molecules["split"] == "heldout").any() else "validation"
        frame = separation(cache, split)
        frame.write_parquet(self.output / REFERENCE_DIR / "separation.parquet")
        with pl.Config(tbl_cols=-1, tbl_width_chars=300):
            print(f"R4-1 on {split}", flush=True)
            print(separation_summary(frame), flush=True)


class BankReferences(BaseModel):
    model_config = describe(
        "Measured-peak store of the whole bank for the ranker kernel (CPU): the "
        "references stage's blocks, both spectra kept whatever the read masks, for "
        "every labelled structure, adduct with a bank spectrum and instrument class, keyed by labelled structure as in the training "
        "stores, so a test set links it as <set>/reference and adds its own_rows.npy. "
        "Writes <output>/reference/{pair_rows,reference_mz,reference_height,"
        "reference_instrument}.npy"
    )

    output: Path = Field(description="Folder to write reference/ into")
    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")
    config: Path = Field(
        default=LOCAL_CONFIG, description="Resolved config with local data paths"
    )

    def cli_cmd(self) -> None:
        local = load_config(self.config)
        owners = np.load(self.joint / MEMORY_OWNERS)
        structures = len(
            np.load(local.structures_dir / LABELLED_FINGERPRINTS, mmap_mode="r")
        )
        references.MEASURED_SPECTRA = REFERENCE_SPECTRA
        pairs = bank_spectra(local, owners).select("structure", "adduct").unique()
        base = pairs["structure"].to_numpy() * CONDITION_CLASSES + pairs[
            "adduct"
        ].to_numpy() * len(INSTRUMENTS)
        wanted = np.sort((base[:, None] + np.arange(len(INSTRUMENTS))[None, :]).ravel())
        build_store(
            self.output,
            local,
            owners,
            wanted,
            np.arange(structures),
            structures,
            pl.DataFrame({"structure": np.zeros(0, np.int64)}),
            np.zeros((0, 1, 2), np.int64),
            [],
        )
        (self.output / REFERENCE_DIR / OWN_ROWS).unlink()


def concatenated(path: Path, parts: list[Path]) -> None:
    arrays = [np.load(part, mmap_mode="r") for part in parts]
    merged = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=arrays[0].dtype,
        shape=(sum(len(item) for item in arrays), *arrays[0].shape[1:]),
    )
    start = 0
    for item in arrays:
        merged[start : start + len(item)] = item
        start += len(item)
    merged.flush()


def linked(source: Path, target: Path) -> None:
    if source.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            linked(item, target / item.name)
    elif not target.exists():
        target.hardlink_to(source)


class Merge(BaseModel):
    model_config = describe(
        "Joins a rows set (build_crossencoder_lists.py own-reference, after set, encode, "
        "pool and sample_crossencoder_novo --world class1) to its source set in a new "
        "set directory, the source's molecules first and unchanged: molecules.parquet "
        "with own_reference (false for the source), test.parquet, banned.npz, the "
        "per-molecule set arrays and the pack's per-molecule arrays concatenated, "
        "partners offset (the source keeps its own), list and de novo parquets "
        "stacked (the rows' class-1 draws beside the source's; the masked draws are "
        "the source's, since `candidates` leaves the rows out of classes 2 and 3), "
        "and the registry, pool names, pool masses and predicted chunks hard-linked so "
        "`candidates` keeps the source's structure ids and `predicted` only adds "
        "missing pairs. Then run candidates, predicted and references on the output"
    )

    source: Path = Field(description="Source set directory (tier A)")
    rows: Path = Field(description="Rows set directory")
    output: Path = Field(description="New set directory")
    pack: str = Field(description="Pack name, the same in all three sets")

    def cli_cmd(self) -> None:
        self.output.mkdir(parents=True, exist_ok=False)
        first = pl.read_parquet(self.source / MOLECULES).with_columns(
            pl.lit(False).alias(OWN_REFERENCE)
        )
        second = pl.read_parquet(self.rows / MOLECULES).select(first.columns)
        pl.concat([first, second]).write_parquet(self.output / MOLECULES)
        pl.concat(
            [
                pl.read_parquet(self.source / "test.parquet"),
                pl.read_parquet(self.rows / "test.parquet"),
            ]
        ).write_parquet(self.output / "test.parquet")
        banned = [np.load(folder / BANNED) for folder in (self.source, self.rows)]
        np.savez(
            self.output / BANNED,
            lengths=np.concatenate([item["lengths"] for item in banned]),
            rows=np.concatenate([item["rows"] for item in banned]),
        )
        for name in ROOT_ARRAYS:
            concatenated(self.output / name, [self.source / name, self.rows / name])
        np.save(
            self.output / PARTNERS,
            np.concatenate(
                [
                    np.load(self.source / PARTNERS),
                    np.load(self.rows / PARTNERS) + first.height,
                ]
            ),
        )
        for name in LINKED_ROOT:
            linked(self.source / name, self.output / name)
        for path in self.source.glob(f"{POOL_NAMES}-*.parquet"):
            linked(path, self.output / path.name)
        linked(
            self.source / "predicted" / "chunks", self.output / "predicted" / "chunks"
        )
        source = pack_directory(self.source, self.pack)
        rows = pack_directory(self.rows, self.pack)
        target = pack_directory(self.output, self.pack)
        target.mkdir(parents=True)
        for name in PACK_ARRAYS:
            concatenated(target / name, [source / name, rows / name])
        linked(source / BIT_EMBEDDING, target / BIT_EMBEDDING)
        for world in range(2):
            for name in (spectral_file(world), fingerprint_file(world)):
                pl.concat(
                    [pl.read_parquet(source / name), pl.read_parquet(rows / name)]
                ).write_parquet(target / name)
        for masked in (False, True):
            for path in novo_files(source, masked):
                linked(path, target / path.name)
        for path in novo_files(rows, False):
            linked(path, target / path.name.replace("-class1-", "-class1-own-"))
        print(
            {
                "source": first.height,
                "rows": second.height,
                "total": first.height + second.height,
            },
            flush=True,
        )


class CachesCLI(CLISettings):
    model_config = describe(
        "Cross-encoder caches of a set, split by what they depend on: `set` and "
        "`predicted` are keyed by molecule and structure and survive a joint swap; "
        "`encode`, `pool`, `analogues` and `candidates` build a joint pack (run sample_crossencoder_novo.py "
        "for its de novo draws between `encode` and `candidates`). Run order after "
        "build_crossencoder_lists.py: set, encode, pool, analogues (arm D), novo draws, candidates, predicted, iceberg-predicted, references (reference-peaks arm)"
    )

    set: CliSubCommand[SetCaches] = command(SetCaches)
    encode: CliSubCommand[Encode] = command(Encode)
    pool: CliSubCommand[Pool] = command(Pool)
    analogues: CliSubCommand[Analogues] = command(Analogues)
    names: CliSubCommand[PoolNames] = command(PoolNames)
    candidates: CliSubCommand[Candidates] = command(Candidates)
    predicted: CliSubCommand[Predicted] = command(Predicted)
    iceberg_predicted: CliSubCommand[IcebergPredicted] = command(IcebergPredicted)
    references: CliSubCommand[References] = command(References)
    bank_references: CliSubCommand[BankReferences] = command(BankReferences)
    merge: CliSubCommand[Merge] = command(Merge)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(CachesCLI)
