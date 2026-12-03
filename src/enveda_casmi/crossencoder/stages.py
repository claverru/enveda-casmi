from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, Field

from enveda_casmi.cli import describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.candidates import (
    NamedPool,
    Registry,
    class_three,
    finished,
    formula_hash,
    load_members,
    parsed_novo,
    pool_key_priors,
    world_frame,
)
from enveda_casmi.crossencoder.derivatives import deriv_files
from enveda_casmi.crossencoder.extra import ExtraBank, extend_sources
from enveda_casmi.crossencoder.lists import (
    pool_frame,
    pool_shards,
    spectral_frame,
)
from enveda_casmi.crossencoder.queries import (
    bit_embedding,
    blended_bits,
    load_joint,
)
from enveda_casmi.crossencoder.sets import LOCAL_CONFIG
from enveda_casmi.crossencoder.store import (
    ANALOGUE_BITS,
    ANALOGUE_NUMBERS,
    BIT_EMBEDDING,
    BIT_WORLDS,
    BITS,
    DEPTH_LISTED,
    ENCODER_TOKENS,
    ENCODER_WIDTH,
    MEMBERS,
    MOLECULES,
    OVERFETCH,
    PEAK_COUNTS,
    PEAK_TOKENS,
    PROBABILITIES,
    REFERENCE,
    STRUCTURES_DIR,
    TOP_FORMULAS,
    WORLDS,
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
    load_banned,
    query_frame,
)
from enveda_casmi.data.dataset import FINGERPRINTS as LABELLED_FINGERPRINTS
from enveda_casmi.data.dataset import KEYS
from enveda_casmi.data.spectra import spectrum_arrays
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.ranking import StructureSources
from enveda_casmi.inference.retrieval import (
    PRERANKER,
    PoolIndex,
    Preranker,
    RetrievalPool,
)
from enveda_casmi.training.runs import configure_process

POOL_MASSES = "pool_masses.npy"
POOL_SHARDS = "pool-shards"
POOL_NAMES = "pool-names"
OWN_REFERENCE = "own_reference"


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
        torch.from_numpy(np.load(config.structures_dir / LABELLED_FINGERPRINTS)),
        torch.from_numpy(
            np.load(config.structures_dir / "formulas.npy").astype(np.int16)
        ),
        bits,
    )


def drawn(folder: Path, masked: bool) -> pl.DataFrame | None:
    files = novo_files(folder, masked)
    if not files:
        return None
    frame = pl.concat([pl.read_parquet(path) for path in files])
    duplicates = (
        frame.group_by("molecule_id")
        .len()
        .filter(pl.col("len") > 1)
        .sort("molecule_id")
    )
    if duplicates.height:
        sample = duplicates["molecule_id"].head(5).to_list()
        raise ValueError(
            f"{folder} has {duplicates.height} duplicate molecule_id(s) across "
            f"{len(files)} de novo files (sample: {sample})"
        )
    return frame


def drawn_derivs(folder: Path, masked: bool) -> pl.DataFrame | None:
    files = deriv_files(folder, masked)
    if not files:
        return None
    return pl.concat([pl.read_parquet(path) for path in files]).unique(
        "molecule_id", keep="first", maintain_order=True
    )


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
    bank_extra: Path | None = Field(
        default=None,
        description="Outside bank rows of scripts.pipeline.export_bank_extra: encode "
        "merges their spectral lists into both worlds' lists, candidates resolves "
        "their structures; the set's reference store must be the folder's extended one",
    )

    def folder(self) -> Path:
        folder = pack_directory(self.output, self.pack)
        folder.mkdir(parents=True, exist_ok=True)
        return folder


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
        extra = (
            None
            if self.bank_extra is None
            else ExtraBank.load(
                self.bank_extra, self.joint, memory, self.output, device
            )
        )
        for world, lost in ((0, banned), (1, None)):
            found = spectral_frame(
                memory,
                tolerance,
                first.queries,
                first.owners,
                first.masses,
                ids,
                structures,
                lost,
            )
            if extra is not None:
                found = extra.merged(
                    found,
                    tolerance,
                    first.queries,
                    first.owners,
                    first.masses,
                    structures,
                    molecules["metric_key"].to_list(),
                    lost is not None,
                )
            found.write_parquet(folder / spectral_file(world))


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
        holder = structure_holder(local, local.fingerprint.bits)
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
    pool_keys: Path | None = Field(
        default=None,
        description="Metric-key codes of the structure pool in pool order (the "
        "pool's keys.parquet, or claverru/casmi-pool-keys); defaults to the pool's",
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
        derivs = [drawn_derivs(folder, masked) for masked in (False, True)]
        parsed = parsed_novo(draws, local, self.workers, derivs)
        keys = pl.read_parquet(self.structures / "structures.parquet")
        sources = StructureSources(
            structure_holder(local, local.fingerprint.bits),
            keys["metric_key"].to_list(),
            keys["smiles"].to_list(),
            self.structures,
            pool,
        )
        if self.bank_extra is not None:
            extend_sources(sources, self.bank_extra)
        priors = pool_key_priors(
            parsed,
            sources,
            pool,
            self.pool / KEYS if self.pool_keys is None else self.pool_keys,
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
                priors,
                world,
                self.depth,
                derivs[world],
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
