import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder import references
from enveda_casmi.crossencoder.analogue_match import write_analogue_match
from enveda_casmi.crossencoder.derivatives import write_derivatives
from enveda_casmi.crossencoder.library_match import (
    build_bank_peaks,
    build_extra_bank_peaks,
    write_library_match,
)
from enveda_casmi.crossencoder.peaks import (
    STORES,
    assemble,
    check_store,
    glacier_predictor,
    iceberg_predictor,
    predict_missing,
    predicted_folder,
    query_arrays,
    wanted_pairs,
)
from enveda_casmi.crossencoder.priors import write_set_priors
from enveda_casmi.crossencoder.queries import joint_config
from enveda_casmi.crossencoder.references import (
    bank_spectra,
    build_store,
    separation,
    separation_summary,
)
from enveda_casmi.crossencoder.sets import LOCAL_CONFIG
from enveda_casmi.crossencoder.stages import (
    OWN_REFERENCE,
    POOL_MASSES,
    POOL_NAMES,
    Candidates,
    Common,
    Encode,
    Packed,
    Pool,
    drawn,
)
from enveda_casmi.crossencoder.store import (
    ANALOGUE_BITS,
    ANALOGUE_NUMBERS,
    ANALOGUE_PROGRESS,
    ANALOGUES,
    BIT_EMBEDDING,
    BITS,
    CONDITION_CLASSES,
    CONDITION_SLOTS,
    CONDITION_VECTOR,
    DEPTH_LISTED,
    FINGERPRINTS,
    INSTRUMENTS,
    MATCH_BAND_HEIGHT,
    MATCH_BAND_MZ,
    MATCH_CLASS,
    MATCH_HEIGHT,
    MATCH_MZ,
    MEMORY_OWNERS,
    MOLECULES,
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
    TOP_FORMULAS,
    WIDE_DIR,
    WIDE_EACH,
    WIDE_ENERGIES,
    WIDE_PEAKS,
    WORLDS,
    Cache,
    candidate_file,
    fingerprint_file,
    novo_files,
    pack_directory,
    referenced,
    spectral_file,
)
from enveda_casmi.crossencoder.wide_match import write_wide_match, write_wide_tokens
from enveda_casmi.crossencoder.worlds import (
    BANNED,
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
from enveda_casmi.inference.analogues import (
    AnalogueIndex,
    analogue_worlds,
    query_spectra,
)
from enveda_casmi.inference.retrieval import formula_masses
from enveda_casmi.provenance import MANIFEST
from enveda_casmi.training.runs import configure_process

SEED = 20261116
ANALOGUE_CHUNK = 256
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
OPTIONAL_ROOT_ARRAYS = (MATCH_BAND_MZ, MATCH_BAND_HEIGHT)
PACK_ARRAYS = (PROBABILITIES, PEAK_TOKENS, PEAK_COUNTS, TOP_FORMULAS)
LINKED_ROOT = (POOL_MASSES, STRUCTURES, FINGERPRINTS)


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


class PoolNames(Candidates):
    model_config = describe(
        "The pool-name step of `candidates` alone (CPU): decodes the SMILES and keys of "
        "the pool rows in both worlds' fingerprint lists that are not yet in the set's "
        "pool-names file, so the decoding can run while the de novo draws are still "
        "on the GPU; `candidates` then finds them cached"
    )

    def cli_cmd(self) -> None:
        self.prepared()


def listed_rows(path: Path, max_depth: int | None) -> pl.DataFrame:
    columns = ["molecule", "sid"]
    if max_depth is None:
        return pl.read_parquet(path, columns=columns)
    keep = (
        ((pl.col("fingerprint_rank") >= 0) & (pl.col("fingerprint_rank") < max_depth))
        | (pl.col("spectral_rank") >= 0)
        | (pl.col("novo_rank") >= 0)
        | pl.col("truth")
    )
    ranks = ["fingerprint_rank", "spectral_rank", "novo_rank", "truth"]
    if "deriv_rank" in pl.read_parquet_schema(path):
        keep = keep | (pl.col("deriv_rank") >= 0)
        ranks.append("deriv_rank")
    return pl.read_parquet(path, columns=columns + ranks).filter(keep).select(columns)


def store_keys(
    output: Path, packs: tuple[str, ...], max_depth: int | None = None
) -> tuple[pl.DataFrame, np.ndarray]:
    table = pl.read_parquet(output / STRUCTURES, columns=["key", "smiles"])
    candidates = [
        listed_rows(pack_directory(output, name) / candidate_file(world), max_depth)
        for name in packs
        for world in range(len(WORLDS))
    ]
    slots = np.load(output / CONDITION_SLOTS)
    return table, wanted_pairs(candidates, slots)


class Predicted(Common):
    model_config = describe(
        "GLACIER predicted peaks for the set's registry (GPU): for every candidate of "
        "the --packs candidate tables and every condition of its molecule (up to "
        "three of the query's (adduct, instrument class) pairs, GLACIER's ten "
        "adducts), the 16 strongest peaks at 20 and 40 eV of the fine-tuned "
        "ten-adduct weights, m/z as float32 and intensity relative to the maximum. "
        "Predictions live in --store, shared by every set and keyed by structure key "
        "(the registry's metric key) x condition class, so a set predicts only the "
        "pairs no set predicted before (chunks of 100,000 pairs, restartable; the "
        "store's model.json records the weights and refuses others); then the set's "
        "pairs are copied from the store into predicted/pair_rows.npy, "
        "predicted_mz.npy and predicted_height.npy, keyed by the set's registry"
    )

    packs: tuple[str, ...] = Field(description="Pack names whose candidates are read")
    max_depth: int | None = Field(
        default=None,
        description="Predict only the rows a list of this depth reads (fingerprint "
        "rank below it, every spectral, de novo, derivative and truth row); all rows "
        "when unset",
    )
    released: Path = Field(description="Released GLACIER best.ckpt")
    checkpoint: Path = Field(description="Fine-tuned GLACIER checkpoint")
    store: Path = Field(
        default=STORES / "glacier", description="Shared GLACIER predicted-peak store"
    )
    batch: int = Field(default=256, description="GLACIER batch")
    workers: int = Field(default=8, description="Featurization processes")
    device: str = Field(default="cuda", description="Torch device")
    shard: int = Field(default=0, ge=0, description="This process's share of pairs")
    shards: int = Field(
        default=1,
        gt=0,
        description="Processes splitting the pairs by structure key (two on one 3090 "
        "run 1.4x one, GLACIER being bound by its host side); with more than one, run "
        "once more with --shards 1 to assemble",
    )

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        device = torch.device(self.device)
        check_store(
            self.store,
            {
                "model": "glacier",
                "released": str(self.released.resolve()),
                "checkpoint": str(self.checkpoint.resolve()),
            },
        )
        table, pairs = store_keys(self.output, self.packs, self.max_depth)
        model = load_finetuned(self.checkpoint, self.released, device)
        added = predict_missing(
            self.store,
            table,
            pairs,
            glacier_predictor(model, self.batch, self.workers, device),
            "glacier",
            self.shard,
            self.shards,
        )
        if self.shards > 1:
            print(f"shard {self.shard}: {added} predicted", flush=True)
            return
        kept = assemble(self.store, predicted_folder(self.output), table["key"])
        print(
            f"{len(pairs)} pairs wanted, {added} predicted, {kept} in the set",
            flush=True,
        )


class WidePredicted(Common):
    model_config = describe(
        "Wide GLACIER predicted peaks for the set's registry (GPU): the predicted "
        "stage's pairs and weights, but the 100 strongest peaks at each of 20, 40 and "
        "60 eV (300 a pair, each energy's heights relative to its own maximum), for "
        "match statistics beside the 32 peak tokens. Shared --store keyed by structure "
        "key x condition class (chunks of 100,000 pairs, restartable, shardable, "
        "model.json checked), then copied into the set's predicted-wide/"
    )

    packs: tuple[str, ...] = Field(description="Pack names whose candidates are read")
    released: Path = Field(description="Released GLACIER best.ckpt")
    checkpoint: Path = Field(description="Fine-tuned GLACIER checkpoint")
    store: Path = Field(description="Shared wide GLACIER predicted-peak store")
    batch: int = Field(default=128, description="GLACIER batch")
    workers: int = Field(default=8, description="Featurization processes")
    device: str = Field(default="cuda", description="Torch device")
    shard: int = Field(default=0, ge=0, description="This process's share of pairs")
    shards: int = Field(
        default=1,
        gt=0,
        description="Processes splitting the pairs by structure key; with more than "
        "one, run once more with --shards 1 to assemble",
    )

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        device = torch.device(self.device)
        check_store(
            self.store,
            {
                "model": "glacier",
                "released": str(self.released.resolve()),
                "checkpoint": str(self.checkpoint.resolve()),
                "energies": list(WIDE_ENERGIES),
                "peaks": WIDE_EACH,
            },
        )
        table, pairs = store_keys(self.output, self.packs)
        model = load_finetuned(self.checkpoint, self.released, device)
        added = predict_missing(
            self.store,
            table,
            pairs,
            glacier_predictor(model, self.batch, self.workers, device),
            "glacier-wide",
            self.shard,
            self.shards,
            WIDE_ENERGIES,
            WIDE_EACH,
        )
        if self.shards > 1:
            print(f"shard {self.shard}: {added} predicted", flush=True)
            return
        kept = assemble(self.store, self.output / WIDE_DIR, table["key"], WIDE_PEAKS)
        print(
            f"{len(pairs)} pairs wanted, {added} predicted, {kept} in the set",
            flush=True,
        )


class IcebergPredicted(Common):
    model_config = describe(
        "ICEBERG predicted peaks for the set's registry (GPU), in the GLACIER store's "
        "layout and pairs (every candidate of the --packs tables x its molecule's "
        "condition classes, the 16 strongest peaks at 20 and 40 eV) through the "
        "plain-torch port and --weights, into the shared --store (keyed by structure "
        "key x condition class, only missing pairs predicted, chunks of 100,000 "
        "pairs, restartable, model.json checked), then copied into the set's "
        "predicted-iceberg/"
    )

    packs: tuple[str, ...] = Field(description="Pack names whose candidates are read")
    weights: Path = Field(description="iceberg.pt of the port")
    store: Path = Field(
        default=STORES / "iceberg", description="Shared ICEBERG predicted-peak store"
    )
    batch: int = Field(default=32, description="Structures per ICEBERG forward pass")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        from enveda_casmi.iceberg.model import Iceberg

        configure_process(self.threads)
        check_store(
            self.store, {"model": "iceberg", "weights": str(self.weights.resolve())}
        )
        table, pairs = store_keys(self.output, self.packs)
        model = Iceberg.load(self.weights, torch.device(self.device))
        added = predict_missing(
            self.store,
            table,
            pairs,
            iceberg_predictor(model, self.batch),
            "iceberg",
        )
        kept = assemble(
            self.store, predicted_folder(self.output, "iceberg"), table["key"]
        )
        print(
            f"{len(pairs)} pairs wanted, {added} predicted, {kept} in the set",
            flush=True,
        )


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
        table = pl.read_parquet(self.output / STRUCTURES, columns=["labelled"])
        candidates = [
            pl.read_parquet(
                pack_directory(self.output, name) / candidate_file(world),
                columns=["molecule", "sid"],
            )
            for name in self.packs
            for world in range(len(WORLDS))
        ]
        slots = np.load(self.output / CONDITION_SLOTS)
        wanted = wanted_pairs(candidates, slots)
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
        split = next(
            (
                name
                for name in ("heldout", "multiplex", "validation")
                if (molecules["split"] == name).any()
            ),
            str(molecules["split"][0]) if molecules.height else None,
        )
        if split is not None:
            cache = Cache(
                self.output,
                pack_directory(self.output, self.packs[0]),
                DEPTH_LISTED,
                reference_peaks=True,
            )
            if any(len(cache.eligible(world, cache.split(split))) for world in (0, 1)):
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
        "and the registry, pool names and pool masses hard-linked so `candidates` keeps "
        "the source's structure ids (`predicted` reads the shared store, so only "
        "missing pairs are predicted). Then run candidates, predicted and references "
        "on the output"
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
        for name in OPTIONAL_ROOT_ARRAYS:
            parts = [self.source / name, self.rows / name]
            if all(path.exists() for path in parts):
                concatenated(self.output / name, parts)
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


class Priors(BaseModel):
    model_config = describe(
        "Extra candidate priors of a set, which every ranker reads (CPU): "
        "priors/structures.parquet (per structure key, the trimmed depositor classes "
        "and the adduct model's fingerprint logits) and priors/molecules.parquet (per "
        "molecule, the observed test adducts as a bit mask, spectra per polarity and "
        "the model's context logits), from fit_adduct_prior.py's folder"
    )

    output: Path = Field(description="Set directory after `candidates`")
    source: Path = Field(
        default=Path("outputs/experiments/one-model-ranker/priors"),
        description="Folder with depositors.parquet and adducts.npz",
    )

    def cli_cmd(self) -> None:
        write_set_priors(self.output, self.source)


class BankPeaksBuild(BaseModel):
    model_config = describe(
        "Build a compact structure-grouped raw-peak store (bank_peaks/) with "
        "entropy-cleaned, m/z-sorted peaks for direct library matching: from the "
        "joint export's bank and spectra cache by default, or from a build_bank_extra "
        "folder when --extra is passed"
    )

    output: Path = Field(description="Folder to write bank_peaks/ into")
    joint: Path | None = Field(
        default=None, description="Folder of scripts.pipeline.export_joint"
    )
    extra: Path | None = Field(
        default=None, description="Folder of scripts.tools.build_bank_extra"
    )
    config: Path = Field(
        default=LOCAL_CONFIG, description="Resolved config with local data paths"
    )

    def cli_cmd(self) -> None:
        if self.extra is not None:
            built = json.loads((self.extra / MANIFEST).read_text())
            build_extra_bank_peaks(
                self.extra,
                self.output,
                built["structure_offset"] + built["new_structures"],
            )
            return
        if self.joint is None:
            raise ValueError("pass --joint or --extra")
        local = load_config(self.config)
        owners = np.load(self.joint / MEMORY_OWNERS)
        structures = len(
            np.load(local.structures_dir / LABELLED_FINGERPRINTS, mmap_mode="r")
        )
        build_bank_peaks(self.output, local, owners, structures)


class LibraryMatch(Packed):
    model_config = describe(
        "Direct raw peak-to-peak spectral entropy matching for every labelled "
        "candidate of a pack's candidate lists against all allowed bank spectra "
        "(respecting banned.npz): writes <pack>/library-match.parquet (molecule, "
        "sid, direct, same_adduct, shifted, query_mean, matched_peaks)"
    )

    bank_peaks: Path = Field(
        description="Folder holding bank_peaks/ from build_crossencoder_caches.py bank-peaks"
    )
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        device = torch.device(self.device if torch.cuda.is_available() else "cpu")
        write_library_match(
            self.output,
            self.folder(),
            self.bank_peaks,
            load_config(self.config),
            device,
            extra_peaks_path=self.bank_extra,
        )


class WideMatch(Packed):
    model_config = describe(
        "Wide GLACIER match statistics of every candidate of a pack's three candidate "
        "files (CPU) from the set's predicted-wide/ store: the glacier_ood gate's "
        "statistics on the merged sqrt spectrum and each energy's entropy per "
        "condition, as the mean and the maximum over the molecule's conditions; writes "
        "<pack>/wide-match.parquet (molecule, sid, wide_0..wide_15)"
    )

    workers: int = Field(default=16, description="Processes")

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        print(write_wide_match(self.output, self.folder(), self.workers))


class WideTokens(Common):
    model_config = describe(
        "GLACIER peak tokens from the set's predicted-wide/ store (CPU): the 16 "
        "strongest peaks at each of 20, 40 and 60 eV (48 a pair, same pair_rows), "
        "written to predicted-wide-tokens/ for the ranker's --wide-tokens"
    )

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        print(write_wide_tokens(self.output), flush=True)


class AnalogueMatch(Packed):
    model_config = describe(
        "Strictly cross-mass (0.05..200 Da) raw peak-to-peak spectral entropy analogue "
        "propagation over bank_peaks (1 rep per structure and polarity): writes "
        "<pack>/analogue-match.parquet (molecule, sid, ap3_for, ap6_for, ap1_for, "
        "best_tan_for, wmean_tan_for, top1_tan_for, chem_ap3_for, chem_sim_for)"
    )

    bank_peaks: Path = Field(
        description="Folder holding bank_peaks/ from build_crossencoder_caches.py bank-peaks"
    )
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        device = torch.device(self.device if torch.cuda.is_available() else "cpu")
        write_analogue_match(
            self.output,
            self.folder(),
            self.bank_peaks,
            load_config(self.config),
            device,
            extra_peaks_path=self.bank_extra,
        )


class Derivatives(Packed):
    model_config = describe(
        "1-step biosynthetic derivative candidates (CPU): matches each query's neutral "
        "mass against train union COCONUT parents shifted by 32 exact biosynthetic "
        "mass deltas (49 terminal-H guarded transforms), shortlists parents with "
        "fingerprint cosine >= 0.55 (top 40), runs SMARTS derivation and ranks top 20 "
        "by Bernoulli score; writes derivatives-{class1,masked}-<split>.parquet"
    )

    pool: Path = Field(
        default=Path("data/prepared/pretraining-v1.1-da70167cce11"),
        description="Structure pool",
    )
    retrieval_dir: Path = Field(
        default=Path("data/prepared/retrieval-v1-62af54aa18f0"),
        description="Retrieval cache",
    )
    member_names: Path | None = Field(
        default=None,
        description="Stored member names (build_member_names.py) for fast parent SMILES",
    )
    workers: int = Field(default=16, description="CPU worker processes")
    split: str = Field(default="all", description="Output split suffix")
    exclude_holdout_noncoc: bool = Field(
        default=True,
        description="Exclude non-COCONUT holdout keys from labelled parents (fold0 leak guard)",
    )

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        write_derivatives(
            self.output,
            self.folder(),
            load_config(self.config),
            self.pool,
            self.retrieval_dir,
            self.member_names,
            self.workers,
            worlds=(0, 1),
            split=self.split,
            exclude_holdout_noncoc=self.exclude_holdout_noncoc,
        )


class CachesCLI(CLISettings):
    model_config = describe(
        "Cross-encoder caches of a set, split by what they depend on: `set` and "
        "`predicted` are keyed by molecule and structure and survive a joint swap; "
        "`encode`, `pool`, `analogues`, `derivatives`, `candidates`, `library-match` and `analogue-match` build a joint pack (run sample_crossencoder_novo.py "
        "for its de novo draws between `encode` and `candidates`). Run order after "
        "build_crossencoder_lists.py: set, encode, pool, analogues (arm D), novo draws, derivatives, candidates, library-match, analogue-match, priors, predicted, iceberg-predicted, references; wide-match after wide-predicted"
    )

    set: CliSubCommand[SetCaches] = command(SetCaches)
    encode: CliSubCommand[Encode] = command(Encode)
    pool: CliSubCommand[Pool] = command(Pool)
    analogues: CliSubCommand[Analogues] = command(Analogues)
    derivatives: CliSubCommand[Derivatives] = command(Derivatives)
    names: CliSubCommand[PoolNames] = command(PoolNames)
    candidates: CliSubCommand[Candidates] = command(Candidates)
    library_match: CliSubCommand[LibraryMatch] = command(LibraryMatch)
    analogue_match: CliSubCommand[AnalogueMatch] = command(AnalogueMatch)
    wide_match: CliSubCommand[WideMatch] = command(WideMatch)
    bank_peaks: CliSubCommand[BankPeaksBuild] = command(BankPeaksBuild)
    predicted: CliSubCommand[Predicted] = command(Predicted)
    wide_predicted: CliSubCommand[WidePredicted] = command(WidePredicted)
    wide_tokens: CliSubCommand[WideTokens] = command(WideTokens)
    iceberg_predicted: CliSubCommand[IcebergPredicted] = command(IcebergPredicted)
    references: CliSubCommand[References] = command(References)
    bank_references: CliSubCommand[BankReferences] = command(BankReferences)
    merge: CliSubCommand[Merge] = command(Merge)
    priors: CliSubCommand[Priors] = command(Priors)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


__all__ = [
    "AnalogueMatch",
    "Analogues",
    "BankPeaksBuild",
    "BankReferences",
    "CachesCLI",
    "Candidates",
    "Common",
    "Derivatives",
    "Encode",
    "IcebergPredicted",
    "LibraryMatch",
    "Merge",
    "Packed",
    "Pool",
    "PoolNames",
    "Predicted",
    "Priors",
    "References",
    "SetCaches",
    "WideMatch",
    "WidePredicted",
    "WideTokens",
    "drawn",
    "store_keys",
]

if __name__ == "__main__":
    CliApp.run(CachesCLI)
