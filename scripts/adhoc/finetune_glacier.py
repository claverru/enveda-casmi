import json
import math
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS, TEST_ADDUCT_IDS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import ATOM_OFFSETS, SIDE_STRUCTURES
from enveda_casmi.evaluation.glacier_ood import PACK, GlacierOODEvaluator
from enveda_casmi.glacier.joint_training import (
    BOUNDARIES,
    FRAG_WEIGHT,
    MAGMA_DECAY,
    MAGMA_DECAY_STEPS,
    MAGMA_WARMUP,
    MASK_BYTES,
    SPECTRUM_BOUNDARIES,
    MagmaCache,
    fragment_loss,
    node_ranking,
    peak_shifts,
    slot_states,
    unpacked,
)
from enveda_casmi.glacier.model import NEGATIVE, safe_features
from enveda_casmi.glacier.training import (
    conditioned_collate,
    cosine_loss,
    instrument_class,
    load_finetuned,
    prepared,
)
from enveda_casmi.training.lightning import (
    multiplex_rows,
    natural_product_structures,
    role_rows,
)
from enveda_casmi.training.splits import fold_roles

MISSING_ENERGY = -1.0
SIDE_INSTRUMENT = "Orbitrap"
FRAGMENT_MODULES = ("fragment_decoder", "frag_card_mapper", "formula_mapper")
BAND_WIDTH = 10.0
TOP_BAND = 8
CHUNK_BATCHES = 64
PATIENCE = 2
CLIP = 5.0
DECIDING = "ood/strict/glacier_score"
READS = "reads.jsonl"
COPY_SEED_STEP = 10007


class FinetuneCLI(CLISettings):
    model_config = describe(
        "Fine-tunes the released GLACIER weights on our labelled spectra through the "
        "project port: the role table's training rows of the spectra cache with a test adduct, "
        "every library, both polarities, timsTOF rows as QTOF, plus the fold's "
        "isomer-free Multiplex rows with a test adduct (instrument Orbitrap), at most "
        "--per-group spectra per structure x adduct x 10 eV energy band per pass "
        "(a missing energy, coded -1, is its own band and enters as NaN); the "
        "role table keeps the fold's hold-out out by structure, metric key and raw "
        "InChIKey first block, the only rows left out. "
        "End-to-end cosine "
        "intensity loss (breakpoints under no_grad); the fragment decoder, card and "
        "formula mappers stay frozen in eval unless --magma-cache, which trains them in "
        "train mode with ms-pred's Hungarian fragment loss x .1 x .9^((step - 2500) // 2500) "
        "(ms-pred's schedule, no floor) on the MAGMa boundary "
        "targets of rows with a tree, a missing energy entering as NaN as in the "
        "intensity loss (featurised from the tree's SMILES, "
        "whose atom order the targets index; other rows train on the intensity loss "
        "only), in their own AdamW group at --fragment-learning-rate decayed by the same "
        "schedule (AdamW renormalises the loss weight away for these modules), the intensity loss "
        "reading an eval-mode fragment pass, the embedder table frozen and gradients "
        "clipped at 5; cooldowns from such "
        "a run keep the decoder frozen in eval and carry the Adam moments of the "
        "trained subset. "
        "AdamW, linear warm-up over --warmup steps then the constant --learning-rate, "
        "bf16 autocast. A full checkpoint (weights and Adam state) every --read-every "
        "passes, each read in-process by evaluation/glacier_ood.py on the external "
        "OOD suites (ood/strict/glacier_score decides; the all-molecule read is reported beside it) and appended to reads.jsonl; from "
        "--min-passes on, the run stops once two reads in a row fall below the best, "
        "or at --passes. --resume continues the constant run from a full "
        "checkpoint; --cooldown-from branches a linear decay to zero over "
        "--cooldown-passes into cooldown/<checkpoint>-<passes>/, continuing the same "
        "batch plan, then reads final.ckpt. "
        "With --decoys (mine_glacier_decoys.py), the isomer-contrastive mode: only "
        "structures with mined decoys, each spectrum predicted for its truth and "
        "--candidates decoys drawn from the structure's list under the spectrum's "
        "condition, listwise softmax cross-entropy over the binned cosine "
        "similarities / --temperature with the truth as the positive, plus "
        "--anchor x the truth's cosine loss. Writes held_out.parquet, data.json, "
        "metrics/, checkpoints/step-<N>.ckpt and reads.jsonl to --output"
    )

    config: Path = Field(description="Experiment YAML file")
    released: Path = Field(description="Released GLACIER best.ckpt")
    output: Path = Field(description="Run directory to write")
    passes: float = Field(default=4.0, description="Longest constant run, in passes")
    read_every: float = Field(default=0.5, description="Passes between checkpoints")
    batch_size: int = Field(default=32, description="Spectra per step")
    learning_rate: float = Field(default=1e-4, description="Peak learning rate")
    fragment_learning_rate: float = Field(
        default=1e-4,
        description="Peak learning rate of the fragment decoder, card and formula "
        "mappers under --magma-cache",
    )
    warmup: int = Field(default=1000, description="Linear warm-up steps")
    weight_decay: float = Field(default=0.0, description="AdamW weight decay")
    frozen: list[str] = Field(
        default=[],
        description="Model submodules kept at their loaded weights besides the fragment "
        "decoder, e.g. root_module (the graph encoder)",
    )
    released_decay: float = Field(
        default=0.0,
        description="Decoupled decay toward the released weights: after each step, "
        "every trained weight moves lr x this x (weight - released weight)",
    )
    per_group: int = Field(
        default=4, description="Spectra per structure x adduct x energy band a pass"
    )
    per_structure: int | None = Field(
        default=None,
        description="At most this many of a structure's capped spectra a pass, drawn anew "
        "each pass",
    )
    workers: int = Field(default=12, description="Loader workers")
    seed: int = Field(default=20261101, description="Seed")
    resume: Path | None = Field(
        default=None, description="Full checkpoint of this run to continue from"
    )
    cooldown_from: Path | None = Field(
        default=None, description="Full checkpoint of this run to cool down from"
    )
    cooldown_passes: float = Field(
        default=0.1, description="Length of the linear decay to zero, in passes"
    )
    read_pack: str = Field(
        default=PACK, description="Candidate pack of the OOD suites read"
    )
    read_batch: int = Field(default=64, description="Prediction batch of the read")
    min_passes: float = Field(
        default=1.0, description="Passes before the stop rule may fire"
    )
    fold: int = Field(
        default=0,
        ge=0,
        description="Validation fold held out (0..fold_count-1)",
    )
    np_weight: float = Field(
        default=1.0,
        gt=0,
        description="Per-pass sampling weight on COCONUT / natural-product structures",
    )
    e180_weight: float = Field(
        default=1.0,
        gt=0,
        description="Per-pass sampling weight on non-NP enveda-180 structures",
    )
    decoys: Path | None = Field(
        default=None,
        description="decoys.parquet of mine_glacier_decoys.py; the contrastive mode",
    )
    candidates: int = Field(
        default=7, description="Decoys drawn per spectrum in the contrastive mode"
    )
    temperature: float = Field(
        default=0.05, description="Temperature on the cosine similarities"
    )
    anchor: float = Field(
        default=1.0, description="Weight of the truth's cosine loss, contrastive mode"
    )
    magma_cache: Path | None = Field(
        default=None,
        description="build_glacier_magma_cache.py folder; trains the fragment decoder",
    )
    device: str = Field(default="gpu", description="Lightning accelerator")
    precision: str = Field(default="bf16-mixed", description="Lightning precision")

    def cli_cmd(self) -> None:
        run(self)


def held_out_set(config, fold: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    train, _, held = role_rows(config, fold=fold)
    held = held.select(
        pl.col("structure").cast(pl.Int64), "metric_key", source=pl.lit("hold-out")
    )
    return train, held


def training_rows(cli: FinetuneCLI, config) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    train, held = held_out_set(config, cli.fold)
    raw = pl.read_parquet(config.raw_dir / "train.parquet", columns=["instrument_type"])
    rows = train.filter(pl.col("adduct_id").is_in(TEST_ADDUCT_IDS)).with_columns(
        pl.col("structure").cast(pl.Int64)
    )
    instruments = raw["instrument_type"].gather(rows["row"]).to_list()
    rows = rows.with_columns(
        instrument=pl.Series(
            [
                instrument_class(text, flag > 0)
                for text, flag in zip(instruments, rows["timstof"].to_list())
            ]
        )
    )
    side = side_rows(config, cli.fold)
    columns = ["row", "structure", "normalized_smiles", "adduct_id", "energy"]
    columns += ["ingest_lib", "instrument"]
    rows = pl.concat(
        [rows.select(columns), side.select(columns)], how="vertical_relaxed"
    )
    unique = rows.select("structure", "normalized_smiles").unique("structure")
    with multiprocessing.get_context("fork").Pool(cli.workers) as pool:
        found = list(
            tqdm(
                pool.imap(
                    prepared, unique["normalized_smiles"].to_list(), chunksize=256
                ),
                total=unique.height,
                desc="structures",
            )
        )
    unique = unique.with_columns(
        smiles=pl.Series([item[0] for item in found], dtype=pl.String),
        atoms=pl.Series([item[1] for item in found], dtype=pl.Int32),
    ).filter(pl.col("smiles").is_not_null())
    rows = rows.join(unique.select("structure", "smiles", "atoms"), on="structure")
    rows = rows.with_columns(
        adduct=pl.col("adduct_id").replace_strict(
            dict(enumerate(ADDUCTS)), return_dtype=pl.String
        ),
        energy=pl.when(pl.col("energy") == MISSING_ENERGY)
        .then(None)
        .otherwise(pl.col("energy")),
    ).with_columns(
        band=pl.when(pl.col("energy").is_null())
        .then(-1)
        .otherwise((pl.col("energy") / BAND_WIDTH).floor().clip(0, TOP_BAND))
        .cast(pl.Int32)
    )
    np_ids = natural_product_structures(config).cast(pl.Int64).implode()
    rows = rows.with_columns(is_np=pl.col("structure").is_in(np_ids))
    rows = rows.select(
        "row",
        "structure",
        "smiles",
        "atoms",
        "adduct",
        "energy",
        "band",
        "instrument",
        "ingest_lib",
        "is_np",
    ).sort("row")
    stats = {
        "fold": cli.fold,
        "multiplex_rows": rows.filter(pl.col("ingest_lib") == "multiplex").height,
        "multiplex_structures": rows.filter(pl.col("ingest_lib") == "multiplex")[
            "structure"
        ].n_unique(),
    }
    return rows, held, stats


def side_rows(config, fold: int) -> pl.DataFrame:
    labelled = len(np.load(config.structures_dir / ATOM_OFFSETS, mmap_mode="r")) - 1
    names = pl.concat(
        [
            pl.read_parquet(config.structures_dir / "labels.parquet").select(
                pl.col("structure").cast(pl.Int64), "normalized_smiles"
            ),
            pl.read_parquet(
                config.multiplex_dir / SIDE_STRUCTURES / "labels.parquet"
            ).select(
                (pl.col("structure").cast(pl.Int64) + labelled), "normalized_smiles"
            ),
        ]
    ).unique("structure")
    return (
        multiplex_rows(config, certain_only=True, fold=fold)
        .filter(pl.col("adduct_id").is_in(TEST_ADDUCT_IDS))
        .with_columns(pl.col("structure").cast(pl.Int64))
        .join(names, on="structure")
        .with_columns(instrument=pl.lit(SIDE_INSTRUMENT))
    )


def with_magma(
    rows: pl.DataFrame, cache: MagmaCache, workers: int
) -> tuple[pl.DataFrame, dict]:
    labels = cache.spectra.select(
        "row", "graph", "boundary_start", "boundary_count", tree_atoms="atoms"
    ).join(
        cache.graphs.select(
            "graph", tree_smiles="smiles", graph_boundary="boundary_start"
        ),
        on="graph",
    )
    rows = rows.join(labels, on="row", how="left", maintain_order="left")
    trees = rows["tree_smiles"].drop_nulls().unique()
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        redrawn = list(
            tqdm(
                pool.imap(prepared, trees.to_list(), chunksize=256),
                total=trees.len(),
                desc="tree structures",
            )
        )
    rows = rows.join(
        pl.DataFrame(
            {"tree_smiles": trees, "tree_prepared": [item[0] for item in redrawn]},
            schema={"tree_smiles": pl.String, "tree_prepared": pl.String},
        ),
        on="tree_smiles",
        how="left",
        maintain_order="left",
    )
    found = pl.col("graph").is_not_null()
    matched = found & (pl.col("tree_prepared") == pl.col("smiles"))
    stats = {
        "magma_rows": rows.filter(matched).height,
        "magma_missing_rows": rows.filter(~found).height,
        "magma_redrawn_rows": rows.filter(found & ~matched.fill_null(False)).height,
        "magma_rows_per_adduct": dict(
            rows.filter(matched)
            .group_by("adduct")
            .len()
            .sort("len", descending=True)
            .iter_rows()
        ),
        "rows_per_adduct": dict(
            rows.group_by("adduct").len().sort("len", descending=True).iter_rows()
        ),
    }
    labelled = matched.fill_null(False)
    rows = rows.with_columns(
        labelled=labelled,
        smiles=pl.when(labelled).then("tree_smiles").otherwise("smiles"),
        boundary_start=pl.when(labelled).then("boundary_start").otherwise(0),
        boundary_count=pl.when(labelled).then("boundary_count").otherwise(0),
        graph_boundary=pl.when(labelled).then("graph_boundary").otherwise(0),
    ).drop("graph", "tree_atoms", "tree_smiles", "tree_prepared")
    return rows.sort("row"), stats


def labelled_rows_of(config, structures: pl.Series) -> np.ndarray:
    spectra = pl.read_parquet(
        config.spectra_dir / "spectra.parquet", columns=["row", "normalized_smiles"]
    )
    labels = pl.read_parquet(config.structures_dir / "labels.parquet")
    found = spectra.join(labels, on="normalized_smiles").filter(
        pl.col("structure").cast(pl.Int64).is_in(structures.implode())
    )
    return found["row"].to_numpy()


def capped(rows: pl.DataFrame, per_group: int, seed: int) -> pl.DataFrame:
    return rows.filter(
        pl.int_range(pl.len()).shuffle(seed=seed).over("structure", "adduct", "band")
        < per_group
    )


def drawn_rows(rows: pl.DataFrame, cli: FinetuneCLI, seed: int) -> pl.DataFrame:
    drawn = capped(rows, cli.per_group, seed)
    if cli.per_structure is None:
        return drawn
    return drawn.filter(
        pl.int_range(pl.len()).shuffle(seed=seed + 1).over("structure")
        < cli.per_structure
    )


def weighted_drawn_rows(
    rows: pl.DataFrame, cli: FinetuneCLI, seed: int
) -> pl.DataFrame:
    copies = math.ceil(max(1.0, cli.np_weight, cli.e180_weight))
    if copies == 1 and cli.np_weight == 1.0 and cli.e180_weight == 1.0:
        return drawn_rows(rows, cli, seed)
    structures = (
        rows.group_by("structure")
        .agg(
            is_np=pl.col("is_np").any(),
            e180_only=(pl.col("ingest_lib") == "enveda-180").all(),
        )
        .sort("structure")
    )
    weights = np.where(
        structures["is_np"].to_numpy(),
        cli.np_weight,
        np.where(structures["e180_only"].to_numpy(), cli.e180_weight, 1.0),
    )
    ids = structures["structure"].to_numpy()
    parts = []
    for copy_index in range(copies):
        copy_seed = seed + COPY_SEED_STEP * copy_index
        probs = np.clip(weights - copy_index, 0.0, 1.0)
        rng = np.random.default_rng(copy_seed)
        kept = ids[(probs >= 1.0) | (rng.random(len(ids)) < probs)]
        if not len(kept):
            continue
        part = rows.filter(pl.col("structure").is_in(pl.Series(kept).implode()))
        parts.append(drawn_rows(part, cli, copy_seed))
    return pl.concat(parts)


def pass_batches(rows: pl.DataFrame, cli: FinetuneCLI, seed: int) -> list[np.ndarray]:
    drawn = weighted_drawn_rows(rows, cli, seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(drawn.height)
    atoms = drawn["atoms"].to_numpy()[order]
    indices = drawn["index"].to_numpy()[order]
    chunk = cli.batch_size * CHUNK_BATCHES
    batches = []
    for start in range(0, len(order), chunk):
        part = indices[start : start + chunk][
            np.argsort(atoms[start : start + chunk], kind="stable")
        ]
        batches.extend(
            part[offset : offset + cli.batch_size]
            for offset in range(0, len(part), cli.batch_size)
            if len(part[offset : offset + cli.batch_size]) == cli.batch_size
        )
    return [batches[item] for item in rng.permutation(len(batches))]


def with_decoys(rows: pl.DataFrame, path: Path) -> tuple[pl.DataFrame, pl.Series]:
    decoys = (
        pl.read_parquet(path, columns=["structure", "rank", "smiles"])
        .join(rows.select("structure").unique(), on="structure")
        .sort("structure", "rank")
        .with_row_index("decoy")
    )
    lists = decoys.group_by("structure").agg(
        decoy_start=pl.col("decoy").min().cast(pl.Int64), decoy_count=pl.len()
    )
    return rows.join(lists, on="structure").sort("row"), decoys["smiles"]


class SpectraBatches(Dataset):
    def __init__(
        self,
        rows: pl.DataFrame,
        batches: list[np.ndarray],
        spectra: Path,
        side: Path,
        decoys: pl.Series | None,
        candidates: int,
        seed: int,
        magma: Path | None,
    ):
        self.batches = batches
        self.rows = rows["row"].to_numpy()
        self.smiles = rows["smiles"].to_list()
        self.adducts = rows["adduct"].to_list()
        self.instruments = rows["instrument"].to_list()
        self.energies = rows["energy"].fill_null(float("nan")).to_numpy()
        self.shifts = peak_shifts(rows["ingest_lib"], rows["adduct"])
        self.spectra = spectra
        self.side = side
        self.decoys = decoys
        self.candidates = candidates
        self.seed = seed
        if decoys is not None:
            self.decoy_starts = rows["decoy_start"].to_numpy()
            self.decoy_counts = rows["decoy_count"].to_numpy()
        self.mzs = None
        self.heights = None
        self.walk_steps = 0
        self.max_hops = 0
        self.magma = magma
        self.tables = None
        if magma is not None:
            self.labelled = rows["labelled"].to_numpy()
            self.boundary_starts = rows["boundary_start"].to_numpy()
            self.boundary_counts = rows["boundary_count"].to_numpy()
            self.graph_boundaries = rows["graph_boundary"].to_numpy()

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, index: int) -> dict:
        if self.mzs is None:
            self.mzs = [
                np.load(folder / "mzs.npy", mmap_mode="r")
                for folder in (self.spectra, self.side)
            ]
            self.heights = [
                np.load(folder / "intensities.npy", mmap_mode="r")
                for folder in (self.spectra, self.side)
            ]
        rng = np.random.default_rng((self.seed, index))
        items, kept, groups = [], [], []
        for position in self.batches[index]:
            features = safe_features(
                self.smiles[position], self.walk_steps, self.max_hops
            )
            if features is None:
                continue
            spectrum = len(kept)
            items.append(features)
            kept.append(position)
            groups.append(spectrum)
            if self.decoys is None:
                continue
            start, count = self.decoy_starts[position], self.decoy_counts[position]
            for pick in rng.choice(count, min(count, self.candidates), replace=False):
                decoy = safe_features(
                    self.decoys[int(start + pick)], self.walk_steps, self.max_hops
                )
                if decoy is not None:
                    items.append(decoy)
                    groups.append(spectrum)
        owners = [kept[group] for group in groups]
        rows = self.rows[kept]
        labelled = len(self.mzs[0])
        mzs = np.empty((len(rows), self.mzs[0].shape[1]), dtype=np.float32)
        heights = np.empty_like(mzs)
        for source, chosen in enumerate((rows < labelled, rows >= labelled)):
            places = np.flatnonzero(chosen)
            if not len(places):
                continue
            local = rows[places] - source * labelled
            order = np.argsort(local)
            mzs[places[order]] = self.mzs[source][local[order]]
            heights[places[order]] = self.heights[source][local[order]]
        mzs += self.shifts[kept][:, None] * (mzs > 0)
        batch = conditioned_collate(
            items,
            [float(self.energies[position]) for position in owners],
            [self.adducts[position] for position in owners],
            [self.instruments[position] for position in owners],
        )
        batch["target_mzs"] = torch.from_numpy(mzs)
        batch["target_heights"] = torch.from_numpy(heights)
        if self.decoys is not None:
            batch["groups"] = torch.tensor(groups, dtype=torch.long)
        if self.magma is not None:
            self.add_targets(batch, kept)
        return batch

    def add_targets(self, batch: dict, kept: list[int]) -> None:
        if self.tables is None:
            self.tables = {
                "boundaries": np.memmap(
                    self.magma / BOUNDARIES, dtype=np.uint8, mode="r"
                ).reshape(-1, MASK_BYTES),
                "spectrum_boundaries": np.memmap(
                    self.magma / SPECTRUM_BOUNDARIES, dtype=np.uint16, mode="r"
                ),
            }
        size = batch["adj_matrices"].shape[1]
        chosen = [
            place for place, position in enumerate(kept) if self.labelled[position]
        ]
        masks = []
        for place in chosen:
            position = kept[place]
            start = self.boundary_starts[position]
            ids = self.tables["spectrum_boundaries"][
                start : start + self.boundary_counts[position]
            ].astype(np.int64)
            masks.append(
                unpacked(
                    self.tables["boundaries"],
                    self.graph_boundaries[position] + ids,
                    size,
                )
            )
        targets = max((len(item) for item in masks), default=1)
        padded = np.zeros((len(masks), targets, size), dtype=bool)
        for place, item in enumerate(masks):
            padded[place, : len(item)] = item
        batch["labelled"] = torch.tensor(chosen, dtype=torch.long)
        batch["boundaries"] = torch.from_numpy(padded)
        batch["boundary_counts"] = torch.tensor([len(item) for item in masks])
        batch["target_counts"] = [len(item) for item in masks]


def frag_schedule(step: int) -> float:
    return MAGMA_DECAY ** (max(0, step - MAGMA_WARMUP) // MAGMA_DECAY_STEPS)


def fragment_parameters(model) -> set[int]:
    return {
        id(item)
        for name in FRAGMENT_MODULES
        for item in getattr(model, name).parameters()
    }


MAGMA_MARK = "embedder.int_to_feat_matrix"


def magma_run(cli: FinetuneCLI) -> bool:
    start = cli.resume or cli.cooldown_from
    if start is None:
        return cli.magma_cache is not None
    trained = torch.load(start, map_location="cpu", weights_only=False).get("trained")
    magma = trained is not None and MAGMA_MARK not in trained
    if cli.resume is not None and magma != (cli.magma_cache is not None):
        raise ValueError("--resume needs --magma-cache exactly for a magma checkpoint")
    return magma


class FinetuneModule(L.LightningModule):
    def __init__(self, cli: FinetuneCLI, cooldown_steps: int | None, magma: bool):
        super().__init__()
        self.cli = cli
        self.magma = magma
        self.offset = 0
        self.start = cli.resume or cli.cooldown_from
        self.cooldown_steps = cooldown_steps
        self.model = load_finetuned(self.start, cli.released, torch.device("cpu"))
        self.model.train().requires_grad_(True)
        self.fragments = magma and cli.cooldown_from is None
        decoder = (
            ()
            if self.fragments
            else tuple(getattr(self.model, name) for name in FRAGMENT_MODULES)
        )
        for module in (*decoder, *(getattr(self.model, name) for name in cli.frozen)):
            module.requires_grad_(False)
            module.eval()
        if magma:
            self.model.embedder.int_to_feat_matrix.requires_grad_(False)
        owned = fragment_parameters(self.model)
        named = [
            (name, item)
            for name, item in self.model.named_parameters()
            if item.requires_grad
        ]
        self.trained = [entry for entry in named if id(entry[1]) not in owned] + [
            entry for entry in named if id(entry[1]) in owned
        ]
        self.fragment_count = sum(id(item) in owned for _, item in named)
        if cli.released_decay <= 0:
            return
        released = load_finetuned(None, cli.released, torch.device("cpu")).state_dict()
        for place, (name, _) in enumerate(self.trained):
            self.register_buffer(
                f"released_{place}", released[name].clone(), persistent=False
            )

    def on_train_batch_end(self, outputs, batch, index) -> None:
        if outputs is None or self.cli.released_decay <= 0:
            return
        groups = self.trainer.optimizers[0].param_groups
        base_count = len(self.trained) - self.fragment_count
        spans = [(0, base_count, groups[0]["lr"])]
        if self.fragment_count and len(groups) > 1:
            spans.append((base_count, len(self.trained), groups[1]["lr"]))
        elif self.fragment_count:
            spans = [(0, len(self.trained), groups[0]["lr"])]
        with torch.no_grad():
            for start, stop, lr in spans:
                if start >= stop:
                    continue
                weights = [item for _, item in self.trained[start:stop]]
                anchors = [
                    getattr(self, f"released_{place}") for place in range(start, stop)
                ]
                torch._foreach_lerp_(weights, anchors, lr * self.cli.released_decay)

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.fragments:
            for name in FRAGMENT_MODULES:
                getattr(self.model, name).eval()
        for name in self.cli.frozen:
            getattr(self.model, name).eval()
        return self

    def on_train_epoch_start(self) -> None:
        self.train(True)

    def training_step(self, batch: dict, index: int):
        if self.fragments:
            return self.joint_step(batch)
        try:
            masses, values = self.model.spectra(batch)
        except ValueError:
            return None
        if "groups" in batch:
            return self.contrastive(masses, values, batch)
        loss = cosine_loss(
            masses, values, batch["target_mzs"], batch["target_heights"]
        ).mean()
        self.log("train/loss", loss, batch_size=len(batch["num_atoms"]))
        return loss

    def eval_fragments(self, root, nodes, batch: dict):
        decoder = self.model.fragment_decoder
        decoder.eval()
        try:
            return self.model.fragments(root.detach(), nodes.detach(), batch)
        finally:
            decoder.train()

    def joint_step(self, batch: dict):
        model = self.model
        labelled = batch["labelled"]
        try:
            root, nodes = model.embedding(batch)
            states, node_mask = slot_states(model, root, nodes, batch)
            with torch.autocast(nodes.device.type, enabled=False):
                flat = nodes.float()
                stacked = torch.stack(states)
                layers, size, width, _ = stacked.shape
                cards = list(model.frag_card_mapper(stacked).unbind(0))
                logits = torch.einsum("lbij,bkj->lbik", stacked, flat).masked_fill(
                    node_mask[None, :, None, :], NEGATIVE
                )
                ranked = list(
                    node_ranking(logits.reshape(layers * size, width, -1), model.tau)
                    .reshape(layers, size, width, flat.shape[1], -1)
                    .unbind(0)
                )
            fragments, counts, slots = self.eval_fragments(root, nodes, batch)
            masses, values = model.intensities(
                root, nodes, fragments, counts, slots, batch
            )
        except ValueError:
            return None
        with torch.autocast(nodes.device.type, enabled=False):
            frag = (
                fragment_loss(
                    [item[labelled] for item in ranked],
                    [item[labelled] for item in cards],
                    batch,
                )[0]
                if len(labelled)
                else flat.new_zeros(())
            )
        cosine = cosine_loss(
            masses, values, batch["target_mzs"], batch["target_heights"]
        ).mean()
        loss = cosine + FRAG_WEIGHT * frag_schedule(self.step) * frag
        size = len(batch["num_atoms"])
        self.log("train/loss", loss, batch_size=size)
        self.log("train/cosine", cosine, batch_size=size)
        self.log("train/frag", frag, batch_size=max(len(labelled), 1))
        return loss

    def contrastive(self, masses, values, batch: dict) -> torch.Tensor:
        groups = batch["groups"]
        similarity = 1 - cosine_loss(
            masses,
            values,
            batch["target_mzs"][groups],
            batch["target_heights"][groups],
        )
        first = torch.ones_like(groups, dtype=torch.bool)
        first[1:] = groups[1:] != groups[:-1]
        starts = torch.nonzero(first).squeeze(1)
        slots = torch.arange(len(groups), device=groups.device) - starts[groups]
        logits = torch.full(
            (len(starts), self.cli.candidates + 1),
            -torch.inf,
            device=similarity.device,
        )
        logits = logits.index_put((groups, slots), similarity / self.cli.temperature)
        targets = torch.zeros(len(starts), dtype=torch.long, device=groups.device)
        ranking = F.cross_entropy(logits, targets)
        anchor = (1 - similarity[first]).mean()
        loss = ranking + self.cli.anchor * anchor
        listed = torch.bincount(groups) > 1
        top = (logits.argmax(dim=1) == 0)[listed].float().mean()
        size = len(starts)
        self.log("train/loss", loss, batch_size=size)
        self.log("train/ranking", ranking, batch_size=size)
        self.log("train/anchor", anchor, batch_size=size)
        self.log("train/truth_top", top, batch_size=size)
        return loss

    def on_before_optimizer_step(self, optimizer) -> None:
        if self.magma:
            torch.nn.utils.clip_grad_norm_([item for _, item in self.trained], CLIP)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["absolute_step"] = self.step
        checkpoint["trained"] = [name for name, _ in self.trained]

    def carried(self, optimizer, state: dict, trained: list[str] | None) -> dict:
        excluded = (*self.cli.frozen, *(() if self.fragments else FRAGMENT_MODULES))
        saved = trained or [
            name
            for name, _ in self.model.named_parameters()
            if not any(name.startswith(f"{module}.") for module in excluded)
        ]
        flat = [place for group in state["param_groups"] for place in group["params"]]
        if len(saved) != len(flat):
            raise ValueError(
                "the checkpoint's optimizer matches no known parameter set"
            )
        places = {name: old for name, old in zip(saved, flat)}
        template = optimizer.state_dict()
        moments = {}
        for (name, _), new in zip(
            self.trained,
            [place for group in template["param_groups"] for place in group["params"]],
        ):
            old = places[name]
            if old in state["state"]:
                moments[new] = state["state"][old]
        return {"state": moments, "param_groups": template["param_groups"]}

    def configure_optimizers(self):
        base = [
            item for _, item in self.trained[: len(self.trained) - self.fragment_count]
        ]
        owned = [item for _, item in self.trained[len(base) :]]
        rates = [self.cli.learning_rate] + (
            [self.cli.fragment_learning_rate] if owned else []
        )
        groups = [{"params": base, "lr": rates[0]}] + (
            [{"params": owned, "lr": rates[1]}] if owned else []
        )
        optimizer = torch.optim.AdamW(
            groups,
            weight_decay=self.cli.weight_decay,
            fused=torch.cuda.is_available() and self.cli.device == "gpu",
        )
        if self.start is not None:
            saved = torch.load(self.start, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(
                self.carried(
                    optimizer, saved["optimizer_states"][0], saved.get("trained")
                )
            )
            for group, rate in zip(optimizer.param_groups, rates):
                group["lr"] = group["initial_lr"] = rate
        warmup, cooldown = self.cli.warmup, self.cooldown_steps

        def factor(step: int) -> float:
            if cooldown is not None:
                return max(0.0, 1.0 - step / cooldown)
            if self.offset + step < warmup:
                return (self.offset + step + 1) / warmup
            return 1.0

        def fragment_factor(step: int) -> float:
            return factor(step) * frag_schedule(self.offset + step)

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, [factor, fragment_factor][: len(groups)]
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


class Reads(Callback):
    def __init__(
        self,
        cli: FinetuneCLI,
        evaluator: GlacierOODEvaluator,
        folder: Path,
        every,
        total,
    ):
        self.cli = cli
        self.evaluator = evaluator
        self.folder = folder
        self.every = every
        self.total = total
        self.history = (
            [
                item[DECIDING]
                for item in map(json.loads, (folder / READS).read_text().splitlines())
                if 0 < item["step"] <= start_step(cli)
            ]
            if (folder / READS).exists() and cli.cooldown_from is None
            else []
        )

    def measure(self, module, step: int, name: str) -> dict:
        result = self.evaluator.evaluate(module.model, module.device)
        line = {
            "step": step,
            "passes": round(step / self.total, 3),
            "checkpoint": name,
            **result,
        }
        with (self.folder / READS).open("a") as handle:
            handle.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        return result

    def record(self, trainer, module, step: int, name: str) -> None:
        module.step = step
        trainer.save_checkpoint(self.folder / "checkpoints" / f"{name}.ckpt")
        self.history.append(self.measure(module, step, name)[DECIDING])

    def on_train_batch_end(self, trainer, module, outputs, batch, index) -> None:
        step = module.offset + index + 1
        module.step = step
        if self.every is None or step % self.every:
            return
        self.record(trainer, module, step, f"step-{step}")
        if step < self.cli.min_passes * self.total:
            return
        best = max(self.history)
        if len(self.history) > PATIENCE and all(
            item < best for item in self.history[-PATIENCE:]
        ):
            print(json.dumps({"stop": step, "best": best}), flush=True)
            trainer.should_stop = True


def start_step(cli: FinetuneCLI) -> int:
    start = cli.resume or cli.cooldown_from
    if start is None:
        return 0
    return torch.load(start, map_location="cpu", weights_only=False)["absolute_step"]


def run(cli: FinetuneCLI) -> None:
    if cli.resume is not None and cli.cooldown_from is not None:
        raise ValueError("--resume and --cooldown-from exclude each other")
    L.seed_everything(cli.seed, workers=True)
    config = load_config(cli.config)
    rows, held, stats = training_rows(cli, config)
    magma = magma_run(cli)
    if magma:
        if cli.decoys is not None:
            raise ValueError("--magma-cache and --decoys exclude each other")
        if cli.cooldown_from is None:
            rows, matched = with_magma(rows, MagmaCache(cli.magma_cache), cli.workers)
            stats |= matched
    decoys = None
    if cli.decoys is not None:
        stats["rows_before_decoys"] = rows.height
        rows, decoys = with_decoys(rows, cli.decoys)
        stats["decoys"] = len(decoys)
    rows = rows.with_row_index("index")
    first = weighted_drawn_rows(rows, cli, cli.seed)
    per_pass = first.height // cli.batch_size
    every = round(cli.read_every * per_pass)
    total = every * round(cli.passes / cli.read_every)
    offset = start_step(cli)
    cooldown_steps = (
        None if cli.cooldown_from is None else round(cli.cooldown_passes * per_pass)
    )
    end = total if cooldown_steps is None else offset + cooldown_steps
    batches = []
    draw = 0
    while len(batches) < end:
        batches.extend(pass_batches(rows, cli, cli.seed + draw))
        draw += 1
    batches = batches[offset:end]
    folder = cli.output
    if cli.cooldown_from is not None:
        folder = (
            cli.output / "cooldown" / f"{cli.cooldown_from.stem}-{cli.cooldown_passes}"
        )
    (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
    if offset == 0:
        held.write_parquet(cli.output / "held_out.parquet")
        np_rows = first.filter("is_np").height
        e180_rows = first.filter(
            ~pl.col("is_np") & (pl.col("ingest_lib") == "enveda-180")
        ).height
        other_rows = first.height - np_rows - e180_rows
        stats |= {
            "held_out_structures": held.height,
            "training_rows": rows.height,
            "training_structures": rows["structure"].n_unique(),
            "held_out_overlap": {
                "structure": rows.join(held, on="structure").height,
            },
            "capped_rows_per_pass": first.height,
            "effective_np_share": round(np_rows / max(first.height, 1), 4),
            "effective_e180_share": round(e180_rows / max(first.height, 1), 4),
            "effective_other_share": round(other_rows / max(first.height, 1), 4),
            "batches_per_pass": per_pass,
            "checkpoint_steps": every,
            "constant_steps": total,
            "capped_rows_per_adduct": dict(
                first.group_by("adduct").len().sort("len", descending=True).iter_rows()
            ),
            "capped_rows_per_instrument": dict(
                first.group_by("instrument")
                .len()
                .sort("len", descending=True)
                .iter_rows()
            ),
            "capped_rows_missing_energy": first.filter(
                pl.col("energy").is_null()
            ).height,
            "capped_rows_enveda_180": first.filter(
                pl.col("ingest_lib") == "enveda-180"
            ).height,
            "settings": cli.model_dump(mode="json"),
        }
        (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
        print(
            json.dumps(
                {key: value for key, value in stats.items() if key != "settings"},
                indent=2,
            ),
            flush=True,
        )
    print(json.dumps({"from_step": offset, "to_step": end}), flush=True)
    module = FinetuneModule(cli, cooldown_steps, magma)
    module.offset = offset
    module.step = offset
    evaluator = GlacierOODEvaluator(
        fold_roles(config, cli.fold),
        cli.read_pack,
        batch=cli.read_batch,
        workers=cli.workers,
    )
    reads = Reads(cli, evaluator, folder, None if cooldown_steps else every, per_pass)
    dataset = SpectraBatches(
        rows,
        batches,
        config.spectra_dir,
        config.multiplex_dir,
        decoys,
        cli.candidates,
        cli.seed,
        cli.magma_cache if cli.cooldown_from is None else None,
    )
    dataset.walk_steps, dataset.max_hops = (
        module.model.walk_steps,
        module.model.max_hops,
    )
    loader = DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=cli.workers,
        persistent_workers=cli.workers > 0,
        prefetch_factor=4 if cli.workers else None,
        pin_memory=cli.device == "gpu",
    )
    trainer = L.Trainer(
        accelerator=cli.device,
        devices=1,
        precision=cli.precision,
        max_epochs=1,
        logger=CSVLogger(folder, name="metrics", version=""),
        callbacks=[
            reads,
            LearningRateMonitor("step"),
            TQDMProgressBar(refresh_rate=50),
        ],
        log_every_n_steps=100,
        enable_model_summary=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
    )
    if offset == 0:
        module.to(torch.device("cuda" if cli.device == "gpu" else "cpu"))
        reads.measure(module, 0, "step-0")
    trainer.fit(module, loader)
    if cooldown_steps is not None:
        module.to(torch.device("cuda" if cli.device == "gpu" else "cpu"))
        reads.record(trainer, module, end, "final")


if __name__ == "__main__":
    CliApp.run(FinetuneCLI)
