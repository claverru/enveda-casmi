import json
import math
import multiprocessing
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS, TEST_ADDUCT_IDS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.glacier.model import safe_features
from enveda_casmi.glacier.training import (
    conditioned_collate,
    cosine_loss,
    instrument_class,
    load_finetuned,
    prepared,
)
from enveda_casmi.training.lightning import fold_rows

MISSING_ENERGY = -1.0
BAND_WIDTH = 10.0
TOP_BAND = 8
CHUNK_BATCHES = 64


class FinetuneCLI(CLISettings):
    model_config = describe(
        "Fine-tunes the released GLACIER weights on our labelled spectra through the "
        "project port: fold-0 training rows of the spectra cache with a test adduct, "
        "every library, both polarities, timsTOF rows as QTOF, at most "
        "--per-group spectra per structure x adduct x 10 eV energy band per pass "
        "(a missing energy, coded -1, is its own band and enters as NaN); the fold-0 "
        "validation structures and the --held-out molecules are excluded by "
        "structure, metric key and raw InChIKey first block. End-to-end cosine "
        "intensity loss only (breakpoints under no_grad, fragment decoder in eval), "
        "AdamW, linear warm-up then cosine to zero over --steps, bf16 autocast. "
        "With --decoys (mine_glacier_decoys.py), the isomer-contrastive mode: only "
        "structures with mined decoys, each spectrum predicted for its truth and "
        "--candidates decoys drawn from the structure's list under the spectrum's "
        "condition, listwise softmax cross-entropy over the binned cosine "
        "similarities / --temperature with the truth as the positive, plus "
        "--anchor x the truth's cosine loss. Writes held_out.parquet, data.json, "
        "metrics/, a weights-only checkpoint every --checkpoint-minutes, last.ckpt "
        "and final.ckpt to --output"
    )

    config: Path = Field(description="Experiment YAML file")
    released: Path = Field(description="Released GLACIER best.ckpt")
    held_out: Path = Field(
        description="molecules.parquet of probe-isomer-negatives-20k to exclude"
    )
    output: Path = Field(description="Run directory to write")
    steps: int = Field(default=72000, description="Optimizer steps")
    batch_size: int = Field(default=32, description="Spectra per step")
    learning_rate: float = Field(default=1e-4, description="Peak learning rate")
    warmup: int = Field(default=1000, description="Linear warm-up steps")
    weight_decay: float = Field(default=0.0, description="AdamW weight decay")
    per_group: int = Field(
        default=4, description="Spectra per structure x adduct x energy band a pass"
    )
    checkpoint_minutes: int = Field(default=30, description="Checkpoint interval")
    workers: int = Field(default=12, description="Loader workers")
    seed: int = Field(default=20261101, description="Seed")
    initial: Path | None = Field(
        default=None, description="Weights-only checkpoint of this script to start from"
    )
    start_step: int = Field(
        default=0,
        description="Steps of the batch plan and schedule already taken by --initial",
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
    device: str = Field(default="gpu", description="Lightning accelerator")
    precision: str = Field(default="bf16-mixed", description="Lightning precision")

    def cli_cmd(self) -> None:
        run(self)


def held_out_set(config, held_path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    train, _, validation = fold_rows(config, 0)
    structures = pl.read_parquet(
        config.structures_dir / "structures.parquet",
        columns=["structure", "metric_key"],
    ).with_columns(pl.col("structure").cast(pl.Int64))
    held = pl.concat(
        [
            validation.select(
                pl.col("structure").cast(pl.Int64), source=pl.lit("validation")
            ).unique("structure"),
            pl.read_parquet(held_path).select(
                pl.col("structure").cast(pl.Int64),
                source=pl.lit("probe-isomer-negatives-20k"),
            ),
        ]
    ).unique("structure", keep="first")
    held = held.join(structures, on="structure", how="left")
    return train, held


def training_rows(cli: FinetuneCLI, config) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    train, held = held_out_set(config, cli.held_out)
    raw = pl.read_parquet(
        config.raw_dir / "train.parquet", columns=["inchikey14", "instrument_type"]
    )
    rows = train.filter(pl.col("adduct_id").is_in(TEST_ADDUCT_IDS)).with_columns(
        pl.col("structure").cast(pl.Int64)
    )
    total = rows.height
    keys = pl.Series(raw["inchikey14"].gather(rows["row"]))
    instruments = raw["instrument_type"].gather(rows["row"]).to_list()
    rows = rows.with_columns(raw_key=keys)
    held_keys = set(held["metric_key"].drop_nulls().to_list())
    held_rows = labelled_rows_of(config, held["structure"])
    held_raw = set(raw["inchikey14"].gather(held_rows).drop_nulls().to_list())
    rows = rows.with_columns(
        instrument=pl.Series(
            [
                instrument_class(text, flag > 0)
                for text, flag in zip(instruments, rows["timstof"].to_list())
            ]
        )
    )
    rows = rows.filter(
        ~pl.col("structure").is_in(held["structure"].implode()),
        ~pl.col("metric_key").is_in(list(held_keys)),
        ~pl.col("raw_key").is_in(list(held_raw)),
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
    ).sort("row")
    stats = {"test_adduct_rows_before_exclusion": total}
    return rows, held, stats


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


def pass_batches(rows: pl.DataFrame, cli: FinetuneCLI, seed: int) -> list[np.ndarray]:
    drawn = capped(rows, cli.per_group, seed)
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
        decoys: pl.Series | None,
        candidates: int,
        seed: int,
    ):
        self.batches = batches
        self.rows = rows["row"].to_numpy()
        self.smiles = rows["smiles"].to_list()
        self.adducts = rows["adduct"].to_list()
        self.instruments = rows["instrument"].to_list()
        self.energies = rows["energy"].fill_null(float("nan")).to_numpy()
        self.spectra = spectra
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

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, index: int) -> dict:
        if self.mzs is None:
            self.mzs = np.load(self.spectra / "mzs.npy", mmap_mode="r")
            self.heights = np.load(self.spectra / "intensities.npy", mmap_mode="r")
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
        order = np.argsort(rows)
        mzs = np.empty((len(rows), self.mzs.shape[1]), dtype=np.float32)
        heights = np.empty_like(mzs)
        mzs[order] = self.mzs[rows[order]]
        heights[order] = self.heights[rows[order]]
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
        return batch


class FinetuneModule(L.LightningModule):
    def __init__(self, cli: FinetuneCLI):
        super().__init__()
        self.cli = cli
        self.model = load_finetuned(cli.initial, cli.released, torch.device("cpu"))
        self.model.train().requires_grad_(True)
        self.model.fragment_decoder.eval()
        for module in (
            self.model.fragment_decoder,
            self.model.frag_card_mapper,
            self.model.formula_mapper,
        ):
            module.requires_grad_(False)

    def on_train_epoch_start(self) -> None:
        self.model.fragment_decoder.eval()

    def training_step(self, batch: dict, index: int):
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

    def configure_optimizers(self):
        parameters = [item for item in self.model.parameters() if item.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters, lr=self.cli.learning_rate, weight_decay=self.cli.weight_decay
        )
        warmup, total = self.cli.warmup, self.cli.steps

        def factor(step: int) -> float:
            step += self.cli.start_step
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def run(cli: FinetuneCLI) -> None:
    L.seed_everything(cli.seed, workers=True)
    config = load_config(cli.config)
    rows, held, stats = training_rows(cli, config)
    decoys = None
    if cli.decoys is not None:
        stats["rows_before_decoys"] = rows.height
        rows, decoys = with_decoys(rows, cli.decoys)
        stats["decoys"] = len(decoys)
    rows = rows.with_row_index("index")
    first = capped(rows, cli.per_group, cli.seed)
    per_pass = first.height // cli.batch_size
    batches = []
    draw = 0
    while len(batches) < cli.steps:
        batches.extend(pass_batches(rows, cli, cli.seed + draw))
        draw += 1
    batches = batches[cli.start_step : cli.steps]
    cli.output.mkdir(parents=True, exist_ok=True)
    held.write_parquet(cli.output / "held_out.parquet")
    stats |= {
        "held_out_structures": held.height,
        "held_out_by_source": dict(held.group_by("source").len().iter_rows()),
        "training_rows": rows.height,
        "training_structures": rows["structure"].n_unique(),
        "capped_rows_per_pass": first.height,
        "batches_per_pass": per_pass,
        "steps": cli.steps,
        "passes": round(cli.steps / max(per_pass, 1), 3),
        "capped_rows_per_adduct": dict(
            first.group_by("adduct").len().sort("len", descending=True).iter_rows()
        ),
        "capped_rows_per_instrument": dict(
            first.group_by("instrument").len().sort("len", descending=True).iter_rows()
        ),
        "capped_rows_missing_energy": first.filter(pl.col("energy").is_null()).height,
        "capped_rows_enveda_180": first.filter(
            pl.col("ingest_lib") == "enveda-180"
        ).height,
        "settings": cli.model_dump(mode="json"),
    }
    (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
    print(
        json.dumps(
            {key: value for key, value in stats.items() if key != "settings"}, indent=2
        ),
        flush=True,
    )
    module = FinetuneModule(cli)
    dataset = SpectraBatches(
        rows, batches, config.spectra_dir, decoys, cli.candidates, cli.seed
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
    checkpoints = ModelCheckpoint(
        dirpath=cli.output / "checkpoints",
        filename="step-{step}",
        train_time_interval=timedelta(minutes=cli.checkpoint_minutes),
        save_top_k=-1,
        save_last=True,
        save_weights_only=True,
        auto_insert_metric_name=False,
    )
    trainer = L.Trainer(
        accelerator=cli.device,
        devices=1,
        precision=cli.precision,
        max_steps=cli.steps - cli.start_step,
        max_epochs=1,
        logger=CSVLogger(cli.output, name="metrics", version=""),
        callbacks=[checkpoints, LearningRateMonitor("step")],
        log_every_n_steps=100,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
    )
    trainer.fit(module, loader)
    trainer.save_checkpoint(
        cli.output / "checkpoints" / "final.ckpt", weights_only=True
    )


if __name__ == "__main__":
    CliApp.run(FinetuneCLI)
