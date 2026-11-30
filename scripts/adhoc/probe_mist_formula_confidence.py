import json
import multiprocessing
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from torch.utils.data import DataLoader
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS, FORMULA_ELEMENTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.dataset import (
    INTENSITIES,
    MZS,
    SIDE_STRUCTURES,
    MoleculeDataset,
    batch_to,
)
from enveda_casmi.data.spectra import mass_corrections
from enveda_casmi.formulas import formula_keys
from enveda_casmi.inference.generation import ranked_formulas
from enveda_casmi.mist.annotation import ADDUCTS as MIST_ADDUCTS
from enveda_casmi.mist.annotation import CANDIDATE_PEAKS, annotate, prepared_peaks
from enveda_casmi.mist.model import Mist
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modular.fingerprints import MoleculeSpectra, mist_fingerprints
from enveda_casmi.training.lightning import (
    LABELLED_SOURCE,
    role_rows,
    role_table,
    spare_row,
)
from enveda_casmi.training.pretraining import DECODER_PREFIXES
from enveda_casmi.training.runs import configure_process

sys.path.insert(0, str(Path(__file__).parent))

from build_joint_annotations import encoder_config

ENCODER_BATCH = 64
TOP_BITS = 64
RARE = ("F", "P", "S", "Cl", "Br", "I")
MASS_BINS = ((0, 300), (300, 500), (500, 10_000))
SCORES = (
    "confidence",
    "negative_entropy",
    "top64",
    "coverage_intensity",
    "coverage_peaks",
    "pool",
)
POOL = {}


class FormulaConfidenceCLI(CLISettings):
    model_config = describe(
        "Does MIST's own confidence pick the true formula? On the encoder screen's "
        "validation molecules (read fold, unseen by both teachers), each molecule "
        "gets the truth plus the encoder's best other formulas (Gaussian count head "
        "plus kNN votes, ranked_formulas, as build_joint_annotations.py) or, with "
        "--source pool, a uniform draw of 10 ppm formulas with a pool structure, "
        "each scored by the encoder head and by its pool structure count. MIST runs "
        "under each candidate (merged per molecule and adduct, as the joint), "
        "pooled over the molecule's spectra. Scores per candidate: mean |2p-1| over "
        "4,096 bits, negative mean binary entropy, mean of the top 64 bits, and the "
        "share of peak intensity (sqrt, as MIST) and of peaks the candidate "
        "annotates within 20 ppm. Reports how often each score ranks the truth "
        "first among the candidates, against chance and the encoder's own top-1, "
        "by rare-element presence, novelty and mass. Writes candidates.parquet and "
        "summary.json"
    )

    encoder: Path = Field(description="Encoder screen checkpoint")
    mist: Path = Field(description="finetune_mist.py checkpoint")
    output: Path = Field(description="Directory to write")
    candidates: int = Field(
        default=4, description="Formulas per molecule with --source encoder"
    )
    source: Literal["encoder", "pool"] = Field(
        default="encoder",
        description="Other candidates: the encoder's best others, or a uniform draw of "
        "up to --others 10 ppm formulas that have a pool structure",
    )
    others: int = Field(default=15, description="Drawn others with --source pool")
    pool_keys: Path = Field(
        default=Path("outputs/kaggle/glacier-rerank-v15/dataset/pool_keys.npy"),
        description="Formula key of every pool structure",
    )
    seed: int = Field(default=20261101, description="Seed of the pool draw")
    workers: int = Field(default=4, description="CPU processes")
    batch: int = Field(default=256, description="MIST prediction batch")
    device: str = Field(default="cuda", description="Torch device")
    threads: int = Field(default=4, description="Torch CPU threads")

    def cli_cmd(self) -> None:
        run(self)


def pool_counts(formulas: np.ndarray) -> np.ndarray:
    keys = formula_keys(formulas)
    known, counts = POOL["keys"], POOL["counts"]
    places = np.searchsorted(known, keys).clip(0, len(known) - 1)
    return np.where(known[places] == keys, counts[places], 0)


def ranked(task: tuple) -> tuple:
    mean, log_variance, mass, votes, truth, count, tolerance, source, others, seed = (
        task
    )
    formulas, scores = ranked_formulas(mean, log_variance, mass, tolerance, votes)
    same = (formulas == truth).all(axis=1)
    truth_score = scores[same][0] if same.any() else -np.inf
    if source == "encoder":
        drawn = np.flatnonzero(~same)[: count - 1]
    else:
        drawn = np.flatnonzero(~same & (pool_counts(formulas) > 0))
        drawn = np.random.default_rng(seed).choice(
            drawn, min(others, len(drawn)), replace=False
        )
    chosen = np.concatenate([truth[None], formulas[drawn]])
    chosen_scores = np.concatenate([[truth_score], scores[drawn]])
    place = int((chosen_scores[1:] >= truth_score).sum()) + 1 if same.any() else 0
    return chosen, chosen_scores, pool_counts(chosen), place


def shortlist(cli: FormulaConfidenceCLI, config, state, rows) -> pl.DataFrame:
    model = MoleculeModel(config)
    model.load_state_dict(
        {
            name.removeprefix("model."): value
            for name, value in state.items()
            if not name.removeprefix("model.").startswith(DECODER_PREFIXES)
        },
        strict=False,
    )
    model.encoder.memory.load_structures(config.structures_dir)
    model.encoder.memory.load_side(
        config.multiplex_dir / SIDE_STRUCTURES, spare_row(rows)
    )
    device = torch.device(cli.device)
    model.to(device).eval()
    dataset = MoleculeDataset(rows, config, training=False)
    _, first = np.unique(dataset.group_structures, return_index=True)
    loader = DataLoader(
        np.sort(first).tolist(),
        batch_size=ENCODER_BATCH,
        collate_fn=lambda groups: dataset.collate([dataset[group] for group in groups]),
        num_workers=cli.workers,
    )
    tasks, structures, masses = [], [], []
    tolerance = config.generation.mass_tolerance_ppm
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in tqdm(loader, desc="encoder", mininterval=10):
            groups = batch["groups"].numpy()
            truths = batch["formulas"].numpy().astype(np.int64)
            batch = batch_to(batch, device)
            tokens = model.encoder(batch)
            means, log_variances = model.predict_formula(tokens)
            means = means.float().cpu().numpy()
            log_variances = log_variances.float().cpu().numpy()
            neutral = batch["neutral_masses"].tolist()
            for index, group in enumerate(groups):
                structures.append(int(dataset.group_structures[group]))
                masses.append(neutral[index])
                tasks.append(
                    (
                        means[index],
                        log_variances[index],
                        neutral[index],
                        tokens.votes[index],
                        truths[index],
                        cli.candidates,
                        tolerance,
                        cli.source,
                        cli.others,
                        cli.seed + int(dataset.group_structures[group]),
                    )
                )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with multiprocessing.get_context("fork").Pool(cli.workers) as pool:
        found = list(
            tqdm(
                pool.imap(ranked, tasks, chunksize=64),
                total=len(tasks),
                desc="rank",
                mininterval=10,
            )
        )
    records = []
    for structure, mass, (chosen, chosen_scores, counts, place) in zip(
        structures, masses, found, strict=True
    ):
        for slot, (formula, score, pooled) in enumerate(
            zip(chosen, chosen_scores, counts, strict=True)
        ):
            records.append(
                {
                    "structure": structure,
                    "slot": slot,
                    "formula": np.asarray(formula, np.int16).tolist(),
                    "encoder_place": place,
                    "encoder_score": float(score),
                    "pool": int(pooled),
                    "neutral_mass": mass,
                }
            )
    return pl.DataFrame(records)


def spectra_of(config, rows: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    rows = (
        mass_corrections(rows)
        .with_columns(
            pl.col("structure").cast(pl.Int64),
            adduct=pl.col("adduct_id").replace_strict(
                dict(enumerate(ADDUCTS)), return_dtype=pl.String
            ),
        )
        .filter(pl.col("adduct").is_in(MIST_ADDUCTS))
        .sort("structure", "row")
    )
    index = rows["row"].to_numpy()
    mzs = np.load(config.spectra_dir / MZS, mmap_mode="r")[index]
    shifts = rows["peak_shift"].to_numpy()[:, None]
    arrays = {
        "mzs": mzs + shifts * (mzs > 0),
        "heights": np.load(config.spectra_dir / INTENSITIES, mmap_mode="r")[index],
        "counts": rows["count"].to_numpy().astype(np.int64),
        "precursors": (rows["precursor_mz"] + rows["precursor_shift"])
        .to_numpy()
        .astype(np.float64),
        "adducts": np.array([MIST_ADDUCTS.index(name) for name in rows["adduct"]]),
    }
    return rows, arrays


def mist_scores(
    cli, model: Mist, rows: pl.DataFrame, arrays: dict, candidates: pl.DataFrame
) -> pl.DataFrame:
    units = (
        rows.group_by("structure", "adduct")
        .agg(spectra=pl.len())
        .sort("structure", "adduct")
        .with_row_index("unit")
    )
    owners = rows.join(
        units, on=["structure", "adduct"], how="left", maintain_order="left"
    )["unit"]
    spectra = MoleculeSpectra(owners=owners.to_numpy().astype(np.int64), **arrays)
    unit_structures = units["structure"].to_numpy()
    molecules, unit_molecule = np.unique(unit_structures, return_inverse=True)
    weights = units["spectra"].to_numpy().astype(np.float32)
    row_molecule = np.searchsorted(molecules, rows["structure"].to_numpy())
    _, prepared = prepared_peaks(
        arrays["mzs"], arrays["heights"], arrays["counts"], arrays["precursors"]
    )
    totals = prepared.sum(axis=1)
    peaks = (prepared > 0).sum(axis=1)
    device = torch.device(cli.device)
    found = []
    for slot in tqdm(range(int(candidates["slot"].max()) + 1), desc="slots"):
        chosen = candidates.filter(pl.col("slot") == slot)
        table = dict(
            zip(chosen["structure"].to_list(), chosen["formula"].to_list(), strict=True)
        )
        lists = [
            SimpleNamespace(
                formulas=[np.asarray(table[int(s)], np.int16)]
                if int(s) in table
                else [],
                probabilities=[1.0] if int(s) in table else [],
            )
            for s in unit_structures
        ]
        bits = mist_fingerprints(model, spectra, lists, cli.batch, device)
        pooled = np.zeros((len(molecules), bits.shape[1]), np.float32)
        np.add.at(pooled, unit_molecule, bits * weights[:, None])
        pooled /= np.maximum(np.bincount(unit_molecule, weights), 1e-9)[:, None]
        p = pooled.clip(1e-6, 1 - 1e-6)
        entropy = -(p * np.log(p) + (1 - p) * np.log(1 - p)).mean(axis=1)
        keep = np.isin(rows["structure"].to_numpy(), list(table))
        formulas = np.zeros((len(rows), len(FORMULA_ELEMENTS)), np.int16)
        row_structures = rows["structure"].to_numpy()
        for position in np.flatnonzero(keep):
            formulas[position] = table[int(row_structures[position])]
        _, intensities = annotate(
            formulas[keep],
            arrays["adducts"][keep],
            arrays["mzs"][keep],
            arrays["heights"][keep],
            arrays["counts"][keep],
            arrays["precursors"][keep],
            CANDIDATE_PEAKS,
        )
        explained = intensities[:, 1:].astype(np.float64)
        intensity_share = explained.sum(axis=1) / np.maximum(totals[keep], 1e-12)
        peak_share = (explained > 0).sum(axis=1) / np.maximum(peaks[keep], 1)
        owner = row_molecule[keep]
        size = np.maximum(np.bincount(owner, minlength=len(molecules)), 1)
        coverage_intensity = np.bincount(owner, intensity_share, len(molecules)) / size
        coverage_peaks = np.bincount(owner, peak_share, len(molecules)) / size
        present = np.isin(molecules, list(table))
        found.append(
            pl.DataFrame(
                {
                    "structure": molecules[present],
                    "slot": np.full(present.sum(), slot),
                    "confidence": np.abs(2 * pooled - 1).mean(axis=1)[present],
                    "negative_entropy": -entropy[present],
                    "top64": -np.sort(-pooled, axis=1)[:, :TOP_BITS].mean(axis=1)[
                        present
                    ],
                    "coverage_intensity": coverage_intensity[present],
                    "coverage_peaks": coverage_peaks[present],
                }
            )
        )
    return pl.concat(found)


def first_rates(table: pl.DataFrame) -> dict:
    found = {
        "molecules": table["structure"].n_unique(),
        "chance": table.group_by("structure")
        .agg(pl.len())["len"]
        .cast(pl.Float64)
        .pow(-1)
        .mean(),
        "encoder_top1": table.filter(pl.col("slot") == 0)["encoder_place"].eq(1).mean(),
    }
    for score in SCORES:
        truth = table.filter(pl.col("slot") == 0).select("structure", truth=score)
        found[score] = (
            table.filter(pl.col("slot") > 0)
            .join(truth, on="structure")
            .group_by("structure")
            .agg(wins=(pl.col(score) < pl.col("truth")).all())
            .join(truth.select("structure"), on="structure", how="right")
            .with_columns(pl.col("wins").fill_null(True))["wins"]
            .mean()
        )
    return found


def summary_of(table: pl.DataFrame) -> dict:
    table = table.filter(
        pl.col("structure").is_in(
            table.group_by("structure")
            .agg(pl.len())
            .filter(pl.col("len") > 1)["structure"]
        )
    )
    slices = {
        "all": pl.lit(True),
        "rare element": pl.col("rare"),
        "CHNO only": ~pl.col("rare"),
        "novel": pl.col("novel"),
        "encoder wrong": pl.col("encoder_place") != 1,
    }
    for low, high in MASS_BINS:
        slices[f"{low}-{high} Da"] = pl.col("neutral_mass").is_between(
            low, high, closed="left"
        )
    return {name: first_rates(table.filter(mask)) for name, mask in slices.items()}


def run(cli: FormulaConfidenceCLI) -> None:
    configure_process(cli.threads)
    cli.output.mkdir(parents=True, exist_ok=True)
    keys = np.load(cli.pool_keys)
    POOL["keys"], POOL["counts"] = np.unique(keys[keys >= 0], return_counts=True)
    del keys
    config, state = encoder_config(cli.encoder)
    _, validation, _ = role_rows(config)
    candidates = shortlist(cli, config, state, validation)
    del state
    rows, arrays = spectra_of(config, validation)
    candidates = candidates.filter(
        pl.col("structure").is_in(rows["structure"].unique().implode())
    )
    print(
        f"molecules {candidates['structure'].n_unique()}, spectra {len(rows)}, "
        f"candidates {candidates.height}",
        flush=True,
    )
    model = Mist.load(cli.mist, torch.device(cli.device))
    model.eval()
    scores = mist_scores(cli, model, rows, arrays, candidates)
    rare = [FORMULA_ELEMENTS.index(name) for name in RARE]
    truths = candidates.filter(pl.col("slot") == 0).select(
        "structure",
        rare=pl.col("formula").list.gather(rare).list.sum() > 0,
    )
    flags = (
        role_table(config)
        .filter(pl.col("source") == LABELLED_SOURCE)
        .select(pl.col("structure").cast(pl.Int64), "novel")
        .unique("structure")
    )
    table = (
        candidates.join(scores, on=["structure", "slot"])
        .join(truths, on="structure")
        .join(flags, on="structure", how="left")
        .with_columns(pl.col("novel").fill_null(False))
        .sort("structure", "slot")
    )
    table.write_parquet(cli.output / "candidates.parquet")
    summary = summary_of(table)
    (cli.output / "summary.json").write_text(json.dumps(summary, indent=2))
    names = ["chance", "encoder_top1", *SCORES]
    print("| slice | n | " + " | ".join(names) + " |")
    for name, values in summary.items():
        cells = " | ".join(f"{values[key]:.3f}" for key in names)
        print(f"| {name} | {values['molecules']} | {cells} |")


if __name__ == "__main__":
    CliApp.run(FormulaConfidenceCLI)
