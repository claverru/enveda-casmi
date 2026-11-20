import multiprocessing
import shutil
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from torch.utils.data import DataLoader
from tqdm import tqdm

from enveda_casmi.chemistry import FORMULA_ELEMENTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    ATOM_OFFSETS,
    INTENSITIES,
    MZS,
    SIDE_STRUCTURES,
    MoleculeDataset,
    Stacked,
    batch_to,
)
from enveda_casmi.data.spectra import mass_corrections
from enveda_casmi.inference.generation import ranked_formulas
from enveda_casmi.mist.annotation import FRAGMENTS, annotate
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.provenance import write_manifest
from enveda_casmi.training.lightning import multiplex_rows, role_rows, spare_row
from enveda_casmi.training.pretraining import DECODER_PREFIXES

sys.path.insert(0, str(Path(__file__).parent))

KIND = "joint-annotations"
WIDTH = len(FORMULA_ELEMENTS)
ENCODER_BATCH = 64


class JointAnnotationCLI(CLISettings):
    model_config = describe(
        "Builds the joint fine-tune cache once: fold-0 training spectra that are in "
        "the MIST annotation cache (build_mist_annotations.py: test adducts, both "
        "polarities, GLACIER fine-tune hold-out excluded) and whose structure has a "
        "graph. Per structure --candidates formulas: the truth, then the encoder "
        "screen's best other formulas (Gaussian count head plus kNN votes over the "
        "10 ppm candidates of the measured mass, ranked_formulas, own structure "
        "excluded from the votes; GPU encoder, CPU ranking). Each spectrum is "
        "annotated by MIST under each candidate (truth slot copied from the MIST "
        "cache, whose fragment count --fragments must match). With --shortlist, "
        "copies the rows and candidates of that earlier build instead of ranking "
        "(CPU only). Writes rows.parquet, structures.npy, candidates.npy, "
        "valid.npy, mist_tokens.npy, mist_intensities.npy and manifest.json"
    )

    encoder: Path = Field(description="Encoder screen checkpoint")
    annotations: Path = Field(description="MIST annotation cache folder")
    output: Path = Field(description="Directory to write")
    candidates: int = Field(default=4, description="Formulas per structure")
    chunk: int = Field(default=16384, description="Spectra annotated per task")
    workers: int = Field(default=8, description="CPU processes")
    limit: int | None = Field(default=None, description="Random structures to keep")
    seed: int = Field(default=20261101, description="Seed of --limit")
    fragments: int = Field(
        default=FRAGMENTS, description="Strongest assigned peaks kept a spectrum"
    )
    shortlist: Path | None = Field(
        default=None, description="Earlier build whose rows and candidates to reuse"
    )

    def cli_cmd(self) -> None:
        run(self)


def encoder_config(path: Path) -> tuple[ExperimentConfig, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    resolved = checkpoint["hyper_parameters"]["config"]
    resolved["trainer"]["num_workers"] = 0
    return ExperimentConfig.model_validate(resolved), checkpoint["state_dict"]


def joint_rows(
    config: ExperimentConfig, annotations: Path, limit: int | None, seed: int
) -> pl.DataFrame:
    train, _, _ = role_rows(config)
    side = multiplex_rows(config, certain_only=True)
    train = pl.concat(
        [
            train.select(side.drop("certain").columns).with_columns(
                certain=pl.lit(True)
            ),
            side,
        ],
        how="vertical_relaxed",
    )
    cache = pl.read_parquet(annotations / "rows.parquet", columns=["position", "row"])
    offsets = np.load(config.structures_dir / ATOM_OFFSETS)
    side_offsets = np.load(config.multiplex_dir / SIDE_STRUCTURES / ATOM_OFFSETS)
    graphed = np.concatenate(
        [
            np.flatnonzero(np.diff(offsets) > 0),
            np.flatnonzero(np.diff(side_offsets) > 0) + len(offsets) - 1,
        ]
    )
    rows = (
        train.join(cache.rename({"position": "cache_position"}), on="row")
        .with_columns(pl.col("structure").cast(pl.Int64))
        .filter(pl.col("structure").is_in(graphed.tolist()))
    )
    if limit is not None:
        kept = rows["structure"].unique().sample(limit, seed=seed)
        rows = rows.filter(pl.col("structure").is_in(kept.implode()))
    return rows.sort("structure", "row").with_row_index("position")


def others(task: tuple) -> np.ndarray:
    mean, log_variance, mass, votes, truth, count, tolerance = task
    formulas, _ = ranked_formulas(mean, log_variance, mass, tolerance, votes)
    return formulas[(formulas != truth).any(axis=1)][: count - 1]


def shortlist(cli, config, state, rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        config.multiplex_dir / SIDE_STRUCTURES, spare_row(role_rows(config)[1])
    )
    device = torch.device("cuda")
    model.to(device).eval()
    dataset = MoleculeDataset(rows.drop("position"), config, training=False, side=True)
    _, first = np.unique(dataset.group_structures, return_index=True)
    loader = DataLoader(
        np.sort(first).tolist(),
        batch_size=ENCODER_BATCH,
        collate_fn=lambda groups: dataset.collate([dataset[group] for group in groups]),
        num_workers=cli.workers,
    )
    tasks, structures = [], []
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
            masses = batch["neutral_masses"].tolist()
            for index, group in enumerate(groups):
                structures.append(int(dataset.group_structures[group]))
                tasks.append(
                    (
                        means[index],
                        log_variances[index],
                        masses[index],
                        tokens.votes[index],
                        truths[index],
                        cli.candidates,
                        tolerance,
                    )
                )
    with multiprocessing.get_context("fork").Pool(cli.workers) as pool:
        found = list(
            tqdm(
                pool.imap(others, tasks, chunksize=256),
                total=len(tasks),
                desc="rank",
                mininterval=10,
            )
        )
    count = cli.candidates
    candidates = np.zeros((len(tasks), count, WIDTH), np.int16)
    valid = np.zeros((len(tasks), count), bool)
    for index, (task, formulas) in enumerate(zip(tasks, found, strict=True)):
        candidates[index] = task[4]
        candidates[index, 1 : 1 + len(formulas)] = formulas
        valid[index, : 1 + len(formulas)] = True
    order = np.argsort(structures)
    return np.array(structures)[order], candidates[order], valid[order]


def annotate_chunk(task: tuple) -> int:
    start, stop, output, spectra_dir, side_dir, annotations, fragments = task
    part = mass_corrections(
        pl.read_parquet(output / "rows.parquet").slice(start, stop - start)
    )
    structures = np.load(output / "structures.npy")
    candidates = np.load(output / "candidates.npy")
    formulas = candidates[np.searchsorted(structures, part["structure"].to_numpy())]
    formulas = formulas.astype(np.int64)
    size, count = formulas.shape[:2]
    mzs, heights = (
        Stacked(
            np.load(spectra_dir / name, mmap_mode="r"),
            np.load(side_dir / name, mmap_mode="r"),
        )[part["row"].to_numpy()]
        for name in (MZS, INTENSITIES)
    )
    mzs = mzs + part["peak_shift"].to_numpy()[:, None]
    repeat = np.repeat(np.arange(size), count - 1)
    tokens, intensities = annotate(
        formulas[:, 1:].reshape(-1, WIDTH),
        part["adduct_id"].to_numpy()[repeat],
        mzs[repeat],
        heights[repeat],
        part["count"].to_numpy()[repeat],
        (part["precursor_mz"] + part["precursor_shift"]).to_numpy()[repeat],
        fragments,
    )
    cached = part["cache_position"].to_numpy()
    order = np.argsort(cached)
    truth_tokens = np.empty((size, fragments + 1, WIDTH), np.uint8)
    truth_values = np.empty((size, fragments + 1), np.float16)
    truth_tokens[order] = np.load(annotations / "tokens.npy", mmap_mode="r")[
        cached[order]
    ]
    truth_values[order] = np.load(annotations / "intensities.npy", mmap_mode="r")[
        cached[order]
    ]
    stored = np.load(output / "mist_tokens.npy", mmap_mode="r+")
    stored[start:stop] = np.concatenate(
        [
            truth_tokens[:, None],
            tokens.reshape(size, count - 1, fragments + 1, WIDTH),
        ],
        axis=1,
    )
    stored.flush()
    stored = np.load(output / "mist_intensities.npy", mmap_mode="r+")
    stored[start:stop] = np.concatenate(
        [truth_values[:, None], intensities.reshape(size, count - 1, fragments + 1)],
        axis=1,
    )
    stored.flush()
    return size


def run(cli: JointAnnotationCLI) -> None:
    started = time.time()
    config, state = encoder_config(cli.encoder)
    cli.output.mkdir(parents=True, exist_ok=False)
    if cli.shortlist is None:
        rows = joint_rows(config, cli.annotations, cli.limit, cli.seed)
        rows.select(
            "position",
            "row",
            "structure",
            "cache_position",
            "adduct_id",
            "ingest_lib",
            "count",
            "precursor_mz",
        ).write_parquet(cli.output / "rows.parquet")
        structures, candidates, valid = shortlist(cli, config, state, rows)
        np.save(cli.output / "structures.npy", structures)
        np.save(cli.output / "candidates.npy", candidates)
        np.save(cli.output / "valid.npy", valid)
    else:
        for name in ("rows.parquet", "structures.npy", "candidates.npy", "valid.npy"):
            shutil.copy(cli.shortlist / name, cli.output / name)
        rows = pl.read_parquet(cli.output / "rows.parquet", columns=["position"])
        structures = np.load(cli.output / "structures.npy")
        valid = np.load(cli.output / "valid.npy")
    del state
    ranked = time.time() - started
    count = valid.shape[1]
    np.lib.format.open_memmap(
        cli.output / "mist_tokens.npy",
        "w+",
        np.uint8,
        (rows.height, count, cli.fragments + 1, WIDTH),
    ).flush()
    np.lib.format.open_memmap(
        cli.output / "mist_intensities.npy",
        "w+",
        np.float16,
        (rows.height, count, cli.fragments + 1),
    ).flush()
    bounds = [*range(0, rows.height, cli.chunk), rows.height]
    tasks = [
        (
            start,
            stop,
            cli.output,
            config.spectra_dir,
            config.multiplex_dir,
            cli.annotations,
            cli.fragments,
        )
        for start, stop in pairwise(bounds)
    ]
    with multiprocessing.get_context("spawn").Pool(cli.workers) as pool:
        for _ in tqdm(
            pool.imap_unordered(annotate_chunk, tasks),
            total=len(tasks),
            desc="annotate",
        ):
            pass
    elapsed = time.time() - started
    stats = {
        "rows": rows.height,
        "structures": len(structures),
        "candidates": count,
        "valid_share": valid.mean(axis=0).round(4).tolist(),
        "seconds_ranking": round(ranked, 1),
        "seconds": round(elapsed, 1),
        "settings": cli.model_dump(mode="json"),
    }
    write_manifest(
        cli.output,
        KIND,
        stats,
        inputs=[
            str(cli.annotations),
            str(cli.encoder),
            str(config.spectra_dir),
            str(config.multiplex_dir),
        ],
    )
    print({key: value for key, value in stats.items() if key != "settings"})


if __name__ == "__main__":
    CliApp.run(JointAnnotationCLI)
