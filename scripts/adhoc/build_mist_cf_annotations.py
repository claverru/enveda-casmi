import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import FORMULAS
from enveda_casmi.formulas import EXACT_MASSES, candidate_formulas, formula_keys
from enveda_casmi.mist_cf.annotation import MAX_PEAKS, prepared_peaks
from enveda_casmi.mist_cf.inference import FILTER_BATCH, TOLERANCE_PPM
from enveda_casmi.mist_cf.model import released_filter
from enveda_casmi.provenance import write_manifest

sys.path.insert(0, str(Path(__file__).parent))
from build_mist_annotations import training_rows
from read_glacier_finetune import peaks_of

KIND = "mist-cf-annotations"
DECOYS = 256
CHUNK = 65536


class MistCFAnnotationCLI(CLISettings):
    model_config = describe(
        "Builds the MIST-CF training cache once: the fold-0 training rows of "
        "build_mist_annotations.py (every test adduct, both polarities, the GLACIER "
        "fine-tune's held-out structures excluded), each spectrum reduced to MIST-CF's "
        "peaks (merged at 4 decimals, at most precursor + 1, the 20 strongest above "
        ".003 of the base peak), and for each distinct true formula the fast filter's "
        "256 best other formulas within 10 ppm of its exact mass (our enumeration) as "
        "decoys. Writes peaks.npy (rows x 20 x 2 m/z and intensity, float32), "
        "peak_counts.npy, rows.parquet (position, spectra row, structure, adduct_id, "
        "band, library, formula index), formulas.npy (uint8 counts), decoys.npy "
        "(formulas x 256 x 10, uint8), decoy_counts.npy and manifest.json; tokens are "
        "assigned per batch by enveda_casmi.mist_cf.annotation.candidate_tokens. "
        "--limit keeps that many random structures, for profiling"
    )

    config: Path = Field(description="Experiment YAML file")
    held_out: Path = Field(description="held_out.parquet of the GLACIER fine-tune")
    fast_filter: Path = Field(description="MIST-CF fast-filter checkpoint")
    output: Path = Field(description="Directory to write")
    device: str = Field(default="cpu", description="Device of the fast filter")
    threads: int = Field(default=4, description="Torch CPU threads")
    limit: int | None = Field(default=None, description="Random structures to keep")
    seed: int = Field(default=20261101, description="Seed of --limit")

    def cli_cmd(self) -> None:
        run(self)


@torch.inference_mode()
def decoys_of(model, formula: np.ndarray, device: torch.device) -> np.ndarray:
    candidates = candidate_formulas(float(formula @ EXACT_MASSES), TOLERANCE_PPM)
    candidates = candidates[formula_keys(candidates) != formula_keys(formula[None])[0]]
    logits = (
        torch.cat(
            [
                model(
                    torch.from_numpy(
                        candidates[start : start + FILTER_BATCH].astype(np.int64)
                    ).to(device)
                )
                for start in range(0, len(candidates), FILTER_BATCH)
            ]
        )
        if len(candidates)
        else torch.zeros(0)
    )
    keep = min(DECOYS, len(candidates))
    order = (
        torch.topk(logits.float(), keep).indices.cpu().numpy()
        if keep
        else np.zeros(0, int)
    )
    return candidates[order]


def run(cli: MistCFAnnotationCLI) -> None:
    torch.set_num_threads(cli.threads)
    device = torch.device(cli.device)
    config = load_config(cli.config)
    rows, stats = training_rows(cli, config)
    cli.output.mkdir(parents=True, exist_ok=False)
    structure_formulas = np.load(config.structures_dir / FORMULAS, mmap_mode="r")
    truths = np.asarray(structure_formulas[rows["structure"].to_numpy()]).astype(
        np.int16
    )
    unique, inverse = np.unique(truths, axis=0, return_inverse=True)
    rows = rows.with_columns(formula=pl.Series(inverse.ravel().astype(np.int32)))
    peaks = np.lib.format.open_memmap(
        cli.output / "peaks.npy", "w+", np.float32, (rows.height, MAX_PEAKS, 2)
    )
    counts = np.zeros(rows.height, np.uint8)
    started = time.time()
    for start in tqdm(range(0, rows.height, CHUNK), desc="peaks"):
        part = rows.slice(start, CHUNK)
        mzs, heights = peaks_of(part["row"].to_numpy(), config.spectra_dir)
        mzs = mzs + part["peak_shift"].to_numpy()[:, None]
        precursors = (part["precursor_mz"] + part["precursor_shift"]).to_numpy()
        sizes = part["count"].to_numpy()
        for index in range(part.height):
            found, values = prepared_peaks(
                mzs[index], heights[index], int(sizes[index]), precursors[index]
            )
            peaks[start + index, : len(found), 0] = found
            peaks[start + index, : len(found), 1] = values
            counts[start + index] = len(found)
    peak_seconds = time.time() - started
    peaks.flush()
    model = released_filter(cli.fast_filter, device)
    decoys = np.lib.format.open_memmap(
        cli.output / "decoys.npy",
        "w+",
        np.uint8,
        (len(unique), DECOYS, unique.shape[1]),
    )
    decoy_counts = np.zeros(len(unique), np.int16)
    started = time.time()
    for index in tqdm(range(len(unique)), desc="decoys"):
        found = decoys_of(model, unique[index], device)
        decoys[index, : len(found)] = found
        decoy_counts[index] = len(found)
    decoy_seconds = time.time() - started
    decoys.flush()
    np.save(cli.output / "peak_counts.npy", counts)
    np.save(cli.output / "formulas.npy", unique.astype(np.uint8))
    np.save(cli.output / "decoy_counts.npy", decoy_counts)
    rows.select(
        "position", "row", "structure", "adduct_id", "band", "ingest_lib", "formula"
    ).write_parquet(cli.output / "rows.parquet")
    stats |= {
        "formulas": len(unique),
        "peak_seconds": round(peak_seconds, 1),
        "decoy_seconds": round(decoy_seconds, 1),
        "formulas_per_second": round(len(unique) / decoy_seconds, 2),
        "mean_peaks": float(counts.mean()),
        "share_without_peaks": float((counts == 0).mean()),
        "mean_decoys": float(decoy_counts.mean()),
        "settings": cli.model_dump(mode="json"),
    }
    write_manifest(
        cli.output,
        KIND,
        stats,
        inputs=[
            str(config.spectra_dir),
            str(config.structures_dir),
            str(cli.held_out),
            str(cli.fast_filter),
        ],
    )
    print({key: value for key, value in stats.items() if key != "settings"})


if __name__ == "__main__":
    CliApp.run(MistCFAnnotationCLI)
