import json
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.dataset import INTENSITIES, MZS
from enveda_casmi.inference.forward_rerank import (
    EMPTY,
    STATISTICS,
    match_statistics,
    merged,
    nearest_hits,
)
from scripts.adhoc.predict_comparator_spectra import RELEASED_INSTRUMENT
from scripts.adhoc.probe_fragment_tokens import PEAKS, SPECTRA, TOKENS

STRONG = 16
GRID_RANK = 100
PREDICTED = SPECTRA * STRONG
LENGTH = TOKENS + PREDICTED
MEASURED_FEATURES = (
    "covered",
    "matched_low",
    "intensity_low",
    "rank_low",
    "matched_high",
    "intensity_high",
    "rank_high",
)
PREDICTED_FEATURES = (
    "predicted",
    "intensity",
    "rank",
    "mass_share",
    "found",
    "found_intensity",
    "spectrum",
    "energy",
)
CANDIDATE_FEATURES = MEASURED_FEATURES + PREDICTED_FEATURES
FLAG = len(MEASURED_FEATURES)
SUMMARY = (*STATISTICS, "coverage")


class TokensCLI(CLISettings):
    model_config = describe(
        "Bet 2 of the forward-model bets, step 3 of 4, project environment, CPU: "
        "joins the measured spectra of build_comparator_queries.py with the GLACIER "
        "spectra of predict_comparator_spectra.py for every candidate. Per measured "
        "token (128): covered, and at each of the two grid energies matched within "
        ".01 Da, root predicted intensity and predicted rank. Per spectrum the 16 "
        "strongest peaks of the prediction at the grid energy nearest the "
        "spectrum's (both merged when it has none) as their own tokens (64): root "
        "intensity, rank, m/z over precursor, found in the full measured spectrum, "
        "root measured intensity there, spectrum slot, energy. Per candidate the five "
        "match statistics of probe_glacier_comparator.py averaged over the covered "
        "spectra, and the covered share. Writes candidates.npy (candidates × 192 × "
        "15, float16), statistics.npy (candidates × 6) and manifest.json"
    )

    queries: Path = Field(description="Folder of build_comparator_queries.py")
    predictions: Path = Field(description="Folder of predict_comparator_spectra.py")
    output: Path = Field(description="Directory to write")
    workers: int = Field(default=4, description="Processes")

    def cli_cmd(self) -> None:
        run(self)


def prepared(mzs: np.ndarray, heights: np.ndarray) -> tuple:
    order = np.argsort(mzs)
    mzs, heights = mzs[order], heights[order]
    ranks = np.empty(len(heights))
    ranks[np.argsort(-heights, kind="stable")] = np.arange(len(heights))
    return mzs, heights, np.sqrt(heights / max(heights.max(initial=0.0), 1e-12)), ranks


def candidate_tokens(spectra: list[dict], predictions: dict, grid: np.ndarray):
    found = np.zeros((LENGTH, len(CANDIDATE_FEATURES)), dtype=np.float32)
    found[:TOKENS, 3] = 1.0
    found[:TOKENS, 6] = 1.0
    total, covered = np.zeros(len(STATISTICS)), 0
    start = 0
    for slot, spectrum in enumerate(spectra):
        tokens = spectrum["token_mzs"]
        rows = slice(start, start + len(tokens))
        start += len(tokens)
        energies = predictions.get((spectrum["adduct"], spectrum["instrument"]))
        if energies is None:
            continue
        covered += 1
        found[rows, 0] = 1.0
        for place, (mzs, heights, roots, ranks) in enumerate(energies):
            if not len(mzs):
                continue
            near, hit = nearest_hits(mzs, tokens)
            column = 1 + 3 * place
            found[rows, column] = hit
            found[rows, column + 1] = np.where(hit, roots[near], 0.0)
            found[rows, column + 2] = np.where(hit, ranks[near] / GRID_RANK, 1.0)
        energy = spectrum["energy"]
        if energy > 0:
            nearest = int(np.abs(grid - energy).argmin())
            chosen = energies[nearest][:2]
            used = float(grid[nearest]) / 100
        else:
            chosen = merged(
                np.concatenate([item[0] for item in energies]),
                np.concatenate([item[1] for item in energies]),
            )
            used = 0.0
        measured_mzs, measured_heights = spectrum["mzs"], spectrum["intensities"]
        total += match_statistics(measured_mzs, measured_heights, *chosen)
        mzs, heights = chosen
        if not len(mzs) or not len(measured_mzs):
            continue
        strong = np.argsort(-heights, kind="stable")[:STRONG]
        near, hit = nearest_hits(measured_mzs, mzs[strong])
        top = max(measured_heights.max(), 1e-12)
        rows = slice(TOKENS + slot * STRONG, TOKENS + slot * STRONG + len(strong))
        found[rows, FLAG] = 1.0
        found[rows, FLAG + 1] = np.sqrt(heights[strong] / max(heights.max(), 1e-12))
        found[rows, FLAG + 2] = np.arange(len(strong)) / STRONG
        found[rows, FLAG + 3] = mzs[strong] / max(spectrum["precursor"], 1.0)
        found[rows, FLAG + 4] = hit
        found[rows, FLAG + 5] = np.where(
            hit, np.sqrt(measured_heights[near] / top), 0.0
        )
        found[rows, FLAG + 6] = slot / SPECTRA
        found[rows, FLAG + 7] = used
    summary = np.array(EMPTY) if not covered else total / covered
    return found, np.append(summary, covered / max(len(spectra), 1))


def molecule_tokens(item: tuple) -> tuple[np.ndarray, np.ndarray]:
    spectra, candidates, grid = item
    tokens = np.zeros((len(candidates), LENGTH, len(CANDIDATE_FEATURES)), np.float16)
    summary = np.zeros((len(candidates), len(SUMMARY)), dtype=np.float32)
    summary[:, : len(STATISTICS)] = EMPTY
    for position, predictions in enumerate(candidates):
        if not predictions:
            continue
        prepared_predictions = {
            condition: [prepared(*energy) for energy in energies]
            for condition, energies in predictions.items()
        }
        tokens[position], summary[position] = candidate_tokens(
            spectra, prepared_predictions, grid
        )
    return tokens, summary


class Predictions:
    def __init__(self, directory: Path):
        manifest = json.loads((directory / "manifest.json").read_text())
        self.grid = np.array(manifest["energies"], dtype=np.float64)
        self.released = manifest["finetuned"] is None
        self.mzs, self.heights, lookups = [], [], []
        for number, folder in enumerate(sorted(directory.glob("shard-*[0-9]"))):
            self.mzs.append(np.load(folder / MZS, mmap_mode="r"))
            self.heights.append(np.load(folder / INTENSITIES, mmap_mode="r"))
            lookups.append(
                pl.read_parquet(folder / "rows.parquet").with_columns(
                    shard=pl.lit(number), index=pl.int_range(pl.len())
                )
            )
        grouped = (
            pl.concat(lookups)
            .sort("smiles", "adduct", "instrument", "energy")
            .group_by("smiles", "adduct", "instrument", maintain_order=True)
            .agg("shard", "index", pl.col("count").min().alias("fewest"), pl.len())
            .filter(pl.col("len") == len(self.grid), pl.col("fewest") > 0)
        )
        self.places = {
            (smiles, adduct, instrument): list(zip(shards, indices, strict=True))
            for smiles, adduct, instrument, shards, indices in zip(
                grouped["smiles"],
                grouped["adduct"],
                grouped["instrument"],
                grouped["shard"].to_list(),
                grouped["index"].to_list(),
                strict=True,
            )
        }

    def spectra(self, smiles: str, adduct: str, instrument: str):
        if self.released:
            instrument = RELEASED_INSTRUMENT
        places = self.places.get((smiles, adduct, instrument))
        if places is None:
            return None
        found = []
        for shard, index in places:
            heights = np.asarray(self.heights[shard][index], dtype=np.float64)
            count = int((heights > 0).sum())
            found.append(
                (
                    np.asarray(self.mzs[shard][index, :count], np.float64),
                    heights[:count],
                )
            )
        return found


def items(molecules, index, spectra, predictions: Predictions):
    by_molecule = {
        key[0]: part.sort("slot")
        for key, part in spectra.group_by("molecule", maintain_order=True)
    }
    texts = index["glacier"].to_list()
    for molecule, (start, end) in enumerate(
        zip(molecules["start"], molecules["end"], strict=True)
    ):
        part = by_molecule.get(molecule)
        listed = []
        if part is not None:
            for record in part.iter_rows(named=True):
                order = np.argsort(record["mzs"])
                listed.append(
                    {
                        "token_mzs": np.array(record["token_mzs"]),
                        "mzs": np.array(record["mzs"])[order],
                        "intensities": np.array(record["intensities"])[order],
                        "adduct": record["adduct"],
                        "instrument": record["instrument"],
                        "energy": record["energy"],
                        "precursor": record["precursor"],
                    }
                )
        conditions = {
            (spectrum["adduct"], spectrum["instrument"]) for spectrum in listed
        }
        candidates = []
        for text in texts[start:end]:
            found = {}
            if text is not None:
                for adduct, instrument in conditions:
                    energies = predictions.spectra(text, adduct, instrument)
                    if energies is not None:
                        found[(adduct, instrument)] = energies
            candidates.append(found)
        yield listed, candidates, predictions.grid


def run(cli: TokensCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=False)
    molecules = pl.read_parquet(cli.queries / "molecules.parquet")
    index = pl.read_parquet(cli.queries / "index.parquet")
    spectra = pl.read_parquet(cli.queries / "spectra.parquet")
    predictions = Predictions(cli.predictions)
    shape = (index.height, LENGTH, len(CANDIDATE_FEATURES))
    tokens = np.lib.format.open_memmap(
        cli.output / "candidates.npy", mode="w+", dtype=np.float16, shape=shape
    )
    summary = np.zeros((index.height, len(SUMMARY)), dtype=np.float32)
    starts = molecules["start"].to_numpy()
    ends = molecules["end"].to_numpy()
    with multiprocessing.get_context("spawn").Pool(cli.workers) as pool:
        for molecule, (found, values) in enumerate(
            tqdm(
                pool.imap(
                    molecule_tokens,
                    items(molecules, index, spectra, predictions),
                    chunksize=8,
                ),
                total=molecules.height,
                desc="tokens",
            )
        ):
            tokens[starts[molecule] : ends[molecule]] = found
            summary[starts[molecule] : ends[molecule]] = values
    tokens.flush()
    np.save(cli.output / "statistics.npy", summary)
    coverage = summary[:, -1]
    manifest = {
        "queries": str(cli.queries.resolve()),
        "predictions": str(cli.predictions.resolve()),
        "candidates": index.height,
        "molecules": molecules.height,
        "candidate_features": list(CANDIDATE_FEATURES),
        "summary_features": list(SUMMARY),
        "uncovered_candidates": int((coverage == 0).sum()),
        "mean_coverage": float(coverage.mean()),
        "peaks_per_spectrum": PEAKS,
    }
    (cli.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    CliApp.run(TokensCLI)
