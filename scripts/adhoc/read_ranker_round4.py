import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from tqdm import tqdm

from enveda_casmi.chemistry import SHIFTS as ADDUCT_ION_SHIFTS
from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.metrics import reciprocal
from enveda_casmi.crossencoder.peaks import ADDUCT_INDEX, molecule_groups
from enveda_casmi.crossencoder.sets import LOCAL_CONFIG
from enveda_casmi.crossencoder.store import (
    ANALOGUE_BITS,
    ANALOGUE_NUMBERS,
    DEPTH_LISTED,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    MATCH_TOLERANCE,
    PREDICTED_PEAKS,
    Cache,
    condition_class,
    pack_directory,
)
from enveda_casmi.crossencoder.worlds import query_frame
from enveda_casmi.data.dataset import FINGERPRINTS as LABELLED_FINGERPRINTS
from enveda_casmi.data.spectra import clean_peaks
from enveda_casmi.glacier.training import INSTRUMENT_IDS, instrument_class
from enveda_casmi.inference.analogues import SAME
from enveda_casmi.inference.fragments import PROTON, SHIFTS, fragment_masses

POPCOUNT = np.array([value.bit_count() for value in range(256)], np.int64)
FULL_E4 = Path(
    "outputs/experiments/one-model-ranker/runs/full-e4/scores-heldout.parquet"
)
HELD_OUT = "heldout"


def tanimoto(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    shared = POPCOUNT[first & second].sum(axis=-1)
    union = POPCOUNT[first].sum(axis=-1) + POPCOUNT[second].sum(axis=-1) - shared
    return shared / np.maximum(union, 1)


def ranked(scores: pl.DataFrame) -> pl.DataFrame:
    truth = scores.filter("truth").select("molecule", "world", own=pl.col("score"))
    return (
        scores.join(truth, on=["molecule", "world"], how="left")
        .group_by("molecule", "world")
        .agg(
            listed=pl.col("own").is_not_null().any(),
            rank=1 + ((pl.col("score") >= pl.col("own")) & ~pl.col("truth")).sum(),
        )
        .with_columns(rank=pl.when("listed").then("rank").otherwise(10**6))
    )


def lookup_rows(scores: Path, root: Path) -> pl.DataFrame:
    molecules = (
        pl.read_parquet(root / "molecules.parquet")
        .with_row_index("molecule")
        .with_columns(pl.col("molecule").cast(pl.Int32))
        .select("molecule", "exact_copy", "novel", "coconut")
    )
    frame = ranked(pl.read_parquet(scores)).join(molecules, on="molecule")
    return frame.with_columns(
        mrr=pl.Series(reciprocal(frame["rank"].to_numpy())),
        first=(pl.col("rank") == 1).cast(pl.Float64),
    )


def lookup_summary(frame: pl.DataFrame) -> dict:
    one = frame.filter(pl.col("world") == 0)
    two = frame.filter(pl.col("world") == 1)
    three = frame.filter(pl.col("world") == 2)
    return {
        "class1_first": one["first"].mean(),
        "class1_first_copy": one.filter("exact_copy")["first"].mean(),
        "class1_first_no_copy": one.filter(~pl.col("exact_copy"))["first"].mean(),
        "class1_copy_rows": one.filter("exact_copy").height,
        "class1_rows": one.height,
        "class2_novel_mrr": two.filter("novel")["mrr"].mean(),
        "class2_coconut_mrr": two.filter("coconut")["mrr"].mean(),
        "class2_mrr": two["mrr"].mean(),
        "class3_mrr": three["mrr"].mean(),
    }


class Keys(BaseModel):
    model_config = describe(
        "R4-0: class-1 lists whose 8 analogues (v4a analogue_numbers.npy, "
        "analogue_bits.npy, bit world 0) hold the truth's structure (Tanimoto at least "
        "SAME to the truth's labelled fingerprint), over cache.eligible(0, split), by "
        "exact copy, with the key's raw-peak similarity"
    )

    root: Path = Field(description="Set directory")
    pack: str = Field(default="v4", description="Pack whose lists define eligibility")
    analogues: str = Field(default="v4a", description="Pack holding the analogues")
    split: str = Field(description="Split read (validation or heldout)")
    config: Path = Field(default=LOCAL_CONFIG, description="Resolved config")

    def cli_cmd(self) -> None:
        local = load_config(self.config)
        cache = Cache(self.root, pack_directory(self.root, self.pack), DEPTH_LISTED)
        folder = pack_directory(self.root, self.analogues)
        numbers = np.load(folder / ANALOGUE_NUMBERS, mmap_mode="r")
        bits = np.load(folder / ANALOGUE_BITS, mmap_mode="r")
        labelled = np.load(local.structures_dir / LABELLED_FINGERPRINTS, mmap_mode="r")
        molecules = cache.eligible(0, cache.split(self.split))
        truth = np.asarray(labelled[cache.structure_of[molecules]])
        similarity = np.asarray(numbers[molecules, 0, :, 0])
        same = tanimoto(np.asarray(bits[molecules, 0]), truth[:, None]) >= SAME
        same &= similarity > 0
        key = np.where(same, similarity, -1.0).max(axis=1)
        frame = pl.DataFrame(
            {
                "exact_copy": cache.molecules["exact_copy"].to_numpy()[molecules],
                "keyed": same.any(axis=1),
                "key_similarity": np.where(key >= 0, key, np.nan),
                "key_place": np.where(same.any(axis=1), same.argmax(axis=1), -1),
            }
        )
        summary = frame.group_by("exact_copy").agg(
            pl.len().alias("lists"),
            pl.col("keyed").sum(),
            pl.col("keyed").mean().alias("keyed_share"),
            pl.col("key_similarity").filter(pl.col("keyed")).median().alias("median"),
            pl.col("key_similarity").filter(pl.col("keyed")).quantile(0.1).alias("p10"),
            (pl.col("key_place") == 0).sum().alias("key_first"),
        )
        with pl.Config(tbl_cols=-1, tbl_width_chars=200):
            print(f"R4-0 {self.root.name} {self.split}", flush=True)
            print(summary.sort("exact_copy"), flush=True)


class Lookups(BaseModel):
    model_config = describe(
        "Board gate on held-out scores (train_crossencoder.py score --split heldout): "
        "class-1 first with and without an exact copy (full-e4 .610 and .838), "
        "class-2 novel and COCONUT MRR@25, class-3 MRR@25, ties counted against the "
        "truth, beside full-e4's same read"
    )

    scores: Path = Field(description="scores-heldout.parquet of the run")
    root: Path = Field(description="Tier-A set directory")
    output: Path | None = Field(default=None, description="JSON report to write")

    def cli_cmd(self) -> None:
        report = {
            "run": lookup_summary(lookup_rows(self.scores, self.root)),
            "full_e4": lookup_summary(lookup_rows(FULL_E4, self.root)),
        }
        text = json.dumps(report, indent=2)
        print(text, flush=True)
        if self.output is not None:
            self.output.write_text(text)


def ion_options(fragments: np.ndarray, adduct: str) -> np.ndarray:
    polarity = 1.0 if adduct.endswith("+") else -1.0
    options = (fragments[:, None] + SHIFTS[None]).ravel()
    return np.sort(
        np.concatenate(
            [options + PROTON * polarity, options + ADDUCT_ION_SHIFTS[adduct]]
        )
    )


def explained_peaks(fragments: np.ndarray | None, mzs, adducts) -> np.ndarray:
    hits = np.zeros(len(mzs), bool)
    if fragments is None or len(fragments) == 0:
        return hits
    for adduct in np.unique(adducts):
        chosen = adducts == adduct
        options = ion_options(fragments, GLACIER_ADDUCTS[adduct])
        places = np.searchsorted(options, mzs[chosen])
        nearest = np.minimum(
            np.abs(options[np.clip(places, 0, len(options) - 1)] - mzs[chosen]),
            np.abs(options[np.clip(places - 1, 0, len(options) - 1)] - mzs[chosen]),
        )
        tolerance = np.maximum(mzs[chosen] * 10e-6, 0.005)
        hits[chosen] = nearest <= tolerance
    return hits


def fragment_job(item: tuple) -> dict:
    truth_smiles, winner_smiles, mzs, weights, adducts = item
    truth = explained_peaks(fragment_masses(truth_smiles), mzs, adducts)
    winner = explained_peaks(fragment_masses(winner_smiles), mzs, adducts)
    total = max(weights.sum(), 1e-9)
    return {
        "truth": float(weights[truth].sum() / total),
        "winner": float(weights[winner].sum() / total),
        "only_truth": float(weights[truth & ~winner].sum() / total),
        "only_winner": float(weights[winner & ~truth].sum() / total),
    }


class Fragments(BaseModel):
    model_config = describe(
        "R4-2: on the held-out class-2 lists that full-e4 loses to a same-formula "
        "candidate (R3-4's lists), combinatorial fragments (inference.fragments, up "
        "to two cuts, hydrogen shifts -2..+2, proton or adduct carrier, 10 ppm or "
        ".005 Da) of truth and winner against the query's raw peak tokens of a "
        "GLACIER adduct, weighted by the square root of intensity: the share each "
        "explains and the share only one explains"
    )

    root: Path = Field(description="Tier-A set directory")
    scores: Path = Field(default=FULL_E4, description="Held-out scores of full-e4")
    workers: int = Field(default=4, description="Processes")
    output: Path = Field(description="Parquet of per-list shares")

    def cli_cmd(self) -> None:
        scores = pl.read_parquet(self.scores).filter(pl.col("world") == 1)
        structures = pl.read_parquet(
            self.root / "structures.parquet", columns=["sid", "smiles", "formula"]
        )
        top = (
            scores.sort("score", descending=True)
            .group_by("molecule", maintain_order=True)
            .first()
            .filter(~pl.col("truth"))
            .select("molecule", winner="sid")
        )
        truth = scores.filter("truth").select("molecule", "sid")
        lost = (
            top.join(truth, on="molecule")
            .join(structures.rename({"sid": "winner"}), on="winner")
            .join(structures, on="sid", suffix="_truth")
            .filter(pl.col("formula") == pl.col("formula_truth"))
            .sort("molecule")
        )
        print(f"{lost.height} lists lost to a same-formula candidate", flush=True)
        raw_mz = np.load(self.root / "raw_mz.npy", mmap_mode="r")
        raw_height = np.load(self.root / "raw_height.npy", mmap_mode="r")
        raw_class = np.load(self.root / "raw_class.npy", mmap_mode="r")
        items = []
        for molecule, winner, truth_smiles in zip(
            lost["molecule"].to_list(),
            lost["smiles"].to_list(),
            lost["smiles_truth"].to_list(),
            strict=True,
        ):
            heights = np.asarray(raw_height[molecule]).astype(np.float64)
            classes = np.asarray(raw_class[molecule]).astype(np.int64)
            keep = (heights > 0) & (classes >= 0)
            items.append(
                (
                    truth_smiles,
                    winner,
                    np.asarray(raw_mz[molecule])[keep].astype(np.float64),
                    np.sqrt(heights[keep]),
                    classes[keep] // len(INSTRUMENTS),
                )
            )
        with ProcessPoolExecutor(self.workers) as pool:
            found = list(
                tqdm(pool.map(fragment_job, items, chunksize=4), total=len(items))
            )
        frame = pl.DataFrame(found).with_columns(lost["molecule"])
        frame.write_parquet(self.output)
        print(
            frame.select(
                pl.len().alias("lists"),
                pl.col("truth").mean(),
                pl.col("winner").mean(),
                pl.col("only_truth").mean(),
                pl.col("only_winner").mean(),
                (pl.col("only_truth") > pl.col("only_winner"))
                .mean()
                .alias("truth_more"),
                (pl.col("only_truth") < pl.col("only_winner"))
                .mean()
                .alias("winner_more"),
            ),
            flush=True,
        )


class Dropped(BaseModel):
    model_config = describe(
        "R4-3: share of the truth's GLACIER peaks (predicted store, every condition "
        "of the molecule) that hit, within the match tolerance, a cleaned peak of a "
        "same-condition spectrum but none of the 4 x 32 peak tokens"
    )

    root: Path = Field(description="Set directory")
    pack: str = Field(
        default="v4", description="Pack whose class-2 lists give the truth"
    )
    config: Path = Field(default=LOCAL_CONFIG, description="Resolved config")

    def cli_cmd(self) -> None:
        local = load_config(self.config)
        cache = Cache(self.root, pack_directory(self.root, self.pack), DEPTH_LISTED)
        cache.open()
        molecules, spectra = query_frame(self.root)
        mzs, _, counts = clean_peaks(spectra, local.spectra)
        groups = molecule_groups(spectra)
        adducts = spectra["adduct"].to_list()
        instruments = [
            INSTRUMENT_IDS[instrument_class(text, bool(flag))]
            for text, flag in zip(
                spectra["instrument_type"].to_list(),
                spectra["timstof"].to_numpy(),
                strict=True,
            )
        ]
        lists = cache.lists[1]
        totals = np.zeros(4)
        for molecule in tqdm(range(molecules.height), desc="R4-3"):
            span = lists.span(molecule)
            hits = np.flatnonzero(lists.truth[span])
            if not len(hits):
                continue
            sid = lists.sids[span][hits[0]]
            raw_mz = np.asarray(cache.raw_mz[molecule]).astype(np.float64)
            raw_height = np.asarray(cache.raw_height[molecule])
            raw_class = np.asarray(cache.raw_class[molecule])
            for adduct, instrument in cache.slots[molecule]:
                if adduct < 0:
                    continue
                kind = condition_class(int(adduct), int(instrument))
                row = cache.pair_rows[sid, kind]
                if row < 0:
                    continue
                peaks = np.asarray(cache.predicted_mz[row]).astype(np.float64)
                present = np.asarray(cache.predicted_height[row]) > 0
                tokens = raw_mz[(raw_height > 0) & (raw_class == kind)]
                full = np.concatenate(
                    [
                        mzs[position, : counts[position]]
                        for position in groups[molecule]
                        if ADDUCT_INDEX.get(adducts[position]) == adduct
                        and instruments[position] == instrument
                    ]
                    or [np.zeros(0)]
                ).astype(np.float64)
                in_tokens = near(peaks, tokens)
                in_full = near(peaks, full) | in_tokens
                totals += [
                    present.sum(),
                    (present & in_tokens).sum(),
                    (present & in_full).sum(),
                    (present & in_full & ~in_tokens).sum(),
                ]
        predicted, token_hits, full_hits, dropped = totals
        print(
            json.dumps(
                {
                    "predicted_peaks": int(predicted),
                    "token_hit_share": token_hits / predicted,
                    "any_hit_share": full_hits / predicted,
                    "dropped_only_share": dropped / predicted,
                    "dropped_only_of_hits": dropped / max(full_hits, 1),
                    "peaks_per_block": PREDICTED_PEAKS,
                },
                indent=2,
            ),
            flush=True,
        )


def near(peaks: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if len(reference) == 0:
        return np.zeros(len(peaks), bool)
    ordered = np.sort(reference)
    places = np.searchsorted(ordered, peaks)
    nearest = np.minimum(
        np.abs(ordered[np.clip(places, 0, len(ordered) - 1)] - peaks),
        np.abs(ordered[np.clip(places - 1, 0, len(ordered) - 1)] - peaks),
    )
    return nearest <= MATCH_TOLERANCE


class RoundFourCLI(CLISettings):
    model_config = describe(
        "Round 4 reads of the one-model ranker (docs/ongoing/ranker-followups.md, "
        "Round 4): R4-0 truth keys, the held-out lookup gate, R4-2 fragments and "
        "R4-3 match bits against dropped peaks. CPU only"
    )

    keys: CliSubCommand[Keys] = command(Keys)
    lookups: CliSubCommand[Lookups] = command(Lookups)
    fragments: CliSubCommand[Fragments] = command(Fragments)
    dropped: CliSubCommand[Dropped] = command(Dropped)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(RoundFourCLI)
