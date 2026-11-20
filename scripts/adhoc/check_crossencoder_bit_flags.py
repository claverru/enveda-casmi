import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.bits import BATCH, CLASS_TWO_BITS, noised_batches
from enveda_casmi.crossencoder.model import bit_flags, match_features, unpacked
from enveda_casmi.crossencoder.store import (
    BITS,
    FINGERPRINTS,
    MOLECULES,
    PROBABILITIES,
    TOP_BITS,
    candidate_file,
    pack_directory,
)

SEED = 20261116
CLASS_TWO = 1
SCOPES = ("all", "database")
SUBSETS = ("all", "novel", "coconut")
METRICS = ("flag_lead", "cosine_lead", "database_flag_lead", "database_cosine_lead")


def leads(scores: torch.Tensor, position: torch.Tensor, allowed: torch.Tensor):
    own = scores.gather(1, position[:, None])[:, 0]
    rest = scores.masked_fill(~allowed, float("-inf"))
    rest = rest.scatter(1, position[:, None], float("-inf"))
    return (own > rest.amax(dim=1)).float()


class Listed:
    def __init__(self, root: Path, pack: Path, limit: int, seed: int):
        molecules = pl.read_parquet(root / MOLECULES)
        frame = pl.read_parquet(
            pack / candidate_file(CLASS_TWO),
            columns=["molecule", "sid", "truth", "spectral_rank", "fingerprint_rank"],
        ).with_columns(
            database=(pl.col("spectral_rank") >= 0) | (pl.col("fingerprint_rank") >= 0)
        )
        owners = frame["molecule"].to_numpy()
        starts = np.searchsorted(owners, np.arange(molecules.height + 1))
        found = frame.filter("truth")["molecule"].unique().sort().to_numpy()
        chosen = np.random.default_rng(seed).permutation(found)[:limit]
        self.members = np.sort(chosen)
        sizes = np.diff(starts)[self.members]
        width = int(sizes.max())
        count = len(self.members)
        self.sids = np.zeros((count, width), np.int64)
        self.listed = np.zeros((count, width), bool)
        self.database = np.zeros((count, width), bool)
        self.position = np.zeros(count, np.int64)
        sids, truth = frame["sid"].to_numpy(), frame["truth"].to_numpy()
        database = frame["database"].to_numpy()
        for place, item in enumerate(self.members):
            span = slice(starts[item], starts[item + 1])
            size = span.stop - span.start
            self.sids[place, :size] = sids[span]
            self.listed[place, :size] = True
            self.database[place, :size] = database[span]
            self.position[place] = int(np.flatnonzero(truth[span])[0])
        self.truth_in_database = self.database[np.arange(count), self.position]
        self.novel = molecules["novel"].to_numpy()[self.members]
        self.coconut = molecules["coconut"].to_numpy()[self.members]
        self.probabilities = torch.from_numpy(
            np.asarray(
                np.load(pack / PROBABILITIES, mmap_mode="r")[
                    self.members, CLASS_TWO_BITS
                ]
            ).astype(np.float32)
        )
        self.fingerprints = np.load(root / FINGERPRINTS, mmap_mode="r")
        truth_sids = self.sids[np.arange(count), self.position]
        self.truth = torch.from_numpy(
            np.unpackbits(np.asarray(self.fingerprints[truth_sids]), axis=1)[:, :BITS]
        ).bool()


def read_level(found: Listed, strength: float, draws: int, seed: int) -> dict:
    count = len(found.members)
    sums = {
        name: torch.zeros(count) for name in (*METRICS, "flagged_share", "true_in_top")
    }
    listed = torch.from_numpy(found.listed)
    database = torch.from_numpy(found.database)
    position = torch.from_numpy(found.position)
    batches = noised_batches(found.probabilities, found.truth, strength, draws, seed)
    runs = draws if strength > 0 else 1
    total = runs * -(-count // BATCH)
    for index, noisy in tqdm(batches, total=total, desc=f"noise {strength}"):
        place = index.numpy()
        packed = torch.from_numpy(np.asarray(found.fingerprints[found.sids[place]]))
        bits = unpacked(packed)
        top = noisy.topk(TOP_BITS, dim=1)
        real = top.values > 0
        flags = bit_flags(packed, top.indices) * real[:, None, :]
        flagged = flags.sum(dim=-1).float()
        cosine = match_features(noisy, bits)[..., 0]
        first = position[index]
        allowed = listed[index]
        inside = database[index] & allowed
        rows = torch.arange(len(index))
        truth_flags = flagged[rows, first]
        sums["flag_lead"][index] += leads(flagged, first, allowed)
        sums["cosine_lead"][index] += leads(cosine, first, allowed)
        sums["database_flag_lead"][index] += leads(flagged, first, inside)
        sums["database_cosine_lead"][index] += leads(cosine, first, inside)
        sums["flagged_share"][index] += truth_flags / real.sum(dim=1).clamp(min=1)
        sums["true_in_top"][index] += truth_flags / bits[rows, first].sum(dim=1).clamp(
            min=1
        )
    values = {name: (value / runs).numpy() for name, value in sums.items()}
    subsets = {
        "all": np.ones(count, bool),
        "novel": found.novel,
        "coconut": found.coconut,
    }
    report = {}
    for scope in SCOPES:
        valid = found.truth_in_database if scope == "database" else np.ones(count, bool)
        prefix = "database_" if scope == "database" else ""
        report[scope] = {}
        for name, mask in subsets.items():
            chosen = valid & mask
            report[scope][name] = {
                "rows": int(chosen.sum()),
                "flag_lead": float(values[prefix + "flag_lead"][chosen].mean()),
                "cosine_lead": float(values[prefix + "cosine_lead"][chosen].mean()),
                "flagged_share": float(values["flagged_share"][chosen].mean()),
                "true_in_top": float(values["true_in_top"][chosen].mean()),
            }
    return report


class FlagsCLI(CLISettings):
    model_config = describe(
        "Bit-flag check of the cross-encoder's query bits: per set (tier A, tier B "
        "control, validation) and class-2 world, over the molecules whose truth is "
        "listed, how often the truth has strictly more of the flagged top-64 bits "
        "than every other candidate and strictly the highest bit cosine (ties count "
        "against the truth), and the share of the 64 flagged bits it has and of its "
        "bits that are flagged, in the whole list and in its database candidates "
        "(spectral or fingerprint list), clean and under the bit noise at "
        "--bit-noise (the training draw from half to full strength, averaged over "
        "--draws); all, novel and COCONUT molecules; writes the report"
    )

    sets: tuple[Path, ...] = Field(description="Set directories with candidates")
    pack: str = Field(description="Joint pack name of every set")
    bit_noise: float = Field(description="Maximum strength of the noised reading")
    output: Path = Field(description="JSON report to write")
    molecules: int = Field(default=2000, description="Molecules read per set")
    draws: int = Field(default=2, description="Noise draws per molecule")
    seed: int = Field(default=SEED, description="Random seed")
    threads: int = Field(default=4, description="Torch threads")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        report = {}
        for root in tqdm(self.sets, desc="sets"):
            found = Listed(
                root, pack_directory(root, self.pack), self.molecules, self.seed
            )
            report[root.name] = {
                "molecules": len(found.members),
                "clean": read_level(found, 0.0, 1, self.seed),
                f"noised {self.bit_noise}": read_level(
                    found, self.bit_noise, self.draws, self.seed
                ),
            }
        self.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    CliApp.run(FlagsCLI)
