import json
from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.bits import (
    STATISTICS,
    load_bits,
    molecule_statistics,
    stratum_means,
)
from enveda_casmi.crossencoder.sets import LOCAL_CONFIG
from enveda_casmi.crossencoder.store import pack_directory
from enveda_casmi.data.dataset import FINGERPRINTS

SEED = 20261116


def distance(noised: dict, reference: dict) -> float:
    cells = [
        ((noised[stratum][name] - target[name]) / max(abs(target[name]), 1e-6)) ** 2
        for stratum, target in reference.items()
        if stratum in noised
        for name in STATISTICS
    ]
    return float(np.mean(cells))


class CalibrateCLI(CLISettings):
    model_config = describe(
        "Recalibrates the cross-encoder's bit noise on the merged-64 joint model's "
        "blended class-2 bits (bit-noise.md's operator under the training draw, "
        "strength a molecule and step from half to full --bit-noise): scans the "
        "maximum strength and reads, for novel and relative molecules apart, the top-64 "
        "recall, false mass and confident false tokens (p at least .5) of the source "
        "set (the in-sample tier B control) against each reference set (tier A, "
        "validation) with squared relative gaps; the output bit_noise is the "
        "strength with the smallest mean gap to both references, the best strength "
        "against each reference alone beside it; writes the report"
    )

    source: Path = Field(description="Set directory whose bits are noised")
    references: tuple[Path, ...] = Field(description="Set directories to match")
    output: Path = Field(description="JSON report to write")
    config: Path = Field(default=LOCAL_CONFIG, description="Resolved config")
    molecules: int = Field(default=4000, description="Molecules read per set")
    draws: int = Field(default=4, description="Noise draws per molecule and strength")
    maximum: float = Field(default=1.5, description="Largest strength scanned")
    step: float = Field(default=0.05, description="Strength step")
    pack: str = Field(description="Joint pack name of every set")
    seed: int = Field(default=SEED, description="Random seed")
    threads: int = Field(default=4, description="Torch threads")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        labelled = np.load(
            load_config(self.config).structures_dir / FINGERPRINTS, mmap_mode="r"
        )
        source = load_bits(
            self.source,
            pack_directory(self.source, self.pack),
            labelled,
            self.molecules,
            self.seed,
        )
        targets = {}
        for path in self.references:
            found = load_bits(
                path,
                pack_directory(path, self.pack),
                labelled,
                self.molecules,
                self.seed,
            )
            targets[path.name] = stratum_means(
                molecule_statistics(found, 0.0, 1, self.seed), found.novel
            )
        grid = np.round(np.arange(0.0, self.maximum + self.step / 2, self.step), 4)
        scan, gaps = {}, {name: {} for name in targets}
        for strength in tqdm(grid, desc="strength"):
            scan[float(strength)] = stratum_means(
                molecule_statistics(source, float(strength), self.draws, self.seed),
                source.novel,
            )
            for name, target in targets.items():
                gaps[name][float(strength)] = distance(scan[float(strength)], target)
        joint = {
            strength: np.mean([gaps[name][strength] for name in gaps])
            for strength in scan
        }
        best = {name: min(values, key=values.get) for name, values in gaps.items()}
        report = {
            "bit_noise": min(joint, key=joint.get),
            "output_set_by": "mean gap to every reference, equal weight",
            "best_against_each": best,
            "source": self.source.name,
            "references": targets,
            "scan": {str(key): value for key, value in scan.items()},
            "gap_to_each": {
                name: {str(key): value for key, value in values.items()}
                for name, values in gaps.items()
            },
            "gap_joint": {str(key): float(value) for key, value in joint.items()},
        }
        self.output.write_text(json.dumps(report, indent=2))
        print(
            json.dumps({key: report[key] for key in list(report)[:4]}, indent=2),
            flush=True,
        )


if __name__ == "__main__":
    CliApp.run(CalibrateCLI)
