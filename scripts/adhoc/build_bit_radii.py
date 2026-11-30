import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import FINGERPRINTS
from enveda_casmi.provenance import write_manifest

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_joint_pipeline import bit_radii

KIND = "bit-radii"
INNER_RADIUS = 1


class BitRadiiCLI(CLISettings):
    model_config = describe(
        "Builds the radius cache of finetune_mist.py --radius-weight once, CPU: for "
        "every structure of a build_mist_annotations.py cache, the on-bits of its "
        "Morgan fingerprint whose smallest environment radius is 0 or 1 "
        "(evaluate_joint_pipeline.bit_radii). Writes masks.npy (packed like the "
        "structures' fingerprints.npy, every structure row, zero outside the cache), "
        "shares.npy (per bit, the share of the cache structures with the bit on that "
        "have it at radius 0-1) and manifest.json"
    )

    config: Path = Field(description="Experiment YAML file")
    annotations: Path = Field(description="Folder of build_mist_annotations.py")
    output: Path = Field(description="Directory to write")
    chunk: int = Field(default=4096, description="Structures per bit_radii call")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: BitRadiiCLI) -> None:
    config = load_config(cli.config)
    started = time.time()
    structures = (
        pl.read_parquet(cli.annotations / "rows.parquet", columns=["structure"])[
            "structure"
        ]
        .unique()
        .sort()
        .to_numpy()
    )
    labelled_stored = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    ann_fp = cli.annotations / FINGERPRINTS
    stored = np.load(ann_fp, mmap_mode="r") if ann_fp.exists() else labelled_stored
    structures = structures[structures < len(labelled_stored)]
    bits = config.fingerprint.bits
    masks = np.zeros(stored.shape, np.uint8)
    inner = np.zeros(bits, np.int64)
    present = np.zeros(bits, np.int64)
    mismatched = 0
    for start in tqdm(range(0, len(structures), cli.chunk), desc="radii"):
        part = structures[start : start + cli.chunk]
        radii = bit_radii(config, part)
        on = np.unpackbits(np.asarray(stored[part]), axis=1)[:, :bits].astype(bool)
        mismatched += int(((radii >= 0) != on).sum())
        close = (radii >= 0) & (radii <= INNER_RADIUS)
        masks[part] = np.packbits(close, axis=1)
        inner += close.sum(axis=0)
        present += on.sum(axis=0)
    cli.output.mkdir(parents=True, exist_ok=False)
    np.save(cli.output / "masks.npy", masks)
    shares = (inner / np.maximum(present, 1)).astype(np.float32)
    np.save(cli.output / "shares.npy", shares)
    stats = {
        "structures": len(structures),
        "on_bits": int(present.sum()),
        "inner_share_of_on_bits": float(inner.sum() / present.sum()),
        "bits_mostly_inner": int((shares >= 0.5).sum()),
        "bits_never_on": int((present == 0).sum()),
        "radius_fingerprint_mismatches": mismatched,
        "seconds": round(time.time() - started, 1),
        "settings": cli.model_dump(mode="json"),
    }
    write_manifest(
        cli.output,
        KIND,
        stats,
        inputs=[str(cli.annotations), str(config.structures_dir)],
    )
    print({key: value for key, value in stats.items() if key != "settings"})


if __name__ == "__main__":
    CliApp.run(BitRadiiCLI)
