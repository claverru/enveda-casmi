import json
from pathlib import Path

import h5py
import numpy as np
from pydantic import ConfigDict, Field
from tqdm import tqdm

from enveda_casmi.config import ConfigOptions, load_config, parse_experiment_arguments

BLOCK = 81_938


class GemsOptions(ConfigOptions):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Convert a GeMS HDF5 file of unlabelled spectra into "
            "memory-mapped peak arrays for encoder pretraining, keeping the strongest "
            "peaks up to the precursor plus the margin, as the labelled spectra cache does"
        }
    )

    source: Path = Field(description="GeMS HDF5 file")
    output: Path = Field(description="Folder to write the arrays into")


def strongest(
    spectra: np.ndarray, precursors: np.ndarray, peaks: int, margin: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mzs, intensities = spectra[:, 0], spectra[:, 1]
    valid = (mzs > 0) & (mzs <= precursors[:, None] + margin)
    order = np.argsort(np.where(valid, -intensities, np.inf), axis=1, kind="stable")
    order = order[:, :peaks]
    kept = np.take_along_axis(valid, order, axis=1)
    chosen_mzs = np.where(kept, np.take_along_axis(mzs, order, axis=1), 0)
    chosen = np.where(kept, np.take_along_axis(intensities, order, axis=1), 0)
    return (
        chosen_mzs.astype(np.float32),
        chosen.astype(np.float32),
        kept.sum(axis=1).astype(np.int16),
    )


def main() -> None:
    args, overrides = parse_experiment_arguments(GemsOptions)
    config = load_config(args.config, overrides=overrides).spectra
    args.output.mkdir(parents=True, exist_ok=False)
    with h5py.File(args.source, "r") as source:
        total = len(source["precursor_mz"])
        shape = (total, config.max_peaks)
        mzs = np.lib.format.open_memmap(
            args.output / "mzs.npy", "w+", np.float32, shape
        )
        intensities = np.lib.format.open_memmap(
            args.output / "intensities.npy", "w+", np.float32, shape
        )
        counts = np.zeros(total, dtype=np.int16)
        precursors = source["precursor_mz"][:].astype(np.float32)
        for start in tqdm(range(0, total, BLOCK), desc="GeMS blocks"):
            stop = min(start + BLOCK, total)
            block = source["spectrum"][start:stop]
            found = strongest(
                block, precursors[start:stop], config.max_peaks, config.precursor_margin
            )
            mzs[start:stop], intensities[start:stop], counts[start:stop] = found
        mzs.flush()
        intensities.flush()
    np.save(args.output / "counts.npy", counts)
    np.save(args.output / "precursors.npy", precursors)
    manifest = {
        "source": str(args.source.resolve()),
        "spectra": total,
        "max_peaks": config.max_peaks,
        "precursor_margin": config.precursor_margin,
        "spectra_with_min_peaks": int((counts >= config.min_peaks).sum()),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
