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
from enveda_casmi.data.dataset import FINGERPRINTS, FORMULAS
from enveda_casmi.mist.model import FINAL_BITS, Mist, predict
from enveda_casmi.provenance import write_manifest

sys.path.insert(0, str(Path(__file__).parent))
from finetune_mist import CROSS_FOLDS
from probe_mist_isomers import encoder_probabilities

KIND = "refiner-inputs"
TRAIN_SPLIT = 0
CHUNK = 65536


class RefinerInputsCLI(CLISettings):
    model_config = describe(
        "Builds the training inputs of train_bit_refiner.py once (GPU): for --structures "
        "random structures of a build_mist_annotations.py cache, the encoder screen's "
        "bit probabilities and top-1 formula pooled over the molecule's spectrum sets "
        "(as probe_mist_isomers.py reads validation; the kNN memory skips the "
        "molecule's own structure), and the out-of-sample MIST probabilities of the "
        "cross-fit: each structure read by the finetune_mist.py --fold checkpoint that "
        "held its fold out (structure index modulo 2), averaged over its cached "
        "spectra (true-formula annotation). Writes encoder.npy and mist.npy (float16, "
        "memory-mapped by the trainer), arrays.npz (structures, formulas, "
        "predicted_formulas, fingerprints, inner: packed radius 0-1 on-bits from "
        "build_bit_radii.py) and manifest.json"
    )

    config: Path = Field(description="Experiment YAML file")
    encoder: Path = Field(description="Lightning checkpoint of the encoder screen")
    annotations: Path = Field(description="Folder of build_mist_annotations.py")
    mists: tuple[Path, Path] = Field(
        description="finetune_mist.py --fold 0 and --fold 1 checkpoints"
    )
    radii: Path = Field(description="Folder of build_bit_radii.py")
    structures: int = Field(default=120000, description="Random structures to keep")
    output: Path = Field(description="Directory to write")
    batch: int = Field(default=512, description="MIST prediction batch")
    encoder_batch: int = Field(default=64, description="Encoder molecules per batch")
    device: str = Field(default="cuda", description="Torch device of both models")
    seed: int = Field(default=20261115, description="Seed of the structure draw")

    def cli_cmd(self) -> None:
        run(self)


def mist_means(cli: RefinerInputsCLI, structures: np.ndarray) -> np.ndarray:
    rows = pl.read_parquet(
        cli.annotations / "rows.parquet", columns=["position", "structure"]
    ).filter(pl.col("structure").is_in(structures.tolist()))
    arrays = {
        name: np.load(cli.annotations / f"{name}.npy", mmap_mode="r")
        for name in ("tokens", "intensities", "adducts")
    }
    device = torch.device(cli.device)
    models = [Mist.load(path, device) for path in cli.mists]
    sums = np.zeros((len(structures), FINAL_BITS), np.float32)
    owners = np.searchsorted(structures, rows["structure"].to_numpy())
    positions = rows["position"].to_numpy()
    folds = rows["structure"].to_numpy() % CROSS_FOLDS
    for start in tqdm(range(0, rows.height, CHUNK), desc="mist"):
        part = slice(start, start + CHUNK)
        chosen = positions[part]
        for fold, model in enumerate(models):
            mine = folds[part] == fold
            found = predict(
                model,
                np.asarray(arrays["tokens"][chosen[mine]]),
                np.asarray(arrays["intensities"][chosen[mine]]),
                np.asarray(arrays["adducts"][chosen[mine]]),
                cli.batch,
                device,
            )
            np.add.at(sums, owners[part][mine], found)
    sums /= np.maximum(np.bincount(owners, minlength=len(structures)), 1)[:, None]
    return sums


def run(cli: RefinerInputsCLI) -> None:
    started = time.time()
    config = load_config(cli.config)
    cached = (
        pl.read_parquet(cli.annotations / "rows.parquet", columns=["structure"])[
            "structure"
        ]
        .unique()
        .to_numpy()
    )
    structures = np.sort(
        np.random.default_rng(cli.seed).choice(
            cached, min(cli.structures, len(cached)), replace=False
        )
    ).astype(np.int64)
    encoded = encoder_probabilities(
        cli.encoder,
        set(structures.tolist()),
        TRAIN_SPLIT,
        torch.device(cli.device),
        cli.encoder_batch,
    )
    mist = mist_means(cli, structures)
    kept = np.array([int(structure) in encoded for structure in structures])
    names = structures[kept]
    cli.output.mkdir(parents=True, exist_ok=False)
    np.save(
        cli.output / "encoder.npy",
        np.stack([encoded[int(name)][0] for name in names]).astype(np.float16),
    )
    np.save(cli.output / "mist.npy", mist[kept].astype(np.float16))
    formulas = np.asarray(
        np.load(config.structures_dir / FORMULAS, mmap_mode="r")[names]
    )
    np.savez(
        cli.output / "arrays.npz",
        structures=names,
        formulas=formulas,
        predicted_formulas=np.stack(
            [
                np.zeros(formulas.shape[1], formulas.dtype)
                if encoded[int(name)][1] is None
                else encoded[int(name)][1]
                for name in names
            ]
        ),
        fingerprints=np.asarray(
            np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")[names]
        ),
        inner=np.asarray(np.load(cli.radii / "masks.npy", mmap_mode="r")[names]),
    )
    stats = {
        "structures": len(names),
        "dropped_without_encoder": int((~kept).sum()),
        "seconds": round(time.time() - started, 1),
        "settings": cli.model_dump(mode="json"),
    }
    write_manifest(
        cli.output,
        KIND,
        stats,
        inputs=[str(cli.encoder), *map(str, cli.mists), str(cli.annotations)],
    )
    print({key: value for key, value in stats.items() if key != "settings"})


if __name__ == "__main__":
    CliApp.run(RefinerInputsCLI)
