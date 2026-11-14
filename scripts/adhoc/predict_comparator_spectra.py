import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.dataset import INTENSITIES, MZS
from enveda_casmi.glacier.training import load_finetuned, predict_conditioned

RELEASED_ADDUCT = "[M+H]+"
RELEASED_INSTRUMENT = "Orbitrap"
ROWS = "rows.parquet"
MANIFEST = "manifest.json"
STATS = "stats.json"


class PredictCLI(CLISettings):
    model_config = describe(
        "Bet 2 of the forward-model bets, step 2 of 4, project environment, GPU: "
        "GLACIER spectra (plain-torch port) for the union of the conditions.parquet "
        "files of build_comparator_queries.py at each --energies value. With "
        "--finetuned, a fine-tune's Lightning checkpoint on top of the released "
        "weights, every condition with its own adduct and instrument class; without "
        "it the released weights, [M+H]+ conditions only, Orbitrap for every "
        "instrument (as the released-weight probes). Writes shard-NNNN folders of "
        "--shard structures (mzs.npy, intensities.npy rows × 100, rows.parquet with "
        "smiles, adduct, instrument, energy, count), each written to a .partial "
        "folder and renamed, so a restart skips finished shards; manifest.json at the "
        "end"
    )

    queries: tuple[Path, ...] = Field(
        description="Folders of build_comparator_queries.py"
    )
    released: Path = Field(description="Slim released GLACIER weights")
    finetuned: Path | None = Field(
        default=None,
        description="Lightning checkpoint of a GLACIER fine-tune, loaded on top of "
        "the released weights",
    )
    output: Path = Field(description="Directory to write")
    energies: tuple[float, ...] = Field(
        default=(20.0, 40.0), description="Collision energies"
    )
    shard: int = Field(default=20_000, description="Structures per shard")
    batch: int = Field(default=64, description="GLACIER batch")
    workers: int = Field(default=8, description="Featurization processes")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        run(self)


def conditions(cli: PredictCLI) -> pl.DataFrame:
    found = pl.concat(
        [pl.read_parquet(folder / "conditions.parquet") for folder in cli.queries]
    )
    if cli.finetuned is None:
        found = found.filter(pl.col("adduct") == RELEASED_ADDUCT).with_columns(
            instrument=pl.lit(RELEASED_INSTRUMENT)
        )
    return found.unique().sort("smiles", "adduct", "instrument")


def write_shard(cli: PredictCLI, model, part: pl.DataFrame, target: Path) -> None:
    grid = pl.DataFrame({"energy": list(cli.energies)}, schema={"energy": pl.Float32})
    part = part.join(grid, how="cross").sort("smiles", "adduct", "instrument", "energy")
    mzs, heights = predict_conditioned(
        model,
        part["smiles"].to_list(),
        part["energy"].cast(pl.Float64).to_list(),
        part["adduct"].to_list(),
        part["instrument"].to_list(),
        cli.batch,
        torch.device(cli.device),
        workers=cli.workers,
    )
    counts = (heights > 0).sum(axis=1).astype(np.int16)
    staging = target.with_name(target.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    np.save(staging / MZS, mzs)
    np.save(staging / INTENSITIES, heights)
    part.with_columns(count=pl.Series(counts)).write_parquet(staging / ROWS)
    stats = {
        "structures": part["smiles"].n_unique(),
        "spectra": part.height,
        "empty": int((counts == 0).sum()),
    }
    (staging / STATS).write_text(json.dumps(stats) + "\n")
    staging.rename(target)


def run(cli: PredictCLI) -> None:
    found = conditions(cli)
    structures = found["smiles"].unique(maintain_order=True)
    device = torch.device(cli.device)
    model = load_finetuned(cli.finetuned, cli.released, device)
    cli.output.mkdir(parents=True, exist_ok=True)
    starts = range(0, len(structures), cli.shard)
    for number, start in enumerate(tqdm(starts, desc="shards")):
        target = cli.output / f"shard-{number:04d}"
        if target.exists():
            continue
        chosen = structures.slice(start, cli.shard).implode()
        write_shard(cli, model, found.filter(pl.col("smiles").is_in(chosen)), target)
    shards = [
        json.loads(path.read_text())
        for path in sorted(cli.output.glob(f"shard-*/{STATS}"))
    ]
    totals = {name: sum(item[name] for item in shards) for name in shards[0]}
    totals.update(
        queries=[str(folder.resolve()) for folder in cli.queries],
        conditions=found.height,
        energies=list(cli.energies),
        released=str(cli.released.resolve()),
        finetuned=None if cli.finetuned is None else str(cli.finetuned.resolve()),
        instrument="per condition" if cli.finetuned else RELEASED_INSTRUMENT,
        shards=len(starts),
    )
    (cli.output / MANIFEST).write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    CliApp.run(PredictCLI)
