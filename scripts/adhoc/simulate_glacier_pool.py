import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import SHIFTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import INTENSITIES, MZS, STRUCTURES
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.model import Glacier, predict_spectra
from enveda_casmi.glacier.training import load_finetuned, predict_conditioned
from enveda_casmi.inference import retrieval

RELEASED_ADDUCTS = ("[M+H]+",)
ROWS = "rows.parquet"
FINGERPRINTS = "fingerprints.npy"
FORMULAS = "formulas.npy"
MANIFEST = "manifest.json"
STATS = "stats.json"


class SimulateCLI(CLISettings):
    model_config = describe(
        "Bet 3 step 1: GLACIER spectra for the COCONUT members of the retrieval "
        "pool's graph part within a neutral-mass window, with the project's "
        "plain-torch port: the released weights ([M+H]+ only), or a fine-tune "
        "checkpoint on top of them for any of its adducts. Pool members whose metric "
        "key belongs to a fold-0 labelled structure are dropped. Writes shard-NNNN "
        "folders (mzs.npy, intensities.npy rows × 100, rows.parquet with pool_id, "
        "structure, smiles, metric_key, adduct, energy, precursor_mz, count; "
        "fingerprints.npy packed and "
        "formulas.npy per structure) and skips finished shards on a restart"
    )

    config: Path = Field(
        description="Experiment YAML file (pool and fingerprint settings)"
    )
    checkpoint: Path = Field(description="Slim released GLACIER weights")
    finetuned: Path | None = Field(
        default=None,
        description="Lightning checkpoint of a GLACIER fine-tune, loaded on top of "
        "the released weights",
    )
    adducts: tuple[str, ...] = Field(
        default=RELEASED_ADDUCTS, description="Adducts to simulate"
    )
    output: Path = Field(description="Directory to write")
    energies: tuple[float, ...] = Field(
        default=(20.0, 40.0), description="Collision energies"
    )
    instrument: str = Field(default="Orbitrap", description="GLACIER instrument input")
    min_mass: float = Field(default=100.0, description="Lowest neutral mass")
    max_mass: float = Field(default=1500.0, description="Highest neutral mass")
    shard: int = Field(default=20_000, description="Structures per shard")
    batch: int = Field(default=64, description="GLACIER batch")
    workers: int = Field(default=8, description="Featurization and decoding processes")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        run(self)


def held_keys(config) -> set[str]:
    return set(
        pl.read_parquet(
            config.structures_dir / STRUCTURES, columns=["metric_key", "split_hash"]
        )
        .filter(pl.col("split_hash") % config.validation.fold_count == 0)["metric_key"]
        .to_list()
    )


def predicted(cli: SimulateCLI, model: Glacier, texts: list[str]) -> tuple:
    conditions = [(adduct, energy) for adduct in cli.adducts for energy in cli.energies]
    smiles = [text for text in texts for _ in conditions]
    adducts = [adduct for _ in texts for adduct, _ in conditions]
    energies = [energy for _ in texts for _, energy in conditions]
    device = torch.device(cli.device)
    if cli.finetuned is None:
        mzs, heights = predict_spectra(
            model, smiles, energies, cli.instrument, cli.batch, device, cli.workers
        )
    else:
        mzs, heights = predict_conditioned(
            model,
            smiles,
            energies,
            adducts,
            [cli.instrument] * len(smiles),
            cli.batch,
            device,
            workers=cli.workers,
        )
    return smiles, adducts, energies, mzs, heights


def write_shard(
    cli: SimulateCLI, pool, model: Glacier, ids: np.ndarray, held: set, target: Path
) -> None:
    names = retrieval.graph_names(pool.graphs, ids)
    kept, texts, keys = [], [], []
    for pool_id, (smiles, key) in zip(ids.tolist(), names, strict=True):
        if smiles is None or key is None or key in held:
            continue
        canonical = canonical_smiles(smiles)
        if canonical is None:
            continue
        kept.append(pool_id)
        texts.append(canonical)
        keys.append(key)
    kept = np.array(kept, dtype=np.int64)
    smiles, adducts, energies, mzs, heights = predicted(cli, model, texts)
    repeat = len(cli.adducts) * len(cli.energies)
    staging = target.with_name(target.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    np.save(staging / MZS, mzs)
    np.save(staging / INTENSITIES, heights)
    np.save(
        staging / FINGERPRINTS,
        np.packbits(pool.fingerprints(kept).astype(np.uint8), axis=1),
    )
    np.save(staging / FORMULAS, pool.formulas(kept).astype(np.int16))
    pl.DataFrame(
        {
            "pool_id": np.repeat(kept, repeat),
            "structure": np.repeat(np.arange(len(kept), dtype=np.int32), repeat),
            "smiles": smiles,
            "metric_key": [key for key in keys for _ in range(repeat)],
            "adduct": adducts,
            "energy": np.array(energies, dtype=np.float32),
            "precursor_mz": (
                np.repeat(pool.masses[kept], repeat)
                + np.array([SHIFTS[adduct] for adduct in adducts])
            ).astype(np.float32),
            "count": (heights > 0).sum(axis=1).astype(np.int16),
        }
    ).write_parquet(staging / ROWS)
    stats = {
        "drawn": len(ids),
        "kept": len(kept),
        "held_out": sum(key in held for _, key in names),
        "spectra": len(smiles),
        "empty": int(((heights > 0).sum(axis=1) == 0).sum()),
    }
    (staging / STATS).write_text(json.dumps(stats) + "\n")
    staging.rename(target)


def run(cli: SimulateCLI) -> None:
    config = load_config(cli.config)
    retrieval.DECODE_WORKERS = cli.workers
    device = torch.device(cli.device)
    pool = retrieval.RetrievalPool(
        config.pretraining_dir, config.retrieval_dir, config.fingerprint.bits, device
    )
    masses = pool.masses[: pool.size]
    coconut = np.load(config.retrieval_dir / "pool" / "coconut.npy", mmap_mode="r")
    members = np.flatnonzero(
        (masses >= cli.min_mass) & (masses <= cli.max_mass) & (np.asarray(coconut) > 0)
    )
    if cli.finetuned is None and cli.adducts != RELEASED_ADDUCTS:
        raise ValueError(f"the released weights simulate only {RELEASED_ADDUCTS}")
    held = held_keys(config)
    model = (
        Glacier.load(cli.checkpoint, device)
        if cli.finetuned is None
        else load_finetuned(cli.finetuned, cli.checkpoint, device)
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    starts = range(0, len(members), cli.shard)
    for number, start in enumerate(tqdm(starts, desc="shards")):
        target = cli.output / f"shard-{number:04d}"
        if not target.exists():
            write_shard(
                cli, pool, model, members[start : start + cli.shard], held, target
            )
    shards = [
        json.loads(path.read_text())
        for path in sorted(cli.output.glob(f"shard-*/{STATS}"))
    ]
    totals = {name: sum(item[name] for item in shards) for name in shards[0]}
    totals.update(
        members=len(members),
        adducts=list(cli.adducts),
        energies=list(cli.energies),
        instrument=cli.instrument,
        checkpoint=str(cli.checkpoint.resolve()),
        finetuned=None if cli.finetuned is None else str(cli.finetuned.resolve()),
        shards=len(starts),
    )
    (cli.output / MANIFEST).write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    CliApp.run(SimulateCLI)
