import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.ranking import tanimoto
from scripts.adhoc.simulate_fragment_spectra import pool_smiles

SAME_MASS = 1e-6
SAME_BITS = 0.9999
WINDOW_CAP = 20_000
ISOMER_CAP = 2_000
CHUNK = 64
LIBRARY = "simulated"
STATE = {}


class PoolMineCLI(CLISettings):
    model_config = describe(
        "Mines candidate lists for simulated pool structures "
        "(simulate_fragment_spectra.py), CPU only: per drawn structure, the truth (its "
        "pool row) at slot 0, then the nearest same-formula pool rows by Tanimoto to "
        "the truth, random same-formula rows and random other-formula rows of the mass "
        "window (at most 2,000 same-formula rows sampled before ranking); rows with the "
        "truth's fingerprint are dropped. Writes "
        "negatives.parquet and molecules.parquet in the layout of "
        "mine_isomer_negatives.py (key and smiles are the decoded SMILES, library "
        "'simulated')"
    )

    config: Path = Field(description="Experiment YAML file")
    simulated: Path = Field(description="Folder of simulate_fragment_spectra.py")
    output: Path = Field(description="Folder to write")
    molecules: int = Field(default=60_000, description="Structures to draw")
    nearest: int = Field(default=16, description="Nearest isomers per structure")
    random: int = Field(default=10, description="Random isomers per structure")
    other: int = Field(default=5, description="Other-formula rows per structure")
    workers: int = Field(default=16, description="Processes")

    def cli_cmd(self) -> None:
        run(self)


def chosen(generator, values: np.ndarray, count: int) -> np.ndarray:
    if len(values) <= count:
        return values
    return generator.choice(values, count, replace=False)


def mined(start: int) -> list[tuple]:
    cli, pool, order, lows, highs, targets = (
        STATE[name] for name in ("cli", "pool", "order", "lows", "highs", "targets")
    )
    generator = np.random.default_rng([STATE["seed"], start])
    torch.set_num_threads(1)
    listed = []
    for offset, structure in enumerate(targets[start : start + CHUNK]):
        place = start + offset
        window = order[lows[place] : highs[place]]
        window = window[window != structure]
        window = chosen(generator, window, WINDOW_CAP)
        same = np.abs(pool.masses[window] - pool.masses[structure]) < SAME_MASS
        isomers = chosen(generator, window[same], ISOMER_CAP)
        truth = pool.fingerprints(np.array([structure])).astype(bool)
        if len(isomers):
            similarity = tanimoto(pool.fingerprints(isomers).astype(bool), truth)[:, 0]
            keep = similarity < SAME_BITS
            isomers, similarity = isomers[keep], similarity[keep]
        else:
            similarity = np.zeros(0)
        ranked = np.argsort(-similarity, kind="stable")
        near = ranked[: cli.nearest]
        rest = chosen(generator, ranked[cli.nearest :], cli.random)
        others = chosen(generator, window[~same], cli.other)
        rows = [(int(structure), "truth", 1.0)]
        rows += [(int(isomers[i]), "nearest", float(similarity[i])) for i in near]
        rows += [(int(isomers[i]), "random", float(similarity[i])) for i in rest]
        rows += [(int(item), "other formula", -1.0) for item in others]
        if len(rows) > 1:
            listed.append((int(structure), rows))
    ids = np.array(sorted({item for _, rows in listed for item, _, _ in rows}))
    names = dict(zip(ids.tolist(), pool_smiles(pool, ids), strict=True))
    found = []
    for structure, rows in listed:
        if names[structure] is None:
            continue
        slot = 0
        for item, kind, value in rows:
            name = names[item]
            if name is None:
                continue
            found.append((structure, slot, kind, "pool", item, name, name, value))
            slot += 1
    return found


def run(cli: PoolMineCLI) -> None:
    config = load_config(cli.config)
    cli.output.mkdir(parents=True, exist_ok=False)
    generator = np.random.default_rng(config.seed)
    pool = retrieval.RetrievalPool(
        config.pretraining_dir,
        config.retrieval_dir,
        config.fingerprint.bits,
        torch.device("cpu"),
    )
    simulated = np.load(cli.simulated / "pool_ids.npy")
    targets = np.sort(generator.choice(simulated, cli.molecules, replace=False))
    order = np.argsort(pool.masses[: pool.size], kind="stable")
    lows, highs = retrieval.window(
        pool.masses[: pool.size][order],
        pool.masses[targets],
        config.generation.mass_tolerance_ppm,
    )
    STATE.update(
        cli=cli,
        pool=pool,
        order=order,
        lows=lows,
        highs=highs,
        targets=targets,
        seed=config.seed,
    )
    starts = range(0, len(targets), CHUNK)
    with multiprocessing.get_context("fork").Pool(cli.workers) as workers:
        records = [
            row
            for part in tqdm(
                workers.imap(mined, starts), total=len(starts), desc="mining"
            )
            for row in part
        ]
    frame = pl.DataFrame(
        records,
        schema={
            "structure": pl.Int64,
            "slot": pl.Int32,
            "kind": pl.String,
            "source": pl.String,
            "id": pl.Int64,
            "key": pl.String,
            "smiles": pl.String,
            "tanimoto": pl.Float64,
        },
        orient="row",
    )
    frame.write_parquet(cli.output / "negatives.parquet")
    pl.DataFrame(
        {"structure": frame["structure"].unique().sort(), "library": LIBRARY}
    ).write_parquet(cli.output / "molecules.parquet")
    print(
        frame.group_by("kind").agg(pl.len(), pl.col("tanimoto").mean()),
        frame.group_by("structure").len()["len"].describe(),
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(PoolMineCLI)
