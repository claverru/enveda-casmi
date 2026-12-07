import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem
from rdkit.Chem import rdMolHash
from tqdm import tqdm

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.derivatives import (
    _STATE,
    DELTA_ARR,
    DELTA_RXN_INDICES,
    DERIV_MAX_PRODUCTS,
    DERIV_MIN_TOL,
    DERIV_PPM,
    _expand_chunk,
    _init_expand_pool,
)
from enveda_casmi.crossencoder.store import MOLECULES, PROBABILITIES
from enveda_casmi.data.dataset import CompactGraphs
from enveda_casmi.inference import retrieval

MASKED = 1
SETTINGS = {"today": (0.55, 40, 20), "wide": (0.45, 100, 35)}
SOURCES = ("labelled, other libraries", "labelled, enveda-180 only", "COCONUT pool")
GRAPH = rdMolHash.HashFunction.ElementGraph
ERRORS = (ValueError, RuntimeError, TypeError)


def makes_truth(parent: str, delta: int, graph: str, truth: str, keys: dict) -> bool:
    molecule = Chem.MolFromSmiles(parent)
    if molecule is None:
        return False
    for reaction in DELTA_RXN_INDICES[delta]:
        try:
            products = _STATE["rxns"][reaction].RunReactants(
                (molecule,), maxProducts=DERIV_MAX_PRODUCTS
            )
        except ERRORS:
            continue
        for product in products:
            if len(product) != 1:
                continue
            try:
                Chem.SanitizeMol(product[0])
                Chem.RemoveStereochemistry(product[0])
                if rdMolHash.MolHash(product[0], GRAPH) != graph:
                    continue
                text = Chem.MolToSmiles(product[0])
            except ERRORS:
                continue
            if text not in keys:
                keys[text] = metric_key(text)
            if keys[text] == truth:
                return True
    return False


def funnel(task: dict) -> dict:
    pairs = task["pairs"]
    cosines = np.array([pair[2] for pair in pairs], dtype=np.float32)
    molecule = Chem.MolFromSmiles(task["smiles"])
    Chem.RemoveStereochemistry(molecule)
    graph = rdMolHash.MolHash(molecule, GRAPH)
    keys: dict = {}
    hits = {
        index
        for index, (parent, delta, _, _) in enumerate(pairs)
        if makes_truth(parent, delta, graph, task["key"], keys)
    }
    row = {
        "molecule": task["molecule"],
        "pairs": len(pairs),
        "oracle": bool(hits),
        "oracle_cosine": max((float(cosines[index]) for index in hits), default=None),
    }
    for code, source in enumerate(SOURCES):
        row[f"oracle: {source}"] = any(pairs[index][3] == code for index in hits)
    order = np.argsort(-cosines, kind="stable")
    for name, (floor, parents, rows) in SETTINGS.items():
        kept = [int(index) for index in order if cosines[index] >= floor][:parents]
        _STATE["top_k"] = rows
        listed = _expand_chunk(
            [(task["molecule"], [pairs[index][:3] for index in kept])]
        )
        found = [metric_key(text) for text in listed[0][1]]
        row[f"{name}_parents"] = len(kept)
        row[f"{name}_parent_kept"] = any(index in hits for index in kept)
        row[f"{name}_rows"] = len(found)
        row[f"{name}_rank"] = (
            found.index(task["key"]) + 1 if task["key"] in found else None
        )
    return row


class RecallCLI(CLISettings):
    model_config = describe(
        "CPU only: how many class-3 natural-product truths of a fold pack can the 1-step "
        "derivative channel list? Per molecule: whether any parent (labelled or COCONUT "
        "pool, no cosine cut) yields the truth, whether such a parent survives the "
        "parent cut and the truth the product cut at today's and the wider settings, "
        "and the rows the channel adds"
    )

    root: Path = Field(description="Fold set folder")
    pack: str = Field(default="definitive", description="Pack name under packs/")
    read: Path = Field(description="A fold-0 read parquet; its molecules are checked")
    output: Path = Field(description="Per-molecule funnel parquet")
    config: Path = Field(default=Path("configs/baseline.yaml"), description="Config")
    pool: Path = Field(
        default=Path("data/prepared/pretraining-v1.1-da70167cce11"),
        description="Structure pool",
    )
    retrieval_dir: Path = Field(
        default=Path("data/prepared/retrieval-v1-62af54aa18f0"),
        description="Retrieval cache",
    )
    train: Path = Field(default=Path("data/raw/train.parquet"), description="Labels")
    workers: int = Field(default=4, description="CPU worker processes")
    limit: int | None = Field(default=None, description="First molecules only")

    def cli_cmd(self) -> None:
        config = load_config(self.config)
        pack = self.root / "packs" / self.pack
        read = pl.scan_parquet(self.read).select("molecule").unique().collect()
        molecules = (
            pl.read_parquet(self.root / MOLECULES)
            .with_row_index("molecule")
            .with_columns(pl.col("molecule").cast(pl.Int32))
            .filter(
                (pl.col("inner_fold") == 0)
                & (
                    (pl.col("novel") & ~pl.col("massspecgym_train") & pl.col("coconut"))
                    | pl.col("np_examples")
                )
            )
            .join(read.with_columns(pl.col("molecule").cast(pl.Int32)), on="molecule")
            .sort("molecule")
        )
        if self.limit is not None:
            molecules = molecules.head(self.limit)
        labelled = pl.read_parquet(
            config.structures_dir / "structures.parquet",
            columns=["structure", "metric_key", "smiles", "mass"],
        )
        other = (
            pl.scan_parquet(self.train)
            .filter(pl.col("ingest_lib") != "enveda-180")
            .select(metric_key=pl.col("inchikey14"))
            .unique()
            .collect()
            .with_columns(other=pl.lit(True))
        )
        labelled = labelled.join(other, on="metric_key", how="left").sort("structure")
        smiles = labelled["smiles"].to_list()
        packed = np.load(config.structures_dir / "fingerprints.npy", mmap_mode="r")
        coconut = np.flatnonzero(
            np.load(self.retrieval_dir / "pool" / "coconut.npy", mmap_mode="r") > 0
        )
        pool_masses = np.load(self.root / "pool_masses.npy", mmap_mode="r")
        masses = np.concatenate(
            [labelled["mass"].to_numpy(), np.asarray(pool_masses[coconut], np.float64)]
        )
        source = np.concatenate(
            [
                np.where(labelled["other"].fill_null(False).to_numpy(), 0, 1),
                np.full(len(coconut), 2),
            ]
        )
        order = np.argsort(masses, kind="stable")
        ordered = masses[order]
        graphs = CompactGraphs(self.pool, config.fingerprint.bits)
        probabilities = np.load(pack / PROBABILITIES, mmap_mode="r")
        truths = labelled["smiles"].to_numpy()[molecules["structure"].to_numpy()]
        picked = []
        for row, mass in zip(
            molecules["molecule"].to_list(), molecules["mass"].to_list(), strict=True
        ):
            tolerance = max(mass * DERIV_PPM * 1e-6, DERIV_MIN_TOL)
            targets = mass - DELTA_ARR
            lows = np.searchsorted(ordered, targets - tolerance, side="left")
            highs = np.searchsorted(ordered, targets + tolerance, side="right")
            members = np.concatenate(
                [order[low:high] for low, high in zip(lows, highs, strict=True)]
            )
            deltas = np.repeat(np.arange(len(DELTA_ARR)), np.maximum(highs - lows, 0))
            bits = np.empty((len(members), config.fingerprint.bits), dtype=np.float32)
            known = members < len(smiles)
            bits[known] = np.unpackbits(packed[np.sort(members[known])], axis=1)[
                np.argsort(np.argsort(members[known]))
            ]
            bits[~known] = graphs.fingerprints(coconut[members[~known] - len(smiles)])
            query = np.asarray(probabilities[row, MASKED], dtype=np.float32).clip(
                1e-6, 1.0 - 1e-6
            )
            cosine = (bits @ (query / np.linalg.norm(query))) / np.sqrt(
                np.maximum(bits.sum(1), 1.0)
            )
            picked.append((members, deltas, cosine))
        wanted = np.unique(
            np.concatenate(
                [members[members >= len(smiles)] for members, _, _ in picked]
            )
        )
        retrieval.DECODE_WORKERS = self.workers
        names = dict(
            zip(
                wanted.tolist(),
                [
                    item[0] if item else None
                    for item in retrieval.graph_names(
                        graphs, coconut[wanted - len(smiles)]
                    )
                ],
                strict=True,
            )
        )
        del graphs
        tasks = []
        for (members, deltas, cosine), row, key, truth in zip(
            picked,
            molecules["molecule"].to_list(),
            molecules["metric_key"].to_list(),
            truths.tolist(),
            strict=True,
        ):
            pairs = [
                (
                    smiles[member] if member < len(smiles) else names[member],
                    delta,
                    value,
                    code,
                )
                for member, delta, value, code in zip(
                    members.tolist(),
                    deltas.tolist(),
                    cosine.tolist(),
                    source[members].tolist(),
                    strict=True,
                )
            ]
            tasks.append(
                {
                    "molecule": row,
                    "key": key,
                    "smiles": truth,
                    "pairs": [pair for pair in pairs if pair[0]],
                }
            )
        del picked
        with multiprocessing.get_context("spawn").Pool(
            self.workers,
            initializer=_init_expand_pool,
            initargs=(pack / PROBABILITIES, MASKED, SETTINGS["today"][2]),
        ) as pool:
            rows = list(
                tqdm(
                    pool.imap_unordered(funnel, tasks),
                    total=len(tasks),
                    desc="derivative funnel",
                )
            )
        self.output.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows, infer_schema_length=None).with_columns(
            pl.col("molecule").cast(pl.Int32)
        ).join(
            molecules.select("molecule", "novel", "coconut", "np_examples", "nearest"),
            on="molecule",
        ).sort("molecule").write_parquet(self.output)


if __name__ == "__main__":
    CliApp.run(RecallCLI)
