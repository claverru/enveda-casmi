import json
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
import rdkit
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import RULE_VERSIONS, load_config
from enveda_casmi.data.dataset import ATOM_COUNTS, FORMULAS, STRUCTURES, CompactGraphs
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.formula_pool import MEMORY_FORMULAS, MODEL
from enveda_casmi.inference.member_names import KEYS, MANIFEST, OFFSETS, SMILES, encoded
from enveda_casmi.inference.retrieval import GRAPH_CHUNK, ROWS, decoded_chunk


def parquet_names(path: Path, rows: np.ndarray) -> list[tuple]:
    table = pl.read_parquet(path, columns=["smiles", "metric_key"])[rows.tolist()]
    return list(zip(table["smiles"], table["metric_key"], strict=True))


class BuildMemberNamesCLI(CLISettings):
    model_config = describe(
        "Write the name of every formula-pool entry (bundle labelled structures, "
        "structure pool, retrieval rows, in FormulaPool order) for the global ids "
        "[start, stop): labelled and rows names from their structures.parquet, pool "
        "names decoded from the graphs as graph_names does (SMILES of the decoded "
        "graph, metric key of that SMILES); keys.npy (S14, empty when unnamed), "
        "offsets.npy and smiles.npy (UTF-8 bytes), for FormulaPool.members"
    )

    bundle: Path = Field(description="Exported bundle directory")
    pool: Path = Field(description="Structure pool directory")
    retrieval: Path = Field(description="Retrieval cache directory")
    output: Path = Field(description="Directory to write")
    start: int = Field(default=0, description="First global id")
    stop: int | None = Field(default=None, description="End global id, all if unset")
    workers: int = Field(default=multiprocessing.cpu_count(), description="Decoders")

    def cli_cmd(self) -> None:
        state = torch.load(
            self.bundle / MODEL, map_location="cpu", weights_only=True, mmap=True
        )
        labelled = len(state[MEMORY_FORMULAS])
        size = len(np.load(self.pool / ATOM_COUNTS, mmap_mode="r"))
        total = labelled + size + len(np.load(self.retrieval / ROWS / FORMULAS))
        stop = total if self.stop is None else min(self.stop, total)
        ids = np.arange(self.start, stop)
        names = parquet_names(self.bundle / STRUCTURES, ids[ids < labelled])
        inside = ids[(ids >= labelled) & (ids < labelled + size)] - labelled
        retrieval.DECODING["graphs"] = CompactGraphs(
            self.pool, load_config(self.bundle / "config.yaml").fingerprint.bits
        )
        chunks = [
            inside[first : first + GRAPH_CHUNK]
            for first in range(0, len(inside), GRAPH_CHUNK)
        ]
        with multiprocessing.get_context("fork").Pool(self.workers) as workers:
            for part in tqdm(
                workers.imap(decoded_chunk, chunks),
                total=len(chunks),
                desc="pool names",
                mininterval=60,
            ):
                names.extend(part)
        names += parquet_names(
            self.retrieval / ROWS / STRUCTURES,
            ids[ids >= labelled + size] - labelled - size,
        )
        keys, lengths, blob = encoded(names)
        self.output.mkdir(parents=True, exist_ok=True)
        np.save(self.output / KEYS, keys)
        np.save(self.output / OFFSETS, np.concatenate(([0], np.cumsum(lengths))))
        np.save(self.output / SMILES, blob)
        (self.output / MANIFEST).write_text(
            json.dumps(
                {
                    "kind": "member-names",
                    "rule": RULE_VERSIONS["member-names"],
                    "start": self.start,
                    "stop": stop,
                    "total": total,
                    "named": int((keys != b"").sum()),
                    "rdkit": rdkit.__version__,
                    "bundle": self.bundle.name,
                    "pool": self.pool.name,
                    "retrieval": self.retrieval.name,
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    CliApp.run(BuildMemberNamesCLI)
