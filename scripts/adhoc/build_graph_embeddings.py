import hashlib
import json
import multiprocessing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import graph_hydrogens, graph_of
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import GraphConfig
from enveda_casmi.crossencoder.store import (
    GRAPH_EMBEDDINGS,
    GRAPH_KEYS,
    STRUCTURES,
    WORLDS,
    candidate_file,
    pack_directory,
)
from enveda_casmi.modeling.graph_encoder import load_graph_encoder
from enveda_casmi.provenance import git_revision

RUNS = Path("outputs/experiments/one-model-ranker")
GRAPH = GraphConfig(max_atoms=80)
MIN_ATOMS = 6
MIN_WIDTH = 16
WIDTH_STEP = 8
PAIR_BUDGET = 2**22
MAX_BATCH = 8192


def parse(smiles: list[str]) -> tuple[np.ndarray, ...]:
    RDLogger.DisableLog("rdApp.*")
    counts = np.zeros(len(smiles), np.uint8)
    links = np.zeros(len(smiles), np.int32)
    hydrogens = np.zeros(len(smiles), np.int16)
    atoms, bonds = [], []
    for place, item in enumerate(smiles):
        molecule = Chem.MolFromSmiles(item)
        found = None if molecule is None else graph_of(molecule, GRAPH)
        if found is None or len(found[0]) < MIN_ATOMS:
            continue
        counts[place] = len(found[0])
        links[place] = len(found[1]) // 3
        hydrogens[place] = sum(atom.GetTotalNumHs() for atom in molecule.GetAtoms())
        atoms.append(found[0])
        bonds.append(found[1])
    return (
        counts,
        links,
        hydrogens,
        np.frombuffer(b"".join(atoms), np.uint8),
        np.frombuffer(b"".join(bonds), np.uint8).reshape(-1, 3),
    )


def offsets(sizes: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(sizes, dtype=np.int64)])


class BuildGraphEmbeddings(CLISettings):
    model_config = describe(
        "Encodes every candidate structure listed in the ranker packs with a pretrained "
        "GraphEncoder (graph-encoder.pt): SMILES to the store's heavy-atom graph, one "
        "fused no-grad bf16 pass, molecule vectors in float16; structures outside the "
        "encoder's domain (unparsable, under 6 or over 80 heavy atoms, charged, other "
        "elements) get no row; writes embeddings.npy, keys.parquet (key, row) and manifest.json"
    )

    roots: tuple[Path, ...] = Field(
        default=tuple(
            RUNS / name / "holdout"
            for name in (
                "fold0-definitive-v2",
                "fold1-definitive",
                "fold2-definitive",
                "fold3-definitive",
                "fold4-definitive",
            )
        ),
        description="Set directories whose candidates are encoded",
    )
    pack: str = Field(default="definitive", description="Pack name in every root")
    encoder: Path = Field(
        default=Path(
            "outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt"
        ),
        description="Exported GraphEncoder",
    )
    output: Path = Field(
        default=RUNS / "graph-embeddings" / "w384-lr27",
        description="Directory to write",
    )
    processes: int = Field(default=8, gt=0, description="SMILES parsing processes")
    chunk: int = Field(default=20_000, gt=0, description="SMILES per parsing task")

    def structures(self) -> pl.DataFrame:
        parts = []
        for root in self.roots:
            pack = pack_directory(root, self.pack)
            sids = pl.concat(
                [
                    pl.scan_parquet(pack / candidate_file(world)).select("sid")
                    for world in range(len(WORLDS))
                ]
            ).unique()
            parts.append(
                sids.join(
                    pl.scan_parquet(root / STRUCTURES).select("sid", "key", "smiles"),
                    on="sid",
                ).select("key", "smiles")
            )
        return pl.concat(parts).unique("key", keep="first").sort("key").collect()

    def graphs(self, smiles: list[str]) -> tuple[np.ndarray, ...]:
        chunks = [
            smiles[start : start + self.chunk]
            for start in range(0, len(smiles), self.chunk)
        ]
        with multiprocessing.get_context("spawn").Pool(self.processes) as pool:
            found = list(
                tqdm(pool.imap(parse, chunks), total=len(chunks), desc="graphs")
            )
        return tuple(np.concatenate(part) for part in zip(*found, strict=True))

    def cli_cmd(self) -> None:
        self.output.mkdir(parents=True, exist_ok=False)
        frame = self.structures()
        counts, links, hydrogens, atoms, bonds = self.graphs(frame["smiles"].to_list())
        atom_starts, bond_starts = offsets(counts), offsets(links)
        known = np.flatnonzero(counts)
        order = known[np.argsort(counts[known], kind="stable")]
        rows = np.full(frame.height, -1, np.int64)
        rows[order] = np.arange(len(order))
        device = torch.device("cuda")
        encoder = load_graph_encoder(self.encoder, device).eval()
        table = np.lib.format.open_memmap(
            self.output / GRAPH_EMBEDDINGS,
            mode="w+",
            dtype=np.float16,
            shape=(len(order), encoder.config.dim),
        )
        widths = np.maximum(
            MIN_WIDTH, -(-counts[order].astype(np.int64) // WIDTH_STEP) * WIDTH_STEP
        )
        start = 0
        progress = tqdm(total=len(order), desc="encode")
        while start < len(order):
            width = int(widths[start])
            size = min(MAX_BATCH, max(1, PAIR_BUDGET // (width * width)))
            stop = min(start + size, int(np.searchsorted(widths, width, "right")))
            chosen = order[start:stop]
            sizes = counts[chosen].astype(np.int64)
            count = len(chosen)
            owners = np.repeat(np.arange(count), sizes)
            places = np.arange(len(owners)) - np.repeat(offsets(sizes)[:-1], sizes)
            first = atom_starts[chosen]
            batch_atoms = np.zeros((count, width), np.int64)
            mask = np.zeros((count, width), bool)
            batch_atoms[owners, places] = atoms[np.repeat(first, sizes) + places]
            mask[owners, places] = True
            edges = links[chosen].astype(np.int64)
            edge_owners = np.repeat(np.arange(count), edges)
            edge_places = np.arange(len(edge_owners)) - np.repeat(
                offsets(edges)[:-1], edges
            )
            triples = bonds[np.repeat(bond_starts[chosen], edges) + edge_places].astype(
                np.int64
            )
            batch_bonds = np.zeros((count, width, width), np.int64)
            batch_bonds[edge_owners, triples[:, 0], triples[:, 1]] = triples[:, 2]
            batch_bonds[edge_owners, triples[:, 1], triples[:, 0]] = triples[:, 2]
            batch_hydrogens = graph_hydrogens(
                batch_atoms, batch_bonds, mask, hydrogens[chosen]
            )
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                molecule = encoder(
                    torch.from_numpy(batch_atoms).to(device),
                    torch.from_numpy(batch_bonds).to(device),
                    torch.from_numpy(batch_hydrogens).to(device),
                    torch.from_numpy(mask).to(device),
                )[0]
            table[start:stop] = molecule.float().cpu().numpy().astype(np.float16)
            progress.update(stop - start)
            start = stop
        progress.close()
        table.flush()
        frame.select("key").with_columns(
            pl.Series("row", rows).replace(-1, None)
        ).write_parquet(self.output / GRAPH_KEYS)
        (self.output / "manifest.json").write_text(
            json.dumps(
                {
                    "encoder": str(self.encoder),
                    "encoder_sha256": hashlib.sha256(
                        self.encoder.read_bytes()
                    ).hexdigest(),
                    "roots": [str(root) for root in self.roots],
                    "pack": self.pack,
                    "structures": frame.height,
                    "encoded": len(order),
                    "dim": encoder.config.dim,
                    "git_revision": git_revision(),
                    "built": datetime.now(UTC).isoformat(),
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    CliApp.run(BuildGraphEmbeddings)
