import itertools
import json
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import canonical_molecule, graph_of, packed_fingerprint
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config

WORKERS = 12
CHUNK = 2_000
STATE = {}


class CandidatesCLI(CLISettings):
    model_config = describe(
        "Turns mined negatives (mine_isomer_negatives.py, truth at slot 0) into the "
        "rank-loss candidate cache, CPU only: every candidate, the truth included, is "
        "parsed from its SMILES the same way (canonical tautomer, graph_of, packed "
        "Morgan fingerprint), so no candidate carries a trace of its source; "
        "candidates that fail are dropped, and a structure whose truth fails or that "
        "keeps no negative is dropped. Writes candidates.npz and manifest.json"
    )

    config: Path = Field(description="Experiment YAML file")
    negatives: tuple[Path, ...] = Field(description="negatives.parquet files")
    output: Path = Field(description="Directory to write")

    def cli_cmd(self) -> None:
        run(self)


def parsed(smiles: list[str]) -> list[tuple | None]:
    config = STATE["config"]
    found = []
    for text in smiles:
        molecule = canonical_molecule(text)
        graph = None if molecule is None else graph_of(molecule, config.graph)
        if graph is None:
            found.append(None)
            continue
        atoms, bonds = graph
        found.append(
            (
                np.frombuffer(atoms, dtype=np.uint8),
                np.frombuffer(bonds, dtype=np.uint8).reshape(-1, 3),
                packed_fingerprint(molecule, config.fingerprint),
            )
        )
    return found


def run(cli: CandidatesCLI) -> None:
    STATE["config"] = load_config(cli.config)
    frame = (
        pl.concat([pl.read_parquet(path) for path in cli.negatives])
        .unique(["structure", "slot"])
        .sort("structure", "slot")
    )
    smiles = frame["smiles"].to_list()
    chunks = [smiles[start : start + CHUNK] for start in range(0, len(smiles), CHUNK)]
    with multiprocessing.get_context("fork").Pool(WORKERS) as workers:
        graphs = [
            item
            for part in tqdm(
                workers.imap(parsed, chunks), total=len(chunks), desc="parsing"
            )
            for item in part
        ]
    structures, offsets = [], [0]
    atoms, atom_offsets, bonds, bond_offsets, fingerprints = [], [0], [], [0], []
    starts = np.flatnonzero(
        np.r_[True, np.diff(frame["structure"].to_numpy()) != 0]
    ).tolist() + [frame.height]
    slots = frame["slot"].to_numpy()
    for start, end in itertools.pairwise(starts):
        kept = [index for index in range(start, end) if graphs[index] is not None]
        if not kept or kept[0] != start or slots[start] != 0 or len(kept) < 2:
            continue
        structures.append(int(frame["structure"][start]))
        for index in kept:
            elements, edges, bits = graphs[index]
            atoms.append(elements)
            atom_offsets.append(atom_offsets[-1] + len(elements))
            bonds.append(edges)
            bond_offsets.append(bond_offsets[-1] + len(edges))
            fingerprints.append(bits)
        offsets.append(offsets[-1] + len(kept))
    cli.output.mkdir(parents=True, exist_ok=True)
    np.savez(
        cli.output / "candidates.npz",
        structures=np.array(structures, dtype=np.int64),
        offsets=np.array(offsets, dtype=np.int64),
        atoms=np.concatenate(atoms),
        atom_offsets=np.array(atom_offsets, dtype=np.int64),
        bonds=np.concatenate(bonds),
        bond_offsets=np.array(bond_offsets, dtype=np.int64),
        fingerprints=np.stack(fingerprints),
    )
    summary = {
        "negatives": [str(path) for path in cli.negatives],
        "structures": len(structures),
        "candidates": offsets[-1],
        "dropped_candidates": sum(item is None for item in graphs),
    }
    (cli.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    CliApp.run(CandidatesCLI)
