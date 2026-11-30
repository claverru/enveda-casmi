import json
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import SIDE_STRUCTURES, STRUCTURES
from scripts.adhoc.probe_topology_oracle import (
    CARBONYL,
    FURANOSE,
    HYDROXYL,
    SUGAR,
    ring_systems,
)

RING_LABELS = 512
HALOGENS = {"F", "Cl", "Br", "I"}
COUNTS = (
    "rings",
    "aromatic_rings",
    "hydroxyls",
    "carbonyls",
    "sugar_rings",
    "heavy_atoms",
    "carbons",
    "nitrogens",
    "oxygens",
    "sulfurs",
    "phosphorus",
    "halogens",
)


class TopologyCLI(CLISettings):
    model_config = describe(
        "Global-topology targets for the MIST fine-tune, CPU: per structure of the "
        "structures cache, the fused ring systems as a multi-label over the most "
        "frequent ring systems of the cache plus COCONUT (last label: any other ring "
        "system), twelve counts (rings, aromatic rings, hydroxyls, carbonyls, "
        "sugar-like rings, heavy atoms, C, N, O, S, P, halogens) and the COCONUT "
        "NPClassifier pathway by InChIKey first block (-1 when unknown)"
    )

    config: Path = Field(description="Experiment config")
    output: Path = Field(description="Directory to write")
    workers: int = Field(default=24, description="RDKit processes")

    def cli_cmd(self) -> None:
        run(self)


def topology(text: str):
    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(text) if text else None
    if molecule is None:
        return None, None
    info = molecule.GetRingInfo()
    elements = Counter(atom.GetSymbol() for atom in molecule.GetAtoms())
    counts = (
        info.NumRings(),
        sum(
            all(molecule.GetAtomWithIdx(a).GetIsAromatic() for a in ring)
            for ring in info.AtomRings()
        ),
        len(molecule.GetSubstructMatches(HYDROXYL)),
        len(molecule.GetSubstructMatches(CARBONYL)),
        len(molecule.GetSubstructMatches(SUGAR))
        + len(molecule.GetSubstructMatches(FURANOSE)),
        molecule.GetNumHeavyAtoms(),
        elements["C"],
        elements["N"],
        elements["O"],
        elements["S"],
        elements["P"],
        sum(elements[name] for name in HALOGENS),
    )
    return ring_systems(molecule), counts


def mapped(texts: list[str], workers: int, label: str) -> list:
    with Pool(workers) as pool:
        return list(
            tqdm(
                pool.imap(topology, texts, chunksize=512), total=len(texts), desc=label
            )
        )


def run(cli: TopologyCLI) -> None:
    config = load_config(cli.config)
    structures = pl.read_parquet(
        config.structures_dir / "structures.parquet",
        columns=["structure", "metric_key", "smiles"],
    ).sort("structure")
    labelled = structures.height
    side = pl.read_parquet(
        config.multiplex_dir / SIDE_STRUCTURES / STRUCTURES,
        columns=["structure", "metric_key", "smiles"],
    ).sort("structure")
    structures = pl.concat([structures, side], how="vertical_relaxed")
    with (
        zipfile.ZipFile(config.paths.coconut) as archive,
        archive.open(archive.namelist()[0]) as file,
    ):
        coconut = pl.read_csv(
            file.read(),
            columns=[
                "canonical_smiles",
                "standard_inchi_key",
                "np_classifier_pathway",
            ],
            infer_schema=False,
        )
    found = mapped(structures["smiles"].to_list(), cli.workers, "structures")
    pool = mapped(
        coconut["canonical_smiles"].fill_null("").to_list(), cli.workers, "coconut"
    )
    frequency = Counter()
    for rings, _ in found[:labelled] + pool:
        if rings:
            frequency.update(set(rings))
    vocabulary = [code for code, _ in frequency.most_common(RING_LABELS - 1)]
    index = {code: position for position, code in enumerate(vocabulary)}
    labels = np.zeros((len(found), RING_LABELS), dtype=np.uint8)
    counts = np.full((len(found), len(COUNTS)), -1, dtype=np.int16)
    covered = 0
    total = 0
    for row, (rings, values) in enumerate(found):
        if values is None:
            continue
        counts[row] = values
        for code in rings:
            total += 1
            position = index.get(code)
            if position is None:
                labels[row, RING_LABELS - 1] = 1
            else:
                covered += 1
                labels[row, position] = 1
    pathways = (
        coconut.select(
            pl.col("standard_inchi_key").str.slice(0, 14).alias("metric_key"),
            pl.col("np_classifier_pathway")
            .str.split("|")
            .list.first()
            .alias("pathway"),
        )
        .drop_nulls()
        .filter(pl.col("pathway") != "")
        .unique("metric_key", keep="first")
    )
    names = sorted(pathways["pathway"].unique().to_list())
    joined = structures.join(
        pathways, on="metric_key", how="left", maintain_order="left"
    )
    pathway = (
        joined["pathway"]
        .replace_strict(
            {name: i for i, name in enumerate(names)}, default=-1, return_dtype=pl.Int8
        )
        .to_numpy()
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    np.save(cli.output / "rings.npy", np.packbits(labels, axis=1))
    np.save(cli.output / "counts.npy", counts)
    np.save(cli.output / "pathway.npy", pathway)
    report = {
        "structures": len(found),
        "coconut": len(pool),
        "distinct ring systems": len(frequency),
        "ring labels": RING_LABELS,
        "ring-system occurrences covered by the vocabulary": round(
            covered / max(total, 1), 4
        ),
        "counts": list(COUNTS),
        "pathways": names,
        "structures with a pathway": int((pathway >= 0).sum()),
        "unparsed structures": int((counts[:, 0] < 0).sum()),
    }
    (cli.output / "vocabulary.json").write_text(json.dumps(vocabulary) + "\n")
    (cli.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(TopologyCLI)
