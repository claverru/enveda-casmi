import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger

from enveda_casmi.cli import CLISettings, describe

WORLD = 1
GUESSES = 25
HYDROXYL = Chem.MolFromSmarts("[OX2H][#6]")
CARBONYL = Chem.MolFromSmarts("[CX3]=[OX1]")
SUGAR = Chem.MolFromSmarts("[OX2;R1]1[CX4;R1][CX4;R1][CX4;R1][CX4;R1][CX4;R1]1")
FURANOSE = Chem.MolFromSmarts("[OX2;R1]1[CX4;R1][CX4;R1][CX4;R1][CX4;R1]1")


class OracleCLI(CLISettings):
    model_config = describe(
        "Topology-target oracle, CPU: on the held-out class-2 lists with the truth "
        "listed, the candidates a score ranks at or above the truth, and the share that "
        "differ from the truth in ring-system multiset, in topology counts (rings, "
        "aromatic rings, hydroxyls, carbonyls, sugar-like rings) or in either; MRR@25 if "
        "a perfect topology predictor removed them"
    )

    root: Path = Field(description="Cross-encoder set directory (tier-a)")
    scores: Path = Field(description="Scores parquet of the incumbent ranker")
    output: Path = Field(description="JSON report")
    workers: int = Field(default=8, description="RDKit processes")

    def cli_cmd(self) -> None:
        run(self)


def ring_systems(molecule) -> tuple:
    info = molecule.GetRingInfo()
    systems = []
    for ring in info.AtomRings():
        ring = set(ring)
        merged = [system for system in systems if system & ring]
        for system in merged:
            systems.remove(system)
            ring |= system
        systems.append(ring)
    codes = []
    for system in systems:
        bonds = [
            bond.GetIdx()
            for bond in molecule.GetBonds()
            if bond.GetBeginAtomIdx() in system and bond.GetEndAtomIdx() in system
        ]
        fragment = Chem.PathToSubmol(molecule, bonds)
        codes.append(Chem.MolToSmiles(fragment))
    return tuple(sorted(codes))


def topology(text: str):
    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        return text, None, None
    info = molecule.GetRingInfo()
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
    )
    return text, ring_systems(molecule), counts


def run(cli: OracleCLI) -> None:
    molecules = pl.read_parquet(cli.root / "molecules.parquet").with_row_index(
        "molecule"
    )
    held = molecules.filter(pl.col("split") == "heldout").select(
        pl.col("molecule").cast(pl.Int64), "novel"
    )
    candidates_path = cli.root / "candidates-class2.parquet"
    if not candidates_path.exists():
        packs = sorted((cli.root / "packs").glob("*/candidates-class2.parquet"))
        if not packs:
            raise FileNotFoundError(f"no candidates-class2.parquet under {cli.root}")
        candidates_path = packs[-1]
    candidates = (
        pl.read_parquet(candidates_path)
        .with_columns(pl.col("molecule").cast(pl.Int64))
        .join(held, on="molecule")
    )
    scores = pl.read_parquet(cli.scores).filter(pl.col("world") == WORLD)
    frame = candidates.join(
        scores.select(pl.col("molecule").cast(pl.Int64), "sid", "score"),
        on=["molecule", "sid"],
    )
    truths = (
        frame.filter("truth")
        .group_by("molecule")
        .agg(pl.col("score").max().alias("own"))
    )
    frame = frame.join(truths, on="molecule")
    above = frame.filter((pl.col("score") >= pl.col("own")) | pl.col("truth"))
    smiles = pl.read_parquet(cli.root / "structures.parquet", columns=["sid", "smiles"])
    above = above.join(smiles, on="sid")
    texts = above["smiles"].unique().to_list()
    with Pool(cli.workers) as pool:
        codes = {
            text: (rings, counts)
            for text, rings, counts in pool.imap_unordered(
                topology, texts, chunksize=256
            )
        }
    report = {}
    rows = []
    for (molecule, novel), part in above.group_by("molecule", "novel"):
        truth = part.filter("truth")["smiles"][0]
        truth_rings, truth_counts = codes[truth]
        others = part.filter(~pl.col("truth"))["smiles"].to_list()
        flags = {"rings": 0, "counts": 0, "either": 0, "both_same": 0}
        for text in others:
            rings, counts = codes[text]
            ring_diff = (
                rings is None
                or truth_rings is None
                or Counter(rings) != Counter(truth_rings)
            )
            count_diff = (
                counts is None or truth_counts is None or counts != truth_counts
            )
            flags["rings"] += ring_diff
            flags["counts"] += count_diff
            flags["either"] += ring_diff or count_diff
            flags["both_same"] += not (ring_diff or count_diff)
        rows.append(
            {"molecule": molecule, "novel": novel, "above": len(others), **flags}
        )
    table = pl.DataFrame(rows)

    def mrr(remaining: pl.Expr) -> pl.Expr:
        return (
            pl.when(remaining < GUESSES).then(1 / (remaining + 1)).otherwise(0.0).mean()
        )

    for name, part in {"all": table, "novel": table.filter("novel")}.items():
        total = int(part["above"].sum())
        report[name] = {
            "molecules": part.height,
            "competitors at or above the truth": total,
            "share differing in ring systems": round(
                part["rings"].sum() / max(total, 1), 3
            ),
            "share differing in counts": round(part["counts"].sum() / max(total, 1), 3),
            "share differing in either": round(part["either"].sum() / max(total, 1), 3),
            "MRR now": round(float(part.select(mrr(pl.col("above"))).item()), 4),
            "MRR, ring-system oracle": round(
                float(part.select(mrr(pl.col("above") - pl.col("rings"))).item()), 4
            ),
            "MRR, count oracle": round(
                float(part.select(mrr(pl.col("above") - pl.col("counts"))).item()), 4
            ),
            "MRR, both oracles": round(
                float(part.select(mrr(pl.col("both_same"))).item()), 4
            ),
        }
    cli.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(OracleCLI)
