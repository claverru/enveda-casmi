import gzip
import multiprocessing
import os
import zipfile
from collections import Counter
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize
from tqdm import tqdm

from enveda_casmi.chemistry import ELEMENT_IDS, canonical_tautomer, molecule_key
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import STRUCTURES
from enveda_casmi.data.structures import KEKULIZABLE

WORKERS = min(4, os.cpu_count() or 1)
ISOCYANIDE = Chem.MolFromSmarts("[C-]#[NH+]")
CHUNK = 2_000
TEST_MASSES = (157.0, 1159.0)
REASONS = (
    "accepted",
    "unparsed",
    "several fragments",
    "too many atoms",
    "other element",
    "isotope or radical",
    "bond type",
    "charged, neutralisable",
    "charged, permanent",
)


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "How many database and training structures the structure "
            "filters of enveda_casmi.data.structures.describe (as of 2026-11-12, before "
            "graphless retrieval rows) drop, and why: a CPU "
            "pass over every --stride-th PubChem line, all of COCONUT and every "
            "training structure (by library), counting each filter reason overall and "
            "inside the hidden test's mass range; charged molecules are split into "
            "neutralisable (RDKit Uncharger leaves no charge) and permanently charged; "
            "for each dropped structure in that range, whether its charge parent "
            "(largest fragment, uncharged) has a key already in the pool or the "
            "labelled structures, so only the rest is lost; writes summary.md"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    stride: int = Field(default=100, gt=0, description="Keep every n-th PubChem line")
    provenance: Path = Field(
        description="pool_provenance.parquet of pool_provenance.py (pool metric keys)"
    )


def parent_key(molecule) -> str | None:
    try:
        canonical = canonical_tautomer(rdMolStandardize.ChargeParent(molecule))
    except (ValueError, RuntimeError, TypeError):
        return None
    return None if canonical is None else molecule_key(canonical)


def reason(molecule, max_atoms: int) -> tuple[str, bool]:
    inside = TEST_MASSES[0] <= ExactMolWt(molecule) <= TEST_MASSES[1]
    if len(Chem.GetMolFrags(molecule)) != 1:
        return "several fragments", inside
    if molecule.GetNumAtoms() > max_atoms:
        return "too many atoms", inside
    atoms = molecule.GetAtoms()
    if any(atom.GetSymbol() not in ELEMENT_IDS for atom in atoms):
        return "other element", inside
    if any(atom.GetIsotope() or atom.GetNumRadicalElectrons() for atom in atoms):
        return "isotope or radical", inside
    if any(bond.GetBondType() not in KEKULIZABLE for bond in molecule.GetBonds()):
        return "bond type", inside
    if any(atom.GetFormalCharge() for atom in atoms) and not molecule.HasSubstructMatch(
        ISOCYANIDE
    ):
        neutral = rdMolStandardize.Uncharger().uncharge(molecule)
        if any(atom.GetFormalCharge() for atom in neutral.GetAtoms()):
            return "charged, permanent", inside
        return "charged, neutralisable", inside
    return "accepted", inside


def classify(item: tuple[list[str], int]) -> tuple[Counter, list]:
    RDLogger.DisableLog("rdApp.*")
    smiles, max_atoms = item
    counts = Counter()
    dropped = []
    for value in smiles:
        try:
            molecule = Chem.MolFromSmiles(value)
        except (ValueError, RuntimeError, TypeError):
            molecule = None
        if molecule is None:
            counts[("unparsed", False)] += 1
            continue
        name, inside = reason(molecule, max_atoms)
        counts[(name, False)] += 1
        if inside:
            counts[(name, True)] += 1
            if name != "accepted":
                dropped.append((name, parent_key(molecule)))
    return counts, dropped


def pubchem_sample(path: Path, stride: int) -> list[str]:
    found = []
    with gzip.open(path, "rt") as lines:
        for index, line in enumerate(tqdm(lines, desc="pubchem lines", mininterval=10)):
            if index % stride == 0:
                found.append(line.rstrip("\n").split("\t", 1)[1])
    return found


def coconut(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as file:
        table = pl.read_csv(file.read(), columns=["canonical_smiles"])
    return table["canonical_smiles"].drop_nulls().to_list()


def counted(smiles: list[str], max_atoms: int, label: str, workers):
    chunks = [(smiles[i : i + CHUNK], max_atoms) for i in range(0, len(smiles), CHUNK)]
    total = Counter()
    dropped = []
    for part, keys in tqdm(
        workers.imap_unordered(classify, chunks), total=len(chunks), desc=label
    ):
        total.update(part)
        dropped.extend(keys)
    frame = pl.DataFrame(
        dropped, schema={"reason": pl.String, "key": pl.String}, orient="row"
    )
    return total, frame


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    training = (
        pl.read_parquet(
            config.spectra_dir / "spectra.parquet",
            columns=["normalized_smiles", "ingest_lib"],
        )
        .group_by("normalized_smiles")
        .agg(pl.col("ingest_lib").unique())
    )
    sets = {
        f"PubChem, every {args.stride}th": pubchem_sample(
            config.paths.pubchem, args.stride
        ),
        "COCONUT": coconut(config.paths.coconut),
        "training structures": training["normalized_smiles"].to_list(),
    }
    for library in ("enveda-np-examples", "enveda-180", "gnps"):
        sets[f"training, {library}"] = training.filter(
            pl.col("ingest_lib").list.contains(library)
        )["normalized_smiles"].to_list()
    lines = [
        "# Structure filters",
        "",
        (
            f"Share of structures each filter drops (all / inside {TEST_MASSES[0]:.0f}-"
            f"{TEST_MASSES[1]:.0f} Da); first failing filter counted, fragments first, "
            "then describe's order."
        ),
        "",
        "| Set | structures | "
        + " | ".join(f"{name} ↓" for name in REASONS[1:])
        + " |",
        "|---|---|" + "---|" * (len(REASONS) - 1),
    ]
    with multiprocessing.get_context("fork").Pool(WORKERS) as workers:
        results = {
            label: counted(smiles, config.graph.max_atoms, label, workers)
            for label, smiles in sets.items()
        }
    known = (
        pl.concat(
            [
                pl.read_parquet(args.provenance, columns=["metric_key"]),
                pl.read_parquet(
                    config.structures_dir / STRUCTURES, columns=["metric_key"]
                ),
            ]
        )
        .unique()
        .rename({"metric_key": "key"})
    )
    lost_lines = [
        "",
        (
            "Lost: dropped structures inside the mass range whose charge parent has no "
            "key in the pool or the labelled structures, as a share of the set's "
            "structures in range."
        ),
        "",
        "| Set | " + " | ".join(f"{name} ↓" for name in REASONS[1:]) + " | all ↓ |",
        "|---|" + "---|" * len(REASONS),
    ]
    for label, (counts, dropped) in results.items():
        whole = sum(counts[(name, False)] for name in REASONS)
        inside = sum(counts[(name, True)] for name in REASONS)
        cells = [
            f"{100 * counts[(name, False)] / whole:.2f}% / "
            f"{100 * counts[(name, True)] / max(inside, 1):.2f}%"
            for name in REASONS[1:]
        ]
        lines.append(
            f"| {label} | {whole:,} / {inside:,} | " + " | ".join(cells) + " |"
        )
        print(lines[-1], flush=True)
        lost = dropped.join(known, on="key", how="anti")
        share = dict(lost.group_by("reason").len().iter_rows())
        lost_lines.append(
            f"| {label} | "
            + " | ".join(
                f"{100 * share.get(name, 0) / max(inside, 1):.2f}%"
                for name in REASONS[1:]
            )
            + f" | **{100 * lost.height / max(inside, 1):.2f}%** |"
        )
        print(lost_lines[-1], flush=True)
    (run_dir / "summary.md").write_text("\n".join(lines + lost_lines) + "\n")


if __name__ == "__main__":
    main()
