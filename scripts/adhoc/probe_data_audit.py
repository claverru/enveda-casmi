import gzip
import multiprocessing
import zipfile
from collections import Counter
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS, ELEMENT_IDS, OTHER_ADDUCT
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import LABELS, SPECTRA, STRUCTURES, peak_hashes
from enveda_casmi.data.spectra import (
    ELECTRON_MASS,
    POSITIVE_ADDUCT_IDS,
    POSITIVE_UNCORRECTED,
)

WORKERS = 4
CHUNK = 2_000
TEST_MASSES = (157.0, 1159.0)
NATURAL = "enveda-np-examples"
NITRO = Chem.MolFromSmarts("[N+](=O)[O-]")
N_OXIDE = Chem.MolFromSmarts("[#7+;!$([N+](=O)[O-])]-[O-]")
CLASSES = (
    "accepted",
    "unparsed",
    "several fragments",
    "over 80 atoms",
    "other element or isotope",
    "net charge",
    "nitro",
    "N-oxide",
    "other zwitterion",
)


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Counts behind the 2026-11-12 data audit, CPU only, no "
            "peak lists read: (1) the fold_rows funnel in its order (structure "
            "filter, adduct, precursor error, held-out, minimum peaks, repeated "
            "peaks) in spectra and in structures left without any spectrum, by "
            "library; (2) excluded adducts and the structures seen only through "
            "them; (3) timsTOF test-adduct molecules whose median neutral mass "
            "misses the retrieval window; (4) the deployed bank's structure coverage; "
            "(5) structures the charge filter drops split into net-charged ions, "
            "nitro groups, N-oxides and other zwitterions (net-neutral molecules "
            "that ionise as ordinary adducts), for training structures with their "
            "usable spectra, COCONUT and every --stride-th PubChem line, inside the "
            "hidden test's mass range; writes summary.md"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    stride: int = Field(default=200, gt=0, description="Keep every n-th PubChem line")


def table(frame: pl.DataFrame) -> list[str]:
    head = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "---|" * frame.width
    rows = [
        "| "
        + " | ".join(
            f"{value:,}"
            if isinstance(value, int)
            else f"{value:.4f}"
            if isinstance(value, float)
            else str(value)
            for value in row
        )
        + " |"
        for row in frame.iter_rows()
    ]
    return [head, rule, *rows, ""]


def charge_class(smiles: str, max_atoms: int) -> tuple[str, bool]:
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except (ValueError, RuntimeError, TypeError):
        molecule = None
    if molecule is None:
        return "unparsed", False
    inside = TEST_MASSES[0] <= ExactMolWt(molecule) <= TEST_MASSES[1]
    if len(Chem.GetMolFrags(molecule)) != 1:
        return "several fragments", inside
    if molecule.GetNumAtoms() > max_atoms:
        return "over 80 atoms", inside
    atoms = list(molecule.GetAtoms())
    if any(
        atom.GetSymbol() not in ELEMENT_IDS
        or atom.GetIsotope()
        or atom.GetNumRadicalElectrons()
        for atom in atoms
    ):
        return "other element or isotope", inside
    charges = [atom.GetFormalCharge() for atom in atoms]
    if not any(charges):
        return "accepted", inside
    if sum(charges):
        return "net charge", inside
    nitro = {index for match in molecule.GetSubstructMatches(NITRO) for index in match}
    rest = [
        atom for atom in atoms if atom.GetFormalCharge() and atom.GetIdx() not in nitro
    ]
    if not rest:
        return "nitro", inside
    oxide = {
        index for match in molecule.GetSubstructMatches(N_OXIDE) for index in match
    }
    if all(atom.GetIdx() in oxide for atom in rest):
        return "N-oxide", inside
    return "other zwitterion", inside


def classify(item: tuple[list[str], int]) -> list[tuple[str, bool]]:
    RDLogger.DisableLog("rdApp.*")
    smiles, max_atoms = item
    return [charge_class(value, max_atoms) for value in smiles]


def classified(smiles: list[str], max_atoms: int, label: str, workers) -> list:
    chunks = [(smiles[i : i + CHUNK], max_atoms) for i in range(0, len(smiles), CHUNK)]
    found = []
    for part in tqdm(workers.imap(classify, chunks), total=len(chunks), desc=label):
        found.extend(part)
    return found


def pubchem_sample(path: Path, stride: int) -> list[str]:
    found = []
    with gzip.open(path, "rt") as lines:
        for index, line in enumerate(tqdm(lines, desc="pubchem lines", mininterval=10)):
            if index % stride == 0:
                found.append(line.rstrip("\n").split("\t", 1)[1])
    return found


def coconut(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as file:
        frame = pl.read_csv(file.read(), columns=["canonical_smiles"])
    return frame["canonical_smiles"].drop_nulls().to_list()


def funnel(config, spectra: pl.DataFrame, held_out: int) -> tuple[list, pl.DataFrame]:
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "split_hash", "mass"]
    ).with_columns(fold=pl.col("split_hash") % config.validation.fold_count)
    labels = pl.read_parquet(config.structures_dir / LABELS)
    joined = spectra.join(labels, on="normalized_smiles", how="left").join(
        structures.select("structure", "fold", "mass"), on="structure", how="left"
    )
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    validation = joined.filter(
        pl.col("structure").is_not_null(),
        pl.col("adduct_id") != OTHER_ADDUCT,
        error <= config.spectra.max_precursor_error_ppm,
        pl.col("fold") == 0,
        pl.col("ingest_lib").is_in(config.validation.libraries),
    )
    molecules = validation.select("structure", "ingest_lib").unique()
    natural = pl.col("ingest_lib") == NATURAL
    closest = molecules.filter(natural).sort("structure", "ingest_lib")
    others = molecules.filter(~natural).sort("structure", "ingest_lib")
    held = pl.concat(
        [closest, others.sample(max(held_out - closest.height, 0), seed=config.seed)]
    )["structure"].unique()
    hashes = peak_hashes(config.spectra_dir)
    joined = joined.with_columns(peaks=pl.Series(hashes[joined["row"].to_numpy()]))
    steps = [
        ("structure fails the graph filter", pl.col("structure").is_not_null()),
        ("adduct outside the ten", pl.col("adduct_id") != OTHER_ADDUCT),
        (
            "precursor error above 20 ppm",
            error <= config.spectra.max_precursor_error_ppm,
        ),
        (
            f"held-out structures ({held_out})",
            ~pl.col("structure").is_in(held.implode()),
        ),
        ("fewer than 5 peaks", pl.col("count") >= config.spectra.min_peaks),
    ]
    rows = []
    kept = joined
    for name, keep in steps:
        dropped = kept.filter(~keep)
        kept = kept.filter(keep)
        rows.append((name, dropped))
    unique = kept.unique(["structure", "peaks"], keep="first", maintain_order=True)
    rows.append(
        ("repeated peaks of a structure", kept.join(unique, on="row", how="anti"))
    )
    return rows, unique


def funnel_tables(joined_rows: list, kept: pl.DataFrame, total: pl.DataFrame) -> list:
    libraries = (
        total.group_by("ingest_lib")
        .len()
        .sort("len", descending=True)["ingest_lib"]
        .to_list()
    )
    summary = []
    by_library = []
    alive = kept["normalized_smiles"].unique()
    for name, dropped in joined_rows:
        orphans = dropped.filter(~pl.col("normalized_smiles").is_in(alive.implode()))
        summary.append(
            {
                "step": name,
                "spectra dropped": dropped.height,
                "timsTOF spectra": int(dropped["timstof"].sum()),
                "SMILES with no spectrum left": orphans["normalized_smiles"].n_unique(),
            }
        )
        counts = dict(dropped.group_by("ingest_lib").len().iter_rows())
        by_library.append(
            {"step": name} | {lib: counts.get(lib, 0) for lib in libraries}
        )
    summary.append(
        {
            "step": "kept",
            "spectra dropped": kept.height,
            "timsTOF spectra": int(kept["timstof"].sum()),
            "SMILES with no spectrum left": kept["normalized_smiles"].n_unique(),
        }
    )
    counts = dict(kept.group_by("ingest_lib").len().iter_rows())
    by_library.append({"step": "kept"} | {lib: counts.get(lib, 0) for lib in libraries})
    return table(pl.DataFrame(summary)) + table(pl.DataFrame(by_library))


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    spectra = pl.read_parquet(config.spectra_dir / SPECTRA)
    lines = ["# Data audit counts", ""]

    for held_out, title in (
        (config.validation.held_out, "Training funnel"),
        (1, "Deployed bank funnel (held_out 1)"),
    ):
        rows, kept = funnel(config, spectra, held_out)
        lines += [f"## {title}", "", *funnel_tables(rows, kept, spectra)]
        if held_out == 1:
            bank = kept
            held_rows = rows[3][1]
            lines += [
                (
                    f"Held-out structures {held_rows['structure'].n_unique():,}, their "
                    f"spectra {held_rows.height:,} "
                    f"({held_rows.filter(pl.col('ingest_lib') == NATURAL).height:,} "
                    f"{NATURAL}, {int(held_rows['timstof'].sum()):,} timsTOF)."
                ),
                "",
            ]
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "mass"]
    )
    covered = bank["structure"].unique()
    missing = structures.filter(~pl.col("structure").is_in(covered.implode()))
    inside = pl.col("mass").is_between(*TEST_MASSES)
    lines += [
        (
            f"Labelled structures {structures.height:,}; with a bank spectrum "
            f"{covered.len():,}; without {missing.height:,} "
            f"({missing.filter(inside).height:,} inside the test mass range)."
        ),
        "",
    ]

    raw = pl.scan_parquet(config.raw_dir / "train.parquet").select(
        "adduct", "normalized_smiles", "ingest_lib"
    )
    other = raw.filter(~pl.col("adduct").is_in(ADDUCTS)).collect()
    usable = bank["normalized_smiles"].unique()
    adducts = (
        other.group_by("adduct")
        .agg(
            spectra=pl.len(),
            enveda_180=(pl.col("ingest_lib") == "enveda-180").sum(),
            smiles=pl.col("normalized_smiles").n_unique(),
            smiles_not_in_bank=pl.col("normalized_smiles")
            .filter(~pl.col("normalized_smiles").is_in(usable.implode()))
            .n_unique(),
        )
        .sort("spectra", descending=True)
        .head(15)
    )
    lines += ["## Excluded adducts", "", *table(adducts)]

    labels = pl.read_parquet(config.structures_dir / LABELS)
    masses = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "mass"]
    )
    positive = pl.col("ingest_lib").is_in(POSITIVE_UNCORRECTED) & pl.col(
        "adduct_id"
    ).is_in(POSITIVE_ADDUCT_IDS)
    tims = (
        spectra.filter(pl.col("timstof") > 0, pl.col("adduct_id") != OTHER_ADDUCT)
        .join(labels, on="normalized_smiles")
        .join(masses, on="structure")
        .with_columns(
            corrected=pl.col("neutral_mass")
            - pl.when(positive).then(ELECTRON_MASS).otherwise(0.0)
        )
        .with_columns(ppm=(pl.col("corrected") - pl.col("mass")) / pl.col("mass") * 1e6)
    )
    window = config.generation.mass_tolerance_ppm
    per_molecule = tims.group_by("ingest_lib", "structure").agg(
        ppm=pl.col("ppm").median(), spectra=pl.len()
    )
    mass_rows = (
        per_molecule.group_by("ingest_lib")
        .agg(
            molecules=pl.len(),
            outside_10=(pl.col("ppm").abs() > window).sum(),
            outside_20=(pl.col("ppm").abs() > 20).sum(),
            outside_30=(pl.col("ppm").abs() > 30).sum(),
            median_ppm=pl.col("ppm").median(),
            p95_abs_ppm=pl.col("ppm").abs().quantile(0.95),
        )
        .sort("molecules", descending=True)
    )
    spectrum_rows = (
        tims.group_by("ingest_lib")
        .agg(
            spectra=pl.len(),
            outside_10=(pl.col("ppm").abs() > window).sum(),
            outside_20=(pl.col("ppm").abs() > 20).sum(),
        )
        .sort("spectra", descending=True)
    )
    lines += [
        "## timsTOF test-adduct molecules against the ±10 ppm window",
        "",
        "Median corrected neutral mass per structure against the structure mass.",
        "",
        *table(mass_rows),
        *table(spectrum_rows),
    ]

    smiles = spectra.group_by("normalized_smiles").agg(
        libraries=pl.col("ingest_lib").unique(),
        spectra=pl.len(),
        test_adduct_spectra=(pl.col("adduct_id") != OTHER_ADDUCT).sum(),
        timstof=pl.col("timstof").sum().cast(pl.Int64),
    )
    sets = {
        "training SMILES": smiles["normalized_smiles"].to_list(),
        "COCONUT": coconut(config.paths.coconut),
        f"PubChem, every {args.stride}th": pubchem_sample(
            config.paths.pubchem, args.stride
        ),
    }
    with multiprocessing.get_context("fork").Pool(WORKERS) as workers:
        found = {
            label: classified(values, config.graph.max_atoms, label, workers)
            for label, values in sets.items()
        }
    rows = []
    for label, values in found.items():
        counts = Counter(name for name, inside in values if inside)
        total = sum(counts.values())
        rows.append(
            {"set": label, "in range": total}
            | {name: round(100 * counts[name] / total, 3) for name in CLASSES[2:]}
        )
    lines += [
        "## Charge classes inside the test mass range (% of in-range structures)",
        "",
        *table(pl.DataFrame(rows)),
    ]
    training = smiles.with_columns(
        pl.Series("reason", [name for name, _ in found["training SMILES"]]),
        pl.Series("inside", [inside for _, inside in found["training SMILES"]]),
    )
    dropped = (
        training.filter(pl.col("reason") != "accepted", pl.col("inside"))
        .group_by("reason")
        .agg(
            smiles=pl.len(),
            spectra=pl.col("spectra").sum(),
            test_adduct_spectra=pl.col("test_adduct_spectra").sum(),
            timstof_spectra=pl.col("timstof").sum(),
            enveda_180=pl.col("libraries").list.contains("enveda-180").sum(),
            gnps=pl.col("libraries").list.contains("gnps").sum(),
            riken=pl.col("libraries").list.contains("riken").sum(),
            natural=pl.col("libraries").list.contains(NATURAL).sum(),
        )
        .sort("smiles", descending=True)
    )
    lines += ["## Training structures the filters drop, in range", "", *table(dropped)]
    training.filter(pl.col("reason") != "accepted").drop("libraries").write_parquet(
        run_dir / "dropped_training.parquet"
    )
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
