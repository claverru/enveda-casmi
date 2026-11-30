import json
import math
import multiprocessing
import shutil
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS, TEST_ADDUCT_IDS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.joint_training import (
    ADDUCT_NAMES,
    BOUNDARIES,
    FRAGMENTS,
    GRAPHS,
    INSTRUMENT_NAMES,
    MASK_BYTES,
    MAX_TARGETS,
    META,
    SPECTRA,
    SPECTRUM_BOUNDARIES,
    SPECTRUM_FRAGMENTS,
)
from enveda_casmi.glacier.model import TREE_DEPTH
from enveda_casmi.glacier.training import instrument_class
from enveda_casmi.provenance import write_manifest
from enveda_casmi.training.splits import (
    natural_product_structures,
    role_rows,
)

MANIFEST = "__predspec_manifest__"
TREE = "magma_outputs/magma_tree.hdf5"
TREE_ADDUCTS = {"[M+CHO2]-": "[M+CH2O2-H]-", "[M+H-2H2O]+": "[M-2H2O+H]+"}
MISSING_ENERGY = -1.0
MAX_IDS = np.iinfo(np.uint16).max
PARTS = "parts"
BINARIES = (FRAGMENTS, BOUNDARIES, SPECTRUM_FRAGMENTS, SPECTRUM_BOUNDARIES)
WIDTHS = {
    FRAGMENTS: MASK_BYTES,
    BOUNDARIES: MASK_BYTES,
    SPECTRUM_FRAGMENTS: 2,
    SPECTRUM_BOUNDARIES: 2,
}


class BuildCLI(CLISettings):
    model_config = describe(
        "Flat memory-mapped MAGMa cache for train_glacier_clean.py: every labelled "
        "spectra-cache row that any fold's role table trains on (role_rows over all "
        "folds, so --fold is chosen at train time), with a test adduct and whose MAGMa "
        "tree in --labels has the row's corrected adduct. Per graph (structure x the tree's "
        "root_canonical_smiles, whose atom order the fragment bits index) the unique "
        "fragment bitmasks and the unique boundary-node bitmasks (atoms bonded to a "
        "fragment outside it, at most 3; the empty pattern always present) as 13-byte "
        "little-endian rows; per spectrum uint16 ids into its graph's tables (at most "
        "200 boundary targets). Streams structure chunks through --workers processes "
        "(each opens its HDF5 shard read-only), writes parts/ and concatenates them. "
        "Writes spectra.parquet, graphs.parquet, fragments.u8, boundaries.u8, "
        "spectrum_fragments.u16, spectrum_boundaries.u16, cache.json and manifest.json"
    )

    config: Path = Field(description="Experiment YAML file")
    labels: Path = Field(
        description="claverru/casmi-magma-labels folder with shard-N/magma_outputs/"
    )
    output: Path = Field(description="New cache directory")
    workers: int = Field(default=8, description="Extraction processes")
    structures_per_task: int = Field(
        default=2000, description="Structures a task reads before writing its part"
    )

    def cli_cmd(self) -> None:
        run(self)


def text(value) -> str:
    return value.decode() if isinstance(value, (bytes, np.bytes_)) else str(value)


def labelled_rows(config) -> pl.DataFrame:
    parts = []
    for fold in range(config.validation.fold_count):
        train, _, _ = role_rows(config, fold=fold)
        parts.append(
            train.filter(pl.col("adduct_id").is_in(TEST_ADDUCT_IDS)).select(
                "row",
                pl.col("structure").cast(pl.Int64),
                "adduct_id",
                "energy",
                "timstof",
                "ingest_lib",
            )
        )
    return pl.concat(parts).unique("row").sort("row")


def trees(folder: Path) -> pl.DataFrame:
    parts = []
    for shard in sorted(folder.glob("shard-*")):
        with h5py.File(shard / TREE, "r") as handle:
            manifest = handle[MANIFEST]
            parts.append(
                pl.DataFrame(
                    {
                        "spec": [text(value) for value in manifest["name"][:]],
                        "leaf": [text(value) for value in manifest["leaf_path"][:]],
                    }
                ).with_columns(shard=pl.lit(int(shard.name.split("-")[1])))
            )
    found = pl.concat(parts)
    assert found["spec"].is_unique().all()
    return found.with_columns(
        row=pl.col("spec").str.strip_prefix("casmi").cast(pl.Int64)
    ).drop("spec")


def chosen_rows(cli: BuildCLI, config, stats: dict) -> pl.DataFrame:
    rows = labelled_rows(config)
    stats["labelled_test_adduct_rows"] = rows.height
    raw = pl.read_parquet(config.raw_dir / "train.parquet", columns=["instrument_type"])
    rows = rows.with_columns(
        instrument_text=raw["instrument_type"].gather(rows["row"]),
    )
    np_ids = natural_product_structures(config).cast(pl.Int64).implode()
    rows = rows.with_columns(
        instrument_code=pl.Series(
            [
                INSTRUMENT_NAMES.index(instrument_class(value, flag > 0))
                for value, flag in zip(
                    rows["instrument_text"].to_list(), rows["timstof"].to_list()
                )
            ],
            dtype=pl.Int8,
        ),
        adduct_code=pl.col("adduct_id").replace_strict(
            {index: ADDUCT_NAMES.index(ADDUCTS[index]) for index in TEST_ADDUCT_IDS},
            return_dtype=pl.Int8,
        ),
        energy=pl.when(pl.col("energy") == MISSING_ENERGY)
        .then(None)
        .otherwise(pl.col("energy"))
        .cast(pl.Float32),
        is_np=pl.col("structure").is_in(np_ids),
    )
    rows = rows.join(trees(cli.labels), on="row")
    stats["rows_with_tree"] = rows.height
    return rows.select(
        "row",
        "structure",
        "shard",
        "leaf",
        "adduct_code",
        "instrument_code",
        "energy",
        "is_np",
        "ingest_lib",
    ).sort("shard", "structure", "row")


def tasks(rows: pl.DataFrame, cli: BuildCLI) -> list[tuple]:
    found = []
    for (shard,), part in rows.group_by("shard", maintain_order=True):
        structures = part["structure"].unique(maintain_order=True)
        for start in range(0, structures.len(), cli.structures_per_task):
            chosen = structures.slice(start, cli.structures_per_task).implode()
            found.append(
                (
                    len(found),
                    cli.labels / f"shard-{shard}" / TREE,
                    part.filter(pl.col("structure").is_in(chosen)),
                    cli.output / PARTS / f"{len(found):05d}",
                )
            )
    return found


def padded(masks: np.ndarray) -> np.ndarray:
    return np.pad(masks, ((0, 0), (0, MASK_BYTES - masks.shape[1])))


def graph_tables(smiles: str, entries: list, stats: Counter):
    molecule = Chem.MolFromSmiles(smiles)
    if (
        molecule is None
        or canonical_smiles(smiles) is None
        or Chem.RemoveHs(molecule).GetNumAtoms() != molecule.GetNumAtoms()
    ):
        stats["graph_invalid_spectra"] += len(entries)
        return None
    atoms = molecule.GetNumAtoms()
    kept = [entry for entry in entries if entry[1] == atoms]
    stats["atom_mismatch_spectra"] += len(entries) - len(kept)
    if not kept:
        return None
    stacked = np.concatenate([padded(entry[2]) for entry in kept])
    table, inverse = np.unique(stacked, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    if len(table) > MAX_IDS:
        stats["too_many_fragments_spectra"] += len(kept)
        return None
    nonempty = table.any(axis=1)
    bits = np.unpackbits(table, axis=1, bitorder="little")[:, :atoms].astype(bool)
    adjacency = Chem.GetAdjacencyMatrix(molecule).astype(np.float32)
    boundary = ((bits.astype(np.float32) @ adjacency) > 0) & ~bits
    cards = boundary.sum(axis=1)
    packed = padded(np.packbits(boundary, axis=1, bitorder="little"))
    boundaries, owners = np.unique(
        np.concatenate([np.zeros((1, MASK_BYTES), dtype=np.uint8), packed]),
        axis=0,
        return_inverse=True,
    )
    owners = owners.reshape(-1)
    empty, of_fragment = owners[0], owners[1:]
    spectra = []
    offset = 0
    for record, _, masks in kept:
        ids = np.unique(inverse[offset : offset + len(masks)])
        offset += len(masks)
        ids = ids[nonempty[ids]]
        if not len(ids):
            stats["no_fragment_spectra"] += 1
            continue
        stats["wide_boundaries"] += int((cards[ids] > TREE_DEPTH).sum())
        targets = np.unique(
            np.concatenate([[empty], of_fragment[ids][cards[ids] <= TREE_DEPTH]])
        )
        if len(targets) > MAX_TARGETS:
            stats["capped_target_spectra"] += 1
            targets = targets[:MAX_TARGETS]
        spectra.append((record, ids.astype(np.uint16), targets.astype(np.uint16)))
    if not spectra:
        return None
    return atoms, table, boundaries, spectra


def extract(job: tuple) -> dict:
    index, path, frame, folder = job
    RDLogger.DisableLog("rdApp.*")
    stats = Counter()
    chunks = {name: [] for name in BINARIES}
    totals = dict.fromkeys(BINARIES, 0)
    graphs, spectra = [], []
    with h5py.File(path, "r") as handle:
        for (structure,), group in frame.group_by("structure", maintain_order=True):
            found = {}
            for record in group.iter_rows(named=True):
                leaf = handle[record["leaf"]]
                adduct = text(leaf.attrs["adduct"])
                if (
                    TREE_ADDUCTS.get(adduct, adduct)
                    != ADDUCT_NAMES[record["adduct_code"]]
                ):
                    stats["adduct_mismatch_spectra"] += 1
                    continue
                bits = int(leaf.attrs["frag_bits"])
                rows = int(leaf.attrs["main_rows"])
                width = math.ceil(bits / 8)
                values = leaf["u"][:rows]
                assert values.shape[1] >= width
                if width > MASK_BYTES:
                    stats["too_many_atoms_spectra"] += 1
                    continue
                found.setdefault(text(leaf.attrs["root_canonical_smiles"]), []).append(
                    (record, bits, values[:, values.shape[1] - width :])
                )
            for smiles, entries in found.items():
                built = graph_tables(smiles, entries, stats)
                if built is None:
                    continue
                atoms, table, boundaries, kept = built
                graphs.append(
                    {
                        "graph": len(graphs),
                        "structure": structure,
                        "smiles": smiles,
                        "atoms": atoms,
                        "fragment_start": totals[FRAGMENTS],
                        "fragment_count": len(table),
                        "boundary_start": totals[BOUNDARIES],
                        "boundary_count": len(boundaries),
                    }
                )
                for record, ids, targets in kept:
                    spectra.append(
                        {
                            "row": record["row"],
                            "structure": structure,
                            "graph": len(graphs) - 1,
                            "atoms": atoms,
                            "adduct_code": record["adduct_code"],
                            "instrument_code": record["instrument_code"],
                            "energy": record["energy"],
                            "is_np": record["is_np"],
                            "ingest_lib": record["ingest_lib"],
                            "fragment_start": totals[SPECTRUM_FRAGMENTS],
                            "fragment_count": len(ids),
                            "boundary_start": totals[SPECTRUM_BOUNDARIES],
                            "boundary_count": len(targets),
                        }
                    )
                    for name, values in (
                        (SPECTRUM_FRAGMENTS, ids),
                        (SPECTRUM_BOUNDARIES, targets),
                    ):
                        chunks[name].append(values)
                        totals[name] += len(values)
                for name, values in ((FRAGMENTS, table), (BOUNDARIES, boundaries)):
                    chunks[name].append(values)
                    totals[name] += len(values)
    folder.mkdir(parents=True, exist_ok=True)
    for name in BINARIES:
        dtype = np.uint16 if WIDTHS[name] == 2 else np.uint8
        values = (
            np.concatenate(chunks[name]).astype(dtype, copy=False)
            if chunks[name]
            else np.zeros(0, dtype=dtype)
        )
        values.tofile(folder / name)
    pl.DataFrame(graphs, schema=graph_schema()).write_parquet(folder / GRAPHS)
    pl.DataFrame(spectra, schema=spectrum_schema()).write_parquet(folder / SPECTRA)
    stats["spectra"] = len(spectra)
    stats["graphs"] = len(graphs)
    return {"index": index, "stats": dict(stats)}


def graph_schema() -> dict:
    return {
        "graph": pl.Int64,
        "structure": pl.Int64,
        "smiles": pl.String,
        "atoms": pl.Int32,
        "fragment_start": pl.Int64,
        "fragment_count": pl.Int32,
        "boundary_start": pl.Int64,
        "boundary_count": pl.Int32,
    }


def spectrum_schema() -> dict:
    return {
        "row": pl.Int64,
        "structure": pl.Int64,
        "graph": pl.Int64,
        "atoms": pl.Int32,
        "adduct_code": pl.Int8,
        "instrument_code": pl.Int8,
        "energy": pl.Float32,
        "is_np": pl.Boolean,
        "ingest_lib": pl.String,
        "fragment_start": pl.Int64,
        "fragment_count": pl.Int32,
        "boundary_start": pl.Int64,
        "boundary_count": pl.Int32,
    }


def merge(output: Path, count: int) -> dict:
    offsets = dict.fromkeys(BINARIES, 0)
    graph_offset = 0
    graphs, spectra = [], []
    handles = {name: (output / name).open("wb") for name in BINARIES}
    try:
        for index in tqdm(range(count), desc="merge"):
            folder = output / PARTS / f"{index:05d}"
            graph = pl.read_parquet(folder / GRAPHS)
            spectrum = pl.read_parquet(folder / SPECTRA)
            graphs.append(
                graph.with_columns(
                    pl.col("graph") + graph_offset,
                    pl.col("fragment_start") + offsets[FRAGMENTS],
                    pl.col("boundary_start") + offsets[BOUNDARIES],
                )
            )
            spectra.append(
                spectrum.with_columns(
                    pl.col("graph") + graph_offset,
                    pl.col("fragment_start") + offsets[SPECTRUM_FRAGMENTS],
                    pl.col("boundary_start") + offsets[SPECTRUM_BOUNDARIES],
                )
            )
            graph_offset += graph.height
            for name in BINARIES:
                with (folder / name).open("rb") as source:
                    shutil.copyfileobj(source, handles[name])
                offsets[name] += (folder / name).stat().st_size // WIDTHS[name]
    finally:
        for handle in handles.values():
            handle.close()
    pl.concat(graphs).write_parquet(output / GRAPHS)
    pl.concat(spectra).sort("row").write_parquet(output / SPECTRA)
    shutil.rmtree(output / PARTS)
    return offsets


def run(cli: BuildCLI) -> None:
    config = load_config(cli.config)
    stats = {}
    rows = chosen_rows(cli, config, stats)
    jobs = tasks(rows, cli)
    del rows
    cli.output.mkdir(parents=True)
    totals = Counter()
    with multiprocessing.get_context("spawn").Pool(cli.workers) as pool:
        for result in tqdm(
            pool.imap_unordered(extract, jobs), total=len(jobs), desc="trees"
        ):
            totals.update(result["stats"])
    offsets = merge(cli.output, len(jobs))
    spectra = pl.read_parquet(cli.output / SPECTRA)
    sizes = {path.name: path.stat().st_size for path in sorted(cli.output.iterdir())}
    stats |= {
        "extraction": dict(totals),
        "elements": offsets,
        "mask_bytes": MASK_BYTES,
        "max_targets": MAX_TARGETS,
        "bytes": sizes,
        "total_gb": round(sum(sizes.values()) / 1e9, 3),
        "spectra": spectra.height,
        "structures": spectra["structure"].n_unique(),
        "rows_per_adduct": {
            ADDUCT_NAMES[code]: count
            for code, count in spectra.group_by("adduct_code").len().iter_rows()
        },
        "mean_fragments": spectra["fragment_count"].mean(),
        "fragment_count_quantiles": {
            str(level): spectra["fragment_count"].quantile(level)
            for level in (0.5, 0.9, 0.99, 0.999)
        },
        "max_fragments": spectra["fragment_count"].max(),
        "mean_boundary_targets": spectra["boundary_count"].mean(),
        "max_boundary_targets": spectra["boundary_count"].max(),
        "settings": cli.model_dump(mode="json"),
    }
    (cli.output / META).write_text(json.dumps(stats, indent=2))
    write_manifest(
        cli.output,
        "glacier-magma-cache",
        {"spectra": spectra.height, "total_gb": stats["total_gb"]},
        [str(cli.labels.resolve())],
        rule_version=2,
    )
    print(json.dumps({k: v for k, v in stats.items() if k != "settings"}, indent=2))


if __name__ == "__main__":
    CliApp.run(BuildCLI)
