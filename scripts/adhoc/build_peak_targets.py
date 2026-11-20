import multiprocessing
import time
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm

from enveda_casmi.chemistry import OTHER_ADDUCT
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import INTENSITIES, MZS, STRUCTURES
from enveda_casmi.data.spectra import mass_corrections
from enveda_casmi.inference.fragments import (
    ATOM_MASSES,
    HYDROGEN,
    MAX_BONDS,
    POLARITIES,
    PROTON,
    TOLERANCE_DA,
    TOLERANCE_PPM,
    cut_parts,
    mask_mass,
)
from enveda_casmi.provenance import write_manifest
from enveda_casmi.training.lightning import labelled_spectra

KIND = "peak-targets"
PEAKS = 20
SHIFTS = np.arange(-1, 2)
INNER_RADIUS = 1
SLOTS = 64
STATE = {}


class PeakTargetsCLI(CLISettings):
    model_config = describe(
        "Builds the per-peak substructure targets of the encoder's peak-target loss, "
        "CPU only (docs/research/encoder/peak-substructure-supervision.md). Per "
        "labelled structure: its Morgan on-bits whose smallest environment radius is "
        "0 or 1 (at most 64, sorted). Per spectrum row of the labelled spectra: the 20 "
        "strongest peaks matched to the truth's one- and two-bond cut fragments "
        "(proton carrier, -1 to +1 hydrogens, 10 ppm or .005 Da, lowest cost by cuts "
        "then hydrogen shift; intact matches dropped); per matched peak four 64-bit "
        "masks over the structure's bits: environment inside every chosen fragment "
        "(ion), inside any (ion possible), inside every lost part (loss), inside any "
        "(loss possible). Writes structure_offsets.npy, structure_bits.npy, "
        "row_offsets.npy, columns.npy, masks.npy and manifest.json"
    )

    config: Path = Field(description="Experiment YAML file")
    output: Path = Field(description="Directory to write")
    workers: int = Field(default=4, description="Annotating processes")
    limit: int | None = Field(default=None, description="First structures only")

    def cli_cmd(self) -> None:
        run(self)


def structure_table(smiles: str):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumBonds() > MAX_BONDS:
        return None
    atoms = molecule.GetNumAtoms()
    if atoms < 2:
        return None
    masses = [
        ATOM_MASSES.get(atom.GetSymbol(), 0.0) + atom.GetTotalNumHs() * HYDROGEN
        for atom in molecule.GetAtoms()
    ]
    full = (1 << atoms) - 1
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molecule.GetBonds()]
    cuts = {}
    for cut, found in cut_parts(edges, atoms):
        for part in found:
            if part != full and cuts.get(part, 9) > len(cut):
                cuts[part] = len(cut)
    output = rdFingerprintGenerator.AdditionalOutput()
    output.AllocateBitInfoMap()
    STATE["generator"].GetFingerprintAsNumPy(molecule, additionalOutput=output)
    environments = []
    for bit, held in sorted(output.GetBitInfoMap().items()):
        radius = min(depth for _, depth in held)
        if radius > INNER_RADIUS:
            continue
        masks = []
        for atom, depth in held:
            if depth != radius:
                continue
            mask = 1 << atom
            for index in Chem.FindAtomEnvironmentOfRadiusN(molecule, depth, atom):
                bond = molecule.GetBondWithIdx(index)
                mask |= 1 << bond.GetBeginAtomIdx() | 1 << bond.GetEndAtomIdx()
            masks.append(mask)
        environments.append((bit, masks))
    environments = environments[:SLOTS]
    parts = list(cuts)
    ion = np.zeros(len(parts), np.uint64)
    loss = np.zeros(len(parts), np.uint64)
    for place, part in enumerate(parts):
        rest = full ^ part
        inside, lost = 0, 0
        for slot, (_, masks) in enumerate(environments):
            if any(mask & ~part == 0 for mask in masks):
                inside |= 1 << slot
            if any(mask & ~rest == 0 for mask in masks):
                lost |= 1 << slot
        ion[place], loss[place] = inside, lost
    return (
        np.array([bit for bit, _ in environments], np.int16),
        np.array([mask_mass(part, masses) for part in parts]),
        np.array([cuts[part] for part in parts]),
        ion,
        loss,
    )


def spectrum_targets(table, mzs: np.ndarray, heights: np.ndarray, polarity: float):
    _, masses, cuts, ion, loss = table
    keep = np.flatnonzero((mzs > 0) & (heights > 0))
    keep = np.sort(keep[np.argsort(-heights[keep], kind="stable")[:PEAKS]])
    options = masses[:, None] + SHIFTS[None, :] * HYDROGEN + PROTON * polarity
    costs = cuts[:, None] * 100 + np.abs(SHIFTS)[None, :] * 10
    flat = options.ravel()
    order = np.argsort(flat)
    sorted_options = flat[order]
    owners = np.repeat(np.arange(len(masses)), len(SHIFTS))
    flat_costs = costs.ravel()
    peaks = mzs[keep].astype(np.float64)
    tolerance = np.maximum(peaks * TOLERANCE_PPM * 1e-6, TOLERANCE_DA)
    lows = np.searchsorted(sorted_options, peaks - tolerance, "left")
    highs = np.searchsorted(sorted_options, peaks + tolerance, "right")
    columns, found = [], []
    for peak in np.flatnonzero(highs > lows):
        inside = order[lows[peak] : highs[peak]]
        best = flat_costs[inside].min()
        chosen = np.unique(owners[inside[flat_costs[inside] == best]])
        ions, losses = ion[chosen], loss[chosen]
        found.append(
            (
                np.bitwise_and.reduce(ions),
                np.bitwise_or.reduce(ions),
                np.bitwise_and.reduce(losses),
                np.bitwise_or.reduce(losses),
            )
        )
        columns.append(keep[peak])
    return np.array(columns, np.uint8), np.array(found, np.uint64).reshape(-1, 4)


def annotate(item: tuple):
    structure, smiles, rows, counts, adducts, shifts = item
    if "mzs" not in STATE:
        STATE["mzs"] = np.load(STATE["directory"] / MZS, mmap_mode="r")
        STATE["intensities"] = np.load(STATE["directory"] / INTENSITIES, mmap_mode="r")
    table = structure_table(smiles)
    if table is None:
        return structure, None, []
    results = []
    for row, count, adduct, shift in zip(rows, counts, adducts, shifts, strict=True):
        mzs = np.asarray(STATE["mzs"][row, :count], dtype=np.float64) + shift
        heights = np.asarray(STATE["intensities"][row, :count], dtype=np.float64)
        results.append(
            (row, *spectrum_targets(table, mzs, heights, float(POLARITIES[adduct])))
        )
    return structure, table[0], results


def initialise(directory: Path, radius: int, bits: int) -> None:
    RDLogger.DisableLog("rdApp.*")
    STATE["directory"] = directory
    STATE["generator"] = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=bits
    )


def run(cli: PeakTargetsCLI) -> None:
    config = load_config(cli.config)
    started = time.time()
    rows = mass_corrections(
        labelled_spectra(config)
        .filter(pl.col("adduct_id") != OTHER_ADDUCT)
        .select("row", "count", "structure", "adduct_id", "ingest_lib")
    ).select("row", "count", "structure", "adduct_id", "peak_shift")
    spectrum_count = len(np.load(config.spectra_dir / MZS, mmap_mode="r"))
    smiles = pl.read_parquet(config.structures_dir / STRUCTURES, columns=["smiles"])[
        "smiles"
    ]
    groups = (
        rows.sort("row")
        .group_by("structure", maintain_order=True)
        .agg("row", "count", "adduct_id", "peak_shift")
        .sort("structure")
    )
    if cli.limit is not None:
        groups = groups.head(cli.limit)
    del rows
    items = (
        (
            structure,
            smiles[structure],
            np.array(r),
            np.array(c),
            np.array(a),
            np.array(p),
        )
        for structure, r, c, a, p in groups.iter_rows()
    )
    structure_bits = {}
    row_columns, row_masks = {}, {}
    with multiprocessing.get_context("spawn").Pool(
        cli.workers,
        initializer=initialise,
        initargs=(
            config.spectra_dir,
            config.fingerprint.radius,
            config.fingerprint.bits,
        ),
    ) as pool:
        for structure, bits, results in tqdm(
            pool.imap_unordered(annotate, items, chunksize=64),
            total=groups.height,
            desc="structures",
        ):
            if bits is None:
                continue
            structure_bits[structure] = bits
            for row, columns, masks in results:
                if len(columns):
                    row_columns[row] = columns
                    row_masks[row] = masks
    structure_count = len(smiles)
    sizes = np.zeros(structure_count, np.int64)
    for structure, bits in structure_bits.items():
        sizes[structure] = len(bits)
    structure_offsets = np.concatenate([[0], np.cumsum(sizes)])
    flat_bits = np.zeros(structure_offsets[-1], np.int16)
    for structure, bits in structure_bits.items():
        flat_bits[structure_offsets[structure] : structure_offsets[structure + 1]] = (
            bits
        )
    counts = np.zeros(spectrum_count, np.int64)
    for row, columns in row_columns.items():
        counts[row] = len(columns)
    row_offsets = np.concatenate([[0], np.cumsum(counts)])
    columns = np.zeros(row_offsets[-1], np.uint8)
    masks = np.zeros((row_offsets[-1], 4), np.uint64)
    for row in row_columns:
        columns[row_offsets[row] : row_offsets[row + 1]] = row_columns[row]
        masks[row_offsets[row] : row_offsets[row + 1]] = row_masks[row]
    cli.output.mkdir(parents=True, exist_ok=False)
    np.save(cli.output / "structure_offsets.npy", structure_offsets)
    np.save(cli.output / "structure_bits.npy", flat_bits)
    np.save(cli.output / "row_offsets.npy", row_offsets)
    np.save(cli.output / "columns.npy", columns)
    np.save(cli.output / "masks.npy", masks)
    annotated = int((counts > 0).sum())
    stats = {
        "structures": len(structure_bits),
        "structures_skipped": groups.height - len(structure_bits),
        "spectra": int(groups["row"].list.len().sum()),
        "spectra_with_targets": annotated,
        "labelled_peaks": int(row_offsets[-1]),
        "labelled_peaks_per_spectrum": float(row_offsets[-1] / max(annotated, 1)),
        "inner_bits_per_structure": float(sizes[sizes > 0].mean()),
        "structures_at_slot_cap": int((sizes == SLOTS).sum()),
        "seconds": round(time.time() - started, 1),
        "settings": cli.model_dump(mode="json"),
    }
    write_manifest(
        cli.output,
        KIND,
        stats,
        inputs=[str(config.spectra_dir), str(config.structures_dir)],
    )
    print({key: value for key, value in stats.items() if key != "settings"})


if __name__ == "__main__":
    CliApp.run(PeakTargetsCLI)
