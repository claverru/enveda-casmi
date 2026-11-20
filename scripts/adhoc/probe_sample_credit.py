import multiprocessing
import time
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import INTENSITIES, MZS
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
from enveda_casmi.training.lightning import labelled_spectra

LISTED = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
PEAKS = 20
SHIFTS = np.arange(-1, 2)
INNER_RADIUS = 1
FIELDS = (
    "presence_count",
    "presence_score",
    "inner_score",
    "credit_score",
    "blind_score",
)
STATE = {}


class SampleCreditCLI(CLISettings):
    model_config = describe(
        "Environment-level credit over decoder samples, CPU only "
        "(docs/research/review/2026-11-15-next-fingerprint-lever.md, lever 1). Per "
        "molecule (structure x library) of a ranked candidate list: each sample's one- "
        "and two-bond cut parts are matched to the 20 strongest peaks of the molecule's "
        "measured spectra (the strict rule of build_peak_targets.py) and each radius 0-1 "
        "environment is credited when it lies inside every lowest-cost part of a "
        "matched peak (ion side) or inside every lost part (loss side) with at most "
        "--side-atoms heavy atoms on that side. The same with the spectra of the next "
        "molecule by mass (blind control). Writes credit.npz: per molecule and bit the "
        "count- and GLACIER-score-weighted presence, the score-weighted radius 0-1 "
        "presence, credit and blind credit"
    )

    config: Path = Field(description="Experiment YAML file (spectra and structures)")
    lists: Path = Field(
        description="Ranked list parquet: molecule, structure, library, smiles, count, score, truth"
    )
    output: Path = Field(description="Directory to write")
    drop_truth: bool = Field(
        default=False, description="Remove truth rows from the samples"
    )
    side_atoms: int = Field(
        default=12, description="Largest explaining side, heavy atoms"
    )
    workers: int = Field(default=4, description="Processes")

    def cli_cmd(self) -> None:
        run(self)


def initialise(directory: Path, radius: int, bits: int, side: int) -> None:
    RDLogger.DisableLog("rdApp.*")
    STATE["mzs"] = np.load(directory / MZS, mmap_mode="r")
    STATE["intensities"] = np.load(directory / INTENSITIES, mmap_mode="r")
    STATE["generator"] = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=bits
    )
    STATE["bits"] = bits
    STATE["side"] = side


def table(smiles: str):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    output = rdFingerprintGenerator.AdditionalOutput()
    output.AllocateBitInfoMap()
    dense = (
        STATE["generator"]
        .GetFingerprintAsNumPy(molecule, additionalOutput=output)
        .astype(bool)
    )
    atoms = molecule.GetNumAtoms()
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
    inner = np.array([bit for bit, _ in environments], np.int64)
    if atoms < 2 or molecule.GetNumBonds() > MAX_BONDS:
        return dense, inner, None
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
    parts = list(cuts)
    heavy = [atom.GetAtomicNum() > 1 for atom in molecule.GetAtoms()]
    side = STATE["side"]
    ion = np.zeros((len(parts), len(environments)), bool)
    loss = np.zeros((len(parts), len(environments)), bool)
    for place, part in enumerate(parts):
        rest = full ^ part
        size = sum(1 for atom in range(atoms) if part >> atom & 1 and heavy[atom])
        lost = sum(heavy) - size
        for slot, (_, masks) in enumerate(environments):
            if size <= side and any(mask & ~part == 0 for mask in masks):
                ion[place, slot] = True
            if lost <= side and any(mask & ~rest == 0 for mask in masks):
                loss[place, slot] = True
    return (
        dense,
        inner,
        (
            np.array([mask_mass(part, masses) for part in parts]),
            np.array([cuts[part] for part in parts]),
            ion | loss,
        ),
    )


def credit(parts, spectra) -> np.ndarray:
    masses, cuts, explained = parts
    options = masses[:, None] + SHIFTS[None, :] * HYDROGEN
    costs = (cuts[:, None] * 100 + np.abs(SHIFTS)[None, :] * 10).ravel()
    owners = np.repeat(np.arange(len(masses)), len(SHIFTS))
    total = np.zeros(explained.shape[1])
    for mzs, heights, polarity in spectra:
        flat = (options + PROTON * polarity).ravel()
        order = np.argsort(flat)
        ordered = flat[order]
        tolerance = np.maximum(mzs * TOLERANCE_PPM * 1e-6, TOLERANCE_DA)
        lows = np.searchsorted(ordered, mzs - tolerance, "left")
        highs = np.searchsorted(ordered, mzs + tolerance, "right")
        hit = np.zeros(explained.shape[1], bool)
        for peak in np.flatnonzero(highs > lows):
            inside = order[lows[peak] : highs[peak]]
            best = costs[inside].min()
            chosen = np.unique(owners[inside[costs[inside] == best]])
            hit |= explained[chosen].all(0)
        total += hit
    return total / max(len(spectra), 1)


def peaks(rows, counts, shifts, adducts):
    out = []
    for row, count, shift, adduct in zip(rows, counts, shifts, adducts, strict=True):
        mzs = np.asarray(STATE["mzs"][row, :count], dtype=np.float64) + shift
        heights = np.asarray(STATE["intensities"][row, :count], dtype=np.float64)
        keep = np.flatnonzero((mzs > 0) & (heights > 0))
        keep = keep[np.argsort(-heights[keep], kind="stable")[:PEAKS]]
        out.append((mzs[keep], heights[keep], float(POLARITIES[adduct])))
    return out


def molecule_credit(item):
    molecule, smiles, counts, scores, real, blind = item
    real, blind = peaks(*real), peaks(*blind)
    bits = STATE["bits"]
    weights = np.exp(scores - scores.max())
    sums = {name: np.zeros(bits) for name in FIELDS}
    total_count = total_score = 0.0
    for text, count, weight in zip(smiles, counts, weights, strict=True):
        made = table(text)
        if made is None:
            continue
        dense, inner, parts = made
        total_count += count
        total_score += weight
        sums["presence_count"] += count * dense
        sums["presence_score"] += weight * dense
        if not len(inner):
            continue
        sums["inner_score"][inner] += weight
        if parts is None:
            continue
        sums["credit_score"][inner] += weight * credit(parts, real)
        sums["blind_score"][inner] += weight * credit(parts, blind)
    for name in FIELDS:
        sums[name] /= max(
            total_count if name == "presence_count" else total_score, 1e-12
        )
    return molecule, {name: value.astype(np.float32) for name, value in sums.items()}


def run(cli: SampleCreditCLI) -> None:
    config = load_config(cli.config)
    started = time.time()
    lists = pl.read_parquet(
        cli.lists,
        columns=[
            "molecule",
            "structure",
            "library",
            "smiles",
            "count",
            "score",
            "truth",
        ],
    )
    if cli.drop_truth:
        lists = lists.filter(~pl.col("truth"))
    molecules = (
        lists.select("molecule", "structure", "library")
        .unique("molecule")
        .sort("molecule")
    )
    listed = [ADDUCTS.index(name) for name in LISTED]
    rows = mass_corrections(
        labelled_spectra(config)
        .filter(pl.col("adduct_id").is_in(listed))
        .join(
            molecules.rename({"library": "ingest_lib"}), on=["structure", "ingest_lib"]
        )
        .select("molecule", "row", "count", "adduct_id", "ingest_lib")
    )
    spectra = {
        molecule: (np.array(r), np.array(c), np.array(s), np.array(a))
        for molecule, r, c, s, a in rows.sort("row")
        .group_by("molecule")
        .agg("row", "count", "peak_shift", "adduct_id")
        .iter_rows()
    }
    smiles_of = dict(
        pl.read_parquet(
            config.structures_dir / "structures.parquet",
            columns=["structure", "smiles"],
        ).iter_rows()
    )
    masses = {
        molecule: Descriptors.ExactMolWt(Chem.MolFromSmiles(smiles_of[structure]))
        for molecule, structure, _ in molecules.iter_rows()
        if molecule in spectra
    }
    ordered = sorted(masses, key=masses.get)
    partner = {
        molecule: ordered[(place + 1) % len(ordered)]
        for place, molecule in enumerate(ordered)
    }
    groups = (
        lists.filter(pl.col("molecule").is_in(list(masses)))
        .group_by("molecule")
        .agg("smiles", "count", "score")
    )
    items = (
        (m, s, np.array(c, float), np.array(w, float), spectra[m], spectra[partner[m]])
        for m, s, c, w in groups.iter_rows()
    )
    keys = sorted(masses)
    place = {m: i for i, m in enumerate(keys)}
    arrays = {
        name: np.zeros((len(keys), config.fingerprint.bits), np.float32)
        for name in FIELDS
    }
    with multiprocessing.get_context("spawn").Pool(
        cli.workers,
        initializer=initialise,
        initargs=(
            config.spectra_dir,
            config.fingerprint.radius,
            config.fingerprint.bits,
            cli.side_atoms,
        ),
    ) as pool:
        for molecule, sums in tqdm(
            pool.imap_unordered(molecule_credit, items),
            total=groups.height,
            desc="molecules",
            mininterval=10,
        ):
            for name, value in sums.items():
                arrays[name][place[molecule]] = value
    cli.output.mkdir(parents=True, exist_ok=True)
    np.savez(
        cli.output / "credit.npz",
        molecules=np.array(keys),
        structures=molecules.filter(pl.col("molecule").is_in(keys))
        .sort("molecule")["structure"]
        .to_numpy(),
        spectra=np.array([len(spectra[m][0]) for m in keys]),
        **arrays,
    )
    print(
        {
            "molecules": len(keys),
            "without_spectra": molecules.height - len(keys),
            "seconds": round(time.time() - started, 1),
        }
    )


if __name__ == "__main__":
    CliApp.run(SampleCreditCLI)
