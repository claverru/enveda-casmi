import itertools
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from rdkit import Chem
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCT_SHIFTS, ADDUCTS
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import STRUCTURES, CompactGraphs, MoleculeDataset
from enveda_casmi.inference.retrieval import graph_smiles

SCORED = 6
WORKERS = 4
PROTON = 1.007276
HYDROGEN = 1.00782503207
SHIFTS = np.arange(-2, 3) * HYDROGEN
TOLERANCE_PPM = 10.0
TOLERANCE_DA = 0.005
MAX_BONDS = 120
ATOM_MASSES = {
    "C": 12.0,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "F": 18.99840322,
    "P": 30.97376163,
    "S": 31.972071,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "I": 126.904473,
}


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "In-silico fragmentation probe, CPU only, no model: each "
            "fold-0 validation molecule's top fingerprint-list candidates saved by "
            "probe_unified_list.py are fragmented by cutting every one or two bonds; a "
            "peak is explained when a fragment mass, shifted by -2 to +2 hydrogens and "
            "ionised with a proton (or the spectrum's adduct), is within 10 ppm or 0.005 "
            "Da; the score is the explained share of square-root intensity, averaged over "
            "the molecule's spectra. Reports re-ranking hit@1 among the top candidates "
            "and the class 2 against class 3 AUC of the best score; writes per-candidate "
            "scores and a summary"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    unified: Path = Field(description="Run folder of probe_unified_list.py")


def reached(neighbours: list[int], start: int) -> int:
    reach = frontier = 1 << start
    while frontier:
        grown = 0
        while frontier:
            low = frontier & -frontier
            grown |= neighbours[low.bit_length() - 1]
            frontier ^= low
        frontier = grown & ~reach
        reach |= frontier
    return reach


def mask_mass(mask: int, masses: list[float]) -> float:
    total = 0.0
    while mask:
        low = mask & -mask
        total += masses[low.bit_length() - 1]
        mask ^= low
    return total


def fragment_masses(smiles: str | None) -> np.ndarray | None:
    molecule = None if smiles is None else Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumBonds() > MAX_BONDS:
        return None
    masses = [
        ATOM_MASSES.get(atom.GetSymbol(), 0.0) + atom.GetTotalNumHs() * HYDROGEN
        for atom in molecule.GetAtoms()
    ]
    full = (1 << len(masses)) - 1
    edges = [
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds()
    ]
    neighbours = [0] * len(masses)
    for first, second in edges:
        neighbours[first] |= 1 << second
        neighbours[second] |= 1 << first
    fragments = set()
    cuts = [(index,) for index in range(len(edges))]
    cuts += list(itertools.combinations(range(len(edges)), 2))
    for cut in cuts:
        for index in cut:
            first, second = edges[index]
            neighbours[first] &= ~(1 << second)
            neighbours[second] &= ~(1 << first)
        covered = 0
        for index in cut:
            for atom in edges[index]:
                if covered >> atom & 1:
                    continue
                part = reached(neighbours, atom)
                covered |= part
                if part != full:
                    fragments.add(part)
        for index in cut:
            first, second = edges[index]
            neighbours[first] |= 1 << second
            neighbours[second] |= 1 << first
    found = {round(mask_mass(part, masses), 5) for part in fragments}
    found.add(round(sum(masses), 5))
    return np.array(sorted(found))


def explained(fragments: np.ndarray, spectra: list[tuple]) -> float:
    shares = []
    for mzs, intensities, ion, polarity in spectra:
        weights = np.sqrt(intensities)
        options = (fragments[:, None] + SHIFTS[None]).ravel()
        options = np.concatenate([options + PROTON * polarity, options + ion])
        options.sort()
        tolerance = np.maximum(mzs * TOLERANCE_PPM * 1e-6, TOLERANCE_DA)
        places = np.searchsorted(options, mzs)
        nearest = np.minimum(
            np.abs(options[np.clip(places, 0, len(options) - 1)] - mzs),
            np.abs(options[np.clip(places - 1, 0, len(options) - 1)] - mzs),
        )
        shares.append(
            float(weights[nearest <= tolerance].sum() / max(weights.sum(), 1e-9))
        )
    return float(np.mean(shares)) if shares else float("nan")


def score(item: tuple) -> float:
    smiles, spectra = item
    fragments = fragment_masses(smiles)
    if fragments is None or len(fragments) == 0:
        return float("nan")
    return explained(fragments, spectra)


def auc(positives: np.ndarray, negatives: np.ndarray) -> float:
    positives, negatives = (
        positives[np.isfinite(positives)],
        negatives[np.isfinite(negatives)],
    )
    values = np.concatenate([positives, negatives])
    order = np.argsort(values, kind="stable")
    _, inverse, counts = np.unique(
        values[order], return_inverse=True, return_counts=True
    )
    ranks = np.empty(len(values))
    ranks[order] = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    wins = ranks[: len(positives)].sum() - len(positives) * (len(positives) + 1) / 2
    return float(wins / (len(positives) * len(negatives)))


def main() -> None:
    from enveda_casmi.training.lightning import fold_rows
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    rows = pl.read_parquet(args.unified / "rows.parquet").filter(
        pl.col("class") == "class 2"
    )
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
    )
    labelled = dict(
        zip(
            structures["metric_key"].to_list(),
            structures["smiles"].to_list(),
            strict=True,
        )
    )
    pool_ids = sorted(
        {
            int(key[4:])
            for keys in rows["fingerprint_keys"].to_list()
            for key in keys[:SCORED]
            if key.startswith("pool")
        }
    )
    decoded = dict(
        zip(
            pool_ids,
            graph_smiles(
                CompactGraphs(config.pretraining_dir, config.fingerprint.bits),
                np.array(pool_ids, dtype=np.int64),
            ),
            strict=True,
        )
    )
    _, validation, _ = fold_rows(config, 0)
    dataset = MoleculeDataset(validation, config, training=False)
    arrays = dataset.arrays
    places = {
        (int(structure), library): group
        for group, (structure, library) in enumerate(
            zip(dataset.group_structures, dataset.group_libraries, strict=True)
        )
    }
    shifts = np.array([ADDUCT_SHIFTS[name] for name in ADDUCTS] + [PROTON])
    polarities = np.array(
        [1.0 if name.endswith("+") else -1.0 for name in ADDUCTS] + [1.0]
    )
    items, meta = [], []
    for row in rows.iter_rows(named=True):
        group = places[(row["structure"], row["library"])]
        positions = dataset.positions[
            dataset.offsets[group] : dataset.offsets[group + 1]
        ]
        spectra = []
        for position in positions:
            count = int(arrays.counts[position])
            mzs = np.asarray(
                arrays.mzs[dataset.row_positions[position], :count], dtype=np.float64
            )
            intensities = np.asarray(
                arrays.intensities[dataset.row_positions[position], :count],
                dtype=np.float64,
            )
            adduct = arrays.adducts[position]
            spectra.append(
                (mzs, intensities, float(shifts[adduct]), float(polarities[adduct]))
            )
        for rank, key in enumerate(row["fingerprint_keys"][:SCORED]):
            smiles = decoded[int(key[4:])] if key.startswith("pool") else labelled[key]
            items.append((smiles, spectra))
            meta.append(
                (row["structure"], row["library"], rank, key, key == row["answer"])
            )
    with multiprocessing.get_context("spawn").Pool(WORKERS) as pool:
        scores = list(
            tqdm(
                pool.imap(score, items, chunksize=16),
                total=len(items),
                desc="fragments",
            )
        )
    frame = pl.DataFrame(
        meta, schema=["structure", "library", "rank", "key", "truth"], orient="row"
    ).with_columns(explained=pl.Series(scores))
    frame.write_parquet(run_dir / "candidates.parquet")
    top = frame.filter(pl.col("rank") < SCORED - 1)
    reachable = top.group_by("structure", "library").agg(
        pl.col("truth").any().alias("reachable")
    )
    present = top.join(reachable.filter("reachable"), on=["structure", "library"])
    lines = [
        "# In-silico fragmentation",
        "",
        (
            f"{rows.height} fold-0 molecules, top {SCORED} fingerprint-list candidates each "
            f"({frame.height}, {int(frame['explained'].is_nan().sum())} not scored). Class 2: "
            f"the top {SCORED - 1}; class 3: the top {SCORED - 1} without the truth "
            f"(the {SCORED}th fills in)."
        ),
        "",
        "| Ranking of the top candidates, truth among them | molecules | hit@1 ↑ |",
        "|---|---|---|",
    ]
    for name, column, descending in (
        ("fingerprint cosine", "rank", False),
        ("explained intensity", "explained", True),
    ):
        first = (
            present.filter(
                pl.col(column).is_not_nan() if column == "explained" else pl.lit(True)
            )
            .sort(column, descending=descending)
            .group_by("structure", "library")
            .agg(pl.col("truth").first())
        )
        lines.append(
            f"| {name} | {present['structure'].n_unique()} | {first['truth'].mean():.3f} |"
        )
    with_truth = top.group_by("structure", "library").agg(pl.col("explained").max())
    without = (
        frame.filter(~pl.col("truth"))
        .sort("rank")
        .group_by("structure", "library")
        .agg(pl.col("explained").head(SCORED - 1).max())
    )
    truth_scores = frame.filter("truth")["explained"].to_numpy()
    other_scores = frame.filter(~pl.col("truth"))["explained"].to_numpy()
    lines += [
        "",
        (
            f"Class 2 against class 3, AUC of the best explained share: "
            f"{auc(with_truth['explained'].to_numpy(), without['explained'].to_numpy()):.3f}. "
            f"Mean explained share: truth {np.nanmean(truth_scores):.3f}, other candidates "
            f"{np.nanmean(other_scores):.3f}."
        ),
    ]
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
