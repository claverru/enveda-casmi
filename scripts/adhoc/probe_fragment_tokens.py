import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from rdkit import Chem
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS, molecule_from_graph
from enveda_casmi.chemistry import SHIFTS as ADDUCT_ION_SHIFTS
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import (
    STRUCTURES,
    MoleculeDataset,
    graph_arrays,
    load_graphs,
)
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_arrays, spectrum_features
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.fragments import (
    MATCH_FEATURES,
    PROTON,
    fragment_table,
    match_features,
)

SPECTRA = 4
PEAKS = 32
TOKENS = SPECTRA * PEAKS
EVALUATION = "evaluation"
PEAK_FEATURES = (
    "root_intensity",
    "intensity_rank",
    "mass_share",
    "energy",
    "energy_missing",
    "polarity",
    "spectrum",
    "adducted",
)
ION_SHIFTS = np.array([ADDUCT_ION_SHIFTS[name] for name in ADDUCTS] + [PROTON])
POLARITIES = np.array([1.0 if name.endswith("+") else -1.0 for name in ADDUCTS] + [1.0])


class TokenOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Builds the fragment scorer's token caches, CPU only, no "
            "model: per molecule up to 4 spectra with their 32 strongest peaks; per "
            "candidate and peak the match features of "
            "enveda_casmi.inference.fragments.match_features (one- and two-bond cuts, "
            "-2 to +2 hydrogens, proton or adduct carrier), and the same against the "
            "next molecule's peaks for the spectrum-blind control. With --negatives "
            "(run folder of mine_isomer_negatives.py) the molecules are training "
            "molecules with the truth at slot 0; with --tables and --unified they are "
            "the fold-0 validation molecules with every candidate of the candidate "
            "tables; with --evaluation and --data they are an evaluation set's "
            "molecules (structure holds the molecule id); with --simulated and --negatives "
            "from mine_pool_isomers.py they are simulated pool structures and their "
            "simulated spectra. Labelled structures are read through their graphs, as pool rows "
            "are. Writes molecules.parquet, index.parquet, peaks.npy, mask.npy, "
            "candidates.npy and blind.npy under the run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    negatives: Path | None = Field(
        default=None, description="Run folder of mine_isomer_negatives.py"
    )
    tables: Path | None = Field(
        default=None, description="tables.parquet of the validation candidates"
    )
    unified: Path | None = Field(
        default=None, description="Run folder with the rows.parquet behind the tables"
    )
    evaluation: Path | None = Field(
        default=None, description="Parquet of probe_eval_structures.py"
    )
    data: Path | None = Field(
        default=None, description="Evaluation set directory behind --evaluation"
    )
    simulated: Path | None = Field(
        default=None,
        description="Folder of simulate_fragment_spectra.py; with --negatives from "
        "mine_pool_isomers.py the molecules are simulated pool structures",
    )
    candidates: Path | None = Field(
        default=None,
        description="Parquet of fold-0 validation candidates (structure, library, "
        "key, smiles), instead of --tables and --unified",
    )
    workers: int = Field(default=4, description="Fragmenting processes")


def molecule_peaks(dataset, group: int, generator) -> tuple[np.ndarray, list[tuple]]:
    arrays = dataset.arrays
    positions = dataset.positions[dataset.offsets[group] : dataset.offsets[group + 1]]
    if len(positions) > SPECTRA:
        positions = np.sort(generator.choice(positions, SPECTRA, replace=False))
    features, spectra = [], []
    for place, position in enumerate(positions):
        count = min(int(arrays.counts[position]), 100)
        row = dataset.row_positions[position]
        mzs = np.asarray(arrays.mzs[row, :count], dtype=np.float64)
        intensities = np.asarray(arrays.intensities[row, :count], dtype=np.float64)
        kept = np.argsort(-intensities, kind="stable")[:PEAKS]
        kept = kept[mzs[kept] > 0]
        mzs = mzs[kept] + float(arrays.peak_shifts[position])
        intensities = intensities[kept]
        adduct = int(arrays.adducts[position])
        ion, polarity = float(ION_SHIFTS[adduct]), float(POLARITIES[adduct])
        energy = float(arrays.energies[position])
        part = np.zeros((len(mzs), len(PEAK_FEATURES)), dtype=np.float32)
        part[:, 0] = np.sqrt(intensities / max(intensities.max(initial=0.0), 1e-9))
        part[:, 1] = np.arange(len(mzs)) / PEAKS
        part[:, 2] = mzs / max(float(arrays.precursors[position]), 1.0)
        part[:, 3] = max(energy, 0.0) / 100
        part[:, 4] = energy < 0
        part[:, 5] = polarity
        part[:, 6] = place / SPECTRA
        part[:, 7] = abs(ion - PROTON * polarity) > 1e-6
        features.append(part)
        spectra.append((mzs, ion, polarity))
    return np.concatenate(features), spectra


def matched(table, spectra: list[tuple]) -> np.ndarray:
    found = np.zeros((TOKENS, len(MATCH_FEATURES)), dtype=np.float16)
    if table is None:
        return found
    start = 0
    for mzs, ion, polarity in spectra:
        found[start : start + len(mzs)] = match_features(*table, mzs, ion, polarity)
        start += len(mzs)
    return found


def molecule_tokens(item: tuple) -> tuple[np.ndarray, np.ndarray]:
    smiles, spectra, decoy = item
    tables = [fragment_table(text) for text in smiles]
    if not tables:
        empty = np.zeros((0, TOKENS, len(MATCH_FEATURES)), dtype=np.float16)
        return empty, empty
    return (
        np.stack([matched(table, spectra) for table in tables]),
        np.stack([matched(table, decoy) for table in tables]),
    )


def graph_text(graphs, structure: int, fallback: str) -> str:
    atoms, mask, bonds = graph_arrays(graphs, np.array([structure]))
    if not mask[0].any():
        return fallback
    molecule = molecule_from_graph(atoms[0][mask[0]], bonds[0][mask[0]][:, mask[0]])
    return fallback if molecule is None else Chem.MolToSmiles(molecule)


class SimulatedGroups:
    def __init__(self, directory: Path, tolerance: float, bits: int):
        from scripts.adhoc.train_simulated_stage import SimulatedSpectra

        simulated = SimulatedSpectra(directory, tolerance, bits)
        self.arrays = simulated.arrays
        self.offsets = simulated.offsets
        self.positions = np.arange(len(simulated.arrays.counts))
        self.row_positions = self.positions
        self.group_structures = np.load(directory / "pool_ids.npy")
        self.group_libraries = ["simulated"] * len(self.group_structures)


def simulated_molecules(args, config, structures: pl.DataFrame):
    dataset = SimulatedGroups(
        args.simulated, config.generation.mass_tolerance_ppm, config.fingerprint.bits
    )
    negatives = pl.read_parquet(args.negatives / "negatives.parquet").sort(
        "structure", "slot"
    )
    names, candidates = [], []
    for (structure,), part in negatives.group_by("structure", maintain_order=True):
        names.append((int(structure), "simulated"))
        candidates.append((part["key"].to_list(), part["smiles"].to_list()))
    return dataset, names, candidates


def training_molecules(args, config, structures: pl.DataFrame):
    from enveda_casmi.training.lightning import fold_rows

    molecules = pl.read_parquet(args.negatives / "molecules.parquet")
    negatives = pl.read_parquet(args.negatives / "negatives.parquet").sort(
        "structure", "slot"
    )
    graphs = load_graphs(config.structures_dir)
    train, _, _ = fold_rows(config, 0)
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    rows = train.filter(
        pl.col("adduct_id").is_in(list(range(len(ION_SHIFTS) - 1))),
        error <= config.generation.mass_tolerance_ppm,
    ).join(
        molecules.select(
            pl.col("structure").cast(train["structure"].dtype), ingest_lib="library"
        ),
        on=["structure", "ingest_lib"],
    )
    dataset = MoleculeDataset(rows.sort("row"), config, training=False)
    listed = {
        structure[0]: part
        for structure, part in negatives.group_by("structure", maintain_order=True)
    }
    names, candidates = [], []
    for structure, library in molecules.iter_rows():
        part = listed[structure]
        texts = [
            graph_text(graphs, item, text) if source == "labelled" else text
            for source, item, text in zip(
                part["source"], part["id"], part["smiles"], strict=True
            )
        ]
        names.append((structure, library))
        candidates.append((part["key"].to_list(), texts))
    return dataset, names, candidates


def listed_molecules(args, config):
    from enveda_casmi.training.lightning import fold_rows

    _, validation, _ = fold_rows(config, 0)
    dataset = MoleculeDataset(validation, config, training=False)
    names, candidates = [], []
    for (structure, library), part in (
        pl.read_parquet(args.candidates)
        .unique(["structure", "library", "key"], maintain_order=True)
        .group_by("structure", "library", maintain_order=True)
    ):
        names.append((int(structure), library))
        candidates.append((part["key"].to_list(), part["smiles"].to_list()))
    return dataset, names, candidates


def validation_molecules(args, config, structures: pl.DataFrame):
    from enveda_casmi.training.lightning import fold_rows

    graphs = load_graphs(config.structures_dir)
    labelled = {key: index for index, key in enumerate(structures["metric_key"])}
    texts = structures["smiles"].to_list()
    rows = pl.read_parquet(
        args.unified / "rows.parquet",
        columns=[
            "structure",
            "library",
            "spectral_keys",
            "fingerprint_keys",
            "novo_keys",
            "novo_smiles",
        ],
    )
    pool_ids = np.array(
        sorted(
            {
                int(key[4:])
                for keys in rows["fingerprint_keys"].to_list()
                for key in keys
                if key.startswith("pool")
            }
        ),
        dtype=np.int64,
    )
    retrieval.DECODE_WORKERS = args.workers
    pool = retrieval.RetrievalPool(
        config.pretraining_dir,
        config.retrieval_dir,
        config.fingerprint.bits,
        torch.device("cpu"),
    )
    decoded = dict(zip(pool_ids.tolist(), pool.names(pool_ids), strict=True))
    del pool
    known = {}
    for row in tqdm(rows.iter_rows(named=True), total=rows.height, desc="keys"):
        found = known.setdefault((row["structure"], row["library"]), {})
        for key, text in zip(row["novo_keys"], row["novo_smiles"], strict=True):
            found.setdefault(key, text)
        for key in [*row["spectral_keys"], *row["fingerprint_keys"]]:
            if key.startswith("pool"):
                text, name = decoded[int(key[4:])]
                if name is not None:
                    found[name] = text
            elif key in labelled:
                found[key] = ("labelled", labelled[key])
    tables = (
        pl.scan_parquet(args.tables)
        .select("structure", "library", "key")
        .unique(maintain_order=True)
        .collect()
    )
    _, validation, _ = fold_rows(config, 0)
    dataset = MoleculeDataset(validation, config, training=False)
    names, candidates, missing = [], [], 0
    for (structure, library), part in tables.group_by(
        "structure", "library", maintain_order=True
    ):
        found = known[(structure, library)]
        keys, smiles = [], []
        for key in part["key"].to_list():
            text = found.get(key)
            if text is None:
                missing += 1
                continue
            if isinstance(text, tuple):
                text = graph_text(graphs, text[1], texts[text[1]])
            keys.append(key)
            smiles.append(text)
        names.append((structure, library))
        candidates.append((keys, smiles))
    print(f"table candidates without a structure: {missing}", flush=True)
    return dataset, names, candidates


def evaluation_molecules(args, config, structures: pl.DataFrame):
    graphs = load_graphs(config.structures_dir)
    labelled = {key: index for index, key in enumerate(structures["metric_key"])}
    spectra = spectrum_features(
        pl.read_parquet(
            args.data / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
        )
    )
    arrays = spectrum_arrays(spectra, config.spectra)
    grouped = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position"))
    )
    sizes = grouped["position"].list.len().to_numpy().astype(np.int64)
    dataset = SimpleNamespace(
        arrays=arrays,
        row_positions=np.arange(spectra.height),
        positions=grouped["position"].explode().to_numpy(),
        offsets=np.concatenate(([0], np.cumsum(sizes))),
        group_structures=grouped["molecule_id"].to_list(),
        group_libraries=[EVALUATION] * grouped.height,
    )
    listed = {
        name[0]: part
        for name, part in pl.read_parquet(args.evaluation).group_by(
            "molecule_id", maintain_order=True
        )
    }
    names, candidates = [], []
    for name in grouped["molecule_id"].to_list():
        part = listed.get(name)
        keys = [] if part is None else part["key"].to_list()
        texts = [] if part is None else part["smiles"].to_list()
        texts = [
            graph_text(graphs, labelled[key], text) if key in labelled else text
            for key, text in zip(keys, texts, strict=True)
        ]
        names.append((name, EVALUATION))
        candidates.append((keys, texts))
    return dataset, names, candidates


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(TokenOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    generator = np.random.default_rng(config.seed)
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
    )
    if args.simulated is not None:
        dataset, names, candidates = simulated_molecules(args, config, structures)
    elif args.negatives is not None:
        dataset, names, candidates = training_molecules(args, config, structures)
    elif args.evaluation is not None:
        dataset, names, candidates = evaluation_molecules(args, config, structures)
    elif args.candidates is not None:
        dataset, names, candidates = listed_molecules(args, config)
    else:
        dataset, names, candidates = validation_molecules(args, config, structures)
    groups = {
        (structure if library == EVALUATION else int(structure), library): group
        for group, (structure, library) in enumerate(
            zip(dataset.group_structures, dataset.group_libraries, strict=True)
        )
    }
    if args.candidates is not None:
        kept = [index for index, name in enumerate(names) if name in groups]
        print(
            f"listed molecules outside the dataset: {len(names) - len(kept)}",
            flush=True,
        )
        names = [names[index] for index in kept]
        candidates = [candidates[index] for index in kept]
    count = len(names)
    peaks = np.zeros((count, TOKENS, len(PEAK_FEATURES)), dtype=np.float16)
    mask = np.zeros((count, TOKENS), dtype=bool)
    spectra = []
    for index, name in enumerate(tqdm(names, desc="peaks")):
        features, listed = molecule_peaks(dataset, groups[name], generator)
        peaks[index, : len(features)] = features
        mask[index, : len(features)] = True
        spectra.append(listed)
    sizes = np.array([len(keys) for keys, _ in candidates])
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    np.save(run_dir / "peaks.npy", peaks)
    np.save(run_dir / "mask.npy", mask)
    pl.DataFrame(
        {
            "structure": [name[0] for name in names],
            "library": [name[1] for name in names],
            "start": offsets[:-1],
            "end": offsets[1:],
            "decoy": (np.arange(count) + 1) % count,
        }
    ).write_parquet(run_dir / "molecules.parquet")
    pl.DataFrame(
        {
            "molecule": np.repeat(np.arange(count), sizes),
            "key": [key for keys, _ in candidates for key in keys],
            "smiles": [text for _, smiles in candidates for text in smiles],
        }
    ).write_parquet(run_dir / "index.parquet")
    shape = (int(offsets[-1]), TOKENS, len(MATCH_FEATURES))
    real = np.lib.format.open_memmap(
        run_dir / "candidates.npy", mode="w+", dtype=np.float16, shape=shape
    )
    blind = np.lib.format.open_memmap(
        run_dir / "blind.npy", mode="w+", dtype=np.float16, shape=shape
    )
    items = (
        (smiles, spectra[index], spectra[(index + 1) % count])
        for index, (_, smiles) in enumerate(candidates)
    )
    with multiprocessing.get_context("spawn").Pool(args.workers) as workers:
        for index, (first, second) in enumerate(
            tqdm(
                workers.imap(molecule_tokens, items, chunksize=4),
                total=count,
                desc="fragments",
            )
        ):
            real[offsets[index] : offsets[index + 1]] = first
            blind[offsets[index] : offsets[index + 1]] = second
    real.flush()
    blind.flush()
    print(f"{count} molecules, {shape[0]} candidates", flush=True)


if __name__ == "__main__":
    main()
