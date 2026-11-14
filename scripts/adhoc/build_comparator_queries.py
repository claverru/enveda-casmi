import json
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS, TEST_ADDUCT_IDS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import MoleculeDataset
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.training import ADDUCT_POSITIONS, instrument_class
from enveda_casmi.training.lightning import fold_rows
from scripts.adhoc.probe_fragment_tokens import (
    ION_SHIFTS,
    PEAK_FEATURES,
    PEAKS,
    POLARITIES,
    PROTON,
    SPECTRA,
    TOKENS,
)

FULL_PEAKS = 100
VALIDATION_MOLECULES = 2048


class QueriesCLI(CLISettings):
    model_config = describe(
        "Bet 2 of the forward-model bets, step 1 of 4, project environment, CPU, no "
        "model: the measured side of the learned spectrum comparator. Molecules and "
        "candidate lists come from a fragment token run (--tokens: molecules.parquet "
        "and index.parquet of probe_fragment_tokens.py) or from a "
        "probe_forward_model_export.py folder (--export, truth at slot 0); spectra "
        "from the fold-0 training rows (--training, test adducts within the mass "
        "tolerance, as the token run) or the 2,048-molecule validation fold. Per "
        "molecule up to 4 spectra with a test adduct (seeded draw) and their 32 "
        "strongest peaks as tokens (the 8 peak features of probe_fragment_tokens.py), "
        "each spectrum's GLACIER condition (adduct, instrument class with timsTOF as "
        "QTOF), every candidate's GLACIER canonical SMILES, and MassSpecGym training "
        "membership (raw InChIKey first blocks and metric key); --outside keeps the "
        "molecules outside MassSpecGym's training fold. Writes molecules.parquet, "
        "membership.parquet, index.parquet, peaks.npy, mask.npy, spectra.parquet "
        "(token and full peak lists) and conditions.parquet (unique SMILES × adduct "
        "× instrument for predict_comparator_spectra.py)"
    )

    config: Path = Field(description="Experiment YAML file")
    tokens: Path | None = Field(
        default=None, description="Run folder of probe_fragment_tokens.py"
    )
    export: Path | None = Field(
        default=None, description="Folder of probe_forward_model_export.py"
    )
    training: bool = Field(
        default=False, description="Molecules are fold-0 training molecules"
    )
    massspecgym: Path = Field(description="Parquet of MassSpecGym inchikey and fold")
    outside: bool = Field(
        default=False,
        description="Keep only molecules outside MassSpecGym's training fold",
    )
    output: Path = Field(description="Directory to write")
    workers: int = Field(default=4, description="Canonicalisation processes")

    def cli_cmd(self) -> None:
        run(self)


def listed(cli: QueriesCLI) -> tuple[pl.DataFrame, pl.DataFrame]:
    if cli.tokens is not None:
        molecules = pl.read_parquet(
            cli.tokens / "molecules.parquet", columns=["structure", "library"]
        )
        index = pl.read_parquet(cli.tokens / "index.parquet")
        return molecules, index
    molecules = pl.read_parquet(
        cli.export / "molecules.parquet", columns=["structure", "library", "nearest"]
    )
    position = molecules.with_row_index("molecule").select(
        pl.col("molecule").cast(pl.Int64), "structure"
    )
    index = (
        pl.read_parquet(cli.export / "candidates.parquet")
        .join(position, on="structure")
        .sort("molecule", "slot")
        .select("molecule", key=pl.col("slot").cast(pl.String), smiles="smiles")
    )
    return molecules, index


def labelled_rows(cli: QueriesCLI, config) -> pl.DataFrame:
    train, validation, _ = fold_rows(config, 0)
    if not cli.training:
        return validation
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    return train.filter(
        pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
        error <= config.generation.mass_tolerance_ppm,
    )


def membership(cli: QueriesCLI, rows: pl.DataFrame, raw: pl.DataFrame) -> pl.DataFrame:
    folds = (
        pl.read_parquet(cli.massspecgym)
        .with_columns(key=pl.col("inchikey").str.slice(0, 14))
        .group_by("key")
        .agg(train=(pl.col("fold") == "train").any())
    )
    keys = pl.concat(
        [
            rows.select(
                "structure",
                "ingest_lib",
                key=raw["inchikey14"].gather(rows["row"]).str.slice(0, 14),
            ),
            rows.select(
                "structure", "ingest_lib", key=pl.col("metric_key").str.slice(0, 14)
            ),
        ]
    ).unique()
    return (
        keys.join(folds, on="key", how="left")
        .group_by("structure", "ingest_lib")
        .agg(msg_train=pl.col("train").fill_null(False).any())
        .rename({"ingest_lib": "library"})
    )


def molecule_spectra(dataset, group: int, instruments, generator):
    arrays = dataset.arrays
    positions = dataset.positions[dataset.offsets[group] : dataset.offsets[group + 1]]
    if len(positions) > SPECTRA:
        positions = np.sort(generator.choice(positions, SPECTRA, replace=False))
    features, records = [], []
    for place, position in enumerate(positions):
        count = min(int(arrays.counts[position]), FULL_PEAKS)
        row = dataset.row_positions[position]
        shift = float(arrays.peak_shifts[position])
        mzs = np.asarray(arrays.mzs[row, :count], dtype=np.float64)
        intensities = np.asarray(arrays.intensities[row, :count], dtype=np.float64)
        present = (mzs > 0) & (intensities > 0)
        mzs, intensities = mzs[present] + shift, intensities[present]
        kept = np.argsort(-intensities, kind="stable")[:PEAKS]
        adduct = int(arrays.adducts[position])
        ion, polarity = float(ION_SHIFTS[adduct]), float(POLARITIES[adduct])
        energy = float(arrays.energies[position])
        precursor = float(arrays.precursors[position])
        part = np.zeros((len(kept), len(PEAK_FEATURES)), dtype=np.float32)
        part[:, 0] = np.sqrt(
            intensities[kept] / max(intensities.max(initial=0.0), 1e-9)
        )
        part[:, 1] = np.arange(len(kept)) / PEAKS
        part[:, 2] = mzs[kept] / max(precursor, 1.0)
        part[:, 3] = max(energy, 0.0) / 100
        part[:, 4] = energy < 0
        part[:, 5] = polarity
        part[:, 6] = place / SPECTRA
        part[:, 7] = abs(ion - PROTON * polarity) > 1e-6
        features.append(part)
        records.append(
            {
                "slot": place,
                "row": int(row),
                "adduct": ADDUCTS[adduct],
                "instrument": instruments[position],
                "energy": energy,
                "precursor": precursor,
                "token_mzs": mzs[kept].tolist(),
                "mzs": mzs.tolist(),
                "intensities": intensities.tolist(),
            }
        )
    return np.concatenate(features), records


def run(cli: QueriesCLI) -> None:
    if (cli.tokens is None) == (cli.export is None):
        raise ValueError("give exactly one of --tokens and --export")
    overrides = (
        None if cli.training else {"validation": {"molecules": VALIDATION_MOLECULES}}
    )
    config = load_config(cli.config, overrides=overrides)
    cli.output.mkdir(parents=True, exist_ok=False)
    molecules, index = listed(cli)
    raw = pl.read_parquet(
        config.raw_dir / "train.parquet", columns=["inchikey14", "instrument_type"]
    )
    rows = labelled_rows(cli, config)
    rows = rows.join(
        molecules.select(
            pl.col("structure").cast(rows["structure"].dtype), ingest_lib="library"
        ),
        on=["structure", "ingest_lib"],
    )
    members = membership(cli, rows, raw)
    members.write_parquet(cli.output / "membership.parquet")
    molecules = molecules.with_row_index("source").join(
        members.with_columns(pl.col("structure").cast(molecules["structure"].dtype)),
        on=["structure", "library"],
        how="left",
    )
    counts = {
        "listed": molecules.height,
        "without_spectra": int(molecules["msg_train"].is_null().sum()),
        "in_massspecgym_train": int(molecules["msg_train"].fill_null(False).sum()),
    }
    molecules = molecules.filter(pl.col("msg_train").is_not_null())
    if cli.outside:
        molecules = molecules.filter(~pl.col("msg_train"))
    molecules = molecules.sort("source")
    rows = rows.sort("row")
    dataset = MoleculeDataset(rows, config, training=False)
    instruments = [
        instrument_class(text, flag > 0)
        for text, flag in zip(
            raw["instrument_type"].gather(dataset.row_positions).to_list(),
            dataset.arrays.timstof.tolist(),
            strict=True,
        )
    ]
    groups = {
        (int(structure), library): group
        for group, (structure, library) in enumerate(
            zip(dataset.group_structures, dataset.group_libraries, strict=True)
        )
    }
    generator = np.random.default_rng(config.seed)
    count = molecules.height
    peaks = np.zeros((count, TOKENS, len(PEAK_FEATURES)), dtype=np.float16)
    mask = np.zeros((count, TOKENS), dtype=bool)
    records = []
    for place, (structure, library) in enumerate(
        tqdm(
            molecules.select("structure", "library").iter_rows(),
            total=count,
            desc="spectra",
        )
    ):
        features, found = molecule_spectra(
            dataset, groups[(int(structure), library)], instruments, generator
        )
        peaks[place, : len(features)] = features
        mask[place, : len(features)] = True
        records.extend({"molecule": place, **record} for record in found)
    spectra = pl.DataFrame(records)
    index = (
        index.join(
            molecules.select(
                pl.col("source").cast(pl.Int64).alias("molecule"),
                pl.int_range(pl.len(), dtype=pl.Int64).alias("place"),
            ),
            on="molecule",
            maintain_order="left",
        )
        .drop("molecule")
        .rename({"place": "molecule"})
        .sort("molecule", maintain_order=True)
    )
    unique = index["smiles"].unique().to_list()
    with multiprocessing.get_context("spawn").Pool(cli.workers) as pool:
        canonical = list(
            tqdm(
                pool.imap(canonical_smiles, unique, chunksize=256),
                total=len(unique),
                desc="canonical",
            )
        )
    index = index.join(
        pl.DataFrame(
            {"smiles": unique, "glacier": canonical},
            schema={"smiles": pl.String, "glacier": pl.String},
        ),
        on="smiles",
        how="left",
        maintain_order="left",
    ).select("molecule", "key", "smiles", "glacier")
    sizes = np.bincount(index["molecule"].to_numpy(), minlength=count)
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    columns = ["structure", "library", "msg_train"]
    if "nearest" in molecules.columns:
        columns.append("nearest")
    molecules.select(columns).with_columns(
        start=pl.Series(offsets[:-1]), end=pl.Series(offsets[1:])
    ).write_parquet(cli.output / "molecules.parquet")
    index.write_parquet(cli.output / "index.parquet")
    spectra.write_parquet(cli.output / "spectra.parquet")
    np.save(cli.output / "peaks.npy", peaks)
    np.save(cli.output / "mask.npy", mask)
    conditions = (
        index.filter(pl.col("glacier").is_not_null())
        .select("molecule", "glacier")
        .join(
            spectra.filter(pl.col("adduct").is_in(list(ADDUCT_POSITIONS))).select(
                "molecule", "adduct", "instrument"
            ),
            on="molecule",
        )
        .select(smiles="glacier", adduct="adduct", instrument="instrument")
        .unique()
        .sort("smiles", "adduct", "instrument")
    )
    conditions.write_parquet(cli.output / "conditions.parquet")
    counts.update(
        molecules=count,
        candidates=index.height,
        candidates_without_glacier=int(index["glacier"].is_null().sum()),
        spectra=spectra.height,
        spectra_by_adduct=dict(spectra.group_by("adduct").len().iter_rows()),
        spectra_by_instrument=dict(spectra.group_by("instrument").len().iter_rows()),
        conditions=conditions.height,
        glacier_structures=conditions["smiles"].n_unique(),
    )
    (cli.output / "summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    CliApp.run(QueriesCLI)
