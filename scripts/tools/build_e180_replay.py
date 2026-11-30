import gzip
import json
import re
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from tqdm import tqdm

from enveda_casmi.chemistry import (
    ADDUCT_SHIFTS,
    canonical_molecule,
    metric_key,
    packed_fingerprint,
)
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import FINGERPRINTS, KEYS, STRUCTURES
from enveda_casmi.data.structures import key_codes
from enveda_casmi.evaluation.similarity import nearest_similarity
from enveda_casmi.inference.retrieval import POOL_PRIORS, ROWS
from enveda_casmi.provenance import write_manifest
from scripts.tools.build_timstof_eval import (
    ADDUCT_TOLERANCE_PPM,
    MAX_SPECTRA,
    MIN_PEAKS,
    SAMPLE_GUESS,
    SEED,
    TEST_COLUMNS,
    corrected,
    ionized,
)

SOURCE = Path("data/external/e180-not-in-train")
RELEASES = ("20436851", "21346580")
RELEASE_FILE = "enveda-180.jsonl.gz"
INCHIKEY = re.compile(r'"inchikey":\s*"([A-Z]{14})')
RENAMED = {"[M-H4O2+H]+": "[M-2H2O+H]+", "[M+FA-H]-": "[M+CH2O2-H]-"}
SPECTRUM_KEY = ["inchikey14", "collision_energies", "num_peaks", "rtinseconds"]
RELATIVE_SIMILARITY = 0.7
WORKERS = 4
PRIORS = ("coconut", "cids", "substances", "articles")


class ReplayCLI(CLISettings):
    model_config = describe(
        "Build the E180 replay set: Enveda-180 timsTOF spectra (both Zenodo releases) "
        "of structures absent from train.parquet (InChIKey first block and metric "
        "key), in the competition's test.parquet and sample_submission.csv format "
        "with a molecule_id,smiles solution; test adducts only (mass-checked within 15 "
        "ppm), at least 5 peaks, at most 16 spectra per molecule, positive-mode m/z "
        "corrected for the electron mass; molecules.parquet carries the board class "
        "(1: structure in the labelled set, 2: in the structure pool, 3: neither), "
        "COCONUT and PubChem priors of the truth's pool row and the nearest labelled "
        "Tanimoto"
    )

    config: Path = Field(description="Experiment YAML file, for the caches")
    output: Path = Field(description="Directory to write the replay set")

    def cli_cmd(self) -> None:
        RDLogger.DisableLog("rdApp.*")
        torch.set_num_threads(WORKERS)
        config = load_config(self.config)
        labelled = pl.read_parquet(
            config.structures_dir / STRUCTURES, columns=["metric_key"]
        )["metric_key"]
        train = set(
            pl.scan_parquet(config.raw_dir / "train.parquet")
            .select("inchikey14")
            .unique()
            .collect()["inchikey14"]
            .to_list()
        )
        records = release_records(train)
        print(
            records.group_by("release").agg(pl.len(), pl.col("inchikey14").n_unique())
        )
        records = records.sort("release", descending=True).unique(
            SPECTRUM_KEY, keep="first", maintain_order=True
        )
        structures = structure_table(records["smiles"].unique(), config.fingerprint)
        structures = structures.filter(~pl.col("metric_key").is_in(labelled.implode()))
        frame = spectra(records.join(structures, on="smiles"))
        frame = (
            frame.with_columns(
                draw=pl.int_range(pl.len()).shuffle(SEED).over("metric_key")
            )
            .filter(pl.col("draw") < MAX_SPECTRA)
            .sort("metric_key", "draw")
            .with_columns(
                molecule_id=pl.format("e_{}", pl.col("metric_key").rank("dense")),
                spectrum_id=pl.format("es_{}", pl.int_range(pl.len())),
            )
        )
        molecules = frame.group_by("molecule_id", maintain_order=True).agg(
            pl.col("metric_key", "smiles", "mass", "pubchem_cid").first(),
            spectra=pl.len(),
            adducts=pl.col("adduct").unique().sort(),
            polarity=pl.col("ionization_mode").unique().sort().str.join("+"),
        )
        molecules = classes(config, molecules, labelled, structures)
        self.output.mkdir(parents=True, exist_ok=True)
        frame.select(TEST_COLUMNS).write_parquet(self.output / "test.parquet")
        molecules.select("molecule_id", "smiles").write_csv(
            self.output / "solution.csv"
        )
        molecules.select("molecule_id", smiles=pl.lit(SAMPLE_GUESS)).write_csv(
            self.output / "sample_submission.csv"
        )
        molecules.write_parquet(self.output / "molecules.parquet")
        write_manifest(
            self.output,
            "e180-replay",
            {
                "molecules": molecules.height,
                "spectra": frame.height,
                "structures": config.structures_dir.name,
                "pool": config.pretraining_dir.name,
                "retrieval": config.retrieval_dir.name,
            },
            [str(SOURCE / f"zenodo-{release}" / RELEASE_FILE) for release in RELEASES],
            rule_version=2,
        )
        report(frame, molecules)


def release_records(train: set[str]) -> pl.DataFrame:
    rows = []
    for release in RELEASES:
        path = SOURCE / f"zenodo-{release}" / RELEASE_FILE
        with gzip.open(path, "rt") as stream:
            for line in tqdm(stream, desc=release, mininterval=30):
                found = INCHIKEY.search(line)
                if found is None or found.group(1) in train:
                    continue
                record = json.loads(line)
                rows.append(
                    {
                        "release": release,
                        "inchikey14": found.group(1),
                        "smiles": record["smiles"],
                        "adduct": record["adduct"],
                        "pepmass": float(record["pepmass"]),
                        "collision_energies": record["collision_energies"],
                        "rtinseconds": record["rtinseconds"],
                        "num_peaks": record["num_peaks"],
                        "pubchem_cid": record.get("pubchem_cid"),
                        "mzs": [float(item) for item in record["mzs"]],
                        "intensities": [float(item) for item in record["intensities"]],
                    }
                )
    return pl.DataFrame(rows)


def described(
    fingerprint, smiles: str
) -> tuple[str | None, float | None, bytes | None]:
    RDLogger.DisableLog("rdApp.*")
    molecule = canonical_molecule(smiles)
    raw = Chem.MolFromSmiles(smiles)
    if molecule is None or raw is None:
        return None, None, None
    return (
        metric_key(smiles),
        ExactMolWt(raw),
        packed_fingerprint(molecule, fingerprint).tobytes(),
    )


def structure_table(smiles: pl.Series, fingerprint) -> pl.DataFrame:
    with Pool(WORKERS) as pool:
        values = pool.map(
            partial(described, fingerprint), smiles.to_list(), chunksize=32
        )
    return pl.DataFrame(
        {
            "smiles": smiles,
            "metric_key": [item[0] for item in values],
            "mass": [item[1] for item in values],
            "fingerprint": [item[2] for item in values],
        },
        schema={
            "smiles": pl.String,
            "metric_key": pl.String,
            "mass": pl.Float64,
            "fingerprint": pl.Binary,
        },
    ).drop_nulls("metric_key")


def spectra(records: pl.DataFrame, electron_shifted: bool = True) -> pl.DataFrame:
    shift = pl.col("adduct").replace_strict(ADDUCT_SHIFTS, return_dtype=pl.Float64)
    energies = (
        pl.col("collision_energies")
        .str.split(",")
        .list.eval(pl.element().cast(pl.Float64).abs())
    )
    frame = (
        records.with_columns(pl.col("adduct").replace(RENAMED))
        .filter(
            pl.col("adduct").is_in(list(ADDUCT_SHIFTS)),
            pl.col("num_peaks") >= MIN_PEAKS,
        )
        .with_columns(
            order=pl.col("mzs").list.eval(pl.element().arg_sort()),
            base_peak_intensity=pl.col("intensities").list.max(),
        )
        .with_columns(
            ms2_mzs=pl.col("mzs")
            .list.gather(pl.col("order"))
            .list.eval(pl.element().round(4)),
            ms2_normalized_intensities=pl.col("intensities")
            .list.gather(pl.col("order"))
            .list.eval(pl.element() / pl.element().max()),
            precursor_mz=pl.col("pepmass").round(4),
            instrument_type=pl.lit("timsTOF"),
            collision_energy_orig="collision_energies",
            collision_energy_ev=energies.list.sort(),
            collision_energy_orig_units=pl.lit("eV"),
        )
    )
    frame = corrected(frame) if electron_shifted else ionized(frame)
    error = (
        (pl.col("precursor_mz") - pl.col("mass") - shift).abs()
        / (pl.col("mass") + shift)
        * 1e6
    )
    checked = frame.with_columns(error_ppm=error)
    print(
        "test-adduct spectra",
        checked.height,
        "outside 15 ppm",
        checked.filter(pl.col("error_ppm") > ADDUCT_TOLERANCE_PPM).height,
    )
    return checked.filter(pl.col("error_ppm") <= ADDUCT_TOLERANCE_PPM)


def pool_rows(config, keys: pl.Series) -> pl.DataFrame:
    codes = pl.concat(
        [pl.DataFrame({"metric_key": keys}), key_codes(keys)], how="horizontal"
    )
    graph = (
        pl.scan_parquet(config.pretraining_dir / KEYS)
        .with_row_index("row")
        .filter(pl.col("k1").is_in(codes["k1"].implode()))
        .collect()
        .join(codes, on=["k1", "k2"])
        .select("metric_key", "row", source=pl.lit("pool"))
    )
    graphless = (
        pl.read_parquet(
            config.retrieval_dir / ROWS / STRUCTURES, columns=["metric_key"]
        )
        .with_row_index("row")
        .filter(pl.col("metric_key").is_in(keys.implode()))
        .unique("metric_key", keep="first")
        .select("metric_key", "row", source=pl.lit("rows"))
    )
    found = pl.concat([graph, graphless.join(graph, on="metric_key", how="anti")])
    priors = []
    for source, folder in (("pool", POOL_PRIORS), ("rows", ROWS)):
        part = found.filter(pl.col("source") == source)
        rows = part["row"].to_numpy()
        priors.append(
            part.with_columns(
                **{
                    name: pl.Series(
                        np.load(
                            config.retrieval_dir / folder / f"{name}.npy", mmap_mode="r"
                        )[rows].astype(np.int64)
                    )
                    for name in PRIORS
                }
            )
        )
    return pl.concat(priors)


def classes(
    config, molecules: pl.DataFrame, labelled: pl.Series, structures: pl.DataFrame
) -> pl.DataFrame:
    found = pool_rows(config, molecules["metric_key"])
    fingerprints = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    table = molecules.select("smiles").join(structures, on="smiles")
    queries = np.frombuffer(b"".join(table["fingerprint"].to_list()), dtype=np.uint8)
    nearest = nearest_similarity(
        queries.reshape(table.height, -1),
        np.asarray(fingerprints),
        torch.device("cpu"),
    )
    molecules = (
        molecules.join(
            table.select("smiles", nearest=pl.Series(nearest)), on="smiles", how="left"
        )
        .join(
            found.rename({"row": "pool_row", "source": "pool_source"}),
            on="metric_key",
            how="left",
        )
        .with_columns(
            pl.col(*PRIORS).fill_null(0),
            labelled=pl.col("metric_key").is_in(labelled.implode()),
        )
        .with_columns(
            **{
                "class": pl.when("labelled")
                .then(pl.lit("class 1"))
                .when(pl.col("pool_row").is_not_null())
                .then(pl.lit("class 2"))
                .otherwise(pl.lit("class 3")),
                "coconut": pl.col("coconut") > 0,
                "documented": pl.col("articles") > 0,
                "novel": pl.col("nearest") < RELATIVE_SIMILARITY,
            }
        )
    )
    return molecules


def report(frame: pl.DataFrame, molecules: pl.DataFrame) -> None:
    with pl.Config(tbl_rows=40):
        print(
            molecules.group_by("class")
            .agg(
                molecules=pl.len(),
                spectra=pl.col("spectra").sum(),
                coconut=pl.col("coconut").sum(),
                documented=pl.col("documented").sum(),
                novel=pl.col("novel").sum(),
                novel_undocumented=(pl.col("novel") & ~pl.col("documented")).sum(),
                median_mass=pl.col("mass").median(),
            )
            .sort("class")
        )
        print(
            frame.join(molecules.select("molecule_id", "class"), on="molecule_id")
            .group_by("ionization_mode", "adduct")
            .agg(
                spectra=pl.len(),
                molecules=pl.col("molecule_id").n_unique(),
                class_2=pl.col("molecule_id")
                .filter(pl.col("class") == "class 2")
                .n_unique(),
                class_3=pl.col("molecule_id")
                .filter(pl.col("class") == "class 3")
                .n_unique(),
            )
            .sort("spectra", descending=True)
        )
        print(molecules.group_by("polarity").len().sort("len", descending=True))


if __name__ == "__main__":
    CliApp.run(ReplayCLI)
