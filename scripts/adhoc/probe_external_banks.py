import json
import multiprocessing
from collections import Counter
from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS, metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import KEYS, STRUCTURES
from enveda_casmi.data.structures import key_codes
from enveda_casmi.inference.retrieval import ROWS

CODES = ["k1", "k2"]
MULTIPLEX_ADDUCTS = {
    "M+H": "[M+H]+",
    "M+Na": "[M+Na]+",
    "M+NH4": "[M+NH4]+",
    "M+K": "[M+K]+",
    "M+H-H2O": "[M+H-H2O]+",
    "M-H2O+H": "[M+H-H2O]+",
}


def quiet_key(smiles: str) -> str | None:
    RDLogger.DisableLog("rdApp.*")
    return metric_key(smiles)


def massbank_records(path: Path) -> list[dict]:
    records, current = [], {}
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            if line.startswith("Name:"):
                if current:
                    records.append(current)
                current = {"source": "massbank-2026.03"}
            elif line.startswith("DB#:"):
                current["id"] = line[4:].strip()
                current["contributor"] = current["id"].split("-")[1]
            elif line.startswith("SMILES:"):
                current["smiles"] = line[7:].strip()
            elif line.startswith("Precursor_type:"):
                current["adduct"] = line[15:].strip()
            elif line.startswith("Ion_mode:"):
                current["mode"] = line[9:].strip().lower()
            elif line.startswith("Instrument_type:"):
                current["instrument"] = line[16:].strip()
    if current:
        records.append(current)
    return records


def multiplex_records(paths: list[Path]) -> list[dict]:
    records = []
    for path in paths:
        current = {}
        with path.open(encoding="utf-8", errors="replace") as file:
            for line in file:
                if line.startswith("BEGIN IONS"):
                    current = {"source": "multiplex", "contributor": "multiplex"}
                elif line.startswith("SMILES="):
                    current["smiles"] = line[7:].strip()
                elif line.startswith("NAME="):
                    current["adduct"] = MULTIPLEX_ADDUCTS.get(
                        line.strip().rsplit(" ", 1)[-1], "other"
                    )
                elif line.startswith("IONMODE="):
                    current["mode"] = line[8:].strip().lower()
                elif line.startswith("SOURCE_INSTRUMENT="):
                    current["instrument"] = line[18:].strip()
                elif line.startswith("SPECTRUMID="):
                    current["id"] = line[11:].strip()
                elif line.startswith("END IONS"):
                    records.append(current)
    return records


class BanksCLI(CLISettings):
    model_config = describe(
        "Audit of MassBank 2026.03 and the Multiplex Synthesis Library as bank "
        "references: spectra and structures by metric key, which are new against "
        "the labelled structures and against the pool and retrieval rows, by test "
        "adduct, polarity, instrument and MassBank contributor"
    )

    config: Path = Field(description="Experiment YAML file")
    external: Path = Field(default=Path("data/external"), description="Downloads")
    output: Path = Field(description="Directory to write")
    processes: int = Field(default=4, gt=0, description="Key worker processes")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: BanksCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=True)
    config = load_config(cli.config)
    records = massbank_records(
        cli.external / "massbank-2026.03/MassBank_NISTformat.msp"
    ) + multiplex_records(sorted((cli.external / "multiplex").glob("*.mgf")))
    frame = pl.DataFrame(records, infer_schema_length=None).drop_nulls("smiles")
    unique = frame["smiles"].unique().to_list()
    with multiprocessing.Pool(cli.processes) as workers:
        keys = list(
            tqdm(
                workers.imap(quiet_key, unique, chunksize=256),
                total=len(unique),
                desc="keys",
            )
        )
    frame = frame.join(
        pl.DataFrame({"smiles": unique, "metric_key": keys}), on="smiles"
    ).drop_nulls("metric_key")
    labelled = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key"]
    ).with_columns(labelled=pl.lit(True))
    known = (
        pl.concat(
            [
                pl.read_parquet(config.pretraining_dir / KEYS),
                key_codes(
                    pl.read_parquet(config.retrieval_dir / ROWS / STRUCTURES)[
                        "metric_key"
                    ]
                ),
            ]
        )
        .unique()
        .with_columns(pooled=pl.lit(True))
    )
    frame = (
        pl.concat([frame, key_codes(frame["metric_key"])], how="horizontal")
        .join(labelled.unique(), on="metric_key", how="left")
        .join(known, on=CODES, how="left")
        .with_columns(
            pl.col("labelled").fill_null(False),
            pl.col("pooled").fill_null(False),
            test_adduct=pl.col("adduct").is_in(list(ADDUCTS)),
        )
    )
    frame.drop(CODES).write_parquet(cli.output / "spectra.parquet")
    report = {}
    for source, part in frame.group_by("source"):
        new = part.filter(~pl.col("labelled"))
        report[source[0]] = {
            "spectra": part.height,
            "structures": part["metric_key"].n_unique(),
            "new spectra (structure not labelled)": new.height,
            "new structures": new["metric_key"].n_unique(),
            "new structures absent from pool": new.filter(~pl.col("pooled"))[
                "metric_key"
            ].n_unique(),
            "new spectra on test adducts": new.filter(pl.col("test_adduct")).height,
            "new spectra by adduct": dict(
                Counter(new["adduct"].to_list()).most_common(8)
            ),
            "new spectra by mode": dict(Counter(new["mode"].to_list())),
            "new spectra by instrument": dict(
                Counter(new["instrument"].to_list()).most_common(6)
            ),
            "new spectra by contributor": dict(
                Counter(new["contributor"].to_list()).most_common(12)
            ),
        }
    print(json.dumps(report, indent=1), flush=True)
    (cli.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    CliApp.run(BanksCLI)
