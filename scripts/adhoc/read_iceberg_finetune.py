import json
import sys
from pathlib import Path

import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.iceberg.model import Iceberg, predict_spectra

sys.path.insert(0, str(Path(__file__).parent))
from read_glacier_finetune import enveda_read, isomer_read

ISOMER_ADDUCTS = ("[M+H]+", "[M+Na]+")
ENVEDA_ADDUCTS = ("[M+H]+",)


class ReadCLI(CLISettings):
    model_config = describe(
        "Reads ICEBERG weights (iceberg.pt of the port) with read_glacier_finetune.py's "
        "two reads, through enveda_casmi.iceberg: the truth's isomer reciprocal rank "
        "by entropy similarity on validation-300 molecules outside MassSpecGym "
        "training, [M+H]+ and [M+Na]+ (candidates at the --energies grid, --instrument), "
        "and the truth's entropy similarity and cosine on held-out enveda-180 [M+H]+ "
        "spectra (own energy, QTOF). Writes summary.json and molecules.parquet with "
        "the reciprocal rank as iceberg_rr"
    )

    config: Path = Field(description="Experiment YAML file")
    weights: Path = Field(description="iceberg.pt")
    data: Path = Field(description="validation-300 folder of the forward-model probe")
    massspecgym: Path = Field(description="MassSpecGym labels.parquet")
    held_out: Path = Field(
        description="molecules.parquet of probe-isomer-negatives-20k (library column)"
    )
    output: Path = Field(description="Directory to write")
    energies: tuple[float, ...] = Field(
        default=(20.0, 40.0), description="Grid energies for the candidates"
    )
    instrument: str = Field(
        default="Orbitrap", description="Instrument input for validation candidates"
    )
    enveda_spectra: int = Field(
        default=500, description="Held-out enveda-180 spectra per polarity"
    )
    device: str = Field(default="cuda", description="cpu or cuda")
    batch: int = Field(default=32, description="Structures per forward pass")
    threads: int = Field(default=4, description="Torch CPU threads")
    seed: int = Field(default=0, description="Sampling seed of the enveda-180 slice")
    adducts: tuple[str, ...] = Field(
        default=ISOMER_ADDUCTS,
        description="Isomer-read adducts (validation-300 has [M+H]+, [M-H]-, [M+Na]+)",
    )
    enveda_adducts: tuple[str, ...] = Field(
        default=ENVEDA_ADDUCTS,
        description="enveda-180 realism-read adducts ([M+H]+, [M-H]-)",
    )

    def cli_cmd(self) -> None:
        run(self)


def run(cli: ReadCLI) -> None:
    torch.set_num_threads(cli.threads)
    config = load_config(cli.config)
    model = Iceberg.load(cli.weights, torch.device(cli.device))

    def predict(smiles, energies, adducts, instruments, desc):
        print(desc, len(smiles), flush=True)
        return predict_spectra(
            model, smiles, energies, adducts, instruments, cli.batch, progress=True
        )

    cli.output.mkdir(parents=True, exist_ok=True)
    results, summary = isomer_read(cli, config, predict, cli.adducts)
    results.rename({"glacier_rr": "iceberg_rr"}).write_parquet(
        cli.output / "molecules.parquet"
    )
    summary = {
        key: {
            ("iceberg_rr" if name == "glacier_rr" else name): value
            for name, value in values.items()
        }
        for key, values in summary.items()
    }
    summary |= enveda_read(cli, config, predict, cli.enveda_adducts)
    (cli.output / "summary.json").write_text(json.dumps(summary, indent=2))
    table = pl.DataFrame(
        [
            {
                "read": key,
                **{
                    name: None if item is None else float(item)
                    for name, item in values.items()
                },
            }
            for key, values in summary.items()
        ],
        strict=False,
    )
    print(f"weights {cli.weights}")
    with pl.Config(tbl_rows=20, tbl_cols=10, tbl_width_chars=200, float_precision=3):
        print(table)


if __name__ == "__main__":
    CliApp.run(ReadCLI)
