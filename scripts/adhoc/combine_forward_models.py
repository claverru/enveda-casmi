import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.glacier.training import load_finetuned, predict_conditioned
from enveda_casmi.iceberg.model import Iceberg, predict_spectra

sys.path.insert(0, str(Path(__file__).parent))
from probe_forward_model_isomers import NOVEL, reciprocal_rank
from read_glacier_finetune import isomer_read

ADDUCTS = ("[M+H]+", "[M+Na]+")
WEIGHTS = tuple(round(step / 10, 1) for step in range(11))


class CombineCLI(CLISettings):
    model_config = describe(
        "Blends fine-tuned GLACIER and fine-tuned ICEBERG on read_glacier_finetune.py's "
        "isomer read (validation-300 molecules outside MassSpecGym training, [M+H]+ and "
        "[M+Na]+): per candidate, (1 - w) GLACIER + w ICEBERG entropy similarity, raw and "
        "z-scored within each list, for w in 0..1. Prints the truth's isomer reciprocal "
        "rank per w, the paired difference against GLACIER alone per molecule and the "
        "two models' agreement. Writes molecules.parquet and summary.json"
    )

    config: Path = Field(description="Experiment YAML file")
    released: Path = Field(description="Released GLACIER best.ckpt")
    checkpoint: Path = Field(description="Fine-tuned GLACIER checkpoint")
    weights: Path = Field(description="Fine-tuned ICEBERG iceberg.pt")
    data: Path = Field(description="validation-300 folder of the forward-model probe")
    massspecgym: Path = Field(description="MassSpecGym labels.parquet")
    output: Path = Field(description="Directory to write")
    energies: tuple[float, ...] = Field(
        default=(20.0, 40.0), description="Grid energies for the candidates"
    )
    instrument: str = Field(default="Orbitrap", description="Candidate instrument")
    device: str = Field(default="cpu", description="cpu or cuda")
    batch: int = Field(default=32, description="Prediction batch")
    threads: int = Field(default=4, description="Torch CPU threads")
    adducts: tuple[str, ...] = Field(
        default=ADDUCTS, description="Read adducts (validation-300 has [M+H]+, [M-H]-, [M+Na]+)"
    )

    def cli_cmd(self) -> None:
        run(self)


def zscored(values: np.ndarray) -> np.ndarray:
    spread = values.std()
    return (values - values.mean()) / spread if spread > 0 else values * 0.0


def blended(results: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for record in results.iter_rows(named=True):
        glacier = np.array(record["glacier"])
        iceberg = np.array(record["iceberg"])
        item = {
            "structure": record["structure"],
            "adduct": record["adduct"],
            "nearest": record["nearest"],
        }
        for weight in WEIGHTS:
            item[f"raw {weight}"] = reciprocal_rank(
                (1 - weight) * glacier + weight * iceberg
            )
            item[f"z {weight}"] = reciprocal_rank(
                (1 - weight) * zscored(glacier) + weight * zscored(iceberg)
            )
        item["glacier first"] = int(glacier.argmax() == 0)
        item["iceberg first"] = int(iceberg.argmax() == 0)
        rows.append(item)
    return pl.DataFrame(rows)


def summarize(table: pl.DataFrame) -> dict:
    summary = {}
    for adduct in table["adduct"].unique(maintain_order=True).to_list():
        for label, mask in (
            ("all", pl.lit(True)),
            ("novel", pl.col("nearest") < NOVEL),
        ):
            part = table.filter(pl.col("adduct") == adduct, mask)
            base = part["raw 0.0"].to_numpy()
            entry = {"molecules": part.height}
            for kind in ("raw", "z"):
                for weight in WEIGHTS:
                    values = part[f"{kind} {weight}"].to_numpy()
                    delta = values - base
                    entry[f"{kind} {weight}"] = {
                        "rr": float(values.mean()),
                        "delta": float(delta.mean()),
                        "se": float(delta.std(ddof=1) / np.sqrt(len(delta))),
                        "better": int((delta > 0).sum()),
                        "worse": int((delta < 0).sum()),
                    }
            glacier = part["glacier first"].to_numpy()
            iceberg = part["iceberg first"].to_numpy()
            entry["first"] = {
                "glacier": int(glacier.sum()),
                "iceberg": int(iceberg.sum()),
                "both": int((glacier & iceberg).sum()),
                "only iceberg": int((iceberg & (1 - glacier)).sum()),
                "only glacier": int((glacier & (1 - iceberg)).sum()),
                "rr correlation": float(
                    np.corrcoef(part["raw 0.0"].to_numpy(), part["raw 1.0"].to_numpy())[
                        0, 1
                    ]
                ),
            }
            summary[f"{adduct} {label}"] = entry
    return summary


def run(cli: CombineCLI) -> None:
    torch.set_num_threads(cli.threads)
    device = torch.device(cli.device)
    config = load_config(cli.config)
    cli.output.mkdir(parents=True, exist_ok=True)
    glacier_model = load_finetuned(cli.checkpoint, cli.released, device)
    iceberg_model = Iceberg.load(cli.weights, device)

    def glacier(smiles, energies, adducts, instruments, desc):
        return predict_conditioned(
            glacier_model,
            smiles,
            energies,
            adducts,
            instruments,
            cli.batch,
            device,
            lambda items: tqdm(items, desc=f"glacier {desc}"),
        )

    def iceberg(smiles, energies, adducts, instruments, desc):
        print(f"iceberg {desc} {len(smiles)}", flush=True)
        return predict_spectra(
            iceberg_model,
            smiles,
            energies,
            adducts,
            instruments,
            cli.batch,
            progress=True,
        )

    first, _ = isomer_read(cli, config, glacier, cli.adducts)
    second, _ = isomer_read(cli, config, iceberg, cli.adducts)
    results = first.select(
        "structure", "adduct", "nearest", "candidates", glacier="scores"
    ).join(
        second.select("structure", "adduct", iceberg="scores"),
        on=["structure", "adduct"],
    )
    assert (results["glacier"].list.len() == results["iceberg"].list.len()).all()
    table = blended(results)
    table.write_parquet(cli.output / "molecules.parquet")
    summary = summarize(table)
    (cli.output / "summary.json").write_text(json.dumps(summary, indent=2))
    for key, entry in summary.items():
        print(key, entry["molecules"], "first", entry["first"])
        for kind in ("raw", "z"):
            print(
                " ",
                kind,
                " ".join(
                    f"{weight}:{entry[f'{kind} {weight}']['rr']:.3f}({entry[f'{kind} {weight}']['delta']:+.3f}±{entry[f'{kind} {weight}']['se']:.3f})"
                    for weight in WEIGHTS
                ),
            )


if __name__ == "__main__":
    CliApp.run(CombineCLI)
