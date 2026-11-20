import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.iceberg.model import Iceberg, predict_spectra
from enveda_casmi.inference.forward_rerank import match_statistics, merged
from scripts.adhoc import refit_coconut_class2 as refit

ADDUCT = "[M+H]+"
INSTRUMENTS = ("Orbitrap", "QTOF")
STATISTICS = (
    "iceberg_entropy",
    "iceberg_cosine",
    "iceberg_predicted_matched",
    "iceberg_measured_explained",
    "iceberg_strong_absent",
)
PREFIXES = {"v": "validation", "m": "mined", "e": "e180"}


class IcebergHeadsCLI(CLISettings):
    model_config = describe(
        "ICEBERG match statistics (released msg_all weights, our port) for the head "
        "candidates of the class-2 union tables against each molecule's [M+H]+ "
        "spectra, averaged over spectra; writes molecule, smiles and five statistics"
    )

    union: Path = Field(description="Union parquet with row, molecule, smiles, head")
    output: Path = Field(description="Parquet to write")
    iceberg: Path = Field(
        default=Path("outputs/kaggle/glacier-rerank-v9/dataset"),
        description="Folder with iceberg.pt and rerank.json",
    )
    device: str = Field(default="cuda", description="Torch device")
    limit: int | None = Field(default=None, description="Molecules, for checks")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: IcebergHeadsCLI) -> None:
    settings = json.loads((cli.iceberg / "rerank.json").read_text())
    energies = np.array(settings["energies"])
    heads = (
        pl.read_parquet(cli.union, columns=["molecule", "smiles", "head"])
        .filter(pl.col("head"))
        .select("molecule", "smiles")
        .unique()
        .sort("molecule")
    )
    names = heads["molecule"].unique().sort().to_list()
    if cli.limit:
        names = names[: cli.limit]
        heads = heads.filter(pl.col("molecule").is_in(names))
    config = load_config(
        Path("outputs/kaggle/joint-list-refits/dataset/inputs/config.yaml")
    )
    queries = refit.molecule_queries(
        SimpleNamespace(work=refit.WORK),
        config,
        {
            source: [name for name in names if PREFIXES[name[0]] == source]
            for source in PREFIXES.values()
        },
    )
    spectra = {
        name: [
            (
                mzs,
                heights,
                energy,
                instrument if instrument in INSTRUMENTS else "Orbitrap",
            )
            for mzs, heights, energy, adduct, instrument in queries.get(name, [])
            if adduct == ADDUCT
        ]
        for name in names
    }
    heads = heads.filter(pl.col("molecule").is_in([n for n in names if spectra[n]]))
    texts = {
        text: canonical_smiles(text) for text in heads["smiles"].unique().to_list()
    }
    requests = sorted(
        {
            (texts[text], instrument)
            for name, text in heads.iter_rows()
            if texts[text] is not None
            for _, _, _, instrument in spectra[name]
        }
    )
    rows = [
        (text, instrument, energy)
        for text, instrument in requests
        for energy in energies
    ]
    print(f"{heads.height} candidates, {len(rows)} spectra to predict", flush=True)
    model = Iceberg.load(cli.iceberg / "iceberg.pt", torch.device(cli.device))
    mzs, heights = predict_spectra(
        model,
        [text for text, _, _ in rows],
        [float(energy) for _, _, energy in rows],
        [ADDUCT] * len(rows),
        [instrument for _, instrument, _ in rows],
        settings["iceberg_batch"] * 2,
        progress=True,
    )
    predictions = {}
    for index, (text, instrument, _) in enumerate(rows):
        count = int((heights[index] > 0).sum())
        predictions.setdefault((text, instrument), []).append(
            (
                mzs[index, :count].astype(np.float64),
                heights[index, :count].astype(np.float64),
            )
        )
    found = []
    for name, text in heads.iter_rows():
        canonical = texts[text]
        values = np.zeros(len(STATISTICS))
        if canonical is not None:
            for query_mzs, query_heights, energy, instrument in spectra[name]:
                predicted = predictions[(canonical, instrument)]
                if energy > 0:
                    chosen = predicted[int(np.abs(energies - energy).argmin())]
                else:
                    chosen = merged(
                        np.concatenate([item[0] for item in predicted]),
                        np.concatenate([item[1] for item in predicted]),
                    )
                values += np.array(match_statistics(query_mzs, query_heights, *chosen))
            values /= len(spectra[name])
        found.append(values)
    values = np.stack(found) if found else np.zeros((0, len(STATISTICS)))
    heads.with_columns(
        **{name: pl.Series(values[:, index]) for index, name in enumerate(STATISTICS)}
    ).write_parquet(cli.output)
    print(f"wrote {heads.height} rows to {cli.output}", flush=True)


if __name__ == "__main__":
    CliApp.run(IcebergHeadsCLI)
