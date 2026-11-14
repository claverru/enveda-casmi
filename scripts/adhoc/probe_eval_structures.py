from pathlib import Path

import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.inference.pipeline import molecule_candidates


class StructuresCLI(CLISettings):
    model_config = describe(
        "Which structures stand behind the candidate keys of an evaluation set? Runs "
        "the inference's candidate building (enveda_casmi.inference.pipeline, with the "
        "bundle's code on PYTHONPATH) on a test-format directory and writes every "
        "molecule's candidate keys with their SMILES, for scorers that read the "
        "structure (probe_fragment_tokens.py --evaluation)"
    )

    bundle: Path = Field(description="Bundle directory")
    data: Path = Field(description="Evaluation set directory")
    pool: Path = Field(description="Structure pool directory")
    retrieval: Path = Field(description="Retrieval cache directory")
    output: Path = Field(description="Parquet file to write")

    def cli_cmd(self) -> None:
        found = molecule_candidates(
            self.bundle, self.data, self.pool, self.retrieval, torch.device("cuda")
        )
        rows = [
            (name, key, record.smiles)
            for name, molecule in zip(found.molecule_ids, found.inputs, strict=True)
            for key, record in molecule.structures.items()
        ]
        self.output.parent.mkdir(parents=True, exist_ok=True)
        frame = pl.DataFrame(
            rows, schema=["molecule_id", "key", "smiles"], orient="row"
        )
        frame.write_parquet(self.output)
        print(f"{frame['molecule_id'].n_unique()} molecules, {frame.height} structures")


if __name__ == "__main__":
    CliApp.run(StructuresCLI)
