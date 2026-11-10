from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.modeling.frigid import BERT_CONFIG, load_tokenizer
from enveda_casmi.representations import safe


class FitCLI(CLISettings):
    model_config = describe(
        "Count FRIGID SAFE token lengths per heavy-atom count over the training "
        "structures, as the length prior FRIGID samples from"
    )

    structures: Path = Field(description="structures.parquet of a prepared cache")
    tokenizer: Path = Field(description="SAFE-GPT tokenizer.json used by FRIGID")
    output: Path = Field(description="Length table to write, heavy atoms by tokens")

    def cli_cmd(self) -> None:
        tokenizer = load_tokenizer(self.tokenizer)
        smiles = pl.read_parquet(self.structures, columns=["smiles"])["smiles"]
        heavy_atoms, lengths = [], []
        for text in smiles:
            molecule = Chem.MolFromSmiles(text)
            heavy_atoms.append(molecule.GetNumHeavyAtoms())
            lengths.append(len(tokenizer.encode(safe.encode(molecule)).ids))
        width = BERT_CONFIG["max_position_embeddings"] + 1
        table = np.zeros((max(heavy_atoms) + 1, width), dtype=np.int64)
        np.add.at(table, (heavy_atoms, np.minimum(lengths, width - 1)), 1)
        np.save(self.output, table)


if __name__ == "__main__":
    CliApp.run(FitCLI)
