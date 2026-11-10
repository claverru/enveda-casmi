import json
from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import mean_reciprocal_rank


class ScoreCLI(CLISettings):
    model_config = describe(
        "Score a submission against a molecule_id,smiles solution with the "
        "competition's MRR@25 matching"
    )

    submission: Path = Field(description="Submission CSV")
    solution: Path = Field(description="Solution CSV holding one SMILES per molecule")

    def cli_cmd(self) -> None:
        score = mean_reciprocal_rank(
            pl.read_csv(self.solution), pl.read_csv(self.submission)
        )
        print(json.dumps({"mrr25": score}))


if __name__ == "__main__":
    CliApp.run(ScoreCLI)
