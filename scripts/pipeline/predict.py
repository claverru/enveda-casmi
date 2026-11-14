from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import SEPARATOR, validate_submission
from enveda_casmi.inference.forward_rerank import (
    ForwardReranker,
    measured_queries,
)
from enveda_casmi.inference.generation import FALLBACK_SMILES
from enveda_casmi.inference.pipeline import molecule_candidates
from enveda_casmi.inference.ranking import CandidateScorer, candidate_table
from enveda_casmi.kaggle import discover_data_root

SCORER = "scorer.json"
RANKER = "ranker.pt"


class PredictCLI(CLISettings):
    model_config = describe(
        "Write submission.csv from an exported bundle: for each test molecule, a "
        "spectral list (the bank's structures by best memory-query cosine, queries' "
        "timsTOF input off), a fingerprint list (the bundle's labelled structures and "
        "the pool by predicted-fingerprint cosine) and generated structures, all within "
        "the mass tolerance; every candidate gets match, fragmentation and database-prior "
        "features, and the bundle's candidate scorer ranks them"
    )

    bundle: Path = Field(description="Exported bundle directory")
    output: Path = Field(description="Submission CSV to write")
    data_root: Path | None = Field(
        default=None,
        description="Directory of test.parquet; defaults to the Kaggle input mount",
    )
    pool: Path = Field(
        description="Structure pool directory (fingerprint gaps, graph codes, hydrogens)"
    )
    retrieval: Path = Field(
        description="Retrieval cache directory (pool priors and graphless rows)"
    )
    glacier: Path | None = Field(
        default=None,
        description="GLACIER folder (glacier.pt, rerank.json): rerank the top "
        "candidates of each molecule without a strong spectral match (best "
        "spectral cosine below the gate) by the scorer score plus match statistics "
        "of their GLACIER-predicted spectra against the measured ones of the "
        "listed adducts",
    )
    device: str = Field(default="cuda", description="Torch device, cuda or cpu")

    def cli_cmd(self) -> None:
        data_root = self.data_root or discover_data_root()
        device = torch.device(self.device if torch.cuda.is_available() else "cpu")
        found = molecule_candidates(
            self.bundle, data_root, self.pool, self.retrieval, device
        )
        guesses = found.config.generation.guesses
        scorer = CandidateScorer.load(self.bundle / SCORER)
        head = None
        if (self.bundle / RANKER).exists():
            from enveda_casmi.inference.head import HeadRanker

            head = HeadRanker(self.bundle / RANKER, found, device)
        tables = [
            candidate_table(molecule, molecule_lists)
            for molecule, molecule_lists in zip(found.inputs, found.lists, strict=True)
        ]
        if head is None:
            scores = [scorer.scores(features) for _, features in tables]
            orders = [np.argsort(-values, kind="stable") for values in scores]
            if self.glacier is not None and any(keys for keys, _ in tables):
                reranker = ForwardReranker.load(self.glacier, device)
                smiles = [
                    [molecule.structures[key].smiles for key in keys]
                    for molecule, (keys, _) in zip(found.inputs, tables, strict=True)
                ]
                chosen = [reranker.reranks(features) for _, features in tables]
                orders = reranker.reordered(
                    scores,
                    smiles,
                    chosen,
                    measured_queries(
                        data_root, found.molecule_ids, found.config, reranker.adducts
                    ),
                    progress=True,
                )
            ranked = [
                [keys[index] for index in order[:guesses]]
                for (keys, _), order in zip(tables, orders, strict=True)
            ]
        else:
            ranked = [
                head.ranked(index, keys, features, guesses)
                for index, (keys, features) in enumerate(tables)
            ]
        rows = [
            (
                name,
                SEPARATOR.join(
                    [molecule.structures[key].smiles for key in keys]
                    or [FALLBACK_SMILES]
                ),
            )
            for name, molecule, keys in zip(
                found.molecule_ids, found.inputs, ranked, strict=True
            )
        ]
        submission = pl.DataFrame(rows, schema=["molecule_id", "smiles"], orient="row")
        validate_submission(
            submission, pl.read_csv(data_root / "sample_submission.csv")
        )
        self.output.parent.mkdir(parents=True, exist_ok=True)
        submission.write_csv(self.output)


if __name__ == "__main__":
    CliApp.run(PredictCLI)
