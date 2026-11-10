from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import MAX_SPECTRA, spectrum_tensors, token_layout
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_arrays, spectrum_features
from enveda_casmi.evaluation.metrics import SEPARATOR, validate_submission
from enveda_casmi.inference.generation import (
    FALLBACK_SMILES,
    generate,
    rank_by_count,
)
from enveda_casmi.kaggle import discover_data_root
from enveda_casmi.modeling.model import MoleculeModel

MOLECULE_BATCH = 16
UNKNOWN_STRUCTURE = -2


class PredictCLI(CLISettings):
    model_config = describe(
        "Write submission.csv from an exported bundle: generate structures for each "
        "test molecule and rank them"
    )

    bundle: Path = Field(description="Exported bundle directory")
    output: Path = Field(description="Submission CSV to write")
    data_root: Path | None = Field(
        default=None,
        description="Directory of test.parquet; defaults to the Kaggle input mount",
    )
    device: str = Field(default="cuda", description="Torch device, cuda or cpu")

    def cli_cmd(self) -> None:
        config = load_config(self.bundle / "config.yaml")
        data_root = self.data_root or discover_data_root()
        device = torch.device(self.device if torch.cuda.is_available() else "cpu")
        spectra = spectrum_features(
            pl.read_parquet(
                data_root / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
            )
        )
        arrays = spectrum_arrays(spectra, config.spectra)
        model = MoleculeModel(config)
        model.load_state_dict(
            torch.load(self.bundle / "model.pt", map_location="cpu", weights_only=True)
        )
        model.to(device).eval()
        random = np.random.default_rng(config.seed)
        groups = (
            spectra.with_row_index("position")
            .group_by("molecule_id", maintain_order=True)
            .agg(pl.col("position").head(MAX_SPECTRA), pl.col("neutral_mass").median())
        )
        rows = []
        for part in groups.iter_slices(MOLECULE_BATCH):
            positions = part["position"].to_list()
            indices = np.concatenate(positions)
            batch = {
                key: value.to(device)
                for key, value in spectrum_tensors(arrays, indices, indices).items()
            }
            owners = np.repeat(
                np.arange(len(positions)), [len(item) for item in positions]
            )
            batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
            batch |= token_layout(arrays.counts[indices], owners, len(positions))
            batch["spectrum_structures"] = torch.full(
                (len(indices),), UNKNOWN_STRUCTURE, device=device
            )
            with (
                torch.inference_mode(),
                torch.autocast(device.type, dtype=torch.bfloat16),
            ):
                tokens = model.encoder(batch)
                results = generate(
                    model,
                    tokens,
                    part["neutral_mass"].to_list(),
                    config.generation.samples,
                    config,
                    random,
                    tokens.votes,
                )
            for name, result in zip(part["molecule_id"], results, strict=True):
                guesses = rank_by_count(result.candidates, config.generation.guesses)
                smiles = [item.smiles for item in guesses] or [FALLBACK_SMILES]
                rows.append((name, SEPARATOR.join(smiles)))
        submission = pl.DataFrame(rows, schema=["molecule_id", "smiles"], orient="row")
        validate_submission(
            submission, pl.read_csv(data_root / "sample_submission.csv")
        )
        self.output.parent.mkdir(parents=True, exist_ok=True)
        submission.write_csv(self.output)


if __name__ == "__main__":
    CliApp.run(PredictCLI)
