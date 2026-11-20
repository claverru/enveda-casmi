import json
import pathlib
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.dataset import ATOM_COUNTS
from enveda_casmi.iceberg.model import released_weights
from enveda_casmi.inference.formula_pool import POOL_KEYS
from enveda_casmi.inference.forward_rerank import (
    DATABASE_NAMES,
    ICEBERG_WEIGHTS,
    MEMBERS,
    SETTINGS,
    WEIGHTS,
)
from enveda_casmi.inference.mist_features import WEIGHTS as MIST_WEIGHTS
from enveda_casmi.mist.model import Mist
from enveda_casmi.provenance import sha256_file, write_manifest

ROOT = Path(__file__).resolve().parents[2]
OVERLAY = (
    "src/enveda_casmi/glacier/__init__.py",
    "src/enveda_casmi/glacier/LICENSE",
    "src/enveda_casmi/glacier/features.py",
    "src/enveda_casmi/glacier/graphormer.py",
    "src/enveda_casmi/glacier/model.py",
    "src/enveda_casmi/glacier/training.py",
    "src/enveda_casmi/iceberg/__init__.py",
    "src/enveda_casmi/iceberg/LICENSE",
    "src/enveda_casmi/iceberg/graphs.py",
    "src/enveda_casmi/iceberg/model.py",
    "src/enveda_casmi/inference/forward_rerank.py",
    "src/enveda_casmi/inference/formula_pool.py",
    "src/enveda_casmi/inference/mist_features.py",
    "src/enveda_casmi/mist/__init__.py",
    "src/enveda_casmi/mist/LICENSE",
    "src/enveda_casmi/mist/annotation.py",
    "src/enveda_casmi/mist/model.py",
    "scripts/pipeline/predict.py",
)


class BuildCLI(CLISettings):
    model_config = describe(
        "Build the GLACIER folder for predict.py --glacier and its Kaggle dataset: "
        "the fine-tuned GLACIER weights with the released hyperparameters "
        "(glacier.pt), the released ICEBERG msg_all weights (iceberg.pt), the "
        "fine-tuned MIST weights (mist.pt), the formula key of "
        "every pool structure (pool_keys.npy), the ChEBI and PubChemLite members "
        "(members.parquet), the rerank settings (rerank.json: "
        "shortlist depth, shortlist and union weights, member cap, gate, adducts, "
        "MIST adducts and spectra, grid energies, batches, ICEBERG share of the "
        "entropy weight, confident-leader probability and batch) and a code overlay "
        "(code/: the plain-torch GLACIER, ICEBERG and MIST ports, the rerank "
        "modules and "
        "predict.py) that the notebook copies over the bundle's code"
    )

    checkpoint: Path = Field(
        description="Released GLACIER best.ckpt from ms-pred (hyperparameters)"
    )
    finetuned: Path = Field(
        description="Lightning checkpoint of finetune_glacier.py (model weights)"
    )
    mist: Path = Field(description="Checkpoint of finetune_mist.py")
    iceberg: Path = Field(
        description="Released ICEBERG msg_all folder with gen/ and inten_contr/"
    )
    pool_keys: Path = Field(
        description="pool_keys.npy of probe_formula_wide_rerank.py for --pool"
    )
    pool: Path = Field(description="Structure pool directory the keys belong to")
    members: Path = Field(
        description="members.parquet of build_database_members.py: ChEBI and "
        "PubChemLite membership and the log PubChemLite annotation-type count of "
        "each member key, union features"
    )
    output: Path = Field(description="New directory")
    depth: int = Field(description="Candidates reranked per molecule")
    weights: dict[str, float] = Field(
        description="The shortlist's fused-score weights on the scorer score and "
        "the match statistics, as JSON; they pick the leader whose formula is "
        "extended"
    )
    union_weights: dict[str, float] = Field(
        description="The union's weights on the scorer score, unscored flag, "
        "database prior, match statistics, MIST cosines and database memberships, "
        "as JSON"
    )
    cap: int = Field(default=2000, description="Pool members kept per formula")
    gate: float = Field(
        default=0.9,
        description="Best spectral cosine from which a molecule keeps the scorer's "
        "order (the candidate scorer's gate)",
    )
    energies: tuple[float, ...] = Field(
        default=(20.0, 40.0), description="Collision energies predicted"
    )
    adducts: tuple[str, ...] = Field(
        description="Adducts of the measured spectra to compare against"
    )
    mist_adducts: tuple[str, ...] = Field(
        default=("[M+H]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"),
        description="Adducts of the measured spectra MIST reads",
    )
    mist_spectra: int = Field(default=16, description="MIST spectra per molecule")
    batch: int = Field(default=64, description="Spectra per forward pass")
    iceberg_share: float = Field(
        default=0.5,
        description="ICEBERG entropy weight as a share of the GLACIER entropy weight "
        "of the score that ordered the open-regime list",
    )
    iceberg_confident: float = Field(
        default=0.5,
        description="Leader probability (softmax of that score) from which ICEBERG "
        "leaves rank 1 in place",
    )
    iceberg_batch: int = Field(default=8, description="Structures per ICEBERG pass")
    mist_batch: int = Field(default=256, description="Spectra per MIST pass")

    def cli_cmd(self) -> None:
        torch.serialization.add_safe_globals([pathlib.PosixPath])
        saved = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.output.mkdir(parents=True)
        tuned = torch.load(self.finetuned, map_location="cpu", weights_only=True)
        torch.save(
            {
                "state_dict": {
                    name.removeprefix("model."): value
                    for name, value in tuned["state_dict"].items()
                    if name.startswith("model.")
                },
                "hyper_parameters": dict(saved["hyper_parameters"]),
                "training_metadata": saved["training_metadata"],
            },
            self.output / WEIGHTS,
        )
        torch.save(
            {"mist": Mist.load(self.mist, torch.device("cpu")).checkpoint()},
            self.output / MIST_WEIGHTS,
        )
        torch.save(released_weights(self.iceberg), self.output / ICEBERG_WEIGHTS)
        keys = np.load(self.pool_keys, mmap_mode="r")
        if len(keys) != len(np.load(self.pool / ATOM_COUNTS, mmap_mode="r")):
            raise ValueError("the pool keys do not match the pool")
        shutil.copy2(self.pool_keys, self.output / POOL_KEYS)
        (
            pl.read_parquet(self.members)
            .filter(pl.col("chebi") | pl.col("pubchemlite"))
            .select(
                "metric_key",
                pl.col("chebi").cast(pl.Float64),
                pl.col("pubchemlite").cast(pl.Float64),
                annotations=pl.col("annotations").cast(pl.Float64).log1p(),
            )
            .write_parquet(self.output / MEMBERS)
        )
        if not set(DATABASE_NAMES) <= set(self.union_weights):
            raise ValueError("the union weights miss the database features")
        settings = {
            "depth": self.depth,
            "weights": self.weights,
            "union_weights": self.union_weights,
            "cap": self.cap,
            "gate": self.gate,
            "energies": list(self.energies),
            "adducts": list(self.adducts),
            "mist_adducts": list(self.mist_adducts),
            "mist_spectra": self.mist_spectra,
            "batch": self.batch,
            "mist_batch": self.mist_batch,
            "iceberg_share": self.iceberg_share,
            "iceberg_confident": self.iceberg_confident,
            "iceberg_batch": self.iceberg_batch,
        }
        (self.output / SETTINGS).write_text(json.dumps(settings, indent=2) + "\n")
        for name in OVERLAY:
            target = self.output / "code" / name.removeprefix("src/")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        write_manifest(
            self.output,
            "glacier",
            {
                "checkpoint_sha256": sha256_file(self.checkpoint),
                "finetuned_sha256": sha256_file(self.finetuned),
                "mist_sha256": sha256_file(self.mist),
                "iceberg_gen_sha256": sha256_file(self.iceberg / "gen" / "best.ckpt"),
                "iceberg_inten_sha256": sha256_file(
                    self.iceberg / "inten_contr" / "best.ckpt"
                ),
                "pool_keys_sha256": sha256_file(self.pool_keys),
                "pool": self.pool.resolve().name,
                **settings,
            },
            [
                str(self.checkpoint.resolve()),
                str(self.finetuned.resolve()),
                str(self.mist.resolve()),
                str(self.iceberg.resolve()),
                str(self.pool_keys.resolve()),
                str(self.members.resolve()),
            ],
            rule_version=6,
        )


if __name__ == "__main__":
    CliApp.run(BuildCLI)
