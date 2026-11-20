from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.queries import blended_bits, load_joint
from enveda_casmi.crossencoder.store import (
    REFERENCE,
    novo_file,
    pack_directory,
    referenced,
)
from enveda_casmi.crossencoder.worlds import BANNED, Exclusion, load_banned, query_frame
from enveda_casmi.data.spectra import spectrum_arrays
from enveda_casmi.inference.generation import rank_by_count
from enveda_casmi.modular.structures import sample_structures
from enveda_casmi.training.runs import compile_denoiser, configure_process


class NovoCLI(CLISettings):
    model_config = describe(
        "De novo lists of the joint model (merged-64 recipe of joint_novo.py) for the "
        "molecules of a cross-encoder set, the top 25 by inference's order "
        "(rank_by_count) kept. --world masked: the molecule's own structure masked out "
        "of the encoder's kNN prior (class 2 and 3 lists, every molecule); --world "
        "class1: the rows of banned.npz out of the prior instead, the molecules with a "
        "reference spectrum only (class 1 lists). Molecules are drawn in chunks of "
        "--chunk (boundaries fixed on the split's molecule list, seeded per chunk), "
        "each written to novo-shards/<world>-<split>/ and skipped on a restart; the "
        "shards are then merged into novo-<world>-<split>.parquet (molecule_id, "
        "novo_smiles, novo_counts, samples) in the pack, one file per split"
    )

    output: Path = Field(
        description="Set directory with molecules.parquet and test.parquet"
    )
    pack: str = Field(description="Joint pack name")
    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")
    world: str = Field(description="masked or class1")
    split: str = Field(default="all", description="Molecule split to sample")
    samples: int = Field(default=64, description="Decoder samples per molecule")
    chunk: int = Field(default=128, description="Molecules a shard")
    device: str = Field(default="cuda", description="Torch device")
    threads: int = Field(default=4, description="Torch threads")
    sample_batch: int | None = Field(
        default=None,
        description="Decoder samples per batch before the atom budget, if not the "
        "joint config's",
    )

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        device = torch.device(self.device)
        joint, joint_config = load_joint(self.joint, device)
        if self.sample_batch is not None:
            joint_config = joint_config.model_copy(
                update={
                    "generation": joint_config.generation.model_copy(
                        update={"sample_batch": self.sample_batch}
                    )
                }
            )
        molecules, spectra = query_frame(self.output)
        banned = load_banned(self.output / BANNED)
        reference = referenced(
            molecules["polarity"].to_numpy(),
            np.where(np.load(self.output / REFERENCE), 1, -1),
        )
        wanted = np.ones(molecules.height, bool)
        if self.split != "all":
            wanted &= (molecules["split"] == self.split).to_numpy()
        masked = self.world == "masked"
        if not masked:
            wanted &= reference
        banned = [item for item, flag in zip(banned, wanted, strict=True) if flag]
        molecules = molecules.filter(pl.Series(wanted))
        target = pack_directory(self.output, self.pack)
        shards = target / "novo-shards" / f"{self.world}-{self.split}"
        shards.mkdir(parents=True, exist_ok=True)
        compile_denoiser(joint.model)
        seed = joint_config.seed
        for number, start in enumerate(
            tqdm(range(0, molecules.height, self.chunk), desc="novo")
        ):
            path = shards / f"chunk-{number:05d}.parquet"
            if path.exists():
                continue
            group = molecules.slice(start, self.chunk)
            keep = group["molecule_id"]
            rows = spectra.filter(pl.col("molecule_id").is_in(keep.implode()))
            lost = banned[start : start + self.chunk]
            arrays = spectrum_arrays(rows, joint_config.spectra)
            exclusion = None if masked else Exclusion(lost, device)
            truths = (
                group["structure"].to_numpy().astype(np.int64)
                if masked
                else exclusion.ids()
            )
            encoded = blended_bits(
                joint,
                rows,
                arrays,
                keep.to_list(),
                truths,
                exclusion,
                device,
                joint_config.generation.mass_tolerance_ppm,
                None,
                None,
                False,
            )
            torch.manual_seed(seed + number)
            random = np.random.default_rng((seed, number))
            with (
                torch.inference_mode(),
                torch.autocast(device.type, dtype=torch.float16),
            ):
                results = sample_structures(
                    joint.model,
                    joint.tokens(encoded.bits),
                    encoded.lists,
                    self.samples,
                    joint_config,
                    random,
                )
            ranked = [
                rank_by_count(item.candidates, joint_config.generation.guesses)
                for item in results
            ]
            pl.DataFrame(
                {
                    "molecule_id": keep,
                    "novo_smiles": [[item.smiles for item in part] for part in ranked],
                    "novo_counts": [[item.count for item in part] for part in ranked],
                    "samples": [item.samples for item in results],
                },
                schema_overrides={
                    "novo_smiles": pl.List(pl.String),
                    "novo_counts": pl.List(pl.Int64),
                },
            ).write_parquet(path.with_suffix(".partial"))
            path.with_suffix(".partial").rename(path)
        pl.concat(
            [pl.read_parquet(path) for path in sorted(shards.glob("chunk-*.parquet"))]
        ).write_parquet(target / novo_file(masked, self.split))


if __name__ == "__main__":
    CliApp.run(NovoCLI)
