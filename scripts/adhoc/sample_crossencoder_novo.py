import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.queries import MIST_BATCH, blended_bits, load_joint
from enveda_casmi.crossencoder.store import (
    REFERENCE,
    novo_file,
    pack_directory,
    referenced,
)
from enveda_casmi.crossencoder.worlds import BANNED, Exclusion, load_banned, query_frame
from enveda_casmi.data.spectra import spectrum_arrays
from enveda_casmi.inference.generation import GraphReader, rank_by_count
from enveda_casmi.modular.fingerprints import mist_fragments
from enveda_casmi.modular.joint import FragmentStates
from enveda_casmi.modular.structures import draw_structures
from enveda_casmi.training.runs import compile_denoiser, configure_process


def finish(reader: GraphReader, keep: pl.Series, guesses: int, path: Path) -> float:
    started = time.perf_counter()
    results = reader.results()
    ranked = [rank_by_count(item.candidates, guesses) for item in results]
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
    return time.perf_counter() - started


class NovoCLI(CLISettings):
    model_config = describe(
        "De novo lists of the joint model (merged-64 recipe of joint_novo.py) for the "
        "molecules of a cross-encoder set, the top 25 by inference's order "
        "(rank_by_count) kept. --world masked: the molecule's own structure masked out "
        "of the encoder's kNN prior (class 2 and 3 lists, every molecule outside "
        "MassSpecGym training: massspecgym_train molecules have no class-2 or class-3 "
        "list); --world "
        "class1: the rows of banned.npz out of the prior instead, the molecules with a "
        "reference spectrum only (class 1 lists). Molecules are drawn in chunks of "
        "--chunk (boundaries fixed on the split's molecule list, seeded per chunk), "
        "each written to novo-shards/<world>-<split>/ and skipped on a restart; the "
        "shards are then merged into novo-<world>-<split>.parquet (molecule_id, "
        "novo_smiles, novo_counts, samples) in the pack, one file per split. Each "
        "shard is read by RDKit, ranked and written on a background thread while the "
        "next one is drawn"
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
    only: list[int] | None = Field(
        default=None,
        description="Shard numbers to draw, each timed on one printed line; no merge",
    )

    def settle(self, pending: tuple[dict, Future] | None) -> None:
        if pending is None:
            return
        timings, job = pending
        timings["finish_s"] = round(job.result(), 1)
        if self.only is not None:
            print(json.dumps(timings), flush=True)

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
        if masked:
            wanted &= ~molecules["massspecgym_train"].to_numpy()
        else:
            wanted &= reference
        banned = [item for item, flag in zip(banned, wanted, strict=True) if flag]
        molecules = molecules.filter(pl.Series(wanted))
        target = pack_directory(self.output, self.pack)
        shards = target / "novo-shards" / f"{self.world}-{self.split}"
        shards.mkdir(parents=True, exist_ok=True)
        compile_denoiser(joint.model)
        seed = joint_config.seed
        guesses = joint_config.generation.guesses
        pending = None
        with ThreadPoolExecutor(1) as finisher:
            for number, start in enumerate(
                tqdm(range(0, molecules.height, self.chunk), desc="novo")
            ):
                path = shards / f"chunk-{number:05d}.parquet"
                if path.exists() or (self.only is not None and number not in self.only):
                    continue
                began = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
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
                fragments = None
                if joint.fragments is not None and encoded.has_mist.any():
                    fragments = FragmentStates(
                        *mist_fragments(
                            joint.fingerprint,
                            encoded.spectra,
                            encoded.lists,
                            MIST_BATCH,
                            device,
                        )
                    )
                encoded_at = time.perf_counter()
                torch.manual_seed(seed + number)
                random = np.random.default_rng((seed, number))
                with (
                    torch.inference_mode(),
                    torch.autocast(device.type, dtype=torch.float16),
                ):
                    reader = draw_structures(
                        joint.model,
                        joint.tokens(encoded.bits, fragments),
                        encoded.lists,
                        self.samples,
                        joint_config,
                        random,
                    )
                timings = {
                    "shard": number,
                    "graphs": group.height * self.samples,
                    "encode_s": round(encoded_at - began, 1),
                    "draw_s": round(time.perf_counter() - encoded_at, 1),
                    "peak_gb": round(torch.cuda.max_memory_reserved(device) / 2**30, 1)
                    if device.type == "cuda"
                    else 0.0,
                }
                self.settle(pending)
                job = finisher.submit(finish, reader, keep, guesses, path)
                pending = (timings, job)
            self.settle(pending)
        count = -(-molecules.height // self.chunk)
        if self.only is None and count:
            pl.concat(
                [
                    pl.read_parquet(shards / f"chunk-{number:05d}.parquet")
                    for number in range(count)
                ]
            ).write_parquet(target / novo_file(masked, self.split))


if __name__ == "__main__":
    CliApp.run(NovoCLI)
