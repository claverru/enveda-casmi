import json
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem
from tqdm import tqdm

from enveda_casmi.chemistry import molecule_from_graph
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import (
    FINGERPRINTS,
    FORMULAS,
    KEYS,
    STRUCTURES,
    BitGaps,
    CompactGraphs,
    count_offsets,
)
from enveda_casmi.data.structures import key_codes
from enveda_casmi.glacier.training import prepared
from enveda_casmi.inference.retrieval import ROWS, candidate_key, pool_formulas

KEY_SEED = 20261114
FORMULA_CHUNK = 2_000_000
CANDIDATE_CHUNK = 16_384
DECODE_CHUNK = 1024
DECODING = {}


class MineCLI(CLISettings):
    model_config = describe(
        "Mines same-formula decoys for the GLACIER isomer-contrastive fine-tune: for "
        "every labelled structure outside --held-out, up to --sampled pool members "
        "(graph part and graphless rows of the retrieval pool) with its exact "
        "formula, then the --kept with the highest fingerprint Tanimoto to the "
        "truth. Excludes the truth's metric key, every held-out structure's key, "
        "the candidates of the readout's validation folder and the mined negatives "
        "of the held-out read. Writes decoys.parquet (structure, rank, pool_id, "
        "tanimoto, GLACIER smiles, atoms) and manifest.json to --output"
    )

    config: Path = Field(description="Experiment YAML file")
    held_out: Path = Field(description="held_out.parquet of the GLACIER fine-tune")
    readout: Path = Field(
        description="validation-300 folder of the forward-model probe (candidates)"
    )
    negatives: Path = Field(
        description="negatives.parquet of probe-isomer-negatives-20k"
    )
    output: Path = Field(description="Directory to write")
    sampled: int = Field(default=512, description="Pool members drawn per formula")
    kept: int = Field(default=16, description="Hardest decoys kept per structure")
    workers: int = Field(default=4, description="Processes")
    threads: int = Field(default=4, description="Torch CPU threads")
    seed: int = Field(default=20261114, description="Sampling seed")
    limit: int | None = Field(
        default=None, description="Truth structures to mine, for a quick check"
    )

    def cli_cmd(self) -> None:
        run(self)


WEIGHTS = np.random.default_rng(KEY_SEED).integers(
    1, 2**63, size=10, dtype=np.uint64
) | np.uint64(1)


def formula_keys(formulas: np.ndarray) -> np.ndarray:
    return (np.rint(formulas).astype(np.int64).astype(np.uint64) * WEIGHTS).sum(
        axis=1, dtype=np.uint64
    )


def graph_chunk(start: int) -> tuple[np.ndarray, np.ndarray]:
    ids = np.arange(start, min(start + FORMULA_CHUNK, DECODING["size"]))
    keys = formula_keys(pool_formulas(DECODING["directory"], ids))
    kept = np.isin(keys, DECODING["wanted"])
    return ids[kept], keys[kept]


def decoded(ids: np.ndarray) -> list[tuple[str | None, int]]:
    tensors = DECODING["graphs"].tensors(ids)
    found = []
    for atoms, mask, bonds in zip(
        tensors["atoms"].numpy(),
        tensors["atom_mask"].numpy(),
        tensors["bonds"].numpy(),
        strict=True,
    ):
        molecule = molecule_from_graph(atoms[mask], bonds[mask][:, mask])
        found.append(
            (None, 0) if molecule is None else prepared(Chem.MolToSmiles(molecule))
        )
    return found


def excluded_keys(cli: MineCLI) -> pl.DataFrame:
    readout = pl.read_parquet(cli.readout / "candidates.parquet", columns=["smiles"])
    readout_keys = [candidate_key(text) for text in readout["smiles"].unique()]
    keys = pl.concat(
        [
            pl.read_parquet(cli.held_out, columns=["metric_key"])["metric_key"],
            pl.read_parquet(cli.negatives, columns=["key"])["key"].rename("metric_key"),
            pl.Series("metric_key", readout_keys, dtype=pl.String),
        ]
    ).drop_nulls()
    keys = keys.filter(keys.str.contains("^[A-Z]{14}$")).unique()
    return key_codes(keys).unique()


def truths(cli: MineCLI, config) -> tuple[pl.DataFrame, np.ndarray]:
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "metric_key"]
    ).with_columns(pl.col("structure").cast(pl.Int64))
    held = pl.read_parquet(cli.held_out, columns=["structure"])
    structures = structures.join(held, on="structure", how="anti")
    if cli.limit is not None:
        structures = structures.sample(cli.limit, seed=cli.seed)
    formulas = np.load(config.structures_dir / FORMULAS)[
        structures["structure"].to_numpy()
    ]
    frame = pl.concat(
        [
            structures.select(
                "structure", fkey=pl.Series(formula_keys(formulas), dtype=pl.UInt64)
            ),
            key_codes(structures["metric_key"]).rename({"k1": "t1", "k2": "t2"}),
        ],
        how="horizontal",
    )
    packed = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    return frame, packed


def pool_candidates(
    cli: MineCLI, config, wanted: np.ndarray
) -> tuple[pl.DataFrame, int]:
    directory = config.pretraining_dir
    size = len(np.load(directory / "graph_atom_counts.npy", mmap_mode="r"))
    DECODING.update(directory=directory, size=size, wanted=wanted)
    starts = list(range(0, size, FORMULA_CHUNK))
    with multiprocessing.get_context("fork").Pool(cli.workers) as pool:
        parts = list(
            tqdm(
                pool.imap(graph_chunk, starts), total=len(starts), desc="pool formulas"
            )
        )
    ids = np.concatenate([part[0] for part in parts])
    keys = np.concatenate([part[1] for part in parts])
    pool_keys = pl.read_parquet(directory / KEYS)
    graph = pl.DataFrame(
        {
            "pool_id": ids,
            "fkey": pl.Series(keys, dtype=pl.UInt64),
            "k1": pool_keys["k1"].gather(ids),
            "k2": pool_keys["k2"].gather(ids),
        }
    )
    extension = config.retrieval_dir / ROWS
    rows_keys = formula_keys(np.load(extension / FORMULAS))
    inside = np.flatnonzero(np.isin(rows_keys, wanted))
    names = pl.read_parquet(extension / STRUCTURES, columns=["metric_key"])[
        "metric_key"
    ].gather(inside)
    valid = names.str.contains("^[A-Z]{14}$").fill_null(False).to_numpy()
    inside, names = inside[valid], names.filter(valid)
    extra = pl.concat(
        [
            pl.DataFrame(
                {
                    "pool_id": inside.astype(np.int64) + size,
                    "fkey": pl.Series(rows_keys[inside], dtype=pl.UInt64),
                }
            ),
            key_codes(names),
        ],
        how="horizontal",
    )
    return pl.concat([graph, extra]), size


def hardest(
    cli: MineCLI, config, frame: pl.DataFrame, packed, candidates, size
) -> pl.DataFrame:
    graph_bits = BitGaps(config.pretraining_dir, config.fingerprint.bits)
    extra_bits = BitGaps(config.retrieval_dir / ROWS, config.fingerprint.bits)
    candidates = candidates.sort("fkey", "pool_id")
    frame = frame.sort("fkey", "structure")
    groups = candidates.group_by("fkey", maintain_order=True).len("count")
    truth_groups = frame.group_by("fkey", maintain_order=True).len("truths")
    if not groups["fkey"].equals(truth_groups["fkey"]):
        raise ValueError("candidate and truth formulas differ")
    candidate_starts = count_offsets(groups["count"].to_numpy())
    truth_starts = count_offsets(truth_groups["truths"].to_numpy())
    pool_ids = candidates["pool_id"].to_numpy()
    c1, c2 = candidates["k1"].to_numpy(), candidates["k2"].to_numpy()
    structures = frame["structure"].to_numpy()
    t1, t2 = frame["t1"].to_numpy(), frame["t2"].to_numpy()
    chunks, first = [], 0
    for index in range(len(groups)):
        if candidate_starts[index + 1] - candidate_starts[first] > CANDIDATE_CHUNK:
            chunks.append((first, max(index, first + 1)))
            first = max(index, first + 1)
    if first < len(groups):
        chunks.append((first, len(groups)))
    found = []
    for low, high in tqdm(chunks, desc="tanimoto"):
        ids = pool_ids[candidate_starts[low] : candidate_starts[high]]
        inside = ids < size
        dense = np.empty((len(ids), config.fingerprint.bits), dtype=np.float32)
        dense[inside] = graph_bits.fingerprints(ids[inside])
        dense[~inside] = extra_bits.fingerprints(ids[~inside] - size)
        bits = torch.from_numpy(dense)
        counts = bits.sum(dim=1)
        rows = structures[truth_starts[low] : truth_starts[high]]
        truth = torch.from_numpy(
            np.unpackbits(np.asarray(packed[rows]), axis=1).astype(np.float32)
        )
        truth_counts = truth.sum(dim=1)
        for group in range(low, high):
            cs = slice(
                candidate_starts[group] - candidate_starts[low],
                candidate_starts[group + 1] - candidate_starts[low],
            )
            ts = slice(
                truth_starts[group] - truth_starts[low],
                truth_starts[group + 1] - truth_starts[low],
            )
            shared = truth[ts] @ bits[cs].T
            union = truth_counts[ts, None] + counts[None, cs] - shared
            similarity = shared / union.clamp(min=1)
            offset = candidate_starts[group]
            width = cs.stop - cs.start
            owners = truth_starts[group] + np.arange(ts.stop - ts.start)
            own = torch.from_numpy(
                (t1[owners, None] == c1[None, offset : offset + width])
                & (t2[owners, None] == c2[None, offset : offset + width])
            )
            similarity = similarity.masked_fill(own, -1.0)
            top = similarity.topk(min(cli.kept + 1, width), dim=1)
            for row, owner in enumerate(owners):
                values = top.values[row].numpy()
                picks = top.indices[row].numpy()[values >= 0][: cli.kept]
                found.append(
                    (
                        np.full(len(picks), structures[owner], dtype=np.int64),
                        pool_ids[offset + picks],
                        values[values >= 0][: cli.kept],
                    )
                )
    return pl.DataFrame(
        {
            "structure": np.concatenate([item[0] for item in found]),
            "pool_id": np.concatenate([item[1] for item in found]),
            "tanimoto": np.concatenate([item[2] for item in found]).astype(np.float32),
        }
    )


def named(cli: MineCLI, config, decoys: pl.DataFrame, size: int) -> pl.DataFrame:
    unique = np.unique(decoys["pool_id"].to_numpy())
    graph_ids = unique[unique < size]
    DECODING["graphs"] = CompactGraphs(config.pretraining_dir, config.fingerprint.bits)
    chunks = [
        graph_ids[start : start + DECODE_CHUNK]
        for start in range(0, len(graph_ids), DECODE_CHUNK)
    ]
    with multiprocessing.get_context("fork").Pool(cli.workers) as pool:
        graph_found = [
            item
            for part in tqdm(
                pool.imap(decoded, chunks), total=len(chunks), desc="decode graphs"
            )
            for item in part
        ]
        extra_ids = unique[unique >= size]
        extra_smiles = pl.read_parquet(
            config.retrieval_dir / ROWS / STRUCTURES, columns=["smiles"]
        )["smiles"].gather(extra_ids - size)
        extra_found = list(
            tqdm(
                pool.imap(prepared, extra_smiles.to_list(), chunksize=256),
                total=len(extra_ids),
                desc="prepare rows",
            )
        )
    found = graph_found + extra_found
    names = pl.DataFrame(
        {
            "pool_id": np.concatenate([graph_ids, extra_ids]),
            "smiles": pl.Series([item[0] for item in found], dtype=pl.String),
            "atoms": pl.Series([item[1] for item in found], dtype=pl.Int32),
        }
    )
    return (
        decoys.join(names, on="pool_id")
        .filter(pl.col("smiles").is_not_null())
        .unique(["structure", "smiles"], keep="first", maintain_order=True)
        .sort(["structure", "tanimoto"], descending=[False, True])
        .with_columns(rank=pl.int_range(pl.len()).over("structure").cast(pl.Int16))
        .select("structure", "rank", "pool_id", "tanimoto", "smiles", "atoms")
    )


def run(cli: MineCLI) -> None:
    torch.set_num_threads(cli.threads)
    config = load_config(cli.config)
    frame, packed = truths(cli, config)
    wanted = frame["fkey"].unique().to_numpy()
    candidates, size = pool_candidates(cli, config, wanted)
    pooled = candidates.height
    excluded = excluded_keys(cli)
    candidates = (
        candidates.join(excluded, on=["k1", "k2"], how="anti")
        .unique(["k1", "k2"], keep="first", maintain_order=True)
        .filter(
            pl.int_range(pl.len()).shuffle(seed=cli.seed).over("fkey") < cli.sampled
        )
    )
    frame = frame.join(candidates.select("fkey").unique(), on="fkey")
    decoys = named(
        cli, config, hardest(cli, config, frame, packed, candidates, size), size
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    decoys.write_parquet(cli.output / "decoys.parquet")
    per = decoys.group_by("structure").len()
    manifest = {
        "truth_formulas": len(wanted),
        "pool_members_with_a_truth_formula": pooled,
        "excluded_keys": excluded.height,
        "sampled_candidates": candidates.height,
        "structures_with_decoys": per.height,
        "decoys": decoys.height,
        "decoys_per_structure": per["len"].value_counts().sort("len").rows(),
        "tanimoto_mean_by_rank": decoys.group_by("rank")
        .agg(pl.col("tanimoto").mean())
        .sort("rank")["tanimoto"]
        .round(3)
        .to_list(),
        "settings": cli.model_dump(mode="json"),
    }
    (cli.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps(
            {key: value for key, value in manifest.items() if key != "settings"}
        ),
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(MineCLI)
