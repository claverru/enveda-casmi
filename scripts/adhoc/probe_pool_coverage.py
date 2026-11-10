import json
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
import torch
import triton
import triton.language as tl
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import (
    BIT_GAP_COUNTS,
    BIT_GAPS,
    FINGERPRINTS,
    GAP_STEP,
    MANIFEST,
    STRUCTURES,
    CompactGraphs,
    count_offsets,
)

WORD_BITS = 32
TOP = 5
BLOCK_Q = 64
BLOCK_N = 64
CHUNK_ROWS = 2_000_000
PROBES = 256
NOVEL = 0.7
REACH = (0.7, 0.85, 0.95)
GO = 0.4
STOP = 0.2
EDGES = (0.0, 0.4, 0.5, 0.6, 0.7, 0.85, 0.95, 1.0)
LABELS = (*(f"{low:.2f}-{high:.2f}" for low, high in pairwise(EDGES)), "1.00")
NEAREST = ("nearest_training", "nearest_pool", "nearest_coconut")
LISTED_HITS = 25
ROWS = "rows.parquet"
SUMMARY = "summary.md"


class CoverageOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Exact top-5 Tanimoto neighbours in the decoder-pretraining "
            "pool (and in its COCONUT part alone) for the fold-0 validation molecules, "
            "streamed through the GPU; writes per-row neighbours and a summary against "
            "the nearest-training Tanimoto under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    validation_rows: Path = Field(
        description="Validation rows parquet with library, structure and nearest "
        "columns, such as a screen's fold-0/validation/epoch-N.parquet"
    )


@triton.jit
def block_best(
    queries,
    query_counts,
    pool,
    pool_counts,
    best,
    query_total,
    pool_total,
    blocks,
    WIDTH: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    block = tl.program_id(0)
    lane = tl.program_id(1)
    q = lane * BLOCK_Q + tl.arange(0, BLOCK_Q)
    n = block * BLOCK_N + tl.arange(0, BLOCK_N)
    q_in = q < query_total
    n_in = n < pool_total
    shared = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.int32)
    for word in range(WIDTH):
        a = tl.load(queries + word * query_total + q, mask=q_in, other=0)
        b = tl.load(pool + word * pool_total + n, mask=n_in, other=0)
        x = a[:, None] & b[None, :]
        x = x - ((x >> 1) & 0x55555555)
        x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
        x = (x + (x >> 4)) & 0x0F0F0F0F
        x = x + (x >> 8)
        x = x + (x >> 16)
        shared += x & 0x3F
    first = tl.load(query_counts + q, mask=q_in, other=0)
    second = tl.load(pool_counts + n, mask=n_in, other=0)
    union = first[:, None] + second[None, :] - shared
    score = shared.to(tl.float32) / tl.maximum(union, 1).to(tl.float32)
    score = tl.where(n_in[None, :], score, -1.0)
    tl.store(best + q * blocks + block, tl.max(score, axis=1), mask=q_in)


def popcount(x: torch.Tensor) -> torch.Tensor:
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    x = x + (x >> 8)
    x = x + (x >> 16)
    return x & 0x3F


def pack_words(
    rows: torch.Tensor, positions: torch.Tensor, count: int, bits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    width = bits // WORD_BITS
    flat = torch.zeros(width * count, dtype=torch.int64, device=rows.device)
    values = torch.ones_like(positions) << (positions % WORD_BITS)
    flat.index_add_(0, positions // WORD_BITS * count + rows, values)
    flat = torch.where(flat >= 2**31, flat - 2**32, flat).to(torch.int32)
    counts = torch.bincount(rows, minlength=count).to(torch.int32)
    return flat.view(width, count), counts


def packed_words(
    packed: np.ndarray, bits: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, positions = np.nonzero(np.unpackbits(packed, axis=1)[:, :bits])
    return pack_words(
        torch.from_numpy(rows).to(device),
        torch.from_numpy(positions).to(device),
        len(packed),
        bits,
    )


def gap_bits(
    gaps: torch.Tensor, sizes: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    gaps = gaps.long()
    totals = torch.cumsum(torch.where(gaps == 0, GAP_STEP, gaps), 0)
    before = torch.cat([totals.new_zeros(1), totals])[torch.cumsum(sizes, 0) - sizes]
    total = int(gaps.numel())
    rows = torch.repeat_interleave(
        torch.arange(len(sizes), device=gaps.device), sizes, output_size=total
    )
    positions = totals - torch.repeat_interleave(before, sizes, output_size=total) - 1
    kept = gaps > 0
    return rows[kept], positions[kept]


def pool_chunks(directory: Path, bits: int, device: str, stop: int):
    gaps = np.load(directory / BIT_GAPS, mmap_mode="r")
    counts = np.load(directory / BIT_GAP_COUNTS)
    offsets = count_offsets(counts)
    for start in range(0, stop, CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, stop)
        piece = np.array(gaps[offsets[start] : offsets[end]])
        sizes = torch.from_numpy(counts[start:end].astype(np.int64)).to(device)
        rows, positions = gap_bits(torch.from_numpy(piece).to(device), sizes)
        yield start, *pack_words(rows, positions, end - start, bits)


def chunk_top(
    queries: torch.Tensor,
    query_counts: torch.Tensor,
    words: torch.Tensor,
    counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    width, total = queries.shape
    size = words.shape[1]
    blocks = triton.cdiv(size, BLOCK_N)
    best = torch.empty((total, blocks), dtype=torch.float32, device=words.device)
    block_best[(blocks, triton.cdiv(total, BLOCK_Q))](
        queries,
        query_counts,
        words,
        counts,
        best,
        total,
        size,
        blocks,
        WIDTH=width,
        BLOCK_Q=BLOCK_Q,
        BLOCK_N=BLOCK_N,
    )
    chosen = best.topk(min(TOP, blocks), dim=1).indices
    rows = chosen.unsqueeze(-1) * BLOCK_N + torch.arange(BLOCK_N, device=words.device)
    rows = rows.flatten(1)
    valid = rows < size
    rows = rows.clamp(max=size - 1)
    shared = popcount(words[:, rows] & queries.unsqueeze(-1)).sum(dim=0)
    union = query_counts.unsqueeze(1) + counts[rows] - shared
    scores = shared.float() / union.clamp(min=1).float()
    return torch.where(valid, scores, -1.0), rows


def search(
    queries: torch.Tensor, query_counts: torch.Tensor, chunks, steps: int
) -> tuple[np.ndarray, np.ndarray]:
    total = queries.shape[1]
    device = queries.device
    scores = torch.full((total, TOP), -1.0, device=device)
    ids = torch.full((total, TOP), -1, dtype=torch.int64, device=device)
    for start, words, counts in tqdm(chunks, total=steps, desc="chunks"):
        found, rows = chunk_top(queries, query_counts, words, counts)
        scores = torch.cat([scores, found], dim=1)
        ids = torch.cat([ids, rows + start], dim=1)
        scores, order = scores.topk(TOP, dim=1)
        ids = ids.gather(1, order)
    return scores.cpu().numpy(), ids.cpu().numpy()


def coconut_leaders(config) -> pl.DataFrame:
    from scripts.pipeline.prepare import store_dir, store_parts
    from scripts.pipeline.pretrain import coconut_smiles, labelled_keys

    inputs = (
        pl.Series("smiles", coconut_smiles(config), dtype=pl.String)
        .to_frame()
        .with_row_index("index")
        .with_columns(first=pl.col("smiles").hash(0), second=pl.col("smiles").hash(1))
    )
    store = store_dir(config)
    found = []
    for part in tqdm(store_parts(store), desc="COCONUT in store"):
        path = store / part["name"]
        keys = (
            pl.read_parquet(path, columns=["normalized_smiles"])
            .select(
                first=pl.col("normalized_smiles").hash(0),
                second=pl.col("normalized_smiles").hash(1),
            )
            .with_row_index("row")
        )
        matched = keys.join(inputs, on=["first", "second"])
        if matched.height:
            values = pl.read_parquet(path, columns=["metric_key", "fingerprint"])
            found.append(
                matched.select("index", "smiles").hstack(values[matched["row"]])
            )
    labelled = pl.Series(sorted(labelled_keys(config)), dtype=pl.String)
    return (
        pl.concat(found)
        .drop_nulls("metric_key")
        .filter(~pl.col("metric_key").is_in(labelled.implode()))
        .sort("index")
        .unique("metric_key", keep="first", maintain_order=True)
    )


def fingerprint_bytes(values: pl.Series) -> np.ndarray:
    return np.frombuffer(b"".join(values), dtype=np.uint8).reshape(len(values), -1)


def pool_smiles(directory: Path, bits: int, ids: np.ndarray) -> list[str | None]:
    from rdkit import Chem

    from enveda_casmi.chemistry import molecule_from_graph

    graphs = CompactGraphs(directory, bits)
    unique, inverse = np.unique(ids, return_inverse=True)
    tensors = graphs.tensors(unique)
    names = []
    for atoms, mask, bonds in zip(
        tensors["atoms"].numpy(),
        tensors["atom_mask"].numpy(),
        tensors["bonds"].numpy(),
        strict=True,
    ):
        molecule = molecule_from_graph(atoms[mask], bonds[mask][:, mask])
        names.append(None if molecule is None else Chem.MolToSmiles(molecule))
    return [names[index] for index in inverse]


def share(frame: pl.DataFrame, condition: pl.Expr) -> str:
    if frame.is_empty():
        return "-"
    hits = frame.filter(condition).height
    return f"{hits / frame.height:.1%} ({hits})"


def bin_label(column: str) -> pl.Expr:
    expression = pl.lit(LABELS[0])
    for low, label in zip(EDGES[1:], LABELS[1:], strict=True):
        expression = (
            pl.when(pl.col(column) >= low).then(pl.lit(label)).otherwise(expression)
        )
    return expression


def transition(frame: pl.DataFrame, column: str) -> str:
    table = (
        frame.select(training=bin_label("nearest_training"), other=bin_label(column))
        .group_by("training", "other")
        .len()
    )
    lines = [
        f"| training \\ {column.removeprefix('nearest_')} | {' | '.join(LABELS)} | rows |",
        "|---|" + "---|" * (len(LABELS) + 1),
    ]
    for label in LABELS:
        cells = table.filter(pl.col("training") == label)
        if cells.is_empty():
            continue
        values = dict(zip(cells["other"], cells["len"], strict=True))
        counts = " | ".join(str(values.get(name, 0)) for name in LABELS)
        lines.append(f"| {label} | {counts} | {sum(values.values())} |")
    return "\n".join(lines)


def reach_table(frame: pl.DataFrame) -> str:
    novel = frame.filter(pl.col("nearest_training") < NOVEL)
    header = " | ".join(
        f"{name.removeprefix('nearest_')}, {subset}"
        for name in NEAREST
        for subset in ("all", "novel")
    )
    lines = [f"| Rows | {header} |", "|---|" + "---|" * (2 * len(NEAREST))]
    measures = [(f"≥ {value} ↑", value) for value in REACH] + [("identical (1.0)", 1.0)]
    for label, value in measures:
        cells = [
            share(subset, pl.col(name) >= value)
            for name in NEAREST
            for subset in (frame, novel)
        ]
        lines.append(f"| {label} | {' | '.join(cells)} |")
    cells = [
        "-"
        if name == "nearest_training"
        else share(subset, pl.col(name) > pl.col("nearest_training"))
        for name in NEAREST
        for subset in (frame, novel)
    ]
    lines.append(f"| above nearest training ↑ | {' | '.join(cells)} |")
    for statistic in ("median", "mean"):
        cells = [
            "-" if subset.is_empty() else f"{getattr(subset[name], statistic)():.3f}"
            for name in NEAREST
            for subset in (frame, novel)
        ]
        lines.append(f"| {statistic} ↑ | {' | '.join(cells)} |")
    return "\n".join(lines)


def formula_of(smiles: str | None) -> str | None:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    molecule = None if smiles is None else Chem.MolFromSmiles(smiles)
    return None if molecule is None else rdMolDescriptors.CalcMolFormula(molecule)


def exact_hits(frame: pl.DataFrame) -> str:
    from enveda_casmi.chemistry import metric_key

    identical = frame.filter(pl.col("nearest_pool") >= 1.0)
    hits = identical.unique("structure", maintain_order=True)
    if hits.is_empty():
        return "No validation structure has an identical pool fingerprint."
    hits = hits.with_columns(
        same_key=pl.Series(
            [
                pool is not None and metric_key(pool) == metric_key(own)
                for own, pool in zip(hits["smiles"], hits["pool_smiles"], strict=True)
            ]
        ),
        same_formula=pl.Series(
            [
                formula_of(own) == formula_of(pool)
                for own, pool in zip(hits["smiles"], hits["pool_smiles"], strict=True)
            ]
        ),
    )
    same_key = int(hits["same_key"].sum())
    isomers = hits.filter(~pl.col("same_key") & pl.col("same_formula")).height
    lines = [
        (
            f"{hits.height} validation structures ({identical.height} rows) have a pool "
            "neighbour with an identical fingerprint. The pool excludes every labelled "
            "metric key (InChIKey skeleton of the stereo-free canonical tautomer), so none "
            "should be the same structure under the metric."
        ),
        "",
        (
            "- same metric key after re-canonicalising the decoded pool graph (a leak; "
            f"expected 0): {same_key}"
        ),
        (
            "- different key, same formula (isomers or tautomers that radius-2 Morgan "
            f"bits cannot separate): {isomers}"
        ),
        (
            "- different formula (chains longer than the radius-2 environments, or "
            f"folding collisions): {hits.height - same_key - isomers}"
        ),
        "",
        "| structure | training | own SMILES | pool SMILES | same key | same formula |",
        "|---|---|---|---|---|---|",
    ]
    for row in hits.head(LISTED_HITS).iter_rows(named=True):
        lines.append(
            f"| {row['structure']} | {row['nearest_training']:.3f} | `{row['smiles']}` "
            f"| `{row['pool_smiles']}` | {row['same_key']} | {row['same_formula']} |"
        )
    return "\n".join(lines)


def summary(
    frame: pl.DataFrame,
    pool_total: int,
    coconut_total: int,
    probe_hits: int,
    probes: int,
    seconds: float,
) -> str:
    novel = frame.filter(pl.col("nearest_training") < NOVEL)
    reached = novel.filter(pl.col("nearest_pool") >= NOVEL).height / max(
        novel.height, 1
    )
    verdict = "Go" if reached >= GO else "Stop" if reached < STOP else "between"
    sections = [
        "# Pool coverage of the fold-0 validation molecules",
        (
            f"{frame.height} validation rows ({frame['structure'].n_unique()} structures), "
            f"{novel.height} novel (nearest training Tanimoto < {NOVEL}). Exact Tanimoto "
            f"against the {pool_total:,} pool structures and the {coconut_total:,} COCONUT "
            f"structures of the pool; the pool search took {seconds / 60:.1f} min."
        ),
        (
            f"COCONUT in the pool: {probe_hits} of {probes} sampled COCONUT structures "
            "(labelled keys removed, one per key) have an identical pool fingerprint."
        ),
        (
            f"Gate (structure-keyed memory, step 1): {reached:.1%} of novel rows reach "
            f"≥ {NOVEL} in the pool; Go at ≥ {GO:.0%}, Stop under {STOP:.0%}: **{verdict}**."
        ),
        "## Reach",
        reach_table(frame),
        "## Nearest pool against nearest training (rows)",
        transition(frame, "nearest_pool"),
        "## Nearest COCONUT against nearest training (rows)",
        transition(frame, "nearest_coconut"),
        "## Identical fingerprints",
        exact_hits(frame),
    ]
    return "\n\n".join(sections) + "\n"


def check_fingerprints(config, pool_dir: Path) -> None:
    wanted = config.fingerprint.model_dump()
    for directory in (pool_dir, config.structures_dir):
        found = json.loads((directory / MANIFEST).read_text())["fingerprint"]
        if found != wanted:
            raise ValueError(f"{directory} has fingerprint {found}, config {wanted}")


def coverage(
    config, validation_rows: Path, run_dir: Path, device: str, pool_total: int
) -> None:
    pool_dir = config.pretraining_dir
    bits = config.fingerprint.bits
    check_fingerprints(config, pool_dir)
    rows = pl.read_parquet(
        validation_rows, columns=["library", "structure", "nearest"]
    ).rename({"nearest": "nearest_training"})
    structures = np.unique(rows["structure"].to_numpy())
    count = len(structures)
    labelled = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    coconut = coconut_leaders(config)
    probes = coconut.sample(min(PROBES, coconut.height), seed=config.seed)
    queries, query_counts = packed_words(
        np.concatenate(
            [labelled[structures], fingerprint_bytes(probes["fingerprint"])]
        ),
        bits,
        device,
    )
    started = time.perf_counter()
    pool_scores, pool_ids = search(
        queries,
        query_counts,
        pool_chunks(pool_dir, bits, device, pool_total),
        triton.cdiv(pool_total, CHUNK_ROWS),
    )
    seconds = time.perf_counter() - started
    probe_hits = int((pool_scores[count:, 0] >= 1.0).sum())
    pool_scores, pool_ids = pool_scores[:count], pool_ids[:count]
    coconut_scores, coconut_ids = search(
        queries[:, :count].contiguous(),
        query_counts[:count].contiguous(),
        [(0, *packed_words(fingerprint_bytes(coconut["fingerprint"]), bits, device))],
        1,
    )
    kind = rows.schema["structure"]
    smiles = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "smiles"]
    ).cast({"structure": kind})
    neighbours = pl.DataFrame(
        {
            "structure": pl.Series(structures, dtype=kind),
            "nearest_pool": pool_scores[:, 0],
            "pool_scores": pool_scores,
            "pool_rows": pool_ids,
            "pool_smiles": pool_smiles(pool_dir, bits, pool_ids[:, 0]),
            "nearest_coconut": coconut_scores[:, 0],
            "coconut_smiles": coconut["smiles"].gather(coconut_ids[:, 0]),
        }
    ).join(smiles, on="structure")
    frame = rows.join(neighbours, on="structure", maintain_order="left")
    frame.write_parquet(run_dir / ROWS)
    (run_dir / SUMMARY).write_text(
        summary(frame, pool_total, coconut.height, probe_hits, probes.height, seconds)
    )


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(CoverageOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    pool_total = len(np.load(config.pretraining_dir / BIT_GAP_COUNTS, mmap_mode="r"))
    coverage(config, args.validation_rows, run_dir, "cuda", pool_total)


if __name__ == "__main__":
    main()
