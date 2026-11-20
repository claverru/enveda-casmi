import dataclasses
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_same_molecule as same
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import (
    LABELS,
    SPECTRA,
    STRUCTURES,
    MoleculeDataset,
    batch_to,
    peak_hashes,
    spectrum_tensors,
)
from enveda_casmi.data.spectra import OTHER_ADDUCT

QUERY_LIBRARY = "enveda-np-examples"
PRIVATE_PREFIX = "enveda"
WINDOW_PPM = 10.0
LISTED = 25
BIN_WIDTH = 0.01
PRECURSOR_MARGIN = 1.6
BATCH = 2048
SCORES = ("entropy", "cosine", "encoder", "encoder, timsTOF flag off")


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Class 1 at test conditions, no training: every "
            "enveda-np-examples molecule (timsTOF, the test pipeline) queries the public "
            "spectra (non-enveda libraries) within ±10 ppm of its median neutral mass, "
            "public spectra with the same peak hash as one of its spectra removed; "
            "candidate structures ranked by their best pairwise score under spectral "
            "entropy similarity and cosine on 0.01 Da bins (no training), the "
            "checkpoint's memory-query cosine, and the same with the queries' timsTOF "
            "input set to 0. MRR@25 and hit@1 by whether the encoder saw the structure "
            "and whether a timsTOF public spectrum exists; writes per-molecule ranks and "
            "a summary under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(
        description="Lightning checkpoint of a screen or fine-tune"
    )
    molecules: Path | None = Field(
        default=None,
        description="Parquet with a metric_key column: query these structures' timsTOF "
        "spectra against every other bank spectrum (all libraries) instead of "
        "enveda-np-examples against the public ones",
    )


def spectrum_rows(config) -> pl.DataFrame:
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "split_hash", "mass"]
    ).with_columns(fold=pl.col("split_hash") % config.validation.fold_count)
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    return (
        pl.read_parquet(config.spectra_dir / SPECTRA)
        .join(pl.read_parquet(config.structures_dir / LABELS), on="normalized_smiles")
        .join(structures.select("structure", "fold", "mass"), on="structure")
        .filter(
            pl.col("adduct_id") != OTHER_ADDUCT,
            error <= config.spectra.max_precursor_error_ppm,
        )
    )


def chosen_rows(config, listed: Path | None) -> tuple[pl.DataFrame, ...]:
    rows = spectrum_rows(config)
    hashes = peak_hashes(config.spectra_dir)
    rows = rows.with_columns(peaks=pl.Series(hashes[rows["row"].to_numpy()]))
    if listed is None:
        queries = rows.filter(pl.col("ingest_lib") == QUERY_LIBRARY)
    else:
        keys = pl.read_parquet(
            config.structures_dir / STRUCTURES, columns=["structure", "metric_key"]
        ).join(pl.read_parquet(listed).select("metric_key"), on="metric_key")
        queries = rows.filter(
            pl.col("structure").is_in(keys["structure"].implode()),
            pl.col("timstof") > 0.5,
        )
    queries = queries.unique(["structure", "peaks"], keep="first", maintain_order=True)
    public = rows.filter(~pl.col("peaks").is_in(queries["peaks"].implode()))
    if listed is None:
        public = public.filter(~pl.col("ingest_lib").str.starts_with(PRIVATE_PREFIX))
    molecules = (
        queries.group_by("structure")
        .agg(pl.col("neutral_mass").median().alias("mass"), pl.col("fold").first())
        .sort("structure")
        .with_row_index("molecule")
    )
    order = public.sort("neutral_mass")
    masses = order["neutral_mass"].to_numpy()
    tolerance = molecules["mass"].to_numpy() * WINDOW_PPM * 1e-6
    lows = np.searchsorted(
        masses, molecules["mass"].to_numpy() - tolerance, side="left"
    )
    highs = np.searchsorted(
        masses, molecules["mass"].to_numpy() + tolerance, side="right"
    )
    windows = pl.DataFrame(
        {
            "molecule": np.repeat(molecules["molecule"].to_numpy(), highs - lows),
            "candidate": np.concatenate(
                [np.arange(low, high) for low, high in zip(lows, highs, strict=True)]
            ),
        }
    )
    candidates = order.with_row_index("candidate")
    used = candidates.join(windows.select("candidate").unique(), on="candidate")
    molecules = molecules.join(
        used.group_by("structure").agg(pl.col("timstof").max().alias("public_timstof")),
        on="structure",
        how="left",
    ).with_columns(
        reachable=pl.col("public_timstof").is_not_null(),
        public_timstof=pl.col("public_timstof").fill_null(0) > 0.5,
    )
    queries = queries.join(molecules.select("structure", "molecule"), on="structure")
    return molecules, queries, used, windows


def peak_table(rows: pl.DataFrame, config, owner: str, offset: float) -> pl.DataFrame:
    mzs = np.load(config.spectra_dir / "mzs.npy", mmap_mode="r")
    intensities = np.load(config.spectra_dir / "intensities.npy", mmap_mode="r")
    positions = rows["row"].to_numpy()
    order = np.argsort(positions)
    sorted_positions = positions[order]
    found_mzs = np.empty((len(positions), mzs.shape[1]), dtype=np.float32)
    found_intensities = np.empty_like(found_mzs)
    found_mzs[order] = mzs[sorted_positions]
    found_intensities[order] = intensities[sorted_positions]
    limit = rows["precursor_mz"].to_numpy()[:, None] - PRECURSOR_MARGIN
    keep = (found_mzs > 0) & (found_mzs < limit) & (found_intensities > 0)
    owners, places = np.nonzero(keep)
    table = pl.DataFrame(
        {
            owner: rows[owner].to_numpy()[owners],
            "bin": np.floor(found_mzs[owners, places] / BIN_WIDTH + offset).astype(
                np.int64
            ),
            "intensity": found_intensities[owners, places].astype(np.float64),
        }
    )
    return (
        table.group_by(owner, "bin")
        .agg(pl.col("intensity").sum())
        .with_columns(
            share=pl.col("intensity") / pl.col("intensity").sum().over(owner),
            root=pl.col("intensity").sqrt(),
        )
        .with_columns(
            root=pl.col("root") / (pl.col("root") ** 2).sum().over(owner).sqrt()
        )
        .drop("intensity")
    )


def classic_scores(queries, used, windows, config) -> pl.DataFrame:
    found = []
    for offset in (0.0, 0.5):
        query_peaks = peak_table(
            queries.with_row_index("query"), config, "query", offset
        )
        query_peaks = query_peaks.join(
            queries.with_row_index("query").select("query", "molecule"), on="query"
        )
        candidate_peaks = peak_table(used, config, "candidate", offset).join(
            windows, on="candidate"
        )
        pairs = query_peaks.join(candidate_peaks, on=["molecule", "bin"], suffix="_c")
        mixed = pl.col("share") + pl.col("share_c")
        found.append(
            pairs.group_by("molecule", "query", "candidate").agg(
                entropy=(
                    (mixed * mixed.log())
                    - pl.col("share") * pl.col("share").log()
                    - pl.col("share_c") * pl.col("share_c").log()
                ).sum()
                / (2 * np.log(2)),
                cosine=(pl.col("root") * pl.col("root_c")).sum(),
            )
        )
    return (
        pl.concat(found)
        .group_by("molecule", "query", "candidate")
        .agg(pl.col("entropy").max(), pl.col("cosine").max())
    )


@torch.inference_mode()
def embed(encoder, dataset, timstof_off: bool) -> torch.Tensor:
    arrays = dataset.arrays
    if timstof_off:
        arrays = dataclasses.replace(arrays, timstof=np.zeros_like(arrays.timstof))
    device = next(encoder.parameters()).device
    found = []
    total = len(arrays.counts)
    for start in tqdm(range(0, total, BATCH), desc="embed"):
        indices = np.arange(start, min(start + BATCH, total))
        batch = batch_to(
            spectrum_tensors(arrays, indices, dataset.row_positions[indices]), device
        )
        with torch.autocast(device.type, dtype=torch.bfloat16):
            _, _, query, _ = same.embeddings(encoder, batch)
        found.append(query.float())
    return torch.cat(found)


def encoder_scores(encoder, config, queries, used, windows) -> dict:
    base = [column for column in used.columns if column != "candidate"]
    rows = pl.concat(
        [
            queries.select(base),
            used.select(base),
        ],
        how="vertical_relaxed",
    )
    dataset = MoleculeDataset(rows, config, training=False)
    places = {row: index for index, row in enumerate(dataset.row_positions.tolist())}
    query_index = torch.tensor([places[row] for row in queries["row"].to_list()])
    candidate_index = torch.tensor([places[row] for row in used["row"].to_list()])
    pairs = windows.join(
        used.select("candidate", pl.int_range(pl.len()).alias("slot")), on="candidate"
    )
    members = queries.with_row_index("query").select("query", "molecule")
    plain = embed(encoder, dataset, False)
    flagged = embed(encoder, dataset, True)
    candidate_vectors = plain[candidate_index.to(plain.device)]
    scored = {}
    for name, embedded in (("encoder", plain), ("encoder, timsTOF flag off", flagged)):
        query_vectors = embedded[query_index.to(embedded.device)]
        found = []
        for (molecule,), part in pairs.group_by(["molecule"], maintain_order=True):
            own = members.filter(pl.col("molecule") == molecule)["query"].to_numpy()
            slots = part["slot"].to_numpy()
            values = (
                query_vectors[torch.from_numpy(own.astype(np.int64))]
                @ candidate_vectors[torch.from_numpy(slots.astype(np.int64))].T
            )
            found.append(
                pl.DataFrame(
                    {
                        "molecule": np.full(len(slots), molecule),
                        "candidate": part["candidate"].to_numpy(),
                        name: values.max(dim=0).values.cpu().numpy(),
                    }
                )
            )
        scored[name] = pl.concat(found)
    return scored


def ranks(molecules, used, pair_scores: pl.DataFrame, name: str) -> pl.DataFrame:
    best = (
        pair_scores.join(used.select("candidate", "structure"), on="candidate")
        .group_by("molecule", "structure")
        .agg(pl.col(name).max().alias("score"))
    )
    truth = best.join(
        molecules.select("molecule", pl.col("structure").alias("truth")), on="molecule"
    )
    target = truth.filter(pl.col("structure") == pl.col("truth")).select(
        "molecule", target="score"
    )
    counted = (
        truth.join(target, on="molecule")
        .filter(pl.col("structure") != pl.col("truth"))
        .group_by("molecule")
        .agg(
            above=(pl.col("score") > pl.col("target")).sum(),
            equal=(pl.col("score") == pl.col("target")).sum(),
        )
    )
    return (
        molecules.select("molecule")
        .join(target, on="molecule", how="left")
        .join(counted, on="molecule", how="left")
        .with_columns(
            rank=pl.when(pl.col("target").is_null())
            .then(float("inf"))
            .otherwise(
                1 + pl.col("above").fill_null(0) + 0.5 * pl.col("equal").fill_null(0)
            )
        )
        .select("molecule", pl.col("rank").alias(f"rank|{name}"))
    )


def summary_table(frame: pl.DataFrame) -> list[str]:
    header = " | ".join(f"{name} MRR@25 ↑ | {name} hit@1 ↑" for name in SCORES)
    lines = [
        f"| subset | molecules | {header} |",
        "|---|---|" + "---|---|" * len(SCORES),
    ]
    subsets = {
        "all": pl.lit(True),
        "reference in the window": pl.col("reachable"),
        "held out from the encoder (fold 0)": pl.col("fold") == 0,
        "trained on": pl.col("fold") != 0,
        "a timsTOF public spectrum exists": pl.col("public_timstof"),
        "no timsTOF public spectrum": pl.col("reachable") & ~pl.col("public_timstof"),
    }
    for name, condition in subsets.items():
        part = frame.filter(condition)
        values = []
        for score in SCORES:
            rank = part[f"rank|{score}"].to_numpy()
            values += [
                f"{np.where(rank <= LISTED, 1 / rank, 0).mean():.3f}",
                f"{(rank <= 1).mean():.3f}",
            ]
        lines.append(f"| {name} | {part.height} | " + " | ".join(values) + " |")
    return lines


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    molecules, queries, used, windows = chosen_rows(config, args.molecules)
    classic = classic_scores(queries, used, windows, config)
    module = pool_prior.load_module(
        args.checkpoint, resolved, config.validation.molecules
    )
    module.to(torch.device("cuda"))
    learned = encoder_scores(module.model.encoder, config, queries, used, windows)
    frame = molecules
    for name in ("entropy", "cosine"):
        frame = frame.join(ranks(molecules, used, classic, name), on="molecule")
    for name, scores in learned.items():
        frame = frame.join(ranks(molecules, used, scores, name), on="molecule")
    frame.write_parquet(run_dir / "ranks.parquet")
    lines = [
        "# Class 1 at test conditions",
        "",
        f"encoder {args.checkpoint}",
        "",
        (
            f"{molecules.height} {QUERY_LIBRARY} structures ({queries.height} spectra after "
            "dropping repeated peak lists), each querying the public spectra within ±"
            f"{WINDOW_PPM:g} ppm of its median neutral mass ({used.height:,} spectra in "
            "some window); public spectra with a query's peak hash removed. Structures "
            "ranked by their best query-candidate score; ties count half; MRR@25 is 1 / "
            "rank within 25. entropy: unweighted spectral entropy similarity, cosine: "
            f"square-root intensities, both on {BIN_WIDTH} Da bins (the better of two "
            f"half-bin offsets), peaks above precursor − {PRECURSOR_MARGIN} Da removed; "
            "encoder: memory-query cosine; timsTOF flag off: the queries' timsTOF input "
            "set to 0, candidates unchanged. Fold 0 structures were held out of the "
            "checkpoint's training."
        ),
        "",
        *summary_table(frame),
    ]
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
