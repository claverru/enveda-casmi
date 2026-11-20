import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import STRUCTURES
from enveda_casmi.glacier.training import ConditionedGlacier, instrument_class
from enveda_casmi.inference.forward_rerank import (
    EMPTY,
    SETTINGS,
    STATISTICS,
    WEIGHTS,
    candidate_statistics,
    canonical_map,
    predicted_spectra,
    query_spectrum,
)
from enveda_casmi.training.lightning import fold_rows

LISTED = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
FOLDS = 5
PENALTY = 1e-3
GUESSES = 25
FEATURES = (*STATISTICS, "log_share", "reciprocal_place")
SLICES = {
    "all": pl.lit(True),
    "novel": pl.col("novel"),
    "outside MassSpecGym train": ~pl.col("msg_train"),
}


class ScaledRerankCLI(CLISettings):
    model_config = describe(
        "Inference-time scaling probe for the joint model's de novo lists: reads the "
        "novo-<samples>.parquet and scored-<samples>.parquet of sample_joint_novo_lists.py "
        "(same molecules, independent draws), predicts every unique candidate's spectra "
        "with the fine-tuned GLACIER under each measured spectrum's adduct and "
        "instrument (listed adducts only), computes the five match statistics against "
        "the measured spectra (forward_rerank.candidate_statistics, averaged over the "
        "molecule's spectra), and reranks each list by a listwise softmax over the "
        "statistics plus log sample share and 1 / count rank, fitted 5-fold by "
        "molecule. Writes statistics.parquet, ranked-<samples>.parquet and report.json "
        "(found, truth-first and MRR@25 by frequency and reranked, for all, novel and "
        "outside MassSpecGym train, with GLACIER timings)"
    )

    samples: Path = Field(description="Folder of sample_joint_novo_lists.py")
    output: Path = Field(description="Directory to write")
    counts: tuple[int, ...] = Field(default=(64, 1024), description="Sample counts")
    glacier: Path = Field(
        default=Path("outputs/kaggle/glacier-rerank-v2/dataset"),
        description="Folder with the fine-tuned glacier.pt and rerank.json",
    )
    config: Path = Field(
        default=Path("outputs/training/probe-candidate-tables-512-b3/config.yaml"),
        description="Config of the candidate tables (spectra and structures)",
    )
    workers: int = Field(default=4, description="Featurization processes")
    device: str = Field(default="cuda", description="Torch device for GLACIER")
    limit: int | None = Field(default=None, description="First molecules only (smoke)")

    def cli_cmd(self) -> None:
        run(self)


def measured_queries(config) -> dict:
    _, validation, _ = fold_rows(config, 0)
    instruments = pl.read_parquet(
        config.raw_dir / "train.parquet", columns=["instrument_type"]
    )["instrument_type"]
    measured = (
        validation.with_columns(
            adduct=pl.col("adduct_id").replace_strict(
                dict(enumerate(ADDUCTS)), return_dtype=pl.String
            ),
            instrument=instruments.gather(validation["row"]),
        )
        .filter(pl.col("adduct").is_in(LISTED))
        .sort("row")
    )
    mzs = np.load(config.spectra_dir / "mzs.npy", mmap_mode="r")
    heights = np.load(config.spectra_dir / "intensities.npy", mmap_mode="r")
    queries = {}
    for row, structure, library, count, energy, adduct, instrument, timstof in zip(
        *(
            measured[name]
            for name in (
                "row",
                "structure",
                "ingest_lib",
                "count",
                "energy",
                "adduct",
                "instrument",
                "timstof",
            )
        ),
        strict=True,
    ):
        queries.setdefault((structure, library), []).append(
            query_spectrum(
                np.asarray(mzs[row, :count]),
                np.asarray(heights[row, :count]),
                energy,
                adduct,
                instrument_class(instrument, bool(timstof)),
            )
        )
    return queries


def candidates(cli: ScaledRerankCLI, keys: pl.Series) -> pl.DataFrame:
    parts = []
    for count in cli.counts:
        lists = pl.read_parquet(cli.samples / f"novo-{count}.parquet")
        scored = pl.read_parquet(cli.samples / f"scored-{count}.parquet")
        if cli.limit is not None:
            lists, scored = lists.head(cli.limit), scored.head(cli.limit)
        frame = (
            lists.with_row_index("molecule")
            .with_columns(
                pl.col("molecule").cast(pl.Int64),
                answer=keys.gather(lists["structure"].cast(pl.Int64)),
            )
            .join(scored.select("molecule", "novel", "msg_train"), on="molecule")
            .explode("novo_keys", "novo_counts", "novo_smiles")
            .rename(
                {"novo_keys": "key", "novo_counts": "count", "novo_smiles": "smiles"}
            )
            .filter(pl.col("key").is_not_null())
            .with_columns(
                draw=pl.lit(count),
                place=pl.int_range(1, pl.len() + 1).over("molecule"),
                share=pl.col("count") / pl.col("samples"),
            )
            .with_columns(
                truth=pl.col("key") == pl.col("answer"),
                log_share=pl.col("share").log(),
                reciprocal_place=1 / pl.col("place"),
            )
        )
        parts.append(frame)
    return pl.concat(parts, how="vertical_relaxed")


def statistics(cli: ScaledRerankCLI, frame: pl.DataFrame, queries: dict) -> tuple:
    settings = json.loads((cli.glacier / SETTINGS).read_text())
    device = torch.device(cli.device)
    model = ConditionedGlacier.load(cli.glacier / WEIGHTS, device)
    unique = frame.select("structure", "library", "smiles").unique()
    started = time.perf_counter()
    texts = canonical_map(sorted(unique["smiles"].unique().to_list()), cli.workers)
    requests = [
        (texts[text], query[3], query[4])
        for structure, library, text in unique.iter_rows()
        if texts[text] is not None
        for query in queries.get((structure, library), [])
    ]
    predictions = predicted_spectra(
        model,
        requests,
        tuple(settings["energies"]),
        settings["batch"],
        device,
        cli.workers,
        progress=True,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    grid = np.array(settings["energies"])
    values = [
        candidate_statistics(
            queries[(structure, library)], predictions, texts[text], grid
        ).tolist()
        if texts[text] is not None and queries.get((structure, library))
        else list(EMPTY)
        for structure, library, text in tqdm(
            unique.iter_rows(), total=unique.height, desc="statistics", mininterval=10
        )
    ]
    stats = unique.with_columns(
        pl.Series(name, column)
        for name, column in zip(STATISTICS, zip(*values, strict=True), strict=True)
    ).with_columns(
        measured=pl.struct("structure", "library").map_elements(
            lambda row: bool(queries.get((row["structure"], row["library"]))),
            return_dtype=pl.Boolean,
        )
    )
    timing = {
        "glacier_seconds": round(seconds, 1),
        "structure_condition_pairs": len(set(requests)),
        "unique_candidates": unique.height,
    }
    return stats, timing


def fit(part: pl.DataFrame) -> np.ndarray:
    part = part.filter(pl.col("truth").any().over("molecule")).sort("molecule", "place")
    inputs = part.select(FEATURES).to_numpy().astype(np.float64)
    scale = inputs.std(axis=0) + 1e-9
    features = torch.from_numpy(inputs / scale)
    groups = torch.from_numpy(
        np.unique(part["molecule"].to_numpy(), return_inverse=True)[1]
    ).long()
    count = int(groups.max()) + 1
    truth = torch.from_numpy(part["truth"].to_numpy())
    coefficients = torch.zeros(len(FEATURES), dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS(
        [coefficients], max_iter=500, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        scores = features @ coefficients
        peaks = torch.full((count,), -1e9, dtype=torch.float64).scatter_reduce(
            0, groups, scores.detach(), "amax"
        )
        totals = torch.zeros(count, dtype=torch.float64).index_add(
            0, groups, (scores - peaks[groups]).exp()
        )
        picked = torch.zeros(count, dtype=torch.float64).index_add(
            0, groups, torch.where(truth, scores, 0.0)
        )
        loss = (totals.log() + peaks - picked).mean()
        loss = loss + PENALTY * (coefficients**2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return coefficients.detach().numpy() / scale


def reranked(frame: pl.DataFrame) -> tuple[pl.DataFrame, list]:
    molecules = np.sort(frame["molecule"].unique().to_numpy())
    folds = np.arange(len(molecules)) % FOLDS
    fold_of = dict(zip(molecules.tolist(), folds.tolist(), strict=True))
    frame = frame.with_columns(
        fold=pl.col("molecule").replace_strict(fold_of, return_dtype=pl.Int64)
    )
    parts, weights = [], []
    for fold in range(FOLDS):
        coefficients = fit(frame.filter(pl.col("fold") != fold))
        weights.append(dict(zip(FEATURES, coefficients.tolist(), strict=True)))
        held = frame.filter(pl.col("fold") == fold)
        parts.append(
            held.with_columns(
                score=pl.Series(held.select(FEATURES).to_numpy() @ coefficients)
            )
        )
    ranked = (
        pl.concat(parts)
        .sort("molecule", "score", "place", descending=[False, True, False])
        .with_columns(reranked=pl.int_range(1, pl.len() + 1).over("molecule"))
    )
    return ranked, weights


def summary(ranked: pl.DataFrame, molecules: pl.DataFrame) -> dict:
    truth = ranked.filter(pl.col("truth")).select("molecule", "place", "reranked")
    rows = (
        molecules.join(truth, on="molecule", how="left")
        .with_columns(
            found=pl.col("place").is_not_null(),
            first_frequency=pl.col("place") == 1,
            first_reranked=pl.col("reranked") == 1,
            mrr_frequency=pl.when(pl.col("place") <= GUESSES)
            .then(1 / pl.col("place"))
            .otherwise(0.0),
            mrr_reranked=pl.when(pl.col("reranked") <= GUESSES)
            .then(1 / pl.col("reranked"))
            .otherwise(0.0),
        )
        .with_columns(pl.col("first_frequency", "first_reranked").fill_null(False))
    )
    columns = (
        "found",
        "first_frequency",
        "first_reranked",
        "mrr_frequency",
        "mrr_reranked",
    )
    return {
        name: {
            "molecules": part.height,
            **{column: round(float(part[column].mean()), 4) for column in columns},
        }
        for name, mask in SLICES.items()
        for part in [rows.filter(mask)]
    }


def run(cli: ScaledRerankCLI) -> None:
    torch.set_num_threads(4)
    cli.output.mkdir(parents=True, exist_ok=True)
    config = load_config(cli.config, overrides={"trainer": {"num_workers": 0}})
    keys = pl.read_parquet(config.structures_dir / STRUCTURES, columns=["metric_key"])[
        "metric_key"
    ]
    queries = measured_queries(config)
    frame = candidates(cli, keys)
    stats, timing = statistics(cli, frame, queries)
    stats.write_parquet(cli.output / "statistics.parquet")
    frame = frame.join(stats, on=["structure", "library", "smiles"], how="left")
    report = {"timing": timing}
    for count in cli.counts:
        part = frame.filter(pl.col("draw") == count)
        ranked, weights = reranked(part)
        ranked.write_parquet(cli.output / f"ranked-{count}.parquet")
        scored = pl.read_parquet(cli.samples / f"scored-{count}.parquet")
        if cli.limit is not None:
            scored = scored.head(cli.limit)
        molecules = scored.select(
            "molecule",
            "novel",
            "msg_train",
            measured=pl.Series(
                [
                    bool(queries.get((structure, library)))
                    for structure, library in zip(
                        scored["structure"],
                        pl.read_parquet(cli.samples / f"novo-{count}.parquet")[
                            "library"
                        ].head(scored.height),
                        strict=True,
                    )
                ]
            ),
        )
        report[str(count)] = {
            "summary": summary(ranked, molecules),
            "measured_share": round(float(molecules["measured"].mean()), 4),
            "unique_per_molecule": round(part.height / max(molecules.height, 1), 1),
            "weights_fold_0": weights[0],
        }
    (cli.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    CliApp.run(ScaledRerankCLI)
