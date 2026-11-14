import json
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
from enveda_casmi.data.dataset import STRUCTURES, CompactGraphs
from enveda_casmi.evaluation.metrics import CLASS_PRIOR, CLASSES, board_like_mrr
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.training import ConditionedGlacier, instrument_class
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.forward_rerank import (
    EMPTY,
    SETTINGS,
    STATISTICS,
    WEIGHTS,
    candidate_statistics,
    predicted_spectra,
    query_spectrum,
)
from enveda_casmi.inference.ranking import FEATURES, GATE, MATCHED_NAMES
from enveda_casmi.training.lightning import fold_rows
from scripts.adhoc.probe_board_agreement import with_gaps
from scripts.adhoc.probe_locked_ranker import fit_mlp, folded_scores
from scripts.tools.fit_candidate_scorer import THREADS, fit

GUESSES = 25
FOLDS = 5
DEPTH = 25
REGIMES = ("matched", "open")
BOARD_WEIGHT = 10.0
PENALTY = 1e-3


class RerankCLI(CLISettings):
    model_config = describe(
        "Fits and measures the GLACIER rerank of the submission's candidate lists, "
        "CPU only, levers code copy on PYTHONPATH: 5-fold gated-scorer scores on the "
        "validation tables (as fit_gated_scorer.py), the molecules outside "
        "MassSpecGym's training fold, GLACIER spectra (the folder's glacier.pt, "
        "conditioned on each measured spectrum's adduct and instrument class, at the "
        "grid energies) of each row's top candidates, five match statistics per "
        "candidate and adduct, then for each adduct subset a fused score (scorer "
        "score and the statistics averaged over the subset's spectra, conditional "
        "logit per scorer regime, board rows x10, 5-fold by structure), printing "
        "board-like and per-class MRR@25 before and after. Stages are cached in the "
        "output folder"
    )

    config: Path = Field(description="Experiment YAML file")
    tables: Path = Field(description="Folder of probe_analogue_tables.py")
    unified: Path = Field(description="Folder of probe_unified_list.py")
    massspecgym: Path = Field(description="Parquet of MassSpecGym inchikey and fold")
    glacier: Path = Field(description="Folder with glacier.pt and rerank.json")
    output: Path = Field(description="Directory to write")
    adducts: tuple[str, ...] = Field(
        default=("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-"),
        description="Adducts of the measured spectra to predict",
    )
    variants: list[list[str]] = Field(
        default=[["[M+H]+"], ["[M+H]+", "[M-H]-"]],
        description="Adduct subsets to fuse, as JSON; all adducts are added",
    )
    workers: int = Field(default=4, description="Featurization processes")

    def cli_cmd(self) -> None:
        run(self)


def scored(cli: RerankCLI) -> pl.DataFrame:
    path = cli.output / "scored.parquet"
    if path.exists():
        return pl.read_parquet(path)
    frame = with_gaps(pl.read_parquet(cli.tables / "tables.parquet")).sort("row")
    matched = folded_scores(
        frame, frame.select(MATCHED_NAMES).to_numpy().astype(np.float64), fit
    )
    opened = folded_scores(
        frame, frame.select(FEATURES).to_numpy().astype(np.float64), fit_mlp
    )
    top = frame["spectral_top"].to_numpy()
    found = frame.select(
        "row", "structure", "library", "class", "novel", "documented", "key", "truth"
    ).with_columns(
        score=pl.Series(np.where(top >= GATE, matched, opened)),
        regime=pl.Series(np.where(top >= GATE, "matched", "open")),
    )
    found.write_parquet(path)
    return found


def membership(cli: RerankCLI, config, validation: pl.DataFrame) -> pl.DataFrame:
    folds = (
        pl.read_parquet(cli.massspecgym)
        .with_columns(key=pl.col("inchikey").str.slice(0, 14))
        .group_by("key")
        .agg(train=(pl.col("fold") == "train").any())
    )
    raw = pl.read_parquet(config.raw_dir / "train.parquet", columns=["inchikey14"])[
        "inchikey14"
    ]
    keys = pl.concat(
        [
            validation.select(
                "structure", key=raw.gather(validation["row"]).str.slice(0, 14)
            ),
            validation.select("structure", key=pl.col("metric_key").str.slice(0, 14)),
        ]
    ).unique()
    return (
        keys.join(folds, on="key", how="left")
        .group_by("structure")
        .agg(msg_train=pl.col("train").fill_null(False).any())
    )


def molecules(cli: RerankCLI, config) -> tuple[pl.DataFrame, dict]:
    path = cli.output / "molecules.parquet"
    _, validation, _ = fold_rows(config, 0)
    instruments = pl.read_parquet(
        config.raw_dir / "train.parquet", columns=["instrument_type"]
    )["instrument_type"]
    validation = validation.with_columns(
        adduct=pl.col("adduct_id").replace_strict(
            dict(enumerate(ADDUCTS)), return_dtype=pl.String
        ),
        instrument=instruments.gather(validation["row"]),
    )
    if not path.exists():
        validation.select("structure", "ingest_lib").unique().join(
            membership(cli, config, validation), on="structure", how="left"
        ).rename({"ingest_lib": "library"}).write_parquet(path)
    found = pl.read_parquet(path)
    measured = validation.filter(pl.col("adduct").is_in(cli.adducts)).sort("row")
    index = measured["row"].to_numpy()
    mzs = np.load(config.spectra_dir / "mzs.npy", mmap_mode="r")
    heights = np.load(config.spectra_dir / "intensities.npy", mmap_mode="r")
    queries = {}
    for position, values in enumerate(
        zip(
            *(
                measured[name]
                for name in (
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
        )
    ):
        structure, library, count, energy, adduct, instrument, timstof = values
        row = index[position]
        queries.setdefault((structure, library), []).append(
            query_spectrum(
                np.asarray(mzs[row, :count]),
                np.asarray(heights[row, :count]),
                energy,
                adduct,
                instrument_class(instrument, bool(timstof)),
            )
        )
    return found, queries


def pool_names(config, ids: list[int]) -> dict[int, tuple[str | None, str | None]]:
    retrieval.DECODE_WORKERS = 4
    graphs = CompactGraphs(config.pretraining_dir, config.fingerprint.bits)
    extra = pl.read_parquet(
        config.retrieval_dir / retrieval.ROWS / STRUCTURES,
        columns=["smiles", "metric_key"],
    )
    ids = np.array(sorted(set(ids)), dtype=np.int64)
    inside = ids[ids < len(graphs)]
    found = dict(
        zip(inside.tolist(), retrieval.graph_names(graphs, inside), strict=True)
    )
    for item in ids[ids >= len(graphs)].tolist():
        found[item] = extra.row(item - len(graphs))
    return found


def key_smiles(cli: RerankCLI, config, rows: list[int]) -> dict[tuple[int, str], str]:
    unified = pl.read_parquet(cli.unified / "rows.parquet").with_row_index("row")
    unified = unified.filter(pl.col("row").is_in(rows))
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
    )
    labelled = dict(zip(structures["metric_key"], structures["smiles"], strict=True))
    pooled = pool_names(
        config,
        [
            int(key[4:])
            for keys in unified["fingerprint_keys"].to_list()
            for key in keys
            if key.startswith("pool")
        ],
    )
    found = {}
    for row, spectral, fingerprint, novo_keys, novo_smiles in zip(
        unified["row"],
        unified["spectral_keys"],
        unified["fingerprint_keys"],
        unified["novo_keys"],
        unified["novo_smiles"],
        strict=True,
    ):
        for key in [*spectral, *fingerprint]:
            text, name = (
                pooled[int(key[4:])]
                if key.startswith("pool")
                else (labelled.get(key), key)
            )
            if text is not None and name is not None:
                found[(row, name)] = text
        for key, text in zip(novo_keys, novo_smiles, strict=True):
            found.setdefault((row, key), text)
    return found


def statistics(cli: RerankCLI, config, frame, eligible, queries) -> pl.DataFrame:
    path = cli.output / "candidates.parquet"
    if path.exists():
        return pl.read_parquet(path)
    shortlist = (
        frame.join(eligible, on=["structure", "library"])
        .with_columns(
            place=pl.col("score").rank("ordinal", descending=True).over("row")
        )
        .filter(pl.col("place") <= DEPTH)
        .sort("row", "place")
    )
    cached = cli.output / "shortlist.parquet"
    if cached.exists():
        shortlist = pl.read_parquet(cached)
    else:
        texts = key_smiles(cli, config, shortlist["row"].unique().to_list())
        shortlist = shortlist.with_columns(
            smiles=pl.Series(
                [
                    texts.get((row, key), "")
                    for row, key in zip(shortlist["row"], shortlist["key"], strict=True)
                ]
            )
        )
        shortlist.write_parquet(cached)
    print(
        f"shortlist {shortlist.height}, without SMILES "
        f"{(shortlist['smiles'] == '').sum()}",
        flush=True,
    )
    settings = json.loads((cli.glacier / SETTINGS).read_text())
    model = ConditionedGlacier.load(cli.glacier / WEIGHTS, torch.device("cpu"))
    groups = shortlist.group_by("structure", "library", maintain_order=True).agg(
        pl.col("smiles").unique(maintain_order=True)
    )
    texts = {text: canonical_smiles(text) for text in shortlist["smiles"].unique()}
    requests = [
        (texts[text], query[3], query[4])
        for structure, library, smiles in groups.iter_rows()
        for text in smiles
        if texts[text] is not None
        for query in queries[(structure, library)]
    ]
    predictions = predicted_spectra(
        model,
        requests,
        tuple(settings["energies"]),
        settings["batch"],
        torch.device("cpu"),
        cli.workers,
        progress=True,
    )
    grid = np.array(settings["energies"])
    records = []
    for structure, library, smiles in tqdm(
        groups.iter_rows(), total=groups.height, desc="statistics"
    ):
        spectra = queries[(structure, library)]
        for adduct in sorted({query[3] for query in spectra}):
            chosen = [query for query in spectra if query[3] == adduct]
            for text in smiles:
                values = (
                    candidate_statistics(chosen, predictions, texts[text], grid)
                    if texts[text] is not None
                    else np.array(EMPTY)
                )
                records.append(
                    (structure, library, text, adduct, len(chosen), *values.tolist())
                )
    table = pl.DataFrame(
        records,
        schema=["structure", "library", "smiles", "adduct", "spectra", *STATISTICS],
        orient="row",
    )
    found = shortlist.join(table, on=["structure", "library", "smiles"])
    found.write_parquet(path)
    return found


def combined(candidates: pl.DataFrame, adducts: list[str]) -> pl.DataFrame:
    return (
        candidates.filter(pl.col("adduct").is_in(adducts))
        .group_by("row", "key")
        .agg(
            ((pl.col(name) * pl.col("spectra")).sum() / pl.col("spectra").sum()).alias(
                name
            )
            for name in STATISTICS
        )
    )


def ranks(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    return (
        frame.with_columns(
            place=pl.col(column).rank("ordinal", descending=True).over("row")
        )
        .group_by("row")
        .agg(
            pl.col("structure", "class", "novel", "documented", "fold").first(),
            pl.when(pl.col("truth") & (pl.col("place") <= GUESSES))
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .max()
            .alias("reciprocal"),
        )
    )


def fused(frame: pl.DataFrame, depth: int, weights: dict) -> pl.DataFrame:
    terms = {
        regime: sum(
            (value * pl.col(name) for name, value in values.items()),
            pl.lit(0.0),
        )
        for regime, values in weights.items()
    }
    combined = pl.when(pl.col("regime") == REGIMES[0]).then(terms[REGIMES[0]])
    combined = combined.otherwise(terms[REGIMES[1]])
    head = (pl.col("place") <= depth) & pl.col("entropy").is_not_null()
    return frame.with_columns(
        fused=pl.when(head)
        .then(1e6 + combined)
        .when(pl.col("place") <= depth)
        .then(1e6 + pl.col("score"))
        .otherwise(pl.col("score"))
    )


def fit_regime(part: pl.DataFrame, names: list[str]) -> dict:
    inputs = part.select(names).to_numpy().astype(np.float64)
    scale = inputs.std(axis=0) + 1e-9
    features = torch.from_numpy(inputs / scale)
    groups = torch.from_numpy(
        np.unique(part["row"].to_numpy(), return_inverse=True)[1]
    ).long()
    count = int(groups.max()) + 1
    truth = torch.from_numpy(part["truth"].to_numpy())
    per_row = part.group_by("row", maintain_order=True).agg(
        pl.col("novel", "class", "documented").first()
    )
    board = (
        per_row["novel"] & ((per_row["class"] != "class 2") | ~per_row["documented"])
    ).to_numpy()
    weight = torch.from_numpy(np.where(board, BOARD_WEIGHT, 1.0))
    coefficients = torch.zeros(len(names), dtype=torch.float64, requires_grad=True)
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
        loss = ((totals.log() + peaks - picked) * weight).sum() / weight.sum()
        loss = loss + PENALTY * (coefficients**2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return dict(
        zip(names, (coefficients.detach().numpy() / scale).tolist(), strict=True)
    )


def fit_linear(frame: pl.DataFrame, depth: int) -> dict:
    names = ["score", *STATISTICS]
    head = frame.filter(pl.col("place") <= depth, pl.col("entropy").is_not_null())
    head = head.filter(pl.col("truth").any().over("row")).sort("row", "place")
    return {
        regime: fit_regime(head.filter(pl.col("regime") == regime), names)
        for regime in REGIMES
    }


def summary(rows: pl.DataFrame, column: str) -> dict:
    means = [rows.filter(pl.col("class") == name)[column].mean() for name in CLASSES]
    board = rows.filter(
        pl.col("novel") & ((pl.col("class") != "class 2") | ~pl.col("documented"))
    )
    return {
        "rows": rows.height,
        "board_rows": board.height,
        "board_like": board_like_mrr(rows, column),
        "weighted": float(np.dot(CLASS_PRIOR, means)),
        **{
            f"board {name}": board.filter(pl.col("class") == name)[column].mean()
            for name in CLASSES
        },
    }


def run(cli: RerankCLI) -> None:
    torch.set_num_threads(THREADS)
    cli.output.mkdir(parents=True, exist_ok=True)
    config = load_config(cli.config, overrides={"validation": {"molecules": 2048}})
    frame = scored(cli)
    print(
        "cross-validated scorer",
        json.dumps(
            summary(ranks(frame.with_columns(fold=pl.lit(0)), "score"), "reciprocal")
        ),
        flush=True,
    )
    table, queries = molecules(cli, config)
    known = frame.select("structure", "library").unique()
    print(
        f"table molecules {known.height}, found in the validation fold "
        f"{known.join(table, on=['structure', 'library']).height}",
        flush=True,
    )
    outside = table.filter(~pl.col("msg_train").fill_null(False))
    eligible = outside.filter(
        pl.struct("structure", "library").map_elements(
            lambda item: (item["structure"], item["library"]) in queries,
            return_dtype=pl.Boolean,
        )
    ).select("structure", "library")
    print(
        f"validation molecules {table.height}, outside MassSpecGym train "
        f"{outside.height}, of which with a listed adduct {eligible.height}",
        flush=True,
    )
    candidates = statistics(cli, config, frame, eligible, queries)
    structures = frame["structure"].unique().sort().to_numpy()
    fold_of = dict(
        zip(
            structures.tolist(),
            (np.arange(len(structures)) % FOLDS).tolist(),
            strict=True,
        )
    )
    frame = frame.join(
        outside.select("structure", "library"), on=["structure", "library"]
    ).with_columns(
        place=pl.col("score").rank("ordinal", descending=True).over("row"),
        fold=pl.col("structure").replace_strict(fold_of, return_dtype=pl.Int64),
    )
    print(
        f"rows outside MassSpecGym train {frame['row'].n_unique()}, with spectra "
        f"{candidates['row'].n_unique()}, by adduct "
        f"{candidates.group_by('adduct').agg(pl.col('row').n_unique()).rows()}",
        flush=True,
    )
    report = {"before": summary(ranks(frame, "score"), "reciprocal")}
    for adducts in [*cli.variants, list(cli.adducts)]:
        name = ", ".join(adducts)
        joined = frame.join(
            combined(candidates, adducts), on=["row", "key"], how="left"
        )
        held = []
        for fold in range(FOLDS):
            weights = fit_linear(joined.filter(pl.col("fold") != fold), DEPTH)
            held.append(
                ranks(fused(joined, DEPTH, weights), "fused").filter(
                    pl.col("fold") == fold
                )
            )
        weights = fit_linear(joined, DEPTH)
        report[f"{name}, 5-fold"] = summary(pl.concat(held), "reciprocal") | {
            "reranked_rows": joined.filter(pl.col("entropy").is_not_null())[
                "row"
            ].n_unique()
        }
        report[f"{name}, all rows"] = summary(
            ranks(fused(joined, DEPTH, weights), "fused"), "reciprocal"
        ) | {"weights": weights}
        print(name, json.dumps(report[f"{name}, 5-fold"]), flush=True)
    (cli.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    CliApp.run(RerankCLI)
