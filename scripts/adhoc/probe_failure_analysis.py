import json
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import board_like_mrr
from enveda_casmi.inference.ranking import FEATURES, MISSING_CID
from scripts.tools.fit_candidate_scorer import (
    FOLDS,
    GUESSES,
    THREADS,
    fit,
    network_scores,
    row_weights,
    standardise,
)

CLASS_PRIOR = (0.22, 0.325, 0.455)
HALOGENS = ("F", "Cl", "Br", "I")
SUGAR = Chem.MolFromSmarts(
    "[OX2;R]1[CX4;R][CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]1"
)
FURANOSE = Chem.MolFromSmarts(
    "[OX2;R]1[CX4;R]([OX2,CX4])[CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]1"
)
PRIOR_NAMES = ("coconut", "cids", "substances", "articles")
UNKNOWN_PRIORS = {
    "coconut": 0.0,
    "log_cid": MISSING_CID,
    "substances": 0.0,
    "articles": 0.0,
}
NOVO_ONLY = (
    (pl.col("in_novo") == 1)
    & (pl.col("in_spectral") == 0)
    & (pl.col("in_fingerprint") == 0)
)
BOARD = pl.col("novel") & ((pl.col("class") != "class 2") | ~pl.col("documented"))


class FailureCLI(CLISettings):
    model_config = describe(
        "Failure analysis of the candidate scorer on the validation tables, CPU "
        "only: refits the scorer 5-fold by structure exactly as "
        "fit_candidate_scorer.py (optionally with the board-like rows up-weighted), "
        "keeps every candidate's out-of-fold score, and writes per-row outcomes "
        "(truth rank, list positions of the truth in the spectral, fingerprint and "
        "de novo lists, outcome bucket, board-like flag) joined with molecule "
        "properties (RDKit composition, rings, sugars, charge; truth priors; "
        "spectra count, peaks, adducts, timsTOF share; de novo validation metrics)"
    )

    tables: Path = Field(description="tables.parquet of probe_candidate_tables.py")
    rows: Path = Field(description="rows.parquet the tables were built from")
    structures: Path = Field(description="Prepared structures directory")
    spectra: Path = Field(description="Prepared spectra directory")
    priors: Path = Field(description="Retrieval cache labelled priors directory")
    validation: Path = Field(description="Fine-tune validation epoch parquet")
    output: Path = Field(description="Directory to write outcomes into")
    board_weight: float = Field(
        default=1.0,
        description="Multiplier on the board-like rows' weight in the fits, each class's total weight kept",
    )
    upweighted: Literal["board", "novel"] = Field(
        default="board",
        description="Rows the board weight applies to: board-like rows, or every "
        "novel row",
    )
    relative: tuple[str, ...] = Field(
        default=(),
        description="Features whose gap to the row's best value is appended as an "
        "extra input",
    )
    novo_truth_priors: Literal["kept", "hidden", "hidden-in-evaluation"] = Field(
        default="kept",
        description="Database priors of truths listed only by de novo, which the "
        "simulation takes from the labelled structures and real inference never has "
        "(generated candidates outside the labelled set get the unknown values): "
        "kept, hidden in fits and evaluation, or hidden in evaluation only",
    )
    excluded: tuple[str, ...] = Field(
        default=(), description="Features held at zero in the fits"
    )

    def cli_cmd(self) -> None:
        run(self)


def oof_scores(frame, inputs, evaluated, board_weight: float, upweighted: str):
    rows = frame["row"].to_numpy()
    labels = frame["truth"].to_numpy().astype(np.float64)
    per_row = frame.group_by("row", maintain_order=True).agg(
        pl.col("structure", "class", "novel", "documented").first()
    )
    base = row_weights(frame, CLASS_PRIOR)
    weights = base * np.where(
        per_row.select(
            (BOARD if upweighted == "board" else pl.col("novel")).alias("up")
        )["up"].to_numpy(),
        board_weight,
        1.0,
    )
    classes = per_row["class"].to_numpy()
    for name in np.unique(classes):
        chosen = classes == name
        weights[chosen] *= base[chosen].sum() / weights[chosen].sum()
    row_folds = (
        np.unique(per_row["structure"].to_numpy(), return_inverse=True)[1] % FOLDS
    )
    position = {row: index for index, row in enumerate(per_row["row"].to_list())}
    candidate_folds = row_folds[[position[row] for row in rows.tolist()]]
    scores = np.zeros(len(inputs))
    for fold in range(FOLDS):
        train, held = candidate_folds != fold, candidate_folds == fold
        mean, scale = standardise(inputs[train])
        network = fit(
            (inputs[train] - mean) / scale,
            rows[train],
            labels[train],
            weights[row_folds != fold],
        )
        scores[held] = network_scores(network, (evaluated[held] - mean) / scale)
    return scores


def row_gaps(frame: pl.DataFrame, values: np.ndarray, names) -> np.ndarray:
    columns = values[:, [FEATURES.index(name) for name in names]]
    best = (
        pl.DataFrame(columns, schema=list(names))
        .with_columns(row=frame["row"])
        .select(pl.col(list(names)).max().over("row"))
        .to_numpy()
    )
    return columns - best


def position(keys: list[str], answer: str, depth: int | None) -> int | None:
    kept = keys if depth is None else keys[:depth]
    return kept.index(answer) + 1 if answer in kept else None


def composition(smiles: str) -> dict:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return {}
    symbols = [atom.GetSymbol() for atom in molecule.GetAtoms()]
    info = molecule.GetRingInfo()
    return {
        "heavy_atoms": molecule.GetNumAtoms(),
        "nitrogen": symbols.count("N"),
        "oxygen": symbols.count("O"),
        "sulfur": symbols.count("S"),
        "phosphorus": symbols.count("P"),
        "halogens": sum(symbols.count(name) for name in HALOGENS),
        "other_elements": sum(
            symbol not in ("C", "N", "O", "S", "P", *HALOGENS) for symbol in symbols
        ),
        "rings": info.NumRings(),
        "aromatic_rings": sum(
            all(molecule.GetAtomWithIdx(index).GetIsAromatic() for index in ring)
            for ring in info.AtomRings()
        ),
        "sugars": len(molecule.GetSubstructMatches(SUGAR))
        + len(molecule.GetSubstructMatches(FURANOSE)),
        "charged_atoms": sum(
            atom.GetFormalCharge() != 0 for atom in molecule.GetAtoms()
        ),
        "net_charge": Chem.GetFormalCharge(molecule),
        "fragments": len(Chem.GetMolFrags(molecule)),
    }


def spectra_summary(spectra: Path, structures: Path, molecules: pl.DataFrame):
    labels = pl.scan_parquet(structures / "labels.parquet")
    return (
        pl.scan_parquet(spectra / "spectra.parquet")
        .select(
            "normalized_smiles",
            "ingest_lib",
            "count",
            "precursor_error_ppm",
            "energy",
            "timstof",
            "adduct_id",
        )
        .join(labels, on="normalized_smiles")
        .join(
            molecules.lazy().rename({"library": "ingest_lib"}),
            on=["structure", "ingest_lib"],
        )
        .filter((pl.col("count") >= 5) & (pl.col("precursor_error_ppm").abs() <= 20))
        .group_by("structure", "ingest_lib")
        .agg(
            pl.len().alias("spectra"),
            pl.col("count").median().alias("peaks"),
            pl.col("timstof").mean().alias("timstof_share"),
            (pl.col("adduct_id") == 0).mean().alias("protonated_share"),
            pl.col("adduct_id").n_unique().alias("adducts"),
            pl.col("adduct_id").mode().first().alias("main_adduct"),
            pl.col("energy").median().alias("energy"),
        )
        .rename({"ingest_lib": "library"})
        .collect()
    )


def run(cli: FailureCLI) -> None:
    torch.set_num_threads(THREADS)
    RDLogger.DisableLog("rdApp.*")
    frame = pl.read_parquet(cli.tables).sort("row")
    inputs = frame.select(FEATURES).to_numpy().astype(np.float64)
    for name in cli.excluded:
        inputs[:, FEATURES.index(name)] = 0.0
    hidden = frame.select(pl.col("truth") & NOVO_ONLY).to_series().to_numpy()
    blind = inputs.copy()
    for name, value in UNKNOWN_PRIORS.items():
        if name not in cli.excluded:
            blind[hidden, FEATURES.index(name)] = value
    fitted = blind if cli.novo_truth_priors == "hidden" else inputs
    evaluated = inputs if cli.novo_truth_priors == "kept" else blind
    if cli.relative:
        fitted, evaluated = (
            np.column_stack([values, row_gaps(frame, values, cli.relative)])
            for values in (fitted, evaluated)
        )
    frame = frame.with_columns(
        score=pl.Series(
            oof_scores(frame, fitted, evaluated, cli.board_weight, cli.upweighted)
        )
    ).with_columns(
        place=pl.col("score").rank("ordinal", descending=True).over("row"),
        candidates=pl.len().over("row"),
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(cli.output / "scores.parquet")
    truth = frame.filter(pl.col("truth")).select("row", "place", "candidates", "score")
    top = frame.filter(pl.col("place") == 1).select(
        "row",
        pl.col("key").alias("top_key"),
        pl.col("score").alias("top_score"),
        pl.col("in_spectral").alias("top_in_spectral"),
        pl.col("in_fingerprint").alias("top_in_fingerprint"),
        pl.col("in_novo").alias("top_in_novo"),
        pl.col("articles").alias("top_articles"),
        pl.col("substances").alias("top_substances"),
    )
    lists = pl.read_parquet(
        cli.rows,
        columns=[
            "structure",
            "library",
            "novel",
            "class",
            "answer",
            "spectral_keys",
            "fingerprint_keys",
            "novo_keys",
            "novo_counts",
            "samples",
        ],
    ).with_row_index("row")
    keys = pl.read_parquet(
        cli.structures / "structures.parquet", columns=["metric_key", "smiles"]
    )
    outcomes = []
    for item in lists.iter_rows(named=True):
        answer = item["answer"]
        fingerprint = item["fingerprint_keys"]
        outcomes.append(
            {
                "row": item["row"],
                "spectral_position": position(item["spectral_keys"], answer, GUESSES),
                "fingerprint_position": position(fingerprint, answer, None),
                "fingerprint_pool_share": float(
                    np.mean([key.startswith("pool") for key in fingerprint])
                )
                if fingerprint
                else None,
                "novo_position": position(item["novo_keys"], answer, GUESSES),
                "novo_share": (
                    item["novo_counts"][item["novo_keys"].index(answer)]
                    / max(item["samples"], 1)
                    if answer in item["novo_keys"]
                    else 0.0
                ),
                "novo_distinct": len(item["novo_keys"]),
            }
        )
    outcome = (
        lists.drop("spectral_keys", "fingerprint_keys", "novo_keys", "novo_counts")
        .with_columns(pl.col("row").cast(pl.Int32))
        .join(
            pl.DataFrame(outcomes).with_columns(pl.col("row").cast(pl.Int32)),
            on="row",
        )
        .join(truth.with_columns(pl.col("row").cast(pl.Int32)), on="row", how="left")
        .join(top.with_columns(pl.col("row").cast(pl.Int32)), on="row", how="left")
    )
    documented = (
        frame.group_by("row")
        .agg(pl.col("documented").first())
        .with_columns(pl.col("row").cast(pl.Int32))
    )
    structures = outcome["structure"].unique().sort().to_numpy()
    priors = {
        name: np.load(cli.priors / f"{name}.npy")[structures] for name in PRIOR_NAMES
    }
    smiles = keys["smiles"].to_numpy()[structures]
    masses = pl.read_parquet(cli.structures / "structures.parquet", columns=["mass"])[
        "mass"
    ].to_numpy()[structures]
    properties = pl.DataFrame(
        [composition(value) for value in smiles], infer_schema_length=None
    ).with_columns(
        structure=pl.Series(structures),
        smiles=pl.Series(smiles),
        mass=pl.Series(masses),
        **{f"truth_{name}": pl.Series(values) for name, values in priors.items()},
    )
    molecules = outcome.select("structure", "library").unique()
    spectra = spectra_summary(cli.spectra, cli.structures, molecules)
    validation = pl.read_parquet(cli.validation).select(
        "structure",
        "library",
        "nearest",
        "truth_rate",
        "found",
        "bit_precision",
        "bit_recall",
        "rare_recall",
        "true_mass",
        "formula_top1",
        "formula_top5",
        "formula_listed",
    )
    outcome = (
        outcome.join(documented, on="row", how="left")
        .with_columns(pl.col("structure").cast(pl.Int64))
        .join(
            properties.with_columns(pl.col("structure").cast(pl.Int64)),
            on="structure",
            how="left",
        )
        .join(
            spectra.with_columns(pl.col("structure").cast(pl.Int64)),
            on=["structure", "library"],
            how="left",
        )
        .join(validation, on=["structure", "library"], how="left")
        .with_columns(
            documented=pl.col("documented").fill_null(pl.col("truth_articles") > 0),
            reciprocal=pl.when(pl.col("place") <= GUESSES)
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .fill_null(0.0),
        )
        .with_columns(
            board=BOARD,
            bucket=pl.when(pl.col("place").is_null())
            .then(pl.lit("not listed"))
            .when(pl.col("place") > GUESSES)
            .then(pl.lit("listed, below 25"))
            .when(pl.col("place") > 1)
            .then(pl.lit("top 25, not first"))
            .otherwise(pl.lit("first")),
        )
    )
    outcome.write_parquet(cli.output / "outcomes.parquet")
    print(
        json.dumps(
            {
                "rows": outcome.height,
                "board_like": board_like_mrr(outcome, "reciprocal"),
                "classes": {
                    name: outcome.filter(pl.col("class") == name)["reciprocal"].mean()
                    for name in ("class 1", "class 2", "class 3")
                },
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(FailureCLI)
