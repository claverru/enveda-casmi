import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import CompactGraphs
from enveda_casmi.evaluation.metrics import CLASS_PRIOR, CLASSES
from enveda_casmi.glacier.training import ConditionedGlacier
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.formula_pool import PRIOR_TERMS, FormulaPool, smiles_key
from enveda_casmi.inference.forward_rerank import (
    DATABASE_NAMES,
    EMPTY,
    MIST_NAMES,
    STATISTICS,
    DatabaseMembers,
    candidate_statistics,
    canonical_map,
    measured_queries,
    predicted_spectra,
)
from enveda_casmi.inference.mist_features import MistFeatures, measured_spectra
from enveda_casmi.inference.ranking import (
    FEATURES,
    GATE,
    MATCHED_NAMES,
    CandidateScorer,
)
from enveda_casmi.inference.retrieval import (
    POOL_PRIORS,
    ROWS,
    graph_names,
    prior_features,
    raw_priors,
)
from scripts.adhoc import probe_bet4_mist_rerank as bet4
from scripts.adhoc import probe_board_split as split
from scripts.adhoc import probe_forward_rerank as rerank
from scripts.adhoc.probe_board_agreement import with_gaps
from scripts.adhoc.probe_locked_ranker import fit_mlp
from scripts.tools.fit_candidate_scorer import (
    BOARD_WEIGHT,
    fit,
    standardise,
)

JOINT = Path(
    os.environ.get("REFIT_JOINT", "outputs/experiments/modular-pipeline/joint-novo")
)
GLACIER = Path("outputs/kaggle/glacier-rerank-v8/dataset")
BASE_SCORER = Path(os.environ.get("REFIT_BASE", str(GLACIER / "scorer.json")))
EXCLUDE = os.environ.get("REFIT_EXCLUDE")
LABELLED = Path("data/prepared/retrieval-v1-62af54aa18f0/labelled")
WORK = Path("outputs/experiments/class2-coconut")
BUNDLE = Path("outputs/bundles/gate-512-b3-gated-full")
GLACIER_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
SEED = 0
NAME_CACHE = "member-names.parquet"
HEAD_TEXTS = "head-texts.parquet"
PREFETCH = 3
FOLDS = 5
COCONUT_SHARE = 0.8
GUESSES = 25
SOURCES = ("mined", "e180", "visible")
OFFSETS = {"validation": 0, "mined": 100_000, "e180": 200_000, "visible": 300_000}
ROW_COLUMNS = (
    "row",
    "source",
    "molecule",
    "structure",
    "library",
    "class",
    "novel",
    "documented",
    "truth_coconut",
    "held_out",
    "fold",
    "eligible",
)


class RefitCLI(CLISettings):
    model_config = describe(
        "Refit of the gated scorer (and, in later stages, the version 5 union logit) "
        "with class 2 reweighted to 80% COCONUT truths: the validation tables of the "
        "joint 64-sample lists plus the mined COCONUT class-2 tables of "
        "mine_coconut_class2.py (held-out structures never fitted), the E180 replay "
        "and visible-test tables as guards. Stage scorer fits the arms 5-fold "
        "(validation folds as the v4-64 refit, mined structures in their own folds) "
        "and writes scores.parquet, scorer-<arm>.json and scorer-report.json"
    )

    stage: str = Field(description="scorer, union-features or fit")
    device: str = Field(default="cpu", description="Torch device for GLACIER and MIST")
    workers: int = Field(default=2, description="Featurization and decoding processes")
    sampled: int = Field(
        default=150, description="Same-formula members sampled per mined fitting row"
    )
    shard: int = Field(default=150_000, description="Structure-condition pairs a shard")
    limit: int | None = Field(default=None, description="Rows per source, for checks")
    work: Path = Field(
        default=WORK, description="Folder of mine_coconut_class2.py runs"
    )
    threads: int = Field(default=4, description="Torch threads")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        {
            "scorer": scorer_stage,
            "union-features": union_features_stage,
            "prefetch": prefetch_stage,
            "fit": fit_stage,
        }[self.stage](self)


def validation_rows() -> pl.DataFrame:
    coconut = np.load(LABELLED / "coconut.npy")
    frame = with_gaps(pl.read_parquet(JOINT / "tables-64" / "tables.parquet")).sort(
        "row"
    )
    structures = np.unique(frame["structure"].to_numpy())
    folds = dict(
        zip(structures.tolist(), (np.arange(len(structures)) % FOLDS).tolist())
    )
    msg = pl.read_parquet(JOINT / "v4-64" / "rerank" / "molecules.parquet")
    return (
        frame.join(msg, on=["structure", "library"], how="left")
        .with_columns(
            source=pl.lit("validation"),
            molecule=pl.format("v{}-{}", "structure", "library"),
            truth_coconut=pl.col("structure").map_batches(
                lambda values: pl.Series(coconut[values.to_numpy()] > 0)
            ),
            held_out=pl.lit(False),
            fold=pl.col("structure").replace_strict(folds, return_dtype=pl.Int64),
            eligible=~pl.col("msg_train").fill_null(True),
            smiles=pl.lit(None, dtype=pl.String),
        )
        .with_columns(pl.col("structure").cast(pl.Int64), pl.col("row").cast(pl.Int64))
    )


def mined_rows(work: Path, source: str) -> pl.DataFrame | None:
    folder = work / source
    if not (folder / "tables.parquet").exists():
        return None
    queries = {"mined": work / "queries", "e180": Path("data/prepared/e180-replay")}
    molecules = pl.read_parquet(
        queries.get(source, work / f"{source}-queries") / "molecules.parquet"
    ).with_row_index("index")
    if source == "mined":
        fitted = np.unique(
            molecules.filter(~pl.col("held_out"))["structure"].to_numpy()
        )
        folds = dict(zip(fitted.tolist(), (np.arange(len(fitted)) % FOLDS).tolist()))
        molecules = molecules.with_columns(
            pl.col("structure").cast(pl.Int64),
            pl.lit("class 2").alias("class"),
            truth_coconut=pl.lit(True),
            fold=pl.when(pl.col("held_out"))
            .then(-1)
            .otherwise(
                pl.col("structure").replace_strict(
                    folds, default=-1, return_dtype=pl.Int64
                )
            ),
        )
    else:
        molecules = molecules.with_columns(
            structure=-1 - pl.col("index").cast(pl.Int64),
            library=pl.lit(source),
            held_out=pl.lit(True),
            fold=pl.lit(-1, dtype=pl.Int64),
            truth_coconut=pl.lit(False),
        )
        if source == "visible":
            molecules = molecules.with_columns(
                pl.lit("class 1").alias("class"),
                novel=pl.lit(False),
                documented=pl.lit(True),
            )
    molecules = molecules.with_columns(
        row=OFFSETS[source] + pl.col("index").cast(pl.Int64),
        source=pl.lit(source),
        molecule=pl.col("molecule_id"),
        eligible=pl.lit(True),
    )
    tables = pl.read_parquet(folder / "tables.parquet")
    return tables.join(
        molecules.select(
            *(name for name in ROW_COLUMNS if name != "molecule"),
            "molecule_id",
            pl.col("molecule_id").alias("molecule"),
        ),
        on="molecule_id",
    ).drop("molecule_id")


def all_rows(work: Path, light: bool = False) -> pl.DataFrame:
    columns = [*ROW_COLUMNS, "key", "truth"]
    if not light:
        columns += ["smiles", *FEATURES]
    parts = [validation_rows().select(columns)]
    for source in SOURCES:
        found = mined_rows(work, source)
        if found is not None:
            parts.append(
                found.with_columns(pl.col("structure").cast(pl.Int64)).select(columns)
            )
    frame = pl.concat(parts, how="vertical_relaxed").sort("row", maintain_order=True)
    if EXCLUDE:
        keys = pl.read_parquet(BUNDLE / "structures.parquet", columns=["metric_key"])[
            "metric_key"
        ]
        wanted = set(pl.read_parquet(EXCLUDE)["metric_key"])
        dropped = [index for index, key in enumerate(keys) if key in wanted]
        frame = frame.filter(~pl.col("structure").is_in(dropped))
    return frame


def per_row(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.group_by("row", maintain_order=True).agg(
        pl.col("class", "novel", "documented", "source").first(),
        pl.col("truth_coconut").first().alias("coconut"),
    )


def class_weights(rows: pl.DataFrame, coconut_share: float | None) -> np.ndarray:
    classes = np.array([CLASSES.index(name) for name in rows["class"]])
    board = (
        rows["novel"] & ((rows["class"] != "class 2") | ~rows["documented"])
    ).to_numpy()
    emphasis = np.where(board, BOARD_WEIGHT, 1.0)
    groups = classes.copy()
    shares = np.array(CLASS_PRIOR, dtype=np.float64)
    if coconut_share is not None:
        second = classes == CLASSES.index("class 2")
        groups = np.where(second & ~rows["coconut"].to_numpy(), len(CLASSES), classes)
        shares = np.append(shares, shares[1] * (1 - coconut_share))
        shares[1] *= coconut_share
    totals = np.bincount(groups, weights=emphasis, minlength=len(shares))
    present = totals > 0
    shares = np.where(present, shares, 0.0)
    shares = shares / shares.sum()
    return shares[groups] * len(groups) * emphasis / totals[groups]


def fitted(frame: pl.DataFrame, names: list[str], fitter, weights: np.ndarray):
    inputs = frame.select(names).to_numpy().astype(np.float64)
    mean, scale = standardise(inputs)
    network = fitter(
        (inputs - mean) / scale,
        frame["row"].to_numpy(),
        frame["truth"].to_numpy().astype(np.float64),
        weights,
    )
    return mean, scale, network


def gated_fit(frame: pl.DataFrame, coconut_share: float | None) -> CandidateScorer:
    weights = class_weights(per_row(frame), coconut_share)
    mean, scale, linear = fitted(frame, MATCHED_NAMES, fit, weights)
    open_mean, open_scale, network = fitted(frame, list(FEATURES), fit_mlp, weights)
    return CandidateScorer.from_values(
        scorer_values(mean, scale, linear, open_mean, open_scale, network)
    )


def scorer_values(mean, scale, linear, open_mean, open_scale, network) -> dict:
    return {
        "features": list(FEATURES),
        "gate": GATE,
        "class_prior": list(CLASS_PRIOR),
        "matched": {
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "weights": linear.weight.detach()[0].tolist(),
        },
        "open": {
            "mean": open_mean.tolist(),
            "scale": open_scale.tolist(),
            "weights": network.linear.weight.detach()[0].tolist(),
            "hidden_weight": network.hidden[0].weight.detach().tolist(),
            "hidden_bias": network.hidden[0].bias.detach().tolist(),
            "output_weight": network.hidden[2].weight.detach()[0].tolist(),
        },
    }


def gated_scores(scorer: CandidateScorer, frame: pl.DataFrame) -> np.ndarray:
    features = frame.select(FEATURES).to_numpy().astype(np.float64)
    matched = scorer.matched.scores(
        features[:, [FEATURES.index(n) for n in MATCHED_NAMES]]
    )
    opened = scorer.open.scores(features)
    return np.where(frame["spectral_top"].to_numpy() >= GATE, matched, opened)


def arm_scores(
    frame: pl.DataFrame, training: pl.Expr, coconut_share: float | None
) -> tuple[np.ndarray, dict]:
    scores = np.full(frame.height, np.nan)
    train = frame.select(training).to_series().to_numpy()
    folds = frame["fold"].to_numpy()
    for fold in range(FOLDS):
        part = train & (folds != fold)
        scorer = gated_fit(frame.filter(pl.Series(part)), coconut_share)
        held = train & (folds == fold)
        scores[held] = gated_scores(scorer, frame.filter(pl.Series(held)))
        print(f"fold {fold} done", flush=True)
    full = gated_fit(frame.filter(pl.Series(train)), coconut_share)
    rest = ~train
    scores[rest] = gated_scores(full, frame.filter(pl.Series(rest)))
    return scores, full


def reciprocal(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    return (
        frame.with_columns(
            place=pl.col(column).rank("ordinal", descending=True).over("row")
        )
        .group_by("row")
        .agg(
            pl.when(pl.col("truth") & (pl.col("place") <= GUESSES))
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .max()
            .alias(column)
        )
    )


def report(rows: pl.DataFrame, arms: list[str]) -> dict:
    found = {}
    validation = rows.filter(pl.col("source") == "validation", pl.col("eligible"))
    table = split.means(validation, arms)
    for arm in arms:
        summary = rerank.summary(validation.rename({arm: "reciprocal"}), "reciprocal")
        found[arm] = {
            "validation board-like": summary["board_like"],
            "validation weighted": summary["weighted"],
            "validation COCONUT metric": split.metrics(table, arm)[
                "new weights, class 2 novel undocumented COCONUT"
            ],
            "validation groups": {name: values[arm] for name, values in table.items()},
        }
        for source in SOURCES:
            part = rows.filter(pl.col("source") == source, pl.col("held_out"))
            if not part.height:
                continue
            groups = {
                "all": pl.lit(True),
                "class 2": pl.col("class") == "class 2",
                "class 3": pl.col("class") == "class 3",
                "class 2 novel": (pl.col("class") == "class 2") & pl.col("novel"),
                "class 2 novel undocumented": (pl.col("class") == "class 2")
                & pl.col("novel")
                & ~pl.col("documented"),
                **(
                    {"open regime with GLACIER adducts": pl.col("in_union")}
                    if "in_union" in part.columns
                    else {}
                ),
            }
            found[arm][f"{source} held out"] = {
                name: {
                    "rows": part.filter(mask).height,
                    "mrr": part.filter(mask)[arm].mean(),
                }
                for name, mask in groups.items()
                if part.filter(mask).height
            }
    return found


def scorer_stage(cli: RefitCLI) -> None:
    frame = all_rows(cli.work)
    print(
        frame.group_by("source").agg(pl.col("row").n_unique(), pl.len()).sort("source"),
        flush=True,
    )
    old = CandidateScorer.load(BASE_SCORER)
    frame = frame.with_columns(old=pl.Series(gated_scores(old, frame)))
    validation = pl.col("source") == "validation"
    mined = (pl.col("source") == "mined") & ~pl.col("held_out")
    arms = {
        "pooled": (None, validation | mined),
        "new": (COCONUT_SHARE, validation | mined),
        "reweighted": (COCONUT_SHARE, validation),
    }
    arms = {arm: value for arm, value in arms.items() if arm in ARMS}
    path = cli.work / "scores.parquet"
    if path.exists():
        known = pl.read_parquet(path).select("row", "key", *arms)
        frame = frame.join(known, on=["row", "key"], how="left")
        fresh = frame["new"].is_null()
        part = frame.filter(fresh)
        print(f"rescoring {part['row'].n_unique()} new rows", flush=True)
        for arm in arms:
            scorer = CandidateScorer.load(cli.work / f"scorer-{arm}.json")
            values = frame[arm].to_numpy().copy()
            values[fresh.to_numpy()] = gated_scores(scorer, part)
            frame = frame.with_columns(pl.Series(arm, values))
    else:
        for arm, (share, training) in arms.items():
            scores, scorer = arm_scores(frame, training, share)
            frame = frame.with_columns(pl.Series(arm, scores))
            values = scorer_values_of(scorer)
            (cli.work / f"scorer-{arm}.json").write_text(
                json.dumps(values, indent=2) + "\n"
            )
    frame.select("row", "key", "old", *arms, "spectral_top").write_parquet(path)
    names = ["old", *arms]
    rows = per_row_flags(frame)
    for name in names:
        rows = rows.join(reciprocal(frame, name), on="row")
    rows.write_parquet(cli.work / "scorer-rows.parquet")
    found = report(rows, names)
    (cli.work / "scorer-report.json").write_text(json.dumps(found, indent=1) + "\n")
    for name in names:
        print(
            name,
            json.dumps(
                {k: v for k, v in found[name].items() if k != "validation groups"}
            ),
            flush=True,
        )


def per_row_flags(frame: pl.DataFrame) -> pl.DataFrame:
    return (
        frame.group_by("row", maintain_order=True)
        .agg(pl.col(*(name for name in ROW_COLUMNS if name != "row")).first())
        .rename({"truth_coconut": "coconut"})
    )


def scorer_values_of(scorer: CandidateScorer) -> dict:
    matched, opened = scorer.matched, scorer.open
    return {
        "features": list(FEATURES),
        "gate": GATE,
        "class_prior": list(CLASS_PRIOR),
        "matched": {
            "mean": matched.mean.tolist(),
            "scale": matched.scale.tolist(),
            "weights": matched.weights.tolist(),
        },
        "open": {
            "mean": opened.mean.tolist(),
            "scale": opened.scale.tolist(),
            "weights": opened.weights.tolist(),
            "hidden_weight": opened.hidden_weight.tolist(),
            "hidden_bias": opened.hidden_bias.tolist(),
            "output_weight": opened.output_weight.tolist(),
        },
    }


ARMS = tuple(os.environ.get("REFIT_ARMS", "old,reweighted,new").split(","))
SHIPPED = os.environ.get("REFIT_SHIPPED")
TOPOLOGY = os.environ.get("REFIT_TOPOLOGY")
TOPOLOGY_WEIGHTS = [
    float(value)
    for value in os.environ.get("REFIT_TOPOLOGY_WEIGHTS", "").split(",")
    if value
]
STAT_KEYS = ["structure", "library", "smiles", "adduct", "spectra", *STATISTICS]
UNION_NAMES = (
    "score",
    "unscored",
    "prior",
    *STATISTICS,
    *MIST_NAMES,
    *DATABASE_NAMES,
)


def validation_texts(config) -> dict[str, str]:
    found = {}
    rows = pl.read_parquet(JOINT / "tables-64" / "rows.parquet")
    for keys, texts in zip(rows["novo_keys"], rows["novo_smiles"], strict=True):
        found.update(zip(keys, texts, strict=True))
    for frame in (
        pl.read_parquet(
            JOINT / "v4-64" / "rerank" / "shortlist.parquet", columns=["key", "smiles"]
        ),
        pl.read_parquet(
            JOINT / "v4-64" / "wide" / "members-2000.parquet", columns=["key", "smiles"]
        ),
        pl.read_parquet(
            config.structures_dir / "structures.parquet",
            columns=["metric_key", "smiles"],
        ).rename({"metric_key": "key"}),
    ):
        found.update(zip(*frame.drop_nulls().unique("key").get_columns(), strict=True))
    return found


def missing_texts(config, keys: set[str]) -> dict[str, str]:
    rows = pl.read_parquet(
        JOINT / "tables-64" / "rows.parquet", columns=["fingerprint_keys"]
    )
    ids = sorted(
        {
            int(key[4:])
            for item in rows["fingerprint_keys"].to_list()
            for key in item
            if key.startswith("pool")
        }
    )
    names = rerank.pool_names(config, ids)
    return {
        name: text for text, name in names.values() if name in keys and text is not None
    }


def seeded_statistics() -> dict[tuple[str, str], np.ndarray]:
    parts = [
        pl.read_parquet(JOINT / "v4-64" / "rerank" / "candidates.parquet").select(
            STAT_KEYS
        ),
        *(
            pl.read_parquet(path).select(STAT_KEYS)
            for path in sorted(
                (JOINT / "v4-64" / "wide" / "statistics-2000").glob("shard-*.parquet")
            )
        ),
        *(
            pl.read_parquet(path).select(STAT_KEYS)
            for path in sorted((JOINT / "v4-64" / "glacier").glob("*.parquet"))
        ),
    ]
    frame = (
        pl.concat(parts, how="vertical_relaxed")
        .unique(["structure", "library", "smiles", "adduct"])
        .filter(pl.col("adduct").is_in(list(GLACIER_ADDUCTS)))
        .group_by("structure", "library", "smiles")
        .agg(
            ((pl.col(name) * pl.col("spectra")).sum() / pl.col("spectra").sum()).alias(
                name
            )
            for name in STATISTICS
        )
        .with_columns(molecule=pl.format("v{}-{}", "structure", "library"))
    )
    values = frame.select(STATISTICS).to_numpy()
    return {
        (molecule, text): values[index]
        for index, (molecule, text) in enumerate(
            frame.select("molecule", "smiles").iter_rows()
        )
    }


def molecule_queries(cli: RefitCLI, config, molecules: dict[str, list[str]]) -> dict:
    found = {}
    if molecules.get("validation"):
        _, queries = rerank.molecules(
            SimpleNamespace(output=JOINT / "v4-64" / "rerank", adducts=GLACIER_ADDUCTS),
            config,
        )
        for (structure, library), items in queries.items():
            found[f"v{structure}-{library}"] = items
    folders = {
        "mined": cli.work / "queries",
        "e180": Path("data/prepared/e180-replay"),
        "visible": cli.work / "visible-queries",
    }
    bundle = load_config(BUNDLE / "config.yaml")
    for source, names in molecules.items():
        if source == "validation" or not names:
            continue
        for name, items in zip(
            names,
            measured_queries(folders[source], names, bundle, GLACIER_ADDUCTS),
            strict=True,
        ):
            found[name] = items
    return found


def mist_inputs(
    cli: RefitCLI, config, molecules: dict[str, list[str]]
) -> tuple[dict, dict]:
    spectra, probabilities = {}, {}
    if molecules.get("validation"):
        wanted = set()
        for name in molecules["validation"]:
            structure, library = name[1:].split("-", 1)
            wanted.add((int(structure), library))
        for (structure, library), items in bet4.mist_spectra(config, wanted).items():
            spectra[f"v{structure}-{library}"] = items
        saved = dict(np.load(JOINT / "v4-64" / "bet4" / "encoder.npz"))
        for index, (structure, library) in enumerate(
            zip(saved["structures"], saved["libraries"], strict=True)
        ):
            probabilities[f"v{int(structure)}-{library}"] = saved["probabilities"][
                index
            ]
    folders = {
        "mined": cli.work / "queries",
        "e180": Path("data/prepared/e180-replay"),
        "visible": cli.work / "visible-queries",
    }
    bundle = load_config(BUNDLE / "config.yaml")
    settings = json.loads((GLACIER / "rerank.json").read_text())
    for source, names in molecules.items():
        if source == "validation" or not names:
            continue
        for name, items in zip(
            names,
            measured_spectra(
                folders[source],
                names,
                bundle,
                tuple(settings["mist_adducts"]),
                settings["mist_spectra"],
            ),
            strict=True,
        ):
            spectra[name] = items
        saved = dict(np.load(cli.work / source / "encoder.npz"))
        for index, name in enumerate(saved["molecule_ids"]):
            probabilities[str(name)] = saved["probabilities"][index]
    return spectra, probabilities


class Statistics:
    def __init__(self, cli: RefitCLI, queries: dict, seeds: dict):
        self.cli = cli
        self.queries = queries
        self.values = seeds
        settings = json.loads((GLACIER / "rerank.json").read_text())
        self.energies = tuple(settings["energies"])
        self.batch = settings["batch"]
        self.device = torch.device(cli.device)
        self.model = ConditionedGlacier.load(GLACIER / "glacier.pt", self.device)
        self.computed = []
        path = cli.work / "glacier-computed.parquet"
        if path.exists():
            saved = pl.read_parquet(path)
            self.computed = list(saved.iter_rows())
            values = saved.select(STATISTICS).to_numpy()
            for index, (name, text) in enumerate(
                saved.select("molecule", "smiles").iter_rows()
            ):
                self.values[(name, text)] = values[index]

    def fill(self, needed: list[tuple[str, str]], label: str) -> None:
        missing = sorted(
            {
                item
                for item in needed
                if item not in self.values and self.queries.get(item[0])
            }
        )
        texts = canonical_map(sorted({text for _, text in missing}), self.cli.workers)
        pairs = sum(
            len({(q[3], q[4]) for q in self.queries[name]}) for name, _ in missing
        )
        print(
            f"{label}: {len(set(needed))} needed, {len(missing)} missing, {pairs} structure-condition pairs",
            flush=True,
        )
        shard, size = [], 0
        shards = []
        for item in missing:
            shard.append(item)
            size += len({(q[3], q[4]) for q in self.queries[item[0]]})
            if size >= self.cli.shard:
                shards.append(shard)
                shard, size = [], 0
        if shard:
            shards.append(shard)
        grid = np.array(self.energies)
        for part in tqdm(shards, desc=f"{label} shards"):
            requests = [
                (texts[text], query[3], query[4])
                for name, text in part
                if texts[text] is not None
                for query in self.queries[name]
            ]
            predictions = predicted_spectra(
                self.model,
                requests,
                self.energies,
                self.batch,
                self.device,
                self.cli.workers,
                progress=True,
            )
            for name, text in part:
                value = (
                    candidate_statistics(
                        self.queries[name], predictions, texts[text], grid
                    )
                    if texts[text] is not None
                    else np.array(EMPTY)
                )
                self.values[(name, text)] = value
                self.computed.append((name, text, *value.tolist()))
            del predictions
        if self.computed:
            pl.DataFrame(
                self.computed, schema=["molecule", "smiles", *STATISTICS], orient="row"
            ).write_parquet(self.cli.work / "glacier-computed.parquet")

    def get(self, name: str, text: str) -> np.ndarray:
        return self.values.get((name, text), np.array(EMPTY))


class Members:
    def __init__(self, cli: RefitCLI):
        settings = json.loads((GLACIER / "rerank.json").read_text())
        config = load_config(BUNDLE / "config.yaml")
        self.pool = FormulaPool.load(
            BUNDLE,
            GLACIER,
            Path("data/prepared/pretraining-v1.1-da70167cce11"),
            Path("data/prepared/retrieval-v1-62af54aa18f0"),
            config.fingerprint.bits,
            settings["cap"],
        )
        self.cache = {
            int(formula): list(
                zip(
                    part["smiles"].to_list(),
                    part["key"].to_list(),
                    part["prior"].to_list(),
                    strict=True,
                )
            )
            for (formula,), part in pl.read_parquet(
                JOINT / "v4-64" / "wide" / "members-2000.parquet"
            )
            .filter(pl.col("key").is_not_null(), pl.col("smiles").is_not_null())
            .sort("formula", "order")
            .group_by("formula", maintain_order=True)
        }
        self.workers = cli.workers
        self.known = {}
        path = cli.work / NAME_CACHE
        if path.exists():
            saved = pl.read_parquet(path)
            self.known = {
                ident: (text, key)
                for ident, text, key in saved.select("id", "smiles", "key").iter_rows()
            }

    def ranked(self, formulas: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        pool = self.pool
        ids = np.flatnonzero(np.isin(pool.keys, formulas))
        keys = pool.keys[ids]
        labelled = ids < pool.labelled
        pooled = ids - pool.labelled
        inside = ~labelled & (pooled < pool.size)
        raw = np.zeros((len(ids), 4))
        raw[labelled] = raw_priors(pool.bundle, ids[labelled])
        raw[inside] = raw_priors(pool.retrieval_dir / POOL_PRIORS, pooled[inside])
        outside = ~labelled & ~inside
        raw[outside] = raw_priors(
            pool.retrieval_dir / ROWS, pooled[outside] - pool.size
        )
        prior = pool.prior(prior_features(raw))
        order = np.lexsort((np.arange(len(ids)), -prior, keys))
        starts = np.searchsorted(keys[order], keys[order], side="left")
        order = order[np.arange(len(order)) - starts < pool.cap]
        found = {}
        for formula in np.unique(keys[order]).tolist():
            chosen = order[keys[order] == formula]
            found[int(formula)] = (ids[chosen], prior[chosen])
        return found

    def names(self, ids: np.ndarray) -> list[tuple[str | None, str | None]]:
        unknown = np.array(
            [ident for ident in ids.tolist() if ident not in self.known], dtype=np.int64
        )
        print(f"names: {len(ids)} asked, {len(unknown)} to decode", flush=True)
        self.known |= dict(zip(unknown.tolist(), self.decoded(unknown), strict=True))
        return [self.known[ident] for ident in ids.tolist()]

    def save(self, path: Path) -> None:
        pl.DataFrame(
            [(ident, *pair) for ident, pair in self.known.items()],
            schema={"id": pl.Int64, "smiles": pl.String, "key": pl.String},
            orient="row",
        ).write_parquet(path)

    def decoded(self, ids: np.ndarray) -> list[tuple[str | None, str | None]]:
        pool = self.pool
        found = [(None, None)] * len(ids)
        labelled = ids < pool.labelled
        pooled = ids - pool.labelled
        inside = ~labelled & (pooled < pool.size)
        outside = ~labelled & ~inside
        if labelled.any():
            frame = pl.read_parquet(
                BUNDLE / "structures.parquet", columns=["smiles", "metric_key"]
            )[ids[labelled].tolist()]
            for place, pair in zip(
                np.flatnonzero(labelled), frame.iter_rows(), strict=True
            ):
                found[place] = pair
        if inside.any():
            retrieval.DECODE_WORKERS = self.workers
            graphs = CompactGraphs(pool.pool_dir, pool.bits)
            for place, pair in zip(
                np.flatnonzero(inside), graph_names(graphs, pooled[inside]), strict=True
            ):
                found[place] = pair
        if outside.any():
            frame = pl.read_parquet(
                pool.retrieval_dir / ROWS / "structures.parquet",
                columns=["smiles", "metric_key"],
            )[(pooled[outside] - pool.size).tolist()]
            for place, pair in zip(
                np.flatnonzero(outside), frame.iter_rows(), strict=True
            ):
                found[place] = pair
        return found


def sampled_members(ids, truth: int, row: int, formula: int, size: int):
    own = np.flatnonzero(ids == truth)
    others = np.flatnonzero(ids != truth)
    generator = np.random.default_rng([SEED, row, formula])
    take = (
        generator.choice(others, min(size, len(others)), replace=False)
        if len(others)
        else others
    )
    return (
        np.sort(np.concatenate([own, take])),
        np.log(max(len(others), 1) / max(len(take), 1)),
    )


def head_frame(frame: pl.DataFrame, arm: str) -> pl.DataFrame:
    return (
        frame.with_columns(
            place=pl.col(arm).rank("ordinal", descending=True).over("row")
        )
        .filter(pl.col("place") <= GUESSES)
        .sort("row", "place")
    )


def leaders(
    head: pl.DataFrame, arm: str, statistics: Statistics, weights: dict
) -> pl.DataFrame:
    values = np.stack(
        [
            statistics.get(name, text)
            for name, text in head.select("molecule", "smiles").iter_rows()
        ]
    )
    fused = weights["score"] * head[arm].to_numpy() + values @ np.array(
        [weights[name] for name in STATISTICS]
    )
    head = head.with_columns(
        fused=pl.Series(fused),
        **{name: pl.Series(values[:, index]) for index, name in enumerate(STATISTICS)},
    )
    top = (
        head.sort("row", pl.col("fused"), descending=[False, True], maintain_order=True)
        .group_by("row", maintain_order=True)
        .agg(pl.col("smiles").first().alias("leader"))
    )
    return head, top.with_columns(
        formula=pl.col("leader").map_elements(smiles_key, return_dtype=pl.Int64)
    )


def opened_heads(cli: RefitCLI, config):
    frame = all_rows(cli.work).join(
        pl.read_parquet(cli.work / "scores.parquet").select("row", "key", *ARMS),
        on=["row", "key"],
    )
    if cli.limit is not None:
        kept = (
            frame.select("row", "source")
            .unique()
            .sort("row")
            .group_by("source")
            .head(cli.limit)
        )
        frame = frame.join(kept.select("row"), on="row")
    texts = validation_texts(config)
    frame = frame.with_columns(
        smiles=pl.when(pl.col("source") == "validation")
        .then(pl.col("key").replace_strict(texts, default=None, return_dtype=pl.String))
        .otherwise(pl.col("smiles"))
    )
    settings = json.loads((GLACIER / "rerank.json").read_text())
    opened = frame.filter(pl.col("spectral_top") < settings["gate"], pl.col("eligible"))
    heads = {arm: head_frame(opened, arm) for arm in ARMS}
    unknown = {
        key
        for arm in ARMS
        for key in heads[arm].filter(pl.col("smiles").is_null())["key"].to_list()
    }
    path = cli.work / HEAD_TEXTS
    cached = dict(pl.read_parquet(path).iter_rows()) if path.exists() else {}
    texts |= cached
    unknown -= set(cached)
    if unknown:
        extra = missing_texts(config, unknown)
        pl.DataFrame(
            list((cached | extra).items()),
            schema={"key": pl.String, "smiles": pl.String},
            orient="row",
        ).write_parquet(path)
        print(
            f"head keys without SMILES {len(unknown)}, recovered {len(extra)}",
            flush=True,
        )
        texts |= extra
    for arm in ARMS:
        heads[arm] = (
            heads[arm]
            .with_columns(
                smiles=pl.col("smiles").fill_null(
                    pl.col("key").replace_strict(
                        texts, default=None, return_dtype=pl.String
                    )
                )
            )
            .filter(pl.col("smiles").is_not_null())
        )
    return frame, opened, heads, settings


def union_features_stage(cli: RefitCLI) -> None:
    config = load_config(
        Path("outputs/kaggle/joint-list-refits/dataset/inputs/config.yaml")
    )
    frame, opened, heads, settings = opened_heads(cli, config)
    molecules = {
        source: opened.filter(pl.col("source") == source)["molecule"]
        .unique()
        .sort()
        .to_list()
        for source in ("validation", *SOURCES)
    }
    queries = molecule_queries(cli, config, molecules)
    statistics = Statistics(cli, queries, seeded_statistics())
    statistics.fill(
        [
            pair
            for arm in ARMS
            for pair in heads[arm].select("molecule", "smiles").iter_rows()
        ],
        "head",
    )
    members = Members(cli)
    weights = settings["weights"]
    plans = {}
    for arm in ARMS:
        head, top = leaders(heads[arm], arm, statistics, weights)
        listed = (
            head.group_by("row")
            .agg(pl.col("molecule").first())
            .filter(
                pl.col("molecule").map_elements(
                    lambda name: bool(queries.get(name)), return_dtype=pl.Boolean
                )
            )
        )
        top = top.join(listed.select("row"), on="row")
        head.write_parquet(cli.work / f"head-{arm}.parquet")
        top.write_parquet(cli.work / f"leaders-{arm}.parquet")
        plans[arm] = (head, top)
    formulas = np.unique(
        np.concatenate(
            [
                top.filter(pl.col("formula") >= 0)["formula"].to_numpy()
                for _, top in plans.values()
            ]
        )
    )
    fresh = np.array(
        [formula for formula in formulas.tolist() if formula not in members.cache],
        dtype=np.int64,
    )
    ranked = members.ranked(fresh) if len(fresh) else {}
    print(f"formulas {len(formulas)}, outside the cache {len(fresh)}", flush=True)
    row_info = frame.group_by("row", maintain_order=True).agg(
        pl.col("source", "class", "held_out", "molecule", "structure").first(),
        pl.col("key").filter(pl.col("truth")).first().alias("answer"),
    )
    info = {row: rest for row, *rest in row_info.iter_rows()}
    keys_of = pl.read_parquet(BUNDLE / "structures.parquet", columns=["metric_key"])[
        "metric_key"
    ].to_list()
    labelled_place = {key: index for index, key in enumerate(keys_of)}
    needed_ids, requests = set(), []
    for arm, (head, top) in plans.items():
        listed = head.group_by("row").agg(pl.col("key"))
        listed = dict(
            zip(listed["row"].to_list(), listed["key"].to_list(), strict=True)
        )
        for row, formula in top.select("row", "formula").iter_rows():
            if formula < 0 or formula in members.cache:
                continue
            ids, priors = ranked.get(formula, (np.zeros(0, np.int64), np.zeros(0)))
            source, _, held, _, _, answer = info[row]
            if source == "mined" and not held:
                chosen, offset = sampled_members(
                    ids, labelled_place.get(answer, -1), row, formula, cli.sampled
                )
            else:
                chosen = np.arange(len(ids))
                offset = 0.0
            needed_ids.update(ids[chosen].tolist())
            requests.append((arm, row, formula, ids[chosen], priors[chosen], offset))
    ordered = np.array(sorted(needed_ids), dtype=np.int64)
    print(f"member structures to name {len(ordered)}", flush=True)
    named = dict(zip(ordered.tolist(), members.names(ordered), strict=True))
    unions = {arm: [] for arm in ARMS}
    for arm, (head, top) in plans.items():
        head_rows = {
            row: part for (row,), part in head.group_by("row", maintain_order=True)
        }
        tables = frame.filter(pl.col("row").is_in(top["row"].implode())).select(
            "row", "key", arm
        )
        table_scores = {(row, key): value for row, key, value in tables.iter_rows()}
        extras = {}
        for item in requests:
            if item[0] == arm:
                _, row, formula, ids, priors, offset = item
                extras[row] = [
                    (*named[int(i)], float(p), offset)
                    for i, p in zip(ids.tolist(), priors.tolist(), strict=True)
                ]
        for row, formula in top.select("row", "formula").iter_rows():
            part = head_rows[row]
            _, name_class, _, molecule, _, answer = info[row]
            if formula < 0:
                continue
            if formula in members.cache:
                extra = [
                    (text, key, prior, 0.0)
                    for text, key, prior in members.cache[formula]
                ]
            else:
                extra = extras.get(row, [])
            keys = part["key"].to_list()
            seen = set(keys)
            entries = []
            for text, key, prior, offset in extra:
                if text is None or key is None or key in seen:
                    continue
                if name_class == "class 3" and key == answer:
                    continue
                seen.add(key)
                entries.append((text, key, prior, offset))
            head_priors = members.pool.prior(part.select(PRIOR_TERMS).to_numpy())
            scores = np.concatenate(
                [
                    part[arm].to_numpy(),
                    [table_scores.get((row, key), np.nan) for _, key, _, _ in entries],
                ]
            )
            unscored = np.isnan(scores)
            scores[unscored] = scores[~unscored].min()
            unions[arm].append(
                pl.DataFrame(
                    {
                        "row": row,
                        "molecule": molecule,
                        "key": [*keys, *(key for _, key, _, _ in entries)],
                        "smiles": [
                            *part["smiles"].to_list(),
                            *(text for text, _, _, _ in entries),
                        ],
                        "head": [True] * len(keys) + [False] * len(entries),
                        "score": scores,
                        "unscored": unscored.astype(np.float64),
                        "prior": np.concatenate(
                            [head_priors, [prior for _, _, prior, _ in entries]]
                        ),
                        "offset": [0.0] * len(keys)
                        + [offset for _, _, _, offset in entries],
                    }
                )
            )
    union = {arm: pl.concat(parts) for arm, parts in unions.items()}
    statistics.fill(
        [
            pair
            for arm in ARMS
            for pair in union[arm]
            .filter(~pl.col("head"))
            .select("molecule", "smiles")
            .iter_rows()
        ],
        "union",
    )
    spectra, probabilities = mist_inputs(cli, config, molecules)
    mist = MistFeatures.load(GLACIER, settings["mist_batch"], torch.device(cli.device))
    databases = DatabaseMembers.load(GLACIER / "members.parquet")
    for arm in ARMS:
        frame_arm = union[arm]
        values = np.stack(
            [
                statistics.get(name, text)
                for name, text in frame_arm.select("molecule", "smiles").iter_rows()
            ]
        )
        grouped = frame_arm.group_by("molecule", maintain_order=True).agg(
            pl.col("smiles").unique()
        )
        names = grouped["molecule"].to_list()
        found = mist.features(
            [probabilities.get(name, np.zeros(4096, np.float32)) for name in names],
            [spectra.get(name, []) for name in names],
            grouped["smiles"].to_list(),
            cli.workers,
        )
        close = {
            (name, text): value
            for name, smiles, values_ in zip(
                names, grouped["smiles"].to_list(), found, strict=True
            )
            for text, value in zip(smiles, values_, strict=True)
        }
        cosines = np.stack(
            [
                close[(name, text)]
                for name, text in frame_arm.select("molecule", "smiles").iter_rows()
            ]
        )
        members_columns = databases.columns(frame_arm["key"].to_list())
        frame_arm = frame_arm.with_columns(
            **{
                name: pl.Series(values[:, index])
                for index, name in enumerate(STATISTICS)
            },
            **{
                name: pl.Series(cosines[:, index])
                for index, name in enumerate(MIST_NAMES)
            },
            **{
                name: pl.Series(members_columns[:, index])
                for index, name in enumerate(DATABASE_NAMES)
            },
        )
        frame_arm.write_parquet(cli.work / f"union-{arm}.parquet")
        print(
            f"union {arm}: {frame_arm['row'].n_unique()} rows, {frame_arm.height} candidates",
            flush=True,
        )


PENALTY = 1e-3
RESAMPLES = 1000


def union_weights_of(rows: pl.DataFrame, coconut_share: float | None) -> np.ndarray:
    board = (
        rows["novel"] & ((rows["class"] != "class 2") | ~rows["documented"])
    ).to_numpy()
    emphasis = np.where(board, BOARD_WEIGHT, 1.0)
    if coconut_share is None:
        return emphasis
    classes = rows["class"].to_numpy()
    validation = (rows["source"] == "validation").to_numpy()
    second = classes == "class 2"
    coconut = rows["coconut"].to_numpy()
    total = emphasis[second & validation].sum()
    found = emphasis.copy()
    for flag, share in ((True, coconut_share), (False, 1 - coconut_share)):
        group = second & (coconut == flag)
        found[group] = (
            emphasis[group] * share * total / max(emphasis[group].sum(), 1e-12)
        )
    return found


def union_fit(frame: pl.DataFrame, rows: pl.DataFrame, coconut_share) -> dict:
    usable = frame.filter(pl.col("truth").any().over("row")).sort(
        "row", maintain_order=True
    )
    order = (
        usable.group_by("row", maintain_order=True)
        .agg()
        .join(rows, on="row", how="left")
    )
    names = list(UNION_NAMES)
    inputs = usable.select(names).to_numpy().astype(np.float64)
    scale = inputs.std(axis=0) + 1e-9
    features = torch.from_numpy(inputs / scale)
    offsets = torch.from_numpy(usable["offset"].to_numpy().astype(np.float64))
    groups = torch.from_numpy(
        np.unique(usable["row"].to_numpy(), return_inverse=True)[1]
    ).long()
    count = int(groups.max()) + 1
    truth = torch.from_numpy(usable["truth"].to_numpy())
    weight = torch.from_numpy(union_weights_of(order, coconut_share))
    coefficients = torch.zeros(len(names), dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS(
        [coefficients], max_iter=500, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        scores = features @ coefficients + offsets
        peaks = torch.full((count,), -1e9, dtype=torch.float64).scatter_reduce(
            0, groups, scores.detach(), "amax"
        )
        totals = torch.zeros(count, dtype=torch.float64).index_add(
            0, groups, (scores - peaks[groups]).exp()
        )
        picked = torch.zeros(count, dtype=torch.float64).index_add(
            0, groups, torch.where(truth, scores - offsets, 0.0)
        )
        loss = ((totals.log() + peaks - picked) * weight).sum() / weight.sum()
        loss = loss + PENALTY * (coefficients**2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return dict(
        zip(names, (coefficients.detach().numpy() / scale).tolist(), strict=True)
    )


def union_ranks(frame: pl.DataFrame, weights: dict) -> pl.DataFrame:
    value = sum(
        (weight * pl.col(name) for name, weight in weights.items()), pl.lit(0.0)
    )
    return (
        frame.with_columns(value=value)
        .with_columns(
            place=pl.col("value").rank("ordinal", descending=True).over("row")
        )
        .group_by("row")
        .agg(
            pl.when(pl.col("truth") & (pl.col("place") <= GUESSES))
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .max()
            .alias("reciprocal")
        )
    )


def base_ranks(
    cli: RefitCLI, frame: pl.DataFrame, arm: str, weights: dict
) -> pl.DataFrame:
    scorer = reciprocal(frame, arm).rename({arm: "reciprocal"})
    head = pl.read_parquet(cli.work / f"head-{arm}.parquet")
    leaders = pl.read_parquet(cli.work / f"leaders-{arm}.parquet")
    fused = head.join(leaders.filter(pl.col("formula") < 0).select("row"), on="row")
    if fused.height:
        value = weights["score"] * pl.col(arm) + sum(
            (weights[name] * pl.col(name) for name in STATISTICS), pl.lit(0.0)
        )
        fused = (
            fused.with_columns(value=value)
            .with_columns(
                place=pl.col("value").rank("ordinal", descending=True).over("row")
            )
            .group_by("row")
            .agg(
                pl.when(pl.col("truth") & (pl.col("place") <= GUESSES))
                .then(1 / pl.col("place"))
                .otherwise(0.0)
                .max()
                .alias("reciprocal")
            )
        )
        scorer = pl.concat(
            [scorer.join(fused.select("row"), on="row", how="anti"), fused]
        )
    return scorer


def arm_ranks(
    cli, frame, rows, union, arm, share, mined, label
) -> tuple[pl.DataFrame, dict]:
    settings = json.loads((GLACIER / "rerank.json").read_text())
    base = base_ranks(cli, frame, arm, settings["weights"])
    folds = rows.select("row", "fold", "source", "held_out")
    union = union.join(folds, on="row")
    training = pl.col("source") == "validation"
    if mined:
        training = training | ((pl.col("source") == "mined") & ~pl.col("held_out"))
    fitting = union.filter(training)
    parts = []
    for fold in range(FOLDS):
        weights = union_fit(fitting.filter(pl.col("fold") != fold), rows, share)
        parts.append(union_ranks(union.filter(pl.col("fold") == fold), weights))
    full = union_fit(fitting, rows, share)
    parts.append(union_ranks(union.filter(pl.col("fold") < 0), full))
    ranked = pl.concat(parts)
    ranked = ranked.with_columns(pl.col("row").cast(pl.Int64))
    base = base.with_columns(pl.col("row").cast(pl.Int64))
    found = pl.concat([base.join(ranked.select("row"), on="row", how="anti"), ranked])
    return found.rename({"reciprocal": label}), full


def shipped_ranks(
    cli, frame, union, arm, label, topology: float = 0.0
) -> tuple[pl.DataFrame, dict]:
    settings = json.loads(Path(SHIPPED).read_text())
    base = base_ranks(cli, frame, arm, settings["weights"])
    weights = dict(settings["union_weights"])
    if topology:
        term = pl.read_parquet(TOPOLOGY).with_columns(pl.col("row").cast(pl.Int64))
        union = union.join(term, on=["row", "key"], how="left").with_columns(
            pl.col("topology_logp").fill_null(0.0)
        )
        weights["topology_logp"] = topology
    ranked = union_ranks(union, weights).with_columns(pl.col("row").cast(pl.Int64))
    base = base.with_columns(pl.col("row").cast(pl.Int64))
    found = pl.concat([base.join(ranked.select("row"), on="row", how="anti"), ranked])
    return found.rename({"reciprocal": label}), weights


def bootstrap(rows: pl.DataFrame, first: str, second: str) -> float:
    generator = np.random.default_rng(SEED)
    structures = rows["structure"].to_numpy()
    unique, owner = np.unique(structures, return_inverse=True)
    gap = (rows[second] - rows[first]).to_numpy()
    draws = []
    for _ in range(RESAMPLES):
        counts = np.bincount(
            generator.integers(0, len(unique), len(unique)), minlength=len(unique)
        )[owner]
        draws.append((gap * counts).sum() / max(counts.sum(), 1))
    return float(np.std(draws))


def true_keys(work: Path) -> pl.DataFrame:
    keys = pl.read_parquet(
        BUNDLE / "structures.parquet", columns=["metric_key"]
    ).with_row_index("structure")
    validation = (
        pl.read_parquet(
            JOINT / "tables-64" / "tables.parquet", columns=["row", "structure"]
        )
        .unique("row")
        .with_columns(pl.col("structure").cast(pl.UInt32))
        .join(keys, on="structure")
        .select(pl.col("row").cast(pl.Int64), answer=pl.col("metric_key"))
    )
    folders = {
        "mined": work / "queries",
        "e180": Path("data/prepared/e180-replay"),
        "visible": work / "visible-queries",
    }
    parts = [validation]
    for source, folder in folders.items():
        parts.append(
            pl.read_parquet(folder / "molecules.parquet", columns=["metric_key"])
            .with_row_index("index")
            .select(
                row=OFFSETS[source] + pl.col("index").cast(pl.Int64),
                answer=pl.col("metric_key"),
            )
        )
    return pl.concat(parts)


def fit_stage(cli: RefitCLI) -> None:
    frame = all_rows(cli.work, light=True).join(
        pl.read_parquet(cli.work / "scores.parquet").select("row", "key", *ARMS),
        on=["row", "key"],
    )
    rows = per_row_flags(frame)
    answers = true_keys(cli.work)

    def union_of(arm: str) -> pl.DataFrame:
        return (
            pl.read_parquet(
                cli.work / f"union-{arm}.parquet",
                columns=["row", "key", "head", "offset", *UNION_NAMES],
            )
            .with_columns(pl.col("row").cast(pl.Int64))
            .join(answers, on="row", how="left")
            .join(rows.select("row", "class"), on="row", how="left")
            .with_columns(truth=pl.col("key") == pl.col("answer").fill_null(""))
            .filter(
                ~((pl.col("class") == "class 3") & pl.col("truth") & ~pl.col("head"))
            )
            .drop("answer", "class", "head")
            .sort("row", maintain_order=True)
        )

    variants = {
        "old": ("old", None, False),
        "old scorer, reweighted union": ("old", COCONUT_SHARE, False),
        "reweighted": ("reweighted", COCONUT_SHARE, False),
        "reweighted, union with mined rows": ("reweighted", COCONUT_SHARE, True),
        "new": ("new", COCONUT_SHARE, True),
    }
    if SHIPPED:
        variants = (
            {"shipped": ("old", None, False)}
            | {
                f"shipped + topology {w}": ("old", None, False)
                for w in TOPOLOGY_WEIGHTS
            }
            | variants
        )
    weights = {}
    union_rows = None
    for arm in ARMS:
        union = union_of(arm)
        if union_rows is None:
            union_rows = union["row"].unique().implode()
        for label, (owner, share, mined) in variants.items():
            if owner != arm:
                continue
            ranked, weights[label] = (
                shipped_ranks(
                    cli,
                    frame,
                    union,
                    arm,
                    label,
                    TOPOLOGY_WEIGHTS[list(variants).index(label) - 1]
                    if label != "shipped"
                    else 0.0,
                )
                if label.startswith("shipped")
                else arm_ranks(cli, frame, rows, union, arm, share, mined, label)
            )
            rows = rows.join(ranked, on="row", how="left")
            print(label, "fitted", flush=True)
        del union
    labels = [label for label, (owner, _, _) in variants.items() if owner in ARMS]
    rows = rows.with_columns(in_union=pl.col("row").is_in(union_rows))
    rows.write_parquet(cli.work / "rows.parquet")
    found = report(rows, labels)
    validation = rows.filter(
        pl.col("source") == "validation", pl.col("eligible")
    ).with_columns(pl.col("structure"))
    held = rows.filter(pl.col("source") == "mined", pl.col("held_out"))
    for label in labels[1:]:
        sd = split.spread(validation, labels[0], label)
        found[label]["bootstrap sd of the gap to old"] = {
            "validation board-like": sd["old weights, board-like class 2"],
            "validation COCONUT metric": sd[
                "new weights, class 2 novel undocumented COCONUT"
            ],
            "mined held out": bootstrap(held, labels[0], label),
        }
    settings = json.loads((GLACIER / "rerank.json").read_text())
    for label in labels:
        found[label]["union weights, all rows"] = weights[label]
        arm = variants[label][0]
        folder = cli.work / "weights" / label.replace(", ", "-").replace(" ", "-")
        folder.mkdir(parents=True, exist_ok=True)
        source = (
            GLACIER / "scorer.json" if arm == "old" else cli.work / f"scorer-{arm}.json"
        )
        (folder / "scorer.json").write_text(source.read_text())
        (folder / "rerank.json").write_text(
            json.dumps(settings | {"union_weights": weights[label]}, indent=1) + "\n"
        )
    (cli.work / "report.json").write_text(json.dumps(found, indent=1) + "\n")
    for label in labels:
        print(
            label,
            json.dumps(
                {
                    k: v
                    for k, v in found[label].items()
                    if k not in ("validation groups", "union weights, all rows")
                }
            ),
            flush=True,
        )


def prefetch_stage(cli: RefitCLI) -> None:
    config = load_config(
        Path("outputs/kaggle/joint-list-refits/dataset/inputs/config.yaml")
    )
    frame, _, heads, _ = opened_heads(cli, config)
    members = Members(cli)
    pairs = set()
    for arm in ARMS:
        top = heads[arm].filter(pl.col("place") <= PREFETCH)
        for row, text in top.select("row", "smiles").iter_rows():
            formula = smiles_key(text)
            if formula >= 0 and formula not in members.cache:
                pairs.add((row, formula))
    formulas = np.array(sorted({formula for _, formula in pairs}), dtype=np.int64)
    ranked = members.ranked(formulas)
    print(
        f"prefetch: {len(pairs)} row-formula pairs, {len(formulas)} formulas",
        flush=True,
    )
    info = {
        row: rest
        for row, *rest in frame.group_by("row", maintain_order=True)
        .agg(
            pl.col("source", "held_out").first(),
            pl.col("key").filter(pl.col("truth")).first().alias("answer"),
        )
        .iter_rows()
    }
    keys_of = pl.read_parquet(BUNDLE / "structures.parquet", columns=["metric_key"])[
        "metric_key"
    ].to_list()
    labelled_place = {key: index for index, key in enumerate(keys_of)}
    needed = set()
    for row, formula in pairs:
        ids, _ = ranked.get(formula, (np.zeros(0, np.int64), np.zeros(0)))
        source, held, answer = info[row]
        if source == "mined" and not held:
            chosen, _ = sampled_members(
                ids, labelled_place.get(answer, -1), row, formula, cli.sampled
            )
            needed.update(ids[chosen].tolist())
        else:
            needed.update(ids.tolist())
    members.names(np.array(sorted(needed), dtype=np.int64))
    members.save(cli.work / NAME_CACHE)
    print(f"prefetch: {len(members.known)} names saved", flush=True)


if __name__ == "__main__":
    CliApp.run(RefitCLI)
