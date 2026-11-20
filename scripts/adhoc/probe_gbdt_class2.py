import gc
import json
import multiprocessing
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import polars.selectors as cs
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import canonical_molecule, packed_fingerprint
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import MAX_SPECTRA, CompactGraphs, MoleculeDataset
from enveda_casmi.data.spectra import spectrum_arrays, spectrum_features
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.analogues import FEATURES as ANALOGUE_FEATURES
from enveda_casmi.inference.analogues import SAME, analogue_features
from enveda_casmi.inference.boosted import (
    DERIVED,
    EXTRAS,
    boosted_inputs,
    extra_columns,
    tanimoto,
    tuned_share,
)
from enveda_casmi.inference.boosted import FINGERPRINT_NAMES as FINGERPRINT_COLUMNS
from enveda_casmi.inference.formula_pool import PRIOR_TERMS, smiles_key
from enveda_casmi.inference.forward_rerank import (
    ABSENT,
    DATABASE_NAMES,
    EMPTY,
    MIST_NAMES,
    STATISTICS,
)
from enveda_casmi.inference.fragments import spectrum_peaks
from enveda_casmi.inference.ranking import (
    FEATURES,
    GATE,
    MATCHED_NAMES,
    CandidateScorer,
)
from enveda_casmi.inference.retrieval import prior_features
from enveda_casmi.training.lightning import fold_rows
from scripts.adhoc import probe_board_split as split
from scripts.adhoc import probe_class2_pool_priors as priors
from scripts.adhoc import refit_coconut_class2 as refit
from scripts.adhoc.probe_class2_board_gap import mass_frame
from scripts.adhoc.probe_locked_ranker import fit_mlp

WORK = Path("outputs/experiments/gbdt-class2")
TABLE_CONFIG = Path("outputs/training/probe-candidate-tables-512-b3/config.yaml")
REFIT_CONFIG = Path("outputs/kaggle/joint-list-refits/dataset/inputs/config.yaml")
ANALOGUES = Path("outputs/training/probe-analogue-tables-512-b3/analogues.parquet")
EVALUATION_BUNDLE = Path("outputs/bundles/gate-512-b3-gated")
QUERIES = {
    "mined": refit.WORK / "queries",
    "e180": Path("data/prepared/e180-replay"),
    "visible": refit.WORK / "visible-queries",
}
FINGERPRINT = {}
DECODE_CHUNK = 20_000
BLOCK = 60


class GbdtCLI(CLISettings):
    model_config = describe(
        "Gradient-boosted open-regime ranker on the class-2 COCONUT refit tables: "
        "stage extras computes the new per-candidate inputs (tuned fragment share, "
        "analogue sim^6, own-structure shifted library similarity, log bank spectra) "
        "for validation, mined, E180 and visible rows into extras-<source>.parquet"
    )

    stage: str = Field(description="extras, scorer, union or report")
    rounds: int = Field(default=500, description="Boosting rounds")
    read_arm: str = Field(
        default="gbdt_all", description="Arm whose unions the reads use"
    )
    sources: list[str] = Field(
        default=["validation", "mined", "e180", "visible"], description="Row sources"
    )
    workers: int = Field(default=4, description="Processes")
    limit: int | None = Field(default=None, description="Molecules per source, checks")
    output: Path = Field(default=WORK, description="Directory to write")
    threads: int = Field(default=4, description="Torch threads")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        self.output.mkdir(parents=True, exist_ok=True)
        {
            "extras": extras_stage,
            "tables": tables_stage,
            "scorer": scorer_stage,
            "prep": prep_stage,
            "fill": fill_stage,
            "union": union_stage,
            "final": final_stage,
            "ufeatures": ufeatures_stage,
            "ufit": ufit_stage,
            "gate": gate_stage,
            "export": export_stage,
            "reads": reads_stage,
            "report": scorer_report,
        }[self.stage](self)


def bank_counts(bundle: Path) -> np.ndarray:
    state = torch.load(
        bundle / "model.pt", map_location="cpu", weights_only=True, mmap=True
    )
    owners = state["encoder.memory.owners"].numpy()
    owners = owners[owners >= 0]
    return np.bincount(owners, minlength=refit_size()).astype(np.float64)


def refit_size() -> int:
    return (
        pl.scan_parquet(refit.BUNDLE / "structures.parquet")
        .select(pl.len())
        .collect()
        .item()
    )


def start_worker(fingerprint) -> None:
    torch.set_num_threads(1)
    FINGERPRINT["config"] = fingerprint


def molecule_inputs(item: tuple[list[str | None], list[tuple]]) -> tuple:
    texts, peaks = item
    tuned = np.zeros(len(texts))
    bits = np.zeros((len(texts), FINGERPRINT["config"].bits // 8), dtype=np.uint8)
    for index, text in enumerate(texts):
        if text is None:
            continue
        molecule = canonical_molecule(text)
        if molecule is None:
            continue
        bits[index] = packed_fingerprint(molecule, FINGERPRINT["config"])[
            : bits.shape[1]
        ]
        tuned[index] = tuned_share((text, peaks))
    return tuned, bits


def pool_texts(config, keys: set[str]) -> dict[str, str]:
    rows = pl.read_parquet(
        refit.JOINT / "tables-64" / "rows.parquet", columns=["fingerprint_keys"]
    )
    ids = np.array(
        sorted(
            {
                int(key[4:])
                for item in rows["fingerprint_keys"].to_list()
                for key in item
                if key.startswith("pool")
            }
        ),
        dtype=np.int64,
    )
    retrieval.DECODE_WORKERS = 1
    graphs = CompactGraphs(config.pretraining_dir, config.fingerprint.bits)
    inside = ids[ids < len(graphs)]
    names = []
    for start in tqdm(range(0, len(inside), DECODE_CHUNK), desc="pool names"):
        names += retrieval.graph_names(graphs, inside[start : start + DECODE_CHUNK])
    outside = ids[ids >= len(graphs)] - len(graphs)
    if len(outside):
        names += (
            pl.scan_parquet(
                config.retrieval_dir / retrieval.ROWS / "structures.parquet"
            )
            .select("smiles", "metric_key")
            .with_row_index("index")
            .filter(pl.col("index").is_in(outside.tolist()))
            .select("smiles", "metric_key")
            .collect()
            .rows()
        )
    return {key: text for text, key in names if key in keys and text is not None}


def validation_smiles() -> pl.DataFrame:
    path = WORK / "validation-smiles.parquet"
    if path.exists():
        return pl.read_parquet(path)
    keys = refit.validation_rows().select("key").unique()
    config = load_config(REFIT_CONFIG)
    texts = refit.validation_texts(config)
    for extra in (refit.WORK / refit.HEAD_TEXTS, WORK / "validation-texts.parquet"):
        if extra.exists():
            texts |= dict(pl.read_parquet(extra).iter_rows())
    unknown = set(keys["key"].to_list()) - set(texts)
    if unknown:
        decoded = pool_texts(config, unknown)
        print(f"validation keys without SMILES {len(unknown)}, decoded {len(decoded)}")
        texts |= decoded
    found = keys.with_columns(
        smiles=pl.col("key").replace_strict(texts, default=None, return_dtype=pl.String)
    )
    found.write_parquet(path)
    return found


def validation_source(cli: GbdtCLI) -> tuple[pl.DataFrame, dict, dict, np.ndarray]:
    frame = refit.validation_rows().select(
        "row", "structure", "library", "class", "key", "truth"
    )
    frame = frame.with_columns(group=pl.format("{}|{}", "structure", "library"))
    groups = frame.select("group", "structure", "library").unique(maintain_order=True)
    if cli.limit is not None:
        groups = groups.head(cli.limit)
        frame = frame.join(groups.select("group"), on="group")
    frame = frame.join(validation_smiles(), on="key", how="left")
    table_config = load_config(TABLE_CONFIG, overrides={"trainer": {"num_workers": 0}})
    _, validation, _ = fold_rows(table_config, 0)
    dataset = MoleculeDataset(validation, table_config, training=False)
    place = {
        f"{int(structure)}|{library}": group
        for group, (structure, library) in enumerate(
            zip(dataset.group_structures, dataset.group_libraries, strict=True)
        )
    }
    peaks = {}
    for name in groups["group"].to_list():
        group = place[name]
        positions = dataset.positions[
            dataset.offsets[group] : dataset.offsets[group + 1]
        ]
        peaks[name] = spectrum_peaks(
            dataset.arrays, positions, dataset.row_positions[positions]
        )
    analogues = {
        f"{structure}|{library}": (np.array(ids, dtype=np.int64), np.array(sims))
        for structure, library, ids, sims in pl.read_parquet(ANALOGUES).iter_rows()
    }
    return frame, peaks, analogues, bank_counts(EVALUATION_BUNDLE)


def query_source(
    cli: GbdtCLI, source: str
) -> tuple[pl.DataFrame, dict, dict, np.ndarray]:
    folder = refit.WORK / source
    molecules = pl.read_parquet(QUERIES[source] / "molecules.parquet").with_row_index(
        "index"
    )
    if cli.limit is not None:
        molecules = molecules.head(cli.limit)
    tables = pl.read_parquet(
        folder / "tables.parquet", columns=["molecule_id", "key", "smiles", "truth"]
    ).join(
        molecules.select(
            "molecule_id", row=refit.OFFSETS[source] + pl.col("index").cast(pl.Int64)
        ),
        on="molecule_id",
    )
    frame = tables.select(
        "row",
        "key",
        "truth",
        "smiles",
        group="molecule_id",
        structure=pl.lit(-1, dtype=pl.Int64),
        **{"class": pl.lit("query")},
    )
    config = load_config(refit.BUNDLE / "config.yaml")
    spectra = spectrum_features(
        pl.read_parquet(QUERIES[source] / "test.parquet").filter(
            pl.col("molecule_id").is_in(molecules["molecule_id"].implode())
        )
    )
    order = {name: index for index, name in enumerate(molecules["molecule_id"])}
    spectra = spectra.sort(
        pl.col("molecule_id").replace_strict(order, return_dtype=pl.Int64),
        maintain_order=True,
    )
    arrays = spectrum_arrays(spectra, config.spectra)
    grouped = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position").head(MAX_SPECTRA))
    )
    peaks = {
        name: spectrum_peaks(arrays, np.array(positions), np.array(positions))
        for name, positions in grouped.iter_rows()
    }
    analogues = {
        name: (np.array(ids, dtype=np.int64), np.array(sims))
        for name, ids, sims in pl.read_parquet(folder / "analogues.parquet").iter_rows()
    }
    counts = bank_counts(refit.BUNDLE)
    if source == "mined":
        frame = frame.join(
            molecules.select(
                group="molecule_id", truth_structure=pl.col("structure").cast(pl.Int64)
            ),
            on="group",
        )
    return frame, peaks, analogues, counts


def extras_stage(cli: GbdtCLI) -> None:
    keys = pl.read_parquet(refit.BUNDLE / "structures.parquet", columns=["metric_key"])
    labelled = {key: index for index, key in enumerate(keys["metric_key"].to_list())}
    config = load_config(refit.BUNDLE / "config.yaml")
    packed = np.load(config.structures_dir / "fingerprints.npy", mmap_mode="r")
    bits = config.fingerprint.bits
    for source in cli.sources:
        started = time.time()
        frame, peaks, analogues, counts = (
            validation_source(cli)
            if source == "validation"
            else query_source(cli, source)
        )
        frame = frame.with_columns(
            labelled=pl.col("key").replace_strict(
                labelled, default=-1, return_dtype=pl.Int64
            )
        )
        print(
            f"{source}: {frame['row'].n_unique()} rows, {frame.height} candidates, "
            f"{frame['smiles'].null_count()} without SMILES, inputs {time.time() - started:.0f} s",
            flush=True,
        )
        unique = frame.select("group", "smiles").unique(maintain_order=True)
        grouped = unique.group_by("group", maintain_order=True).agg("smiles")
        named = list(grouped.iter_rows())
        blocks = [named[start : start + BLOCK] for start in range(0, len(named), BLOCK)]
        cache = cli.output / "fragments"
        cache.mkdir(exist_ok=True)
        paths = [cache / f"{source}-{index}.parquet" for index in range(len(blocks))]
        todo = [index for index, path in enumerate(paths) if not path.exists()]
        if todo:
            with multiprocessing.get_context("spawn").Pool(
                cli.workers, initializer=start_worker, initargs=(config.fingerprint,)
            ) as workers:
                for index in tqdm(todo, desc=f"{source} fragment blocks"):
                    block = blocks[index]
                    results = workers.map(
                        molecule_inputs,
                        [(texts, peaks[name]) for name, texts in block],
                        chunksize=1,
                    )
                    pl.DataFrame(
                        {
                            "group": [n for n, texts in block for _ in texts],
                            "smiles": [t for _, texts in block for t in texts],
                            "tuned": np.concatenate([r[0] for r in results]),
                            "bits": [bytes(item) for r in results for item in r[1]],
                        },
                        schema={
                            "group": pl.String,
                            "smiles": pl.String,
                            "tuned": pl.Float64,
                            "bits": pl.Binary,
                        },
                    ).write_parquet(paths[index])
        computed = {}
        for path in paths:
            for name, text, tuned, value in pl.read_parquet(path).iter_rows():
                computed[(name, text)] = (tuned, np.frombuffer(value, dtype=np.uint8))
        parts = []
        checks = []
        for (row,), part in tqdm(
            frame.group_by("row", maintain_order=True), desc=f"{source} rows"
        ):
            name = part["group"][0]
            ids, sims = analogues.get(name, (np.zeros(0, np.int64), np.zeros(0)))
            klass = part["class"][0]
            structure = int(part["structure"][0])
            if klass in ("class 2", "class 3"):
                kept = ids != structure
                ids, sims = ids[kept], sims[kept]
            values = [computed[(name, text)] for text in part["smiles"].to_list()]
            tuned = np.array([value[0] for value in values])
            candidate = np.unpackbits(np.stack([value[1] for value in values]), axis=1)[
                :, :bits
            ].astype(bool)
            structures = part["labelled"].to_numpy()
            inside = structures >= 0
            if inside.any():
                candidate[inside] = np.unpackbits(
                    np.asarray(packed[structures[inside]]), axis=1
                )[:, :bits].astype(bool)
            spectra = np.where(inside, counts[np.maximum(structures, 0)], 0.0)
            truth = part["truth"].to_numpy()
            if source == "mined":
                spectra = np.where(
                    structures == int(part["truth_structure"][0]), 0.0, spectra
                )
            elif klass in ("class 2", "class 3"):
                spectra = np.where(structures == structure, 0.0, spectra)
            elif klass == "class 1":
                checks.append(float(spectra[truth].sum()))
            analogue_bits = (
                np.unpackbits(np.asarray(packed[ids]), axis=1)[:, :bits].astype(bool)
                if len(ids)
                else np.zeros((0, bits), bool)
            )
            columns = extra_columns(
                candidate, structures, ids, analogue_bits, sims, spectra, tuned
            )
            parts.append(
                pl.DataFrame(
                    {
                        "row": np.full(len(part), row, dtype=np.int64),
                        "key": part["key"],
                        **{name: columns[:, i] for i, name in enumerate(EXTRAS)},
                    }
                )
            )
        found = pl.concat(parts)
        found.write_parquet(cli.output / f"extras-{source}.parquet")
        if checks:
            print(
                f"{source}: class 1 truths with bank spectra {sum(c > 0 for c in checks)} of {len(checks)}",
                flush=True,
            )
        print(
            f"{source}: done in {time.time() - started:.0f} s",
            found.select(EXTRAS).describe(),
            sep="\n",
            flush=True,
        )


PRIOR_NAMES = ("coconut", "log_cid", "substances", "articles")
WORLDS = ("plain", "pool")
ARMS = ("s15", "mlp", "gbdt_ours", "gbdt_all")
INPUTS = (*FEATURES, *DERIVED)
BOOST = {
    "learning_rate": 0.03,
    "num_leaves": 63,
    "max_depth": 6,
    "min_data_in_leaf": 80,
    "lambda_l2": 1.0,
    "feature_fraction": 0.8,
    "verbose": -1,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
}
MATCHED = [FEATURES.index(name) for name in MATCHED_NAMES]
TOP = FEATURES.index("spectral_top")


def table_frame() -> pl.DataFrame:
    frame = refit.all_rows(refit.WORK).drop("smiles")
    extras = pl.concat(
        [pl.read_parquet(path) for path in sorted(WORK.glob("extras-*.parquet"))]
    )
    found = frame.join(extras, on=["row", "key"], how="left")
    missing = found[EXTRAS[0]].null_count()
    print(f"candidates without extras {missing} of {found.height}", flush=True)
    return (
        found.with_columns(pl.col(EXTRAS).fill_null(0.0))
        .with_columns(pl.col(*FEATURES, *EXTRAS).cast(pl.Float32))
        .sort("row", maintain_order=True)
    )


def pool_world(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = refit.per_row_flags(frame)
    chosen = rows.filter(
        pl.col("class") == "class 2", pl.col("source").is_in(["validation", "mined"])
    )
    truths = frame.filter("truth").join(chosen.select("row", "coconut"), on="row")
    truths = (
        truths.join(mass_frame(refit.WORK), on="row", how="left")
        .join(priors.list_scores(refit.WORK, chosen), on="row", how="left")
        .sort("row")
    )
    if truths["mass"].null_count():
        raise ValueError("truths without a mass")
    labelled = np.stack(
        [np.load(refit.BUNDLE / f"{name}.npy") for name in priors.PRIOR_FILES], axis=1
    ).astype(np.float64)
    old_raw = labelled[truths["structure"].to_numpy()]
    draws = priors.PoolDraws(refit.WORK)
    new_raw = draws.draw(truths["mass"].to_numpy(), truths["coconut"].to_numpy())
    del draws
    old_terms, new_terms = prior_features(old_raw), prior_features(new_raw)
    scale, weights = priors.preranker_terms()
    shift = ((new_terms - old_terms) / scale) @ weights
    changed = truths.select(FEATURES).to_numpy().astype(np.float64)
    changed[:, [FEATURES.index(name) for name in PRIOR_NAMES]] = new_terms
    reciprocal = changed[:, FEATURES.index("fingerprint_reciprocal")]
    kept = np.ones(truths.height, dtype=bool)
    for index, scores in enumerate(truths["scores"].to_list()):
        if reciprocal[index] <= 0 or scores is None:
            continue
        scores = np.asarray(scores)
        position = min(round(1 / reciprocal[index]) - 1, len(scores) - 1)
        moved = scores[position] + shift[index]
        rest = np.delete(scores, position)
        if len(scores) >= 100 and moved < rest.min():
            kept[index] = False
            changed[index, FEATURES.index("in_fingerprint")] = 0.0
            changed[index, FEATURES.index("fingerprint_reciprocal")] = 0.0
        else:
            changed[index, FEATURES.index("fingerprint_reciprocal")] = 1 / (
                int(np.sum(rest > moved)) + 1
            )
    stays = (
        kept
        | (changed[:, FEATURES.index("in_novo")] > 0)
        | (changed[:, FEATURES.index("in_spectral")] > 0)
    )
    memberships = priors.membership_draws(refit.WORK, truths["coconut"].to_numpy())
    info = truths.select("row", "key").with_columns(
        shift=pl.Series(shift),
        dropped=pl.Series(~stays),
        **{
            f"n_{name}": pl.Series(new_terms[:, i])
            for i, name in enumerate(PRIOR_NAMES)
        },
        **{
            name: pl.Series(memberships[:, index])
            for index, name in enumerate(priors.DATABASES)
        },
    )
    patch = truths.select("row", "key").with_columns(
        **{
            f"p_{name}": pl.Series(changed[:, i], dtype=pl.Float32)
            for i, name in enumerate(FEATURES)
        },
        p_drop=pl.Series(~stays),
    )
    world = (
        frame.join(patch, on=["row", "key"], how="left", maintain_order="left")
        .filter(~pl.col("p_drop").fill_null(False))
        .with_columns(
            pl.when(pl.col("p_drop").is_not_null())
            .then(pl.col(f"p_{name}"))
            .otherwise(pl.col(name))
            .alias(name)
            for name in FEATURES
        )
        .drop(*(f"p_{name}" for name in FEATURES), "p_drop")
        .sort("row", maintain_order=True)
    )
    print(
        f"pool world: {truths.height} truths, shift median {np.median(shift):.2f}, "
        f"left the fingerprint list {int((~kept).sum())}, left the table {int((~stays).sum())}",
        flush=True,
    )
    return world, info


def inputs_of(frame: pl.DataFrame) -> np.ndarray:
    features = frame.select(FEATURES).to_numpy().astype(np.float64)
    extras = frame.select(EXTRAS).to_numpy().astype(np.float64)
    bounds = np.flatnonzero(np.diff(frame["row"].to_numpy())) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(frame)]])
    found = np.zeros((len(frame), len(INPUTS)), dtype=np.float32)
    for start, end in zip(starts, ends, strict=True):
        found[start:end] = boosted_inputs(
            FEATURES, features[start:end], extras[start:end]
        )
    return found


def listwise(groups: np.ndarray, weights: np.ndarray, labels: np.ndarray, offsets=None):
    count = int(groups.max()) + 1
    shift = np.zeros(len(groups)) if offsets is None else offsets

    def objective(predictions: np.ndarray, data) -> tuple[np.ndarray, np.ndarray]:
        predictions = predictions + shift
        peaks = np.zeros(count)
        np.maximum.at(peaks, groups, predictions)
        exps = np.exp(predictions - peaks[groups])
        totals = np.exp(-peaks) + np.bincount(groups, weights=exps, minlength=count)
        shares = exps / totals[groups]
        weight = weights[groups]
        return weight * (shares - labels), np.maximum(
            weight * shares * (1 - shares), 1e-9
        )

    return objective


def boosted_fit(inputs, rows, labels, row_weights, rounds, offsets=None):
    import lightgbm

    groups = np.unique(rows, return_inverse=True)[1]
    data = lightgbm.Dataset(inputs, free_raw_data=True, params={"verbose": -1})
    return lightgbm.train(
        BOOST
        | {
            "objective": listwise(
                groups, row_weights, labels.astype(np.float64), offsets
            ),
            "num_threads": 4,
        },
        data,
        num_boost_round=rounds,
    )


def row_weights(frame: pl.DataFrame) -> np.ndarray:
    return refit.class_weights(refit.per_row(frame), refit.COCONUT_SHARE)


def mlp_fit(inputs, rows, labels, weights):
    mean, scale = inputs.mean(axis=0), inputs.std(axis=0) + 1e-9
    network = fit_mlp((inputs - mean) / scale, rows, labels, weights)

    def scores(values: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return (
                network(torch.from_numpy(((values - mean) / scale).astype(np.float32)))
                .squeeze(1)
                .numpy()
                .astype(np.float64)
            )

    return scores


def open_scores(cli, worlds: dict, arm: str) -> dict[str, np.ndarray]:
    fitting = worlds["pool"]["frame"]
    train = (
        fitting.select(
            (pl.col("source") == "validation")
            | ((pl.col("source") == "mined") & ~pl.col("held_out"))
        )
        .to_series()
        .to_numpy()
    )
    folds = fitting["fold"].to_numpy()
    found = {
        name: np.full(world["frame"].height, np.nan) for name, world in worlds.items()
    }

    def matrix(world, mask):
        if arm == "mlp":
            return world["inputs"][mask][:, : len(FEATURES)].astype(np.float64)
        if arm == "gbdt_ours":
            return world["inputs"][mask][:, : len(FEATURES)]
        return world["inputs"][mask]

    for fold in [*range(refit.FOLDS), None]:
        started = time.time()
        part = train & (folds != fold) if fold is not None else train
        frame = fitting.filter(pl.Series(part))
        values = matrix(worlds["pool"], part)
        labels = frame["truth"].to_numpy()
        weights = row_weights(frame)
        if arm == "mlp":
            model = mlp_fit(
                values.astype(np.float64),
                frame["row"].to_numpy(),
                labels.astype(np.float64),
                weights,
            )
        else:
            booster = boosted_fit(
                values, frame["row"].to_numpy(), labels, weights, cli.rounds
            )

            def model(x, booster=booster):
                return booster.predict(x, num_threads=4)

        for name, world in worlds.items():
            source = world["frame"]
            trained = (
                source.select(
                    (pl.col("source") == "validation")
                    | ((pl.col("source") == "mined") & ~pl.col("held_out"))
                )
                .to_series()
                .to_numpy()
            )
            held = (
                trained & (source["fold"].to_numpy() == fold)
                if fold is not None
                else ~trained
            )
            if held.any():
                found[name][held] = model(matrix(world, held))
        print(f"{arm} fold {fold}: {time.time() - started:.0f} s", flush=True)
    return found


def tables_stage(cli: GbdtCLI) -> None:
    frame = table_frame()
    pool, info = pool_world(frame)
    info.write_parquet(cli.output / "pool-truths.parquet")
    frame.write_parquet(cli.output / "table-plain.parquet")
    pool.write_parquet(cli.output / "table-pool.parquet")


def scorer_stage(cli: GbdtCLI) -> None:
    frame = pl.read_parquet(cli.output / "table-plain.parquet")
    pool = pl.read_parquet(cli.output / "table-pool.parquet")
    old = CandidateScorer.load(refit.GLACIER / "scorer.json")
    shipped = CandidateScorer.load(refit.WORK / "scorer-new.json")
    saved = pl.read_parquet(
        refit.WORK / "scores.parquet", columns=["row", "key", "old", "new"]
    )
    worlds = {}
    for name, world in (("plain", frame), ("pool", pool)):
        started = time.time()
        features = world.select(FEATURES).to_numpy().astype(np.float64)
        gate = features[:, TOP] >= GATE
        full = np.where(
            gate,
            old.matched.scores(features[:, MATCHED]),
            shipped.open.scores(features),
        )
        base = world.select("row", "key").join(
            saved, on=["row", "key"], how="left", maintain_order="left"
        )
        if base["old"].null_count():
            raise ValueError("candidates without a submission-15 score")
        hybrid = np.where(gate, base["old"].to_numpy(), base["new"].to_numpy())
        worlds[name] = {
            "frame": world.select(*refit.ROW_COLUMNS, "key", "truth"),
            "inputs": inputs_of(world),
            "gate": gate,
            "full": full,
            "s15": hybrid,
        }
        del features
        print(f"{name} inputs {time.time() - started:.0f} s", flush=True)
    plain = (
        worlds["plain"]["frame"]
        .select("row", "key")
        .with_columns(full_plain=pl.Series(worlds["plain"]["full"]))
    )
    pool_world_ = worlds["pool"]
    joined = (
        pool_world_["frame"]
        .select("row", "key")
        .join(plain, on=["row", "key"], how="left", maintain_order="left")
    )
    pool_world_["s15"] = pool_world_["s15"] + (
        pool_world_["full"] - joined["full_plain"].to_numpy()
    )
    del frame, pool, plain, joined, saved
    gc.collect()
    opened = {arm: open_scores(cli, worlds, arm) for arm in ARMS[1:]}
    for name, world in worlds.items():
        columns = {"s15": world["s15"], **{arm: opened[arm][name] for arm in ARMS[1:]}}
        scores = (
            world["frame"]
            .select("row", "key")
            .with_columns(
                **{
                    arm: pl.Series(np.where(world["gate"], world["s15"], values))
                    for arm, values in columns.items()
                },
                spectral_top=pl.Series(world["inputs"][:, TOP]),
            )
        )
        scores.write_parquet(cli.output / f"scores-{name}.parquet")
    scorer_report(cli)


def reciprocals(scores: pl.DataFrame, frame: pl.DataFrame, arms) -> pl.DataFrame:
    joined = scores.join(frame.select("row", "key", "truth"), on=["row", "key"])
    found = None
    for arm in arms:
        part = refit.reciprocal(joined, arm)
        found = part if found is None else found.join(part, on="row")
    return found


def scorer_report(cli: GbdtCLI) -> None:
    frame = refit.all_rows(refit.WORK, light=True)
    rows = refit.per_row_flags(frame)
    found = {}
    for world in WORLDS:
        scores = pl.read_parquet(cli.output / f"scores-{world}.parquet")
        table = rows.join(
            reciprocals(scores, frame, ARMS), on="row", how="left"
        ).with_columns(pl.col(ARMS).fill_null(0.0))
        table.write_parquet(cli.output / f"scorer-rows-{world}.parquet")
        found[world] = summary(table, list(ARMS))
    (cli.output / "scorer-report.json").write_text(json.dumps(found, indent=1) + "\n")
    print_summary(found)


VIEWS = {
    "validation class 2, COCONUT": (
        "validation",
        (pl.col("class") == "class 2") & pl.col("coconut"),
    ),
    "validation class 2, novel COCONUT": (
        "validation",
        (pl.col("class") == "class 2") & pl.col("coconut") & pl.col("novel"),
    ),
    "validation class 2, novel undocumented COCONUT": (
        "validation",
        (pl.col("class") == "class 2")
        & pl.col("coconut")
        & pl.col("novel")
        & ~pl.col("documented"),
    ),
    "validation class 2, not COCONUT": (
        "validation",
        (pl.col("class") == "class 2") & ~pl.col("coconut"),
    ),
    "validation class 2, novel": (
        "validation",
        (pl.col("class") == "class 2") & pl.col("novel"),
    ),
    "validation class 1, novel": (
        "validation",
        (pl.col("class") == "class 1") & pl.col("novel"),
    ),
    "validation class 3, novel": (
        "validation",
        (pl.col("class") == "class 3") & pl.col("novel"),
    ),
    "mined held out": ("mined", pl.col("held_out")),
    "mined held out, novel": ("mined", pl.col("held_out") & pl.col("novel")),
    "E180 class 2": ("e180", pl.col("class") == "class 2"),
    "visible test": ("visible", pl.lit(True)),
}


def bootstrap_gap(part: pl.DataFrame, first: str, second: str) -> float:
    if part.height == 0:
        return float("nan")
    return refit.bootstrap(part, first, second)


def mix_gap(
    validation: pl.DataFrame, first: str, second: str
) -> tuple[float, float, float]:
    second_class = validation.filter(pl.col("class") == "class 2")
    structures = second_class["structure"].to_numpy()
    unique, owner = np.unique(structures, return_inverse=True)
    coconut = second_class["coconut"].to_numpy()
    values = {arm: second_class[arm].to_numpy() for arm in (first, second)}

    def mixed(arm, counts):
        yes = (values[arm] * counts * coconut).sum() / max((counts * coconut).sum(), 1)
        no = (values[arm] * counts * ~coconut).sum() / max((counts * ~coconut).sum(), 1)
        return 0.8 * yes + 0.2 * no

    ones = np.ones(len(values[first]))
    generator = np.random.default_rng(refit.SEED)
    draws = []
    for _ in range(refit.RESAMPLES):
        counts = np.bincount(
            generator.integers(0, len(unique), len(unique)), minlength=len(unique)
        )[owner]
        draws.append(mixed(second, counts) - mixed(first, counts))
    return mixed(first, ones), mixed(second, ones), float(np.std(draws))


def summary(table: pl.DataFrame, arms: list[str], base: str = "s15") -> dict:
    found = {}
    validation = table.filter(pl.col("source") == "validation", pl.col("eligible"))
    for arm in arms:
        first, second, sd = mix_gap(validation, base, arm)
        found.setdefault("validation class 2, 80% COCONUT", {"rows": None})[arm] = (
            second
        )
        found["validation class 2, 80% COCONUT"][f"{arm} gap"] = second - first
        found["validation class 2, 80% COCONUT"][f"{arm} sd"] = sd
    means = split.means(validation, arms)
    spreads = {arm: split.spread(validation, base, arm) for arm in arms if arm != base}
    key = "new weights, class 2 novel undocumented COCONUT"
    found["validation COCONUT metric"] = {"rows": None}
    for arm in arms:
        value = split.metrics(means, arm)[key]
        found["validation COCONUT metric"][arm] = value
        found["validation COCONUT metric"][f"{arm} gap"] = (
            value - split.metrics(means, base)[key]
        )
        found["validation COCONUT metric"][f"{arm} sd"] = spreads.get(arm, {}).get(
            key, 0.0
        )
    for label, (source, mask) in VIEWS.items():
        part = table.filter(pl.col("source") == source, pl.col("eligible"), mask)
        entry = {"rows": part.height}
        for arm in arms:
            entry[arm] = float(part[arm].mean()) if part.height else float("nan")
            entry[f"{arm} gap"] = entry[arm] - entry[base]
            entry[f"{arm} sd"] = bootstrap_gap(part, base, arm) if arm != base else 0.0
        found[label] = entry
    return found


def print_summary(found: dict) -> None:
    for world, table in found.items():
        print(f"== {world}", flush=True)
        arms = [
            name
            for name in next(iter(table.values()))
            if name in ARMS or name in FINAL_ARMS
        ]
        for label, entry in table.items():
            cells = [f"{entry[arms[0]]:.3f}"] + [
                f"{entry[arm]:.3f} ({100 * entry[f'{arm} gap']:+.1f} ± {100 * entry[f'{arm} sd']:.1f})"
                for arm in arms[1:]
            ]
            print(f"{label} [{entry['rows']}]: " + " | ".join(cells), flush=True)


FINAL_ARMS = ("s15", "s15_pool_union", "mlp", "gbdt_ours", "gbdt_all")
FIT_WORLD = os.environ.get("GBDT_FIT_WORLD", "pool")
FINAL_PLANS = {
    "s15": ("s15", "plain"),
    "s15_pool_union": ("s15", "pool"),
    "mlp": ("mlp", "pool"),
    "gbdt_ours": ("gbdt_ours", "pool"),
    "gbdt_all": ("gbdt_all", "pool"),
}
CAP = 2000


def statistics_frame() -> pl.DataFrame:
    seeded = refit.seeded_statistics()
    frame = pl.DataFrame(
        {
            "molecule": [name for name, _ in seeded],
            "smiles": [text for _, text in seeded],
            **{
                name: [values[index] for values in seeded.values()]
                for index, name in enumerate(STATISTICS)
            },
        }
    )
    del seeded
    computed = pl.read_parquet(refit.WORK / "glacier-computed.parquet")
    return pl.concat([frame, computed.select(frame.columns)]).unique(
        ["molecule", "smiles"], keep="last"
    )


def formula_map(texts: list[str]) -> dict[str, int]:
    return {text: smiles_key(text) for text in tqdm(texts, desc="formulas")}


def member_pool() -> tuple[pl.DataFrame, pl.DataFrame]:
    parts, mist = [], []
    heads = []
    for arm in refit.ARMS:
        union = pl.read_parquet(
            refit.WORK / f"union-{arm}.parquet",
            columns=[
                "row",
                "molecule",
                "key",
                "smiles",
                "head",
                "prior",
                "offset",
                *MIST_NAMES,
            ],
        ).with_columns(pl.col("row").cast(pl.Int64))
        leaders = pl.read_parquet(refit.WORK / f"leaders-{arm}.parquet").select(
            pl.col("row").cast(pl.Int64), "formula"
        )
        mist.append(union.select("molecule", "smiles", *MIST_NAMES))
        parts.append(
            union.filter(~pl.col("head"))
            .join(leaders, on="row")
            .select("row", "formula", "key", "smiles", "prior", "offset")
        )
        heads.append(
            union.filter(pl.col("head")).select("row", "key", "smiles", "prior")
        )
    members = pl.concat(parts)
    offsets = members.group_by("row", "formula").agg(pl.col("offset").max())
    head = pl.concat(heads).unique(["row", "key"])
    texts = formula_map(head["smiles"].unique().to_list())
    head = (
        head.with_columns(
            formula=pl.col("smiles").replace_strict(texts, return_dtype=pl.Int64)
        )
        .join(offsets, on=["row", "formula"], how="left")
        .with_columns(pl.col("offset").fill_null(0.0))
    )
    members = pl.concat(
        [members, head.select(members.columns)], how="vertical_relaxed"
    ).unique(["row", "formula", "key"], keep="first")
    cached = pl.concat(
        [
            pl.read_parquet(refit.WORK / f"leaders-{arm}.parquet").select(
                pl.col("row").cast(pl.Int64), "formula"
            )
            for arm in refit.ARMS
        ]
    ).unique()
    mist = pl.concat(mist).unique(["molecule", "smiles"])
    return members.join(cached, on=["row", "formula"]), mist


def database_frame() -> pl.DataFrame:
    return (
        pl.read_parquet(
            refit.GLACIER / "members.parquet", columns=["metric_key", *DATABASE_NAMES]
        )
        .rename({"metric_key": "key"})
        .unique("key")
    )


def prior_weights() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = json.loads((refit.BUNDLE / "preranker.json").read_text())
    places = [values["features"].index(name) for name in PRIOR_TERMS]
    return tuple(
        np.array(values[name])[places] for name in ("mean", "scale", "weights")
    )


def candidate_meta(world: str) -> pl.DataFrame:
    frame = refit.all_rows(refit.WORK).select(
        "row", "molecule", "key", "smiles", "class", *PRIOR_TERMS
    )
    texts = validation_smiles().rename({"smiles": "known"})
    frame = (
        frame.join(texts, on="key", how="left")
        .with_columns(pl.col("smiles").fill_null(pl.col("known")))
        .drop("known")
    )
    if world == "pool":
        info = pl.read_parquet(WORK / "pool-truths.parquet")
        frame = frame.join(
            info.select("row", "key", "dropped"), on=["row", "key"], how="left"
        )
        frame = frame.filter(~pl.col("dropped").fill_null(False)).drop("dropped")
    mean, scale, weights = prior_weights()
    terms = frame.select(PRIOR_TERMS).to_numpy().astype(np.float64)
    if world == "pool":
        patched = pool_terms()
        frame = frame.join(patched, on=["row", "key"], how="left")
        replaced = frame.select(f"n_{name}" for name in PRIOR_TERMS).to_numpy()
        terms = np.where(np.isnan(replaced.astype(np.float64)), terms, replaced)
        frame = frame.drop(*(f"n_{name}" for name in PRIOR_TERMS))
    return frame.with_columns(
        head_prior=pl.Series(((terms - mean) / scale) @ weights)
    ).drop(*PRIOR_TERMS)


def pool_terms() -> pl.DataFrame:
    return pl.read_parquet(WORK / "pool-truths.parquet").select(
        "row", "key", *(f"n_{name}" for name in PRIOR_TERMS)
    )


def build_unions(
    scores: pl.DataFrame,
    arm: str,
    meta,
    listed,
    statistics,
    members,
    mist,
    databases,
    answers,
    info,
    weights,
):
    table = scores.select("row", "key", score=pl.col(arm)).join(listed, on="row")
    head = (
        table.with_columns(
            place=pl.col("score").rank("ordinal", descending=True).over("row")
        )
        .filter(pl.col("place") <= refit.GUESSES)
        .join(
            meta.select("row", "key", "molecule", "smiles", "head_prior"),
            on=["row", "key"],
        )
        .filter(pl.col("smiles").is_not_null())
        .lazy()
        .join(statistics, on=["molecule", "smiles"], how="left")
        .collect(engine="streaming")
    )
    missing = head.filter(pl.col(STATISTICS[0]).is_null()).height
    head = head.with_columns(
        pl.col(name).fill_null(EMPTY[index]) for index, name in enumerate(STATISTICS)
    ).with_columns(
        fused=weights["score"] * pl.col("score")
        + sum((weights[name] * pl.col(name) for name in STATISTICS), pl.lit(0.0))
    )
    leaders = (
        head.sort(["row", "fused"], descending=[False, True], maintain_order=True)
        .group_by("row", maintain_order=True)
        .agg(pl.col("smiles").first().alias("leader"))
    )
    texts = formula_map(leaders["leader"].unique().to_list())
    leaders = leaders.with_columns(
        formula=pl.col("leader").replace_strict(texts, return_dtype=pl.Int64)
    )
    fused = head.join(
        leaders.filter(pl.col("formula") < 0).select("row"), on="row"
    ).select("row", "key", value="fused")
    opened = leaders.filter(pl.col("formula") >= 0).select("row", "formula")
    extra = (
        opened.lazy()
        .join(members, on=["row", "formula"])
        .collect(engine="streaming")
        .join(head.select("row", "key"), on=["row", "key"], how="anti")
        .join(answers, on="row", how="left")
        .filter(~((pl.col("class") == "class 3") & (pl.col("key") == pl.col("answer"))))
        .drop("answer", "class")
    )
    uncached = opened.join(
        extra.select("row", "formula").unique(), on=["row", "formula"], how="anti"
    ).height
    floor = head.group_by("row").agg(pl.col("score").min().alias("floor"))
    extra = (
        extra.join(
            table.select("row", "key", table_score="score"),
            on=["row", "key"],
            how="left",
        )
        .join(floor, on="row")
        .join(meta.select("row", "key", "molecule"), on=["row", "key"], how="left")
        .with_columns(
            unscored=pl.col("table_score").is_null().cast(pl.Float64),
            score=pl.col("table_score").fill_null(pl.col("floor")),
        )
    )
    molecules = head.group_by("row").agg(
        pl.col("molecule").first().alias("row_molecule")
    )
    extra = extra.join(molecules, on="row").with_columns(
        molecule=pl.col("row_molecule")
    )
    columns = [
        "row",
        "molecule",
        "key",
        "smiles",
        "head",
        "score",
        "unscored",
        "prior",
        "offset",
    ]
    union = pl.concat(
        [
            head.join(opened.select("row"), on="row").select(
                "row",
                "molecule",
                "key",
                "smiles",
                head=pl.lit(True),
                score="score",
                unscored=pl.lit(0.0),
                prior="head_prior",
                offset=pl.lit(0.0),
            ),
            extra.select(
                "row",
                "molecule",
                "key",
                "smiles",
                head=pl.lit(False),
                score="score",
                unscored="unscored",
                prior="prior",
                offset="offset",
            ),
        ],
        how="vertical_relaxed",
    ).select(columns)
    union = (
        union.lazy()
        .join(statistics, on=["molecule", "smiles"], how="left")
        .join(mist, on=["molecule", "smiles"], how="left")
        .collect(engine="streaming")
        .join(databases, on="key", how="left")
        .join(answers.select("row", "answer"), on="row", how="left")
        .with_columns(truth=pl.col("key") == pl.col("answer").fill_null(""))
        .drop("answer")
    )
    missing_union = union.filter(pl.col(STATISTICS[0]).is_null()).height
    missing_mist = union.filter(pl.col(MIST_NAMES[0]).is_null()).height
    union = union.with_columns(
        *(
            pl.col(name).fill_null(EMPTY[index])
            for index, name in enumerate(STATISTICS)
        ),
        *(
            pl.col(name).fill_null(ABSENT[index])
            for index, name in enumerate(DATABASE_NAMES)
        ),
        *(pl.col(name).fill_null(0.0) for name in MIST_NAMES),
    )
    if info is not None:
        union = union.join(
            info.select(
                "row",
                "key",
                "shift",
                *(pl.col(n).alias(f"d_{n}") for n in DATABASE_NAMES),
            ),
            on=["row", "key"],
            how="left",
        )
        changed = pl.col("shift").is_not_null()
        union = union.with_columns(
            prior=pl.when(changed & ~pl.col("head"))
            .then(pl.col("prior") + pl.col("shift"))
            .otherwise(pl.col("prior")),
            **{
                n: pl.when(changed).then(pl.col(f"d_{n}")).otherwise(pl.col(n))
                for n in DATABASE_NAMES
            },
        )
        crowded = union.group_by("row").agg(
            (~pl.col("head")).sum().alias("members"),
            pl.col("prior")
            .filter(~pl.col("head") & ~pl.col("truth"))
            .min()
            .alias("member_floor"),
        )
        union = (
            union.join(crowded, on="row")
            .filter(
                ~(
                    pl.col("truth")
                    & ~pl.col("head")
                    & (pl.col("members") >= CAP - 10)
                    & (pl.col("prior") < pl.col("member_floor"))
                )
            )
            .drop(
                "shift", "members", "member_floor", *(f"d_{n}" for n in DATABASE_NAMES)
            )
        )
    counts = {
        "head without GLACIER statistics": missing,
        "union rows": opened.height,
        "union rows with an uncached formula": uncached,
        "union candidates without GLACIER statistics": missing_union,
        "union candidates without MIST": missing_mist,
        "fused rows": fused["row"].n_unique(),
    }
    return union, fused, counts


def ranked_values(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    return (
        frame.with_columns(
            place=pl.col(column).rank("ordinal", descending=True).over("row")
        )
        .group_by("row")
        .agg(
            pl.when(pl.col("truth") & (pl.col("place") <= refit.GUESSES))
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .max()
            .alias("reciprocal")
        )
    )


def fold_fits(fitting: pl.DataFrame, rows: pl.DataFrame, folds: pl.DataFrame) -> dict:
    fitting = fitting.join(folds, on="row")
    training = fitting.filter(
        (pl.col("source") == "validation")
        | ((pl.col("source") == "mined") & ~pl.col("held_out"))
    )
    weights = {
        fold: refit.union_fit(
            training.filter(pl.col("fold") != fold), rows, refit.COCONUT_SHARE
        )
        for fold in range(refit.FOLDS)
    }
    weights[-1] = refit.union_fit(training, rows, refit.COCONUT_SHARE)
    return weights


def apply_fits(union: pl.DataFrame, weights: dict, folds: pl.DataFrame) -> pl.DataFrame:
    union = union.join(folds.select("row", "fold"), on="row")
    parts = []
    for fold, values in weights.items():
        part = union.filter(pl.col("fold") == fold)
        if part.height:
            parts.append(refit.union_ranks(part, values))
    return pl.concat(parts)


def prep_stage(cli: GbdtCLI) -> None:
    statistics_frame().write_parquet(cli.output / "statistics.parquet")
    members, mist = member_pool()
    members.write_parquet(cli.output / "members.parquet")
    mist.write_parquet(cli.output / "mist.parquet")


def needed_heads(cli: GbdtCLI) -> pl.DataFrame:
    listed = pl.read_parquet(refit.WORK / "leaders-new.parquet").select(
        pl.col("row").cast(pl.Int64)
    )
    parts = []
    for world in WORLDS:
        meta = candidate_meta(world).select("row", "key", "molecule", "smiles")
        scores = pl.read_parquet(cli.output / f"scores-{world}.parquet").join(
            listed, on="row"
        )
        for arm in ARMS:
            parts.append(
                scores.select("row", "key", arm)
                .with_columns(
                    place=pl.col(arm).rank("ordinal", descending=True).over("row")
                )
                .filter(pl.col("place") <= refit.GUESSES)
                .join(meta, on=["row", "key"])
                .select("row", "molecule", "smiles")
            )
        del meta
    return pl.concat(parts).drop_nulls().unique()


def fill_stage(cli: GbdtCLI) -> None:
    from types import SimpleNamespace

    from enveda_casmi.inference.mist_features import MistFeatures

    heads = needed_heads(cli)
    missing = heads.join(
        pl.read_parquet(
            cli.output / "statistics.parquet", columns=["molecule", "smiles"]
        ),
        on=["molecule", "smiles"],
        how="anti",
    )
    unmisted = heads.join(
        pl.read_parquet(cli.output / "mist.parquet", columns=["molecule", "smiles"]),
        on=["molecule", "smiles"],
        how="anti",
    )
    rows = refit.per_row_flags(refit.all_rows(refit.WORK, light=True)).select(
        "row", "source"
    )
    wanted = pl.concat([missing, unmisted]).join(rows, on="row")
    molecules = {
        source: part["molecule"].unique().sort().to_list()
        for (source,), part in wanted.group_by("source")
    }
    print(
        f"fill: {missing.height} pairs without GLACIER statistics, "
        f"{unmisted.height} without MIST, molecules "
        + json.dumps({k: len(v) for k, v in molecules.items()}),
        flush=True,
    )
    config = load_config(REFIT_CONFIG)
    reading = SimpleNamespace(work=refit.WORK)
    queries = refit.molecule_queries(reading, config, molecules)
    writer = SimpleNamespace(
        work=cli.output, device="cpu", workers=cli.workers, shard=20_000
    )
    statistics = refit.Statistics(writer, queries, {})
    pairs = missing.select("molecule", "smiles").unique().rows()
    statistics.fill(pairs, "fill")
    computed = pl.read_parquet(cli.output / "glacier-computed.parquet")
    pl.concat(
        [
            pl.read_parquet(cli.output / "statistics.parquet"),
            computed.select("molecule", "smiles", *STATISTICS),
        ]
    ).unique(["molecule", "smiles"], keep="last").write_parquet(
        cli.output / "statistics.parquet"
    )
    settings = json.loads((refit.GLACIER / "rerank.json").read_text())
    spectra, probabilities = refit.mist_inputs(reading, config, molecules)
    model = MistFeatures.load(
        refit.GLACIER, settings["mist_batch"], torch.device("cpu")
    )
    grouped = (
        unmisted.select("molecule", "smiles")
        .unique()
        .group_by("molecule")
        .agg("smiles")
    )
    names = grouped["molecule"].to_list()
    texts = grouped["smiles"].to_list()
    found = model.features(
        [probabilities.get(name, np.zeros(4096, np.float32)) for name in names],
        [spectra.get(name, []) for name in names],
        texts,
        cli.workers,
    )
    added = pl.DataFrame(
        [
            (name, text, *map(float, value))
            for name, part, values in zip(names, texts, found, strict=True)
            for text, value in zip(part, values, strict=True)
        ],
        schema=["molecule", "smiles", *MIST_NAMES],
        orient="row",
    )
    pl.concat([pl.read_parquet(cli.output / "mist.parquet"), added]).unique(
        ["molecule", "smiles"], keep="last"
    ).write_parquet(cli.output / "mist.parquet")
    print(
        f"fill: added {computed.height} statistics, {added.height} MIST rows",
        flush=True,
    )


def union_stage(cli: GbdtCLI) -> None:
    started = time.time()
    statistics = pl.scan_parquet(cli.output / "statistics.parquet")
    members = pl.scan_parquet(cli.output / "members.parquet")
    mist = pl.scan_parquet(cli.output / "mist.parquet")
    databases = database_frame()
    answers = refit.true_keys(refit.WORK).join(
        refit.per_row_flags(refit.all_rows(refit.WORK, light=True)).select(
            "row", "class"
        ),
        on="row",
    )
    listed = pl.read_parquet(refit.WORK / "leaders-new.parquet").select(
        pl.col("row").cast(pl.Int64)
    )
    settings = json.loads((refit.GLACIER / "rerank.json").read_text())
    info = pl.read_parquet(WORK / "pool-truths.parquet")
    print(f"union inputs {time.time() - started:.0f} s", flush=True)
    counts = {}
    for world in WORLDS:
        meta = candidate_meta(world)
        scores = pl.read_parquet(cli.output / f"scores-{world}.parquet")
        for arm in ARMS:
            union, fused, found = build_unions(
                scores,
                arm,
                meta,
                listed,
                statistics,
                members,
                mist,
                databases,
                answers,
                info if world == "pool" else None,
                settings["weights"],
            )
            unions = cli.output / "unions"
            unions.mkdir(exist_ok=True)
            union.write_parquet(unions / f"{world}-{arm}.parquet")
            fused.write_parquet(unions / f"{world}-{arm}-fused.parquet")
            del union, fused
            gc.collect()
            counts[f"{world} {arm}"] = found
            print(world, arm, json.dumps(found), flush=True)
        del meta
    (cli.output / "union-counts.json").write_text(json.dumps(counts, indent=1) + "\n")


def final_stage(cli: GbdtCLI) -> None:
    answers = refit.true_keys(refit.WORK)
    rows = refit.per_row_flags(refit.all_rows(refit.WORK, light=True))
    folds = rows.select("row", "fold", "source", "held_out")
    path = cli.output / "union-counts.json"
    counts = json.loads(path.read_text()) if path.exists() else {}
    finals = {}
    for world in WORLDS:
        finals[world] = pl.read_parquet(cli.output / f"scorer-rows-{world}.parquet")
    plans = FINAL_PLANS
    weights_found = {}
    for label, (arm, fitted_on) in plans.items():
        weights = fold_fits(
            pl.read_parquet(cli.output / "unions" / f"{fitted_on}-{arm}.parquet"),
            rows,
            folds,
        )
        weights_found[label] = weights[-1]
        for world in WORLDS:
            union = pl.read_parquet(cli.output / "unions" / f"{world}-{arm}.parquet")
            fused = pl.read_parquet(
                cli.output / "unions" / f"{world}-{arm}-fused.parquet"
            )
            ranked = apply_fits(union, weights, folds).with_columns(
                pl.col("row").cast(pl.Int64)
            )
            fused_ranked = ranked_values(
                fused.join(answers.select("row", "answer"), on="row").with_columns(
                    truth=pl.col("key") == pl.col("answer")
                ),
                "value",
            ).with_columns(pl.col("row").cast(pl.Int64))
            replaced = pl.concat([ranked, fused_ranked]).rename(
                {"reciprocal": f"final_{label}"}
            )
            table = finals[world]
            table = table.join(replaced, on="row", how="left").with_columns(
                pl.col(f"final_{label}").fill_null(pl.col(arm))
            )
            finals[world] = table
        print(label, "union fitted", flush=True)
    found = {}
    for world in WORLDS:
        table = (
            finals[world]
            .drop(*ARMS)
            .rename({f"final_{label}": label for label in plans})
        )
        table.write_parquet(cli.output / f"final-rows-{world}.parquet")
        found[world] = summary(table, list(plans))
    found["counts"] = counts
    found["union weights, all rows"] = weights_found
    (cli.output / "final-report.json").write_text(json.dumps(found, indent=1) + "\n")
    print_summary({world: found[world] for world in WORLDS})


FLARE = Path("outputs/experiments/flare/scores/flare_features.parquet")
EVIDENCE = Path("outputs/experiments/class2-merged-mist/fragment-scores/scores.parquet")
MERGED = Path("outputs/experiments/class2-merged-mist/union-new.parquet")
EVIDENCE_DEPTH = 200
READS = {
    "base": (),
    "+ merged MIST": ("merged",),
    "+ generated listed": ("generated_listed",),
    "base, validation fit": (),
    "+ FLARE": ("flare_z", "flare_missing"),
    "+ fragment scorer": ("evidence_z", "evidence_missing"),
    "+ all": (
        "merged",
        "generated_listed",
        "flare_z",
        "flare_missing",
        "evidence_z",
        "evidence_missing",
    ),
}
VALIDATION_ONLY = {"base, validation fit", "+ FLARE", "+ fragment scorer", "+ all"}


def within_z(column: str, covered: pl.Expr) -> list[pl.Expr]:
    values = pl.col(column).filter(covered)
    return [
        pl.when(covered)
        .then(
            (pl.col(column) - values.mean().over("row"))
            / (values.std().over("row") + 1e-6)
        )
        .otherwise(0.0)
        .fill_null(0.0)
        .alias(f"{column}_z"),
        (~covered).cast(pl.Float64).alias(f"{column}_missing"),
    ]


def read_features(union: pl.DataFrame, generated: pl.DataFrame) -> pl.DataFrame:
    flare = (
        pl.read_parquet(FLARE)
        .select(
            molecule=pl.format("v{}-{}", "structure", "library"),
            smiles="smiles",
            flare=pl.col("flare").cast(pl.Float64),
        )
        .unique(["molecule", "smiles"])
    )
    evidence = (
        pl.read_parquet(EVIDENCE)
        .select(
            molecule=pl.format("v{}-{}", "structure", "library"),
            key="key",
            evidence=pl.col("evidence").cast(pl.Float64),
        )
        .unique(["molecule", "key"])
    )
    merged = (
        pl.read_parquet(MERGED, columns=["molecule", "smiles", *MIST_NAMES])
        .unique(["molecule", "smiles"])
        .rename({name: f"merged_{name}" for name in MIST_NAMES})
    )
    union = (
        union.join(flare, on=["molecule", "smiles"], how="left")
        .join(evidence, on=["molecule", "key"], how="left")
        .join(merged, on=["molecule", "smiles"], how="left")
        .join(generated, on=["row", "key"], how="left")
        .with_columns(
            pl.col("generated_listed").fill_null(0.0),
            depth=pl.col("score").rank("ordinal", descending=True).over("row"),
        )
    )
    covered_evidence = pl.col("evidence").is_not_null() & (
        pl.col("depth") <= EVIDENCE_DEPTH
    )
    return union.with_columns(
        *within_z("flare", pl.col("flare").is_not_null()),
        *within_z("evidence", covered_evidence),
        *(
            pl.col(f"merged_{name}").fill_null(pl.col(name)).alias(f"merged_{name}")
            for name in MIST_NAMES
        ),
    )


def read_fit(fitting, rows, names, folds, share=refit.COCONUT_SHARE):
    saved = refit.UNION_NAMES
    refit.UNION_NAMES = tuple(names)
    try:
        return fold_fits(fitting, rows, folds)
    finally:
        refit.UNION_NAMES = saved


def names_of(extra: tuple[str, ...]) -> list[str]:
    names = list(refit.UNION_NAMES)
    if "merged" in extra:
        names = [f"merged_{name}" if name in MIST_NAMES else name for name in names]
    return names + [name for name in extra if name != "merged"]


def ranks_with(union: pl.DataFrame, weights: dict, folds: pl.DataFrame) -> pl.DataFrame:
    return apply_fits(union, weights, folds).with_columns(pl.col("row").cast(pl.Int64))


def reads_stage(cli: GbdtCLI) -> None:
    arm = cli.read_arm
    rows = refit.per_row_flags(refit.all_rows(refit.WORK, light=True))
    folds = rows.select("row", "fold", "source", "held_out")
    tables = refit.all_rows(refit.WORK).select(
        "row", "key", generated_listed=pl.col("novo_share") * pl.col("in_fingerprint")
    )
    unions = {
        world: read_features(
            pl.read_parquet(cli.output / "unions" / f"{world}-{arm}.parquet"), tables
        )
        for world in WORLDS
    }
    del tables
    coverage = (
        unions["pool"]
        .filter(pl.col("row") < refit.OFFSETS["mined"])
        .group_by("truth")
        .agg(
            pl.col("flare").is_not_null().mean().alias("flare covered"),
            (pl.col("evidence_missing") == 0).mean().alias("evidence covered"),
            pl.col("merged_mist_cosine").is_not_null().mean().alias("merged covered"),
        )
    )
    print(coverage, flush=True)
    finals = {
        world: pl.read_parquet(cli.output / f"final-rows-{world}.parquet")
        for world in WORLDS
    }
    found = {}
    labels = []
    for label, extra in READS.items():
        names = names_of(extra)
        fitting = unions["pool"]
        if label in VALIDATION_ONLY:
            fitting = fitting.filter(pl.col("row") < refit.OFFSETS["mined"])
        weights = read_fit(fitting, rows, names, folds)
        column = f"read {label}"
        labels.append(column)
        for world in WORLDS:
            union = unions[world]
            if label in VALIDATION_ONLY:
                union = union.filter(pl.col("row") < refit.OFFSETS["mined"])
            ranked = ranks_with(union, weights, folds).rename({"reciprocal": column})
            finals[world] = (
                finals[world]
                .join(ranked, on="row", how="left")
                .with_columns(pl.col(column).fill_null(pl.col(arm)))
            )
        found.setdefault("weights", {})[label] = weights[-1]
        print(
            label,
            "fitted",
            json.dumps({k: round(v, 3) for k, v in weights[-1].items()}),
            flush=True,
        )
    for world in WORLDS:
        finals[world].write_parquet(cli.output / f"reads-rows-{world}-{arm}.parquet")
        found[world] = summary(finals[world], labels, base=labels[0])
    (cli.output / f"reads-report-{arm}.json").write_text(
        json.dumps(found, indent=1) + "\n"
    )
    global FINAL_ARMS
    FINAL_ARMS = tuple(labels)
    print_summary({world: found[world] for world in WORLDS})


DEPTH = 100
PREFILTER = ("score", "unscored", *STATISTICS, *MIST_NAMES)


def start_union_worker(fingerprint) -> None:
    start_worker(fingerprint)


def union_molecule(item: tuple[list[str], list[tuple]]) -> tuple:
    from enveda_casmi.chemistry import formula_counts
    from enveda_casmi.inference.boosted import fragment_shares

    texts, peaks = item
    width = FINGERPRINT["config"].bits // 8
    bits = np.zeros((len(texts), width), dtype=np.uint8)
    formulas = np.zeros((len(texts), 10), dtype=np.int16)
    shares = np.zeros((len(texts), 2))
    valid = np.zeros(len(texts), dtype=bool)
    for index, text in enumerate(texts):
        molecule = canonical_molecule(text) if text is not None else None
        if molecule is None:
            continue
        try:
            formulas[index] = formula_counts(molecule)
        except KeyError:
            continue
        bits[index] = packed_fingerprint(molecule, FINGERPRINT["config"])[:width]
        shares[index] = fragment_shares((text, peaks))
        valid[index] = True
    return bits, formulas, shares, valid


def prefiltered(cli: GbdtCLI, arm: str) -> dict[str, pl.DataFrame]:
    rows = refit.per_row_flags(refit.all_rows(refit.WORK, light=True))
    folds = rows.select("row", "fold", "source", "held_out")
    pool = pl.read_parquet(cli.output / "unions" / f"pool-{arm}.parquet")
    saved = refit.UNION_NAMES
    refit.UNION_NAMES = PREFILTER
    try:
        weights = fold_fits(pool, rows, folds)
    finally:
        refit.UNION_NAMES = saved
    found = {}
    for world in WORLDS:
        union = (
            pool
            if world == "pool"
            else pl.read_parquet(cli.output / "unions" / f"{world}-{arm}.parquet")
        )
        union = union.join(folds.select("row", "fold"), on="row")
        parts = []
        for fold, values in weights.items():
            part = union.filter(pl.col("fold") == fold)
            value = sum((w * pl.col(n) for n, w in values.items()), pl.lit(0.0))
            parts.append(
                part.with_columns(prefilter=value)
                .with_columns(
                    depth=pl.col("prefilter")
                    .rank("ordinal", descending=True)
                    .over("row")
                )
                .filter(pl.col("depth") <= DEPTH)
            )
        found[world] = pl.concat(parts).drop("fold")
        del union
    return found


def matched_heads(cli: GbdtCLI, arm: str, world: str) -> pl.DataFrame:
    meta = candidate_meta(world).select("row", "key", "molecule", "smiles")
    scores = pl.read_parquet(cli.output / f"scores-{world}.parquet")
    flags = refit.per_row_flags(refit.all_rows(refit.WORK, light=True)).filter(
        pl.col("eligible")
    )
    matched = scores.filter(pl.col("spectral_top") >= GATE).join(
        flags.select("row"), on="row"
    )
    return (
        matched.select("row", "key", score=pl.col(arm))
        .with_columns(
            place=pl.col("score").rank("ordinal", descending=True).over("row")
        )
        .filter(pl.col("place") <= refit.GUESSES)
        .join(meta, on=["row", "key"])
        .drop("place")
    )


def ufeatures_stage(cli: GbdtCLI) -> None:
    from enveda_casmi.inference.boosted import fingerprint_columns

    arm = cli.read_arm
    lists = prefiltered(cli, arm)
    for world, frame in lists.items():
        frame.write_parquet(cli.output / f"ulist-{world}-{arm}.parquet")
    heads = {world: matched_heads(cli, arm, world) for world in WORLDS}
    for world, frame in heads.items():
        frame.write_parquet(cli.output / f"umatched-{world}-{arm}.parquet")
    pairs = (
        pl.concat(
            [
                *(
                    frame.select("row", "molecule", "key", "smiles")
                    for frame in lists.values()
                ),
                *(
                    frame.select("row", "molecule", "key", "smiles")
                    for frame in heads.values()
                ),
            ]
        )
        .unique()
        .sort("row")
    )
    del lists, heads
    print(
        f"union evidence: {pairs.height} candidates, {pairs['row'].n_unique()} rows",
        flush=True,
    )
    keys = pl.read_parquet(refit.BUNDLE / "structures.parquet", columns=["metric_key"])
    labelled = {key: index for index, key in enumerate(keys["metric_key"].to_list())}
    rows_meta = refit.per_row_flags(refit.all_rows(refit.WORK, light=True)).select(
        "row", "source", "class", "structure", "molecule"
    )
    pairs = pairs.join(
        rows_meta.select("row", "source", "class", "structure"), on="row"
    )
    config = load_config(refit.BUNDLE / "config.yaml")
    packed = np.load(config.structures_dir / "fingerprints.npy", mmap_mode="r")
    bits_count = config.fingerprint.bits
    cache = cli.output / "union-evidence"
    cache.mkdir(exist_ok=True)
    for source in ("validation", "mined", "e180", "visible"):
        part_pairs = pairs.filter(pl.col("source") == source)
        if part_pairs.height == 0 or (cache / f"{source}.parquet").exists():
            continue
        sub = GbdtCLI.model_construct(**(cli.model_dump() | {"limit": None}))
        if source == "validation":
            _, peaks, analogues, counts = validation_source(sub)
            encoder = np.load(refit.JOINT / "encoder-outputs.npz")
            names = [
                f"v{int(a)}-{b}"
                for a, b in zip(
                    encoder["structures"], encoder["libraries"], strict=True
                )
            ]
            variances = encoder["variances"]
            peaks = {f"v{k.replace('|', '-')}": v for k, v in peaks.items()}
            analogues = {f"v{k.replace('|', '-')}": v for k, v in analogues.items()}
        else:
            _, peaks, analogues, counts = query_source(sub, source)
            encoder = np.load(refit.WORK / source / "encoder.npz")
            names = [str(name) for name in encoder["molecule_ids"]]
            variances = encoder["log_variances"]
        place = {name: index for index, name in enumerate(names)}
        truths = refit.true_keys(refit.WORK)
        part_pairs = part_pairs.join(truths, on="row", how="left")
        grouped = (
            part_pairs.select("molecule", "smiles")
            .unique(maintain_order=True)
            .group_by("molecule", maintain_order=True)
            .agg("smiles")
        )
        named = list(grouped.iter_rows())
        computed = {}
        with multiprocessing.get_context("spawn").Pool(
            cli.workers, initializer=start_union_worker, initargs=(config.fingerprint,)
        ) as workers:
            results = list(
                tqdm(
                    workers.imap(
                        union_molecule,
                        [(texts, peaks[name]) for name, texts in named],
                        chunksize=1,
                    ),
                    total=len(named),
                    desc=f"{source} union evidence",
                )
            )
        for (name, texts), result in zip(named, results, strict=True):
            for index, text in enumerate(texts):
                computed[(name, text)] = tuple(item[index] for item in result)
        del results
        parts = []
        for (row,), part in part_pairs.group_by("row", maintain_order=True):
            name = part["molecule"][0]
            index = place[name]
            texts = part["smiles"].to_list()
            values = [computed[(name, text)] for text in texts]
            candidate = np.unpackbits(np.stack([v[0] for v in values]), axis=1)[
                :, :bits_count
            ].astype(bool)
            formulas = np.stack([v[1] for v in values])
            shares = np.stack([v[2] for v in values])
            valid = np.array([v[3] for v in values])
            structures = np.array(
                [labelled.get(key, -1) for key in part["key"].to_list()], dtype=np.int64
            )
            inside = structures >= 0
            if inside.any():
                candidate[inside] = np.unpackbits(
                    np.asarray(packed[structures[inside]]), axis=1
                )[:, :bits_count].astype(bool)
            fingerprint = fingerprint_columns(
                candidate,
                formulas,
                encoder["probabilities"][index],
                encoder["means"][index],
                variances[index],
                float(encoder["masses"][index]),
            )
            ids, sims = analogues.get(name, (np.zeros(0, np.int64), np.zeros(0)))
            klass = part["class"][0]
            truth_structure = int(part["structure"][0])
            if source == "validation" and klass in ("class 2", "class 3"):
                kept = ids != truth_structure
                ids, sims = ids[kept], sims[kept]
            spectra = np.where(inside, counts[np.maximum(structures, 0)], 0.0)
            if source == "mined" or (
                source == "validation" and klass in ("class 2", "class 3")
            ):
                spectra = np.where(structures == truth_structure, 0.0, spectra)
            analogue_bits = (
                np.unpackbits(np.asarray(packed[ids]), axis=1)[:, :bits_count].astype(
                    bool
                )
                if len(ids)
                else np.zeros((0, bits_count), bool)
            )
            similarity = (
                tanimoto(candidate, analogue_bits)
                if len(ids)
                else np.zeros((len(part), 0))
            )
            direct = analogue_features(similarity, sims)
            foreign = analogue_features(
                np.where(similarity >= SAME, 0.0, similarity), sims
            )
            extras = extra_columns(
                candidate, structures, ids, analogue_bits, sims, spectra, shares[:, 1]
            )
            frame = {
                "row": np.full(len(part), row, dtype=np.int64),
                "key": part["key"],
                "valid": valid,
                **{n: fingerprint[:, i] for i, n in enumerate(FINGERPRINT_COLUMNS)},
                "explained": shares[:, 0],
                **{
                    f"analogue_{n}": direct[:, i]
                    for i, n in enumerate(ANALOGUE_FEATURES)
                },
                **{
                    f"analogue_{n}_foreign": foreign[:, i]
                    for i, n in enumerate(ANALOGUE_FEATURES)
                },
                **{n: extras[:, i] for i, n in enumerate(EXTRAS)},
            }
            parts.append(pl.DataFrame(frame))
        pl.concat(parts).write_parquet(cache / f"{source}.parquet")
        print(
            f"{source}: union evidence for {part_pairs.height} candidates", flush=True
        )
        del computed, parts, peaks, analogues


UNION_ARMS = ("union logit", "union gbdt, priors in", "union gbdt, priors out + prior")


def union_world(
    cli: GbdtCLI, world: str, arm: str, evidence: pl.DataFrame
) -> pl.DataFrame:
    from enveda_casmi.inference.boosted import LIST_NAMES

    listed = pl.read_parquet(cli.output / f"ulist-{world}-{arm}.parquet").rename(
        {"cosine": "glacier_cosine"}
    )
    answers = refit.true_keys(refit.WORK)
    meta = candidate_meta(world).select("row", "key", "head_prior")
    matched = (
        pl.read_parquet(cli.output / f"umatched-{world}-{arm}.parquet")
        .join(meta, on=["row", "key"], how="left")
        .join(answers, on="row", how="left")
        .join(database_frame(), on="key", how="left")
        .select(
            "row",
            "molecule",
            "key",
            "smiles",
            head=pl.lit(True),
            score="score",
            unscored=pl.lit(0.0),
            prior="head_prior",
            offset=pl.lit(0.0),
            **{n: pl.lit(EMPTY[i]) for i, n in enumerate(STATISTICS) if n != "cosine"},
            glacier_cosine=pl.lit(EMPTY[STATISTICS.index("cosine")]),
            **{n: pl.lit(0.0) for n in MIST_NAMES},
            **{n: pl.col(n).fill_null(ABSENT[i]) for i, n in enumerate(DATABASE_NAMES)},
            truth=pl.col("key") == pl.col("answer").fill_null(""),
            matched=pl.lit(1.0),
        )
    )
    listed = listed.with_columns(matched=pl.lit(0.0)).select(matched.columns)
    table = pl.read_parquet(
        cli.output / f"table-{world}.parquet",
        columns=["row", "key", *LIST_NAMES, "spectral_top"],
    )
    tops = table.group_by("row").agg(pl.col("spectral_top").first())
    frame = (
        pl.concat([listed, matched], how="vertical_relaxed")
        .join(table.drop("spectral_top"), on=["row", "key"], how="left")
        .join(tops, on="row", how="left")
        .join(evidence, on=["row", "key"], how="left")
        .with_columns(
            pl.col(
                "in_spectral", "fingerprint_reciprocal", "in_novo", "novo_share"
            ).fill_null(0.0),
            pl.col("spectral_cosine").fill_null(-1.0),
            pl.col("head").cast(pl.Float64),
        )
        .sort("row", maintain_order=True)
    )
    missing = frame["valid"].null_count()
    print(f"{world}: {frame.height} candidates, {missing} without evidence", flush=True)
    return frame.with_columns(
        (cs.numeric() - cs.by_name("row")).fill_null(0.0), cs.boolean().fill_null(False)
    )


def union_matrix(frame: pl.DataFrame, priors: bool) -> np.ndarray:
    from enveda_casmi.inference.boosted import (
        PRIOR_COLUMNS,
        UNION_EVIDENCE,
        union_inputs,
    )

    evidence = frame.select(UNION_EVIDENCE).to_numpy().astype(np.float64)
    bounds = np.flatnonzero(np.diff(frame["row"].to_numpy())) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(frame)]])
    parts = [union_inputs(evidence[a:b]) for a, b in zip(starts, ends, strict=True)]
    found = np.concatenate(parts).astype(np.float32)
    if priors:
        found = np.column_stack(
            [found, frame.select(PRIOR_COLUMNS).to_numpy().astype(np.float32)]
        )
    return found


def ufit_stage(cli: GbdtCLI) -> None:
    arm = cli.read_arm
    evidence = pl.concat(
        [
            pl.read_parquet(path)
            for path in sorted((cli.output / "union-evidence").glob("*.parquet"))
        ]
    )
    rows = refit.per_row_flags(refit.all_rows(refit.WORK, light=True))
    folds = rows.select("row", "fold", "source", "held_out")
    worlds = {world: union_world(cli, world, arm, evidence) for world in WORLDS}
    del evidence
    gc.collect()
    flags = {
        world: frame.join(folds, on="row", how="left").select(
            "fold", "source", "held_out"
        )
        for world, frame in worlds.items()
    }
    matrices = {
        (world, with_priors): union_matrix(frame, with_priors)
        for world, frame in worlds.items()
        for with_priors in (False, True)
    }
    pool = worlds[FIT_WORLD]
    meta = flags[FIT_WORLD]
    train = (
        (meta["source"] == "validation")
        | ((meta["source"] == "mined") & ~meta["held_out"])
    ).to_numpy()
    fold_of = meta["fold"].to_numpy()
    per_row = (
        pool.select("row").unique(maintain_order=True).join(rows, on="row", how="left")
    )
    weights_by_row = dict(
        zip(
            per_row["row"].to_list(),
            refit.union_weights_of(per_row, refit.COCONUT_SHARE).tolist(),
            strict=True,
        )
    )
    scores = {
        (world, with_priors): np.full(frame.height, np.nan)
        for world, frame in worlds.items()
        for with_priors in (False, True)
    }
    for fold in [*range(refit.FOLDS), None]:
        started = time.time()
        part = train & (fold_of != fold) if fold is not None else train
        sub = pool.filter(pl.Series(part))
        sub_rows = sub["row"].to_numpy()
        unique_rows = np.unique(sub_rows)
        row_weights_ = np.array([weights_by_row[r] for r in unique_rows])
        for with_priors in (False, True):
            booster = boosted_fit(
                matrices[(FIT_WORLD, with_priors)][part],
                sub_rows,
                sub["truth"].to_numpy(),
                row_weights_,
                cli.rounds,
                sub["offset"].to_numpy().astype(np.float64),
            )
            for world, frame in worlds.items():
                info = flags[world]
                trained = (
                    (info["source"] == "validation")
                    | ((info["source"] == "mined") & ~info["held_out"])
                ).to_numpy()
                held = (
                    trained & (info["fold"].to_numpy() == fold)
                    if fold is not None
                    else ~trained
                )
                if held.any():
                    scores[(world, with_priors)][held] = booster.predict(
                        matrices[(world, with_priors)][held], num_threads=4
                    )
        print(f"union gbdt fold {fold}: {time.time() - started:.0f} s", flush=True)
    for world, frame in worlds.items():
        worlds[world] = frame.with_columns(
            boost_out=pl.Series(scores[(world, False)]),
            boost_in=pl.Series(scores[(world, True)]),
        )
    pool = worlds[FIT_WORLD]
    saved = refit.UNION_NAMES
    refit.UNION_NAMES = ("boost_out", "prior")
    try:
        additive = refit.union_fit(
            pool.filter(pl.Series(train) & (pl.col("matched") == 0)),
            rows,
            refit.COCONUT_SHARE,
        )
        refit.UNION_NAMES = UNION_LOGIT
        logit = fold_fits(pool.filter(pl.col("matched") == 0), rows, folds)
    finally:
        refit.UNION_NAMES = saved
    print("additive prior", json.dumps(additive), flush=True)
    found = {}
    for world, frame in worlds.items():
        union = frame.filter(pl.col("matched") == 0)
        table = pl.read_parquet(cli.output / f"final-rows-{world}.parquet")
        base = table.select("row", pl.col(arm).alias("union logit full"))
        union = union.join(folds.select("row", "fold"), on="row")
        union = pl.concat(
            [
                union.filter(pl.col("fold") == fold).with_columns(
                    logit_value=sum(
                        (w * pl.col(n) for n, w in values.items()), pl.lit(0.0)
                    )
                )
                for fold, values in logit.items()
            ]
        ).drop("fold")
        union = union.with_columns(
            kept=(
                pl.col("in_spectral")
                .sort_by("logit_value", descending=True)
                .first()
                .over("row")
                > 0
            ),
            out_prior=additive["boost_out"] * pl.col("boost_out")
            + additive["prior"] * pl.col("prior"),
        )
        ranked = {
            "union logit": apply_fits(union, logit, folds),
            "union gbdt, priors in": ranked_values(union, "boost_in"),
            "union gbdt, priors out + prior": ranked_values(
                union.with_columns(
                    value=additive["boost_out"] * pl.col("boost_out")
                    + additive["prior"] * pl.col("prior")
                ),
                "value",
            ),
            "union gbdt, priors out": ranked_values(union, "boost_out"),
            "union gbdt, priors in, spectral leader kept": ranked_values(
                union.with_columns(
                    value=pl.when("kept")
                    .then(pl.col("logit_value"))
                    .otherwise(pl.col("boost_in"))
                ),
                "value",
            ),
            "union gbdt, priors out + prior, spectral leader kept": ranked_values(
                union.with_columns(
                    value=pl.when("kept")
                    .then(pl.col("logit_value"))
                    .otherwise(pl.col("out_prior"))
                ),
                "value",
            ),
        }
        for label, values in ranked.items():
            values = values.with_columns(pl.col("row").cast(pl.Int64)).rename(
                {"reciprocal": label}
            )
            table = table.join(values, on="row", how="left").with_columns(
                pl.col(label).fill_null(pl.col(arm))
            )
        del base
        table.write_parquet(cli.output / f"union-gbdt-rows-{world}-{arm}.parquet")
        labels = [arm, *ranked]
        found[world] = (
            summary(table, ["s15", *labels], base="s15")
            if "s15" in table.columns
            else {}
        )
        found[f"{world}, against {arm}"] = summary(table, labels, base=arm)
    found["additive prior"] = additive
    (cli.output / f"union-gbdt-report-{arm}.json").write_text(
        json.dumps(found, indent=1) + "\n"
    )
    global FINAL_ARMS
    FINAL_ARMS = ("s15", arm, *ranked)
    print_summary(
        {key: found[key] for key in found if key.startswith(("plain", "pool"))}
    )


def gate_stage(cli: GbdtCLI) -> None:
    frame = pl.read_parquet(
        cli.output / "table-plain.parquet",
        columns=["row", "key", "truth", "spectral_top", "library_shifted"],
    ).join(
        pl.read_parquet(
            refit.WORK / "scores.parquet", columns=["row", "key", "old", "new"]
        ),
        on=["row", "key"],
    )
    rows = refit.per_row_flags(refit.all_rows(refit.WORK, light=True)).filter(
        pl.col("eligible")
    )
    tops = frame.group_by("row").agg(
        pl.col("spectral_top").first(),
        pl.col("library_shifted").max().alias("library_top"),
    )
    found = rows.join(tops, on="row").join(
        refit.reciprocal(frame, "old").join(refit.reciprocal(frame, "new"), on="row"),
        on="row",
    )
    found = found.with_columns(
        encoder_matched=pl.col("spectral_top") >= GATE,
        library_matched=pl.col("library_top") >= GATE,
    ).with_columns(
        current=pl.when("encoder_matched").then("old").otherwise("new"),
        library_gate=pl.when("library_matched").then("old").otherwise("new"),
    )
    groups = {
        "validation class 2, undocumented": (pl.col("source") == "validation")
        & (pl.col("class") == "class 2")
        & ~pl.col("documented"),
        "validation class 2": (pl.col("source") == "validation")
        & (pl.col("class") == "class 2"),
        "validation class 1": (pl.col("source") == "validation")
        & (pl.col("class") == "class 1"),
        "mined held out": (pl.col("source") == "mined") & pl.col("held_out"),
        "E180": pl.col("source") == "e180",
        "visible test": pl.col("source") == "visible",
    }
    report = {}
    with pl.Config(tbl_rows=40, tbl_cols=12, tbl_width_chars=200):
        for label, mask in groups.items():
            part = found.filter(mask)
            table = (
                part.group_by("encoder_matched", "library_matched")
                .agg(
                    pl.len().alias("rows"),
                    pl.col("old").mean().alias("matched scorer"),
                    pl.col("new").mean().alias("open scorer"),
                )
                .sort("encoder_matched", "library_matched")
            )
            print(
                label,
                f"current {part['current'].mean():.3f}, library gate {part['library_gate'].mean():.3f}",
                table,
                sep="\n",
                flush=True,
            )
            report[label] = {
                "rows": part.height,
                "current": part["current"].mean(),
                "library gate": part["library_gate"].mean(),
                "cells": table.to_dicts(),
            }
    (cli.output / "gate-report.json").write_text(json.dumps(report, indent=1) + "\n")


def export_stage(cli: GbdtCLI) -> None:
    import hashlib

    pool = pl.read_parquet(cli.output / "table-pool.parquet")
    train = (pl.col("source") == "validation") | (
        (pl.col("source") == "mined") & ~pl.col("held_out")
    )
    pool = pool.filter(train)
    inputs = inputs_of(pool)
    booster = boosted_fit(
        inputs,
        pool["row"].to_numpy(),
        pool["truth"].to_numpy(),
        row_weights(pool),
        cli.rounds,
    )
    shipped = json.loads(
        (refit.WORK / "weights" / "submission-15" / "scorer.json").read_text()
    )
    folder = cli.output / "weights" / "gbdt-all"
    folder.mkdir(parents=True, exist_ok=True)
    scorer = {
        "features": list(FEATURES),
        "gate": GATE,
        "class_prior": shipped["class_prior"],
        "matched": shipped["matched"] | {"features": list(MATCHED_NAMES)},
        "open": {"inputs": list(INPUTS), "booster": booster.model_to_string()},
    }
    (folder / "scorer.json").write_text(json.dumps(scorer) + "\n")
    report = json.loads((cli.output / "final-report.json").read_text())
    settings = json.loads(
        (refit.WORK / "weights" / "submission-15" / "rerank.json").read_text()
    )
    settings["union_weights"] = report["union weights, all rows"]["gbdt_all"]
    (folder / "rerank.json").write_text(json.dumps(settings, indent=1) + "\n")
    importance = dict(
        zip(INPUTS, booster.feature_importance("gain").tolist(), strict=True)
    )
    top = sorted(importance.items(), key=lambda item: -item[1])[:25]
    (cli.output / "importance-gbdt-all.json").write_text(
        json.dumps(top, indent=1) + "\n"
    )
    manifest = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("scorer.json", "rerank.json")
    } | {"lightgbm": "4.6.0", "rounds": cli.rounds, "inputs": len(INPUTS)}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(top[:15]), flush=True)


UNION_LOGIT = (
    "score",
    "unscored",
    "prior",
    *(name if name != "cosine" else "glacier_cosine" for name in STATISTICS),
    *MIST_NAMES,
    *DATABASE_NAMES,
)


if __name__ == "__main__":
    CliApp.run(GbdtCLI)
