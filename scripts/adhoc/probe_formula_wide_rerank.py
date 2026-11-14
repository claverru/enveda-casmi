import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem
from tqdm import tqdm

from enveda_casmi.chemistry import ELEMENT_IDS, FORMULA_ELEMENTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import (
    ATOM_COUNTS,
    FORMULAS,
    GRAPH_CODES,
    HYDROGENS,
    PARENT_CODES,
    STRUCTURES,
    CompactGraphs,
)
from enveda_casmi.formulas import formula_keys
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.training import ConditionedGlacier
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.forward_rerank import (
    EMPTY,
    SETTINGS,
    STATISTICS,
    WEIGHTS,
    candidate_statistics,
    predicted_spectra,
)
from scripts.adhoc import probe_forward_rerank as rerank

KEY_CHUNK = 2_000_000
PRIORS = ("coconut", "log_cid", "substances", "articles")
NAMES = ("score", "unscored", "prior", *STATISTICS)
CANONICAL_CHUNK = 4096


class FormulaWideCLI(CLISettings):
    model_config = describe(
        "Extends the version-2 GLACIER rerank from the top 25 to the union of the top "
        "25 and the same-formula pool candidates, levers code copy on PYTHONPATH. "
        "Version-2 order rebuilt 5-fold from probe_forward_rerank.py's cached "
        "stages; the formula is the version-2 top-1 candidate's. Headroom: per row, "
        "the labelled, graph-pool and graphless-pool members of that formula, and "
        "board-like MRR@25 if every truth outside the top 25 with that formula came "
        "first. Probe: per formula the members with the highest database prior "
        "(the pre-ranker's prior terms) up to the cap, GLACIER statistics of each "
        "molecule's new members against its spectra (as the version-2 rerank), "
        "then one conditional logit per scorer regime over the union (scorer score "
        "with the row minimum for unscored members and an unscored flag, database "
        "prior, five statistics; board rows x10), 5-fold by structure. GLACIER "
        "statistics are written in molecule shards and skipped on a restart"
    )

    config: Path = Field(description="Experiment YAML file")
    rerank: Path = Field(description="Output folder of probe_forward_rerank.py")
    tables: Path = Field(description="Folder of probe_analogue_tables.py")
    glacier: Path = Field(description="Folder with glacier.pt and rerank.json")
    preranker: Path = Field(description="preranker.json of probe_preranker.py")
    output: Path = Field(description="Directory to write")
    adducts: tuple[str, ...] = Field(
        default=("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-"),
        description="Adducts of the measured spectra, as in the version-2 rerank",
    )
    cap: int = Field(default=2000, description="Most members kept per formula")
    limit: int | None = Field(
        default=None, description="Only the first molecules with spectra, for checks"
    )
    shard: int = Field(
        default=200_000, description="Structure-condition pairs per GLACIER shard"
    )
    workers: int = Field(default=8, description="Featurization and decoding processes")
    device: str = Field(default="cuda", description="Torch device for GLACIER")

    def cli_cmd(self) -> None:
        run(self)


def pool_keys(cli: FormulaWideCLI, config) -> np.ndarray:
    path = cli.output / "pool_keys.npy"
    if path.exists():
        return np.load(path)
    directory = config.pretraining_dir
    codes = np.load(directory / GRAPH_CODES, mmap_mode="r")
    counts = np.load(directory / ATOM_COUNTS)
    hydrogens = np.load(directory / HYDROGENS, mmap_mode="r")
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    heavy = len(FORMULA_ELEMENTS) - 1
    found = np.empty(len(counts), dtype=np.int64)
    for start in tqdm(range(0, len(counts), KEY_CHUNK), desc="pool formulas"):
        end = min(start + KEY_CHUNK, len(counts))
        elements = np.asarray(codes[offsets[start] : offsets[end]]) // PARENT_CODES
        owners = np.repeat(np.arange(end - start), counts[start:end])
        formulas = np.zeros((end - start, heavy + 1), dtype=np.int64)
        formulas[:, 0] = hydrogens[start:end]
        formulas[:, 1:] = np.bincount(
            owners * heavy + elements, minlength=(end - start) * heavy
        ).reshape(-1, heavy)
        found[start:end] = formula_keys(formulas)
    np.save(path, found)
    return found


def smiles_key(text: str) -> int:
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        return -1
    counts = np.zeros(len(FORMULA_ELEMENTS), dtype=np.int64)
    for atom in molecule.GetAtoms():
        if atom.GetSymbol() not in ELEMENT_IDS or atom.GetFormalCharge():
            return -1
        counts[ELEMENT_IDS[atom.GetSymbol()] + 1] += 1
        counts[0] += atom.GetTotalNumHs()
    return int(formula_keys(counts[None])[0])


def reranked(cli: FormulaWideCLI, config) -> pl.DataFrame:
    path = cli.output / "reranked.parquet"
    if path.exists():
        return pl.read_parquet(path)
    frame = pl.read_parquet(cli.rerank / "scored.parquet")
    table = pl.read_parquet(cli.rerank / "molecules.parquet")
    outside = table.filter(~pl.col("msg_train").fill_null(False))
    candidates = pl.read_parquet(cli.rerank / "candidates.parquet")
    shortlist = pl.read_parquet(cli.rerank / "shortlist.parquet")
    structures = frame["structure"].unique().sort().to_numpy()
    fold_of = dict(
        zip(
            structures.tolist(),
            (np.arange(len(structures)) % rerank.FOLDS).tolist(),
            strict=True,
        )
    )
    frame = frame.join(
        outside.select("structure", "library"), on=["structure", "library"]
    ).with_columns(
        place=pl.col("score").rank("ordinal", descending=True).over("row"),
        fold=pl.col("structure").replace_strict(fold_of, return_dtype=pl.Int64),
    )
    joined = frame.join(
        rerank.combined(candidates, list(cli.adducts)), on=["row", "key"], how="left"
    )
    parts = []
    for fold in range(rerank.FOLDS):
        weights = rerank.fit_linear(joined.filter(pl.col("fold") != fold), rerank.DEPTH)
        parts.append(
            rerank.fused(joined.filter(pl.col("fold") == fold), rerank.DEPTH, weights)
        )
    found = pl.concat(parts).with_columns(
        rank=pl.col("fused").rank("ordinal", descending=True).over("row")
    )
    texts = shortlist.select("row", "key", "smiles").unique(["row", "key"])
    found = found.join(texts, on=["row", "key"], how="left")
    keys = {
        text: smiles_key(text)
        for text in tqdm(found["smiles"].drop_nulls().unique(), desc="formulas")
    }
    found = found.with_columns(
        formula=pl.col("smiles").replace_strict(
            keys, default=None, return_dtype=pl.Int64
        )
    )
    found.write_parquet(path)
    return found


def truth_keys(config, structures: list[int]) -> dict[int, int]:
    formulas = np.load(config.structures_dir / FORMULAS)
    return dict(
        zip(
            structures,
            formula_keys(formulas[np.array(structures)]).tolist(),
            strict=True,
        )
    )


def member_counts(cli, config, wanted: np.ndarray) -> dict[int, int]:
    found = np.zeros(len(wanted), dtype=np.int64)
    sources = (
        formula_keys(np.load(config.structures_dir / FORMULAS)),
        formula_keys(np.load(config.retrieval_dir / retrieval.ROWS / FORMULAS)),
        pool_keys(cli, config),
    )
    order = np.argsort(wanted)
    for keys in sources:
        inside = np.isin(keys, wanted)
        values, counts = np.unique(keys[inside], return_counts=True)
        found[order[np.searchsorted(wanted[order], values)]] += counts
    return dict(zip(wanted.tolist(), found.tolist(), strict=True))


def headroom(cli: FormulaWideCLI, config, found: pl.DataFrame) -> dict:
    rows = found.group_by("row").agg(
        pl.col("structure", "library", "class", "novel", "documented", "fold").first(),
        top=pl.col("formula").sort_by("rank").first(),
        top_formulas=pl.col("formula").filter(pl.col("rank") <= rerank.GUESSES),
        reciprocal=pl.when(pl.col("truth") & (pl.col("rank") <= rerank.GUESSES))
        .then(1 / pl.col("rank"))
        .otherwise(0.0)
        .max(),
        listed=(pl.col("truth") & (pl.col("rank") <= rerank.GUESSES)).any(),
    )
    truths = truth_keys(config, rows["structure"].unique().to_list())
    rows = rows.with_columns(
        truth_formula=pl.col("structure").replace_strict(truths, return_dtype=pl.Int64)
    )
    wanted = np.unique(rows["top"].drop_nulls().to_numpy())
    wanted = wanted[wanted >= 0]
    counts = member_counts(cli, config, wanted)
    rows = rows.with_columns(
        members=pl.col("top").replace_strict(counts, default=0, return_dtype=pl.Int64),
        same=pl.col("top") == pl.col("truth_formula"),
        among=pl.col("top_formulas").list.contains(pl.col("truth_formula")),
        reachable=pl.col("class") != "class 3",
    )
    rows = rows.with_columns(
        gained=pl.col("reachable")
        & ~pl.col("listed")
        & pl.col("same").fill_null(False),
        gained_among=pl.col("reachable")
        & ~pl.col("listed")
        & pl.col("among").fill_null(False),
    )
    rows = rows.with_columns(
        oracle=pl.when(pl.col("gained")).then(1.0).otherwise(pl.col("reciprocal")),
        oracle_among=pl.when(pl.col("gained_among"))
        .then(1.0)
        .otherwise(pl.col("reciprocal")),
    )
    board = rows.filter(
        pl.col("novel") & ((pl.col("class") != "class 2") | ~pl.col("documented"))
    )
    members = rows.filter(pl.col("members") > 0)["members"]
    report = {
        "version 2": rerank.summary(rows, "reciprocal"),
        "oracle, top-1 formula": rerank.summary(rows, "oracle"),
        "oracle, any top-25 formula": rerank.summary(rows, "oracle_among"),
        "members of the top-1 formula": {
            "rows": members.len(),
            "median": float(members.median()),
            "p90": float(members.quantile(0.9)),
            "p99": float(members.quantile(0.99)),
            "max": int(members.max()),
            "sum": int(members.sum()),
        },
        "rows": {
            name: {
                "rows": part.height,
                "truth formula is the top-1 formula": float(part["same"].mean()),
                "truth formula among the top 25": float(part["among"].mean()),
                "truth outside the top 25, top-1 formula": int(part["gained"].sum()),
                "truth outside the top 25, any top-25 formula": int(
                    part["gained_among"].sum()
                ),
                **{
                    f"{label} {name_}": int(
                        part.filter(pl.col("class") == name_)[column].sum()
                    )
                    for label, column in (
                        ("gained, top-1 formula,", "gained"),
                        ("gained, any formula,", "gained_among"),
                    )
                    for name_ in ("class 1", "class 2")
                },
            }
            for name, part in (("all", rows), ("board", board))
        },
    }
    rows.drop("top_formulas").write_parquet(cli.output / "headroom.parquet")
    (cli.output / "headroom.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)
    return report


def prior_weights(cli: FormulaWideCLI) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = json.loads(cli.preranker.read_text())
    places = [values["features"].index(name) for name in PRIORS]
    return tuple(
        np.array(values[name])[places] for name in ("mean", "scale", "weights")
    )


def prior_score(cli: FormulaWideCLI, features: np.ndarray) -> np.ndarray:
    mean, scale, weights = prior_weights(cli)
    return ((features - mean) / scale) @ weights


def members(cli: FormulaWideCLI, config, wanted: np.ndarray) -> pl.DataFrame:
    path = cli.output / f"members-{cli.cap}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    size = len(np.load(config.pretraining_dir / ATOM_COUNTS, mmap_mode="r"))
    sources = (
        (
            "labelled",
            formula_keys(np.load(config.structures_dir / FORMULAS)),
            config.retrieval_dir / retrieval.LABELLED_PRIORS,
            0,
        ),
        (
            "pool",
            formula_keys(np.load(config.retrieval_dir / retrieval.ROWS / FORMULAS)),
            config.retrieval_dir / retrieval.ROWS,
            size,
        ),
        (
            "pool",
            pool_keys(cli, config),
            config.retrieval_dir / retrieval.POOL_PRIORS,
            0,
        ),
    )
    parts = []
    for source, keys, directory, offset in sources:
        ids = np.flatnonzero(np.isin(keys, wanted))
        parts.append(
            pl.DataFrame(
                {
                    "formula": keys[ids],
                    "source": source,
                    "id": ids + offset,
                    "prior": prior_score(
                        cli,
                        retrieval.prior_features(retrieval.raw_priors(directory, ids)),
                    ),
                }
            )
        )
    frame = (
        pl.concat(parts)
        .with_columns(
            members=pl.len().over("formula"),
            order=pl.col("prior").rank("ordinal", descending=True).over("formula"),
        )
        .filter(pl.col("order") <= cli.cap)
        .sort("formula", "order")
    )
    labelled = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
    )
    extra = pl.read_parquet(
        config.retrieval_dir / retrieval.ROWS / STRUCTURES,
        columns=["metric_key", "smiles"],
    )
    retrieval.DECODE_WORKERS = cli.workers
    graphs = CompactGraphs(config.pretraining_dir, config.fingerprint.bits)
    ids = frame["id"].to_numpy()
    inside = (frame["source"] == "pool").to_numpy() & (ids < size)
    decoded = iter(retrieval.graph_names(graphs, ids[inside]))
    names = []
    for source, item, flag in zip(frame["source"], ids.tolist(), inside, strict=True):
        if source == "labelled":
            names.append(labelled.row(item)[::-1])
        elif flag:
            names.append(next(decoded))
        else:
            names.append(extra.row(item - size)[::-1])
    frame = frame.with_columns(
        smiles=pl.Series([text for text, _ in names], dtype=pl.String),
        key=pl.Series([key for _, key in names], dtype=pl.String),
    )
    frame.write_parquet(path)
    return frame


def table_priors(cli: FormulaWideCLI, head: pl.DataFrame) -> pl.DataFrame:
    table = (
        pl.read_parquet(cli.tables / "tables.parquet", columns=["row", "key", *PRIORS])
        .join(head.select("row", "key"), on=["row", "key"])
        .unique(["row", "key"])
    )
    return table.with_columns(
        prior=pl.Series(prior_score(cli, table.select(PRIORS).to_numpy()))
    ).select("row", "key", "prior")


def union(cli: FormulaWideCLI, config, found, rows, chosen) -> pl.DataFrame:
    head = found.filter(pl.col("rank") <= rerank.DEPTH)
    head = head.join(table_priors(cli, head), on=["row", "key"], how="left")
    answers = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key"]
    )["metric_key"]
    targets = rows.filter(
        pl.col("structure").is_in(chosen["structure"].implode())
    ).join(chosen, on=["structure", "library"])
    targets = targets.with_columns(answer=answers.gather(targets["structure"])).select(
        "row", "top", "answer"
    )
    pool = members(cli, config, np.unique(targets["top"].to_numpy()))
    extra = (
        targets.join(pool, left_on="top", right_on="formula")
        .filter(
            pl.col("key").is_not_null(),
            pl.col("smiles").is_not_null(),
        )
        .join(head.select("row", "key"), on=["row", "key"], how="anti")
        .sort("row", "order")
        .unique(["row", "key"], keep="first", maintain_order=True)
        .join(found.select("row", "key", "score"), on=["row", "key"], how="left")
        .join(
            found.group_by("row").agg(
                pl.col(
                    "structure",
                    "library",
                    "class",
                    "novel",
                    "documented",
                    "regime",
                    "fold",
                ).first()
            ),
            on="row",
        )
        .filter(~((pl.col("class") == "class 3") & (pl.col("key") == pl.col("answer"))))
        .with_columns(truth=pl.col("key") == pl.col("answer"), head=pl.lit(False))
    )
    columns = [
        "row",
        "structure",
        "library",
        "class",
        "novel",
        "documented",
        "regime",
        "fold",
        "key",
        "smiles",
        "truth",
        "score",
        "prior",
        "head",
    ]
    head = head.filter(pl.col("row").is_in(targets["row"].implode())).with_columns(
        head=pl.lit(True)
    )
    return pl.concat([head.select(columns), extra.select(columns)])


def canonical_map(texts: list[str], workers: int) -> dict[str, str | None]:
    chunk = max(1, len(texts) // (workers * 4) + 1)
    if workers > 1 and len(texts) > CANONICAL_CHUNK:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            found = pool.map(canonical_smiles, texts, chunksize=chunk)
    else:
        found = [canonical_smiles(text) for text in texts]
    return dict(zip(texts, found, strict=True))


def glacier_statistics(
    cli: FormulaWideCLI, extra: pl.DataFrame, queries
) -> pl.DataFrame:
    settings = json.loads((cli.glacier / SETTINGS).read_text())
    energies = tuple(settings["energies"])
    grid = np.array(energies)
    groups = (
        extra.group_by("structure", "library")
        .agg(pl.col("smiles").unique().sort())
        .sort("structure", "library")
    )
    shards, current, size = [], [], 0
    for structure, library, smiles in groups.iter_rows():
        conditions = len(
            {(query[3], query[4]) for query in queries[(structure, library)]}
        )
        current.append((structure, library, smiles))
        size += len(smiles) * conditions
        if size >= cli.shard:
            shards.append(current)
            current, size = [], 0
    if current:
        shards.append(current)
    pairs = sum(
        len(smiles) * len({(query[3], query[4]) for query in queries[(s, l)]})
        for s, l, smiles in groups.iter_rows()
    )
    print(
        f"GLACIER: {groups.height} molecules, {pairs} structure-condition pairs, "
        f"{pairs * len(energies)} spectra, {len(shards)} shards",
        flush=True,
    )
    directory = cli.output / f"statistics-{cli.cap}"
    directory.mkdir(exist_ok=True)
    model = None
    for number, shard in enumerate(tqdm(shards, desc="shards")):
        target = directory / f"shard-{number:04d}.parquet"
        if target.exists():
            continue
        texts = canonical_map(
            sorted({text for _, _, smiles in shard for text in smiles}), cli.workers
        )
        if model is None:
            device = torch.device(cli.device)
            model = ConditionedGlacier.load(cli.glacier / WEIGHTS, device)
        requests = [
            (texts[text], query[3], query[4])
            for structure, library, smiles in shard
            for text in smiles
            if texts[text] is not None
            for query in queries[(structure, library)]
        ]
        predictions = predicted_spectra(
            model,
            requests,
            energies,
            settings["batch"],
            device,
            cli.workers,
            progress=True,
        )
        records = []
        for structure, library, smiles in shard:
            spectra = queries[(structure, library)]
            for adduct in sorted({query[3] for query in spectra}):
                picked = [query for query in spectra if query[3] == adduct]
                for text in smiles:
                    values = (
                        candidate_statistics(picked, predictions, texts[text], grid)
                        if texts[text] is not None
                        else np.array(EMPTY)
                    )
                    records.append(
                        (
                            structure,
                            library,
                            text,
                            adduct,
                            len(picked),
                            *values.tolist(),
                        )
                    )
        pl.DataFrame(
            records,
            schema=["structure", "library", "smiles", "adduct", "spectra", *STATISTICS],
            orient="row",
        ).write_parquet(target.with_suffix(".partial"))
        target.with_suffix(".partial").rename(target)
    return pl.concat(
        [pl.read_parquet(path) for path in sorted(directory.glob("shard-*.parquet"))]
    )


def fit_union(frame: pl.DataFrame) -> dict:
    found = {}
    usable = frame.filter(pl.col("truth").any().over("row")).sort("row")
    for regime in rerank.REGIMES:
        part = usable.filter(pl.col("regime") == regime)
        found[regime] = (
            rerank.fit_regime(part, list(NAMES))
            if part.height
            else dict.fromkeys(NAMES, 0.0)
        )
    return found


def union_ranks(frame: pl.DataFrame, weights: dict) -> pl.DataFrame:
    terms = {
        regime: sum(
            (value * pl.col(name) for name, value in values.items()), pl.lit(0.0)
        )
        for regime, values in weights.items()
    }
    fused = (
        pl.when(pl.col("regime") == rerank.REGIMES[0])
        .then(terms[rerank.REGIMES[0]])
        .otherwise(terms[rerank.REGIMES[1]])
    )
    return (
        frame.with_columns(fused=fused)
        .with_columns(
            place=pl.col("fused").rank("ordinal", descending=True).over("row")
        )
        .group_by("row")
        .agg(
            pl.col("structure", "class", "novel", "documented", "fold").first(),
            pl.when(pl.col("truth") & (pl.col("place") <= rerank.GUESSES))
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .max()
            .alias("reciprocal"),
        )
    )


def run(cli: FormulaWideCLI) -> None:
    torch.set_num_threads(rerank.THREADS)
    cli.output.mkdir(parents=True, exist_ok=True)
    config = load_config(cli.config, overrides={"validation": {"molecules": 2048}})
    found = reranked(cli, config)
    headroom(cli, config, found)
    rows = pl.read_parquet(cli.output / "headroom.parquet").filter(
        pl.col("top").is_not_null() & (pl.col("top") >= 0)
    )
    _, queries = rerank.molecules(
        SimpleNamespace(output=cli.rerank, adducts=cli.adducts), config
    )
    chosen = (
        rows.select("structure", "library")
        .unique()
        .filter(
            pl.struct("structure", "library").map_elements(
                lambda item: (item["structure"], item["library"]) in queries,
                return_dtype=pl.Boolean,
            )
        )
        .sort("structure", "library")
    )
    if cli.limit is not None:
        chosen = chosen.head(cli.limit)
    frame = union(cli, config, found, rows, chosen)
    extra = frame.filter(~pl.col("head"))
    statistics = glacier_statistics(cli, extra, queries)
    statistics = (
        extra.select("row", "key", "structure", "library", "smiles")
        .join(statistics, on=["structure", "library", "smiles"])
        .pipe(rerank.combined, list(cli.adducts))
    )
    head = found.filter(pl.col("rank") <= rerank.DEPTH).select(
        "row", "key", *STATISTICS
    )
    filled = pl.concat([head, statistics.select("row", "key", *STATISTICS)])
    frame = (
        frame.join(filled, on=["row", "key"], how="left")
        .with_columns(
            unscored=pl.col("score").is_null().cast(pl.Float64),
            score=pl.col("score").fill_null(pl.col("score").min().over("row")),
            prior=pl.col("prior").fill_null(pl.col("prior").min().over("row")),
        )
        .with_columns(
            pl.col(name).fill_null(value) for name, value in zip(STATISTICS, EMPTY)
        )
    )
    extended = frame["row"].unique()
    before = rerank.ranks(
        found.filter(pl.col("row").is_in(extended.implode())), "fused"
    )
    held = []
    for fold in range(rerank.FOLDS):
        weights = fit_union(frame.filter(pl.col("fold") != fold))
        held.append(union_ranks(frame.filter(pl.col("fold") == fold), weights))
    held = pl.concat(held)
    kept = rerank.ranks(found.filter(~pl.col("row").is_in(extended.implode())), "fused")
    counts = frame.group_by("row").agg(
        size=pl.len(),
        added=(~pl.col("head")).sum(),
        truth_added=(pl.col("truth") & ~pl.col("head")).any(),
    )
    headroom_rows = pl.read_parquet(cli.output / "headroom.parquet").filter(
        pl.col("row").is_in(extended.implode())
    )
    report = {
        "molecules": chosen.height,
        "rows extended": extended.len(),
        "cap": cli.cap,
        "rows truncated": int((headroom_rows["members"] > cli.cap).sum()),
        "truths outside the top 25 with the top-1 formula": int(
            headroom_rows["gained"].sum()
        ),
        "of which in the union": int(counts["truth_added"].sum()),
        "union size": {
            "median": float(counts["size"].median()),
            "p90": float(counts["size"].quantile(0.9)),
            "max": int(counts["size"].max()),
        },
        "version 2, extended rows": rerank.summary(before, "reciprocal"),
        "union, extended rows, 5-fold": rerank.summary(held, "reciprocal"),
        "version 2, all rows": rerank.summary(
            rerank.ranks(found, "fused"), "reciprocal"
        ),
        "union, all rows, 5-fold": rerank.summary(
            pl.concat([held, kept]), "reciprocal"
        ),
        "weights, all rows": fit_union(frame),
    }
    (cli.output / f"report-{cli.cap}.json").write_text(
        json.dumps(report, indent=1) + "\n"
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    CliApp.run(FormulaWideCLI)
