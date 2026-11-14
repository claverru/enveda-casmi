import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import itertools
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import FINGERPRINTS, CompactGraphs

TOLERANCE = 0.01
WINDOW = 200.0
ANALOGUES = 80
POWER = 3.0
FLOOR = 0.002
QUERIES = 32
WORKERS = 4
OFFSET = 100.0
FOLDS = 5
STEPS = 3000
SAME = 0.999
CHUNK = 4096
PRIORS = ("in_coconut", "log10_cid")
ANALOGUE_FEATURES = (
    "analogue",
    "analogue_linear",
    "analogue_best_tanimoto",
    "analogue_mean_tanimoto",
    "analogue_top_tanimoto",
)
FOREIGN_FEATURES = tuple(f"{name}_foreign" for name in ANALOGUE_FEATURES)
POSITIVE = np.array([name.endswith("+") for name in ADDUCTS] + [True])
SHARED: dict = {}


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Analogue channel probe, CPU only, no model: for each fold-0 "
            "validation molecule (class 2 rows of probe_unified_list.py), its spectra "
            "are matched by spectral entropy, direct and shifted by the neutral-mass "
            "difference, against one training spectrum per structure and polarity within "
            "±200 Da; the top 80 analogue structures lend a per-candidate score "
            "max(similarity³ × Tanimoto) and related features to the top 25 "
            "fingerprint-list candidates of probe_candidate_features.py. Reports the "
            "analogues' Tanimoto to the truth, single-feature re-ranking hit@1, and the "
            "softmax linear scorer's hit@1 with and without the analogue features, "
            "cross-validated by molecule; writes analogues, candidate features and a "
            "summary"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    unified: Path = Field(description="Run folder of probe_unified_list.py")
    features: Path = Field(description="Run folder of probe_candidate_features.py")


def clean(intensities: np.ndarray) -> np.ndarray:
    peak = intensities.max(axis=1, keepdims=True)
    kept = (intensities > 0) & (intensities >= FLOOR * peak)
    shares = np.where(kept, intensities, 0).astype(np.float64)
    shares /= shares.sum(axis=1, keepdims=True).clip(min=1e-12)
    logs = np.log(np.where(shares > 0, shares, 1.0))
    entropy = -(shares * logs).sum(axis=1)
    weight = np.where(entropy < 3.0, 0.25 + 0.25 * entropy, 1.0)
    shares = np.where(kept, np.exp(logs * weight[:, None]), 0.0)
    return shares / shares.sum(axis=1, keepdims=True).clip(min=1e-12)


def xlogx(values: np.ndarray) -> np.ndarray:
    return values * np.log(np.where(values > 0, values, 1.0))


def build_index(coordinates: np.ndarray, shares: np.ndarray) -> dict:
    owners, places = np.nonzero(shares > 0)
    values = coordinates[owners, places].astype(np.float64)
    bins = np.floor((values + OFFSET) / TOLERANCE).astype(np.int64)
    order = np.argsort(bins, kind="stable")
    bins = bins[order]
    weights = shares[owners, places][order]
    return {
        "starts": np.searchsorted(bins, np.arange(int(bins[-1]) + 3)),
        "values": values[order],
        "weights": weights,
        "entropy": xlogx(weights),
        "owners": owners[order].astype(np.int32),
    }


def matched(
    index: dict, values: np.ndarray, weights: np.ndarray, allowed
) -> np.ndarray:
    starts = index["starts"]
    bins = np.floor((values + OFFSET) / TOLERANCE).astype(np.int64)
    low = starts[np.clip(bins - 1, 0, len(starts) - 1)]
    high = starts[np.clip(bins + 2, 0, len(starts) - 1)]
    lengths = high - low
    total = int(lengths.sum())
    reach = len(allowed)
    if total == 0:
        return np.zeros(reach)
    peaks = np.repeat(np.arange(len(values)), lengths)
    positions = np.repeat(low - np.cumsum(lengths) + lengths, lengths) + np.arange(
        total
    )
    owners = index["owners"][positions]
    keep = allowed[owners] & (
        np.abs(index["values"][positions] - values[peaks]) <= TOLERANCE
    )
    peaks, positions, owners = peaks[keep], positions[keep], owners[keep]
    first = weights[peaks]
    second = index["weights"][positions]
    gain = xlogx(first + second) - xlogx(first) - index["entropy"][positions]
    for side in range(2):
        key = positions if side == 0 else owners.astype(np.int64) * len(values) + peaks
        order = np.lexsort((-gain, key))
        key, gain, owners, peaks, positions = (
            item[order] for item in (key, gain, owners, peaks, positions)
        )
        single = np.ones(len(key), dtype=bool)
        single[1:] = key[1:] != key[:-1]
        gain, owners, peaks, positions = (
            item[single] for item in (gain, owners, peaks, positions)
        )
    return np.bincount(owners, weights=gain, minlength=reach) / np.log(4.0)


def molecule_analogues(item: tuple) -> tuple:
    target, spectra = item
    masses = SHARED["masses"]
    window = np.abs(masses - target) <= WINDOW
    best = np.zeros(len(masses))
    for mzs, shares, positive in spectra:
        allowed = window & (SHARED["positive"] == positive)
        direct = matched(SHARED["direct"], mzs, shares, allowed)
        shifted = matched(SHARED["loss"], target - mzs, shares, allowed)
        np.maximum(best, np.maximum(direct, shifted), out=best)
    found = np.flatnonzero(best > 0)
    found = found[np.argsort(-best[found], kind="stable")]
    structures = SHARED["structures"][found]
    _, first = np.unique(structures, return_index=True)
    first = np.sort(first)[:ANALOGUES]
    return structures[first], best[found][first].clip(max=1.0)


def unpack(packed: np.ndarray, bits: int) -> np.ndarray:
    return np.unpackbits(packed, axis=1)[:, :bits].astype(np.float32)


def tanimoto(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    shared = first @ second.T
    union = first.sum(1)[:, None] + second.sum(1)[None, :] - shared
    return shared / np.maximum(union, 1.0)


def analogue_features(similarity: np.ndarray, sims: np.ndarray) -> np.ndarray:
    if similarity.shape[1] == 0:
        return np.zeros((similarity.shape[0], len(ANALOGUE_FEATURES)))
    strong = sims**POWER
    return np.column_stack(
        [
            (similarity * strong).max(1),
            (similarity * sims).max(1),
            similarity.max(1),
            (similarity * strong).sum(1) / max(strong.sum(), 1e-12),
            similarity[:, 0],
        ]
    )


def scorer_hits(frame: pl.DataFrame, names: tuple, softmax_fit) -> pl.DataFrame:
    raw = frame.select(names).to_numpy().astype(np.float64)
    groups = frame["group"].to_numpy()
    labels = frame["truth"].to_numpy().astype(np.float64)
    usable = frame["reachable"].to_numpy()
    folds = groups % FOLDS
    scores = np.zeros(len(raw))
    for fold in range(FOLDS):
        train, held = (folds != fold) & usable, folds == fold
        mean, scale = raw[train].mean(0), raw[train].std(0) + 1e-9
        weights = softmax_fit(
            (raw[train] - mean) / scale, groups[train], labels[train], STEPS
        )
        scores[held] = ((raw[held] - mean) / scale) @ weights
    return (
        frame.with_columns(learned=pl.Series(scores))
        .filter("reachable")
        .with_columns(
            place=pl.col("learned")
            .rank("ordinal", descending=True)
            .over("structure", "library")
        )
        .filter("truth")
    )


def main() -> None:
    from enveda_casmi.training.lightning import fold_rows
    from enveda_casmi.training.runs import write_run
    from scripts.adhoc.probe_candidate_features import (
        FEATURES,
        auc,
        group_first,
        softmax_fit,
    )

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    rows = pl.read_parquet(args.unified / "rows.parquet").filter(
        pl.col("class") == "class 2"
    )
    train, validation, _ = fold_rows(config, 0)
    positive = pl.col("adduct_id").is_in(np.flatnonzero(POSITIVE).tolist())
    representatives = (
        train.with_columns(positive=positive)
        .sort(
            ["structure", "positive", "timstof", "count", "row"],
            descending=[False, False, True, True, False],
        )
        .unique(["structure", "positive"], keep="first", maintain_order=True)
        .sort("row")
    )
    mz_store = np.load(config.spectra_dir / "mzs.npy", mmap_mode="r")
    intensity_store = np.load(config.spectra_dir / "intensities.npy", mmap_mode="r")
    reference_rows = representatives["row"].to_numpy()
    reference_mzs = np.asarray(mz_store[reference_rows])
    reference_shares = clean(np.asarray(intensity_store[reference_rows]))
    masses = representatives["neutral_mass"].to_numpy()
    SHARED["masses"] = masses
    SHARED["positive"] = representatives["positive"].to_numpy()
    SHARED["structures"] = representatives["structure"].to_numpy()
    SHARED["direct"] = build_index(reference_mzs, reference_shares)
    SHARED["loss"] = build_index(masses[:, None] - reference_mzs, reference_shares)
    del reference_mzs, reference_shares
    queries = (
        validation.join(
            rows.select("structure", pl.col("library").alias("ingest_lib")),
            on=["structure", "ingest_lib"],
        )
        .sort("count", "row", descending=[True, False])
        .with_columns(positive=positive)
    )
    molecules = (
        queries.group_by("structure", "ingest_lib", maintain_order=True)
        .agg(
            pl.col("neutral_mass").median().alias("target"),
            pl.col("row").head(QUERIES),
            pl.col("positive").head(QUERIES),
        )
        .sort("structure", "ingest_lib")
    )
    items = []
    for molecule in molecules.iter_rows(named=True):
        spectrum_rows = np.array(molecule["row"])
        order = np.argsort(spectrum_rows)
        spectrum_rows = spectrum_rows[order]
        positives = np.array(molecule["positive"])[order]
        mzs = np.asarray(mz_store[spectrum_rows])
        shares = clean(np.asarray(intensity_store[spectrum_rows]))
        spectra = [
            (
                mzs[k][shares[k] > 0].astype(np.float64),
                shares[k][shares[k] > 0],
                positives[k],
            )
            for k in range(len(spectrum_rows))
            if (shares[k] > 0).any()
        ]
        items.append((molecule["target"], spectra))
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        found = list(
            tqdm(
                pool.imap(molecule_analogues, items, chunksize=4),
                total=len(items),
                desc="analogues",
            )
        )
    analogues = molecules.select(
        "structure", pl.col("ingest_lib").alias("library"), "target"
    ).with_columns(
        analogue_structures=pl.Series([item[0].tolist() for item in found]),
        analogue_similarities=pl.Series([item[1].tolist() for item in found]),
    )
    analogues.write_parquet(run_dir / "analogues.parquet")
    bits = config.fingerprint.bits
    labelled_packed = np.load(config.structures_dir / FINGERPRINTS)
    candidates = pl.read_parquet(args.features / "candidates.parquet")
    pool_ids = np.unique(candidates.filter("pool")["id"].to_numpy())
    graphs = CompactGraphs(config.pretraining_dir, bits)
    pool_packed = np.concatenate(
        [
            np.packbits(
                graphs.fingerprints(pool_ids[start : start + CHUNK]).astype(np.uint8),
                axis=1,
            )
            for start in range(0, len(pool_ids), CHUNK)
        ]
    )
    pool_place = {int(item): index for index, item in enumerate(pool_ids)}
    priors = {
        True: (
            np.load(config.pretraining_dir / "coconut.npy", mmap_mode="r"),
            np.load(config.pretraining_dir / "cids.npy", mmap_mode="r"),
        ),
        False: (
            np.load(config.structures_dir / "coconut.npy"),
            np.load(config.structures_dir / "cids.npy"),
        ),
    }
    candidates = candidates.sort("structure", "library", "rank")
    lookup = {
        (row["structure"], row["library"]): row
        for row in analogues.iter_rows(named=True)
    }
    extra = {
        name: np.zeros(candidates.height)
        for name in ANALOGUE_FEATURES + FOREIGN_FEATURES
    }
    coconut = np.zeros(candidates.height)
    cid = np.zeros(candidates.height)
    truth_rows = []
    starts = np.flatnonzero(
        np.diff(
            candidates.select(pl.struct("structure", "library").rank("dense"))
            .to_series()
            .to_numpy(),
            prepend=-1,
        )
    )
    bounds = np.append(starts, candidates.height)
    pools = candidates["pool"].to_numpy()
    ids = candidates["id"].to_numpy()
    structures = candidates["structure"].to_numpy()
    libraries = candidates["library"].to_list()
    for start, stop in tqdm(
        itertools.pairwise(bounds), total=len(starts), desc="features"
    ):
        packed = np.stack(
            [
                pool_packed[pool_place[int(ids[k])]]
                if pools[k]
                else labelled_packed[ids[k]]
                for k in range(start, stop)
            ]
        )
        for k in range(start, stop):
            membership, numbers = priors[bool(pools[k])]
            coconut[k] = float(membership[ids[k]])
            cid[k] = np.log10(float(numbers[ids[k]])) if numbers[ids[k]] > 0 else 9.0
        own = unpack(packed, bits)
        entry = lookup[(int(structures[start]), libraries[start])]
        neighbours = np.array(entry["analogue_structures"], dtype=np.int64)
        sims = np.array(entry["analogue_similarities"])
        neighbour_bits = unpack(labelled_packed[neighbours], bits)
        similarity = tanimoto(own, neighbour_bits)
        values = analogue_features(similarity, sims)
        foreign = analogue_features(np.where(similarity >= SAME, 0.0, similarity), sims)
        for column, name in enumerate(ANALOGUE_FEATURES):
            extra[name][start:stop] = values[:, column]
            extra[f"{name}_foreign"][start:stop] = foreign[:, column]
    for entry in analogues.iter_rows(named=True):
        neighbours = np.array(entry["analogue_structures"], dtype=np.int64)
        truth = unpack(labelled_packed[[entry["structure"]]], bits)
        similarity = (
            tanimoto(truth, unpack(labelled_packed[neighbours], bits))[0]
            if len(neighbours)
            else np.zeros(0)
        )
        sims = np.array(entry["analogue_similarities"])
        truth_rows.append(
            {
                "top_similarity": sims[0] if len(sims) else 0.0,
                "top_tanimoto": similarity[0] if len(similarity) else 0.0,
                "best_tanimoto_5": similarity[:5].max() if len(similarity) else 0.0,
                "best_tanimoto_80": similarity.max() if len(similarity) else 0.0,
                "count": len(neighbours),
            }
        )
    truths = pl.DataFrame(truth_rows).with_columns(
        novel=analogues.join(
            rows.select("structure", "library", "novel"),
            on=["structure", "library"],
            maintain_order="left",
        )["novel"]
    )
    frame = candidates.with_columns(
        in_coconut=pl.Series(coconut),
        log10_cid=pl.Series(cid),
        **{name: pl.Series(values) for name, values in extra.items()},
    )
    frame.write_parquet(run_dir / "candidates.parquet")
    reachable = frame.group_by("structure", "library").agg(
        pl.col("truth").any().alias("reachable")
    )
    frame = (
        frame.join(reachable, on=["structure", "library"])
        .sort("structure", "library", "rank")
        .with_columns(group=pl.struct("structure", "library").rank("dense"))
    )
    present = frame.filter("reachable")
    absent = frame.filter(~pl.col("truth"))
    nearby = truths.filter(pl.col("count") > 0)
    lines = [
        "# Analogue channel",
        "",
        f"lists {args.unified}; features {args.features}",
        "",
        (
            f"{analogues.height} fold-0 class-2 molecules; references: one training "
            f"spectrum per structure and polarity ({representatives.height:,}, timsTOF "
            f"first, then most peaks), ±{WINDOW:.0f} Da of the molecule's median neutral "
            f"mass; up to {QUERIES} query spectra per molecule; entropy similarity "
            f"(tolerance {TOLERANCE} Da, entropy weighting), max of direct and shifted by "
            f"the neutral-mass difference; top {ANALOGUES} structures kept."
        ),
        "",
        "## Analogues against the truth",
        "",
        "| Molecules | count | top similarity | Tanimoto of the top analogue | best of top 5 | best of top 80 | best of top 80 ≥ .7 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, part in (
        ("all with analogues", nearby),
        ("novel", nearby.filter("novel")),
        ("not novel", nearby.filter(~pl.col("novel"))),
    ):
        lines.append(
            f"| {name} | {part.height} | {part['top_similarity'].median():.3f} | "
            f"{part['top_tanimoto'].mean():.3f} | {part['best_tanimoto_5'].mean():.3f} | "
            f"{part['best_tanimoto_80'].mean():.3f} | {(part['best_tanimoto_80'] >= 0.7).mean():.3f} |"
        )
    lines += [
        "",
        "## Single features",
        "",
        (
            f"Top 25 fingerprint-list candidates of {frame['group'].n_unique()} molecules; "
            f"truth in the list for {present['group'].n_unique()}."
        ),
        "",
        "| Feature | re-ranking hit@1, truth in list ↑ | AUC of the best value, class 2 against class 3 ↑ |",
        "|---|---|---|",
    ]
    for name in ("cosine", *ANALOGUE_FEATURES, *FOREIGN_FEATURES):
        best_two = frame.group_by("group").agg(pl.col(name).max())
        best_three = absent.group_by("group").agg(pl.col(name).max())
        lines.append(
            f"| {name} | {group_first(present, name, True)['truth'].mean():.3f} | "
            f"{auc(best_two[name].to_numpy(), best_three[name].to_numpy()):.3f} |"
        )
    sets = {
        "ten features": FEATURES,
        "ten + analogue": FEATURES + ANALOGUE_FEATURES,
        "ten + priors": FEATURES + PRIORS,
        "ten + priors + analogue": FEATURES + PRIORS + ANALOGUE_FEATURES,
        "ten + priors + analogue (self dropped)": FEATURES + PRIORS + FOREIGN_FEATURES,
        "ten + priors + both analogue sets": FEATURES
        + PRIORS
        + ANALOGUE_FEATURES
        + FOREIGN_FEATURES,
        "ten + priors + analogue score only": FEATURES + PRIORS + ("analogue",),
    }
    novel_groups = set(frame.filter("novel")["group"].unique().to_list())
    natural_groups = set(
        frame.filter(pl.col("library") == "enveda-np-examples")["group"]
        .unique()
        .to_list()
    )
    lines += [
        "",
        "## Linear softmax scorer",
        "",
        f"Standardised features, {FOLDS}-fold by molecule, fitted on molecules whose truth is in the list.",
        "",
        "| Features | hit@1 ↑ | MRR within the list ↑ | hit@1 novel ↑ | hit@1 enveda-np-examples ↑ |",
        "|---|---|---|---|---|",
    ]
    for label, names in tqdm(sets.items(), desc="scorers"):
        ranked = scorer_hits(frame, names, softmax_fit)
        hits = ranked["place"] == 1
        groups = ranked["group"].to_list()
        novel = [hit for hit, group in zip(hits, groups) if group in novel_groups]
        natural = [hit for hit, group in zip(hits, groups) if group in natural_groups]
        lines.append(
            f"| {label} | {hits.mean():.3f} | {(1 / ranked['place']).mean():.3f} | "
            f"{np.mean(novel):.3f} ({len(novel)}) | {np.mean(natural):.3f} ({len(natural)}) |"
        )
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
