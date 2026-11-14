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
    ATOM_COUNTS,
    GRAPH_CODES,
    HYDROGENS,
    PARENT_CODES,
    STRUCTURES,
    CompactGraphs,
)
from enveda_casmi.formulas import EXACT_MASSES, FORMULA_SCALE

LISTED = 25
NEIGHBOURS = 5
FOLDS = 5
STEPS = 3000
RATE = 0.2
PENALTY = 1e-3
EPSILON = 1e-6
FEATURES = (
    "cosine",
    "bernoulli",
    "on_bit_log_p",
    "unexplained_mass",
    "tanimoto_top_bits",
    "formula_density",
    "mass_error_ppm",
    "spectral_neighbour_tanimoto",
    "on_bits",
    "heavy_atoms",
)


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Candidate-level match features of the fingerprint list, no "
            "network training: for each fold-0 validation molecule, its top 25 "
            "fingerprint-list candidates saved by probe_unified_list.py get features "
            "against the checkpoint's predicted bits and formula head (cosine, Bernoulli "
            "log-likelihood, mean log p over the candidate's on-bits, predicted mass "
            "outside them, Tanimoto to the top round(Σp) bits, formula log density, mass "
            "error, best Tanimoto to the spectral list's top structures, size). Reports "
            "each feature's re-ranking hit@1 and class 2 against class 3 AUC of its best "
            "value, and a softmax-over-candidates linear scorer cross-validated by "
            "structure; writes per-candidate features and a summary"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")
    unified: Path = Field(description="Run folder of probe_unified_list.py")


def pool_formulas(directory: Path, ids: np.ndarray) -> np.ndarray:
    codes = np.load(directory / GRAPH_CODES, mmap_mode="r")
    counts = np.load(directory / ATOM_COUNTS, mmap_mode="r")
    hydrogens = np.load(directory / HYDROGENS, mmap_mode="r")
    starts = np.concatenate(([0], np.cumsum(np.asarray(counts), dtype=np.int64)))
    heavy = len(EXACT_MASSES) - 1
    found = np.zeros((len(ids), heavy + 1), dtype=np.float64)
    found[:, 0] = np.asarray(hydrogens)[ids]
    for row, item in enumerate(ids):
        elements = np.asarray(codes[starts[item] : starts[item + 1]]).astype(np.int64)
        found[row, 1:] = np.bincount(elements // PARENT_CODES, minlength=heavy)
    return found


@torch.inference_mode()
def molecule_outputs(module, data, device):
    from enveda_casmi.data.dataset import batch_to

    dataset = data.validation_set
    logits, means, variances, masses, names = [], [], [], [], []
    for batch in tqdm(data.val_dataloader(), desc="molecules"):
        batch = batch_to(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            tokens = module.model.encoder(batch)
            mean, variance = module.model.predict_formula(tokens)
        logits.append(tokens.logits.float())
        means.append(mean.float())
        variances.append(variance.float())
        masses += batch["neutral_masses"].tolist()
        names += [
            (int(dataset.group_structures[group]), dataset.group_libraries[group])
            for group in batch["groups"].tolist()
        ]
    return (
        torch.cat(logits),
        torch.cat(means),
        torch.cat(variances),
        np.array(masses),
        {name: index for index, name in enumerate(names)},
    )


def tanimoto(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    shared = first @ second.T
    return shared / (first.sum(1, keepdim=True) + second.sum(1) - shared).clamp(min=1)


def softmax_fit(inputs, groups, labels, steps):
    weights = np.zeros(inputs.shape[1])
    starts = np.flatnonzero(np.diff(groups, prepend=-1))
    for _ in range(steps):
        scores = inputs @ weights
        peaks = np.maximum.reduceat(scores, starts)
        exps = np.exp(
            scores - np.repeat(peaks, np.diff(np.append(starts, len(scores))))
        )
        totals = np.add.reduceat(exps, starts)
        probabilities = exps / np.repeat(
            totals, np.diff(np.append(starts, len(scores)))
        )
        gradient = inputs.T @ (probabilities - labels) / len(starts)
        weights -= RATE * (gradient + PENALTY * weights)
    return weights


def group_first(frame: pl.DataFrame, column: str, descending: bool) -> pl.DataFrame:
    return (
        frame.sort(column, descending=descending)
        .group_by("structure", "library")
        .agg(pl.col("truth").first(), pl.col(column).first().alias("best"))
    )


def auc(positives: np.ndarray, negatives: np.ndarray) -> float:
    values = np.concatenate([positives, negatives])
    order = np.argsort(values, kind="stable")
    _, inverse, counts = np.unique(
        values[order], return_inverse=True, return_counts=True
    )
    ranks = np.empty(len(values))
    ranks[order] = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    wins = ranks[: len(positives)].sum() - len(positives) * (len(positives) + 1) / 2
    return float(wins / (len(positives) * len(negatives)))


def main() -> None:
    from enveda_casmi.training.lightning import MoleculeDataModule
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    device = torch.device("cuda")
    rows = pl.read_parquet(args.unified / "rows.parquet").filter(
        pl.col("class") == "class 2"
    )
    keys = pl.read_parquet(config.structures_dir / STRUCTURES, columns=["metric_key"])
    labelled = {key: index for index, key in enumerate(keys["metric_key"].to_list())}
    module = pool_prior.load_module(
        args.checkpoint, resolved, config.validation.molecules
    )
    module.to(device)
    memory = module.model.encoder.memory
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    memory.load_structures(config.structures_dir)
    same.build_banks(module.model.encoder, data.train_set)
    logits, means, variances, measured, places = molecule_outputs(module, data, device)
    candidates = []
    for row in rows.iter_rows(named=True):
        neighbours = [labelled[key] for key in row["spectral_keys"][:NEIGHBOURS]]
        for rank, (key, score) in enumerate(
            zip(
                row["fingerprint_keys"][:LISTED],
                row["fingerprint_scores"][:LISTED],
                strict=True,
            )
        ):
            candidates.append(
                {
                    "structure": row["structure"],
                    "library": row["library"],
                    "novel": row["novel"],
                    "position": places[(row["structure"], row["library"])],
                    "rank": rank,
                    "key": key,
                    "pool": key.startswith("pool"),
                    "id": int(key[4:]) if key.startswith("pool") else labelled[key],
                    "cosine": score,
                    "truth": key == row["answer"],
                    "neighbours": neighbours,
                }
            )
    frame = pl.DataFrame(candidates)
    graphs = CompactGraphs(config.pretraining_dir, config.fingerprint.bits)
    pool_rows = frame.with_row_index("row").filter("pool")
    labelled_rows = frame.with_row_index("row").filter(~pl.col("pool"))
    bits = torch.zeros(frame.height, config.fingerprint.bits, device=device)
    formulas = np.zeros((frame.height, len(EXACT_MASSES)))
    ids = pool_rows["id"].to_numpy()
    bits[torch.from_numpy(pool_rows["row"].to_numpy().astype(np.int64)).to(device)] = (
        torch.from_numpy(graphs.fingerprints(ids)).to(device)
    )
    formulas[pool_rows["row"].to_numpy()] = pool_formulas(config.pretraining_dir, ids)
    own = torch.from_numpy(labelled_rows["id"].to_numpy().astype(np.int64)).to(device)
    bits[
        torch.from_numpy(labelled_rows["row"].to_numpy().astype(np.int64)).to(device)
    ] = memory.unpack(own)
    formulas[labelled_rows["row"].to_numpy()] = (
        memory.formulas[own].double().cpu().numpy()
    )
    positions = torch.from_numpy(frame["position"].to_numpy().astype(np.int64)).to(
        device
    )
    probabilities = logits[positions].sigmoid().clamp(EPSILON, 1 - EPSILON)
    log_p, log_q = probabilities.log(), (1 - probabilities).log()
    on = bits.sum(dim=1)
    chosen = pool_prior.query_bits(probabilities).float()
    formula_tensor = torch.from_numpy(formulas).float().to(device)
    residual = formula_tensor / FORMULA_SCALE - means[positions]
    density = -0.5 * (
        residual**2 * (-variances[positions]).exp() + variances[positions]
    ).sum(1)
    masses = formulas @ EXACT_MASSES
    neighbour_lists = frame["neighbours"].to_list()
    best_neighbour = np.zeros(frame.height)
    for start in range(0, frame.height, 4096):
        part = slice(start, min(start + 4096, frame.height))
        flat = [item for items in neighbour_lists[part] for item in items]
        owners = np.repeat(
            np.arange(part.stop - part.start),
            [len(items) for items in neighbour_lists[part]],
        )
        if not flat:
            continue
        neighbour_bits = memory.unpack(torch.tensor(flat, device=device))
        candidate_bits = bits[part][torch.from_numpy(owners).to(device)]
        shared = (candidate_bits * neighbour_bits).sum(1)
        union = candidate_bits.sum(1) + neighbour_bits.sum(1) - shared
        values = (shared / union.clamp(min=1)).cpu().numpy()
        best = np.zeros(part.stop - part.start)
        np.maximum.at(best, owners, values)
        best_neighbour[part] = best
    measured_masses = measured[frame["position"].to_numpy()]
    features = {
        "cosine": frame["cosine"].to_numpy(),
        "bernoulli": ((bits * log_p + (1 - bits) * log_q).sum(1)).cpu().numpy(),
        "on_bit_log_p": ((bits * log_p).sum(1) / on.clamp(min=1)).cpu().numpy(),
        "unexplained_mass": (((1 - bits) * probabilities).sum(1)).cpu().numpy(),
        "tanimoto_top_bits": (
            (chosen * bits).sum(1)
            / (chosen.sum(1) + on - (chosen * bits).sum(1)).clamp(min=1)
        )
        .cpu()
        .numpy(),
        "formula_density": density.cpu().numpy(),
        "mass_error_ppm": np.abs(masses - measured_masses) / measured_masses * 1e6,
        "spectral_neighbour_tanimoto": best_neighbour,
        "on_bits": on.cpu().numpy(),
        "heavy_atoms": formulas[:, 1:].sum(1),
    }
    frame = frame.drop("neighbours").with_columns(
        **{name: pl.Series(values) for name, values in features.items()}
    )
    frame.write_parquet(run_dir / "candidates.parquet")
    reachable = frame.group_by("structure", "library").agg(
        pl.col("truth").any().alias("reachable")
    )
    frame = frame.join(reachable, on=["structure", "library"])
    present = frame.filter("reachable")
    absent = frame.filter(~pl.col("truth"))
    lines = [
        "# Candidate match features",
        "",
        f"encoder {args.checkpoint}; lists {args.unified}",
        "",
        (
            f"{rows.height} fold-0 molecules, top {LISTED} fingerprint-list candidates "
            f"each ({frame.height}); truth in the list for {present['structure'].n_unique()} "
            "molecules. mass_error_ppm: against the molecule's median measured neutral "
            "mass. Class 2: the full list; class 3: the list without the truth."
        ),
        "",
        "| Feature | re-ranking hit@1, truth in list ↑ | AUC of the best value, class 2 against class 3 ↑ |",
        "|---|---|---|",
    ]
    directions = {"mass_error_ppm": False, "unexplained_mass": False}
    for name in FEATURES:
        descending = directions.get(name, True)
        first = group_first(present, name, descending)
        sign = 1 if descending else -1
        best_two = frame.group_by("structure", "library").agg(
            (pl.col(name) * sign).max()
        )
        best_three = absent.group_by("structure", "library").agg(
            (pl.col(name) * sign).max()
        )
        lines.append(
            f"| {name}{'' if descending else ' (lower first)'} | {first['truth'].mean():.3f} | "
            f"{auc(best_two[name].to_numpy(), best_three[name].to_numpy()):.3f} |"
        )
    frame = frame.sort("structure", "library", "rank")
    groups = (
        frame.select(pl.struct("structure", "library").rank("dense"))
        .to_series()
        .to_numpy()
    )
    raw = frame.select(FEATURES).to_numpy().astype(np.float64)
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
    scored = frame.with_columns(learned=pl.Series(scores))
    present = scored.filter("reachable")
    first = group_first(present, "learned", True)
    ranked = present.with_columns(
        place=pl.col("learned")
        .rank("ordinal", descending=True)
        .over("structure", "library")
    ).filter("truth")
    with_truth = scored.group_by("structure", "library").agg(
        pl.col("learned").max().alias("top"),
        (
            pl.col("learned").max() - pl.col("learned").sort(descending=True).get(1)
        ).alias("margin"),
    )
    without = (
        scored.filter(~pl.col("truth"))
        .group_by("structure", "library")
        .agg(
            pl.col("learned").max().alias("top"),
            (
                pl.col("learned").max() - pl.col("learned").sort(descending=True).get(1)
            ).alias("margin"),
        )
    )
    lines += [
        "",
        (
            f"Linear softmax scorer over the {len(FEATURES)} standardised features, "
            f"{FOLDS}-fold by molecule, fitted on molecules whose truth is in the list:"
        ),
        "",
        "| Ranking | molecules | hit@1 ↑ | MRR within the list ↑ |",
        "|---|---|---|---|",
        (
            f"| cosine (list order) | {ranked.height} | {group_first(present, 'cosine', True)['truth'].mean():.3f} | "
            f"{(1 / (present.filter('truth')['rank'] + 1)).mean():.3f} |"
        ),
        f"| learned | {ranked.height} | {first['truth'].mean():.3f} | {(1 / ranked['place']).mean():.3f} |",
        "",
        (
            f"Learned score as a class signal: AUC of the best score {auc(with_truth['top'].to_numpy(), without['top'].to_numpy()):.3f}, "
            f"of the best-minus-runner-up margin {auc(with_truth['margin'].to_numpy(), without['margin'].to_numpy()):.3f}."
        ),
    ]
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
