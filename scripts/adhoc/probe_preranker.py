import json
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
from enveda_casmi.data.dataset import batch_to
from enveda_casmi.inference.retrieval import (
    RetrievalPool,
    formula_masses,
    prior_columns,
    prior_features,
    window,
)

FEATURES = (
    "cosine",
    "bernoulli",
    "mass_error",
    "coconut",
    "log_cid",
    "substances",
    "articles",
)
DEPTHS = (25, 100, 250, 500, 1000)
FOLDS = 5
EPOCHS = 400
RATE = 0.05
CHUNK = 32_768
EPSILON = 1e-6


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Pre-ranking of all database candidates in the mass window, no "
            "network training: for each fold-0 validation molecule, every labelled and "
            "pool structure within the mass tolerance of its measured neutral mass gets "
            "cheap features (predicted-bit cosine and Bernoulli log-likelihood, mass error, "
            "COCONUT, lowest CID, PubChem substance and PubMed counts); a linear softmax "
            "pre-ranker is fitted 5-fold by structure; reports the truth's recall within "
            "several depths against cosine alone; writes the pre-ranker fitted on all "
            "molecules as preranker.json"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")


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
    module = pool_prior.load_module(
        args.checkpoint, resolved, config.validation.molecules
    )
    module.to(device)
    memory = module.model.encoder.memory
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    memory.load_structures(config.structures_dir)
    same.cached_banks(
        module.model.encoder, data.bank_set, args.checkpoint, config.paths.output_root
    )
    dataset = data.validation_set
    probabilities, masses, truths = [], [], []
    with torch.inference_mode():
        for batch in tqdm(data.val_dataloader(), desc="molecules"):
            batch = batch_to(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                tokens = module.model.encoder(batch)
            probabilities.append(
                tokens.logits.float().sigmoid().clamp(EPSILON, 1 - EPSILON)
            )
            masses += batch["neutral_masses"].tolist()
            truths += dataset.group_structures[batch["groups"].cpu().numpy()].tolist()
    probabilities = torch.cat(probabilities)
    masses = np.array(masses)
    tolerance = config.generation.mass_tolerance_ppm
    pool = RetrievalPool(
        config.pretraining_dir,
        config.retrieval_dir,
        config.fingerprint.bits,
        device,
    )
    pool_mass = pool.masses
    pool_order = np.argsort(pool_mass, kind="stable")
    labelled_mass = formula_masses(memory.formulas).cpu().numpy()
    labelled_order = np.argsort(labelled_mass, kind="stable")
    pool_lows, pool_highs = window(pool_mass[pool_order], masses, tolerance)
    own_lows, own_highs = window(labelled_mass[labelled_order], masses, tolerance)
    log_p = probabilities.log()
    log_q = (1 - probabilities).log()
    unit = probabilities / probabilities.norm(dim=1, keepdim=True)
    rows = []
    with torch.inference_mode():
        for index in tqdm(range(len(masses)), desc="windows"):
            labelled_ids = labelled_order[own_lows[index] : own_highs[index]]
            pool_ids = pool_order[pool_lows[index] : pool_highs[index]]
            for source, ids in (("labelled", labelled_ids), ("pool", pool_ids)):
                for start in range(0, len(ids), CHUNK):
                    part = ids[start : start + CHUNK]
                    if source == "labelled":
                        bits = memory.unpack(torch.from_numpy(part).to(device))
                        candidate_mass = labelled_mass[part]
                        priors = prior_columns(config.retrieval_dir / "labelled", part)
                    else:
                        bits = torch.from_numpy(pool.fingerprints(part)).to(device)
                        candidate_mass = pool_mass[part]
                        priors = prior_features(pool.priors(part))
                    cosine = (bits @ unit[index]) / bits.sum(1).sqrt().clamp(min=1e-9)
                    bernoulli = (
                        bits @ (log_p[index] - log_q[index]) + log_q[index].sum()
                    )
                    rows.append(
                        np.column_stack(
                            [
                                np.full(len(part), index),
                                (part == truths[index]) & (source == "labelled"),
                                cosine.cpu().numpy(),
                                bernoulli.cpu().numpy(),
                                np.abs(candidate_mass - masses[index])
                                / masses[index]
                                * 1e6,
                                priors,
                            ]
                        )
                    )
    table = np.concatenate(rows)
    molecules, labels, inputs = table[:, 0].astype(np.int64), table[:, 1], table[:, 2:]
    structure_folds = np.unique(np.array(truths), return_inverse=True)[1] % FOLDS
    folds = structure_folds[molecules]
    present = np.zeros(len(masses), dtype=bool)
    present[molecules[labels > 0]] = True
    scores = np.zeros(len(inputs))
    features = torch.from_numpy(inputs).float().to(device)
    groups = torch.from_numpy(molecules).to(device)
    target = torch.from_numpy(labels).float().to(device)
    usable = torch.from_numpy(present[molecules]).to(device)
    count = len(masses)
    for fold in range(FOLDS):
        train = torch.from_numpy(folds != fold).to(device) & usable
        mean = features[train].mean(0)
        scale = features[train].std(0) + 1e-9
        scaled = (features - mean) / scale
        weights = torch.zeros(len(FEATURES), device=device, requires_grad=True)
        optimiser = torch.optim.Adam([weights], lr=RATE)
        for _ in range(EPOCHS):
            values = scaled[train] @ weights
            owners = groups[train]
            peaks = torch.full((count,), -1e9, device=device).scatter_reduce(
                0, owners, values.detach(), "amax"
            )
            totals = torch.zeros(count, device=device).index_add(
                0, owners, (values - peaks[owners]).exp()
            )
            chosen = torch.zeros(count, device=device).index_add(
                0, owners, values * target[train]
            )
            has = (
                torch.zeros(count, device=device).index_add(0, owners, target[train])
                > 0
            )
            loss = (totals.log() + peaks - chosen)[has].mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        held = torch.from_numpy(folds == fold).to(device)
        with torch.no_grad():
            scores[held.cpu().numpy()] = (scaled[held] @ weights).cpu().numpy()
    train = usable
    mean = features[train].mean(0)
    scale = features[train].std(0) + 1e-9
    scaled = (features - mean) / scale
    weights = torch.zeros(len(FEATURES), device=device, requires_grad=True)
    optimiser = torch.optim.Adam([weights], lr=RATE)
    for _ in range(EPOCHS):
        values = scaled[train] @ weights
        owners = groups[train]
        peaks = torch.full((count,), -1e9, device=device).scatter_reduce(
            0, owners, values.detach(), "amax"
        )
        totals = torch.zeros(count, device=device).index_add(
            0, owners, (values - peaks[owners]).exp()
        )
        chosen = torch.zeros(count, device=device).index_add(
            0, owners, values * target[train]
        )
        has = torch.zeros(count, device=device).index_add(0, owners, target[train]) > 0
        loss = (totals.log() + peaks - chosen)[has].mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    (run_dir / "preranker.json").write_text(
        json.dumps(
            {
                "features": list(FEATURES),
                "mean": mean.tolist(),
                "scale": scale.tolist(),
                "weights": weights.detach().tolist(),
            },
            indent=2,
        )
        + "\n"
    )
    frame = pl.DataFrame(
        {
            "molecule": molecules,
            "truth": labels > 0,
            "cosine": inputs[:, 0],
            "learned": scores,
        }
    )
    lines = [
        "# Pre-ranker",
        "",
        (
            f"{count} fold-0 molecules, {len(inputs):,} window candidates "
            f"(median {np.median(np.bincount(molecules)):.0f}); truth in the window "
            f"for {present.mean():.3f}"
        ),
        "",
        "| Pre-ranking | " + " | ".join(f"recall@{depth} ↑" for depth in DEPTHS) + " |",
        "|---|" + "---|" * len(DEPTHS),
    ]
    for name in ("cosine", "learned"):
        ranked = frame.with_columns(
            place=pl.col(name).rank("ordinal", descending=True).over("molecule")
        ).filter("truth")
        places = ranked["place"].to_numpy()
        lines.append(
            f"| {name} | "
            + " | ".join(f"{(places <= depth).sum() / count:.3f}" for depth in DEPTHS)
            + " |"
        )
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
