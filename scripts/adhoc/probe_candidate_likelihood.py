from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from rdkit import Chem
from tqdm import tqdm

import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_same_molecule as same
from enveda_casmi.chemistry import formula_counts, graph_hydrogens, graph_of
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import STRUCTURES, CompactGraphs, batch_to, pad_graphs
from enveda_casmi.formulas import FORMULA_SCALE
from enveda_casmi.inference.retrieval import graph_smiles
from enveda_casmi.modeling.tokens import ConditionedTokens

FINGERPRINT_KEPT = 6
SCORED = 5
NOVO_KEPT = 5
STEPS = (5, 10, 15, 20, 25)
SEEDS = (0, 1)
GRAPH_BATCH = 256
SCORES = ("likelihood", "per pair")


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Decoder likelihood of database and generated candidates, no "
            "training: for each fold-0 validation molecule, the top fingerprint-list "
            "candidates and the top de novo candidates saved by probe_unified_list.py are "
            "scored by the checkpoint's denoiser, conditioned on the molecule's tokens: "
            "the mean over fixed noise levels and seeds of the clean bonds' and "
            "hydrogens' log-probabilities, plus the formula head's log density. Reports "
            "AUCs for simulated class 2 against class 3 of the best database likelihood "
            "and its margin over the best generated one, and hit@1 of re-ranking the "
            "database candidates by likelihood; writes per-candidate scores and a summary"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")
    unified: Path = Field(description="Run folder of probe_unified_list.py")


def graph_arrays(smiles: str | None, config):
    molecule = None if smiles is None else Chem.MolFromSmiles(smiles)
    described = None if molecule is None else graph_of(molecule, config.graph)
    if described is None:
        return None
    atoms = np.frombuffer(described[0], dtype=np.uint8).astype(np.int64)
    edges = np.frombuffer(described[1], dtype=np.uint8).astype(np.int64).reshape(-1, 3)
    return atoms, edges, formula_counts(molecule)


@torch.inference_mode()
def molecule_tokens(module, data, device):
    dataset = data.validation_set
    parts, names = [], []
    for batch in tqdm(data.val_dataloader(), desc="tokens"):
        batch = batch_to(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            parts.append(module.model.encoder(batch))
        names += [
            (int(dataset.group_structures[group]), dataset.group_libraries[group])
            for group in batch["groups"].tolist()
        ]
    return ConditionedTokens.concatenate(parts), {
        name: index for index, name in enumerate(names)
    }


@torch.inference_mode()
def likelihoods(model, tokens, candidates: pl.DataFrame, config) -> np.ndarray:
    device = tokens.values.device
    diffusion = model.diffusion
    means, log_variances = model.predict_formula(tokens)
    graphs = candidates["graph"].to_list()
    order = np.argsort([len(item[0]) for item in graphs], kind="stable")
    scores = np.full((len(graphs), 2), np.nan)
    owners_all = candidates["position"].to_numpy()
    for start in tqdm(range(0, len(order), GRAPH_BATCH), desc="likelihood"):
        chosen = order[start : start + GRAPH_BATCH]
        atoms, mask, bonds = pad_graphs([graphs[item][:2] for item in chosen])
        formulas = np.stack([graphs[item][2] for item in chosen])
        hydrogens = graph_hydrogens(atoms, bonds, mask, formulas[:, 0])
        atoms, mask, bonds = (
            torch.from_numpy(item).to(device) for item in (atoms, mask, bonds)
        )
        hydrogens = torch.from_numpy(hydrogens).to(device)
        formulas = torch.from_numpy(formulas.astype(np.float32)).to(device)
        owners = torch.from_numpy(owners_all[chosen].astype(np.int64)).to(device)
        selected = tokens.select(owners)
        pairs = diffusion.pair_mask(mask).triu(1)
        total = torch.zeros(len(chosen), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            condition = model.denoiser.prepare(selected)
            for step in STEPS:
                for seed in SEEDS:
                    torch.manual_seed(seed * 1000 + step)
                    steps = torch.full((len(chosen),), step, device=device)
                    noisy = diffusion.noise(bonds, steps, mask)
                    noisy_hydrogens = diffusion.noise_hydrogens(
                        hydrogens, atoms, steps, mask
                    )
                    logits, hydrogen_logits = model.denoiser(
                        atoms,
                        noisy,
                        noisy_hydrogens,
                        steps / diffusion.steps,
                        formulas,
                        condition,
                        mask,
                    )
                    bond_terms = -F.cross_entropy(
                        logits.float().flatten(0, 2), bonds.flatten(), reduction="none"
                    ).view_as(pairs)
                    hydrogen_terms = -F.cross_entropy(
                        hydrogen_logits.float().flatten(0, 1),
                        hydrogens.flatten(),
                        reduction="none",
                    ).view_as(mask)
                    total += (bond_terms * pairs).sum(dim=(1, 2)) + (
                        hydrogen_terms * mask
                    ).sum(dim=1)
        total /= len(STEPS) * len(SEEDS)
        residual = formulas / FORMULA_SCALE - means[owners].float()
        variance = log_variances[owners].float()
        formula = -0.5 * (residual**2 * (-variance).exp() + variance).sum(dim=1)
        scores[chosen, 0] = (total + formula).cpu().numpy()
        scores[chosen, 1] = (total / pairs.sum(dim=(1, 2)).clamp(min=1)).cpu().numpy()
    return scores


def auc(positives: np.ndarray, negatives: np.ndarray) -> float:
    positives, negatives = (
        positives[np.isfinite(positives)],
        negatives[np.isfinite(negatives)],
    )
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
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
    )
    labelled = dict(
        zip(
            structures["metric_key"].to_list(),
            structures["smiles"].to_list(),
            strict=True,
        )
    )
    pool_ids = sorted(
        {
            int(key[4:])
            for keys in rows["fingerprint_keys"].to_list()
            for key in keys[:FINGERPRINT_KEPT]
            if key.startswith("pool")
        }
    )
    decoded = dict(
        zip(
            pool_ids,
            graph_smiles(
                CompactGraphs(config.pretraining_dir, config.fingerprint.bits),
                np.array(pool_ids, dtype=np.int64),
            ),
            strict=True,
        )
    )
    module = pool_prior.load_module(
        args.checkpoint, resolved, config.validation.molecules
    )
    module.to(device)
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    module.model.encoder.memory.load_structures(config.structures_dir)
    same.build_banks(module.model.encoder, data.train_set)
    tokens, places = molecule_tokens(module, data, device)
    candidates = []
    for row in rows.iter_rows(named=True):
        position = places[(row["structure"], row["library"])]
        for rank, key in enumerate(row["fingerprint_keys"][:FINGERPRINT_KEPT]):
            smiles = decoded[int(key[4:])] if key.startswith("pool") else labelled[key]
            candidates.append(
                (
                    row["structure"],
                    row["library"],
                    position,
                    "fingerprint",
                    rank,
                    key,
                    smiles,
                )
            )
        for rank, (key, smiles) in enumerate(
            zip(
                row["novo_keys"][:NOVO_KEPT],
                row["novo_smiles"][:NOVO_KEPT],
                strict=True,
            )
        ):
            candidates.append(
                (row["structure"], row["library"], position, "novo", rank, key, smiles)
            )
    frame = pl.DataFrame(
        candidates,
        schema=["structure", "library", "position", "list", "rank", "key", "smiles"],
        orient="row",
    )
    graphs = [graph_arrays(smiles, config) for smiles in frame["smiles"].to_list()]
    keep = np.array([item is not None for item in graphs])
    frame = frame.filter(pl.Series(keep)).with_columns(
        graph=pl.Series([item for item in graphs if item is not None], dtype=pl.Object)
    )
    scores = likelihoods(module.model, tokens, frame, config)
    frame = frame.drop("graph").with_columns(
        likelihood=pl.Series(scores[:, 0]), **{"per pair": pl.Series(scores[:, 1])}
    )
    frame.write_parquet(run_dir / "candidates.parquet")
    answers = rows.select("structure", "library", "answer", "novel")
    frame = frame.join(answers, on=["structure", "library"]).with_columns(
        truth=pl.col("key") == pl.col("answer")
    )
    lines = [
        "# Decoder likelihood of candidates",
        "",
        f"encoder {args.checkpoint}; lists {args.unified}",
        "",
        (
            f"{rows.height} fold-0 molecules; up to {FINGERPRINT_KEPT} fingerprint-list "
            f"and {NOVO_KEPT} de novo candidates each ({frame.height} scored). Likelihood: "
            f"mean over noise steps {STEPS} and seeds {SEEDS} of the summed clean-bond "
            "and hydrogen log-probabilities under the denoiser, plus the formula head's "
            "Gaussian log density; per pair: the denoising part divided by the atom "
            "pairs. Simulated class 2 keeps the truth in the fingerprint list, class 3 "
            f"drops it; the top {SCORED} remaining database candidates are compared."
        ),
        "",
        "| Feature | AUC, class 2 against class 3 ↑ |",
        "|---|---|",
    ]
    features = {}
    for score in SCORES:
        database = frame.filter(pl.col("list") == "fingerprint")
        novo = (
            frame.filter(pl.col("list") == "novo")
            .group_by("structure", "library")
            .agg(pl.col(score).max().alias("novo_best"))
        )
        for name, part in (
            ("class 2", database),
            ("class 3", database.filter(~pl.col("truth"))),
        ):
            best = (
                part.sort("rank")
                .group_by("structure", "library")
                .agg(
                    pl.col(score).head(SCORED).max().alias("best"),
                    pl.col(score).first().alias("top"),
                )
                .join(novo, on=["structure", "library"], how="left")
                .with_columns(margin=pl.col("best") - pl.col("novo_best"))
            )
            features[(score, name)] = best
    for score in SCORES:
        for feature in ("best", "top", "margin"):
            lines.append(
                f"| {score}: {feature} | "
                f"{auc(features[(score, 'class 2')][feature].to_numpy(), features[(score, 'class 3')][feature].to_numpy()):.3f} |"
            )
    lines += [
        "",
        (
            "Re-ranking the database candidates of class 2 whose truth is among the top "
            f"{SCORED} by cosine:"
        ),
        "",
        "| Order | molecules | hit@1 ↑ |",
        "|---|---|---|",
    ]
    database = frame.filter(pl.col("list") == "fingerprint", pl.col("rank") < SCORED)
    reachable = (
        database.group_by("structure", "library")
        .agg(pl.col("truth").any())
        .filter("truth")
    )
    database = database.join(
        reachable.select("structure", "library"), on=["structure", "library"]
    )
    count = reachable.height
    for name, column, descending in (
        ("predicted-fingerprint cosine", "rank", False),
        ("likelihood", "likelihood", True),
        ("per-pair likelihood", "per pair", True),
    ):
        first = (
            database.sort(column, descending=descending)
            .group_by("structure", "library")
            .agg(pl.col("truth").first())
        )
        lines.append(f"| {name} | {count} | {first['truth'].mean():.3f} |")
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
