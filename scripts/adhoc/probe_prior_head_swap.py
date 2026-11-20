from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig, load_config
from enveda_casmi.data.dataset import MoleculeDataset
from enveda_casmi.modeling.encoder import PRIOR_RANGE
from enveda_casmi.modeling.memory import EXCLUDED_SCORE, FETCHED, NEIGHBOURS
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.training.lightning import (
    PRECISION_BITS,
    RELATIVE_SIMILARITY,
    fold_rows,
)

BATCH = 128
BANK_CHUNK = 32768
QUERY_CHUNK = 4096
TIE_BREAK = 1e-6
THREADS = 4
KEYS = ["library", "structure"]


class SwapCLI(CLISettings):
    model_config = describe(
        "Splits the validation bit recall of finished encoder-only screens into the "
        "kNN neighbour prior and the bit predictor's head, on CPU and without "
        "re-encoding the bank: each last.ckpt holds the memory embeddings refreshed at "
        "its final validation. Per run it encodes the fold-0 validation molecules, "
        "searches the saved bank and stores the head scores and the prior per molecule "
        "(<output>/<run>-head.npy, -prior.npy); then prints top-64 bit recall "
        "(all / novel / relative) of the full readout against the logged rows, of the "
        "prior alone, of the head with the fingerprint marginal as the prior and of "
        "every head with every other run's prior. --stages adds the marginal-prior "
        "read of encoder.pt files"
    )

    runs: tuple[str, ...] = Field(
        description="Run ids of the screens under the output root, the base first"
    )
    stages: tuple[Path, ...] = Field(
        default=(), description="encoder.pt files to read with the marginal prior"
    )
    output: Path = Field(description="Folder to write")

    def cli_cmd(self) -> None:
        run(self)


def prior_logits(prior: np.ndarray) -> np.ndarray:
    clipped = np.clip(prior, *PRIOR_RANGE)
    return np.log(clipped) - np.log1p(-clipped)


def recall(scores: np.ndarray, fingerprints: np.ndarray) -> np.ndarray:
    chosen = np.argpartition(-scores, PRECISION_BITS, axis=1)[:, :PRECISION_BITS]
    hits = np.take_along_axis(fingerprints, chosen, 1).sum(axis=1)
    return hits / np.maximum(fingerprints.sum(axis=1), 1)


def parts(values: np.ndarray, novel: np.ndarray) -> str:
    return (
        f"{values.mean():.4f} / {values[novel].mean():.4f} / "
        f"{values[~novel].mean():.4f}"
    )


def paired(difference: np.ndarray) -> str:
    error = difference.std() / np.sqrt(len(difference))
    return f"{difference.mean():+.4f} ± {error:.4f}"


@torch.inference_mode()
def head_scores(
    model: MoleculeModel, batches: list[dict], bits: int, name: str
) -> tuple[np.ndarray, torch.Tensor]:
    encoder = model.encoder
    heads, queries = [], []
    for batch in tqdm(batches, desc=f"{name} encode"):
        tokens, padding, _, precursor = encoder.backbone_tokens(batch)
        empty = torch.zeros(batch["molecules"], bits)
        heads.append(
            encoder.predictor.logits(
                tokens,
                padding,
                batch["spectrum_molecule"],
                empty,
                batch["peak_tokens"],
            )
        )
        queries.append(encoder.memory.encode(precursor))
    return torch.cat(heads).numpy(), torch.cat(queries)


@torch.inference_mode()
def bank_search(
    queries: torch.Tensor, bank: torch.Tensor, name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    queries = queries.to(bank.dtype).float()
    values = torch.full((len(queries), FETCHED), -torch.inf)
    slots = torch.zeros((len(queries), FETCHED), dtype=torch.long)
    for start in tqdm(range(0, len(bank), BANK_CHUNK), desc=f"{name} search"):
        keys = bank[start : start + BANK_CHUNK].float()
        for first in range(0, len(queries), QUERY_CHUNK):
            part = slice(first, first + QUERY_CHUNK)
            scores = (queries[part] @ keys.T).to(bank.dtype).float()
            best = scores.topk(FETCHED, dim=1)
            merged = torch.cat([values[part], best.values], dim=1)
            places = torch.cat([slots[part], best.indices + start], dim=1)
            kept = merged.topk(FETCHED, dim=1)
            values[part] = kept.values
            slots[part] = places.gather(1, kept.indices)
    return values, slots


@torch.inference_mode()
def neighbour_priors(
    model: MoleculeModel,
    batches: list[dict],
    values: torch.Tensor,
    slots: torch.Tensor,
) -> np.ndarray:
    memory = model.encoder.memory
    earlier = torch.ones(FETCHED, FETCHED, dtype=torch.bool).tril(-1)
    priors = []
    first = 0
    for batch in batches:
        count = len(batch["spectrum_molecule"])
        scores = values[first : first + count]
        owners = memory.owners[slots[first : first + count]].long()
        first += count
        own = batch["spectrum_structures"].unsqueeze(1)
        repeated = ((owners.unsqueeze(2) == owners.unsqueeze(1)) & earlier).any(2)
        excluded = (owners == own) | (owners < 0) | repeated
        scores = scores.masked_fill(excluded, EXCLUDED_SCORE)
        order = scores.argsort(dim=1, descending=True)[:, :NEIGHBOURS]
        kept = scores.gather(1, order)
        found = owners.gather(1, order).masked_fill(kept == EXCLUDED_SCORE, -1)
        priors.append(
            memory.prior(found, kept, batch["spectrum_molecule"], batch["molecules"])
        )
    return torch.cat(priors).numpy()


def screen_model(config: ExperimentConfig, run_dir: Path) -> MoleculeModel:
    model = MoleculeModel(config).eval()
    state = torch.load(
        run_dir / "fold-0" / "checkpoints" / "last.ckpt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )["state_dict"]
    state = {
        key.removeprefix("model."): value
        for key, value in state.items()
        if key.startswith("model.")
    }
    loaded = model.load_state_dict(state, strict=False)
    if loaded.unexpected_keys or loaded.missing_keys:
        raise ValueError(f"checkpoint mismatch: {loaded}")
    model.encoder.memory.load_structures(config.structures_dir)
    return model


def stage_model(config: ExperimentConfig, weights: Path) -> MoleculeModel:
    model = MoleculeModel(config).eval()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    loaded = model.load_state_dict(state, strict=False)
    if loaded.unexpected_keys:
        raise ValueError(f"unknown weights: {loaded.unexpected_keys[:5]}")
    model.encoder.memory.load_structures(config.structures_dir)
    return model


def run(cli: SwapCLI) -> None:
    torch.set_num_threads(THREADS)
    cli.output.mkdir(parents=True, exist_ok=True)
    config = load_config(Path("outputs/training") / cli.runs[0] / "config.yaml")
    root = config.paths.output_root
    bits = config.fingerprint.bits
    _, validation, _ = fold_rows(config, 0)
    dataset = MoleculeDataset(validation, config, training=False)
    items = [dataset[index] for index in range(len(dataset))]
    batches = [
        dataset.collate(items[start : start + BATCH])
        for start in range(0, len(items), BATCH)
    ]
    fingerprints = torch.cat([batch["fingerprints"] for batch in batches]).numpy() > 0
    groups = np.concatenate([batch["groups"].numpy() for batch in batches])
    molecules = pl.DataFrame(
        {
            "library": [dataset.group_libraries[group] for group in groups],
            "structure": dataset.group_structures[groups],
        }
    )
    heads, priors, logged = {}, {}, {}
    marginal = None
    for name in cli.runs:
        model = screen_model(config, root / name)
        heads[name], queries = head_scores(model, batches, bits, name)
        values, slots = bank_search(queries, model.encoder.memory.embeddings, name)
        priors[name] = neighbour_priors(model, batches, values, slots)
        marginal = model.encoder.memory.marginal().numpy()
        np.save(cli.output / f"{name}-head.npy", heads[name].astype(np.float16))
        np.save(cli.output / f"{name}-prior.npy", priors[name])
        files = sorted((root / name / "fold-0" / "validation").glob("epoch-*.parquet"))
        logged[name] = molecules.join(pl.read_parquet(files[-1]), on=KEYS, how="left")
        del model
    molecules.write_parquet(cli.output / "molecules.parquet")
    novel = logged[cli.runs[0]]["nearest"].to_numpy() < RELATIVE_SIMILARITY
    direct = prior_logits(marginal)[None]
    alone = {
        name: recall(prior_logits(prior) + TIE_BREAK * prior, fingerprints)
        for name, prior in priors.items()
    }
    full = {
        name: recall(heads[name] + prior_logits(priors[name]), fingerprints)
        for name in cli.runs
    }
    print(f"\n{len(items)} molecules; bit recall as all / novel / relative\n")
    print(
        "| Run | Logged ↑ | Full readout ↑ | Prior alone ↑ | Head, marginal prior ↑ "
        "| Full − prior alone |\n|---|---|---|---|---|---|"
    )
    for name in cli.runs:
        print(
            f"| {name} | {parts(logged[name]['bit_recall'].to_numpy(), novel)} | "
            f"{parts(full[name], novel)} | {parts(alone[name], novel)} | "
            f"{parts(recall(heads[name] + direct, fingerprints), novel)} | "
            f"{paired(full[name] - alone[name])} |"
        )
    for weights in cli.stages:
        scores, _ = head_scores(
            stage_model(config, weights), batches, bits, str(weights)
        )
        print(
            f"| {weights} | | | | {parts(recall(scores + direct, fingerprints), novel)} | |"
        )
    swapped = {
        (head, prior): recall(heads[head] + prior_logits(priors[prior]), fingerprints)
        for head in cli.runs
        for prior in cli.runs
    }
    print("\nHead of the row with the prior of the column, all molecules\n")
    print("| Head \\ prior | " + " | ".join(cli.runs) + " |")
    print("|---" * (len(cli.runs) + 1) + "|")
    for head in cli.runs:
        cells = " | ".join(f"{swapped[head, prior].mean():.4f}" for prior in cli.runs)
        print(f"| {head} | {cells} |")
    base = cli.runs[0]
    print(f"\nEffect against {base}, averaged over the other part, paired\n")
    print(
        "| Run | Head ↑ | Head, novel ↑ | Prior ↑ | Prior, novel ↑ |\n|---|---|---|---|---|"
    )
    for name in cli.runs[1:]:
        head = np.mean(
            [swapped[name, prior] - swapped[base, prior] for prior in cli.runs], axis=0
        )
        prior = np.mean(
            [swapped[other, name] - swapped[other, base] for other in cli.runs], axis=0
        )
        print(
            f"| {name} | {paired(head)} | {paired(head[novel])} | {paired(prior)} | "
            f"{paired(prior[novel])} |"
        )


if __name__ == "__main__":
    CliApp.run(SwapCLI)
