from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_retrieval_mrr as retrieval
import scripts.adhoc.probe_same_molecule as same
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import batch_to

WINDOW_PPM = 10.0
LISTED = 25
KEPT = LISTED + 1
MOLECULE_BATCH = 64
CANDIDATE_CHUNK = 131_072
STRUCTURE_CHUNK = 16_384
SAMPLES = 32
MIXES = {"16/45/39": (0.16, 0.45, 0.39), "28/20/52": (0.28, 0.20, 0.52)}
CLASSES = ("class 1", "class 2", "class 3")
LISTS = ("de novo", "spectral", "fingerprint")
MERGES = ("interleave S, F, D", "interleave F, S, D", "fingerprint cosine")


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "De novo lists for the candidate-table chain, no training: "
            "for the fold-0 validation molecules, the de novo list (generated with the "
            "checkpoint, ranked by count, within the measured neutral mass window) under "
            "three simulated classes (class 1 for molecules with another library's "
            "spectra), with MRR@25 of the de novo columns. The spectral and fingerprint "
            "columns are written empty: probe_spectral_dedup.py and "
            "probe_fingerprint_depth.py fill them. The kNN bank is cached per checkpoint "
            "(probe_same_molecule.cached_banks). Writes rows.parquet and summary.md"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")


@torch.inference_mode()
def spectral_lists(memory, frame, molecules, queries):
    from enveda_casmi.inference.retrieval import formula_masses

    device = queries.device
    filled = torch.nonzero(memory.owners >= 0).squeeze(1)
    structure_masses = formula_masses(memory.formulas).cpu().numpy()
    bank_mass = structure_masses[memory.owners[filled].long().cpu().numpy()]
    keys = torch.cat([memory.embeddings[filled].float(), queries])
    owners = torch.cat(
        [
            memory.owners[filled].long(),
            torch.from_numpy(frame["structure"].to_numpy().astype(np.int64)).to(device),
        ]
    )
    group_of = np.full(len(frame), -1, dtype=np.int64)
    for molecule, members in zip(
        molecules["molecule"].to_list(), molecules["index"].to_list(), strict=True
    ):
        group_of[members] = molecule
    groups = torch.cat(
        [
            torch.full((len(filled),), -1, dtype=torch.int64, device=device),
            torch.from_numpy(group_of).to(device),
        ]
    )
    masses = np.concatenate([bank_mass, frame["neutral_mass"].to_numpy()])
    order = np.argsort(masses, kind="stable")
    sorted_masses = masses[order]
    order = torch.from_numpy(order).to(device)
    lists = []
    for row in tqdm(
        molecules.iter_rows(named=True), total=molecules.height, desc="spectral"
    ):
        tolerance = row["mass"] * WINDOW_PPM * 1e-6
        low = np.searchsorted(sorted_masses, row["mass"] - tolerance, side="left")
        high = np.searchsorted(sorted_masses, row["mass"] + tolerance, side="right")
        window = order[low:high]
        window = window[groups[window] != row["molecule"]]
        if len(window) == 0:
            lists.append(([], []))
            continue
        own = torch.tensor(row["index"], device=device)
        scores = (queries[own] @ keys[window].T).max(dim=0).values
        structures, inverse = torch.unique(owners[window], return_inverse=True)
        best = torch.full((len(structures),), -torch.inf, device=device)
        best = best.scatter_reduce(0, inverse, scores, "amax")
        top = best.topk(min(KEPT, len(best)))
        lists.append((structures[top.indices].tolist(), top.values.tolist()))
    return lists


@torch.inference_mode()
def de_novo_lists(module, data, config, molecules):
    from enveda_casmi.inference.generation import generate, rank_by_count
    from enveda_casmi.training.runs import compile_denoiser

    model = module.model
    compile_denoiser(model)
    device = next(model.parameters()).device
    dataset = data.validation_set
    place = {
        (structure, library): index
        for index, (structure, library) in enumerate(
            zip(
                molecules["structure"].to_list(),
                molecules["library"].to_list(),
                strict=True,
            )
        )
    }
    lists = [None] * molecules.height
    logits = torch.zeros(molecules.height, config.fingerprint.bits, device=device)
    random = np.random.default_rng([config.seed, 0])
    for batch in tqdm(data.val_dataloader(), desc="de novo"):
        batch = batch_to(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            tokens = model.encoder(batch)
            results = generate(
                model,
                tokens,
                batch["neutral_masses"].tolist(),
                SAMPLES,
                config,
                random,
                tokens.votes,
            )
        for group, logit, result in zip(
            batch["groups"].tolist(), tokens.logits.float(), results, strict=True
        ):
            key = (int(dataset.group_structures[group]), dataset.group_libraries[group])
            if key not in place:
                continue
            index = place[key]
            logits[index] = logit
            ranked = rank_by_count(result.candidates, len(result.candidates))
            lists[index] = (
                [item.key for item in ranked],
                [np.packbits(np.asarray(item.bits) > 0) for item in ranked],
                [item.count for item in ranked],
                result.samples,
                [item.smiles for item in ranked],
            )
    if any(item is None for item in lists):
        raise ValueError("a molecule is missing from the validation loader")
    return lists, logits


def cosine(probabilities: np.ndarray, bits: np.ndarray) -> float:
    norm = np.sqrt(bits.sum()) * np.linalg.norm(probabilities)
    return float(probabilities @ bits / max(norm, 1e-9))


def interleave(lists: list[list[str]]) -> list[str]:
    merged, seen = [], set()
    for position in range(max((len(items) for items in lists), default=0)):
        for items in lists:
            if position < len(items) and items[position] not in seen:
                seen.add(items[position])
                merged.append(items[position])
    return merged[:LISTED]


def by_score(candidates: list[tuple[str, float]]) -> list[str]:
    best = {}
    for key, score in candidates:
        best[key] = max(score, best.get(key, -np.inf))
    return [key for key, _ in sorted(best.items(), key=lambda item: -item[1])][:LISTED]


def reciprocal(keys: list[str], answer: str) -> float:
    for position, key in enumerate(keys[:LISTED]):
        if key == answer:
            return 1 / (position + 1)
    return 0.0


def evaluate(
    molecules, spectral, fingerprint, de_novo, probabilities, metric_keys, labelled
):
    probabilities = probabilities.sigmoid().cpu().numpy()
    width = probabilities.shape[1]
    rows = []
    for index, row in enumerate(molecules.iter_rows(named=True)):
        answer = metric_keys[row["structure"]]
        spectral_keys = [metric_keys[item] for item in spectral[index][0]]
        fingerprint_keys = [
            metric_keys[item] if item >= 0 else f"pool{-1 - item}"
            for item in fingerprint[0][index]
        ]
        fingerprint_scores = fingerprint[1][index]
        novo_keys, novo_bits, novo_counts, samples, novo_smiles = de_novo[index]
        spectral_cosines = spectral[index][1]
        novo_scores = [
            cosine(probabilities[index], np.unpackbits(bits)[:width].astype(np.float32))
            for bits in novo_bits
        ]
        neighbours = (
            labelled[
                torch.as_tensor(
                    spectral[index][0], dtype=torch.long, device=labelled.device
                )
            ]
            .cpu()
            .numpy()
        )
        spectral_scores = [cosine(probabilities[index], bits) for bits in neighbours]
        for name in CLASSES:
            if name == "class 1" and not row["references"]:
                continue
            drop_spectral = name != "class 1"
            drop_fingerprint = name == "class 3"
            s_keys = [
                key for key in spectral_keys if not (drop_spectral and key == answer)
            ]
            kept = [
                position
                for position, key in enumerate(spectral_keys)
                if not (drop_spectral and key == answer)
            ]
            s_scores = [spectral_scores[position] for position in kept]
            s_cosines = [spectral_cosines[position] for position in kept]
            f_pairs = [
                (key, score)
                for key, score in zip(fingerprint_keys, fingerprint_scores, strict=True)
                if not (drop_fingerprint and key == answer)
            ]
            f_keys = [key for key, _ in f_pairs]
            lists = {"de novo": novo_keys, "spectral": s_keys, "fingerprint": f_keys}
            merges = {
                "interleave S, F, D": interleave([s_keys, f_keys, novo_keys]),
                "interleave F, S, D": interleave([f_keys, s_keys, novo_keys]),
                "fingerprint cosine": by_score(
                    [*zip(s_keys, s_scores), *f_pairs, *zip(novo_keys, novo_scores)]
                ),
            }
            rows.append(
                {
                    "structure": row["structure"],
                    "library": row["library"],
                    "novel": row["novel"],
                    "class": name,
                    **{name: reciprocal(keys, answer) for name, keys in lists.items()},
                    **{name: reciprocal(keys, answer) for name, keys in merges.items()},
                    "answer": answer,
                    "spectral_keys": s_keys,
                    "spectral_cosines": s_cosines,
                    "spectral_fingerprint": s_scores,
                    "fingerprint_keys": f_keys,
                    "fingerprint_scores": [score for _, score in f_pairs],
                    "novo_keys": novo_keys,
                    "novo_counts": novo_counts,
                    "novo_smiles": novo_smiles,
                    "novo_fingerprint": novo_scores,
                    "samples": samples,
                }
            )
    return pl.DataFrame(rows)


def summary_tables(frame: pl.DataFrame) -> list[str]:
    columns = (*LISTS, *MERGES)
    lines = [
        "| Simulated class | subset | molecules | "
        + " | ".join(f"{name} ↑" for name in columns)
        + " |",
        "|---|---|---|" + "---|" * len(columns),
    ]
    means = {}
    for name in CLASSES:
        part = frame.filter(pl.col("class") == name)
        for subset, condition in (("all", pl.lit(True)), ("novel", pl.col("novel"))):
            chosen = part.filter(condition)
            values = [chosen[column].mean() for column in columns]
            if subset == "all":
                means[name] = dict(zip(columns, values, strict=True))
            lines.append(
                f"| {name} | {subset} | {chosen.height} | "
                + " | ".join(f"{value:.4f}" for value in values)
                + " |"
            )
    lines += [
        "",
        "| Class mix (1/2/3) | " + " | ".join(f"{name} ↑" for name in columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for mix, weights in MIXES.items():
        totals = [
            sum(
                weight * means[name][column]
                for weight, name in zip(weights, CLASSES, strict=True)
            )
            for column in columns
        ]
        lines.append(
            f"| {mix} | " + " | ".join(f"{value:.4f}" for value in totals) + " |"
        )
    return lines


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
    encoder = module.model.encoder
    memory = encoder.memory
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    memory.load_structures(config.structures_dir)
    same.cached_banks(encoder, data.bank_set, args.checkpoint, config.paths.output_root)
    dataset = data.validation_set
    frame = same.validation_spectra(dataset, config.spectra_dir, data.nearest)
    frame = frame.with_columns(
        neutral_mass=pl.Series(dataset.neutral_masses[frame["spectrum"].to_numpy()])
    )
    molecules = retrieval.molecule_frame(frame, dataset)
    de_novo, logits = de_novo_lists(module, data, config, molecules)
    empty = [[] for _ in range(molecules.height)]
    result = evaluate(
        molecules,
        [([], []) for _ in range(molecules.height)],
        (empty, empty),
        de_novo,
        logits,
        data.metric_keys,
        torch.zeros((0, config.fingerprint.bits), device=device),
    )
    result.write_parquet(run_dir / "rows.parquet")
    lines = [
        "# Unified list",
        "",
        f"encoder {args.checkpoint}",
        "",
        (
            f"{molecules.height} fold-0 validation molecules; MRR@25. De novo: "
            f"{SAMPLES} samples within ±{WINDOW_PPM:g} ppm of the median measured "
            "neutral mass, ranked by count as in validation. The spectral and "
            "fingerprint lists are left empty here (probe_spectral_dedup.py and "
            "probe_fingerprint_depth.py build them), so only the de novo columns are "
            "measured. Simulated class 1: the molecules with another library's spectra; "
            "classes 2 and 3 for every molecule. The kNN prior never sees the "
            "references (validation structures are outside the bank)."
        ),
        "",
        *summary_tables(result),
    ]
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
