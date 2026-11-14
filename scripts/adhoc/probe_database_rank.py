from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_retrieval_controls as controls
import scripts.adhoc.probe_same_molecule as same
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import ATOM_COUNTS, GRAPH_CODES, HYDROGENS, PARENT_CODES
from enveda_casmi.formulas import EXACT_MASSES

STRUCTURE_CHUNK = 2_000_000
CANDIDATE_CHUNK = 131_072
WINDOW_PPM = 10.0
KEY_BITS = 8
SCORES = ("tanimoto", "cosine")
FILTERS = (f"{WINDOW_PPM:g} ppm", "formula")


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Database-scale fingerprint retrieval probe, no training: "
            "the fold-0 validation molecules' predicted fingerprints from a Lightning "
            "checkpoint, ranked against every structure of the decoder pretraining pool "
            "(PubChem and COCONUT without the labelled structures) and of the labelled "
            "set within the truth's exact mass window, and with the truth's formula; "
            "writes per-molecule ranks and a summary under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(
        description="Lightning checkpoint of a screen or fine-tune"
    )


def formula_keys(formulas: torch.Tensor) -> torch.Tensor:
    formulas = formulas.long()
    halves = []
    for columns in (range(5), range(5, formulas.shape[1])):
        key = torch.zeros(len(formulas), dtype=torch.int64, device=formulas.device)
        for column in columns:
            key = (key << KEY_BITS) | formulas[:, column]
        halves.append(key)
    return torch.stack(halves, dim=1)


@torch.inference_mode()
def pool_formulas(directory: Path, device) -> tuple[np.ndarray, np.ndarray]:
    codes = np.load(directory / GRAPH_CODES, mmap_mode="r")
    counts = np.load(directory / ATOM_COUNTS)
    hydrogens = np.load(directory / HYDROGENS)
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    masses = torch.from_numpy(EXACT_MASSES).to(device)
    heavy = len(EXACT_MASSES) - 1
    found_masses, found_keys = [], []
    for start in tqdm(range(0, len(counts), STRUCTURE_CHUNK), desc="pool formulas"):
        end = min(start + STRUCTURE_CHUNK, len(counts))
        piece = torch.from_numpy(np.asarray(codes[offsets[start] : offsets[end]]))
        elements = piece.to(device).long() // PARENT_CODES
        sizes = torch.from_numpy(counts[start:end].astype(np.int64)).to(device)
        owners = torch.repeat_interleave(
            torch.arange(end - start, device=device), sizes, output_size=len(elements)
        )
        formulas = torch.zeros(end - start, heavy + 1, dtype=torch.int64, device=device)
        formulas[:, 0] = torch.from_numpy(hydrogens[start:end].astype(np.int64)).to(
            device
        )
        formulas[:, 1:] = torch.bincount(
            owners * heavy + elements, minlength=(end - start) * heavy
        ).view(-1, heavy)
        found_masses.append((formulas.double() @ masses).cpu().numpy())
        found_keys.append(formula_keys(formulas).cpu().numpy())
    return np.concatenate(found_masses), np.concatenate(found_keys)


@torch.inference_mode()
def pool_counts(directory, memory, logits, structures, pool_masses, pool_keys, bits):
    device = logits.device
    order = np.argsort(pool_masses, kind="stable")
    sorted_masses = pool_masses[order]
    truths = torch.from_numpy(structures.astype(np.int64)).to(device)
    truth_masses = (
        (memory.formulas[truths].double() @ torch.from_numpy(EXACT_MASSES).to(device))
        .cpu()
        .numpy()
    )
    truth_keys = formula_keys(memory.formulas[truths]).cpu().numpy()
    truth_bits = memory.unpack(truths)
    tolerance = truth_masses * WINDOW_PPM * 1e-6
    lows = np.searchsorted(sorted_masses, truth_masses - tolerance, side="left")
    highs = np.searchsorted(sorted_masses, truth_masses + tolerance, side="right")
    columns = {
        f"{name}|{field}|{kind}": np.zeros(len(logits), dtype=np.float64)
        for name in SCORES
        for field in FILTERS
        for kind in ("above", "equal")
    }
    columns |= {
        f"size|{field}": np.zeros(len(logits), dtype=np.int64) for field in FILTERS
    }
    for index in tqdm(range(len(logits)), desc="pool ranks"):
        ids = order[lows[index] : highs[index]]
        probabilities = logits[index].sigmoid()
        bits_on = pool_prior.query_bits(probabilities.unsqueeze(0)).float()[0]
        size_on = bits_on.sum()
        truth = truth_bits[index]
        targets = {
            "tanimoto": (bits_on @ truth)
            / (size_on + truth.sum() - bits_on @ truth).clamp(min=1),
            "cosine": (probabilities @ truth)
            / (probabilities.norm() * truth.sum().sqrt()).clamp(min=1e-9),
        }
        same_formula = (pool_keys[ids] == truth_keys[index]).all(axis=1)
        columns[f"size|{FILTERS[0]}"][index] = len(ids)
        columns[f"size|{FILTERS[1]}"][index] = int(same_formula.sum())
        for first in range(0, len(ids), CANDIDATE_CHUNK):
            part = ids[first : first + CANDIDATE_CHUNK]
            formula = torch.from_numpy(
                same_formula[first : first + CANDIDATE_CHUNK]
            ).to(device)
            candidates = pool_prior.pool_fingerprints(
                directory, part, bits, device
            ).float()
            sizes = candidates.sum(dim=1)
            shared = candidates @ bits_on
            values = {
                "tanimoto": shared / (size_on + sizes - shared).clamp(min=1),
                "cosine": (candidates @ probabilities)
                / (probabilities.norm() * sizes.sqrt()).clamp(min=1e-9),
            }
            for name, scores in values.items():
                above = scores > targets[name]
                equal = scores == targets[name]
                for field, mask in ((FILTERS[0], None), (FILTERS[1], formula)):
                    chosen_above = above if mask is None else above & mask
                    chosen_equal = equal if mask is None else equal & mask
                    columns[f"{name}|{field}|above"][index] += int(chosen_above.sum())
                    columns[f"{name}|{field}|equal"][index] += int(chosen_equal.sum())
    return columns


def summary_table(frame: pl.DataFrame) -> list[str]:
    lines = [
        (
            "| score | candidates | subset | molecules | candidates, median | hit@1 ↑ | "
            "hit@10 ↑ | hit@25 ↑ | median rank ↓ |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in SCORES:
        for field in FILTERS:
            ranks = frame[f"rank|{name}|{field}"].to_numpy()
            sizes = frame[f"candidates|{field}"].to_numpy()
            for subset, keep in same.subset_masks(frame["novel"].to_numpy()).items():
                lines.append(
                    f"| {name} | {field} | {subset} | {int(keep.sum())} | "
                    f"{np.median(sizes[keep]):,.0f} | {(ranks[keep] <= 1).mean():.4f} | "
                    f"{(ranks[keep] <= 10).mean():.4f} | {(ranks[keep] <= 25).mean():.4f} "
                    f"| {np.median(ranks[keep]):,.1f} |"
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
    pool_dir = config.pretraining_dir
    pool_masses, pool_keys = pool_formulas(pool_dir, device)
    module = pool_prior.load_module(
        args.checkpoint, resolved, config.validation.molecules
    )
    module.to(device)
    encoder = module.model.encoder
    memory = encoder.memory
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    memory.load_structures(config.structures_dir)
    same.build_banks(encoder, data.train_set)
    molecules, logits = same.encode_molecules(
        encoder, data.val_dataloader(), data.validation_set, data.nearest, device
    )
    structures = molecules["structure"].to_numpy()
    ranked = controls.filtered_ranks(memory, logits, structures)
    pooled = pool_counts(
        pool_dir,
        memory,
        logits,
        structures,
        pool_masses,
        pool_keys,
        config.fingerprint.bits,
    )
    labelled_fields = {FILTERS[0]: f"{WINDOW_PPM:g} ppm", FILTERS[1]: "formula"}
    columns = {}
    for field, source in labelled_fields.items():
        columns[f"candidates|{field}"] = (
            ranked[f"size|{source}"] + pooled[f"size|{field}"]
        )
        for name in SCORES:
            columns[f"rank|{name}|{field}"] = (
                ranked[f"{name}|{source}"]
                + pooled[f"{name}|{field}|above"]
                + 0.5 * pooled[f"{name}|{field}|equal"]
            )
    frame = molecules.with_columns(
        **{name: pl.Series(values) for name, values in columns.items()}
    )
    frame.write_parquet(run_dir / "ranks.parquet")
    lines = [
        "# Database-scale fingerprint retrieval",
        "",
        f"encoder {args.checkpoint}",
        "",
        (
            f"Per molecule, the predicted fingerprint ranked among the {len(pool_masses):,} "
            f"pool structures (PubChem and COCONUT, labelled structures removed) and the "
            f"{len(memory.fingerprints):,} labelled structures, the truth among them, "
            f"restricted to the truth's exact mass ±{WINDOW_PPM:g} ppm or to its formula. "
            "tanimoto: top round(Σp) bits; cosine: probabilities against bits; ties "
            "rank in the middle."
        ),
        "",
        *summary_table(frame),
    ]
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
