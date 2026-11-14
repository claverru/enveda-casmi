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
from enveda_casmi.formulas import EXACT_MASSES

QUERY_CHUNK = 256
WINDOWS_PPM = (10.0, 100.0)
SCORES = ("tanimoto", "cosine")
PAIRINGS = {
    "same_adduct": "same adduct",
    "same_adduct_same_instrument": "same adduct, same instrument kind",
    "same_adduct_other_instrument": "same adduct, timsTOF against not",
}


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Controls for the same-molecule probe, no training, on the "
            "fold-0 validation spectra with an encoder from a Lightning checkpoint: (a) "
            "the same leave-one-out query against only the training bank rows whose "
            "precursor m/z lies within a ppm window of the query's (the rows mass alone "
            "cannot tell apart), against a mass-only baseline, and by whether the "
            "reference shares the query's timsTOF flag; (b) the molecule's predicted "
            "fingerprint ranked among the structures of the truth's exact mass window "
            "and of its formula; writes a summary under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(
        description="Lightning checkpoint of a screen or fine-tune"
    )


def bank_precursors(dataset, memory) -> np.ndarray:
    values = np.full(len(memory.owners), np.nan, dtype=np.float64)
    rows = dataset.row_positions[dataset.positions]
    values[rows] = dataset.arrays.precursors[dataset.positions]
    return values


@torch.inference_mode()
def window_scores(queries, precursors, bank, bank_mz, window_ppm):
    filled = np.flatnonzero(~np.isnan(bank_mz))
    order = filled[np.argsort(bank_mz[filled])]
    sorted_mz = bank_mz[order]
    slots = torch.from_numpy(order).to(queries.device)
    tolerance = precursors * window_ppm * 1e-6
    lows = np.searchsorted(sorted_mz, precursors - tolerance, side="left")
    highs = np.searchsorted(sorted_mz, precursors + tolerance, side="right")
    best = np.full(len(queries), -np.inf, dtype=np.float32)
    for index in tqdm(range(len(queries)), desc=f"window {window_ppm:g} ppm"):
        if highs[index] > lows[index]:
            rows = bank[slots[lows[index] : highs[index]]].float()
            best[index] = float((rows @ queries[index]).max())
    return best, highs - lows


@torch.inference_mode()
def reference_scores(frame: pl.DataFrame, queries: torch.Tensor) -> dict:
    stored = queries.bfloat16().float()
    best = {name: np.full(frame.height, np.nan, dtype=np.float32) for name in PAIRINGS}
    structures = frame["structure"].to_numpy()
    adducts = frame["adduct"].to_numpy()
    timstof = frame["timstof"].to_numpy() > 0.5
    order = np.argsort(structures, kind="stable")
    bounds = np.flatnonzero(np.diff(structures[order])) + 1
    for members in np.split(order, bounds):
        if len(members) < 2:
            continue
        index = torch.from_numpy(members).to(queries.device)
        scores = (queries[index] @ stored[index].T).cpu().numpy()
        same_adduct = adducts[members][:, None] == adducts[members][None]
        same_instrument = timstof[members][:, None] == timstof[members][None]
        same_adduct &= ~np.eye(len(members), dtype=bool)
        masks = {
            "same_adduct": same_adduct,
            "same_adduct_same_instrument": same_adduct & same_instrument,
            "same_adduct_other_instrument": same_adduct & ~same_instrument,
        }
        for name, mask in masks.items():
            top = np.where(mask, scores, -np.inf).max(axis=1)
            best[name][members] = np.where(np.isfinite(top), top, np.nan)
    return best


def window_table(
    frame: pl.DataFrame, bank_best: np.ndarray, windows: dict
) -> list[str]:
    lines = [
        (
            "| reference | window | queries | share with a row in the window | rows in "
            "the window, median | mass-only hit@1 ↑ | encoder hit@1 against window rows "
            "↑ | encoder hit@1 against all rows ↑ |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, label in PAIRINGS.items():
        reference = frame[f"reference_{name}"].to_numpy()
        keep = ~np.isnan(reference)
        if not keep.any():
            continue
        overall = reference[keep] > bank_best[keep]
        for window, (best, counts) in windows.items():
            inside = counts[keep]
            lines.append(
                f"| {label} | ±{window:g} ppm | {int(keep.sum())} | "
                f"{(inside > 0).mean():.3f} | {np.median(inside):.0f} | "
                f"{(1 / (1 + inside)).mean():.3f} | "
                f"{(reference[keep] > best[keep]).mean():.3f} | {overall.mean():.3f} |"
            )
        crowded = keep & (windows[WINDOWS_PPM[0]][1] > 0)
        lines.append(
            f"| {label}, queries with a row in ±{WINDOWS_PPM[0]:g} ppm | ±"
            f"{WINDOWS_PPM[0]:g} ppm | {int(crowded.sum())} | 1.000 | "
            f"{np.median(windows[WINDOWS_PPM[0]][1][crowded]):.0f} | "
            f"{(1 / (1 + windows[WINDOWS_PPM[0]][1][crowded])).mean():.3f} | "
            f"{(reference[crowded] > windows[WINDOWS_PPM[0]][0][crowded]).mean():.3f} | "
            f"{(reference[crowded] > bank_best[crowded]).mean():.3f} |"
        )
    return lines


def structure_masses(memory) -> torch.Tensor:
    masses = torch.from_numpy(EXACT_MASSES).to(memory.formulas.device)
    return memory.formulas.double() @ masses


def formula_ids(memory) -> torch.Tensor:
    _, inverse = torch.unique(memory.formulas.long(), dim=0, return_inverse=True)
    return inverse


@torch.inference_mode()
def filtered_ranks(memory, logits: torch.Tensor, structures: np.ndarray) -> dict:
    device = logits.device
    candidates = torch.arange(len(memory.fingerprints), device=device)
    bank = torch.cat(
        [
            memory.unpack(candidates[start : start + same.STRUCTURE_CHUNK])
            for start in range(0, len(candidates), same.STRUCTURE_CHUNK)
        ]
    )
    sizes = bank.sum(dim=1)
    masses = structure_masses(memory)
    formulas = formula_ids(memory)
    truths = torch.from_numpy(structures.astype(np.int64)).to(device)
    filters = ["all", *[f"{window:g} ppm" for window in WINDOWS_PPM], "formula"]
    columns = {f"{name}|{field}": [] for name in SCORES for field in filters}
    columns |= {f"size|{field}": [] for field in filters}
    for start in tqdm(range(0, len(logits), QUERY_CHUNK), desc="fingerprints"):
        part = logits[start : start + QUERY_CHUNK]
        truth = truths[start : start + QUERY_CHUNK]
        probabilities = part.sigmoid()
        bits = pool_prior.query_bits(probabilities).float()
        shared = bits @ bank.T
        union = bits.sum(dim=1, keepdim=True) + sizes - shared
        norms = probabilities.norm(dim=1, keepdim=True) * sizes.sqrt()
        scores = {
            "tanimoto": shared / union.clamp(min=1),
            "cosine": (probabilities @ bank.T) / norms.clamp(min=1e-9),
        }
        mass = masses[truth].unsqueeze(1)
        masks = {"all": torch.ones_like(shared, dtype=torch.bool)}
        for window in WINDOWS_PPM:
            masks[f"{window:g} ppm"] = (masses - mass).abs() <= mass * window * 1e-6
        masks["formula"] = formulas == formulas[truth].unsqueeze(1)
        place = truth.unsqueeze(1)
        for field, mask in masks.items():
            columns[f"size|{field}"].append(mask.sum(dim=1))
            for name, values in scores.items():
                target = values.gather(1, place)
                above = ((values > target) & mask).sum(dim=1)
                equal = ((values == target) & mask).sum(dim=1) - 1
                columns[f"{name}|{field}"].append(1 + above + 0.5 * equal)
    return {name: torch.cat(values).cpu().numpy() for name, values in columns.items()}


def fingerprint_table(frame: pl.DataFrame, ranked: dict) -> list[str]:
    lines = [
        (
            "| score | candidates | subset | molecules | candidates, median | hit@1 ↑ | "
            "hit@10 ↑ | median rank ↓ |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in SCORES:
        for field in ["all", *[f"{window:g} ppm" for window in WINDOWS_PPM], "formula"]:
            ranks = ranked[f"{name}|{field}"]
            sizes = ranked[f"size|{field}"]
            for subset, keep in same.subset_masks(frame["novel"].to_numpy()).items():
                lines.append(
                    f"| {name} | {field} | {subset} | {int(keep.sum())} | "
                    f"{np.median(sizes[keep]):.0f} | {(ranks[keep] <= 1).mean():.4f} | "
                    f"{(ranks[keep] <= 10).mean():.4f} | {np.median(ranks[keep]):.1f} |"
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
    same.build_banks(encoder, data.train_set)
    dataset = data.validation_set
    frame = same.validation_spectra(dataset, config.spectra_dir, data.nearest)
    spectra = frame["spectrum"].to_numpy()
    frame = frame.with_columns(
        timstof=pl.Series(dataset.arrays.timstof[spectra]),
        precursor=pl.Series(dataset.arrays.precursors[spectra].astype(np.float64)),
    )
    found, _ = same.encode_spectra(encoder, dataset, frame, False)
    queries = found["query"]
    bank_best, _ = same.bank_scores(memory.embeddings, memory.owners, queries)
    bank_best = bank_best[:, 0].cpu().numpy()
    bank_mz = bank_precursors(data.train_set, memory)
    precursors = frame["precursor"].to_numpy()
    windows = {
        window: window_scores(queries, precursors, memory.embeddings, bank_mz, window)
        for window in WINDOWS_PPM
    }
    best = reference_scores(frame, queries)
    frame = frame.with_columns(
        **{f"reference_{name}": pl.Series(values) for name, values in best.items()}
    )
    keep = (frame["spectra"] >= 2).to_numpy()
    windows = {key: (value[0][keep], value[1][keep]) for key, value in windows.items()}
    retrieval = frame.filter(keep)
    molecules, logits = same.encode_molecules(
        encoder, data.val_dataloader(), dataset, data.nearest, device
    )
    ranked = filtered_ranks(memory, logits, molecules["structure"].to_numpy())
    lines = [
        "# Same-molecule probe controls",
        "",
        f"encoder {args.checkpoint}",
        "",
        "## Spectra: precursor window",
        "",
        (
            f"Leave-one-out queries as in the same-molecule probe ({retrieval.height} "
            "queries of structures with at least two spectra). Window rows: training bank "
            "rows whose precursor m/z is within the window of the query's. Mass-only "
            "hit@1: the expected hit@1 of a ranking that sees precursor m/z only and "
            "picks at random inside the window, 1 / (1 + rows in the window). Encoder "
            "hit@1: the best reference outranks every window row, or every bank row. "
            "Instrument kind: the timsTOF flag of query and reference."
        ),
        "",
        *window_table(retrieval, bank_best[keep], windows),
        "",
        "## Fingerprint: candidates filtered by mass or formula",
        "",
        (
            f"Per molecule, the predicted fingerprint (top round(Σp) bits for tanimoto) "
            f"ranked among the {len(memory.fingerprints):,} structures, restricted to "
            "those within the truth's exact mass window or with its formula; ties rank "
            "in the middle."
        ),
        "",
        *fingerprint_table(molecules, ranked),
    ]
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
