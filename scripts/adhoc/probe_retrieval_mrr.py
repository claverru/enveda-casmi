from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

import scripts.adhoc.probe_database_rank as database
import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_retrieval_controls as controls
import scripts.adhoc.probe_same_molecule as same
from enveda_casmi.config import load_config, parse_experiment_arguments

WINDOW_PPM = 10.0
LISTED = 25
MOLECULE_BATCH = 64
CANDIDATE_CHUNK = 131_072


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Retrieval MRR probe, no training: the competition metric "
            "(MRR@25) of two retrieval lists for the fold-0 validation molecules, next to "
            "de novo. Spectral list (class 1): the molecule's spectra against the "
            "training bank plus the other validation spectra, the molecule's own spectra "
            "excluded, so its references are the same structure's spectra from other "
            "libraries; structures ranked by their best cosine. Fingerprint list (class "
            "2): the molecule's predicted bit probabilities by cosine against the 85.8M "
            "pool and the labelled structures. Both keep only candidates within the "
            "molecule's measured neutral mass window. Writes per-molecule ranks and a "
            "summary under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(
        description="Lightning checkpoint of a screen or fine-tune"
    )
    de_novo: Path = Field(
        description="Validation parquet of the same checkpoint at 2,008 molecules, for "
        "the de novo reciprocal rank"
    )


def reciprocal(ranks: np.ndarray) -> np.ndarray:
    return np.where(ranks <= LISTED, 1 / ranks, 0.0)


def molecule_frame(frame: pl.DataFrame, dataset) -> pl.DataFrame:
    masses = dataset.neutral_masses[frame["spectrum"].to_numpy()]
    return (
        frame.with_columns(
            mass=pl.Series(masses),
            timstof=pl.Series(dataset.arrays.timstof[frame["spectrum"].to_numpy()]),
        )
        .with_row_index("index")
        .group_by("structure", "library", maintain_order=True)
        .agg(
            pl.col("index"),
            pl.col("mass").median(),
            pl.col("timstof").mean().alias("timstof"),
            pl.col("novel").first(),
        )
        .with_row_index("molecule")
        .with_columns(
            references=pl.col("library").n_unique().over("structure") > 1,
            timstof=pl.col("timstof") > 0.5,
        )
    )


def ranks_from(scores: torch.Tensor, owners: torch.Tensor, truth: int) -> float:
    structures, inverse = torch.unique(owners, return_inverse=True)
    best = torch.full((len(structures),), -torch.inf, device=scores.device)
    best = best.scatter_reduce(0, inverse, scores, "amax")
    place = torch.searchsorted(structures, torch.tensor([truth], device=owners.device))
    if place >= len(structures) or structures[place] != truth:
        return float("inf")
    target = best[place]
    above = int((best > target).sum())
    equal = int((best == target).sum()) - 1
    return 1 + above + 0.5 * equal


@torch.inference_mode()
def spectral_ranks(memory, train_set, frame, molecules, queries) -> np.ndarray:
    device = queries.device
    filled = torch.nonzero(memory.owners >= 0).squeeze(1)
    bank_mass = np.full(len(memory.owners), np.nan)
    rows = train_set.row_positions[train_set.positions]
    bank_mass[rows] = train_set.neutral_masses[train_set.positions]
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
    masses = np.concatenate(
        [bank_mass[filled.cpu().numpy()], frame["neutral_mass"].to_numpy()]
    )
    order = np.argsort(masses, kind="stable")
    sorted_masses = masses[order]
    order = torch.from_numpy(order).to(device)
    found = np.full(molecules.height, np.inf)
    for row in tqdm(
        molecules.iter_rows(named=True), total=molecules.height, desc="spectral"
    ):
        tolerance = row["mass"] * WINDOW_PPM * 1e-6
        low = np.searchsorted(sorted_masses, row["mass"] - tolerance, side="left")
        high = np.searchsorted(sorted_masses, row["mass"] + tolerance, side="right")
        window = order[low:high]
        window = window[groups[window] != row["molecule"]]
        if len(window) == 0:
            continue
        own = torch.tensor(row["index"], device=device)
        scores = (queries[own] @ keys[window].T).max(dim=0).values
        found[row["molecule"]] = ranks_from(scores, owners[window], row["structure"])
    return found


@torch.inference_mode()
def fingerprint_ranks(directory, memory, logits, molecules, pool_masses, bits):
    device = logits.device
    order = np.argsort(pool_masses, kind="stable")
    sorted_masses = pool_masses[order]
    labelled = torch.cat(
        [
            memory.unpack(
                torch.arange(
                    start, min(start + 16_384, len(memory.fingerprints)), device=device
                )
            )
            for start in range(0, len(memory.fingerprints), 16_384)
        ]
    )
    labelled_norms = labelled.sum(dim=1).sqrt()
    labelled_masses = controls.structure_masses(memory)
    probabilities = logits.sigmoid()
    probabilities = probabilities / probabilities.norm(dim=1, keepdim=True).clamp(
        min=1e-9
    )
    masses = molecules["mass"].to_numpy()
    truths = torch.from_numpy(molecules["structure"].to_numpy().astype(np.int64)).to(
        device
    )
    tolerance = masses * WINDOW_PPM * 1e-6
    lows = np.searchsorted(sorted_masses, masses - tolerance, side="left")
    highs = np.searchsorted(sorted_masses, masses + tolerance, side="right")
    above = np.zeros(len(masses))
    equal = np.zeros(len(masses))
    present = np.zeros(len(masses), dtype=bool)
    sizes = highs - lows
    batches = np.argsort(masses, kind="stable")
    for start in tqdm(range(0, len(batches), MOLECULE_BATCH), desc="fingerprint"):
        chosen = batches[start : start + MOLECULE_BATCH]
        part = probabilities[chosen]
        targets = (part * labelled[truths[chosen]]).sum(dim=1) / labelled_norms[
            truths[chosen]
        ].clamp(min=1e-9)
        mass = torch.from_numpy(masses[chosen]).to(device)
        window = (
            labelled_masses.unsqueeze(0) - mass.unsqueeze(1)
        ).abs() <= mass.unsqueeze(1) * WINDOW_PPM * 1e-6
        labelled_scores = (part @ labelled.T) / labelled_norms.clamp(min=1e-9)
        present[chosen] = (
            window.gather(1, truths[chosen].unsqueeze(1)).squeeze(1).cpu().numpy()
        )
        window[torch.arange(len(chosen), device=device), truths[chosen]] = False
        above[chosen] += (
            ((labelled_scores > targets.unsqueeze(1)) & window).sum(dim=1).cpu().numpy()
        )
        equal[chosen] += (
            ((labelled_scores == targets.unsqueeze(1)) & window)
            .sum(dim=1)
            .cpu()
            .numpy()
        )
        ids = np.unique(
            np.concatenate([order[lows[item] : highs[item]] for item in chosen])
        )
        id_masses = pool_masses[ids]
        for first in range(0, len(ids), CANDIDATE_CHUNK):
            piece = ids[first : first + CANDIDATE_CHUNK]
            candidates = pool_prior.pool_fingerprints(
                directory, piece, bits, device
            ).float()
            scores = (candidates @ part.T) / candidates.sum(
                dim=1, keepdim=True
            ).sqrt().clamp(min=1e-9)
            piece_mass = torch.from_numpy(
                id_masses[first : first + CANDIDATE_CHUNK]
            ).to(device)
            inside = (
                piece_mass.unsqueeze(1) - mass.unsqueeze(0)
            ).abs() <= mass.unsqueeze(0) * WINDOW_PPM * 1e-6
            above[chosen] += (
                ((scores > targets.unsqueeze(0)) & inside).sum(dim=0).cpu().numpy()
            )
            equal[chosen] += (
                ((scores == targets.unsqueeze(0)) & inside).sum(dim=0).cpu().numpy()
            )
    ranks = np.where(present, 1 + above + 0.5 * equal, np.inf)
    return ranks, sizes


def summary_table(frame: pl.DataFrame) -> list[str]:
    lines = [
        (
            "| subset | molecules | de novo MRR@25 ↑ | spectral MRR@25 ↑ | spectral hit@1 ↑ | "
            "fingerprint MRR@25 ↑ | fingerprint hit@1 ↑ | best of the three per molecule ↑ |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    subsets = {
        "all": pl.lit(True),
        "novel": pl.col("novel"),
        "relatives": ~pl.col("novel"),
        "with references": pl.col("references"),
        "with references, timsTOF": pl.col("references") & pl.col("timstof"),
        "with references, not timsTOF": pl.col("references") & ~pl.col("timstof"),
        "without references": ~pl.col("references"),
    }
    for name, condition in subsets.items():
        part = frame.filter(condition)
        if part.height == 0:
            continue
        best = np.maximum.reduce(
            [
                part[column].to_numpy()
                for column in ("de_novo", "spectral", "fingerprint")
            ]
        )
        lines.append(
            f"| {name} | {part.height} | {part['de_novo'].mean():.4f} | "
            f"{part['spectral'].mean():.4f} | {(part['spectral_rank'] <= 1).mean():.4f} | "
            f"{part['fingerprint'].mean():.4f} | {(part['fingerprint_rank'] <= 1).mean():.4f} "
            f"| {best.mean():.4f} |"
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
    pool_masses, _ = database.pool_formulas(pool_dir, device)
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
    frame = frame.with_columns(
        neutral_mass=pl.Series(dataset.neutral_masses[frame["spectrum"].to_numpy()])
    )
    found, _ = same.encode_spectra(encoder, dataset, frame, False)
    molecules = molecule_frame(frame, dataset)
    spectral = spectral_ranks(memory, data.train_set, frame, molecules, found["query"])
    encoded, logits = same.encode_molecules(
        encoder, data.val_dataloader(), dataset, data.nearest, device
    )
    order = (
        molecules.select("structure", "library")
        .with_row_index("position")
        .join(
            encoded.with_row_index("row").select("structure", "library", "row"),
            on=["structure", "library"],
            how="left",
        )
        .sort("position")
    )
    if order["row"].null_count():
        raise ValueError("a molecule is missing from the validation loader")
    logits = logits[
        torch.from_numpy(order["row"].to_numpy().astype(np.int64)).to(device)
    ]
    fingerprint, sizes = fingerprint_ranks(
        pool_dir, memory, logits, molecules, pool_masses, config.fingerprint.bits
    )
    de_novo = pl.read_parquet(
        args.de_novo, columns=["structure", "library", "reciprocal_rank"]
    )
    result = (
        molecules.drop("index")
        .with_columns(
            spectral_rank=pl.Series(spectral),
            fingerprint_rank=pl.Series(fingerprint),
            fingerprint_candidates=pl.Series(sizes),
            spectral=pl.Series(reciprocal(spectral)),
            fingerprint=pl.Series(reciprocal(fingerprint)),
        )
        .join(
            de_novo.rename({"reciprocal_rank": "de_novo"}),
            on=["structure", "library"],
            how="left",
        )
    )
    if result["de_novo"].null_count():
        raise ValueError("a molecule is missing from the de novo validation rows")
    result.write_parquet(run_dir / "ranks.parquet")
    lines = [
        "# Retrieval MRR",
        "",
        f"encoder {args.checkpoint}; de novo {args.de_novo}",
        "",
        (
            f"{result.height} fold-0 validation molecules (structure and library). Ranks "
            f"count candidate structures scoring above the truth (ties half); MRR@25 "
            f"is 1 / rank within the first {LISTED}, else 0. Spectral: the molecule's "
            "spectra (memory query) against the training bank and the other validation "
            "molecules' spectra, its own excluded, within ±"
            f"{WINDOW_PPM:g} ppm of its median measured neutral mass, structures scored "
            "by their best cosine; its truth is reachable only through the same "
            "structure's spectra from another library ('with references'). Fingerprint: "
            f"predicted probabilities by cosine against the {len(pool_masses):,} pool "
            f"and {len(memory.fingerprints):,} labelled structures in the same window "
            f"(median {np.median(sizes):,.0f} pool candidates); the truth is always in "
            "the database here. Best of the three: per-molecule maximum, an oracle "
            "bound for a combination, not a method."
        ),
        "",
        *summary_table(result),
    ]
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
