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
from enveda_casmi.data.dataset import STRUCTURES, MoleculeDataset
from enveda_casmi.inference.retrieval import (
    PoolIndex,
    Preranker,
    RetrievalPool,
    formula_masses,
    window,
)
from scripts.adhoc.probe_spectral_dedup import loose_keys
from scripts.adhoc.probe_training_lists import DEPTH, LISTED, SEED, encode

RANDOM_MOLECULES = 8_000


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Cross-fitted candidate lists (stage-4 mining with honest "
            "predictions), no training: for a fine-tune that held out every molecule of "
            "its validation fold (--validation.held-out at the fold's molecule count), "
            "queries are the held-out structures' timsTOF spectra where the structure "
            "also has non-timsTOF spectra (class 1 against those references, own rows "
            "and loose-key re-deposits excluded) plus a random sample of other held-out "
            "molecules (classes 2 and 3). Bits come from the checkpoint with its own "
            "training bank; the held-out structures' spectra join the bank only for the "
            "spectral lists (queries' timsTOF input off); the fingerprint list comes "
            "from the pre-ranked pool search, no de novo. The fold's enveda-np-examples "
            "molecules stay out. Writes rows.parquet and queries.parquet for "
            "probe_candidate_tables.py --queries"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of the fine-tune")
    preranker: Path = Field(description="preranker.json of probe_preranker.py")


def held_rows(config, fold: int) -> pl.DataFrame:
    from enveda_casmi.training.lightning import fold_rows

    seen, _, _ = fold_rows(config, fold)
    wide = config.model_copy(
        update={
            "validation": config.validation.model_copy(
                update={"held_out": 1, "molecules": 1}
            )
        }
    )
    every, _, _ = fold_rows(wide, fold)
    return every.join(seen.select("structure").unique(), on="structure", how="anti")


def query_frames(held: pl.DataFrame) -> pl.DataFrame:
    timstof = pl.col("timstof") > 0.5
    mixed = (
        held.group_by("structure")
        .agg(timstof.any().alias("tims"), (~timstof).any().alias("other"))
        .filter("tims", "other")
        .select("structure")
    )
    crossed = (
        held.join(mixed, on="structure")
        .filter(timstof)
        .with_columns(cross=pl.lit(True))
    )
    others = (
        held.join(mixed, on="structure", how="anti")
        .select("structure", "ingest_lib")
        .unique()
        .sort("structure", "ingest_lib")
    )
    others = others.sample(min(RANDOM_MOLECULES, others.height), seed=SEED)
    sampled = held.join(others, on=["structure", "ingest_lib"]).with_columns(
        cross=pl.lit(False)
    )
    return pl.concat([crossed, sampled]).sort("row")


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
    fold = config.validation.folds[0]
    module = pool_prior.load_module(
        args.checkpoint, resolved, config.validation.molecules
    )
    module.to(device)
    memory = module.model.encoder.memory
    data = MoleculeDataModule(config, fold)
    data.setup("fit")
    memory.load_structures(config.structures_dir)
    same.build_banks(module.model.encoder, data.train_set)
    held = held_rows(config, fold)
    queries = query_frames(held)
    queries.write_parquet(run_dir / "queries.parquet")
    dataset = MoleculeDataset(queries.drop("cross"), config, training=False)
    print(
        f"held-out structures {held['structure'].n_unique()}, query molecules "
        f"{len(dataset)}, cross-instrument "
        f"{queries.filter('cross').select('structure', 'ingest_lib').n_unique()}",
        flush=True,
    )
    encoded = encode(module, dataset, config, device)
    held_set = MoleculeDataset(held, config, training=False)
    same.build_banks(module.model.encoder, held_set)
    groups = sorted(encoded)
    keys = pl.read_parquet(config.structures_dir / STRUCTURES, columns=["metric_key"])[
        "metric_key"
    ].to_list()
    probabilities = torch.stack([encoded[group][0] for group in groups])
    masses = np.array([encoded[group][1] for group in groups])
    pool = PoolIndex(
        RetrievalPool(
            config.pretraining_dir,
            config.retrieval_dir,
            config.fingerprint.bits,
            device,
        ),
        config.generation.mass_tolerance_ppm,
        Preranker.load(args.preranker, device),
        config.retrieval_dir / "labelled",
    )
    fingerprint = pool.lists(memory, probabilities, masses, DEPTH)
    owners = memory.owners.long()
    filled = torch.nonzero(owners >= 0).squeeze(1)
    order = torch.argsort(owners[filled], stable=True)
    bank_rows = filled[order]
    counts = torch.bincount(owners[bank_rows], minlength=len(memory.formulas))
    starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    structure_mass = formula_masses(memory.formulas).cpu().numpy()
    mass_order = np.argsort(structure_mass, kind="stable")
    lows, highs = window(
        structure_mass[mass_order], masses, config.generation.mass_tolerance_ppm
    )
    arrays = dataset.arrays
    bank_position = np.full(len(memory.owners), -1, dtype=np.int64)
    bank_position[held_set.row_positions] = np.arange(len(held_set.row_positions))
    cross = set(
        map(
            tuple,
            queries.filter("cross").select("structure", "ingest_lib").unique().rows(),
        )
    )
    rows = []
    for position, group in enumerate(tqdm(groups, desc="lists")):
        structure = int(dataset.group_structures[group])
        library = dataset.group_libraries[group]
        members = dataset.positions[dataset.offsets[group] : dataset.offsets[group + 1]]
        own_rows = set(dataset.row_positions[members].tolist())
        query_keys = set(loose_keys(arrays, members, dataset.row_positions[members]))
        candidates = torch.from_numpy(mass_order[lows[position] : highs[position]]).to(
            device
        )
        sizes = starts[candidates + 1] - starts[candidates]
        keep = sizes > 0
        candidates, sizes = candidates[keep], sizes[keep]
        spectral = ([], [])
        if len(candidates):
            total = int(sizes.sum())
            segment = torch.repeat_interleave(
                torch.arange(len(candidates), device=device), sizes, output_size=total
            )
            offsets = torch.arange(total, device=device) - torch.repeat_interleave(
                sizes.cumsum(0) - sizes, sizes, output_size=total
            )
            rows_found = bank_rows[starts[candidates][segment] + offsets]
            truth_rows = rows_found[owners[rows_found] == structure].cpu().numpy()
            dropped = [row for row in truth_rows.tolist() if row in own_rows]
            others = np.array(
                [row for row in truth_rows.tolist() if row not in own_rows],
                dtype=np.int64,
            )
            if len(others):
                positions = bank_position[others]
                known = positions >= 0
                repeated = loose_keys(held_set.arrays, positions[known], others[known])
                dropped += [
                    int(row)
                    for row, key in zip(others[known], repeated, strict=True)
                    if key in query_keys
                ]
            mask = torch.ones(len(rows_found), dtype=torch.bool, device=device)
            if dropped:
                mask &= ~torch.isin(rows_found, torch.tensor(dropped, device=device))
            scores = (
                (encoded[group][2] @ memory.embeddings[rows_found].float().T)
                .max(dim=0)
                .values
            )
            scores = scores.masked_fill(~mask, -torch.inf)
            best = torch.full((len(candidates),), -torch.inf, device=device)
            best = best.scatter_reduce(0, segment, scores, "amax")
            kept = torch.isfinite(best)
            best, named = best[kept], candidates[kept]
            top = best.topk(min(LISTED + 1, len(best)))
            spectral = (
                [keys[item] for item in named[top.indices].tolist()],
                top.values.tolist(),
            )
        ids, scores = fingerprint[position]
        fingerprint_keys = [
            keys[item] if item >= 0 else f"pool{-1 - item}" for item in ids
        ]
        answer = keys[structure]
        classes = (
            ["class 1", "class 2", "class 3"]
            if (structure, library) in cross
            else ["class 2", "class 3"]
        )
        for name in classes:
            spectral_pairs = [
                (key, value)
                for key, value in zip(*spectral, strict=True)
                if name == "class 1" or key != answer
            ]
            if name == "class 1" and not any(
                key == answer for key, _ in spectral_pairs
            ):
                continue
            fingerprint_pairs = [
                (key, value)
                for key, value in zip(fingerprint_keys, scores, strict=True)
                if name != "class 3" or key != answer
            ]
            rows.append(
                {
                    "structure": structure,
                    "library": library,
                    "novel": False,
                    "class": name,
                    "answer": answer,
                    "spectral_keys": [key for key, _ in spectral_pairs][:LISTED],
                    "spectral_cosines": [float(value) for _, value in spectral_pairs][
                        :LISTED
                    ],
                    "fingerprint_keys": [key for key, _ in fingerprint_pairs],
                    "fingerprint_scores": [
                        float(value) for _, value in fingerprint_pairs
                    ],
                    "novo_keys": [],
                    "novo_counts": [],
                    "novo_smiles": [],
                    "novo_fingerprint": [],
                    "samples": 1,
                }
            )
    frame = pl.DataFrame(
        rows,
        schema_overrides={
            "novo_keys": pl.List(pl.String),
            "novo_counts": pl.List(pl.Int64),
            "novo_smiles": pl.List(pl.String),
            "novo_fingerprint": pl.List(pl.Float64),
        },
    )
    frame.write_parquet(run_dir / "rows.parquet")
    summary = str(frame.group_by("class").len().sort("class"))
    print(summary, flush=True)
    (run_dir / "summary.md").write_text(summary + "\n")


if __name__ == "__main__":
    main()
