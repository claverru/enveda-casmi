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
    STRUCTURES,
    MoleculeDataset,
    batch_to,
    data_loader,
)
from enveda_casmi.inference.retrieval import (
    PoolIndex,
    Preranker,
    RetrievalPool,
    formula_masses,
    window,
)
from scripts.adhoc.probe_spectral_dedup import loose_keys

LISTED = 25
DEPTH = 100
RANDOM_MOLECULES = 15_000
SEED = 0


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Candidate lists for training molecules (stage-4a mining), no "
            "training: queries are the timsTOF spectra of every training structure that "
            "also has non-timsTOF spectra (class 1 against those references, own rows and "
            "loose-key re-deposits excluded) plus a random sample of other training "
            "molecules (classes 2 and 3 only); the spectral list scores bank structures in "
            "the mass window by memory-query cosine (queries' timsTOF input off), the "
            "fingerprint list comes from the pre-ranked pool search, no de novo; writes "
            "rows.parquet in probe_unified_list.py's format and queries.parquet (the query "
            "spectra rows) for probe_candidate_tables.py --queries"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")
    preranker: Path = Field(description="preranker.json of probe_preranker.py")


def query_frames(train: pl.DataFrame) -> pl.DataFrame:
    timstof = pl.col("timstof") > 0.5
    mixed = (
        train.group_by("structure")
        .agg(timstof.any().alias("tims"), (~timstof).any().alias("other"))
        .filter("tims", "other")
        .select("structure")
    )
    crossed = (
        train.join(mixed, on="structure")
        .filter(timstof)
        .with_columns(cross=pl.lit(True))
    )
    others = (
        train.join(mixed, on="structure", how="anti")
        .select("structure", "ingest_lib")
        .unique()
        .sort("structure", "ingest_lib")
        .sample(RANDOM_MOLECULES, seed=SEED)
    )
    sampled = train.join(others, on=["structure", "ingest_lib"]).with_columns(
        cross=pl.lit(False)
    )
    return pl.concat([crossed, sampled]).sort("row")


@torch.inference_mode()
def encode(module, dataset, config, device):
    encoder = module.model.encoder
    memory = encoder.memory
    found = {}
    for batch in tqdm(data_loader(dataset, config, False), desc="queries"):
        batch = batch_to(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            tokens = encoder(batch)
            plain = batch | {"timstof": torch.zeros_like(batch["timstof"])}
            embedded = memory.encode(encoder.backbone_tokens(plain)[3])
        probabilities = tokens.logits.float().sigmoid()
        owners = batch["spectrum_molecule"]
        for index, group in enumerate(batch["groups"].tolist()):
            found[group] = (
                probabilities[index],
                float(batch["neutral_masses"][index]),
                embedded[owners == index].float(),
            )
    return found


def main() -> None:
    from enveda_casmi.training.lightning import MoleculeDataModule, fold_rows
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
    same.build_banks(module.model.encoder, data.train_set)
    train, _, _ = fold_rows(config, 0)
    queries = query_frames(train)
    queries.write_parquet(run_dir / "queries.parquet")
    dataset = MoleculeDataset(queries.drop("cross"), config, training=False)
    print(
        f"query molecules {len(dataset)}, cross-instrument "
        f"{queries.filter('cross').select('structure', 'ingest_lib').n_unique()}",
        flush=True,
    )
    encoded = encode(module, dataset, config, device)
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
    train_set = data.train_set
    bank_position = np.full(len(memory.owners), -1, dtype=np.int64)
    bank_position[train_set.row_positions] = np.arange(len(train_set.row_positions))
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
                [row for row in truth_rows.tolist() if row not in own_rows]
            )
            if len(others):
                positions = bank_position[others]
                known = positions >= 0
                repeated = loose_keys(train_set.arrays, positions[known], others[known])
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
    print(frame.group_by("class").len().sort("class"), flush=True)


if __name__ == "__main__":
    main()
