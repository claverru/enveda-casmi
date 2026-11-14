import multiprocessing
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_same_molecule as same
from enveda_casmi.chemistry import canonical_molecule, packed_fingerprint
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import (
    STRUCTURES,
    MoleculeDataset,
    batch_to,
    data_loader,
)
from enveda_casmi.inference.fragments import explained_share, spectrum_peaks
from enveda_casmi.inference.ranking import (
    FEATURES,
    LISTED,
    UNKNOWN_PRIORS,
    MoleculeInputs,
    MoleculeLists,
    StructureSources,
    candidate_table,
)
from enveda_casmi.inference.retrieval import RetrievalPool

WORKERS = max(1, (os.cpu_count() or 1) - 4)


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Candidate tables for fitting the candidate scorer, no "
            "training: for every row (molecule × simulated class) saved by "
            "probe_unified_list.py, the union of its spectral, fingerprint and de novo "
            "candidates with the inference features of enveda_casmi.inference.ranking "
            "(predicted bits and formula head from the checkpoint, in-silico "
            "fragmentation against the molecule's spectra, COCONUT flags), a truth "
            "(found only by de novo in simulated classes 2 and 3, the truth gets the "
            "unknown priors it would have at test), a truth "
            "flag and whether the truth has PubMed articles (documented, for the "
            "board-like metric); writes tables.parquet, and bits.parquet (each candidate's "
            "on-bit indices per molecule and key), under the run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")
    queries: Path | None = Field(
        default=None,
        description="queries.parquet of probe_training_lists.py: build the molecules "
        "from these training spectra instead of the validation set",
    )
    unified: Path = Field(
        description="Run folder of probe_unified_list.py with novo_smiles"
    )


@torch.inference_mode()
def molecule_outputs(module, dataset, loader, device):
    found = {}
    for batch in tqdm(loader, desc="molecules"):
        batch = batch_to(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            tokens = module.model.encoder(batch)
            mean, variance = module.model.predict_formula(tokens)
        probabilities = tokens.logits.float().sigmoid().cpu().numpy()
        for index, group in enumerate(batch["groups"].tolist()):
            name = (
                int(dataset.group_structures[group]),
                dataset.group_libraries[group],
            )
            found[name] = (
                group,
                probabilities[index],
                mean[index].float().cpu().numpy(),
                variance[index].float().cpu().numpy(),
                float(batch["neutral_masses"][index]),
            )
    return found


def fingerprint_bits(smiles: str, config) -> np.ndarray:
    molecule = canonical_molecule(smiles)
    packed = packed_fingerprint(molecule, config.fingerprint)
    return np.unpackbits(packed)[: config.fingerprint.bits].astype(np.float32)


def realistic_priors(frame: pl.DataFrame) -> pl.DataFrame:
    hidden = (
        pl.col("truth")
        & (pl.col("class") != "class 1")
        & (pl.col("in_spectral") == 0)
        & (pl.col("in_fingerprint") == 0)
    )
    return frame.with_columns(
        pl.when(hidden).then(value).otherwise(pl.col(name)).alias(name)
        for name, value in UNKNOWN_PRIORS.items()
    )


def documented(sources: StructureSources, answer: str) -> bool:
    index = sources.labelled.get(answer)
    return index is not None and bool(sources.articles[index] > 0)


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
    rows = pl.read_parquet(args.unified / "rows.parquet")
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
    )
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
    if args.queries is None:
        dataset, loader = data.validation_set, data.val_dataloader()
    else:
        dataset = MoleculeDataset(
            pl.read_parquet(args.queries).drop("cross"), config, training=False
        )
        loader = data_loader(dataset, config, False)
    outputs = molecule_outputs(module, dataset, loader, device)
    sources = StructureSources(
        memory,
        structures["metric_key"].to_list(),
        structures["smiles"].to_list(),
        config.retrieval_dir / "labelled",
        RetrievalPool(
            config.pretraining_dir,
            config.retrieval_dir,
            config.fingerprint.bits,
            device,
        ),
    )
    first = rows.sort("class").unique(
        ["structure", "library"], keep="first", maintain_order=True
    )
    labelled_ids = np.array(
        sorted(
            {
                sources.labelled[key]
                for keys in [
                    *first["spectral_keys"].to_list(),
                    *first["fingerprint_keys"].to_list(),
                ]
                for key in keys
                if not key.startswith("pool")
            }
        ),
        dtype=np.int64,
    )
    pool_ids = np.array(
        sorted(
            {
                int(key[4:])
                for keys in first["fingerprint_keys"].to_list()
                for key in keys
                if key.startswith("pool")
            }
        ),
        dtype=np.int64,
    )
    labelled = sources.labelled_structures(labelled_ids)
    pool = sources.pool_structures(pool_ids)
    generated = sorted(
        {
            pair
            for keys, smiles in zip(
                first["novo_keys"].to_list(),
                first["novo_smiles"].to_list(),
                strict=True,
            )
            for pair in zip(keys[:LISTED], smiles[:LISTED], strict=True)
        }
    )
    with multiprocessing.get_context("spawn").Pool(WORKERS) as workers:
        generated_bits = dict(
            zip(
                generated,
                workers.map(
                    partial(fingerprint_bits, config=config),
                    [smiles for _, smiles in generated],
                    chunksize=64,
                ),
                strict=True,
            )
        )
    inputs, items, owners, renamed = {}, [], [], {}
    for row in tqdm(first.iter_rows(named=True), total=first.height, desc="structures"):
        name = (row["structure"], row["library"])
        group, probabilities, mean, variance, mass = outputs[name]
        molecule = MoleculeInputs(probabilities, mean, variance, mass)
        for key in [*row["spectral_keys"][:LISTED], *row["fingerprint_keys"]]:
            record = (
                pool.get(int(key[4:]))
                if key.startswith("pool")
                else labelled[sources.labelled[key]]
            )
            if record is not None:
                molecule.structures[record.key] = record
                renamed[key] = record.key
        for key, smiles in zip(
            row["novo_keys"][:LISTED], row["novo_smiles"][:LISTED], strict=True
        ):
            if key not in molecule.structures:
                record = sources.generated(
                    SimpleNamespace(
                        key=key, smiles=smiles, bits=generated_bits[(key, smiles)]
                    )
                )
                if record is not None:
                    molecule.structures[key] = record
        positions = dataset.positions[
            dataset.offsets[group] : dataset.offsets[group + 1]
        ]
        peaks = spectrum_peaks(
            dataset.arrays, positions, dataset.row_positions[positions]
        )
        for key, record in molecule.structures.items():
            items.append((record.smiles, peaks))
            owners.append((name, key))
        inputs[name] = molecule
    with multiprocessing.get_context("spawn").Pool(WORKERS) as workers:
        shares = list(
            tqdm(
                workers.imap(explained_share, items, chunksize=32),
                total=len(items),
                desc="fragments",
            )
        )
    for (name, key), share in zip(owners, shares, strict=True):
        inputs[name].explained[key] = share
    tables = []
    for index, row in enumerate(
        tqdm(rows.iter_rows(named=True), total=rows.height, desc="tables")
    ):
        name = (row["structure"], row["library"])
        molecule = inputs[name]
        lists = MoleculeLists(
            [
                (key, value)
                for key, value in zip(
                    row["spectral_keys"][:LISTED],
                    row["spectral_cosines"][:LISTED],
                    strict=True,
                )
                if key in molecule.structures
            ],
            [renamed[key] for key in row["fingerprint_keys"] if key in renamed],
            list(
                zip(row["novo_keys"][:LISTED], row["novo_counts"][:LISTED], strict=True)
            ),
            row["samples"],
        )
        keys, features = candidate_table(molecule, lists)
        if not keys:
            continue
        resolved_keys = keys
        tables.append(
            pl.DataFrame(features, schema=list(FEATURES), orient="row").with_columns(
                row=pl.lit(index),
                structure=pl.lit(row["structure"]),
                library=pl.lit(row["library"]),
                novel=pl.lit(row["novel"]),
                documented=pl.lit(documented(sources, row["answer"])),
                **{"class": pl.lit(row["class"])},
                key=pl.Series(resolved_keys),
                truth=pl.Series([key == row["answer"] for key in resolved_keys]),
            )
        )
    frame = realistic_priors(pl.concat(tables))
    frame.write_parquet(run_dir / "tables.parquet")
    pl.DataFrame(
        [
            (structure, library, key, np.flatnonzero(record.bits).astype(np.uint16))
            for (structure, library), molecule in inputs.items()
            for key, record in molecule.structures.items()
        ],
        schema={
            "structure": pl.Int64,
            "library": pl.String,
            "key": pl.String,
            "bits": pl.List(pl.UInt16),
        },
        orient="row",
    ).write_parquet(run_dir / "bits.parquet")
    print(
        frame.group_by("class").agg(
            pl.len(), pl.col("truth").sum(), pl.col("row").n_unique()
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
