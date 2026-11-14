from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import FORMULAS, STRUCTURES
from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.analogues import (
    FEATURES,
    SAME,
    WORKERS,
    AnalogueIndex,
    analogue_features,
    query_spectra,
)
from enveda_casmi.inference.ranking import tanimoto
from scripts.adhoc.probe_candidate_tables import fingerprint_bits

FINGERPRINTS = "fingerprints.npy"
BANK_GROUP = -1


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Analogue features for saved candidate tables, CPU only, no "
            "model: the store holds one spectrum per structure and polarity from the "
            "bank and from every validation molecule (each molecule's own spectra "
            "masked, the truth dropped in simulated classes 2 and 3, as the spectral "
            "list is simulated); each molecule's spectra (up to 32) are matched by "
            "entropy similarity, direct and mass-shifted, within ±200 Da, and the top 80 "
            "analogue structures give every candidate the analogue features of "
            "enveda_casmi.inference.analogues. Writes tables.parquet with the ten "
            "analogue columns and analogues.parquet under the run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    unified: Path = Field(description="Run folder of probe_unified_list.py")
    tables: Path = Field(description="tables.parquet built from those lists")


def store_part(dataset, group_ids: bool) -> tuple[np.ndarray, ...]:
    sizes = np.diff(dataset.offsets)
    groups = np.arange(len(sizes)) if group_ids else np.full(len(sizes), BANK_GROUP)
    return (
        dataset.row_positions[dataset.positions],
        np.repeat(dataset.group_structures, sizes).astype(np.int64),
        np.repeat(groups, sizes),
    )


def candidate_bits(rows: pl.DataFrame, config, structures: pl.DataFrame):
    labelled = {key: index for index, key in enumerate(structures["metric_key"])}
    found = {}
    pool_ids = sorted(
        {
            int(key[4:])
            for keys in rows["fingerprint_keys"].to_list()
            for key in keys
            if key.startswith("pool")
        }
    )
    retrieval.DECODE_WORKERS = WORKERS
    pool = retrieval.RetrievalPool(
        config.pretraining_dir, config.retrieval_dir, config.fingerprint.bits, "cpu"
    )
    ids = np.array(pool_ids, dtype=np.int64)
    names = pool.names(ids)
    bits = pool.fingerprints(ids).astype(bool)
    for (_, key), value in zip(names, bits, strict=True):
        if key is not None:
            found.setdefault(key, value)
    for keys, smiles in tqdm(
        zip(rows["novo_keys"].to_list(), rows["novo_smiles"].to_list(), strict=True),
        total=rows.height,
        desc="de novo bits",
    ):
        for key, item in zip(keys, smiles, strict=True):
            if key not in found and key not in labelled:
                found[key] = fingerprint_bits(item, config).astype(bool)
    return labelled, found


def main() -> None:
    from enveda_casmi.training import lightning
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    rows = pl.read_parquet(args.unified / "rows.parquet")
    nearest = lightning.nearest_similarity
    lightning.nearest_similarity = lambda first, second, _: nearest(
        first, second, torch.device("cpu")
    )
    data = lightning.MoleculeDataModule(config, 0)
    data.setup("fit")
    validation = data.validation_set
    bank_rows, bank_structures, bank_groups = store_part(data.bank_set, False)
    rows_v, structures_v, groups_v = store_part(validation, True)
    shared = np.intersect1d(bank_rows, rows_v)
    print(
        f"bank rows {len(bank_rows)}, validation rows {len(rows_v)}, shared {len(shared)}"
    )
    keep = ~np.isin(bank_rows, rows_v)
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key"]
    )
    masses = np.load(config.structures_dir / FORMULAS).astype(np.float64) @ EXACT_MASSES
    index = AnalogueIndex.from_rows(
        config.spectra_dir,
        np.concatenate([bank_rows[keep], rows_v]),
        np.concatenate([bank_structures[keep], structures_v]),
        np.concatenate([bank_groups[keep], groups_v]),
        masses,
    )
    group_of = {
        (int(structure), library): group
        for group, (structure, library) in enumerate(
            zip(validation.group_structures, validation.group_libraries, strict=True)
        )
    }
    molecules = rows.select("structure", "library").unique(maintain_order=True)
    items = []
    for structure, library in molecules.iter_rows():
        group = group_of[(structure, library)]
        positions = validation.positions[
            validation.offsets[group] : validation.offsets[group + 1]
        ]
        items.append(
            (
                float(np.median(validation.neutral_masses[positions])),
                query_spectra(
                    validation.arrays, positions, validation.row_positions[positions]
                ),
                group,
            )
        )
    print(f"searching {len(items)} molecules", flush=True)
    found = index.search(items)
    analogues = {
        name: result for name, result in zip(molecules.iter_rows(), found, strict=True)
    }
    pl.DataFrame(
        {
            "structure": molecules["structure"],
            "library": molecules["library"],
            "analogues": [result[0].tolist() for result in found],
            "similarities": [result[1].tolist() for result in found],
        }
    ).write_parquet(run_dir / "analogues.parquet")
    packed = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    labelled, other = candidate_bits(rows, config, structures)
    bits_count = config.fingerprint.bits

    def unpacked(ids) -> np.ndarray:
        return np.unpackbits(np.asarray(packed[ids]), axis=1)[:, :bits_count].astype(
            bool
        )

    frame = pl.read_parquet(args.tables)
    parts = []
    for (row,), part in tqdm(
        frame.group_by("row", maintain_order=True),
        total=frame["row"].n_unique(),
        desc="features",
    ):
        source = rows.row(row, named=True)
        ids, sims = analogues[(source["structure"], source["library"])]
        if source["class"] != "class 1":
            kept = ids != source["structure"]
            ids, sims = ids[kept], sims[kept]
        keys = part["key"].to_list()
        labelled_rows = [labelled[key] for key in keys if key in labelled]
        candidates = np.zeros((len(keys), bits_count), dtype=bool)
        if labelled_rows:
            looked = dict(
                zip(labelled_rows, unpacked(np.array(labelled_rows)), strict=True)
            )
        for position, key in enumerate(keys):
            if key in labelled:
                candidates[position] = looked[labelled[key]]
            elif key in other:
                candidates[position] = other[key]
        if len(ids):
            similarity = tanimoto(candidates, unpacked(ids.astype(np.int64)))
        else:
            similarity = np.zeros((len(keys), 0))
        direct = analogue_features(similarity, sims)
        foreign = analogue_features(np.where(similarity >= SAME, 0.0, similarity), sims)
        parts.append(
            part.with_columns(
                **{
                    f"analogue_{name}": direct[:, column]
                    for column, name in enumerate(FEATURES)
                },
                **{
                    f"analogue_{name}_foreign": foreign[:, column]
                    for column, name in enumerate(FEATURES)
                },
            )
        )
    result = pl.concat(parts)
    missing = result.filter(
        ~pl.col("key").is_in(list(labelled)) & ~pl.col("key").is_in(list(other))
    ).height
    print(f"candidates without bits: {missing} of {result.height}", flush=True)
    result.write_parquet(run_dir / "tables.parquet")


if __name__ == "__main__":
    main()
