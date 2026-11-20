import multiprocessing
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import FORMULAS, STRUCTURES, MoleculeDataset
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.analogues import FEATURES as ANALOGUE_FEATURES
from enveda_casmi.inference.analogues import SAME, analogue_features
from enveda_casmi.inference.fragments import explained_share, spectrum_peaks
from enveda_casmi.inference.ranking import (
    FEATURES,
    LISTED,
    MoleculeInputs,
    MoleculeLists,
    Structure,
    StructureSources,
    candidate_table,
    log_cid,
    tanimoto,
)
from enveda_casmi.inference.retrieval import RetrievalPool
from enveda_casmi.training.lightning import fold_rows
from scripts.adhoc.probe_candidate_tables import (
    documented,
    fingerprint_bits,
    realistic_priors,
)

NOVO = ("novo_keys", "novo_counts", "novo_smiles", "samples")
FINGERPRINTS = "fingerprints.npy"


class TablesCLI(CLISettings):
    model_config = describe(
        "CPU rebuild of the submission's validation candidate tables "
        "(probe_candidate_tables.py then probe_analogue_tables.py) with another de "
        "novo list, levers code copy on PYTHONPATH: the unified rows with their "
        "novo columns replaced by --novo (sample_joint_novo_lists.py; rows restricted "
        "to its molecules; omitted, the rows' own lists, as a reproduction check), "
        "encoder outputs from export_candidate_encoder_outputs.py, fragment "
        "explanation reused from the "
        "reference tables and computed for new candidates, analogue features from "
        "the reference analogues. Writes rows.parquet and tables.parquet"
    )

    config: Path = Field(description="Resolved config.yaml of the candidate tables")
    unified: Path = Field(description="Folder of probe_unified_list.py rows")
    outputs: Path = Field(description="npz of export_candidate_encoder_outputs.py")
    reference: Path = Field(description="Folder of probe_analogue_tables.py")
    output: Path = Field(description="Directory to write")
    novo: Path | None = Field(default=None, description="novo-<samples>.parquet")
    workers: int = Field(default=4, description="Processes")
    limit: int | None = Field(default=None, description="First molecules, for checks")

    def cli_cmd(self) -> None:
        run(self)


def variant_rows(cli: TablesCLI) -> pl.DataFrame:
    rows = pl.read_parquet(cli.unified / "rows.parquet").drop("novo_fingerprint")
    if cli.novo is None:
        return rows
    lists = pl.read_parquet(cli.novo).select("structure", "library", *NOVO)
    replaced = rows.drop(*NOVO).join(
        lists, on=["structure", "library"], maintain_order="left"
    )
    print(f"rows with a de novo list {replaced.height} of {rows.height}", flush=True)
    return replaced.select(rows.columns)


def labelled_structures(config, sources, ids: np.ndarray) -> dict[int, Structure]:
    packed = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    formulas = np.load(config.structures_dir / FORMULAS, mmap_mode="r")
    bits = np.unpackbits(np.asarray(packed[ids]), axis=1)[:, : config.fingerprint.bits]
    return {
        int(item): Structure(
            sources.keys[item],
            sources.smiles[item],
            bits[row].astype(bool),
            np.asarray(formulas[item]).astype(np.int16).astype(np.float32),
            float(sources.coconut[item]),
            log_cid(sources.cids[item]),
            float(np.log1p(sources.substances[item])),
            float(np.log1p(sources.articles[item])),
        )
        for row, item in enumerate(ids.tolist())
    }


def encoder_inputs(path: Path) -> dict:
    saved = dict(np.load(path))
    return {
        (int(structure), str(library)): (
            saved["probabilities"][index],
            saved["means"][index],
            saved["variances"][index],
            float(saved["masses"][index]),
        )
        for index, (structure, library) in enumerate(
            zip(saved["structures"], saved["libraries"], strict=True)
        )
    }


def run(cli: TablesCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=True)
    config = load_config(cli.config, overrides={"trainer": {"num_workers": 0}})
    rows = variant_rows(cli)
    if cli.limit is not None:
        chosen = rows.select("structure", "library").unique(maintain_order=True)
        rows = rows.join(
            chosen.head(cli.limit), on=["structure", "library"], maintain_order="left"
        )
    rows.write_parquet(cli.output / "rows.parquet")
    outputs = encoder_inputs(cli.outputs)
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
    )
    retrieval.DECODE_WORKERS = cli.workers
    retrieval.pool_masses = lambda directory, device: np.zeros(0)
    sources = StructureSources(
        None,
        structures["metric_key"].to_list(),
        structures["smiles"].to_list(),
        config.retrieval_dir / "labelled",
        RetrievalPool(
            config.pretraining_dir, config.retrieval_dir, config.fingerprint.bits, "cpu"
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
    labelled = labelled_structures(config, sources, labelled_ids)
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
    with multiprocessing.get_context("spawn").Pool(cli.workers) as workers:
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
    reference = pl.read_parquet(
        cli.reference / "tables.parquet",
        columns=["structure", "library", "key", "explained"],
    ).unique(["structure", "library", "key"])
    known = {
        (structure, library, key): value
        for structure, library, key, value in reference.iter_rows()
    }
    _, validation, _ = fold_rows(config, 0)
    dataset = MoleculeDataset(validation, config, training=False)
    group_of = {
        (int(structure), library): group
        for group, (structure, library) in enumerate(
            zip(dataset.group_structures, dataset.group_libraries, strict=True)
        )
    }
    inputs, items, owners, renamed = {}, [], [], {}
    for row in tqdm(first.iter_rows(named=True), total=first.height, desc="structures"):
        name = (row["structure"], row["library"])
        probabilities, mean, variance, mass = outputs[name]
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
        group = group_of[name]
        positions = dataset.positions[
            dataset.offsets[group] : dataset.offsets[group + 1]
        ]
        peaks = None
        for key, record in molecule.structures.items():
            value = known.get((*name, key))
            if value is not None:
                molecule.explained[key] = value
                continue
            if peaks is None:
                peaks = spectrum_peaks(
                    dataset.arrays, positions, dataset.row_positions[positions]
                )
            items.append((record.smiles, peaks))
            owners.append((name, key))
        inputs[name] = molecule
    print(f"fragment explanation: {len(items)} new candidate pairs", flush=True)
    with multiprocessing.get_context("spawn").Pool(cli.workers) as workers:
        shares = list(
            tqdm(
                workers.imap(explained_share, items, chunksize=32),
                total=len(items),
                desc="fragments",
            )
        )
    for (name, key), share in zip(owners, shares, strict=True):
        inputs[name].explained[key] = share
    analogues = {
        (structure, library): (np.array(ids, dtype=np.int64), np.array(sims))
        for structure, library, ids, sims in pl.read_parquet(
            cli.reference / "analogues.parquet"
        ).iter_rows()
    }
    packed = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")

    def unpacked(ids) -> np.ndarray:
        return np.unpackbits(np.asarray(packed[ids]), axis=1)[
            :, : config.fingerprint.bits
        ].astype(bool)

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
        ids, sims = analogues[name]
        if row["class"] != "class 1":
            kept = ids != row["structure"]
            ids, sims = ids[kept], sims[kept]
        candidates = np.stack(
            [molecule.structures[key].bits.astype(bool) for key in keys]
        )
        inside = [
            position for position, key in enumerate(keys) if key in sources.labelled
        ]
        if inside:
            candidates[inside] = unpacked(
                np.array([sources.labelled[keys[position]] for position in inside])
            )
        similarity = (
            tanimoto(candidates, unpacked(ids))
            if len(ids)
            else np.zeros((len(keys), 0))
        )
        direct = analogue_features(similarity, sims)
        foreign = analogue_features(np.where(similarity >= SAME, 0.0, similarity), sims)
        tables.append(
            pl.DataFrame(features, schema=list(FEATURES), orient="row").with_columns(
                row=pl.lit(index, dtype=pl.Int32),
                structure=pl.lit(row["structure"], dtype=pl.Int32),
                library=pl.lit(row["library"]),
                novel=pl.lit(row["novel"]),
                documented=pl.lit(documented(sources, row["answer"])),
                **{"class": pl.lit(row["class"])},
                key=pl.Series(keys),
                truth=pl.Series([key == row["answer"] for key in keys]),
                **{
                    f"analogue_{label}": direct[:, column]
                    for column, label in enumerate(ANALOGUE_FEATURES)
                },
                **{
                    f"analogue_{label}_foreign": foreign[:, column]
                    for column, label in enumerate(ANALOGUE_FEATURES)
                },
            )
        )
    frame = realistic_priors(pl.concat(tables))
    reference_columns = pl.read_parquet_schema(cli.reference / "tables.parquet")
    frame.select(list(reference_columns)).write_parquet(cli.output / "tables.parquet")
    print(
        frame.group_by("class").agg(
            pl.len(), pl.col("truth").sum(), pl.col("row").n_unique()
        ),
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(TablesCLI)
