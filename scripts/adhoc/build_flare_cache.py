import gc
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import (
    FINGERPRINTS,
    FORMULAS,
    KEYS,
    STRUCTURES,
    CompactGraphs,
)
from enveda_casmi.data.structures import key_codes
from enveda_casmi.flare.data import (
    FORMS,
    HARD,
    INTENSITIES,
    MOLECULES,
    NATURAL_DECOYS,
    PARENTS,
    SPECTRA_TABLE,
)
from enveda_casmi.flare.graphs import graph_of, write_graphs
from enveda_casmi.flare.peaks import PEAKS, annotate_peaks
from enveda_casmi.glacier.training import prepared
from enveda_casmi.inference.retrieval import POOL_PRIORS, ROWS, pool_formulas
from enveda_casmi.provenance import write_manifest

sys.path.insert(0, str(Path(__file__).parent))
import mine_glacier_decoys as miner
from build_mist_annotations import training_rows
from read_glacier_finetune import peaks_of

KIND = "flare-cache"
COCONUT = "coconut.npy"
COCONUT_WEIGHT = 3.0
LISTED = 16
UNFILTERED_FORMS = "unfiltered_forms.npy"
UNFILTERED_INTENSITIES = "unfiltered_intensities.npy"


class CacheCLI(CLISettings):
    model_config = describe(
        "Builds the FLARE scorer's training cache once, CPU: fold-0 training rows "
        "with a test adduct minus the GLACIER fine-tune's held-out structures "
        "(build_mist_annotations.py's rows), each spectrum annotated with its "
        "structure's formula under MIST's 20 ppm subformula rule, up to 32 strongest "
        "assigned peaks (forms.npy, intensities.npy, spectra.parquet sorted by "
        "molecule = structure x library); per molecule the truth, the 16 "
        "Tanimoto-hardest same-formula pool decoys of mine_glacier_decoys.py "
        "(hard.npy) and up to 16 same-formula COCONUT pool members mined here the "
        "same way (natural.npy); every structure as an atom and bond table parsed "
        "from SMILES by one path (graph_*.npy, graphs.parquet); molecules.parquet "
        "(first spectrum, count, truth graph, COCONUT truth, loss weight 3 for "
        "COCONUT truths), parents.npy and manifest.json. --limit keeps that many "
        "random structures, for checks"
    )

    config: Path = Field(description="Experiment YAML file")
    held_out: Path = Field(description="held_out.parquet of the GLACIER fine-tune")
    decoys: Path = Field(description="Folder of mine_glacier_decoys.py")
    readout: Path = Field(
        description="validation-300 folder of the forward-model probe (candidates)"
    )
    negatives: Path = Field(
        description="negatives.parquet of probe-isomer-negatives-20k"
    )
    output: Path = Field(description="Directory to write")
    sampled: int = Field(default=512, description="COCONUT members drawn per formula")
    kept: int = Field(default=LISTED, description="COCONUT decoys kept per structure")
    chunk: int = Field(default=65536, description="Spectra annotated per call")
    workers: int = Field(default=4, description="Processes")
    threads: int = Field(default=4, description="Torch CPU threads")
    limit: int | None = Field(default=None, description="Random structures to keep")
    seed: int = Field(default=20261101, description="Seed")

    def cli_cmd(self) -> None:
        run(self)


def annotated(cli: CacheCLI, config, rows: pl.DataFrame) -> pl.DataFrame:
    rows = rows.sort("structure", "ingest_lib", "row")
    formulas = np.load(config.structures_dir / FORMULAS, mmap_mode="r")
    forms = np.zeros((rows.height, PEAKS, formulas.shape[1]), np.uint8)
    intensities = np.zeros((rows.height, PEAKS), np.float16)
    for start in tqdm(range(0, rows.height, cli.chunk), desc="annotate"):
        part = rows.slice(start, cli.chunk)
        mzs, heights = peaks_of(part["row"].to_numpy(), config.spectra_dir)
        found, values = annotate_peaks(
            np.asarray(formulas[part["structure"].to_numpy()]),
            part["adduct_id"].to_numpy(),
            mzs + part["peak_shift"].to_numpy()[:, None],
            heights,
            part["count"].to_numpy(),
            (part["precursor_mz"] + part["precursor_shift"]).to_numpy(),
        )
        forms[start : start + part.height] = found
        intensities[start : start + part.height] = values
    spectra = rows.select(
        "row", "structure", "adduct_id", "band", "ingest_lib"
    ).with_row_index("source")
    np.save(cli.output / UNFILTERED_FORMS, forms)
    np.save(cli.output / UNFILTERED_INTENSITIES, intensities)
    return spectra.filter(pl.Series((intensities > 0).any(axis=1)))


def named(config, decoys: pl.DataFrame, size: int) -> pl.DataFrame:
    unique = np.unique(decoys["pool_id"].to_numpy())
    graph_ids, extra_ids = unique[unique < size], unique[unique >= size]
    miner.DECODING["graphs"] = CompactGraphs(
        config.pretraining_dir, config.fingerprint.bits
    )
    found = [
        item
        for start in tqdm(
            range(0, len(graph_ids), miner.DECODE_CHUNK), desc="decode graphs"
        )
        for item in miner.decoded(graph_ids[start : start + miner.DECODE_CHUNK])
    ]
    extra = pl.read_parquet(
        config.retrieval_dir / ROWS / STRUCTURES, columns=["smiles"]
    )["smiles"].gather(extra_ids - size)
    found += [prepared(text) for text in extra.to_list()]
    names = pl.DataFrame(
        {
            "pool_id": np.concatenate([graph_ids, extra_ids]),
            "smiles": pl.Series([item[0] for item in found], dtype=pl.String),
        }
    )
    return (
        decoys.join(names, on="pool_id")
        .filter(pl.col("smiles").is_not_null())
        .unique(["structure", "smiles"], keep="first", maintain_order=True)
        .sort(["structure", "tanimoto"], descending=[False, True])
        .with_columns(rank=pl.int_range(pl.len()).over("structure").cast(pl.Int16))
        .select("structure", "rank", "smiles")
    )


def natural_decoys(cli: CacheCLI, config, structures: pl.Series) -> pl.DataFrame:
    table = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "metric_key"]
    ).with_columns(pl.col("structure").cast(pl.Int64))
    table = table.filter(pl.col("structure").is_in(structures.implode()))
    formulas = np.load(config.structures_dir / FORMULAS)[table["structure"].to_numpy()]
    frame = pl.concat(
        [
            table.select(
                "structure",
                fkey=pl.Series(miner.formula_keys(formulas), dtype=pl.UInt64),
            ),
            key_codes(table["metric_key"]).rename({"k1": "t1", "k2": "t2"}),
        ],
        how="horizontal",
    )
    directory = config.pretraining_dir
    size = len(np.load(directory / "graph_atom_counts.npy", mmap_mode="r"))
    ids = np.flatnonzero(np.load(config.retrieval_dir / POOL_PRIORS / COCONUT) > 0)
    keys = pl.read_parquet(directory / KEYS)
    graph = pl.DataFrame(
        {
            "pool_id": ids,
            "fkey": pl.Series(
                miner.formula_keys(pool_formulas(directory, ids)), dtype=pl.UInt64
            ),
            "k1": keys["k1"].gather(ids),
            "k2": keys["k2"].gather(ids),
        }
    )
    extension = config.retrieval_dir / ROWS
    inside = np.flatnonzero(np.load(extension / COCONUT) > 0)
    names = pl.read_parquet(extension / STRUCTURES, columns=["metric_key"])[
        "metric_key"
    ].gather(inside)
    valid = names.str.contains("^[A-Z]{14}$").fill_null(False).to_numpy()
    inside, names = inside[valid], names.filter(valid)
    extra = pl.concat(
        [
            pl.DataFrame(
                {
                    "pool_id": inside.astype(np.int64) + size,
                    "fkey": pl.Series(
                        miner.formula_keys(np.load(extension / FORMULAS)[inside]),
                        dtype=pl.UInt64,
                    ),
                }
            ),
            key_codes(names),
        ],
        how="horizontal",
    )
    candidates = (
        pl.concat([graph, extra])
        .filter(pl.col("fkey").is_in(frame["fkey"].unique().implode()))
        .join(miner.excluded_keys(cli), on=["k1", "k2"], how="anti")
        .unique(["k1", "k2"], keep="first", maintain_order=True)
        .filter(
            pl.int_range(pl.len()).shuffle(seed=cli.seed).over("fkey") < cli.sampled
        )
    )
    frame = frame.join(candidates.select("fkey").unique(), on="fkey")
    packed = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    del graph, extra, keys, ids
    found = miner.hardest(cli, config, frame, packed, candidates, size)
    del candidates, frame
    gc.collect()
    return named(config, found, size)


def graphs(cli: CacheCLI, texts: list[str]) -> pl.DataFrame:
    with multiprocessing.get_context("spawn").Pool(cli.workers) as pool:
        found = list(
            tqdm(
                pool.imap(graph_of, texts, chunksize=1024),
                total=len(texts),
                desc="graphs",
            )
        )
    kept = [index for index, item in enumerate(found) if item is not None]
    write_graphs(cli.output, [found[index][:2] for index in kept])
    return pl.DataFrame(
        {
            "smiles": [texts[index] for index in kept],
            "formula": [",".join(map(str, found[index][2])) for index in kept],
        }
    ).with_row_index("graph", offset=0)


def listed(
    decoys: pl.DataFrame, molecules: pl.DataFrame, table: pl.DataFrame
) -> np.ndarray:
    found = (
        decoys.select("structure", "smiles")
        .join(table, on="smiles")
        .join(
            molecules.select("molecule", "structure", parent="formula"), on="structure"
        )
        .filter(pl.col("formula") == pl.col("parent"))
        .with_columns(slot=pl.int_range(pl.len()).over("molecule"))
        .filter(pl.col("slot") < LISTED)
    )
    lists = np.full((molecules.height, LISTED), -1, np.int32)
    lists[found["molecule"].to_numpy(), found["slot"].to_numpy()] = found[
        "graph"
    ].to_numpy()
    return lists


def run(cli: CacheCLI) -> None:
    torch.set_num_threads(cli.threads)
    config = load_config(cli.config)
    rows, stats = training_rows(cli, config)
    cli.output.mkdir(parents=True, exist_ok=False)
    spectra = annotated(cli, config, rows)
    del rows
    structures = spectra["structure"].unique()
    hard = pl.read_parquet(
        cli.decoys / "decoys.parquet", columns=["structure", "rank", "smiles"]
    ).filter(pl.col("structure").is_in(structures.implode()))
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        natural = pool.apply(natural_decoys, (cli, config, structures))
    truths = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "smiles"]
    ).with_columns(pl.col("structure").cast(pl.Int64))
    truths = truths.filter(pl.col("structure").is_in(structures.implode()))
    texts = (
        pl.concat([truths["smiles"], hard["smiles"], natural["smiles"]])
        .unique()
        .sort()
        .to_list()
    )
    table = graphs(cli, texts)
    table.select("graph", "smiles").write_parquet(cli.output / "graphs.parquet")
    parents = np.load(config.structures_dir / FORMULAS)
    coconut = np.load(config.retrieval_dir / "labelled" / COCONUT)
    truths = truths.join(table, on="smiles").with_columns(
        parent=pl.col("structure").map_batches(
            lambda values: pl.Series(
                [",".join(map(str, item)) for item in parents[values.to_numpy()]]
            ),
            return_dtype=pl.String,
        )
    )
    truths = truths.filter(pl.col("formula") == pl.col("parent"))
    spectra = spectra.join(truths.select("structure"), on="structure").sort(
        "structure", "ingest_lib", "row"
    )
    kept = spectra["source"].to_numpy()
    intensities = np.load(cli.output / UNFILTERED_INTENSITIES)[kept]
    np.save(cli.output / INTENSITIES, intensities)
    np.save(cli.output / FORMS, np.load(cli.output / UNFILTERED_FORMS)[kept])
    filled = (intensities > 0).sum(axis=1)
    del intensities
    (cli.output / UNFILTERED_FORMS).unlink()
    (cli.output / UNFILTERED_INTENSITIES).unlink()
    spectra = spectra.drop("source").with_row_index("position")
    spectra.write_parquet(cli.output / SPECTRA_TABLE)
    molecules = (
        spectra.group_by("structure", "ingest_lib", maintain_order=True)
        .agg(first=pl.col("position").first(), count=pl.len())
        .with_row_index("molecule")
        .join(
            truths.select("structure", "formula", truth="graph"),
            on="structure",
            maintain_order="left",
        )
        .with_columns(
            coconut=pl.col("structure").map_batches(
                lambda values: pl.Series(coconut[values.to_numpy()] > 0),
                return_dtype=pl.Boolean,
            )
        )
        .with_columns(
            weight=pl.when(pl.col("coconut")).then(COCONUT_WEIGHT).otherwise(1.0)
        )
    )
    hard_lists = listed(hard.sort("structure", "rank"), molecules, table)
    natural_lists = listed(natural.sort("structure", "rank"), molecules, table)
    np.save(cli.output / HARD, hard_lists)
    np.save(cli.output / NATURAL_DECOYS, natural_lists)
    np.save(
        cli.output / PARENTS,
        parents[molecules["structure"].to_numpy()].astype(np.int16),
    )
    molecules.drop("formula").write_parquet(cli.output / MOLECULES)
    stats |= {
        "peaks": PEAKS,
        "spectra": spectra.height,
        "molecules": molecules.height,
        "structures": molecules["structure"].n_unique(),
        "coconut_truth_molecules": int(molecules["coconut"].sum()),
        "mean_annotated_peaks": float(filled.mean()),
        "graphs": table.height,
        "structures_parsed": len(texts),
        "mean_hard_decoys": float((hard_lists >= 0).sum(axis=1).mean()),
        "mean_coconut_decoys": float((natural_lists >= 0).sum(axis=1).mean()),
        "molecules_with_coconut_decoys": int((natural_lists >= 0).any(axis=1).sum()),
        "molecules_without_decoys": int(
            ((hard_lists < 0).all(axis=1) & (natural_lists < 0).all(axis=1)).sum()
        ),
        "settings": cli.model_dump(mode="json"),
    }
    write_manifest(
        cli.output,
        KIND,
        stats,
        inputs=[
            str(config.spectra_dir),
            str(config.structures_dir),
            str(config.retrieval_dir),
            str(cli.held_out),
            str(cli.decoys),
        ],
    )
    print({key: value for key, value in stats.items() if key != "settings"})


if __name__ == "__main__":
    CliApp.run(CacheCLI)
