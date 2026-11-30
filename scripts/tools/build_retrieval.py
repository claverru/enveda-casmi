import multiprocessing
import subprocess
import zipfile
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from tqdm import tqdm

from enveda_casmi.cli import CLISettings
from enveda_casmi.cli import describe as described_cli
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import (
    BIT_GAP_COUNTS,
    BIT_GAPS,
    FORMULAS,
    KEYS,
    MANIFEST,
    STRUCTURES,
)
from enveda_casmi.data.structures import (
    DESCRIBED_SCHEMA,
    describe,
    encode_bits,
    join_bytes,
    key_codes,
    store_parts,
)
from enveda_casmi.inference.ranking import ARTICLES, CIDS, COCONUT, SUBSTANCES
from enveda_casmi.inference.retrieval import LABELLED_PRIORS, MASSES, POOL_PRIORS, ROWS
from enveda_casmi.provenance import write_manifest

CODES = ["k1", "k2"]
MAX_MASS = 1250.0
PARTS = 16
DOCUMENTATION = {SUBSTANCES: "CID-SID.gz", ARTICLES: "CID-PMID.gz"}


def light(smiles: str, fingerprint, graph) -> tuple | None:
    RDLogger.DisableLog("rdApp.*")
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except (ValueError, RuntimeError, TypeError):
        return None
    if molecule is None or ExactMolWt(molecule) > MAX_MASS:
        return None
    return describe(smiles, fingerprint, graph)


def described_rows(smiles: list[str], config, workers) -> pl.DataFrame:
    work = partial(light, fingerprint=config.fingerprint, graph=config.graph)
    found = [
        (index, item, *values)
        for index, (item, values) in enumerate(
            zip(smiles, workers.imap(work, smiles, chunksize=256), strict=True)
        )
        if values is not None
    ]
    return pl.DataFrame(found, schema=DESCRIBED_SCHEMA, orient="row")


def hashes(column: str) -> list[pl.Expr]:
    return [pl.col(column).hash(0).alias("h0"), pl.col(column).hash(1).alias("h1")]


def coded(frame: pl.DataFrame, column: str = "metric_key") -> pl.DataFrame:
    return pl.concat([frame, key_codes(frame[column])], how="horizontal")


def save(path: Path, values: np.ndarray) -> None:
    partial_path = path.with_suffix(".partial")
    with partial_path.open("wb") as file:
        np.save(file, values)
    partial_path.replace(path)


def unpacked(source: Path, work: Path) -> Path:
    text = work / f"{source.name}.tsv"
    if not text.exists():
        staged = text.with_suffix(".partial")
        with staged.open("wb") as file:
            subprocess.run(["pigz", "-dc", str(source)], stdout=file, check=True)
        staged.replace(text)
    return text


def tsv(path: Path, names: list[str]) -> pl.LazyFrame:
    return pl.scan_csv(
        path,
        separator="\t",
        has_header=False,
        quote_char=None,
        new_columns=names,
        schema_overrides={name: pl.UInt32 for name in names if name != "smiles"},
        infer_schema_length=0,
    )


class RetrievalCLI(CLISettings):
    model_config = described_cli(
        "Build the retrieval cache (config.retrieval_dir): rows/ holds the structures "
        "the graph caches leave out (the store's rejected SMILES up to 1,250 Da "
        "re-described with the current rule, keys absent from the pool and the "
        "labelled structures); pool/, labelled/ and rows/ hold the database priors "
        "in each one's row order: COCONUT membership, lowest PubChem CID, distinct "
        "PubChem SIDs and PubMed PMIDs over all CIDs of the canonical key"
    )

    config: Path = Field(description="Experiment YAML file")
    output: Path | None = Field(
        default=None,
        description="Directory to write instead of config.retrieval_dir, to verify "
        "a rebuild against the current cache",
    )
    processes: int = Field(default=28, gt=0, description="Describe worker processes")

    def cli_cmd(self) -> None:
        config = load_config(self.config)
        output = self.output or config.retrieval_dir
        if (output / MANIFEST).exists():
            raise ValueError(f"{output} is already built")
        work = output / ".work"
        work.mkdir(parents=True, exist_ok=True)
        pool = pl.read_parquet(config.pretraining_dir / KEYS)
        labelled = coded(
            pl.read_parquet(config.structures_dir / STRUCTURES, columns=["metric_key"])
        )
        rows, links = self.store_rows(config, pool, labelled.select(CODES))
        print(f"retrieval rows {rows.height:,}", flush=True)
        self.write_rows(output / ROWS, rows)
        sizes = {POOL_PRIORS: pool.height, LABELLED_PRIORS: labelled.height}
        sizes[ROWS] = rows.height
        targets = pl.concat(
            [pool, labelled.select(CODES), rows.select(CODES)]
        ).with_columns(target=pl.int_range(pl.len(), dtype=pl.UInt32))
        del pool, rows
        links = links.join(targets, on=CODES).select("h0", "h1", "target").unique()
        priors = self.priors(config, links, targets.height, work)
        start = 0
        for name, size in sizes.items():
            directory = output / name
            directory.mkdir(parents=True, exist_ok=True)
            for file, values in priors.items():
                save(directory / file, values[start : start + size])
            start += size
        for path in work.iterdir():
            path.unlink()
        work.rmdir()
        write_manifest(
            output,
            "retrieval",
            {
                "fingerprint": config.fingerprint.model_dump(),
                "rows": sizes,
                "max_mass": MAX_MASS,
            },
            [
                config.structures_dir.name,
                config.pretraining_dir.name,
                config.described_dir.name,
                str(config.paths.coconut),
                *(
                    str(config.paths.pubchem.parent / name)
                    for name in ("CID-SMILES.gz", *DOCUMENTATION.values())
                ),
            ],
        )

    def store_rows(self, config, pool, labelled) -> tuple[pl.DataFrame, pl.DataFrame]:
        known = pl.concat([pool, labelled])
        store = config.described_dir
        found, links = [], []
        with multiprocessing.Pool(self.processes) as workers:
            for part in tqdm(store_parts(store), desc="store"):
                frame = pl.read_parquet(store / part["name"])
                accepted = frame.filter(pl.col("metric_key").is_not_null())
                links.append(
                    coded(
                        accepted.select("metric_key", *hashes("normalized_smiles"))
                    ).select("h0", "h1", *CODES)
                )
                rejected = frame.filter(pl.col("metric_key").is_null())
                described = described_rows(
                    rejected["normalized_smiles"].to_list(), config, workers
                )
                found.append(
                    coded(described).select(
                        "metric_key",
                        "smiles",
                        "mass",
                        "fingerprint",
                        "formula",
                        *CODES,
                        *hashes("normalized_smiles"),
                    )
                )
        described = pl.concat(found)
        del found
        links = pl.concat([pl.concat(links), described.select("h0", "h1", *CODES)])
        rows = (
            described.join(known, on=CODES, how="anti")
            .unique(CODES, keep="first", maintain_order=True)
            .drop("h0", "h1")
        )
        return rows, links

    def write_rows(self, directory: Path, rows: pl.DataFrame) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        rows.select("metric_key", "smiles").write_parquet(directory / STRUCTURES)
        save(directory / MASSES, rows["mass"].to_numpy())
        save(
            directory / FORMULAS,
            join_bytes(rows["formula"], np.int16).reshape(rows.height, -1),
        )
        gaps, counts = encode_bits(
            join_bytes(rows["fingerprint"], np.uint8).reshape(rows.height, -1)
        )
        if counts.size and counts.max() > np.iinfo(np.uint8).max:
            raise ValueError("fingerprint gap count does not fit uint8")
        save(directory / BIT_GAPS, gaps)
        save(directory / BIT_GAP_COUNTS, counts.astype(np.uint8))

    def priors(self, config, links: pl.DataFrame, size: int, work: Path) -> dict:
        with (
            zipfile.ZipFile(config.paths.coconut) as archive,
            archive.open(archive.namelist()[0]) as file,
        ):
            coconut = pl.read_csv(file.read(), columns=["canonical_smiles"])
        flags = np.zeros(size, dtype=np.uint8)
        members = (
            coconut.drop_nulls()
            .select(*hashes("canonical_smiles"))
            .join(links, on=["h0", "h1"])["target"]
            .to_numpy()
        )
        flags[members] = 1
        cids = (
            tsv(unpacked(config.paths.pubchem, work), ["cid", "smiles"])
            .select("cid", *hashes("smiles"))
            .join(links.lazy(), on=["h0", "h1"])
            .select("cid", "target")
            .unique()
            .collect(engine="streaming")
        )
        del links
        lowest = np.zeros(size, dtype=np.uint32)
        first = cids.group_by("target").agg(pl.col("cid").min())
        lowest[first["target"].to_numpy()] = first["cid"].to_numpy()
        found = {COCONUT: flags, CIDS: lowest}
        for name, source in DOCUMENTATION.items():
            pairs = work / f"{name}.parquet"
            (
                tsv(
                    unpacked(config.paths.pubchem.parent / source, work),
                    ["cid", "other"],
                )
                .select("cid", "other")
                .join(cids.lazy(), on="cid")
                .select("target", "other", part=pl.col("target") % PARTS)
                .sink_parquet(pairs)
            )
            values = np.zeros(size, dtype=np.uint32)
            for part in tqdm(range(PARTS), desc=name):
                counts = (
                    pl.scan_parquet(pairs)
                    .filter(pl.col("part") == part)
                    .group_by("target")
                    .agg(pl.col("other").n_unique())
                    .collect()
                )
                values[counts["target"].to_numpy()] = counts["other"].to_numpy()
            pairs.unlink()
            found[name] = values
            print(name, int((values > 0).sum()), flush=True)
        print("coconut", int(flags.sum()), "cids", int((lowest > 0).sum()), flush=True)
        return found


if __name__ == "__main__":
    CliApp.run(RetrievalCLI)
