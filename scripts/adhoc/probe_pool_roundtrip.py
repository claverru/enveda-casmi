import gzip
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import metric_key, molecule_from_graph
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import FingerprintConfig, GraphConfig
from enveda_casmi.data.structures import describe as describe_structure

BLOCK = 14
FORMS = 3
WORKERS = 4
CHUNK = 200
SEED = 0
SETTINGS = {}


class ProbeCLI(CLISettings):
    model_config = describe(
        "Would a class-2 truth survive as a pool row? Simulated class-2 truths are "
        "always labelled structures, so the pool path is never scored on a truth. CPU "
        "only, 4 processes: samples labelled structures of the given libraries from "
        "train.parquet (no peak columns), finds their PubChem SMILES by InChIKey first "
        "block (up to three forms each, the exact InChIKey first), sends each through "
        "the pool path (describe, graph codes, decoded SMILES, metric key) and "
        "compares with the metric key and fingerprint of the organisers' SMILES; "
        "writes pairs.parquet and prints the match rates. About 10 min, mostly the "
        "two PubChem scans"
    )

    train: Path = Field(description="Competition train.parquet")
    cid_keys: Path = Field(description="PubChem CID-InChI-Key.gz")
    cid_smiles: Path = Field(description="PubChem CID-SMILES.gz")
    output: Path = Field(description="Folder for pairs.parquet")
    libraries: tuple[str, ...] = Field(
        default=("gnps", "riken", "massbank", "mona", "msdial", "enveda-np-examples"),
        description="ingest_lib values to sample structures from",
    )
    sample: int = Field(default=6000, description="Structures to sample")
    radius: int = Field(default=2, description="Morgan radius of the caches")
    bits: int = Field(default=4096, description="Fingerprint bits of the caches")
    max_atoms: int = Field(default=80, description="Graph atom limit of the caches")

    def cli_cmd(self) -> None:
        run(self)


def pubchem_forms(cli: ProbeCLI, blocks: set[str]) -> pl.DataFrame:
    found = []
    with gzip.open(cli.cid_keys, "rt") as lines:
        for line in tqdm(lines, desc="CID-InChI-Key", unit=" lines", mininterval=5):
            key = line[-28:-1]
            if key[:BLOCK] in blocks:
                found.append((line.split("\t", 1)[0], key))
    wanted = {cid for cid, _ in found}
    smiles = {}
    with gzip.open(cli.cid_smiles, "rt") as lines:
        for line in tqdm(lines, desc="CID-SMILES", unit=" lines", mininterval=5):
            cid, text = line.rstrip("\n").split("\t", 1)
            if cid in wanted:
                smiles[cid] = text
    return pl.DataFrame(
        [(int(cid), key, smiles[cid]) for cid, key in found if cid in smiles],
        schema=["cid", "pubchem_inchikey", "pubchem_smiles"],
        orient="row",
    )


def bits_of(packed: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(packed, dtype=np.uint8))


def pool_key(described: tuple) -> str | None:
    if not described[5]:
        return metric_key(described[1])
    atoms = np.frombuffer(described[5], dtype=np.uint8)
    bonds = np.zeros((len(atoms), len(atoms)), dtype=np.int64)
    for first, second, order in np.frombuffer(described[6], dtype=np.uint8).reshape(
        -1, 3
    ):
        bonds[first, second] = bonds[second, first] = order
    molecule = molecule_from_graph(atoms, bonds)
    return None if molecule is None else metric_key(Chem.MolToSmiles(molecule))


def compared(pair: tuple[str, str]) -> dict:
    RDLogger.DisableLog("rdApp.*")
    answer, pubchem = pair
    fingerprint, graph = SETTINGS["fingerprint"], SETTINGS["graph"]
    labelled = describe_structure(answer, fingerprint, graph)
    pooled = describe_structure(pubchem, fingerprint, graph)
    row = {
        "answer_key": metric_key(answer),
        "direct_key": metric_key(pubchem),
        "described": pooled is not None,
        "graph": bool(pooled and pooled[5]),
        "pool_key": None if pooled is None else pool_key(pooled),
        "tanimoto": None,
    }
    if pooled is not None and labelled is not None:
        first, second = bits_of(pooled[3]), bits_of(labelled[3])
        row["tanimoto"] = float((first & second).sum() / max(1, (first | second).sum()))
    return row


def rates(frame: pl.DataFrame, label: str) -> dict:
    return {
        "subset": label,
        "pairs": len(frame),
        "structures": frame["inchikey"].n_unique(),
        "direct": (frame["direct_key"] == frame["answer_key"]).mean(),
        "described": frame["described"].mean(),
        "graph": frame["graph"].mean(),
        "pool path": (frame["pool_key"] == frame["answer_key"]).fill_null(False).mean(),
        "same fingerprint": (frame["tanimoto"] == 1.0).mean(),
        "mean Tanimoto": frame["tanimoto"].mean(),
    }


def run(cli: ProbeCLI) -> None:
    SETTINGS["fingerprint"] = FingerprintConfig(radius=cli.radius, bits=cli.bits)
    SETTINGS["graph"] = GraphConfig(max_atoms=cli.max_atoms)
    structures = (
        pl.scan_parquet(cli.train)
        .filter(pl.col("ingest_lib").is_in(cli.libraries))
        .select("inchikey", "normalized_smiles")
        .unique(subset="inchikey")
        .collect()
        .sort("inchikey")
        .sample(cli.sample, seed=SEED)
        .with_columns(block=pl.col("inchikey").str.slice(0, BLOCK))
    )
    forms = pubchem_forms(cli, set(structures["block"])).with_columns(
        block=pl.col("pubchem_inchikey").str.slice(0, BLOCK)
    )
    pairs = (
        structures.join(forms, on="block")
        .with_columns(exact=pl.col("pubchem_inchikey") == pl.col("inchikey"))
        .sort(["exact", "cid"], descending=[True, False])
        .group_by("inchikey", maintain_order=True)
        .head(FORMS)
    )
    items = list(zip(pairs["normalized_smiles"], pairs["pubchem_smiles"], strict=True))
    with multiprocessing.Pool(WORKERS) as pool:
        rows = list(tqdm(pool.imap(compared, items, chunksize=CHUNK), total=len(items)))
    result = pl.concat([pairs, pl.DataFrame(rows)], how="horizontal")
    cli.output.mkdir(parents=True, exist_ok=True)
    result.write_parquet(cli.output / "pairs.parquet")
    with pl.Config(tbl_cols=-1, tbl_width_chars=200, float_precision=4):
        print(f"{pairs['inchikey'].n_unique()} of {len(structures)} found in PubChem")
        print(
            pl.DataFrame(
                [
                    rates(result, "all forms"),
                    rates(result.filter(pl.col("exact")), "exact InChIKey"),
                    rates(result.filter(~pl.col("exact")), "other forms"),
                ]
            )
        )


if __name__ == "__main__":
    CliApp.run(ProbeCLI)
