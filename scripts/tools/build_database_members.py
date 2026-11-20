import gzip
import multiprocessing
import zipfile
from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.provenance import write_manifest

MEMBERS = "members.parquet"
CHEBI = "chebi/structures.tsv.gz"
LIPIDMAPS = "lipidmaps/LMSD.sdf.zip"
PUBCHEMLITE = "pubchemlite/PubChemLite_exposomics_20260925.csv"
SOURCES = ("chebi", "lipidmaps", "pubchemlite")


def quiet_key(smiles: str) -> str | None:
    RDLogger.DisableLog("rdApp.*")
    return metric_key(smiles)


def chebi_smiles(root: Path) -> pl.DataFrame:
    with gzip.open(root / CHEBI) as file:
        frame = pl.read_csv(
            file.read(), separator="\t", columns=["smiles"], infer_schema_length=0
        )
    return frame.drop_nulls().with_columns(annotations=pl.lit(0, pl.Int32))


def lipidmaps_smiles(root: Path) -> pl.DataFrame:
    RDLogger.DisableLog("rdApp.*")
    texts = []
    with zipfile.ZipFile(root / LIPIDMAPS) as archive, archive.open(
        archive.namelist()[0]
    ) as file:
        for molecule in tqdm(Chem.ForwardSDMolSupplier(file), desc="lipidmaps"):
            if molecule is not None:
                texts.append(Chem.MolToSmiles(molecule))
    return pl.DataFrame({"smiles": texts}).with_columns(
        annotations=pl.lit(0, pl.Int32)
    )


def pubchemlite_smiles(root: Path) -> pl.DataFrame:
    return (
        pl.read_csv(root / PUBCHEMLITE, columns=["SMILES", "AnnoTypeCount"])
        .select(
            smiles=pl.col("SMILES"),
            annotations=pl.col("AnnoTypeCount").cast(pl.Int32),
        )
        .drop_nulls("smiles")
    )


class MembersCLI(CLISettings):
    model_config = describe(
        "Map ChEBI, LIPID MAPS and PubChemLite structures to metric keys and write "
        "one row per key with membership flags, the PubChemLite annotation-type "
        "count and one SMILES"
    )

    external: Path = Field(
        default=Path("data/external"), description="Directory of the downloads"
    )
    output: Path = Field(
        default=Path("data/prepared/database-members-v1"),
        description="Directory to write",
    )
    processes: int = Field(default=4, gt=0, description="Key worker processes")

    def cli_cmd(self) -> None:
        loaders = (chebi_smiles, lipidmaps_smiles, pubchemlite_smiles)
        frames = [
            loader(self.external).with_columns(source=pl.lit(name))
            for name, loader in zip(SOURCES, loaders, strict=True)
        ]
        rows = pl.concat(frames)
        unique = rows["smiles"].unique().to_list()
        with multiprocessing.Pool(self.processes) as workers:
            keys = list(
                tqdm(
                    workers.imap(quiet_key, unique, chunksize=256),
                    total=len(unique),
                    desc="keys",
                )
            )
        mapping = pl.DataFrame({"smiles": unique, "metric_key": keys})
        members = (
            rows.join(mapping, on="smiles")
            .drop_nulls("metric_key")
            .group_by("metric_key")
            .agg(
                *[(pl.col("source") == name).any().alias(name) for name in SOURCES],
                pl.col("annotations").max(),
                pl.col("smiles").first(),
            )
            .sort("metric_key")
        )
        self.output.mkdir(parents=True, exist_ok=True)
        members.write_parquet(self.output / MEMBERS)
        counts = {name: int(members[name].sum()) for name in SOURCES}
        print(f"keys {members.height:,}", counts, flush=True)
        write_manifest(
            self.output,
            "database-members",
            {"keys": members.height, "members": counts},
            [str(self.external / path) for path in (CHEBI, LIPIDMAPS, PUBCHEMLITE)],
        )


if __name__ == "__main__":
    CliApp.run(MembersCLI)
