import subprocess
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.provenance import write_manifest

DEPOSITORS = "depositors.parquet"
SOURCES = "sources.parquet"
SID_MAP = "pubchem/SID-Map.gz"
CID_SID = "pubchem/CID-SID.gz"
CID_KEY = "pubchem/CID-InChI-Key.gz"
SOURCE_TABLE = "pubchem-sources/sourcetable-substance.csv"
NAMED = {
    "natural_products": (
        "Cheminformatics Friedrich-Schiller-University Jena",
        "The Natural Products Atlas",
        "Traditional Medicine Medicinal Chemistry DB",
        (
            "Bioactive Microbial Small Molecules, Department of Biotechnology and "
            "Biomedicine, DTU Bioengineering"
        ),
        "RIKEN Natural Products Depository (RIKEN NPDepo)",
        "Center for Natural Product Technologies at UIC (CENAPT)",
    ),
    "wikidata": ("Wikidata",),
    "metabolomes": (
        "Human Metabolome Database (HMDB)",
        "ChEBI",
        "KEGG",
        "BioCyc",
        "LIPID MAPS",
        "Metabolomics Workbench",
        (
            "Golm Metabolome Database (GMD), Max Planck Institute of Molecular "
            "Plant Physiology"
        ),
        "West Coast Metabolomics Center-UC Davis",
        "Biological Magnetic Resonance Data Bank (BMRB)",
        "WikiPathways",
    ),
    "spectral": (
        "MassBank of North America (MoNA)",
        "MassBank Europe",
        "NIST Mass Spectrometry Data Center",
        "NIST Chemistry WebBook",
    ),
    "exposome": (
        "ECI Group, LCSB, University of Luxembourg",
        "NORMAN Suspect List Exchange",
        "ZeroPM - Zero Pollution of Persistent, Mobile Substances",
        "EPA DSSTox",
        "EPA Substance Registry Services",
        "EPA ToxCast",
        "Tox21",
        "ChemIDplus",
        "FDA Global Substance Registration System (GSRS)",
        "Comparative Toxicogenomics Database (CTD)",
        "ToxPlanet",
        "Chemical Carcinogenesis Research Information System (CCRIS)",
        "Genetic Toxicology Data Bank (GENE-TOX)",
        "Carcinogenic Potency Database (CPDB)",
        "enviPath",
        "EAWAG Biocatalysis/Biodegradation Database",
    ),
    "medchem": (
        "ChEMBL",
        "BindingDB",
        "DrugBank",
        "DrugCentral",
        "IUPHAR/BPS Guide to PHARMACOLOGY",
        "Therapeutic Target Database (TTD)",
        "Probes & Drugs portal",
        "GLIDA, GPCR-Ligand Database",
        "PDSP",
        "Chemical Probes Portal",
    ),
    "patents": (
        "SureChEMBL",
        "PATENTSCOPE (WIPO)",
        "Google Patents",
        "IBM",
        "SCRIPDB",
        "MolGenie",
    ),
    "literature": ("Japan Chemical Substance Dictionary (Nikkaji)",),
}
CATEGORIES = {
    "Journal Publishers": "literature",
    "NIH Initiatives": "medchem",
    "Chemical Vendors": "vendors",
    "siRNA Reagent Vendors": "vendors",
}
CLASSES = (
    "natural_products",
    "wikidata",
    "metabolomes",
    "spectral",
    "exposome",
    "medchem",
    "patents",
    "literature",
    "vendors",
)
OTHER = len(CLASSES)
DROPPED = OTHER + 1
MISSING = np.iinfo(np.uint16).max
PARTS = 16
CHUNK = 50_000_000
MAWK_PAIRS = '{print $1 "\\t" $2}'
MAWK_KEYS = '{print $1 "\\t" substr($3, 1, 14)}'
MAWK_SOURCES = (
    'BEGIN { n = 0 } { if (!($2 in id)) { id[$2] = n; n++ }; print $1 "\\t" id[$2] } '
    'END { for (s in id) print id[s] "\\t" s > NAMES }'
)


def extract(source: Path, target: Path, program: str, names: Path | None = None):
    if target.exists():
        return
    staged = target.with_suffix(".partial")
    command = ["mawk", "-F", "\t"]
    if names is not None:
        command += ["-v", f"NAMES={names}"]
    with staged.open("wb") as file:
        unpack = subprocess.Popen(
            ["pigz", "-dc", "-p", "2", str(source)], stdout=subprocess.PIPE
        )
        subprocess.run(
            [*command, program], stdin=unpack.stdout, stdout=file, check=True
        )
        unpack.stdout.close()
        if unpack.wait() != 0:
            raise RuntimeError(f"pigz failed on {source}")
    staged.replace(target)


def to_parquet(text: Path, names: list[str], schema: dict) -> Path:
    target = text.with_suffix(".parquet")
    if not target.exists():
        pl.scan_csv(
            text,
            separator="\t",
            has_header=False,
            quote_char=None,
            new_columns=names,
            schema=schema,
        ).sink_parquet(target)
    return target


def source_classes(names: Path, table: Path) -> pl.DataFrame:
    sources = pl.read_csv(
        names,
        separator="\t",
        has_header=False,
        quote_char=None,
        new_columns=["source", "name"],
        schema={"source": pl.UInt16, "name": pl.String},
    )
    categories = pl.read_csv(table, infer_schema_length=0).select(
        name=pl.col("Source Name"),
        category=pl.col("Source Category").fill_null(""),
        live=pl.col("Live Substance Count").cast(pl.Int64, strict=False),
    )
    named = {
        name: CLASSES.index(kind) for kind, items in NAMED.items() for name in items
    }

    def kind(name: str, category: str) -> int:
        if name in named:
            return named[name]
        for label, target in CATEGORIES.items():
            if label in category.split(", "):
                return CLASSES.index(target)
        return OTHER

    frame = sources.join(categories, on="name", how="left").with_columns(
        pl.col("category").fill_null("")
    )
    return frame.with_columns(
        kind=pl.Series(
            [
                kind(name, category)
                for name, category in zip(frame["name"], frame["category"], strict=True)
            ],
            dtype=pl.UInt8,
        )
    ).sort("source")


class DepositorCLI(CLISettings):
    model_config = describe(
        "Count distinct PubChem depositors per InChIKey first block in depositor "
        "classes (natural products, Wikidata, metabolomes, spectral libraries "
        "with NIST, exposome, medicinal chemistry, patents, literature, vendors) "
        "plus all depositors, from SID-Map, CID-SID and CID-InChI-Key"
    )

    external: Path = Field(
        default=Path("data/external"), description="Directory of the downloads"
    )
    output: Path = Field(
        default=Path("data/prepared/depositors-v2"), description="Directory to write"
    )
    work: Path = Field(
        default=Path.home() / ".cache/enveda-tmp/depositors",
        description="Scratch directory for unpacked text and partitions",
    )

    def cli_cmd(self) -> None:
        self.work.mkdir(parents=True, exist_ok=True)
        names = self.work / "source_names.tsv"
        extract(
            self.external / SID_MAP,
            self.work / "sid_source.tsv",
            MAWK_SOURCES,
            names,
        )
        extract(self.external / CID_KEY, self.work / "cid_key.tsv", MAWK_KEYS)
        extract(self.external / CID_SID, self.work / "cid_sid.tsv", MAWK_PAIRS)
        sid_source = to_parquet(
            self.work / "sid_source.tsv",
            ["sid", "source"],
            {"sid": pl.UInt32, "source": pl.UInt16},
        )
        cid_key = to_parquet(
            self.work / "cid_key.tsv",
            ["cid", "key"],
            {"cid": pl.UInt32, "key": pl.String},
        )
        cid_sid = to_parquet(
            self.work / "cid_sid.tsv",
            ["cid", "sid"],
            {"cid": pl.UInt32, "sid": pl.UInt32},
        )
        sources = source_classes(names, self.external / SOURCE_TABLE)
        kinds = np.full(int(sources["source"].max()) + 1, DROPPED, np.uint8)
        kinds[sources["source"].to_numpy()] = sources["kind"].to_numpy()

        frame = pl.read_parquet(sid_source)
        source_of = np.full(int(frame["sid"].max()) + 1, MISSING, np.uint16)
        source_of[frame["sid"].to_numpy()] = frame["source"].to_numpy()
        del frame
        hashed = (
            pl.scan_parquet(cid_key)
            .select("cid", hash=pl.col("key").hash(0))
            .collect(engine="streaming")
        )
        hash_of = np.zeros(int(hashed["cid"].max()) + 1, np.uint64)
        hash_of[hashed["cid"].to_numpy()] = hashed["hash"].to_numpy()
        del hashed

        parts = self.work / "pairs"
        parts.mkdir(exist_ok=True)
        total = pl.scan_parquet(cid_sid).select(pl.len()).collect().item()
        for start in tqdm(range(0, total, CHUNK), desc="CID-SID"):
            chunk = pl.scan_parquet(cid_sid).slice(start, CHUNK).collect()
            cids = chunk["cid"].to_numpy()
            sids = chunk["sid"].to_numpy()
            del chunk
            inside = (cids < len(hash_of)) & (sids < len(source_of))
            cids, sids = cids[inside], sids[inside]
            source = source_of[sids]
            keys = hash_of[cids]
            kept = (source != MISSING) & (keys != 0)
            kept[kept] = kinds[source[kept]] != DROPPED
            pairs = pl.DataFrame({"hash": keys[kept], "source": source[kept]})
            for (part,), group in (
                pairs.with_columns(part=(pl.col("hash") % PARTS).cast(pl.UInt8))
                .partition_by("part", as_dict=True)
                .items()
            ):
                group.drop("part").unique().write_parquet(
                    parts / f"part-{part:02d}-{start // CHUNK:03d}.parquet"
                )

        kind_frame = sources.select("source", "kind")
        keyed = pl.scan_parquet(cid_key).select("key", hash=pl.col("key").hash(0))
        frames = []
        for part in tqdm(range(PARTS), desc="keys"):
            pairs = (
                pl.scan_parquet(parts / f"part-{part:02d}-*.parquet")
                .unique()
                .join(kind_frame.lazy(), on="source")
            )
            counts = pairs.group_by("hash").agg(
                *[
                    (pl.col("kind") == index).sum().cast(pl.UInt16).alias(name)
                    for index, name in enumerate(CLASSES)
                ],
                depositors=pl.len().cast(pl.UInt16),
            )
            names_part = (
                keyed.filter(pl.col("hash") % PARTS == part)
                .unique()
                .collect(engine="streaming")
            )
            if names_part["hash"].n_unique() != names_part.height:
                raise ValueError(f"key hash collision in part {part}")
            frames.append(
                counts.collect(engine="streaming")
                .join(names_part, on="hash")
                .drop("hash")
            )
        table = pl.concat(frames).sort("key").select("key", *CLASSES, "depositors")
        self.output.mkdir(parents=True, exist_ok=True)
        table.write_parquet(self.output / DEPOSITORS)
        sources.write_parquet(self.output / SOURCES)
        shares = {name: int((table[name] > 0).sum()) for name in CLASSES}
        print(f"keys {table.height:,}", shares, flush=True)
        write_manifest(
            self.output,
            "depositors",
            {
                "keys": table.height,
                "keys_with_class": shares,
                "classes": list(CLASSES),
            },
            [
                str(self.external / path)
                for path in (SID_MAP, CID_SID, CID_KEY, SOURCE_TABLE)
            ],
        )


if __name__ == "__main__":
    CliApp.run(DepositorCLI)
