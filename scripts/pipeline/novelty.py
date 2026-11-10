import gzip
import zipfile

import polars as pl
from pydantic import ConfigDict

from enveda_casmi.config import ConfigOptions, load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import LABELS

KEY_PREFIX = 14
OUTPUT = "novel_structures.parquet"
COCONUT = "coconut/coconut_csv-11-2026.zip"
PUBCHEM = "pubchem/CID-InChI-Key.gz"


class NoveltyOptions(ConfigOptions):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "List structures absent from PubChem and COCONUT, as a "
            "Class 3 proxy for validation"
        }
    )


def pubchem_keys(path, wanted: set[str]) -> set[str]:
    found = set()
    with gzip.open(path, "rt") as lines:
        for line in lines:
            key = line.rstrip("\n").rsplit("\t", 1)[-1][:KEY_PREFIX]
            if key in wanted:
                found.add(key)
    return found


def coconut_keys(path) -> set[str]:
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as file:
        table = pl.read_csv(file.read(), infer_schema_length=0)
    column = next(name for name in table.columns if "inchi_key" in name.lower())
    return set(table[column].str.slice(0, KEY_PREFIX).drop_nulls().to_list())


def main() -> None:
    args, overrides = parse_experiment_arguments(NoveltyOptions)
    config = load_config(args.config, overrides=overrides)
    external = config.paths.data_root / "external"
    labels = pl.read_parquet(config.structures_dir / LABELS)
    keys = (
        pl.scan_parquet(config.raw_dir / "train.parquet")
        .select("normalized_smiles", "inchikey14")
        .unique()
        .collect()
        .join(labels, on="normalized_smiles")
    )
    wanted = set(keys["inchikey14"].to_list())
    present = pubchem_keys(external / PUBCHEM, wanted) | coconut_keys(
        external / COCONUT
    )
    novel = keys.group_by("structure").agg(
        pl.col("inchikey14").is_in(list(present)).any().alias("present")
    )
    novel = novel.filter(~pl.col("present")).select("structure").sort("structure")
    novel.write_parquet(config.structures_dir / OUTPUT)
    print(f"{novel.height} of {keys['structure'].n_unique()} structures are absent")


if __name__ == "__main__":
    main()
