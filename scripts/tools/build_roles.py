import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from tqdm import tqdm

import scripts.tools.build_e180_replay as e180_replay
from enveda_casmi.chemistry import split_hash
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import FINGERPRINTS, LABELS, MANIFEST, STRUCTURES
from enveda_casmi.evaluation.similarity import nearest_similarity
from enveda_casmi.provenance import write_manifest
from enveda_casmi.training.lightning import RELATIVE_SIMILARITY
from scripts.tools.build_e180_replay import structure_table
from scripts.tools.build_multiplex_replay import ADDUCTS, SOURCE

HOLD_OUT_FOLD = 0
READ_FOLD = 0
TIMSTOF_HELDOUT = Path("data/prepared/timstof-heldout/molecules.parquet")
NP_REPLAY = Path("data/prepared/np-replay/molecules.parquet")
MULTIPLEX_REPLAY = Path("data/prepared/multiplex-replay/molecules.parquet")
MASSSPECGYM = Path("outputs/experiments/forward-models/massspecgym/labels.parquet")
NATURAL_PRODUCTS = "enveda-np-examples"
ENAMINE = "enveda-180"
WORKERS = 16


class RolesCLI(CLISettings):
    model_config = describe(
        "Build the role table every training reads: hold-out (hash fold 0 of 5, plus "
        "the Multiplex replay molecules; structures sharing an InChIKey first block "
        "with training go to training) and training (the rest, plus Multiplex "
        "structures that share no formula with a replay molecule), with the hold-out's "
        "inner folds, the read fold and its read order, and slice flags "
        "(massspecgym_train among them). Prints the counts"
    )

    config: Path = Field(description="Experiment YAML file, for the prepared data")
    device: str = Field(
        "cuda", description="Device for the nearest-training similarity"
    )

    def cli_cmd(self) -> None:
        RDLogger.DisableLog("rdApp.*")
        e180_replay.WORKERS = WORKERS
        config = load_config(self.config)
        output = config.roles_dir
        labelled = labelled_table(config)
        multiplex = multiplex_table(config, labelled)
        roles = pl.concat([labelled, multiplex], how="diagonal_relaxed")
        roles, conflicts = without_key_conflicts(roles)
        roles = with_novelty(config, roles, torch.device(self.device))
        roles = with_read_order(roles)
        output.mkdir(parents=True, exist_ok=True)
        roles.write_parquet(output / "roles.parquet")
        counts = report(roles, conflicts)
        write_manifest(
            output,
            "roles",
            {
                "structures": config.structures_dir.name,
                "spectra": config.spectra_dir.name,
                "fold_count": config.validation.fold_count,
                "counts": counts,
            },
            [
                str(TIMSTOF_HELDOUT),
                str(NP_REPLAY),
                str(MULTIPLEX_REPLAY),
                str(MASSSPECGYM),
                str(SOURCE),
            ],
        )


def massspecgym_keys(path: Path) -> pl.Series:
    return (
        pl.read_parquet(path)
        .filter(pl.col("fold") == "train")["inchikey"]
        .str.slice(0, 14)
    )


def labelled_table(config) -> pl.DataFrame:
    structures = pl.read_parquet(config.structures_dir / STRUCTURES)
    raw = pl.read_parquet(config.raw_dir / "train.parquet", columns=["inchikey14"])[
        "inchikey14"
    ]
    spectra = pl.read_parquet(
        config.spectra_dir / "spectra.parquet",
        columns=["row", "normalized_smiles", "ingest_lib", "timstof"],
    ).join(pl.read_parquet(config.structures_dir / LABELS), on="normalized_smiles")
    spectra = spectra.with_columns(raw_key=raw.gather(spectra["row"]).str.slice(0, 14))
    per_structure = spectra.group_by("structure").agg(
        libraries=pl.col("ingest_lib").unique().sort(),
        raw_keys=pl.col("raw_key").drop_nulls().unique().sort(),
        timstof=(pl.col("timstof") > 0.5).any(),
        spectra=pl.len(),
    )
    retrieval = json.loads((config.retrieval_dir / MANIFEST).read_text())
    if config.structures_dir.name not in retrieval["inputs"]:
        raise ValueError(
            f"{config.retrieval_dir.name} is not built on {config.structures_dir.name}"
        )
    labelled = config.retrieval_dir / "labelled"
    coconut = np.load(labelled / "coconut.npy")
    articles = np.load(labelled / "articles.npy")
    keys = massspecgym_keys(MASSSPECGYM).implode()
    held_332 = pl.read_parquet(TIMSTOF_HELDOUT, columns=["structure"])[
        "structure"
    ].implode()
    np_59 = (
        pl.read_parquet(NP_REPLAY, columns=["metric_key"])
        .join(structures.select("metric_key", "structure"), on="metric_key")[
            "structure"
        ]
        .implode()
    )
    table = structures.join(per_structure, on="structure", how="left").with_columns(
        source=pl.lit("labelled"),
        hash_fold=(pl.col("split_hash") % config.validation.fold_count).cast(pl.Int8),
        inner_fold=(
            (pl.col("split_hash") // config.validation.fold_count)
            % config.validation.fold_count
        ).cast(pl.Int8),
        libraries=pl.col("libraries").fill_null([]),
        raw_keys=pl.col("raw_keys").fill_null([]),
        timstof=pl.col("timstof").fill_null(False),
        spectra=pl.col("spectra").fill_null(0),
        coconut=pl.Series(coconut > 0),
        documented=pl.Series(articles > 0),
        massspecgym_train=pl.col("metric_key").str.slice(0, 14).is_in(keys)
        | pl.col("raw_keys").list.eval(pl.element().is_in(keys)).list.any(),
        heldout_332=pl.col("structure").is_in(held_332),
        np_59=pl.col("structure").is_in(np_59),
    )
    return table.with_columns(
        np_examples=pl.col("libraries").list.contains(NATURAL_PRODUCTS),
        enamine=pl.col("libraries").list.contains(ENAMINE),
        role=pl.when(pl.col("hash_fold") == HOLD_OUT_FOLD)
        .then(pl.lit("hold-out"))
        .otherwise(pl.lit("training")),
    ).with_columns(
        inner_fold=pl.when(pl.col("heldout_332") | pl.col("np_59"))
        .then(pl.lit(READ_FOLD, pl.Int8))
        .otherwise("inner_fold")
    )


def multiplex_records(paths: list[Path]) -> pl.DataFrame:
    rows = []
    for path in paths:
        current, peaks = {}, 0
        with path.open(encoding="utf-8", errors="replace") as file:
            for line in tqdm(file, desc=path.stem[-11:], mininterval=30):
                if line.startswith("BEGIN IONS"):
                    current, peaks = {}, 0
                elif line.startswith("SMILES="):
                    current["smiles"] = line[7:].strip()
                elif line.startswith("NAME="):
                    name = line.strip()
                    current["adduct"] = ADDUCTS.get(name.rsplit(" ", 1)[-1])
                    marker = name.find("known isomers: ")
                    current["isomers"] = (
                        int(name[marker + 15 :].split(";")[0].split(")")[0])
                        if marker >= 0
                        else None
                    )
                elif line.startswith("END IONS"):
                    if (
                        current.get("adduct") is not None
                        and current.get("smiles")
                        and peaks >= 5
                    ):
                        rows.append(current)
                elif line[:1].isdigit():
                    peaks += 1
    return pl.DataFrame(
        rows, schema={"smiles": pl.String, "adduct": pl.String, "isomers": pl.Int32}
    )


def formula(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    return None if molecule is None else CalcMolFormula(molecule)


def multiplex_table(config, labelled: pl.DataFrame) -> pl.DataFrame:
    records = multiplex_records(sorted(SOURCE.glob("*.mgf")))
    smiles = records.group_by("smiles").agg(
        spectra=pl.len(),
        isomers=pl.col("isomers").max(),
        isomer_free=(pl.col("isomers") == 0).all(),
    )
    described = structure_table(smiles["smiles"], config.fingerprint).with_columns(
        formula=pl.col("smiles").map_elements(formula, return_dtype=pl.String)
    )
    structures = (
        smiles.join(described, on="smiles")
        .group_by("metric_key")
        .agg(
            pl.col("smiles", "fingerprint", "formula").first(),
            pl.col("spectra").sum(),
            pl.col("isomers").max(),
            pl.col("isomer_free").all(),
        )
    )
    known = labelled.filter(
        pl.col("metric_key").is_in(structures["metric_key"].implode())
    )
    print("multiplex structures", structures.height, "labelled", known.height)
    replay = pl.read_parquet(MULTIPLEX_REPLAY, columns=["metric_key"])["metric_key"]
    external = structures.filter(
        ~pl.col("metric_key").is_in(labelled["metric_key"].implode())
    )
    replay_formulas = external.filter(pl.col("metric_key").is_in(replay.implode()))[
        "formula"
    ].implode()
    return external.with_columns(
        source=pl.lit("multiplex"),
        split_hash=pl.col("metric_key").map_elements(
            split_hash, return_dtype=pl.UInt32
        ),
        massspecgym_train=pl.col("metric_key")
        .str.slice(0, 14)
        .is_in(massspecgym_keys(MASSSPECGYM).implode()),
        multiplex_replay=pl.col("metric_key").is_in(replay.implode()),
        shares_replay_formula=pl.col("formula").is_in(replay_formulas),
        raw_keys=pl.lit([], pl.List(pl.String)),
        libraries=pl.lit(["multiplex"], pl.List(pl.String)),
    ).with_columns(
        hash_fold=(pl.col("split_hash") % config.validation.fold_count).cast(pl.Int8),
        inner_fold=(
            (pl.col("split_hash") // config.validation.fold_count)
            % config.validation.fold_count
        ).cast(pl.Int8),
        role=pl.when("multiplex_replay")
        .then(pl.lit("hold-out"))
        .when("shares_replay_formula")
        .then(pl.lit("cut"))
        .otherwise(pl.lit("training")),
    )


def with_novelty(config, roles: pl.DataFrame, device: torch.device) -> pl.DataFrame:
    fingerprints = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    width = fingerprints.shape[1]

    def packed(frame: pl.DataFrame) -> np.ndarray:
        stored = frame.filter(pl.col("source") == "labelled")["structure"].to_numpy()
        external = frame.filter(pl.col("source") == "multiplex")[
            "fingerprint"
        ].to_list()
        parts = [np.asarray(fingerprints[np.sort(stored)])] if len(stored) else []
        if external:
            parts.append(
                np.frombuffer(b"".join(external), dtype=np.uint8).reshape(-1, width)
            )
        return np.concatenate(parts)

    held = roles.filter(pl.col("role") == "hold-out")
    ordered = pl.concat(
        [
            held.filter(pl.col("source") == "labelled").sort("structure"),
            held.filter(pl.col("source") == "multiplex"),
        ]
    )
    nearest = nearest_similarity(
        packed(ordered), packed(roles.filter(pl.col("role") == "training")), device
    )
    found = ordered.select(
        "source", "structure", "metric_key", nearest=pl.Series(nearest)
    )
    return (
        roles.join(found, on=["source", "metric_key"], how="left", suffix="_found")
        .drop("structure_found", "fingerprint")
        .with_columns(
            novel=pl.col("nearest") < RELATIVE_SIMILARITY,
            multiplex=pl.col("source") == "multiplex",
        )
    )


def with_read_order(roles: pl.DataFrame) -> pl.DataFrame:
    read = (
        (pl.col("role") == "hold-out")
        & (pl.col("source") == "labelled")
        & (pl.col("inner_fold") == READ_FOLD)
    )
    ranked = (
        roles.filter(read)
        .with_columns(
            priority=pl.when("np_examples")
            .then(0)
            .when(~pl.col("enamine"))
            .then(1)
            .otherwise(2),
            tie=pl.col("metric_key").map_elements(
                lambda key: split_hash(f"read|{key}"), return_dtype=pl.UInt64
            ),
        )
        .sort("priority", "tie")
        .select("structure", read_order=pl.int_range(pl.len(), dtype=pl.Int32))
    )
    return roles.with_columns(read=read).join(ranked, on="structure", how="left")


def shared_blocks(roles: pl.DataFrame) -> pl.Series:
    keyed = roles.filter(pl.col("role") != "cut").select(
        "role", block=pl.concat_list(pl.col("metric_key").str.slice(0, 14), "raw_keys")
    )
    blocks = keyed.explode("block").drop_nulls("block").unique(["role", "block"])
    return (
        blocks.group_by("block")
        .agg(pl.col("role").n_unique())
        .filter(pl.col("role") > 1)["block"]
    )


def without_key_conflicts(roles: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    shared = shared_blocks(roles).implode()
    moved = (pl.col("role") == "hold-out") & pl.concat_list(
        pl.col("metric_key").str.slice(0, 14), "raw_keys"
    ).list.eval(pl.element().is_in(shared)).list.any()
    count = roles.filter(moved).height
    roles = roles.with_columns(
        role=pl.when(moved).then(pl.lit("training")).otherwise("role")
    )
    left = shared_blocks(roles).len()
    if left:
        raise ValueError(f"{left} InChIKey first blocks still in both roles")
    return roles, {"hold_out_moved_for_shared_block": count}


def report(roles: pl.DataFrame, conflicts: dict) -> dict:
    held = roles.filter(pl.col("role") == "hold-out")
    labelled = held.filter(pl.col("source") == "labelled")
    read = roles.filter("read")
    natural = pl.col("np_examples") | pl.col("coconut")
    counts = {
        "labelled_structures": roles.filter(pl.col("source") == "labelled").height,
        "hash_fold_0": roles.filter(
            (pl.col("source") == "labelled") & (pl.col("hash_fold") == 0)
        ).height,
        "hold_out_massspecgym_train": labelled.filter("massspecgym_train").height,
        "read_fold_massspecgym_train": read.filter("massspecgym_train").height,
        "hold_out_labelled": labelled.height,
        "hold_out_labelled_with_spectra": labelled.filter(pl.col("spectra") > 0).height,
        "hold_out_multiplex_replay": held.filter(
            pl.col("source") == "multiplex"
        ).height,
        "multiplex_replay_massspecgym_train": held.filter(
            (pl.col("source") == "multiplex") & pl.col("massspecgym_train")
        ).height,
        "multiplex_training": roles.filter(
            (pl.col("source") == "multiplex") & (pl.col("role") == "training")
        ).height,
        "multiplex_training_isomer_free": roles.filter(
            (pl.col("source") == "multiplex")
            & (pl.col("role") == "training")
            & pl.col("isomer_free")
        ).height,
        "multiplex_cut_shared_formula": roles.filter(pl.col("role") == "cut").height,
        "training_labelled": roles.filter(
            (pl.col("source") == "labelled") & (pl.col("role") == "training")
        ).height,
        "heldout_332_in_hold_out": labelled.filter("heldout_332").height,
        "heldout_332_total": roles.filter("heldout_332").height,
        "np_59_in_hold_out": labelled.filter("np_59").height,
        "np_59_total": roles.filter("np_59").height,
        "read_fold": read.height,
        "read_fold_np_examples": read.filter("np_examples").height,
        "read_fold_non_enamine": read.filter(~pl.col("enamine")).height,
        **conflicts,
    }
    shares = {
        "enamine": labelled["enamine"].mean(),
        "timstof": labelled["timstof"].mean(),
        "np_examples": labelled["np_examples"].mean(),
        "coconut": labelled["coconut"].mean(),
        "natural_products": labelled.select(natural.mean()).item(),
        "novel": labelled["novel"].mean(),
        "undocumented": (~labelled["documented"]).mean(),
    }
    counts["novel_natural_products"] = labelled.filter(natural & pl.col("novel")).height
    counts["read_fold_novel_natural_products"] = read.filter(
        natural & pl.col("novel")
    ).height
    counts["read_fold_novel_non_enamine_outside_massspecgym"] = read.filter(
        pl.col("novel") & ~pl.col("enamine") & ~pl.col("massspecgym_train")
    ).height
    counts["read_fold_test_like"] = read.filter(
        pl.col("heldout_332") | pl.col("np_59") | pl.col("np_examples")
    ).height
    for name, value in counts.items():
        print(f"{name:45} {value:>9,}")
    for name, value in shares.items():
        print(f"hold-out labelled share {name:21} {value:>9.3f}")
    print(
        labelled.explode("libraries")
        .group_by("libraries")
        .len()
        .sort("len", descending=True)
    )
    return counts | {f"share_{name}": round(value, 4) for name, value in shares.items()}


if __name__ == "__main__":
    CliApp.run(RolesCLI)
