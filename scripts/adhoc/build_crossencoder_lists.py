import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand

from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.queries import cached_arrays
from enveda_casmi.crossencoder.sets import (
    HOLD_OUT_SPLIT,
    LOCAL_CONFIG,
    ROLE_COLUMNS,
    eligible_spectra,
    molecule_table,
    spectrum_polarity,
    write_set,
)
from enveda_casmi.crossencoder.store import (
    EXACT_COPY_SHARE,
    EXTRA_SPLIT,
    EXTRA_WORLD,
    MEMORY_OWNERS,
    WORLDS,
    referenced,
)
from enveda_casmi.crossencoder.worlds import (
    BANNED,
    ban_pool,
    banked_spectra,
    banned_rows,
    own_references,
    query_rows,
)
from enveda_casmi.training.lightning import HOLD_OUT_ROLE, LABELLED_SOURCE
from enveda_casmi.training.splits import fold_role_table

SEED = 0
MULTIPLEX_SOURCE = "multiplex"
MULTIPLEX_REPLAY = Path("data/prepared/multiplex-replay")


class Common(BaseModel):
    output: Path = Field(description="Set directory")
    config: Path = Field(
        default=LOCAL_CONFIG, description="Config with local data paths"
    )
    threads: int = Field(default=4, description="Torch threads")


def fold_counts(molecules: pl.DataFrame, spectra: pl.DataFrame) -> list[dict]:
    per_molecule = spectra.group_by("molecule_id").len("spectra_rows")
    return (
        molecules.join(per_molecule, on="molecule_id", how="left")
        .group_by("inner_fold")
        .agg(
            pl.len().alias("molecules"),
            pl.col("structure").n_unique().alias("structures"),
            pl.col("spectra_rows").sum().alias("spectra"),
            pl.col("massspecgym_train").sum(),
            pl.col("novel").sum(),
            (pl.col("novel") & ~pl.col("documented")).sum().alias("novel_undocumented"),
            pl.col("coconut").sum(),
            pl.col("enamine").sum(),
            (pl.col("timstof_share") > 0).sum().alias("timstof"),
        )
        .sort("inner_fold")
        .to_dicts()
    )


class FoldSet(Common):
    fold: int = Field(
        default=0, ge=0, description="Hash fold held out (fold_role_table's roles)"
    )


class Holdout(FoldSet):
    model_config = describe(
        "Molecules of the one-model ranker's hold-out set: every (structure, library) "
        "molecule of the role table's labelled hold-out (hash fold --fold, all five "
        "inner folds; build_fold_roles.py's per-fold roles for folds 1-4) with a "
        "test-adduct spectrum within the precursor and mass tolerances, "
        "all of those spectra as its query (test.parquet, streamed from the raw "
        "spectra) and molecules.parquet with split heldout and the role flags "
        "(inner_fold, read, read_order, nearest training Tanimoto, novel, documented, "
        "coconut, enamine, np_examples, heldout_332, np_59, massspecgym_train). Lists "
        "stay whole for every molecule; train_crossencoder.py picks the training and "
        "read molecules by inner fold, and massspecgym_train molecules get no class-2 "
        "or class-3 list. Writes holdout.json with the counts per inner fold"
    )

    def cli_cmd(self) -> None:
        config = load_config(self.config)
        eligible = eligible_spectra(config)
        roles = fold_role_table(config, self.fold).filter(
            pl.col("source") == LABELLED_SOURCE, pl.col("role") == HOLD_OUT_ROLE
        )
        roles = roles.select(
            pl.col("structure").cast(eligible.schema["structure"]), *ROLE_COLUMNS
        )
        spectra = eligible.join(roles, on="structure", how="semi").sort("row")
        molecules = (
            molecule_table(spectra)
            .join(roles, on="structure", how="left")
            .with_columns(split=pl.lit(HOLD_OUT_SPLIT))
        )
        write_set(config, spectra, molecules, self.output)
        keys = spectra.join(
            molecules.select("structure", "ingest_lib", "molecule_id"),
            on=["structure", "ingest_lib"],
        )
        report = {
            "fold": self.fold,
            "molecules": molecules.height,
            "structures": molecules["structure"].n_unique(),
            "hold_out_structures": roles.height,
            "hold_out_structures_without_spectra": roles.height
            - molecules["structure"].n_unique(),
            "spectra": spectra.height,
            "read_fold_molecules": int(molecules["read"].sum()),
            "folds": fold_counts(molecules, keys),
        }
        (self.output / "holdout.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)


class Multiplex(FoldSet):
    model_config = describe(
        "Multiplex replay molecules of the ranker's hold-out, the class-2-world truths "
        "of train_crossencoder.py fit --extra-root: the role table's rows of source "
        "multiplex and role hold-out with no known isomer in any record (isomer_free), "
        "their spectra and pool facts from --data's replay joined by metric key "
        "(raises unless every row joins exactly once); molecules.parquet with "
        "structure -1, library multiplex, class 2, split multiplex, inner_fold, nearest "
        "and novel from the role table, massspecgym_train false; test.parquet; an "
        "empty banned.npz. Lists of split multiplex drop molecules whose truth is not "
        "listed, and fit leaves out the read fold's molecules. Writes multiplex.json"
    )

    data: Path = Field(default=MULTIPLEX_REPLAY, description="Multiplex replay set")

    def cli_cmd(self) -> None:
        config = load_config(self.config)
        roles = fold_role_table(config, self.fold).filter(
            pl.col("source") == MULTIPLEX_SOURCE,
            pl.col("role") == HOLD_OUT_ROLE,
        )
        kept = roles.filter("isomer_free").select(
            "metric_key", "inner_fold", "nearest", "novel"
        )
        replay = pl.read_parquet(self.data / "molecules.parquet")
        frame = kept.join(replay, on="metric_key", how="inner", suffix="_replay")
        if frame.height != kept.height or frame["metric_key"].n_unique() != kept.height:
            raise ValueError(
                f"{kept.height} isomer-free hold-out rows, {frame.height} joined once"
            )
        spectra = pl.read_parquet(self.data / "test.parquet").filter(
            pl.col("molecule_id").is_in(frame["molecule_id"].implode())
        )
        molecules = (
            frame.drop("polarity")
            .join(spectrum_polarity(spectra), on="molecule_id", maintain_order="left")
            .select(
                "molecule_id",
                pl.lit(-1, pl.Int32).alias("structure"),
                pl.lit(MULTIPLEX_SOURCE).alias("library"),
                "metric_key",
                "mass",
                "polarity",
                "documented",
                "coconut",
                "novel",
                pl.col("nearest").cast(pl.Float64),
                "inner_fold",
                pl.lit(False).alias("massspecgym_train"),
                pl.lit(WORLDS[EXTRA_WORLD]).alias("class"),
                pl.lit(EXTRA_SPLIT).alias("split"),
                pl.lit(False).alias("exact_copy"),
            )
            .sort("molecule_id")
        )
        self.output.mkdir(parents=True, exist_ok=True)
        molecules.write_parquet(self.output / "molecules.parquet")
        spectra.sort("molecule_id", maintain_order=True).write_parquet(
            self.output / "test.parquet"
        )
        np.savez(
            self.output / BANNED,
            lengths=np.zeros(molecules.height, np.int64),
            rows=np.zeros(0, np.int64),
        )
        report = {
            "fold": self.fold,
            "hold_out_rows": roles.height,
            "isomer_free": molecules.height,
            "spectra": spectra.height,
            "folds": molecules.group_by("inner_fold")
            .agg(pl.len().alias("molecules"), pl.col("novel").sum())
            .sort("inner_fold")
            .to_dicts(),
        }
        (self.output / "multiplex.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)


class Banned(Common):
    model_config = describe(
        "Class-1 world at the spectrum level: per molecule the bank rows removed "
        "from the kNN prior, the spectral list and the neighbours (its query "
        "spectra and the re-deposits of them, probe_spectral_dedup.py's loose key: "
        "precursor and the five most intense peaks rounded to 0.01, any other row "
        "of the structure), the remaining own spectra staying as references; "
        "molecules without a reference spectrum of a query polarity are not "
        "class-1 rows, except a share (--exact-share, 15 percent) of the class-1 rows, drawn from them, that keep "
        "an exact copy of a query spectrum (nothing banned). Writes banned.npz, "
        "adds exact_copy to molecules.parquet and prints the class-1 share"
    )

    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")
    exact_share: float = Field(
        default=EXACT_COPY_SHARE,
        description="Share of the class-1 rows that keep an exact copy (molecules "
        "carry the exact_copy flag for reads without them)",
    )
    seed: int = Field(default=SEED, description="Random seed")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        local = load_config(self.config)
        molecules = pl.read_parquet(self.output / "molecules.parquet").drop(
            "exact_copy", strict=False
        )
        owners = np.load(self.joint / MEMORY_OWNERS)
        banked = banked_spectra(
            local, np.flatnonzero(owners >= 0), molecules["structure"]
        )
        queries = query_rows(self.output)
        pool = ban_pool(local, banked, queries)
        banned = banned_rows(
            banked, pool, cached_arrays(pool, local), molecules, queries
        )
        grouped = {key[0]: frame for key, frame in banked.group_by("structure")}
        nothing = np.zeros(0, np.int64)
        polarity = molecules["polarity"].to_numpy()
        structures = molecules["structure"].to_list()
        own = np.stack(
            [
                own_references(grouped.get(structure), rows)
                for structure, rows in zip(structures, banned, strict=True)
            ]
        )
        whole = np.stack(
            [
                own_references(grouped.get(structure), nothing)
                for structure in structures
            ]
        )
        eligible = referenced(polarity, own)
        copyable = referenced(polarity, whole) & ~eligible
        generator = np.random.default_rng(self.seed)
        quota = round(self.exact_share / (1 - self.exact_share) * eligible.sum())
        chosen = generator.choice(
            np.flatnonzero(copyable), min(quota, int(copyable.sum())), replace=False
        )
        copies = np.zeros(molecules.height, bool)
        copies[chosen] = True
        for item in chosen:
            banned[item] = nothing
        np.savez(
            self.output / BANNED,
            lengths=np.array([len(item) for item in banned]),
            rows=np.concatenate(banned),
        )
        molecules = molecules.with_columns(exact_copy=pl.Series(copies))
        molecules.write_parquet(self.output / "molecules.parquet")
        flagged = pl.col("massspecgym_train")
        report = (
            molecules.with_columns(
                reference=pl.Series(eligible), class_one=pl.Series(eligible | copies)
            )
            .group_by("inner_fold")
            .agg(
                pl.len().alias("molecules"),
                pl.col("reference").sum(),
                pl.col("exact_copy").sum(),
                pl.col("class_one").sum(),
                pl.col("class_one").mean().alias("class_one_share"),
                flagged.sum().alias("massspecgym_train"),
                (flagged & pl.col("class_one")).sum().alias("massspecgym_class_one"),
                (flagged & ~pl.col("class_one")).sum().alias("massspecgym_no_world"),
            )
            .sort("inner_fold")
        )
        (self.output / "banned.json").write_text(
            json.dumps(report.to_dicts(), indent=2)
        )
        print(report, flush=True)


class OwnReference(Common):
    model_config = describe(
        "Own-timsTOF-reference rows of a tier A set (own-timstof-reference arm): every "
        "enveda-180 molecule with two or more spectra of one adduct and first "
        "collision energy gets one class-1-only row, molecule_id <id>-own. One such "
        "group per molecule and one spectrum of it are drawn (seeded); that spectrum "
        "leaves the query and stays in the bank as the truth's reference, exempt from "
        "the loose-key ban (the other query spectra and their re-deposits are banned "
        "as in `banned`). Writes molecules.parquet (own_reference true, exact_copy "
        "false), test.parquet and banned.npz of the rows only; build_crossencoder_caches.py "
        "merge joins them to the source set after set, encode, pool and the class-1 "
        "de novo draw"
    )

    source: Path = Field(description="Tier A set directory")
    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")
    library: str = Field(default="enveda-180", description="Library of the rows")
    seed: int = Field(default=SEED, description="Random seed")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        local = load_config(self.config)
        molecules = pl.read_parquet(self.source / "molecules.parquet")
        test = pl.read_parquet(self.source / "test.parquet")
        chosen = molecules.filter(pl.col("library") == self.library).select(
            "molecule_id"
        )
        groups = (
            test.join(chosen, on="molecule_id")
            .with_columns(first=pl.col("collision_energy_ev").list.first())
            .group_by("molecule_id", "adduct", "first")
            .agg(pl.col("source_row").sort())
            .filter(pl.col("source_row").list.len() >= 2)
            .sort("molecule_id", "adduct", "first")
        )
        generator = np.random.default_rng(self.seed)
        kept = {}
        for (name,), frame in groups.group_by("molecule_id", maintain_order=True):
            rows = frame["source_row"][int(generator.integers(frame.height))].to_list()
            kept[name] = int(rows[int(generator.integers(len(rows)))])
        references = pl.DataFrame(
            {"molecule_id": list(kept), "reference_row": list(kept.values())},
            schema={"molecule_id": pl.String, "reference_row": pl.Int32},
        )
        rows = molecules.join(references, on="molecule_id").with_columns(
            pl.col("spectra") - 1,
            molecule_id=pl.col("molecule_id") + "-own",
            exact_copy=pl.lit(False),
            own_reference=pl.lit(True),
        )
        spectra = (
            test.join(references, on="molecule_id")
            .filter(pl.col("source_row") != pl.col("reference_row"))
            .drop("reference_row")
            .with_columns(molecule_id=pl.col("molecule_id") + "-own")
        )
        self.output.mkdir(parents=True, exist_ok=True)
        spectra.write_parquet(self.output / "test.parquet")
        reference_rows = rows["reference_row"].to_numpy().astype(np.int64)
        rows = rows.drop("reference_row")
        rows.write_parquet(self.output / "molecules.parquet")
        owners = np.load(self.joint / MEMORY_OWNERS)
        banked = banked_spectra(local, np.flatnonzero(owners >= 0), rows["structure"])
        queries = query_rows(self.output)
        pool = ban_pool(local, banked, queries)
        banned = banned_rows(banked, pool, cached_arrays(pool, local), rows, queries)
        banned = [
            item[item != reference]
            for item, reference in zip(banned, reference_rows, strict=True)
        ]
        np.savez(
            self.output / BANNED,
            lengths=np.array([len(item) for item in banned]),
            rows=np.concatenate(banned),
        )
        grouped = {key[0]: frame for key, frame in banked.group_by("structure")}
        own = np.stack(
            [
                own_references(grouped.get(structure), item)
                for structure, item in zip(
                    rows["structure"].to_list(), banned, strict=True
                )
            ]
        )
        eligible = referenced(rows["polarity"].to_numpy(), own)
        print(
            rows.with_columns(class_one=pl.Series(eligible))
            .group_by("split")
            .agg(pl.len().alias("molecules"), pl.col("class_one").sum()),
            f"groups {groups.height}, molecules with a group {len(kept)}",
            flush=True,
        )


class BuildCLI(CLISettings):
    model_config = describe(
        "Molecules and class-1 world of the ranker's sets (stages holdout, multiplex, "
        "banned; own-reference for the own-timsTOF-reference rows); "
        "the joint-independent and joint-pack caches follow in "
        "build_crossencoder_caches.py"
    )

    holdout: CliSubCommand[Holdout] = command(Holdout)
    multiplex: CliSubCommand[Multiplex] = command(Multiplex)
    banned: CliSubCommand[Banned] = command(Banned)
    own_reference: CliSubCommand[OwnReference] = command(OwnReference)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(BuildCLI)
