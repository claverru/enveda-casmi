from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand

import scripts.adhoc.mine_coconut_class2 as mine
from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.queries import cached_arrays
from enveda_casmi.crossencoder.sets import (
    LOCAL_CONFIG,
    blocked_structures,
    chosen_spectra,
    eligible_spectra,
    molecule_table,
    write_set,
)
from enveda_casmi.crossencoder.store import (
    EXACT_COPY_SHARE,
    MEMORY_OWNERS,
    referenced,
)
from enveda_casmi.crossencoder.worlds import (
    BANNED,
    banked_spectra,
    banned_rows,
    own_references,
    query_rows,
)
from enveda_casmi.training.lightning import RELATIVE_SIMILARITY

HELD_OUT = 2000
SEED = 0


class Common(BaseModel):
    output: Path = Field(description="Set directory")
    config: Path = Field(
        default=LOCAL_CONFIG, description="Resolved config with local data paths"
    )
    threads: int = Field(default=4, description="Torch threads")


class Select(Common):
    model_config = describe(
        "Molecules of the cross-encoder's tier A set: every (structure, library) "
        "molecule of probe-isomer-negatives-20k with a test-adduct spectrum, COCONUT "
        "and not (mine_coconut_class2.py took COCONUT only), outside "
        "the role table's MassSpecGym training structures; the pool held-out split of "
        "--held-out structures (the mined held-out structures first), novel and "
        "documented flags and per-molecule context values; writes molecules.parquet "
        "and the raw spectra as test.parquet (the banned stage adds exact_copy)"
    )

    mined: Path = Field(
        default=Path("outputs/experiments/class2-coconut/queries/molecules.parquet"),
        description="Mined molecules whose held-out structures stay in the held-out set",
    )
    held_out: int = Field(default=HELD_OUT, description="Held-out structures")
    seed: int = Field(default=SEED, description="Random seed")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        config = load_config(self.config)
        chosen = pl.read_parquet(mine.SOURCE).rename({"library": "ingest_lib"})
        spectra = chosen_spectra(eligible_spectra(config), chosen)
        spectra = spectra.filter(
            ~pl.col("structure").is_in(
                blocked_structures(config, spectra).implode()
            )
        )
        molecules = molecule_table(spectra)
        structures = molecules["structure"].unique().sort().to_numpy()
        nearest = dict(
            zip(structures, mine.nearest_other(config, structures), strict=True)
        )
        generator = np.random.default_rng(self.seed)
        frame = pl.read_parquet(self.mined)
        mined = set(frame.filter("held_out")["structure"].to_list())
        mined &= set(structures.tolist())
        print(f"mined held-out structures kept: {len(mined)}", flush=True)
        others = np.array(sorted(set(structures.tolist()) - mined))
        extra = generator.choice(
            others, max(self.held_out - len(mined), 0), replace=False
        )
        held = mined | set(extra.tolist())
        molecules = molecules.with_columns(
            nearest=pl.col("structure").replace_strict(
                nearest, return_dtype=pl.Float64
            ),
            split=pl.when(pl.col("structure").is_in(sorted(held)))
            .then(pl.lit("heldout"))
            .otherwise(pl.lit("train")),
        ).with_columns(novel=pl.col("nearest") < RELATIVE_SIMILARITY)
        write_set(config, spectra, molecules, self.output)
        print(
            molecules.group_by("split").agg(
                pl.len(),
                pl.col("structure").n_unique().alias("structures"),
                pl.col("novel").sum(),
                pl.col("coconut").sum(),
            ),
            flush=True,
        )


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
        description="Share of the class-1 rows that keep an exact copy (0 for the "
        "validation and control sets)",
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
        banned = banned_rows(
            banked, cached_arrays(banked, local), molecules, query_rows(self.output)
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
        print(
            molecules.with_columns(
                reference=pl.Series(eligible), class_one=pl.Series(eligible | copies)
            )
            .group_by("split")
            .agg(
                pl.len().alias("molecules"),
                pl.col("reference").sum(),
                pl.col("exact_copy").sum(),
                pl.col("class_one").sum(),
                pl.col("class_one").mean().alias("class_one_share"),
            ),
            flush=True,
        )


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
        banned = banned_rows(
            banked, cached_arrays(banked, local), rows, query_rows(self.output)
        )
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
        "Molecules and class-1 world of a cross-encoder set (stages select, banned; "
        "own-reference for the own-timsTOF-reference rows); "
        "the joint-independent and joint-pack caches follow in "
        "build_crossencoder_caches.py"
    )

    select: CliSubCommand[Select] = command(Select)
    banned: CliSubCommand[Banned] = command(Banned)
    own_reference: CliSubCommand[OwnReference] = command(OwnReference)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(BuildCLI)
