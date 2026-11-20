import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand

import scripts.adhoc.mine_coconut_class2 as mine
from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.sets import (
    LABELLED,
    LOCAL_CONFIG,
    VALIDATION_ROWS,
    blocked_structures,
    chosen_spectra,
    eligible_spectra,
    molecule_table,
    write_set,
)
from enveda_casmi.crossencoder.store import MEMORY_OWNERS, REFERENCE, WORLDS, referenced
from enveda_casmi.crossencoder.worlds import (
    BANNED,
    banked_spectra,
    load_banned,
    own_references,
)
from enveda_casmi.data.dataset import STRUCTURES as LABELLED_STRUCTURES
from enveda_casmi.data.spectra import (
    NEGATIVE_ADDUCT_IDS,
    POSITIVE_ADDUCT_IDS,
    spectrum_features,
)
from enveda_casmi.training.lightning import RELATIVE_SIMILARITY

SEED = 0
EXTERNAL_LIBRARIES = {
    "np-replay": "enveda-np-examples",
    "e180-replay": "enveda-180",
    "multiplex": "multiplex",
}
EXTERNAL_DATA = {"multiplex": "multiplex-replay"}
MOLECULES = 990
ROWS = 2026
CONTROL_MOLECULES = 2000


class Common(BaseModel):
    output: Path = Field(description="Set directory")
    config: Path = Field(
        default=LOCAL_CONFIG, description="Resolved config with local data paths"
    )
    threads: int = Field(default=4, description="Torch threads")


class Validation(Common):
    model_config = describe(
        "Validation set of the cross-encoder in the layout of build_crossencoder_lists.py "
        "select: the (structure, library) molecules of the plain final rows of the "
        "validation (source validation) whose rows are eligible, outside MassSpecGym's training fold, their raw "
        "spectra as test.parquet and molecules.parquet with split validation, the "
        "novel, documented and coconut flags carried from those rows (the decision "
        "rows of the board-like metric); raises unless there are 990 molecules. Every "
        "list is rebuilt from here by the shared stages"
    )

    rows: Path = Field(
        default=VALIDATION_ROWS,
        description="final-rows-plain.parquet of the validation",
    )

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        config = load_config(self.config)
        found = pl.read_parquet(self.rows).filter(pl.col("source") == "validation")
        eligible = eligible_spectra(config)
        flags = (
            found.group_by("structure", "library")
            .agg(pl.col("novel", "documented", "coconut", "eligible").first())
            .rename({"library": "ingest_lib"})
            .with_columns(pl.col("structure").cast(eligible.schema["structure"]))
        )
        keys = ["structure", "ingest_lib"]
        spectra = chosen_spectra(eligible, flags.select(keys))
        blocked = blocked_structures(config, spectra)
        disagree = (
            spectra.select(keys)
            .unique()
            .join(flags.select(*keys, "eligible"), on=keys)
            .filter(pl.col("eligible") == pl.col("structure").is_in(blocked.implode()))
            .height
        )
        spectra = spectra.join(
            flags.filter("eligible").select(keys), on=keys, how="semi"
        )
        molecules = (
            molecule_table(spectra)
            .drop("documented", "coconut")
            .join(flags, on=keys, how="left")
            .with_columns(split=pl.lit("validation"))
        )
        report = {
            "molecules": molecules.height,
            "spectra": spectra.height,
            "eligible_in_rows": int(flags["eligible"].sum()),
            "eligible_disagreeing_with_both_keys": disagree,
            "rows_by_class": {
                name: count
                for name, count in found.filter(pl.col("eligible"))
                .group_by("class")
                .len()
                .iter_rows()
            },
            "novel": int(molecules["novel"].sum()),
            "coconut": int(molecules["coconut"].sum()),
        }
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "validation.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        if molecules.height != MOLECULES:
            raise ValueError(f"expected {MOLECULES} molecules outside MassSpecGym")
        write_set(config, spectra, molecules.drop("eligible"), self.output)


class External(Common):
    model_config = describe(
        "External-truth set of the prior-dropout choice in the layout of select, from a "
        "replay set of data/prepared (np-replay: the 59 natural products; "
        "timstof-heldout: the 332 held-out timsTOF structures; e180-replay: the "
        "Enveda-180 replay): molecules.parquet (structure = the truth's labelled id or "
        "-1, library, metric_key, mass, polarity bitmask, documented, coconut, novel, "
        "nearest, `class` = class 2 for the first two sets (own structure masked, as "
        "inference) and the pool class of the replay for e180, split = the source "
        "name), test.parquet as in the replay, and an empty banned.npz (no molecule "
        "has a class-1 world, so no class-1 draw is needed). --molecules draws a "
        "seeded subset (e180: 500). The set then runs the shared stages (set, "
        "encode, pool, sample_crossencoder_novo --world masked, candidates, "
        "predicted); --tier-a reports the molecules of a tier A set that share a "
        "metric key with it"
    )

    source: str = Field(
        description="np-replay, timstof-heldout, e180-replay or multiplex "
        "(the class-2 Multiplex truths of build_multiplex_replay.py, set split multiplex)"
    )
    data: Path | None = Field(
        default=None,
        description="Replay directory (default data/prepared/<source>, "
        "data/prepared/multiplex-replay for multiplex)",
    )
    molecules: int = Field(default=0, description="Molecules to draw (0 = all)")
    tier_a: Path | None = Field(
        default=None, description="Tier A set directory to count overlaps against"
    )
    seed: int = Field(default=SEED, description="Random seed")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        config = load_config(self.config)
        data = self.data or Path("data/prepared") / EXTERNAL_DATA.get(
            self.source, self.source
        )
        frame = pl.read_parquet(data / "molecules.parquet")
        if self.molecules and frame.height > self.molecules:
            chosen = np.random.default_rng(self.seed).choice(
                frame.height, self.molecules, replace=False
            )
            frame = frame.select(pl.all().gather(np.sort(chosen)))
        spectra = pl.read_parquet(data / "test.parquet").filter(
            pl.col("molecule_id").is_in(frame["molecule_id"].implode())
        )
        keys = pl.read_parquet(
            config.structures_dir / LABELLED_STRUCTURES, columns=["metric_key"]
        )["metric_key"]
        place = {key: index for index, key in enumerate(keys)}
        structures = np.array(
            [place.get(key, -1) for key in frame["metric_key"]], np.int64
        )
        known = structures >= 0
        polarity = (
            spectrum_features(spectra)
            .group_by("molecule_id")
            .agg(
                positive=pl.col("adduct_id").is_in(POSITIVE_ADDUCT_IDS).any(),
                negative=pl.col("adduct_id").is_in(NEGATIVE_ADDUCT_IDS).any(),
            )
            .select(
                "molecule_id",
                polarity=(
                    pl.col("positive").cast(pl.Int8)
                    + 2 * pl.col("negative").cast(pl.Int8)
                ),
            )
        )
        frame = frame.drop("polarity", strict=False).with_columns(
            structure=pl.Series(structures)
        )
        if "class" not in frame.columns:
            frame = frame.with_columns(pl.lit(WORLDS[1]).alias("class"))
        library = (
            pl.col("libraries")
            if "libraries" in frame.columns
            else pl.lit(EXTERNAL_LIBRARIES[self.source])
        )
        if "documented" not in frame.columns:
            articles = np.load(LABELLED / "articles.npy")
            coconut = np.load(LABELLED / "coconut.npy")
            frame = frame.with_columns(
                documented=pl.Series(known & (articles[structures] > 0)),
                coconut=pl.Series(known & (coconut[structures] > 0)),
            )
        if "nearest" not in frame.columns:
            nearest = np.zeros(frame.height)
            nearest[known] = mine.nearest_other(config, structures[known])
            frame = frame.with_columns(
                nearest=pl.Series(nearest),
                novel=pl.Series(nearest < RELATIVE_SIMILARITY),
            )
        molecules = (
            frame.join(polarity, on="molecule_id", maintain_order="left")
            .with_columns(
                library=library, split=pl.lit(self.source), exact_copy=pl.lit(False)
            )
            .select(
                "molecule_id",
                pl.col("structure").cast(pl.Int32),
                "library",
                "metric_key",
                "mass",
                "polarity",
                "documented",
                "coconut",
                "novel",
                pl.col("nearest").cast(pl.Float64),
                "class",
                "split",
                "exact_copy",
            )
        )
        self.output.mkdir(parents=True, exist_ok=True)
        molecules.write_parquet(self.output / "molecules.parquet")
        spectra.write_parquet(self.output / "test.parquet")
        np.savez(
            self.output / BANNED,
            lengths=np.zeros(molecules.height, np.int64),
            rows=np.zeros(0, np.int64),
        )
        report = {
            "molecules": molecules.height,
            "spectra": spectra.height,
            "in_labelled_bank": int(known.sum()),
            "by_class": dict(molecules.group_by("class").len().iter_rows()),
            "documented": int(molecules["documented"].sum()),
            "novel": int(molecules["novel"].sum()),
        }
        if self.tier_a is not None:
            trained = pl.read_parquet(self.tier_a / "molecules.parquet")["metric_key"]
            report["tier_a_metric_key_overlap"] = int(
                molecules["metric_key"].is_in(trained.implode()).sum()
            )
        self.output.joinpath("external.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)


class Control(Common):
    model_config = describe(
        "Tier B control set of the cross-encoder in the layout of select: "
        "--molecules (structure, library) molecules drawn by seed from the labelled "
        "structures outside the tier A source (probe-isomer-negatives-20k), the "
        "validation structures and MassSpecGym's training fold (both keys), with test-adduct spectra of at least the minimum "
        "peaks, split control; the structures every tower trained on, for the "
        "in-sample side of the bit-noise and seen-structure reads"
    )

    molecules: int = Field(default=CONTROL_MOLECULES, description="Molecules to draw")
    rows: Path = Field(
        default=VALIDATION_ROWS,
        description="final-rows-plain.parquet of the validation",
    )
    seed: int = Field(default=SEED, description="Random seed")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        config = load_config(self.config)
        eligible = eligible_spectra(config).filter(
            pl.col("count") >= config.spectra.min_peaks
        )
        kind = eligible.schema["structure"]
        held = pl.concat(
            [
                pl.read_parquet(mine.SOURCE)["structure"].cast(kind),
                pl.read_parquet(self.rows)
                .filter(pl.col("source") == "validation")["structure"]
                .cast(kind),
            ]
        ).unique()
        pool = eligible.filter(~pl.col("structure").is_in(held.implode()))
        pool = pool.filter(
            ~pl.col("structure").is_in(
                blocked_structures(config, pool).implode()
            )
        )
        chosen = (
            pool.select("structure", "ingest_lib")
            .unique()
            .sort("structure", "ingest_lib")
            .sample(n=self.molecules, seed=self.seed)
        )
        spectra = chosen_spectra(pool, chosen)
        molecules = molecule_table(spectra)
        structures = molecules["structure"].unique().sort().to_numpy()
        nearest = dict(
            zip(structures, mine.nearest_other(config, structures), strict=True)
        )
        molecules = molecules.with_columns(
            nearest=pl.col("structure").replace_strict(
                nearest, return_dtype=pl.Float64
            ),
            split=pl.lit("control"),
        ).with_columns(novel=pl.col("nearest") < RELATIVE_SIMILARITY)
        write_set(config, spectra, molecules, self.output)
        print(
            molecules.select(
                pl.len(),
                pl.col("novel").sum(),
                pl.col("coconut").sum(),
                pl.col("structure").n_unique().alias("structures"),
            ),
            flush=True,
        )


class Pin(Common):
    model_config = describe(
        "Pins the validation set's class-1 rows to the decision rows after banned: "
        "banned keeps every own bank spectrum outside the query rows and their "
        "re-deposits as a reference (other libraries' spectra outside the 2,016 "
        "validation molecules, spectra the adduct and error filters dropped), the "
        "decision rows' class 1 is the molecules whose other validation libraries "
        "hold the structure; every other molecule gets all of its structure's bank "
        "rows banned, so none is a class-1 row. Rewrites banned.npz, reports the "
        "counts in validation-pin.json and raises when a decision class-1 molecule "
        "has no reference of a query polarity left"
    )

    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")
    rows: Path = Field(
        default=VALIDATION_ROWS,
        description="final-rows-plain.parquet of the validation",
    )

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        local = load_config(self.config)
        molecules = pl.read_parquet(self.output / "molecules.parquet")
        owners = np.load(self.joint / MEMORY_OWNERS)
        banked = banked_spectra(
            local, np.flatnonzero(owners >= 0), molecules["structure"]
        )
        grouped = {key[0]: frame for key, frame in banked.group_by("structure")}
        decided = pl.read_parquet(self.rows).filter(
            pl.col("source") == "validation",
            pl.col("eligible"),
            pl.col("class") == WORLDS[0],
        )
        wanted = set(
            zip(
                decided["structure"].to_list(),
                decided["library"].to_list(),
                strict=True,
            )
        )
        banned = load_banned(self.output / BANNED)
        structures = molecules["structure"].to_list()
        flags = np.array(
            [
                (structure, library) in wanted
                for structure, library in zip(
                    structures, molecules["library"].to_list(), strict=True
                )
            ]
        )
        before = referenced(
            molecules["polarity"].to_numpy(),
            np.stack(
                [
                    own_references(grouped.get(structure), rows)
                    for structure, rows in zip(structures, banned, strict=True)
                ]
            ),
        )
        pinned = [
            rows
            if flag or structure not in grouped
            else np.union1d(rows, grouped[structure]["row"].to_numpy())
            for structure, rows, flag in zip(structures, banned, flags, strict=True)
        ]
        after = referenced(
            molecules["polarity"].to_numpy(),
            np.stack(
                [
                    own_references(grouped.get(structure), rows)
                    for structure, rows in zip(structures, pinned, strict=True)
                ]
            ),
        )
        lost = molecules.filter(pl.Series(flags & ~after))["molecule_id"].to_list()
        report = {
            "decision_class_one": len(wanted),
            "decision_class_one_in_set": int(flags.sum()),
            "referenced_before": int(before.sum()),
            "referenced_not_in_decision_rows": int((before & ~flags).sum()),
            "referenced_after": int(after.sum()),
            "decision_class_one_without_reference": lost,
        }
        (self.output / "validation-pin.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        np.savez(
            self.output / BANNED,
            lengths=np.array([len(item) for item in pinned]),
            rows=np.concatenate(pinned),
        )
        if lost or int(flags.sum()) != len(wanted):
            raise ValueError("decision class-1 molecules without a reference")


class Check(BaseModel):
    model_config = describe(
        "Checks the validation set against the plain final rows once store has "
        "written reference.npy by build_crossencoder_caches.py set: molecules and rows per class of the rebuilt worlds (class 1 "
        "= molecules with an own reference of a query polarity after the loose-key "
        "re-deposits are banned, classes 2 and 3 every molecule) against the rows "
        "of the decisions; writes validation-check.json and raises unless there are "
        "990 molecules and 2,026 rows"
    )

    output: Path = Field(description="Validation set directory")
    rows: Path = Field(
        default=VALIDATION_ROWS,
        description="final-rows-plain.parquet of the validation",
    )

    def cli_cmd(self) -> None:
        molecules = pl.read_parquet(self.output / "molecules.parquet")
        reference = referenced(
            molecules["polarity"].to_numpy(),
            np.where(np.load(self.output / REFERENCE), 1, -1),
        )
        rows = pl.read_parquet(self.rows).filter(
            pl.col("source") == "validation", pl.col("eligible")
        )
        old = rows.filter(pl.col("class") == WORLDS[0]).select("structure", "library")
        new = molecules.filter(pl.Series(reference)).select("structure", "library")
        old = old.with_columns(pl.col("structure").cast(pl.Int64))
        new = new.with_columns(pl.col("structure").cast(pl.Int64))
        counts = {
            WORLDS[0]: new.height,
            WORLDS[1]: molecules.height,
            WORLDS[2]: molecules.height,
        }
        report = {
            "molecules": molecules.height,
            "rows": sum(counts.values()),
            "rows_by_class": counts,
            "rows_by_class_in_decisions": {
                name: count for name, count in rows.group_by("class").len().iter_rows()
            },
            "class_one_only_rebuilt": new.join(
                old, on=["structure", "library"], how="anti"
            ).height,
            "class_one_only_decisions": old.join(
                new, on=["structure", "library"], how="anti"
            ).height,
        }
        (self.output / "validation-check.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        if report["molecules"] != MOLECULES or report["rows"] != ROWS:
            raise ValueError(
                f"expected {MOLECULES} molecules and {ROWS} rows, see validation-check.json"
            )


class SetsCLI(CLISettings):
    model_config = describe(
        "Validation, external-truth and tier B control sets of the cross-encoder (stages "
        "validation, pin, external, control, check) in the layout of build_crossencoder_lists.py select, so "
        "every later stage of the plan runs on them unchanged"
    )

    validation: CliSubCommand[Validation] = command(Validation)
    pin: CliSubCommand[Pin] = command(Pin)
    external: CliSubCommand[External] = command(External)
    control: CliSubCommand[Control] = command(Control)
    check: CliSubCommand[Check] = command(Check)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(SetsCLI)
