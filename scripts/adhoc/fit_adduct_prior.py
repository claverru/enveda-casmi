import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.priors import (
    ADDUCT_MODEL,
    ADDUCT_NAMES,
    ADDUCT_TERMS,
    DEPOSITOR_CLASSES,
    DEPOSITORS,
    AdductModel,
    adduct_ids,
    adduct_patterns,
    context_matrix,
    measured_mask,
    observed_mask,
)
from enveda_casmi.crossencoder.sets import LOCAL_CONFIG, eligible_spectra
from enveda_casmi.crossencoder.store import (
    DEPTH_LISTED,
    FINGERPRINTS,
    MOLECULES,
    STRUCTURES,
    Cache,
    pack_directory,
)

PRIORS_SOURCE = Path("outputs/experiments/one-model-ranker/priors")
ROOT = Path("outputs/experiments/one-model-ranker/fold0/holdout")
TABLE = Path("data/prepared/depositors-v2/depositors.parquet")
ENVEDA_LIBRARY = "enveda-180"
SEED = 20261123
VALIDATION_SHARE = 0.05
EPOCHS = 12
BATCH = 2048
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-4
CLASS_TWO = 1
SLICES = {
    "all": pl.lit(True),
    "novel undocumented": pl.col("novel") & ~pl.col("documented"),
    "enveda-180": pl.col("library") == "enveda-180",
    "other libraries": pl.col("library") != "enveda-180",
}


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    ranks = pl.Series(scores).rank("average").to_numpy()
    positive = labels.sum()
    negative = len(labels) - positive
    if positive == 0 or negative == 0:
        return float("nan")
    return float(
        (ranks[labels].sum() - positive * (positive + 1) / 2) / positive / negative
    )


def adduct_aucs(logits: np.ndarray, observed: np.ndarray, measured: np.ndarray) -> dict:
    return {
        name: {
            "auc": round(
                auc(
                    logits[measured[:, index], index],
                    observed[measured[:, index], index],
                ),
                3,
            ),
            "measured": int(measured[:, index].sum()),
            "observed": int((observed[:, index] & measured[:, index]).sum()),
        }
        for index, name in enumerate(ADDUCT_NAMES)
    }


class Depositors(BaseModel):
    model_config = describe(
        "Trim depositors-v2 to the ranker's six classes (spectral with NIST, patents, "
        "medchem, vendors, natural products, metabolomes) and the keys with any of "
        "them: the table every set's priors stage and the kernel join"
    )

    table: Path = Field(default=TABLE, description="Depositor table")
    output: Path = Field(default=PRIORS_SOURCE, description="Priors folder to write")

    def cli_cmd(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        target = self.output / DEPOSITORS
        (
            pl.scan_parquet(self.table)
            .select("key", *DEPOSITOR_CLASSES)
            .filter(pl.any_horizontal(pl.col(name) > 0 for name in DEPOSITOR_CLASSES))
            .sink_parquet(target)
        )
        rows = pl.scan_parquet(target).select(pl.len()).collect().item()
        print(json.dumps({"rows": rows, "bytes": target.stat().st_size}), flush=True)


def holdout_patterns(root: Path) -> pl.DataFrame:
    molecules = pl.read_parquet(root / MOLECULES)
    spectra = adduct_ids(
        pl.read_parquet(root / "test.parquet", columns=["molecule_id", "adduct"])
    )
    keys = pl.read_parquet(root / STRUCTURES, columns=["sid", "key"])
    return (
        molecules.join(adduct_patterns(spectra), on="molecule_id", maintain_order="left")
        .with_columns(
            pl.col("observed").fill_null(0),
            pl.col("positive_spectra").fill_null(0),
            pl.col("negative_spectra").fill_null(0),
        )
        .join(keys, left_on="metric_key", right_on="key", how="inner")
    )


class Fit(BaseModel):
    model_config = describe(
        "Fit the adduct-pattern prior: per test adduct, a logistic model of whether "
        "a molecule (one structure in one library) shows the adduct, given that its "
        "polarity was measured, from the structure's 4,096 fingerprint bits plus the "
        "polarity flags and log spectra counts, over every library; every hold-out "
        "structure (all inner folds) is left out of the fit. Writes adducts.npz and "
        "fit.json (per-adduct AUC on a 5% structure split and on the hold-out "
        "molecules)"
    )

    output: Path = Field(default=PRIORS_SOURCE, description="Priors folder to write")
    root: Path = Field(default=ROOT, description="Hold-out ranker set left out")
    config: Path = Field(default=LOCAL_CONFIG, description="Local config")
    threads: int = Field(default=4, description="Torch threads")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        torch.manual_seed(SEED)
        config = load_config(self.config)
        held = pl.read_parquet(self.root / MOLECULES, columns=["metric_key"])
        raw = (
            pl.scan_parquet(config.raw_dir / "train.parquet")
            .with_row_index("row")
            .select(pl.col("row").cast(pl.Int64), "adduct")
        )
        spectra = (
            eligible_spectra(config)
            .join(held, on="metric_key", how="anti")
            .select(
                pl.col("row").cast(pl.Int64), "structure", "metric_key", "ingest_lib"
            )
            .join(raw.collect(), on="row")
            .with_columns(molecule_id=pl.format("m{}-{}", "structure", "ingest_lib"))
        )
        overlap = spectra.join(held, on="metric_key", how="semi").height
        if overlap:
            raise ValueError(f"{overlap} spectra share a hold-out key")
        molecules = spectra.group_by("molecule_id", maintain_order=True).agg(
            pl.col("structure").first(), pl.col("metric_key").first()
        )
        patterns = molecules.join(
            adduct_patterns(adduct_ids(spectra)),
            on="molecule_id",
            maintain_order="left",
        )
        fingerprints = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
        packed = np.asarray(fingerprints[patterns["structure"].to_numpy()])
        context = context_matrix(patterns)
        observed = observed_mask(patterns)
        measured = measured_mask(patterns)
        hashed = patterns["metric_key"].hash(SEED).to_numpy()
        validation = (hashed % 1000) < VALIDATION_SHARE * 1000
        print(
            json.dumps(
                {
                    "molecules": patterns.height,
                    "validation": int(validation.sum()),
                    "spectra": spectra.height,
                }
            ),
            flush=True,
        )
        weight = torch.zeros(packed.shape[1] * 8, len(ADDUCT_NAMES), requires_grad=True)
        context_weight = torch.zeros(
            context.shape[1], len(ADDUCT_NAMES), requires_grad=True
        )
        rate = (observed & measured).sum(axis=0) / np.maximum(measured.sum(axis=0), 1)
        bias = torch.tensor(
            np.log(np.clip(rate, 1e-4, 1 - 1e-4) / (1 - np.clip(rate, 1e-4, 1 - 1e-4))),
            dtype=torch.float32,
            requires_grad=True,
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": [weight], "weight_decay": WEIGHT_DECAY},
                {"params": [context_weight, bias], "weight_decay": 0.0},
            ],
            lr=LEARNING_RATE,
        )

        def tensors(places):
            bits = torch.from_numpy(
                np.unpackbits(packed[places], axis=1).astype(np.float32)
            )
            return (
                bits,
                torch.from_numpy(context[places]),
                torch.from_numpy(observed[places].astype(np.float32)),
                torch.from_numpy(measured[places].astype(np.float32)),
            )

        def loss_terms(places):
            bits, found, target, mask = tensors(places)
            logits = bits @ weight + found @ context_weight + bias
            losses = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, target, reduction="none"
            )
            return (losses * mask).sum(), mask.sum()

        def loss_of(places):
            total, count = loss_terms(places)
            return total / count.clamp(min=1)

        training = np.flatnonzero(~validation)
        held_out = np.flatnonzero(validation)
        generator = np.random.default_rng(SEED)
        steps = EPOCHS * (-(-len(training) // BATCH))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, LEARNING_RATE, total_steps=steps, pct_start=0.1
        )
        history = []
        best = (np.inf, None)
        for epoch in range(EPOCHS):
            order = generator.permutation(training)
            for start in tqdm(
                range(0, len(order), BATCH), desc=f"epoch {epoch}", leave=False
            ):
                optimizer.zero_grad()
                loss = loss_of(order[start : start + BATCH])
                loss.backward()
                optimizer.step()
                scheduler.step()
            with torch.no_grad():
                total, count = 0.0, 0.0
                for start in range(0, len(held_out), 8192):
                    part_total, part_count = loss_terms(held_out[start : start + 8192])
                    total += part_total.item()
                    count += part_count.item()
                checked = total / max(count, 1.0)
            history.append(round(checked, 5))
            print(json.dumps({"epoch": epoch, "validation_loss": checked}), flush=True)
            if checked < best[0]:
                best = (
                    checked,
                    (
                        weight.detach().numpy().copy(),
                        context_weight.detach().numpy().copy(),
                        bias.detach().numpy().copy(),
                    ),
                )
        model = AdductModel(*best[1])
        self.output.mkdir(parents=True, exist_ok=True)
        model.save(self.output / ADDUCT_MODEL)
        logits = (
            model.structure_logits(packed[held_out])
            + context[held_out] @ model.context
            + model.bias
        )
        report = {
            "molecules": patterns.height,
            "validation_molecules": int(validation.sum()),
            "validation_loss": history,
            "validation": adduct_aucs(logits, observed[held_out], measured[held_out]),
        }
        holdout = holdout_patterns(self.root)
        structures = np.load(self.root / FINGERPRINTS, mmap_mode="r")
        for label, chosen in (
            ("holdout enveda-180", holdout["library"] == ENVEDA_LIBRARY),
            ("holdout other libraries", holdout["library"] != ENVEDA_LIBRARY),
        ):
            part = holdout.filter(chosen)
            found = model.structure_logits(
                np.asarray(structures[part["sid"].to_numpy()])
            ) + model.context_logits(part)
            report[label] = adduct_aucs(found, observed_mask(part), measured_mask(part))
        (self.output / "fit.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report), flush=True)


class Read(BaseModel):
    model_config = describe(
        "Within-list AUC of each extra prior column (truth against the other "
        "candidates, and against same-formula candidates only; ties count half) on "
        "the fold-0 class-2 lists at the ranker's depth, as the batches build them, "
        "by slice"
    )

    root: Path = Field(default=ROOT, description="Ranker set with priors/")
    pack: str = Field(default="roles", description="Joint pack name")
    fold: int = Field(default=0, description="Inner fold to read")
    output: Path = Field(description="JSON to write")

    def cli_cmd(self) -> None:
        cache = Cache(
            self.root,
            pack_directory(self.root, self.pack),
            DEPTH_LISTED,
        )
        lists = cache.lists[CLASS_TWO]
        names = [*DEPOSITOR_CLASSES, *ADDUCT_TERMS]
        rows = []
        for molecule in tqdm(cache.fold(self.fold).tolist(), desc="lists"):
            span = lists.span(molecule)
            truth = lists.truth[span]
            if not truth.any() or truth.all():
                continue
            sids = lists.sids[span]
            values = cache.extra.rows(molecule, sids, lists.masked[span])
            place = int(np.flatnonzero(truth)[0])
            same = (cache.formulas[sids] == cache.formulas[sids[place]]) & ~truth
            others = ~truth
            found = {"molecule": molecule, "same_formula": int(same.sum())}
            for index, name in enumerate(names):
                column = values[:, index]
                for label, decoys in (("all", others), ("formula", same)):
                    if decoys.any():
                        found[f"{name}/{label}"] = float(
                            (
                                (column[place] > column[decoys])
                                + 0.5 * (column[place] == column[decoys])
                            ).mean()
                        )
            rows.append(found)
        frame = pl.DataFrame(rows, infer_schema_length=None).join(
            cache.molecules.with_row_index("molecule").select(
                pl.col("molecule").cast(pl.Int64), "novel", "documented", "library"
            ),
            on="molecule",
        )
        report = {}
        for label, chosen in SLICES.items():
            part = frame.filter(chosen)
            report[label] = {
                "lists": part.height,
                "lists_with_formula_decoys": int((part["same_formula"] > 0).sum()),
            } | {
                column: round(float(part[column].mean()), 3)
                for column in part.columns
                if "/" in column
            }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1), flush=True)


class AdductPriorCLI(CLISettings):
    model_config = describe(
        "Candidate priors every one-model ranker reads: the trimmed "
        "depositor table, the adduct-pattern model and their within-list read on "
        "fold 0; run build_crossencoder_caches.py priors on a set between fit and read"
    )

    depositors: CliSubCommand[Depositors] = command(Depositors)
    fit: CliSubCommand[Fit] = command(Fit)
    read: CliSubCommand[Read] = command(Read)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(AdductPriorCLI)
