import math
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
import torch.nn.functional as F

from enveda_casmi.chemistry import (
    ADDUCTS,
    MULTIPLES,
    OTHER_ADDUCT,
    SHIFTS,
    TEST_ADDUCT_IDS,
)
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    LABELS,
    MZS,
    SIDE_STRUCTURES,
    SPECTRA,
    STRUCTURES,
    MoleculeDataset,
    data_loader,
    load_bond_marginals,
    peak_hashes,
)
from enveda_casmi.evaluation.metrics import reciprocal_rank
from enveda_casmi.formulas import FORMULA_SCALE
from enveda_casmi.inference.generation import (
    Candidate,
    generate,
    rank_by_count,
    ranked_formulas,
)
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modeling.tokens import ConditionedTokens
from enveda_casmi.training.losses import chosen_nll, graph_losses, peak_target_loss
from enveda_casmi.training.runs import (
    LOG_STEPS,
    ClippedModule,
    compile_denoiser,
    configure_compiler,
    constant_schedule,
    linear_decay,
    step_schedule,
)

ROLES = "roles.parquet"
LABELLED_SOURCE = "labelled"
HOLD_OUT_ROLE = "hold-out"
TRAINING_ROLE = "training"
ROLE_FLAGS = (
    "nearest",
    "novel",
    "enamine",
    "timstof",
    "np_examples",
    "coconut",
    "documented",
    "massspecgym_train",
    "heldout_332",
    "np_59",
)
ENCODER_DECIDING = pl.col("novel") & ~pl.col("enamine")
DECIDING = ENCODER_DECIDING & ~pl.col("massspecgym_train")
SUBSETS = {"encoder": ENCODER_DECIDING, "deciding": DECIDING}
TIMSTOF_QUERIES = 2048
RETRIEVAL_LOADER = 1
LOOSE_PRECURSOR = 0.02
FORMULA_LIST = 5
RELATIVE_SIMILARITY = 0.7
SOURCES = ("graph", "frigid", "repair")
PRECISION_BITS = 64
RARE_BIT = 0.05
SMALL_ATOMS = 20
LARGE_ATOMS = 30
FADE_EPOCHS = 2
FADE_RATE = 3.0
GATE_CLOSED = 0.2
PEAK_TARGET_WEIGHT = 0.5


def corrected_adducts(rows: pl.DataFrame, tolerance: float) -> pl.DataFrame:
    shifts = np.array([SHIFTS[name] for name in ADDUCTS])
    multiples = np.array([MULTIPLES[name] for name in ADDUCTS], dtype=np.float64)
    polarities = np.array([1 if name.endswith("+") else -1 for name in ADDUCTS])
    adducts = rows["adduct_id"].to_numpy().astype(np.int64)
    precursors = rows["precursor_mz"].to_numpy().astype(np.float64)
    masses = rows["mass"].to_numpy()
    known = adducts < OTHER_ADDUCT
    labelled = np.where(known, adducts, 0)
    implied = (precursors[:, None] - shifts[None]) / multiples[None]
    errors = np.abs(implied - masses[:, None]) / masses[:, None] * 1e6
    errors[polarities[None] != polarities[labelled][:, None]] = np.inf
    current = errors[np.arange(len(rows)), labelled]
    best = errors.argmin(axis=1)
    relabel = known & (current > tolerance) & (errors.min(axis=1) <= tolerance)
    adducts = np.where(relabel, best, adducts)
    chosen = np.where(known, adducts, 0)
    neutral = np.where(
        known, implied[np.arange(len(rows)), chosen], rows["neutral_mass"].to_numpy()
    )
    label = multiples[chosen] * masses + shifts[chosen]
    loose = (
        known
        & (np.abs(neutral - masses) / masses * 1e6 > tolerance)
        & (np.abs(precursors - label) <= LOOSE_PRECURSOR)
    )
    return rows.with_columns(
        adduct_id=pl.Series(adducts).cast(rows["adduct_id"].dtype),
        neutral_mass=pl.Series(np.where(loose, masses, neutral)),
        precursor_mz=pl.Series(np.where(loose, label, precursors)).cast(
            rows["precursor_mz"].dtype
        ),
    )


def labelled_spectra(config: ExperimentConfig) -> pl.DataFrame:
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "metric_key", "mass"]
    )
    rows = (
        pl.read_parquet(config.spectra_dir / SPECTRA)
        .join(pl.read_parquet(config.structures_dir / LABELS), on="normalized_smiles")
        .join(structures, on="structure")
    )
    return corrected_adducts(rows, config.spectra.max_precursor_error_ppm)


def unique_peaks(rows: pl.DataFrame, config: ExperimentConfig) -> pl.DataFrame:
    hashes = peak_hashes(config.spectra_dir)[rows["row"].to_numpy()]
    return (
        rows.with_columns(pl.Series("peaks", hashes))
        .unique(["structure", "peaks"], keep="first", maintain_order=True)
        .drop("peaks")
    )


def bank_rows(config: ExperimentConfig, held: pl.DataFrame) -> pl.DataFrame:
    rows = (
        labelled_spectra(config)
        .join(held.select("structure"), on="structure", how="anti")
        .filter(pl.col("count") > 0)
        .sort("row")
    )
    return unique_peaks(rows, config)


def role_table(config: ExperimentConfig) -> pl.DataFrame:
    return pl.read_parquet(config.roles_dir / ROLES)


def role_rows(
    config: ExperimentConfig,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    spectra = labelled_spectra(config).filter(
        pl.col("adduct_id") != OTHER_ADDUCT,
        error <= config.spectra.max_precursor_error_ppm,
    )
    roles = role_table(config).filter(pl.col("source") == LABELLED_SOURCE)
    structure = pl.col("structure").cast(spectra["structure"].dtype)
    held = roles.filter(pl.col("role") == HOLD_OUT_ROLE).select(structure, "metric_key")
    train = (
        spectra.join(
            roles.filter(pl.col("role") == TRAINING_ROLE).select(structure),
            on="structure",
        )
        .filter(pl.col("count") >= config.spectra.min_peaks)
        .sort("row")
    )
    read = (
        roles.filter("read", SUBSETS[config.validation.subset])
        .sort("read_order")
        .head(config.validation.molecules)
        .select(structure)
    )
    validation = (
        spectra.join(read, on="structure")
        .filter(
            pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
            error <= config.generation.mass_tolerance_ppm,
        )
        .sort("row")
    )
    return unique_peaks(train, config), validation, held


def timstof_queries(config: ExperimentConfig) -> pl.DataFrame:
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    roles = role_table(config).filter(
        pl.col("source") == LABELLED_SOURCE, "read", "timstof"
    )
    spectra = labelled_spectra(config).filter(
        pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
        pl.col("timstof") > 0.5,
        error <= config.generation.mass_tolerance_ppm,
    )
    chosen = (
        roles.sort("read_order")
        .select(pl.col("structure").cast(spectra["structure"].dtype))
        .join(
            spectra.select("structure").unique(), on="structure", maintain_order="left"
        )
        .head(TIMSTOF_QUERIES)
    )
    return spectra.join(chosen, on="structure").sort("row")


def spare_row(validation: pl.DataFrame) -> int:
    return int(validation["row"].min())


def multiplex_rows(config: ExperimentConfig, certain_only: bool) -> pl.DataFrame:
    offset = np.load(config.spectra_dir / MZS, mmap_mode="r").shape[0]
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    rows = pl.read_parquet(config.multiplex_dir / SPECTRA).filter(
        pl.col("adduct_id") != OTHER_ADDUCT,
        error <= config.spectra.max_precursor_error_ppm,
        pl.col("count") >= config.spectra.min_peaks,
    )
    if certain_only:
        rows = rows.filter("isomer_free")
    return rows.select(
        pl.col("row").cast(pl.Int64) + offset,
        "count",
        "ingest_lib",
        "precursor_mz",
        "neutral_mass",
        "energy",
        "energy_span",
        "signal_level",
        "timstof",
        "adduct_id",
        "structure",
        "metric_key",
        "mass",
        certain="isomer_free",
    )


def training_rows(config: ExperimentConfig, train: pl.DataFrame) -> pl.DataFrame:
    side = multiplex_rows(config, certain_only=not config.trainer.encoder_only)
    return pl.concat(
        [
            train.with_columns(certain=pl.lit(True)),
            side.select(
                *(
                    pl.col(name).cast(train.schema[name])
                    for name in side.columns
                    if name in train.schema
                ),
                "certain",
            ),
        ],
        how="diagonal_relaxed",
    )


def row_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)


def token_auc(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    above = scores.unsqueeze(2) > scores.unsqueeze(1)
    ties = scores.unsqueeze(2) == scores.unsqueeze(1)
    pairs = labels.unsqueeze(2) * (1 - labels).unsqueeze(1)
    wins = (above.float() + 0.5 * ties.float()) * pairs
    return wins.sum(dim=(1, 2)) / pairs.sum(dim=(1, 2))


def answer_rank(guesses: list[Candidate], answer: str) -> float:
    return reciprocal_rank([item.key for item in guesses], answer)


def formula_rank(formulas: np.ndarray, truth: np.ndarray) -> int:
    matches = np.flatnonzero((formulas == truth).all(axis=1))
    return int(matches[0]) if len(matches) else -1


def formula_fields(precision: float, bit_metrics: dict, rank: int) -> dict:
    return {
        "bit_precision": precision,
        **bit_metrics,
        "formula_top1": rank == 0,
        "formula_top5": 0 <= rank < FORMULA_LIST,
        "formula_listed": rank >= 0,
    }


class MoleculeDataModule(L.LightningDataModule):
    def __init__(self, config: ExperimentConfig):
        super().__init__()
        self.config = config

    def setup(self, stage: str) -> None:
        if hasattr(self, "train_set"):
            return
        train, validation, held = role_rows(self.config)
        directory = self.config.structures_dir
        self.train_set = MoleculeDataset(
            training_rows(self.config, train), self.config, training=True, side=True
        )
        self.validation_set = MoleculeDataset(validation, self.config, training=False)
        self.spare_row = spare_row(validation)
        self.retrieval_set = (
            MoleculeDataset(timstof_queries(self.config), self.config, training=False)
            if self.config.trainer.encoder_only
            else None
        )
        self.bank_set = MoleculeDataset(
            bank_rows(self.config, held), self.config, training=False
        )
        if self.spare_row in set(self.bank_set.row_positions.tolist()):
            raise ValueError(
                f"spare row {self.spare_row} is in the bank: side rows write it back, "
                "so the bank refresh would be overwritten"
            )
        self.bond_marginals = load_bond_marginals(directory)
        self.metric_keys = pl.read_parquet(
            directory / STRUCTURES, columns=["metric_key"]
        )["metric_key"].to_list()
        self.flags = {
            row.pop("structure"): row
            for row in role_table(self.config)
            .filter(pl.col("source") == LABELLED_SOURCE, "read")
            .select("structure", *ROLE_FLAGS)
            .iter_rows(named=True)
        }

    def train_dataloader(self):
        return data_loader(self.train_set, self.config, training=True)

    def val_dataloader(self):
        loaders = [data_loader(self.validation_set, self.config, training=False)]
        if self.retrieval_set is not None:
            loaders.append(data_loader(self.retrieval_set, self.config, training=False))
        return loaders


class MoleculeModule(ClippedModule):
    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.config = ExperimentConfig.model_validate(config)
        self.model = MoleculeModel(self.config)
        self.validation_rows = []
        self.cooldown: tuple[int, dict] | None = None

    def setup(self, stage: str) -> None:
        configure_compiler()
        if not self.config.trainer.encoder_only:
            compile_denoiser(self.model)
        self.compiled_losses = torch.compile(self.losses, dynamic=True)

    def on_validation_start(self) -> None:
        refresh_memory(self.model.encoder, self.trainer.datamodule.bank_set)

    def on_fit_start(self) -> None:
        paths = self.config.paths
        for weights in (paths.decoder_weights, paths.encoder_weights):
            if weights is None:
                continue
            state = torch.load(weights, map_location=self.device, weights_only=True)
            loaded = self.model.load_state_dict(state, strict=False)
            if loaded.unexpected_keys:
                raise ValueError(
                    f"unknown weights in {weights}: {loaded.unexpected_keys[:5]}"
                )
        self.model.encoder.memory.load_structures(self.config.structures_dir)
        self.model.encoder.memory.load_side(
            self.config.multiplex_dir / SIDE_STRUCTURES,
            self.trainer.datamodule.spare_row,
        )
        self.model.diffusion.marginals.copy_(self.trainer.datamodule.bond_marginals)

    def losses(self, batch: dict) -> tuple[dict, torch.Tensor]:
        model = self.model
        tokens = model.encoder(batch)
        mean, log_variance = model.predict_formula(tokens)
        sizes = batch["formula_sizes"]
        owners = batch["formula_owners"]
        residual = batch["formula_choices"] / FORMULA_SCALE - mean[owners]
        choice_scores = -0.5 * (
            residual**2 * (-log_variance[owners]).exp() + log_variance[owners]
        ).sum(dim=-1)
        formula = chosen_nll(choice_scores.float(), owners, sizes)
        certain = batch["certain"].float()
        fingerprint = (
            F.binary_cross_entropy_with_logits(
                model.predict_fingerprint(tokens).float(),
                batch["fingerprints"],
                reduction="none",
            ).mean(dim=1)
            * certain
        ).sum() / certain.sum().clamp(min=1)
        graph = (
            {}
            if self.config.trainer.encoder_only
            else {
                **graph_losses(self.model, self.config, batch, tokens),
                "detection": self.config.trainer.detection_weight
                * F.binary_cross_entropy_with_logits(
                    tokens.detection, batch["fingerprints"].gather(1, tokens.chosen)
                ),
            }
        )
        if tokens.peak_logits is not None:
            graph["peak_targets"] = PEAK_TARGET_WEIGHT * peak_target_loss(
                tokens.peak_logits, batch
            )
        losses = {
            **graph,
            "formula": self.config.trainer.formula_weight * formula,
            "fingerprint": self.config.trainer.fingerprint_weight * fingerprint,
            "retrieval": self.config.trainer.retrieval_weight * tokens.retrieval,
        }
        return losses, tokens

    def training_step(self, batch: dict, batch_index: int) -> torch.Tensor:
        done = self.global_step / (FADE_EPOCHS * self.trainer.num_training_batches)
        floor = math.exp(-FADE_RATE)
        teacher = max(math.exp(-FADE_RATE * done) - floor, 0.0) / (1 - floor)
        self.model.encoder.predictor.teacher.fill_(teacher)
        losses, _ = self.compiled_losses(batch)
        total = sum(losses.values())
        if batch_index % LOG_STEPS == 0:
            for name, value in losses.items():
                self.log(f"train/{name}", value, on_step=True, on_epoch=False)
            self.log("train/loss", total, prog_bar=True, on_step=True, on_epoch=False)
        return total

    def validation_step(
        self, batch: dict, batch_index: int, dataloader_idx: int = 0
    ) -> None:
        if dataloader_idx == RETRIEVAL_LOADER:
            tokens = self.model.encoder(batch)
            self.log(
                "val/timstof_retrieval",
                tokens.retrieval,
                batch_size=len(tokens),
                add_dataloader_idx=False,
            )
            return
        losses, tokens = self.losses(batch)
        for name, value in losses.items():
            self.log(
                f"val/{name}", value, batch_size=len(tokens), add_dataloader_idx=False
            )
        chosen = tokens.logits.topk(PRECISION_BITS, dim=1).indices
        fingerprints = batch["fingerprints"].float()
        hits = fingerprints.gather(1, chosen)
        precisions = hits.mean(dim=1)
        probabilities = tokens.logits.float().sigmoid()
        strengths = probabilities.gather(1, chosen)
        rare = (self.model.encoder.memory.marginal() < RARE_BIT).float()
        gates = tokens.detection.sigmoid()
        chosen_true = fingerprints.gather(1, tokens.chosen)
        chosen_false = 1 - chosen_true
        closed = (gates < GATE_CLOSED).float()
        on_bits = fingerprints.sum(dim=1).clamp(min=1)
        rare_bits = (fingerprints * rare).sum(dim=1)
        bit_metrics = {
            "bit_recall": hits.sum(dim=1) / on_bits,
            "rare_recall": (hits * rare[chosen]).sum(dim=1) / rare_bits.clamp(min=1),
            "rare_bits": rare_bits,
            "strength_true": row_mean(strengths, hits),
            "strength_false": row_mean(strengths, 1 - hits),
            "gate_true": row_mean(gates, chosen_true),
            "gate_false": row_mean(gates, chosen_false),
            "gate_auc": token_auc(gates, chosen_true),
            "strength_auc": token_auc(
                probabilities.gather(1, tokens.chosen), chosen_true
            ),
            "false_closed": row_mean(closed, chosen_false),
            "true_closed": row_mean(closed, chosen_true),
            "mass_ratio": probabilities.sum(dim=1) / on_bits,
            "true_mass": (probabilities * fingerprints).sum(dim=1) / on_bits,
        }
        bit_metrics = [
            dict(zip(bit_metrics, values, strict=True))
            for values in zip(*(value.tolist() for value in bit_metrics.values()))
        ]
        dataset = self.trainer.datamodule.validation_set
        if self.config.trainer.encoder_only:
            self.encoder_rows(batch, tokens, dataset, precisions.tolist(), bit_metrics)
            return
        keys = self.trainer.datamodule.metric_keys
        generation = self.config.generation
        results = generate(
            self.model,
            tokens,
            batch["neutral_masses"].tolist(),
            generation.validation_samples,
            self.config,
            np.random.default_rng([self.config.seed, batch_index]),
            tokens.votes,
        )
        truths = batch["formulas"].cpu().numpy()
        groups = batch["groups"].tolist()
        precisions = precisions.tolist()
        for group, truth, result, precision, extra in zip(
            groups, truths, results, precisions, bit_metrics, strict=True
        ):
            answer = keys[int(dataset.group_structures[group])]
            self.validation_rows.append(
                {
                    **self.molecule_fields(dataset, group),
                    "reciprocal_rank": answer_rank(
                        rank_by_count(result.candidates, generation.guesses), answer
                    ),
                    "found": any(item.key == answer for item in result.candidates),
                    "truth_rate": sum(
                        item.count for item in result.candidates if item.key == answer
                    )
                    / max(result.samples, 1),
                    **{
                        f"found_by_{source}": any(
                            item.key == answer and source in item.sources
                            for item in result.candidates
                        )
                        for source in SOURCES
                    },
                    **formula_fields(
                        precision, extra, formula_rank(result.formulas, truth)
                    ),
                    "samples": result.samples,
                    "valid": result.valid,
                    "matched": result.matched,
                }
            )

    def molecule_fields(self, dataset: MoleculeDataset, group: int) -> dict:
        structure = int(dataset.group_structures[group])
        return {
            "library": dataset.group_libraries[group],
            "structure": structure,
            **self.trainer.datamodule.flags[structure],
            "atoms": int(np.asarray(dataset.graphs.formulas[structure, 1:]).sum()),
        }

    def encoder_rows(
        self,
        batch: dict,
        tokens: ConditionedTokens,
        dataset: MoleculeDataset,
        precisions: list,
        bit_metrics: list,
    ) -> None:
        means, log_variances = self.model.predict_formula(tokens)
        means = means.float().cpu().numpy()
        log_variances = log_variances.float().cpu().numpy()
        masses = batch["neutral_masses"].tolist()
        truths = batch["formulas"].cpu().numpy()
        votes = tokens.votes
        for index, group in enumerate(batch["groups"].tolist()):
            formulas, _ = ranked_formulas(
                means[index],
                log_variances[index],
                masses[index],
                self.config.generation.mass_tolerance_ppm,
                None if votes is None else votes[index],
            )
            self.validation_rows.append(
                {
                    **self.molecule_fields(dataset, group),
                    **formula_fields(
                        precisions[index],
                        bit_metrics[index],
                        formula_rank(formulas, truths[index]),
                    ),
                }
            )

    def log_encoder_metrics(self, results: pl.DataFrame) -> None:
        names = (
            "bit_precision",
            "bit_recall",
            "true_mass",
            "strength_true",
            "strength_false",
            "mass_ratio",
            "formula_top1",
            "formula_top5",
        )
        for name in names:
            self.log(f"val/{name}", results[name].cast(pl.Float64).mean())
        self.log(
            "val/rare_recall",
            results.filter(pl.col("rare_bits") > 0)["rare_recall"].mean(),
        )

    def on_validation_epoch_end(self) -> None:
        results = pl.DataFrame(self.validation_rows)
        self.validation_rows.clear()
        rows = Path(self.trainer.default_root_dir) / "validation"
        rows.mkdir(exist_ok=True)
        results.write_parquet(rows / f"epoch-{self.current_epoch}.parquet")
        if self.config.trainer.encoder_only:
            self.log_encoder_metrics(results)
            return
        self.log("val/mrr25", results["reciprocal_rank"].mean(), prog_bar=True)
        for name in (
            "found",
            "bit_precision",
            "formula_top1",
            "formula_top5",
            "formula_listed",
            *(f"found_by_{source}" for source in SOURCES),
        ):
            self.log(f"val/{name}", results[name].mean())
        samples = max(results["samples"].sum(), 1)
        self.log("val/valid_fraction", results["valid"].sum() / samples)
        self.log("val/formula_kept", results["matched"].sum() / samples)
        for name, selection in {
            "small": pl.col("atoms") < SMALL_ATOMS,
            "medium": pl.col("atoms").is_between(
                SMALL_ATOMS, LARGE_ATOMS, closed="left"
            ),
            "large": pl.col("atoms") >= LARGE_ATOMS,
        }.items():
            part = results.filter(selection)
            if part.height:
                self.log(f"val/found_{name}", part["found"].mean())
                self.log(f"val/mrr25_{name}", part["reciprocal_rank"].mean())
                self.log(f"val/bit_precision_{name}", part["bit_precision"].mean())
                self.log(f"val/truth_rate_{name}", part["truth_rate"].mean())
        for name in (
            "truth_rate",
            "bit_recall",
            "strength_true",
            "strength_false",
            "gate_true",
            "gate_false",
            "false_closed",
            "true_closed",
            "mass_ratio",
        ):
            self.log(f"val/{name}", results[name].mean())
        for name in ("gate_auc", "strength_auc"):
            self.log(f"val/{name}", results[name].drop_nans().mean())
        self.log(
            "val/rare_recall",
            results.filter(pl.col("rare_bits") > 0)["rare_recall"].mean(),
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.trainer.learning_rate,
            weight_decay=self.config.trainer.weight_decay,
            fused=True,
        )
        if self.cooldown is not None:
            steps, state = self.cooldown
            optimizer.load_state_dict(state)
            return step_schedule(optimizer, linear_decay(optimizer, steps))
        return step_schedule(
            optimizer, constant_schedule(optimizer, self.config.trainer.warmup_steps)
        )
