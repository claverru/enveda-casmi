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
    split_hash,
)
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    LABELS,
    SPECTRA,
    STRUCTURES,
    MoleculeDataset,
    data_loader,
    load_bond_marginals,
    peak_hashes,
)
from enveda_casmi.evaluation.metrics import reciprocal_rank
from enveda_casmi.evaluation.similarity import nearest_similarity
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
from enveda_casmi.training.losses import chosen_nll, graph_losses
from enveda_casmi.training.runs import (
    LOG_STEPS,
    ClippedModule,
    compile_denoiser,
    configure_compiler,
    cosine_schedule,
    step_schedule,
)

NATURAL_PRODUCT_LIBRARY = "enveda-np-examples"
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


def held_ranks(molecules: pl.DataFrame, seed: int) -> pl.DataFrame:
    ranks = [
        split_hash(f"{seed}|{key}|{library}")
        for key, library in molecules.select("metric_key", "ingest_lib").iter_rows()
    ]
    return molecules.with_columns(rank=pl.Series(ranks)).sort("rank", "metric_key")


def labelled_spectra(config: ExperimentConfig) -> pl.DataFrame:
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES,
        columns=["structure", "metric_key", "split_hash", "mass"],
    ).with_columns(fold=pl.col("split_hash") % config.validation.fold_count)
    rows = (
        pl.read_parquet(config.spectra_dir / SPECTRA)
        .join(pl.read_parquet(config.structures_dir / LABELS), on="normalized_smiles")
        .join(
            structures.select("structure", "metric_key", "fold", "mass"), on="structure"
        )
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


def fold_rows(
    config: ExperimentConfig, fold: int
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    spectra = labelled_spectra(config).filter(
        pl.col("adduct_id") != OTHER_ADDUCT,
        error <= config.spectra.max_precursor_error_ppm,
    )
    settings = config.validation
    if settings.molecules > settings.held_out:
        raise ValueError(
            f"validation.molecules {settings.molecules} exceeds "
            f"validation.held_out {settings.held_out}"
        )
    validation = spectra.filter(
        pl.col("fold") == fold,
        pl.col("ingest_lib").is_in(settings.libraries),
        pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
    )
    molecules = held_ranks(
        validation.select("structure", "metric_key", "ingest_lib").unique(),
        config.seed,
    )
    natural = pl.col("ingest_lib") == NATURAL_PRODUCT_LIBRARY
    closest = molecules.filter(natural)
    others = molecules.filter(~natural).head(max(settings.held_out - closest.height, 0))
    held = pl.concat([closest, others]).select("structure", "ingest_lib")
    train = (
        spectra.join(held.select("structure"), on="structure", how="anti")
        .filter(pl.col("count") >= config.spectra.min_peaks)
        .sort("row")
    )
    listed = error <= config.generation.mass_tolerance_ppm
    validation = (
        validation.join(held.head(settings.molecules), on=["structure", "ingest_lib"])
        .filter(listed)
        .sort("row")
    )
    return unique_peaks(train, config), validation, held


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
    def __init__(self, config: ExperimentConfig, fold: int):
        super().__init__()
        self.config = config
        self.fold = fold

    def setup(self, stage: str) -> None:
        train, validation, held = fold_rows(self.config, self.fold)
        directory = self.config.structures_dir
        trained = np.sort(train["structure"].unique().to_numpy())
        self.train_set = MoleculeDataset(train, self.config, training=True)
        self.validation_set = MoleculeDataset(validation, self.config, training=False)
        self.bank_set = MoleculeDataset(
            bank_rows(self.config, held), self.config, training=False
        )
        self.bond_marginals = load_bond_marginals(directory)
        self.metric_keys = pl.read_parquet(
            directory / STRUCTURES, columns=["metric_key"]
        )["metric_key"].to_list()
        fingerprints = self.validation_set.graphs.fingerprints
        structures = np.unique(self.validation_set.group_structures)
        nearest = nearest_similarity(
            np.array(fingerprints[structures]),
            np.array(fingerprints[trained]),
            torch.device("cuda"),
        )
        self.nearest = dict(zip(structures.tolist(), nearest.tolist(), strict=True))

    def train_dataloader(self):
        return data_loader(self.train_set, self.config, training=True)

    def val_dataloader(self):
        return data_loader(self.validation_set, self.config, training=False)


class MoleculeModule(ClippedModule):
    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.config = ExperimentConfig.model_validate(config)
        self.model = MoleculeModel(self.config)
        self.validation_rows = []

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
        fingerprint = F.binary_cross_entropy_with_logits(
            model.predict_fingerprint(tokens).float(), batch["fingerprints"]
        )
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
        losses = {
            **graph,
            "formula": self.config.trainer.formula_weight * formula,
            "fingerprint": fingerprint,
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

    def validation_step(self, batch: dict, batch_index: int) -> None:
        losses, tokens = self.losses(batch)
        for name, value in losses.items():
            self.log(f"val/{name}", value, batch_size=len(tokens))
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
            "nearest": self.trainer.datamodule.nearest[structure],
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
        for suffix, part in {
            "": results,
            "_relative": results.filter(pl.col("nearest") >= RELATIVE_SIMILARITY),
            "_novel": results.filter(pl.col("nearest") < RELATIVE_SIMILARITY),
        }.items():
            if not part.height:
                continue
            for name in names:
                self.log(f"val/{name}{suffix}", part[name].cast(pl.Float64).mean())
            self.log(
                f"val/rare_recall{suffix}",
                part.filter(pl.col("rare_bits") > 0)["rare_recall"].mean(),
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
            "relative": pl.col("nearest") >= RELATIVE_SIMILARITY,
            "novel": pl.col("nearest") < RELATIVE_SIMILARITY,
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
        natural = results.filter(pl.col("library") == NATURAL_PRODUCT_LIBRARY)
        if natural.height:
            self.log("val/mrr25_np", natural["reciprocal_rank"].mean())
            self.log("val/formula_top1_np", natural["formula_top1"].mean())

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.trainer.learning_rate,
            weight_decay=self.config.trainer.weight_decay,
            fused=True,
        )
        scheduler = cosine_schedule(
            optimizer,
            int(self.trainer.estimated_stepping_batches),
            self.config.trainer.warmup_fraction,
        )
        return step_schedule(optimizer, scheduler)
