import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
import torch.nn.functional as F

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    SIDE_STRUCTURES,
    STRUCTURES,
    MoleculeDataset,
    data_loader,
    isomer_lists,
    load_bond_marginals,
)
from enveda_casmi.evaluation.metrics import reciprocal_rank
from enveda_casmi.formulas import EXACT_MASSES, FORMULA_SCALE, candidate_formulas
from enveda_casmi.inference.generation import (
    VOTE_FLOOR,
    VOTE_WEIGHT,
    Candidate,
    generate,
    rank_by_count,
    ranked_formulas,
    vote_shares,
)
from enveda_casmi.modeling.encoder import adapt_pretrained_context
from enveda_casmi.modeling.formula_chain import (
    CHAINS,
    DEAD,
    candidate_keys,
    jittered_masks,
    mass_log_prob_np,
)
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modeling.tokens import ConditionedTokens
from enveda_casmi.modular.formulas import decoded_ranked
from enveda_casmi.training.losses import chosen_nll, graph_losses
from enveda_casmi.training.runs import (
    LOG_STEPS,
    ClippedModule,
    compile_denoiser,
    configure_compiler,
    constant_schedule,
    linear_decay,
    resumed_optimizer,
    step_schedule,
)
from enveda_casmi.training.splits import (
    DECIDING,
    ENCODER_DECIDING,
    HOLD_OUT_ROLE,
    LABELLED_SOURCE,
    LOOSE_PRECURSOR,
    RELATIVE_SIMILARITY,
    ROLE_FLAGS,
    ROLES,
    SUBSETS,
    TIMSTOF_QUERIES,
    TRAINING_ROLE,
    bank_rows,
    corrected_adducts,
    fold_blocks,
    fold_roles,
    labelled_spectra,
    measured_spectra,
    multiplex_rows,
    natural_product_structures,
    role_rows,
    role_table,
    spare_row,
    timstof_queries,
    training_rows,
    unique_peaks,
)

__all__ = [
    "DECIDING",
    "ENCODER_DECIDING",
    "HOLD_OUT_ROLE",
    "LABELLED_SOURCE",
    "LOOSE_PRECURSOR",
    "NLL_FLOOR",
    "RELATIVE_SIMILARITY",
    "ROLES",
    "ROLE_FLAGS",
    "SUBSETS",
    "TIMSTOF_QUERIES",
    "TRAINING_ROLE",
    "MoleculeDataModule",
    "MoleculeModule",
    "answer_rank",
    "bank_rows",
    "calibrated_reads",
    "chain_ranked",
    "corrected_adducts",
    "decoded_ranked",
    "fold_blocks",
    "fold_roles",
    "formula_fields",
    "formula_rank",
    "graph_losses",
    "isomer_rr",
    "labelled_spectra",
    "measured_spectra",
    "multiplex_rows",
    "natural_product_structures",
    "role_rows",
    "role_table",
    "row_mean",
    "spare_row",
    "timstof_queries",
    "token_auc",
    "top_fields",
    "training_rows",
    "unique_peaks",
]

RETRIEVAL_LOADER = 1
FORMULA_LIST = 5
SOURCES = ("graph",)
PRECISION_BITS = 64
TOP_FORMULAS = 4
NLL_FLOOR = 1e-3
RARE_BIT = 0.05
SMALL_ATOMS = 20
LARGE_ATOMS = 30
FADE_EPOCHS = 2
FADE_RATE = 3.0
GATE_CLOSED = 0.2


def row_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)


def calibrated_reads(logits: torch.Tensor, targets: torch.Tensor) -> dict:
    with torch.inference_mode(False):
        fit = torch.arange(len(logits), device=logits.device) % 2 == 0
        scale = torch.ones((), device=logits.device, requires_grad=True)
        offset = torch.zeros((), device=logits.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([scale, offset], max_iter=50)

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            logits[fit] * scale + offset, targets[fit]
        )
        loss.backward()
        return loss

    with torch.inference_mode(False), torch.enable_grad():
        logits, targets = logits.clone(), targets.clone()
        optimizer.step(closure)
    with torch.no_grad():
        probabilities = (logits * scale + offset).sigmoid()
        chosen = logits.topk(PRECISION_BITS, dim=1).indices
        on_bits = targets.sum(dim=1).clamp(min=1)
        reads = {
            "calibrated_true_mass": (probabilities * targets).sum(dim=1) / on_bits,
            "calibrated_mass_ratio": probabilities.sum(dim=1) / on_bits,
            "calibrated_strength_false": row_mean(
                probabilities.gather(1, chosen), 1 - targets.gather(1, chosen)
            ),
        }
        return {
            name: torch.where(fit, torch.nan, value).tolist()
            for name, value in reads.items()
        }


def token_auc(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    above = scores.unsqueeze(2) > scores.unsqueeze(1)
    ties = scores.unsqueeze(2) == scores.unsqueeze(1)
    pairs = labels.unsqueeze(2) * (1 - labels).unsqueeze(1)
    wins = (above.float() + 0.5 * ties.float()) * pairs
    return wins.sum(dim=(1, 2)) / pairs.sum(dim=(1, 2))


def answer_rank(guesses: list[Candidate], answer: str) -> float:
    return reciprocal_rank([item.key for item in guesses], answer)


def chain_ranked(
    formulas: np.ndarray, scores: np.ndarray, mass: float, votes: tuple | None
) -> np.ndarray:
    errors = (formulas @ EXACT_MASSES - mass) / mass * 1e6
    scores = scores + mass_log_prob_np(errors)
    if votes is not None:
        scores = scores + VOTE_WEIGHT * np.log(
            vote_shares(formulas, *votes) + VOTE_FLOOR
        )
    order = np.argsort(-scores, kind="stable")
    return formulas[order], scores[order]


def top_fields(formulas: np.ndarray, scores: np.ndarray, truth: np.ndarray) -> dict:
    if not len(scores):
        return {"formula_nll4": -float(np.log(NLL_FLOOR)), "formula_p1": float("nan")}
    top = scores[:TOP_FORMULAS] - scores[0]
    weights = np.exp(top) / np.exp(top).sum()
    found = np.flatnonzero((formulas[:TOP_FORMULAS] == truth).all(axis=1))
    chance = weights[found[0]] if len(found) else 0.0
    return {
        "formula_nll4": -float(np.log(max(chance, NLL_FLOOR))),
        "formula_p1": float(weights[0]),
    }


def isomer_rr(
    isomers: tuple[dict, np.ndarray] | None,
    structure: int,
    scores: np.ndarray,
) -> float:
    if isomers is None or structure not in isomers[0]:
        return float("nan")
    bits = np.unpackbits(isomers[1][isomers[0][structure]], axis=1).astype(np.float32)
    cosine = (
        bits
        @ scores
        / np.maximum(np.sqrt(bits.sum(axis=1)) * np.linalg.norm(scores), 1e-9)
    )
    return 1.0 / (1 + int((cosine[1:] >= cosine[0]).sum()))


def formula_rank(formulas: np.ndarray, truth: np.ndarray) -> int:
    matches = np.flatnonzero((formulas == truth).all(axis=1))
    return int(matches[0]) if len(matches) else -1


def formula_fields(
    precision: float, bit_metrics: dict, rank: int, head_rank: int | None = None
) -> dict:
    fields = {
        "bit_precision": precision,
        **bit_metrics,
        "formula_top1": rank == 0,
        "formula_top5": 0 <= rank < FORMULA_LIST,
        "formula_listed": rank >= 0,
    }
    if head_rank is not None:
        fields |= {
            "formula_head_top1": head_rank == 0,
            "formula_head_top5": 0 <= head_rank < FORMULA_LIST,
        }
    return fields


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
        self.isomers = isomer_lists(self.config.paths.isomer_lists)
        self.flags = {
            row.pop("structure"): row
            for row in fold_roles(self.config)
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
        self.validation_logits = []
        self.cooldown: tuple[int, dict] | None = None
        self.step_offset = 0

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
            if weights == paths.encoder_weights:
                state = adapt_pretrained_context(state)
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
        if self.config.model.formula_head in CHAINS:
            spectrum = tokens.spectrum
            masks = batch["formula_chain_masks"]
            if self.config.model.formula_head == "listfree" and self.training:
                masks = jittered_masks(
                    CHAINS["listfree"],
                    batch["formulas"],
                    self.config.generation.mass_tolerance_ppm,
                    jitter=True,
                )
            formula = model.formula_chain.loss(
                spectrum.summary(),
                spectrum.values,
                spectrum.padding,
                batch["formula_chain_truth"],
                masks,
            )
        else:
            mean, log_variance = model.predict_formula(tokens)
            sizes = batch["formula_sizes"]
            owners = batch["formula_owners"]
            residual = batch["formula_choices"] / FORMULA_SCALE - mean[owners]
            choice_scores = -0.5 * (
                residual**2 * (-log_variance[owners]).exp() + log_variance[owners]
            ).sum(dim=-1)
            formula = chosen_nll(choice_scores.float(), owners, sizes)
        certain = batch["certain"].float()
        bits = F.binary_cross_entropy_with_logits(
            model.predict_fingerprint(tokens).float(),
            batch["fingerprints"],
            reduction="none",
        ).mean(dim=1)
        fingerprint = (bits * certain).sum() / certain.sum().clamp(min=1)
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
            "fingerprint": self.config.trainer.fingerprint_weight * fingerprint,
            "retrieval": self.config.trainer.retrieval_weight * tokens.retrieval,
        }
        return losses, tokens

    def training_step(self, batch: dict, batch_index: int) -> torch.Tensor:
        step = self.global_step + self.step_offset
        done = step / (FADE_EPOCHS * self.trainer.num_training_batches)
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
            self.encoder_rows(
                batch, tokens, dataset, precisions.tolist(), bit_metrics, probabilities
            )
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
        probabilities: torch.Tensor,
    ) -> None:
        isomers = self.trainer.datamodule.isomers
        self.validation_logits.append(
            (tokens.logits.detach().float(), batch["fingerprints"].float())
        )
        probabilities = probabilities.cpu().numpy()
        masses = batch["neutral_masses"].tolist()
        truths = batch["formulas"].cpu().numpy()
        votes = tokens.votes
        tolerance = self.config.generation.mass_tolerance_ppm
        head = self.config.model.formula_head
        chain = head == "chain"
        if head in CHAINS:
            spectrum = tokens.spectrum
            summaries = spectrum.summary()
        if head == "listfree":
            started = time.perf_counter()
            keys, errors, rest = candidate_keys(
                CHAINS[head], batch["neutral_masses"].to(summaries.device), tolerance
            )
            decoded, totals = self.model.formula_chain.decode(
                summaries, spectrum.values, spectrum.padding, keys, errors, rest
            )
            decoded, totals = decoded.cpu().numpy(), totals.cpu().numpy()
            decode_seconds = (time.perf_counter() - started) / len(masses)
        elif not chain:
            means, log_variances = self.model.predict_formula(tokens)
            means = means.float().cpu().numpy()
            log_variances = log_variances.float().cpu().numpy()
        for index, group in enumerate(batch["groups"].tolist()):
            if chain:
                formulas = candidate_formulas(masses[index], tolerance)
                scores = self.model.formula_chain.score(
                    summaries[index],
                    spectrum.values[index],
                    spectrum.padding[index],
                    formulas,
                )
                lists = [
                    chain_ranked(formulas, scores, masses[index], chosen)
                    for chosen in (None if votes is None else votes[index], None)
                ]
            elif head == "listfree":
                alive = totals[index] > DEAD / 2
                lists = [
                    decoded_ranked(decoded[index][alive], totals[index][alive], chosen)
                    for chosen in (None if votes is None else votes[index], None)
                ]
            else:
                lists = [
                    ranked_formulas(
                        means[index],
                        log_variances[index],
                        masses[index],
                        tolerance,
                        chosen,
                    )
                    for chosen in (None if votes is None else votes[index], None)
                ]
            ranks = [formula_rank(item[0], truths[index]) for item in lists]
            fields = self.molecule_fields(dataset, group)
            self.validation_rows.append(
                {
                    **fields,
                    **formula_fields(
                        precisions[index], bit_metrics[index], ranks[0], ranks[1]
                    ),
                    **top_fields(*lists[1], truths[index]),
                    **(
                        {"decode_seconds": decode_seconds} if head == "listfree" else {}
                    ),
                    "isomer_rr": isomer_rr(
                        isomers, fields["structure"], probabilities[index]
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
            "formula_head_top1",
            "formula_head_top5",
        )
        for name in names:
            self.log(f"val/{name}", results[name].cast(pl.Float64).mean())
        self.log(
            "val/rare_recall",
            results.filter(pl.col("rare_bits") > 0)["rare_recall"].mean(),
        )
        for name in ("isomer_rr",):
            if name in results.columns:
                value = results[name].fill_nan(None).mean()
                if value is not None:
                    self.log(f"val/{name}", value)

    def on_validation_epoch_end(self) -> None:
        results = pl.DataFrame(self.validation_rows)
        self.validation_rows.clear()
        torch.cuda.empty_cache()
        if self.validation_logits:
            logits, targets = (
                torch.cat(part) for part in zip(*self.validation_logits, strict=True)
            )
            self.validation_logits.clear()
            results = results.with_columns(
                pl.Series(name, values, dtype=pl.Float64)
                for name, values in calibrated_reads(logits, targets).items()
            )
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
            resumed_optimizer(optimizer, state)
            return step_schedule(optimizer, linear_decay(optimizer, steps))
        return step_schedule(
            optimizer, constant_schedule(optimizer, self.config.trainer.warmup_steps)
        )
