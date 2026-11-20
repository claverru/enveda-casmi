import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, Sampler

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    SIDE_STRUCTURES,
    STRUCTURES,
    MoleculeDataset,
    batch_to,
    data_loader,
)
from enveda_casmi.formulas import FORMULA_SCALE
from enveda_casmi.mist.annotation import merged
from enveda_casmi.modular.fingerprints import (
    FRAGMENT_SPECTRA,
    mist_fingerprints,
    mist_fragments,
)
from enveda_casmi.modular.formulas import FORMULA_TOP, encoder_formulas
from enveda_casmi.modular.joint import (
    REBUILT_BUFFERS,
    FragmentStates,
    JointModel,
    Switches,
    blend,
    mist_weights,
)
from enveda_casmi.modular.structures import sample_structures
from enveda_casmi.training.lightning import (
    FADE_EPOCHS,
    FADE_RATE,
    PRECISION_BITS,
    multiplex_rows,
    role_rows,
    spare_row,
    timstof_queries,
)
from enveda_casmi.training.losses import chosen_nll, graph_losses
from enveda_casmi.training.pretraining import DECODER_PREFIXES
from enveda_casmi.training.runs import (
    COOLDOWN_SEED,
    LOADER_THREADS,
    LOG_STEPS,
    ClippedModule,
    compile_denoiser,
    configure_compiler,
    configure_process,
    constant_schedule,
    cooldown_start,
    cooldown_steps,
    linear_decay,
    run_trainer,
)

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_joint_pipeline import (
    chosen_groups,
    condition_rows,
    encoder_config,
    molecule_spectra,
)
from finetune_mist import augmented, fingerprint_loss
from read_mist_read_fold import SCOPES, IsomerRead

ENCODER_MOLECULES = 100_000
ISOMER_LISTS = Path("outputs/experiments/mist-read-fold")
ISOMER_SCOPE = SCOPES[0]
FORMULA_WEIGHT = 0.1
FINGERPRINT_WEIGHT = 0.1
MIST_LEARNING_RATE = 1e-4
FUSION_LEARNING_RATE = 1e-3
MIST_WEIGHT_DECAY = 1e-6
TIMING_START = 50
SPEED_STEPS = 100
VALIDATION_BATCH = 64
VALIDATION_SAMPLES = 16
VALIDATION_MIST_BATCH = 64


class JointCLI(CLISettings):
    model_config = describe(
        "Fine-tunes formula, fingerprint and decoder as one model, end to end, on the "
        "cache of build_joint_annotations.py. Formula: the encoder screen's Gaussian "
        "count head (its encoder and kNN memory, trained on); weights over each "
        "molecule's cached candidates (truth plus the screen's best others) are the "
        "softmax of the head's log density plus the 2 ppm mass-error term (no votes "
        "in training: the memory gives them only in evaluation). Fingerprint: the "
        "mean of the encoder's bit probabilities (head plus kNN prior) and MIST's, "
        "MIST on up to --spectra-per-molecule random spectra of the molecule's set "
        "annotated under each candidate, averaged over them and mixed by those "
        "weights; a MIST trained with finetune_mist.py --merged reads instead one "
        "input per molecule x adduct x candidate, the drawn spectra merged (a "
        "build_joint_annotations.py --fragments 20 cache), its loss per input. "
        "Decoder: the structure-only pretrained decoder "
        "conditioned on that mean through its pretraining bit tokens (top 64 bits, "
        "strength = probability), so its loss reaches MIST and the encoder. Loss: "
        "graph loss + 0.1 formula NLL (the encoder's, over its mass-consistent "
        "choices) + 0.1 MIST fingerprint loss on the truth's annotation (MIST's "
        "augmentation) + 0.1 the encoder's bit BCE + the encoder's retrieval loss at "
        "its config weight. Molecule batches as in fine-tuning (size-bucketed, "
        "library weights, sampled spectrum sets); fused AdamW (encoder and decoder at "
        "the config's rate, MIST at 1e-4), trainer.warmup_steps of linear warm-up then "
        "the rates held constant, a full checkpoint (weights and AdamW state) every "
        "epoch; --cooldown-from branches a linear decay to zero over "
        "--cooldown-fraction of an epoch from one of them, then runs the epoch "
        "validation once into cooldown.json; clip 1, bf16, "
        "compiled. At each epoch end, a light validation on an evenly spaced 256 of "
        "evaluate_joint_pipeline.py's molecules with the training memory as it "
        "stands (formula list with votes, 16 samples): val/found, "
        "val/reciprocal_rank, val/bit_recall (true bits in the blended "
        "fingerprint's top 64), val/formula_top1 in metrics.csv. Appends 'step "
        "steps/s' every 100 steps to speed.txt (validation excluded). Writes "
        "data.json, timing.json, metrics/, checkpoints/ (JointModel.load reads them; "
        "the kNN memory is rebuilt at evaluation)"
    )

    encoder: Path = Field(description="Encoder screen checkpoint (config and weights)")
    decoder: Path = Field(description="Structure-only pretrained decoder.pt")
    fingerprint: Path = Field(
        description="MIST checkpoint: released or finetune_mist.py"
    )
    annotations: Path = Field(description="Folder of build_joint_annotations.py")
    output: Path = Field(description="Run directory to write")
    steps: int | None = Field(
        default=None, description="Optimizer steps; trainer.epochs passes by default"
    )
    cooldown_from: Path | None = Field(
        default=None,
        description="Full epoch checkpoint to branch a linear decay to zero from",
    )
    cooldown_fraction: float = Field(
        default=0.1, gt=0, description="Cooldown length as a fraction of an epoch"
    )
    resume: Path | None = Field(
        default=None,
        description="Checkpoint of this run to continue from at its saved step: the "
        "schedule and the epoch's batch order resume there; a full checkpoint also "
        "restores AdamW's moments, a weights-only one restarts them",
    )
    workers: int = Field(default=8, description="Loader workers")
    seed: int = Field(default=20261101, description="Seed")
    threads: int = Field(
        default=LOADER_THREADS,
        description="Torch CPU threads (the pin-memory thread sets 1; another count "
        "makes compiled graphs recompile)",
    )
    fragment_cap: int | None = Field(
        default=None,
        description="Fragments (top by intensity) kept in MIST's input on the decoder "
        "branch in training; its fingerprint loss and evaluation see the full input",
    )
    mist_weight: float = Field(
        default=0.5,
        description="Weight of MIST in the fingerprint blend with the encoder (0: encoder only)",
    )
    teacher_fade: bool = Field(
        default=False,
        description="Fade the decoder's bit strengths from the true fingerprint to the blend over the first epochs, as the standard fine-tune does",
    )
    frozen_encoder: bool = Field(
        default=False,
        description="Encoder (formula head, bit head, kNN prior) frozen under no_grad, its "
        "memory still refreshed with its queries; no formula, retrieval or encoder bit "
        "losses, and only the decoder's weights (denoiser, bit-token embedding and "
        "strength) and MIST in the optimizer",
    )
    detach_encoder_bits: bool = Field(
        default=False,
        description="The encoder's bit probabilities enter the decoder's blend detached; "
        "the encoder still trains on its own losses",
    )
    detach_mist: bool = Field(
        default=False,
        description="Stop the decoder loss before MIST: the mixed MIST probabilities "
        "enter the blend detached; MIST trains on its own fingerprint loss",
    )
    fragment_tokens: bool = Field(
        default=False,
        description="The decoder also reads MIST's token states before its last layer "
        "(truth's annotation, up to 4 spectra of the set, the first "
        "--spectra-per-molecule of them MIST's mixture spectra) through a "
        "zero-initialised linear layer, after the 64 bit tokens; evaluation uses the "
        "top-1 formula's annotation",
    )
    frozen_mist: bool = Field(
        default=False,
        description="MIST frozen under no_grad: no fingerprint loss, no MIST optimizer "
        "group; the decoder fine-tunes on fixed (augmented-input) MIST fingerprints",
    )
    spectra_per_molecule: int = Field(
        default=1,
        description="Spectra of the molecule's set MIST sees per step (fewer when the set is smaller); its per-formula probabilities are averaged over them before the formula mixture, as at evaluation, and its fingerprint loss is per spectrum",
    )
    bit_noise: float = Field(
        default=0.0,
        description="Training only: corrupts the decoder's bit probabilities towards "
        "novel-molecule quality. Each true bit is zeroed with probability 0.2 x this "
        "strength, and each bit takes the max with a random batch molecule's "
        "(detached) probability with probability 0.25 x this strength; 1 matches "
        "MIST's novel validation top 64 on training molecules (recall .70, false "
        "mass 9.5, confident false 8.5). Evaluation is untouched",
    )
    prior_only: bool = Field(
        default=False,
        description="Encoder fingerprint = its kNN prior alone: no bit head, no bit BCE",
    )
    epoch_validation: bool = Field(
        default=True,
        description="The light per-epoch validation on 256 molecules (logging only)",
    )

    def cli_cmd(self) -> None:
        run(self)


def drawn_spectra(spectra: np.ndarray, count: int) -> np.ndarray:
    pool = np.array(spectra)
    for index in range(min(count, len(pool))):
        other = np.random.randint(index, len(pool))
        pool[[index, other]] = pool[[other, index]]
    return pool[: min(count, len(pool))]


class JointDataset(MoleculeDataset):
    def __init__(
        self,
        rows: pl.DataFrame,
        config: ExperimentConfig,
        annotations: Path,
        count: int,
        fragments: bool,
        merge: int,
    ):
        super().__init__(rows.drop("joint_position"), config, training=True, side=True)
        self.count = count
        self.fragments = fragments
        self.merge = merge
        self.annotations = annotations
        positions = np.full(int(rows["row"].max()) + 1, -1, np.int64)
        positions[rows["row"].to_numpy()] = rows["joint_position"].to_numpy()
        self.joint_positions = positions
        self.candidate_structures = np.load(annotations / "structures.npy")
        self.candidates = np.load(annotations / "candidates.npy")
        self.valid = np.load(annotations / "valid.npy")
        self.mist = None

    def collate(self, items: list[dict]) -> dict:
        if self.mist is None:
            self.mist = {
                name: np.load(self.annotations / f"{name}.npy", mmap_mode="r")
                for name in ("mist_tokens", "mist_intensities")
            }
        batch = super().collate(items)
        drawn = [
            drawn_spectra(
                item["spectra"], FRAGMENT_SPECTRA if self.fragments else self.count
            )
            for item in items
        ]
        mixture = [part[: self.count] for part in drawn]
        spectra = np.concatenate(mixture)
        sizes = np.array([len(part) for part in mixture])
        tokens, values = self.annotated(spectra)
        structures = self.group_structures[[item["group"] for item in items]]
        slots = np.searchsorted(self.candidate_structures, structures)
        owners = np.repeat(np.arange(len(items)), sizes)
        adducts = self.arrays.adducts[spectra].astype(np.int64)
        shares = np.repeat(1 / sizes, sizes)
        if self.merge:
            tokens, values, owners, adducts, shares = merged_inputs(
                tokens, values, owners, adducts, shares, self.merge
            )
        batch |= {
            "mist_tokens": torch.from_numpy(tokens),
            "mist_intensities": torch.from_numpy(values),
            "mist_adducts": torch.from_numpy(adducts),
            "mist_owners": torch.from_numpy(owners),
            "mist_shares": torch.from_numpy(shares.astype(np.float32)),
            "candidates": torch.from_numpy(self.candidates[slots].astype(np.float32)),
            "candidate_valid": torch.from_numpy(self.valid[slots]),
        }
        if not self.fragments:
            return batch
        extras = [part[self.count :] for part in drawn]
        extra_spectra = np.concatenate(extras).astype(spectra.dtype)
        extra_sizes = np.array([len(part) for part in extras])
        extra_tokens, extra_values = self.annotated(extra_spectra)
        return batch | {
            "fragment_tokens": torch.from_numpy(
                np.ascontiguousarray(extra_tokens[:, 0])
            ),
            "fragment_intensities": torch.from_numpy(
                np.ascontiguousarray(extra_values[:, 0])
            ),
            "fragment_adducts": torch.from_numpy(
                self.arrays.adducts[extra_spectra].astype(np.int64)
            ),
            "fragment_owners": torch.from_numpy(
                np.repeat(np.arange(len(items)), extra_sizes)
            ),
            "fragment_slots": torch.from_numpy(
                np.concatenate(
                    [np.arange(size) for size in sizes]
                    + [
                        np.arange(size, size + extra)
                        for size, extra in zip(sizes, extra_sizes, strict=True)
                    ]
                ).astype(np.int64)
            ),
        }

    def annotated(self, spectra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        chosen = self.joint_positions[self.row_positions[spectra]]
        order = np.argsort(chosen)
        tokens = np.empty((len(chosen), *self.mist["mist_tokens"].shape[1:]), np.uint8)
        values = np.empty(
            (len(chosen), *self.mist["mist_intensities"].shape[1:]), np.float32
        )
        tokens[order] = self.mist["mist_tokens"][chosen[order]]
        values[order] = self.mist["mist_intensities"][chosen[order]]
        return tokens, values


def merged_inputs(
    tokens: np.ndarray,
    values: np.ndarray,
    owners: np.ndarray,
    adducts: np.ndarray,
    shares: np.ndarray,
    fragments: int,
) -> tuple:
    _, first, inputs = np.unique(
        owners * len(ADDUCTS) + adducts, return_index=True, return_inverse=True
    )
    count = tokens.shape[1]
    found, intensities = merged(
        tokens.reshape(-1, *tokens.shape[2:]),
        values.reshape(-1, values.shape[-1]),
        (inputs[:, None] * count + np.arange(count)).reshape(-1),
        len(first) * count,
        fragments,
    )
    return (
        found.reshape(len(first), count, *found.shape[1:]),
        intensities.reshape(len(first), count, -1),
        owners[first],
        adducts[first],
        np.bincount(inputs, shares),
    )


def training_rows(config: ExperimentConfig, annotations: Path) -> pl.DataFrame:
    train, _, _ = role_rows(config)
    side = multiplex_rows(config, certain_only=True)
    train = pl.concat(
        [
            train.select(side.drop("certain").columns).with_columns(
                certain=pl.lit(True)
            ),
            side,
        ],
        how="vertical_relaxed",
    )
    joint = pl.read_parquet(annotations / "rows.parquet", columns=["position", "row"])
    return train.join(joint.rename({"position": "joint_position"}), on="row").sort(
        "row"
    )


def molecule_batches(rows: pl.DataFrame, config: ExperimentConfig) -> tuple:
    dataset = MoleculeDataset(rows, config, training=False)
    items = [dataset[int(group)] for group in chosen_groups(dataset, None)]
    batches = [
        dataset.collate(items[start : start + VALIDATION_BATCH])
        for start in range(0, len(items), VALIDATION_BATCH)
    ]
    structures = dataset.group_structures[[item["group"] for item in items]]
    graphs = dataset.graphs
    truth_bits = torch.from_numpy(
        np.unpackbits(np.array(graphs.fingerprints[structures]), axis=1)[
            :, : config.fingerprint.bits
        ].astype(np.float32)
    )
    return batches, (
        np.asarray(graphs.formulas[structures]).astype(np.int64),
        truth_bits,
    )


class EpochValidation:
    def __init__(self, cli: JointCLI):
        config = encoder_config(cli.encoder)
        _, validation, _ = role_rows(config)
        self.config = config
        self.seed = cli.seed
        self.mist_weight = cli.mist_weight
        self.dataset = MoleculeDataset(validation, config, training=False)
        groups = chosen_groups(self.dataset, None)
        items = [self.dataset[int(group)] for group in groups]
        self.batches = [
            self.dataset.collate(items[start : start + VALIDATION_BATCH])
            for start in range(0, len(items), VALIDATION_BATCH)
        ]
        self.spectra = molecule_spectra(self.dataset, items, config)
        structures = self.dataset.group_structures[groups]
        keys = pl.read_parquet(
            config.structures_dir / STRUCTURES, columns=["metric_key"]
        )["metric_key"]
        self.molecules = pl.DataFrame({"metric_key": keys.gather(structures)})
        graphs = self.dataset.graphs
        self.truths = np.asarray(graphs.formulas[structures]).astype(np.int64)
        self.truth_bits = torch.from_numpy(
            np.unpackbits(np.array(graphs.fingerprints[structures]), axis=1)[
                :, : config.fingerprint.bits
            ].astype(np.float32)
        )
        self.encoder_sets(config)

    def encoder_sets(self, config: ExperimentConfig) -> None:
        resolved = config.model_dump(mode="json")
        resolved["validation"] |= {"subset": "encoder", "molecules": ENCODER_MOLECULES}
        _, rows, _ = role_rows(ExperimentConfig.model_validate(resolved))
        self.encoder_batches, self.encoder_truths = molecule_batches(rows, config)
        self.retrieval_batches, _ = molecule_batches(timstof_queries(config), config)
        self.isomer = IsomerRead(config, ISOMER_LISTS)

    def encoder_read(self, joint: JointModel, device: torch.device) -> dict:
        model = joint.model
        means, log_variances, masses, votes, bits = [], [], [], [], []
        for batch in self.encoder_batches:
            outputs = joint.formula(batch_to(batch, device))
            means.append(outputs.mean.float())
            log_variances.append(outputs.log_variance.float())
            masses.append(batch["neutral_masses"].numpy())
            votes.extend(outputs.votes)
            bits.append(outputs.bits.float())
        lists = encoder_formulas(
            torch.cat(means).cpu().numpy(),
            torch.cat(log_variances).cpu().numpy(),
            np.concatenate(masses),
            votes,
            self.config.generation.mass_tolerance_ppm,
            FORMULA_TOP,
        )
        formulas, truth_bits = self.encoder_truths
        top = torch.cat(bits).topk(PRECISION_BITS, dim=1).indices
        truth_bits = truth_bits.to(device)
        recall = (
            truth_bits.gather(1, top).sum(dim=1) / truth_bits.sum(dim=1).clamp(min=1)
        ).mean()
        top1 = np.mean(
            [
                len(item.formulas) > 0 and bool((item.formulas[0] == truth).all())
                for item, truth in zip(lists, formulas, strict=True)
            ]
        )
        retrieval, weight = 0.0, 0
        for batch in self.retrieval_batches:
            tokens = model.encoder(batch_to(batch, device))
            retrieval += tokens.retrieval.item() * batch["molecules"]
            weight += batch["molecules"]
        ranks = self.isomer.tables(joint.fingerprint, VALIDATION_MIST_BATCH, device)
        return {
            "encoder_bit_recall": recall.item(),
            "encoder_formula_top1": float(top1),
            "timstof_retrieval": retrieval / max(weight, 1),
            "mist_isomer_rr": ranks[ISOMER_SCOPE]["rr"].mean(),
        }

    def measure(self, joint: JointModel, device: torch.device) -> dict:
        model = joint.model
        modes = [(module, module.training) for module in joint.modules()]
        joint.eval()
        torch.cuda.empty_cache()
        truth_bits = self.truth_bits.to(device, non_blocking=True)
        means, log_variances, masses, votes, bits = [], [], [], [], []
        with (
            torch.random.fork_rng(devices=[device]),
            torch.inference_mode(),
            torch.autocast(device.type, torch.bfloat16),
        ):
            torch.manual_seed(self.seed)
            for batch in self.batches:
                outputs = joint.formula(batch_to(batch, device))
                means.append(outputs.mean.float())
                log_variances.append(outputs.log_variance.float())
                masses.append(batch["neutral_masses"].numpy())
                votes.extend(outputs.votes)
                bits.append(outputs.bits.float())
            lists = encoder_formulas(
                torch.cat(means).cpu().numpy(),
                torch.cat(log_variances).cpu().numpy(),
                np.concatenate(masses),
                votes,
                self.config.generation.mass_tolerance_ppm,
                FORMULA_TOP,
            )
            mixed = mist_fingerprints(
                joint.fingerprint, self.spectra, lists, VALIDATION_MIST_BATCH, device
            )
            probabilities = blend(
                torch.cat(bits),
                torch.from_numpy(mixed).to(device),
                self.mist_weight,
            )
            top = probabilities.topk(PRECISION_BITS, dim=1).indices
            recall = (
                truth_bits.gather(1, top).sum(dim=1)
                / truth_bits.sum(dim=1).clamp(min=1)
            ).mean()
            fragments = None
            if joint.fragments is not None:
                fragments = FragmentStates(
                    *mist_fragments(
                        joint.fingerprint,
                        self.spectra,
                        lists,
                        VALIDATION_MIST_BATCH,
                        device,
                    )
                )
            results = sample_structures(
                model,
                joint.tokens(probabilities, fragments),
                lists,
                VALIDATION_SAMPLES,
                self.config,
                np.random.default_rng(self.seed),
            )
            encoder = self.encoder_read(joint, device)
        for module, training in modes:
            module.train(training)
        torch.cuda.empty_cache()
        rows = pl.DataFrame(
            condition_rows("joint", results, lists, self.molecules, self.truths)
        )
        return {
            "found": rows["found"].mean(),
            "reciprocal_rank": rows["reciprocal_rank"].mean(),
            "bit_recall": recall.item(),
            "formula_top1": rows["formula_top1"].mean(),
            **encoder,
        }


class EpochSampler(Sampler):
    def __init__(self, inner: Sampler, seed: int, first_epoch: int, skip: int):
        self.inner = inner
        self.seed = seed
        self.first_epoch = first_epoch
        self.skip = skip
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.inner)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + self.first_epoch + self.epoch)
            batches = list(self.inner)
        skip, self.skip = self.skip, 0
        yield from batches[skip:]


class JointModule(ClippedModule):
    def __init__(
        self,
        cli: JointCLI,
        config: ExperimentConfig,
        steps: int,
        validation: EpochValidation | None,
    ):
        super().__init__()
        self.cli = cli
        self.config = config
        self.steps = steps
        self.skipped_steps = 0
        self.cooldown_state = None
        self.validation = validation
        self.validation_seconds = 0.0
        self.joint = JointModel.released(
            config,
            cli.encoder,
            cli.decoder,
            cli.fingerprint,
            cli.prior_only,
            cli.fragment_tokens,
        )
        self.noised_bits = None
        if cli.bit_noise:
            from enveda_casmi.modular.joint import noised_bits

            self.noised_bits = noised_bits
        self.switches = Switches(
            cli.fragment_cap,
            cli.mist_weight,
            cli.frozen_encoder,
            cli.detach_encoder_bits,
            cli.detach_mist,
            cli.frozen_mist,
        )
        if cli.frozen_encoder:
            for name, parameter in self.joint.model.named_parameters():
                parameter.requires_grad_(name.startswith(DECODER_PREFIXES))
        if cli.frozen_mist:
            self.joint.fingerprint.requires_grad_(False)
        self.marks = {}
        self.speed_mark = None
        self.register_buffer("teacher", torch.zeros(()), persistent=False)

    def on_fit_start(self) -> None:
        self.joint.model.encoder.memory.load_side(
            self.config.multiplex_dir / SIDE_STRUCTURES,
            spare_row(role_rows(self.config)[1]),
        )
        configure_compiler()
        compile_denoiser(self.joint.model)
        self.joint.fingerprint.compile(dynamic=True)
        self.compiled_losses = torch.compile(self.losses, dynamic=True)

    def losses(self, batch: dict) -> tuple[dict, torch.Tensor]:
        batch["mist_intensities"] = augmented(
            batch["mist_intensities"].flatten(0, 1)
        ).view_as(batch["mist_intensities"])
        if "fragment_intensities" in batch:
            batch["fragment_intensities"] = augmented(batch["fragment_intensities"])
        outputs = self.joint(batch, self.switches)
        encoded = outputs.encoded
        probabilities = outputs.probabilities
        if self.noised_bits is not None:
            probabilities = self.noised_bits(
                probabilities, batch["fingerprints"], self.cli.bit_noise
            )
        losses = graph_losses(
            self.joint.model,
            self.config,
            batch,
            self.joint.tokens(
                self.teacher * batch["fingerprints"]
                + (1 - self.teacher) * probabilities,
                outputs.fragments,
            ),
            every_graph=True,
        )
        if not self.cli.frozen_encoder:
            owners = batch["formula_owners"]
            residual = batch["formula_choices"] / FORMULA_SCALE - encoded.mean[owners]
            variance = encoded.log_variance[owners]
            choices = -0.5 * (residual**2 * (-variance).exp() + variance).sum(dim=-1)
            formula = chosen_nll(choices.float(), owners, batch["formula_sizes"])
            losses["formula"] = FORMULA_WEIGHT * formula
        if not self.cli.frozen_mist:
            losses["fingerprint"] = FINGERPRINT_WEIGHT * fingerprint_loss(
                outputs.fingerprints, batch["fingerprints"][batch["mist_owners"]]
            )
        if self.cli.frozen_encoder:
            return losses, outputs.weights[:, 0].mean()
        if getattr(outputs, "fusion_loss", None) is not None:
            losses["fusion"] = outputs.fusion_loss
        losses["retrieval"] = self.config.trainer.retrieval_weight * encoded.retrieval
        if not self.cli.prior_only:
            losses["encoder_fingerprint"] = (
                FINGERPRINT_WEIGHT
                * F.binary_cross_entropy_with_logits(
                    encoded.logits.float(), batch["fingerprints"]
                )
            )
        return losses, outputs.weights[:, 0].mean()

    def training_step(self, batch: dict, index: int) -> torch.Tensor:
        step = self.global_step
        done = step / (FADE_EPOCHS * self.trainer.num_training_batches)
        floor = math.exp(-FADE_RATE)
        if self.cli.teacher_fade:
            self.teacher.fill_(
                max(math.exp(-FADE_RATE * done) - floor, 0.0) / (1 - floor)
            )
        if step in (TIMING_START, self.steps - 1):
            torch.cuda.synchronize()
            self.marks[step] = time.perf_counter()
        if step >= TIMING_START and step % SPEED_STEPS == 0:
            now = time.perf_counter()
            if self.speed_mark is not None:
                rate = SPEED_STEPS / (now - self.speed_mark)
                with (self.cli.output / "speed.txt").open("a") as stream:
                    stream.write(f"{step} {rate:.3f}\n")
            self.speed_mark = now
        losses, truth_weight = self.compiled_losses(batch)
        total = sum(losses.values())
        if index % LOG_STEPS == 0:
            for name, value in losses.items():
                self.log(f"train/{name}", value.detach(), on_step=True, on_epoch=False)
            self.log(
                "train/truth_weight",
                truth_weight.detach(),
                on_step=True,
                on_epoch=False,
            )
            self.log(
                "train/loss",
                total.detach(),
                prog_bar=True,
                on_step=True,
                on_epoch=False,
            )
        return total

    def on_train_epoch_end(self) -> None:
        if self.validation is None:
            return
        started = time.perf_counter()
        metrics = self.validation.measure(self.joint, self.device)
        for name, value in metrics.items():
            self.log(f"val/{name}", value, on_step=False, on_epoch=True)
        seconds = time.perf_counter() - started
        if self.global_step < self.steps - 1:
            self.validation_seconds += seconds
        self.speed_mark = None
        print(
            json.dumps({"step": self.global_step, "seconds": round(seconds, 1)})
            + " "
            + json.dumps({name: round(value, 4) for name, value in metrics.items()}),
            flush=True,
        )

    def on_train_end(self) -> None:
        start, stop = self.marks.get(TIMING_START), self.marks.get(self.steps - 1)
        timing = {
            "steps": self.trainer.global_step,
            "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
            "validation_seconds": self.validation_seconds,
        }
        if start is not None and stop is not None:
            timing["ms_per_step_after_warmup"] = (
                1000
                * (stop - start - self.validation_seconds)
                / (self.steps - 1 - TIMING_START)
            )
        (self.cli.output / "timing.json").write_text(json.dumps(timing, indent=2))
        print(json.dumps(timing, indent=2), flush=True)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["fingerprint_settings"] = self.joint.fingerprint.settings
        checkpoint["hyper_parameters"] = {"config": self.config.model_dump(mode="json")}
        checkpoint["state_dict"] = {
            name: value
            for name, value in checkpoint["state_dict"].items()
            if not name.endswith(REBUILT_BUFFERS)
        }

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["state_dict"] |= {
            name: value
            for name, value in self.state_dict().items()
            if name.endswith(REBUILT_BUFFERS)
        }

    def configure_optimizers(self):
        trainer = self.config.trainer
        groups = [
            {
                "params": [
                    parameter
                    for parameter in self.joint.model.parameters()
                    if parameter.requires_grad
                ]
                + (
                    []
                    if self.joint.fragments is None
                    else list(self.joint.fragments.parameters())
                ),
                "lr": trainer.learning_rate,
                "weight_decay": trainer.weight_decay,
            }
        ]
        if not self.cli.frozen_mist:
            groups.append(
                {
                    "params": list(self.joint.fingerprint.parameters()),
                    "lr": MIST_LEARNING_RATE,
                    "weight_decay": MIST_WEIGHT_DECAY,
                }
            )
        fusion = getattr(self.joint, "fusion", None)
        if fusion is not None:
            groups.append(
                {
                    "params": list(fusion.parameters()),
                    "lr": FUSION_LEARNING_RATE,
                    "weight_decay": 0.0,
                }
            )
        optimizer = torch.optim.AdamW(groups, fused=True)
        if self.cooldown_state is not None:
            optimizer.load_state_dict(self.cooldown_state)
            scheduler = linear_decay(optimizer, self.steps)
        else:
            scheduler = constant_schedule(optimizer, trainer.warmup_steps)
        for _ in range(self.skipped_steps):
            scheduler.step()
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def run(cli: JointCLI) -> None:
    configure_process(cli.threads)
    L.seed_everything(cli.seed, workers=True)
    saved = torch.load(cli.encoder, map_location="cpu", weights_only=False, mmap=True)
    resolved = saved["hyper_parameters"]["config"]
    del saved
    resolved["trainer"]["num_workers"] = cli.workers
    config = ExperimentConfig.model_validate(resolved)
    rows = training_rows(config, cli.annotations)
    if cli.fragment_tokens and cli.spectra_per_molecule > FRAGMENT_SPECTRA:
        raise ValueError(f"--spectra-per-molecule above {FRAGMENT_SPECTRA}")
    settings = mist_weights(cli.fingerprint).settings
    merge = settings["merged_fragments"] if settings["merged"] else 0
    if merge and cli.fragment_tokens:
        raise ValueError("--fragment-tokens does not read a merged-input MIST")
    dataset = JointDataset(
        rows,
        config,
        cli.annotations,
        cli.spectra_per_molecule,
        cli.fragment_tokens,
        merge,
    )
    loader = data_loader(dataset, config, training=True)
    epochs = config.trainer.epochs
    per_epoch = len(loader)
    cooling = cli.cooldown_from is not None
    if cooling and cli.resume is not None:
        raise ValueError("--cooldown-from does not mix with --resume")
    steps = (
        cooldown_steps(per_epoch, cli.cooldown_fraction)
        if cooling
        else cli.steps or epochs * per_epoch
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    stats = {
        "spectra": rows.height,
        "structures": int(rows["structure"].n_unique()),
        "batches_per_pass": len(loader),
        "steps": steps,
        "settings": cli.model_dump(mode="json"),
    }
    (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "settings"}), flush=True)
    module = JointModule(
        cli, config, steps, EpochValidation(cli) if cli.epoch_validation else None
    )
    done, full = 0, False
    if cooling:
        module.cooldown_state = cooldown_start(module, cli.cooldown_from)
    if cli.resume is not None:
        saved = torch.load(cli.resume, map_location="cpu", weights_only=False)
        done, full = int(saved["global_step"]), "optimizer_states" in saved
        if not full:
            module.on_load_checkpoint(saved)
            module.load_state_dict(saved["state_dict"])
            module.skipped_steps = done
        del saved
        print(f"resuming at step {done} ({'full' if full else 'weights only'})")
    loader = DataLoader(
        dataset,
        batch_sampler=EpochSampler(
            loader.batch_sampler,
            cli.seed + COOLDOWN_SEED if cooling else cli.seed,
            0 if full else done // per_epoch,
            done % per_epoch,
        ),
        collate_fn=loader.collate_fn,
        num_workers=loader.num_workers,
        persistent_workers=loader.persistent_workers,
        pin_memory=loader.pin_memory,
    )
    checkpoints = ModelCheckpoint(
        dirpath=cli.output / "checkpoints",
        filename="step-{step}",
        every_n_train_steps=per_epoch,
        save_top_k=-1,
        save_last="link",
        auto_insert_metric_name=False,
    )
    trainer = run_trainer(
        cli.output,
        config.trainer.precision,
        -(-steps // per_epoch),
        [checkpoints],
        max_steps=steps if full or cli.resume is None else steps - done,
        accelerator="gpu",
        devices=1,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
    )
    trainer.fit(module, loader, ckpt_path=cli.resume if full else None)
    if cooling and module.validation is not None:
        device = torch.device("cuda")
        module.to(device)
        metrics = module.validation.measure(module.joint, device)
        (cli.output / "cooldown.json").write_text(
            json.dumps(
                {"from": str(cli.cooldown_from), "steps": steps} | metrics, indent=2
            )
        )
        print(json.dumps(metrics), flush=True)
    trainer.save_checkpoint(
        cli.output / "checkpoints" / "final.ckpt", weights_only=True
    )


if __name__ == "__main__":
    CliApp.run(JointCLI)
