import json
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.batches import TOKEN_BUDGET, ListBatches, evaluation_plan
from enveda_casmi.crossencoder.store import (
    CLASS_WEIGHTS,
    DEPTH_LISTED,
    GUESSES,
    MATCHED_SHARE,
    READ_FOLD,
    WORLDS,
    Cache,
    pack_directory,
    validate_prior_width,
)
from enveda_casmi.crossencoder.training import (
    EXCLUDABLE,
    MONITOR,
    PEAK_DROP,
    RankerModule,
    evaluation_sets,
    excluded,
    loader,
    training_set,
)
from enveda_casmi.training.splits import LABELLED_SOURCE, role_table

KEY_BLOCK = 14
SEED = 20261116
LEARNING_RATE = 3e-4
PRIOR_DROP = 0.3
PATIENCE = 2
BOARD = "board_like_mrr25"


def absolute_step(saved: dict) -> int:
    return saved["global_step"] + saved["hyper_parameters"]["options"].get(
        "start_step", 0
    )


class EpochReads(Callback):
    def __init__(
        self, folder: Path, per_epoch: int, floor: int, start: int, earlier: Path | None
    ):
        self.folder = folder
        self.per_epoch = per_epoch
        self.floor = floor
        self.start = start
        self.history = []
        if earlier is not None and earlier.exists():
            for line in earlier.read_text().splitlines():
                item = json.loads(line)
                if item["step"] <= start:
                    self.history.append(item[BOARD])
                    with (folder / "reads.jsonl").open("a") as handle:
                        handle.write(line + "\n")

    def on_validation_end(self, trainer, module) -> None:
        if trainer.sanity_checking or trainer.global_step == 0:
            return
        step = self.start + trainer.global_step
        epoch = round(step / self.per_epoch)
        value = float(trainer.callback_metrics[BOARD])
        trainer.save_checkpoint(self.folder / "checkpoints" / f"epoch-{epoch}.ckpt")
        self.history.append(value)
        line = {"epoch": epoch, "step": step, BOARD: value}
        with (self.folder / "reads.jsonl").open("a") as handle:
            handle.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        best = max(self.history)
        if (
            epoch >= self.floor
            and len(self.history) > PATIENCE
            and all(item < best for item in self.history[-PATIENCE:])
        ):
            print(json.dumps({"stop": epoch, "best": best}), flush=True)
            trainer.should_stop = True


class EpochSave(Callback):
    def __init__(self, folder: Path, per_epoch: int, start: int):
        self.folder = folder
        self.per_epoch = max(per_epoch, 1)
        self.start = start
        self.saved = set()

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx) -> None:
        step = self.start + trainer.global_step
        if step > 0 and step % self.per_epoch == 0:
            epoch = step // self.per_epoch
            if epoch not in self.saved:
                self.saved.add(epoch)
                trainer.save_checkpoint(
                    self.folder / "checkpoints" / f"epoch-{epoch}.ckpt"
                )


class Fit(BaseModel):
    model_config = describe(
        "Trains the one-model ranker listwise (Lightning, bf16, fused AdamW, a linear "
        "warm-up over 3% of an epoch, then the constant rate; validation, the board-like "
        "read (board_like_mrr25) and a full checkpoint checkpoints/epoch-<n>.ckpt every "
        "epoch, stopping once four reads in a row fall below the best (not before --min-epochs); --cooldown-from "
        "branches a linear decay to zero over --cooldown-epochs from a saved epoch "
        "checkpoint on the same batch plan). Every list draws its world first (class 1 : 2 : 3 = .17 : .45 : "
        ".38) and then a molecule that can train in it, with the realised shares "
        "logged each epoch; the list is the truth, its 31 nearest candidates by base "
        "score, every spectral and de novo candidate and a random fill to 64 (the "
        "union when larger), the 31 taken as the best non-special candidates by base score "
        "whatever the truth's own score; 30 percent of class-2 lists run over the truth and decoys at "
        "least as documented as it when 4 exist. Per list, family dropout 10 percent "
        "(predicted peaks, flags, encoder tokens, priors), per token peak dropout "
        "30 percent, priors dropped to the unknown vector at --prior-drop, optional "
        "calibrated bit noise. A family named in --exclude is not loaded or built at all, "
        "in training, validation and scoring. The training loss is logged during "
        "training; validation runs once after the last epoch on the --read-fold molecules "
        "of the three worlds (class 2 also with rolled queries, whose list scalars are "
        "zeroed), and that is the read; the last checkpoint is the model. Writes "
        "metrics/, checkpoints/ and options.json"
    )

    root: Path = Field(description="Set directory with the caches")
    pack: str = Field(description="Joint pack name")
    output: Path = Field(description="Run folder to write")
    read_fold: int = Field(
        default=READ_FOLD,
        description="Inner fold read after the last epoch; the other folds train "
        "(the extra set's molecules of this fold are left out too)",
    )
    epochs: int = Field(
        default=4, description="Passes over the training molecules, at most"
    )
    min_epochs: int = Field(
        default=1, description="No stop by the read rule before this epoch"
    )
    resume: Path | None = Field(
        default=None,
        description="Epoch checkpoint of a constant run to continue at the constant rate "
        "(weights, Adam state, the same batch plan and the run's earlier reads)",
    )
    cooldown_from: Path | None = Field(
        default=None, description="Epoch checkpoint of a constant run to cool down from"
    )
    cooldown_epochs: float = Field(
        default=0.1, description="Length of the linear decay to zero, in epochs"
    )
    depth: int = Field(
        default=DEPTH_LISTED,
        description="Fingerprint-cut depth read from the pack's lists (100, 200 or 250)",
    )
    tokens: int = Field(
        default=TOKEN_BUDGET,
        description="Padded stream tokens a batch (candidates x stream width), training and validation",
    )
    learning_rate: float = Field(default=LEARNING_RATE, description="Peak rate")
    prior_drop: float = Field(
        default=PRIOR_DROP,
        description="Rate r: share of lists whose priors become the unknown vector",
    )
    whole_lists: bool = Field(
        default=False,
        description="Train on whole lists instead of hard lists of 64 (the whole-list control)",
    )
    bit_noise: float = Field(
        default=0.0, description="Maximum bit-noise strength (0 off)"
    )
    exclude: tuple[str, ...] = Field(
        default=(),
        description="Families left out of the model and the batches "
        f"({', '.join(EXCLUDABLE)}), as a JSON list",
    )
    extra_root: Path | None = Field(
        default=None,
        description="Set directory of class-2-world truths (build_crossencoder_lists.py "
        "multiplex, run through the shared stages) whose lists join "
        "the training: a share of each epoch's class-2 draws, priors off, every "
        "candidate in the hard list and the softmax as in the main set",
    )
    extra_pack: str | None = Field(
        default=None, description="Joint pack name of the extra set (default: --pack)"
    )
    extra_share: float = Field(
        default=0.25,
        description="With --extra-root, the share of each epoch's class-2 draws taken "
        "from the extra set, replacing the same number of main-set class-2 draws",
    )
    compile: bool = Field(default=False, description="torch.compile the training step")
    workers: int = Field(default=6, description="Loader processes")
    seed: int = Field(default=SEED, description="Random seed")
    reader_loss: bool = Field(
        default=False,
        description="Add a listwise loss on the reader logit alone (arm B)",
    )
    spectral_margin: bool = Field(
        default=False,
        description="Two list scalars for spectral candidates: -log10(1 - score + "
        ".001) / 3 and the score minus the best other spectral candidate's score "
        "(Round 2 spectral-margin arm)",
    )
    class_weights: tuple[float, float, float] = Field(
        default=CLASS_WEIGHTS,
        description="World shares of the training lists (class 1, 2, 3), as a JSON "
        "list summing to 1",
    )
    world_target: str = Field(
        default="world",
        description="Target of the list head: world (class 1 against 2 and 3) or "
        "leader (the top spectral candidate is the truth)",
    )
    world_leader: bool = Field(
        default=False,
        description="Feed the world head the list's top spectral score and its gap to "
        "the second (needs --world-head)",
    )
    world_pos_weight: float = Field(
        default=1.0,
        description="Positive-class weight of the world head's BCE (class 1 is the "
        "positive class)",
    )
    spectral_additive: bool = Field(
        default=False,
        description="Add a learned scale times the spectral margin scalar to the logit, "
        "beside the Bernoulli term (needs --spectral-margin)",
    )
    world_head: bool = Field(
        default=False,
        description="Add an auxiliary head on the pooled reader state that predicts "
        "whether the list is class 1, and feed its probability to the reader as one "
        "extra token",
    )
    world_weight: float = Field(
        default=0.1,
        description="Loss weight of the world head (with --world-head)",
    )
    discriminative_bits: bool = Field(
        default=False,
        description="Choose the 64 bit tokens by |logit p| x s x (1 - s), s the share "
        "of listed candidates with the bit, instead of the top probabilities "
        "(Round 2 discriminative-bits arm)",
    )
    peak_frequency: bool = Field(
        default=False,
        description="List frequency of predicted peaks: each predicted peak gets the "
        "share of the list's other candidates predicting a peak within the match "
        "tolerance under its condition and energy, each raw peak the share of "
        "candidates explaining it (arm E)",
    )
    analogues: bool = Field(
        default=False,
        description="Query-keyed analogue tokens and analogue hard decoys (arm D): 8 "
        "memory tokens of the query's nearest library spectra that a candidate reaches "
        "through its Tanimoto to each, and 8 of the 31 hard slots to the wrong "
        "candidates with the highest analogue column; needs the pack's `analogues` "
        "stage and a `candidates` rebuild after it",
    )
    own_reference: bool = Field(
        default=False,
        description="Identity-only analogue tokens: 8 memory tokens of the query's "
        "nearest library spectra, keyed by a candidate whose Tanimoto to that "
        "analogue is at least SAME, one variant and no bands, with the base's hard "
        "lists; needs the pack's `analogues` stage",
    )
    reference_peaks: bool = Field(
        default=False,
        description="A labelled candidate shows measured peaks in place of GLACIER's "
        "prediction where it has a spectrum of the condition's adduct (the set's "
        "`references` stage; the class-1 truth reads its rows outside banned.npz), "
        "with a third energy id and the spectrum's own instrument; ICEBERG's block "
        "stays predicted (needs glacier in --forward-models); with the predicted "
        "family excluded, candidates carry only their measured blocks and no forward "
        "model's peaks",
    )
    reference_match: bool = Field(
        default=False,
        description="Two candidate scalars from the measured blocks --reference-peaks "
        "shows: the best and the mean over conditions of the square-root-intensity "
        "cosine between the query's match peaks of the condition and the measured "
        "peaks (MATCH_TOLERANCE), 0 without a block and when the predicted family "
        "drops (needs --reference-peaks)",
    )
    forward_models: tuple[str, ...] = Field(
        default=("glacier",),
        description="Forward models whose predicted-peak tokens each candidate "
        "carries, from the set's predicted/ (glacier) and predicted-iceberg/ "
        "(iceberg) stores, as a JSON list; more than one, or ICEBERG alone, adds a "
        "learned source embedding",
    )
    drop_seen_w0: bool = Field(
        default=False,
        description="Leave molecules in MassSpecGym's training fold (massspecgym_train, "
        "seen by the released forward-model weights) out of the class-1 training pool, "
        "so class-1 lists keep their real forward-model peaks; the class weights still "
        "give class 1 its share, drawn from the remaining molecules",
    )
    drop_class1_libraries: bool = Field(
        default=False,
        description="--dropped-libraries also leave the class-1 training pool, so "
        "their molecules train in no class",
    )
    mask_seen_share: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description="With --mask-seen-forward, the share of massspecgym_train molecules "
        "masked (a fixed subset drawn with --seed); the rest keep their forward-model "
        "peaks",
    )
    mask_seen_forward: bool = Field(
        default=False,
        description="In training lists only, hide the forward-model predicted peaks "
        "(every model in --forward-models) of all candidates of a list whose "
        "molecule is in MassSpecGym's training fold (massspecgym_train, seen by the "
        "released forward-model weights; class 1 only), as an absent condition; "
        "measured reference blocks stay",
    )
    match_statistics: bool = Field(
        default=False,
        description="Forward-peak match statistics per candidate and condition (spectral "
        "entropy similarity, sqrt-cosine and the share of query intensity explained, as "
        "the mean and the maximum over conditions, into the scalar token) and per "
        "predicted peak (continuous m/z error to the nearest query peak, signed height "
        "difference when matched, into the match features)",
    )
    wide_match: bool = Field(
        default=False,
        description="Wide GLACIER match statistics per candidate into the scalar token, "
        "in both two-stage passes: build_crossencoder_caches.py wide-match's table "
        "(the glacier_ood gate's entropy, cosine, matched share, explained share and "
        "strong-absent share on the merged sqrt 100-peak 20/40/60 eV spectrum, plus "
        "each energy's entropy, as the mean and the maximum over conditions)",
    )
    blind_instrument: bool = Field(
        default=False,
        description="Hide the instrument and its proxies from the ranker: zero the "
        "instrument shares, the energy mean, minimum and maximum, the spectrum count and "
        "the timsTOF share in the condition vector (adducts and precursor m/z stay), and "
        "drop the instrument embedding from the predicted peak tokens (GLACIER rows are "
        "still looked up by the real instrument)",
    )
    wide_tokens: bool = Field(
        default=False,
        description="Read the GLACIER peak tokens from predicted-wide-tokens/ "
        "(build_crossencoder_caches.py wide-tokens): the 16 strongest peaks at each of "
        "20, 40 and 60 eV instead of predicted/'s 16 at 20 and 40 eV",
    )
    energy_bands: bool = Field(
        default=False,
        description="Match the 20 eV predicted peaks against the condition's query peaks "
        "at 30 eV or less and the 40 eV ones against those above (spectra without an "
        "energy in both; match_band_mz.npy and match_band_height.npy of the set)",
    )
    library_match: bool = Field(
        default=False,
        description="Direct raw peak-to-peak spectral entropy match scalars per labelled "
        "candidate across all allowed bank spectra (direct, same-adduct, shifted, "
        "query mean, matched peaks, exactness and list gap; needs the pack's "
        "`library-match` stage)",
    )
    analogue_match: bool = Field(
        default=False,
        description="Strictly cross-mass (0.05..200 Da) library analogue propagation "
        "scalars per candidate over top-80 bank analogues (foreign sim^3/6/1*Tan, "
        "weighted/best/top1 Tan, 24-edit biochemical mass-shift ap3/sim, and list "
        "gaps/rr; needs the pack's `analogue-match` stage)",
    )
    derivatives: bool = Field(
        default=False,
        description="1-step biosynthetic derivative candidate channel (deriv flag, "
        "reciprocal rank, parent cosine; needs candidates built after the pack's "
        "`derivatives` stage)",
    )
    forward_drop: float = Field(
        default=0.0,
        description="In training lists only, hide every forward model's predicted peaks "
        "of a list with this probability, drawn anew each time the list is batched "
        "(beside --mask-seen-forward, so a missing block does not mark MassSpecGym "
        "molecules)",
    )
    dropped_libraries: tuple[str, ...] = Field(
        default=(),
        description="Libraries whose molecules leave the class-2 and class-3 training "
        "worlds (class 1 keeps them), as a JSON list",
    )
    structure_balance: bool = Field(
        default=False,
        description="Sample training lists with weight 1/(lists of the same 14-character "
        "InChIKey in the world pools), so each structure counts once",
    )
    e180_weight: float = Field(
        default=1.0,
        gt=0.0,
        description="Relative sampling weight for enveda-180 molecules in class-2 and "
        "class-3 training (1.0 = unweighted; <1.0 downweights synthetics vs natural products)",
    )
    np_weight: float = Field(
        default=1.0,
        gt=0.0,
        description="Relative sampling weight for COCONUT natural-product molecules in "
        "class-2 and class-3 training (1.0 = unweighted)",
    )
    decoupled_priors: bool = Field(
        default=False,
        description="Remove priors from scalar_tokens and add a small post-Reader "
        "MLP prior_head(priors) directly to the output logits",
    )
    prior_width: int | None = Field(
        default=None,
        gt=0,
        description="Number of leading prior columns fed to the ranker (defaults to "
        "the cache's full prior_width; set 16 to drop v3 priors on a v3 cache)",
    )
    cosine: bool = Field(
        default=False,
        description="Cosine LR decay to zero over --epochs after 3% warmup (sub 53 schedule)",
    )
    extra_novo_blind: bool = Field(
        default=False,
        description="With --extra-root, the extra set's lists carry no de novo "
        "scalars (in_novo, novo_share, novo_reciprocal zeroed), as their priors are "
        "dropped, so its surer de novo draws do not teach the ranker to promote the "
        "de novo leader",
    )
    exclude_keys: Path | None = Field(
        default=None,
        description="Parquet with ik14 column whose molecules are excluded from training, "
        "with every labelled structure whose metric or raw key blocks match it",
    )
    config: Path = Field(
        default=Path("configs/baseline.yaml"),
        description="Experiment YAML file (role table for --exclude-keys)",
    )
    add_roots: list[Path] = Field(
        default=[],
        description="Additional full-citizen OOF set directories (pack --pack) joined "
        "with priors on across all trainable worlds, each batch read with its own "
        "set's bit embedding",
    )
    two_stage: int = Field(
        default=0,
        description="Two-stage ranking in one model: the first pass ranks every "
        "candidate without GLACIER tokens, the second reranks the first pass's top "
        "this many with them (0: one pass with GLACIER)",
    )
    second_weight: float = Field(
        default=1.0,
        description="Weight of the second pass's listwise loss (over its top "
        "candidates, when the truth is among them)",
    )
    second_residual: bool = Field(
        default=False,
        description="The second pass adds a GLACIER correction to the first pass's "
        "scores of its top candidates instead of scoring them afresh",
    )
    residual_detach: bool = Field(
        default=False,
        description="With --second-residual, the second pass's loss does not move "
        "the first pass's scores it adds to",
    )
    train_tops: list[int] = Field(
        default=[],
        description="With --two-stage, each training batch's second pass reranks the "
        "first pass's top k for a k drawn from this list (inference uses --two-stage)",
    )
    val_root: Path | None = Field(
        default=None,
        description="OOF set directory (pack --pack) whose molecules are the whole "
        "validation set, read with its own bit embedding; every training set then "
        "trains on all its molecules and --read-fold is not used",
    )
    skip_val: bool = Field(
        default=False,
        description="Skip internal fold-0 validation (limit_val_batches=0) and save epoch checkpoints for external OOD selection",
    )

    def cli_cmd(self) -> None:
        L.seed_everything(self.seed + self.read_fold, workers=True)
        torch.set_float32_matmul_precision("high")
        if torch.cuda.is_available():
            torch._C._accelerator_setAllocatorSettings(
                "expandable_segments:True,garbage_collection_threshold:0.6"
            )
        if self.analogues and self.extra_root is not None:
            raise ValueError("--analogues cannot combine with --extra-root")
        if self.own_reference and self.analogues:
            raise ValueError("--own-reference cannot combine with --analogues")
        if self.own_reference and self.extra_root is not None:
            raise ValueError("--own-reference cannot combine with --extra-root")
        if self.two_stage and (self.reader_loss or self.world_head):
            raise ValueError(
                "--two-stage cannot combine with --reader-loss or --world-head"
            )
        if 0 < self.two_stage < GUESSES:
            raise ValueError(f"--two-stage must cover the {GUESSES} scored places")
        if self.two_stage and "predicted" in self.exclude:
            raise ValueError("--two-stage needs predicted peaks")
        if self.reference_match and not self.reference_peaks:
            raise ValueError("--reference-match needs --reference-peaks")
        if self.extra_novo_blind and self.extra_root is None:
            raise ValueError("--extra-novo-blind needs --extra-root")
        if self.mask_seen_forward and "predicted" in self.exclude:
            raise ValueError("--mask-seen-forward needs predicted peaks")
        if self.mask_seen_forward and self.extra_root is not None:
            raise ValueError("--mask-seen-forward cannot combine with --extra-root")
        if self.drop_class1_libraries and not self.dropped_libraries:
            raise ValueError("--drop-class1-libraries needs --dropped-libraries")
        if self.drop_class1_libraries and self.extra_root is not None:
            raise ValueError("--drop-class1-libraries cannot combine with --extra-root")
        if self.drop_seen_w0 and self.extra_root is not None:
            raise ValueError("--drop-seen-w0 cannot combine with --extra-root")
        if self.energy_bands and self.extra_root is not None:
            raise ValueError("--energy-bands cannot combine with --extra-root")
        if self.forward_drop > 0 and self.extra_root is not None:
            raise ValueError("--forward-drop cannot combine with --extra-root")
        if self.forward_drop > 0 and "predicted" in self.exclude:
            raise ValueError("--forward-drop needs predicted peaks")
        unknown = [name for name in self.exclude if name not in EXCLUDABLE]
        if unknown:
            raise ValueError(f"unknown --exclude entries: {', '.join(unknown)}")
        if self.library_match and "library_match" in self.exclude:
            raise ValueError(
                "--library-match cannot combine with --exclude library_match"
            )
        if self.blind_instrument and self.reference_peaks:
            raise ValueError("--blind-instrument cannot combine with --reference-peaks")
        if self.wide_tokens and (
            self.reference_peaks
            or self.energy_bands
            or tuple(self.forward_models) != ("glacier",)
            or "predicted" in self.exclude
        ):
            raise ValueError(
                "--wide-tokens needs GLACIER peaks alone, without --reference-peaks or --energy-bands"
            )
        if self.analogue_match and "analogue_match" in self.exclude:
            raise ValueError(
                "--analogue-match cannot combine with --exclude analogue_match"
            )
        if self.derivatives and "derivatives" in self.exclude:
            raise ValueError("--derivatives cannot combine with --exclude derivatives")
        pack = pack_directory(self.root, self.pack)
        exclude = tuple(self.exclude)
        cache = Cache(
            self.root,
            pack,
            self.depth,
            exclude,
            self.analogues,
            self.spectral_margin,
            self.own_reference,
            self.reference_peaks,
            tuple(self.forward_models),
            self.energy_bands,
            self.library_match,
            self.analogue_match,
            self.derivatives,
            self.wide_match,
            self.blind_instrument,
            self.wide_tokens,
        )
        prior_width = (
            cache.prior_width if self.prior_width is None else self.prior_width
        )
        validate_prior_width(cache.prior_width, prior_width, str(self.root))
        extra = None
        if self.extra_root is not None:
            extra = Cache(
                self.extra_root,
                pack_directory(self.extra_root, self.extra_pack or self.pack),
                self.depth,
                exclude,
                margin=self.spectral_margin,
                reference_peaks=self.reference_peaks,
                forward_models=tuple(self.forward_models),
                energy_bands=self.energy_bands,
                library_match=self.library_match,
                analogue_match=self.analogue_match,
                derivatives=self.derivatives,
                wide_match=self.wide_match,
                blind_instrument=self.blind_instrument,
                wide_tokens=self.wide_tokens,
            )
            if extra.prior_width != cache.prior_width:
                raise ValueError(
                    f"extra prior_width {extra.prior_width} differs from main prior_width {cache.prior_width}"
                )
        if (
            self.add_roots or self.val_root is not None
        ) and self.extra_root is not None:
            raise ValueError(
                "--add-roots and --val-root cannot combine with --extra-root"
            )

        def oof_cache(root: Path) -> Cache:
            found = Cache(
                root,
                pack_directory(root, self.pack),
                self.depth,
                exclude,
                self.analogues,
                self.spectral_margin,
                self.own_reference,
                reference_peaks=self.reference_peaks,
                forward_models=tuple(self.forward_models),
                energy_bands=self.energy_bands,
                library_match=self.library_match,
                analogue_match=self.analogue_match,
                derivatives=self.derivatives,
                wide_match=self.wide_match,
                blind_instrument=self.blind_instrument,
                wide_tokens=self.wide_tokens,
            )
            validate_prior_width(found.prior_width, prior_width, str(root))
            return found

        added = tuple(oof_cache(root) for root in self.add_roots)
        validation = None if self.val_root is None else oof_cache(self.val_root)
        read_fold = -1 if validation is not None else self.read_fold
        sets = [(self.root, cache), *zip(self.add_roots, added, strict=True)]
        if validation is not None:
            sets.append((self.val_root, validation))
        if len(sets) > 1:
            keys = [
                set(cached.molecules["metric_key"].str.slice(0, 14).to_list())
                for _, cached in sets
            ]
            for first in range(len(sets)):
                for second in range(first + 1, len(sets)):
                    shared = keys[first] & keys[second]
                    if shared:
                        raise ValueError(
                            f"{len(shared)} structures are in both {sets[first][0]} "
                            f"and {sets[second][0]}"
                        )
        tables = validation is not None or bool(added)
        libraries = set().union(
            *(cached.molecules["library"].unique().to_list() for _, cached in sets)
        )
        unknown = set(self.dropped_libraries) - libraries
        if unknown:
            raise ValueError(f"unknown --dropped-libraries: {sorted(unknown)}")
        self.output.mkdir(parents=True, exist_ok=False)
        excluded_keys = None
        if self.exclude_keys is not None:
            listed = pl.read_parquet(self.exclude_keys, columns=["ik14"])["ik14"]
            blocks = (
                role_table(load_config(self.config))
                .filter(pl.col("source") == LABELLED_SOURCE)
                .select(
                    metric=pl.col("metric_key").str.slice(0, KEY_BLOCK),
                    block=pl.concat_list(
                        pl.col("metric_key").str.slice(0, KEY_BLOCK),
                        pl.col("raw_keys").list.eval(
                            pl.element().str.slice(0, KEY_BLOCK)
                        ),
                    ),
                )
                .explode("block")
            )
            excluded_keys = set(listed.to_list()) | set(
                blocks.filter(pl.col("block").is_in(listed.implode()))["metric"]
                .drop_nulls()
                .to_list()
            )
        masked = None
        if self.mask_seen_forward:
            masked = cache.molecules["massspecgym_train"].to_numpy()
            if self.mask_seen_share < 1.0:
                draw = np.random.default_rng(self.seed).random(len(masked))
                masked = masked & (draw < self.mask_seen_share)
        added_masked = ()
        if masked is not None:
            added_masked = tuple(
                cached.molecules["massspecgym_train"].to_numpy()
                & (
                    np.random.default_rng(self.seed + part).random(cached.size)
                    < self.mask_seen_share
                    if self.mask_seen_share < 1.0
                    else True
                )
                for part, cached in enumerate(added, 1)
            )
        train, shares = training_set(
            cache,
            self.tokens,
            self.epochs,
            self.seed,
            self.prior_drop,
            not self.whole_lists,
            read_fold,
            tuple(self.dropped_libraries),
            extra,
            self.extra_share,
            tuple(self.class_weights),
            self.extra_novo_blind,
            masked,
            self.forward_drop,
            self.e180_weight,
            self.np_weight,
            excluded_keys,
            added,
            self.drop_seen_w0,
            added_masked,
            tables,
            self.structure_balance,
            drop_class1_libraries=self.drop_class1_libraries,
        )
        masked_share = None
        if masked is not None:
            masks = [masked, *added_masked]
            masked_share = float(
                np.concatenate(
                    [
                        masks[part][np.concatenate(listed.molecules)]
                        for part, listed in enumerate(getattr(train, "parts", [train]))
                    ]
                ).mean()
            )
            print(f"masked training lists: {masked_share:.3f}", flush=True)
        steps = len(train)
        per_epoch = steps // self.epochs
        start = 0
        cooldown = None
        if self.resume is not None and self.cooldown_from is not None:
            raise ValueError("--resume and --cooldown-from exclude each other")
        if self.resume is not None:
            saved = torch.load(self.resume, map_location="cpu", weights_only=False)
            start = absolute_step(saved)
            train = torch.utils.data.Subset(train, range(start, steps))
            steps -= start
        if self.cooldown_from is not None:
            if self.cooldown_epochs <= 0:
                raise ValueError("--cooldown-epochs must be positive")
            saved = torch.load(
                self.cooldown_from, map_location="cpu", weights_only=False
            )
            start = absolute_step(saved)
            cooldown = max(1, round(self.cooldown_epochs * per_epoch))
            needed = max(
                self.epochs + 1,
                int(np.ceil((start + cooldown) / max(per_epoch, 1))),
            )
            while len(train) < start + cooldown:
                previous = len(train)
                train, shares = training_set(
                    cache,
                    self.tokens,
                    needed,
                    self.seed,
                    self.prior_drop,
                    not self.whole_lists,
                    read_fold,
                    tuple(self.dropped_libraries),
                    extra,
                    self.extra_share,
                    tuple(self.class_weights),
                    self.extra_novo_blind,
                    masked,
                    self.forward_drop,
                    self.e180_weight,
                    self.np_weight,
                    excluded_keys,
                    added,
                    self.drop_seen_w0,
                    added_masked,
                    tables,
                    self.structure_balance,
                    drop_class1_libraries=self.drop_class1_libraries,
                )
                if len(train) <= previous:
                    raise ValueError(
                        f"training plan has {len(train)} batches; need {start + cooldown}"
                    )
                needed += 1
            train = torch.utils.data.Subset(train, range(start, start + cooldown))
            steps = cooldown
        options = {
            "root": str(self.root),
            "pack": str(pack),
            "depth": self.depth,
            "read_fold": read_fold,
            "steps": steps,
            "steps_per_epoch": per_epoch,
            "cooldown_from": None if cooldown is None else str(self.cooldown_from),
            "resume_from": None if self.resume is None else str(self.resume),
            "cooldown_steps": cooldown,
            "start_step": start,
            "min_epochs": self.min_epochs,
            "learning_rate": self.learning_rate,
            "prior_drop": self.prior_drop,
            "matched_share": 0.0 if self.whole_lists else MATCHED_SHARE,
            "whole_lists": self.whole_lists,
            "bit_noise": self.bit_noise,
            "peak_drop": PEAK_DROP,
            "compile": self.compile,
            "exclude": list(self.exclude),
            "shares": shares.tolist(),
            "seed": self.seed,
            "dropped_libraries": list(self.dropped_libraries),
            "structure_balance": self.structure_balance,
            "reader_loss": self.reader_loss,
            "peak_frequency": self.peak_frequency,
            "spectral_margin": self.spectral_margin,
            "discriminative_bits": self.discriminative_bits,
            "spectral_additive": self.spectral_additive,
            "world_pos_weight": self.world_pos_weight,
            "world_leader": self.world_leader,
            "world_target": self.world_target,
            "world_head": self.world_head,
            "world_weight": self.world_weight,
            "class_weights": list(self.class_weights),
            "analogues": self.analogues,
            "own_reference": self.own_reference,
            "reference_peaks": self.reference_peaks,
            "reference_match": self.reference_match,
            "forward_models": list(self.forward_models),
            "extra_root": None if extra is None else str(self.extra_root),
            "extra_pack": None if extra is None else str(extra.pack),
            "extra_share": None if extra is None else self.extra_share,
            "extra_novo_blind": self.extra_novo_blind,
            "two_stage": self.two_stage,
            "second_weight": self.second_weight,
            "second_residual": self.second_residual,
            "residual_detach": self.residual_detach,
            "train_tops": list(self.train_tops),
            "add_roots": [str(root) for root in self.add_roots],
            "val_root": None if validation is None else str(self.val_root),
            "table_packs": [str(cached.pack) for cached in (cache, *added)]
            + ([] if validation is None else [str(validation.pack)])
            if tables
            else [],
            "exclude_keys": None
            if self.exclude_keys is None
            else str(self.exclude_keys),
            "mask_seen_forward": self.mask_seen_forward,
            "drop_seen_w0": self.drop_seen_w0,
            "drop_class1_libraries": self.drop_class1_libraries,
            "mask_seen_share": self.mask_seen_share,
            "forward_drop": self.forward_drop,
            "match_statistics": self.match_statistics,
            "energy_bands": self.energy_bands,
            "library_match": self.library_match,
            "analogue_match": self.analogue_match,
            "derivatives": self.derivatives,
            "wide_match": self.wide_match,
            "blind_instrument": self.blind_instrument,
            "wide_tokens": self.wide_tokens,
            "e180_weight": self.e180_weight,
            "np_weight": self.np_weight,
            "decoupled_priors": self.decoupled_priors,
            "prior_width": prior_width,
            "cosine": self.cosine,
            "masked_share": masked_share,
        }
        (self.output / "options.json").write_text(json.dumps(options, indent=2))
        checkpoints = ModelCheckpoint(
            dirpath=self.output / "checkpoints",
            filename="best",
            monitor=MONITOR,
            mode="max",
            save_top_k=0,
            save_last=True,
        )
        no_val = self.skip_val or (validation is None and read_fold < 0)
        (self.output / "checkpoints").mkdir(exist_ok=True)
        callbacks = [checkpoints, LearningRateMonitor("step")]
        if not cooldown:
            callbacks.append(
                EpochSave(self.output, per_epoch, start)
                if no_val
                else EpochReads(
                    self.output,
                    per_epoch,
                    self.min_epochs,
                    start,
                    None
                    if self.resume is None
                    else self.resume.parent.parent / "reads.jsonl",
                )
            )
        trainer = L.Trainer(
            accelerator="gpu",
            devices=1,
            precision="bf16-mixed",
            max_steps=steps,
            max_epochs=1,
            val_check_interval=steps if cooldown else min(per_epoch, max(steps, 1)),
            limit_val_batches=0 if no_val else 1.0,
            gradient_clip_val=1.0,
            logger=CSVLogger(self.output, name="metrics", version=""),
            callbacks=callbacks,
            log_every_n_steps=100,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        module = RankerModule(options, cache if validation is None else validation)
        if validation is not None:
            read_packs = {len(added) + 1: validation}
        elif tables:
            read_packs = dict(enumerate((cache, *added)))
        else:
            read_packs = {None: cache}
        module.read_packs = {
            0 if table is None else table: cached
            for table, cached in read_packs.items()
        }
        if start:
            module.load_state_dict(saved["state_dict"])
        val_loaders = (
            None
            if no_val
            else [
                loader(item, max(self.workers // 2, 1))
                for item in evaluation_sets(
                    read_packs,
                    self.tokens,
                    self.seed,
                    -1 if validation is not None else read_fold,
                )
            ]
        )
        trainer.fit(module, loader(train, self.workers), val_loaders)


class Score(BaseModel):
    model_config = describe(
        "Scores every candidate of a split in the given worlds with a trained ranker, "
        "once with the molecule's own query and once with the rolled partner's; "
        "writes scores-<split>.parquet (molecule, world, sid, truth, score, rolled)"
    )

    root: Path = Field(description="Set directory with the caches")
    pack: str = Field(description="Joint pack name")
    checkpoint: Path = Field(description="Lightning checkpoint")
    split: str = Field(description="Molecule split: heldout or an external set's")
    fold: int | None = Field(
        default=None, description="Inner fold of the split to score (default: all)"
    )
    depth: int | None = Field(
        default=None, description="Fingerprint-cut depth (default: the run's)"
    )
    output: Path | None = Field(default=None, description="Parquet to write")
    drop: tuple[str, ...] = Field(
        default=(),
        description=f"Families dropped at scoring ({', '.join(EXCLUDABLE)})",
    )
    tokens: int = Field(
        default=TOKEN_BUDGET, description="Padded stream tokens a batch"
    )
    workers: int = Field(default=4, description="Loader processes")

    def cli_cmd(self) -> None:
        unknown = [name for name in self.drop if name not in EXCLUDABLE]
        if unknown:
            raise ValueError(f"unknown --drop entries: {', '.join(unknown)}")
        device = torch.device("cuda")
        saved = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        options = saved["hyper_parameters"]["options"] | {
            "root": str(self.root),
            "pack": str(pack_directory(self.root, self.pack)),
            "compile": False,
        }
        if self.depth is not None:
            options["depth"] = self.depth
        module = RankerModule.load_from_checkpoint(
            self.checkpoint, map_location="cpu", options=options
        )
        module.setup("test")
        module.to(device).eval()
        cache = module.cache
        if (
            "priors" not in options["exclude"]
            and cache.prior_width < module.model.prior_width
        ):
            raise ValueError(
                f"cache prior_width {cache.prior_width} is smaller than checkpoint prior_width {module.model.prior_width}"
            )
        members = cache.split(self.split)
        if self.fold is not None:
            members = np.intersect1d(members, cache.fold(self.fold))
        parts = []
        for world in range(len(WORLDS)):
            lists = cache.lists[world]
            present = cache.eligible(world, members)
            if not len(present):
                continue
            plan, worlds = evaluation_plan(cache, present, world, self.tokens)
            dataset = ListBatches(
                cache, plan, worlds, 0, False, True, False, 0.0, 0.0, 0.0
            )
            for batch in tqdm(loader(dataset, self.workers), desc=WORLDS[world]):
                batch = {name: value.to(device) for name, value in batch.items()}
                batch = excluded(batch, self.drop)
                with (
                    torch.inference_mode(),
                    torch.autocast("cuda", dtype=torch.bfloat16),
                ):
                    scores = module.model(batch).float().cpu().numpy()
                    rolled = module.model(batch, rolled=True).float().cpu().numpy()
                for place, item in enumerate(batch["molecules"].cpu().numpy()):
                    span = lists.span(int(item))
                    size = span.stop - span.start
                    parts.append(
                        pl.DataFrame(
                            {
                                "molecule": np.full(size, item, np.int32),
                                "world": np.full(size, world, np.int8),
                                "sid": lists.sids[span],
                                "truth": lists.truth[span],
                                "score": scores[place, :size],
                                "rolled": rolled[place, :size],
                            }
                        )
                    )
        target = (
            self.output
            or self.checkpoint.parent.parent / f"scores-{self.split}.parquet"
        )
        pl.concat(parts).write_parquet(target)


class Compare(BaseModel):
    model_config = describe(
        "The prior-dropout read on an external-truth set (build_crossencoder_sets.py "
        "external): per molecule the reciprocal rank of the truth in the whole listed "
        "order of its world (the molecule's `class`: class 2 reads the class-2 world, class 3 "
        "the class-3 world; a truth that is not listed scores 0, ties counted against it) for "
        "the baseline scores (the r = 0 run) and for each run in --scores, and the "
        "better / worse molecule counts against the baseline, with the mean in "
        "points, overall and by class. With --tolerance the run passes when "
        "better minus worse is not below minus the tolerance (the design's rule: 2 "
        "on the 59 natural products, 5 on the 332 timsTOF; none for e180, which is "
        "only reported). Writes the report as JSON and prints it"
    )

    root: Path = Field(description="External set directory")
    baseline: Path = Field(description="scores parquet of the r = 0 run")
    scores: tuple[Path, ...] = Field(
        description="scores parquets of the runs to read, as a JSON list"
    )
    tolerance: int | None = Field(
        default=None, description="Allowed better-minus-worse shortfall"
    )
    output: Path | None = Field(default=None, description="JSON report to write")

    def reciprocals(self, path: Path, molecules: pl.DataFrame) -> pl.DataFrame:
        scores = pl.read_parquet(path)
        ranks = (
            scores.join(
                scores.filter("truth").select("molecule", "world", truth_score="score"),
                on=["molecule", "world"],
            )
            .group_by("molecule", "world")
            .agg(
                rank=1
                + ((pl.col("score") >= pl.col("truth_score")) & ~pl.col("truth")).sum()
            )
            .with_columns(pl.col("molecule").cast(pl.Int64))
        )
        return (
            molecules.join(ranks, on=["molecule", "world"], how="left")
            .with_columns(
                rr=pl.when(pl.col("rank") <= GUESSES)
                .then(1 / pl.col("rank"))
                .otherwise(0.0)
                .fill_null(0.0)
            )
            .select("molecule", "class", "rr")
        )

    def cli_cmd(self) -> None:
        molecules = (
            pl.read_parquet(self.root / "molecules.parquet")
            .with_row_index("molecule")
            .select(
                pl.col("molecule").cast(pl.Int64),
                "class",
                world=pl.col("class").replace_strict(
                    {name: place for place, name in enumerate(WORLDS)},
                    return_dtype=pl.Int8,
                ),
            )
        )
        base = self.reciprocals(self.baseline, molecules)
        report = {"molecules": molecules.height, "baseline": float(base["rr"].mean())}
        for path in self.scores:
            found = self.reciprocals(path, molecules).join(
                base, on=["molecule", "class"], suffix="_base"
            )
            groups = {"all": found} | {
                name: found.filter(pl.col("class") == name)
                for name in found["class"].unique().sort().to_list()
            }
            entry = {}
            for name, part in groups.items():
                gain = (part["rr"] - part["rr_base"]).to_numpy()
                entry[name] = {
                    "molecules": part.height,
                    "mrr": float(part["rr"].mean()),
                    "baseline": float(part["rr_base"].mean()),
                    "points": float(100 * gain.mean()),
                    "better": int((gain > 0).sum()),
                    "worse": int((gain < 0).sum()),
                }
            if self.tolerance is not None:
                margin = entry["all"]["better"] - entry["all"]["worse"]
                entry["passes"] = bool(margin >= -self.tolerance)
            report[str(path)] = entry
        text = json.dumps(report, indent=2)
        print(text, flush=True)
        if self.output is not None:
            self.output.write_text(text)


class TrainCLI(CLISettings):
    model_config = describe(
        "Trains, scores and compares (prior-dropout read on external sets) the one-model ranker on the cross-encoder caches of a "
        "joint pack (design: docs/ongoing/one-model-ranker.md)"
    )

    fit: CliSubCommand[Fit] = command(Fit)
    score: CliSubCommand[Score] = command(Score)
    compare: CliSubCommand[Compare] = command(Compare)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(TrainCLI)
