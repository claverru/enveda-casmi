import json
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.crossencoder.batches import TOKEN_BUDGET, ListBatches, evaluation_plan
from enveda_casmi.crossencoder.store import (
    CLASS_WEIGHTS,
    DEPTH_LISTED,
    GUESSES,
    MATCHED_SHARE,
    WORLDS,
    Cache,
    pack_directory,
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

SEED = 20261116
LEARNING_RATE = 3e-4
PRIOR_DROP = 0.3


class Fit(BaseModel):
    model_config = describe(
        "Trains the one-model ranker listwise (Lightning, bf16, fused AdamW, warm-up "
        "then cosine). Every list draws its world first (class 1 : 2 : 3 = .17 : .45 : "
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
        "training; validation runs once after the last epoch on the held-out molecules "
        "of the three worlds (class 2 also with rolled queries, whose list scalars are "
        "zeroed), and that is the read; the last checkpoint is the model. Writes "
        "metrics/, checkpoints/ and options.json"
    )

    root: Path = Field(description="Set directory with the caches")
    pack: str = Field(description="Joint pack name")
    output: Path = Field(description="Run folder to write")
    epochs: int = Field(default=4, description="Passes over the training molecules")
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
        description="Set directory of class-2-world truths (build_crossencoder_sets.py "
        "external --source multiplex, run through the shared stages) whose lists join "
        "the training: a share of each epoch's class-2 draws, priors off, and same-formula "
        "candidates at Tanimoto .8 or more to the label left out of the softmax",
    )
    extra_pack: str | None = Field(
        default=None, description="Joint pack name of the extra set (default: --pack)"
    )
    extra_share: float = Field(
        default=0.25,
        description="With --extra-root, the share of each epoch's class-2 draws taken "
        "from the extra set, replacing the same number of tier-A class-2 draws",
    )
    compile: bool = Field(default=False, description="torch.compile the training step")
    workers: int = Field(default=6, description="Loader processes")
    seed: int = Field(default=SEED, description="Random seed")
    reader_loss: bool = Field(
        default=False,
        description="Add a listwise loss on the reader logit alone (arm B)",
    )
    prior_tower: bool = Field(
        default=False,
        description="Priors leave the stream for an additive zero-initialised head; "
        "the bank flag joins the scalar token (arm G)",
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
        "with a third energy id and the spectrum's own instrument",
    )
    forward_models: tuple[str, ...] = Field(
        default=("glacier",),
        description="Forward models whose predicted-peak tokens each candidate "
        "carries, from the set's predicted/ (glacier) and predicted-iceberg/ "
        "(iceberg) stores, as a JSON list; more than one, or ICEBERG alone, adds a "
        "learned source embedding",
    )
    dropped_libraries: tuple[str, ...] = Field(
        default=(),
        description="Libraries whose molecules leave the class-2 and class-3 training "
        "worlds (class 1 keeps them), as a JSON list",
    )

    def cli_cmd(self) -> None:
        L.seed_everything(self.seed, workers=True)
        torch.set_float32_matmul_precision("high")
        if self.analogues and self.extra_root is not None:
            raise ValueError("--analogues cannot combine with --extra-root")
        if self.own_reference and self.analogues:
            raise ValueError("--own-reference cannot combine with --analogues")
        if self.own_reference and self.extra_root is not None:
            raise ValueError("--own-reference cannot combine with --extra-root")
        if self.prior_tower and self.extra_root is not None:
            raise ValueError("--prior-tower cannot combine with --extra-root")
        self.output.mkdir(parents=True, exist_ok=False)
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
        )
        extra = None
        if self.extra_root is not None:
            extra = Cache(
                self.extra_root,
                pack_directory(self.extra_root, self.extra_pack or self.pack),
                self.depth,
                exclude,
                forward_models=tuple(self.forward_models),
            )
        train, shares = training_set(
            cache,
            self.tokens,
            self.epochs,
            self.seed,
            self.prior_drop,
            not self.whole_lists,
            tuple(self.dropped_libraries),
            extra,
            self.extra_share,
            tuple(self.class_weights),
        )
        steps = len(train)
        options = {
            "root": str(self.root),
            "pack": str(pack),
            "depth": self.depth,
            "steps": steps,
            "learning_rate": self.learning_rate,
            "prior_drop": self.prior_drop,
            "matched_share": MATCHED_SHARE,
            "whole_lists": self.whole_lists,
            "bit_noise": self.bit_noise,
            "peak_drop": PEAK_DROP,
            "compile": self.compile,
            "exclude": list(self.exclude),
            "shares": shares.tolist(),
            "seed": self.seed,
            "dropped_libraries": list(self.dropped_libraries),
            "reader_loss": self.reader_loss,
            "prior_tower": self.prior_tower,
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
            "forward_models": list(self.forward_models),
            "extra_root": None if extra is None else str(self.extra_root),
            "extra_pack": None if extra is None else str(extra.pack),
            "extra_share": None if extra is None else self.extra_share,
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
        trainer = L.Trainer(
            accelerator="gpu",
            devices=1,
            precision="bf16-mixed",
            max_steps=steps,
            max_epochs=1,
            gradient_clip_val=1.0,
            logger=CSVLogger(self.output, name="metrics", version=""),
            callbacks=[checkpoints, LearningRateMonitor("step")],
            log_every_n_steps=100,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        module = RankerModule(options, cache)
        trainer.fit(
            module,
            loader(train, self.workers),
            [
                loader(item, max(self.workers // 2, 1))
                for item in evaluation_sets(cache, self.tokens, self.seed)
            ],
        )


class Score(BaseModel):
    model_config = describe(
        "Scores every candidate of a split in the given worlds with a trained ranker, "
        "once with the molecule's own query and once with the rolled partner's; "
        "writes scores-<split>.parquet (molecule, world, sid, truth, score, rolled)"
    )

    root: Path = Field(description="Set directory with the caches")
    pack: str = Field(description="Joint pack name")
    checkpoint: Path = Field(description="Lightning checkpoint")
    split: str = Field(description="Molecule split: heldout, train or validation")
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
    prior_scale: float = Field(
        default=1.0, description="Scale of the prior head's term (prior-tower runs)"
    )

    def cli_cmd(self) -> None:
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
        module.model.prior_scale = self.prior_scale
        module.to(device).eval()
        cache = module.cache
        members = cache.split(self.split)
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
