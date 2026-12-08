import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from enveda_casmi.crossencoder.batches import (
    FINGERPRINT_RECIPROCAL,
    NOVO_SCALARS,
    ListBatches,
    combined_plan,
    evaluation_plan,
    mixed_plan,
    training_plan,
)
from enveda_casmi.crossencoder.metrics import (
    MISSING_RANK,
    listwise_loss,
    reciprocal,
    truth_ranks,
)
from enveda_casmi.crossencoder.model import Ranker
from enveda_casmi.crossencoder.store import (
    BIT_EMBEDDING,
    CLASS_WEIGHTS,
    DEFAULT_PRIOR_WIDTH,
    EXCLUDABLE,
    FAMILIES,
    FORWARD_SOURCES,
    MATCHED_SHARE,
    WORLDS,
    Cache,
    validate_exclude,
)
from enveda_casmi.evaluation.metrics import CLASS_PRIOR
from enveda_casmi.training.runs import ClippedModule, configure_compiler

__all__ = [
    "BETAS",
    "DECAY",
    "EXCLUDABLE",
    "FAMILY_DROP",
    "MONITOR",
    "PEAK_DROP",
    "PREFETCH",
    "WARMUP",
    "Mixed",
    "RankerModule",
    "attach_inputs",
    "evaluation_sets",
    "excluded",
    "loader",
    "mean_of",
    "step_loss",
    "training_loss",
    "training_set",
]

PEAK_DROP = 0.3
FAMILY_DROP = 0.1
WARMUP = 0.03
DECAY = 0.01
BETAS = (0.9, 0.98)
MONITOR = "class2/novel_mrr25"
PREFETCH = 2


def training_loss(
    model: Ranker,
    batch: dict,
    peak_drop: float,
    reader_loss: bool,
    world_weight: float = 0.0,
    world_pos_weight: float = 1.0,
    world_target: str = "world",
    top: int = 0,
) -> torch.Tensor:
    if model.two_stage:
        first, second, subset, _ = model.stages(batch, peak_drop, top=top)
        return listwise_loss(
            first, batch["truth"]
        ) + model.second_weight * listwise_loss(second, subset["truth"])
    scores, reader, world = model.world_parts(batch, peak_drop)
    loss = listwise_loss(scores, batch["truth"])
    if reader_loss:
        loss = loss + listwise_loss(reader, batch["truth"])
    if world is not None:
        if world_target == "leader":
            truth = batch["truth"]
            rows = torch.arange(len(truth), device=truth.device)
            leading = batch["scalars"][rows, truth.clamp(min=0), 2] >= 1 - 1e-6
            target = leading & (truth >= 0)
        else:
            target = batch["worlds"] == 0
        loss = loss + world_weight * F.binary_cross_entropy_with_logits(
            world,
            target.to(world.dtype),
            pos_weight=world.new_tensor(world_pos_weight),
        )
    return loss


def step_loss(compiled: bool):
    if not compiled:
        return training_loss
    configure_compiler()
    return torch.compile(training_loss, dynamic=True)


def graph_embedding(options: dict) -> Path | None:
    found = options.get("graph_embedding")
    return None if found is None else Path(found)


def attach_inputs(model: Ranker, cache: Cache) -> None:
    model.load_bit_embedding(cache.pack / BIT_EMBEDDING)


def excluded(batch: dict, names) -> dict:
    for name in validate_exclude(names):
        if name == "novo":
            batch["scalars"][..., NOVO_SCALARS] = 0.0
        elif name == "match":
            batch["scalars"][..., FINGERPRINT_RECIPROCAL] = 0.0
            batch["drop_match"] = True
        elif name in ("library_match", "analogue_match", "derivatives"):
            if name in batch:
                batch[name] = torch.zeros_like(batch[name])
        else:
            batch["drops"][:, FAMILIES.index(name)] = True
    return batch


def mean_of(frame: pl.DataFrame, column: str) -> float:
    value = frame[column].mean() if frame.height else None
    return float("nan") if value is None else float(value)


class RankerModule(ClippedModule):
    def __init__(self, options: dict, cache: Cache | None = None):
        super().__init__()
        self.save_hyperparameters("options")
        self.options = options
        self.model = Ranker(
            tuple(options["exclude"]),
            options.get("peak_frequency", False),
            options.get("analogues", False),
            options.get("spectral_margin", False),
            options.get("discriminative_bits", False),
            options.get("spectral_additive", False),
            options.get("world_head", False),
            options.get("world_leader", False),
            options.get("own_reference", False),
            options.get("reference_peaks", False),
            tuple(
                FORWARD_SOURCES.index(name)
                for name in options.get("forward_models", ["glacier"])
            ),
            options.get("reference_match", False),
            options.get("match_statistics", False),
            options.get("energy_bands", False),
            options.get("library_match", False),
            options.get("analogue_match", False),
            options.get("derivatives", False),
            options.get("decoupled_priors", False),
            options.get("prior_width", DEFAULT_PRIOR_WIDTH),
            options.get("two_stage", 0),
            options.get("second_weight", 1.0),
            options.get("second_residual", False),
            options.get("residual_detach", False),
            tuple(options.get("train_tops", ())),
            options.get("wide_match", False),
            options.get("blind_instrument", False),
            options.get("wide_tokens", False),
            options.get("graph_width", 0),
        )
        self.loss = training_loss
        self.cache = cache
        self.rows = [[] for _ in WORLDS]
        self.world_hits = [[] for _ in WORLDS]
        self.tables = []
        self.current_table = None
        self.read_packs: dict[int, Cache] | None = None

    def use_table(self, table: int | None) -> None:
        if table is None or table == self.current_table:
            return
        if not self.tables:
            raise ValueError(
                "batch carries a bit table but options have no table_packs"
            )
        device = self.model.bit_table.device
        if self.tables[0][0].device != device:
            self.tables = [
                tuple(part.to(device) for part in item) for item in self.tables
            ]
        weight, strength_weight, strength_bias = self.tables[table]
        with torch.no_grad():
            self.model.bit_table.copy_(weight)
            self.model.strength_weight.copy_(strength_weight)
            self.model.strength_bias.copy_(strength_bias)
        self.current_table = table

    def setup(self, stage: str) -> None:
        if self.cache is None:
            self.cache = Cache(
                Path(self.options["root"]),
                Path(self.options["pack"]),
                self.options["depth"],
                tuple(self.options["exclude"]),
                self.options.get("analogues", False),
                self.options.get("spectral_margin", False),
                self.options.get("own_reference", False),
                self.options.get("reference_peaks", False),
                tuple(self.options.get("forward_models", ["glacier"])),
                self.options.get("energy_bands", False),
                self.options.get("library_match", False),
                self.options.get("analogue_match", False),
                self.options.get("derivatives", False),
                self.options.get("wide_match", False),
                self.options.get("blind_instrument", False),
                self.options.get("wide_tokens", False),
                tuple(self.options.get("worlds", tuple(range(len(WORLDS))))),
                graph_embedding(self.options),
            )
        if (
            stage == "fit"
            or self.options.get("table_packs")
            or not bool(self.model.bit_table.any())
        ):
            attach_inputs(self.model, self.cache)
            self.current_table = None
        if stage == "fit" and self.options.get("table_packs"):
            self.tables = []
            for pack in self.options["table_packs"]:
                with np.load(Path(pack) / BIT_EMBEDDING) as saved:
                    self.tables.append(
                        tuple(
                            torch.from_numpy(saved[name])
                            for name in ("weight", "strength_weight", "strength_bias")
                        )
                    )
        self.loss = step_loss(self.options["compile"])

    def training_step(self, batch: dict, _: int) -> torch.Tensor:
        self.use_table(batch.pop("table", None))
        if self.options["bit_noise"] > 0:
            batch = self.model.with_noise(batch, self.options["bit_noise"])
        top = self.model.two_stage
        if self.model.train_tops:
            top = int(np.random.choice(self.model.train_tops))
        loss = self.loss(
            self.model,
            batch,
            self.options["peak_drop"],
            self.options.get("reader_loss", False),
            *(
                (
                    self.options.get("world_weight", 0.1),
                    self.options.get("world_pos_weight", 1.0),
                    self.options.get("world_target", "world"),
                )
                if self.model.world_head
                else ()
            ),
            top=top,
        )
        self.log("train/loss", loss, batch_size=len(batch["truth"]))
        return loss

    def validation_step(self, batch: dict, _: int, dataloader_idx: int = 0) -> None:
        table = batch.pop("table", None)
        self.use_table(table)
        pack = 0 if table is None else int(table)
        truth = batch["truth"]
        scores, reader, world = self.model.world_parts(batch)
        if world is not None:
            self.world_hits[dataloader_idx].append(
                ((world > 0) == (dataloader_idx == 0)).float().cpu()
            )
        rolled = self.model(batch, rolled=True) if dataloader_idx == 1 else None
        self.record(dataloader_idx, batch, scores, truth, rolled, reader, pack)

    def record(self, world, batch, scores, truth, rolled, reader, pack) -> None:
        slot = truth.clamp(min=0).unsqueeze(1)
        same = batch["formulas"] == batch["formulas"].gather(1, slot)
        valid = (truth >= 0).cpu().numpy()
        losses = (
            (-scores.float().log_softmax(dim=1).gather(1, slot).squeeze(1))
            .cpu()
            .numpy()
        )
        frame = {
            "pack": np.full(len(truth), pack, np.int64),
            "molecule": batch["molecules"].cpu().numpy(),
            "rank": truth_ranks(scores, truth).cpu().numpy(),
            "reader": truth_ranks(reader, truth).cpu().numpy(),
            "same": truth_ranks(scores, truth, same).cpu().numpy(),
            "novo": truth_ranks(scores, truth, batch["novo"]).cpu().numpy(),
            "in_novo": (batch["novo"].gather(1, slot).squeeze(1) & (truth >= 0))
            .cpu()
            .numpy(),
            "loss": losses,
        }
        if rolled is not None:
            frame["rolled"] = truth_ranks(rolled, truth).cpu().numpy()
        self.rows[world].append(
            pl.DataFrame(frame).with_columns(
                loss=pl.when(pl.Series(valid)).then(pl.col("loss")).otherwise(None)
            )
        )

    def on_validation_epoch_end(self) -> None:
        molecules = pl.concat(
            cached.molecules.with_row_index("molecule").with_columns(
                pl.col("molecule").cast(pl.Int64), pack=pl.lit(pack, pl.Int64)
            )
            for pack, cached in (self.read_packs or {0: self.cache}).items()
        )
        logged = {}
        board = {}
        for world, parts in enumerate(self.rows):
            if not parts:
                continue
            frame = pl.concat(parts).join(molecules, on=["pack", "molecule"])
            frame = frame.with_columns(
                mrr=pl.Series(reciprocal(frame["rank"].to_numpy())),
                first=(pl.col("rank") == 1).cast(pl.Float64),
                same_first=(pl.col("same") == 1).cast(pl.Float64),
                listed=(pl.col("rank") < MISSING_RANK).cast(pl.Float64),
            )
            name = f"class{world + 1}"
            novel = frame.filter("novel")
            unseen = novel.filter(~pl.col("massspecgym_train"))
            board[world] = mean_of(
                unseen if world != 1 else unseen.filter(~pl.col("documented")), "mrr"
            )
            logged |= {
                f"{name}/listed": mean_of(frame, "listed"),
                f"{name}/first": mean_of(frame, "first"),
                f"{name}/mrr25": mean_of(frame, "mrr"),
                f"{name}/reader_mrr25": float(
                    reciprocal(frame["reader"].to_numpy()).mean()
                ),
                f"{name}/novel_first": mean_of(novel, "first"),
                f"{name}/novel_mrr25": mean_of(novel, "mrr"),
                f"{name}/coconut_mrr25": mean_of(frame.filter("coconut"), "mrr"),
                f"{name}/other_mrr25": mean_of(frame.filter(~pl.col("coconut")), "mrr"),
                f"{name}/same_formula_first": mean_of(frame, "same_first"),
                f"{name}/loss": mean_of(frame, "loss"),
            }
            if world == 1:
                novel = novel.with_columns(
                    rolled_mrr=pl.Series(reciprocal(novel["rolled"].to_numpy()))
                )
                logged |= {
                    f"{name}/novel_rolled_mrr25": mean_of(novel, "rolled_mrr"),
                    f"{name}/novel_spectrum_gain": mean_of(novel, "mrr")
                    - mean_of(novel, "rolled_mrr"),
                }
            if world == 0:
                copy = frame.filter("exact_copy")
                other = frame.filter(~pl.col("exact_copy"))
                logged |= {
                    "class1/first_exact_copy": mean_of(copy, "first"),
                    "class1/first_no_copy": mean_of(other, "first"),
                }
            if world == 2:
                inside = frame.filter("in_novo")
                inside = inside.with_columns(
                    novo_mrr=pl.Series(reciprocal(inside["novo"].to_numpy()))
                )
                logged["class3/novo_mrr"] = mean_of(inside, "novo_mrr")
        if len(board) == len(WORLDS):
            logged["board_like_mrr25"] = float(
                sum(CLASS_PRIOR[world] * board[world] for world in board)
            )
        self.rows = [[] for _ in WORLDS]
        for world, hits in enumerate(self.world_hits):
            if hits:
                logged[f"class{world + 1}/world_accuracy"] = float(
                    torch.cat(hits).mean()
                )
        self.world_hits = [[] for _ in WORLDS]
        logged |= {
            f"train/share_{name.replace(' ', '')}_epoch{epoch + 1}": float(value)
            for epoch, shares in enumerate(self.options["shares"])
            for name, value in zip(WORLDS, shares, strict=True)
        }
        self.log_dict(logged, sync_dist=False)

    def configure_optimizers(self):
        optimiser = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.options["learning_rate"],
            betas=BETAS,
            weight_decay=DECAY,
            fused=True,
        )
        cooldown = self.options.get("cooldown_steps")
        resumed = self.options.get("resume_from")
        if cooldown or resumed:
            saved = torch.load(
                self.options["cooldown_from"] if cooldown else resumed,
                map_location="cpu",
                weights_only=False,
            )
            optimiser.load_state_dict(saved["optimizer_states"][0])
            for group in optimiser.param_groups:
                group["lr"] = group["initial_lr"] = self.options["learning_rate"]
        cosine = self.options.get("cosine", False)
        start_step = self.options.get("start_step", 0)
        total = self.options["steps"] + (start_step if resumed and cosine else 0)
        warmup = max(
            1,
            int(WARMUP * (total if cosine else self.options["steps_per_epoch"])),
        )

        def factor(step: int) -> float:
            if cooldown:
                return max(0.0, 1.0 - step / cooldown)
            current = step + (start_step if resumed else 0)
            if current < warmup:
                return (current + 1) / warmup
            if cosine:
                progress = (current - warmup) / max(1, total - warmup)
                return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
            return 1.0

        schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, factor)
        return {
            "optimizer": optimiser,
            "lr_scheduler": {"scheduler": schedule, "interval": "step"},
        }


def loader(dataset: ListBatches, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=PREFETCH if workers else None,
        pin_memory=torch.cuda.is_available(),
    )


def training_set(
    cache: Cache,
    tokens: int,
    epochs: int,
    seed: int,
    prior_drop: float,
    hard: bool,
    read_fold: int,
    dropped_libraries: tuple[str, ...] = (),
    extra: Cache | None = None,
    extra_share: float = 0.0,
    weights: tuple[float, ...] = CLASS_WEIGHTS,
    extra_novo_blind: bool = False,
    masked: np.ndarray | None = None,
    forward_drop: float = 0.0,
    e180_weight: float = 1.0,
    np_weight: float = 1.0,
    excluded_keys: set[str] | None = None,
    added: tuple[Cache, ...] = (),
    drop_seen_w0: bool = False,
    added_masked: tuple[np.ndarray | None, ...] = (),
    tables: bool = False,
    structure_balance: bool = False,
    drop_class1_libraries: bool = False,
) -> tuple[Dataset, np.ndarray]:
    if drop_class1_libraries and extra is not None:
        raise ValueError("drop_class1_libraries does not cover --extra-root")
    if extra is not None and structure_balance:
        raise ValueError("structure_balance does not cover --extra-root")
    if drop_seen_w0 and extra is not None:
        raise ValueError("drop_seen_w0 does not cover --extra-root")
    if extra is not None and masked is not None:
        raise ValueError("masked does not cover --extra-root")
    if extra is not None and forward_drop > 0:
        raise ValueError("forward_drop does not cover --extra-root")
    if added:
        caches = [cache, *added]
        chosen, worlds, order, shares = combined_plan(
            caches,
            tokens,
            epochs,
            seed,
            hard,
            read_fold,
            dropped_libraries,
            weights,
            e180_weight,
            np_weight,
            excluded_keys,
            drop_seen_w0,
            structure_balance,
            drop_class1_libraries=drop_class1_libraries,
        )
        masks = [masked, *(added_masked or (None,) * len(added))]
        parts = [
            ListBatches(
                cached,
                chosen[part],
                worlds[part],
                seed + part,
                True,
                False,
                hard,
                FAMILY_DROP,
                prior_drop,
                MATCHED_SHARE,
                masked=masks[part],
                forward_drop=forward_drop,
                table=part,
            )
            for part, cached in enumerate(caches)
        ]
        return Mixed(parts, order), shares
    if extra is None:
        molecules, worlds, shares = training_plan(
            cache,
            tokens,
            epochs,
            seed,
            hard,
            read_fold,
            dropped_libraries,
            weights,
            e180_weight,
            np_weight,
            excluded_keys,
            drop_seen_w0,
            structure_balance,
            drop_class1_libraries=drop_class1_libraries,
        )
        return (
            ListBatches(
                cache,
                molecules,
                worlds,
                seed,
                True,
                False,
                hard,
                FAMILY_DROP,
                prior_drop,
                MATCHED_SHARE,
                masked=masked,
                forward_drop=forward_drop,
                table=0 if tables else None,
            ),
            shares,
        )
    chosen, worlds, order, shares = mixed_plan(
        cache,
        extra,
        tokens,
        epochs,
        seed,
        hard,
        extra_share,
        read_fold,
        dropped_libraries,
        weights,
        e180_weight,
        np_weight,
        excluded_keys,
    )
    main = ListBatches(
        cache,
        chosen[0],
        worlds[0],
        seed,
        True,
        False,
        hard,
        FAMILY_DROP,
        prior_drop,
        MATCHED_SHARE,
    )
    added = ListBatches(
        extra,
        chosen[1],
        worlds[1],
        seed + 1,
        True,
        False,
        hard,
        FAMILY_DROP,
        prior_drop,
        0.0,
        True,
        extra_novo_blind,
    )
    return Mixed([main, added], order), shares


def evaluation_sets(
    packs: dict[int | None, Cache], tokens: int, seed: int, read_fold: int
) -> list[Dataset]:
    sets = []
    for world in range(len(WORLDS)):
        parts = []
        for table, cache in packs.items():
            held = cache.fold(read_fold) if read_fold >= 0 else np.arange(cache.size)
            molecules, worlds = evaluation_plan(
                cache, cache.eligible(world, held), world, tokens
            )
            parts.append(
                ListBatches(
                    cache,
                    molecules,
                    worlds,
                    seed,
                    False,
                    world == 1,
                    False,
                    0.0,
                    0.0,
                    0.0,
                    table=table,
                )
            )
        order = np.array(
            [
                (part, item)
                for part, listed in enumerate(parts)
                for item in range(len(listed))
            ],
            np.int64,
        )
        sets.append(parts[0] if len(parts) == 1 else Mixed(parts, order))
    return sets


class Mixed(Dataset):
    def __init__(self, parts: list[ListBatches], order: np.ndarray):
        self.parts = parts
        self.order = order

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, index: int) -> dict:
        part, item = self.order[index]
        return self.parts[part][int(item)]
