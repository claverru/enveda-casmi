import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch import nn
from torch.utils.data import DataLoader, Dataset

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import RULE_VERSIONS, load_config
from enveda_casmi.data.dataset import FINGERPRINTS
from enveda_casmi.mist.annotation import MERGED_FRAGMENTS, merged
from enveda_casmi.mist.model import FINAL_BITS, Mist
from enveda_casmi.provenance import manifest_rule_version, require_inputs
from enveda_casmi.training.lightning import (
    HOLD_OUT_ROLE,
    LABELLED_SOURCE,
    fold_roles,
    natural_product_structures,
)
from enveda_casmi.training.runs import (
    COOLDOWN_SEED,
    configure_process,
    constant_schedule,
    cooldown_start,
    cooldown_steps,
    linear_decay,
    resumed_optimizer,
)

COSINE_WEIGHT = 1.0
TANIMOTO_WEIGHT = 0.1
ITERATIVE_WEIGHT = 0.4
SPECTRUM_PROBABILITY = 0.5
PEAK_DROP = 0.1
INTENSITY_JITTER = 0.2
GRADIENT_CLIP = 5.0
ISOMER_TEMPERATURE = 0.05
COPY_SEED_STEP = 10007


class FinetuneCLI(CLISettings):
    model_config = describe(
        "Fine-tunes the released MIST MassSpecGym weights on our labelled spectra "
        "through the project port, from the annotation cache of "
        "build_mist_annotations.py (the role table's training rows, every test "
        "adduct and library, both polarities). At most --per-group spectra per structure x adduct x 10 "
        "eV band a pass; targets are the structures' Morgan 4,096 r2 bits. MIST's "
        "fingerprint loss (cosine + 0.1 soft Tanimoto + 0.4 x the summed cosine of "
        "the folded intermediate predictions) and its on-device spectrum "
        "augmentation (half the spectra: fragment intensity jitter, 10% fragment "
        "drop), AdamW, linear warm-up over --warmup steps then the peak rate held constant "
        "for --epochs passes, a full checkpoint (weights and AdamW state) every "
        "--checkpoint-epochs passes; --cooldown-from branches a linear decay to zero "
        "over --cooldown-fraction of a pass from such a checkpoint, gradient "
        "clip 5, bf16 autocast. New adducts start from the [M+H]+ embedding. "
        "With --simulated (a build_mist_annotations.py --simulated folder), "
        "--simulated-share of each batch comes from its simulated spectra, drawn "
        "pass by pass without replacement, targets from its fingerprints.npy. "
        "With --merged, each input is one structure x adduct: up to --merged of its "
        "capped spectra merged into one token set by enveda_casmi.mist.annotation."
        "merged (distinct subformulas at their maximum intensity, the 20 strongest). "
        "With --radius-weight W (a build_bit_radii.py folder in --radii), the final "
        "cosine and soft Tanimoto are weighted per bit: 1 + W on the truth's radius "
        "0-1 on-bits, 1 on its radius-2 on-bits, 1 + W x the bit's radius 0-1 share "
        "on off-bits (so false bits of mostly radius 0-1 type cost more too). "
        "With --isomer-weight W (a build_mist_decoys.py folder in --decoys), adds W x "
        "a listwise softmax cross-entropy over the cosine of the final prediction "
        "to the truth's fingerprint and to its same-formula pool decoys' (up to 16, "
        "temperature 0.05), the truth as the positive. "
        "With --fold k, validates that --annotations matches fold k (0..fold_count-1) "
        "and has zero overlap with fold k's hold-out structures from roles.parquet. "
        "With --np-weight W and --e180-weight E, weights natural-product (COCONUT / "
        "enveda-np-examples) and non-NP enveda-180 structures per pass by fresh-draw "
        "replication/subsampling. "
        "With --topology W (a build_topology_targets.py folder in --topology-targets), "
        "three heads on the pooled embedding add W x each of: BCE over the "
        "ring-system labels, Poisson NLL of the twelve topology counts, cross-entropy "
        "of the NPClassifier pathway where known; their weights land in the "
        "checkpoint's topology entry. "
        "Writes data.json, timing.json, metrics/, checkpoints/epoch-N.ckpt, last.ckpt and "
        "final.ckpt (Mist.load reads them)"
    )

    released: Path = Field(description="Released MIST checkpoint (mist_msg_aug.ckpt)")
    annotations: Path = Field(description="Folder of build_mist_annotations.py")
    output: Path = Field(description="Run directory to write")
    config: Path = Field(
        default=Path("configs/baseline.yaml"),
        description="Experiment YAML file, for roles.parquet",
    )
    fold: int = Field(
        default=0,
        ge=0,
        description="Validation fold held out (0..fold_count-1)",
    )
    np_weight: float = Field(
        default=1.0,
        gt=0,
        description="Per-pass sampling weight on COCONUT / natural-product structures",
    )
    e180_weight: float = Field(
        default=1.0,
        gt=0,
        description="Per-pass sampling weight on non-NP enveda-180 structures",
    )
    epochs: int = Field(
        default=12,
        description="Passes over the capped training rows; steps are epochs x batches a pass",
    )
    batch_size: int = Field(default=256, description="Spectra per step")
    learning_rate: float = Field(default=1e-4, description="Peak learning rate")
    warmup: int = Field(default=500, description="Linear warm-up steps")
    weight_decay: float = Field(default=1e-6, description="AdamW weight decay")
    per_group: int = Field(
        default=4, description="Spectra per structure x adduct x energy band a pass"
    )
    checkpoint_epochs: int = Field(
        default=2, description="Passes between full checkpoints"
    )
    cooldown_from: Path | None = Field(
        default=None,
        description="Full checkpoint to branch a linear decay to zero from",
    )
    cooldown_fraction: float = Field(
        default=0.1, gt=0, description="Cooldown length as a fraction of a pass"
    )
    workers: int = Field(default=4, description="Loader workers")
    seed: int = Field(default=20261101, description="Seed")
    device: str = Field(default="gpu", description="Lightning accelerator")
    precision: str = Field(default="bf16-mixed", description="Lightning precision")
    threads: int = Field(default=4, description="Torch CPU threads")
    simulated: Path | None = Field(
        default=None, description="Simulated annotation folder"
    )
    simulated_share: float = Field(
        default=0.0, description="Share of each batch from --simulated"
    )
    pooled: int = Field(
        default=0,
        description="Train as evaluated: batches of structures with up to this many "
        "spectra each (capped rows split into groups), the loss on the mean of the "
        "group's per-spectrum predictions, as the joint pipeline averages MIST over a "
        "molecule's spectra; 0 trains per spectrum",
    )
    merged: int = Field(
        default=0,
        description="Batches of structure x adduct inputs, each up to this many of its "
        "capped spectra merged into one token set (read a build_mist_annotations.py "
        "--fragments 20 cache); 0 trains per spectrum",
    )
    radii: Path | None = Field(default=None, description="Folder of build_bit_radii.py")
    radius_weight: float = Field(
        default=0.0,
        description="Extra loss weight on radius 0-1 bits (on-bits by the truth's "
        "radius, off-bits by the bit's radius 0-1 share); 0 leaves the loss unweighted",
    )
    merged_fragments: int = Field(
        default=MERGED_FRAGMENTS,
        description="Distinct subformulas kept in a merged input (and fragments a "
        "spectrum the readers annotate; the cache needs as many)",
    )
    decoys: Path | None = Field(
        default=None, description="Folder of build_mist_decoys.py"
    )
    isomer_weight: float = Field(
        default=0.0,
        description="Weight of the same-formula isomer contrastive term; 0 leaves it out",
    )
    rank_weight: float = Field(
        default=0.0,
        description="Weight of a bit-ranking term: cross-entropy of a softmax over the "
        "4,096 log probabilities, averaged over the true bits (pushes true bits to the "
        "top of the ranking the decoder's top 64 read)",
    )

    topology_targets: Path | None = Field(
        default=None, description="Folder of build_topology_targets.py"
    )
    topology: float = Field(
        default=0.0,
        description="Weight of each topology term (ring systems, counts, pathway); 0 "
        "leaves the heads out",
    )

    def cli_cmd(self) -> None:
        run(self)


def weighted_capped(
    rows: pl.DataFrame, cli: FinetuneCLI, seed: int
) -> pl.DataFrame:
    copies = math.ceil(max(1.0, cli.np_weight, cli.e180_weight))
    if copies == 1 and cli.np_weight == 1.0 and cli.e180_weight == 1.0:
        return rows.filter(
            pl.int_range(pl.len())
            .shuffle(seed=seed)
            .over("structure", "adduct_id", "band")
            < cli.per_group
        ).with_columns(copy=pl.lit(0, pl.Int32))
    structures = (
        rows.group_by("structure")
        .agg(
            is_np=pl.col("is_np").any(),
            e180_only=(pl.col("ingest_lib") == "enveda-180").all(),
        )
        .sort("structure")
    )
    weights = np.where(
        structures["is_np"].to_numpy(),
        cli.np_weight,
        np.where(structures["e180_only"].to_numpy(), cli.e180_weight, 1.0),
    )
    ids = structures["structure"].to_numpy()
    parts = []
    for copy_index in range(copies):
        copy_seed = seed + COPY_SEED_STEP * copy_index
        probs = np.clip(weights - copy_index, 0.0, 1.0)
        rng = np.random.default_rng(copy_seed)
        kept = ids[(probs >= 1.0) | (rng.random(len(ids)) < probs)]
        if not len(kept):
            continue
        part = (
            rows.filter(pl.col("structure").is_in(pl.Series(kept).implode()))
            .filter(
                pl.int_range(pl.len())
                .shuffle(seed=copy_seed)
                .over("structure", "adduct_id", "band")
                < cli.per_group
            )
            .with_columns(copy=pl.lit(copy_index, pl.Int32))
        )
        parts.append(part)
    return pl.concat(parts)


def effective_shares(capped: pl.DataFrame, cli: FinetuneCLI) -> dict:
    if cli.pooled:
        units = (
            capped.with_columns(
                slot=pl.int_range(pl.len()).over("structure", "copy") // cli.pooled
            )
            .group_by("structure", "copy", "slot")
            .agg(
                is_np=pl.col("is_np").any(),
                is_e180=(pl.col("ingest_lib") == "enveda-180").all(),
            )
        )
    elif cli.merged:
        units = (
            capped.with_columns(
                slot=pl.int_range(pl.len()).over("structure", "adduct_id", "copy")
                // cli.merged
            )
            .group_by("structure", "adduct_id", "copy", "slot")
            .agg(
                is_np=pl.col("is_np").any(),
                is_e180=(pl.col("ingest_lib") == "enveda-180").all(),
            )
        )
    else:
        units = capped.select(
            "is_np", is_e180=pl.col("ingest_lib") == "enveda-180"
        )
    total = max(units.height, 1)
    np_count = units.filter("is_np").height
    e180_count = units.filter(~pl.col("is_np") & pl.col("is_e180")).height
    other_count = total - np_count - e180_count
    return {
        "effective_examples_per_pass": units.height,
        "effective_np_share": round(np_count / total, 4),
        "effective_e180_share": round(e180_count / total, 4),
        "effective_other_share": round(other_count / total, 4),
    }


def pass_batches(
    rows: pl.DataFrame, cli: FinetuneCLI, seed: int, size: int
) -> list[np.ndarray]:
    capped = weighted_capped(rows, cli, seed)
    random = np.random.default_rng(seed)
    if cli.pooled:
        return grouped_batches(
            capped,
            ["structure", "copy"],
            cli.pooled,
            cli.batch_size // cli.pooled,
            random,
        )
    if cli.merged:
        return grouped_batches(
            capped,
            ["structure", "adduct_id", "copy"],
            cli.merged,
            cli.batch_size,
            random,
        )
    drawn = capped["position"].to_numpy()
    drawn = drawn[random.permutation(len(drawn))]
    usable = len(drawn) // size * size
    return list(drawn[:usable].reshape(-1, size))


def simulated_draws(count: int, steps: int, size: int, seed: int) -> np.ndarray:
    random = np.random.default_rng(seed)
    passes = math.ceil(steps * size / count)
    drawn = np.concatenate([random.permutation(count) for _ in range(passes)])
    return drawn[: steps * size].reshape(steps, size)


def grouped_batches(
    capped: pl.DataFrame,
    keys: list[str],
    size: int,
    per_batch: int,
    random: np.random.Generator,
) -> list[np.ndarray]:
    shuffled = capped.select("position", *keys).with_columns(
        order=pl.Series(random.permutation(capped.height))
    )
    groups = (
        shuffled.sort("order")
        .with_columns(slot=pl.int_range(pl.len()).over(keys) // size)
        .group_by(*keys, "slot")
        .agg("position")["position"]
        .to_list()
    )
    groups = [groups[index] for index in random.permutation(len(groups))]
    batches = []
    for start in range(0, len(groups) - per_batch + 1, per_batch):
        chosen = groups[start : start + per_batch]
        batches.append(
            np.stack(
                [
                    np.concatenate(chosen),
                    np.repeat(np.arange(per_batch), [len(group) for group in chosen]),
                ]
            )
        )
    return batches


class AnnotatedBatches(Dataset):
    def __init__(
        self,
        batches: list[np.ndarray],
        sources: list[tuple[Path, Path]],
        merge: int,
        radii: Path | None,
        decoys: Path | None,
        topology: Path | None = None,
    ):
        self.topology = topology
        self.batches = batches
        self.sources = sources
        self.merge = merge
        self.radii = radii
        self.decoys = decoys
        self.structures = [
            pl.read_parquet(folder / "rows.parquet", columns=["structure"])[
                "structure"
            ].to_numpy()
            for folder, _ in sources
        ]
        self.bounds = np.cumsum([0] + [len(part) for part in self.structures])
        self.arrays = None

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, index: int) -> dict:
        if self.arrays is None:
            self.arrays = [
                {
                    name: np.load(folder / f"{name}.npy", mmap_mode="r")
                    for name in ("tokens", "intensities", "adducts")
                }
                | {"fingerprints": np.load(fingerprints, mmap_mode="r")}
                | (
                    {}
                    if self.radii is None
                    else {"radii": np.load(self.radii / "masks.npy", mmap_mode="r")}
                )
                | (
                    {}
                    if self.decoys is None
                    else {
                        f"decoy_{name}": np.load(
                            self.decoys / f"{name}.npy", mmap_mode="r"
                        )
                        for name in ("slots", "fingerprints")
                    }
                )
                | (
                    {}
                    if self.topology is None
                    else {
                        f"topology_{name}": np.load(
                            self.topology / f"{name}.npy", mmap_mode="r"
                        )
                        for name in ("rings", "counts", "pathway")
                    }
                )
                for folder, fingerprints in self.sources
            ]
        batch = self.batches[index]
        owners = None
        if batch.ndim == 2:
            batch, owners = batch
        order = np.argsort(batch, kind="stable")
        chosen = batch[order]
        cuts = np.searchsorted(chosen, self.bounds)
        parts = [
            (arrays, structures, chosen[start:stop] - low)
            for arrays, structures, start, stop, low in zip(
                self.arrays, self.structures, cuts[:-1], cuts[1:], self.bounds[:-1]
            )
        ]
        found = {
            "forms": np.concatenate([a["tokens"][p] for a, _, p in parts]),
            "intensities": np.concatenate(
                [a["intensities"][p] for a, _, p in parts]
            ).astype(np.float32),
            "adducts": np.concatenate([a["adducts"][p] for a, _, p in parts]).astype(
                np.int64
            ),
            "targets": np.concatenate([a["fingerprints"][s[p]] for a, s, p in parts]),
        }
        if self.radii is not None:
            found["radii"] = np.concatenate([a["radii"][s[p]] for a, s, p in parts])
        if self.topology is not None:
            for name in ("rings", "counts", "pathway"):
                found[name] = np.concatenate(
                    [np.asarray(a[f"topology_{name}"][s[p]]) for a, s, p in parts]
                ).astype(np.int64 if name != "rings" else np.uint8)
        if self.decoys is not None:
            arrays = self.arrays[0]
            slots = np.asarray(arrays["decoy_slots"][self.structures[0][chosen]])
            valid = slots >= 0
            wanted = np.unique(slots[valid])
            packed = np.zeros(
                (*slots.shape, arrays["decoy_fingerprints"].shape[1]), np.uint8
            )
            packed[valid] = np.asarray(arrays["decoy_fingerprints"][wanted])[
                np.searchsorted(wanted, slots[valid])
            ]
            found["decoys"] = packed
            found["decoy_valid"] = valid
        if owners is not None:
            owners = owners[order]
            first = np.unique(owners, return_index=True)[1]
            found["targets"] = found["targets"][first]
            if self.radii is not None:
                found["radii"] = found["radii"][first]
            if self.topology is not None:
                for name in ("rings", "counts", "pathway"):
                    found[name] = found[name][first]
            if self.merge:
                found["forms"], found["intensities"] = merged(
                    found["forms"], found["intensities"], owners, len(first), self.merge
                )
                found["adducts"] = found["adducts"][first]
            else:
                found["owners"] = owners.astype(np.int64)
                found["shares"] = (1 / np.bincount(owners)[owners]).astype(np.float32)
        return {name: torch.from_numpy(value) for name, value in found.items()}


def unpacked(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=packed.device)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    return bits.flatten(1)[:, :FINAL_BITS].float()


def augment_intensities(intensities: torch.Tensor) -> torch.Tensor:
    fragments = intensities > 0
    fragments[:, 0] = False
    chosen = torch.rand(len(intensities), 1, device=intensities.device)
    chosen = fragments & (chosen < SPECTRUM_PROBABILITY)
    jitter = torch.exp(torch.randn_like(intensities) * INTENSITY_JITTER)
    values = torch.where(chosen, intensities * jitter, intensities)
    top = torch.where(fragments, values, 0.0).amax(dim=1, keepdim=True)
    values = torch.where(chosen, values / top.clamp_min(1e-8), values)
    dropped = chosen & (torch.rand_like(intensities) < PEAK_DROP)
    return torch.where(dropped, 0.0, values)


augmented = torch.compile(augment_intensities)


def cosine_distance(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1 - F.cosine_similarity(prediction, target, dim=-1, eps=1e-8)


def iterative_loss(outputs: list[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    return sum(
        cosine_distance(
            part.float(),
            target.view(len(target), -1, part.shape[-1]).amax(dim=1),
        ).mean()
        for part in outputs[:-1]
    )


@torch.compile
def fingerprint_loss(outputs: list[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    final = outputs[-1].float()
    intersection = (final * target).sum(dim=-1)
    union = (final + target - final * target).sum(dim=-1)
    tanimoto = 1 - intersection / union.clamp_min(1e-8)
    return (
        COSINE_WEIGHT * cosine_distance(final, target).mean()
        + TANIMOTO_WEIGHT * tanimoto.mean()
        + ITERATIVE_WEIGHT * iterative_loss(outputs, target)
    )


@torch.compile
def weighted_fingerprint_loss(
    outputs: list[torch.Tensor], target: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    final = outputs[-1].float()
    intersection = (weights * final * target).sum(dim=-1)
    union = (weights * (final + target - final * target)).sum(dim=-1)
    tanimoto = 1 - intersection / union.clamp_min(1e-8)
    norms = (weights * final.square()).sum(dim=-1).sqrt() * (
        (weights * target).sum(dim=-1).sqrt()
    )
    cosine = 1 - intersection / norms.clamp_min(1e-8)
    return (
        COSINE_WEIGHT * cosine.mean()
        + TANIMOTO_WEIGHT * tanimoto.mean()
        + ITERATIVE_WEIGHT * iterative_loss(outputs, target)
    )


@torch.compile
def isomer_loss(
    final: torch.Tensor,
    target: torch.Tensor,
    decoys: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    final = final.float()
    candidates = torch.cat([target.unsqueeze(1), decoys], dim=1)
    scores = F.cosine_similarity(final.unsqueeze(1), candidates, dim=-1, eps=1e-8)
    present = torch.cat([valid.new_ones(len(valid), 1), valid], dim=1)
    logits = (scores / ISOMER_TEMPERATURE).masked_fill(~present, float("-inf"))
    losses = logits.logsumexp(dim=-1) - logits[:, 0]
    used = valid.any(dim=-1).float()
    return (losses * used).sum() / used.sum().clamp_min(1)


@torch.compile
def rank_loss(final: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    scores = final.float().clamp_min(1e-6).log()
    true = (scores * target).sum(dim=-1) / target.sum(dim=-1).clamp_min(1)
    return (scores.logsumexp(dim=-1) - true).mean()


class TopologyHeads(nn.Module):
    def __init__(self, hidden: int, labels: int, counts: int, pathways: int):
        super().__init__()
        self.rings = nn.Linear(hidden, labels)
        self.counts = nn.Linear(hidden, counts)
        self.pathways = nn.Linear(hidden, pathways)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.rings(hidden), self.counts(hidden), self.pathways(hidden)


class TopologyMist(nn.Module):
    def __init__(self, mist: Mist, heads: TopologyHeads):
        super().__init__()
        self.mist = mist
        self.heads = heads

    def forward(self, forms, intensities, adducts):
        hidden = self.mist.encode(forms, intensities, adducts)[0]
        return self.mist.predicted(hidden), self.heads(hidden)


def topology_loss(heads: tuple[torch.Tensor, ...], batch: dict) -> tuple:
    rings, counts, pathways = (part.float() for part in heads)
    labels = unpacked(batch["rings"])[:, : rings.shape[1]]
    ring_loss = F.binary_cross_entropy_with_logits(rings, labels)
    known = batch["counts"][:, 0] >= 0
    count_loss = (
        F.poisson_nll_loss(
            counts[known], batch["counts"][known].float(), log_input=True
        )
        if known.any()
        else counts.sum() * 0
    )
    named = batch["pathway"] >= 0
    pathway_loss = (
        F.cross_entropy(pathways[named], batch["pathway"][named])
        if named.any()
        else pathways.sum() * 0
    )
    return ring_loss, count_loss, pathway_loss


class FinetuneModule(L.LightningModule):
    def __init__(self, cli: FinetuneCLI, steps: int):
        super().__init__()
        self.cli = cli
        self.steps = steps
        self.cooldown_state = None
        self.model = Mist.released(
            cli.released,
            torch.device("cpu"),
            cli.merged > 0,
            cli.merged_fragments,
            manifest_rule_version(cli.annotations),
        ).train()
        self.topology = None
        if cli.topology:
            report = json.loads((cli.topology_targets / "report.json").read_text())
            self.topology = TopologyMist(
                self.model,
                TopologyHeads(
                    self.model.settings["hidden"],
                    report["ring labels"],
                    len(report["counts"]),
                    len(report["pathways"]),
                ),
            )
            self.topology.compile()
        else:
            self.model.compile()
        self.started = None
        if cli.radius_weight:
            self.register_buffer(
                "radius_shares",
                torch.from_numpy(np.load(cli.radii / "shares.npy")),
                persistent=False,
            )

    def training_step(self, batch: dict, index: int) -> torch.Tensor:
        inputs = (batch["forms"], augmented(batch["intensities"]), batch["adducts"])
        heads = None
        if self.topology is not None:
            outputs, heads = self.topology(*inputs)
        else:
            outputs = self.model(*inputs)
        targets = unpacked(batch["targets"])
        if "owners" in batch:
            outputs = [
                part.new_zeros(
                    len(targets), part.shape[-1], dtype=torch.float32
                ).index_add_(
                    0, batch["owners"], part.float() * batch["shares"].unsqueeze(-1)
                )
                for part in outputs
            ]
        if self.cli.radius_weight:
            inner = unpacked(batch["radii"])
            weights = 1 + self.cli.radius_weight * (
                inner + (1 - targets) * self.radius_shares
            )
            loss = weighted_fingerprint_loss(outputs, targets, weights)
        else:
            loss = fingerprint_loss(outputs, targets)
        if self.cli.rank_weight:
            ranking = rank_loss(outputs[-1], targets)
            self.log("train/rank", ranking, batch_size=len(batch["forms"]))
            loss = loss + self.cli.rank_weight * ranking
        if self.cli.isomer_weight:
            decoys = unpacked(batch["decoys"].flatten(0, 1)).view(
                *batch["decoys"].shape[:2], -1
            )
            isomer = isomer_loss(outputs[-1], targets, decoys, batch["decoy_valid"])
            self.log("train/isomer", isomer, batch_size=len(batch["forms"]))
            loss = loss + self.cli.isomer_weight * isomer
        if heads is not None:
            terms = topology_loss(heads, batch)
            for name, term in zip(("rings", "counts", "pathway"), terms, strict=True):
                self.log(f"train/{name}", term, batch_size=len(batch["forms"]))
            loss = loss + self.cli.topology * sum(terms)
        self.log("train/loss", loss, batch_size=len(batch["forms"]))
        return loss

    def on_train_start(self) -> None:
        self.started = time.time()

    def on_train_end(self) -> None:
        elapsed = time.time() - self.started
        steps = self.trainer.global_step
        (self.cli.output / "timing.json").write_text(
            json.dumps(
                {
                    "steps": steps,
                    "seconds": round(elapsed, 2),
                    "seconds_per_step": elapsed / max(steps, 1),
                    "spectra_per_second": steps * self.cli.batch_size / elapsed,
                },
                indent=2,
            )
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        if self.topology is None:
            return list(self.model.parameters())
        return [*self.model.parameters(), *self.topology.heads.parameters()]

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ) -> None:
        torch.nn.utils.clip_grad_norm_(self.trainable_parameters(), GRADIENT_CLIP)

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        trained = checkpoint["mist"]["settings"].get("annotation_rule_version", 1)
        if trained != self.model.settings["annotation_rule_version"]:
            raise ValueError(
                f"checkpoint was trained on annotation rule {trained}, this run "
                f"on rule {self.model.settings['annotation_rule_version']}"
            )

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["mist"] = self.model.checkpoint()
        if self.topology is not None:
            checkpoint["topology"] = self.topology.heads.state_dict()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.trainable_parameters(),
            lr=self.cli.learning_rate,
            weight_decay=self.cli.weight_decay,
            fused=self.device.type == "cuda",
        )
        if self.cooldown_state is not None:
            resumed_optimizer(optimizer, self.cooldown_state)
            scheduler = linear_decay(optimizer, self.steps)
        else:
            scheduler = constant_schedule(optimizer, self.cli.warmup)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def validate_manifest_fold(directory: Path, fold: int) -> None:
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        built_fold = manifest.get("settings", {}).get("fold", 0)
        if built_fold != fold:
            raise ValueError(
                f"{directory} was built for fold {built_fold}, not fold {fold}"
            )


def validate_simulated(
    directory: Path, held_roles: pl.DataFrame, fold: int
) -> pl.DataFrame:
    validate_manifest_fold(directory, fold)
    if manifest_rule_version(directory) != RULE_VERSIONS["mist-annotations"]:
        raise ValueError(f"{directory} was built under another annotation rule")
    schema = pl.read_parquet_schema(directory / "rows.parquet")
    if "metric_key" not in schema:
        raise ValueError(
            f"{directory / 'rows.parquet'} is missing metric_key for fold {fold} validation"
        )
    simulated = pl.read_parquet(
        directory / "rows.parquet", columns=["structure", "metric_key"]
    )
    held_keys = held_roles["metric_key"].unique()
    sim_overlap = simulated.filter(
        pl.col("metric_key").is_in(held_keys.implode())
    ).height
    if sim_overlap:
        raise ValueError(
            f"{directory} overlaps fold {fold} hold-out on {sim_overlap} rows"
        )
    return simulated


def run(cli: FinetuneCLI) -> None:
    configure_process(cli.threads)
    L.seed_everything(cli.seed, workers=True)
    config = load_config(cli.config)
    validate_manifest_fold(cli.annotations, cli.fold)
    require_inputs(cli.annotations, config.roles_dir, config.multiplex_dir)
    rows = pl.read_parquet(cli.annotations / "rows.parquet")
    real_rows = rows.height
    held_roles = fold_roles(config, cli.fold).filter(
        pl.col("source") == LABELLED_SOURCE, pl.col("role") == HOLD_OUT_ROLE
    )
    held = held_roles["structure"]
    overlap = rows.filter(
        pl.col("structure").is_in(held.cast(rows["structure"].dtype).implode())
    ).height
    if overlap:
        raise ValueError(
            f"{cli.annotations} overlaps fold {cli.fold} hold-out on {overlap} rows"
        )
    simulated = (
        validate_simulated(cli.simulated, held_roles, cli.fold)
        if cli.simulated is not None
        else None
    )
    np_ids = natural_product_structures(config).cast(rows["structure"].dtype).implode()
    rows = rows.with_columns(is_np=pl.col("structure").is_in(np_ids))
    sources = [(cli.annotations, cli.annotations / FINGERPRINTS)]
    simulated_size = round(cli.batch_size * cli.simulated_share) if cli.simulated else 0
    if (simulated_size or cli.merged) and cli.pooled:
        raise ValueError("--pooled does not mix with --simulated or --merged")
    if simulated_size and cli.merged:
        raise ValueError("--merged does not mix with --simulated")
    if cli.topology and (simulated_size or cli.pooled or cli.topology_targets is None):
        raise ValueError(
            "--topology needs --topology-targets and real, unpooled batches"
        )
    if cli.radius_weight and (simulated_size or cli.radii is None):
        raise ValueError("--radius-weight needs --radii and no --simulated")
    if cli.isomer_weight and (
        simulated_size or cli.pooled or cli.merged or cli.decoys is None
    ):
        raise ValueError("--isomer-weight needs --decoys, per-spectrum real batches")
    real_size = cli.batch_size - simulated_size
    cooling = cli.cooldown_from is not None
    seed = cli.seed + COOLDOWN_SEED if cooling else cli.seed
    batches = pass_batches(rows, cli, seed, real_size)
    per_pass = len(batches)
    steps = (
        cooldown_steps(per_pass, cli.cooldown_fraction)
        if cooling
        else cli.epochs * per_pass
    )
    draw = 1
    while len(batches) < steps:
        batches.extend(pass_batches(rows, cli, seed + draw, real_size))
        draw += 1
    batches = batches[:steps]
    simulated_stats = {}
    if simulated_size:
        draws = real_rows + simulated_draws(
            simulated.height, steps, simulated_size, seed + draw
        )
        batches = [np.concatenate(pair) for pair in zip(batches, draws)]
        sources.append((cli.simulated, cli.simulated / FINGERPRINTS))
        simulated_stats = {
            "simulated_rows": simulated.height,
            "simulated_structures": simulated["structure"].n_unique(),
            "simulated_per_batch": simulated_size,
            "simulated_passes": round(steps * simulated_size / simulated.height, 3),
        }
    cli.output.mkdir(parents=True, exist_ok=True)
    first = weighted_capped(rows, cli, cli.seed)
    stats = {
        "fold": cli.fold,
        "held_out_overlap": overlap,
        "training_rows": rows.height,
        "training_structures": rows["structure"].n_unique(),
        "capped_rows_per_pass": first.height,
        **effective_shares(first, cli),
        "batches_per_pass": per_pass,
        "steps": steps,
        "passes": cli.epochs,
        "cooldown_from": None if cli.cooldown_from is None else str(cli.cooldown_from),
        "real_per_batch": real_size,
        **simulated_stats,
        "capped_rows_per_adduct": {
            ADDUCTS[adduct]: count
            for adduct, count in first.group_by("adduct_id")
            .len()
            .sort("len", descending=True)
            .iter_rows()
        },
        "capped_rows_enveda_180": first.filter(
            pl.col("ingest_lib") == "enveda-180"
        ).height,
        "settings": cli.model_dump(mode="json"),
    }
    (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
    print(
        json.dumps(
            {key: value for key, value in stats.items() if key != "settings"}, indent=2
        ),
        flush=True,
    )
    module = FinetuneModule(cli, steps)
    if cooling:
        module.cooldown_state, _ = cooldown_start(module, cli.cooldown_from)
    dataset = AnnotatedBatches(
        batches,
        sources,
        cli.merged_fragments if cli.merged else 0,
        cli.radii if cli.radius_weight else None,
        cli.decoys if cli.isomer_weight else None,
        cli.topology_targets if cli.topology else None,
    )
    loader = DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=cli.workers,
        persistent_workers=cli.workers > 0,
        prefetch_factor=4 if cli.workers else None,
        pin_memory=cli.device == "gpu",
    )
    checkpoints = ModelCheckpoint(
        dirpath=cli.output / "checkpoints",
        filename="step-{step}",
        every_n_train_steps=per_pass * cli.checkpoint_epochs,
        save_top_k=-1,
        save_last="link",
        auto_insert_metric_name=False,
    )
    trainer = L.Trainer(
        accelerator=cli.device,
        devices=1,
        precision=cli.precision,
        max_steps=steps,
        max_epochs=1,
        logger=CSVLogger(cli.output, name="metrics", version=""),
        callbacks=[checkpoints, LearningRateMonitor("step")],
        log_every_n_steps=100,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
    )
    trainer.fit(module, loader)
    trainer.save_checkpoint(
        cli.output / "checkpoints" / "final.ckpt", weights_only=True
    )


if __name__ == "__main__":
    CliApp.run(FinetuneCLI)
