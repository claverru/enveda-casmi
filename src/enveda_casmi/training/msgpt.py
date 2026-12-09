import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset, Sampler

from enveda_casmi.modeling import msgpt
from enveda_casmi.training.runs import ClippedModule, step_schedule

PAD = 3
CLEAN_BATCHES = 0.15
DROP = (0.15, 0.65)
INJECT = (0.20, 0.80)
TRUE_WEIGHT = (0.15, 0.84, 0.75)
FALSE_WEIGHT = (0.15, 0.60, 2.2)
TAIL_WEIGHT = (0.02, 0.13, 2.0)
TAIL_MISSED = 0.4
TAIL_BITS = 128
BUCKET_BATCHES = 100
LORA_RANK = 16
LORA_ALPHA = 32.0
WARMUP_START = 0.01


def curved(shape: torch.Size, device: torch.device, curve: tuple) -> torch.Tensor:
    floor, span, power = curve
    return floor + span * torch.rand(shape, device=device) ** power


def encoder_like(fingerprints: torch.Tensor) -> torch.Tensor:
    shape, device = fingerprints.shape, fingerprints.device
    on = fingerprints > 0
    count = on.sum(dim=1, keepdim=True).float()
    severity = torch.rand(len(fingerprints), 1, device=device)
    drop = DROP[0] + (DROP[1] - DROP[0]) * severity
    inject = INJECT[0] + (INJECT[1] - INJECT[0]) * severity
    missed = on & (torch.rand(shape, device=device) < drop)
    false = ~on & (
        torch.rand(shape, device=device) < inject * count / (shape[1] - count)
    )
    tail = (missed & (torch.rand(shape, device=device) < TAIL_MISSED)) | (
        ~on & ~false & (torch.rand(shape, device=device) < TAIL_BITS / shape[1])
    )
    noised = torch.where(
        on & ~missed,
        curved(shape, device, TRUE_WEIGHT),
        torch.where(
            false,
            curved(shape, device, FALSE_WEIGHT),
            torch.where(tail, curved(shape, device, TAIL_WEIGHT), 0.0),
        ),
    )
    clean = torch.rand((), device=device) < CLEAN_BATCHES
    return torch.where(clean, fingerprints, noised)


class SafeDataset(Dataset):
    def __init__(self, folder: Path, start: int, end: int) -> None:
        self.tokens = np.load(folder / "tokens.npy", mmap_mode="r")
        self.token_offsets = np.load(folder / "token_offsets.npy")
        self.owners = np.load(folder / "owners.npy")
        self.bits = np.load(folder / "bits.npy", mmap_mode="r")
        self.bit_offsets = np.load(folder / "bit_offsets.npy")
        self.formulas = np.load(folder / "formulas.npy")
        values = folder / "values.npy"
        self.values = np.load(values, mmap_mode="r") if values.exists() else None
        self.start, self.end = start, end

    def __len__(self) -> int:
        return len(self.owners)

    def __getitem__(self, index: int) -> int:
        return index

    def lengths(self) -> np.ndarray:
        return np.diff(self.token_offsets)

    def collate(self, items: list[int]) -> dict:
        owners = self.owners[items]
        sizes = self.token_offsets[np.asarray(items) + 1] - self.token_offsets[items]
        tokens = np.full((len(items), int(sizes.max()) + 2), PAD, dtype=np.int64)
        tokens[:, 0] = self.start
        counts = self.bit_offsets[owners + 1] - self.bit_offsets[owners]
        bits = np.zeros((len(items), int(counts.max())), dtype=np.int64)
        values = np.zeros(bits.shape, dtype=np.float32)
        for row, (item, owner) in enumerate(zip(items, owners, strict=True)):
            first = self.token_offsets[item]
            tokens[row, 1 : sizes[row] + 1] = self.tokens[first : first + sizes[row]]
            tokens[row, sizes[row] + 1] = self.end
            first = self.bit_offsets[owner]
            bits[row, : counts[row]] = self.bits[first : first + counts[row]]
            values[row, : counts[row]] = (
                1.0 if self.values is None else self.values[first : first + counts[row]]
            )
        return {
            "tokens": torch.from_numpy(tokens),
            "bits": torch.from_numpy(bits),
            "values": torch.from_numpy(values),
            "formulas": torch.from_numpy(self.formulas[owners].astype(np.float32)),
        }


class LengthBatches(Sampler):
    def __init__(self, lengths: np.ndarray, batch: int, seed: int) -> None:
        self.lengths, self.batch, self.seed = lengths, batch, seed
        self.passes = 0

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch)

    def __iter__(self):
        random = np.random.default_rng([self.seed, self.passes])
        self.passes += 1
        order = random.permutation(len(self.lengths))
        span = self.batch * BUCKET_BATCHES
        batches = []
        for start in range(0, len(order), span):
            part = order[start : start + span]
            part = part[np.argsort(self.lengths[part], kind="stable")]
            batches += [
                part[first : first + self.batch].tolist()
                for first in range(0, len(part), self.batch)
            ]
        for place in random.permutation(len(batches)):
            yield batches[place]


def loader(dataset: SafeDataset, batch: int, seed: int, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_sampler=LengthBatches(dataset.lengths(), batch, seed),
        collate_fn=dataset.collate,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=True,
    )


class LoraLinear(nn.Module):
    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, LORA_RANK, bias=False)
        self.up = nn.Linear(LORA_RANK, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.base(values) + LORA_ALPHA / LORA_RANK * self.up(self.down(values))

    def merged(self) -> nn.Linear:
        update = LORA_ALPHA / LORA_RANK * self.up.weight @ self.down.weight
        self.base.weight.data += update.to(self.base.weight.dtype)
        return self.base


def conditioning_linears(model: msgpt.MsGpt) -> list[tuple[nn.Module, str]]:
    found = [(model, "context_proj"), (model.fp_encoder, "combine")]
    for layer in model.cross_attn_layers.values():
        found += [
            (layer.cross_attn, name)
            for name in ("q_proj", "k_proj", "v_proj", "out_proj")
        ]
        found += [(layer.ffn, "0"), (layer.ffn, "3")]
    return found


def add_lora(model: msgpt.MsGpt) -> int:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    linears = conditioning_linears(model)
    for parent, name in linears:
        setattr(parent, name, LoraLinear(getattr(parent, name)))
    return len(linears)


def merge_lora(model: msgpt.MsGpt) -> None:
    for parent, name in conditioning_linears(model):
        setattr(parent, name, getattr(parent, name).merged())


class Adaptation(ClippedModule):
    def __init__(
        self, model: msgpt.MsGpt, noise: bool, rate: float, warmup: int, steps: int
    ) -> None:
        super().__init__()
        self.model, self.noise = model, noise
        self.rate, self.warmup, self.steps = rate, warmup, steps

    def training_step(self, batch: dict, _: int) -> torch.Tensor:
        fingerprints = torch.zeros(
            (len(batch["bits"]), msgpt.FINGERPRINT_BITS), device=self.device
        ).scatter_add_(1, batch["bits"], batch["values"])
        if self.noise:
            fingerprints = encoder_like(fingerprints)
        bits, values, mask = msgpt.active_bits(fingerprints)
        tokens = batch["tokens"]
        logits = self.model(tokens[:, :-1], bits, values, mask, batch["formulas"])
        loss = functional.cross_entropy(
            logits.flatten(0, 1).float(), tokens[:, 1:].flatten(), ignore_index=PAD
        )
        self.log("train/loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self) -> dict:
        trained = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trained, lr=self.rate, weight_decay=0.01, fused=True
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: (
                min(1.0, WARMUP_START + (1 - WARMUP_START) * step / self.warmup)
                * max(0.0, 1 - step / self.steps)
            ),
        )
        return step_schedule(optimizer, scheduler)
