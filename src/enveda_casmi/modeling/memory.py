import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.chemistry import FORMULA_ELEMENTS
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    FINGERPRINTS,
    FORMULAS,
    MoleculeDataset,
    batch_to,
    spectrum_tensors,
)
from enveda_casmi.modeling.search import top_scores

NEIGHBOURS = 32
SHARPNESS = 40.0
SEARCH_CHUNK = 1024
FETCHED = 256
EXCLUDED_SCORE = -2.0
PACKED_BITS = 8
MARGINAL_STRIDE = 5
REFRESH_BATCH = 2048
REFRESH_WORKERS = 6
REFRESH_PREFETCH = 4
TARGET_TEMPERATURE = 0.05
MASKED_LOGIT = -1e4
STRUCTURE_BUFFERS = (
    "memory.embeddings",
    "memory.fingerprints",
    "memory.formulas",
    "memory.owners",
)


def without_structures(state: dict) -> dict:
    return {
        key: value
        for key, value in state.items()
        if not key.endswith(STRUCTURE_BUFFERS)
    }


class EmbeddingMemory(nn.Module):
    def __init__(self, config: ExperimentConfig):
        super().__init__()
        dim = config.model.dim
        self.bits = config.fingerprint.bits
        rows = config.model.memory_rows
        structures = config.model.memory_structures
        self.average = None
        self.register_buffer("embeddings", torch.zeros(rows, dim).bfloat16())
        self.register_buffer("owners", torch.full((rows,), -1, dtype=torch.int32))
        self.register_buffer(
            "fingerprints",
            torch.zeros(structures, self.bits // PACKED_BITS, dtype=torch.uint8),
        )
        self.register_buffer(
            "formulas",
            torch.zeros(structures, len(FORMULA_ELEMENTS), dtype=torch.int16),
        )
        self.register_buffer(
            "shifts",
            torch.arange(PACKED_BITS - 1, -1, -1, dtype=torch.uint8),
            persistent=False,
        )
        self.register_buffer(
            "side_fingerprints",
            torch.zeros(0, self.bits // PACKED_BITS, dtype=torch.uint8),
            persistent=False,
        )

    def reset(self) -> None:
        self.embeddings.zero_()
        self.owners.fill_(-1)

    def load_structures(self, directory: Path) -> None:
        self.fingerprints.copy_(torch.from_numpy(np.load(directory / FINGERPRINTS)))
        formulas = np.load(directory / FORMULAS).astype(np.int16)
        self.formulas.copy_(torch.from_numpy(formulas))
        self.average = None
        self.average = self.marginal()

    def unpack(self, structures: torch.Tensor) -> torch.Tensor:
        packed = self.fingerprints[structures].unsqueeze(-1)
        bits = (packed >> self.shifts) & 1
        return bits.flatten(-2)[..., : self.bits].float()

    @torch.compiler.disable
    @torch.no_grad()
    def search(
        self, queries: torch.Tensor, structures: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        found = []
        scores = []
        fetched = []
        fetched_owners = []
        for start in range(0, len(queries), SEARCH_CHUNK):
            part = queries[start : start + SEARCH_CHUNK].to(self.embeddings.dtype)
            values, slots = top_scores(part, self.embeddings, FETCHED)
            values = values.float()
            owners = self.owners[slots].long()
            own = structures[start : start + SEARCH_CHUNK].unsqueeze(1)
            earlier = torch.ones(
                FETCHED, FETCHED, dtype=torch.bool, device=owners.device
            ).tril(-1)
            repeated = ((owners.unsqueeze(2) == owners.unsqueeze(1)) & earlier).any(2)
            excluded = (owners == own) | (owners < 0) | repeated
            values = values.masked_fill(excluded, EXCLUDED_SCORE)
            fetched.append(slots)
            fetched_owners.append(owners.masked_fill(excluded, -1))
            order = values.argsort(dim=1, descending=True)[:, :NEIGHBOURS]
            kept = values.gather(1, order)
            found.append(
                owners.gather(1, order).masked_fill(kept == EXCLUDED_SCORE, -1)
            )
            scores.append(kept)
        return (
            torch.cat(found),
            torch.cat(scores),
            torch.cat(fetched),
            torch.cat(fetched_owners),
        )

    def scores(self, queries: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        keys = self.embeddings[slots].float()
        return (keys * queries.float().unsqueeze(1)).sum(dim=-1)

    def load_side(self, directory: Path, spare_row: int) -> None:
        self.side_fingerprints = torch.from_numpy(np.load(directory / FINGERPRINTS)).to(
            self.fingerprints.device
        )
        if int(self.owners[spare_row]) >= 0:
            raise ValueError(
                f"spare row {spare_row} has an owner: side rows write it back, so it must "
                "be a hold-out spectrum that no training batch or bank refresh writes"
            )
        self.spare_row = spare_row

    def truth_fingerprints(self, structures: torch.Tensor) -> torch.Tensor:
        structures = structures.clamp(min=0)
        if not len(self.side_fingerprints):
            return self.fingerprints[structures]
        count = len(self.fingerprints)
        inside = (structures < count).unsqueeze(-1)
        return torch.where(
            inside,
            self.fingerprints[structures.clamp(max=count - 1)],
            self.side_fingerprints[(structures - count).clamp(min=0)],
        )

    def tanimoto(self, structures: torch.Tensor, owners: torch.Tensor) -> torch.Tensor:
        truth = self.truth_fingerprints(structures).view(torch.int32).unsqueeze(1)
        others = self.fingerprints[owners.clamp(min=0)].view(torch.int32)
        shared = popcount(truth & others).sum(dim=-1)
        either = popcount(truth | others).sum(dim=-1)
        return shared.float() / either.clamp(min=1).float()

    def retrieval_loss(
        self,
        queries: torch.Tensor,
        slots: torch.Tensor,
        owners: torch.Tensor,
        structures: torch.Tensor,
        certain: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid = owners >= 0
        with torch.no_grad():
            similarity = self.tanimoto(structures, owners)
            targets = (similarity / TARGET_TEMPERATURE).masked_fill(
                ~valid, MASKED_LOGIT
            )
            targets = targets.softmax(dim=1)
        logits = (self.scores(queries, slots) * SHARPNESS).masked_fill(
            ~valid, MASKED_LOGIT
        )
        log_probabilities = logits.log_softmax(dim=1).masked_fill(~valid, 0.0)
        anchors = valid.any(dim=1).float()
        if certain is not None:
            anchors = anchors * certain.float()
        losses = -(targets * log_probabilities).sum(dim=1)
        return (losses * anchors).sum() / anchors.sum().clamp(min=1)

    def spectrum_prior(
        self, found: torch.Tensor, scores: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        weights = (scores * SHARPNESS).exp().masked_fill(found < 0, 0.0)
        totals = weights.sum(dim=1, keepdim=True)
        empty = totals.squeeze(1) == 0
        weights = weights / totals.masked_fill(empty.unsqueeze(1), 1.0)
        bits = self.unpack(found.clamp(min=0))
        spectra = (weights.unsqueeze(-1) * bits).sum(dim=1)
        spectra = torch.where(
            empty.unsqueeze(1), self.marginal().to(spectra.dtype), spectra
        )
        cos_max = scores[:, 0].masked_fill(empty, 0.0)
        return spectra, cos_max, empty

    def prior(
        self,
        found: torch.Tensor,
        scores: torch.Tensor,
        owners: torch.Tensor,
        molecules: int,
    ) -> torch.Tensor:
        spectra, _, _ = self.spectrum_prior(found, scores)
        total = spectra.new_zeros(molecules, self.bits).index_add(0, owners, spectra)
        ones = spectra.new_ones(len(owners))
        sizes = spectra.new_zeros(molecules).index_add(0, owners, ones)
        return total / sizes.unsqueeze(1)

    def marginal(self) -> torch.Tensor:
        if self.average is None or self.average.device != self.fingerprints.device:
            sample = torch.arange(
                0,
                len(self.fingerprints),
                MARGINAL_STRIDE,
                device=self.fingerprints.device,
            )
            self.average = self.unpack(sample).mean(dim=0)
        return self.average

    @torch.compiler.disable
    def formula_votes(
        self,
        found: torch.Tensor,
        scores: torch.Tensor,
        owners: torch.Tensor,
        molecules: int,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        kept = found >= 0
        strengths = ((scores * SHARPNESS).exp() * kept).cpu().numpy()
        formulas = self.formulas[found.clamp(min=0)].cpu().numpy()
        kept = kept.cpu().numpy()
        owners = owners.cpu().numpy()
        votes = []
        for molecule in range(molecules):
            chosen = (owners == molecule)[:, None] & kept
            weights = strengths[chosen]
            total = max(weights.sum(), np.float32(1e-9))
            votes.append((formulas[chosen], weights / total))
        return votes

    @torch.compiler.disable
    @torch.no_grad()
    def update(
        self, rows: torch.Tensor, queries: torch.Tensor, structures: torch.Tensor
    ) -> None:
        if len(self.side_fingerprints):
            outside = rows >= len(self.embeddings)
            rows = rows.masked_fill(outside, self.spare_row)
            queries = torch.where(
                outside[:, None], self.embeddings[rows].to(queries.dtype), queries
            )
            structures = torch.where(
                outside, self.owners[rows].to(structures.dtype), structures
            )
        self.embeddings[rows] = queries.to(self.embeddings.dtype)
        self.owners[rows] = structures.to(self.owners.dtype)

    def encode(self, embeddings: torch.Tensor) -> torch.Tensor:
        return F.normalize(embeddings.float(), dim=-1)


def popcount(values: torch.Tensor) -> torch.Tensor:
    values = values - ((values >> 1) & 0x55555555)
    values = (values & 0x33333333) + ((values >> 2) & 0x33333333)
    values = (values + (values >> 4)) & 0x0F0F0F0F
    return (values * 0x01010101) >> 24


class RefreshBatches(torch.utils.data.Dataset):
    def __init__(self, dataset: MoleculeDataset):
        self.dataset = dataset
        self.owners = np.repeat(dataset.group_structures, np.diff(dataset.offsets))

    def __len__(self) -> int:
        return math.ceil(len(self.dataset.positions) / REFRESH_BATCH)

    def __getitem__(self, index: int) -> dict:
        start = index * REFRESH_BATCH
        spectra = self.dataset.positions[start : start + REFRESH_BATCH]
        rows = self.dataset.row_positions[spectra]
        batch = spectrum_tensors(self.dataset.arrays, spectra, rows)
        batch["rows"] = torch.from_numpy(rows.astype(np.int64))
        batch["structures"] = torch.from_numpy(
            self.owners[start : start + REFRESH_BATCH].astype(np.int64)
        )
        return batch


@torch.inference_mode()
def refresh_memory(encoder: nn.Module, dataset: MoleculeDataset) -> None:
    device = encoder.memory.embeddings.device
    encoder.memory.reset()
    loader = torch.utils.data.DataLoader(
        RefreshBatches(dataset),
        batch_size=None,
        num_workers=REFRESH_WORKERS,
        pin_memory=device.type == "cuda",
        prefetch_factor=REFRESH_PREFETCH,
    )
    was_training = encoder.training
    encoder.eval()
    try:
        for batch in loader:
            batch = batch_to(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                _, _, _, precursor = encoder.backbone_tokens(batch)
                queries = encoder.memory.encode(precursor)
            encoder.memory.update(batch["rows"], queries, batch["structures"])
    finally:
        encoder.train(was_training)
