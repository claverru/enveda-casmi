import copy
import math
import multiprocessing
import queue
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from torch import nn
from tqdm import tqdm

from enveda_casmi.glacier.features import (
    DEGREES,
    ELEMENTS,
    MASSES,
    canonical_smiles,
    collate,
    featurize,
)
from enveda_casmi.glacier.graphormer import GraphormerGraphEncoder

HEADS = 8
COUNTS = 255
TREE_DEPTH = 3
SPARSE_PEAKS = 400
NEGATIVE = -1e9
MAX_PEAKS = 100
DECIMALS = 4
FLOOR = 1e-3
WORD_BITS = 56
BYTE_WEIGHTS = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8)
BYTE_SHIFTS = torch.tensor([48, 40, 32, 24, 16, 8, 0])
ON_DEVICE = {}
PREFETCH = 2
REPLICAS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class Embedder(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.int_to_feat_matrix = nn.Parameter(torch.zeros(COUNTS, width))
        self._extra_embeddings = nn.Parameter(torch.zeros(1, width))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        extra = values >= COUNTS
        indices = values.long().clamp(0, COUNTS - 1)
        found = torch.where(
            extra.unsqueeze(-1),
            self._extra_embeddings[0],
            F.embedding(indices, self.int_to_feat_matrix),
        )
        return found.reshape(*values.shape[:-1], -1)


class SlotDecoder(nn.Module):
    def __init__(self, hidden: int, slots: int, layers: int):
        super().__init__()
        self.slots = nn.Parameter(torch.zeros(slots, hidden))
        layer = nn.TransformerDecoderLayer(
            hidden, HEADS, dim_feedforward=hidden * 4, batch_first=True
        )
        self.decoder_layers = nn.ModuleList(copy.deepcopy(layer) for _ in range(layers))

    def forward(
        self,
        tokens,
        nodes,
        padding,
        amp_dtype: torch.dtype | None = torch.bfloat16,
    ) -> torch.Tensor:
        slots = self.slots.unsqueeze(0).expand(nodes.shape[0], -1, -1)
        memory = torch.cat([tokens, nodes], dim=1)
        with torch.autocast(
            "cuda", dtype=amp_dtype, enabled=nodes.is_cuda and amp_dtype is not None
        ):
            for layer in self.decoder_layers:
                slots = layer(tgt=slots, memory=memory, memory_key_padding_mask=padding)
        return slots.float()


def padded(
    values: torch.Tensor, lengths: torch.Tensor, fill, size: int
) -> torch.Tensor:
    device = values.device
    rows = torch.repeat_interleave(
        torch.arange(len(lengths), device=device), lengths, output_size=len(values)
    )
    starts = torch.cumsum(lengths, 0) - lengths
    columns = torch.arange(len(values), device=device) - starts[rows]
    found = values.new_full((len(lengths), size, *values.shape[1:]), fill)
    found[rows, columns] = values
    return found


def linsat_sum(logits: torch.Tensor, total: float, tau: float) -> torch.Tensor:
    rows, count = logits.shape
    if total > count:
        raise ValueError("fewer atoms than breakpoints")
    shift = 1e-7 if total == 0 or count == total else 0.0
    targets = torch.stack(
        [
            torch.full((), total + shift, device=logits.device),
            torch.full((), count - total + shift, device=logits.device),
        ]
    ).view(1, 2)
    log_targets = torch.log(targets / targets.sum(-1, keepdim=True))
    log_weights = torch.log(torch.ones(1, count, device=logits.device) / count)
    log_x = torch.cat(
        (
            torch.stack((logits / tau, torch.zeros_like(logits)), dim=1),
            torch.zeros(rows, 2, 1, device=logits.device),
        ),
        dim=2,
    )
    log_x = log_x - torch.logsumexp(log_x, 1, keepdim=True)
    log_nz = log_x[:, :, :count]
    log_sum = torch.logsumexp(
        log_nz[:, None, :, :] + log_weights[None, :, None, :], 3, keepdim=True
    )
    target = log_targets[None, :, :, None]
    settled = torch.all(torch.abs(log_sum - target) < 1e-3)
    corrected = (log_nz[:, None, :, :] - log_sum + target)[:, 0]
    corrected = corrected - torch.logsumexp(corrected, 1, keepdim=True)
    return torch.exp(torch.where(settled, log_x[:, 0, :count], corrected[:, 0]))


def reachability(adjacency, mask, num_nodes) -> torch.Tensor:
    size = adjacency.shape[1]
    reach = (adjacency > 0) & ~mask.unsqueeze(-1) & ~mask.unsqueeze(-2)
    exact = torch.float16 if adjacency.is_cuda else torch.float32
    for _ in range(math.ceil(math.log2(max(size, 2)))):
        flat = reach.to(exact)
        reach = reach | (torch.bmm(flat, flat) > 0)
    index = torch.arange(size, device=adjacency.device).unsqueeze(0)
    valid = index < num_nodes.unsqueeze(1)
    valid = valid.unsqueeze(-1) & valid.unsqueeze(-2)
    return reach & torch.repeat_interleave(
        valid, repeats=reach.shape[0] // valid.shape[0], dim=0
    )


def on_device(table: torch.Tensor, device: torch.device) -> torch.Tensor:
    key = (id(table), device)
    if key not in ON_DEVICE:
        ON_DEVICE[key] = table.to(device)
    return ON_DEVICE[key]


def row_keys(owners: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    count, size = rows.shape
    width = math.ceil(size / WORD_BITS)
    bits = F.pad(rows, (0, width * WORD_BITS - size)).view(count, -1, 8)
    bytes_ = (bits.to(torch.uint8) * on_device(BYTE_WEIGHTS, rows.device)).sum(
        -1, dtype=torch.uint8
    )
    words = (
        bytes_.view(count, width, WORD_BITS // 8).long()
        << on_device(BYTE_SHIFTS, rows.device)
    ).sum(-1)
    return torch.cat([owners[:, None], words], dim=1)


def _dedup_rows(
    owners: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if not len(rows):
        return owners, rows
    keys = row_keys(owners, rows)
    order = torch.arange(len(keys), device=rows.device)
    for column in reversed(range(keys.shape[1])):
        order = order[torch.sort(keys[order, column], stable=True).indices]
    keys = keys[order]
    keep = torch.ones(len(keys), dtype=torch.bool, device=rows.device)
    keep[1:] = (keys[1:] != keys[:-1]).any(dim=1)
    return owners[order][keep], rows[order][keep]


def patterns(mask, adjacency, num_nodes) -> tuple[torch.Tensor, torch.Tensor, int]:
    batch, slots, size = mask.shape
    device = mask.device
    owners_all = torch.arange(batch, device=device).repeat_interleave(slots)
    u_owners, u_mask = _dedup_rows(owners_all, mask.reshape(-1, size))
    reach = reachability(adjacency[u_owners], u_mask, num_nodes[u_owners])
    idx_ar = torch.arange(size, device=device)
    is_rep = reach.any(dim=-1) & (
        reach.to(torch.uint8).argmax(dim=-1) == idx_ar.unsqueeze(0)
    )
    r_b, r_idx = torch.nonzero(is_rep, as_tuple=True)
    owners, rows = _dedup_rows(u_owners[r_b], reach[r_b, r_idx])
    counts = torch.zeros(batch, dtype=torch.long, device=device).index_add_(
        0, owners, torch.ones_like(owners)
    )
    empty_b = torch.nonzero(counts == 0, as_tuple=False).squeeze(-1)
    if len(empty_b):
        lonely = torch.arange(size, device=device)[None, :] < num_nodes[empty_b, None]
        rows = torch.cat([rows, lonely])
        owners = torch.cat([owners, empty_b])
        counts = counts.clamp(min=1)
        order = torch.sort(owners, stable=True).indices
        rows = rows[order]
    _total, slots = torch.stack([counts.sum(), counts.max()]).tolist()
    return rows, counts, slots


class Glacier(nn.Module):
    def __init__(self, hyper: dict, shapes: dict):
        super().__init__()
        hidden = hyper["hidden_size"]
        self.hidden = hidden
        self.tau = hyper["linsat_tau"]
        self.broken = hyper["max_broken_bonds"]
        self.walk_steps = hyper["pe_embed_k"]
        self.max_hops = hyper["multi_hop_max_dist"]
        self.output_size = self.broken * 2 + 1
        for name in (
            "adduct_embedder",
            "collision_embedder_denominators",
            "collision_embed_merged",
            "instrument_embedder",
        ):
            self.register_buffer(name, torch.zeros(shapes[name]))
        self.root_module = GraphormerGraphEncoder(
            num_atom_features=shapes[
                "root_module.graph_node_feature.atom_encoder.weight"
            ][1],
            num_degree=DEGREES,
            num_edge_features=hyper["edge_feats"],
            num_spatial=1025,
            num_edge_dis=hyper["num_edge_dis"],
            multi_hop_max_dist=self.max_hops,
            num_encoder_layers=hyper["graphormer_layers"],
            embedding_dim=hidden,
            ffn_embedding_dim=4 * hidden,
            num_attention_heads=HEADS,
        )
        self.embedder = Embedder(shapes["embedder.int_to_feat_matrix"][1])
        formula = len(ELEMENTS) * shapes["embedder.int_to_feat_matrix"][1]
        self.formula_mapper = nn.Linear(formula + hidden, hidden)
        self.token_mapper = nn.Linear(hidden + 2 * formula + self.broken + 1, hidden)
        self.fragment_decoder = SlotDecoder(
            hidden, hyper["max_breakpoints"], hyper["frag_decoder_layers"]
        )
        self.frag_card_mapper = nn.Linear(hidden, TREE_DEPTH + 1)
        self.inten_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                hidden, HEADS, batch_first=True, dim_feedforward=hidden * 4
            ),
            hyper["inten_decoder_layers"],
        )
        self.inten_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                hidden, HEADS, batch_first=True, dim_feedforward=hidden * 4
            ),
            hyper["inten_encoder_layers"],
        )
        self.output_map = nn.Linear(hidden, self.output_size * 2)

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "Glacier":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        state = saved["state_dict"]
        model = cls(
            saved["hyper_parameters"],
            {name: tuple(value.shape) for name, value in state.items()},
        )
        model.load_state_dict(state)
        return model.to(device).eval().requires_grad_(False)

    def embedding(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        graph = dict(batch["graphormer_input"])
        nodes = graph["x"].shape[1]
        size = graph["x"].shape[0]
        energies = batch["collision_engs"].unsqueeze(1)
        collision = torch.cat(
            (
                torch.sin(energies / self.collision_embedder_denominators.unsqueeze(0)),
                torch.cos(energies / self.collision_embedder_denominators.unsqueeze(0)),
            ),
            dim=1,
        )
        collision = torch.where(
            torch.isnan(collision), self.collision_embed_merged.unsqueeze(0), collision
        )
        extra = torch.cat(
            (
                self.adduct_embedder[
                    torch.zeros(size, dtype=torch.long, device=collision.device)
                ],
                collision,
                self.instrument_embedder[batch["instruments"]],
            ),
            dim=-1,
        )
        graph["x"] = torch.cat(
            [graph["x"], extra.unsqueeze(1).expand(size, nodes, -1)], dim=-1
        )
        states = self.root_module(graph)
        return states[0].unsqueeze(1), states[1:].transpose(0, 1)

    def breakpoints(
        self,
        root,
        nodes,
        batch,
        amp_dtype: torch.dtype | None = torch.bfloat16,
    ) -> torch.Tensor:
        size, count, _ = nodes.shape
        num_atoms = batch["num_atoms"]
        node_mask = torch.arange(count, device=nodes.device).unsqueeze(
            0
        ) >= num_atoms.unsqueeze(1)
        padding = F.pad(node_mask, (1, 0, 0, 0), value=0).bool()
        root = self.formula_mapper(
            torch.cat(
                (root, self.embedder(batch["root_form_vecs"])[:, None, :]), dim=-1
            )
        )
        slots = self.fragment_decoder(root, nodes, padding, amp_dtype=amp_dtype)
        cards = self.frag_card_mapper(slots)
        logits = torch.einsum("bij,bkj->bik", slots, nodes)
        logits = logits.masked_fill(node_mask.unsqueeze(1), NEGATIVE)
        flat = logits.reshape(-1, count)
        chosen = torch.argmax(cards, dim=-1)
        wanted = chosen.reshape(-1)
        values = torch.zeros_like(flat)
        for k in (1, 2, 3):
            sel = wanted == k
            if sel.any():
                values[sel] = linsat_sum(flat[sel], float(k), self.tau)
        top = min(TREE_DEPTH, count)
        _, indices = torch.topk(values, k=top, dim=-1)
        valid = torch.arange(top, device=values.device).unsqueeze(0) < wanted.unsqueeze(
            1
        )
        found = torch.zeros_like(values, dtype=torch.bool)
        found.scatter_(1, indices, valid)
        return found.view(size, -1, count)

    def intensities(
        self, root, nodes, fragments, counts, slots, batch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        size = root.shape[0]
        device = fragments.device
        num_atoms = batch["num_atoms"]
        atom_forms = padded(batch["atom_form_vecs"], num_atoms, 0, nodes.shape[1])
        total = len(fragments)
        owners = torch.arange(size, device=device).repeat_interleave(
            counts, output_size=total
        )
        frag_hs = (fragments.float() * batch["atom_hs"][owners].float()).sum(dim=1)
        max_remove = torch.clamp(frag_hs, max=self.broken)
        max_add = torch.clamp(
            batch["total_hs"][owners].float() - frag_hs, max=self.broken
        )
        boundary = fragments.unsqueeze(-1) & (~fragments).unsqueeze(-2)
        broken = (batch["adj_matrices"][owners] * boundary.float()).sum(dim=(1, 2))
        broken = padded(broken, counts, 0, slots)
        max_add = padded(max_add, counts, 0, slots)
        max_remove = padded(max_remove, counts, 0, slots)
        forms = (
            torch.repeat_interleave(atom_forms, counts, dim=0, output_size=total)
            * fragments.unsqueeze(-1).float()
        ).sum(dim=1)
        forms = padded(forms, counts, 0, slots)
        diffs = batch["root_form_vecs"][:, None, :] - forms
        tokens = self.token_mapper(
            torch.cat(
                [
                    root.expand(size, slots, self.hidden),
                    self.embedder(forms),
                    self.embedder(diffs),
                    F.one_hot(
                        torch.clamp(broken, max=self.broken).long(),
                        num_classes=self.broken + 1,
                    ).float(),
                ],
                dim=-1,
            )
        )
        frag_mask = torch.arange(slots, device=device).unsqueeze(0) >= counts.unsqueeze(
            -1
        )
        memory_mask = torch.repeat_interleave(
            padded(fragments, counts, True, slots), HEADS, dim=0
        )
        hidden = self.inten_decoder(
            tgt=tokens,
            memory=nodes,
            memory_mask=~memory_mask,
            tgt_key_padding_mask=frag_mask,
        )
        hidden = self.inten_encoder(hidden, src_key_padding_mask=frag_mask)
        shifts = (
            torch.arange(-self.broken, self.broken + 1, device=device) * MASSES["H"]
        )
        net = padded(
            (batch["masses"][owners] * fragments.float()).sum(dim=-1), counts, 0, slots
        )
        masses = (
            net[:, :, None, None]
            + shifts[None, None, None, :]
            + batch["adduct_mass_shifts"][:, None, :, None]
        )
        physical = masses > 0
        masses = torch.where(physical, masses, torch.zeros_like(masses))
        centre = (self.output_size - 1) / 2
        positions = torch.arange(self.output_size, device=device)[None, None, :]
        valid = (positions <= (max_add + centre)[:, :, None]) & (
            positions >= (-max_remove + centre)[:, :, None]
        )
        valid = (valid & ~frag_mask[:, :, None]).unsqueeze(-2)
        valid = valid.expand(size, slots, 2, self.output_size) & physical
        valid = valid.reshape(size, slots, -1)
        values = torch.sigmoid(self.output_map(hidden)).masked_fill(~valid, 0)
        return masses.reshape(size, -1), values.reshape(size, -1)

    @torch.inference_mode()
    def predict_tensors(
        self,
        batch: dict,
        peaks: int = SPARSE_PEAKS,
        amp_dtype: torch.dtype | None = torch.bfloat16,
        slot_amp_dtype: torch.dtype | None = torch.bfloat16,
        emb_amp_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(
            "cuda",
            dtype=emb_amp_dtype,
            enabled=batch["num_atoms"].is_cuda and emb_amp_dtype is not None,
        ):
            root, nodes = self.embedding(batch)
        if emb_amp_dtype is not None:
            root, nodes = root.float(), nodes.float()
        breakpoints = self.breakpoints(root, nodes, batch, amp_dtype=slot_amp_dtype)
        fragments, counts, slots = patterns(
            breakpoints, batch["adj_matrices"], batch["num_atoms"]
        )
        with torch.autocast(
            "cuda", dtype=amp_dtype, enabled=root.is_cuda and amp_dtype is not None
        ):
            masses, values = self.intensities(
                root, nodes, fragments, counts, slots, batch
            )
        values = values.float()
        rows = counts * 2 * self.output_size
        valid = torch.arange(values.shape[1], device=values.device).unsqueeze(
            0
        ) < rows.unsqueeze(1)
        top = min(peaks, values.shape[1])
        heights, indices = torch.topk(
            values.masked_fill(~valid, float("-inf")), k=top, dim=1
        )
        heights = torch.where(
            torch.isfinite(heights), heights, torch.zeros_like(heights)
        )
        return packed_rows(
            torch.gather(masses, 1, indices), heights, torch.clamp(rows, max=top)
        )

    @torch.inference_mode()
    def predict(
        self,
        batch: dict,
        peaks: int = SPARSE_PEAKS,
        amp_dtype: torch.dtype | None = torch.bfloat16,
    ) -> tuple[np.ndarray, ...]:
        mzs, values = self.predict_tensors(batch, peaks, amp_dtype)
        return mzs.cpu().numpy(), values.cpu().numpy()


def batch_to(batch: dict, device: torch.device) -> dict:
    moved = {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }
    moved["graphormer_input"] = {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch["graphormer_input"].items()
    }
    return moved


def packed(masses: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mzs = np.zeros(MAX_PEAKS, dtype=np.float32)
    values = np.zeros(MAX_PEAKS, dtype=np.float32)
    physical = masses > 0
    masses, heights = masses[physical], heights[physical]
    keys, inverse = np.unique(np.round(masses, DECIMALS), return_inverse=True)
    summed = np.bincount(inverse, weights=np.clip(heights, 0, None))
    if not len(keys) or summed.max() <= 0:
        return mzs, values
    summed = summed / summed.max()
    order = np.argsort(-summed)[:MAX_PEAKS]
    order = order[summed[order] >= FLOOR]
    mzs[: len(order)] = keys[order]
    values[: len(order)] = summed[order]
    return mzs, values


def packed_rows(
    masses: torch.Tensor, heights: torch.Tensor, counts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    width = masses.shape[1]
    valid = (torch.arange(width, device=masses.device)[None, :] < counts[:, None]) & (
        masses > 0
    )
    keys = torch.where(
        valid, torch.round(masses, decimals=DECIMALS), torch.full_like(masses, math.inf)
    )
    keys, order = torch.sort(keys, dim=1)
    weights = torch.gather(
        torch.where(valid, heights.clamp(min=0), 0).double(), 1, order
    )
    fresh = torch.ones_like(keys, dtype=torch.bool)
    fresh[:, 1:] = keys[:, 1:] != keys[:, :-1]
    slot = torch.cumsum(fresh, dim=1) - 1
    summed = torch.zeros_like(weights).scatter_add_(1, slot, weights)
    unique = torch.full_like(keys, math.inf).scatter_(1, slot, keys)
    top = summed.max(dim=1, keepdim=True).values
    scaled = summed / torch.where(top > 0, top, 1.0)
    found = min(MAX_PEAKS, width)
    values, picks = torch.topk(scaled, k=found, dim=1)
    kept = (values >= FLOOR) & (top > 0)
    mzs = torch.where(kept, torch.gather(unique, 1, picks), 0).float()
    values = torch.where(kept, values, 0).float()
    return (
        F.pad(mzs, (0, MAX_PEAKS - found)),
        F.pad(values, (0, MAX_PEAKS - found)),
    )


def single_thread(*_) -> None:
    torch.set_num_threads(1)


def safe_features(smiles: str, walk_steps: int, max_hops: int) -> dict | None:
    if canonical_smiles(smiles) is None:
        return None
    try:
        return featurize(smiles, walk_steps, max_hops)
    except (ValueError, RuntimeError, KeyError, IndexError):
        return None


def heavy_atoms(smiles: str) -> int:
    molecule = Chem.MolFromSmiles(smiles)
    return 0 if molecule is None else molecule.GetNumAtoms()


class FeatureBatches(torch.utils.data.Dataset):
    def __init__(self, groups, smiles, assemble, walk_steps: int, max_hops: int):
        self.groups = groups
        self.smiles = smiles
        self.assemble = assemble
        self.walk_steps = walk_steps
        self.max_hops = max_hops

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int):
        rows = self.groups[index]
        found = {}
        for row in rows:
            text = self.smiles[row]
            if text not in found:
                found[text] = safe_features(text, self.walk_steps, self.max_hops)
        kept = [row for row in rows if found[self.smiles[row]] is not None]
        if not kept:
            return kept, None
        return kept, self.assemble([found[self.smiles[row]] for row in kept], kept)


def atom_counts(texts: list[str], workers: int) -> list[int]:
    if not workers:
        return [heavy_atoms(text) for text in texts]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        return pool.map(heavy_atoms, texts, chunksize=512)


def replicas(
    model: Glacier, device: torch.device
) -> list[tuple[Glacier, torch.device]]:
    if device.type != "cuda":
        return [(model, device)]
    first = torch.device("cuda", device.index or 0)
    others = [
        torch.device("cuda", index)
        for index in range(torch.cuda.device_count())
        if index != first.index
    ]
    cached = REPLICAS.setdefault(model, {})
    for other in others:
        if other not in cached:
            cached[other] = copy.deepcopy(model).to(other).requires_grad_(False)
        else:
            replica = cached[other]
            with torch.no_grad():
                for target, source in zip(
                    replica.parameters(), model.parameters(), strict=True
                ):
                    target.copy_(source)
                for target, source in zip(
                    replica.buffers(), model.buffers(), strict=True
                ):
                    target.copy_(source)
            for target, source in zip(replica.modules(), model.modules(), strict=True):
                target.training = source.training
    return [(model, first), *((cached[other], other) for other in others)]


def handed(inbox: queue.Queue, item, future) -> bool:
    while True:
        try:
            inbox.put(item, timeout=1)
            return True
        except queue.Full:
            if future.done():
                return False


def predicted_batches(
    model: Glacier,
    smiles: list[str],
    order: list[int],
    assemble,
    batch: int,
    device: torch.device,
    workers: int,
    progress=None,
) -> tuple[np.ndarray, np.ndarray]:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
    groups = [order[start : start + batch] for start in range(0, len(order), batch)]
    loader = torch.utils.data.DataLoader(
        FeatureBatches(groups, smiles, assemble, model.walk_steps, model.max_hops),
        batch_size=None,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        prefetch_factor=PREFETCH if workers else None,
        worker_init_fn=single_thread if workers else None,
        multiprocessing_context="spawn" if workers else None,
    )
    mzs = np.zeros((len(smiles), MAX_PEAKS), dtype=np.float32)
    heights = np.zeros((len(smiles), MAX_PEAKS), dtype=np.float32)
    targets = replicas(model, device)

    def work(replica: Glacier, target: torch.device, inbox: queue.Queue) -> None:
        while (item := inbox.get()) is not None:
            kept, inputs = item
            try:
                found_mzs, found_heights = replica.predict(batch_to(inputs, target))
            except ValueError:
                continue
            mzs[kept] = found_mzs
            heights[kept] = found_heights

    inboxes = [queue.Queue(maxsize=PREFETCH) for _ in targets]
    with ThreadPoolExecutor(len(targets)) as threads:
        futures = [
            threads.submit(work, replica, target, inbox)
            for (replica, target), inbox in zip(targets, inboxes, strict=True)
        ]
        try:
            step = 0
            for kept, inputs in progress(loader) if progress else loader:
                if inputs is None:
                    continue
                place = step % len(targets)
                if not handed(inboxes[place], (kept, inputs), futures[place]):
                    break
                step += 1
        finally:
            for inbox, future in zip(inboxes, futures, strict=True):
                handed(inbox, None, future)
        for future in futures:
            future.result()
    return mzs, heights


def energy_collate(energies: list[float], instrument: str, items: list, rows: list[int]):
    return collate(items, [energies[row] for row in rows], instrument)


def predict_spectra(
    model: Glacier,
    smiles: list[str],
    energies: list[float],
    instrument: str,
    batch: int,
    device: torch.device,
    workers: int = 0,
    progress: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    texts = sorted(set(smiles))
    sizes = dict(zip(texts, atom_counts(texts, workers), strict=True))
    order = [
        index
        for _, _, _, index in sorted(
            (sizes[text], text, energy, index)
            for index, (text, energy) in enumerate(zip(smiles, energies, strict=True))
        )
    ]
    return predicted_batches(
        model,
        smiles,
        order,
        partial(energy_collate, energies, instrument),
        batch,
        device,
        workers,
        partial(tqdm, desc="glacier") if progress else None,
    )
