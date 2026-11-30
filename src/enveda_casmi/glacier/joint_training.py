import json
import pathlib
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from enveda_casmi.data.spectra import ADDUCT_IDS, mass_corrections
from enveda_casmi.glacier.model import (
    NEGATIVE,
    TREE_DEPTH,
    linsat_sum,
    patterns,
    safe_features,
)
from enveda_casmi.glacier.training import (
    ADDUCT_POSITIONS,
    ConditionedGlacier,
    conditioned_collate,
    cosine_loss,
)

SPECTRA = "spectra.parquet"
GRAPHS = "graphs.parquet"
FRAGMENTS = "fragments.u8"
BOUNDARIES = "boundaries.u8"
SPECTRUM_FRAGMENTS = "spectrum_fragments.u16"
SPECTRUM_BOUNDARIES = "spectrum_boundaries.u16"
META = "cache.json"
MASK_BYTES = 13
MAX_TARGETS = 200
ADDUCT_NAMES = tuple(ADDUCT_POSITIONS)
INSTRUMENT_NAMES = ("Orbitrap", "QTOF", "IT-FT", "Unknown")
FIXED_TABLES = (
    "adduct_embedder",
    "collision_embedder_denominators",
    "collision_embed_merged",
    "instrument_embedder",
)
SINE_SKIP = 2
INIT_STD = 0.02
SLOT_GAIN = 0.02
GRAPHORMER_DROPOUT = 0.1
LAYER_DECAY = 0.9
FRAG_WEIGHT = 0.1
MAGMA_WARMUP = 2500
MAGMA_DECAY = 0.9
MAGMA_DECAY_STEPS = 2500
MAGMA_FLOOR = 0.10
LOG_EPS = 1e-9
DOUBLED = (
    "num_atoms",
    "atom_form_vecs",
    "atom_hs",
    "total_hs",
    "adj_matrices",
    "root_form_vecs",
    "masses",
    "adduct_mass_shifts",
)


def abs_sines(rows: int, width: int) -> torch.Tensor:
    freqs = (0.5 ** torch.arange(width + SINE_SKIP, dtype=torch.float32))[SINE_SKIP:]
    arguments = torch.arange(rows, dtype=torch.float32)[:, None] * (
        2 * np.pi * freqs[None, :]
    )
    return torch.abs(torch.sin(arguments)).float()


def graphormer_init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(0.0, INIT_STD)
        if module.bias is not None:
            module.bias.data.zero_()
    if isinstance(module, nn.Embedding):
        module.weight.data.normal_(0.0, INIT_STD)
        if module.padding_idx is not None:
            module.weight.data[module.padding_idx].zero_()


def scratch_model(released: Path) -> ConditionedGlacier:
    saved = torch.load(released, map_location="cpu", weights_only=True)
    state = saved["state_dict"]
    model = ConditionedGlacier(
        saved["hyper_parameters"],
        {name: tuple(value.shape) for name, value in state.items()},
    )
    with torch.no_grad():
        for name in FIXED_TABLES:
            getattr(model, name).copy_(state[name])
        table = model.embedder.int_to_feat_matrix
        table.copy_(abs_sines(*table.shape))
        nn.init.normal_(model.embedder._extra_embeddings, 0.0, 1.0)
        nn.init.orthogonal_(model.fragment_decoder.slots, gain=SLOT_GAIN)
        model.root_module.apply(graphormer_init)
    model.requires_grad_(True)
    model.embedder.int_to_feat_matrix.requires_grad_(False)
    if model.fragment_decoder.slots.shape[0] < MAX_TARGETS:
        raise ValueError("fewer breakpoint slots than boundary targets")
    return model.train()


def graphormer_dropout(model: ConditionedGlacier, rate: float) -> list:
    def dropped(module, inputs, output):
        return F.dropout(output, rate, module.training)

    handles = [model.root_module.graph_node_feature.register_forward_hook(dropped)]
    for layer in model.root_module.layers:
        handles.append(layer.self_attn.register_forward_hook(dropped))
        layer.mlp[2].p = rate
        layer.mlp[4].p = rate
    return handles


def magma_weight(step: int) -> float:
    if step < MAGMA_WARMUP:
        return 1.0
    return max(MAGMA_FLOOR, MAGMA_DECAY ** ((step - MAGMA_WARMUP) // MAGMA_DECAY_STEPS))


def unpacked(table: np.ndarray, ids: np.ndarray, size: int) -> np.ndarray:
    return np.unpackbits(table[ids], axis=1, bitorder="little")[:, :size].astype(bool)


def peak_shifts(libraries: pl.Series, adducts: pl.Series) -> np.ndarray:
    return mass_corrections(
        pl.DataFrame(
            {
                "ingest_lib": libraries,
                "adduct_id": adducts.replace_strict(ADDUCT_IDS, return_dtype=pl.Int8),
            }
        )
    )["peak_shift"].to_numpy()


class MagmaCache:
    def __init__(self, folder: Path):
        self.folder = folder
        self.meta = json.loads((folder / META).read_text())
        self.spectra = pl.read_parquet(folder / SPECTRA)
        self.graphs = pl.read_parquet(folder / GRAPHS)

    def arrays(self) -> dict:
        return {
            "fragments": np.memmap(
                self.folder / FRAGMENTS, dtype=np.uint8, mode="r"
            ).reshape(-1, MASK_BYTES),
            "boundaries": np.memmap(
                self.folder / BOUNDARIES, dtype=np.uint8, mode="r"
            ).reshape(-1, MASK_BYTES),
            "spectrum_fragments": np.memmap(
                self.folder / SPECTRUM_FRAGMENTS, dtype=np.uint16, mode="r"
            ),
            "spectrum_boundaries": np.memmap(
                self.folder / SPECTRUM_BOUNDARIES, dtype=np.uint16, mode="r"
            ),
        }


class JointBatches(torch.utils.data.Dataset):
    def __init__(
        self,
        cache: MagmaCache,
        spectra: pl.DataFrame,
        batches: list[np.ndarray],
        spectra_dir: Path,
        walk_steps: int,
        max_hops: int,
    ):
        self.cache = cache
        self.batches = batches
        self.spectra_dir = spectra_dir
        self.walk_steps = walk_steps
        self.max_hops = max_hops
        self.rows = spectra["row"].to_numpy()
        self.graph = spectra["graph"].to_numpy()
        self.adducts = spectra["adduct_code"].to_numpy()
        self.instruments = spectra["instrument_code"].to_numpy()
        self.energies = spectra["energy"].fill_null(float("nan")).to_numpy()
        self.shifts = peak_shifts(
            spectra["ingest_lib"],
            spectra["adduct_code"].replace_strict(
                dict(enumerate(ADDUCT_NAMES)), return_dtype=pl.String
            ),
        )
        self.fragment_start = spectra["fragment_start"].to_numpy()
        self.fragment_count = spectra["fragment_count"].to_numpy()
        self.boundary_start = spectra["boundary_start"].to_numpy()
        self.boundary_count = spectra["boundary_count"].to_numpy()
        graphs = cache.graphs
        self.smiles = graphs["smiles"].to_list()
        self.graph_fragments = graphs["fragment_start"].to_numpy()
        self.graph_boundaries = graphs["boundary_start"].to_numpy()
        self.tables = None
        self.mzs = None
        self.heights = None

    def __len__(self) -> int:
        return len(self.batches)

    def open(self) -> None:
        if self.tables is None:
            self.tables = self.cache.arrays()
            self.mzs = np.load(self.spectra_dir / "mzs.npy", mmap_mode="r")
            self.heights = np.load(self.spectra_dir / "intensities.npy", mmap_mode="r")

    def masks(self, kind: str, spectrum: int, size: int) -> np.ndarray:
        if kind == "fragments":
            start, count = self.fragment_start[spectrum], self.fragment_count[spectrum]
            base = self.graph_fragments[self.graph[spectrum]]
            ids = self.tables["spectrum_fragments"][start : start + count]
        else:
            start, count = self.boundary_start[spectrum], self.boundary_count[spectrum]
            base = self.graph_boundaries[self.graph[spectrum]]
            ids = self.tables["spectrum_boundaries"][start : start + count]
        return unpacked(self.tables[kind], base + ids.astype(np.int64), size)

    def __getitem__(self, index: int) -> dict:
        self.open()
        found, items, kept = {}, [], []
        for spectrum in self.batches[index]:
            graph = int(self.graph[spectrum])
            if graph not in found:
                found[graph] = safe_features(
                    self.smiles[graph], self.walk_steps, self.max_hops
                )
            if found[graph] is not None:
                items.append(found[graph])
                kept.append(int(spectrum))
        kept = np.asarray(kept, dtype=np.int64)
        rows = self.rows[kept]
        order = np.argsort(rows)
        mzs = np.empty((len(rows), self.mzs.shape[1]), dtype=np.float32)
        heights = np.empty_like(mzs)
        mzs[order] = self.mzs[rows[order]]
        heights[order] = self.heights[rows[order]]
        mzs += self.shifts[kept][:, None] * (mzs > 0)
        batch = conditioned_collate(
            items,
            [float(self.energies[spectrum]) for spectrum in kept],
            [ADDUCT_NAMES[self.adducts[spectrum]] for spectrum in kept],
            [INSTRUMENT_NAMES[self.instruments[spectrum]] for spectrum in kept],
        )
        size = batch["adj_matrices"].shape[1]
        fragments = [self.masks("fragments", spectrum, size) for spectrum in kept]
        boundaries = [self.masks("boundaries", spectrum, size) for spectrum in kept]
        targets = max(len(item) for item in boundaries)
        padded_boundaries = np.zeros((len(kept), targets, size), dtype=bool)
        for place, item in enumerate(boundaries):
            padded_boundaries[place, : len(item)] = item
        batch["magma"] = torch.from_numpy(np.concatenate(fragments))
        batch["magma_counts"] = torch.tensor([len(item) for item in fragments])
        batch["magma_slots"] = max(len(item) for item in fragments)
        batch["boundaries"] = torch.from_numpy(padded_boundaries)
        batch["boundary_counts"] = torch.tensor([len(item) for item in boundaries])
        batch["target_counts"] = [len(item) for item in boundaries]
        batch["target_mzs"] = torch.from_numpy(mzs)
        batch["target_heights"] = torch.from_numpy(heights)
        return batch


def slot_states(model: ConditionedGlacier, root, nodes, batch: dict):
    count = nodes.shape[1]
    node_mask = torch.arange(count, device=nodes.device).unsqueeze(0) >= batch[
        "num_atoms"
    ].unsqueeze(1)
    padding = F.pad(node_mask, (1, 0, 0, 0), value=0).bool()
    mapped = model.formula_mapper(
        torch.cat((root, model.embedder(batch["root_form_vecs"])[:, None, :]), dim=-1)
    )
    decoder = model.fragment_decoder
    slots = decoder.slots.unsqueeze(0).expand(nodes.shape[0], -1, -1)
    memory = torch.cat([mapped, nodes], dim=1)
    states = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=nodes.is_cuda):
        for layer in decoder.decoder_layers:
            slots = layer(tgt=slots, memory=memory, memory_key_padding_mask=padding)
            states.append(slots)
    return [state.float() for state in states], node_mask


def node_ranking(logits: torch.Tensor, tau: float) -> torch.Tensor:
    size, slots, count = logits.shape
    flat = logits.reshape(-1, count)
    return torch.stack(
        [torch.zeros_like(flat)]
        + [linsat_sum(flat, total, tau) for total in (1.0, 2.0, 3.0)],
        dim=-1,
    ).reshape(size, slots, count, TREE_DEPTH + 1)


def inferred(ranked: torch.Tensor, cards: torch.Tensor) -> torch.Tensor:
    size, _, count, _ = ranked.shape
    chosen = torch.argmax(cards, dim=-1)
    values = torch.gather(
        ranked, index=chosen[:, :, None, None].expand(-1, -1, count, 1), dim=-1
    ).squeeze(-1)
    values = values.reshape(-1, count)
    wanted = chosen.reshape(-1)
    top = min(TREE_DEPTH, count)
    _, indices = torch.topk(values, k=top, dim=-1)
    valid = torch.arange(top, device=values.device).unsqueeze(0) < wanted.unsqueeze(1)
    found = torch.zeros_like(values, dtype=torch.bool)
    found.scatter_(1, indices, valid)
    return found.view(size, -1, count)


def assignments(costs: torch.Tensor, counts: list[int]) -> tuple[np.ndarray, float]:
    layers, size, _, targets = costs.shape
    found = costs.cpu().numpy()
    started = time.perf_counter()
    slots = np.zeros((layers, size, targets), dtype=np.int64)
    for layer in range(layers):
        for row, count in enumerate(counts):
            picked, columns = linear_sum_assignment(found[layer, row, :, :count])
            slots[layer, row, columns] = picked
    return slots, time.perf_counter() - started


def fragment_loss(
    ranked: list[torch.Tensor], cards: list[torch.Tensor], batch: dict
) -> tuple[torch.Tensor, float]:
    targets = batch["boundaries"]
    cardinality = targets.sum(-1).long()
    onehot = F.one_hot(cardinality, TREE_DEPTH + 1).float()
    normed = F.normalize(targets.float(), p=1, dim=-1)
    logs = [torch.log(F.normalize(item, p=1, dim=2) + LOG_EPS) for item in ranked]
    softs = [F.log_softmax(item, dim=-1) for item in cards]
    with torch.no_grad():
        costs = torch.stack(
            [
                -(torch.einsum("bknc,btn->bktc", log, normed) * onehot[:, None]).sum(-1)
                - torch.einsum("bkc,btc->bkt", soft, onehot)
                for log, soft in zip(logs, softs, strict=True)
            ]
        )
    found, seconds = assignments(costs, batch["target_counts"])
    slots = torch.from_numpy(found).to(targets.device, non_blocking=True)
    rows = torch.arange(targets.shape[0], device=targets.device)[:, None]
    counts = batch["boundary_counts"]
    valid = (
        torch.arange(targets.shape[1], device=targets.device)[None, :] < counts[:, None]
    )
    total = 0.0
    last = len(logs) - 1
    for layer, (log, soft) in enumerate(zip(logs, softs, strict=True)):
        picked = log.permute(0, 1, 3, 2)[rows, slots[layer], cardinality]
        rank = -(normed * picked).sum(-1)
        card = -(soft[rows, slots[layer]] * onehot).sum(-1)
        per = ((rank + card) * valid).sum(-1) / counts
        total = total + per.mean() * LAYER_DECAY ** (last - layer)
    return total, seconds


def joint_losses(model: ConditionedGlacier, batch: dict) -> dict:
    root, nodes = model.embedding(batch)
    states, node_mask = slot_states(model, root, nodes, batch)
    with torch.autocast(nodes.device.type, enabled=False):
        flat_nodes = nodes.float()
        ranked, cards = [], []
        for state in states:
            cards.append(model.frag_card_mapper(state))
            logits = torch.einsum("bij,bkj->bik", state, flat_nodes)
            ranked.append(
                node_ranking(
                    logits.masked_fill(node_mask.unsqueeze(1), NEGATIVE), model.tau
                )
            )
        with torch.no_grad():
            fragments, counts, slots = patterns(
                inferred(ranked[-1].detach(), cards[-1].detach()),
                batch["adj_matrices"],
                batch["num_atoms"],
            )
        frag, seconds = fragment_loss(ranked, cards, batch)
    size = root.shape[0]
    twice = {key: torch.cat([batch[key], batch[key]]) for key in DOUBLED}
    masses, values = model.intensities(
        torch.cat([root, root]),
        torch.cat([nodes, nodes]),
        torch.cat([batch["magma"], fragments]),
        torch.cat([batch["magma_counts"], counts]),
        max(batch["magma_slots"], slots),
        twice,
    )
    magma = cosine_loss(
        masses[:size], values[:size], batch["target_mzs"], batch["target_heights"]
    ).mean()
    end_to_end = cosine_loss(
        masses[size:], values[size:], batch["target_mzs"], batch["target_heights"]
    ).mean()
    return {
        "frag": frag,
        "magma": magma,
        "end_to_end": end_to_end,
        "hungarian_seconds": seconds,
        "size": size,
    }


def combined(terms: dict, weight: float) -> torch.Tensor:
    if weight == 1.0:
        return terms["magma"] + FRAG_WEIGHT * terms["frag"]
    return (
        weight * terms["magma"]
        + (1 - weight) * terms["end_to_end"]
        + FRAG_WEIGHT * weight * terms["frag"]
    )


def warmup_constant(step: int, warmup: int) -> float:
    return (step + 1) / warmup if step < warmup else 1.0


def linear_decay(step: int, steps: int) -> float:
    return max(0.0, 1.0 - step / steps)


def pass_plan(atoms: np.ndarray, batch: int, chunk: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(atoms))
    batches = []
    for start in range(0, len(order), batch * chunk):
        part = order[start : start + batch * chunk]
        part = part[np.argsort(atoms[part], kind="stable")]
        batches.extend(
            part[offset : offset + batch]
            for offset in range(0, len(part) - batch + 1, batch)
        )
    return [batches[item] for item in rng.permutation(len(batches))]


def export_glacier(checkpoint: Path, released: Path, target: Path) -> None:
    torch.serialization.add_safe_globals([pathlib.PosixPath])
    hyper = torch.load(released, map_location="cpu", weights_only=False)[
        "hyper_parameters"
    ]
    tuned = torch.load(checkpoint, map_location="cpu", weights_only=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {
                name.removeprefix("model."): value
                for name, value in tuned["state_dict"].items()
                if name.startswith("model.")
            },
            "hyper_parameters": dict(hyper),
            "training_metadata": {
                "recipe": "glacier-clean joint MAGMa + intensity from scratch",
                "checkpoint": str(checkpoint.resolve()),
                "step": int(tuned.get("absolute_step", tuned.get("global_step", 0))),
                "hyper_parameters_from": str(released.resolve()),
            },
        },
        target,
    )
