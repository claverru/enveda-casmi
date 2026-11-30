from dataclasses import dataclass
from functools import cache

import numpy as np
import torch
from torch import nn

from enveda_casmi.formulas import (
    EXACT_MASSES,
    carbon_hydrogen_table,
    hetero_table,
    unsaturation_table,
)

HETERO = (9, 8, 7, 6, 5, 4, 2, 3)
HETERO_WIDTH = 41
DECODE_TOP = 64
CELL_BUDGET = 1 << 23
DEAD = -1e9
MASS_ERROR_DF = 3.0
MASS_ERROR_SCALE_PPM = 1.25
FORMULA_COLUMNS = 10


@dataclass(frozen=True)
class ChainSpec:
    elements: tuple[int, ...]
    widths: tuple[int, ...]

    @property
    def rest(self) -> list[int]:
        return [item for item in (1, 0) if item not in self.elements]

    @property
    def strides(self) -> np.ndarray:
        return np.cumprod((1, *self.widths[:0:-1]))[::-1].astype(np.int64)

    @property
    def span(self) -> int:
        return int(np.prod(self.widths, dtype=np.int64))

    def counts(self, formulas: np.ndarray) -> np.ndarray:
        found = formulas[..., list(self.elements)].astype(np.int64)
        return found.clip(0, np.array(self.widths) - 1)


HETERO_SPEC = ChainSpec(HETERO, (HETERO_WIDTH,) * len(HETERO))
CHAINS = {
    "chain": HETERO_SPEC,
    "listfree": HETERO_SPEC,
}


def mass_log_prob(error_ppm: torch.Tensor) -> torch.Tensor:
    scaled = error_ppm / MASS_ERROR_SCALE_PPM
    return (
        -0.5 * (MASS_ERROR_DF + 1.0) * torch.log1p(scaled * scaled / MASS_ERROR_DF)
    ).float()


def mass_log_prob_np(error_ppm: np.ndarray) -> np.ndarray:
    scaled = error_ppm / MASS_ERROR_SCALE_PPM
    return -0.5 * (MASS_ERROR_DF + 1.0) * np.log1p(scaled * scaled / MASS_ERROR_DF)


def chain_masks(
    spec: ChainSpec, candidates: np.ndarray, truth: np.ndarray
) -> np.ndarray:
    masks = np.zeros((len(spec.elements), max(spec.widths)), dtype=bool)
    counts = spec.counts(candidates)
    target = spec.counts(truth)
    same = np.ones(len(candidates), dtype=bool)
    for step in range(len(spec.elements)):
        masks[step, counts[same, step]] = True
        masks[step, target[step]] = True
        same &= counts[:, step] == target[step]
    return masks


@cache
def cpu_key_tables(spec: ChainSpec) -> dict[str, np.ndarray]:
    hetero_masses, hetero = hetero_table()
    carbons, hydrogens, base = carbon_hydrogen_table()
    hetero_unsaturation, pair_unsaturation = unsaturation_table()
    strides = dict(zip(spec.elements, spec.strides.tolist(), strict=True))
    hetero_keys = sum(
        hetero[:, element - 2].astype(np.int64) * strides[element]
        for element in spec.elements
        if element >= 2
    )
    rest = np.column_stack([carbons, hydrogens])[:, [1 - item for item in spec.rest]]
    return {
        "hetero_masses": np.ascontiguousarray(hetero_masses),
        "base": np.ascontiguousarray(base),
        "hetero_unsaturation": np.ascontiguousarray(hetero_unsaturation),
        "pair_unsaturation": np.ascontiguousarray(pair_unsaturation),
        "hetero_keys": np.ascontiguousarray(hetero_keys),
        "pair_keys": np.ascontiguousarray(carbons.astype(np.int64) * strides.get(1, 0)),
        "rest": np.ascontiguousarray(rest.astype(np.int64)),
    }


@cache
def key_tables(spec: ChainSpec, device: torch.device) -> dict:
    return {
        name: torch.from_numpy(value).to(device)
        for name, value in cpu_key_tables(spec).items()
    }


def candidate_masks_cpu(
    spec: ChainSpec,
    masses: np.ndarray,
    counts: np.ndarray,
    tolerance_ppm: float,
) -> np.ndarray:
    tables = cpu_key_tables(spec)
    masses_f = np.asarray(masses, dtype=np.float64)
    base = tables["base"]
    hetero_masses = tables["hetero_masses"]
    tol = masses_f[:, None] * (tolerance_ppm * 1e-6)
    low = np.searchsorted(hetero_masses, masses_f[:, None] - tol - base)
    high = np.searchsorted(
        hetero_masses, masses_f[:, None] + tol - base, side="right"
    )
    sizes = (high - low).ravel()
    nz = np.flatnonzero(sizes)
    sizes_nz = sizes[nz]
    total = int(sizes_nz.sum())
    if total:
        cells = np.repeat(nz, sizes_nz)
        starts = np.repeat(np.cumsum(sizes_nz) - sizes_nz, sizes_nz)
        rows = low.ravel()[cells] + np.arange(total, dtype=np.int64) - starts
        pairs = cells % len(base)
        molecules = cells // len(base)
        unsat = tables["pair_unsaturation"][pairs] + tables["hetero_unsaturation"][rows]
        keep = (unsat >= 0) & ((unsat & 1) == 0)
        keys = (
            molecules[keep] * spec.span
            + tables["hetero_keys"][rows[keep]]
            + tables["pair_keys"][pairs[keep]]
        )
        keys.sort()
    else:
        keys = np.empty(0, dtype=np.int64)

    strides = spec.strides
    widths = spec.widths
    max_width = max(widths)
    choices = np.arange(max_width, dtype=np.int64)
    if counts.ndim == 3:
        batch_size, candidates = counts.shape[:2]
        flat_counts = counts.reshape(batch_size * candidates, len(widths))
        start = np.repeat(np.arange(batch_size, dtype=np.int64), candidates) * spec.span
    else:
        flat_counts = counts
        start = np.arange(len(counts), dtype=np.int64) * spec.span
    masks = np.empty((len(flat_counts), len(widths), max_width), dtype=bool)
    for step, (width, stride) in enumerate(zip(widths, strides, strict=True)):
        lo = start[:, None] + choices * stride
        present = np.searchsorted(keys, lo + stride) > np.searchsorted(keys, lo)
        masks[:, step, :] = (present & (choices < width)) | (
            choices == flat_counts[:, step, None]
        )
        start = start + flat_counts[:, step] * stride
    if counts.ndim == 3:
        return masks.reshape(batch_size, candidates, len(widths), max_width)
    return masks


@torch.compiler.disable
@torch.no_grad()
def candidate_keys(
    spec: ChainSpec, masses: torch.Tensor, tolerance_ppm: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tables = key_tables(spec, masses.device)
    masses = masses.double()
    tolerance = (masses * tolerance_ppm * 1e-6)[:, None]
    base, hetero_masses = tables["base"], tables["hetero_masses"]
    low = torch.searchsorted(
        hetero_masses, (masses[:, None] - tolerance - base).contiguous()
    )
    high = torch.searchsorted(
        hetero_masses, (masses[:, None] + tolerance - base).contiguous(), right=True
    )
    sizes = (high - low).flatten()
    cells = torch.repeat_interleave(
        torch.arange(len(sizes), device=masses.device), sizes
    )
    starts = torch.repeat_interleave(sizes.cumsum(0) - sizes, sizes)
    rows = (
        low.flatten()[cells] + torch.arange(len(cells), device=masses.device) - starts
    )
    pairs, molecules = cells % len(base), cells // len(base)
    unsaturation = (
        tables["pair_unsaturation"][pairs] + tables["hetero_unsaturation"][rows]
    )
    keep = (unsaturation >= 0) & (unsaturation % 2 == 0)
    rows, pairs, molecules = rows[keep], pairs[keep], molecules[keep]
    keys = (
        molecules * spec.span + tables["hetero_keys"][rows] + tables["pair_keys"][pairs]
    )
    keys, order = keys.sort()
    rows, pairs, molecules = rows[order], pairs[order], molecules[order]
    mass = masses[molecules]
    error = (hetero_masses[rows] + base[pairs] - mass) / mass * 1e6
    return keys, mass_log_prob(error), tables["rest"][pairs]


@torch.compiler.disable
@torch.no_grad()
def prefix_masks(
    spec: ChainSpec,
    keys: torch.Tensor,
    truth: torch.Tensor,
    molecules: torch.Tensor | None = None,
) -> torch.Tensor:
    strides = torch.from_numpy(spec.strides).to(keys.device)
    widths = torch.tensor(spec.widths, device=keys.device)
    choices = torch.arange(max(spec.widths), device=keys.device)
    if molecules is None:
        molecules = torch.arange(len(truth), device=keys.device)
    start = molecules * spec.span
    masks = []
    for step in range(len(spec.elements)):
        low = start[:, None] + choices * strides[step]
        present = torch.searchsorted(keys, low + strides[step]) > torch.searchsorted(
            keys, low
        )
        present = (present & (choices < widths[step])) | (
            choices == truth[:, step, None]
        )
        masks.append(present)
        start = start + truth[:, step] * strides[step]
    return torch.stack(masks, dim=1)


def chain_counts(spec: ChainSpec, formulas: torch.Tensor) -> torch.Tensor:
    widths = torch.tensor(spec.widths, device=formulas.device)
    found = formulas[..., list(spec.elements)].round().long()
    return torch.minimum(found.clamp(min=0), widths - 1)


@torch.compiler.disable
@torch.no_grad()
def jittered_masks(
    spec: ChainSpec, truths: torch.Tensor, tolerance_ppm: float, jitter: bool
) -> torch.Tensor:
    exact = torch.as_tensor(EXACT_MASSES, device=truths.device)
    masses = truths.double() @ exact
    if jitter:
        chi2 = (
            torch.randn(
                (*masses.shape, int(MASS_ERROR_DF)),
                device=masses.device,
                dtype=masses.dtype,
            )
            .square()
            .sum(dim=-1)
        )
        shift = (
            torch.randn_like(masses)
            * MASS_ERROR_SCALE_PPM
            * (MASS_ERROR_DF / chi2).sqrt()
        ).clamp(-tolerance_ppm, tolerance_ppm)
        masses = masses * (1 + shift * 1e-6)
    keys, _, _ = candidate_keys(spec, masses, tolerance_ppm)
    return prefix_masks(spec, keys, chain_counts(spec, truths))


class FormulaChain(nn.Module):
    def __init__(self, dim: int, heads: int, spec: ChainSpec):
        super().__init__()
        self.spec = spec
        steps = len(spec.elements)
        self.counts = nn.Embedding(sum(spec.widths), dim)
        self.steps = nn.Parameter(torch.zeros(steps, dim))
        self.query_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out_norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, max(spec.widths))
        )
        nn.init.normal_(self.counts.weight, std=0.02)
        nn.init.normal_(self.steps, std=0.02)
        self.register_buffer(
            "offsets",
            torch.tensor(np.cumsum((0, *spec.widths[:-1]))),
            persistent=False,
        )
        self.register_buffer(
            "strides", torch.from_numpy(spec.strides), persistent=False
        )

    def prefix(self, counts: torch.Tensor) -> torch.Tensor:
        embedded = self.counts(counts + self.offsets)
        total = embedded.cumsum(dim=-2)
        return torch.cat(
            [torch.zeros_like(total[..., :1, :]), total[..., :-1, :]], dim=-2
        )

    def prefix_queries(
        self,
        summary: torch.Tensor,
        molecules: torch.Tensor,
        step: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        queries = summary[molecules] + self.steps[step]
        for index in range(len(self.spec.elements) - 1):
            active = step > index
            if active.any():
                queries[active] = queries[active] + self.counts(
                    counts[active, index] + self.offsets[index]
                )
        return queries

    def logits(
        self,
        queries: torch.Tensor,
        values: torch.Tensor,
        padding: torch.Tensor,
    ) -> torch.Tensor:
        attended, _ = self.attention(
            self.query_norm(queries),
            values,
            values,
            key_padding_mask=padding,
            need_weights=False,
        )
        return self.out(self.out_norm(queries + attended)).float()

    def loss(
        self,
        summary: torch.Tensor,
        values: torch.Tensor,
        padding: torch.Tensor,
        truth: torch.Tensor,
        masks: torch.Tensor,
        active: torch.Tensor | None = None,
    ) -> torch.Tensor:
        queries = summary[:, None] + self.prefix(truth) + self.steps
        logits = self.logits(queries, values, padding).masked_fill(~masks, -1e4)
        picked = logits.log_softmax(dim=-1).gather(-1, truth[..., None]).squeeze(-1)
        per_mol = -picked.sum(dim=1)
        if active is None:
            return per_mol.mean()
        return (per_mol * active.float()).sum() / active.float().sum().clamp(min=1)

    def soft_loss(
        self,
        summary: torch.Tensor,
        values: torch.Tensor,
        padding: torch.Tensor,
        counts: torch.Tensor,
        masks: torch.Tensor,
        weights: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        molecules, candidates = counts.shape[:2]
        queries = summary[:, None, None] + self.prefix(counts) + self.steps
        logits = self.logits(queries.flatten(1, 2), values, padding).view(
            molecules, candidates, len(self.spec.elements), -1
        )
        log_probs = (
            logits.masked_fill(~masks, -1e4)
            .log_softmax(dim=-1)
            .gather(-1, counts[..., None])
            .squeeze(-1)
            .sum(dim=-1)
        )
        per_mol = -(weights.float() * log_probs).sum(dim=1)
        return (per_mol * active.float()).sum() / active.float().sum().clamp(min=1)

    def candidate_log_probs(
        self,
        summary: torch.Tensor,
        values: torch.Tensor,
        padding: torch.Tensor,
        candidates: torch.Tensor,
        keys: torch.Tensor,
    ) -> torch.Tensor:
        molecules, count = candidates.shape[:2]
        counts = chain_counts(self.spec, candidates)
        queries = summary[:, None, None] + self.prefix(counts) + self.steps
        logits = self.logits(queries.flatten(1, 2), values, padding).view(
            molecules, count, len(self.spec.elements), -1
        )
        owners = torch.arange(molecules, device=keys.device).repeat_interleave(count)
        masks = prefix_masks(self.spec, keys, counts.flatten(0, 1), owners)
        logits = logits.masked_fill(~masks.view_as(logits), -1e4).log_softmax(dim=-1)
        return logits.gather(-1, counts[..., None]).squeeze(-1).sum(dim=-1)

    @torch.no_grad()
    def score(
        self,
        summary: torch.Tensor,
        values: torch.Tensor,
        padding: torch.Tensor,
        candidates: np.ndarray,
    ) -> np.ndarray:
        if not len(candidates):
            return np.zeros(0, np.float32)
        counts = self.spec.counts(candidates)
        steps = len(self.spec.elements)
        groups, starts, inverses = [], [0], []
        for step in range(steps):
            unique, inverse = np.unique(counts[:, :step], axis=0, return_inverse=True)
            groups.append(
                np.concatenate(
                    [unique, np.zeros((len(unique), steps - step), np.int64)],
                    axis=1,
                )
            )
            inverses.append(inverse.reshape(-1) + starts[-1])
            starts.append(starts[-1] + len(unique))
        device = summary.device
        prefixes = torch.from_numpy(np.concatenate(groups)).to(device)
        order = torch.from_numpy(np.repeat(np.arange(steps), np.diff(starts))).to(
            device
        )
        embedded = self.prefix(prefixes)[torch.arange(len(order), device=device), order]
        queries = summary + embedded + self.steps[order]
        logits = self.logits(queries[None], values[None], padding[None])[0]
        rows = torch.from_numpy(np.stack(inverses, axis=1)).to(device)
        wanted = torch.from_numpy(counts).to(device)
        masks = torch.zeros(
            len(order), logits.shape[-1], dtype=torch.bool, device=device
        )
        masks[rows.reshape(-1), wanted.reshape(-1)] = True
        logits = logits.masked_fill(~masks, -1e4).log_softmax(dim=-1)
        return logits[rows, wanted].sum(dim=1).cpu().numpy()

    def formulas(self, counts: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
        formulas = counts.new_zeros(*counts.shape[:-1], FORMULA_COLUMNS)
        formulas[..., list(self.spec.elements)] = counts
        formulas[..., self.spec.rest] = chosen
        return formulas

    @torch.compiler.disable
    @torch.no_grad()
    def decode(
        self,
        summary: torch.Tensor,
        values: torch.Tensor,
        padding: torch.Tensor,
        keys: torch.Tensor,
        errors: torch.Tensor,
        rest: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        molecules, device = len(summary), summary.device
        out_formulas = torch.zeros(
            (molecules, DECODE_TOP, FORMULA_COLUMNS), dtype=torch.long, device=device
        )
        out_totals = torch.full(
            (molecules, DECODE_TOP), DEAD, dtype=torch.float32, device=device
        )
        leaf_count = len(keys)
        if not leaf_count:
            return out_formulas, out_totals

        steps = len(self.spec.elements)
        width = max(self.spec.widths)
        strides = self.strides
        leaf_mols = keys // self.spec.span
        rem = keys % self.spec.span
        leaf_counts = torch.empty((leaf_count, steps), dtype=torch.long, device=device)
        for step in range(steps):
            leaf_counts[:, step] = rem // strides[step]
            rem = rem % strides[step]

        step_mols, step_ids, step_counts, step_masks, leaf_decisions = (
            [],
            [],
            [],
            [],
            [],
        )
        for step in range(steps):
            pref_div = self.spec.span if step == 0 else strides[step - 1]
            u_pref, inv_pref, pref_counts = torch.unique_consecutive(
                keys // pref_div, return_inverse=True, return_counts=True
            )
            _, child_counts = torch.unique_consecutive(
                keys // strides[step], return_counts=True
            )
            child_first = child_counts.cumsum(0) - child_counts
            child_pref = inv_pref[child_first]
            is_decision = torch.bincount(child_pref, minlength=len(u_pref)) >= 2
            decisions = int(is_decision.sum())
            if not decisions:
                continue

            decision_id = torch.full(
                (len(u_pref),), -1, dtype=torch.long, device=device
            )
            decision_id[is_decision] = torch.arange(decisions, device=device)
            pref_first = pref_counts.cumsum(0) - pref_counts
            dec_first = pref_first[is_decision]
            dec_counts = torch.zeros((decisions, steps), dtype=torch.long, device=device)
            if step > 0:
                dec_counts[:, :step] = leaf_counts[dec_first, :step]

            c_dec = decision_id[child_pref]
            keep = c_dec >= 0
            mask = torch.zeros((decisions, width), dtype=torch.bool, device=device)
            mask[c_dec[keep], leaf_counts[child_first[keep], step]] = True

            step_mols.append(leaf_mols[dec_first])
            step_ids.append(
                torch.full((decisions,), step, dtype=torch.long, device=device)
            )
            step_counts.append(dec_counts)
            step_masks.append(mask)
            leaf_decisions.append((step, decision_id[inv_pref], decisions))

        leaf_scores = torch.zeros(leaf_count, dtype=torch.float32, device=device)
        if step_mols:
            all_mols = torch.cat(step_mols)
            all_steps = torch.cat(step_ids)
            all_counts = torch.cat(step_counts)
            all_masks = torch.cat(step_masks)
            total_decisions = len(all_mols)

            mol_order = torch.argsort(all_mols, stable=True)
            sorted_mols = all_mols[mol_order]
            sorted_steps = all_steps[mol_order]
            sorted_counts = all_counts[mol_order]
            mol_counts = torch.bincount(sorted_mols, minlength=molecules)
            mol_starts = mol_counts.cumsum(0) - mol_counts

            token_width = values.shape[1]
            nonzero = torch.nonzero(mol_counts > 0, as_tuple=False).squeeze(-1)
            lengths = mol_counts[nonzero]
            size_order = torch.argsort(lengths)
            ordered_mols = nonzero[size_order]
            ordered_lens = lengths[size_order].tolist()
            ordered_mols_list = ordered_mols.tolist()
            starts_list = mol_starts.tolist()

            sorted_logits = torch.empty(
                (total_decisions, width), dtype=torch.float32, device=device
            )
            index = 0
            while index < len(ordered_mols_list):
                mol0 = ordered_mols_list[index]
                len0 = ordered_lens[index]
                if len0 * token_width > CELL_BUDGET:
                    chunk_rows = max(1, CELL_BUDGET // token_width)
                    start0 = starts_list[mol0]
                    for offset in range(0, len0, chunk_rows):
                        span = slice(start0 + offset, start0 + min(offset + chunk_rows, len0))
                        queries = self.prefix_queries(
                            summary,
                            sorted_mols[span],
                            sorted_steps[span],
                            sorted_counts[span],
                        )[None]
                        sorted_logits[span] = self.logits(
                            queries, values[mol0 : mol0 + 1], padding[mol0 : mol0 + 1]
                        )[0]
                    index += 1
                    continue

                end = index + 1
                while end < len(ordered_mols_list):
                    if (end - index + 1) * ordered_lens[end] * token_width > CELL_BUDGET:
                        break
                    end += 1
                batch_size = end - index
                max_len = ordered_lens[end - 1]
                batch_mols = ordered_mols[index:end]
                bucket_sizes = lengths[size_order[index:end]]
                bucket_starts = mol_starts[batch_mols]
                total_bucket = int(bucket_sizes.sum().item())
                row_mol = torch.repeat_interleave(
                    torch.arange(batch_size, device=device), bucket_sizes
                )
                local_pos = torch.arange(total_bucket, device=device) - torch.repeat_interleave(
                    bucket_sizes.cumsum(0) - bucket_sizes, bucket_sizes
                )
                source = bucket_starts[row_mol] + local_pos
                flat_queries = self.prefix_queries(
                    summary,
                    sorted_mols[source],
                    sorted_steps[source],
                    sorted_counts[source],
                )
                padded_queries = torch.zeros(
                    (batch_size, max_len, summary.shape[-1]),
                    dtype=flat_queries.dtype,
                    device=device,
                )
                padded_queries[row_mol, local_pos] = flat_queries
                out = self.logits(
                    padded_queries, values[batch_mols], padding[batch_mols]
                )
                sorted_logits[source] = out[row_mol, local_pos]
                index = end

            inv_order = torch.empty_like(mol_order)
            inv_order[mol_order] = torch.arange(total_decisions, device=device)
            all_log_probs = (
                sorted_logits[inv_order].masked_fill(~all_masks, DEAD).log_softmax(dim=-1)
            )
            offset = 0
            for step, decision_ids, decisions in leaf_decisions:
                valid = decision_ids >= 0
                if valid.any():
                    leaf_scores[valid] += all_log_probs[
                        offset + decision_ids[valid], leaf_counts[valid, step]
                    ]
                offset += decisions

        totals = leaf_scores + errors
        by_score = torch.argsort(totals, descending=True, stable=True)
        by_mol = by_score[torch.argsort(leaf_mols[by_score], stable=True)]
        ranked_mols = leaf_mols[by_mol]
        per_mol = torch.bincount(ranked_mols, minlength=molecules)
        per_mol_starts = per_mol.cumsum(0) - per_mol
        ranks = torch.arange(leaf_count, device=device) - per_mol_starts[ranked_mols]
        keep = ranks < DECODE_TOP
        kept = by_mol[keep]
        kept_mols = ranked_mols[keep]
        kept_ranks = ranks[keep]
        out_totals[kept_mols, kept_ranks] = totals[kept]
        out_formulas[kept_mols, kept_ranks] = self.formulas(
            leaf_counts[kept], rest[kept]
        )
        return out_formulas, out_totals
