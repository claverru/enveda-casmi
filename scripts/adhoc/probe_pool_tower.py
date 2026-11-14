import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from torch import nn
from tqdm import tqdm

import scripts.adhoc.probe_pool_coverage as coverage
import scripts.adhoc.probe_pool_prior as prior
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import BIT_GAP_COUNTS, BIT_GAPS, batch_to, count_offsets

HIDDEN = 512
TOWER_BATCH = 4096
TOWER_STEPS = 3000
TOWER_RATE = 1e-3
TARGET_TEMPERATURE = 0.05
HOLD_OUT = 0.05
POOL_PIECE = 262_144
QUERY_CHUNK = 256
GATE_ONE = {"novel weighted": 0.40, "all weighted": 0.52, "novel best": 0.55}
CONDITIONS = ("base", "tower-pool", "union")


class TowerOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Pool memory E1 (docs/research/encoder/pool-memory-retrieval.md): "
            "train a structure tower (fingerprint → 256-d key) against a fine-tuned "
            "checkpoint's own kNN-memory rows, search the 85.8M-structure pool with the "
            "frozen spectrum query, report gate 1 (neighbour Tanimoto to the truth) and, "
            "only if it passes, sample with the tower-pool and union priors (gate 2); "
            "writes rows and summary.md under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")


class Tower(nn.Module):
    def __init__(self, bits: int, dim: int):
        super().__init__()
        self.bag = nn.EmbeddingBag(bits, HIDDEN, mode="sum")
        self.head = nn.Sequential(nn.GELU(), nn.Linear(HIDDEN, dim))

    def dense(self, bits: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(bits @ self.bag.weight).float(), dim=-1)

    def sparse(self, positions: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.bag(positions, offsets)).float(), dim=-1)


def batch_loss(tower, memory, rows, sharpness):
    owners = memory.owners[rows].long()
    unique, inverse = owners.unique(return_inverse=True)
    bits = memory.unpack(unique)
    shared = bits @ bits.T
    counts = bits.sum(dim=1)
    similarity = shared / (counts[:, None] + counts[None, :] - shared).clamp(min=1)
    targets = (similarity[inverse] / TARGET_TEMPERATURE).softmax(dim=1)
    keys = tower.dense(bits)
    logits = sharpness * memory.embeddings[rows].float() @ keys.T
    loss = -(targets * logits.log_softmax(dim=1)).sum(dim=1).mean()
    accuracy = (logits.argmax(dim=1) == inverse).float().mean()
    return loss, accuracy


def train_tower(memory, sharpness, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    filled = (memory.owners >= 0).nonzero().squeeze(1)
    structures = memory.owners[filled].long().unique()
    held = structures[
        torch.randperm(len(structures), generator=generator, device=device)[
            : int(HOLD_OUT * len(structures))
        ]
    ]
    held_rows = torch.isin(memory.owners[filled].long(), held)
    train_rows, test_rows = filled[~held_rows], filled[held_rows]
    tower = Tower(memory.bits, memory.embeddings.shape[1]).to(device)
    optimizer = torch.optim.AdamW(tower.parameters(), lr=TOWER_RATE)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, 3 * (1 - step / TOWER_STEPS))
    )
    for _ in tqdm(range(TOWER_STEPS), desc="tower", mininterval=30):
        picked = torch.randint(
            0, len(train_rows), (TOWER_BATCH,), generator=generator, device=device
        )
        loss, _ = batch_loss(tower, memory, train_rows[picked], sharpness)
        loss.backward()
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
    report = {}
    with torch.no_grad():
        for name, rows in (("train", train_rows), ("held-out", test_rows)):
            picked = torch.randint(
                0, len(rows), (8, TOWER_BATCH), generator=generator, device=device
            )
            values = [batch_loss(tower, memory, rows[p], sharpness) for p in picked]
            report[name] = tuple(
                float(torch.stack(part).mean()) for part in zip(*values, strict=True)
            )
    return tower.eval(), report


@torch.inference_mode()
def spectrum_queries(model, batches, device):
    encoder = model.encoder
    queries, owners, found, scores = [], [], [], []
    offset = 0
    for batch in batches:
        batch = batch_to(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            _, _, _, precursor = encoder.backbone_tokens(batch)
            query = encoder.memory.encode(precursor)
            hits, values, _, _ = encoder.memory.search(
                query, batch["spectrum_structures"]
            )
        queries.append(query.float())
        owners.append(batch["spectrum_molecule"] + offset)
        found.append(hits)
        scores.append(values)
        offset += batch["molecules"]
    return torch.cat(queries), torch.cat(owners), torch.cat(found), torch.cat(scores)


@torch.inference_mode()
def search_pool(tower, directory, queries, total, device):
    gaps = np.load(directory / BIT_GAPS, mmap_mode="r")
    counts = np.load(directory / BIT_GAP_COUNTS)
    offsets = count_offsets(counts)
    best = queries.new_full((len(queries), prior.NEIGHBOURS), -2.0)
    ids = torch.zeros_like(best, dtype=torch.long)
    for start in tqdm(range(0, total, POOL_PIECE), desc="pool", mininterval=30):
        end = min(start + POOL_PIECE, total)
        piece = torch.from_numpy(np.array(gaps[offsets[start] : offsets[end]]))
        sizes = torch.from_numpy(counts[start:end].astype(np.int64)).to(device)
        rows, positions = coverage.gap_bits(piece.to(device), sizes)
        bags = F.pad(torch.bincount(rows, minlength=end - start).cumsum(0), (1, 0))
        with torch.autocast(device.type, dtype=torch.bfloat16):
            keys = tower.sparse(positions, bags[:-1])
        values, picked = (
            (queries.bfloat16() @ keys.bfloat16().T)
            .float()
            .topk(prior.NEIGHBOURS, dim=1)
        )
        merged = torch.cat([best, values], dim=1)
        merged_ids = torch.cat([ids, picked + start], dim=1)
        best, order = merged.topk(prior.NEIGHBOURS, dim=1)
        ids = merged_ids.gather(1, order)
    return best, ids


def neighbour_prior(weights, bits, owners, molecules):
    spectra = (weights.unsqueeze(-1) * bits).sum(dim=1)
    total = spectra.new_zeros(molecules, spectra.shape[1]).index_add(0, owners, spectra)
    sizes = spectra.new_zeros(molecules).index_add(
        0, owners, spectra.new_ones(len(owners))
    )
    return total / sizes.unsqueeze(1)


def neighbour_side(weights, bits, owners, truths, molecules):
    similarity = prior.tanimoto(bits, truths[owners].unsqueeze(1))
    sizes = torch.bincount(owners, minlength=molecules).float()
    weighted = weights.new_zeros(molecules).index_add(
        0, owners, (weights * similarity).sum(dim=1) / sizes[owners]
    )
    best = weights.new_full((molecules,), -1.0).scatter_reduce(
        0, owners, similarity.max(dim=1).values, "amax"
    )
    return weighted.cpu().numpy(), best.cpu().numpy()


def priors_and_sides(memory, directory, owners, found, scores, pool, truths, molecules):
    from enveda_casmi.modeling.memory import SHARPNESS

    pool_scores, pool_ids = pool
    out = {name: {"prior": [], "weighted": 0, "best": 0} for name in CONDITIONS[1:]}
    parts = {name: ([], [], []) for name in CONDITIONS[1:]}
    for start in range(0, len(owners), QUERY_CHUNK):
        part = slice(start, start + QUERY_CHUNK)
        pool_bits = prior.pool_fingerprints(
            directory, pool_ids[part].cpu().numpy(), memory.bits, owners.device
        )
        memory_bits = memory.unpack(found[part].clamp(min=0)).bool()
        joined = torch.cat(
            [scores[part].masked_fill(found[part] < 0, -2.0), pool_scores[part]], dim=1
        )
        top, order = joined.topk(prior.NEIGHBOURS, dim=1)
        union_bits = torch.cat([memory_bits, pool_bits], dim=1)
        union_bits = union_bits.gather(
            1, order.unsqueeze(-1).expand(-1, -1, union_bits.shape[-1])
        )
        for name, values, bits in (
            ("tower-pool", pool_scores[part], pool_bits),
            ("union", top, union_bits),
        ):
            weights = (values * SHARPNESS).exp().masked_fill(values <= -2.0, 0.0)
            weights = weights / weights.sum(dim=1, keepdim=True)
            for target, value in zip(
                parts[name], (weights, bits, owners[part]), strict=True
            ):
                target.append(value)
    for name in CONDITIONS[1:]:
        weights, bits, spectrum_owners = (torch.cat(values) for values in parts[name])
        out[name]["prior"] = neighbour_prior(
            weights, bits.float(), spectrum_owners, molecules
        )
        out[name]["weighted"], out[name]["best"] = neighbour_side(
            weights, bits, spectrum_owners, truths, molecules
        )
    return out


def class_two(tower, queries, owners, pool_scores, truths):
    with (
        torch.inference_mode(),
        torch.autocast(queries.device.type, dtype=torch.bfloat16),
    ):
        keys = tower.dense(truths.float())
    own = (queries * keys[owners].float()).sum(dim=1)
    molecules = len(truths)
    hit = {}
    for name, column in (("hit@1", 0), ("hit@32", -1)):
        spectra = (own >= pool_scores[:, column]).float()
        hit[name] = float(
            spectra.new_zeros(molecules)
            .scatter_reduce(0, owners, spectra, "amax")
            .mean()
        )
    return hit


def main() -> None:
    from enveda_casmi.modeling.memory import SHARPNESS, refresh_memory
    from enveda_casmi.training.lightning import RELATIVE_SIMILARITY, MoleculeDataModule
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(TowerOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    pool_dir = config.pretraining_dir
    coverage.check_fingerprints(config, pool_dir)
    pool_total = len(np.load(pool_dir / BIT_GAP_COUNTS, mmap_mode="r"))
    device = torch.device("cuda")
    module = prior.load_module(args.checkpoint, resolved, config.validation.molecules)
    module.to(device)
    model = module.model
    memory = model.encoder.memory
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    memory.load_structures(config.structures_dir)
    model.diffusion.marginals.copy_(data.bond_marginals.to(device))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        refresh_memory(model.encoder, data.train_set)

    tower, report = train_tower(memory, SHARPNESS, config.seed, device)
    print(f"tower (loss, in-batch top-1): {report}", flush=True)
    encoded = prior.encode(model, data.val_dataloader(), data.validation_set, device)
    queries, owners, found, scores = spectrum_queries(
        model, data.val_dataloader(), device
    )
    keys = encoded["keys"]
    truths = encoded["truths"]
    molecules = len(keys)
    structures = np.array([structure for _, structure in keys])
    novel = np.array([data.nearest[s] for s in structures]) < RELATIVE_SIMILARITY
    started = time.perf_counter()
    pool = search_pool(tower, pool_dir, queries, pool_total, device)
    minutes = (time.perf_counter() - started) / 60
    sides = priors_and_sides(
        memory, pool_dir, owners, found, scores, pool, truths, molecules
    )
    hits = class_two(tower, queries, owners, pool[0], truths)

    columns = {
        "training_weighted": encoded["training_weighted"],
        "training_best": encoded["training_best"],
    }
    for name in CONDITIONS[1:]:
        columns[f"{name}_weighted"] = sides[name]["weighted"]
        columns[f"{name}_best"] = sides[name]["best"]
    gate = {}
    for name in CONDITIONS[1:]:
        weighted, best = sides[name]["weighted"], sides[name]["best"]
        gate[name] = {
            "novel weighted": float(weighted[novel].mean()),
            "all weighted": float(weighted.mean()),
            "novel best": float(best[novel].mean()),
        }
    passed = [
        name
        for name, values in gate.items()
        if all(values[key] >= bar for key, bar in GATE_ONE.items())
    ]
    lines = [
        "# Pool tower probe (E1)",
        "",
        f"checkpoint {args.checkpoint}",
        f"molecules {molecules}  novel {int(novel.sum())}  spectra {len(queries)}  seed {config.seed}",
        f"tower: {TOWER_STEPS} steps of {TOWER_BATCH} memory rows; (loss, in-batch top-1) {report}",
        f"pool {pool_total:,} structures searched in {minutes:.1f} min, top {prior.NEIGHBOURS} per spectrum",
        f"class 2 (truth's own key in the pool, any spectrum): {hits}",
        "",
        "## Gate 1: neighbour Tanimoto to the truth",
        "",
        "| Neighbours | all weighted ↑ | novel weighted ↑ | all best ↑ | novel best ↑ |",
        "|---|---|---|---|---|",
    ]
    for name in ("training", *CONDITIONS[1:]):
        weighted, best = columns[f"{name}_weighted"], columns[f"{name}_best"]
        lines.append(
            f"| {name} | {weighted.mean():.3f} | {weighted[novel].mean():.3f} | "
            f"{best.mean():.3f} | {best[novel].mean():.3f} |"
        )
    bars = ", ".join(f"{key} ≥ {bar}" for key, bar in GATE_ONE.items())
    lines += ["", f"Gate 1 bars: {bars}. Passed: {passed or 'none'}.", ""]
    pl.DataFrame({"structure": structures, "novel": novel, **columns}).write_parquet(
        run_dir / "neighbours.parquet"
    )
    if passed:
        priors = {
            "base": encoded["priors"],
            **{n: sides[n]["prior"] for n in CONDITIONS[1:]},
        }
        rows = {}
        answers = [data.metric_keys[structure] for structure in structures]
        for condition in CONDITIONS:
            logits = encoded["terms"] + prior.prior_logit(priors[condition])
            tokens, _, chosen, _ = prior.condition_tokens(
                model.encoder.predictor, logits, encoded["spectra"], device
            )
            metrics = {
                name: value.cpu().numpy()
                for name, value in prior.bit_metrics(logits, chosen, truths).items()
            }
            results = prior.sample(model, tokens, encoded["formulas"], config)
            frame = pl.DataFrame(
                {
                    "structure": structures,
                    **metrics,
                    "found": [
                        any(item.key == answer for item in result.candidates)
                        for result, answer in zip(results, answers, strict=True)
                    ],
                    "truth_rate": [
                        sum(i.count for i in result.candidates if i.key == answer)
                        / max(result.samples, 1)
                        for result, answer in zip(results, answers, strict=True)
                    ],
                }
            )
            frame.write_parquet(run_dir / f"rows-{condition}.parquet")
            rows[condition] = frame
        lines += ["## Gate 2: paired against base", ""]
        lines += ["| Condition | subset | " + " | ".join(prior.SIGNALS) + " |"]
        lines += ["|---|---|" + "---|" * len(prior.SIGNALS)]
        for name in CONDITIONS[1:]:
            for subset, keep in (("all", np.ones_like(novel)), ("novel", novel)):
                cells = []
                for signal in prior.SIGNALS:
                    difference = (
                        rows[name][signal].cast(pl.Float64).to_numpy()
                        - rows["base"][signal].cast(pl.Float64).to_numpy()
                    )[keep]
                    mean, se = prior.mean_se(difference)
                    cells.append(f"{mean:+.4f} ± {se:.4f}")
                lines.append(f"| {name} | {subset} | {' | '.join(cells)} |")
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
