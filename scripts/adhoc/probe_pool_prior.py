import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import triton
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

import scripts.adhoc.probe_pool_coverage as coverage
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import BIT_GAP_COUNTS, BIT_GAPS, batch_to, count_offsets

CONDITIONS = ("base", "pool", "both", "oracle-pool")
NEIGHBOURS = 32
SECTIONS = ("fingerprint", "graph", "model", "diffusion")
DETECTOR_KEYS = (
    "model.encoder.predictor.detector.",
    "model.encoder.predictor.detection.",
)
SHARPNESS_LIMIT = 2000.0
BISECTIONS = 60
TOKEN_CHUNK = 128
LOGIT_TOLERANCE = 1e-4
SIGNALS = ("precision", "recall", "true_mass_64", "truth_rate", "found")
NEIGHBOUR_SOURCES = ("training", "pool", "oracle")


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Pool kNN prior probe, no training: encode fold-0 validation "
            "with a fine-tuned checkpoint's own encoder and kNN memory, retrieve the top "
            "32 Tanimoto neighbours of its predicted bits (top round(Σp)) and of the true "
            "fingerprint from the 85.8M-structure decoder-pretraining pool on the GPU, "
            "and sample from the true formula with the bit logits rebuilt from the "
            "training prior (base), the pool prior (pool), their average (both) and the "
            "true-fingerprint pool prior (oracle-pool); writes per-molecule rows and a "
            "summary under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")


def load_module(path: Path, resolved: dict, molecules: int):
    from enveda_casmi.training.lightning import MoleculeModule

    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    saved = checkpoint["hyper_parameters"]["config"]
    for section in SECTIONS:
        saved_section = {
            key: value
            for key, value in saved[section].items()
            if key != "memory_structures"
        }
        current = {key: resolved[section].get(key) for key in saved_section}
        if current != saved_section:
            raise ValueError(f"{section} differs from the checkpoint's config")
    held_out = saved["validation"].get("held_out", saved["validation"]["molecules"])
    if held_out < molecules:
        raise ValueError("the checkpoint held out fewer molecules than requested")
    from enveda_casmi.modeling.memory import STRUCTURE_BUFFERS, without_structures

    module = MoleculeModule(resolved)
    loaded = module.load_state_dict(
        without_structures(checkpoint["state_dict"]), strict=False
    )
    missing = [
        key
        for key in loaded.missing_keys
        if not key.startswith(DETECTOR_KEYS) and not key.endswith(STRUCTURE_BUFFERS)
    ]
    if loaded.unexpected_keys or missing:
        raise ValueError(f"weights differ: {loaded.unexpected_keys[:5]} {missing[:5]}")
    return module.eval()


def prior_logit(prior: torch.Tensor) -> torch.Tensor:
    from enveda_casmi.modeling.encoder import PRIOR_RANGE

    return torch.logit(prior.clamp(*PRIOR_RANGE))


def training_neighbours(memory, found, scores, owners, structures, molecules):
    from enveda_casmi.modeling.memory import SHARPNESS

    valid = found >= 0
    weights = (scores * SHARPNESS).exp().masked_fill(~valid, 0.0)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-30)
    sizes = torch.bincount(owners, minlength=molecules).float()
    weights = weights / sizes[owners].unsqueeze(1)
    similarity = memory.tanimoto(structures, found).masked_fill(~valid, 0.0)
    total = weights.new_zeros(molecules).index_add(0, owners, weights.sum(dim=1))
    weighted = weights.new_zeros(molecules).index_add(
        0, owners, (weights * similarity).sum(dim=1)
    ) / total.clamp(min=1e-30)
    best = weights.new_full((molecules,), -1.0).scatter_reduce(
        0, owners, similarity.masked_fill(~valid, -1.0).max(dim=1).values, "amax"
    )
    found, weights, owners = (
        found.cpu().numpy(),
        weights.cpu().numpy(),
        owners.cpu().numpy(),
    )
    effective = np.zeros(molecules)
    for molecule in range(molecules):
        rows = owners == molecule
        kept = found[rows] >= 0
        _, inverse = np.unique(found[rows][kept], return_inverse=True)
        merged = np.bincount(inverse, weights=weights[rows][kept])
        merged = merged / merged.sum()
        effective[molecule] = 1 / (merged**2).sum()
    return weighted.cpu().numpy(), best.cpu().numpy(), effective


@torch.inference_mode()
def encode(model, batches, dataset, device):
    from enveda_casmi.modeling.bits import TOP_BITS

    encoder = model.encoder
    predictor = encoder.predictor
    memory = encoder.memory
    autocast = torch.autocast(device.type, dtype=torch.bfloat16)
    fields = (
        "terms",
        "priors",
        "logits",
        "bits",
        "chosen",
        "truths",
        "spectra",
        "training_weighted",
        "training_best",
        "training_effective",
    )
    out = {name: [] for name in fields}
    keys, formulas = [], []
    logit_error = token_error = gate_error = 0.0
    token_mismatches = 0
    for batch in tqdm(batches, desc="encode"):
        batch = batch_to(batch, device)
        with autocast:
            reference = encoder(batch)
            peaks, padding, strengths, precursor = encoder.backbone_tokens(batch)
            owners = batch["spectrum_molecule"]
            molecules = batch["molecules"]
            spectrum = encoder.spectrum_memory(
                peaks, padding, strengths, owners, molecules, batch["token_width"]
            )
            found, scores, _, _ = memory.search(
                memory.encode(precursor), batch["spectrum_structures"]
            )
            prior = memory.prior(found, scores, owners, molecules)
            term = predictor.logits(
                peaks, padding, owners, torch.zeros_like(prior), batch["peak_tokens"]
            )
            logits = term + prior_logit(prior)
            bits, _, detection, chosen = predictor.tokens(logits, batch, spectrum)
        logit_error = max(logit_error, (logits - reference.logits).abs().max().item())
        same = (chosen == reference.chosen).all(dim=1)
        token_mismatches += int((~same).sum())
        difference = bits.float() - reference.values[:, -TOP_BITS:].float()
        difference = difference.abs().amax(dim=(1, 2)).masked_fill(~same, 0.0)
        token_error = max(token_error, difference.max().item())
        gate_error = max(
            gate_error, fixed_gate_error(predictor, logits, chosen, detection)
        )
        weighted, best, effective = training_neighbours(
            memory, found, scores, owners, batch["spectrum_structures"], molecules
        )
        out["training_weighted"].append(weighted)
        out["training_best"].append(best)
        out["training_effective"].append(effective)
        out["terms"].append(term.float())
        out["priors"].append(prior.float())
        out["logits"].append(logits.float())
        out["bits"].append(bits)
        out["chosen"].append(chosen)
        out["truths"].append(batch["fingerprints"] > 0)
        for row, group in enumerate(batch["groups"].tolist()):
            keys.append(
                (dataset.group_libraries[group], int(dataset.group_structures[group]))
            )
            formulas.append(batch["formulas"][row].cpu().numpy())
            keep = ~spectrum.padding[row]
            out["spectra"].append(spectrum.values[row][keep])
    encoded = {
        name: np.concatenate(values) if name.startswith("training") else values
        for name, values in out.items()
    }
    for name in ("terms", "priors", "logits", "bits", "chosen", "truths"):
        encoded[name] = torch.cat(encoded[name])
    encoded["spectra"] = pad_spectra(encoded["spectra"], device)
    encoded["keys"] = keys
    encoded["formulas"] = np.stack(formulas).astype(np.int64)
    encoded["errors"] = {
        "logits": logit_error,
        "tokens": token_error,
        "token_mismatches": token_mismatches,
        "gate": gate_error,
    }
    return encoded


def fixed_gate_error(predictor, logits, chosen, detection) -> float:
    strengths = logits.float().sigmoid().gather(1, chosen)
    fixed = torch.sigmoid(predictor.gate_slope * (strengths - predictor.gate_centre))
    return (detection.sigmoid() - fixed).abs().max().item()


def pad_spectra(spectra: list, device):
    from enveda_casmi.modeling.tokens import SpectrumTokens

    width = max(len(values) for values in spectra)
    values = torch.zeros(
        len(spectra), width, spectra[0].shape[1], dtype=spectra[0].dtype, device=device
    )
    padding = torch.ones(len(spectra), width, dtype=torch.bool, device=device)
    for row, value in enumerate(spectra):
        values[row, : len(value)] = value
        padding[row, : len(value)] = False
    return SpectrumTokens(values, padding)


def query_bits(probabilities: torch.Tensor) -> torch.Tensor:
    sizes = probabilities.sum(dim=1).round().clamp(min=1).long()
    order = probabilities.argsort(dim=1, descending=True)
    ranks = torch.arange(probabilities.shape[1], device=probabilities.device)
    chosen = ranks.unsqueeze(0) < sizes.unsqueeze(1)
    return torch.zeros_like(chosen).scatter(1, order, chosen)


def search_pool(directory: Path, queries: torch.Tensor, total: int):
    rows, positions = queries.nonzero(as_tuple=True)
    words, counts = coverage.pack_words(rows, positions, len(queries), queries.shape[1])
    coverage.TOP = NEIGHBOURS
    chunks = coverage.pool_chunks(
        directory, queries.shape[1], queries.device.type, total
    )
    return coverage.search(
        words, counts, chunks, triton.cdiv(total, coverage.CHUNK_ROWS)
    )


def pool_fingerprints(directory: Path, ids: np.ndarray, bits: int, device):
    gaps = np.load(directory / BIT_GAPS, mmap_mode="r")
    counts = np.load(directory / BIT_GAP_COUNTS, mmap_mode="r")
    unique, inverse = np.unique(ids, return_inverse=True)
    offsets = count_offsets(counts)
    sizes = counts[unique].astype(np.int64)
    ends = np.cumsum(sizes)
    positions = np.repeat(offsets[unique] - ends + sizes, sizes) + np.arange(ends[-1])
    rows, columns = coverage.gap_bits(
        torch.from_numpy(np.asarray(gaps[positions])).to(device),
        torch.from_numpy(sizes).to(device),
    )
    dense = torch.zeros(len(unique), bits, dtype=torch.bool, device=device)
    dense[rows, columns] = True
    return dense[torch.from_numpy(inverse.reshape(ids.shape)).to(device)]


def pool_weights(scores: torch.Tensor, sharpness: float) -> torch.Tensor:
    valid = scores >= 0
    top = scores.max(dim=1, keepdim=True).values
    weights = ((scores - top) * sharpness).exp().masked_fill(~valid, 0.0)
    return weights / weights.sum(dim=1, keepdim=True)


def effective_counts(weights: torch.Tensor) -> np.ndarray:
    return (1 / (weights**2).sum(dim=1)).cpu().numpy()


def match_sharpness(scores: torch.Tensor, target: float) -> float:
    if np.median(effective_counts(pool_weights(scores, 0.0))) <= target:
        return 0.0
    low, high = 0.0, SHARPNESS_LIMIT
    for _ in range(BISECTIONS):
        middle = (low + high) / 2
        if np.median(effective_counts(pool_weights(scores, middle))) > target:
            low = middle
        else:
            high = middle
    return high


def tanimoto(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    shared = (first & second).sum(dim=-1).float()
    union = (first | second).sum(dim=-1).float()
    return shared / union.clamp(min=1)


def pool_side(directory, ids, scores, truths, target, device):
    scores = torch.from_numpy(scores).to(device)
    neighbours = pool_fingerprints(directory, ids, truths.shape[1], device)
    sharpness = match_sharpness(scores, target)
    weights = pool_weights(scores, sharpness)
    prior = torch.einsum("qk,qkb->qb", weights, neighbours.float())
    similarity = tanimoto(neighbours, truths.unsqueeze(1))
    return {
        "prior": prior,
        "sharpness": sharpness,
        "effective": effective_counts(weights),
        "weighted": (weights * similarity).sum(dim=1).cpu().numpy(),
        "best": similarity.max(dim=1).values.cpu().numpy(),
    }


@torch.inference_mode()
def condition_tokens(predictor, logits, spectrum, device):
    from enveda_casmi.modeling.tokens import SpectrumTokens

    autocast = torch.autocast(device.type, dtype=torch.bfloat16)
    bits, chosen = [], []
    gate_error = 0.0
    for start in range(0, len(logits), TOKEN_CHUNK):
        part = slice(start, start + TOKEN_CHUNK)
        with autocast:
            values, _, detection, picked = predictor.tokens(
                logits[part], {}, spectrum.select(part)
            )
        gate_error = max(
            gate_error, fixed_gate_error(predictor, logits[part], picked, detection)
        )
        bits.append(values)
        chosen.append(picked)
    bits = torch.cat(bits)
    chosen = torch.cat(chosen)
    tokens = SpectrumTokens(
        torch.cat([spectrum.values, bits.to(spectrum.values.dtype)], dim=1),
        torch.cat(
            [spectrum.padding, torch.zeros_like(chosen, dtype=torch.bool)], dim=1
        ),
    )
    return tokens, bits, chosen, gate_error


def bit_metrics(logits, chosen, truths) -> dict:
    probabilities = logits.sigmoid()
    labels = truths.float().gather(1, chosen)
    strengths = probabilities.gather(1, chosen)
    on_bits = truths.sum(dim=1).clamp(min=1).float()
    return {
        "precision": labels.mean(dim=1),
        "recall": labels.sum(dim=1) / on_bits,
        "true_mass_64": (strengths * labels).sum(dim=1) / on_bits,
        "true_mass": (probabilities * truths).sum(dim=1) / on_bits,
    }


def sample(model, tokens, formulas, config):
    from enveda_casmi.inference.generation import (
        Collector,
        GraphReader,
        sample_chunks,
        sample_graphs,
    )

    device = tokens.values.device
    samples = config.generation.validation_samples
    atoms = formulas[:, 1:].sum(axis=1)
    owners = np.repeat(np.arange(len(formulas)), samples)
    owners = owners[np.argsort(atoms[owners], kind="stable")]
    size = config.generation.sample_batch
    torch.manual_seed(config.seed)
    collectors = [Collector(formula[None], config) for formula in formulas]
    reader = GraphReader(collectors, config.fingerprint)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16)
    for chunk in tqdm(
        sample_chunks(atoms[owners], size), desc="sample", mininterval=10
    ):
        owned = owners[chunk]
        with autocast:
            sample_graphs(model, tokens, reader.recorders, owned, formulas[owned])
        reader.submit()
    reader.drain()
    return [collector.result() for collector in collectors]


def mean_se(values: np.ndarray) -> tuple[float, float]:
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


def neighbour_table(columns: dict, novel: np.ndarray) -> list[str]:
    lines = [
        (
            "| Neighbours | weighted Tanimoto to truth, mean ↑ | median ↑ | novel mean ↑ | "
            "novel median ↑ | best, mean ↑ | best, median ↑ | novel best, mean ↑ | "
            "novel best, median ↑ | effective count, median |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for source in NEIGHBOUR_SOURCES:
        cells = []
        for statistic in ("weighted", "best"):
            values = columns[f"{source}_{statistic}"]
            for subset in (values, values[novel]):
                cells += [f"{subset.mean():.3f}", f"{np.median(subset):.3f}"]
        cells.append(f"{np.median(columns[f'{source}_effective']):.2f}")
        lines.append(f"| {source} | {' | '.join(cells)} |")
    return lines


def summarise(rows: dict, novel: np.ndarray, columns: dict, extra: list) -> str:
    lines = [
        "# Pool kNN prior probe",
        "",
        *extra,
        "",
        "## Neighbours",
        "",
        (
            "Per molecule, the prior-weighted mean and the best Tanimoto of the neighbours "
            "to the true fingerprint; training neighbours are pooled over the molecule's "
            "spectra with the prior's own weights, the effective count over distinct "
            "structures (1 / Σw²)."
        ),
        "",
        *neighbour_table(columns, novel),
        "",
        "## Conditions",
        "",
        (
            "| Condition | precision ↑ | recall ↑ | true mass in 64 ↑ | true mass ↑ | "
            "p̂ ↑ | novel p̂ ↑ | relatives p̂ ↑ | found ↑ | novel found ↑ | valid ↑ |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, frame in rows.items():
        rate = frame["truth_rate"].to_numpy()
        found = frame["found"].to_numpy()
        lines.append(
            f"| {name} | {frame['precision'].mean():.4f} | {frame['recall'].mean():.4f} | "
            f"{frame['true_mass_64'].mean():.4f} | {frame['true_mass'].mean():.4f} | "
            f"{rate.mean():.4f} | {rate[novel].mean():.4f} | {rate[~novel].mean():.4f} | "
            f"{found.mean():.4f} | {found[novel].mean():.4f} | "
            f"{frame['valid'].sum() / frame['samples'].sum():.4f} |"
        )
    lines += [
        "",
        "## Paired against base",
        "",
        "Mean ± SE of the per-molecule difference.",
        "",
        "| Condition | subset | " + " | ".join(SIGNALS) + " |",
        "|---|---|" + "---|" * len(SIGNALS),
    ]
    base = rows["base"]
    for name, frame in rows.items():
        if name == "base":
            continue
        for subset, keep in (("all", np.ones_like(novel)), ("novel", novel)):
            cells = []
            for signal in SIGNALS:
                difference = (
                    frame[signal].cast(pl.Float64).to_numpy()
                    - base[signal].cast(pl.Float64).to_numpy()
                )[keep]
                mean, se = mean_se(difference)
                cells.append(f"{mean:+.4f} ± {se:.4f}")
            lines.append(f"| {name} | {subset} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from enveda_casmi.modeling.memory import refresh_memory
    from enveda_casmi.training.lightning import RELATIVE_SIMILARITY, MoleculeDataModule
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    pool_dir = config.pretraining_dir
    coverage.check_fingerprints(config, pool_dir)
    pool_total = len(np.load(pool_dir / BIT_GAP_COUNTS, mmap_mode="r"))
    device = torch.device("cuda")
    module = load_module(args.checkpoint, resolved, config.validation.molecules)
    module.to(device)
    model = module.model
    predictor = model.encoder.predictor
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    model.encoder.memory.load_structures(config.structures_dir)
    model.diffusion.marginals.copy_(data.bond_marginals.to(device))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        refresh_memory(model.encoder, data.train_set)

    encoded = encode(model, data.val_dataloader(), data.validation_set, device)
    errors = encoded["errors"]
    print(f"encode checks (max abs differences): {errors}", flush=True)
    if errors["logits"] > LOGIT_TOLERANCE or errors["gate"] != 0:
        raise ValueError("the rebuilt base logits or gate differ from the model")
    keys = encoded["keys"]
    formulas = encoded["formulas"]
    truths = encoded["truths"]
    structures = np.array([structure for _, structure in keys])
    nearest = np.array([data.nearest[structure] for structure in structures])
    novel = nearest < RELATIVE_SIMILARITY
    count = len(keys)

    probabilities = encoded["logits"].sigmoid()
    predicted = query_bits(probabilities)
    started = time.perf_counter()
    scores, ids = search_pool(pool_dir, torch.cat([predicted, truths]), pool_total)
    minutes = (time.perf_counter() - started) / 60
    target = float(np.median(encoded["training_effective"]))
    pool = pool_side(pool_dir, ids[:count], scores[:count], truths, target, device)
    oracle = pool_side(pool_dir, ids[count:], scores[count:], truths, target, device)
    torch.cuda.empty_cache()
    pl.DataFrame(
        {
            "structure": structures,
            "query_bits": predicted.sum(dim=1).cpu().numpy(),
            "query_tanimoto": tanimoto(predicted, truths).cpu().numpy(),
            "pool_rows": ids[:count],
            "pool_scores": scores[:count],
            "oracle_rows": ids[count:],
            "oracle_scores": scores[count:],
        }
    ).write_parquet(run_dir / "neighbours.parquet")

    priors = {
        "base": encoded["priors"],
        "pool": pool["prior"],
        "both": (encoded["priors"] + pool["prior"]) / 2,
        "oracle-pool": oracle["prior"],
    }
    columns = {
        "training_weighted": encoded["training_weighted"],
        "training_best": encoded["training_best"],
        "training_effective": encoded["training_effective"],
    }
    for source, side in (("pool", pool), ("oracle", oracle)):
        for statistic in ("weighted", "best", "effective"):
            columns[f"{source}_{statistic}"] = side[statistic]
    answers = [data.metric_keys[structure] for structure in structures]
    rows = {}
    gates = {}
    for condition in CONDITIONS:
        logits = encoded["terms"] + prior_logit(priors[condition])
        tokens, bits, chosen, gates[condition] = condition_tokens(
            predictor, logits, encoded["spectra"], device
        )
        if gates[condition] != 0:
            raise ValueError(f"{condition}: the gate differs from the fixed gate")
        if condition == "base" and not (
            torch.equal(logits, encoded["logits"])
            and torch.equal(chosen, encoded["chosen"])
            and torch.equal(bits, encoded["bits"])
        ):
            raise ValueError("base does not reproduce the encoded logits and tokens")
        metrics = {
            name: value.cpu().numpy()
            for name, value in bit_metrics(logits, chosen, truths).items()
        }
        results = sample(model, tokens, formulas, config)
        frame = pl.DataFrame(
            {
                "library": [library for library, _ in keys],
                "structure": structures,
                "nearest": nearest,
                "novel": novel,
                "atoms": formulas[:, 1:].sum(axis=1),
                **metrics,
                **columns,
                "found": [
                    any(item.key == answer for item in result.candidates)
                    for result, answer in zip(results, answers, strict=True)
                ],
                "truth_rate": [
                    sum(item.count for item in result.candidates if item.key == answer)
                    / max(result.samples, 1)
                    for result, answer in zip(results, answers, strict=True)
                ],
                "samples": [result.samples for result in results],
                "valid": [result.valid for result in results],
            }
        )
        frame.write_parquet(run_dir / f"rows-{condition}.parquet")
        rows[condition] = frame
        print(
            f"{condition:>12s}  precision {frame['precision'].mean():.4f}  "
            f"found {frame['found'].mean():.4f}  p̂ {frame['truth_rate'].mean():.4f}",
            flush=True,
        )
    query_size = predicted.sum(dim=1).float()
    extra = [
        f"checkpoint {args.checkpoint}",
        (
            f"molecules {count}  novel {int(novel.sum())}  samples "
            f"{config.generation.validation_samples}  sample batch "
            f"{config.generation.sample_batch}  seed {config.seed}"
        ),
        (
            "base rebuild against the model's forward (max abs differences): logits "
            f"{errors['logits']:.1e}, bit tokens {errors['tokens']:.1e} "
            f"({errors['token_mismatches']} molecules with another top-64 set), gate − "
            f"fixed gate {errors['gate']:.1e}; every condition's gate equals the fixed "
            "gate"
        ),
        (
            f"pool {pool_total:,} structures, top {NEIGHBOURS} by exact Tanimoto; search "
            f"{minutes:.1f} min for {2 * count} queries"
        ),
        (
            f"query: top round(Σp) predicted bits, mean {query_size.mean():.1f} against "
            f"{truths.sum(dim=1).float().mean():.1f} true on-bits; query precision "
            f"{((predicted & truths).sum(dim=1) / query_size).mean():.3f}, Tanimoto to "
            f"truth {tanimoto(predicted, truths).mean():.3f}"
        ),
        (
            f"weights exp(β·Tanimoto), β matched to the training prior's median "
            f"effective neighbour count {target:.2f}: pool β {pool['sharpness']:.1f} "
            f"(median {np.median(pool['effective']):.2f}), oracle β "
            f"{oracle['sharpness']:.1f} (median {np.median(oracle['effective']):.2f})"
        ),
        f"novel: nearest training Tanimoto < {RELATIVE_SIMILARITY}",
    ]
    summary = summarise(rows, novel, columns, extra)
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
