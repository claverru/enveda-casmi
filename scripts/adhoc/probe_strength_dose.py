import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

from enveda_casmi.config import load_config, parse_experiment_arguments
from scripts.adhoc.probe_pool_recalibration import (
    TOLERANCE,
    WORKERS,
    Recorder,
    bit_values,
    chunks,
    describe_graph,
    mean_se,
    start_worker,
    token_auc,
)

CONDITIONS = (
    "pred",
    "false-zero-all",
    "false-zero-half",
    "false-zero-fifth",
    "false-shift",
    "temperature",
)
SHARES = {"false-zero-all": 1.0, "false-zero-half": 0.5, "false-zero-fifth": 0.2}
MATCHED = "false-zero-fifth"
CLIP = 1e-6
STEPS = 40
SHIFT_RANGE = (0.0, 20.0)
TEMPERATURE_RANGE = (0.05, 1.0)
SIZES = ("small", "medium", "large")


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "False-strength dose response: encode fold-0 validation with a "
            "fine-tuned checkpoint's own encoder and kNN memory, keep molecules under 30 "
            "heavy atoms, and sample graphs from the true formula with the same top-64 bit "
            "tokens at the model's strengths (pred), with all, half or a fifth of the false "
            "tokens (random, nested) at strength 0 and true tokens unchanged, with every "
            "false logit lowered by one shift matched to the fifth's token AUC "
            "(false-shift), and with all logits sharpened by one temperature matched to "
            "false-shift's false strength (temperature); writes per-molecule rows and a "
            "summary under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")


def logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(np.float64), CLIP, 1 - CLIP)
    return np.log(clipped) - np.log1p(-clipped)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return (1 / (1 + np.exp(-values))).astype(np.float32)


def class_strength(strengths: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    count = chosen.sum(axis=1)
    return np.where(
        count > 0, (strengths * chosen).sum(axis=1) / np.maximum(count, 1), np.nan
    )


def bisect(score, low: float, high: float, target: float, rising: bool) -> float:
    for _ in range(STEPS):
        middle = (low + high) / 2
        if (score(middle) < target) == rising:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def dose_strengths(
    predicted: np.ndarray, labels: np.ndarray, seed: int
) -> tuple[dict, float, float]:
    false = ~labels
    draws = np.random.default_rng(seed).random(labels.shape)
    strengths = {"pred": predicted}
    for name, share in SHARES.items():
        strengths[name] = np.where(false & (draws < share), 0.0, predicted).astype(
            np.float32
        )
    logits = logit(predicted)
    target = np.nanmean(token_auc(strengths[MATCHED], labels))

    def shifted(shift: float) -> np.ndarray:
        return sigmoid(logits - shift * false)

    shift = bisect(
        lambda value: np.nanmean(token_auc(shifted(value), labels)),
        *SHIFT_RANGE,
        target,
        rising=True,
    )
    strengths["false-shift"] = shifted(shift)
    level = np.nanmean(class_strength(strengths["false-shift"], false))

    def sharpened(temperature: float) -> np.ndarray:
        return sigmoid(logits / temperature)

    temperature = bisect(
        lambda value: np.nanmean(class_strength(sharpened(value), false)),
        *TEMPERATURE_RANGE,
        level,
        rising=True,
    )
    strengths["temperature"] = sharpened(temperature)
    return strengths, shift, temperature


def summarise(
    rows: dict, slices: dict, shift: float, temperature: float, sampled: int
) -> str:
    lines = [
        f"sampled molecules {sampled} (under 30 heavy atoms)  "
        + "  ".join(f"{name} {int(keep.sum())}" for name, keep in slices.items()),
        (
            f"false-shift {shift:.3f} nats (token AUC matched to {MATCHED})  "
            f"temperature {temperature:.3f} (false strength matched to false-shift)"
        ),
        (
            "| Condition | found ↑ | p̂ ↑ | novel p̂ ↑ | relatives p̂ ↑ | novel S p̂ ↑ | "
            "token AUC ↑ | true strength ↑ | false strength ↓ |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, frame in rows.items():
        rate = frame["truth_rate"].to_numpy()
        lines.append(
            f"| {name} | {frame['found'].mean():.3f} | {rate.mean():.4f} | "
            f"{rate[slices['novel']].mean():.4f} | "
            f"{rate[slices['relatives']].mean():.4f} | "
            f"{rate[slices['novel S']].mean():.4f} | "
            f"{frame['token_auc'].drop_nans().mean():.3f} | "
            f"{frame['strength_true'].drop_nans().mean():.3f} | "
            f"{frame['strength_false'].drop_nans().mean():.3f} |"
        )
    base = rows["pred"]["truth_rate"].to_numpy()
    ceiling = rows["false-zero-all"]["truth_rate"].to_numpy() - base
    lines.append("")
    lines.append("| Condition − pred | " + " | ".join(slices) + " |")
    lines.append("|---|" + "---|" * len(slices))
    for name in CONDITIONS[1:]:
        gain = rows[name]["truth_rate"].to_numpy() - base
        cells = []
        for keep in slices.values():
            mean, se = mean_se(gain[keep])
            room = ceiling[keep].mean()
            share = mean / room if room > 0 else float("nan")
            cells.append(f"{mean:+.4f} ± {se:.4f} (share {share:.2f})")
        lines.append(f"| Δp̂ {name} | " + " | ".join(cells) + " |")
    confident = rows[MATCHED]["truth_rate"].to_numpy()
    for name in ("false-shift", "temperature"):
        cells = []
        for keep in slices.values():
            mean, se = mean_se(
                confident[keep] - rows[name]["truth_rate"].to_numpy()[keep]
            )
            cells.append(f"{mean:+.4f} ± {se:.4f}")
        lines.append(f"| Δp̂ {MATCHED} − {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    from enveda_casmi.inference.generation import Collector, sample_graphs
    from enveda_casmi.modeling.bits import TOP_BITS
    from enveda_casmi.modeling.memory import refresh_memory
    from enveda_casmi.modeling.tokens import SpectrumTokens
    from enveda_casmi.training.lightning import (
        LARGE_ATOMS,
        RELATIVE_SIMILARITY,
        SMALL_ATOMS,
        MoleculeDataModule,
        MoleculeModule,
    )
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    workers = multiprocessing.get_context("fork").Pool(
        WORKERS, initializer=start_worker, initargs=(config,)
    )
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    saved = checkpoint["hyper_parameters"]["config"]
    for section in ("fingerprint", "graph", "model", "diffusion"):
        if saved[section] != resolved[section]:
            raise ValueError(f"{section} differs from the checkpoint's config")
    module = MoleculeModule(resolved)
    loaded = module.load_state_dict(checkpoint["state_dict"], strict=False)
    if loaded.unexpected_keys or loaded.missing_keys:
        raise ValueError(
            f"weights differ: {loaded.unexpected_keys[:5]} {loaded.missing_keys[:5]}"
        )
    del checkpoint
    device = torch.device("cuda")
    module.to(device).eval()
    model = module.model
    predictor = model.encoder.predictor
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    dataset = data.validation_set
    model.encoder.memory.load_structures(config.structures_dir)
    model.diffusion.marginals.copy_(data.bond_marginals.to(device))
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    with torch.inference_mode(), autocast:
        refresh_memory(model.encoder, data.train_set)

    keys, formulas, truths, indices, predicted, spectra = ([] for _ in range(6))
    error = 0.0
    with torch.inference_mode(), autocast:
        for batch in tqdm(data.val_dataloader(), desc="encode"):
            batch = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            tokens = model.encoder(batch)
            chosen = tokens.logits.float().sigmoid().topk(TOP_BITS, dim=1)
            dtype = tokens.spectrum.values.dtype
            rebuilt = bit_values(predictor, chosen.indices, chosen.values, dtype)
            error = max(
                error,
                (rebuilt.float() - tokens.values[:, -TOP_BITS:].float())
                .abs()
                .max()
                .item(),
            )
            for row, group in enumerate(batch["groups"].tolist()):
                atoms = int(batch["formulas"][row, 1:].sum())
                if atoms >= LARGE_ATOMS:
                    continue
                keys.append(
                    (
                        dataset.group_libraries[group],
                        int(dataset.group_structures[group]),
                    )
                )
                formulas.append(batch["formulas"][row].cpu().numpy())
                truths.append(batch["fingerprints"][row].cpu().numpy())
                indices.append(chosen.indices[row].cpu().numpy())
                predicted.append(chosen.values[row].cpu().numpy())
                keep = ~tokens.spectrum.padding[row]
                spectra.append(tokens.spectrum.values[row][keep].float().cpu())
    print(f"rebuilt pred tokens: max abs error {error:.2e}", flush=True)
    if error > TOLERANCE:
        raise ValueError("bit-token reconstruction does not match the encoder")
    formulas = np.stack(formulas).astype(np.int64)
    truths = np.stack(truths) > 0
    indices = np.stack(indices)
    predicted = np.stack(predicted).astype(np.float32)
    structures = np.array([structure for _, structure in keys])
    labels = np.take_along_axis(truths, indices, axis=1)
    nearest = np.array([data.nearest[structure] for structure in structures])
    novel = nearest < RELATIVE_SIMILARITY
    atoms = formulas[:, 1:].sum(axis=1)
    small = atoms < SMALL_ATOMS
    sizes = [SIZES[(size >= SMALL_ATOMS) + (size >= LARGE_ATOMS)] for size in atoms]
    slices = {
        "all": np.ones_like(novel),
        "novel": novel,
        "relatives": ~novel,
        "novel S": novel & small,
        "relatives S": ~novel & small,
    }
    strengths, shift, temperature = dose_strengths(predicted, labels, config.seed)

    width = max(len(values) for values in spectra)
    spectrum_values = torch.zeros(
        len(spectra), width, spectra[0].shape[1], device=device
    )
    spectrum_padding = torch.ones(len(spectra), width, dtype=torch.bool, device=device)
    for row, values in enumerate(spectra):
        spectrum_values[row, : len(values)] = values.to(device)
        spectrum_padding[row, : len(values)] = False
    answers = [data.metric_keys[structure] for structure in structures]
    samples = config.generation.validation_samples
    order = np.argsort(np.repeat(atoms, samples), kind="stable")
    owners = np.repeat(np.arange(len(keys)), samples)[order]
    widths = atoms[owners]
    caches = [{} for _ in keys]
    token_indices = torch.from_numpy(indices).to(device)
    true_count = labels.sum(axis=1)
    rows = {}
    for condition in CONDITIONS:
        torch.manual_seed(config.seed)
        collectors = [Collector(formula[None], config) for formula in formulas]
        jobs = []
        with torch.inference_mode(), autocast:
            values = bit_values(
                predictor,
                token_indices,
                torch.from_numpy(strengths[condition]).to(device),
                dtype,
            ).float()
            tokens = SpectrumTokens(
                torch.cat([spectrum_values, values], dim=1),
                torch.cat(
                    [
                        spectrum_padding,
                        torch.zeros_like(token_indices, dtype=torch.bool),
                    ],
                    dim=1,
                ),
            )
            for first, last in tqdm(
                list(chunks(widths)), desc=condition, mininterval=10
            ):
                graphs = []
                recorders = [Recorder(index, graphs) for index in range(len(keys))]
                part = owners[first:last]
                sample_graphs(model, tokens, recorders, part, formulas[part])
                described = workers.map_async(
                    describe_graph, [(graph[1], graph[2]) for graph in graphs]
                )
                jobs.append((graphs, described))
        for graphs, described in jobs:
            for (owner, graph_atoms, bonds, formula, source), entry in zip(
                graphs, described.get(), strict=True
            ):
                if entry is not None:
                    caches[owner].setdefault(*entry)
                collectors[owner].parsed = caches[owner]
                collectors[owner].add(graph_atoms, bonds, formula, source)
        results = [collector.result() for collector in collectors]
        strength = strengths[condition]
        frame = pl.DataFrame(
            {
                "library": [library for library, _ in keys],
                "structure": structures,
                "nearest": nearest,
                "atoms": atoms,
                "size": sizes,
                "true_tokens": true_count,
                "token_auc": token_auc(strength, labels),
                "strength_true": class_strength(strength, labels),
                "strength_false": class_strength(strength, ~labels),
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
            f"{condition:>16s}  found {frame['found'].mean():.3f}  "
            f"p̂ {frame['truth_rate'].mean():.4f}",
            flush=True,
        )
    workers.close()
    summary = summarise(rows, slices, shift, temperature, len(keys))
    (run_dir / "summary.md").write_text(summary + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
