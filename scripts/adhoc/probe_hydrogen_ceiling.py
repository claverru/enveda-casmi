from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

from enveda_casmi.config import load_config, parse_experiment_arguments

CONDITIONS = ("base", "true-h")
LOCKED = -1e4
UNUSED = 1 << 20
MIN_GAIN = 0.01
MIN_RATIO = 0.5
CURVE_STEPS = (50, 40, 30, 20, 10, 5, 1)
DETECTOR_KEYS = (
    "model.encoder.predictor.detector.",
    "model.encoder.predictor.detection.",
)


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Hydrogen-ceiling gate of staggered denoising: encode fold-0 "
            "validation once with a fine-tuned checkpoint's own encoder and kNN memory, "
            "keep the true formula, and sample graphs normally (base) and with the true "
            "per-atom hydrogen counts clamped at every denoising step and in the solver "
            "(true-h); logs how often the hydrogen head is exact on every atom at each "
            "step; writes per-molecule rows and a summary under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")


def element_keys(atoms, hydrogens, mask, classes):
    return torch.where(mask, atoms * classes + hydrogens, UNUSED).sort(dim=1).values


@torch.inference_mode()
def denoise(model, tokens, atoms, mask, formulas, truth, clamp):
    from enveda_casmi.chemistry import HYDROGEN_CLASSES
    from enveda_casmi.inference.constraints import choose_hydrogens, solve_bonds

    diffusion = model.diffusion
    target = element_keys(atoms, truth, mask, HYDROGEN_CLASSES)
    totals = formulas[:, 0].long()

    def exact(hydrogens):
        keys = element_keys(atoms, hydrogens * mask, mask, HYDROGEN_CLASSES)
        return (keys == target).all(dim=1)

    bonds = diffusion.prior(mask)
    hydrogens = diffusion.prior_hydrogens(atoms, mask)
    if clamp:
        hydrogens = truth
    curve = []
    ends = []
    for step in range(diffusion.steps, 0, -1):
        time = torch.full((len(atoms),), step / diffusion.steps, device=atoms.device)
        logits, hydrogen_logits = model.denoiser(
            atoms, bonds, hydrogens, time, formulas, tokens, mask
        )
        heads = hydrogen_logits.float()
        curve.append(exact(heads.argmax(dim=-1)))
        if step in (diffusion.steps, 1):
            ends.append(
                exact(choose_hydrogens(heads.log_softmax(dim=-1), atoms, mask, totals))
            )
        clean = logits.float().softmax(-1)
        bonds = diffusion.previous(bonds, clean, step, mask)
        hydrogens = diffusion.previous_hydrogens(
            hydrogens, heads.softmax(-1), atoms, step, mask
        )
        if clamp:
            hydrogens = truth
    if clamp:
        chosen = torch.nn.functional.one_hot(truth, HYDROGEN_CLASSES).bool()
        hydrogen_logits = torch.where(chosen, 0.0, LOCKED)
    bonds = solve_bonds(clean, hydrogen_logits, atoms, mask, totals)
    return bonds, torch.stack(curve, dim=1), torch.stack(ends, dim=1)


def true_hydrogens(graphs, structures, formulas):
    truths = []
    mismatched = 0
    for (atoms, hydrogens), structure, formula in zip(
        graphs, structures, formulas, strict=True
    ):
        order = np.argsort(atoms, kind="stable")
        expected = np.repeat(np.arange(len(formula) - 1), formula[1:])
        if not np.array_equal(atoms[order], expected):
            raise ValueError(f"structure {structure}: atoms differ from the formula")
        truths.append(hydrogens[order])
        mismatched += int(hydrogens.sum() != formula[0])
    return truths, mismatched


def mean_se(values: np.ndarray) -> tuple[float, float]:
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


def summarise(rows: dict, novel: np.ndarray, curves: dict, extra: list) -> tuple:
    base, clamped = rows["base"], rows["true-h"]
    lines = [
        *extra,
        "",
        "| Condition | found ↑ | p̂ ↑ | novel p̂ ↑ | relatives p̂ ↑ | valid ↑ |",
        "|---|---|---|---|---|---|",
    ]
    for name, frame in rows.items():
        rate = frame["truth_rate"].to_numpy()
        lines.append(
            f"| {name} | {frame['found'].mean():.4f} | {rate.mean():.4f} | "
            f"{rate[novel].mean():.4f} | {rate[~novel].mean():.4f} | "
            f"{frame['valid'].sum() / frame['samples'].sum():.4f} |"
        )
    lines.append("")
    lines.append("Paired differences, true-h − base (mean ± SE over molecules):")
    gains = {}
    for label, column, keep in (
        ("p̂", "truth_rate", np.ones_like(novel)),
        ("novel p̂", "truth_rate", novel),
        ("found", "found", np.ones_like(novel)),
        ("novel found", "found", novel),
    ):
        difference = (
            clamped[column].cast(pl.Float64).to_numpy()
            - base[column].cast(pl.Float64).to_numpy()
        )[keep]
        gains[label] = mean_se(difference)
        lines.append(f"- {label}: {gains[label][0]:+.4f} ± {gains[label][1]:.4f}")
    lines.append("")
    lines.append(
        "Hydrogen head exact on every atom (per-element multiset of per-atom "
        "counts equals the truth), base trajectory, share of samples:"
    )
    lines.append("")
    lines.append(
        "| Bond step | argmax ↑ | argmax, molecules with ≥ 1 exact sample ↑ | "
        "total-constrained ↑ |"
    )
    lines.append("|---|---|---|---|")
    for step in CURVE_STEPS:
        share, any_share = curves["base"][step]
        constrained = (
            f"{base['h_constrained_first'].mean():.4f}"
            if step == CURVE_STEPS[0]
            else f"{base['h_constrained_last'].mean():.4f}"
            if step == 1
            else ""
        )
        lines.append(f"| {step} | {share:.4f} | {any_share:.4f} | {constrained} |")
    first = base["h_exact_first"].mean()
    last = base["h_exact_last"].mean()
    ratio = first / last if last > 0 else float("nan")
    gain = gains["p̂"][0]
    lines.append("")
    lines.append(f"(b) ratio first / last step (argmax): {ratio:.3f}")
    reasons = []
    if gain < MIN_GAIN:
        reasons.append(f"(a) adds {gain:+.4f} p̂, under {MIN_GAIN}")
    if not ratio >= MIN_RATIO:
        reasons.append(f"(b) at step 50 is {ratio:.2f} of step 1, under {MIN_RATIO}")
    verdict = "stop: " + "; ".join(reasons) if reasons else "pass"
    lines.append(f"verdict: {verdict}")
    return "\n".join(lines)


def main() -> None:
    from enveda_casmi.inference.generation import (
        Collector,
        GraphReader,
        atom_tensors,
        collect_graphs,
    )
    from enveda_casmi.modeling.memory import refresh_memory
    from enveda_casmi.modeling.tokens import SpectrumTokens
    from enveda_casmi.training.lightning import (
        RELATIVE_SIMILARITY,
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
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    saved = checkpoint["hyper_parameters"]["config"]
    for section in ("fingerprint", "graph", "model", "diffusion"):
        if saved[section] != resolved[section]:
            raise ValueError(f"{section} differs from the checkpoint's config")
    held_out = saved["validation"].get("held_out", saved["validation"]["molecules"])
    if held_out < config.validation.molecules:
        raise ValueError("the checkpoint held out fewer molecules than requested")
    module = MoleculeModule(resolved)
    loaded = module.load_state_dict(checkpoint["state_dict"], strict=False)
    missing = [key for key in loaded.missing_keys if not key.startswith(DETECTOR_KEYS)]
    if loaded.unexpected_keys or missing:
        raise ValueError(f"weights differ: {loaded.unexpected_keys[:5]} {missing[:5]}")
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

    keys, formulas, encoded, graphs = [], [], [], []
    gate_error = 0.0
    with torch.inference_mode(), autocast:
        for batch in tqdm(data.val_dataloader(), desc="encode"):
            batch = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            tokens = model.encoder(batch)
            strengths = tokens.logits.float().sigmoid().gather(1, tokens.chosen)
            fixed = torch.sigmoid(
                predictor.gate_slope * (strengths - predictor.gate_centre)
            )
            gate_error = max(
                gate_error,
                (tokens.detection.sigmoid() - fixed).abs().max().item(),
            )
            for row, group in enumerate(batch["groups"].tolist()):
                keys.append(
                    (
                        dataset.group_libraries[group],
                        int(dataset.group_structures[group]),
                    )
                )
                formulas.append(batch["formulas"][row].cpu().numpy())
                atom_mask = batch["atom_mask"][row]
                graphs.append(
                    (
                        batch["atoms"][row][atom_mask].cpu().numpy(),
                        batch["hydrogens"][row][atom_mask].cpu().numpy(),
                    )
                )
                keep = ~tokens.padding[row]
                encoded.append(tokens.values[row][keep])
    print(f"gate − fixed gate: max abs difference {gate_error:.3e}", flush=True)
    if gate_error != 0:
        raise ValueError("the gate differs from the fixed gate")
    formulas = np.stack(formulas).astype(np.int64)
    structures = np.array([structure for _, structure in keys])
    truths, mismatched = true_hydrogens(graphs, structures, formulas)
    nearest = np.array([data.nearest[structure] for structure in structures])
    novel = nearest < RELATIVE_SIMILARITY
    atoms_count = formulas[:, 1:].sum(axis=1)
    width = max(len(values) for values in encoded)
    values = torch.zeros(
        len(encoded), width, encoded[0].shape[1], dtype=encoded[0].dtype, device=device
    )
    padding = torch.ones(len(encoded), width, dtype=torch.bool, device=device)
    for row, value in enumerate(encoded):
        values[row, : len(value)] = value
        padding[row, : len(value)] = False
    tokens = SpectrumTokens(values, padding)
    del encoded
    answers = [data.metric_keys[structure] for structure in structures]
    samples = config.generation.validation_samples
    owners = np.repeat(np.arange(len(keys)), samples)
    order = np.argsort(atoms_count[owners], kind="stable")
    owners = owners[order]
    size = config.generation.sample_batch
    steps = model.diffusion.steps
    rows = {}
    curves = {}
    for condition in CONDITIONS:
        torch.manual_seed(config.seed)
        collectors = [Collector(formula[None], config) for formula in formulas]
        reader = GraphReader(collectors, config.fingerprint)
        curve = torch.zeros(len(keys), steps, device=device)
        ends = torch.zeros(len(keys), 2, device=device)
        for start in tqdm(range(0, len(owners), size), desc=condition, mininterval=10):
            owned = owners[start : start + size]
            part = formulas[owned]
            atoms, mask, tensors = atom_tensors(part, device)
            truth = torch.zeros_like(atoms)
            for row, owner in enumerate(owned):
                truth[row, : atoms_count[owner]] = torch.from_numpy(truths[owner])
            index = torch.from_numpy(owned).to(device)
            with autocast:
                bonds, exact, constrained = denoise(
                    model,
                    tokens.select(index),
                    atoms,
                    mask,
                    tensors,
                    truth,
                    condition == "true-h",
                )
            curve.index_add_(0, index, exact.float())
            ends.index_add_(0, index, constrained.float())
            collect_graphs(reader.recorders, owned, part, atoms, mask, bonds, "graph")
            reader.submit()
        reader.drain()
        results = [collector.result() for collector in collectors]
        curve = (curve / samples).cpu().numpy()
        ends = (ends / samples).cpu().numpy()
        curves[condition] = {
            step: (curve[:, steps - step].mean(), (curve[:, steps - step] > 0).mean())
            for step in CURVE_STEPS
        }
        frame = pl.DataFrame(
            {
                "library": [library for library, _ in keys],
                "structure": structures,
                "nearest": nearest,
                "novel": novel,
                "atoms": atoms_count,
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
                "matched": [result.matched for result in results],
                "h_exact_first": curve[:, 0],
                "h_exact_last": curve[:, -1],
                "h_constrained_first": ends[:, 0],
                "h_constrained_last": ends[:, 1],
            }
        )
        frame.write_parquet(run_dir / f"rows-{condition}.parquet")
        pl.DataFrame(
            {"structure": structures}
            | {f"step_{steps - column}": curve[:, column] for column in range(steps)}
        ).write_parquet(run_dir / f"hydrogen-curve-{condition}.parquet")
        rows[condition] = frame
        print(
            f"{condition:>8s}  found {frame['found'].mean():.4f}  "
            f"p̂ {frame['truth_rate'].mean():.4f}",
            flush=True,
        )
    extra = [
        f"checkpoint {args.checkpoint}",
        (
            f"molecules {len(keys)}  novel {int(novel.sum())}  samples {samples}  "
            f"sample batch {size}  seed {config.seed}"
        ),
        f"gate − fixed gate max abs difference {gate_error:.1e}",
        f"molecules whose per-atom true hydrogens do not sum to the formula: {mismatched}",
    ]
    summary = summarise(rows, novel, curves, extra)
    (run_dir / "summary.md").write_text(summary + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
