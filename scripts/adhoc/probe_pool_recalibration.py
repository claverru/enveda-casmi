import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from torch import nn
from tqdm import tqdm

from enveda_casmi.config import load_config, parse_experiment_arguments

CONDITIONS = ("pred", "pool-recal", "strength-oracle")
TEMPERATURES = (1.0, 4.0, 16.0)
FEATURES = ("logit", "formula", *(f"pool T={t:g}" for t in TEMPERATURES))
POOL = "pretraining-4a732d200b2c"
FORMULA_MODEL = Path("analysis/novel-signal/formula_model.pt")
CAP = 20000
CLAMP = 9.0
FLOOR = 1e-4
FOLDS = 2
PAIR_BUDGET = 128 * 80 * 80
WORKERS = 16
TOLERANCE = 1e-3
PASS_SHARE = 0.2
SIZES = ("small", "medium", "large")


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "P0 premise gate of ELECTRA bit pretraining: encode fold-0 "
            "validation with a fine-tuned checkpoint's own encoder and kNN memory, then "
            "sample graphs from the true formula with the top-64 bit tokens at the "
            "model's strengths (pred), at a cross-fitted logistic of token logit, "
            "formula-only MLP logit and same-formula pool posterior (pool-recal), and "
            "at the truth (strength-oracle); writes per-molecule rows and a summary "
            "under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")


class FormulaPool:
    def __init__(self, directory: Path, seed: int):
        formulas = np.ascontiguousarray(np.load(directory / "formulas.npy"))
        self.dtype = formulas.dtype
        self.keys = formulas.view(np.dtype((np.void, formulas[0].nbytes))).ravel()
        self.order = np.argsort(self.keys, kind="stable")
        self.sorted = self.keys[self.order]
        self.offsets = np.load(directory / "fingerprint_on_bit_offsets.npy")
        self.bits = np.load(directory / "fingerprint_on_bits.npy", mmap_mode="r")
        self.random = np.random.default_rng(seed)

    def candidates(self, formula: np.ndarray) -> np.ndarray:
        key = np.ascontiguousarray(formula.astype(self.dtype)).view(self.keys.dtype)[0]
        low = np.searchsorted(self.sorted, key, "left")
        high = np.searchsorted(self.sorted, key, "right")
        rows = self.order[low:high]
        if len(rows) > CAP:
            rows = self.random.choice(rows, CAP, replace=False)
        return np.sort(rows)

    def posterior(
        self, formula: np.ndarray, logits: np.ndarray, indices: np.ndarray
    ) -> tuple[int, np.ndarray | None]:
        rows = self.candidates(formula)
        if not len(rows):
            return 0, None
        starts = self.offsets[rows]
        sizes = self.offsets[rows + 1] - starts
        ends = np.cumsum(sizes)
        positions = np.repeat(starts - ends + sizes, sizes) + np.arange(ends[-1])
        bits = self.bits[positions].astype(np.int64)
        owners = np.repeat(np.arange(len(rows)), sizes)
        scores = np.bincount(
            owners,
            weights=np.clip(logits, -CLAMP, CLAMP)[bits].astype(np.float64),
            minlength=len(rows),
        )
        slots = np.full(len(logits), -1)
        slots[indices] = np.arange(len(indices))
        slot = slots[bits]
        hit = slot >= 0
        marginals = []
        for temperature in TEMPERATURES:
            weights = np.exp((scores - scores.max()) / temperature)
            weights /= weights.sum()
            marginals.append(
                np.bincount(
                    slot[hit], weights=weights[owners[hit]], minlength=len(indices)
                )
            )
        return len(rows), np.clip(np.stack(marginals, axis=1), FLOOR, 1 - FLOOR)


def pool_features(
    pool: FormulaPool, formulas: np.ndarray, logits: np.ndarray, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros(len(formulas), dtype=np.int64)
    features = np.full((*indices.shape, len(TEMPERATURES)), np.nan, dtype=np.float32)
    for row in tqdm(range(len(formulas)), desc="pool", mininterval=10):
        counts[row], marginals = pool.posterior(
            formulas[row], logits[row], indices[row]
        )
        if marginals is not None:
            features[row] = np.log(marginals) - np.log1p(-marginals)
    return counts, features


def formula_features(formulas: np.ndarray) -> np.ndarray:
    f = formulas.astype(np.float32)
    h, c, n, o, fl, p, _, cl, br, i = f.T
    heavy = f[:, 1:].sum(1)
    dbe = c - (h + fl + cl + br + i) / 2 + n / 2 + p / 2 + 1
    cc = np.maximum(c, 1)
    extra = np.stack(
        [
            heavy,
            dbe,
            h / cc,
            o / cc,
            n / cc,
            (o + n) / np.maximum(heavy, 1),
            dbe / np.maximum(heavy, 1),
        ],
        1,
    )
    return np.concatenate(
        [
            f,
            np.log1p(f),
            (f > 0).astype(np.float32),
            extra,
            np.log1p(np.maximum(dbe, 0))[:, None],
        ],
        1,
    )


def formula_logits(path: Path, formulas: np.ndarray, indices: np.ndarray) -> np.ndarray:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    inputs = (formula_features(formulas) - saved["mean"]) / saved["std"]
    model = nn.Sequential(
        nn.Linear(inputs.shape[1], 512),
        nn.GELU(),
        nn.Linear(512, 512),
        nn.GELU(),
        nn.Linear(512, saved["state"]["4.bias"].shape[0]),
    )
    model.load_state_dict(saved["state"])
    with torch.no_grad():
        logits = model(torch.from_numpy(inputs.astype(np.float32))).numpy()
    return np.take_along_axis(logits, indices, axis=1)


def fit(features: torch.Tensor, labels: torch.Tensor, train, test):
    flat = features[train].reshape(-1, features.shape[-1])
    scaled = (features - flat.mean(0)) / (flat.std(0) + 1e-6)
    weight = torch.zeros(features.shape[-1], requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            scaled[train] @ weight + bias, labels[train]
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    return (scaled[test] @ weight + bias).detach(), weight.detach(), bias.detach()


def cross_fit(
    features: np.ndarray, labels: np.ndarray, folds: np.ndarray
) -> tuple[np.ndarray, list]:
    features = torch.from_numpy(features)
    labels = torch.from_numpy(labels.astype(np.float32))
    scores = torch.zeros(labels.shape)
    fitted = []
    for fold in range(FOLDS):
        test = torch.from_numpy(folds == fold)
        score, weight, bias = fit(features, labels, ~test, test)
        scores[test] = score
        fitted.append((weight.numpy(), float(bias)))
    return scores.sigmoid().numpy(), fitted


def structure_folds(structures: np.ndarray, seed: int) -> np.ndarray:
    unique, inverse = np.unique(structures, return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(unique)) % FOLDS)[inverse]


def token_auc(strengths: np.ndarray, labels: np.ndarray) -> np.ndarray:
    true = labels > 0
    pairs = true[:, :, None] & ~true[:, None, :]
    above = strengths[:, :, None] > strengths[:, None, :]
    tied = strengths[:, :, None] == strengths[:, None, :]
    wins = ((above + 0.5 * tied) * pairs).sum((1, 2))
    total = pairs.sum((1, 2))
    return np.where(total > 0, wins / np.maximum(total, 1), np.nan)


def chunks(widths: np.ndarray):
    first = 0
    while first < len(widths):
        last = first + 1
        while (
            last < len(widths) and (last + 1 - first) * widths[last] ** 2 <= PAIR_BUDGET
        ):
            last += 1
        yield first, last
        first = last


class Recorder:
    def __init__(self, owner: int, graphs: list):
        self.owner = owner
        self.graphs = graphs

    def add(self, atoms, bonds, formula, source) -> None:
        self.graphs.append((self.owner, atoms, bonds, formula, source))


def start_worker(config) -> None:
    from enveda_casmi.inference.generation import Collector

    global describer
    describer = Collector(np.zeros(0), config)


def describe_graph(graph):
    from rdkit import Chem

    from enveda_casmi.chemistry import molecule_from_graph
    from enveda_casmi.inference.plausibility import implausible

    molecule = molecule_from_graph(*graph)
    if molecule is None:
        return None
    smiles = Chem.MolToSmiles(molecule)
    return smiles, None if implausible(molecule) else describer.describe(smiles)


def bit_values(predictor, indices, strengths, dtype):
    strengths = strengths.unsqueeze(-1)
    values = predictor.embedding(indices) + predictor.strength(strengths.to(dtype))
    gate = torch.sigmoid(predictor.gate_slope * (strengths - predictor.gate_centre))
    return values * gate.to(values.dtype)


def mean_se(values: np.ndarray) -> tuple[float, float]:
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


def summarise(rows: dict, novel: np.ndarray, fitted: list, coverage: float) -> str:
    lines = [
        f"molecules {len(novel)}  novel {int(novel.sum())}  pool coverage {coverage:.3f}",
        *(
            f"fold {fold} logistic weights "
            + "  ".join(f"{name} {w:+.3f}" for name, w in zip(FEATURES, weight))
            + f"  bias {bias:+.3f}"
            for fold, (weight, bias) in enumerate(fitted)
        ),
        (
            "| Condition | found ↑ | p̂ ↑ | novel p̂ ↑ | relatives p̂ ↑ | token AUC ↑ | "
            "true strength ↑ | false strength ↓ |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, frame in rows.items():
        rate = frame["truth_rate"].to_numpy()
        lines.append(
            f"| {name} | {frame['found'].mean():.3f} | {rate.mean():.4f} | "
            f"{rate[novel].mean():.4f} | {rate[~novel].mean():.4f} | "
            f"{frame['token_auc'].drop_nans().mean():.3f} | "
            f"{frame['strength_true'].drop_nans().mean():.3f} | "
            f"{frame['strength_false'].drop_nans().mean():.3f} |"
        )
    shares = []
    for label, keep in (("p̂", np.ones_like(novel)), ("novel p̂", novel)):
        base = rows["pred"]["truth_rate"].to_numpy()[keep]
        gain, gain_se = mean_se(
            rows["pool-recal"]["truth_rate"].to_numpy()[keep] - base
        )
        room, room_se = mean_se(
            rows["strength-oracle"]["truth_rate"].to_numpy()[keep] - base
        )
        share = gain / room if room > 0 else float("nan")
        shares.append(share)
        lines.append(
            f"{label}: pool-recal − pred {gain:+.4f} ± {gain_se:.4f}  "
            f"strength-oracle − pred {room:+.4f} ± {room_se:.4f}  share {share:.2f}"
        )
    verdict = "pass" if all(share >= PASS_SHARE for share in shares) else "level"
    lines.append(f"gate (share ≥ {PASS_SHARE} on p̂ and novel p̂): {verdict}")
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

    keys, formulas, truths, logits, indices, predicted, spectra = ([] for _ in range(7))
    error = 0.0
    with torch.inference_mode(), autocast:
        for batch in tqdm(data.val_dataloader(), desc="encode"):
            batch = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            tokens = model.encoder(batch)
            chosen = tokens.logits.float().sigmoid().topk(TOP_BITS, dim=1)
            rebuilt = bit_values(
                predictor, chosen.indices, chosen.values, tokens.spectrum.values.dtype
            )
            error = max(
                error,
                (rebuilt.float() - tokens.values[:, -TOP_BITS:].float())
                .abs()
                .max()
                .item(),
            )
            dtype = tokens.spectrum.values.dtype
            for row, group in enumerate(batch["groups"].tolist()):
                keys.append(
                    (
                        dataset.group_libraries[group],
                        int(dataset.group_structures[group]),
                    )
                )
                formulas.append(batch["formulas"][row].cpu().numpy())
                truths.append(batch["fingerprints"][row].cpu().numpy())
                logits.append(tokens.logits[row].float().cpu().numpy())
                indices.append(chosen.indices[row].cpu().numpy())
                predicted.append(chosen.values[row].cpu().numpy())
                keep = ~tokens.spectrum.padding[row]
                spectra.append(tokens.spectrum.values[row][keep].float().cpu())
    print(f"rebuilt pred tokens: max abs error {error:.2e}", flush=True)
    if error > TOLERANCE:
        raise ValueError("bit-token reconstruction does not match the encoder")
    formulas = np.stack(formulas).astype(np.int64)
    truths = np.stack(truths) > 0
    logits = np.stack(logits)
    indices = np.stack(indices)
    predicted = np.stack(predicted)
    structures = np.array([structure for _, structure in keys])
    labels = np.take_along_axis(truths, indices, axis=1)
    token_logits = np.take_along_axis(logits, indices, axis=1)
    nearest = np.array([data.nearest[structure] for structure in structures])
    novel = nearest < RELATIVE_SIMILARITY
    atoms = formulas[:, 1:].sum(axis=1)
    sizes = [SIZES[(size >= SMALL_ATOMS) + (size >= LARGE_ATOMS)] for size in atoms]

    pool = FormulaPool(config.prepared_root / POOL, config.seed)
    counts, posterior = pool_features(pool, formulas, logits, indices)
    covered = counts > 0
    features = np.concatenate(
        [
            token_logits[..., None],
            formula_logits(
                config.paths.output_root.parent / FORMULA_MODEL, formulas, indices
            )[..., None],
            posterior,
        ],
        axis=-1,
    ).astype(np.float32)
    recalibrated, fitted = cross_fit(
        features[covered],
        labels[covered],
        structure_folds(structures, config.seed)[covered],
    )
    pooled = predicted.copy()
    pooled[covered] = recalibrated
    strengths = {
        "pred": predicted,
        "pool-recal": pooled,
        "strength-oracle": labels.astype(np.float32),
    }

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
    rows = {}
    for condition in CONDITIONS:
        torch.manual_seed(config.seed)
        collectors = [Collector(formula[None], config) for formula in formulas]
        jobs = []
        with torch.inference_mode(), autocast:
            values = bit_values(
                predictor,
                token_indices,
                torch.from_numpy(strengths[condition].astype(np.float32)).to(device),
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
        true_count = labels.sum(axis=1)
        frame = pl.DataFrame(
            {
                "library": [library for library, _ in keys],
                "structure": structures,
                "nearest": nearest,
                "atoms": atoms,
                "size": sizes,
                "pool_candidates": counts,
                "true_tokens": true_count,
                "token_auc": token_auc(strength, labels),
                "strength_true": np.where(
                    true_count > 0,
                    (strength * labels).sum(axis=1) / np.maximum(true_count, 1),
                    np.nan,
                ),
                "strength_false": np.where(
                    true_count < TOP_BITS,
                    (strength * ~labels).sum(axis=1)
                    / np.maximum(TOP_BITS - true_count, 1),
                    np.nan,
                ),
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
    summary = summarise(rows, novel, fitted, covered.mean())
    (run_dir / "summary.md").write_text(summary + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
