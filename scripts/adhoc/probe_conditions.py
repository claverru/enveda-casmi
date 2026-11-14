import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from torch import nn
from tqdm import tqdm

from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import (
    INTENSITIES,
    LABELS,
    MZS,
    SPECTRA,
    STRUCTURES,
    batch_to,
    spectrum_tensors,
)

TRAIN_SPECTRA = 200_000
FOLD_SPECTRA = 50_000
ENCODE_BATCH = 2048
PROBE_BATCH = 2048
EPOCHS = 10
LEARNING_RATE = 1e-3
HIDDEN = 512
ENERGY_QUANTILES = (0.2, 0.4, 0.6, 0.8)
ENCODER_PREFIX = "encoder."
TRAIN = "train"
SPLITS = {
    "validation": "fold-0 validation molecules",
    "fold": "other fold-0 structures, every library",
}
FEATURES = {
    "statistics": "peak count, precursor m/z, intensity entropy",
    "precursor": "precursor token",
    "pooled": "peak-token mean",
    "both": "precursor token + peak-token mean",
}
PROBES = ("linear", "mlp")
CLASS_TASKS = {
    "polarity": "polarity",
    "adduct": "adduct",
    "timstof": "timsTOF",
    "energy_bin": "energy bin",
}


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Acquisition-condition probe: embed about 200k training "
            "spectra and the fold-0 validation spectra with a GeMS-pretrained encoder.pt "
            "(SpectrumBackbone, every condition input set to GeMS's missing values), "
            "train linear and one-hidden-layer probes on the precursor token and the "
            "peak-token mean to predict polarity, adduct, timsTOF and collision energy, "
            "and report accuracy, macro-F1, R² and MAE on held-out structures against "
            "the majority class and against probes on peak count, precursor m/z and "
            "intensity entropy; writes metrics and a summary under the output root's "
            "run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="encoder.pt of an encoder pretraining")


def sample_spectra(config) -> pl.DataFrame:
    from enveda_casmi.data.spectra import NEGATIVE_ADDUCT_IDS, POSITIVE_ADDUCT_IDS
    from enveda_casmi.training.lightning import fold_rows

    _, validation, _ = fold_rows(config, 0)
    held = validation.select("structure").unique()
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "split_hash"]
    ).select("structure", fold=pl.col("split_hash") % config.validation.fold_count)
    single = (pl.col("energy") >= 0) & (pl.col("energy_span") == 0)
    spectra = (
        pl.read_parquet(config.spectra_dir / SPECTRA)
        .join(pl.read_parquet(config.structures_dir / LABELS), on="normalized_smiles")
        .join(structures, on="structure")
        .filter(pl.col("count") >= config.spectra.min_peaks)
        .select(
            "row",
            "count",
            "structure",
            "precursor_mz",
            polarity=pl.when(pl.col("adduct_id").is_in(POSITIVE_ADDUCT_IDS))
            .then(1)
            .when(pl.col("adduct_id").is_in(NEGATIVE_ADDUCT_IDS))
            .then(0)
            .otherwise(-1)
            .cast(pl.Int64),
            adduct=pl.col("adduct_id").cast(pl.Int64),
            timstof=pl.col("timstof").cast(pl.Int64),
            energy=pl.when(single).then(pl.col("energy")).otherwise(float("nan")),
            fold=pl.col("fold"),
        )
    )
    rest = spectra.filter(pl.col("fold") == 0).join(held, on="structure", how="anti")
    train = spectra.filter(pl.col("fold") != 0)
    parts = {
        TRAIN: train.sample(min(TRAIN_SPECTRA, train.height), seed=config.seed),
        "validation": spectra.join(held, on="structure", how="semi"),
        "fold": rest.sample(min(FOLD_SPECTRA, rest.height), seed=config.seed),
    }
    return pl.concat(
        [part.with_columns(split=pl.lit(name)) for name, part in parts.items()]
    ).sort("row")


def energy_bins(frame: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
    energies = frame["energy"].to_numpy()
    known = ~np.isnan(energies)
    train = known & (frame["split"] == TRAIN).to_numpy()
    edges = np.unique(np.quantile(energies[train], ENERGY_QUANTILES))
    bins = np.where(known, np.searchsorted(edges, energies, side="right"), -1)
    return frame.with_columns(energy_bin=pl.Series(bins.astype(np.int64))), edges


def load_backbone(path: Path, config):
    from enveda_casmi.modeling.encoder import SpectrumBackbone

    state = torch.load(path, map_location="cpu", weights_only=True)
    backbone = SpectrumBackbone(config)
    backbone.load_state_dict(
        {key.removeprefix(ENCODER_PREFIX): value for key, value in state.items()}
    )
    return backbone.eval()


def blind_arrays(config, frame: pl.DataFrame):
    from enveda_casmi.chemistry import OTHER_ADDUCT
    from enveda_casmi.data.gems import MISSING
    from enveda_casmi.data.spectra import SpectrumArrays

    directory = config.spectra_dir
    zeros = np.zeros(frame.height, dtype=np.float32)
    missing = np.full(frame.height, MISSING, dtype=np.float32)
    return SpectrumArrays(
        mzs=np.load(directory / MZS, mmap_mode="r"),
        intensities=np.load(directory / INTENSITIES, mmap_mode="r"),
        counts=frame["count"].to_numpy(),
        precursors=frame["precursor_mz"].to_numpy().astype(np.float32),
        energies=missing,
        energy_spans=zeros,
        signal_levels=missing,
        timstof=zeros,
        adducts=np.full(frame.height, OTHER_ADDUCT, dtype=np.int8),
        peak_shifts=zeros,
    )


@torch.inference_mode()
def encode(backbone, arrays, rows: np.ndarray, device) -> dict:
    out = {"statistics": [], "precursor": [], "pooled": []}
    for start in tqdm(range(0, len(rows), ENCODE_BATCH), desc="encode"):
        indices = np.arange(start, min(start + ENCODE_BATCH, len(rows)))
        batch = batch_to(spectrum_tensors(arrays, indices, rows[indices]), device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            peaks, padding, _, precursor = backbone.backbone_tokens(batch)
        valid = ~padding[:, 1:]
        counts = valid.sum(dim=1, keepdim=True)
        total = (peaks[:, 1:].float() * valid.unsqueeze(-1)).sum(dim=1)
        intensities = batch["intensities"].float() * valid
        shares = intensities / intensities.sum(dim=1, keepdim=True).clamp(min=1e-9)
        entropy = -(shares * shares.clamp(min=1e-12).log()).sum(dim=1)
        out["statistics"].append(
            torch.stack(
                [counts.squeeze(1).float(), batch["precursors"].float(), entropy], dim=1
            )
        )
        out["precursor"].append(precursor.float())
        out["pooled"].append(total / counts.clamp(min=1))
    features = {name: torch.cat(values) for name, values in out.items()}
    features["both"] = torch.cat([features["precursor"], features["pooled"]], dim=1)
    return features


def probe_loss(outputs, labels, energies, sizes: dict) -> torch.Tensor:
    loss = outputs.new_zeros(())
    start = 0
    for column, size in enumerate(sizes.values()):
        target = labels[:, column]
        known = (target >= 0).sum().clamp(min=1)
        loss = loss + (
            F.cross_entropy(
                outputs[:, start : start + size],
                target,
                ignore_index=-1,
                reduction="sum",
            )
            / known
        )
        start += size
    known = ~energies.isnan()
    error = F.smooth_l1_loss(outputs[:, -1], energies.nan_to_num(), reduction="none")
    return loss + (error * known).sum() / known.sum().clamp(min=1)


def fit(features, labels, energies, train, sizes: dict, kind: str, seed: int):
    torch.manual_seed(seed)
    width = features.shape[1]
    outputs = sum(sizes.values()) + 1
    if kind == "linear":
        model = nn.Linear(width, outputs)
    else:
        model = nn.Sequential(
            nn.Linear(width, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, outputs)
        )
    model.to(features.device)
    mean = features[train].mean(dim=0)
    scale = features[train].std(dim=0).clamp(min=1e-6)
    inputs = (features - mean) / scale
    steps = EPOCHS * math.ceil(len(train) / PROBE_BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(EPOCHS):
        order = train[torch.randperm(len(train), device=train.device)]
        for start in range(0, len(order), PROBE_BATCH):
            rows = order[start : start + PROBE_BATCH]
            loss = probe_loss(model(inputs[rows]), labels[rows], energies[rows], sizes)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
    with torch.inference_mode():
        return model(inputs)


def macro_f1(predicted: np.ndarray, truth: np.ndarray) -> float:
    scores = []
    for label in np.union1d(predicted, truth):
        hits = ((predicted == label) & (truth == label)).sum()
        scores.append(
            2 * hits / max((predicted == label).sum() + (truth == label).sum(), 1)
        )
    return float(np.mean(scores))


def class_metrics(predicted: np.ndarray, truth: np.ndarray) -> dict:
    keep = truth >= 0
    if not keep.any():
        return {"accuracy": float("nan"), "macro_f1": float("nan")}
    return {
        "accuracy": float((predicted[keep] == truth[keep]).mean()),
        "macro_f1": macro_f1(predicted[keep], truth[keep]),
    }


def energy_metrics(predicted: np.ndarray, truth: np.ndarray) -> dict:
    keep = ~np.isnan(truth)
    if keep.sum() < 2:
        return {"r2": float("nan"), "mae": float("nan")}
    error = predicted[keep] - truth[keep]
    spread = ((truth[keep] - truth[keep].mean()) ** 2).sum()
    return {
        "r2": float(1 - (error**2).sum() / max(spread, 1e-12)),
        "mae": float(np.abs(error).mean()),
    }


def score(name, kind, frame, classes: dict, energy: np.ndarray) -> list[dict]:
    rows = []
    for split in SPLITS:
        keep = (frame["split"] == split).to_numpy()
        metrics = {
            f"{task}_{metric}": value
            for task in CLASS_TASKS
            for metric, value in class_metrics(
                classes[task][keep], frame[task].to_numpy()[keep]
            ).items()
        }
        metrics |= {
            f"energy_{metric}": value
            for metric, value in energy_metrics(
                energy[keep], frame["energy"].to_numpy()[keep]
            ).items()
        }
        rows += [
            {
                "split": split,
                "features": name,
                "probe": kind,
                "metric": metric,
                "value": value,
            }
            for metric, value in metrics.items()
        ]
    return rows


def baseline(frame: pl.DataFrame) -> list[dict]:
    train = frame.filter(pl.col("split") == TRAIN)
    classes = {
        task: np.full(
            frame.height, train.filter(pl.col(task) >= 0)[task].mode().sort()[0]
        )
        for task in CLASS_TASKS
    }
    energy = np.full(frame.height, train["energy"].drop_nans().mean())
    return score("baseline", "majority / mean", frame, classes, energy)


def run_probes(frame: pl.DataFrame, features: dict, sizes: dict, seed: int):
    device = features["precursor"].device
    labels = torch.from_numpy(frame.select(list(CLASS_TASKS)).to_numpy()).to(device)
    train = torch.from_numpy(np.flatnonzero((frame["split"] == TRAIN).to_numpy())).to(
        device
    )
    energies = torch.from_numpy(frame["energy"].to_numpy()).float().to(device)
    centre = energies[train].nanmean()
    known = energies[train][~energies[train].isnan()]
    scale = known.std().clamp(min=1e-6)
    targets = (energies - centre) / scale
    rows = baseline(frame)
    for name, kind in tqdm(
        [(name, kind) for name in FEATURES for kind in PROBES], desc="probes"
    ):
        outputs = fit(features[name], labels, targets, train, sizes, kind, seed)
        classes = {}
        start = 0
        for task, size in sizes.items():
            classes[task] = outputs[:, start : start + size].argmax(dim=1).cpu().numpy()
            start += size
        energy = (outputs[:, -1] * scale + centre).cpu().numpy()
        rows += score(name, kind, frame, classes, energy)
    return pl.DataFrame(rows)


def metric_table(metrics: pl.DataFrame, split: str) -> list[str]:
    columns = {
        f"{task}_{metric}": f"{label} {title} ↑"
        for task, label in CLASS_TASKS.items()
        for metric, title in (("accuracy", "accuracy"), ("macro_f1", "macro-F1"))
    } | {"energy_r2": "energy R² ↑", "energy_mae": "energy MAE, eV ↓"}
    lines = [
        "| Features | probe | " + " | ".join(columns.values()) + " |",
        "|---|---|" + "---|" * len(columns),
    ]
    kept = metrics.filter(pl.col("split") == split)
    for (name, kind), rows in kept.group_by("features", "probe", maintain_order=True):
        values = dict(zip(rows["metric"], rows["value"], strict=True))
        cells = " | ".join(f"{values[column]:.4f}" for column in columns)
        lines.append(f"| {FEATURES.get(name, name)} | {kind} | {cells} |")
    return lines


def label_counts(frame: pl.DataFrame) -> list[str]:
    lines = [
        (
            "| Split | spectra | structures | polarity known | positive | timsTOF | "
            "single energy | energy mean, eV |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for split in (TRAIN, *SPLITS):
        part = frame.filter(pl.col("split") == split)
        polar = part.filter(pl.col("polarity") >= 0)
        energy = part["energy"].drop_nans()
        lines.append(
            f"| {split} | {part.height} | {part['structure'].n_unique()} | "
            f"{polar.height} | {polar['polarity'].mean():.3f} | "
            f"{part['timstof'].mean():.3f} | {len(energy)} | {energy.mean():.1f} |"
        )
    return lines


def probe(config, checkpoint: Path, run_dir: Path, device) -> str:
    from enveda_casmi.chemistry import ADDUCTS, OTHER_ADDUCT

    frame, edges = energy_bins(sample_spectra(config))
    backbone = load_backbone(checkpoint, config).to(device)
    arrays = blind_arrays(config, frame)
    features = encode(backbone, arrays, frame["row"].to_numpy(), device)
    sizes = {
        "polarity": 2,
        "adduct": OTHER_ADDUCT + 1,
        "timstof": 2,
        "energy_bin": len(edges) + 1,
    }
    metrics = run_probes(frame, features, sizes, config.seed)
    metrics.write_parquet(run_dir / "metrics.parquet")
    lines = [
        "# Acquisition-condition probe",
        "",
        f"encoder {checkpoint}",
        (
            "Embeddings come from the backbone with energy, energy span, signal level, "
            "timsTOF and adduct inputs at GeMS's missing values and no mass correction; "
            "the precursor m/z stays, as in GeMS. Probes: standardised inputs, linear "
            f"or one hidden layer of {HIDDEN}, one model per feature set with a head "
            f"per task, {EPOCHS} epochs of AdamW at {LEARNING_RATE}, seed {config.seed}."
        ),
        (
            "Labels from the prepared spectra table: adduct is its 10 named adducts "
            f"({', '.join(ADDUCTS)}) plus other; polarity is the named adduct's charge "
            "(other adducts carry none and are left out); timsTOF is its flag; energy "
            "is the mean collision energy of spectra with one known value (span 0), "
            f"binned at the training quantiles {', '.join(f'{e:g}' for e in edges)} eV."
        ),
        (
            f"Structure-disjoint splits: train is a sample of spectra of structures "
            f"outside fold 0; held-out sets are {SPLITS['validation']} (every spectrum "
            f"with at least {config.spectra.min_peaks} peaks, any adduct) and a sample "
            f"of {SPLITS['fold']}."
        ),
        "",
        *label_counts(frame),
    ]
    for split, title in SPLITS.items():
        lines += ["", f"## Held out: {title}", "", *metric_table(metrics, split)]
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    return summary


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    print(probe(config, args.checkpoint, run_dir, torch.device("cuda")), flush=True)


if __name__ == "__main__":
    main()
