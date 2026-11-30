import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    FINGERPRINTS,
    INTENSITIES,
    MAX_SPECTRA,
    MZS,
    MoleculeDataset,
    batch_to,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import SpectrumArrays, mass_corrections
from enveda_casmi.mist.model import Mist
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modular.fingerprints import filtered_mist_fingerprints, group_spectra
from enveda_casmi.modular.formulas import FORMULA_TOP, formula_state
from enveda_casmi.modular.joint import (
    REBUILT_BUFFERS,
    JointModel,
    mist_weights,
    strip_removed_config,
)
from enveda_casmi.training.pretraining import DECODER_PREFIXES
from enveda_casmi.training.runs import configure_process
from enveda_casmi.training.splits import (
    HOLD_OUT_ROLE,
    LABELLED_SOURCE,
    bank_rows,
    fold_roles,
    role_rows,
)

BATCH_MOLECULES = 32
MIST_BATCH = 512
SCORE_ROWS = 16384
BLEND_EPS = 1e-6


class FitMistCalibrationCLI(CLISettings):
    model_config = describe(
        "Fit 2-parameter Platt scaling (a, b) for MIST probabilities on the fold's "
        "validation read molecules (hold-out, outside the MassSpecGym train fold, "
        "with decoys in --lists; kNN memory of the training rows only), minimizing "
        "Bernoulli BCE, and sweep the calibrated probability and log-odds blends "
        "with the encoder over the MIST weight on BCE and same-formula isomer RR; "
        "writes blend.json (always the fitted a and b) and calibration-report.json"
    )

    encoder: Path = Field(
        description="Clean encoder Lightning checkpoint, or a train_joint_pipeline.py checkpoint (its encoder)"
    )
    mist: Path = Field(
        description="Fine-tuned MIST checkpoint, or a train_joint_pipeline.py checkpoint (its MIST)"
    )
    output: Path = Field(description="Output directory for blend.json and report")
    lists: Path = Field(
        default=Path("outputs/experiments/mist-read-fold"),
        description="Folder of build_mist_read_fold.py for isomer RR sweep",
    )
    fold: int | None = Field(default=None, ge=0, description="Validation fold")
    device: str = Field(default="cuda", description="Torch device")
    threads: int = Field(default=4, description="Torch CPU threads")

    def cli_cmd(self) -> None:
        run(self)


def load_models(
    encoder_path: Path, mist_path: Path, device: torch.device
) -> tuple[JointModel, ExperimentConfig]:
    saved = torch.load(encoder_path, map_location="cpu", weights_only=False, mmap=True)
    resolved = strip_removed_config(saved["hyper_parameters"]["config"])
    config = ExperimentConfig.model_validate(
        resolved | {"trainer": resolved["trainer"] | {"num_workers": 0}}
    )
    model = MoleculeModel(config)
    prefix = (
        "joint.model."
        if any(name.startswith("joint.model.") for name in saved["state_dict"])
        else "model."
    )
    encoder_state = {
        name.removeprefix(prefix): value
        for name, value in saved["state_dict"].items()
        if name.startswith(prefix)
        and not name.removeprefix(prefix).startswith(DECODER_PREFIXES)
        and not name.endswith(REBUILT_BUFFERS)
    }
    loaded = model.load_state_dict(encoder_state, strict=False)
    missing = [
        name
        for name in loaded.missing_keys
        if not name.startswith(DECODER_PREFIXES) and not name.endswith(REBUILT_BUFFERS)
    ]
    if missing or loaded.unexpected_keys:
        raise ValueError(
            f"encoder weights differ: {missing[:5]} {loaded.unexpected_keys[:5]}"
        )
    model.encoder.memory.load_structures(config.structures_dir)
    mist: Mist = mist_weights(mist_path)
    joint = JointModel(model, mist, prior_only=False, fragment_tokens=False)
    joint.to(device).eval()
    return joint, config


def predict_validation(
    joint: JointModel,
    config: ExperimentConfig,
    val_rows: pl.DataFrame,
    structures: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    rows = mass_corrections(
        val_rows.filter(pl.col("structure").is_in(structures.tolist())).sort(
            "structure", "row"
        )
    )
    mzs = np.load(config.spectra_dir / MZS, mmap_mode="r")
    heights = np.load(config.spectra_dir / INTENSITIES, mmap_mode="r")
    idx = rows["row"].to_numpy()
    arrays = SpectrumArrays(
        mzs=mzs[idx],
        intensities=heights[idx],
        counts=rows["count"].to_numpy(),
        precursors=(
            rows["precursor_mz"].to_numpy() + rows["precursor_shift"].to_numpy()
        ).astype(np.float32),
        energies=rows["energy"].to_numpy(),
        energy_spans=rows["energy_span"].to_numpy(),
        signal_levels=rows["signal_level"].to_numpy(),
        timstof=rows["timstof"].to_numpy(),
        adducts=rows["adduct_id"].to_numpy(),
        peak_shifts=rows["peak_shift"].to_numpy(),
    )
    groups = (
        rows.with_row_index("position")
        .group_by("structure", maintain_order=True)
        .agg(
            pl.col("position").head(MAX_SPECTRA),
            (pl.col("neutral_mass") + pl.col("precursor_shift").cast(pl.Float64))
            .median()
            .alias("neutral_mass"),
        )
    )
    order_map = {int(s): i for i, s in enumerate(groups["structure"].to_list())}
    keep_indices = [order_map[int(s)] for s in structures if int(s) in order_map]
    groups = groups[keep_indices]
    if not groups.height:
        raise ValueError("no validation spectra match the requested structures")
    lists, enc_bits = [], []
    tolerance = config.generation.mass_tolerance_ppm
    encoder = joint.model.encoder
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
        for part in tqdm(list(groups.iter_slices(BATCH_MOLECULES)), desc="encoder"):
            positions = part["position"].to_list()
            flat = np.concatenate(positions)
            raw = spectrum_tensors(arrays, flat, flat)
            filtered_counts = (raw["mzs"] > 0).sum(dim=1).numpy()
            batch = batch_to(raw, device)
            sizes = [len(item) for item in positions]
            owners = np.repeat(np.arange(len(positions)), sizes)
            own_structures = part["structure"].to_numpy().astype(np.int64)
            batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
            batch |= token_layout(filtered_counts, owners, len(positions))
            batch["spectrum_structures"] = torch.from_numpy(own_structures[owners]).to(
                device
            )
            spectrum, _, logits, votes, _ = encoder.encode_molecule(batch)
            state = replace(
                formula_state(joint.model, spectrum, tolerance),
                tolerance_ppm=tolerance,
            )
            part_masses = torch.tensor(
                part["neutral_mass"].to_numpy(), dtype=torch.float64, device=device
            )
            lists.extend(state.lists(part_masses, votes, FORMULA_TOP))
            enc_bits.append(logits.float().sigmoid())
    found = group_spectra(arrays, groups["position"])
    mist_probs, has_mist = filtered_mist_fingerprints(
        joint.fingerprint, found, lists, MIST_BATCH, device
    )
    return (
        torch.cat(enc_bits).cpu(),
        torch.from_numpy(mist_probs).float(),
        groups["structure"].to_numpy().astype(np.int64),
        has_mist,
    )


def fit_platt(
    mist_probs: torch.Tensor, targets: torch.Tensor, device: torch.device
) -> tuple[float, float, float, float]:
    p = mist_probs.to(device).clamp(BLEND_EPS, 1.0 - BLEND_EPS)
    y = targets.to(device)
    raw_bce = float(F.binary_cross_entropy(p, y).item())
    logits = torch.logit(p)
    a = torch.tensor(1.0, device=device, requires_grad=True)
    b = torch.tensor(0.0, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * logits + b, y)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        cal_bce = float(F.binary_cross_entropy_with_logits(a * logits + b, y).item())
    return float(a.item()), float(b.item()), raw_bce, cal_bce


def calibrated_blend(
    encoder_probs: torch.Tensor,
    mist_probs: torch.Tensor,
    a: float,
    b: float,
    weight: float,
    mode: str,
) -> torch.Tensor:
    mist_logits = a * torch.logit(mist_probs.clamp(BLEND_EPS, 1.0 - BLEND_EPS)) + b
    if mode == "prob":
        return (1.0 - weight) * encoder_probs + weight * mist_logits.sigmoid()
    encoder_logits = torch.logit(encoder_probs.clamp(BLEND_EPS, 1.0 - BLEND_EPS))
    return ((1.0 - weight) * encoder_logits + weight * mist_logits).sigmoid()


def bernoulli_isomer_rr(
    probs: np.ndarray,
    structures: np.ndarray,
    candidates: pl.DataFrame,
    prints: np.ndarray,
) -> tuple[float, float]:
    places = {int(s): i for i, s in enumerate(structures.tolist())}
    chosen = candidates.filter(pl.col("structure").is_in(list(places)))
    if not chosen.height:
        return float("nan"), float("nan")
    owners = np.array([places[int(s)] for s in chosen["structure"].to_list()])
    positions = chosen["position"].to_numpy()
    p = np.clip(probs.astype(np.float64), BLEND_EPS, 1.0 - BLEND_EPS)
    log_odds = np.log(p) - np.log1p(-p)
    log_rest = np.log1p(-p).sum(axis=1)
    norms = np.linalg.norm(p, axis=1)
    bern_scores = np.empty(chosen.height, np.float64)
    cos_scores = np.empty(chosen.height, np.float64)
    for start in range(0, chosen.height, SCORE_ROWS):
        sl = slice(start, start + SCORE_ROWS)
        bits = np.unpackbits(prints[positions[sl]], axis=1).astype(np.float64)
        o = owners[sl]
        bern_scores[sl] = (bits * log_odds[o]).sum(axis=1) + log_rest[o]
        dots = (bits * p[o]).sum(axis=1)
        cos_scores[sl] = dots / np.maximum(np.sqrt(bits.sum(axis=1)) * norms[o], 1e-9)

    def rr_of(scores: np.ndarray) -> float:
        scored = chosen.select("structure", "slot").with_columns(
            score=pl.Series(scores)
        )
        truth = scored.filter(pl.col("slot") == 0).select("structure", truth="score")
        ranks = (
            scored.filter(pl.col("slot") > 0)
            .join(truth, on="structure")
            .group_by("structure")
            .agg(
                finite=pl.col("truth").first().is_finite(),
                rank=1 + (pl.col("score") >= pl.col("truth")).sum().cast(pl.Int64),
            )
            .with_columns(
                rr=pl.when(pl.col("finite")).then(1.0 / pl.col("rank")).otherwise(0.0)
            )
        )
        return float(ranks["rr"].mean())

    return rr_of(bern_scores), rr_of(cos_scores)


def run(cli: FitMistCalibrationCLI) -> None:
    configure_process(cli.threads)
    device = torch.device(cli.device)
    cli.output.mkdir(parents=True, exist_ok=True)
    joint, config = load_models(cli.encoder, cli.mist, device)
    fold = config.validation.fold if cli.fold is None else cli.fold
    _, val_rows, held = role_rows(config, fold=fold)
    molecules = (
        pl.read_parquet(cli.lists / "molecules.parquet")
        .filter(pl.col("decoys") > 0)
        .sort("structure")
    )
    candidates = pl.read_parquet(cli.lists / "candidates.parquet").with_row_index(
        "position"
    )
    prints = np.load(cli.lists / "fingerprints.npy", mmap_mode="r")
    unseen = fold_roles(config, fold).filter(
        pl.col("source") == LABELLED_SOURCE,
        pl.col("role") == HOLD_OUT_ROLE,
        ~pl.col("massspecgym_train"),
    )
    val_structures = (
        val_rows.select(pl.col("structure").cast(pl.Int64))
        .unique()
        .join(molecules.select(pl.col("structure").cast(pl.Int64)), on="structure")
        .join(unseen.select(pl.col("structure").cast(pl.Int64)), on="structure")[
            "structure"
        ]
        .to_numpy()
    )
    if not len(val_structures):
        raise ValueError(f"no validation molecules in fold {fold} overlap {cli.lists}")
    refresh_memory(
        joint.model.encoder,
        MoleculeDataset(bank_rows(config, held), config, training=False),
    )
    enc_probs, mist_probs, covered, has_mist = predict_validation(
        joint, config, val_rows, val_structures, device
    )
    if not has_mist.any():
        raise ValueError(
            f"no validation molecules in fold {fold} have MIST predictions"
        )
    keep = torch.from_numpy(has_mist)
    enc_probs = enc_probs[keep]
    mist_probs = mist_probs[keep]
    covered = covered[has_mist]
    packed = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")[covered]
    targets = torch.from_numpy(np.unpackbits(packed, axis=1).astype(np.float32))
    a, b, raw_mist_bce, cal_mist_bce = fit_platt(mist_probs, targets, device)
    if not (math.isfinite(a) and math.isfinite(b)) or cal_mist_bce > raw_mist_bce:
        raise ValueError(
            f"Platt fit failed: a={a} b={b} BCE {raw_mist_bce} -> {cal_mist_bce}"
        )
    enc_bce = float(
        F.binary_cross_entropy(
            enc_probs.clamp(BLEND_EPS, 1.0 - BLEND_EPS), targets
        ).item()
    )
    enc_bern_rr, enc_cos_rr = bernoulli_isomer_rr(
        enc_probs.numpy(), covered, candidates, prints
    )
    raw_mist_bern_rr, raw_mist_cos_rr = bernoulli_isomer_rr(
        mist_probs.numpy(), covered, candidates, prints
    )
    sweep = []
    for mode in ("prob", "logodds"):
        for w in (
            0.25,
            0.30,
            0.35,
            0.40,
            0.45,
            0.50,
            0.55,
            0.60,
            0.65,
            0.70,
            0.75,
            0.80,
            0.85,
        ):
            mixed = calibrated_blend(enc_probs, mist_probs, a, b, w, mode)
            bce = float(
                F.binary_cross_entropy(
                    mixed.clamp(BLEND_EPS, 1.0 - BLEND_EPS), targets
                ).item()
            )
            bern_rr, cos_rr = bernoulli_isomer_rr(
                mixed.numpy(), covered, candidates, prints
            )
            sweep.append(
                {
                    "mode": mode,
                    "calibrated": True,
                    "mist_a": a,
                    "mist_b": b,
                    "mist_weight": w,
                    "bce": round(bce, 6),
                    "bern_isomer_rr": round(bern_rr, 5),
                    "cos_isomer_rr": round(cos_rr, 5),
                }
            )
    if any(math.isnan(row["bern_isomer_rr"]) for row in sweep):
        raise ValueError(f"no isomer lists in {cli.lists} for the fitted molecules")
    best = max(sweep, key=lambda row: (row["bern_isomer_rr"], -row["bce"]))
    blend_json = {
        "mist_a": best["mist_a"],
        "mist_b": best["mist_b"],
        "mist_weight": best["mist_weight"],
        "mode": best["mode"],
    }
    report = {
        "fold": fold,
        "molecules": len(covered),
        "dropped_no_mist": int((~has_mist).sum()),
        "platt_a": a,
        "platt_b": b,
        "encoder_bce": enc_bce,
        "encoder_bern_isomer_rr": enc_bern_rr,
        "encoder_cos_isomer_rr": enc_cos_rr,
        "raw_mist_bce": raw_mist_bce,
        "cal_mist_bce": cal_mist_bce,
        "raw_mist_bern_isomer_rr": raw_mist_bern_rr,
        "raw_mist_cos_isomer_rr": raw_mist_cos_rr,
        "best": best,
        "sweep": sweep,
    }
    (cli.output / "blend.json").write_text(json.dumps(blend_json, indent=2))
    (cli.output / "calibration-report.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps({k: v for k, v in report.items() if k != "sweep"}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(FitMistCalibrationCLI)
