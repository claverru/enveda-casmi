import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import TEST_ADDUCT_IDS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.dataset import INTENSITIES, MAX_SPECTRA, MZS
from enveda_casmi.data.spectra import SpectrumArrays, mass_corrections
from enveda_casmi.mist.model import Mist
from enveda_casmi.modular.bundles import bank_memory
from enveda_casmi.modular.fingerprints import group_spectra
from enveda_casmi.modular.fp_union import (
    FORMULA_WIDTH,
    BitRefiner,
    ContextGate,
    base_logits,
    clipped_logit,
)
from enveda_casmi.modular.joint import JointModel
from enveda_casmi.provenance import sha256_file, write_manifest
from enveda_casmi.training.splits import (
    HOLD_OUT_ROLE,
    LABELLED_SOURCE,
    TRAINING_ROLE,
    corrected_adducts,
    fold_blocks,
    fold_role_table,
    measured_spectra,
)

sys.path.insert(0, str(Path(__file__).parent))
from eval_fp_max import (
    MIST_BLOCK,
    SpectraSet,
    bench_blocks,
    checkpoint_config,
    excluded_structures,
)
from finetune_mist import validate_manifest_fold

REFINER_BATCH = 256
KIND = "fp-max-oof"


class OofDumpCLI(CLISettings):
    model_config = describe(
        "Dump full fold hold-out OOF fingerprint predictions (Stage E) over all "
        "fold-k hold-out structures using locked Stage-A encoder + MIST + Stage-C "
        "oof-refiner.pt, copying exact outer-fold OOF logits verbatim from "
        "oof_logits.npz where present and predicting the remaining hold-out "
        "structures with the 5-fold BitRefiner ensemble on a strictly masked kNN bank"
    )

    fold: int = Field(ge=0, description="Validation fold held out (0..fold_count-1)")
    checkpoint: Path = Field(description="Stage-A encoder WiSE-FT checkpoint")
    mist: Path = Field(description="Standalone Mist.load WiSE-FT checkpoint")
    oof_refiner: Path = Field(
        description="Stage-C oof-refiner directory or oof-refiner.pt file"
    )
    annotations: Path = Field(
        description="Stage-A mist-annot or joint-annot cache directory for fold-leak check"
    )
    output: Path = Field(
        description="Directory to write oof_full.npz, meta.parquet and manifest.json"
    )

    def cli_cmd(self) -> None:
        run(self)


def resolve_refiner_paths(path: Path) -> tuple[Path, Path]:
    if path.is_dir():
        refiner_pt = path / "oof-refiner.pt"
        oof_npz = path / "oof_logits.npz"
    else:
        refiner_pt = path
        oof_npz = path.parent / "oof_logits.npz"
    if not refiner_pt.exists():
        raise FileNotFoundError(refiner_pt)
    if not oof_npz.exists():
        raise FileNotFoundError(oof_npz)
    return refiner_pt, oof_npz


def load_refiners(
    refiner_pt: Path, expected_fold: int, device: torch.device
) -> tuple[list[ContextGate], list[BitRefiner]]:
    saved = torch.load(refiner_pt, map_location="cpu", weights_only=False)
    if "fold" in saved and saved["fold"] != expected_fold:
        raise ValueError(
            f"{refiner_pt} was trained for fold {saved['fold']}, not {expected_fold}"
        )
    gates, refiners = [], []
    shares = saved["shares"]
    marginal = saved["marginal"]
    for mean, scale, g_state, r_state in zip(
        saved["means"],
        saved["scales"],
        saved["gates"],
        saved["refiners"],
        strict=True,
    ):
        gate = ContextGate(mean, scale)
        gate.load_state_dict(g_state)
        refiner = BitRefiner(shares, marginal)
        refiner.load_state_dict(r_state)
        gates.append(gate.to(device).eval())
        refiners.append(refiner.to(device).eval())
    return gates, refiners


def build_holdout_spectra_set(
    config,
    held_roles: pl.DataFrame,
    masked_structures: np.ndarray,
) -> tuple[SpectraSet, np.ndarray]:
    measured = measured_spectra(config)
    corr = mass_corrections(
        corrected_adducts(measured, config.spectra.max_precursor_error_ppm).join(
            held_roles.select(pl.col("structure").cast(measured["structure"].dtype)),
            on="structure",
        )
    )
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    strict = corr.filter(
        pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
        pl.col("count") >= config.spectra.min_peaks,
        error <= config.spectra.max_precursor_error_ppm,
    )
    strict_structs = strict.select("structure").unique()
    fallback = corr.join(strict_structs, on="structure", how="anti").filter(
        pl.col("count") > 0
    )
    chosen_spec = (
        pl.concat([strict, fallback])
        .sort("structure", "row")
        .with_row_index("local_pos")
    )
    places_df = (
        chosen_spec.group_by("structure")
        .agg(
            pl.col("local_pos").head(MAX_SPECTRA),
            pl.col("neutral_mass")
            .filter(pl.col("neutral_mass").is_finite() & (pl.col("neutral_mass") > 0))
            .median()
            .fill_null(
                pl.col("precursor_mz")
                .cast(pl.Float64)
                .filter(
                    pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0)
                )
                .median()
            )
            .alias("neutral_mass"),
        )
        .sort("structure")
    )
    spec_rows = chosen_spec["row"].to_numpy()
    arrays = SpectrumArrays(
        mzs=np.asarray(
            np.load(config.spectra_dir / MZS, mmap_mode="r")[spec_rows],
            dtype=np.float32,
        ),
        intensities=np.asarray(
            np.load(config.spectra_dir / INTENSITIES, mmap_mode="r")[spec_rows],
            dtype=np.float32,
        ),
        counts=chosen_spec["count"].to_numpy(),
        precursors=(
            chosen_spec["precursor_mz"].to_numpy()
            + chosen_spec["precursor_shift"].to_numpy()
        ).astype(np.float32),
        energies=chosen_spec["energy"].to_numpy(),
        energy_spans=chosen_spec["energy_span"].to_numpy(),
        signal_levels=chosen_spec["signal_level"].to_numpy(),
        timstof=chosen_spec["timstof"].to_numpy(),
        adducts=chosen_spec["adduct_id"].to_numpy(),
        peak_shifts=chosen_spec["peak_shift"].to_numpy(),
    )
    struct_to_row = {
        int(s): idx for idx, s in enumerate(held_roles["structure"].to_list())
    }
    with_spec_structs = [int(s) for s in places_df["structure"].to_list()]
    with_spec_rows = np.array(
        [struct_to_row[s] for s in with_spec_structs], dtype=np.int64
    )
    positions = [
        np.asarray(pos, dtype=np.int64) for pos in places_df["local_pos"].to_list()
    ]
    spectra_set = SpectraSet()
    spectra_set.arrays = arrays
    spectra_set.mids = [f"oof::fold{config.validation.fold}::{s}" for s in with_spec_structs]
    spectra_set.positions = positions
    masses = places_df["neutral_mass"].to_numpy().astype(np.float64)
    if not (np.isfinite(masses).all() and (masses > 0).all()):
        raise ValueError("non-finite or non-positive neutral_mass in hold-out spectra")
    spectra_set.masses = masses
    spectra_set.grouped = group_spectra(arrays, positions)
    spectra_set.masked_structures = masked_structures
    return spectra_set, with_spec_rows


@torch.no_grad()
def predict_block_logits(
    gates: list[ContextGate],
    refiners: list[BitRefiner],
    block,
    device: torch.device,
) -> np.ndarray:
    n = len(block.encoder_logits)
    acc = torch.zeros_like(block.encoder_logits, dtype=torch.float32, device=device)
    for gate, refiner in zip(gates, refiners, strict=True):
        parts = []
        for start in range(0, n, REFINER_BATCH * 4):
            stop = min(start + REFINER_BATCH * 4, n)
            one, enc, mist = gate(
                block.encoder_logits[start:stop].to(device),
                block.mist[start:stop].to(device),
                block.context[start:stop].to(device),
                block.has_mist[start:stop].to(device),
            )
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = refiner(
                    one,
                    enc,
                    mist,
                    block.formula[start:stop].to(device).float(),
                    gate.normalized(block.context[start:stop].to(device)),
                ).float()
            parts.append(logits)
        acc.add_(torch.cat(parts))
    return (acc / len(refiners)).half().cpu().numpy()


def run(cli: OofDumpCLI) -> None:
    started = time.perf_counter()
    device = torch.device("cuda")
    refiner_pt, oof_npz = resolve_refiner_paths(cli.oof_refiner)
    config = checkpoint_config(cli.checkpoint)
    if config.validation.fold != cli.fold:
        raise ValueError(
            f"{cli.checkpoint} was trained for fold {config.validation.fold}, not {cli.fold}"
        )
    validate_manifest_fold(cli.annotations, cli.fold)

    roles = fold_role_table(config, cli.fold).filter(pl.col("source") == LABELLED_SOURCE)
    held_roles = roles.filter(pl.col("role") == HOLD_OUT_ROLE).sort("structure")
    train_roles = roles.filter(pl.col("role") == TRAINING_ROLE)
    train_structure_overlap = len(
        set(held_roles["structure"].to_list()) & set(train_roles["structure"].to_list())
    )
    train_block_overlap = len(
        set(fold_blocks(held_roles).to_list()) & set(fold_blocks(train_roles).to_list())
    )
    annot_structs = pl.read_parquet(
        cli.annotations / "rows.parquet", columns=["structure"]
    )
    annotations_structure_overlap = len(
        set(held_roles["structure"].to_list())
        & set(annot_structs["structure"].to_list())
    )
    if train_structure_overlap or train_block_overlap or annotations_structure_overlap:
        raise ValueError(
            json.dumps(
                {
                    "train_structure_overlap": train_structure_overlap,
                    "train_block_overlap": train_block_overlap,
                    "annotations_structure_overlap": annotations_structure_overlap,
                }
            )
        )

    ood_path = config.paths.data_root / "prepared/bench-ood-keys/keys.parquet"
    ood_blocks = (
        set(pl.read_parquet(ood_path)["ik14"].drop_nulls().to_list())
        if ood_path.exists()
        else set()
    )
    banned = set(fold_blocks(held_roles).to_list()) | bench_blocks() | ood_blocks
    excluded = excluded_structures(config, banned, fold=cli.fold)
    masked_arr = excluded["structure"].to_numpy()
    spectra_set, with_spec_rows = build_holdout_spectra_set(
        config, held_roles, masked_arr
    )

    joint = JointModel.load(cli.checkpoint, config, False)
    joint.model.denoiser = None
    joint.model.diffusion = None
    joint.fingerprint = Mist.load(cli.mist, device)
    joint.to(device).eval()
    bank_memory(joint, config, device, excluded)

    owners = joint.model.encoder.memory.owners
    excluded_t = torch.from_numpy(masked_arr.copy()).to(owners.device).long()
    bank_overlap = int(torch.isin(owners.long(), excluded_t).sum())
    if bank_overlap != 0:
        raise ValueError(f"bank_overlap={bank_overlap}")
    bank_spectra_kept = int((owners >= 0).sum())

    gates, refiners = load_refiners(refiner_pt, cli.fold, device)
    stage_c = np.load(oof_npz)
    stage_c_structs = stage_c["structures"].tolist()
    stage_c_map = {int(s): i for i, s in enumerate(stage_c_structs)}
    stage_c_logits = stage_c["logits"]
    held_struct_list = [int(s) for s in held_roles["structure"].to_list()]
    held_struct_set = set(held_struct_list)
    if not set(stage_c_map.keys()).issubset(held_struct_set):
        raise ValueError("stage_c structures not subset of fold hold-out structures")

    n = held_roles.height
    bits = config.fingerprint.bits
    marginal_logit = (
        clipped_logit(joint.model.encoder.memory.marginal().float().clamp(1e-4, 1 - 1e-4))
        .half()
        .cpu()
        .numpy()
    )
    encoder_logits = np.broadcast_to(marginal_logit, (n, bits)).copy()
    static_logits = encoder_logits.copy()
    oof_refiner_logits = encoder_logits.copy()
    mist_probs = np.zeros((n, bits), dtype=np.float16)
    has_mist = np.zeros(n, dtype=bool)
    formula_logits = np.zeros((n, FORMULA_WIDTH), dtype=np.float16)
    has_spectra = np.zeros(n, dtype=bool)
    in_refiner_oof = np.zeros(n, dtype=bool)

    saved_owners, _ = spectra_set.masked_owners(joint)
    try:
        with torch.no_grad():
            for start in tqdm(
                range(0, len(with_spec_rows), MIST_BLOCK), desc=f"oof-f{cli.fold}"
            ):
                stop = min(start + MIST_BLOCK, len(with_spec_rows))
                block = spectra_set.encoded_block(joint, device, start)
                row_ids = with_spec_rows[start:stop]
                has_spectra[row_ids] = True
                encoder_logits[row_ids] = block.encoder_logits.half().cpu().numpy()
                mist_probs[row_ids] = block.mist.half().cpu().numpy()
                has_mist[row_ids] = block.has_mist.cpu().numpy().astype(bool)
                formula_logits[row_ids] = block.formula.half().cpu().numpy()
                static = base_logits(block.encoder_logits, block.mist, block.has_mist)
                static_logits[row_ids] = static.half().cpu().numpy()
                ens = predict_block_logits(gates, refiners, block, device)
                oof_refiner_logits[row_ids] = ens
                for row_id in row_ids:
                    s_id = held_struct_list[int(row_id)]
                    idx = stage_c_map.get(s_id)
                    if idx is not None:
                        oof_refiner_logits[row_id] = stage_c_logits[idx]
                        in_refiner_oof[row_id] = True
    finally:
        joint.model.encoder.memory.owners.copy_(saved_owners)

    if int(in_refiner_oof.sum()) != len(stage_c_map):
        raise ValueError(
            f"copied {int(in_refiner_oof.sum())} stage_c rows, expected {len(stage_c_map)}"
        )

    structures_arr = held_roles["structure"].to_numpy().astype(np.int32)
    metric_key_arr = held_roles["metric_key"].to_numpy()
    novel_arr = held_roles["novel"].fill_null(False).to_numpy().astype(bool)
    coconut_arr = held_roles["coconut"].fill_null(False).to_numpy().astype(bool)

    for name, arr in (
        ("encoder_logits", encoder_logits),
        ("static_logits", static_logits),
        ("oof_refiner_logits", oof_refiner_logits),
        ("mist_probs", mist_probs),
        ("formula_logits", formula_logits),
    ):
        if not np.isfinite(arr).all():
            raise ValueError(f"non-finite values in {name}")

    cli.output.mkdir(parents=True, exist_ok=True)
    npz_path = cli.output / "oof_full.npz"
    np.savez(
        npz_path,
        structures=structures_arr,
        metric_key=metric_key_arr,
        encoder_logits=encoder_logits,
        static_logits=static_logits,
        oof_refiner_logits=oof_refiner_logits,
        mist_probs=mist_probs,
        has_mist=has_mist,
        formula_logits=formula_logits,
        has_spectra=has_spectra,
        in_refiner_oof=in_refiner_oof,
        novel=novel_arr,
        coconut=coconut_arr,
    )

    meta_path = cli.output / "meta.parquet"
    meta = held_roles.select(
        "structure",
        "metric_key",
        "smiles",
        "mass",
        "novel",
        "coconut",
        "enamine",
        "massspecgym_train",
        "np_examples",
        "inner_fold",
        "nearest",
    ).with_columns(
        pl.lit(cli.fold, dtype=pl.Int8).alias("fold"),
        pl.Series("has_spectra", has_spectra),
        pl.Series("has_mist", has_mist),
        pl.Series("in_refiner_oof", in_refiner_oof),
    )
    meta.write_parquet(meta_path)

    write_manifest(
        cli.output,
        KIND,
        {
            "fold": cli.fold,
            "structures_total": int(n),
            "with_spectra": int(has_spectra.sum()),
            "without_spectra": int((~has_spectra).sum()),
            "with_mist": int(has_mist.sum()),
            "in_refiner_oof": int(in_refiner_oof.sum()),
            "novel_count": int(novel_arr.sum()),
            "coconut_count": int(coconut_arr.sum()),
            "train_structure_overlap": train_structure_overlap,
            "train_block_overlap": train_block_overlap,
            "annotations_structure_overlap": annotations_structure_overlap,
            "bank_overlap": bank_overlap,
            "bank_spectra_kept": bank_spectra_kept,
            "excluded_structures": int(excluded.height),
            "oof_full_npz_sha256": sha256_file(npz_path),
            "meta_parquet_sha256": sha256_file(meta_path),
            "checkpoint_sha256": sha256_file(cli.checkpoint),
            "mist_sha256": sha256_file(cli.mist),
            "oof_refiner_sha256": sha256_file(refiner_pt),
            "seconds": round(time.perf_counter() - started, 1),
        },
        [
            str(cli.checkpoint.expanduser().resolve()),
            str(cli.mist.expanduser().resolve()),
            str(refiner_pt.expanduser().resolve()),
            str(oof_npz.expanduser().resolve()),
            str(cli.annotations.expanduser().resolve()),
        ],
    )


if __name__ == "__main__":
    CliApp.run(OofDumpCLI)
