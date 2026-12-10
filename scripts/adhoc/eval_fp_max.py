import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from enveda_casmi.modular.fp_union import (
    FORMULA_WIDTH,
    BitRefiner,
    ContextGate,
    base_logits,
    clipped_logit,
    context_features,
    encoder_pass,
    mist_states,
    molecule_slice,
    spectrum_context,
)
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import (
    ELEMENT_IDS,
    TEST_ADDUCT_IDS,
    canonical_molecule,
    formula_counts,
    molecule_key,
    packed_fingerprint,
)
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    FINGERPRINTS,
    FORMULAS,
    INTENSITIES,
    MAX_SPECTRA,
    MZS,
    batch_to,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import (
    PEAK_COLUMNS,
    SpectrumArrays,
    mass_corrections,
    spectrum_arrays,
    spectrum_features,
)
from enveda_casmi.mist.model import Mist
from enveda_casmi.modular.bundles import bank_memory
from enveda_casmi.modular.fingerprints import group_spectra
from enveda_casmi.modular.formulas import FORMULA_TOP
from enveda_casmi.modular.joint import JointModel, load_memory, strip_removed_config
from enveda_casmi.training.splits import (
    HOLD_OUT_ROLE,
    LABELLED_SOURCE,
    corrected_adducts,
    fold_blocks,
    fold_role_table,
    measured_spectra,
)

HOLDOUT = Path("outputs/experiments/one-model-ranker/fold0-definitive-v2/holdout")
TEAM = Path("outputs/experiments/team-merge")
BENCHES = ("bench-main", "bench-ead-confirm")
STRUCTURES = Path("data/prepared/structures-v2-8b38dd6ea23b/structures.parquet")
COHORTS = ("out86_tz", "in86_tz_np", "f0_np_ex_clean", "f0_large_np")
COHORT_SIZE = 133
MAX_HEAVY = 75
OTHER_SAMPLE = 2000
SAMPLE_SEED = 20261209
HARD_KNN = 0.65
HEAVY_MASS = 500.0
NITROGEN = 2
MIST_BATCH = 256
MIST_BLOCK = 512
ENCODE_BATCH = 16
TOP_BITS = (64, 128)
CANDIDATES = FORMULA_TOP
BLEND_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
PLATT_STEPS = 200
SUITES = ("novel_coconut", "novel_other", "bench133")
STAGE_B_BATCH = 1024
WINNER_SLICES = (("novel_coconut/hard_knn", "cos"), ("bench133", "cos"))


def allowed(molecule: Chem.Mol) -> bool:
    if molecule.GetNumHeavyAtoms() > MAX_HEAVY or len(Chem.GetMolFrags(molecule)) != 1:
        return False
    return not any(
        a.GetSymbol() not in ELEMENT_IDS
        or a.GetFormalCharge()
        or a.GetNumRadicalElectrons()
        or a.GetIsotope()
        for a in molecule.GetAtoms()
    )


def load_external_cohort() -> tuple[list[dict], pl.DataFrame, set[str]]:
    def table(path: Path) -> pl.DataFrame:
        return pl.read_parquet(path).with_columns(pl.col("molecule_id").cast(pl.String))

    main, main_spectra = (
        table(TEAM / "bench-main/metadata.parquet"),
        table(TEAM / "bench-main/test.parquet"),
    )
    ead, ead_spectra = (
        table(TEAM / "bench-ead-confirm/metadata.parquet"),
        table(TEAM / "bench-ead-confirm/test.parquet"),
    )
    outside = pl.col("true_zero_leak") & ~pl.col("in_86m_pool_rdkit26")
    inside = (
        pl.col("true_zero_leak") & pl.col("coconut") & pl.col("in_86m_pool_rdkit26")
    )
    cohort, frames, seen = [], [], set()
    for tag, rows, spectra in (
        ("out86_tz", main.filter(outside), main_spectra),
        ("out86_tz", ead.filter(outside), ead_spectra),
        ("in86_tz_np", main.filter(inside), main_spectra),
        ("in86_tz_np", ead.filter(inside), ead_spectra),
    ):
        kept = []
        for row in rows.iter_rows(named=True):
            molecule = canonical_molecule(row["smiles"])
            if molecule is None or not allowed(molecule):
                continue
            key = molecule_key(molecule)
            if key is None or key in seen:
                continue
            seen.add(key)
            cohort.append(
                {
                    "mid": f"{tag}::{row['molecule_id']}",
                    "tag": tag,
                    "smiles": Chem.MolToSmiles(molecule),
                    "key": key,
                    "ik14": Chem.MolToInchiKey(molecule)[:14],
                    "formula": formula_counts(molecule).astype(np.int16),
                }
            )
            kept.append(str(row["molecule_id"]))
        if kept:
            frames.append(
                spectra.filter(pl.col("molecule_id").is_in(kept))
                .select(["molecule_id", *PEAK_COLUMNS])
                .with_columns(
                    (pl.lit(f"{tag}::") + pl.col("molecule_id")).alias("molecule_id")
                )
            )
    return cohort, pl.concat(frames, how="vertical_relaxed"), seen


def load_cohort() -> tuple[list[dict], pl.DataFrame]:
    def table(path: Path) -> pl.DataFrame:
        return pl.read_parquet(path).with_columns(pl.col("molecule_id").cast(pl.String))

    structures = pl.read_parquet(
        STRUCTURES, columns=["structure", "smiles", "metric_key"]
    )
    fold0 = table(HOLDOUT / "molecules.parquet").join(structures, on="structure")
    examples = (
        fold0.filter(pl.col("np_examples"))
        .unique("metric_key", maintain_order=True)
        .head(40)
    )
    coconut = fold0.filter(
        pl.col("novel") & pl.col("coconut") & ~pl.col("np_examples")
    ).unique("metric_key", maintain_order=True)
    large = []
    for row in coconut.iter_rows(named=True):
        molecule = canonical_molecule(row["smiles"])
        if molecule is not None and 35 <= molecule.GetNumHeavyAtoms() <= 68:
            large.append(row["molecule_id"])
            if len(large) >= 35:
                break
    large = coconut.filter(pl.col("molecule_id").is_in(large))
    wanted = examples["molecule_id"].to_list() + large["molecule_id"].to_list()
    fold0_spectra = (
        pl.scan_parquet(HOLDOUT / "test.parquet")
        .with_columns(pl.col("molecule_id").cast(pl.String))
        .filter(pl.col("molecule_id").is_in(wanted))
        .collect()
    )
    cohort, ext_frame, seen = load_external_cohort()
    frames = [ext_frame]
    for tag, rows, spectra in (
        ("f0_np_ex_clean", examples, fold0_spectra),
        ("f0_large_np", large, fold0_spectra),
    ):
        kept = []
        for row in rows.iter_rows(named=True):
            molecule = canonical_molecule(row["smiles"])
            if molecule is None or not allowed(molecule):
                continue
            key = molecule_key(molecule)
            if key is None or key in seen:
                continue
            seen.add(key)
            cohort.append(
                {
                    "mid": f"{tag}::{row['molecule_id']}",
                    "tag": tag,
                    "smiles": Chem.MolToSmiles(molecule),
                    "key": key,
                    "ik14": Chem.MolToInchiKey(molecule)[:14],
                    "formula": formula_counts(molecule).astype(np.int16),
                }
            )
            kept.append(str(row["molecule_id"]))
        if kept:
            frames.append(
                spectra.filter(pl.col("molecule_id").is_in(kept))
                .select(["molecule_id", *PEAK_COLUMNS])
                .with_columns(
                    (pl.lit(f"{tag}::") + pl.col("molecule_id")).alias("molecule_id")
                )
            )
    return cohort, pl.concat(frames, how="vertical_relaxed")


def bench_blocks() -> set[str]:
    blocks = set()
    for name in BENCHES:
        meta = pl.read_parquet(TEAM / name / "metadata.parquet")
        for column in ("metric_key", "raw_ik14", "metric_key_rdkit26"):
            blocks |= set(meta[column].drop_nulls().str.slice(0, 14).to_list())
    return blocks


def banned_blocks(
    config: ExperimentConfig, cohort: set[str], fold: int = 0
) -> set[str]:
    held = fold_role_table(config, fold).filter(
        pl.col("source") == LABELLED_SOURCE, pl.col("role") == HOLD_OUT_ROLE
    )
    return set(fold_blocks(held).to_list()) | bench_blocks() | cohort


def excluded_structures(
    config: ExperimentConfig, banned: set[str], fold: int = 0
) -> pl.DataFrame:
    roles = fold_role_table(config, fold).filter(pl.col("source") == LABELLED_SOURCE)
    blocks = pl.concat_list(pl.col("metric_key").str.slice(0, 14), "raw_keys")
    hit = (pl.col("role") == HOLD_OUT_ROLE) | blocks.list.eval(
        pl.element().is_in(pl.Series(sorted(banned)).implode())
    ).list.any().fill_null(False)
    return roles.filter(hit).select(pl.col("structure").cast(pl.Int32)).unique()


def holdout_suites() -> pl.DataFrame:
    molecules = pl.read_parquet(HOLDOUT / "molecules.parquet").filter(
        pl.col("novel") & ~pl.col("massspecgym_train")
    )
    picked = molecules.sort(
        ["structure", "spectra", "molecule_id"], descending=[False, True, False]
    ).unique("structure", keep="first", maintain_order=True)
    coconut = picked.filter("coconut").with_columns(suite=pl.lit(SUITES[0]))
    other = (
        picked.filter(~pl.col("coconut"))
        .sample(OTHER_SAMPLE, seed=SAMPLE_SEED)
        .with_columns(suite=pl.lit(SUITES[1]))
    )
    return pl.concat([coconut, other]).with_columns(
        mid=pl.col("suite") + "::" + pl.col("molecule_id")
    )


@dataclass
class Encoded:
    lists: list
    encoder_logits: torch.Tensor
    mist: torch.Tensor
    has_mist: torch.Tensor
    context: torch.Tensor
    formula: torch.Tensor


class SpectraSet:
    def build(
        self,
        config: ExperimentConfig,
        spectra: pl.DataFrame,
        mids: list[str],
        truth: np.ndarray,
        formulas: np.ndarray,
    ) -> None:
        frame = spectrum_features(spectra)
        self.arrays = spectrum_arrays(frame, config.spectra)
        grouped = (
            frame.with_row_index("position")
            .group_by("molecule_id", maintain_order=True)
            .agg(pl.col("position").head(MAX_SPECTRA), pl.col("neutral_mass").median())
        )
        places = {
            row["molecule_id"]: (np.asarray(row["position"]), row["neutral_mass"])
            for row in grouped.iter_rows(named=True)
        }
        self.mids = mids
        self.positions = [places[mid][0] for mid in mids]
        self.masses = np.array([places[mid][1] for mid in mids], np.float64)
        self.truth = torch.from_numpy(truth.astype(np.float32))
        self.formulas = formulas.astype(np.int64)
        self.grouped = group_spectra(self.arrays, self.positions)

    def masked_owners(self, joint: JointModel) -> tuple[torch.Tensor, int]:
        owners = joint.model.encoder.memory.owners
        saved = owners.clone()
        hit = torch.isin(
            owners.long(),
            torch.from_numpy(self.masked_structures.copy()).to(owners.device).long(),
        )
        owners.masked_fill_(hit, -1)
        return saved, int(hit.sum())

    def masked_encoded(
        self,
        joint: JointModel,
        device: torch.device,
    ) -> tuple[Encoded, int]:
        modes = [(module, module.training) for module in joint.modules()]
        joint.eval()
        saved, masked = self.masked_owners(joint)
        try:
            encoded = self.encoded(joint, device)
        finally:
            joint.model.encoder.memory.owners.copy_(saved)
            for module, training in modes:
                module.train(training)
        return encoded, masked

    @torch.no_grad()
    def encoded(
        self,
        joint: JointModel,
        device: torch.device,
    ) -> Encoded:
        parts = [
            self.encoded_block(joint, device, start)
            for start in tqdm(
                range(0, len(self.positions), MIST_BLOCK),
                desc="encode",
                disable=len(self.positions) <= MIST_BLOCK * 8,
            )
        ]
        return Encoded(
            [item for part in parts for item in part.lists],
            *(
                torch.cat([getattr(part, name) for part in parts])
                for name in (
                    "encoder_logits",
                    "mist",
                    "has_mist",
                    "context",
                    "formula",
                )
            ),
        )

    def encoded_block(
        self,
        joint: JointModel,
        device: torch.device,
        first: int,
    ) -> Encoded:
        model = joint.model
        tolerance = joint.tolerance_ppm
        last = min(first + MIST_BLOCK, len(self.positions))
        lists, logits, similarity, shares, peaks = [], [], [], [], []
        with torch.autocast(device.type, dtype=torch.bfloat16):
            for start in range(first, last, ENCODE_BATCH):
                stop = min(start + ENCODE_BATCH, last)
                part = self.positions[start:stop]
                indices = np.concatenate(part)
                raw = spectrum_tensors(self.arrays, indices, indices)
                counts = (raw["mzs"] > 0).sum(dim=1).numpy()
                batch = batch_to(raw, device)
                owners = np.repeat(np.arange(len(part)), [len(p) for p in part])
                batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
                batch |= token_layout(counts, owners, len(part))
                batch["spectrum_structures"] = torch.full(
                    (len(owners),), -2, dtype=torch.long, device=device
                )
                found = encoder_pass(model, batch, tolerance)
                mass = torch.tensor(
                    self.masses[start:stop], dtype=torch.float64, device=device
                )
                lists.extend(found.formula.lists(mass, found.votes, FORMULA_TOP))
                logits.append(found.logits.float())
                similarity.append(found.similarity.float())
                adduct_shares, mean_peaks = spectrum_context(batch)
                shares.append(adduct_shares)
                peaks.append(mean_peaks)
        states = mist_states(
            joint.fingerprint,
            molecule_slice(self.grouped, first, last),
            lists,
            MIST_BATCH,
            device,
        )
        weights, formula = list_mixture(lists)
        weights = torch.from_numpy(weights).to(device)
        context = context_features(
            torch.cat(shares),
            torch.from_numpy(self.masses[first:last]).to(device),
            torch.cat(peaks),
            torch.from_numpy(states.explained).to(device),
            torch.from_numpy(states.fragments).to(device),
            torch.cat(similarity),
            weights,
        )
        return Encoded(
            lists,
            torch.cat(logits),
            torch.from_numpy(states.probabilities).to(device),
            torch.from_numpy(states.has_mist).to(device),
            context,
            torch.from_numpy(formula).to(device),
        )


def list_mixture(lists: list) -> tuple[np.ndarray, np.ndarray]:
    weights = np.zeros((len(lists), CANDIDATES), np.float32)
    formula = np.zeros((len(lists), FORMULA_WIDTH), np.float32)
    for index, found in enumerate(lists):
        if len(found.formulas):
            probabilities = np.asarray(found.probabilities, np.float32)
            weights[index, : len(probabilities)] = probabilities
            formula[index] = (
                probabilities[:, None] * np.asarray(found.formulas, np.float32)
            ).sum(axis=0)
    return weights, formula


class FpSuites(SpectraSet):
    def __init__(self, config: ExperimentConfig, fold: int = 0):
        RDLogger.DisableLog("rdApp.*")
        self.config = config
        self.fold = fold
        if fold == 0:
            self.cohorts = COHORTS
            cohort, cohort_spectra = load_cohort()
            if len(cohort) != COHORT_SIZE:
                raise ValueError(
                    f"cohort has {len(cohort)} molecules, not {COHORT_SIZE}"
                )
            suites = holdout_suites()
            held = (
                pl.scan_parquet(HOLDOUT / "test.parquet")
                .select("molecule_id", *PEAK_COLUMNS)
                .with_columns(pl.col("molecule_id").cast(pl.String))
                .join(
                    suites.lazy().select("molecule_id", "mid"),
                    on="molecule_id",
                    maintain_order="left",
                )
                .with_columns(molecule_id=pl.col("mid"))
                .drop("mid")
                .collect()
            )
            fingerprints = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
            formulas = np.load(config.structures_dir / FORMULAS, mmap_mode="r")
            structures = suites["structure"].to_numpy()
            bits = config.fingerprint.bits
            truth = [
                np.unpackbits(np.asarray(fingerprints[structures]), axis=1)[:, :bits],
                np.stack(
                    [
                        np.unpackbits(
                            packed_fingerprint(
                                Chem.MolFromSmiles(c["smiles"]), config.fingerprint
                            )
                        )[:bits]
                        for c in cohort
                    ]
                ),
            ]
            self.build(
                config,
                pl.concat(
                    [held, cohort_spectra.select(held.columns)], how="vertical_relaxed"
                ),
                suites["mid"].to_list() + [c["mid"] for c in cohort],
                np.concatenate(truth),
                np.concatenate(
                    [
                        np.asarray(formulas[structures]).astype(np.int64),
                        np.stack([c["formula"] for c in cohort]).astype(np.int64),
                    ]
                ),
            )
            keys = pl.read_parquet(STRUCTURES, columns=["structure", "metric_key"])
            suite_keys = suites.join(keys, on="structure", how="left")["metric_key"]
        else:
            self.cohorts = (
                "out86_tz",
                "in86_tz_np",
                f"f{fold}_np_ex_clean",
                f"f{fold}_large_np",
            )
            roles = fold_role_table(config, fold).filter(
                pl.col("source") == LABELLED_SOURCE
            )
            held_roles = roles.filter(pl.col("role") == HOLD_OUT_ROLE)
            measured = measured_spectra(config)
            error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
            valid = mass_corrections(
                corrected_adducts(measured, config.spectra.max_precursor_error_ppm)
                .join(
                    held_roles.select(
                        pl.col("structure").cast(measured["structure"].dtype)
                    ),
                    on="structure",
                )
                .filter(
                    pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
                    pl.col("count") >= config.spectra.min_peaks,
                    error <= config.spectra.max_precursor_error_ppm,
                )
            ).sort("structure", "row")
            valid_stats = valid.group_by("structure").agg(
                non_protonated=(pl.col("adduct_id") != 0).any().cast(pl.Float64),
                neutral_mass=pl.col("neutral_mass").median(),
                positions=pl.col("row").head(MAX_SPECTRA),
            )
            picked = (
                held_roles.filter(pl.col("novel") & ~pl.col("massspecgym_train"))
                .join(
                    valid_stats.cast({"structure": held_roles["structure"].dtype}),
                    on="structure",
                )
                .sort("structure")
            )
            coconut = picked.filter("coconut").with_columns(suite=pl.lit(SUITES[0]))
            other_pool = picked.filter(~pl.col("coconut"))
            other = (
                other_pool.sample(
                    min(OTHER_SAMPLE, other_pool.height), seed=SAMPLE_SEED
                )
                .sort("structure")
                .with_columns(suite=pl.lit(SUITES[1]))
            )
            suites = pl.concat([coconut, other]).with_columns(
                mid=pl.col("suite") + "::" + pl.col("structure").cast(pl.String)
            )
            ext_cohort, ext_spectra, seen = load_external_cohort()
            held_valid = (
                held_roles.join(
                    valid_stats.cast({"structure": held_roles["structure"].dtype}),
                    on="structure",
                )
                .sort("structure")
            )
            examples = (
                held_valid.filter(pl.col("np_examples"))
                .unique("metric_key", maintain_order=True)
                .head(40)
            )
            large_pool = held_valid.filter(
                pl.col("novel") & pl.col("coconut") & ~pl.col("np_examples")
            ).unique("metric_key", maintain_order=True)
            fold_cohort = []
            for tag, pool, limit, size_filter in (
                (f"f{fold}_np_ex_clean", examples, 40, False),
                (f"f{fold}_large_np", large_pool, 35, True),
            ):
                for row in pool.iter_rows(named=True):
                    molecule = canonical_molecule(row["smiles"])
                    if molecule is None or not allowed(molecule):
                        continue
                    if size_filter and not (35 <= molecule.GetNumHeavyAtoms() <= 68):
                        continue
                    key = molecule_key(molecule)
                    if key is None or key in seen:
                        continue
                    seen.add(key)
                    fold_cohort.append(
                        {
                            "mid": f"{tag}::{row['structure']}",
                            "tag": tag,
                            "smiles": Chem.MolToSmiles(molecule),
                            "key": key,
                            "ik14": Chem.MolToInchiKey(molecule)[:14],
                            "formula": formula_counts(molecule).astype(np.int16),
                            "structure": int(row["structure"]),
                        }
                    )
                    if len(fold_cohort) >= limit and tag == f"f{fold}_np_ex_clean":
                        break
                    if size_filter and sum(
                        1 for c in fold_cohort if c["tag"] == tag
                    ) >= limit:
                        break
            cohort = ext_cohort + fold_cohort
            needed = sorted(
                set(suites["structure"].to_list())
                | {c["structure"] for c in fold_cohort}
            )
            held_spec = (
                valid.filter(pl.col("structure").is_in(needed))
                .sort("structure", "row")
                .with_row_index("local_pos")
            )
            held_places_df = held_spec.group_by("structure").agg(
                pl.col("local_pos").head(MAX_SPECTRA),
                pl.col("neutral_mass").median(),
            )
            held_places = {
                int(r["structure"]): (
                    np.asarray(r["local_pos"], dtype=np.int64),
                    float(r["neutral_mass"]),
                )
                for r in held_places_df.iter_rows(named=True)
            }
            spec_rows = held_spec["row"].to_numpy()
            held_arrays = SpectrumArrays(
                mzs=np.asarray(
                    np.load(config.spectra_dir / MZS, mmap_mode="r")[spec_rows],
                    dtype=np.float32,
                ),
                intensities=np.asarray(
                    np.load(config.spectra_dir / INTENSITIES, mmap_mode="r")[spec_rows],
                    dtype=np.float32,
                ),
                counts=held_spec["count"].to_numpy(),
                precursors=(
                    held_spec["precursor_mz"].to_numpy()
                    + held_spec["precursor_shift"].to_numpy()
                ).astype(np.float32),
                energies=held_spec["energy"].to_numpy(),
                energy_spans=held_spec["energy_span"].to_numpy(),
                signal_levels=held_spec["signal_level"].to_numpy(),
                timstof=held_spec["timstof"].to_numpy(),
                adducts=held_spec["adduct_id"].to_numpy(),
                peak_shifts=held_spec["peak_shift"].to_numpy(),
            )
            ext_frame = spectrum_features(ext_spectra)
            ext_arrays = spectrum_arrays(ext_frame, config.spectra)
            ext_grouped = (
                ext_frame.with_row_index("position")
                .group_by("molecule_id", maintain_order=True)
                .agg(
                    pl.col("position").head(MAX_SPECTRA),
                    pl.col("neutral_mass").median(),
                )
            )
            ext_offset = held_spec.height
            ext_places = {
                r["molecule_id"]: (
                    np.asarray(r["position"], dtype=np.int64) + ext_offset,
                    float(r["neutral_mass"]),
                )
                for r in ext_grouped.iter_rows(named=True)
            }
            self.arrays = SpectrumArrays(
                mzs=np.concatenate([held_arrays.mzs, ext_arrays.mzs]),
                intensities=np.concatenate(
                    [held_arrays.intensities, ext_arrays.intensities]
                ),
                counts=np.concatenate([held_arrays.counts, ext_arrays.counts]),
                precursors=np.concatenate(
                    [held_arrays.precursors, ext_arrays.precursors]
                ),
                energies=np.concatenate([held_arrays.energies, ext_arrays.energies]),
                energy_spans=np.concatenate(
                    [held_arrays.energy_spans, ext_arrays.energy_spans]
                ),
                signal_levels=np.concatenate(
                    [held_arrays.signal_levels, ext_arrays.signal_levels]
                ),
                timstof=np.concatenate([held_arrays.timstof, ext_arrays.timstof]),
                adducts=np.concatenate([held_arrays.adducts, ext_arrays.adducts]),
                peak_shifts=np.concatenate(
                    [held_arrays.peak_shifts, ext_arrays.peak_shifts]
                ),
            )
            self.mids = suites["mid"].to_list() + [c["mid"] for c in cohort]
            mid_positions, mid_masses = [], []
            for row in suites.select("mid", "structure").iter_rows(named=True):
                pos, mass = held_places[int(row["structure"])]
                mid_positions.append(pos)
                mid_masses.append(mass)
            for item in ext_cohort:
                pos, mass = ext_places[item["mid"]]
                mid_positions.append(pos)
                mid_masses.append(mass)
            for item in fold_cohort:
                pos, mass = held_places[item["structure"]]
                mid_positions.append(pos)
                mid_masses.append(mass)
            self.positions = mid_positions
            self.masses = np.array(mid_masses, np.float64)
            fingerprints = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
            formulas = np.load(config.structures_dir / FORMULAS, mmap_mode="r")
            structures = suites["structure"].to_numpy()
            bits = config.fingerprint.bits
            truth = [
                np.unpackbits(np.asarray(fingerprints[structures]), axis=1)[:, :bits],
                np.stack(
                    [
                        np.unpackbits(
                            packed_fingerprint(
                                Chem.MolFromSmiles(c["smiles"]), config.fingerprint
                            )
                        )[:bits]
                        for c in cohort
                    ]
                ),
            ]
            self.truth = torch.from_numpy(np.concatenate(truth).astype(np.float32))
            self.formulas = np.concatenate(
                [
                    np.asarray(formulas[structures]).astype(np.int64),
                    np.stack([c["formula"] for c in cohort]).astype(np.int64),
                ]
            )
            self.grouped = group_spectra(self.arrays, self.positions)
            suite_keys = suites["metric_key"]
        self.structures = suites["structure"].to_numpy()
        self.suite = np.array(
            suites["suite"].to_list() + ["bench133"] * len(cohort), dtype=object
        )
        self.tags = [None] * suites.height + [c["tag"] for c in cohort]
        self.blocks = np.array(
            [key[:14] for key in suite_keys.to_list()] + [c["ik14"] for c in cohort],
            dtype=object,
        )
        self.cohort_blocks = {c["key"][:14] for c in cohort} | {
            c["ik14"] for c in cohort
        }
        self.slices = {
            "with_N": self.formulas[:, NITROGEN] > 0,
            "N_free": self.formulas[:, NITROGEN] == 0,
            "hard_knn": np.concatenate(
                [
                    suites["nearest"].fill_null(0.0).to_numpy() < HARD_KNN,
                    np.zeros(len(cohort), bool),
                ]
            ),
            "mass_gt_500": self.masses > HEAVY_MASS,
            "non_MH_adduct": np.concatenate(
                [
                    suites["non_protonated"].fill_null(0.0).to_numpy() > 0,
                    np.zeros(len(cohort), bool),
                ]
            ),
        }
        self.cohort_tags = np.array(self.tags, dtype=object)
        self.banned = banned_blocks(config, self.cohort_blocks, fold=fold)
        self.excluded = excluded_structures(config, self.banned, fold=fold)
        self.masked_structures = self.excluded["structure"].to_numpy()

    def counts(self) -> dict:
        return {suite: int((self.suite == suite).sum()) for suite in SUITES}

    def measure(
        self,
        joint: JointModel,
        device: torch.device,
        arms: tuple[str, ...],
        stage_b: tuple[ContextGate, BitRefiner] | None = None,
    ) -> tuple[dict, dict, Encoded, int]:
        encoded, masked = self.masked_encoded(joint, device)
        probabilities = arm_probabilities(encoded, arms, stage_b)
        report = {
            name: self.report(values.float(), encoded.lists)
            for name, values in probabilities.items()
        }
        return report, probabilities, encoded, masked

    def report(self, probabilities: torch.Tensor, lists: list) -> dict:
        rows = row_metrics(probabilities, self.truth.to(probabilities.device))
        rows["formula_top1"] = np.array(
            [
                len(found.formulas) > 0 and bool((found.formulas[0] == truth).all())
                for found, truth in zip(lists, self.formulas, strict=True)
            ]
        )
        out = {}
        for suite in SUITES:
            chosen = self.suite == suite
            out[suite] = summary(rows, chosen)
            if suite == SUITES[0]:
                for name, mask in self.slices.items():
                    out[f"{suite}/{name}"] = summary(rows, chosen & mask)
            if suite == "bench133":
                for tag in self.cohorts:
                    out[f"{suite}/{tag}"] = summary(rows, self.cohort_tags == tag)
        return out


@torch.inference_mode()
def stage_b_logits(
    stage_b: tuple[ContextGate, BitRefiner], encoded: Encoded
) -> tuple[torch.Tensor, torch.Tensor]:
    gate, refiner = stage_b
    ones, twos = [], []
    with torch.autocast(encoded.encoder_logits.device.type, dtype=torch.bfloat16):
        for start in range(0, len(encoded.encoder_logits), STAGE_B_BATCH):
            part = slice(start, start + STAGE_B_BATCH)
            one, encoder, mist = gate(
                encoded.encoder_logits[part],
                encoded.mist[part],
                encoded.context[part],
                encoded.has_mist[part],
            )
            ones.append(one)
            twos.append(
                refiner(
                    one,
                    encoder,
                    mist,
                    encoded.formula[part],
                    gate.normalized(encoded.context[part]),
                )
            )
    return torch.cat(ones), torch.cat(twos)


def arm_probabilities(
    encoded: Encoded,
    arms: tuple[str, ...],
    stage_b: tuple[ContextGate, BitRefiner] | None = None,
) -> dict:
    enc = encoded.encoder_logits.float().sigmoid()
    mist = torch.where(encoded.has_mist[:, None], encoded.mist.float(), enc)
    base = base_logits(encoded.encoder_logits, encoded.mist, encoded.has_mist)
    found = {}
    for name in arms:
        if name == "enc":
            found[name] = enc
        elif name == "mist":
            found[name] = mist
        elif name == "blend":
            found[name] = torch.where(
                encoded.has_mist[:, None], 0.5 * enc + 0.5 * encoded.mist.float(), enc
            )
        elif name == "base":
            found[name] = base.sigmoid()
    if stage_b is not None:
        one, two = stage_b_logits(stage_b, encoded)
        found["stage_b1"] = one.sigmoid()
        found["stage_b2"] = two.sigmoid()
    return found


def row_metrics(probabilities: torch.Tensor, truth: torch.Tensor) -> dict:
    cosine = torch.nn.functional.cosine_similarity(probabilities, truth, dim=1)
    clipped = probabilities.clamp(1e-4, 1 - 1e-4)
    bce = -(truth * clipped.log() + (1 - truth) * (1 - clipped).log()).mean(dim=1)
    rows = {"cosine": cosine.cpu().numpy(), "bce": bce.cpu().numpy()}
    on = truth.sum(dim=1).clamp(min=1)
    for top in TOP_BITS:
        chosen = probabilities.topk(top, dim=1).indices
        rows[f"recall{top}"] = (truth.gather(1, chosen).sum(dim=1) / on).cpu().numpy()
    return rows


def summary(rows: dict, chosen: np.ndarray) -> dict:
    if not chosen.any():
        return {"n": 0}
    return {
        "n": int(chosen.sum()),
        "cos": round(float(rows["cosine"][chosen].mean()), 4),
        "cos_median": round(float(np.median(rows["cosine"][chosen])), 4),
        **{
            f"recall{top}": round(float(rows[f"recall{top}"][chosen].mean()), 4)
            for top in TOP_BITS
        },
        "bce": round(float(rows["bce"][chosen].mean()), 5),
        "formula_top1": round(float(rows["formula_top1"][chosen].mean()), 4),
    }


def platt(mist: torch.Tensor, truth: torch.Tensor) -> tuple[float, float]:
    logits = clipped_logit(mist)
    scale = torch.tensor(1.0, device=mist.device, requires_grad=True)
    shift = torch.tensor(0.0, device=mist.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([scale, shift], max_iter=PLATT_STEPS)

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            scale * logits + shift, truth
        )
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    return scale.item(), shift.item()


def calibrated(
    enc: torch.Tensor, mist: torch.Tensor, has_mist: torch.Tensor, params: tuple
) -> torch.Tensor:
    scale, shift, weight = params
    fitted = torch.sigmoid(scale * clipped_logit(mist) + shift)
    return torch.where(has_mist[:, None], (1 - weight) * enc + weight * fitted, enc)


def fit_static(
    enc: torch.Tensor, mist: torch.Tensor, has_mist: torch.Tensor, truth: torch.Tensor
) -> tuple[float, float, float]:
    scale, shift = platt(mist[has_mist], truth[has_mist])
    scores = [
        torch.nn.functional.cosine_similarity(
            calibrated(enc, mist, has_mist, (scale, shift, weight)), truth, dim=1
        )
        .mean()
        .item()
        for weight in BLEND_GRID
    ]
    return scale, shift, float(BLEND_GRID[int(np.argmax(scores))])


def static_arm(suites: FpSuites, encoded: Encoded) -> tuple[torch.Tensor, dict]:
    enc = encoded.encoder_logits.float().sigmoid()
    mist, has_mist = encoded.mist.float(), encoded.has_mist
    truth = suites.truth.to(enc.device)
    fittable = (suites.suite != "bench133") & ~np.isin(
        suites.blocks, list(suites.cohort_blocks)
    )
    halves = np.array(
        [int.from_bytes(block.encode()[-2:], "little") % 2 for block in suites.blocks]
    )
    out = torch.empty_like(enc)
    params = {}
    for half in (0, 1):
        fit = torch.from_numpy(fittable & (halves == half)).to(enc.device)
        found = fit_static(enc[fit], mist[fit], has_mist[fit], truth[fit])
        params[f"half{half}"] = found
        scored = torch.from_numpy(fittable & (halves != half)).to(enc.device)
        out[scored] = calibrated(enc[scored], mist[scored], has_mist[scored], found)
    fit = torch.from_numpy(fittable).to(enc.device)
    full = fit_static(enc[fit], mist[fit], has_mist[fit], truth[fit])
    params["full"] = full
    rest = torch.from_numpy(~fittable).to(enc.device)
    out[rest] = calibrated(enc[rest], mist[rest], has_mist[rest], full)
    params["fit_rows"] = int(fittable.sum())
    params["full_fit_scored_rows"] = int((~fittable).sum())
    return out, params


def rebase_config_paths(resolved: dict) -> dict:
    paths = resolved.get("paths", {})
    data_root = paths.get("data_root")
    if data_root and not Path(data_root).exists() and Path("data").exists():
        paths["data_root"] = str(Path("data").resolve())
    output_root = paths.get("output_root")
    if output_root and not Path(output_root).exists() and Path("outputs").exists():
        paths["output_root"] = str((Path("outputs") / "training").resolve())
    return resolved


def checkpoint_config(path: Path) -> ExperimentConfig:
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    resolved = rebase_config_paths(
        strip_removed_config(saved["hyper_parameters"]["config"])
    )
    resolved["trainer"]["num_workers"] = 0
    return ExperimentConfig.model_validate(resolved)


def load_stage_b(path: Path, device: torch.device) -> tuple[ContextGate, BitRefiner]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    gate = ContextGate(saved["mean"], saved["scale"])
    gate.load_state_dict(saved["gate"])
    refiner = BitRefiner(saved["shares"], saved["marginal"])
    refiner.load_state_dict(saved["refiner"])
    return gate.to(device).eval(), refiner.to(device).eval()


def stage_b_winner(report: dict) -> str:
    winner = "base"
    for arm in ("stage_b1", "stage_b2"):
        if all(
            report[arm][suite][metric] > report[winner][suite][metric]
            for suite, metric in WINNER_SLICES
        ):
            winner = arm
    return winner


def bench_dump(path: Path, suites: FpSuites, encoded: Encoded, arms: dict) -> None:
    chosen = np.flatnonzero(suites.suite == "bench133")
    formulas = np.zeros((len(chosen), CANDIDATES, suites.formulas.shape[1]), np.int64)
    weights = np.zeros((len(chosen), CANDIDATES), np.float64)
    sizes = np.zeros(len(chosen), np.int64)
    for row, index in enumerate(chosen):
        found = encoded.lists[index]
        sizes[row] = len(found.formulas)
        formulas[row, : sizes[row]] = found.formulas
        weights[row, : sizes[row]] = found.probabilities
    np.savez(
        path,
        mids=np.array([suites.mids[i] for i in chosen]),
        formulas=formulas,
        weights=weights,
        sizes=sizes,
        **{
            f"arm_{name}": values[chosen].float().cpu().numpy()
            for name, values in arms.items()
        },
    )


class EvalFpMax(CLISettings):
    model_config = describe(
        "Fingerprint read of an encoder + MIST (+ Stage B) checkpoint on three "
        "bank-masked suites: fold-0 strictly novel COCONUT (novel, not MassSpecGym "
        "training; one molecule per structure, most spectra) with with_N / N_free / "
        "hard_knn (nearest < .65) / mass > 500 / non-[M+H]+ slices, 2,000 seeded "
        "strictly novel non-COCONUT, and the 133 zero-leak class-3 rows by cohort. "
        "Raw hold-out and bench spectra through the Kaggle path on a strict bank: "
        "every fold-0 hold-out structure and every labelled structure whose metric "
        "key or raw-key block is in the hold-out, bench-main, bench-ead-confirm or "
        "the 133 is masked out of the exported bank, or left out of bank_memory's "
        "rebuild for a train_fp_max.py checkpoint; cosine (mean, median), top-64 and "
        "top-128 bit recall, BCE, formula top-1. Arms: enc, mist, 0.5/0.5 blend, base "
        "(the frozen dual-space union), the static Platt + blend control (cross-fitted "
        "on two structure halves of the non-133 rows, the 133 scored with the full "
        "fit), and stage_b1 / stage_b2 with --stage-b; stage_b1 beats base and "
        "stage_b2 beats the current winner only if it improves both novel COCONUT "
        "hard_knn and bench133 cosine (report.json winner). Writes report.json and "
        "bench133.npz (each arm's 133 fingerprints and formula lists for "
        "decode_fp_max_bench.py)"
    )

    checkpoint: Path = Field(
        description="export_joint.py folder (joint.pt and its bank) or a "
        "train_fp_max.py checkpoint (strict bank rebuilt by its encoder)"
    )
    output: Path = Field(description="Folder to write")
    mist: Path | None = Field(
        default=None,
        description="Standalone Mist.load checkpoint to replace joint.fingerprint",
    )
    stage_b: Path | None = Field(
        default=None, description="train_fp_max_stage_b.py stage-b.pt to add its arms"
    )
    fold: int = Field(
        default=0, ge=0, description="Validation fold held out (0..fold_count-1)"
    )

    def cli_cmd(self) -> None:
        started = time.perf_counter()
        device = torch.device("cuda")
        exported = self.checkpoint.is_dir()
        path = self.checkpoint / "joint.pt" if exported else self.checkpoint
        config = checkpoint_config(path)
        joint = JointModel.load(path, config, False)
        joint.model.denoiser = None
        joint.model.diffusion = None
        if self.mist is not None:
            joint.fingerprint = Mist.load(self.mist, device)
        joint.to(device).eval()
        suites = FpSuites(config, fold=self.fold)
        if exported:
            load_memory(joint, self.checkpoint, path, device)
        else:
            bank_memory(joint, config, device, suites.excluded)
        stage_b = None if self.stage_b is None else load_stage_b(self.stage_b, device)
        arms = ("enc", "mist", "blend", "base")
        report, probabilities, encoded, masked = suites.measure(
            joint, device, arms, stage_b
        )
        static, params = static_arm(suites, encoded)
        probabilities["static"] = static
        report["static"] = suites.report(static, encoded.lists)
        self.output.mkdir(parents=True, exist_ok=True)
        result = {
            "checkpoint": str(self.checkpoint),
            "mist": None if self.mist is None else str(self.mist),
            "stage_b": None if self.stage_b is None else str(self.stage_b),
            "counts": suites.counts(),
            "bank_spectra_masked": masked,
            "static_params": params,
            "arms": report,
        }
        if stage_b is not None:
            result["winner"] = stage_b_winner(report)
        (self.output / "report.json").write_text(json.dumps(result, indent=1))
        bench_dump(self.output / "bench133.npz", suites, encoded, probabilities)
        for name, suites_report in report.items():
            for suite, values in suites_report.items():
                if "/" in suite and not suite.startswith("bench133/"):
                    continue
                print(f"{name:10s} {suite:28s} {json.dumps(values)}", flush=True)
        print(
            json.dumps(
                {"static": params, "masked": masked, "winner": result.get("winner")}
            ),
            flush=True,
        )
        print(f"done in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    CliApp.run(EvalFpMax)
