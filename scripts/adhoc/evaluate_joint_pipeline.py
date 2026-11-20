import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm

from enveda_casmi.chemistry import morgan_generator
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    INTENSITIES,
    MZS,
    STRUCTURES,
    MoleculeDataset,
    batch_to,
)
from enveda_casmi.evaluation.metrics import reciprocal_rank
from enveda_casmi.inference.generation import rank_by_count
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modular.fingerprints import (
    MoleculeSpectra,
    mist_fingerprints,
    mist_fragments,
)
from enveda_casmi.modular.formulas import (
    FORMULA_TOP,
    FormulaList,
    encoder_formulas,
    true_formulas,
)
from enveda_casmi.modular.joint import FragmentStates, JointModel, blend
from enveda_casmi.modular.refiner import BitRefiner, refined_fingerprints
from enveda_casmi.modular.structures import sample_structures
from enveda_casmi.training.lightning import (
    LABELLED_SOURCE,
    PRECISION_BITS,
    ROLE_FLAGS,
    bank_rows,
    role_rows,
    role_table,
)
from enveda_casmi.training.runs import compile_denoiser, configure_process

VALIDATION_MOLECULES = 512
ENCODER_BATCH = 32
MIST_BATCH = 512
GUESSES = 25
RAW_KEYS = "inchikey14"
METRICS = (
    ("found", "found@16 ↑"),
    ("truth_rate", "p̂ ↑"),
    ("reciprocal_rank", "MRR ↑"),
    ("valid", "valid ↑"),
    ("kept", "formula kept ↑"),
    ("formula_top1", "formula top-1 ↑"),
    ("formula_listed", "formula listed ↑"),
)


class JointEvalCLI(CLISettings):
    model_config = describe(
        "Reads a joint model (a train_joint_pipeline.py checkpoint, its kNN memory "
        "rebuilt on the training bank first; or the untrained pieces with --released) "
        "on the read fold's deciding subset (novel, non-Enamine, outside MassSpecGym "
        "training), nested in read order. Formula: the encoder's Gaussian "
        "count head with kNN votes over the 10 ppm candidates (ranked_formulas), top "
        "--candidates renormalised; fingerprint: MIST on every spectrum of the "
        "molecule under each formula, mixed by the formula probabilities, then averaged "
        "with the encoder's fingerprint probabilities; decoder: "
        "conditioned on the mixed probabilities as in training, 16 formulas drawn "
        "from the list, one graph each, ranked by count. Rows: the model; the model "
        "with the true formula; the true fingerprint and formula (ceiling); the "
        "current submission's de novo list (64 samples, fine-tuned decoder). Slices: "
        "MassSpecGym train fold in and out, novel and relative. Writes rows.parquet, "
        "molecules.parquet, summary.md and timings.json"
    )

    output: Path = Field(description="Directory to write")
    checkpoint: Path | None = Field(
        default=None, description="Joint checkpoint; omit with --released"
    )
    released: bool = Field(default=False, description="Use the untrained pieces")
    encoder: Path = Field(
        default=Path(
            "outputs/training/encoder-screen-512-gems-3p/fold-0/checkpoints/last.ckpt"
        ),
        description="Encoder screen checkpoint (config; weights with --released)",
    )
    decoder: Path = Field(
        default=Path("outputs/training/pretrain-full-t512-cool/decoder.pt"),
        description="Structure-only pretrained decoder (with --released)",
    )
    fingerprint: Path = Field(
        default=Path(
            "outputs/experiments/mist/finetune-all-adducts/checkpoints/final.ckpt"
        ),
        description="MIST checkpoint (with --released): released or finetune_mist.py",
    )
    candidates: int = Field(
        default=FORMULA_TOP, description="Formulas kept per molecule"
    )
    submission: Path | None = Field(
        default=Path("outputs/training/probe-analogue-tables-512-b3/tables.parquet"),
        description="Candidate tables of the current submission (de novo row)",
    )
    molecules: int | None = Field(
        default=None, description="Evenly spaced subset of the molecules"
    )
    samples: int = Field(default=16, description="Samples per molecule")
    mist_weight: float = Field(
        default=0.5,
        description="Weight of MIST in the fingerprint blend with the encoder (0: encoder only)",
    )
    prior_only: bool = Field(
        default=False,
        description="Encoder fingerprint = its kNN prior alone (a --prior-only run)",
    )
    refiner: Path | None = Field(
        default=None,
        description="refiner.pt of train_bit_refiner.py: the decoder reads the refined "
        "fingerprint (top-1 formula of each list) in place of the blend",
    )
    oracle: bool = Field(
        default=False,
        description="Add the oracle ladder: the blend with its false top-64 tokens "
        "padded out; every true bit at 1 plus the blend's top-64 tokens; the same "
        "with only the true radius 0-1 bits, and with only the true radius-2 bits "
        "(a bit's radius is its smallest environment radius in the truth)",
    )
    sample_curve: tuple[int, ...] = Field(
        default=(), description="Extra sample counts for the model's own row"
    )
    device: str = Field(default="cuda", description="Torch device")
    threads: int = Field(default=4, description="Torch CPU threads")

    def cli_cmd(self) -> None:
        run(self)


def synced(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def encoder_config(path: Path) -> ExperimentConfig:
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    resolved = saved["hyper_parameters"]["config"]
    resolved["validation"]["molecules"] = VALIDATION_MOLECULES
    resolved["validation"]["subset"] = "deciding"
    resolved["trainer"]["num_workers"] = 0
    return ExperimentConfig.model_validate(resolved)


def encoded(joint: JointModel, dataset, items, device) -> tuple:
    means, log_variances, masses, votes, bits = [], [], [], [], []
    autocast = torch.autocast(
        device.type, torch.bfloat16, enabled=device.type == "cuda"
    )
    with torch.inference_mode(), autocast:
        for start in tqdm(range(0, len(items), ENCODER_BATCH), desc="encoder"):
            batch = batch_to(
                dataset.collate(items[start : start + ENCODER_BATCH]), device
            )
            outputs = joint.formula(batch)
            means.append(outputs.mean.float().cpu().numpy())
            log_variances.append(outputs.log_variance.float().cpu().numpy())
            masses.extend(batch["neutral_masses"].tolist())
            votes.extend(outputs.votes)
            bits.append(outputs.bits.float())
    return (
        np.concatenate(means),
        np.concatenate(log_variances),
        np.array(masses),
        votes,
        torch.cat(bits),
    )


def encode(joint: JointModel, dataset, items, device) -> tuple:
    return encoded(joint, dataset, items, device)[:4]


def bit_radii(config: ExperimentConfig, structures: np.ndarray) -> np.ndarray:
    smiles = pl.read_parquet(config.structures_dir / STRUCTURES, columns=["smiles"])[
        "smiles"
    ].gather(structures)
    generator = morgan_generator(config.fingerprint.radius, config.fingerprint.bits)
    radii = np.full((len(structures), config.fingerprint.bits), -1, dtype=np.int8)
    for row, text in enumerate(smiles):
        output = rdFingerprintGenerator.AdditionalOutput()
        output.AllocateBitInfoMap()
        generator.GetFingerprintAsNumPy(
            Chem.MolFromSmiles(text), additionalOutput=output
        )
        for bit, environments in output.GetBitInfoMap().items():
            radii[row, bit] = min(radius for _, radius in environments)
    return radii


def chosen_groups(dataset: MoleculeDataset, limit: int | None) -> np.ndarray:
    _, first = np.unique(dataset.group_structures, return_index=True)
    groups = np.sort(first)
    if limit is not None and limit < len(groups):
        groups = groups[
            np.unique(np.linspace(0, len(groups) - 1, limit).round()).astype(int)
        ]
    return groups


def molecule_spectra(dataset: MoleculeDataset, items: list, config) -> MoleculeSpectra:
    positions = np.concatenate([item["spectra"] for item in items])
    owners = np.repeat(np.arange(len(items)), [len(item["spectra"]) for item in items])
    rows = dataset.row_positions[positions]
    order = np.argsort(rows)
    stored = np.load(config.spectra_dir / MZS, mmap_mode="r")
    mzs = np.empty((len(rows), stored.shape[1]), np.float32)
    heights = np.empty_like(mzs)
    mzs[order] = stored[rows[order]]
    heights[order] = np.load(config.spectra_dir / INTENSITIES, mmap_mode="r")[
        rows[order]
    ]
    shifts = dataset.arrays.peak_shifts[positions][:, None]
    return MoleculeSpectra(
        owners=owners,
        mzs=mzs + shifts * (mzs > 0),
        heights=heights,
        counts=dataset.arrays.counts[positions].astype(np.int64),
        precursors=dataset.arrays.precursors[positions].astype(np.float64),
        adducts=dataset.arrays.adducts[positions].astype(np.int64),
    )


def molecule_table(config, dataset, groups) -> pl.DataFrame:
    structures = dataset.group_structures[groups]
    flags = role_table(config).filter(pl.col("source") == LABELLED_SOURCE)
    frame = pl.DataFrame(
        {
            "molecule": np.arange(len(groups)),
            "structure": structures.astype(np.int64),
            "library": [dataset.group_libraries[group] for group in groups],
        }
    )
    return frame.join(
        flags.select(
            pl.col("structure").cast(pl.Int64),
            "metric_key",
            *ROLE_FLAGS,
            msg_train="massspecgym_train",
        ),
        on="structure",
        how="left",
    ).sort("molecule")


def condition_rows(label, results, lists: list[FormulaList], molecules, truths) -> list:
    rows = []
    for index, (result, formula_list, answer) in enumerate(
        zip(results, lists, molecules["metric_key"], strict=True)
    ):
        listed = np.flatnonzero((formula_list.formulas == truths[index]).all(axis=1))
        rows.append(
            {
                "condition": label,
                "molecule": index,
                "found": float(any(item.key == answer for item in result.candidates)),
                "truth_rate": sum(
                    item.count for item in result.candidates if item.key == answer
                )
                / max(result.samples, 1),
                "reciprocal_rank": reciprocal_rank(
                    [item.key for item in rank_by_count(result.candidates, GUESSES)],
                    answer,
                ),
                "valid": result.valid / max(result.samples, 1),
                "kept": result.matched / max(result.valid, 1),
                "formula_top1": float(len(listed) > 0 and listed[0] == 0),
                "formula_listed": float(len(listed) > 0),
            }
        )
    return rows


def submission_rows(path: Path, molecules: pl.DataFrame) -> list:
    tables = pl.read_parquet(
        path,
        columns=[
            "row",
            "structure",
            "truth",
            "in_novo",
            "novo_reciprocal",
            "novo_share",
        ],
    ).with_columns(pl.col("structure").cast(pl.Int64))
    truth = tables.filter(pl.col("truth")).select(
        "row", "in_novo", "novo_reciprocal", "novo_share"
    )
    per_structure = (
        tables.select("row", "structure")
        .unique()
        .join(truth, on="row", how="left")
        .with_columns(pl.col("in_novo", "novo_reciprocal", "novo_share").fill_null(0.0))
        .group_by("structure")
        .agg(
            found=pl.col("in_novo").mean(),
            reciprocal_rank=pl.col("novo_reciprocal").mean(),
            truth_rate=pl.col("novo_share").mean(),
        )
    )
    joined = molecules.select("molecule", "structure").join(
        per_structure, on="structure", how="inner"
    )
    return [
        {"condition": "submission (64 samples, fine-tuned)", **row}
        for row in joined.drop("structure").to_dicts()
    ]


def summary_tables(rows: pl.DataFrame, molecules: pl.DataFrame) -> str:
    slices = (
        ("deciding: novel, non-Enamine, outside MassSpecGym train", pl.lit(True)),
    )
    joined = rows.join(molecules, on="molecule")
    conditions = rows["condition"].unique(maintain_order=True).to_list()
    parts = []
    for name, mask in slices:
        part = joined.filter(mask)
        counts = part.group_by("condition").agg(pl.len())
        sizes = dict(counts.iter_rows())
        header = "| Metric | " + " | ".join(
            f"{condition} (n {sizes.get(condition, 0)})" for condition in conditions
        )
        lines = [f"### {name}", "", header + " |", "|---" * (len(conditions) + 1) + "|"]
        for column, label in METRICS:
            values = []
            for condition in conditions:
                chosen = part.filter(pl.col("condition") == condition)
                value = chosen[column].mean() if column in chosen.columns else None
                values.append("" if value is None else f"{value:.3f}")
            lines.append(f"| {label} | " + " | ".join(values) + " |")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def run(cli: JointEvalCLI) -> None:
    if (cli.checkpoint is None) == (not cli.released):
        raise ValueError("pass either --checkpoint or --released")
    configure_process(cli.threads)
    device = torch.device(cli.device)
    cli.output.mkdir(parents=True, exist_ok=True)
    timings = {}
    started = synced(device)
    config = encoder_config(cli.encoder)
    joint = (
        JointModel.released(
            config, cli.encoder, cli.decoder, cli.fingerprint, cli.prior_only, False
        )
        if cli.released
        else JointModel.load(cli.checkpoint, config, cli.prior_only)
    )
    joint.to(device).eval()
    _, validation, held = role_rows(config)
    if not cli.released:
        bank = MoleculeDataset(bank_rows(config, held), config, training=False)
        with torch.inference_mode():
            refresh_memory(joint.model.encoder, bank)
        del bank
        torch.cuda.empty_cache()
    dataset = MoleculeDataset(validation, config, training=False)
    groups = chosen_groups(dataset, cli.molecules)
    items = [dataset[int(group)] for group in groups]
    molecules = molecule_table(config, dataset, groups)
    structures = molecules["structure"].to_numpy()
    truths = np.asarray(dataset.graphs.formulas[structures]).astype(np.int64)
    truth_bits = torch.from_numpy(
        np.unpackbits(np.array(dataset.graphs.fingerprints[structures]), axis=1)[
            :, : config.fingerprint.bits
        ].astype(np.float32)
    ).to(device)
    spectra = molecule_spectra(dataset, items, config)
    timings["load"] = synced(device) - started

    started = synced(device)
    *formula_outputs, bits = encoded(joint, dataset, items, device)
    lists = encoder_formulas(
        *formula_outputs,
        config.generation.mass_tolerance_ppm,
        cli.candidates,
    )
    true_lists = true_formulas(truths)
    timings["formulas"] = synced(device) - started
    started = synced(device)
    fingerprints = mist_fingerprints(
        joint.fingerprint, spectra, lists, MIST_BATCH, device
    )
    timings["fingerprints"] = synced(device) - started
    true_formula_fingerprints = mist_fingerprints(
        joint.fingerprint, spectra, true_lists, MIST_BATCH, device
    )
    label = "untrained pieces" if cli.released else cli.checkpoint.parent.parent.name
    refiner = None if cli.refiner is None else BitRefiner.load(cli.refiner, device)

    def conditioned(mist: np.ndarray, formula_lists: list) -> torch.Tensor:
        mist = torch.from_numpy(mist).to(device)
        if refiner is None:
            return blend(bits, mist, cli.mist_weight)
        fragments = (
            mist_fragments(
                joint.fingerprint, spectra, formula_lists, MIST_BATCH, device
            )
            if refiner.settings["fragments"]
            else None
        )
        return refined_fingerprints(refiner, bits, mist, formula_lists, fragments)

    if refiner is not None:
        label = f"{label}, refined"
    conditions = (
        (label, conditioned(fingerprints, lists), lists),
        (
            f"{label}, true formula",
            conditioned(true_formula_fingerprints, true_lists),
            true_lists,
        ),
        ("true fingerprint and formula (ceiling)", truth_bits, true_lists),
    )
    model_probabilities = conditions[0][1]
    if cli.oracle:
        chosen = torch.zeros_like(model_probabilities).scatter_(
            1, model_probabilities.topk(PRECISION_BITS, dim=1).indices, 1.0
        )
        conditions += (
            (
                f"{label}, false tokens padded out",
                model_probabilities * chosen * truth_bits,
                lists,
            ),
            (
                f"{label}, true bits at 1 plus its false tokens",
                torch.maximum(
                    truth_bits, model_probabilities * chosen * (1 - truth_bits)
                ),
                lists,
            ),
        )
        radii = torch.from_numpy(bit_radii(config, structures)).to(device)
        unmatched = int(((radii < 0) & (truth_bits > 0)).sum())
        print(f"true bits without a radius: {unmatched}", flush=True)
        inner = truth_bits * ((radii >= 0) & (radii <= 1))
        for name, part in (
            ("true radius 0-1 bits", inner),
            ("true radius-2 bits", truth_bits - inner),
        ):
            conditions += (
                (
                    f"{label}, {name} at 1 plus its top-64 tokens",
                    torch.maximum(part, model_probabilities * chosen),
                    lists,
                ),
            )
    samples = [cli.samples] * len(conditions)
    fragments = {}
    if joint.fragments is not None:
        fragments = {
            id(formula_lists): FragmentStates(
                *mist_fragments(
                    joint.fingerprint, spectra, formula_lists, MIST_BATCH, device
                )
            )
            for formula_lists in (lists, true_lists)
        }
    for count in cli.sample_curve:
        conditions += ((f"{label}, {count} samples", model_probabilities, lists),)
        samples.append(count)
    if device.type == "cuda":
        compile_denoiser(joint.model)
        torch.cuda.reset_peak_memory_stats()
    autocast = torch.autocast(
        device.type, torch.bfloat16, enabled=device.type == "cuda"
    )
    rows = []
    for (name, probabilities, formula_lists), count in zip(
        conditions, samples, strict=True
    ):
        started = synced(device)
        torch.manual_seed(config.seed)
        random = np.random.default_rng(config.seed)
        with torch.inference_mode(), autocast:
            results = sample_structures(
                joint.model,
                joint.tokens(probabilities, fragments.get(id(formula_lists))),
                formula_lists,
                count,
                config,
                random,
            )
        timings[name] = synced(device) - started
        rows.extend(condition_rows(name, results, formula_lists, molecules, truths))
        print(f"{name}: {timings[name]:.1f} s", flush=True)
    if cli.submission is not None:
        rows.extend(submission_rows(cli.submission, molecules))
    if device.type == "cuda":
        timings["peak_cuda_gib"] = torch.cuda.max_memory_allocated() / 2**30
    frame = pl.DataFrame(rows, infer_schema_length=None)
    frame.write_parquet(cli.output / "rows.parquet")
    molecules.write_parquet(cli.output / "molecules.parquet")
    summary = summary_tables(frame, molecules)
    (cli.output / "summary.md").write_text(summary + "\n")
    (cli.output / "timings.json").write_text(json.dumps(timings, indent=2))
    print(summary)
    print(json.dumps(timings, indent=2))


if __name__ == "__main__":
    CliApp.run(JointEvalCLI)
