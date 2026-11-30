import multiprocessing
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import (
    canonical_molecule,
    formula_counts,
    graph_of,
    morgan_generator,
)
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import FINGERPRINTS, FORMULAS, STRUCTURES
from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.inference import retrieval
from enveda_casmi.provenance import write_manifest
from enveda_casmi.training.lightning import LABELLED_SOURCE, TRAINING_ROLE, role_table

sys.path.insert(0, str(Path(__file__).parent))
import mine_isomer_negatives as mine

QUOTAS = SimpleNamespace(nearest=16, random=10, other=5)
OTHER_FORMULA = "other formula"
RADIUS = 2
BITS = 4096
CHUNK = 2048
KIND = "mist-read-fold"
GRAPH = {}


class ReadFoldIsomersCLI(CLISettings):
    model_config = describe(
        "Same-formula isomer lists of the MIST read, CPU only: for every labelled "
        "read-fold structure of the role table, mine_isomer_negatives.py's draw "
        "(16 nearest same-formula isomers by Tanimoto among pool and labelled "
        "structures within the mass tolerance, 10 random same-formula pool rows, 5 "
        "other-formula rows, backfilled from the spare rows), then the other-formula "
        "rows dropped, candidates kept only when they parse to a canonical molecule "
        "with a graph (as probe_forward_model_export.py kept them), and decoys "
        "dropped whose Morgan 4,096 r2 bits equal the truth's or whose formula "
        "differs. Writes molecules.parquet (truth SMILES, formula, decoy count), "
        "candidates.parquet (truth at slot 0), fingerprints.npy (packed bits in "
        "candidates.parquet's row order) and manifest.json"
    )

    config: Path = Field(description="Experiment YAML file")
    output: Path = Field(
        default=Path("outputs/experiments/mist-read-fold"),
        description="Directory to write",
    )
    workers: int = Field(default=8, description="Forked CPU workers")
    role: Literal["read", "training"] = Field(
        default="read",
        description="Structures to list: the read fold, or a seeded draw of the "
        "training role (training lists for a listwise isomer score)",
    )
    sample: int = Field(
        default=50000,
        description="Training-role structures drawn when role is training",
    )
    seed: int = Field(default=0, description="Seed of the training-role draw")

    def cli_cmd(self) -> None:
        run(self)


def parsed(texts: list[str]) -> list[tuple | None]:
    generator = morgan_generator(RADIUS, BITS)
    found = []
    for text in texts:
        molecule = canonical_molecule(text)
        if molecule is None or graph_of(molecule, GRAPH["config"]) is None:
            found.append(None)
            continue
        bits = generator.GetFingerprintAsNumPy(molecule).astype(bool)
        found.append((np.packbits(bits), formula_counts(molecule)))
    return found


def run(cli: ReadFoldIsomersCLI) -> None:
    torch.set_num_threads(1)
    config = load_config(cli.config)
    GRAPH["config"] = config.graph
    labelled = role_table(config).filter(pl.col("source") == LABELLED_SOURCE)
    if cli.role == "read":
        read = labelled.filter("read")
        allowed = None
    else:
        training = labelled.filter(pl.col("role") == TRAINING_ROLE)
        allowed = set(training["structure"].cast(pl.Int64).to_list())
        read = training.sample(min(cli.sample, training.height), seed=cli.seed)
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES,
        columns=["structure", "metric_key", "smiles"],
    )
    if not (structures["structure"].to_numpy() == np.arange(structures.height)).all():
        raise ValueError("structure ids are not row indices of structures.parquet")
    keys, smiles = structures["metric_key"].to_list(), structures["smiles"].to_list()
    formulas = np.load(config.structures_dir / FORMULAS).astype(np.float32)
    masses = formulas.astype(np.float64) @ EXACT_MASSES
    packed = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    bits = config.fingerprint.bits

    def unpacked(ids) -> np.ndarray:
        return np.unpackbits(np.asarray(packed[ids]), axis=1)[:, :bits].astype(bool)

    by_formula = {}
    for index, formula in enumerate(formulas):
        if allowed is None or index in allowed:
            by_formula.setdefault(formula.tobytes(), []).append(index)
    pool = retrieval.RetrievalPool(
        config.pretraining_dir, config.retrieval_dir, bits, torch.device("cpu")
    )
    order = np.argsort(pool.masses, kind="stable")
    targets = np.unique(read["structure"].to_numpy().astype(np.int64))
    targets = targets[np.argsort(masses[targets], kind="stable")]
    lows, highs = retrieval.window(
        pool.masses[order], masses[targets], config.generation.mass_tolerance_ppm
    )
    mine.STATE.update(
        args=QUOTAS,
        config=config,
        pool=pool,
        order=order,
        lows=lows,
        highs=highs,
        targets=targets,
        formulas=formulas,
        keys=keys,
        smiles=smiles,
        by_formula=by_formula,
        unpacked=unpacked,
        masses=masses,
        extra=pool.extra_rows["smiles"].to_list(),
    )
    starts = range(0, len(targets), mine.BATCH)
    with multiprocessing.get_context("fork").Pool(cli.workers) as workers:
        records = [
            row
            for part in tqdm(
                workers.imap(mine.mined, starts), total=len(starts), desc="mining"
            )
            for row in part
        ]
    mined = pl.DataFrame(
        records,
        schema={
            "structure": pl.Int64,
            "slot": pl.Int32,
            "kind": pl.String,
            "source": pl.String,
            "id": pl.Int64,
            "key": pl.String,
            "smiles": pl.String,
            "tanimoto": pl.Float64,
        },
        orient="row",
    )
    frame = (
        mined.filter(pl.col("kind") != OTHER_FORMULA)
        .unique(["structure", "slot"])
        .sort("structure", "slot")
    )
    texts = frame["smiles"].to_list()
    chunks = [texts[start : start + CHUNK] for start in range(0, len(texts), CHUNK)]
    with multiprocessing.get_context("fork").Pool(cli.workers) as workers:
        found = [
            item
            for part in tqdm(
                workers.imap(parsed, chunks), total=len(chunks), desc="fingerprints"
            )
            for item in part
        ]
    valid = np.array([item is not None for item in found])
    frame = frame.filter(pl.Series(valid))
    found = [item for item in found if item is not None]
    prints = np.stack([item[0] for item in found])
    forms = np.stack([item[1] for item in found])
    positions = frame.with_row_index("position")
    truths = positions.filter(pl.col("slot") == 0).select("structure", truth="position")
    joined = positions.join(truths, on="structure", how="left", maintain_order="left")
    has_truth = joined["truth"].is_not_null().to_numpy()
    truth = joined["truth"].fill_null(0).to_numpy()
    decoy = (joined["slot"] > 0).to_numpy()
    same_bits = decoy & (prints == prints[truth]).all(axis=1)
    other_formula = decoy & (forms != forms[truth]).any(axis=1)
    keep = has_truth & ~same_bits & ~other_formula
    frame = frame.filter(pl.Series(keep)).select(
        "structure", "slot", "kind", "source", "smiles", "tanimoto"
    )
    prints = prints[keep]
    truth_rows = np.flatnonzero((frame["slot"] == 0).to_numpy())
    counts = frame.group_by("structure").agg(decoys=pl.len() - 1)
    molecules = (
        read.select(pl.col("structure").cast(pl.Int64))
        .join(
            frame.filter(pl.col("slot") == 0).select("structure", "smiles"),
            on="structure",
            how="left",
        )
        .join(counts, on="structure", how="left")
        .with_columns(pl.col("decoys").fill_null(0))
        .sort("structure")
    )
    truth_forms = dict(
        zip(
            frame[truth_rows]["structure"].to_list(),
            forms[keep][truth_rows].tolist(),
            strict=True,
        )
    )
    molecules = molecules.with_columns(
        formula=pl.Series(
            [truth_forms.get(item) for item in molecules["structure"].to_list()],
            dtype=pl.List(pl.Int16),
        )
    )
    stored = np.load(config.structures_dir / FORMULAS, mmap_mode="r")
    listed = molecules.filter(pl.col("formula").is_not_null())
    store_mismatch = int(
        (
            np.stack(listed["formula"].to_list())
            != stored[listed["structure"].to_numpy()]
        )
        .any(axis=1)
        .sum()
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    molecules.write_parquet(cli.output / "molecules.parquet")
    frame.write_parquet(cli.output / "candidates.parquet")
    np.save(cli.output / "fingerprints.npy", prints)
    decoys = molecules["decoys"]
    summary = {
        "role": cli.role,
        "read_molecules": read.height,
        "listed_molecules": listed.height,
        "unparsed_truths": read.height - listed.height,
        "molecules_without_decoys": int((decoys == 0).sum()),
        "candidates": frame.height,
        "decoys_per_molecule": {
            "mean": float(decoys.mean()),
            "median": float(decoys.median()),
            "min": int(decoys.min()),
            "max": int(decoys.max()),
            "below_10": int((decoys < 10).sum()),
        },
        "mined_rows": mined.height,
        "other_formula_rows_dropped": int((mined["kind"] == OTHER_FORMULA).sum()),
        "unparsed_candidates_dropped": int((~valid).sum()),
        "same_bits_decoys_dropped": int(same_bits.sum()),
        "other_formula_decoys_dropped": int(other_formula.sum()),
        "truth_formula_differs_from_store": store_mismatch,
        "kinds": {
            f"{kind} {source}": count
            for kind, source, count in frame.group_by("kind", "source")
            .len()
            .sort("kind", "source")
            .iter_rows()
        },
    }
    write_manifest(
        cli.output,
        KIND,
        summary,
        inputs=[
            str(config.roles_dir),
            str(config.structures_dir),
            str(config.pretraining_dir),
            str(config.retrieval_dir),
        ],
        rule_version=1,
    )
    print(summary, flush=True)


if __name__ == "__main__":
    CliApp.run(ReadFoldIsomersCLI)
