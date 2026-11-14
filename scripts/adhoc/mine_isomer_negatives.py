import multiprocessing
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from rdkit import Chem
from tqdm import tqdm

from enveda_casmi.chemistry import TEST_ADDUCT_IDS, molecule_from_graph
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import FINGERPRINTS, FORMULAS, STRUCTURES
from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.ranking import tanimoto

WORKERS = 12
BATCH = 64
STATE = {}
SAME_MASS = 1e-6
SAME_BITS = 0.9999
WINDOW_CAP = 20_000
ISOMER_CAP = 4_000
SHORTLIST = (24, 20, 10)
KINDS = ("nearest", "random", "other formula")
SYNTHETIC_LIBRARY = "enveda-180"


class MineOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Mines encoder-independent negatives for the fragment "
            "scorer, CPU only: for a seeded draw of the fold's training molecules "
            "(structure and library with a test adduct inside the mass tolerance, half "
            "from enveda-180 and half from the other libraries), the pool and labelled "
            "structures within the mass tolerance of the true mass; per structure the "
            "nearest same-formula isomers by Tanimoto to the truth, random same-formula "
            "isomers and random other-formula rows, decoded to SMILES; pool rows "
            "with the truth's fingerprint are dropped, and a pool row's key column holds "
            "its SMILES. "
            "Writes negatives.parquet (truth at slot 0) under the run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    split: Literal["training", "validation"] = Field(
        default="training", description="Fold-0 rows to draw the molecules from"
    )
    molecules: int = Field(default=20_000, description="Molecules to keep")
    nearest: int = Field(default=16, description="Nearest isomers per structure")
    random: int = Field(default=10, description="Random isomers per structure")
    other: int = Field(default=5, description="Other-formula rows per structure")


def chosen(generator, values: np.ndarray, count: int) -> np.ndarray:
    if len(values) <= count:
        return values
    return generator.choice(values, count, replace=False)


def decoded(pool, extra: list[str], ids: np.ndarray) -> list[str | None]:
    inside = ids < pool.size
    found = [None] * len(ids)
    for place in np.flatnonzero(~inside):
        found[place] = extra[int(ids[place]) - pool.size]
    places = np.flatnonzero(inside)
    for start in range(0, len(places), retrieval.GRAPH_CHUNK):
        part = places[start : start + retrieval.GRAPH_CHUNK]
        tensors = pool.graphs.tensors(ids[part])
        for place, atoms, mask, bonds in zip(
            part,
            tensors["atoms"].numpy(),
            tensors["atom_mask"].numpy(),
            tensors["bonds"].numpy(),
            strict=True,
        ):
            molecule = molecule_from_graph(atoms[mask], bonds[mask][:, mask])
            if molecule is not None:
                found[place] = Chem.MolToSmiles(molecule)
    return found


def mined(start: int) -> list[tuple]:
    args, config, pool, order, lows, highs = (
        STATE[name] for name in ("args", "config", "pool", "order", "lows", "highs")
    )
    targets, formulas, keys, smiles, by_formula, unpacked, masses = (
        STATE[name]
        for name in (
            "targets",
            "formulas",
            "keys",
            "smiles",
            "by_formula",
            "unpacked",
            "masses",
        )
    )
    generator = np.random.default_rng([config.seed, start])
    records = []
    shortlists = []
    for offset, structure in enumerate(targets[start : start + BATCH]):
        ids = chosen(
            generator,
            order[lows[start + offset] : highs[start + offset]],
            WINDOW_CAP,
        )
        same = np.abs(pool.masses[ids] - masses[structure]) < SAME_MASS
        isomers = np.sort(chosen(generator, ids[same], ISOMER_CAP))
        others = chosen(generator, ids[~same], SHORTLIST[2])
        own = np.array(
            [
                item
                for item in by_formula[formulas[structure].tobytes()]
                if item != structure and keys[item] != keys[structure]
            ],
            dtype=np.int64,
        )
        truth = unpacked(np.array([structure]))
        near = np.zeros(0, dtype=np.float32)
        if len(isomers):
            near = tanimoto(pool.fingerprints(isomers).astype(bool), truth)[:, 0]
        own_near = np.zeros(0, dtype=np.float32)
        if len(own):
            own_near = tanimoto(unpacked(np.sort(own)), truth)[:, 0]
            own = np.sort(own)
        listed = np.argsort(-near, kind="stable")[: SHORTLIST[0]]
        rest = np.setdiff1d(np.arange(len(isomers)), listed)
        drawn = chosen(generator, rest, SHORTLIST[1])
        shortlists.append(
            (
                int(structure),
                [(int(isomers[i]), float(near[i]), KINDS[0]) for i in listed]
                + [(int(isomers[i]), float(near[i]), KINDS[1]) for i in drawn]
                + [(int(item), -1.0, KINDS[2]) for item in others],
                [(int(item), float(value)) for item, value in zip(own, own_near)],
            )
        )
    wanted_ids = np.array(
        sorted({item for _, rows, _ in shortlists for item, _, _ in rows}),
        dtype=np.int64,
    )
    names = dict(
        zip(wanted_ids.tolist(), decoded(pool, STATE["extra"], wanted_ids), strict=True)
    )
    for structure, rows, own in shortlists:
        seen = {keys[structure]}
        candidates = []
        for item, value in own:
            candidates.append(
                (KINDS[0], "labelled", item, keys[item], smiles[item], value)
            )
        for item, value, kind in rows:
            name = names[item]
            if name is None or value >= SAME_BITS:
                continue
            candidates.append((kind, "pool", item, name, name, value))
        picked = []
        quotas = {
            KINDS[0]: args.nearest,
            KINDS[1]: args.random,
            KINDS[2]: args.other,
        }
        ranked = sorted(candidates, key=lambda row: (KINDS.index(row[0]), -row[5]))
        spare = []
        for row in ranked:
            if row[3] in seen:
                continue
            if quotas[row[0]] > 0:
                quotas[row[0]] -= 1
                seen.add(row[3])
                picked.append(row)
            else:
                spare.append(row)
        total = args.nearest + args.random + args.other
        for row in spare:
            if len(picked) >= total:
                break
            if row[3] not in seen:
                seen.add(row[3])
                picked.append(row)
        records.append(
            (
                structure,
                0,
                "truth",
                "labelled",
                structure,
                keys[structure],
                smiles[structure],
                1.0,
            )
        )
        records += [(structure, slot + 1, *row) for slot, row in enumerate(picked)]
    return records


def main() -> None:
    from enveda_casmi.training.lightning import fold_rows
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(MineOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    torch.set_num_threads(WORKERS)
    generator = np.random.default_rng(config.seed)
    train, validation, _ = fold_rows(config, 0)
    rows = validation if args.split == "validation" else train
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    usable = (
        rows.filter(
            pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
            error <= config.generation.mass_tolerance_ppm,
        )
        .select("structure", library="ingest_lib")
        .unique()
    )
    synthetic = pl.col("library") == SYNTHETIC_LIBRARY
    usable = usable.with_columns(pl.col("structure").cast(pl.Int64)).sort(
        "structure", "library"
    )
    parts = []
    for part in (usable.filter(synthetic), usable.filter(~synthetic)):
        count = min(args.molecules // 2, part.height)
        parts.append(part[np.sort(generator.choice(part.height, count, replace=False))])
    wanted = pl.concat(parts).sort("structure", "library")
    wanted.write_parquet(run_dir / "molecules.parquet")
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
    )
    keys, smiles = structures["metric_key"].to_list(), structures["smiles"].to_list()
    formulas = np.load(config.structures_dir / FORMULAS).astype(np.float32)
    masses = formulas.astype(np.float64) @ EXACT_MASSES
    packed = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    bits = config.fingerprint.bits

    def unpacked(ids) -> np.ndarray:
        return np.unpackbits(np.asarray(packed[ids]), axis=1)[:, :bits].astype(bool)

    by_formula = {}
    for index, formula in enumerate(formulas):
        by_formula.setdefault(formula.tobytes(), []).append(index)
    pool = retrieval.RetrievalPool(
        config.pretraining_dir, config.retrieval_dir, bits, torch.device("cpu")
    )
    order = np.argsort(pool.masses, kind="stable")
    sorted_masses = pool.masses[order]
    targets = np.unique(wanted["structure"].to_numpy())
    targets = targets[np.argsort(masses[targets], kind="stable")]
    lows, highs = retrieval.window(
        sorted_masses, masses[targets], config.generation.mass_tolerance_ppm
    )
    STATE.update(
        args=args,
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
    starts = range(0, len(targets), BATCH)
    with multiprocessing.get_context("fork").Pool(WORKERS) as workers:
        records = [
            row
            for part in tqdm(
                workers.imap(mined, starts), total=len(starts), desc="mining"
            )
            for row in part
        ]
    frame = pl.DataFrame(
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
    frame.write_parquet(run_dir / "negatives.parquet")
    print(
        frame.group_by("kind", "source")
        .agg(pl.len(), pl.col("tanimoto").mean())
        .sort("kind", "source"),
        frame.group_by("structure").len()["len"].describe(),
        flush=True,
    )


if __name__ == "__main__":
    main()
