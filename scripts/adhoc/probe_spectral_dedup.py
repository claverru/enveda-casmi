from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_retrieval_mrr as retrieval
import scripts.adhoc.probe_same_molecule as same
import scripts.adhoc.probe_unified_list as unified
from enveda_casmi.config import load_config, parse_experiment_arguments

TOP_PEAKS = 5
DIGITS = 2


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Class-1 simulation without re-deposits, no training: marks "
            "fold-0 validation spectra whose loose key (precursor m/z and the five most "
            "intense peaks, rounded to 0.01) recurs in another library's spectra of the "
            "same structure (the same measurement deposited twice), recomputes every "
            "molecule's spectral list without them, and writes a copy of the input rows "
            "with those lists (truth dropped in simulated classes 2 and 3; class-1 rows "
            "whose references were all re-deposits removed) plus the excluded rows, for "
            "probe_candidate_tables.py"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")
    unified: Path = Field(description="Run folder with rows.parquet to copy")


def loose_keys(arrays, positions: np.ndarray, rows: np.ndarray) -> list[str]:
    keys = []
    for position, row in zip(positions, rows, strict=True):
        count = int(arrays.counts[position])
        mzs = np.asarray(arrays.mzs[row, :count])
        intensities = np.asarray(arrays.intensities[row, :count])
        top = np.sort(np.round(mzs[np.argsort(-intensities)[:TOP_PEAKS]], DIGITS))
        precursor = round(float(arrays.precursors[position]), DIGITS)
        keys.append(f"{precursor}|" + ",".join(f"{value:.2f}" for value in top))
    return keys


def main() -> None:
    from enveda_casmi.training.lightning import MoleculeDataModule
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    device = torch.device("cuda")
    module = pool_prior.load_module(
        args.checkpoint, resolved, config.validation.molecules
    )
    module.to(device)
    encoder = module.model.encoder
    memory = encoder.memory
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    memory.load_structures(config.structures_dir)
    same.cached_banks(encoder, data.bank_set, args.checkpoint, config.paths.output_root)
    dataset = data.validation_set
    frame = same.validation_spectra(dataset, config.spectra_dir, data.nearest)
    spectra = frame["spectrum"].to_numpy()
    frame = frame.with_columns(
        neutral_mass=pl.Series(dataset.neutral_masses[spectra]),
        loose=pl.Series(
            loose_keys(dataset.arrays, spectra, dataset.row_positions[spectra])
        ),
    )
    repeated = (
        frame.group_by("structure", "loose")
        .agg(pl.col("library").n_unique().alias("libraries"))
        .filter(pl.col("libraries") > 1)
    )
    excluded = frame.join(
        repeated.select("structure", "loose"), on=["structure", "loose"]
    )
    kept = frame.join(
        repeated.select("structure", "loose"), on=["structure", "loose"], how="anti"
    )
    print(
        f"spectra {frame.height}, re-deposited across libraries {excluded.height} "
        f"({excluded['structure'].n_unique()} structures)",
        flush=True,
    )
    found, _ = same.encode_spectra(encoder, dataset, kept, False)
    molecules = retrieval.molecule_frame(kept, dataset)
    lists = unified.spectral_lists(memory, kept, molecules, found["query"])
    keys = pl.read_parquet(
        config.structures_dir / "structures.parquet", columns=["metric_key"]
    )["metric_key"].to_list()
    spectral = {
        (row["structure"], row["library"]): ([keys[item] for item in ids], scores)
        for row, (ids, scores) in zip(
            molecules.iter_rows(named=True), lists, strict=True
        )
    }
    rows = pl.read_parquet(args.unified / "rows.parquet")
    new_keys, new_scores, keep = [], [], []
    for row in rows.iter_rows(named=True):
        ids, scores = spectral.get((row["structure"], row["library"]), ([], []))
        pairs = [
            (key, score)
            for key, score in zip(ids, scores, strict=True)
            if row["class"] == "class 1" or key != row["answer"]
        ]
        new_keys.append([key for key, _ in pairs])
        new_scores.append([float(score) for _, score in pairs])
        keep.append(
            row["class"] != "class 1" or any(key == row["answer"] for key, _ in pairs)
        )
    rows = rows.with_columns(
        spectral_keys=pl.Series(new_keys, dtype=pl.List(pl.String)),
        spectral_cosines=pl.Series(new_scores, dtype=pl.List(pl.Float64)),
    ).filter(pl.Series(keep))
    rows.write_parquet(run_dir / "rows.parquet")
    dataset_rows = dataset.row_positions[excluded["spectrum"].to_numpy()]
    pl.DataFrame({"row": dataset_rows}).write_parquet(run_dir / "excluded.parquet")
    class_one = rows.filter(pl.col("class") == "class 1")
    tops = class_one.select(pl.col("spectral_cosines").list.first()).to_series()
    print(
        f"class-1 rows kept {class_one.height}; spectral top cosine median "
        f"{tops.median():.3f}, q75 {tops.quantile(0.75):.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
