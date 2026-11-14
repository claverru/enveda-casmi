import shutil
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.spectra import ELECTRON_MASS

COPIED = ("solution.csv", "sample_submission.csv", "molecules.parquet")


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Electron-corrected copy of an evaluation set directory, CPU "
            "only, seconds: subtracts the electron mass from the positive-mode "
            "precursors and peaks of test.parquet, as the hidden test is corrected, and "
            "copies the solution, sample submission and molecules files"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    data: Path = Field(description="Evaluation set directory with test.parquet")
    output: Path = Field(description="Directory to write the corrected set into")


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    args.output.mkdir(parents=True, exist_ok=False)
    positive = pl.col("adduct").str.ends_with("+")
    test = pl.read_parquet(args.data / "test.parquet")
    test.with_columns(
        precursor_mz=pl.when(positive)
        .then(pl.col("precursor_mz") - ELECTRON_MASS)
        .otherwise(pl.col("precursor_mz")),
        ms2_mzs=pl.when(positive)
        .then(pl.col("ms2_mzs").list.eval(pl.element() - ELECTRON_MASS))
        .otherwise(pl.col("ms2_mzs")),
    ).write_parquet(args.output / "test.parquet")
    for name in COPIED:
        shutil.copy(args.data / name, args.output / name)
    summary = (
        f"{test.height} spectra, {test.filter(positive).height} positive-mode "
        f"corrected by {ELECTRON_MASS} Da\n"
    )
    print(summary, flush=True)
    (run_dir / "summary.md").write_text(summary)


if __name__ == "__main__":
    main()
