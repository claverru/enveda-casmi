from pathlib import Path

import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.chemistry import metric_key
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.inference.pipeline import molecule_candidates
from enveda_casmi.inference.ranking import FEATURES, candidate_table


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Candidate tables of an evaluation set, for diagnosis and "
            "offline scorer checks: runs the inference's candidate building "
            "(enveda_casmi.inference.pipeline) on a test-format directory with a "
            "solution.csv and molecules.parquet (scripts/tools/build_timstof_eval.py), "
            "writes every candidate's features with list memberships, a truth flag and "
            "the molecule's source and group, and a summary of whether the truth reached "
            "each list"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    bundle: Path = Field(description="Bundle directory")
    data: Path = Field(description="Evaluation set directory")
    pool: Path = Field(description="Structure pool directory")
    retrieval: Path = Field(description="Retrieval cache directory")


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    found = molecule_candidates(
        args.bundle, args.data, args.pool, args.retrieval, torch.device("cuda")
    )
    solution = pl.read_csv(args.data / "solution.csv")
    answers = dict(
        zip(
            solution["molecule_id"].to_list(),
            [metric_key(smiles) for smiles in solution["smiles"].to_list()],
            strict=True,
        )
    )
    molecules = pl.read_parquet(args.data / "molecules.parquet").select(
        "molecule_id", "source", "group", "mass"
    )
    tables, reach = [], []
    for name, molecule, lists in zip(
        found.molecule_ids, found.inputs, found.lists, strict=True
    ):
        answer = answers[name]
        keys, features = candidate_table(molecule, lists)
        reach.append(
            {
                "molecule_id": name,
                "in_spectral": any(key == answer for key, _ in lists.spectral),
                "in_fingerprint": answer in lists.fingerprint,
                "fingerprint_rank": lists.fingerprint.index(answer) + 1
                if answer in lists.fingerprint
                else None,
                "in_novo": any(key == answer for key, _ in lists.novo),
                "spectral_top": lists.spectral[0][1] if lists.spectral else None,
                "candidates": len(keys),
            }
        )
        if keys:
            tables.append(
                pl.DataFrame(
                    features, schema=list(FEATURES), orient="row"
                ).with_columns(
                    molecule_id=pl.lit(name),
                    key=pl.Series(keys),
                    truth=pl.Series([key == answer for key in keys]),
                )
            )
    frame = pl.concat(tables).join(molecules, on="molecule_id")
    frame.write_parquet(run_dir / "tables.parquet")
    reached = pl.DataFrame(reach).join(molecules, on="molecule_id")
    reached.write_parquet(run_dir / "reach.parquet")
    summary = reached.group_by("source", "group").agg(
        pl.len().alias("molecules"),
        pl.col("in_spectral").mean(),
        pl.col("in_fingerprint").mean(),
        (pl.col("fingerprint_rank") <= 25).mean().alias("fingerprint_top25"),
        pl.col("in_novo").mean(),
        (pl.col("in_spectral") | pl.col("in_fingerprint") | pl.col("in_novo"))
        .mean()
        .alias("anywhere"),
        pl.col("spectral_top").median(),
    )
    with pl.Config(tbl_cols=-1, tbl_width_chars=200):
        print(summary, flush=True)
    (run_dir / "summary.md").write_text(str(summary) + "\n")


if __name__ == "__main__":
    main()
