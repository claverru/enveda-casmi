import json
import os
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments
from scripts.pipeline.export import SCORER, copy_code

ROOT = Path(__file__).resolve().parents[2]


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Bundle evaluation as one queue job: fits the candidate scorer "
            "on validation tables, copies a base bundle (hard links) with fresh code and "
            "that scorer, runs `just infer` on each evaluation directory and scores it "
            "with `just score`; writes the scores as summary.json in the run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    base: Path = Field(description="Bundle to copy")
    bundle: Path = Field(description="New bundle directory")
    tables: Path = Field(description="Validation tables.parquet for the scorer fit")
    sets: tuple[Path, ...] = Field(description="Evaluation directories")
    pool: Path = Field(description="Structure pool directory")
    retrieval: Path = Field(description="Retrieval cache directory")


def run(command: list[str], log: Path) -> str:
    with log.open("w") as stream:
        result = subprocess.run(
            command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False
        )
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)} failed; see {log}")
    return log.read_text()


def main() -> None:
    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    scorer = run_dir / SCORER
    run(
        [
            "uv",
            "run",
            "--locked",
            "python",
            "-m",
            "scripts.tools.fit_candidate_scorer",
            "--tables",
            str(args.tables),
            "--output",
            str(scorer),
        ],
        run_dir / "fit.log",
    )
    if args.bundle.exists():
        shutil.rmtree(args.bundle)
    shutil.copytree(
        args.base,
        args.bundle,
        copy_function=os.link,
        ignore=shutil.ignore_patterns("code", SCORER),
    )
    copy_code(args.bundle / "code")
    shutil.copy2(scorer, args.bundle / SCORER)
    scores = {}
    for directory in args.sets:
        output = run_dir / directory.name / "submission.csv"
        run(
            [
                "just",
                "infer",
                str(args.bundle),
                str(directory),
                str(output),
                "--pool",
                str(args.pool),
                "--retrieval",
                str(args.retrieval),
            ],
            run_dir / f"infer-{directory.name}.log",
        )
        text = run(
            [
                "just",
                "score",
                "--submission",
                str(output),
                "--solution",
                str(directory / "solution.csv"),
            ],
            run_dir / f"score-{directory.name}.log",
        )
        scores[directory.name] = json.loads(text.strip().splitlines()[-1])["mrr25"]
        print(f"{directory.name}: MRR@25 {scores[directory.name]:.3f}", flush=True)
    (run_dir / "summary.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
