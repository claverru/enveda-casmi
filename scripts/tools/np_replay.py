import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import polars as pl
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand

from enveda_casmi.cli import CLISettings, command, describe

NATURAL = "enveda-np-examples, fold 0"
PIPELINE = Path("enveda_casmi/inference/pipeline.py")
FREE_RAM_GB = 20
RAM_WAIT_S = 1800
START_GAP_S = 60
PATCHES = (
    (
        "    encoded, queries, query_owners = [], [], []\n",
        (
            "    import os\n\n"
            '    exclusion = os.environ.get("TRUTH_EXCLUDE")\n'
            "    truths = np.full(groups.height, UNKNOWN_STRUCTURE, np.int64)\n"
            "    if exclusion:\n"
            "        table = pl.read_parquet(exclusion)\n"
            '        known = dict(zip(table["molecule_id"], table["truth_structure"], strict=True))\n'
            "        truths = np.array(\n"
            '            [known.get(name, UNKNOWN_STRUCTURE) for name in groups["molecule_id"]],\n'
            "            np.int64,\n"
            "        )\n"
            "    encoded, queries, query_owners = [], [], []\n"
        ),
    ),
    (
        (
            '            batch["spectrum_structures"] = torch.full(\n'
            "                (len(indices),), UNKNOWN_STRUCTURE, device=device\n"
            "            )\n"
        ),
        (
            "            own = truths[first * MOLECULE_BATCH : first * MOLECULE_BATCH + len(positions)]\n"
            '            batch["spectrum_structures"] = torch.from_numpy(own[owners]).to(device)\n'
        ),
    ),
    (
        "torch.cat(queries), torch.cat(query_owners), masses, guesses\n",
        "torch.cat(queries), torch.cat(query_owners), masses, guesses + int(bool(exclusion))\n",
    ),
    (
        (
            "        for item, score in zip(ids, scores, strict=True):\n"
            "            record = labelled[item]\n"
        ),
        (
            "        kept = [\n"
            "            (item, score)\n"
            "            for item, score in zip(ids, scores, strict=True)\n"
            "            if item != truths[index]\n"
            "        ][:guesses]\n"
            "        for item, score in kept:\n"
            "            record = labelled[item]\n"
        ),
    ),
    (
        (
            "    queries = [\n"
            "        (masses[index], query_spectra(arrays, positions, positions), NO_GROUP)"
        ),
        (
            "    if exclusion:\n"
            '        grouped = np.asarray(references.state["structures"]).astype(np.int64)\n'
            '        if torch.is_tensor(references.state["groups"]):\n'
            '            grouped = torch.from_numpy(grouped).to(references.state["groups"].device)\n'
            '        references.state["groups"] = grouped\n'
            "    queries = [\n"
            "        (\n"
            "            masses[index],\n"
            "            query_spectra(arrays, positions, positions),\n"
            "            int(truths[index]) if exclusion else NO_GROUP,\n"
            "        )"
        ),
    ),
)


class Kernel(BaseModel):
    name: str
    code: Path
    bundle: Path
    glacier: Path | None = None
    scorer: Path
    joint: Path
    joint_script: Path


class BuildCommand(BaseModel):
    model_config = describe(
        "Write the fold-0 enveda-np-examples molecules of the timsTOF set with "
        "their metric keys"
    )

    source: Path = Field(
        default=Path("data/prepared/timstof-eval"),
        description="timsTOF evaluation set of scripts.tools.build_timstof_eval",
    )
    output: Path = Field(
        default=Path("data/prepared/np-replay"), description="Directory to write"
    )

    def cli_cmd(self) -> None:
        build(self)


class RunCommand(BaseModel):
    model_config = describe(
        "Replay kernels on the set with own structures excluded and report against "
        "the first"
    )

    kernels: Path = Field(
        description="JSON list of kernels, each with name, code (the kernel's "
        "assembled predict code), bundle, glacier (optional), scorer, joint (joint "
        "dataset) and joint_script (a joint_novo.py with --exclude-truths); the first "
        "is the reference"
    )
    data: Path = Field(
        default=Path("data/prepared/np-replay"), description="Set of the build action"
    )
    output: Path = Field(description="Directory for patched code, lists and report")
    pool: Path = Field(
        default=Path("data/prepared/pretraining-v1.1-da70167cce11"),
        description="Structure pool directory",
    )
    retrieval: Path = Field(
        default=Path("data/prepared/retrieval-v1-62af54aa18f0"),
        description="Retrieval cache directory",
    )
    samples: int = Field(default=64, description="Joint de novo samples per molecule")
    parallel: int = Field(default=2, description="Predict processes at once")

    def cli_cmd(self) -> None:
        run(self)


class ReplayCLI(CLISettings):
    model_config = describe(
        "Natural-product replay, the check before a submission: build writes the "
        "held-out fold-0 enveda-np-examples molecules of the timsTOF set as a class-2 "
        "test (own structures to exclude); run copies each kernel's predict code, "
        "patches it to exclude each molecule's own structure from the kNN prior, the "
        "spectral list and the analogue store, runs the joint step with "
        "--exclude-truths and the predicts in parallel, and reports MRR@25, top-1 and "
        "molecules won or lost against the first kernel"
    )

    build: CliSubCommand[BuildCommand] = command(BuildCommand)
    run: CliSubCommand[RunCommand] = command(RunCommand)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


def build(cli: BuildCommand) -> None:
    from enveda_casmi.chemistry import metric_key

    molecules = pl.read_parquet(cli.source / "molecules.parquet").filter(
        pl.col("source") == NATURAL
    )
    names = molecules["molecule_id"].implode()
    solution = pl.read_csv(cli.source / "solution.csv").filter(
        pl.col("molecule_id").is_in(names)
    )
    keys = {name: metric_key(text) for name, text in solution.iter_rows()}
    cli.output.mkdir(parents=True, exist_ok=True)
    molecules.with_columns(
        metric_key=pl.Series([keys[name] for name in molecules["molecule_id"]])
    ).write_parquet(cli.output / "molecules.parquet")
    solution.write_csv(cli.output / "solution.csv")
    pl.read_parquet(cli.source / "test.parquet").filter(
        pl.col("molecule_id").is_in(names)
    ).write_parquet(cli.output / "test.parquet")
    pl.read_csv(cli.source / "sample_submission.csv").filter(
        pl.col("molecule_id").is_in(names)
    ).write_csv(cli.output / "sample_submission.csv")
    print(f"{molecules.height} molecules to {cli.output}", flush=True)


def patched_code(kernel: Kernel, output: Path) -> Path:
    code = output / f"code-{kernel.name}"
    if code.exists():
        shutil.rmtree(code)
    shutil.copytree(kernel.code, code)
    text = (code / PIPELINE).read_text()
    for old, new in PATCHES:
        if text.count(old) != 1:
            raise ValueError(f"{kernel.name}: pipeline.py lacks {old.strip()[:60]!r}")
        text = text.replace(old, new)
    (code / PIPELINE).write_text(text)
    return code


def truth_table(kernel: Kernel, data: Path, output: Path) -> Path:
    place = {
        key: index
        for index, key in enumerate(
            pl.read_parquet(
                kernel.bundle / "structures.parquet", columns=["metric_key"]
            )["metric_key"]
        )
    }
    molecules = pl.read_parquet(data / "molecules.parquet")
    missing = [key for key in molecules["metric_key"] if key not in place]
    if missing:
        raise ValueError(f"{kernel.name}: {len(missing)} truths outside the bundle")
    path = output / f"truths-{kernel.name}.parquet"
    molecules.select(
        "molecule_id",
        truth_structure=pl.Series([place[key] for key in molecules["metric_key"]]),
    ).write_parquet(path)
    return path


def free_ram_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576
    raise ValueError("no MemAvailable")


def launch(jobs: list[tuple[str, list[str], dict, Path, Path]], parallel: int) -> None:
    running, failed = [], []
    pending = list(jobs)
    waited = 0.0
    while pending or running:
        if waited > RAM_WAIT_S:
            raise RuntimeError(f"under {FREE_RAM_GB} GB free for {RAM_WAIT_S} s")
        for job in [job for job in running if job[1].poll() is not None]:
            running.remove(job)
            status = "done" if job[1].returncode == 0 else "FAILED"
            print(f"{time.strftime('%T')} {job[0]} {status}", flush=True)
            if job[1].returncode:
                failed.append(job[0])
        if pending and len(running) < parallel and free_ram_gb() >= FREE_RAM_GB:
            name, arguments, environment, folder, log = pending.pop(0)
            print(f"{time.strftime('%T')} {name} start", flush=True)
            with log.open("w") as handle:
                running.append(
                    (
                        name,
                        subprocess.Popen(
                            arguments,
                            cwd=folder,
                            env=os.environ | environment,
                            stdout=handle,
                            stderr=subprocess.STDOUT,
                        ),
                    )
                )
            waited = 0.0
            time.sleep(START_GAP_S)
            continue
        if pending and len(running) < parallel:
            waited += 5
        time.sleep(5)
    if failed:
        raise RuntimeError(f"failed: {', '.join(failed)}")


def run(cli: RunCommand) -> None:
    kernels = [Kernel(**item) for item in json.loads(cli.kernels.read_text())]
    root = Path.cwd()
    output = cli.output.resolve()
    data = cli.data.resolve()
    output.mkdir(parents=True, exist_ok=True)
    python = str(root / ".venv/bin/python")
    environment = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    joints = {}
    for kernel in kernels:
        joints.setdefault((kernel.joint.resolve(), kernel.joint_script.resolve()), [])
        joints[(kernel.joint.resolve(), kernel.joint_script.resolve())].append(
            kernel.name
        )
    novo = {}
    jobs = []
    for number, ((joint, script), names) in enumerate(joints.items()):
        path = output / f"novo-{number}.parquet"
        for name in names:
            novo[name] = path
        if path.exists():
            print(f"joint {number} ({', '.join(names)}) reused {path.name}", flush=True)
            continue
        jobs.append(
            (
                f"joint {number} ({', '.join(names)})",
                [
                    python,
                    str(script),
                    "--joint",
                    str(joint),
                    "--output",
                    str(path),
                    "--data-root",
                    str(data),
                    "--samples",
                    str(cli.samples),
                    "--exclude-truths",
                ],
                environment | {"PYTHONPATH": str(joint / "code")},
                root,
                output / f"joint-{number}.log",
            )
        )
    launch(jobs, cli.parallel)
    jobs = []
    for kernel in kernels:
        code = patched_code(kernel, output)
        arguments = [
            python,
            "-m",
            "scripts.pipeline.predict",
            "--bundle",
            str(kernel.bundle.resolve()),
            "--output",
            str(output / f"submission-{kernel.name}.csv"),
            "--pool",
            str(cli.pool.resolve()),
            "--retrieval",
            str(cli.retrieval.resolve()),
            "--novo",
            str(novo[kernel.name]),
            "--scorer",
            str(kernel.scorer.resolve()),
            "--data-root",
            str(data),
        ]
        if kernel.glacier is not None:
            arguments += ["--glacier", str(kernel.glacier.resolve())]
        jobs.append(
            (
                f"predict {kernel.name}",
                arguments,
                environment
                | {
                    "PYTHONPATH": str(code),
                    "TRUTH_EXCLUDE": str(truth_table(kernel, data, output)),
                },
                code,
                output / f"predict-{kernel.name}.log",
            )
        )
    launch(jobs, cli.parallel)
    report(kernels, data, output)


def report(kernels: list[Kernel], data: Path, output: Path) -> None:
    from enveda_casmi.chemistry import metric_key
    from enveda_casmi.evaluation.metrics import (
        MAX_GUESSES,
        parse_guesses,
        reciprocal_rank,
    )

    keys = {}

    def key(text: str):
        if text not in keys:
            keys[text] = metric_key(text)
        return keys[text]

    answers = {
        name: key(text) for name, text in pl.read_csv(data / "solution.csv").iter_rows()
    }
    frame = pl.DataFrame({"molecule_id": list(answers)})
    for kernel in kernels:
        guesses = dict(
            pl.read_csv(output / f"submission-{kernel.name}.csv").iter_rows()
        )
        frame = frame.with_columns(
            pl.Series(
                kernel.name,
                [
                    reciprocal_rank(
                        [
                            key(item)
                            for item in parse_guesses(guesses.get(name, ""))[
                                :MAX_GUESSES
                            ]
                        ],
                        answers[name],
                    )
                    for name in frame["molecule_id"]
                ],
            )
        )
    first = kernels[0].name
    result = {
        kernel.name: {
            "mrr": round(float(frame[kernel.name].mean()), 4),
            "top-1": round(float((frame[kernel.name] == 1).mean()), 4),
            "better": int((frame[kernel.name] > frame[first]).sum()),
            "worse": int((frame[kernel.name] < frame[first]).sum()),
        }
        for kernel in kernels
    }
    frame.write_parquet(output / "reciprocal-ranks.parquet")
    (output / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1), flush=True)


def main() -> None:
    CliApp.run(ReplayCLI)


if __name__ == "__main__":
    main()
