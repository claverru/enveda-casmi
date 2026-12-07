import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

ROOT = Path(__file__).resolve().parents[2]


def stage_extra(root: Path, unit: int, out_dir: Path) -> Path:
    base = root / "outputs/kaggle/bank-extra-v2-definitive/dataset"
    if unit == 0:
        return base
    folder = out_dir / f"bank-extra-{unit}"
    folder.mkdir(parents=True, exist_ok=True)
    for item in base.iterdir():
        if item.name not in ("embeddings.npy", "manifest.json", "dataset-metadata.json"):
            target = folder / item.name
            if not target.exists():
                target.symlink_to(item.resolve())
    fold_dir = root / f"outputs/kaggle/bank-extra-definitive-fold{unit}"
    emb = folder / "embeddings.npy"
    if not emb.exists():
        emb.symlink_to((fold_dir / "embeddings.npy").resolve())
    shutil.copyfile(fold_dir / "manifest.json", folder / "manifest.json")
    return folder


def stage_priors(root: Path, out_dir: Path) -> Path:
    priors_local = out_dir / "priors-v4-merged"
    priors_local.mkdir(parents=True, exist_ok=True)
    v2 = root / "outputs/experiments/one-model-ranker/priors-v4"
    if v2.exists():
        return v2
    src_v2 = root / "outputs/kaggle/priors-v2/dataset"
    src_v4 = root / "outputs/kaggle/ranker-priors-v4/dataset"
    for item in src_v2.iterdir():
        target = priors_local / item.name
        if not target.exists():
            target.symlink_to(item.resolve())
    for item in src_v4.iterdir():
        if item.name != "dataset-metadata.json":
            target = priors_local / item.name
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(item.resolve())
    return priors_local


def run_step(label: str, cmd: list[str], out_dir: Path) -> dict:
    t0 = time.perf_counter()
    env = os.environ | {
        "PYTHONPATH": f"{ROOT}:{ROOT / 'src'}",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    res = subprocess.run(cmd, cwd=str(out_dir), env=env, capture_output=True, text=True, check=False)
    (out_dir / f"{label}.log").write_text(res.stdout + "\n" + res.stderr)
    wall = round(time.perf_counter() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(f"{label} failed ({res.returncode}):\n{res.stderr[-2500:]}")
    inner = {}
    for line in res.stdout.strip().splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                inner = json.loads(s)
            except json.JSONDecodeError:
                continue
    print(f"[{label}] done in {wall}s | {json.dumps(inner)[:240]}", flush=True)
    return {"wall_s": wall, "inner": inner}


class RunS98FastLocalCLI(CLISettings):
    model_config = describe("Run full 5-unit 25-ranker Fast S98 locally on RTX 3090")

    bench: Path = Field(
        default=Path("outputs/experiments/team-merge/bench-main")
    )
    output: Path = Field(
        default=Path("outputs/experiments/team-merge/s98-bench-main")
    )
    units: tuple[int, ...] = Field(default=(0, 1, 2, 3, 4))
    rrf_k: float = Field(default=0.0)
    glacier_amp: str = Field(default="bf16")
    slot_amp: str = Field(default="bf16")
    score_amp: str = Field(default="bf16")
    workers: int = Field(default=6)
    threads: int = Field(default=6)

    def cli_cmd(self) -> None:
        out = self.output.resolve()
        out.mkdir(parents=True, exist_ok=True)
        bench = self.bench.resolve()

        joints = [ROOT / f"outputs/kaggle/joint-definitive-fold{k}/dataset" for k in self.units]
        extras = [stage_extra(ROOT, k, out / "extra") for k in self.units]
        works = [out / f"work-{k}" for k in self.units]
        glaciers = [ROOT / f"outputs/kaggle/glacier-fold{k}-fixed/dataset/glacier.pt" for k in self.units]
        ranker_root = ROOT / "outputs/kaggle/ranker-wt-full-blind-inner/dataset"
        ckpts = [[str(ranker_root / f"rankers/r{j}/unit{k}.ckpt") for j in range(5)] for k in self.units]

        priors = stage_priors(ROOT, out)
        pool = ROOT / "data/prepared/pretraining-v1.1-da70167cce11"
        retrieval = ROOT / "data/prepared/retrieval-v1-62af54aa18f0"
        bundle = ROOT / "outputs/bundles/gate-512-b3-gated-full"
        members = ROOT / "data/prepared/database-members-v1/members.parquet"
        names = ROOT / "outputs/kaggle/member-names-store/member-names"

        joints_s = json.dumps([str(p) for p in joints])
        extras_s = json.dumps([str(p) for p in extras])
        works_s = json.dumps([str(p) for p in works])
        glaciers_s = json.dumps([str(p) for p in glaciers])
        ckpts_s = json.dumps(ckpts)

        t_all = time.perf_counter()
        rep = {"bench": str(bench), "units": list(self.units), "rrf_k": self.rrf_k}

        joint_done = all((w / "packs" / "joint" / "novo-masked-test.parquet").is_file() for w in works)
        if not joint_done:
            rep["fast_joint"] = run_step(
                "fast_joint",
                [
                    sys.executable,
                    "-m",
                    "scripts.pipeline.fast_joint",
                    "--joints",
                    joints_s,
                    "--extras",
                    extras_s,
                    "--works",
                    works_s,
                    "--data-root",
                    str(bench),
                    "--parts",
                    "1",
                    "--graph-workers",
                    "4",
                ],
                out,
            )
        prep_cmd = [
            sys.executable,
            "-m",
            "scripts.pipeline.fast_prep",
            "--joints",
            joints_s,
            "--extras",
            extras_s,
            "--works",
            works_s,
            "--priors",
            str(priors),
            "--data-root",
            str(bench),
            "--pool",
            str(pool),
            "--retrieval-dir",
            str(retrieval),
            "--structures",
            str(bundle),
            "--members",
            str(members),
            "--workers",
            str(self.workers),
            "--threads",
            str(self.threads),
        ]
        if (names / "manifest.json").is_file():
            prep_cmd.extend(["--member-names", str(names)])
        rep["fast_prep"] = run_step("fast_prep", prep_cmd, out)
        rep["fast_glacier"] = run_step(
            "fast_glacier",
            [
                sys.executable,
                "-m",
                "scripts.pipeline.fast_glacier",
                "--works",
                works_s,
                "--glaciers",
                glaciers_s,
                "--amp-dtype",
                self.glacier_amp,
                "--slot-amp-dtype",
                self.slot_amp,
                "--emb-amp-dtype",
                "fp32",
                "--batch-pairs",
                "42",
                "--workers",
                str(self.workers),
                "--threads",
                str(self.threads),
            ],
            out,
        )
        rep["fast_score"] = run_step(
            "fast_score",
            [
                sys.executable,
                "-m",
                "scripts.pipeline.fast_score",
                "--works",
                works_s,
                "--checkpoints",
                ckpts_s,
                "--output",
                str(out / "submission-s98.csv"),
                "--data-root",
                str(bench),
                "--scored-dir",
                str(out / "scored"),
                "--merge",
                "rrf",
                "--rrf-k",
                str(self.rrf_k),
                "--amp-dtype",
                self.score_amp,
                "--threads",
                str(self.threads),
            ],
            out,
        )
        rep["total_s"] = round(time.perf_counter() - t_all, 2)
        (out / "report.json").write_text(json.dumps(rep, indent=2))
        print(f"ALL DONE in {rep['total_s']}s -> {out / 'submission-s98.csv'}", flush=True)


if __name__ == "__main__":
    CliApp.run(RunS98FastLocalCLI)
