import base64
import io
import json
import tarfile
from pathlib import Path

from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

ROOT = Path(__file__).resolve().parents[2]
ORIG_CODE = ROOT / "outputs/kaggle/ranker-wt-full-blind-inner/dataset/code"
BASE_NB = ROOT / "outputs/kaggle/ranker-roles/notebook-wt-blind-inner-five-rrf"
DEFAULT_OUT = ROOT / "outputs/experiments/fast-inference/s95-fast-notebook"


def build_overlay_b64() -> tuple[str, list[str]]:
    roots = [
        (ROOT / "src/enveda_casmi", "enveda_casmi"),
        (ROOT / "scripts/pipeline", "scripts/pipeline"),
    ]
    changed: list[tuple[Path, Path]] = []
    for base, prefix in roots:
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = Path(prefix) / path.relative_to(base)
            if str(rel) == "scripts/pipeline/joint_novo.py":
                continue
            orig = ORIG_CODE / rel
            if not orig.exists() or orig.read_bytes() != path.read_bytes():
                changed.append((rel, path))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", preset=9) as tf:
        for rel, path in changed:
            data = path.read_bytes()
            ti = tarfile.TarInfo(str(rel))
            ti.size = len(data)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
    raw = buf.getvalue()
    b64 = base64.b85encode(raw).decode("ascii")
    if len(b64) >= 350_000:
        raise ValueError(f"Overlay too large: {len(b64)} bytes")
    return b64, [str(rel) for rel, _ in changed]


def make_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def make_notebook(cells: list[str]) -> str:
    nb = {
        "cells": [make_cell(c) for c in cells],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    return json.dumps(nb, indent=1)


def build_cells(fast_mode: str, rrf_k: float, slice_n: int, overlay_b64: str) -> list[str]:
    orig_nb = json.loads((BASE_NB / "inference.ipynb").read_text())
    cell0 = "".join(orig_nb["cells"][0]["source"])
    if "SLICE = 10\n" not in cell0:
        raise ValueError("Expected SLICE = 10 in base notebook cell 0")
    cell0 = cell0.replace(
        "SLICE = 10\n",
        f"SLICE = {slice_n}\nFAST_MODE = {fast_mode!r}\nRRF_K = {rrf_k}\n",
    )
    cell0 += (
        f"\nOVERLAY_B64 = {overlay_b64!r}\n"
        "import base64 as _b64, io as _io, tarfile as _tf\n"
        "with _tf.open(fileobj=_io.BytesIO(_b64.b85decode(OVERLAY_B64)), mode=\"r:xz\") as _tar:\n"
        "    _tar.extractall(ranker_code)\n"
        "extras = [unit_extra(k) for k in UNITS]\n"
    )

    cell1 = """import threading
import time
import torch
import polars as pl

sys.path.insert(0, str(ranker_code))
from enveda_casmi.evaluation.metrics import validate_submission
from enveda_casmi.kaggle import discover_data_root

RESULT = Path("/kaggle/working/result")
RESULT.mkdir(parents=True, exist_ok=True)
submission = Path("/kaggle/working/submission.csv")
submission.unlink(missing_ok=True)

parts = max(torch.cuda.device_count(), 1)
data_root = discover_data_root()
present = pl.read_parquet(data_root / "test.parquet", columns=["molecule_id"])["molecule_id"]
signature = hashlib.sha256("\\n".join(present.unique().sort().to_list()).encode()).hexdigest()

active_root = data_root
merged = submission
sliced_mode = False
if len(UNITS) > 1 and signature == VISIBLE:
    ordered = present.unique(maintain_order=True).to_list()
    chosen = ordered[:: max(len(ordered) // SLICE, 1)][:SLICE]
    sliced_root = Path("/tmp/slice-data")
    sliced_root.mkdir(parents=True, exist_ok=True)
    pl.read_parquet(data_root / "test.parquet").filter(pl.col("molecule_id").is_in(chosen)).write_parquet(sliced_root / "test.parquet")
    pl.read_csv(data_root / "sample_submission.csv").filter(pl.col("molecule_id").is_in(chosen)).write_csv(sliced_root / "sample_submission.csv")
    active_root = sliced_root
    merged = Path("/tmp/slice-submission.csv")
    sliced_mode = True
print("visible slice" if sliced_mode else "all molecules", signature[:12], "FAST_MODE", FAST_MODE, "RRF_K", RRF_K, "GPUs", parts, flush=True)

if FAST_MODE == "fp16":
    g_amp, g_slot, g_emb, s_amp = "fp16", "fp16", "fp32", "fp16"
elif FAST_MODE == "fp32":
    g_amp, g_slot, g_emb, s_amp = "fp32", "fp32", "fp32", "fp32"
else:
    raise ValueError(f"Unsupported FAST_MODE: {FAST_MODE}")

def run_stage(label: str, cmd: list[str], report: dict):
    peak_used = [0]
    watching = [True]
    def watch():
        while watching[0]:
            info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
            used = int(info["MemTotal"].split()[0]) - int(info["MemAvailable"].split()[0])
            if used > peak_used[0]:
                peak_used[0] = used
            time.sleep(1)
    wt = threading.Thread(target=watch, daemon=True)
    wt.start()
    t0 = time.perf_counter()
    res = subprocess.run(
        cmd,
        cwd="/tmp",
        env=os.environ | {"PYTHONPATH": str(ranker_code), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )
    watching[0] = False
    wt.join()
    report[label] = {
        "exit": res.returncode,
        "wall_s": round(time.perf_counter() - t0, 2),
        "ram_peak_gib": round(peak_used[0] / 2**20, 2),
    }
    (RESULT / "timings.json").write_text(json.dumps(report, indent=1))
    print(label, report[label], flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"{label} failed with exit {res.returncode}")

works = [Path(f"/tmp/fast-work-{k}") for k in UNITS]
for w in works:
    shutil.rmtree(w, ignore_errors=True)
ckpts = [[str(p) for p in rankers_for(k)] for k in UNITS]
joints_s = json.dumps([str(joints[place]) for place, _ in enumerate(UNITS)])
extras_s = json.dumps([str(p) for p in extras])
works_s = json.dumps([str(p) for p in works])
glaciers_s = json.dumps([str(glaciers[place] / "glacier.pt") for place, _ in enumerate(UNITS)])
ckpts_s = json.dumps(ckpts)

report = {"data": "slice" if sliced_mode else "hidden", "fast_mode": FAST_MODE, "parts": parts, "units": UNITS, "merge_rule": MERGE, "rrf_k": RRF_K, "temperature": TEMPERATURE}
t_all = time.perf_counter()

run_stage("fast_joint", [
    sys.executable, "-m", "scripts.pipeline.fast_joint",
    "--joints", joints_s, "--extras", extras_s, "--works", works_s,
    "--data-root", str(active_root), "--parts", str(parts),
    "--graph-workers", "2",
], report)

run_stage("fast_prep", [
    sys.executable, "-m", "scripts.pipeline.fast_prep",
    "--joints", joints_s, "--extras", extras_s, "--works", works_s,
    "--priors", str(priors_local), "--data-root", str(active_root),
    "--pool", str(pool), "--retrieval-dir", str(retrieval),
    "--structures", str(bundle), "--members", str(ranker_dir / "members.parquet"),
    "--member-names", str(names), "--workers", "4", "--threads", "4",
], report)

run_stage("fast_glacier", [
    sys.executable, "-m", "scripts.pipeline.fast_glacier",
    "--works", works_s, "--glaciers", glaciers_s,
    "--amp-dtype", g_amp, "--slot-amp-dtype", g_slot, "--emb-amp-dtype", g_emb,
    "--batch-pairs", "21", "--workers", "4", "--threads", "4",
], report)

run_stage("fast_score", [
    sys.executable, "-m", "scripts.pipeline.fast_score",
    "--works", works_s, "--checkpoints", ckpts_s,
    "--output", str(merged), "--data-root", str(active_root),
    "--scored-dir", str(RESULT),
    "--merge", MERGE, "--rrf-k", str(RRF_K),
    "--amp-dtype", s_amp, "--threads", "4",
    *([ "--member-temperature", str(TEMPERATURE) ] if TEMPERATURE is not None else []),
], report)

shutil.copyfile(works[0] / "molecules.parquet", RESULT / "molecules.parquet")
for w in works:
    shutil.rmtree(w, ignore_errors=True)

if sliced_mode:
    full = pl.read_csv(data_root / "sample_submission.csv")
    sliced = dict(pl.read_csv(merged).iter_rows())
    out_df = pl.DataFrame(
        {
            "molecule_id": full["molecule_id"],
            "smiles": [sliced.get(name, value) for name, value in full.iter_rows()],
        }
    )
    validate_submission(out_df, full)
    out_df.write_csv(submission)
    shutil.copyfile(merged, RESULT / "submission-slice.csv")

report["total_s"] = round(time.perf_counter() - t_all, 2)
(RESULT / "timings.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1), flush=True)
"""
    return [cell0, cell1]


class BuildS95FastCLI(CLISettings):
    model_config = describe("Generate ready-to-submit S95 fast-inference Kaggle notebook")

    output: Path = Field(default=DEFAULT_OUT, description="Output notebook directory")
    fast_mode: str = Field(default="fp16", description="Default FAST_MODE constant: fp16 or fp32")
    rrf_k: float = Field(default=1.0, description="Default RRF_K constant (1.0 S95, 0.0 S98)")
    slice_n: int = Field(default=20, description="Visible commit slice molecule count")
    slug: str = Field(default="claverru/casmi-inference-s95-fast", description="Kaggle kernel id")
    title: str = Field(default="Casmi Inference S95 Fast", description="Kaggle kernel title")

    def cli_cmd(self) -> None:
        if self.fast_mode not in ("fp16", "fp32"):
            raise ValueError(f"Unsupported fast_mode: {self.fast_mode}")
        b64, changed = build_overlay_b64()
        cells = build_cells(self.fast_mode, self.rrf_k, self.slice_n, b64)
        self.output.mkdir(parents=True, exist_ok=True)
        meta = json.loads((BASE_NB / "kernel-metadata.json").read_text())
        meta["id"] = self.slug
        meta["title"] = self.title
        meta["code_file"] = "inference.ipynb"
        (self.output / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        (self.output / "inference.ipynb").write_text(make_notebook(cells))
        print(f"Built {self.output} ({len(changed)} overlay files, {len(b64)} base85 bytes)")


if __name__ == "__main__":
    CliApp.run(BuildS95FastCLI)
