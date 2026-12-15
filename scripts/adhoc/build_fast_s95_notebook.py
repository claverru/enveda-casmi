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


def build_cells(
    fast_mode: str,
    rrf_k: float,
    slice_n: int,
    overlay_b64: str,
    forward_rerank: bool = False,
    w_ice: float = 0.15,
    w_fiora: float = 0.15,
    tau: float = 0.03,
    lock_mode: str = "none",
    top_n: int = 25,
    rerank_shas: dict[str, str] | None = None,
    np67m: dict | None = None,
) -> list[str]:
    orig_nb = json.loads((BASE_NB / "inference.ipynb").read_text())
    cell0 = "".join(orig_nb["cells"][0]["source"])
    if "SLICE = 10\n" not in cell0:
        raise ValueError("Expected SLICE = 10 in base notebook cell 0")
    cell0 = cell0.replace(
        "SLICE = 10\n",
        f"SLICE = {slice_n}\nFAST_MODE = {fast_mode!r}\nRRF_K = {rrf_k}\nFORWARD_RERANK = {forward_rerank!r}\n",
    )
    if forward_rerank:
        shas = rerank_shas or {}
        cell0 += (
            f"\nRERANK_W_ICE = {w_ice}\nRERANK_W_FIORA = {w_fiora}\n"
            f"RERANK_TAU = {tau}\nRERANK_LOCK = {lock_mode!r}\nRERANK_TOP_N = {top_n}\n"
            f"RERANK_SHAS = {shas!r}\n"
            "rerank_dir = single('forward-rerank-v2')\n"
            "_rm = manifest(rerank_dir)\n"
            "for _rel, _exp in RERANK_SHAS.items():\n"
            "    assert hashlib.sha256((rerank_dir / _rel).read_bytes()).hexdigest() == _exp, _rel\n"
            "assert _rm['ice_released_sha256'] == RERANK_SHAS['iceberg-released.pt']\n"
            "assert _rm['ice_finetuned_sha256'] == RERANK_SHAS['iceberg-finetuned.pt']\n"
            "assert _rm['fiora_state_sha256'] == RERANK_SHAS['fiora_OS_v1.0.0_state.pt']\n"
            "assert _rm['fiora_params_sha256'] == RERANK_SHAS['fiora_OS_v1.0.0_params.json']\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', *map(str, sorted((rerank_dir / 'wheels').glob('*.whl')))], check=True)\n"
        )
    if np67m is not None:
        cell0 += (
            f"\nNP67M = True\nNP67M_KEEP = {np67m['keep']}\nNP67M_ROWS = {np67m['rows']}\n"
            f"NP67M_BUDGET_S = {np67m['budget_s']}\nNP67M_BYTES = {np67m['bytes']!r}\n"
            "np67m_dirs = sorted({p.parent for p in Path('/kaggle/input').rglob('np_mass.npy') if len(p.relative_to('/kaggle/input').parts) <= 5})\n"
            "assert len(np67m_dirs) == 1, np67m_dirs\n"
            "np67m_src = np67m_dirs[0]\n"
            "for _name, _size in NP67M_BYTES.items():\n"
            "    assert (np67m_src / _name).stat().st_size == _size, _name\n"
            "pool_keys_dir = single('pool-keys')\n"
            f"assert manifest(pool_keys_dir)['keys_sha256'] == {np67m['keys_sha256']!r}\n"
            f"assert (pool_keys_dir / 'keys.parquet').stat().st_size == {np67m['keys_bytes']}\n"
        )
    else:
        cell0 += "\nNP67M = False\n"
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
elif FAST_MODE == "exact_fast":
    g_amp, g_slot, g_emb, s_amp = "bf16", "bf16", "fp32", "fp16"
elif FAST_MODE == "exact":
    g_amp, g_slot, g_emb, s_amp = "bf16", "bf16", "fp32", "fp32"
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
    "--batch-pairs", "42", "--workers", "4", "--threads", "4",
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

if FORWARD_RERANK:
    rerank_tmp = Path("/tmp/reranked-submission.csv")
    rerank_tmp.unlink(missing_ok=True)
    try:
        run_stage("fast_isomer_rerank", [
            sys.executable, "-m", "scripts.pipeline.fast_isomer_rerank",
            "--data-root", str(active_root),
            "--input-sub", str(merged),
            "--output-sub", str(rerank_tmp),
            "--scored-dir", str(RESULT),
            "--rerank-dir", str(rerank_dir),
            "--works", works_s,
            "--w-ice", str(RERANK_W_ICE),
            "--w-fiora", str(RERANK_W_FIORA),
            "--tau", str(RERANK_TAU),
            "--lock-mode", RERANK_LOCK,
            "--top-n", str(RERANK_TOP_N),
            "--ice-batch", "64",
            "--ice-atoms", "1536",
            "--fiora-batch", "64",
            "--workers", "4",
            "--parts", str(parts),
        ], report)
        validate_submission(pl.read_csv(rerank_tmp), pl.read_csv(active_root / "sample_submission.csv"))
        shutil.move(rerank_tmp, merged)
        print("forward rerank applied", flush=True)
    except Exception as _exc:
        import traceback
        traceback.print_exc()
        rerank_tmp.unlink(missing_ok=True)
        report["fast_isomer_rerank_failed"] = str(_exc)
        (RESULT / "timings.json").write_text(json.dumps(report, indent=1))

if NP67M:
    np67m_tmp = Path("/tmp/np67m-submission.csv")
    np67m_tmp.unlink(missing_ok=True)
    try:
        t_copy = time.perf_counter()
        np67m_local = Path("/tmp/np67m")
        np67m_local.mkdir(exist_ok=True)
        for _name in NP67M_BYTES:
            shutil.copyfile(np67m_src / _name, np67m_local / _name)
        report["np67m_copy_s"] = round(time.perf_counter() - t_copy, 2)
        run_stage("fast_np67m", [
            sys.executable, "-m", "scripts.pipeline.fast_np67m",
            "--data-root", str(active_root),
            "--train", str(data_root / "train.parquet"),
            "--input-sub", str(merged),
            "--output-sub", str(np67m_tmp),
            "--works", works_s,
            "--store", str(np67m_local),
            "--pool-keys", str(pool_keys_dir / "keys.parquet"),
            "--keep", str(NP67M_KEEP),
            "--rows", str(NP67M_ROWS),
            "--workers", "4",
            "--budget-s", str(NP67M_BUDGET_S),
            "--report", str(RESULT / "np67m.parquet"),
        ], report)
        _before = pl.read_csv(merged)
        _after = pl.read_csv(np67m_tmp)
        validate_submission(_after, pl.read_csv(active_root / "sample_submission.csv"))
        _locked = {m: s.split(";")[:NP67M_KEEP] for m, s in _before.iter_rows()}
        assert all(s.split(";")[:NP67M_KEEP] == _locked[m] for m, s in _after.iter_rows()), "np67m moved a locked rank"
        shutil.move(np67m_tmp, merged)
        print("np67m applied", flush=True)
    except Exception as _exc:
        import traceback
        traceback.print_exc()
        np67m_tmp.unlink(missing_ok=True)
        report["fast_np67m_failed"] = str(_exc)
        (RESULT / "timings.json").write_text(json.dumps(report, indent=1))
    shutil.rmtree("/tmp/np67m", ignore_errors=True)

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
    fast_mode: str = Field(default="exact", description="Default FAST_MODE constant: exact, exact_fast, or fp16")
    rrf_k: float = Field(default=1.0, description="Default RRF_K constant (1.0 S95, 0.0 S98)")
    slice_n: int = Field(default=20, description="Visible commit slice molecule count")
    slug: str = Field(default="claverru/casmi-inference-s95-fast", description="Kaggle kernel id")
    title: str = Field(default="Casmi Inference S95 Fast", description="Kaggle kernel title")
    forward_rerank: bool = Field(default=False, description="Enable ICEBERG + FIORA OS same-formula rerank")
    rerank_dataset: str = Field(default="claverru/casmi-forward-rerank-v2", description="Forward rerank dataset id")
    rerank_manifest: Path = Field(default=Path("outputs/kaggle/forward-rerank-v2/dataset/manifest.json"))
    rerank_w_ice: float = Field(default=0.15)
    rerank_w_fiora: float = Field(default=0.15)
    rerank_tau: float = Field(default=0.03)
    rerank_lock: str = Field(default="none")
    rerank_top_n: int = Field(default=25)
    np67m: bool = Field(default=False, description="Insert np67m natural-product candidates after the locked ranks")
    np67m_dataset: str = Field(default="centralyds/casmi-np67m", description="np67m store dataset id")
    np67m_store: Path = Field(default=Path("data/external/np67m"), description="Local copy of the np67m store")
    pool_keys_dataset: str = Field(default="claverru/casmi-pool-keys-v2", description="Pool keys dataset id")
    pool_keys_dir: Path = Field(default=Path("outputs/kaggle/pool-keys-v2/dataset"), description="Local pool keys dataset")
    np67m_keep: int = Field(default=2, description="Locked top ranks left in place")
    np67m_rows: int = Field(default=1, description="np67m rows inserted after the locked ranks")
    np67m_budget_s: float = Field(default=1200.0, description="np67m wall-clock budget")

    def cli_cmd(self) -> None:
        if self.fast_mode not in ("exact", "exact_fast", "fp16"):
            raise ValueError(f"Unsupported fast_mode: {self.fast_mode}")
        rerank_shas: dict[str, str] | None = None
        if self.forward_rerank:
            rm = json.loads(self.rerank_manifest.read_text())
            rerank_shas = {
                "iceberg-released.pt": rm["ice_released_sha256"],
                "iceberg-finetuned.pt": rm["ice_finetuned_sha256"],
                "fiora_OS_v1.0.0_state.pt": rm["fiora_state_sha256"],
                "fiora_OS_v1.0.0_params.json": rm["fiora_params_sha256"],
                **{f"wheels/{k}": v for k, v in rm["wheel_sha256"].items()},
            }
        np67m = None
        if self.np67m:
            np67m = {
                "keep": self.np67m_keep,
                "rows": self.np67m_rows,
                "budget_s": self.np67m_budget_s,
                "bytes": {n: (self.np67m_store / n).stat().st_size for n in ("np_mass.npy", "np_off.npy", "np_smiles.npy", "np_cnt.npy")},
                "keys_sha256": json.loads((self.pool_keys_dir / "manifest.json").read_text())["keys_sha256"],
                "keys_bytes": (self.pool_keys_dir / "keys.parquet").stat().st_size,
            }
        b64, changed = build_overlay_b64()
        cells = build_cells(
            self.fast_mode,
            self.rrf_k,
            self.slice_n,
            b64,
            forward_rerank=self.forward_rerank,
            w_ice=self.rerank_w_ice,
            w_fiora=self.rerank_w_fiora,
            tau=self.rerank_tau,
            lock_mode=self.rerank_lock,
            top_n=self.rerank_top_n,
            rerank_shas=rerank_shas,
            np67m=np67m,
        )
        self.output.mkdir(parents=True, exist_ok=True)
        meta = json.loads((BASE_NB / "kernel-metadata.json").read_text())
        meta["id"] = self.slug
        meta["title"] = self.title
        meta["code_file"] = "inference.ipynb"
        if self.forward_rerank and self.rerank_dataset not in meta["dataset_sources"]:
            meta["dataset_sources"].append(self.rerank_dataset)
        if self.np67m:
            meta["dataset_sources"] += [d for d in (self.pool_keys_dataset, self.np67m_dataset) if d not in meta["dataset_sources"]]
        (self.output / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        (self.output / "inference.ipynb").write_text(make_notebook(cells))
        print(f"Built {self.output} ({len(changed)} overlay files, {len(b64)} base85 bytes)")


if __name__ == "__main__":
    CliApp.run(BuildS95FastCLI)
