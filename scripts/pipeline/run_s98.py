import hashlib
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

RUNNER_ROOT = Path(__file__).resolve().parent
if str(RUNNER_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNNER_ROOT))
REPO_SRC = RUNNER_ROOT.parents[1] / "src"
if REPO_SRC.is_dir() and str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))
if RUNNER_ROOT.name == "pipeline" and str(RUNNER_ROOT.parents[1]) not in sys.path:
    sys.path.insert(0, str(RUNNER_ROOT.parents[1]))

import polars as pl
import rdkit
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import validate_submission

RDLogger.DisableLog("rdApp.*")

UNITS = (0, 1, 2, 3, 4)
EXPECTED_RDKIT = "2026.03.3"
HASH_CHUNK = 8 * 1024 * 1024
VOTES_COLUMNS = [
    "molecule_id",
    "unit",
    "rank",
    "smiles",
    "ik14",
    "metric_key",
    "score",
    "from_bank",
    "source",
]
MODE_AMP = {
    "exact": ("bf16", "bf16", "fp32", "fp32"),
    "exact_fast": ("bf16", "bf16", "fp32", "fp16"),
    "fp16": ("fp16", "fp16", "fp32", "fp16"),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _check_deadline(deadline: float | None, stage: str) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.time()
    if remaining <= 5.0:
        raise TimeoutError(f"deadline reached before {stage} ({remaining:.1f}s left)")
    return remaining


def _discover_mounts(input_root: Path, manifest_meta: dict) -> dict[str, Path]:
    mounted: dict[str, list[Path]] = {}
    for path in sorted(input_root.rglob("manifest.json")):
        if len(path.relative_to(input_root).parts) <= 5:
            kind = json.loads(path.read_text()).get("kind")
            mounted.setdefault(kind, []).append(path.parent)

    def single(kind: str) -> Path:
        found = mounted.get(kind, [])
        if len(found) != 1:
            raise RuntimeError(f"Expected one mounted {kind}, found {found}")
        return found[0]

    def by_sha(kind: str, field: str, wanted: list[str]) -> list[Path]:
        found = {
            json.loads((folder / "manifest.json").read_text())[field]: folder
            for folder in mounted.get(kind, [])
        }
        if len(found) != len(mounted.get(kind, [])) or set(found) != set(wanted):
            raise RuntimeError(f"Mount mismatch for {kind}: {sorted(found)}")
        return [found[sha] for sha in wanted]

    joints = by_sha("joint", "checkpoint_sha256", manifest_meta["joint_shas"])
    glaciers = by_sha("glacier", "glacier_sha256", manifest_meta["glacier_shas"])
    resolved = {
        "bundle": single("bundle"),
        "pretraining": single("pretraining"),
        "retrieval": single("retrieval"),
        "bank_extra": single("bank-extra"),
        "ranker_priors": single("ranker-priors"),
        "adduct_prior": single("adduct-prior"),
        "ranker": single("ranker"),
        "ranker_unit_inner": single("ranker-unit-inner"),
        "member_names": single("member-names"),
    }
    for k in UNITS:
        resolved[f"joint_{k}"] = joints[k]
        resolved[f"glacier_{k}"] = glaciers[k]
    return resolved


def _load_local_sources(path: Path) -> dict[str, Path]:
    raw = json.loads(path.read_text())
    resolved = {
        k: Path(v)
        for k, v in raw.items()
        if k not in ("joints", "glaciers")
    }
    if "joints" in raw:
        for k, v in enumerate(raw["joints"]):
            resolved[f"joint_{k}"] = Path(v)
    if "glaciers" in raw:
        for k, v in enumerate(raw["glaciers"]):
            resolved[f"glacier_{k}"] = Path(v)
    return resolved


def verify_manifest(
    sources: dict[str, Path],
    manifest_data: dict,
    deadline: float | None,
    workers: int,
) -> float:
    _check_deadline(deadline, "sha256_verify")
    t0 = time.perf_counter()
    tasks: list[tuple[str, str, Path, str]] = []
    for role, files in manifest_data["files"].items():
        if role not in sources:
            raise RuntimeError(f"Missing required source role: {role}")
        base = sources[role]
        for rel, expected in files.items():
            target = base / rel
            if not target.is_file():
                raise FileNotFoundError(f"Missing pinned file: {role}/{rel} ({target})")
            tasks.append((role, rel, target, expected))

    def check_one(item: tuple[str, str, Path, str]) -> None:
        role, rel, target, expected = item
        actual = _sha256_file(target)
        if actual != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for {role}/{rel}: expected {expected}, got {actual}"
            )

    with ThreadPoolExecutor(max_workers=min(max(workers, 1), 4)) as pool:
        for _ in pool.map(check_one, tasks):
            _check_deadline(deadline, "sha256_verify")
    return round(time.perf_counter() - t0, 2)


def _prepare_data_root(test_path: Path, data_root: Path) -> pl.DataFrame:
    data_root.mkdir(parents=True, exist_ok=True)
    test_link = data_root / "test.parquet"
    if test_link.exists() or test_link.is_symlink():
        test_link.unlink()
    test_link.symlink_to(test_path.resolve())
    mids = (
        pl.read_parquet(test_path, columns=["molecule_id"])["molecule_id"]
        .cast(pl.String)
        .unique(maintain_order=True)
    )
    if mids.len() == 0:
        raise ValueError(f"No molecules found in {test_path}")
    sibling = test_path.parent / "sample_submission.csv"
    sample_dst = data_root / "sample_submission.csv"
    if sibling.is_file():
        sib_df = pl.read_csv(
            sibling, schema_overrides={"molecule_id": pl.String, "smiles": pl.String}
        )
        if set(sib_df["molecule_id"].to_list()) == set(mids.to_list()):
            sib_df.write_csv(sample_dst)
            return sib_df
    sample_df = pl.DataFrame({"molecule_id": mids, "smiles": ["C"] * mids.len()})
    sample_df.write_csv(sample_dst)
    return sample_df


def _prepare_pool(pool_dir: Path, dst: Path) -> Path:
    if not (pool_dir / "keys.parquet").is_file():
        return pool_dir
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for item in pool_dir.iterdir():
        if item.name not in ("keys.parquet", "dataset-metadata.json"):
            (dst / item.name).symlink_to(item.resolve())
    return dst


def _prepare_priors(priors_dir: Path, adducts_dir: Path, dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for item in priors_dir.iterdir():
        if item.name != "dataset-metadata.json":
            (dst / item.name).symlink_to(item.resolve())
    for name in ("adducts.npz", "fit.json"):
        target = dst / name
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to((adducts_dir / name).resolve())
    return dst


def _prepare_extras(bank_extra: Path, ranker_dir: Path, work: Path) -> list[Path]:
    extras: list[Path] = []
    for k in UNITS:
        if k == 0:
            extras.append(bank_extra)
            continue
        folder = work / f"bank-extra-{k}"
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for item in bank_extra.iterdir():
            if item.name not in ("embeddings.npy", "manifest.json", "dataset-metadata.json"):
                (folder / item.name).symlink_to(item.resolve())
        (folder / "embeddings.npy").symlink_to(
            (ranker_dir / "extra-embeddings" / f"fold{k}.npy").resolve()
        )
        shutil.copyfile(
            ranker_dir / "extra-embeddings" / f"fold{k}-manifest.json",
            folder / "manifest.json",
        )
        extras.append(folder)
    return extras


def _raw_ik14_batch(smiles_list: list[str]) -> list[tuple[str, str | None]]:
    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str | None]] = []
    for s in smiles_list:
        ik: str | None = None
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                raw = Chem.MolToInchiKey(mol)
                ik = raw[:14] if raw else None
        except (ValueError, RuntimeError, TypeError):
            ik = None
        out.append((s, ik))
    return out


def _compute_ik14_map(smiles: list[str], workers: int) -> dict[str, str | None]:
    if not smiles:
        return {}
    if workers <= 1 or len(smiles) < 2000:
        return dict(_raw_ik14_batch(smiles))
    chunk = max(256, len(smiles) // (workers * 4))
    batches = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    out: dict[str, str | None] = {}
    with multiprocessing.get_context("spawn").Pool(min(workers, len(batches))) as pool:
        for part in pool.imap_unordered(_raw_ik14_batch, batches):
            out.update(part)
    return out


def build_votes(
    scored_dir: Path,
    works: list[Path],
    sample_df: pl.DataFrame,
    out_path: Path,
    workers: int = 4,
) -> dict[str, int]:
    expected_mids = set(sample_df["molecule_id"].cast(pl.String).to_list())
    unit_frames: list[pl.DataFrame] = []
    unique_smiles: set[str] = set()

    for u, work_u in zip(UNITS, works, strict=True):
        scored_p = scored_dir / f"scored-{u}.parquet"
        if not scored_p.is_file():
            raise FileNotFoundError(f"Missing {scored_p}")
        mols = pl.read_parquet(
            work_u / "molecules.parquet", columns=["molecule_id"]
        ).with_row_index("molecule")
        structs = pl.read_parquet(
            work_u / "structures.parquet", columns=["sid", "key", "smiles"]
        )
        cands = pl.read_parquet(
            work_u / "packs" / "joint" / "candidates-class2.parquet",
            columns=["molecule", "sid", "bank", "fingerprint_rank", "deriv_rank", "novo"],
        )
        cand_meta = (
            cands.join(mols, on="molecule", how="inner")
            .join(structs, on="sid", how="inner")
            .with_columns(
                from_bank=pl.col("bank").fill_null(False),
                source=pl.when(pl.col("bank").fill_null(False))
                .then(pl.lit("bank"))
                .when(pl.col("fingerprint_rank") >= 0)
                .then(pl.lit("pool"))
                .when(pl.col("deriv_rank") >= 0)
                .then(pl.lit("deriv"))
                .otherwise(pl.lit("de_novo")),
            )
            .select("molecule_id", "key", "smiles", "from_bank", "source")
        )
        by_key: dict[tuple[str, str], tuple[bool, str]] = {}
        by_smi: dict[tuple[str, str], tuple[bool, str]] = {}
        for mid, key, smi, fb, src in cand_meta.iter_rows():
            mid_s = str(mid)
            val = (bool(fb), str(src))
            if key:
                prev = by_key.get((mid_s, str(key)))
                if prev is None or (val[0] and not prev[0]):
                    by_key[(mid_s, str(key))] = val
            if smi:
                prev_s = by_smi.get((mid_s, str(smi)))
                if prev_s is None or (val[0] and not prev_s[0]):
                    by_smi[(mid_s, str(smi))] = val

        scored = pl.read_parquet(
            scored_p, columns=["molecule_id", "keys", "smiles", "scores"]
        )
        rows = []
        seen_mids: set[str] = set()
        for mid, keys, smis, scores in scored.iter_rows():
            mid_s = str(mid)
            seen_mids.add(mid_s)
            for rank_idx, (k, smi, sc) in enumerate(
                zip(keys, smis, scores, strict=True), start=1
            ):
                sc_f = float(sc)
                if not math.isfinite(sc_f):
                    raise ValueError(f"Non-finite score in unit {u} for {mid_s}")
                smi_s = str(smi)
                k_s = str(k) if k else None
                meta = (
                    by_key.get((mid_s, k_s)) if k_s else None
                ) or by_smi.get((mid_s, smi_s))
                if meta is None:
                    fb, src = False, "de_novo"
                else:
                    fb, src = meta
                unique_smiles.add(smi_s)
                rows.append((mid_s, u, rank_idx, smi_s, k_s, sc_f, fb, src))

        if seen_mids != expected_mids:
            missing = sorted(expected_mids - seen_mids)[:5]
            raise RuntimeError(f"Unit {u} missing molecules in scored parquet: {missing}")

        unit_frames.append(
            pl.DataFrame(
                rows,
                schema={
                    "molecule_id": pl.String,
                    "unit": pl.Int8,
                    "rank": pl.Int32,
                    "smiles": pl.String,
                    "metric_key": pl.String,
                    "score": pl.Float64,
                    "from_bank": pl.Boolean,
                    "source": pl.String,
                },
                orient="row",
            )
        )

    all_votes = pl.concat(unit_frames, how="vertical")
    ik_map = _compute_ik14_map(sorted(unique_smiles), workers)
    ik_df = pl.DataFrame(
        {"smiles": list(ik_map.keys()), "ik14": list(ik_map.values())},
        schema={"smiles": pl.String, "ik14": pl.String},
    )
    all_votes = all_votes.join(ik_df, on="smiles", how="left")

    missing_mk = (
        all_votes.filter(pl.col("metric_key").is_null())["smiles"].unique().to_list()
    )
    if missing_mk:
        mk_map = {s: metric_key(s) for s in missing_mk}
        mk_df = pl.DataFrame(
            {"smiles": list(mk_map.keys()), "mk_fill": list(mk_map.values())},
            schema={"smiles": pl.String, "mk_fill": pl.String},
        )
        all_votes = (
            all_votes.join(mk_df, on="smiles", how="left")
            .with_columns(metric_key=pl.coalesce(["metric_key", "mk_fill"]))
            .drop("mk_fill")
        )

    all_votes = all_votes.select(VOTES_COLUMNS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_votes.write_parquet(out_path)
    return {
        "rows": all_votes.height,
        "unique_smiles": len(unique_smiles),
        "molecules": len(expected_mids),
        "units": len(UNITS),
    }


def _mem_used_kib() -> int:
    info = dict(
        line.split(":", 1)
        for line in Path("/proc/meminfo").read_text().splitlines()
        if ":" in line
    )
    return int(info["MemTotal"].split()[0]) - int(info["MemAvailable"].split()[0])


def _run_stage(
    label: str,
    cmd: list[str],
    work: Path,
    env: dict[str, str],
    deadline: float | None,
) -> dict:
    remaining = _check_deadline(deadline, label)
    base_kib = _mem_used_kib()
    peak_kib = [base_kib]
    watching = [True]

    def watch() -> None:
        while watching[0]:
            peak_kib[0] = max(peak_kib[0], _mem_used_kib())
            time.sleep(1.0)

    wt = threading.Thread(target=watch, daemon=True)
    wt.start()
    t0 = time.perf_counter()
    try:
        res = subprocess.run(
            cmd,
            cwd=str(work),
            env=env,
            timeout=remaining,
            check=False,
        )
    finally:
        watching[0] = False
        wt.join()
    wall_s = round(time.perf_counter() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(f"{label} failed with exit {res.returncode}")
    return {
        "wall_s": wall_s,
        "ram_peak_gib": round(peak_kib[0] / 2**20, 2),
        "ram_delta_gib": round(max(0, peak_kib[0] - base_kib) / 2**20, 2),
    }


def _atomic_copy(src: Path, dst: Path) -> None:
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _atomic_write_text(text: str, dst: Path) -> None:
    tmp = dst.with_name(f".{dst.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, dst)


class RunS98CLI(CLISettings):
    model_config = describe(
        "Stage C S98 5-unit runner for merged Kaggle submission: verifies pinned SHA-256 "
        "manifest, runs fast_joint -> fast_prep -> fast_glacier (exact bf16) -> fast_score (fp32), "
        "and atomically writes submission.csv, votes.parquet, and status.json"
    )

    test: Path = Field(description="Path to test.parquet")
    out: Path = Field(description="Output directory for submission.csv, votes.parquet, status.json")
    work: Path = Field(description="Temporary working directory; no writes occur outside out/work")
    deadline: float | None = Field(default=None, description="Unix timestamp deadline")
    input_root: Path = Field(default=Path("/kaggle/input"), description="Kaggle input mount root")
    manifest: Path = Field(
        default=RUNNER_ROOT / "sha256-manifest.json",
        description="Pinned SHA-256 manifest of all files read from the 19 S98 sources",
    )
    local_sources: Path | None = Field(
        default=None,
        description="Optional JSON mapping source roles to local paths for offline rehearsal",
    )
    mode: Literal["exact", "exact_fast", "fp16"] = Field(
        default="exact",
        description="Precision profile: exact (bf16 GLACIER + fp32 Ranker = S98), exact_fast (bf16 GLACIER + fp16 Ranker), or fp16",
    )
    workers: int = Field(default=4, gt=0, description="CPU worker processes")
    threads: int = Field(default=4, gt=0, description="Torch/Polars CPU threads")

    def cli_cmd(self) -> None:
        t_start = time.perf_counter()
        if rdkit.__version__ != EXPECTED_RDKIT:
            raise RuntimeError(
                f"Expected rdkit {EXPECTED_RDKIT}, got {rdkit.__version__} ({rdkit.__file__})"
            )
        if not self.test.is_file():
            raise FileNotFoundError(f"Missing test.parquet: {self.test}")
        if not self.manifest.is_file():
            raise FileNotFoundError(f"Missing SHA-256 manifest: {self.manifest}")

        self.out.mkdir(parents=True, exist_ok=True)
        for name in ("submission.csv", "votes.parquet", "status.json"):
            (self.out / name).unlink(missing_ok=True)

        work = self.work.resolve()
        work.mkdir(parents=True, exist_ok=True)
        (work / "tmp").mkdir(parents=True, exist_ok=True)
        (work / "inductor").mkdir(parents=True, exist_ok=True)
        stage_out = work / "out_stage"
        if stage_out.exists():
            shutil.rmtree(stage_out)
        stage_out.mkdir(parents=True, exist_ok=True)
        scored_dir = work / "scored"
        if scored_dir.exists():
            shutil.rmtree(scored_dir)
        scored_dir.mkdir(parents=True, exist_ok=True)

        manifest_data = json.loads(self.manifest.read_text())
        sources = (
            _load_local_sources(self.local_sources)
            if self.local_sources is not None
            else _discover_mounts(self.input_root, manifest_data)
        )
        stages: dict[str, dict | float] = {}
        stages["sha256_verify_s"] = verify_manifest(
            sources, manifest_data, self.deadline, self.workers
        )
        print(f"sha256_verify ok in {stages['sha256_verify_s']}s", flush=True)

        data_root = work / "data"
        sample_df = _prepare_data_root(self.test, data_root)
        pool_local = _prepare_pool(sources["pretraining"], work / "pool")
        priors_local = _prepare_priors(
            sources["ranker_priors"], sources["adduct_prior"], work / "priors"
        )
        extras = _prepare_extras(sources["bank_extra"], sources["ranker"], work)
        works = [work / f"work-{k}" for k in UNITS]
        for w in works:
            if w.exists():
                shutil.rmtree(w)

        joints = [sources[f"joint_{k}"] for k in UNITS]
        glaciers = [sources[f"glacier_{k}"] / "glacier.pt" for k in UNITS]
        inner_dir = sources["ranker_unit_inner"]
        ckpts = [
            [str(inner_dir / "rankers" / f"r{j}" / f"unit{k}.ckpt") for j in range(5)]
            for k in UNITS
        ]

        parts = max(torch.cuda.device_count(), 1) if torch.cuda.is_available() else 1
        g_amp, g_slot, g_emb, s_amp = MODE_AMP[self.mode]
        py_root = (
            f"{RUNNER_ROOT.parents[1]}:{REPO_SRC}"
            if REPO_SRC.is_dir() and RUNNER_ROOT.name == "pipeline"
            else str(RUNNER_ROOT)
        )
        env = os.environ | {
            "PYTHONPATH": py_root,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TORCHINDUCTOR_CACHE_DIR": str(work / "inductor"),
            "TMPDIR": str(work / "tmp"),
        }

        joints_s = json.dumps([str(p) for p in joints])
        extras_s = json.dumps([str(p) for p in extras])
        works_s = json.dumps([str(p) for p in works])
        glaciers_s = json.dumps([str(p) for p in glaciers])
        ckpts_s = json.dumps(ckpts)

        stages["fast_joint"] = _run_stage(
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
                str(data_root),
                "--parts",
                str(parts),
                "--graph-workers",
                "2",
            ],
            work,
            env,
            self.deadline,
        )
        stages["fast_prep"] = _run_stage(
            "fast_prep",
            [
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
                str(priors_local),
                "--data-root",
                str(data_root),
                "--pool",
                str(pool_local),
                "--retrieval-dir",
                str(sources["retrieval"]),
                "--structures",
                str(sources["bundle"]),
                "--members",
                str(sources["ranker"] / "members.parquet"),
                "--member-names",
                str(sources["member_names"]),
                "--workers",
                str(self.workers),
                "--threads",
                str(self.threads),
            ],
            work,
            env,
            self.deadline,
        )
        stages["fast_glacier"] = _run_stage(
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
                g_amp,
                "--slot-amp-dtype",
                g_slot,
                "--emb-amp-dtype",
                g_emb,
                "--batch-pairs",
                "42",
                "--workers",
                str(self.workers),
                "--threads",
                str(self.threads),
            ],
            work,
            env,
            self.deadline,
        )
        sub_stage = stage_out / "submission.csv"
        stages["fast_score"] = _run_stage(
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
                str(sub_stage),
                "--data-root",
                str(data_root),
                "--scored-dir",
                str(scored_dir),
                "--merge",
                "rrf",
                "--rrf-k",
                "0.0",
                "--amp-dtype",
                s_amp,
                "--threads",
                str(self.threads),
            ],
            work,
            env,
            self.deadline,
        )

        _check_deadline(self.deadline, "votes")
        t_v = time.perf_counter()
        votes_stage = stage_out / "votes.parquet"
        votes_stats = build_votes(
            scored_dir, works, sample_df, votes_stage, workers=self.workers
        )
        stages["votes"] = {
            "wall_s": round(time.perf_counter() - t_v, 2),
            **votes_stats,
        }

        sub_df = pl.read_csv(
            sub_stage, schema_overrides={"molecule_id": pl.String, "smiles": pl.String}
        )
        validate_submission(sub_df, sample_df)
        _check_deadline(self.deadline, "publish")

        peak_ram = max(
            v["ram_peak_gib"]
            for v in stages.values()
            if isinstance(v, dict) and "ram_peak_gib" in v
        )
        total_s = round(time.perf_counter() - t_start, 2)
        status = {
            "ok": True,
            "units_done": len(UNITS),
            "seconds": total_s,
            "ram_peak_gib": peak_ram,
            "mode": self.mode,
            "parts": parts,
            "molecules": sub_df.height,
            "stages": stages,
        }
        _atomic_copy(sub_stage, self.out / "submission.csv")
        _atomic_copy(votes_stage, self.out / "votes.parquet")
        _atomic_write_text(json.dumps(status, indent=2) + "\n", self.out / "status.json")
        for w in works:
            shutil.rmtree(w, ignore_errors=True)
        print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    CliApp.run(RunS98CLI)
