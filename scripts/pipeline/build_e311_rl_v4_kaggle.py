from __future__ import annotations

import ast
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.rl.kaggle_runner import export_compact_rl_checkpoint

REPO_ROOT = Path(".")
WORKTREE_ROOT = Path("../enveda-CASMI-cleavage-rl")

PARENT_E310_DIR = REPO_ROOT / "outputs/kaggle/e310-pc5f-on-e309/kernel"
PARENT_E310_SCRIPT = PARENT_E310_DIR / "casmi26-pc5f-on-e309.py"
PARENT_E310_META = PARENT_E310_DIR / "kernel-metadata.json"
PARENT_E310_SHA256 = "471da982b89826e609ac626ad13affbbee94e6a860fe1531064bee944cf9885a"
BASE_DATASET_DIR = REPO_ROOT / "outputs/kaggle/specsearch-pc5f/dataset"

RL_CODE_FILES = (
    "__init__.py",
    "_ops.c",
    "bench133.py",
    "cpu_pool.py",
    "data.py",
    "env.py",
    "fp.py",
    "guarded_replay.py",
    "kaggle_runner.py",
    "model.py",
    "motifs.py",
    "rerank.py",
    "search.py",
    "v15_grammar.py",
    "v15_localize.py",
)

DATASET_ID = "claverru/casmi-specsearch-pc5f"
DATASET_TITLE = "casmi-specsearch-pc5f"
KERNEL_ID = "claverru/casmi26-rl-v4-on-e310"
KERNEL_TITLE = "casmi26 rl v4 on e310"
CODE_FILE = "casmi26-rl-v4-on-e310.py"
HASH_CHUNK = 8 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise ValueError(f"{label}: expected 1 match, got {cnt}")
    return text.replace(old, new, 1)


def _git_head(repo: Path) -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (OSError, subprocess.SubprocessError):
        return ""


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copyfile(src, dst)


def stage_e311_dataset(
    base_dataset: Path,
    out_dataset: Path,
    rl_ckpt: Path,
    motif_hashes: Path,
    rerank_weights: Path,
    guard_config: Path,
    rl_src_dir: Path,
) -> tuple[dict[str, str], dict, str]:
    if not base_dataset.is_dir():
        raise FileNotFoundError(f"missing E-310 base dataset: {base_dataset}")
    base_manifest = json.loads((base_dataset / "manifest.json").read_text(encoding="utf-8"))
    if out_dataset.exists():
        shutil.rmtree(out_dataset)
    out_dataset.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {}
    for rel, want_sha in base_manifest["files"].items():
        if rel.endswith((".so", ".pyc")) or "__pycache__" in rel.split("/"):
            raise ValueError(f"unexpected binary artifact in base dataset: {rel}")
        src = base_dataset / rel
        if not src.is_file():
            raise FileNotFoundError(f"missing base dataset file: {src}")
        dst = out_dataset / rel
        _link_or_copy(src, dst)
        got = _sha256_file(dst)
        if got != want_sha:
            raise ValueError(f"base dataset sha mismatch for {rel}: {got} != {want_sha}")
        files[rel] = got

    rl_ckpt_dst = out_dataset / "rl" / "cleavage-rl-v4.pt"
    export_info = export_compact_rl_checkpoint(rl_ckpt, rl_ckpt_dst)
    files["rl/cleavage-rl-v4.pt"] = export_info["sha256"]

    for name, src in (
        ("rl/wl2_motif_hashes.npy", motif_hashes),
        ("rl/reranker-stage2-v2.json", rerank_weights),
        ("rl/guard-v4.json", guard_config),
    ):
        if not src.is_file():
            raise FileNotFoundError(f"missing RL asset: {src}")
        dst = out_dataset / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        files[name] = _sha256_file(dst)

    rl_code_rels: list[str] = []
    for fname in RL_CODE_FILES:
        src = rl_src_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"missing RL source file: {src}")
        rel = f"code/enveda_casmi/rl/{fname}"
        dst = out_dataset / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if fname.endswith(".py"):
            ast.parse(dst.read_text(encoding="utf-8"), feature_version=(3, 11))
        files[rel] = _sha256_file(dst)
        rl_code_rels.append(rel)

    for p in out_dataset.rglob("*"):
        if p.is_file() and (p.suffix in (".so", ".pyc") or "__pycache__" in p.parts):
            raise RuntimeError(f"forbidden binary artifact in staged dataset: {p}")

    manifest = dict(base_manifest)
    manifest["version_tag"] = "e311_cleavage_rl_v4_on_e310"
    manifest["git_head_rl_v4"] = _git_head(WORKTREE_ROOT)
    manifest["rl_ckpt_sha256"] = export_info["sha256"]
    manifest["rl_ckpt_mib"] = export_info["mib"]
    manifest["files"] = files
    manifest_path = out_dataset / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    meta = {
        "title": DATASET_TITLE,
        "id": DATASET_ID,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (out_dataset / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    extra_pins: dict[str, str] = {
        "manifest.json": _sha256_file(manifest_path),
        "rl/cleavage-rl-v4.pt": files["rl/cleavage-rl-v4.pt"],
        "rl/wl2_motif_hashes.npy": files["rl/wl2_motif_hashes.npy"],
        "rl/reranker-stage2-v2.json": files["rl/reranker-stage2-v2.json"],
        "rl/guard-v4.json": files["rl/guard-v4.json"],
    }
    for rel in rl_code_rels:
        extra_pins[rel] = files[rel]

    total_bytes = (
        sum((out_dataset / rel).stat().st_size for rel in files)
        + manifest_path.stat().st_size
    )
    summary = {
        "dataset_dir": str(out_dataset),
        "dataset_id": DATASET_ID,
        "file_count": len(files),
        "total_mib": round(total_bytes / (1024 * 1024), 2),
        "rl_ckpt_export": export_info,
        "manifest_sha256": extra_pins["manifest.json"],
    }
    return extra_pins, summary, export_info["sha256"]


def build_e311_kernel(
    parent_script: Path,
    parent_meta: Path,
    out_kernel_dir: Path,
    extra_pins: dict[str, str],
    rl_ckpt_sha: str,
    rl_enabled: bool = True,
    steps: int = 4,
    pass2_k: int = 8,
    seed: int = 42,
) -> dict:
    raw = parent_script.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PARENT_E310_SHA256:
        raise ValueError("E-310 parent kernel sha256 mismatch")
    text = raw.decode("utf-8")

    s_shas = text.index("_E308_SHAS = {")
    e_shas = text.index("\n_E310_PC_ENABLED = ")
    old_shas_block = text[s_shas:e_shas]
    base_shas = json.loads(old_shas_block.split("=", 1)[1].strip())
    merged_shas = dict(base_shas)
    merged_shas.update(extra_pins)
    new_shas_block = f"_E308_SHAS = {json.dumps(merged_shas, indent=4)}"
    text = _replace_once(text, old_shas_block, new_shas_block, "update _E308_SHAS with E-311 RL pins")

    old_pc_shas_line = "\n_E308_SF_SHAS = {"
    rl_consts = (
        f"\n_E311_RL_ENABLED = {rl_enabled!r}"
        f"\n_E311_RL_SHA = {rl_ckpt_sha!r}"
        f"\n_E311_RL_STEPS = {int(steps)!r}"
        f"\n_E311_RL_PASS2_K = {int(pass2_k)!r}"
        f"\n_E311_RL_SEED = {int(seed)!r}"
        "\n_E308_SF_SHAS = {"
    )
    text = _replace_once(text, old_pc_shas_line, rl_consts, "add E-311 RL config constants")

    old_ss_finally = """    finally:
        try:
            if save_inputs.exists():
                save_inputs.unlink()
        except OSError:
            pass


def phase4_safe_stage("""
    new_ss_finally = """    finally:
        pass


def phase4_rl_stage(work, comp, inp, full, start, e288_rec, ss_rec):
    import json as _j, signal as _sg, subprocess as _sp, sys as _sys, time as _t
    t0 = _t.time()
    work = Path(work).resolve()
    save_inputs = Path(_E308_SAVE_INPUTS)
    try:
        if not _E311_RL_ENABLED:
            rec = dict(ok=True, enabled=False, live_inserted=0, stage_s=round(_t.time() - t0, 2))
            print("[phase4_rl] skipped " + _j.dumps(rec), flush=True)
            return rec
        if int((e288_rec or {}).get("run_mols") or 0) == 0:
            if not full:
                raise RuntimeError(f"phase4_rl: smoke run received run_mols=0: {e288_rec}")
            rec = dict(ok=True, run_mols=0, live_inserted=0, stage_s=round(_t.time() - t0, 2))
            print("[phase4_rl] complete " + _j.dumps(rec), flush=True)
            return rec
        if not save_inputs.is_file():
            raise FileNotFoundError(f"phase4_rl: missing preserved safe_inputs.npz at {save_inputs}")
        deadline = start + 8.75 * 3600
        left = deadline - t0
        if left < 180:
            if not full:
                raise RuntimeError(f"phase4_rl: insufficient session time ({left:.0f}s)")
            rec = dict(ok=True, fallback="insufficient_time", left_s=round(left, 1), live_inserted=0, stage_s=round(_t.time() - t0, 2))
            print("[phase4_rl] complete " + _j.dumps(rec), flush=True)
            return rec
        runner = _phase4_find_runner(inp)
        e308 = _e308_find(inp)
        sf_dir = _e308_find_specflux(inp)
        crv2_dir = _e308_find_crv2(inp)
        pre_rl = work / "submission_pre_rl.csv"
        shutil.copyfile(work / "submission.csv", pre_rl)
        pre_ss = work / "submission_pre_specsearch.csv"
        if not pre_ss.is_file():
            pre_ss = pre_rl
        ss_audit = work / "phase4_specsearch" / "phase4_specsearch_audit.csv"
        out_dir = work / "phase4_rl"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            _sys.executable,
            "-m",
            "enveda_casmi.rl.kaggle_runner",
            "--enabled",
            "--test", str(Path(comp) / "test.parquet"),
            "--submission-in", str(pre_rl),
            "--submission-pre-ss", str(pre_ss),
            "--submission-out", str(work / "submission.csv"),
            "--audit-in", str(work / "common25_audit.csv"),
            "--e180-keys", str(work / "e180_only.json"),
            "--fpmax-npz", str(save_inputs),
            "--parent-audit-in", str(work / "phase4_safe" / "phase4_safe_audit.csv"),
            "--ref-dir", str(e308 / "class3-index-v1"),
            "--specflux-dir", str(sf_dir),
            "--crv2-dir", str(crv2_dir),
            "--pc-weights", str(e308 / "pointwise"),
            "--pc-expected-sha", str(_E310_PC_SHAS_ARG),
            "--rl-ckpt", str(e308 / "rl" / "cleavage-rl-v4.pt"),
            "--rl-expected-sha", str(_E311_RL_SHA),
            "--motif-hashes", str(e308 / "rl" / "wl2_motif_hashes.npy"),
            "--rerank-weights", str(e308 / "rl" / "reranker-stage2-v2.json"),
            "--guard-config", str(e308 / "rl" / "guard-v4.json"),
            "--out", str(out_dir),
            f"--steps={int(_E311_RL_STEPS)}",
            f"--pass2-k={int(_E311_RL_PASS2_K)}",
            f"--seed={int(_E311_RL_SEED)}",
            "--smoke-max-mols", "50",
            "--pc-batch-size", "2",
            "--deadline", repr(float(deadline)),
        ]
        if ss_audit.is_file() and not (ss_rec or {}).get("fallback"):
            cmd.extend(["--ss-audit-in", str(ss_audit)])
        env = _tri_env(runner)
        env.pop("ENVEDA_SPECFLUX_PKG", None)
        env["PYTHONPATH"] = f"{e308 / 'code'}:{runner}"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["ENVEDA_RL_CPU_WORKERS"] = "0"
        log_path = out_dir / "phase4_rl.log"
        with open(log_path, "w") as lf:
            p = _sp.Popen(cmd, cwd=str(out_dir), stdout=lf, stderr=_sp.STDOUT, env=env, start_new_session=True)
            try:
                rc = p.wait(timeout=left + 60)
            except _sp.TimeoutExpired:
                try:
                    os.killpg(p.pid, _sg.SIGKILL)
                except Exception:
                    pass
                try:
                    p.wait(timeout=15)
                except Exception:
                    pass
                if full:
                    _tmp_sub = work / ".submission.csv.rl_fallback"
                    shutil.copyfile(pre_rl, _tmp_sub)
                    os.replace(_tmp_sub, work / "submission.csv")
                    rec = dict(ok=True, fallback="deadline_kill", live_inserted=0, stage_s=round(_t.time() - t0, 2))
                    print("[phase4_rl] complete " + _j.dumps(rec), flush=True)
                    return rec
                raise RuntimeError("phase4_rl: subprocess exceeded deadline")
        if rc != 0:
            raw_log = log_path.read_text(errors="replace")
            if full and "phase4_rl: deadline reached" in raw_log:
                _tmp_sub = work / ".submission.csv.rl_fallback"
                shutil.copyfile(pre_rl, _tmp_sub)
                os.replace(_tmp_sub, work / "submission.csv")
                rec = dict(ok=True, fallback="deadline_internal", live_inserted=0, stage_s=round(_t.time() - t0, 2))
                print("[phase4_rl] complete " + _j.dumps(rec), flush=True)
                return rec
            tail = raw_log.splitlines()[-30:]
            print("[phase4_rl] tail:", " | ".join(tail)[-2000:], flush=True)
            raise RuntimeError(f"phase4_rl: exit {rc}")
        st = _j.loads((out_dir / "phase4_rl_status.json").read_text())
        if (
            st.get("ok") is not True
            or st.get("r1_changed", -1) != 0
            or st.get("r12_changed", -1) != 0
            or st.get("c1_changed", -1) != 0
            or st.get("parent_changed", -1) != 0
            or st.get("dup_viol", -1) != 0
            or st.get("e180_viol", -1) != 0
            or st.get("nonfinite_fp", -1) != 0
            or st.get("nonfinite_rl", -1) != 0
            or st.get("nonfinite_sf", -1) != 0
            or st.get("nonfinite_crv2", -1) != 0
            or st.get("nonfinite_pc", -1) != 0
            or int(st.get("pc_n_folds", 0)) != int(_E310_PC_N_FOLDS)
        ):
            raise RuntimeError(f"phase4_rl: invariant check triggered: {st}")
        st_stages = st.get("stages") or {}
        if st_stages.get("sharded"):
            p1_tot = sum(int(((s.get("stages") or {}).get("rl_search") or {}).get("p1_cands", 0)) for s in st_stages.get("shards") or [])
        else:
            p1_tot = int((st_stages.get("rl_search") or {}).get("p1_cands", 0))
        if (not full) and p1_tot <= 0:
            raise RuntimeError(f"phase4_rl: smoke check produced zero Pass-1 RL candidates: {st}")
        rec = dict(
            ok=True,
            is_smoke=st.get("is_smoke"),
            molecules=st.get("molecules"),
            open_mols=st.get("open_mols"),
            run_mols=st.get("run_mols"),
            live_inserted=st.get("live_inserted"),
            rl_inserted_r1=st.get("rl_inserted_r1"),
            rl_inserted_r2=st.get("rl_inserted_r2"),
            rl_inserted_r3=st.get("rl_inserted_r3"),
            promoted_r1=st.get("promoted_r1"),
            promoted_r2=st.get("promoted_r2"),
            smoke_would_insert=st.get("smoke_would_insert"),
            smoke_would_promote=st.get("smoke_would_promote"),
            p1_cands=p1_tot,
            peak_vram_gib=st.get("peak_vram_gib"),
            stage_s=round(_t.time() - t0, 2),
        )
        print("[phase4_rl] complete " + _j.dumps(rec), flush=True)
        return rec
    finally:
        try:
            if save_inputs.exists():
                save_inputs.unlink()
        except OSError:
            pass


def phase4_safe_stage("""
    text = _replace_once(
        text,
        old_ss_finally,
        new_ss_finally,
        "keep save_inputs across specsearch and add phase4_rl_stage",
    )

    old_call = "_SPECSEARCH_REC = phase4_specsearch_stage(WORK, _c25_comp, INP, not smoke, T0, _PHASE4_REC)\n"
    new_call = (
        "_SPECSEARCH_REC = phase4_specsearch_stage(WORK, _c25_comp, INP, not smoke, T0, _PHASE4_REC)\n"
        "_RL_REC = phase4_rl_stage(WORK, _c25_comp, INP, not smoke, T0, _PHASE4_REC, _SPECSEARCH_REC)\n"
    )
    text = _replace_once(text, old_call, new_call, "hook phase4_rl_stage after phase4_specsearch_stage")

    ast.parse(text, feature_version=(3, 11))

    meta = json.loads(parent_meta.read_text(encoding="utf-8"))
    meta["id"] = KERNEL_ID
    meta["title"] = KERNEL_TITLE
    meta["code_file"] = CODE_FILE
    meta.pop("id_no", None)
    assert len(KERNEL_TITLE) <= 50
    ds = list(meta["dataset_sources"])
    if DATASET_ID not in ds:
        raise ValueError(f"expected {DATASET_ID} in dataset_sources")
    if len(ds) != 47 or len(set(ds)) != 47:
        raise ValueError(f"expected 47 unique mounts, got {len(ds)} ({len(set(ds))} unique)")

    out_kernel_dir.mkdir(parents=True, exist_ok=True)
    out_script = out_kernel_dir / CODE_FILE
    out_script.write_text(text, encoding="utf-8")
    (out_kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "kernel_dir": str(out_kernel_dir),
        "kernel_id": KERNEL_ID,
        "parent_e310_sha256": PARENT_E310_SHA256,
        "script_sha256": _sha256_file(out_script),
        "mounts": len(ds),
        "pinned_files": len(merged_shas),
        "py311_ast_ok": True,
    }


class BuildE311KaggleCLI(CLISettings):
    model_config = describe(
        "Stage CleavageRL v4 compact fp16 checkpoint, code, assets, and E-311 Kaggle kernel on top of E-310 (0 extra mounts)."
    )

    out_dir: Path = Field(
        default=WORKTREE_ROOT / "outputs/kaggle/e311-rl-v4-on-e310"
    )
    rl_ckpt: Path = Field(
        default=WORKTREE_ROOT / "outputs/training/cleavage-rl-exit-v4/cleavage-rl-exit.pt"
    )
    motif_hashes: Path = Field(
        default=WORKTREE_ROOT / "outputs/experiments/cleavage-rl/cache-v2/wl2_motif_hashes.npy"
    )
    rerank_weights: Path = Field(
        default=WORKTREE_ROOT / "outputs/experiments/cleavage-rl/reranker-stage2-v2.json"
    )
    guard_config: Path = Field(
        default=WORKTREE_ROOT / "outputs/experiments/cleavage-rl/guard-v4.json"
    )
    base_dataset: Path = Field(default=BASE_DATASET_DIR)
    rl_enabled: bool = Field(default=True)
    steps: int = Field(default=4, ge=1)
    pass2_k: int = Field(default=8, ge=4)
    seed: int = Field(default=42)

    def cli_cmd(self) -> None:
        dataset_dir = self.out_dir / "dataset"
        kernel_dir = self.out_dir / "kernel"
        extra_pins, ds_summary, rl_sha = stage_e311_dataset(
            base_dataset=self.base_dataset,
            out_dataset=dataset_dir,
            rl_ckpt=self.rl_ckpt,
            motif_hashes=self.motif_hashes,
            rerank_weights=self.rerank_weights,
            guard_config=self.guard_config,
            rl_src_dir=WORKTREE_ROOT / "src/enveda_casmi/rl",
        )
        k_summary = build_e311_kernel(
            parent_script=PARENT_E310_SCRIPT,
            parent_meta=PARENT_E310_META,
            out_kernel_dir=kernel_dir,
            extra_pins=extra_pins,
            rl_ckpt_sha=rl_sha,
            rl_enabled=self.rl_enabled,
            steps=self.steps,
            pass2_k=self.pass2_k,
            seed=self.seed,
        )
        chk = subprocess.run(
            [
                sys.executable,
                "-c",
                "import enveda_casmi.rl.kaggle_runner as m; print('import_ok', m.__file__)",
            ],
            env={
                "PATH": "/usr/bin:/bin",
                "PYTHONPATH": str(dataset_dir / "code"),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        if chk.returncode != 0:
            raise RuntimeError(
                f"staged dataset import check failed: {chk.stderr or chk.stdout}"
            )
        print(
            json.dumps(
                {
                    "dataset": ds_summary,
                    "kernel": k_summary,
                    "staged_import_check": chk.stdout.strip(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    CliApp.run(BuildE311KaggleCLI)
