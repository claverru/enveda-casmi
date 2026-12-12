from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

REPO_ROOT = Path(__file__).resolve().parents[2]
PARENT_KERNEL_SHA256 = (
    "d8e4732973378d05641a2f633c37f9af404992905a608880be1e0c53b855293f"
)
DATASET_ID = "claverru/casmi-specsearch-e308"
DATASET_TITLE = "casmi-specsearch-e308"
SPECFLUX_MOUNT = "claverru/casmi-specflux-w4-5fold"
KERNEL_ID = "claverru/casmi26-e308-specsearch-on-e288"
KERNEL_TITLE = "casmi26 e308 specsearch on e288"
CODE_FILE = "casmi26-e308-specsearch-on-e288.py"
INDEX_FILES = (
    "reference.parquet",
    "formulas.npy",
    "bits.npy",
    "offsets.npy",
)
PINNED_CODE_FILES = (
    "run_e288_keep_inputs.py",
    "code/enveda_casmi/specsearch/phase4_runner.py",
    "code/enveda_casmi/specsearch/search.py",
    "code/enveda_casmi/specsearch/grammar.py",
    "code/enveda_casmi/specsearch/localize.py",
    "code/enveda_casmi/specsearch/workers.py",
    "code/enveda_casmi/inference/plausibility.py",
)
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
        raise RuntimeError(f"anchor {label!r}: expected 1 match, got {cnt}")
    return text.replace(old, new, 1)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _git_head(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _copy_pkg_tree(src_pkg: Path, dst_pkg: Path) -> list[str]:
    rels: list[str] = []
    for dp, dn, fn in os.walk(src_pkg):
        dn[:] = sorted(d for d in dn if d != "__pycache__" and not d.startswith("."))
        for name in sorted(fn):
            if name.endswith((".pyc", ".pyo")) or name.startswith("."):
                continue
            sp = Path(dp) / name
            rel = sp.relative_to(src_pkg)
            tp = dst_pkg / rel
            tp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(sp, tp)
            rels.append(f"code/enveda_casmi/{rel.as_posix()}")
    return rels


def stage_dataset(
    repo_root: Path,
    ref_dir: Path,
    dataset_dir: Path,
) -> tuple[dict[str, str], dict]:
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {}
    for name in INDEX_FILES:
        src = ref_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"missing index file: {src}")
        dst = dataset_dir / "class3-index-v1" / name
        _link_or_copy(src, dst)
        files[f"class3-index-v1/{name}"] = _sha256_file(dst)

    wrapper_src = repo_root / "src/enveda_casmi/specsearch/run_e288_keep_inputs.py"
    if not wrapper_src.is_file():
        raise FileNotFoundError(f"missing wrapper: {wrapper_src}")
    wrapper_dst = dataset_dir / "run_e288_keep_inputs.py"
    shutil.copyfile(wrapper_src, wrapper_dst)
    files["run_e288_keep_inputs.py"] = _sha256_file(wrapper_dst)

    pkg_rels = _copy_pkg_tree(
        repo_root / "src/enveda_casmi",
        dataset_dir / "code/enveda_casmi",
    )
    for rel in pkg_rels:
        files[rel] = _sha256_file(dataset_dir / rel)

    manifest = {
        "kind": "specsearch_e308",
        "dataset_id": DATASET_ID,
        "git_head": _git_head(repo_root),
        "index_files": list(INDEX_FILES),
        "files": files,
    }
    manifest_path = dataset_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    meta = {
        "title": DATASET_TITLE,
        "id": DATASET_ID,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (dataset_dir / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    pinned: dict[str, str] = {"manifest.json": _sha256_file(manifest_path)}
    for name in INDEX_FILES:
        rel = f"class3-index-v1/{name}"
        pinned[rel] = files[rel]
    for rel in PINNED_CODE_FILES:
        if rel not in files:
            raise KeyError(f"missing pinned file in staged dataset: {rel}")
        pinned[rel] = files[rel]

    total_bytes = (
        sum((dataset_dir / rel).stat().st_size for rel in files)
        + manifest_path.stat().st_size
    )
    summary = {
        "dataset_dir": str(dataset_dir),
        "file_count": len(files),
        "total_mib": round(total_bytes / (1024 * 1024), 2),
        "manifest_sha256": pinned["manifest.json"],
    }
    return pinned, summary


def _specflux_pins(specflux_dir: Path) -> dict[str, str]:
    man = json.loads((specflux_dir / "manifest.json").read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for entry in man["files"]:
        fn = str(entry["filename"])
        want = str(entry["sha256"])
        got = _sha256_file(specflux_dir / fn)
        if got != want:
            raise ValueError(f"specflux {fn} differs from manifest")
        out[fn] = want
    if len(out) != 5:
        raise ValueError(f"expected 5 specflux folds, got {len(out)}")
    sf_code_dir = specflux_dir / "code/enveda_casmi/specflux"
    sf_py = sorted(sf_code_dir.glob("*.py"))
    if not sf_py:
        raise FileNotFoundError(f"missing specflux python modules in {sf_code_dir}")
    for p in sf_py:
        rel = p.relative_to(specflux_dir).as_posix()
        out[rel] = _sha256_file(p)
    return out


def _crv2_pins(crv2_dir: Path) -> dict[str, str]:
    man = json.loads((crv2_dir / "manifest.json").read_text(encoding="utf-8"))
    out = {"config/baseline.yaml": str(man["config_sha256"])}
    for k in range(5):
        out[f"fold{k}/cleavage-ranker.pt"] = str(man["fold_weights_sha256"][f"fold{k}"])
    for rel, want in out.items():
        got = _sha256_file(crv2_dir / rel)
        if got != want:
            raise ValueError(f"crv2 {rel} differs from manifest")
    return out


def build_kernel(
    parent_dir: Path,
    specflux_dir: Path,
    crv2_dir: Path,
    e308_shas: dict[str, str],
    kernel_dir: Path,
    r2_tau: float | None,
    workers: int,
) -> dict:
    parent_script = parent_dir / "casmi26-e288-digress-on-e305.py"
    parent_meta = parent_dir / "kernel-metadata.json"
    raw = parent_script.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PARENT_KERNEL_SHA256:
        raise ValueError("E-288 parent kernel sha256 mismatch")
    text = raw.decode("utf-8")

    if r2_tau is not None and not math.isfinite(r2_tau):
        raise ValueError(f"r2_tau must be finite, got {r2_tau!r}")
    sf_shas = _specflux_pins(specflux_dir)
    cr_shas = _crv2_pins(crv2_dir)
    r2_args = (
        f'            "--r2-tau={float(r2_tau)!r}",\n' if r2_tau is not None else ""
    )

    helpers = f'''_E308_SHAS = {json.dumps(e308_shas, indent=4)}
_E308_SF_SHAS = {json.dumps(sf_shas, indent=4)}
_E308_CRV2_SHAS = {json.dumps(cr_shas, indent=4)}
_E308_SAVE_INPUTS = "/tmp/e308_safe_inputs.npz"
_E308_FIND_CACHE = {{}}


def _e308_find(inp_root):
    import json as _j
    key = os.path.realpath(str(inp_root))
    cached = _E308_FIND_CACHE.get(key)
    if cached is not None:
        return cached
    inp_root = Path(str(inp_root))
    hits = []
    base = str(inp_root).rstrip(os.sep).count(os.sep)
    for dp, dn, fn in os.walk(str(inp_root), followlinks=True):
        if dp.count(os.sep) - base >= 4:
            dn[:] = []
        if "run_e288_keep_inputs.py" in fn and "manifest.json" in fn:
            rp = os.path.realpath(dp)
            if rp not in {{os.path.realpath(h) for h in hits}}:
                hits.append(Path(dp))
    if len(hits) != 1:
        raise FileNotFoundError(f"specsearch: casmi-specsearch-e308 found {{len(hits)}} times")
    d = hits[0]
    for rel, want in _E308_SHAS.items():
        if _tri_sha(d / rel) != want:
            raise ValueError(f"specsearch: {{rel}} sha256 mismatch")
    man_files = _j.loads((d / "manifest.json").read_text())["files"]
    for rel, want in man_files.items():
        if rel not in _E308_SHAS and _tri_sha(d / rel) != want:
            raise ValueError(f"specsearch: {{rel}} sha256 mismatch")
    _E308_FIND_CACHE[key] = d
    return d


def _e308_find_specflux(inp_root):
    inp_root = Path(str(inp_root))
    hits = []
    base = str(inp_root).rstrip(os.sep).count(os.sep)
    for dp, dn, fn in os.walk(str(inp_root), followlinks=True):
        if dp.count(os.sep) - base >= 4:
            dn[:] = []
        if "fold-0.pt" in fn and "specflux_c25.py" in fn:
            rp = os.path.realpath(dp)
            if rp not in {{os.path.realpath(h) for h in hits}}:
                hits.append(Path(dp))
    if len(hits) != 1:
        raise FileNotFoundError(f"specsearch: casmi-specflux-w4-5fold found {{len(hits)}} times")
    d = hits[0]
    for rel, want in _E308_SF_SHAS.items():
        if _tri_sha(d / rel) != want:
            raise ValueError(f"specsearch: specflux {{rel}} sha256 mismatch")
    return d


def _e308_find_crv2(inp_root):
    inp_root = Path(str(inp_root))
    hits = []
    base = str(inp_root).rstrip(os.sep).count(os.sep)
    for dp, dn, fn in os.walk(str(inp_root), followlinks=True):
        if "manifest.json" in fn:
            p_cfg = Path(dp) / "config" / "baseline.yaml"
            p_f0 = Path(dp) / "fold0" / "cleavage-ranker.pt"
            if p_cfg.is_file() and p_f0.is_file():
                rp = os.path.realpath(dp)
                if rp not in {{os.path.realpath(h) for h in hits}}:
                    hits.append(Path(dp))
        if dp.count(os.sep) - base >= 4:
            dn[:] = []
    if len(hits) != 1:
        raise FileNotFoundError(f"specsearch: casmi-cleavage-ranker-v2-5fold found {{len(hits)}} times")
    d = hits[0]
    for rel, want in _E308_CRV2_SHAS.items():
        if _tri_sha(d / rel) != want:
            raise ValueError(f"specsearch: crv2 {{rel}} sha256 mismatch")
    return d


def phase4_specsearch_stage(work, comp, inp, full, start, e288_rec):
    import json as _j, signal as _sg, subprocess as _sp, sys as _sys, time as _t
    t0 = _t.time()
    work = Path(work).resolve()
    save_inputs = Path(_E308_SAVE_INPUTS)
    try:
        if int((e288_rec or {{}}).get("run_mols") or 0) == 0:
            if not full:
                raise RuntimeError(f"specsearch: smoke run received run_mols=0: {{e288_rec}}")
            rec = dict(ok=True, run_mols=0, live_inserted=0, stage_s=round(_t.time() - t0, 2))
            print("[specsearch] complete " + _j.dumps(rec), flush=True)
            return rec
        if not save_inputs.is_file():
            raise FileNotFoundError(f"specsearch: missing preserved safe_inputs.npz at {{save_inputs}}")
        deadline = start + 8.75 * 3600
        left = deadline - t0
        if left < 120:
            raise RuntimeError(f"specsearch: insufficient session time ({{left:.0f}}s)")
        runner = _phase4_find_runner(inp)
        e308 = _e308_find(inp)
        sf_dir = _e308_find_specflux(inp)
        crv2_dir = _e308_find_crv2(inp)
        pre_sub = work / "submission_pre_specsearch.csv"
        shutil.copyfile(work / "submission.csv", pre_sub)
        out_dir = work / "phase4_specsearch"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            _sys.executable,
            "-m",
            "enveda_casmi.specsearch.phase4_runner",
            "--test", str(Path(comp) / "test.parquet"),
            "--submission-in", str(pre_sub),
            "--submission-out", str(work / "submission.csv"),
            "--audit-in", str(work / "common25_audit.csv"),
            "--e180-keys", str(work / "e180_only.json"),
            "--fpmax-npz", str(save_inputs),
            "--parent-audit-in", str(work / "phase4_safe" / "phase4_safe_audit.csv"),
            "--ref-dir", str(e308 / "class3-index-v1"),
            "--specflux-dir", str(sf_dir),
            "--crv2-dir", str(crv2_dir),
            "--out", str(out_dir),
            "--workers", "{workers}",
            "--smoke-max-mols", "50",
            "--deadline", repr(float(deadline)),
{r2_args}        ]
        env = _tri_env(runner)
        env.pop("ENVEDA_SPECFLUX_PKG", None)
        env["PYTHONPATH"] = f"{{e308 / 'code'}}:{{runner}}"
        log_path = out_dir / "phase4_specsearch.log"
        with open(log_path, "w") as lf:
            p = _sp.Popen(cmd, cwd=str(out_dir), stdout=lf, stderr=_sp.STDOUT, env=env, start_new_session=True)
            try:
                rc = p.wait(timeout=left + 60)
            except _sp.TimeoutExpired:
                try:
                    os.killpg(p.pid, _sg.SIGKILL)
                except Exception:
                    pass
                raise RuntimeError("specsearch: subprocess exceeded deadline")
        if rc != 0:
            tail = log_path.read_text(errors="replace").splitlines()[-30:]
            print("[specsearch] tail:", " | ".join(tail)[-2000:], flush=True)
            raise RuntimeError(f"specsearch: exit {{rc}}")
        st = _j.loads((out_dir / "phase4_specsearch_status.json").read_text())
        if (
            st.get("ok") is not True
            or st.get("r1_changed", -1) != 0
            or st.get("r12_changed", -1) != 0
            or st.get("c1_changed", -1) != 0
            or st.get("parent_changed", -1) != 0
            or st.get("dup_viol", -1) != 0
            or st.get("e180_viol", -1) != 0
            or st.get("nonfinite_fp", -1) != 0
            or st.get("nonfinite_sf", -1) != 0
            or st.get("nonfinite_crv2", -1) != 0
        ):
            raise RuntimeError(f"specsearch: invariant check triggered: {{st}}")
        d1 = (st.get("stages") or {{}}).get("specsearch_d1") or {{}}
        if (not full) and int(d1.get("d1_unique_scored", 0)) <= 0:
            raise RuntimeError(f"specsearch: smoke check scored zero depth-1 candidates: {{st}}")
        rec = dict(
            ok=True,
            is_smoke=st.get("is_smoke"),
            molecules=st.get("molecules"),
            open_mols=st.get("open_mols"),
            parent_skipped=st.get("parent_skipped"),
            run_mols=st.get("run_mols"),
            live_inserted=st.get("live_inserted"),
            smoke_would_insert=st.get("smoke_would_insert"),
            d1_unique_scored=d1.get("d1_unique_scored"),
            stage_s=round(_t.time() - t0, 2),
        )
        print("[specsearch] complete " + _j.dumps(rec), flush=True)
        return rec
    finally:
        try:
            if save_inputs.exists():
                save_inputs.unlink()
        except OSError:
            pass


def phase4_safe_stage(work, comp, inp, full, start):'''

    text = _replace_once(
        text,
        "def phase4_safe_stage(work, comp, inp, full, start):",
        helpers,
        "specsearch helpers",
    )
    text = _replace_once(
        text,
        '    e288 = _e288_find(inp, runner)\n    pre_sub = work / "submission_pre_phase4.csv"',
        '    e288 = _e288_find(inp, runner)\n    e308 = _e308_find(inp)\n    save_inputs = Path(_E308_SAVE_INPUTS)\n    if save_inputs.exists():\n        save_inputs.unlink()\n    pre_sub = work / "submission_pre_phase4.csv"',
        "e308 find in phase4_safe_stage",
    )
    text = _replace_once(
        text,
        '        str(e288 / "run_phase4_e288.py"),',
        '        str(e308 / "run_e288_keep_inputs.py"),',
        "e288 wrapper script",
    )
    text = _replace_once(
        text,
        "env=dict(_tri_env(runner), PHASE4_RUNNER_ROOT=str(runner)), start_new_session=True)",
        "env=dict(_tri_env(runner), PHASE4_RUNNER_ROOT=str(runner), E308_E288_DIR=str(e288), E308_SAVE_SAFE_INPUTS=str(save_inputs)), start_new_session=True)",
        "e288 wrapper env",
    )
    text = _replace_once(
        text,
        "_PHASE4_REC = phase4_safe_stage(WORK, _c25_comp, INP, not smoke, T0)",
        "_PHASE4_REC = phase4_safe_stage(WORK, _c25_comp, INP, not smoke, T0)\n_SPECSEARCH_REC = phase4_specsearch_stage(WORK, _c25_comp, INP, not smoke, T0, _PHASE4_REC)",
        "specsearch stage call",
    )

    ast.parse(text, feature_version=(3, 11))

    meta = json.loads(parent_meta.read_text(encoding="utf-8"))
    meta["id"] = KERNEL_ID
    meta["title"] = KERNEL_TITLE
    meta["code_file"] = CODE_FILE
    meta.pop("id_no", None)
    ds = list(meta["dataset_sources"])
    for add_mount in (SPECFLUX_MOUNT, DATASET_ID):
        if add_mount in ds:
            raise ValueError(f"duplicate mount: {add_mount}")
        ds.append(add_mount)
    if len(ds) != 47 or len(set(ds)) != 47:
        raise ValueError(
            f"expected 47 unique mounts, got {len(ds)} ({len(set(ds))} unique)"
        )
    meta["dataset_sources"] = ds

    kernel_dir.mkdir(parents=True, exist_ok=True)
    out_script = kernel_dir / CODE_FILE
    out_script.write_text(text, encoding="utf-8")
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "kernel_dir": str(kernel_dir),
        "script_sha256": _sha256_file(out_script),
        "mounts": len(ds),
        "r2_tau": r2_tau,
        "workers": workers,
        "e308_pins": len(e308_shas),
        "specflux_pins": len(sf_shas),
        "crv2_pins": len(cr_shas),
    }


class BuildE308LocalCLI(CLISettings):
    model_config = describe(
        "Stage the private SpecSearch E-308 dataset bundle and build the E-308 Kaggle kernel locally (no Kaggle upload or push)"
    )
    ref_dir: Path = Field(default=REPO_ROOT / "data/prepared/class3-index-v1")
    parent_kernel_dir: Path = Field(
        default=REPO_ROOT / "outputs/kaggle/e288-digress-on-e305/kernel"
    )
    specflux_dir: Path = Field(
        default=REPO_ROOT / "outputs/kaggle/specflux-w4-5fold/dataset"
    )
    crv2_dir: Path = Field(
        default=REPO_ROOT / "outputs/kaggle/cleavage-ranker-v2-5fold/dataset"
    )
    dataset_out: Path = Field(
        default=REPO_ROOT / "outputs/kaggle/specsearch-e308/dataset"
    )
    kernel_out: Path = Field(
        default=REPO_ROOT / "outputs/kaggle/e308-specsearch-on-e288/kernel"
    )
    r2_tau: float | None = Field(default=None, allow_inf_nan=False)
    workers: int = Field(default=4, ge=1, le=8)

    def cli_cmd(self) -> None:
        e308_shas, ds_summary = stage_dataset(REPO_ROOT, self.ref_dir, self.dataset_out)
        kern_summary = build_kernel(
            self.parent_kernel_dir,
            self.specflux_dir,
            self.crv2_dir,
            e308_shas,
            self.kernel_out,
            r2_tau=self.r2_tau,
            workers=self.workers,
        )
        print(json.dumps({"dataset": ds_summary, "kernel": kern_summary}, indent=2))


if __name__ == "__main__":
    CliApp.run(BuildE308LocalCLI)
