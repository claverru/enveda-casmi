import hashlib
import json
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

ROOT = Path(__file__).resolve().parents[2]
HASH_CHUNK = 8 * 1024 * 1024
DEFAULT_OUT = ROOT / "outputs/kaggle/s98-runner"
DEFAULT_RDKIT_WHEEL = (
    ROOT
    / "outputs/teammate-kaggle/input/rdkit-2026-3-3-wheel/rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl"
)
PIPELINE_FILES = (
    "__init__.py",
    "fast_joint.py",
    "fast_prep.py",
    "fast_glacier.py",
    "fast_score.py",
    "predict_ranker.py",
    "run_s98.py",
)
SITE_PACKAGES_DIRS = ("pydantic_settings", "dotenv", "typing_inspection")

MOUNT_SPECS: dict[str, tuple[str, int | None, Path, tuple[str, ...]]] = {
    "bundle": (
        "claverru/casmi-gate-512-gated",
        1,
        ROOT / "outputs/bundles/gate-512-b3-gated-full",
        (
            "articles.npy",
            "cids.npy",
            "coconut.npy",
            "preranker.json",
            "structures.parquet",
            "substances.npy",
        ),
    ),
    "pretraining": (
        "claverru/casmi-structure-pool",
        2,
        ROOT / "data/prepared/pretraining-v1.1-da70167cce11",
        (
            "fingerprint_gap_counts.npy",
            "fingerprint_gaps.npy",
            "graph_atom_counts.npy",
            "graph_codes.npy",
            "graph_extra_counts.npy",
            "graph_extras.npy",
            "hydrogens.npy",
        ),
    ),
    "retrieval": (
        "claverru/casmi-retrieval",
        1,
        ROOT / "data/prepared/retrieval-v1-62af54aa18f0",
        (
            "pool/articles.npy",
            "pool/cids.npy",
            "pool/coconut.npy",
            "pool/substances.npy",
            "rows/articles.npy",
            "rows/cids.npy",
            "rows/coconut.npy",
            "rows/fingerprint_gap_counts.npy",
            "rows/fingerprint_gaps.npy",
            "rows/formulas.npy",
            "rows/masses.npy",
            "rows/structures.parquet",
            "rows/substances.npy",
        ),
    ),
    "bank_extra": (
        "claverru/casmi-bank-extra-v2-definitive",
        1,
        ROOT / "outputs/kaggle/bank-extra-v2-definitive/dataset",
        (
            "bank_peaks/adducts.npy",
            "bank_peaks/mzs.npy",
            "bank_peaks/offsets.npy",
            "bank_peaks/positive.npy",
            "bank_peaks/precursors.npy",
            "bank_peaks/rows.npy",
            "bank_peaks/weights.npy",
            "embeddings.npy",
            "fingerprints.npy",
            "formulas.npy",
            "manifest.json",
            "owners.npy",
            "reference/pair_rows.npy",
            "reference/reference_height.npy",
            "reference/reference_instrument.npy",
            "reference/reference_mz.npy",
            "structures.parquet",
        ),
    ),
    "ranker_priors": (
        "claverru/casmi-ranker-priors-v2",
        1,
        ROOT / "outputs/experiments/one-model-ranker/priors-v2",
        ("depositors.parquet",),
    ),
    "adduct_prior": (
        "claverru/casmi-ranker-priors-v4-adducts",
        1,
        ROOT / "outputs/kaggle/ranker-priors-v4/dataset",
        ("adducts.npz", "fit.json", "manifest.json"),
    ),
    "ranker": (
        "claverru/casmi-ranker-r0",
        3,
        ROOT / "outputs/kaggle/ranker-r0/dataset",
        (
            "extra-embeddings/fold1-manifest.json",
            "extra-embeddings/fold1.npy",
            "extra-embeddings/fold2-manifest.json",
            "extra-embeddings/fold2.npy",
            "extra-embeddings/fold3-manifest.json",
            "extra-embeddings/fold3.npy",
            "extra-embeddings/fold4-manifest.json",
            "extra-embeddings/fold4.npy",
            "manifest.json",
            "members.parquet",
        ),
    ),
    "ranker_unit_inner": (
        "claverru/casmi-ranker-wt-full-blind-inner",
        3,
        ROOT / "outputs/kaggle/ranker-wt-full-blind-inner/dataset",
        (
            "manifest.json",
            *(f"rankers/r{j}/unit{k}.ckpt" for j in range(5) for k in range(5)),
        ),
    ),
    "member_names": (
        "claverru/casmi-member-names",
        None,
        ROOT / "outputs/kaggle/member-names-store/member-names",
        ("keys.npy", "manifest.json", "offsets.npy", "smiles.npy"),
    ),
}

JOINT_FILES = (
    "config.yaml",
    "joint.pt",
    "manifest.json",
    "memory_embeddings.npy",
    "memory_owners.npy",
    "prepared/structures-v2-8b38dd6ea23b/fingerprints.npy",
    "prepared/structures-v2-8b38dd6ea23b/formulas.npy",
    "prepared/structures-v2-8b38dd6ea23b/graph_atom_offsets.npy",
    "prepared/structures-v2-8b38dd6ea23b/graph_atoms.npy",
    "prepared/structures-v2-8b38dd6ea23b/graph_bond_offsets.npy",
    "prepared/structures-v2-8b38dd6ea23b/graph_bonds.npy",
    "prepared/structures-v2-8b38dd6ea23b/labels.parquet",
    "prepared/structures-v2-8b38dd6ea23b/manifest.json",
    "prepared/structures-v2-8b38dd6ea23b/structures.parquet",
)
GLACIER_FILES = ("glacier.pt", "manifest.json")

for _k in range(5):
    MOUNT_SPECS[f"joint_{_k}"] = (
        f"claverru/casmi-joint-definitive-fold{_k}",
        1,
        ROOT / f"outputs/kaggle/joint-definitive-fold{_k}/dataset",
        JOINT_FILES,
    )
    MOUNT_SPECS[f"glacier_{_k}"] = (
        f"claverru/casmi-glacier-fold{_k}-fixed",
        1,
        ROOT / f"outputs/kaggle/glacier-fold{_k}-fixed/dataset",
        GLACIER_FILES,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _copy_clean_tree(src: Path, dst: Path) -> None:
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )


def _site_packages() -> Path:
    for entry in sys.path:
        p = Path(entry)
        if p.name == "site-packages" and p.is_dir():
            return p
    raise RuntimeError("Could not locate active site-packages directory")


def _build_sha_manifest(workers: int) -> dict:
    tasks: list[tuple[str, str, Path]] = []
    mounts_meta: dict[str, dict] = {}
    for role, (slug, ver, base, rels) in MOUNT_SPECS.items():
        mounts_meta[role] = {"slug": slug, "version": ver}
        for rel in rels:
            target = base / rel
            if not target.is_file():
                raise FileNotFoundError(f"Missing {role}/{rel} at {target}")
            tasks.append((role, rel, target))

    files_out: dict[str, dict[str, str]] = {role: {} for role in MOUNT_SPECS}
    with ThreadPoolExecutor(max_workers=min(max(workers, 1), 4)) as pool:
        results = list(pool.map(lambda t: (t[0], t[1], _sha256_file(t[2])), tasks))
    for role, rel, digest in results:
        files_out[role][rel] = digest

    joint_shas = [files_out[f"joint_{k}"]["joint.pt"] for k in range(5)]
    glacier_shas = [files_out[f"glacier_{k}"]["glacier.pt"] for k in range(5)]
    return {
        "kind": "s98-sha256-manifest",
        "mounts": mounts_meta,
        "joint_shas": joint_shas,
        "glacier_shas": glacier_shas,
        "files": files_out,
    }


class StageS98RunnerCLI(CLISettings):
    model_config = describe(
        "Stage self-contained Stage C Kaggle dataset claverru/casmi-s98-runner "
        "(run_s98.py, code, unpacked rdkit + pydantic-settings on PYTHONPATH, and pinned SHA-256 manifest)"
    )

    output: Path = Field(default=DEFAULT_OUT, description="Output staging root")
    slug: str = Field(default="claverru/casmi-s98-runner", description="Kaggle dataset slug")
    title: str = Field(default="Casmi S98 Stage C Runner", description="Kaggle dataset title")
    rdkit_wheel: Path = Field(default=DEFAULT_RDKIT_WHEEL, description="RDKit 2026.03.3 cp313 wheel")
    workers: int = Field(default=4, gt=0, description="Parallel SHA-256 hashing threads")

    def cli_cmd(self) -> None:
        if not self.rdkit_wheel.is_file():
            raise FileNotFoundError(f"Missing RDKit wheel: {self.rdkit_wheel}")
        ds = self.output / "dataset"
        if ds.exists():
            shutil.rmtree(ds)
        ds.mkdir(parents=True, exist_ok=True)

        shutil.copyfile(ROOT / "scripts/pipeline/run_s98.py", ds / "run_s98.py")
        _copy_clean_tree(ROOT / "src/enveda_casmi", ds / "enveda_casmi")
        pipe_dst = ds / "scripts/pipeline"
        pipe_dst.mkdir(parents=True, exist_ok=True)
        (ds / "scripts/__init__.py").write_text("")
        for fname in PIPELINE_FILES:
            src_f = ROOT / "scripts/pipeline" / fname
            if src_f.is_file():
                shutil.copyfile(src_f, pipe_dst / fname)
            elif fname == "__init__.py":
                (pipe_dst / fname).write_text("")
            else:
                raise FileNotFoundError(f"Missing pipeline script: {src_f}")

        with zipfile.ZipFile(self.rdkit_wheel) as zf:
            for member in zf.namelist():
                if member.endswith("/") or ".dist-info/" in member:
                    continue
                zf.extract(member, ds)

        sp = _site_packages()
        for pkg in SITE_PACKAGES_DIRS:
            src_pkg = sp / pkg
            if not src_pkg.is_dir():
                raise FileNotFoundError(f"Missing site-packages dir: {src_pkg}")
            _copy_clean_tree(src_pkg, ds / pkg)

        sha_manifest = _build_sha_manifest(self.workers)
        (ds / "sha256-manifest.json").write_text(json.dumps(sha_manifest, indent=2) + "\n")

        local_sources = {
            role: str(base.resolve())
            for role, (_slug, _ver, base, _rels) in MOUNT_SPECS.items()
            if not role.startswith(("joint_", "glacier_"))
        }
        local_sources["joints"] = [
            str(MOUNT_SPECS[f"joint_{k}"][2].resolve()) for k in range(5)
        ]
        local_sources["glaciers"] = [
            str(MOUNT_SPECS[f"glacier_{k}"][2].resolve()) for k in range(5)
        ]
        (self.output / "local-sources.json").write_text(
            json.dumps(local_sources, indent=2) + "\n"
        )

        manifest = {
            "kind": "s98-runner",
            "mode": "exact",
            "rdkit": "2026.03.3",
            "run_s98_sha256": _sha256_file(ds / "run_s98.py"),
            "sha256_manifest_sha256": _sha256_file(ds / "sha256-manifest.json"),
            "mounts": sha_manifest["mounts"],
        }
        (ds / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (ds / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": self.title,
                    "id": self.slug,
                    "licenses": [{"name": "other"}],
                },
                indent=2,
            )
            + "\n"
        )

        n_files = sum(1 for f in ds.rglob("*") if f.is_file())
        total_mb = sum(f.stat().st_size for f in ds.rglob("*") if f.is_file()) / 2**20
        n_hashed = sum(len(v) for v in sha_manifest["files"].values())
        print(
            f"Staged {ds} ({n_files} files, {total_mb:.1f} MiB, {n_hashed} pinned SHA-256 entries)"
        )


if __name__ == "__main__":
    CliApp.run(StageS98RunnerCLI)
