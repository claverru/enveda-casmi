import json
from pathlib import Path

from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

BASE = Path("outputs/kaggle/ranker-roles/notebook-wt-blind-inner-rrfk0")
OUTPUT = Path("outputs/kaggle/ranker-roles/notebook-wt-blind-inner-rrfk0-cleavage")
DATASET = Path("outputs/kaggle/cleavage-ranker-v2/dataset")

CELL0_ANCHOR = 'names = single("member-names")\n'
CELL0_ADD = """cleavage_dir = single("cleavage-ranker")
assert manifest(cleavage_dir)["weights_sha256"] == CLEAVAGE_SHA, "unexpected cleavage ranker"
assert hashlib.sha256((cleavage_dir / "cleavage-ranker.pt").read_bytes()).hexdigest() == CLEAVAGE_SHA, "cleavage-ranker.pt differs"
"""
META_ANCHOR = (
    '    shutil.copyfile(work / "molecules.parquet", RESULT / "molecules.parquet")\n'
)
META_ADD = """    try:
        meta = Path(f"/tmp/cleavage-meta/unit{k}")
        packs = sorted((work / "packs").glob("*/candidates-class2.parquet"))
        assert len(packs) == 1, packs
        (meta / packs[0].parent.relative_to(work)).mkdir(parents=True, exist_ok=True)
        for item in (work / "molecules.parquet", work / "structures.parquet", packs[0]):
            shutil.copyfile(item, meta / item.relative_to(work))
    except Exception as _exc:
        report["cleavage_meta_failed"] = f"unit {k}: {_exc}"
        print("cleavage meta capture failed", report["cleavage_meta_failed"], flush=True)
"""
MERGE_ANCHOR = '    if data_args:\n        full = pl.read_csv(data_root / "sample_submission.csv")\n'
RERANK = """    active = Path(data_args[1]) if data_args else data_root
    cleavage_tmp = Path("/tmp/cleavage-submission.csv")
    cleavage_tmp.unlink(missing_ok=True)
    try:
        assert "cleavage_meta_failed" not in report, report.get("cleavage_meta_failed")
        measured(
            "cleavage_rerank",
            [
                sys.executable,
                "-m",
                "scripts.pipeline.cleavage_rerank",
                "--submission", str(merged),
                "--output", str(cleavage_tmp),
                "--template", str(active / "sample_submission.csv"),
                "--scored", json.dumps([str(path) for path in scored]),
                "--works", json.dumps([f"/tmp/cleavage-meta/unit{k}" for k in UNITS]),
                "--test", str(active / "test.parquet"),
                "--train", str(data_root / "train.parquet"),
                "--weights", str(cleavage_dir / "cleavage-ranker.pt"),
                "--experiment", str(cleavage_dir / "config" / "baseline.yaml"),
                "--report", str(RESULT / "cleavage-rerank.json"),
                *CLEAVAGE_ARGS,
            ],
            {"PYTHONPATH": str(cleavage_dir / "code")},
        )
        _before = pl.read_csv(merged)
        _after = pl.read_csv(cleavage_tmp)
        assert _before["molecule_id"].to_list() == _after["molecule_id"].to_list(), "cleavage rerank changed the molecule order"
        assert all(sorted(a.split(";")) == sorted(b.split(";")) for a, b in zip(_before["smiles"], _after["smiles"])), "cleavage rerank changed list membership"
        _rows = sum(a != b for a, b in zip(_before["smiles"], _after["smiles"]))
        shutil.move(cleavage_tmp, merged)
        print("cleavage rerank applied", _rows, "rows changed", flush=True)
    except Exception as _exc:
        import traceback

        traceback.print_exc()
        cleavage_tmp.unlink(missing_ok=True)
        report["cleavage_rerank_failed"] = str(_exc)
        (RESULT / "timings.json").write_text(json.dumps(report, indent=1))
        print("cleavage rerank failed; base submission kept", flush=True)
    shutil.rmtree("/tmp/cleavage-meta", ignore_errors=True)
"""


class BuildCleavageNotebook(CLISettings):
    model_config = describe(
        "Clone the original S98 notebook (wt-blind-inner-rrfk0) with a fail-closed cleavage_rerank.py post-step "
        "after merge_units: copies each unit's molecules, structures and candidates-class2 before cleanup, mounts "
        "claverru/casmi-cleavage-ranker-v2 and checks its weights SHA-256"
    )

    base: Path = Field(default=BASE, description="S98 notebook folder")
    output: Path = Field(default=OUTPUT, description="New notebook folder")
    dataset: Path = Field(default=DATASET, description="Staged cleavage-ranker dataset")
    slug: str = Field(
        default="claverru/casmi-inference-s98-rrfk0-cleavage",
        description="Kernel id",
    )
    title: str = Field(
        default="Casmi Inference S98 rrfk0 cleavage",
        description="Kernel title",
    )
    rerank_args: list[str] = Field(
        description="cleavage_rerank.py gate arguments, JSON list"
    )

    def cli_cmd(self) -> None:
        notebook = json.loads((self.base / "inference.ipynb").read_text())
        cell0 = "".join(notebook["cells"][0]["source"])
        cell1 = "".join(notebook["cells"][1]["source"])
        for anchor, text in (
            (CELL0_ANCHOR, cell0),
            (META_ANCHOR, cell1),
            (MERGE_ANCHOR, cell1),
        ):
            if text.count(anchor) != 1:
                raise ValueError(f"anchor not unique: {anchor!r}")
        sha = json.loads((self.dataset / "manifest.json").read_text())["weights_sha256"]
        cell0 = cell0.replace(
            CELL0_ANCHOR,
            CELL0_ANCHOR
            + f"CLEAVAGE_SHA = {sha!r}\nCLEAVAGE_ARGS = {self.rerank_args!r}\n"
            + CELL0_ADD,
            1,
        )
        cell1 = cell1.replace(META_ANCHOR, META_ANCHOR + META_ADD, 1).replace(
            MERGE_ANCHOR, RERANK + MERGE_ANCHOR, 1
        )
        notebook["cells"][0]["source"] = cell0.splitlines(keepends=True)
        notebook["cells"][1]["source"] = cell1.splitlines(keepends=True)
        meta = json.loads((self.base / "kernel-metadata.json").read_text())
        meta |= {"id": self.slug, "title": self.title}
        meta["dataset_sources"] = [
            *meta["dataset_sources"],
            json.loads((self.dataset / "dataset-metadata.json").read_text())["id"],
        ]
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "inference.ipynb").write_text(json.dumps(notebook, indent=1))
        (self.output / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        print(
            f"built {self.output}: {len(meta['dataset_sources'])} datasets, weights {sha}"
        )


if __name__ == "__main__":
    CliApp.run(BuildCleavageNotebook)
