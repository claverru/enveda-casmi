import json
from pathlib import Path

from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

BASE = Path("outputs/kaggle/ranker-roles/notebook-wt-blind-inner-rrfk0-cleavage")
OUTPUT = Path(
    "outputs/kaggle/ranker-roles/notebook-wt-blind-inner-rrfk0-cleavage-msgpt"
)
DATASET = Path("outputs/kaggle/msgpt-np-v1/dataset")

CELL0_ANCHOR = 'cleavage_dir = single("cleavage-ranker")\n'
CELL0_ADD = """msgpt_dir = single("msgpt-novo")
assert manifest(msgpt_dir)["weights_sha256"] == MSGPT_SHA, "unexpected msgpt weights"
assert manifest(msgpt_dir)["tokenizer_sha256"] == MSGPT_TOKENIZER_SHA, "unexpected msgpt tokenizer"
assert hashlib.sha256((msgpt_dir / "msgpt.pt").read_bytes()).hexdigest() == MSGPT_SHA, "msgpt.pt differs"
assert hashlib.sha256((msgpt_dir / "msgpt_tokenizer.json").read_bytes()).hexdigest() == MSGPT_TOKENIZER_SHA, "msgpt_tokenizer.json differs"
for _name, _sha in MSGPT_OVERLAY.items():
    assert hashlib.sha256((msgpt_dir / "code" / _name).read_bytes()).hexdigest() == _sha, f"{_name} differs"
"""
JOINT_ANCHOR = (
    '    print({f"unit{k}_joint_s": report[f"unit{k}_joint_s"]}, flush=True)\n'
)
MSGPT_ADD = """    started = time.perf_counter()
    backups = [share.with_name(f"{share.stem}.base.parquet") for share in shares]
    msgpt_processes = []
    try:
        for share, backup in zip(shares, backups):
            shutil.copyfile(share, backup)
        for name in MSGPT_OVERLAY:
            shutil.copyfile(msgpt_dir / "code" / name, joint_code / name)
        msgpt_processes = [
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "scripts.pipeline.msgpt_novo",
                    "--joint",
                    str(joint_dir),
                    "--msgpt",
                    str(msgpt_dir),
                    "--merge-into",
                    str(shares[part]),
                    "--samples",
                    str(MSGPT_SAMPLES),
                    "--part",
                    str(part),
                    "--parts",
                    str(parts),
                    *data_args,
                ],
                env=os.environ
                | {
                    "PYTHONPATH": str(joint_code),
                    "CUDA_VISIBLE_DEVICES": str(part),
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                },
            )
            for part in range(parts)
        ]
        deadline = time.monotonic() + MSGPT_TIMEOUT
        while True:
            codes = [process.poll() for process in msgpt_processes]
            assert all(code in (None, 0) for code in codes), f"msgpt exit codes {codes}"
            if all(code == 0 for code in codes):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"msgpt exceeded {MSGPT_TIMEOUT} s")
            time.sleep(2)
        for share, backup in zip(shares, backups):
            before, after = pl.read_parquet(backup), pl.read_parquet(share)
            assert after.schema == before.schema, (after.schema, before.schema)
            assert after["molecule_id"].to_list() == before["molecule_id"].to_list(), "msgpt changed the molecules"
            assert (after["samples"] >= before["samples"]).all(), "msgpt lowered samples"
            assert all(set(a) <= set(b) for a, b in zip(before["novo_smiles"], after["novo_smiles"])), "msgpt dropped joint structures"
        report[f"unit{k}_msgpt_s"] = round(time.perf_counter() - started, 1)
        print({f"unit{k}_msgpt_s": report[f"unit{k}_msgpt_s"]}, flush=True)
    except Exception as _exc:
        import traceback

        traceback.print_exc()
        for process in msgpt_processes:
            if process.poll() is None:
                process.kill()
                process.wait()
        for share, backup in zip(shares, backups):
            if backup.exists():
                shutil.copyfile(backup, share)
        report[f"unit{k}_msgpt_s"] = round(time.perf_counter() - started, 1)
        report[f"unit{k}_msgpt_failed"] = str(_exc)
        (RESULT / "timings.json").write_text(json.dumps(report, indent=1))
        print("msgpt de novo failed; joint de novo kept", flush=True)
    for backup in backups:
        backup.unlink(missing_ok=True)
"""


class BuildMsGptNotebook(CLISettings):
    model_config = describe(
        "Clone the S117 notebook (S98 + cleavage rerank) with fail-closed MS-GPT de novo pooling: after each "
        "unit's joint_novo, msgpt_novo.py (overlaid onto the unit's own joint code with msgpt.py) adds the given "
        "MS-GPT draws to every share on its GPU; any failure, timeout or invalid share restores the joint_novo "
        "shares; mounts claverru/casmi-msgpt-np-v1 and checks its weight, tokenizer and overlay SHA-256 values"
    )

    base: Path = Field(default=BASE, description="S117 notebook folder")
    output: Path = Field(default=OUTPUT, description="New notebook folder")
    dataset: Path = Field(default=DATASET, description="Staged msgpt-novo dataset")
    slug: str = Field(
        default="claverru/casmi-inference-s98-rrfk0-cleavage-msgpt",
        description="Kernel id",
    )
    title: str = Field(
        default="Casmi Inference S98 rrfk0 cleavage msgpt",
        description="Kernel title",
    )
    samples: int = Field(default=64, description="MS-GPT samples per molecule")
    timeout: int = Field(
        default=1500, description="Seconds allowed for one unit's MS-GPT step"
    )

    def cli_cmd(self) -> None:
        if len(self.title) > 50:
            raise ValueError(f"title longer than 50 characters: {self.title}")
        notebook = json.loads((self.base / "inference.ipynb").read_text())
        cell0 = "".join(notebook["cells"][0]["source"])
        cell1 = "".join(notebook["cells"][1]["source"])
        for anchor, text in ((CELL0_ANCHOR, cell0), (JOINT_ANCHOR, cell1)):
            if text.count(anchor) != 1:
                raise ValueError(f"anchor not unique: {anchor!r}")
        manifest = json.loads((self.dataset / "manifest.json").read_text())
        constants = (
            f"MSGPT_SHA = {manifest['weights_sha256']!r}\n"
            f"MSGPT_TOKENIZER_SHA = {manifest['tokenizer_sha256']!r}\n"
            f"MSGPT_OVERLAY = {manifest['overlay_sha256']!r}\n"
            f"MSGPT_SAMPLES = {self.samples}\n"
            f"MSGPT_TIMEOUT = {self.timeout}\n"
        )
        cell0 = cell0.replace(CELL0_ANCHOR, CELL0_ANCHOR + constants + CELL0_ADD, 1)
        cell1 = cell1.replace(JOINT_ANCHOR, JOINT_ANCHOR + MSGPT_ADD, 1)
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
            f"built {self.output}: {len(meta['dataset_sources'])} datasets, "
            f"msgpt {manifest['weights_sha256']}"
        )


if __name__ == "__main__":
    CliApp.run(BuildMsGptNotebook)
