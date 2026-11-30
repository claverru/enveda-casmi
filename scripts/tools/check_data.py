import json
import re
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import RULE_VERSIONS, load_config
from enveda_casmi.data.dataset import KEYS, MANIFEST, SPECTRA, STRUCTURES
from enveda_casmi.inference.ranking import PRIORS
from enveda_casmi.inference.retrieval import LABELLED_PRIORS, POOL_PRIORS, ROWS

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "docs" / "data" / "registry.md"
LISTED_ROOTS = ("data/external", "data/prepared", "outputs/bundles", "outputs/kaggle")
CACHE_PREFIXES = (
    "structures-",
    "described-",
    "spectra-",
    "pretraining-",
    "retrieval-",
    "roles-",
    "multiplex-",
)


class Report:
    def __init__(self):
        self.failures = 0

    def say(self, level: str, text: str) -> None:
        self.failures += level == "FAIL"
        print(f"{level:4} {text}", flush=True)


def manifest(directory: Path) -> dict | None:
    path = directory / MANIFEST
    return json.loads(path.read_text()) if path.exists() else None


def length(path: Path) -> int:
    return np.load(path, mmap_mode="r").shape[0]


class CheckCLI(CLISettings):
    model_config = describe(
        "Check the data layout from metadata only (names, manifests, parquet "
        "metadata, .npy headers): the config's current caches exist with matching "
        "kind, rule version and settings; row counts agree across caches, priors and "
        "model.memory_rows / memory_structures; the retrieval cache was built from "
        "the current structures and pool; bundles name the current caches; "
        "manifests record a clean revision; every artifact directory is in "
        "docs/data/registry.md; caches the config does not name, and staged Kaggle "
        "files that are no longer hard links, are listed. Fails on missing or "
        "mismatched current caches, wrong counts and unregistered directories"
    )

    config: Path = Field(description="Experiment YAML file")

    def cli_cmd(self) -> None:
        config = load_config(self.config)
        report = Report()
        current = {
            "structures": config.structures_dir,
            "described": config.described_dir,
            "spectra": config.spectra_dir,
            "pretraining": config.pretraining_dir,
            "retrieval": config.retrieval_dir,
            "roles": config.roles_dir,
            "multiplex": config.multiplex_dir,
        }
        found = {}
        for kind, directory in current.items():
            values = manifest(directory)
            if values is None:
                report.say("FAIL", f"{kind}: {directory} has no manifest")
                continue
            found[kind] = values
            expected = (
                f"{RULE_VERSIONS['described']}.{RULE_VERSIONS['pretraining']}"
                if kind == "pretraining"
                else RULE_VERSIONS[kind]
            )
            if values.get("kind") != kind or str(values.get("rule_version")) != str(
                expected
            ):
                report.say(
                    "FAIL",
                    f"{kind}: {directory.name} manifest says "
                    f"{values.get('kind')} v{values.get('rule_version')}, "
                    f"code expects v{expected}",
                )
            for section in ("fingerprint", "graph"):
                if (
                    section in values
                    and values[section] != getattr(config, section).model_dump()
                ):
                    report.say("FAIL", f"{kind}: {section} settings differ")
            if (
                isinstance(values.get("spectra"), dict)
                and values["spectra"] != config.spectra.model_dump()
            ):
                report.say("FAIL", f"{kind}: spectra settings differ")
            if not values.get("git_revision"):
                report.say("WARN", f"{kind}: {directory.name} has no git revision")
            elif values.get("git_dirty"):
                report.say(
                    "WARN", f"{kind}: {directory.name} was built from a dirty tree"
                )
        self.counts(config, found, report)
        self.bundles(config, report)
        self.registry(report)
        self.leftovers(config, current, report)
        self.staging(report)
        print(f"{report.failures} failures", flush=True)
        raise SystemExit(1 if report.failures else 0)

    def counts(self, config, found: dict, report: Report) -> None:
        if "spectra" in found:
            rows = (
                pl.scan_parquet(config.spectra_dir / SPECTRA)
                .select(pl.len())
                .collect()
                .item()
            )
            if rows != config.model.memory_rows:
                report.say(
                    "FAIL",
                    f"model.memory_rows {config.model.memory_rows:,} against "
                    f"{rows:,} spectra",
                )
        structures = found.get("structures", {}).get("structures")
        if structures is not None and structures != config.model.memory_structures:
            report.say(
                "FAIL",
                f"model.memory_structures {config.model.memory_structures:,} against "
                f"{structures:,} labelled structures",
            )
        pool = found.get("pretraining", {}).get("structures")
        if pool is not None:
            keys = config.pretraining_dir / KEYS
            if not keys.exists():
                report.say("FAIL", f"pool keys missing: {keys}")
            elif pl.scan_parquet(keys).select(pl.len()).collect().item() != pool:
                report.say("FAIL", "pool keys and pool rows differ")
        retrieval = found.get("retrieval")
        if retrieval is None:
            return
        expected = {POOL_PRIORS: pool, LABELLED_PRIORS: structures}
        expected[ROWS] = retrieval.get("rows", {}).get(ROWS)
        for name, size in expected.items():
            if retrieval.get("rows", {}).get(name) != size:
                report.say(
                    "FAIL", f"retrieval {name}: manifest rows differ from the cache"
                )
            for prior in PRIORS:
                path = config.retrieval_dir / name / prior
                if not path.exists() or length(path) != size:
                    report.say(
                        "FAIL", f"retrieval {name}/{prior}: length is not {size}"
                    )
        rows = config.retrieval_dir / ROWS / STRUCTURES
        if (
            rows.exists()
            and pl.scan_parquet(rows).select(pl.len()).collect().item()
            != expected[ROWS]
        ):
            report.say("FAIL", "retrieval rows table differs from its priors")
        for name in (config.structures_dir.name, config.pretraining_dir.name):
            if name not in retrieval.get("inputs", []):
                report.say("FAIL", f"retrieval cache was not built from {name}")

    def bundles(self, config, report: Report) -> None:
        for directory in sorted((ROOT / "outputs" / "bundles").iterdir()):
            values = manifest(directory) if directory.is_dir() else None
            if values is None:
                continue
            name = values.get("structures")
            if name is None:
                report.say("INFO", f"bundle {directory.name}: no structures recorded")
            elif name != config.structures_dir.name:
                report.say("WARN", f"bundle {directory.name}: built on {name}")

    def registry(self, report: Report) -> None:
        if not REGISTRY.exists():
            report.say("FAIL", f"{REGISTRY.relative_to(ROOT)} is missing")
            return
        text = REGISTRY.read_text()
        for root in LISTED_ROOTS:
            for directory in sorted((ROOT / root).iterdir()):
                relative = f"{root}/{directory.name}"
                if f"`{relative}" not in text:
                    report.say("FAIL", f"{relative} is not in the registry")
        for path in sorted(set(re.findall(r"`((?:data|outputs)/[^`*{}<> ]+)`", text))):
            if not (ROOT / path).exists():
                report.say("FAIL", f"registry path {path} does not exist")

    def leftovers(self, config, current: dict, report: Report) -> None:
        names = {directory.name for directory in current.values()}
        for directory in sorted(config.prepared_root.iterdir()):
            if (
                directory.name.startswith(CACHE_PREFIXES)
                and directory.name not in names
            ):
                size = subprocess.run(
                    ["du", "-sh", str(directory)],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout.split("\t")[0]
                report.say("INFO", f"not current: {directory.name} ({size})")

    def staging(self, report: Report) -> None:
        for path in sorted((ROOT / "outputs" / "kaggle").rglob("*.npy")):
            if path.stat().st_nlink == 1:
                report.say(
                    "WARN", f"staged copy is not a hard link: {path.relative_to(ROOT)}"
                )


if __name__ == "__main__":
    CliApp.run(CheckCLI)
