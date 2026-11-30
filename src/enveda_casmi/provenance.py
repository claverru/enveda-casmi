import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from enveda_casmi.config import RULE_VERSIONS

MANIFEST = "manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def git_dirty() -> bool | None:
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(result.stdout.strip()) if result.returncode == 0 else None


def write_manifest(
    directory: Path,
    kind: str,
    values: dict,
    inputs: list[str] | None = None,
    rule_version: int | str | None = None,
) -> None:
    manifest = {
        "kind": kind,
        "rule_version": RULE_VERSIONS.get(kind)
        if rule_version is None
        else rule_version,
        **values,
        "inputs": inputs or [],
        "command": sys.argv,
        "created": datetime.now(UTC).isoformat(),
        "git_revision": git_revision(),
        "git_dirty": git_dirty(),
    }
    (directory / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")


def manifest_rule_version(directory: Path) -> int:
    return json.loads((directory / MANIFEST).read_text()).get("rule_version") or 1


def require_inputs(directory: Path, *expected: Path, check_rule: bool = True) -> None:
    manifest = json.loads((directory / MANIFEST).read_text())
    if check_rule and manifest.get("rule_version") != RULE_VERSIONS.get(
        manifest.get("kind")
    ):
        raise ValueError(
            f"{directory} was built under rule version {manifest.get('rule_version')}"
        )
    built = {Path(item).name for item in manifest["inputs"]}
    missing = [path.name for path in expected if path.name not in built]
    if missing:
        raise ValueError(
            f"{directory} was not built on {missing}; its row numbers belong to other tables"
        )
