import json
from pathlib import Path

from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.kaggle import COMPETITION

ROOT = Path(__file__).resolve().parents[2]
KERNEL = ROOT / "scripts/adhoc/magma_labels_kernel.py"


class StageCLI(CLISettings):
    model_config = describe(
        "Writes Kaggle CPU kernel folders that run magma_labels_kernel.py on the "
        "competition train.parquet with internet on: profile (1,000 random spectra "
        "and the spectra of 400 random structures, ours against stock run_magma.py "
        "and 01_assign_subformulae.py) or full (one kernel per inchikey-hash shard). "
        "Settings go into the kernel as MAGMA_* environment variables; --hosts lists "
        "the CPU model substrings a kernel accepts (others exit so the launcher can "
        "re-roll)"
    )

    output: Path = Field(description="Folder for the kernel folders")
    owner: str = Field(default="claverru", description="Kaggle user")
    mode: str = Field(
        description="profile, engine (stock against memoised fragment generation) or full"
    )
    shards: int = Field(default=5, description="Shards (full)")
    only: list[int] = Field(
        default=[], description="Shards to write (full); empty writes all"
    )
    names: list[str] = Field(default=["amd"], description="Profile kernel suffixes")
    hosts: list[list[str]] = Field(
        default=[["AMD EPYC"]],
        description="Accepted hosts per profile kernel, or for every shard",
    )
    workers: int = Field(default=4, description="Labelling processes")
    timeout: float = Field(
        default=600, description="Fragment-generation limit a structure, seconds"
    )
    budget_hours: float = Field(
        default=11.0, description="Stop starting parts after this many hours"
    )
    part_spectra: int = Field(
        default=10000, description="Spectra per checkpointed part"
    )
    stages: str = Field(
        default="sample_one_worker,sample_workers,structures_workers,stock",
        description="Profile stages to run",
    )
    spectra: int = Field(default=1000, description="Random spectra (profile)")
    structures: int = Field(default=400, description="Random structures (profile)")
    sources: list[str] = Field(
        default=[], description="Kernel sources with earlier parts (full)"
    )

    def cli_cmd(self) -> None:
        run(self)


def write(folder: Path, slug: str, settings: dict, cli: StageCLI) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    header = "import os\n" + "".join(
        f"os.environ[{key!r}] = {str(value)!r}\n" for key, value in settings.items()
    )
    (folder / "kernel.py").write_text(header + KERNEL.read_text())
    metadata = {
        "id": f"{cli.owner}/{slug}",
        "title": slug.replace("-", " "),
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [COMPETITION],
        "kernel_sources": cli.sources if settings["MAGMA_MODE"] == "full" else [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")


def run(cli: StageCLI) -> None:
    common = {
        "MAGMA_MODE": cli.mode,
        "MAGMA_SHARDS": cli.shards,
        "MAGMA_WORKERS": cli.workers,
        "MAGMA_TIMEOUT": cli.timeout,
        "MAGMA_BUDGET_HOURS": cli.budget_hours,
        "MAGMA_PART_SPECTRA": cli.part_spectra,
        "MAGMA_STAGES": cli.stages,
        "MAGMA_PROFILE_SPECTRA": cli.spectra,
        "MAGMA_PROFILE_STRUCTURES": cli.structures,
    }
    if cli.mode != "full":
        for name, hosts in zip(cli.names, cli.hosts, strict=True):
            slug = f"casmi-magma-profile-{name}"
            write(
                cli.output / slug,
                slug,
                common | {"MAGMA_SHARD": 0, "MAGMA_HOSTS": json.dumps(hosts)},
                cli,
            )
        return
    for shard in cli.only or range(cli.shards):
        slug = f"casmi-magma-shard-{shard}"
        write(
            cli.output / slug,
            slug,
            common | {"MAGMA_SHARD": shard, "MAGMA_HOSTS": json.dumps(cli.hosts[0])},
            cli,
        )


if __name__ == "__main__":
    CliApp.run(StageCLI)
