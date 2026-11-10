from pathlib import Path

from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.kaggle import COMPETITION, COMPETITION_FILES


class DownloadCLI(CLISettings):
    model_config = describe(
        "Download the competition files that are missing from the output directory"
    )

    output: Path = Field(default=Path("data/raw"), description="Raw data directory")
    files: list[str] = Field(
        default=list(COMPETITION_FILES), description="Competition files to fetch"
    )

    def cli_cmd(self) -> None:
        from kaggle import api

        self.output.mkdir(parents=True, exist_ok=True)
        for name in self.files:
            if not (self.output / name).exists():
                api.competition_download_file(
                    COMPETITION, name, path=str(self.output), quiet=False
                )


if __name__ == "__main__":
    CliApp.run(DownloadCLI)
