import json
from pathlib import Path

import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.glacier.list_read import ListRead, summary
from enveda_casmi.glacier.training import load_finetuned


class ReadCLI(CLISettings):
    model_config = describe(
        "Reads a GLACIER checkpoint (or the released weights) with finetune_glacier.py's "
        "in-process read (glacier/list_read.py) on the same molecules and seed: the "
        "truth's rank among its class-2 list's top 25 by entropy similarity of the "
        "store's predictions. With --clean, also on the molecules whose metric key is in "
        "that parquet (a forward model's held_out.parquet). Writes rows.parquet and "
        "summary.json to --output"
    )

    released: Path = Field(description="Released GLACIER best.ckpt")
    checkpoint: Path | None = Field(default=None, description="Checkpoint to read")
    read_root: Path = Field(description="Fold-0 ranker set")
    read_pack: str = Field(default="roles", description="Candidate pack")
    read_coconut: int = Field(default=5000, description="COCONUT truths read, at most")
    read_other: int = Field(default=1000, description="Other truths read beside")
    seed: int = Field(default=20261101, description="Seed of finetune_glacier.py")
    clean: Path | None = Field(default=None, description="Parquet of clean metric keys")
    massspecgym: bool = Field(
        default=False,
        description="Read only molecules in MassSpecGym's training fold (the default reads "
        "only those outside it)",
    )
    world: int = Field(
        default=2, description="Class world whose candidate lists are read"
    )
    output: Path = Field(description="Directory to write")
    batch: int = Field(default=64, description="Prediction batch")
    workers: int = Field(default=12, description="Featurisation workers")

    def cli_cmd(self) -> None:
        device = torch.device("cuda")
        model = load_finetuned(self.checkpoint, self.released, device)
        reader = ListRead(
            self.read_root,
            self.read_pack,
            self.read_coconut,
            self.read_other,
            self.seed,
            self.massspecgym,
            self.world,
        )
        rows = reader.rows(model, self.batch, device, self.workers)
        found = {"all": summary(rows)}
        if self.clean is not None:
            keys = pl.read_parquet(self.clean, columns=["metric_key"])
            found["clean"] = summary(rows.join(keys.unique(), on="metric_key"))
        self.output.mkdir(parents=True, exist_ok=True)
        rows.write_parquet(self.output / "rows.parquet")
        (self.output / "summary.json").write_text(json.dumps(found, indent=2))
        print(json.dumps(found, indent=2), flush=True)


if __name__ == "__main__":
    CliApp.run(ReadCLI)
