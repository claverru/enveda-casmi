import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import torch
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import ModelCheckpoint

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.modeling import msgpt
from enveda_casmi.provenance import git_revision
from enveda_casmi.training.msgpt import (
    Adaptation,
    SafeDataset,
    add_lora,
    loader,
    merge_lora,
)
from enveda_casmi.training.runs import configure_process, run_trainer

TOKENIZER = Path("data/external/msgpt/msgpt_tokenizer.json")
STAGES = {
    "np": {"data": "np", "rate": 1e-4, "warmup": 2_000, "lora": False},
    "oof": {"data": "oof", "rate": 2e-4, "warmup": 256, "lora": True},
}
CHECKPOINT_STEPS = 2_000


class TrainMsGptNp(CLISettings):
    model_config = describe(
        "Adapt the MS-GPT SAFE decoder to natural products in two stages. `np`: one pass of full "
        "fine-tuning on the scaffold-first SAFE store with encoder-like bit noise on the true Morgan "
        "bits (1e-4 after 2,000 warmup steps, linear to zero). `oof`: one pass of a rank-16 LoRA on "
        "the 38 conditioning-path linear layers over the hold-out 1-4 structures and their bank-masked "
        "predicted bits (2e-4 linear to zero), merged into the saved weights. Writes msgpt.pt in the "
        "original checkpoint layout"
    )
    stage: Literal["np", "oof"] = Field(description="Stage to train")
    start: Path = Field(description="Checkpoint to start from")
    output: Path = Field(description="Run folder")
    data: Path = Field(
        default=Path("outputs/experiments/msgpt-np/data"),
        description="Folder of the np and oof stores",
    )
    batch: int = Field(default=256, description="Sequences per step")
    workers: int = Field(default=8, description="Loader processes")
    steps: int | None = Field(
        default=None,
        description="Stop after this many steps, for a timing or smoke run",
    )
    seed: int = Field(default=42, description="Seed")
    precision: str = Field(default="bf16-mixed", description="Trainer precision")
    accelerator: str = Field(default="gpu", description="Trainer accelerator")
    resume: bool = Field(default=False, description="Resume from last.ckpt")

    def cli_cmd(self) -> None:
        configure_process(2)
        torch.manual_seed(self.seed)
        stage = STAGES[self.stage]
        tokenizer = msgpt.Tokenizer(TOKENIZER)
        model = msgpt.MsGpt.from_checkpoint(self.start, tokenizer.size)
        adapted = add_lora(model) if stage["lora"] else 0
        data_dir = (
            self.data if (self.data / "tokens.npy").exists() else self.data / stage["data"]
        )
        dataset = SafeDataset(data_dir, tokenizer.start, tokenizer.end)
        batches = loader(dataset, self.batch, self.seed, self.workers)
        total = len(batches)
        module = Adaptation(
            model, not stage["lora"], stage["rate"], stage["warmup"], total
        )
        trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.output.mkdir(parents=True, exist_ok=True)
        manifest = {
            "settings": self.model_dump(mode="json"),
            "data_dir": str(data_dir),
            "stage": stage,
            "rows": len(dataset),
            "steps": total,
            "trained_parameters": trained,
            "lora_layers": adapted,
            "git_revision": git_revision(),
            "started": datetime.now(UTC).isoformat(),
        }
        (self.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(
            f"{self.stage}: {len(dataset)} rows, {total} steps, "
            f"{trained / 1e6:.1f}M trained parameters, {adapted} LoRA layers",
            flush=True,
        )
        checkpoints = self.output / "checkpoints"
        trainer = run_trainer(
            self.output,
            self.precision,
            1,
            [
                ModelCheckpoint(
                    dirpath=checkpoints,
                    filename="last",
                    every_n_train_steps=CHECKPOINT_STEPS,
                    save_top_k=1,
                    enable_version_counter=False,
                )
            ],
            accelerator=self.accelerator,
            devices=1,
            max_steps=-1 if self.steps is None else self.steps,
            enable_checkpointing=True,
            num_sanity_val_steps=0,
        )
        started = time.perf_counter()
        trainer.fit(
            module,
            batches,
            ckpt_path=checkpoints / "last.ckpt" if self.resume else None,
        )
        seconds = time.perf_counter() - started
        print(
            f"{trainer.global_step} steps in {seconds:.0f}s, "
            f"{trainer.global_step / seconds:.2f} steps/s, "
            f"full pass {total / max(trainer.global_step, 1) * seconds / 3600:.2f} h",
            flush=True,
        )
        if stage["lora"]:
            merge_lora(model)
        out_path = self.output / "msgpt.pt"
        msgpt.save_checkpoint(model, out_path)
        sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
        manifest |= {
            "msgpt_sha256": sha256,
            "steps_completed": trainer.global_step,
            "seconds": round(seconds, 1),
            "finished": datetime.now(UTC).isoformat(),
        }
        (self.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"saved {out_path} sha256={sha256}", flush=True)


if __name__ == "__main__":
    CliApp.run(TrainMsGptNp)
