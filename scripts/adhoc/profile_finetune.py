import functools
import os
import sys
import time
from pathlib import Path

import pytorch_lightning as L
import torch
from pytorch_lightning.callbacks import Callback

from enveda_casmi.config import load_config
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule
from enveda_casmi.training.runs import run_trainer

print = functools.partial(print, flush=True)

STEPS = int(os.environ.get("STEPS", "1500"))
TIMED = (STEPS - int(os.environ.get("WINDOW", "200")), STEPS)
PROFILED = (STEPS - 30, STEPS - 10) if os.environ.get("PROFILE") == "1" else None
OUTPUT = Path("outputs/profiling/finetune")


class Timer(Callback):
    def __init__(self):
        self.marks = {}
        self.validation = []

    def on_train_batch_start(self, trainer, module, batch, batch_index):
        if PROFILED and trainer.global_step == PROFILED[0]:
            self.profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            self.profiler.__enter__()

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_index):
        if PROFILED and trainer.global_step == PROFILED[1]:
            torch.cuda.synchronize()
            self.profiler.__exit__(None, None, None)
            table = self.profiler.key_averages()
            print(table.table(sort_by="cuda_time_total", row_limit=40))
            print(table.table(sort_by="cpu_time_total", row_limit=25))
        if trainer.global_step in TIMED:
            torch.cuda.synchronize()
            self.marks[trainer.global_step] = time.perf_counter()

    def on_validation_batch_start(self, trainer, module, batch, batch_index, loader=0):
        torch.cuda.synchronize()
        self.started = time.perf_counter()

    def on_validation_batch_end(
        self, trainer, module, outputs, batch, batch_index, loader=0
    ):
        torch.cuda.synchronize()
        self.validation.append(time.perf_counter() - self.started)


def main() -> None:
    config = load_config(Path(sys.argv[1]))
    label = sys.argv[2]
    resolved = config.model_dump(mode="json")
    resolved["paths"]["decoder_weights"] = sys.argv[3]
    L.seed_everything(config.seed, workers=True)
    module = MoleculeModule(resolved)
    data = MoleculeDataModule(config, 0)
    timer = Timer()
    trainer = run_trainer(
        OUTPUT / label,
        config.trainer.precision,
        1,
        [timer],
        max_steps=STEPS,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
    )
    trainer.fit(module, data)
    first, last = TIMED
    elapsed = timer.marks[last] - timer.marks[first]
    print(
        f"{label} training: {(last - first) / elapsed:.2f} steps/s, "
        f"{elapsed / (last - first) * 1000:.1f} ms per step, "
        f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
    )
    if os.environ.get("SKIP_EVAL") == "1":
        sys.exit(0)
    module.cuda()
    with torch.inference_mode():
        torch.cuda.synchronize()
        begin = time.perf_counter()
        refresh_memory(module.model.encoder, data.train_set)
        torch.cuda.synchronize()
    print(f"{label} memory refresh: {time.perf_counter() - begin:.1f} s")
    validator = run_trainer(
        OUTPUT / f"{label}-validate",
        config.trainer.precision,
        1,
        [timer],
        enable_checkpointing=False,
    )
    begin = time.perf_counter()
    validator.validate(module, data)
    total = time.perf_counter() - begin
    print(
        f"{label} validation: {total:.1f} s in total, batches "
        + ", ".join(f"{value:.1f}" for value in timer.validation)
        + " s"
    )


if __name__ == "__main__":
    main()
