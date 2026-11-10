import os
import sys
import time
from pathlib import Path

import pytorch_lightning as L
import torch
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger

from enveda_casmi.config import load_config
from enveda_casmi.training.pretraining import DecoderPretraining

STEPS = int(os.environ.get("STEPS", "3000"))
TIMED = (STEPS - 1000, STEPS)
OUTPUT = "outputs/profiling"


class StepTimer(Callback):
    def __init__(self):
        self.marks = {}

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_index):
        if trainer.global_step in TIMED:
            torch.cuda.synchronize()
            self.marks[trainer.global_step] = time.perf_counter()


config = load_config(Path(sys.argv[1]))
label = sys.argv[2]
resolved = config.model_dump(mode="json")
L.seed_everything(config.seed, workers=True)
module = DecoderPretraining(resolved)
timer = StepTimer()
callbacks = [timer]
if os.environ.get("LRMON", "1") == "1":
    callbacks.append(LearningRateMonitor(logging_interval="step"))
if os.environ.get("BAR", "1") == "1":
    callbacks.append(TQDMProgressBar(refresh_rate=10))
trainer = L.Trainer(
    default_root_dir=f"{OUTPUT}/lightning",
    max_steps=STEPS,
    precision=config.trainer.precision,
    log_every_n_steps=10,
    gradient_clip_val=1.0 if os.environ.get("CLIP", "1") == "1" else None,
    enable_checkpointing=False,
    enable_progress_bar=os.environ.get("BAR", "1") == "1",
    logger=CSVLogger(f"{OUTPUT}/lightning", name=label, version=""),
    callbacks=callbacks,
    profiler="simple" if os.environ.get("SIMPLE", "0") == "1" else None,
)
trainer.fit(module)
first, last = TIMED
elapsed = timer.marks[last] - timer.marks[first]
print(
    f"{label}: {(last - first) / elapsed:.1f} steps/s, {elapsed / (last - first) * 1000:.1f} ms per step, peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
    f"{trainer.num_training_batches} steps per pass, {trainer.num_training_batches * elapsed / (last - first) / 3600:.1f} h per pass"
)
