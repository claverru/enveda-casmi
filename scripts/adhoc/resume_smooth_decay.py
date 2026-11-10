import runpy

import torch

from enveda_casmi.data import dataset
from enveda_casmi.training import pretraining

RESUME_STEP = 500_000
RESUME_SEED = 20261108


def bridged_decay(optimizer, warmup, steps_per_pass, decay):
    def factor(step):
        if step < steps_per_pass:
            return decay ** (
                max(step - RESUME_STEP, 0) / (steps_per_pass - RESUME_STEP)
            )
        return decay ** (step / steps_per_pass)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def reseeded(iterate):
    pending = [True]

    def wrapper(self):
        if pending.pop() if pending else False:
            torch.manual_seed(RESUME_SEED)
        yield from iterate(self)

    return wrapper


pretraining.warmed_pass_decay = bridged_decay
dataset.SizeBatchSampler.__iter__ = reseeded(dataset.SizeBatchSampler.__iter__)
runpy.run_module("scripts.pipeline.pretrain", run_name="__main__")
