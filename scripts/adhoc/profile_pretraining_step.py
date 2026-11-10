import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import StructureDataset, data_loader
from enveda_casmi.training.lightning import graph_losses
from enveda_casmi.training.pretraining import DecoderPretraining, bit_tokens

BATCHES = 80
WARMUP = 40
config_path, mode = sys.argv[1], sys.argv[2]
profiled = "profile" in sys.argv
config = load_config(Path(config_path))
resolved = config.model_dump(mode="json")
resolved["trainer"]["num_workers"] = 4
torch.manual_seed(0)
module = DecoderPretraining(resolved)
device = torch.device("cuda")
model = module.model.to(device)
model.train()
if mode == "compile":
    torch._dynamo.config.recompile_limit = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    model.denoiser.forward = torch.compile(model.denoiser.forward, dynamic=True)
parameters = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(parameters, lr=1e-4, fused=True)
losses_function = (
    torch.compile(graph_losses, dynamic=True) if mode == "compile" else graph_losses
)
dataset = StructureDataset(config.pretraining_dir, config.fingerprint.bits)
loader = iter(data_loader(dataset, module.config, training=True))
batches = []
for _ in tqdm(range(BATCHES), desc="batches", mininterval=10):
    batch = next(loader)
    batches.append(
        {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
    )


def step(batch):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = bit_tokens(model, batch["fingerprints"])
        losses = losses_function(model, module.config, batch, tokens)
        total = sum(losses.values())
    total.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


torch.cuda.synchronize()
begin = time.perf_counter()
for batch in tqdm(batches, desc="first pass", mininterval=10):
    step(batch)
torch.cuda.synchronize()
first = time.perf_counter() - begin
begin = time.perf_counter()
for batch in batches:
    step(batch)
torch.cuda.synchronize()
elapsed = (time.perf_counter() - begin) / BATCHES
molecules = sum(len(b["atoms"]) for b in batches) / BATCHES
print(
    f"{mode}: first pass {first:.0f} s, then {elapsed * 1000:.1f} ms per step, {1 / elapsed:.1f} steps/s, {molecules:.0f} molecules/step"
)
if profiled:
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CUDA,
            torch.profiler.ProfilerActivity.CPU,
        ]
    ) as profiler:
        for batch in batches[:20]:
            step(batch)
        torch.cuda.synchronize()
    print(profiler.key_averages().table(sort_by="cuda_time_total", row_limit=40))
    print(profiler.key_averages().table(sort_by="cpu_time_total", row_limit=25))
