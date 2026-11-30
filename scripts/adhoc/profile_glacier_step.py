import json
import sys
import time
from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.glacier.model import batch_to
from enveda_casmi.glacier.training import cosine_loss

sys.path.insert(0, str(Path(__file__).parent))
from finetune_glacier import (
    FinetuneCLI,
    FinetuneModule,
    SpectraBatches,
    pass_batches,
    training_rows,
)


class ProfileCLI(CLISettings):
    model_config = describe(
        "Where does a GLACIER fine-tune step spend its time? GPU: --batches real batches of "
        "finetune_glacier.py's plan at --batch-size, preloaded to the GPU, then a timed "
        "loop (forward, loss, backward, AdamW) without syncs for the rate, the same with "
        "synchronised section times, and a PyTorch-profiler table of the top GPU kernels. "
        "Writes profile.json and kernels.txt to --output"
    )

    config: Path = Field(description="Experiment YAML file")
    released: Path = Field(description="Released GLACIER best.ckpt")
    output: Path = Field(description="Directory to write")
    batch_size: int = Field(default=32, description="Spectra per step")
    batches: int = Field(default=60, description="Batches timed")
    workers: int = Field(default=12, description="Featurisation workers")

    def cli_cmd(self) -> None:
        run(self)


def timed(label: str, sections: dict, work):
    torch.cuda.synchronize()
    start = time.perf_counter()
    found = work()
    torch.cuda.synchronize()
    sections[label] = sections.get(label, 0.0) + time.perf_counter() - start
    return found


def run(cli: ProfileCLI) -> None:
    settings = FinetuneCLI.model_construct(
        config=cli.config,
        released=cli.released,
        output=cli.output,
        batch_size=cli.batch_size,
        workers=cli.workers,
    )
    config = load_config(cli.config)
    rows, _, _ = training_rows(settings, config)
    rows = rows.with_row_index("index")
    plan = pass_batches(rows, settings, settings.seed)[: cli.batches + 5]
    device = torch.device("cuda")
    module = FinetuneModule(settings, None, False).to(device)
    dataset = SpectraBatches(
        rows, plan, config.spectra_dir, config.multiplex_dir, None, 0, settings.seed, None
    )
    dataset.walk_steps, dataset.max_hops = (
        module.model.walk_steps,
        module.model.max_hops,
    )
    loaded = []
    for index in range(len(plan)):
        item = dataset[index]
        loaded.append(
            batch_to(item, device)
            | {
                "target_mzs": item["target_mzs"].to(device),
                "target_heights": item["target_heights"].to(device),
            }
        )
    parameters = [item for item in module.model.parameters() if item.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0.0)

    def step(batch, sections=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if sections is None:
                masses, values = module.model.spectra(batch)
                loss = cosine_loss(
                    masses, values, batch["target_mzs"], batch["target_heights"]
                ).mean()
            else:
                root, nodes = timed(
                    "embedding", sections, lambda: module.model.embedding(batch)
                )
                fragments, counts, slots = timed(
                    "fragments",
                    sections,
                    lambda: module.model.fragments(root, nodes, batch),
                )
                masses, values = timed(
                    "intensities",
                    sections,
                    lambda: module.model.intensities(
                        root, nodes, fragments, counts, slots, batch
                    ),
                )
                loss = timed(
                    "loss",
                    sections,
                    lambda: cosine_loss(
                        masses, values, batch["target_mzs"], batch["target_heights"]
                    ).mean(),
                )
        if sections is None:
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        else:
            timed("backward", sections, loss.backward)
            timed("optimizer", sections, optimizer.step)
            optimizer.zero_grad(set_to_none=True)

    for batch in loaded[:5]:
        step(batch)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for batch in loaded[5:]:
        step(batch)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    sections = {}
    for batch in loaded[5:]:
        step(batch, sections)
    activities = [
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]
    with torch.profiler.profile(activities=activities) as profiler:
        for batch in loaded[5:25]:
            step(batch)
        torch.cuda.synchronize()
    events = profiler.key_averages()
    table = events.table(sort_by="self_cuda_time_total", row_limit=30)
    counts = {
        item.key: item.count
        for item in events
        if item.key in ("cudaLaunchKernel", "cudaStreamSynchronize", "cudaMemcpyAsync")
    }
    busy = sum(item.self_device_time_total for item in events) / 1e6
    result = {
        "batch_size": cli.batch_size,
        "steps_per_s": round(cli.batches / wall, 2),
        "spectra_per_s": round(cli.batches * cli.batch_size / wall),
        "sections_s_per_step": {
            name: round(value / cli.batches, 4) for name, value in sections.items()
        },
        "profiled_gpu_busy_s_per_step": round(busy / 20, 4),
        "profiled_counts_per_step": {
            name: value / 20 for name, value in counts.items()
        },
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    cli.output.mkdir(parents=True, exist_ok=True)
    (cli.output / "profile.json").write_text(json.dumps(result, indent=2))
    (cli.output / "kernels.txt").write_text(table)
    print(json.dumps(result, indent=2), flush=True)
    print(table, flush=True)


if __name__ == "__main__":
    CliApp.run(ProfileCLI)
