import json
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import CliApp
from torch.profiler import ProfilerActivity, profile

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.batches import (
    FAMILY_COUNT,
    TOKEN_BUDGET,
    batch_shape,
    stream_tokens,
)
from enveda_casmi.crossencoder.model import Ranker
from enveda_casmi.crossencoder.priors import EXTRA_WIDTH
from enveda_casmi.crossencoder.store import (
    ABSENT_PRIORS,
    ANALOGUES,
    BITS,
    CONDITION_FEATURES,
    DEPTH_LISTED,
    ENCODER_TOKENS,
    ENCODER_WIDTH,
    ENERGIES,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    MATCH_PEAKS,
    MEASURED_SPECTRA,
    PACKED,
    PREDICTED_EACH,
    PREDICTED_PEAKS,
    RAW_PEAKS,
    READ_FOLD,
    REFERENCE_SPECTRA,
    SCALARS,
    Cache,
    pack_directory,
)
from enveda_casmi.crossencoder.training import (
    FAMILY_DROP,
    PEAK_DROP,
    attach_inputs,
    loader,
    step_loss,
    training_set,
)

CANDIDATES = 64
BIT_DENSITY = 0.02
CLIP = 1.0
UTILISATION_PERIOD = 0.5
LEARNING_RATE = 3e-4


class ProfileCLI(CLISettings):
    model_config = describe(
        "Stage 0 of the one-model ranker: times the training step on synthetic batches "
        "(--tokens of padded stream tokens, hard lists of --candidates) or on the "
        "batches of the real training plan: peak memory on the plan's heaviest "
        "batches, steps/s and pairs/s on --distinct real batches cycled on the "
        "device (with --compile every batch is run once first and the compiled graphs "
        "are counted), the loader alone (batches/s, bytes a batch) and loader plus "
        "step together (loader wait share, GPU utilisation from nvidia-smi; not with "
        "--compile), optionally under torch.profiler. --device cpu runs only the "
        "synthetic step for shape checks. Run it before any training and apply every "
        "speed-up it shows. Writes the report as JSON and prints it"
    )

    root: Path | None = Field(default=None, description="Set directory with the caches")
    pack: str | None = Field(default=None, description="Joint pack name")
    depth: int = Field(default=DEPTH_LISTED, description="Fingerprint-cut depth read")
    output: Path = Field(description="JSON report to write")
    device: str = Field(default="cuda", description="Torch device")
    tokens: int = Field(
        default=TOKEN_BUDGET, description="Padded stream tokens a batch"
    )
    candidates: int = Field(
        default=CANDIDATES, description="Candidates per molecule (synthetic batch)"
    )
    conditions: int = Field(
        default=3, description="Conditions of the synthetic batch (32 peaks each)"
    )
    distinct: int = Field(default=40, description="Real batches cycled in the step")
    steps: int = Field(default=40, description="Timed steps")
    warmup: int = Field(default=10, description="Untimed steps")
    workers: int = Field(default=6, description="Loader processes")
    bit_noise: float = Field(default=0.0, description="Bit-noise strength in the step")
    compile: bool = Field(default=False, description="torch.compile the model")
    peak_frequency: bool = Field(
        default=False, description="Profile the list-frequency arm (E)"
    )
    analogues: bool = Field(
        default=False, description="Profile the analogue-token arm (D)"
    )
    own_reference: bool = Field(
        default=False, description="Profile the own-reference arm (identity tokens)"
    )
    reference_peaks: bool = Field(
        default=False,
        description="Profile the reference-peaks arm (measured blocks); reports how "
        "far the measured energy row moved over the timed steps",
    )
    energy_bands: bool = Field(
        default=False, description="Profile the energy-bands arm"
    )
    trace: Path | None = Field(
        default=None, description="Chrome trace of a few steps, with a summary table"
    )

    def cli_cmd(self) -> None:
        torch.set_float32_matmul_precision("high")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        device = torch.device(self.device)
        report = {"settings": self.model_dump(mode="json")}
        model = Ranker(
            peak_frequency=self.peak_frequency,
            analogues=self.analogues,
            own_reference=self.own_reference,
            reference_peaks=self.reference_peaks,
            energy_bands=self.energy_bands,
        ).to(device)
        report["parameters"] = sum(item.numel() for item in model.parameters())
        cache = None
        if self.root is not None:
            cache = Cache(
                self.root,
                pack_directory(self.root, self.pack),
                self.depth,
                analogues=self.analogues,
                own_reference=self.own_reference,
                reference_peaks=self.reference_peaks,
                energy_bands=self.energy_bands,
            )
            attach_inputs(model, cache)
            model.to(device)
        else:
            model.bit_table.normal_()
        runner = step_loss(self.compile)
        optimiser = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, fused=device.type == "cuda"
        )
        shared = {
            "model": model,
            "runner": runner,
            "optimiser": optimiser,
            "noise": self.bit_noise,
            "compiled": self.compile,
            "device": device,
        }
        if cache is None:
            batch = synthetic_batch(self, device)
            batches = [batch]
            report["tokens"] = stream_tokens(
                *batch["listed"].shape,
                batch["slots"].shape[1],
                analogues=self.analogues,
                own_reference=self.own_reference,
            )
            if device.type == "cuda":
                report["memory_gib"] = peak_memory(shared, batch)
            report["step"] = time_step(shared, batches, self.warmup, self.steps)
        else:
            dataset, shares = training_set(
                cache, self.tokens, 1, 0, 0.3, True, READ_FOLD
            )
            report["world_shares"] = shares.tolist()
            plan = plan_shapes(cache, dataset)
            report["plan"] = plan["summary"]
            peaks = {
                index: peak_memory(shared, to_device(dataset[index], device))
                for index in set(plan["heaviest"].values())
            }
            report["memory_gib"] = {
                name: peaks[index] for name, index in plan["heaviest"].items()
            }
            report["loader"] = time_loader(
                loader(dataset, self.workers), self.warmup + self.steps
            )
            chosen = np.random.default_rng(0).permutation(len(dataset))[: self.distinct]
            batches = [to_device(dataset[index], device) for index in chosen]
            report["shapes"] = shapes_of(batches)
            start = model.energy_embedding.weight.detach().clone()
            before = {
                name: value.detach().clone()
                for name, value in model.named_parameters()
                if name.startswith("analogue")
            }
            report["step"] = time_step(shared, batches, self.warmup, self.steps)
            moved = (model.energy_embedding.weight.detach() - start).norm(dim=1)
            report["energy_rows_moved"] = moved.tolist()
            parameters = dict(model.named_parameters())
            report["analogue_moved"] = {
                name: float((parameters[name].detach() - value).norm())
                for name, value in before.items()
            }
            if self.reference_peaks:
                report["measured_share"] = float(
                    np.mean(
                        [batch["measured"].float().mean().item() for batch in batches]
                    )
                )
            if not self.compile:
                report["end_to_end"] = time_together(
                    shared,
                    loader(dataset, self.workers),
                    device,
                    self.warmup,
                    self.steps,
                )
        if self.compile:
            report["compiled_graphs"] = int(
                torch._dynamo.utils.counters["stats"]["unique_graphs"]
            )
        if self.trace is not None:
            traced(shared, batches, self.trace)
        text = json.dumps(report, indent=2)
        print(text, flush=True)
        self.output.write_text(text)


def to_device(batch: dict, device: torch.device) -> dict:
    return {name: value.to(device) for name, value in batch.items()}


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def plan_shapes(cache: Cache, dataset) -> dict:
    shapes = [
        batch_shape(cache, molecules, worlds, True)
        for molecules, worlds in zip(dataset.molecules, dataset.worlds, strict=True)
    ]
    tokens = np.array(
        [
            stream_tokens(
                *shape, analogues=cache.analogues, own_reference=cache.own_reference
            )
            for shape in shapes
        ]
    )
    pairs = np.array([size * count for size, count, _ in shapes])
    proxy = tokens + 20 * pairs
    heaviest = {
        "largest_tokens": int(tokens.argmax()),
        "largest_pairs": int(pairs.argmax()),
        "largest_proxy": int(proxy.argmax()),
        "median_tokens": int(np.argsort(tokens)[len(tokens) // 2]),
    }
    summary = {
        "batches": len(shapes),
        "distinct_shapes": len(set(shapes)),
        "tokens_min": int(tokens.min()),
        "tokens_median": int(np.median(tokens)),
        "tokens_max": int(tokens.max()),
        "molecules_min": min(shape[0] for shape in shapes),
        "molecules_max": max(shape[0] for shape in shapes),
        "heaviest_shapes": {
            name: list(shapes[index]) for name, index in heaviest.items()
        },
    }
    return {"summary": summary, "heaviest": heaviest}


def peak_memory(shared: dict, batch: dict) -> float:
    step(shared, batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    step(shared, batch)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**30


def synthetic_batch(cli: ProfileCLI, device: torch.device) -> dict:
    count, conditions = cli.candidates, cli.conditions
    size = max(
        1,
        cli.tokens
        // stream_tokens(
            1,
            count,
            conditions,
            analogues=cli.analogues,
            own_reference=cli.own_reference,
        ),
    )
    generator = torch.Generator(device).manual_seed(0)
    probabilities = torch.rand(size, BITS, device=device, generator=generator)
    probabilities = (probabilities * (probabilities < BIT_DENSITY)).half()
    predicted_mz = 50 + 450 * torch.rand(
        size, count, conditions, PREDICTED_PEAKS, device=device
    )
    heights = torch.rand(size, count, conditions, PREDICTED_PEAKS, device=device)
    slots = torch.stack(
        [
            torch.randint(0, len(GLACIER_ADDUCTS), (size, conditions), device=device),
            torch.randint(0, len(INSTRUMENTS), (size, conditions), device=device),
        ],
        dim=-1,
    )
    match_mz = (
        (50 + 450 * torch.rand(size, conditions, MATCH_PEAKS, device=device))
        .sort(dim=-1)
        .values
    )
    match_height = torch.rand(size, conditions, MATCH_PEAKS, device=device).half()
    match_class = slots[..., 0] * len(INSTRUMENTS) + slots[..., 1]
    raw_slot = torch.arange(RAW_PEAKS, device=device) // 32
    raw_slot = raw_slot.expand(size, -1).clone().to(torch.int8)
    raw_slot[:, 100:] = -1
    extra = {}
    if cli.analogues or cli.own_reference:
        numbers = torch.rand(size, ANALOGUES, 3, device=device, generator=generator)
        numbers[..., 1] = 100 * numbers[..., 1] - 50
        numbers[..., 2] = numbers[..., 2] < 0.5
        extra |= {
            "analogue_numbers": numbers,
            "analogue_bits": torch.randint(
                0, 256, (size, ANALOGUES, PACKED), device=device
            ).byte()
            & (torch.rand(size, ANALOGUES, PACKED, device=device) < 0.2).byte() * 255,
        }
    if cli.energy_bands:
        extra |= {
            "band_mz": (
                50
                + 450
                * torch.rand(
                    size, conditions, len(ENERGIES), MATCH_PEAKS, device=device
                )
            )
            .sort(dim=-1)
            .values,
            "band_height": torch.rand(
                size, conditions, len(ENERGIES), MATCH_PEAKS, device=device
            ).half(),
        }
    if cli.reference_peaks:
        measured = torch.rand(size, count, conditions, device=device) < 0.2
        kept = MEASURED_SPECTRA * PREDICTED_EACH
        predicted_mz[measured, kept:] = 0.0
        heights[measured, kept:] = 0.0
        extra |= {
            "measured": measured,
            "measured_instrument": torch.randint(
                0,
                len(INSTRUMENTS),
                (size, count, conditions, REFERENCE_SPECTRA),
                device=device,
            ),
        }
    return extra | {
        "fingerprints": torch.randint(
            0, 256, (size, count, PACKED), device=device
        ).byte()
        & (torch.rand(size, count, PACKED, device=device) < 0.2).byte() * 255,
        "listed": torch.ones(size, count, dtype=torch.bool, device=device),
        "truth": torch.randint(0, count, (size,), device=device),
        "scalars": torch.rand(size, count, len(SCALARS), device=device),
        "priors": torch.rand(
            size, count, len(ABSENT_PRIORS) + EXTRA_WIDTH, device=device
        ),
        "predicted_mz": predicted_mz,
        "predicted_height": heights.half(),
        "slots": slots,
        "match_mz": match_mz,
        "match_height": match_height,
        "match_class": match_class,
        "drops": torch.rand(size, FAMILY_COUNT, device=device) < FAMILY_DROP,
        "peaks": torch.randn(size, ENCODER_TOKENS, ENCODER_WIDTH, device=device).half(),
        "peak_pad": torch.arange(ENCODER_TOKENS, device=device)
        >= torch.randint(20, ENCODER_TOKENS, (size, 1), device=device),
        "probabilities": probabilities,
        "raw_mz": 50 + 450 * torch.rand(size, RAW_PEAKS, device=device),
        "raw_height": torch.rand(size, RAW_PEAKS, device=device).half(),
        "raw_rank": (torch.arange(RAW_PEAKS, device=device) % 32)
        .expand(size, -1)
        .to(torch.int8),
        "raw_slot": raw_slot,
        "raw_class": torch.where(
            raw_slot >= 0,
            torch.randint(
                0,
                len(GLACIER_ADDUCTS) * len(INSTRUMENTS),
                raw_slot.shape,
                device=device,
            ),
            -1,
        ),
        "condition": torch.rand(size, CONDITION_FEATURES, device=device),
    }


def shapes_of(batches: list[dict]) -> dict:
    return {
        "list_widths": dict(
            sorted(Counter(int(batch["listed"].shape[1]) for batch in batches).items())
        ),
        "molecules": dict(
            sorted(Counter(int(batch["listed"].shape[0]) for batch in batches).items())
        ),
        "conditions": dict(
            sorted(Counter(int(batch["slots"].shape[1]) for batch in batches).items())
        ),
    }


def step(shared: dict, batch: dict) -> torch.Tensor:
    device = shared["device"]
    if shared["noise"] > 0:
        batch = shared["model"].with_noise(batch, shared["noise"])
    with torch.autocast(device.type, dtype=torch.bfloat16):
        loss = shared["runner"](shared["model"], batch, PEAK_DROP, False)
    shared["optimiser"].zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(shared["model"].parameters(), CLIP)
    shared["optimiser"].step()
    return loss.detach()


def time_step(shared: dict, batches: list[dict], warmup: int, steps: int) -> dict:
    device = shared["device"]
    sweep = len(batches) if shared["compiled"] else 0
    for place in range(max(warmup, sweep)):
        step(shared, batches[place % len(batches)])
    synchronize(device)
    begin = time.perf_counter()
    for place in range(steps):
        step(shared, batches[place % len(batches)])
    synchronize(device)
    seconds = (time.perf_counter() - begin) / steps
    pairs = float(np.mean([batch["listed"].numel() for batch in batches]))
    return {
        "distinct_batches": len(batches),
        "seconds_per_step": seconds,
        "steps_per_second": 1 / seconds,
        "pairs_per_second": pairs / seconds,
    }


def time_loader(source, steps: int) -> dict:
    iterator = iter(source)
    started = time.perf_counter()
    first = next(iterator)
    startup = time.perf_counter() - started
    sizes = [sum(value.numel() * value.element_size() for value in first.values())]
    started = time.perf_counter()
    for _ in range(steps - 1):
        sizes.append(
            sum(
                value.numel() * value.element_size()
                for value in next(iterator).values()
            )
        )
    seconds = (time.perf_counter() - started) / max(steps - 1, 1)
    return {
        "startup_seconds": startup,
        "seconds_per_batch": seconds,
        "batches_per_second": 1 / seconds,
        "megabytes_per_batch": float(np.mean(sizes)) / 2**20,
    }


def gpu_utilisation() -> float:
    found = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return float(found.stdout.split()[0])


def sample_utilisation(stop: threading.Event, values: list[float]) -> None:
    while not stop.wait(UTILISATION_PERIOD):
        values.append(gpu_utilisation())


def time_together(
    shared: dict, source, device: torch.device, warmup: int, steps: int
) -> dict:
    iterator = iter(source)
    waited = 0.0
    started = 0.0
    values: list[float] = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample_utilisation, args=(stop, values))
    for place in range(warmup + steps):
        if place == warmup:
            torch.cuda.synchronize()
            started = time.perf_counter()
            waited = 0.0
            sampler.start()
        before = time.perf_counter()
        batch = next(iterator)
        waited += time.perf_counter() - before
        step(
            shared,
            {
                name: value.to(device, non_blocking=True)
                for name, value in batch.items()
            },
        )
    torch.cuda.synchronize()
    total = time.perf_counter() - started
    stop.set()
    sampler.join()
    return {
        "steps_per_second": steps / total,
        "wait_share": waited / total,
        "seconds_per_step": total / steps,
        "gpu_utilisation_percent": float(np.mean(values)) if values else None,
    }


def traced(shared: dict, batches: list[dict], path: Path) -> None:
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True
    ) as session:
        for place in range(3):
            step(shared, batches[place % len(batches)])
        torch.cuda.synchronize()
    session.export_chrome_trace(str(path))
    print(session.key_averages().table(sort_by="cuda_time_total", row_limit=15))


if __name__ == "__main__":
    CliApp.run(ProfileCLI)
