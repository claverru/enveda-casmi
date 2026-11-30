import json
import time
from pathlib import Path
from typing import ClassVar

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

import enveda_casmi.glacier.model as glacier_model
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.store import ENERGIES, GLACIER_ADDUCTS, INSTRUMENTS
from enveda_casmi.glacier.training import load_finetuned, predict_conditioned


class ProfileCLI(CLISettings):
    model_config = describe(
        "Times GLACIER prediction the way the ranker store calls it (each structure at the "
        "store's 20 and 40 eV for one adduct x instrument class, rows ordered by structure) "
        "on --pairs random class-2 list candidates of a ranker set, for each --variants entry "
        "(batch, workers, tf32, bf16 slot decoder): wall rate, agreement with the first run, the main loop's wait on the loader and the "
        "GPU predict time (synchronised). Writes profile.json to --output"
    )

    released: Path = Field(description="Released GLACIER best.ckpt")
    checkpoint: Path | None = Field(default=None, description="Fine-tuned checkpoint")
    root: Path = Field(description="Ranker set with structures.parquet")
    pack: str = Field(default="roles", description="Joint pack name")
    pairs: int = Field(default=20000, description="Structure x condition pairs")
    variants: list[tuple[int, int, bool, bool]] = Field(
        default=[(256, 8, False, False)],
        description="(batch, workers, tf32, bf16 slot decoder) runs; the first is the reference",
    )
    sections: bool = Field(
        default=False,
        description="Time predict and its GPU sections (device-wide syncs; serialises streams)",
    )
    trace: bool = Field(
        default=False,
        description="After the variants, run the first variant once more under the "
        "PyTorch profiler: CUDA kernel time, kernel launches, copies and syncs, top ops",
    )
    compile: list[str] = Field(
        default=[],
        description="Model submodules to wrap in torch.compile(dynamic=True) before the runs",
    )
    save: Path | None = Field(
        default=None, description="npz to save the first variant's predictions to"
    )
    seed: int = Field(default=0, description="Sampling seed")
    output: Path = Field(description="Directory to write")

    def cli_cmd(self) -> None:
        run(self)


class Timed:
    wait = 0.0
    predict = 0.0
    sections: ClassVar[dict] = {}


def timed_section(name, original):
    def section(*args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        found = original(*args, **kwargs)
        torch.cuda.synchronize()
        Timed.sections[name] = (
            Timed.sections.get(name, 0.0) + time.perf_counter() - start
        )
        return found

    return section


def timed_loader(base):
    class Loader(base):
        def __iter__(self):
            iterator = super().__iter__()
            while True:
                start = time.perf_counter()
                try:
                    item = next(iterator)
                except StopIteration:
                    return
                Timed.wait += time.perf_counter() - start
                yield item

    return Loader


def timed_predict(original):
    def predict(self, batch, *args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        found = original(self, batch, *args, **kwargs)
        Timed.predict += time.perf_counter() - start
        return found

    return predict


def fp32_decoder(self, tokens, nodes, padding) -> torch.Tensor:
    slots = self.slots.unsqueeze(0).expand(nodes.shape[0], -1, -1)
    memory = torch.cat([tokens, nodes], dim=1)
    with torch.autocast("cuda", enabled=False):
        for layer in self.decoder_layers:
            slots = layer(tgt=slots, memory=memory, memory_key_padding_mask=padding)
    return slots.float()


def binned(mzs: np.ndarray, heights: np.ndarray) -> dict:
    found = {}
    for mz, height in zip(np.round(mzs, 2), heights, strict=True):
        if height > 0:
            found[mz] = found.get(mz, 0.0) + float(height)
    return found


def agreement(reference: tuple, other: tuple) -> dict:
    same = np.all(
        np.isclose(reference[0], other[0], atol=1e-3)
        & np.isclose(reference[1], other[1], atol=1e-3),
        axis=1,
    )
    cosines = []
    for row in range(len(same)):
        left = binned(reference[0][row], reference[1][row])
        right = binned(other[0][row], other[1][row])
        dot = sum(value * right.get(key, 0.0) for key, value in left.items())
        norm = np.sqrt(
            sum(item * item for item in left.values())
            * sum(item * item for item in right.values())
        )
        cosines.append(dot / norm if norm > 0 else 1.0)
    cosines = np.array(cosines)
    return {
        "same_share": round(float(same.mean()), 4),
        "cosine_mean": round(float(cosines.mean()), 4),
        "cosine_p01": round(float(np.quantile(cosines, 0.01)), 4),
    }


def run(cli: ProfileCLI) -> None:
    device = torch.device("cuda")
    model = load_finetuned(cli.checkpoint, cli.released, device)
    torch.fx.experimental._config.use_duck_shape = False
    for name in cli.compile:
        setattr(model, name, torch.compile(getattr(model, name), dynamic=True))
    rng = np.random.default_rng(cli.seed)
    sids = (
        pl.read_parquet(
            cli.root / "packs" / cli.pack / "candidates-class2.parquet",
            columns=["sid"],
        )["sid"]
        .unique()
        .sort()
    )
    sids = sids.gather(rng.choice(len(sids), cli.pairs // 2, replace=False))
    chosen = (
        pl.read_parquet(cli.root / "structures.parquet", columns=["sid", "smiles"])
        .join(pl.DataFrame({"sid": sids}), on="sid")["smiles"]
        .to_list()
    )
    classes = [
        (adduct, instrument)
        for adduct in GLACIER_ADDUCTS[:2]
        for instrument in INSTRUMENTS
    ]
    jobs = [(text, *rng.permutation(classes)[0]) for text in chosen for _ in range(2)]
    smiles = [text for text, _, _ in jobs for _ in ENERGIES]
    energies = [energy for _ in jobs for energy in ENERGIES]
    adducts = [adduct for _, adduct, _ in jobs for _ in ENERGIES]
    instruments = [instrument for _, _, instrument in jobs for _ in ENERGIES]
    torch.utils.data.DataLoader = timed_loader(torch.utils.data.DataLoader)
    if cli.sections:
        glacier_model.Glacier.predict = timed_predict(glacier_model.Glacier.predict)
        for name in ("breakpoints", "intensities"):
            setattr(
                glacier_model.Glacier,
                name,
                timed_section(name, getattr(glacier_model.Glacier, name)),
            )
        glacier_model.patterns = timed_section("patterns", glacier_model.patterns)
    results = []
    exact = glacier_model.SlotDecoder.forward
    reference = None
    for batch, workers, tf32, bf16 in cli.variants:
        glacier_model.SlotDecoder.forward = exact if bf16 else fp32_decoder
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        Timed.wait = Timed.predict = 0.0
        Timed.sections = {}
        start = time.perf_counter()
        mzs, heights = predict_conditioned(
            model,
            smiles,
            energies,
            adducts,
            instruments,
            batch,
            device,
            workers=workers,
        )
        wall = time.perf_counter() - start
        line = {
            "batch": batch,
            "workers": workers,
            "tf32": tf32,
            "bf16_decoder": bf16,
            "items": len(smiles),
            "wall_s": round(wall, 1),
            "items_per_s": round(len(smiles) / wall),
            "loader_wait_s": round(Timed.wait, 1),
            "gpu_predict_s": round(Timed.predict, 1),
            "sections_s": {
                name: round(value, 2) for name, value in Timed.sections.items()
            },
        }
        if reference is None:
            reference = (mzs, heights)
            if cli.save is not None:
                np.savez(cli.save, mzs=mzs, heights=heights)
        else:
            line |= agreement(reference, (mzs, heights))
        print(json.dumps(line), flush=True)
        results.append(line)
    cli.output.mkdir(parents=True, exist_ok=True)
    (cli.output / "profile.json").write_text(json.dumps(results, indent=2))
    if cli.trace:
        batch, workers, tf32, bf16 = cli.variants[0]
        glacier_model.SlotDecoder.forward = exact if bf16 else fp32_decoder
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        start = time.perf_counter()
        with torch.profiler.profile(activities=activities) as profiler:
            predict_conditioned(
                model,
                smiles,
                energies,
                adducts,
                instruments,
                batch,
                device,
                workers=workers,
            )
        wall = time.perf_counter() - start
        events = profiler.key_averages()
        table = events.table(sort_by="self_cuda_time_total", row_limit=30)
        (cli.output / "trace.txt").write_text(table)
        counts = {
            item.key: item.count
            for item in events
            if item.key
            in (
                "cudaLaunchKernel",
                "cudaMemcpyAsync",
                "cudaStreamSynchronize",
                "cudaDeviceSynchronize",
                "cudaLaunchKernelExC",
            )
        }
        print(
            json.dumps({"trace_wall_s": round(wall, 1), "counts": counts}), flush=True
        )
        print(table, flush=True)


if __name__ == "__main__":
    CliApp.run(ProfileCLI)
