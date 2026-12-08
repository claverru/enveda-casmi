import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.batches import TOKEN_BUDGET, ListBatches, evaluation_plan
from enveda_casmi.crossencoder.store import BIT_EMBEDDING, WORLDS, pack_directory
from enveda_casmi.crossencoder.training import RankerModule, loader

RUNS = Path("outputs/experiments/one-model-ranker")
ROOTS = (
    RUNS / "fold0-definitive-v2/holdout",
    *(RUNS / f"fold{fold}-definitive/holdout" for fold in range(1, 5)),
)
CHECKPOINTS = Path("outputs/kaggle")
PACK = "definitive"
CLASS_WORLDS = (1, 0, 2)
SHARED = (
    "read_fold",
    "unit",
    "root",
    "pack",
    "compile",
    "steps",
    "steps_per_epoch",
    "shares",
)


def checkpoint(inner: int, unit: int) -> Path:
    return CHECKPOINTS / f"ranker-wt-full-blind-inner{inner}-units/unit{unit}.ckpt"


def chosen_worlds(cache, members: np.ndarray) -> np.ndarray:
    chosen = np.full(len(members), -1, np.int64)
    for world in CLASS_WORLDS:
        lists = cache.lists[world]
        eligible = set(cache.eligible(world, members).tolist())
        for place, molecule in enumerate(members.tolist()):
            if chosen[place] >= 0 or molecule not in eligible:
                continue
            span = lists.span(molecule)
            if lists.truth[span].any():
                chosen[place] = world
    return chosen


class ScoreOOFCLI(CLISettings):
    model_config = describe(
        "Scores every outer-fold hold-out molecule strictly out of fold with S98's 25 "
        "inner-fold rankers (inner i, unit f scores fold f's inner fold i), forward only "
        "in bf16, on the molecule's chosen class list (class 2, else 1, else 3, where the "
        "truth is listed); writes f{f}-i{i}.parquet (molecule, world, sid, truth, score) "
        "and timing.json"
    )

    output: Path = Field(description="Directory for the score parquets")
    folds: tuple[int, ...] = Field(default=(0, 1, 2, 3, 4), description="Outer folds")
    inners: tuple[int, ...] = Field(default=(0, 1, 2, 3, 4), description="Inner folds")
    limit: int | None = Field(
        default=None, description="Molecules per block (profiling only)"
    )
    tokens: int = Field(
        default=TOKEN_BUDGET, description="Padded stream tokens a batch"
    )
    workers: int = Field(default=8, description="Loader processes")

    def cli_cmd(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda")
        timing = {}
        reference = torch.load(
            checkpoint(0, 0), map_location="cpu", weights_only=False
        )["hyper_parameters"]["options"]
        for fold in self.folds:
            root = ROOTS[fold]
            module = None
            for inner in self.inners:
                path = checkpoint(inner, fold)
                saved = torch.load(path, map_location="cpu", weights_only=False)
                options = saved["hyper_parameters"]["options"]
                assert options["read_fold"] == inner, (path, options["read_fold"])
                assert options["unit"] == fold, (path, options["unit"])
                assert {k: v for k, v in options.items() if k not in SHARED} == {
                    k: v for k, v in reference.items() if k not in SHARED
                }, path
                with np.load(pack_directory(root, PACK) / BIT_EMBEDDING) as table:
                    assert torch.equal(
                        torch.from_numpy(table["weight"]),
                        saved["state_dict"]["model.bit_table"],
                    ), f"{path} bit table differs from fold {fold}'s pack"
                options = options | {
                    "root": str(root),
                    "pack": str(pack_directory(root, PACK)),
                    "compile": False,
                }
                if module is None:
                    module = RankerModule.load_from_checkpoint(
                        path, map_location="cpu", options=options
                    )
                    module.setup("test")
                    module.to(device).eval()
                    cache = module.cache
                else:
                    module.model.load_state_dict(
                        {
                            k.removeprefix("model."): v
                            for k, v in saved["state_dict"].items()
                        },
                        strict=True,
                    )
                held = np.intersect1d(cache.split("heldout"), cache.fold(inner))
                if self.limit is not None:
                    held = held[: self.limit]
                worlds = chosen_worlds(cache, held)
                start = time.perf_counter()
                parts = []
                for world in range(len(WORLDS)):
                    present = held[worlds == world]
                    if not len(present):
                        continue
                    lists = cache.lists[world]
                    plan, kinds = evaluation_plan(cache, present, world, self.tokens)
                    dataset = ListBatches(
                        cache, plan, kinds, 0, False, True, False, 0.0, 0.0, 0.0
                    )
                    for batch in tqdm(
                        loader(dataset, self.workers),
                        total=len(plan),
                        desc=f"f{fold} i{inner} {WORLDS[world]}",
                    ):
                        batch = {
                            name: value.to(device) for name, value in batch.items()
                        }
                        with (
                            torch.inference_mode(),
                            torch.autocast("cuda", dtype=torch.bfloat16),
                        ):
                            scores = module.model(batch).float().cpu().numpy()
                        for place, item in enumerate(batch["molecules"].cpu().numpy()):
                            span = lists.span(int(item))
                            size = span.stop - span.start
                            parts.append(
                                pl.DataFrame(
                                    {
                                        "molecule": np.full(size, item, np.int32),
                                        "world": np.full(size, world, np.int8),
                                        "sid": lists.sids[span],
                                        "truth": lists.truth[span],
                                        "score": scores[place, :size],
                                    }
                                )
                            )
                frame = pl.concat(parts)
                seconds = time.perf_counter() - start
                name = f"f{fold}-i{inner}"
                if self.limit is None:
                    frame.write_parquet(self.output / f"{name}.parquet")
                timing[name] = {
                    "molecules": len(held),
                    "scored": int(frame["molecule"].n_unique()),
                    "unlisted": int((worlds < 0).sum()),
                    "rows": frame.height,
                    "seconds": round(seconds, 1),
                    "non_finite": int((~frame["score"].is_finite()).sum()),
                }
                print(json.dumps({name: timing[name]}), flush=True)
                if self.limit is not None:
                    frame.write_parquet(self.output / f"{name}-limit.parquet")
            del module
            torch.cuda.empty_cache()
        (self.output / f"timing-{'-'.join(map(str, self.folds))}.json").write_text(
            json.dumps(timing, indent=2) + "\n"
        )


if __name__ == "__main__":
    CliApp.run(ScoreOOFCLI)
