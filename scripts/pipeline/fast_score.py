import gc
import json
import os
import resource
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.batches import TOKEN_BUDGET
from enveda_casmi.crossencoder.store import DEPTH_LISTED, GUESSES, MOLECULES
from enveda_casmi.evaluation.metrics import SEPARATOR, validate_submission
from enveda_casmi.inference.generation import FALLBACK_SMILES
from enveda_casmi.inference.test_network import build_molecular_graph, network_lists
from enveda_casmi.kaggle import discover_data_root
from scripts.pipeline.predict_ranker import (
    checkpoint_options,
    networked,
    ranker_lists,
    write_scored,
)


def _score_worker_proc(
    gpu_idx: int,
    worker_count: int,
    works: list[str],
    checkpoints: list[list[str]],
    depth: int | None,
    tokens: int,
    member_temperature: float | None,
    attention_temperature: float,
    amp_dtype: str,
    threads: int,
    out_dir: str,
) -> None:
    if worker_count > 1:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible:
            devs = [x.strip() for x in visible.split(",") if x.strip()]
            if len(devs) > gpu_idx:
                os.environ["CUDA_VISIBLE_DEVICES"] = devs[gpu_idx]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(threads)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for u in range(gpu_idx, len(works), worker_count):
        ckpts = tuple(Path(p) for p in checkpoints[u])
        opts = checkpoint_options(ckpts[0])
        eff_depth = depth or opts.get("depth", DEPTH_LISTED)
        whole_u: dict = {}
        ranked_u = ranker_lists(
            Path(works[u]),
            ckpts,
            opts,
            eff_depth,
            tokens,
            dev,
            False,
            whole_u,
            member_temperature,
            attention_temperature,
            amp_dtype,
        )
        torch.save(
            {"ranked": ranked_u, "whole": whole_u},
            Path(out_dir) / f"score-unit-{u}.pt",
        )
        del ranked_u, whole_u
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def _merge_whole(
    names: list[str],
    whole_units: list[dict[str, tuple[list, list, np.ndarray, float]]],
    merge: str,
    rrf_k: float,
) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    n_units = len(whole_units)
    for name in names:
        totals: dict[str, float] = {}
        shown: dict[str, str] = {}
        for unit in whole_units:
            keys, smiles, scores, total = unit.get(name, ([], [], np.zeros(0, np.float32), 0.0))
            if not len(scores):
                continue
            sc = np.asarray(scores, np.float64)
            if merge == "prob":
                vals = np.exp(sc - total) / n_units
            else:
                vals = 1.0 / (rrf_k + np.arange(1, len(sc) + 1))
            for k, smi, val in zip(keys, smiles, vals, strict=True):
                key = k if k is not None else f"smiles:{smi}"
                totals[key] = totals.get(key, 0.0) + float(val)
                shown.setdefault(key, smi)
        if not totals:
            continue
        k_list = list(totals)
        v_arr = np.array([totals[k] for k in k_list])
        order = np.argsort(-v_arr, kind="stable")[:GUESSES]
        found[name] = [shown[k_list[i]] for i in order]
    return found


class FastScoreCLI(CLISettings):
    model_config = describe(
        "Multi-unit Ranker scoring, shared test_network, and in-memory unit merge"
    )

    works: tuple[Path, ...] = Field(description="Work directories per unit")
    checkpoints: tuple[tuple[Path, ...], ...] = Field(
        description="Per-unit list of ranker checkpoints (JSON list of lists)"
    )
    output: Path = Field(description="Submission CSV to write")
    data_root: Path | None = Field(default=None, description="Directory of test.parquet")
    scored_dir: Path | None = Field(default=None, description="Optional dir for scored-{u}.parquet")
    depth: int | None = Field(default=None, description="Candidate depth override")
    tokens: int = Field(default=TOKEN_BUDGET, description="Padded stream tokens a batch")
    merge: Literal["prob", "rrf"] = Field(default="rrf", description="Merge rule")
    rrf_k: float = Field(default=1.0, ge=0.0, description="RRF k")
    amp_dtype: str = Field(default="auto", description="Ranker autocast: auto, bf16, fp16, fp32")
    member_temperature: float | None = Field(default=None, description="Softmax member temperature")
    attention_temperature: float = Field(default=1.0, description="Attention temperature")
    network: bool = Field(default=True, description="Run test-set molecular networking")
    threads: int = Field(default=4, description="Torch threads")

    def cli_cmd(self) -> None:
        t0 = time.perf_counter()
        torch.set_float32_matmul_precision("high")
        torch.set_num_threads(self.threads)
        data_root = self.data_root or discover_data_root()
        n_units = len(self.works)
        if not n_units:
            raise ValueError("works must not be empty")
        if len(self.checkpoints) != n_units:
            raise ValueError("works and checkpoints length mismatch")

        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        worker_count = min(max(n_gpus, 1), n_units)

        unit_ranked: list[dict | None] = [None] * n_units
        unit_whole: list[dict | None] = [None] * n_units

        t_s0 = time.perf_counter()
        if worker_count > 1:
            works_str = [str(w.resolve()) for w in self.works]
            ckpts_str = [[str(p.resolve()) for p in cs] for cs in self.checkpoints]
            with tempfile.TemporaryDirectory(prefix="fast_score_") as tmp_dir:
                ctx = get_context("spawn")
                procs = [
                    ctx.Process(
                        target=_score_worker_proc,
                        args=(
                            gpu_idx,
                            worker_count,
                            works_str,
                            ckpts_str,
                            self.depth,
                            self.tokens,
                            self.member_temperature,
                            self.attention_temperature,
                            self.amp_dtype,
                            self.threads,
                            tmp_dir,
                        ),
                    )
                    for gpu_idx in range(worker_count)
                ]
                for p in procs:
                    p.start()
                for p in procs:
                    p.join()
                    if p.exitcode != 0:
                        raise RuntimeError(f"fast_score worker exited with {p.exitcode}")
                for u in range(n_units):
                    payload = torch.load(
                        Path(tmp_dir) / f"score-unit-{u}.pt", weights_only=False
                    )
                    unit_ranked[u] = payload["ranked"]
                    unit_whole[u] = payload["whole"]
        else:
            dev = torch.device("cuda:0" if n_gpus else "cpu")
            for u in range(n_units):
                ckpts = self.checkpoints[u]
                opts = checkpoint_options(ckpts[0])
                eff_depth = self.depth or opts.get("depth", DEPTH_LISTED)
                whole_u: dict = {}
                unit_ranked[u] = ranker_lists(
                    self.works[u],
                    ckpts,
                    opts,
                    eff_depth,
                    self.tokens,
                    dev,
                    False,
                    whole_u,
                    self.member_temperature,
                    self.attention_temperature,
                    self.amp_dtype,
                )
                unit_whole[u] = whole_u
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        score_s = time.perf_counter() - t_s0

        net_dev = torch.device("cuda:0" if n_gpus else "cpu")
        t_g0 = time.perf_counter()
        shared_graph = build_molecular_graph(self.works[0], net_dev) if self.network else None
        graph_s = time.perf_counter() - t_g0

        t_n0 = time.perf_counter()
        names = pl.read_parquet(self.works[0] / MOLECULES)["molecule_id"].to_list()
        final_units: list[dict[str, tuple[list, list, np.ndarray, float]]] = []
        found_single: dict[str, list[str]] | None = None
        for u in range(n_units):
            ranked_u = unit_ranked[u]
            whole_u = unit_whole[u]
            if self.network:
                updated: dict = {}
                found_u = network_lists(
                    self.works[u], ranked_u, net_dev, updated, graph=shared_graph
                )
                whole_u = networked(whole_u, updated)
            else:
                found_u = {name: item.smiles for name, item in ranked_u.items()}
            if u == 0:
                found_single = found_u
            final_units.append(whole_u)
            if self.scored_dir is not None:
                self.scored_dir.mkdir(parents=True, exist_ok=True)
                write_scored(self.works[u], whole_u, self.scored_dir / f"scored-{u}.parquet")
        net_s = time.perf_counter() - t_n0

        t_m0 = time.perf_counter()
        if n_units == 1:
            found = found_single or {}
        else:
            found = _merge_whole(names, final_units, self.merge, self.rrf_k)
        submission = pl.DataFrame(
            [
                (name, SEPARATOR.join(found.get(name) or [FALLBACK_SMILES]))
                for name in names
            ],
            schema=["molecule_id", "smiles"],
            orient="row",
        )
        validate_submission(submission, pl.read_csv(data_root / "sample_submission.csv"))
        self.output.parent.mkdir(parents=True, exist_ok=True)
        submission.write_csv(self.output)
        merge_s = time.perf_counter() - t_m0

        timings = {
            "units": n_units,
            "gpus": n_gpus,
            "amp_dtype": self.amp_dtype,
            "graph_s": round(graph_s, 2),
            "score_s": round(score_s, 2),
            "network_s": round(net_s, 2),
            "merge_s": round(merge_s, 2),
            "total": round(time.perf_counter() - t0, 2),
            "peak_rss_gib": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2
            ),
        }
        print(json.dumps(timings), flush=True)


if __name__ == "__main__":
    CliApp.run(FastScoreCLI)
