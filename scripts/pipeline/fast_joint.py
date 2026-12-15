import fcntl
import json
import os
import tempfile
import time
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.extra import (
    EXTRA_EMBEDDINGS,
    EXTRA_FORMULAS,
    EXTRA_OWNERS,
    EXTRA_STRUCTURES,
    ExtraBank,
    check_extra,
)
from enveda_casmi.crossencoder.lists import spectral_frame
from enveda_casmi.crossencoder.queries import (
    CHECKPOINT,
    MIST_BATCH,
    MOLECULE_BATCH,
    bit_embedding,
    joint_config,
)
from enveda_casmi.crossencoder.stages import formula_hash
from enveda_casmi.crossencoder.store import (
    BIT_EMBEDDING,
    GUESSES,
    PACKS,
    PROBABILITIES,
    TOP_FORMULAS,
    novo_file,
    spectral_file,
)
from enveda_casmi.data.dataset import (
    MAX_SPECTRA,
    batch_to,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_arrays, spectrum_features
from enveda_casmi.inference.generation import graph_pool, rank_by_count
from enveda_casmi.kaggle import discover_data_root
from enveda_casmi.modular.fingerprints import blended_mist_fingerprints, group_spectra
from enveda_casmi.modular.formulas import FORMULA_TOP
from enveda_casmi.modular.joint import (
    MEMORY_EMBEDDINGS,
    MEMORY_OWNERS,
    REBUILT_BUFFERS,
    JointModel,
)
from enveda_casmi.modular.structures import sample_structures
from enveda_casmi.provenance import MANIFEST, sha256_file
from enveda_casmi.training.runs import compile_denoiser, configure_compiler

UNKNOWN_STRUCTURE = -2


def _swap_joint_weights(joint: JointModel, checkpoint_path: Path, verify_sha: bool, folder: Path) -> None:
    if verify_sha:
        built_from = json.loads((folder / MANIFEST).read_text())["checkpoint_sha256"]
        if sha256_file(checkpoint_path) != built_from:
            raise ValueError(f"{folder} holds the bank memory of another checkpoint")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    retrieval_only = bool(saved.get("retrieval_only", False))
    if retrieval_only:
        raise ValueError(f"{checkpoint_path} is retrieval-only and has no decoder")
    state = {
        name.removeprefix("joint."): value
        for name, value in saved["state_dict"].items()
    }
    loaded = joint.load_state_dict(state, strict=False)
    missing = [
        name
        for name in loaded.missing_keys
        if not name.endswith(REBUILT_BUFFERS)
    ]
    if missing or loaded.unexpected_keys:
        raise ValueError(f"weights differ: {missing[:5]} {loaded.unexpected_keys[:5]}")


def _load_memory_direct(joint: JointModel, folder: Path, device: torch.device) -> None:
    memory = joint.model.encoder.memory
    memory.embeddings = torch.empty(0, dtype=torch.float16, device=device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    memory.embeddings = torch.from_numpy(np.load(folder / MEMORY_EMBEDDINGS)).to(device)
    memory.owners.copy_(torch.from_numpy(np.load(folder / MEMORY_OWNERS)))


def _load_extra_bank(
    extra_dir: Path, joint_dir: Path, memory, device: torch.device
) -> ExtraBank:
    check_extra(extra_dir, joint_dir, len(memory.formulas))
    extra = torch.from_numpy(np.load(extra_dir / EXTRA_FORMULAS).astype(np.int16))
    table = pl.read_parquet(
        extra_dir / EXTRA_STRUCTURES, columns=["structure", "metric_key"]
    )
    return ExtraBank(
        torch.from_numpy(np.load(extra_dir / EXTRA_EMBEDDINGS)).to(device),
        torch.from_numpy(np.load(extra_dir / EXTRA_OWNERS).astype(np.int64)).to(device),
        torch.cat([memory.formulas, extra.to(memory.formulas.device)]),
        dict(
            zip(
                table["structure"].to_list(),
                table["metric_key"].to_list(),
                strict=True,
            )
        ),
    )


@contextmanager
def _io_lock(out_dir: str, name: str, enabled: bool):
    if not enabled:
        yield
        return
    with (Path(out_dir) / name).open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _worker(
    part: int,
    parts: int,
    joint_dirs: list[str],
    extra_dirs: list[str],
    data_root: str,
    samples: int,
    tight_chunks: bool,
    graph_workers: int,
    verify_sha: bool,
    out_dir: str,
) -> None:
    if parts > 1:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible:
            devs = [x.strip() for x in visible.split(",") if x.strip()]
            if len(devs) > part:
                os.environ["CUDA_VISIBLE_DEVICES"] = devs[part]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(part)
    graph_workers = max(1, graph_workers)
    graph_pool(graph_workers)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/casmi-inductor-cache")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    joint_paths = [Path(p) for p in joint_dirs]
    extra_paths = [Path(p) for p in extra_dirs]
    base_config = joint_config(joint_paths[0])

    spectra = spectrum_features(
        pl.read_parquet(Path(data_root) / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS])
    )
    arrays = spectrum_arrays(spectra, base_config.spectra)
    all_groups = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position").head(MAX_SPECTRA), pl.col("neutral_mass").median())
        .with_row_index("group")
    )
    if parts == 1:
        my_groups = all_groups
    else:
        my_groups = all_groups.filter(pl.col("group") % parts == part)
    my_slices = list(my_groups.iter_slices(MOLECULE_BATCH)) if my_groups.height else []
    my_indices = my_groups["group"].to_numpy()

    with _io_lock(out_dir, "mem-lock-init", parts > 1):
        joint = JointModel.load(joint_paths[0] / CHECKPOINT, base_config, False)
    if joint.retrieval_only:
        raise ValueError("retrieval-only export has no decoder")
    joint.model.encoder.memory.embeddings = torch.empty(0, dtype=torch.float16)
    joint.to(device).eval()
    compile_denoiser(joint.model)
    configure_compiler()

    worker_timings = {}
    for unit_idx, (jdir, edir) in enumerate(zip(joint_paths, extra_paths, strict=True)):
        u_start = time.perf_counter()
        with _io_lock(out_dir, f"mem-lock-{unit_idx}", parts > 1):
            if unit_idx > 0:
                _swap_joint_weights(joint, jdir / CHECKPOINT, verify_sha, jdir)
            elif verify_sha:
                built_from = json.loads((jdir / MANIFEST).read_text())["checkpoint_sha256"]
                if sha256_file(jdir / CHECKPOINT) != built_from:
                    raise ValueError(f"{jdir} holds the bank memory of another checkpoint")
            _load_memory_direct(joint, jdir, device)
        t_mem = time.perf_counter() - u_start

        t_enc0 = time.perf_counter()
        if not my_groups.height:
            part_out = Path(out_dir) / f"part-{unit_idx}-{part}.pt"
            torch.save(
                {
                    "indices": my_indices,
                    "molecule_ids": [],
                    "probabilities": np.zeros((0, base_config.fingerprint.bits), np.float16),
                    "top_formulas": np.zeros(0, np.int64),
                    "spectral_ids": [],
                    "spectral_scores": [],
                    "novo_smiles": [],
                    "novo_counts": [],
                    "samples": [],
                    "novo_parsed": {},
                    "bit_embedding": bit_embedding(joint) if part == 0 else None,
                },
                part_out,
            )
            continue

        lists, bits, queries, query_owners = [], [], [], []
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
            local_start = 0
            for part_df in my_slices:
                positions = part_df["position"].to_list()
                indices = np.concatenate(positions)
                raw = spectrum_tensors(arrays, indices, indices)
                filtered_counts = (raw["mzs"] > 0).sum(dim=1).numpy()
                batch = batch_to(raw, device)
                owners = np.repeat(np.arange(len(positions)), [len(item) for item in positions])
                batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
                batch |= token_layout(filtered_counts, owners, len(positions))
                batch["spectrum_structures"] = torch.full((len(indices),), UNKNOWN_STRUCTURE, device=device)
                outputs, found_queries = joint.formula(batch, return_queries=True)
                queries.append(found_queries)
                query_owners.append(batch["spectrum_molecule"] + local_start)
                masses = torch.tensor(part_df["neutral_mass"].to_numpy(), dtype=torch.float64, device=device)
                lists.extend(outputs.formula.lists(masses, outputs.votes, FORMULA_TOP))
                bits.append(outputs.bits.float())
                local_start += len(positions)

        molecule_spectra = group_spectra(arrays, my_groups["position"])
        encoder_bits = torch.cat(bits)
        probabilities, _ = blended_mist_fingerprints(
            joint.fingerprint,
            molecule_spectra,
            lists,
            encoder_bits,
            MIST_BATCH,
            device,
        )
        t_enc = time.perf_counter() - t_enc0

        t_spec0 = time.perf_counter()
        q_all = torch.cat(queries)
        qo_all = torch.cat(query_owners)
        m_all = my_groups["neutral_mass"].to_numpy().astype(np.float64)
        ids_list = my_groups["molecule_id"].to_list()
        structures_arr = np.full(len(ids_list), -1, dtype=np.int64)
        tolerance = base_config.generation.mass_tolerance_ppm
        memory = joint.model.encoder.memory
        spec_df = spectral_frame(memory, tolerance, q_all, qo_all, m_all, ids_list, structures_arr, None)
        extra_bank = _load_extra_bank(edir, jdir, memory, device)
        spec_df = extra_bank.merged(
            spec_df, tolerance, q_all, qo_all, m_all, structures_arr, [None] * len(m_all), False
        )
        del extra_bank, q_all, qo_all
        t_spec = time.perf_counter() - t_spec0

        memory.embeddings = torch.empty(0, dtype=torch.float16, device=device)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if joint.fragments is not None:
            raise ValueError("fast_joint does not support fragment-state joints")
        t_samp0 = time.perf_counter()
        torch.manual_seed(base_config.seed)
        random = np.random.default_rng(base_config.seed)
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
            results = sample_structures(
                joint.model,
                joint.tokens(probabilities, None),
                lists,
                samples,
                base_config,
                random,
                packed_descriptors=True,
                tight_chunks=tight_chunks,
                workers=graph_workers,
            )
        t_samp = time.perf_counter() - t_samp0

        ranked = [rank_by_count(item.candidates, GUESSES) for item in results]
        novo_parsed = {
            c.smiles: (c.key, c.bits[0], c.bits[1])
            for part_c in ranked
            for c in part_c
            if c.bits is not None
        }
        top_form = np.array(
            [formula_hash(item.formulas[0]) if len(item.formulas) else 0 for item in lists],
            dtype=np.int64,
        )
        part_out = Path(out_dir) / f"part-{unit_idx}-{part}.pt"
        torch.save(
            {
                "indices": my_indices,
                "molecule_ids": ids_list,
                "probabilities": probabilities.float().cpu().numpy().astype(np.float16),
                "top_formulas": top_form,
                "spectral_ids": spec_df["spectral_ids"].to_list(),
                "spectral_scores": spec_df["spectral_scores"].to_list(),
                "novo_smiles": [[c.smiles for c in part_c] for part_c in ranked],
                "novo_counts": [[c.count for c in part_c] for part_c in ranked],
                "samples": [item.samples for item in results],
                "novo_parsed": novo_parsed,
                "bit_embedding": bit_embedding(joint) if part == 0 else None,
            },
            part_out,
        )
        worker_timings[f"unit{unit_idx}"] = {
            "memory": round(t_mem, 2),
            "encode": round(t_enc, 2),
            "spectral": round(t_spec, 2),
            "samples": round(t_samp, 2),
            "total": round(time.perf_counter() - u_start, 2),
        }
    (Path(out_dir) / f"timings-part-{part}.json").write_text(json.dumps(worker_timings, indent=2))


class FastJointCLI(CLISettings):
    model_config = describe("Persistent multi-unit joint de novo + merged encode")

    joints: tuple[Path, ...] = Field(description="Joint directories per unit")
    extras: tuple[Path, ...] = Field(description="Bank-extra directories per unit")
    works: tuple[Path, ...] = Field(description="Output work directories per unit")
    data_root: Path | None = Field(default=None, description="Directory of test.parquet")
    samples: int = Field(default=64, description="Decoder samples per molecule")
    tight_chunks: bool = Field(default=False, description="Tight atom padding chunks")
    graph_workers: int = Field(default=2, description="GraphReader fork workers per GPU")
    verify_sha: bool = Field(default=False, description="Verify checkpoint sha256")
    parts: int | None = Field(default=None, description="Override GPU worker count")

    def cli_cmd(self) -> None:
        t0 = time.perf_counter()
        if not self.joints:
            raise ValueError("joints must not be empty")
        if not (len(self.joints) == len(self.extras) == len(self.works)):
            raise ValueError("joints, extras, and works must have equal length")
        data_root = self.data_root or discover_data_root()
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        parts = self.parts if self.parts is not None else max(n_gpus, 1)
        if parts < 1:
            raise ValueError("parts must be >= 1")
        if n_gpus > 0 and parts > n_gpus:
            raise ValueError(f"parts={parts} exceeds available GPUs={n_gpus}")
        with tempfile.TemporaryDirectory(prefix="fast_joint_") as tmp_dir:
            if parts == 1:
                _worker(
                    0,
                    1,
                    [str(p.resolve()) for p in self.joints],
                    [str(p.resolve()) for p in self.extras],
                    str(data_root.resolve()),
                    self.samples,
                    self.tight_chunks,
                    self.graph_workers,
                    self.verify_sha,
                    tmp_dir,
                )
            else:
                ctx = get_context("spawn")
                procs = [
                    ctx.Process(
                        target=_worker,
                        args=(
                            part,
                            parts,
                            [str(p.resolve()) for p in self.joints],
                            [str(p.resolve()) for p in self.extras],
                            str(data_root.resolve()),
                            self.samples,
                            self.tight_chunks,
                            self.graph_workers,
                            self.verify_sha,
                            tmp_dir,
                        ),
                    )
                    for part in range(parts)
                ]
                for p in procs:
                    p.start()
                for p in procs:
                    p.join()
                    if p.exitcode != 0:
                        raise RuntimeError(f"fast_joint worker exited with {p.exitcode}")

            for unit_idx, work in enumerate(self.works):
                loaded = [
                    torch.load(Path(tmp_dir) / f"part-{unit_idx}-{p}.pt", weights_only=False)
                    for p in range(parts)
                ]
                total_mols = sum(len(d["indices"]) for d in loaded)
                all_idx = np.concatenate([d["indices"] for d in loaded])
                inv = np.argsort(all_idx)
                all_ids = [s for d in loaded for s in d["molecule_ids"]]
                all_probs = np.concatenate([d["probabilities"] for d in loaded], axis=0)[inv]
                all_top = np.concatenate([d["top_formulas"] for d in loaded], axis=0)[inv]
                all_sids = [r for d in loaded for r in d["spectral_ids"]]
                all_sscores = [r for d in loaded for r in d["spectral_scores"]]
                all_novo_smi = [r for d in loaded for r in d["novo_smiles"]]
                all_novo_cnt = [r for d in loaded for r in d["novo_counts"]]
                all_samples = [r for d in loaded for r in d["samples"]]

                pack = work / PACKS / "joint"
                pack.mkdir(parents=True, exist_ok=True)
                probs_out = np.zeros((total_mols, 2, all_probs.shape[1]), dtype=np.float16)
                probs_out[:, 0] = all_probs
                probs_out[:, 1] = all_probs
                np.save(pack / PROBABILITIES, probs_out)
                top_out = np.column_stack([all_top, all_top])
                np.save(pack / TOP_FORMULAS, top_out)
                bit_emb = next(d["bit_embedding"] for d in loaded if d["bit_embedding"] is not None)
                np.savez(pack / BIT_EMBEDDING, **bit_emb)
                merged_parsed: dict = {}
                for d in loaded:
                    merged_parsed.update(d["novo_parsed"])
                torch.save(merged_parsed, pack / "novo-parsed.pt")

                pl.DataFrame(
                    {
                        "molecule_id": [all_ids[i] for i in inv],
                        "spectral_ids": [all_sids[i] for i in inv],
                        "spectral_scores": [all_sscores[i] for i in inv],
                    },
                    schema={
                        "molecule_id": pl.String,
                        "spectral_ids": pl.List(pl.Int64),
                        "spectral_scores": pl.List(pl.Float64),
                    },
                ).write_parquet(pack / spectral_file(1))

                pl.DataFrame(
                    {
                        "molecule_id": [all_ids[i] for i in inv],
                        "novo_smiles": [all_novo_smi[i] for i in inv],
                        "novo_counts": [all_novo_cnt[i] for i in inv],
                        "samples": [all_samples[i] for i in inv],
                    },
                    schema={
                        "molecule_id": pl.String,
                        "novo_smiles": pl.List(pl.String),
                        "novo_counts": pl.List(pl.Int64),
                        "samples": pl.Int64,
                    },
                ).write_parquet(pack / novo_file(True, "test"))

            per_part = {
                f"part{p}": json.loads((Path(tmp_dir) / f"timings-part-{p}.json").read_text())
                for p in range(parts)
            }
        total_s = round(time.perf_counter() - t0, 2)
        print(json.dumps({"total_s": total_s, "parts": per_part}), flush=True)


if __name__ == "__main__":
    CliApp.run(FastJointCLI)
