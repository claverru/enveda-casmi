import json
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import numpy as np
import pytorch_lightning as L
import torch
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.provenance import git_revision
from enveda_casmi.ranking.cleavage import match, query_peaks
from enveda_casmi.ranking.contrastive import (
    CAL_SCALE_MAX,
    CAL_SCALE_MIN,
    ContrastiveSettings,
    PointwiseCleavageModule,
    PointwiseCleavageScorer,
    binary_auroc,
)
from enveda_casmi.ranking.contrastive_data import (
    ContrastiveLists,
    ContrastiveSampler,
    ContrastiveStructures,
    assemble_pointwise,
    collate_eval,
    collate_pointwise,
    contrastive_batch_size,
    packed_width,
    prepare_contrastive,
    prepare_contrastive_folds,
    steps_per_epoch_contrastive,
    validation_batches_contrastive,
)
from enveda_casmi.ranking.dataset import MODES, bucket_width
from enveda_casmi.ranking.model import MASKED, list_losses, ranks
from enveda_casmi.training.runs import (
    configure_compiler,
    configure_process,
    cooldown_start,
    keep_metrics,
    run_trainer,
)

DATA = Path("outputs/experiments/cleavage-contrastive/data-v1")
WEIGHTS = "cleavage-contrastive.pt"
SMOKE_WEIGHTS = "smoke-contrastive.pt"
COOLDOWN_SHARE = 0.15
COOLDOWN_RANGE = (1_000, 4_000)
PREFETCH = 4
VALIDATION_WORKERS = 8
TIMED_BATCHES = 6
THREADS = 4
INVARIANCE_TOL = 1e-5


@cache
def structures(data: Path) -> ContrastiveStructures:
    return ContrastiveStructures(data)


class Prebuilt(Dataset):
    def __init__(self, batches: list[dict]):
        self.batches = batches

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, index: int) -> dict:
        return self.batches[index]


GRAPH_KEYS = ("atoms", "bonds", "hydrogens", "atom_mask")


@cache
def validation_loader(data: Path) -> DataLoader:
    per_mode = []
    for mode in MODES:
        dataset = ContrastiveLists(data, "validation", structures(data), mode=mode)
        built = DataLoader(
            dataset,
            batch_sampler=validation_batches_contrastive(dataset),
            num_workers=VALIDATION_WORKERS,
            collate_fn=collate_eval,
        )
        per_mode.append(
            [
                {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
                for batch in built
            ]
        )
    triplets = []
    for real, swapped, blind in zip(*per_mode, strict=True):
        assert torch.equal(real["atoms"], swapped["atoms"])
        assert torch.equal(real["atoms"], blind["atoms"])
        assert torch.equal(real["candidate_valid"], swapped["candidate_valid"])
        assert torch.equal(real["candidate_valid"], blind["candidate_valid"])
        assert torch.equal(real["label"], swapped["label"])
        assert torch.equal(real["label"], blind["label"])
        triplets.append(
            {
                "real": real,
                "swapped": {k: v for k, v in swapped.items() if k not in GRAPH_KEYS},
                "blind": {k: v for k, v in blind.items() if k not in GRAPH_KEYS},
            }
        )
    return DataLoader(Prebuilt(triplets), batch_size=None, pin_memory=True)


def batch_to(batch: dict, device: torch.device) -> dict:
    return {
        name: (
            value.to(device, non_blocking=True)
            if torch.is_tensor(value)
            else batch_to(value, device)
            if isinstance(value, dict)
            else value
        )
        for name, value in batch.items()
    }


def single_candidate_tensors(item: dict, slot: int, device: torch.device) -> dict:
    size = packed_width(int(item["atoms"].shape[1]))
    atoms_here = item["atoms"].shape[1]
    atoms = np.zeros((1, size), np.int64)
    hydrogens = np.zeros((1, size), np.int64)
    atom_mask = np.zeros((1, size), bool)
    bonds = np.zeros((1, size, size), np.int8)
    frag_members = np.zeros((1, item["frag_members"].shape[1], size), bool)
    atoms[0, :atoms_here] = item["atoms"][slot]
    hydrogens[0, :atoms_here] = item["hydrogens"][slot]
    atom_mask[0, :atoms_here] = item["atom_mask"][slot]
    bonds[0, :atoms_here, :atoms_here] = item["bonds"][slot]
    frag_members[0, :, :atoms_here] = item["frag_members"][slot]
    um = item["u_members"][slot]
    u_len = max(1, len(um))
    u_members = np.zeros((1, u_len, size), bool)
    u_ends = np.full((1, u_len, 2, 2), -1, np.int16)
    u_scalars = np.zeros((1, u_len, item["frag_scalars"].shape[-1]), np.float32)
    if len(um):
        u_members[0, : len(um), :atoms_here] = um
        u_ends[0, : len(um)] = item["u_ends"][slot]
        u_scalars[0, : len(um)] = item["u_scalars"][slot]
    keep = item["exp_slot"] == slot
    return {
        "atoms": torch.from_numpy(atoms).to(device),
        "hydrogens": torch.from_numpy(hydrogens).to(device),
        "atom_mask": torch.from_numpy(atom_mask).to(device),
        "bonds": torch.from_numpy(bonds).to(device),
        "u_members": torch.from_numpy(u_members).to(device),
        "u_ends": torch.from_numpy(u_ends).to(device),
        "u_scalars": torch.from_numpy(u_scalars).to(device),
        "exp_pair": torch.zeros(int(keep.sum()), dtype=torch.long, device=device),
        "exp_peak": torch.from_numpy(item["exp_peak"][keep]).to(device),
        "exp_k": torch.from_numpy(item["exp_k"][keep]).to(device),
        "exp_u": torch.from_numpy(item["exp_u"][keep]).to(device),
        "exp_phys": torch.from_numpy(item["exp_phys"][keep]).to(device),
        "frag_members": torch.from_numpy(frag_members).to(device),
        "frag_ends": torch.from_numpy(item["frag_ends"][slot : slot + 1]).to(device),
        "frag_scalars": torch.from_numpy(
            item["frag_scalars"][slot : slot + 1]
        ).to(device),
        "frag_valid": torch.from_numpy(item["frag_valid"][slot : slot + 1]).to(device),
        "frag_hit": torch.from_numpy(item["frag_hit"][slot : slot + 1]).to(device),
        "frag_obs": torch.from_numpy(item["frag_obs"][slot : slot + 1]).to(device),
    }


def check_pointwise_invariance(
    model: PointwiseCleavageScorer, data: Path, device: torch.device
) -> dict:
    prev_training = model.training
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.eval()
    try:
        return _run_pointwise_invariance(model, data, device)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        model.train(prev_training)


def _run_pointwise_invariance(
    model: PointwiseCleavageScorer, data: Path, device: torch.device
) -> dict:
    val = ContrastiveLists(data, "validation", structures(data), mode="real")
    rng = np.random.default_rng(42)
    base_idx = 0
    spectra = val.spectra_of(base_idx, np.random.default_rng(base_idx))
    truth = val.items["truth"][base_idx]
    rivals = val.usable(val.rivals(base_idx), 24)
    cands = [truth, *rivals]
    cleavages = [val.cleavage(c) for c in cands]
    item25 = assemble_pointwise(cleavages, spectra, 0, bool(val.items["coconut"][base_idx]))
    batch25 = batch_to(collate_eval([item25]), device)

    with torch.no_grad():
        scores25 = model(batch25)["scores"][0, : len(cleavages)].float().cpu().numpy()
        spec_cache = model.encode_spectra(batch25)
        z_s = model.bi_embed(batch25)
        z_m = model.bi_embed(
            {
                "atoms": batch25["atoms"],
                "bonds": batch25["bonds"],
                "hydrogens": batch25["hydrogens"],
                "atom_mask": batch25["atom_mask"],
            }
        )
        assert z_s.shape == (1, 384) and z_m.shape == (len(cleavages), 384)
        assert abs(float(z_s.norm(dim=-1).item()) - 1.0) < 1e-5
        assert float((z_m.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5

        single_diffs = []
        pair_diffs = []
        for i in range(len(cleavages)):
            item1 = assemble_pointwise([cleavages[i]], spectra, 0, False)
            b1 = batch_to(collate_eval([item1]), device)
            s1 = float(model(b1)["scores"][0, 0].float().item())
            single_diffs.append(abs(s1 - float(scores25[i])))
            sp = float(
                model.score_pair(
                    spec_cache, single_candidate_tensors(item25, i, device)
                )[0].item()
            )
            pair_diffs.append(abs(sp - float(scores25[i])))

        size_diffs = []
        for k in (2, 5, 11, 17, 25):
            sub_idx = rng.choice(len(cleavages), min(k, len(cleavages)), replace=False)
            sub_cl = [cleavages[i] for i in sub_idx.tolist()]
            bk = batch_to(collate_eval([assemble_pointwise(sub_cl, spectra, 0, False)]), device)
            sk = model(bk)["scores"][0, : len(sub_cl)].float().cpu().numpy()
            size_diffs.append(float(np.max(np.abs(sk - scores25[sub_idx]))))

        perm = rng.permutation(len(cleavages))
        perm_cl = [cleavages[i] for i in perm.tolist()]
        b_perm = batch_to(
            collate_eval([assemble_pointwise(perm_cl, spectra, 0, False)]), device
        )
        s_perm = model(b_perm)["scores"][0, : len(perm_cl)].float().cpu().numpy()
        perm_diff = float(np.max(np.abs(s_perm - scores25[perm])))

        other_cleavages = []
        base_atoms = len(cleavages[0].graph.atoms)
        for j in range(1, min(len(val), 200)):
            c = val.cleavage(val.items["truth"][j])
            if c is not None and len(c.graph.atoms) != base_atoms:
                other_cleavages.append(c)
                if len(other_cleavages) >= 12:
                    break
        mixed_cl = [cleavages[0], cleavages[1], cleavages[2], *other_cleavages]
        b_mix = batch_to(
            collate_eval([assemble_pointwise(mixed_cl, spectra, 0, False)]), device
        )
        s_mix = model(b_mix)["scores"][0, : len(mixed_cl)].float().cpu().numpy()
        mixed_diffs = []
        for idx_m, cl_m in enumerate(mixed_cl):
            b_one = batch_to(
                collate_eval([assemble_pointwise([cl_m], spectra, 0, False)]), device
            )
            s_one = float(model(b_one)["scores"][0, 0].float().item())
            mixed_diffs.append(abs(s_one - float(s_mix[idx_m])))

    report = {
        "max_diff_single_vs_list25": float(max(single_diffs)),
        "max_diff_score_pair_vs_forward": float(max(pair_diffs)),
        "max_diff_list_sizes": float(max(size_diffs)),
        "max_diff_permutation": perm_diff,
        "max_diff_mixed_formula": float(max(mixed_diffs)),
        "mixed_atom_counts": sorted({len(c.graph.atoms) for c in mixed_cl}),
        "tolerance": INVARIANCE_TOL,
    }
    worst = max(
        report["max_diff_single_vs_list25"],
        report["max_diff_score_pair_vs_forward"],
        report["max_diff_list_sizes"],
        report["max_diff_permutation"],
        report["max_diff_mixed_formula"],
    )
    report["max_diff_overall"] = worst
    report["passed"] = worst < INVARIANCE_TOL
    assert report["passed"], f"Pointwise invariance failed: {report}"
    return report


class Fit(BaseModel):
    model_config = describe(
        "Train the pointwise contrastive cleavage scorer to early stopping on val/loss "
        "at constant rates (WSD), then linear cooldown from the best constant checkpoint "
        "with its AdamW state; writes cleavage-contrastive.pt"
    )

    run_id: str = Field(description="Run name under the output root")
    output_root: Path = Field(
        default=Path("outputs/training"), description="Directory of training runs"
    )
    data: Path = Field(default=DATA, description="Cache built by prepare")
    model: ContrastiveSettings = Field(
        default_factory=ContrastiveSettings, description="Model and optimizer settings"
    )
    derivative_decoys: bool = Field(
        default=True, description="Derivative bucket: symmetric regioisomer decoys"
    )
    accumulate: int = Field(default=2, gt=0, description="Micro-batches per step")
    val_interval: int = Field(
        default=2_000, gt=0, description="Optimizer steps between validations"
    )
    max_steps: int = Field(
        default=-1, description="Constant-LR optimizer step cap (-1 = early stop)"
    )
    skip_cooldown: bool = Field(
        default=False, description="Skip cooldown and export constant-best directly"
    )
    patience: int = Field(default=2, gt=0, description="Validations without gain")
    min_delta: float = Field(default=0.002, ge=0, description="Early-stopping margin")
    cooldown_from: Path | None = Field(
        default=None, description="constant-best.ckpt of a run; run only the cooldown"
    )
    workers: int = Field(default=28, gt=0, description="List-building processes")
    seed: int = Field(default=0, description="Sampler and initialisation seed")

    def settings(self) -> dict:
        return self.model_dump(mode="json")

    def loaders(self, seed: int) -> tuple[DataLoader, DataLoader]:
        train = ContrastiveLists(
            self.data, "train", structures(self.data), self.derivative_decoys
        )
        return (
            DataLoader(
                train,
                batch_sampler=ContrastiveSampler(train, seed),
                num_workers=self.workers,
                persistent_workers=True,
                in_order=False,
                collate_fn=collate_pointwise,
                pin_memory=True,
                prefetch_factor=PREFETCH,
            ),
            validation_loader(self.data),
        )

    def trainer(self, run_dir: Path, steps: int, callbacks: list) -> L.Trainer:
        interval = self.val_interval if steps < 0 else min(self.val_interval, steps)
        return run_trainer(
            run_dir,
            "bf16-mixed",
            1,
            callbacks,
            max_steps=steps,
            accumulate_grad_batches=self.accumulate,
            val_check_interval=interval * self.accumulate,
            check_val_every_n_epoch=None,
            num_sanity_val_steps=0,
        )

    def checkpoint(self, run_dir: Path, name: str) -> ModelCheckpoint:
        return ModelCheckpoint(
            dirpath=run_dir / "checkpoints",
            filename=name,
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            save_last="link",
            auto_insert_metric_name=False,
            enable_version_counter=False,
        )

    def constant(self, run_dir: Path, module: PointwiseCleavageModule) -> Path:
        train, validation = self.loaders(self.seed)
        stop = EarlyStopping(
            monitor="val/loss",
            mode="min",
            min_delta=self.min_delta,
            patience=self.patience,
            check_on_train_epoch_end=False,
        )
        trainer = self.trainer(
            run_dir,
            self.max_steps,
            [self.checkpoint(run_dir, "constant-best"), stop],
        )
        trainer.fit(module, train, validation)
        return run_dir / "checkpoints" / "constant-best.ckpt"

    def cooldown(self, run_dir: Path, module, source: Path) -> Path:
        keep_metrics(run_dir)
        module.val_loss = None
        state, step = cooldown_start(module, source)
        steps = int(np.clip(round(COOLDOWN_SHARE * step), *COOLDOWN_RANGE))
        interval = min(self.val_interval, steps)
        steps = -(-steps // interval) * interval
        module.cooldown = (steps, state)
        train, validation = self.loaders(self.seed + step + 1)
        trainer = self.trainer(
            run_dir, steps, [self.checkpoint(run_dir, "cooldown-best")]
        )
        trainer.fit(module, train, validation)
        return run_dir / "checkpoints" / "cooldown-best.ckpt"

    def export(self, run_dir: Path, candidates: list[Path]) -> None:
        saved = [
            torch.load(path, map_location="cpu", weights_only=False)
            for path in candidates
        ]
        best = min(range(len(saved)), key=lambda i: saved[i]["val_loss"])
        module = PointwiseCleavageModule(self.settings(), pretrained=False)
        module.load_state_dict(saved[best]["state_dict"])
        torch.save(
            {
                "settings": self.settings(),
                "graph_config": module.model.graph.config.model_dump(),
                "state_dict": module.model.state_dict(),
            },
            run_dir / WEIGHTS,
        )
        (run_dir / "export.json").write_text(
            json.dumps(
                {
                    "source": str(candidates[best]),
                    "val_loss": saved[best]["val_loss"],
                    "global_step": int(saved[best]["global_step"]),
                    "candidates": {
                        str(path): item["val_loss"]
                        for path, item in zip(candidates, saved, strict=True)
                    },
                },
                indent=2,
            )
            + "\n"
        )

    def cli_cmd(self) -> None:
        configure_process(THREADS)
        L.seed_everything(self.seed, workers=True)
        run_dir = self.output_root / self.run_id
        run_dir.mkdir(parents=True, exist_ok=self.cooldown_from is not None)
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(self.settings(), sort_keys=False)
        )
        (run_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "command": sys.argv,
                    "git_revision": git_revision(),
                    "started": datetime.now(UTC).isoformat(),
                    "data": json.loads((self.data / "manifest.json").read_text()),
                },
                indent=2,
            )
            + "\n"
        )
        configure_compiler()
        module = PointwiseCleavageModule(self.settings())
        module.model.compile_graph()
        source = self.cooldown_from or self.constant(run_dir, module)
        if self.skip_cooldown:
            self.export(run_dir, [source])
            return
        cooled = self.cooldown(run_dir, module, source)
        self.export(run_dir, [source, cooled])


class Prepare(BaseModel):
    model_config = describe(
        "Build the self-contained pointwise contrastive list cache directly from "
        "on-disk prepared stores (spectra-v3, structures-v2, roles-v2, pretraining-v1.1 "
        "FormulaIndex + COCONUT), including near-mass wrong-formula decoys and zero-leak "
        "assertions"
    )

    output: Path = Field(default=DATA, description="New cache directory")
    val_fold: int = Field(default=0, ge=0, le=4, description="Validation hash fold")

    def cli_cmd(self) -> None:
        prepare_contrastive(self.output, torch.device("cuda"), val_fold=self.val_fold)


class PrepareFolds(BaseModel):
    model_config = describe(
        "Build shared spectra/structures plus zero-leak per-fold caches for multiple "
        "validation folds in one pass"
    )

    shared: Path = Field(
        default=Path("outputs/experiments/cleavage-contrastive/data-v2-5fold"),
        description="Shared spectra and structures directory",
    )
    folds: str = Field(
        default="1,2,3,4", description="Comma-separated validation hash folds"
    )

    def cli_cmd(self) -> None:
        parsed = tuple(int(x.strip()) for x in self.folds.split(",") if x.strip())
        prepare_contrastive_folds(self.shared, parsed, torch.device("cuda"))


class Profile(BaseModel):
    model_config = describe(
        "Mandatory pre-flight checks and profile without training: strict fp32 pointwise "
        "invariance across list sizes 1..25, permutations and mixed formulas; loader and "
        "enumeration throughput; 50-batch smoke optimisation with every parameter live; "
        "width timing, peak VRAM, validation metrics and full fold-0 ETA"
    )

    data: Path = Field(default=DATA, description="Cache built by prepare")
    output: Path = Field(description="profile.json path")
    model: ContrastiveSettings = Field(
        default_factory=ContrastiveSettings, description="Model and optimizer settings"
    )
    batches: int = Field(default=50, gt=0, description="Smoke batches")
    loader_batches: int = Field(
        default=200, gt=0, description="Batches timed through the parallel loader"
    )
    accumulate: int = Field(default=2, gt=0, description="Micro-batches per step")
    workers: int = Field(default=28, gt=0, description="Loader processes")
    engine_items: int = Field(
        default=512, gt=0, description="Validation items in the engine-level check"
    )

    def engine_check(self) -> dict:
        lists = ContrastiveLists(self.data, "validation", structures(self.data))
        shares = {"real": [], "swapped": []}
        generator = np.random.default_rng(0)
        for index in range(min(self.engine_items, len(lists))):
            truth = lists.cleavage(lists.items["truth"][index])
            for name, source in (
                ("real", index),
                ("swapped", (index + 1) % len(lists)),
            ):
                spectra = lists.spectra_of(source, generator)
                peaks = query_peaks(
                    spectra["mzs"],
                    spectra["intensities"],
                    spectra["precursors"],
                    spectra["adducts"],
                )
                if not len(peaks.mzs):
                    continue
                found = match(truth, peaks)
                weights = peaks.scores**2
                shares[name].append(
                    float((weights * found.explained).sum() / weights.sum())
                )
        return {
            name: {"mean": float(np.mean(values)), "items": len(values)}
            for name, values in shares.items()
        }

    def item_timing(self) -> dict:
        timings = {}
        for name, derivative in (("with_derivatives", True), ("without", False)):
            lists = ContrastiveLists(
                self.data, "train", structures(self.data), derivative
            )
            rows = np.random.default_rng(1).choice(len(lists), 64, replace=False)
            started = time.perf_counter()
            for row in rows.tolist():
                lists[(row, row)]
            timings[name] = (time.perf_counter() - started) / len(rows)
        return {"seconds_per_item": timings}

    def loader_timing(self) -> dict:
        train = ContrastiveLists(self.data, "train", structures(self.data))
        loader = DataLoader(
            train,
            batch_sampler=ContrastiveSampler(train, 0),
            num_workers=self.workers,
            collate_fn=collate_pointwise,
            pin_memory=True,
            prefetch_factor=PREFETCH,
            in_order=False,
        )
        batches = iter(loader)
        next(batches)
        started = time.perf_counter()
        items = 0
        for _ in range(self.loader_batches):
            items += len(next(batches)["label"])
        elapsed = time.perf_counter() - started
        return {
            "batches_per_second": self.loader_batches / elapsed,
            "items_per_second": items / elapsed,
        }

    def smoke(self, device: torch.device) -> dict:
        options = self.model.model_copy(
            update={"graph_frozen_steps": 0, "warmup_steps": 1}
        )
        module = PointwiseCleavageModule(
            {"model": options.model_dump(mode="json")}
        ).to(device)
        print("pointwise invariance check (fp32)", time.strftime("%H:%M:%S"), flush=True)
        invariance = check_pointwise_invariance(module.model, self.data, device)
        module.model.compile_graph()
        optimizer = module.configure_optimizers()["optimizer"]
        train = ContrastiveLists(self.data, "train", structures(self.data))
        loader = DataLoader(
            train,
            batch_sampler=ContrastiveSampler(train, 0),
            num_workers=self.workers,
            collate_fn=collate_pointwise,
            pin_memory=True,
            prefetch_factor=PREFETCH,
            in_order=False,
        )
        before = {n: p.detach().clone() for n, p in module.named_parameters()}
        missing, losses = set(), []
        batches = iter(loader)
        for step in range(self.batches):
            batch = batch_to(next(batches), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = module.training_step(batch, step)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if step == 0:
                missing = {
                    n
                    for n, p in module.named_parameters()
                    if p.grad is None or not torch.isfinite(p.grad).all()
                }
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        unmoved = [n for n, p in module.named_parameters() if torch.equal(p, before[n])]
        unexpected_unmoved = [
            n
            for n in unmoved
            if not (
                n.startswith("model.graph.layers.")
                and ".global_" in n
                and n.endswith(".bias")
            )
        ]
        nan_count = int(sum(not np.isfinite(v) for v in losses))
        assert nan_count == 0, f"NaN losses in smoke: {losses}"
        assert not missing, f"Parameters without finite gradient: {sorted(missing)}"
        assert not unexpected_unmoved, (
            f"Non-dead parameters unmoved after smoke: {unexpected_unmoved}"
        )
        result = {
            "invariance": invariance,
            "losses_first_last": [losses[0], losses[-1]],
            "nan_losses": nan_count,
            "parameters_without_gradient": sorted(missing),
            "parameters_unmoved": unmoved,
            "cal_scale_after_smoke": float(
                module.model.cal_log_scale.clamp(CAL_SCALE_MIN, CAL_SCALE_MAX)
                .exp()
                .item()
            ),
            "cal_bias_after_smoke": float(module.model.cal_bias.item()),
            "bi_scale_after_smoke": float(
                module.model.bi_logit_scale.clamp(0.0, 3.4012).exp().item()
            ),
        }
        print("width timing", time.strftime("%H:%M:%S"), flush=True)
        widths = self.width_timing(module, optimizer, train, device)
        result["widths"] = widths
        avg_lists_per_micro = sum(
            row["list_share"] * row["lists_per_batch"]
            for row in widths["by_width"].values()
        )
        sec_per_step = widths["seconds_per_list"] * avg_lists_per_micro * self.accumulate
        epoch_steps = steps_per_epoch_contrastive(train, self.accumulate)
        result["eta"] = {
            "avg_lists_per_micro_batch": avg_lists_per_micro,
            "seconds_per_optimizer_step": sec_per_step,
            "steps_per_epoch": epoch_steps,
            "hours_per_epoch": epoch_steps * sec_per_step / 3600.0,
            "hours_for_20k_plus_3k_cooldown": 23_000 * sec_per_step / 3600.0,
            "hours_for_30k_plus_4k_cooldown": 34_000 * sec_per_step / 3600.0,
            "peak_vram_gb_overall": max(
                row["peak_allocated_gb"] for row in widths["by_width"].values()
            ),
        }
        torch.save(
            {
                "settings": {"model": options.model_dump(mode="json")},
                "graph_config": module.model.graph.config.model_dump(),
                "state_dict": module.model.state_dict(),
            },
            self.output.with_name(SMOKE_WEIGHTS),
        )
        print("validation read", time.strftime("%H:%M:%S"), flush=True)
        result |= self.validation_read(module, device)
        return result

    def width_timing(
        self, module, optimizer, train: ContrastiveLists, device
    ) -> dict:
        buckets = np.array([bucket_width(int(w)) for w in train.widths()])
        weights = np.array(train.items["weight"], np.float64)
        generator = np.random.default_rng(0)
        rows, seconds_per_list = {}, 0.0
        for width in np.unique(buckets).tolist():
            size = contrastive_batch_size(width)
            pool = np.flatnonzero(buckets == width)
            chosen = generator.choice(pool, size * (TIMED_BATCHES + 2), replace=True)
            batches = [
                batch_to(
                    collate_pointwise(
                        [train[(int(r), int(r))] for r in chosen[i : i + size]]
                    ),
                    device,
                )
                for i in range(0, len(chosen), size)
            ]
            torch.cuda.reset_peak_memory_stats()
            for index, batch in enumerate(batches):
                if index == 2:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = module.training_step(batch, 0)
                loss.backward()
                optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) / TIMED_BATCHES
            share = float(weights[pool].sum() / weights.sum())
            seconds_per_list += share * elapsed / size
            rows[width] = {
                "list_share": share,
                "lists_per_batch": size,
                "seconds_per_micro_batch": elapsed,
                "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
            }
        return {"by_width": rows, "seconds_per_list": seconds_per_list}

    def validation_read(self, module: PointwiseCleavageModule, device) -> dict:
        started = time.perf_counter()
        loader = validation_loader(self.data)
        read = {"build_seconds": time.perf_counter() - started}
        module.eval()
        names = ("", "swapped_", "blind_")
        keys = ("real", "swapped", "blind")
        tops = {name: [] for name in names}
        kinds = {name: [] for name in names}
        losses, mrrs, bi_tops = [], [], []
        fwd_bces, fwd_ints, fwd_cos, fwd_seen = [], [], [], []
        real_pos_z, real_hard_z, swap_pos_z = [], [], []
        started = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for batch in loader:
                batch = batch_to(batch, device)
                real = batch["real"]
                _, atoms, edges, z_m = module.model.encode_graphs(
                    real["atoms"],
                    real["bonds"],
                    real["hydrogens"],
                    real["atom_mask"],
                )
                for name, key in zip(names, keys, strict=True):
                    sub = batch[key]
                    out = module.model.forward_with_graphs(sub, atoms, edges, z_m)
                    scores = out["scores"]
                    rank = ranks(scores, sub["label"])
                    tops[name].append(rank == 1)
                    kinds[name].append(sub["coconut"])
                    z = module.model.calibrated(scores)
                    pos_z = z.gather(1, sub["label"][:, None]).squeeze(1)
                    if name == "swapped_":
                        swap_pos_z.append(pos_z.cpu())
                    if not name:
                        losses.append(
                            list_losses(
                                scores, sub["candidate_valid"], sub["label"], 0.0
                            )
                        )
                        mrrs.append(1.0 / rank.float())
                        bi_sim = (out["z_s"][:, None, :] * out["z_m"]).sum(dim=-1)
                        bi_sim = bi_sim.masked_fill(~sub["candidate_valid"], MASKED)
                        bi_tops.append(ranks(bi_sim, sub["label"]) == 1)
                        slots = scores.shape[1]
                        decoy_mask = sub["candidate_valid"] & ~torch.nn.functional.one_hot(
                            sub["label"], slots
                        ).bool()
                        hard_z = z.masked_fill(~decoy_mask, -1e9).amax(dim=1)
                        real_pos_z.append(pos_z.cpu())
                        real_hard_z.append(hard_z.cpu())
                        fwd = out["forward"]
                        fwd_bces.append(fwd["bce"].cpu())
                        fwd_ints.append(fwd["intensity"].cpu())
                        fwd_cos.append(fwd["cosine"].cpu())
                        fwd_seen.append(fwd["seen"].cpu())
        read["total_val_seconds"] = time.perf_counter() - started
        for name in names:
            top, coconut = torch.cat(tops[name]).float(), torch.cat(kinds[name])
            read[f"{name}top1"] = float(top.mean())
            read[f"{name}coconut_top1"] = float(top[coconut].mean())
            read[f"{name}other_top1"] = float(top[~coconut].mean())
        read["loss"] = float(torch.cat(losses).mean())
        read["mrr25"] = float(torch.cat(mrrs).mean())
        read["bi_top1"] = float(torch.cat(bi_tops).float().mean())
        read["fwd_bce"] = float(torch.cat(fwd_bces).mean())
        read["fwd_int"] = float(torch.cat(fwd_ints).mean())
        seen = torch.cat(fwd_seen)
        read["fwd_cos"] = float(torch.cat(fwd_cos)[seen].mean())
        pos_all = torch.cat(real_pos_z)
        hard_all = torch.cat(real_hard_z)
        swap_all = torch.cat(swap_pos_z)
        read["cal_auroc_iso"] = binary_auroc(pos_all, hard_all)
        read["cal_auroc_swap"] = binary_auroc(pos_all, swap_all)
        read["cal_auroc"] = 0.5 * (read["cal_auroc_iso"] + read["cal_auroc_swap"])
        module.train()
        return {"validation_after_smoke": read}

    def cli_cmd(self) -> None:
        configure_process(THREADS)
        configure_compiler()
        device = torch.device("cuda")
        report = {
            "gpu_before": subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip(),
            "git_revision": git_revision(),
        }
        print("engine check", time.strftime("%H:%M:%S"), flush=True)
        report["engine_explained_share"] = self.engine_check()
        print("item timing", time.strftime("%H:%M:%S"), flush=True)
        report |= self.item_timing()
        print("loader timing", time.strftime("%H:%M:%S"), flush=True)
        report["loader"] = self.loader_timing()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        print("GPU smoke", time.strftime("%H:%M:%S"), flush=True)
        report["smoke"] = self.smoke(device)
        report["peak_rss_gb"] = {
            "main": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            "largest_worker": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            / 2**20,
        }
        self.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


class TrainCleavageContrastiveCLI(CLISettings):
    model_config = describe(
        "Pointwise Contrastive Cleavage Scorer s(S, M) on the pretrained GraphEncoder "
        "and GeMS-A spectrum backbone: prepare builds the self-contained list cache "
        "from prepared stores with near-mass wrong-formula decoys, profile verifies "
        "strict fp32 pointwise invariance and runs the 50-batch smoke + timings + ETA, "
        "fit trains with WSD and exports cleavage-contrastive.pt"
    )

    prepare: CliSubCommand[Prepare] = command(Prepare)
    prepare_folds: CliSubCommand[PrepareFolds] = command(PrepareFolds)
    profile: CliSubCommand[Profile] = command(Profile)
    fit: CliSubCommand[Fit] = command(Fit)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(TrainCleavageContrastiveCLI)
