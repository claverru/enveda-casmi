import json
import logging
import pathlib
import sys
import time
from enum import StrEnum
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.multiprocessing as mp
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe

sys.path.insert(0, str(Path(__file__).parent))
import finetune_iceberg_inten as base
from finetune_iceberg_gen import (
    ADDUCTS,
    INSTRUMENTS,
    REOPEN,
    SLOTS,
    Coverage,
    clip_by_value,
    constant_optimizers,
    read_tree,
    trainer,
    typed_convolution,
)
from probe_forward_model_isomers import merged, reciprocal_rank, similarities

SHARD = "preds_inten"
READ_NAME = "read"


class Engine(StrEnum):
    generate = "generate"
    train = "train"
    read = "read"
    cooldown = "cooldown"
    export = "export"


class FinetuneCLI(CLISettings):
    model_config = describe(
        "ICEBERG intensity fine-tune on the fragments of the generator fine-tuned by "
        "finetune_iceberg_gen.py, for the ten test adducts, in env-cuda (PYTHONPATH "
        "with ms-pred's src and src). generate: the --generator checkpoint with "
        "finetune_iceberg_inten.py's generation and targets (predict_gen settings, "
        "01_assign_subformulae --use-all targets, DGL's per-edge convolution so tie "
        "order matches the port), on every unique structure x energy x "
        "adduct x instrument of --data/rows.parquet, shards a restart skips; then the "
        "fragment graphs of the isomer read's conditions (read.parquet of "
        "build_iceberg_gen_data.py) to dags/read.hdf5. train: from --intensity "
        "(submission 29's fine-tuned weights) with ms-pred's IntenGNN steps and "
        "loss, trees read with files held open (reopened every 1,000 reads), bf16, "
        "fused Adam with value clipping, ms-pred's warm-up to a constant "
        "--learning-rate; validation is ms-pred's loss plus the isomer read: each "
        "read spectrum's truth and same-formula decoys predicted from the cached "
        "graphs, entropy similarity to the raw spectrum, the truth's reciprocal rank "
        "(val_rr, the early-stopping metric, patience in epochs); full checkpoints "
        "every epoch and every --checkpoint-minutes; resumes from the newest. read: "
        "the isomer read of --checkpoint. cooldown: linear decay to zero from "
        "--checkpoint with its Adam state, then validation. export: an ms-pred "
        "folder (gen/ the generator, inten_contr/ --checkpoint) for "
        "enveda_casmi.iceberg.model.released_weights"
    )

    engine: Engine = Field(description="generate, train, read, cooldown or export")
    data: Path = Field(description="inten/ folder of build_iceberg_gen_data.py")
    read_set: Path = Field(description="read.parquet of build_iceberg_gen_data.py")
    output: Path = Field(description="Run folder")
    released: Path = Field(description="Released ICEBERG folder (ms-pred assignment)")
    generator: Path = Field(description="Fine-tuned generator checkpoint")
    intensity: Path = Field(description="Starting intensity checkpoint")
    shard: int = Field(default=20000, description="Conditions per generation shard")
    gen_batch: int = Field(default=128, description="Conditions per generator call")
    gen_atoms: int = Field(default=3584, description="Heavy atoms per generator call")
    gen_workers: int = Field(default=2, description="GPU generation processes")
    limit: int | None = Field(
        default=None, description="Use only --limit random structures (profiling)"
    )
    batch_size: int = Field(default=32, description="Spectra per training step")
    learning_rate: float = Field(default=1e-4, description="Constant learning rate")
    warmup: int = Field(default=1000, description="Warm-up steps")
    max_epochs: int = Field(default=12, description="Epoch limit")
    max_steps: int = Field(default=-1, description="Step limit (profiling)")
    patience: int = Field(default=1, description="Epochs without a better val_rr")
    checkpoint_minutes: float = Field(default=15, description="Checkpoint interval")
    workers: int = Field(default=20, description="Training loader workers")
    read_workers: int = Field(default=8, description="Isomer-read loader workers")
    checkpoint: Path | None = Field(
        default=None, description="Checkpoint for read, cooldown or export"
    )
    cooldown_steps: int | None = Field(
        default=None, description="Cooldown steps; a tenth of an epoch when unset"
    )
    seed: int = Field(default=1, description="Seed")

    def cli_cmd(self) -> None:
        torch.serialization.add_safe_globals([pathlib.PosixPath])
        {
            "generate": generate,
            "train": train,
            "read": read,
            "cooldown": cooldown,
            "export": export,
        }[self.engine](self)


def worker_init(generator: str, released: str, fraction: float) -> None:
    from ms_pred.iceberg import gen_model

    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(1)
    torch.serialization.add_safe_globals([pathlib.PosixPath])
    model = gen_model.FragGNN.load_from_checkpoint(generator, map_location="cpu")
    model.set_supported_conditions(ADDUCTS, INSTRUMENTS)
    model.eval()
    model.freeze()
    base.WORKER["model"] = model.to("cuda")
    base.WORKER["assign"] = base.assign_module(Path(released))


def read_jobs(cli: FinetuneCLI) -> list[dict]:
    coverage = Coverage(cli.read_set)
    owner = {}
    for _, indices, _, _, raw_mzs, raw_heights in coverage.spectra:
        for index in indices:
            owner.setdefault(int(index), (raw_mzs, raw_heights))
    jobs = []
    for start, stop in coverage.batches:
        chunk = coverage.conditions[start:stop]
        spectra = []
        for index, key, precursor in chunk:
            mzs, heights = owner[index]
            spectra.append(
                [
                    (
                        f"{READ_NAME}{index}",
                        mzs.astype(np.float32),
                        heights.astype(np.float32),
                        len(mzs),
                        float(precursor),
                    )
                ]
            )
        jobs.append(
            {
                "smiles": [key[0] for _, key, _ in chunk],
                "ce": [float(key[1]) for _, key, _ in chunk],
                "precursor": [float(precursor) for _, _, precursor in chunk],
                "adduct": [key[2] for _, key, _ in chunk],
                "instrument": [key[3] for _, key, _ in chunk],
                "spectra": spectra,
            }
        )
    return jobs


def write_shard(pool, jobs: list, path: Path, label: str) -> dict:
    from ms_pred import common

    temporary = path.with_name(f"partial-{path.name}")
    temporary.unlink(missing_ok=True)
    database = common.PredSpecDB(
        temporary,
        mode="w",
        has_probs=True,
        has_brokens=True,
        has_masses=True,
        has_frag_form_vecs=True,
        has_frags=True,
    )
    written = 0
    for out in tqdm(pool.imap_unordered(base.worker_batch, jobs), total=len(jobs), desc=label):
        for name, spec in out:
            database.write(name, spec)
            written += 1
    database.close()
    temporary.rename(path)
    return {"written": written}


def generate(cli: FinetuneCLI) -> None:
    groups, mzs, heights = base.conditions(cli)
    folder = cli.output / "dags"
    folder.mkdir(parents=True, exist_ok=True)
    total = (groups.height + cli.shard - 1) // cli.shard
    todo = [
        index
        for index in range(total)
        if not (folder / f"{SHARD}_shard{index:03d}.hdf5").exists()
    ]
    print(f"{groups.height} conditions, {total} shards, {len(todo)} to run", flush=True)
    with mp.get_context("spawn").Pool(
        cli.gen_workers,
        initializer=worker_init,
        initargs=(str(cli.generator), str(cli.released), 0.9 / cli.gen_workers),
    ) as pool:
        if not (folder / f"{READ_NAME}.hdf5").exists():
            started = time.time()
            found = write_shard(pool, read_jobs(cli), folder / f"{READ_NAME}.hdf5", "read")
            print(json.dumps({"shard": READ_NAME, **found, "seconds": round(time.time() - started, 1)}), flush=True)
        for index in todo:
            started = time.time()
            part = groups.slice(index * cli.shard, cli.shard)
            jobs = base.shard_jobs(part, mzs, heights, cli.gen_batch, cli.gen_atoms)
            found = write_shard(
                pool, jobs, folder / f"{SHARD}_shard{index:03d}.hdf5", f"shard {index}"
            )
            print(
                json.dumps(
                    {
                        "shard": index,
                        "conditions": part.height,
                        **found,
                        "seconds": round(time.time() - started, 1),
                    }
                ),
                flush=True,
            )


def manifest(path: Path) -> pl.DataFrame:
    import h5py

    with h5py.File(path, "r") as handle:
        found = handle["__predspec_manifest__"]
        return pl.DataFrame(
            {
                "spec": [value.decode() for value in found["name"][:]],
                "ce_key": [value.decode() for value in found["ce_key"][:]],
            }
        )


class Graphs(torch.utils.data.Dataset):
    def __init__(self, paths: list[Path], entries: pl.DataFrame, processor):
        from ms_pred import common

        self.paths = paths
        self.processor = processor
        self.files = None
        self.reads = 0
        self.file_index = entries["file"].to_numpy()
        self.names = entries["spec"].to_numpy()
        self.keys = entries["ce_key"].to_numpy()
        self.adducts = np.array(
            [common.ion2onehot_pos[name] for name in entries["adduct"].to_list()]
        )
        self.instruments = np.array(
            [common.instrument2onehot_pos[name] for name in entries["instrument"].to_list()]
        )
        self.precursors = entries["precursor"].to_numpy()

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict:
        import h5py

        self.reads += 1
        if self.files is not None and self.reads % REOPEN == 0:
            for handle in self.files:
                handle.close()
            self.files = None
        if self.files is None:
            self.files = [h5py.File(path, "r") for path in self.paths]
        group = self.files[self.file_index[index]][
            f"{self.names[index]}/{self.keys[index]}"
        ]
        found = {
            "name": str(self.names[index]),
            "adduct": int(self.adducts[index]),
            "precursor": float(self.precursors[index]),
            "instrument": int(self.instruments[index]),
        }
        found.update(self.processor.process_tree_inten(read_tree(group))["dgl_tree"])
        return found


def processor_of(hparams: dict):
    from ms_pred.iceberg import dag_data

    return dag_data.TreeProcessor(
        pe_embed_k=hparams["pe_embed_k"],
        root_encode=hparams["root_encode"],
        binned_targs=hparams["binned_targs"],
        add_hs=hparams["add_hs"],
        embed_elem_group=hparams["embed_elem_group"],
    )


def training_loaders(cli: FinetuneCLI, hparams: dict) -> dict:
    from ms_pred.iceberg import dag_data
    from torch.utils.data import DataLoader

    paths = sorted((cli.output / "dags").glob(f"{SHARD}_shard*.hdf5"))
    entries = pl.concat(
        [manifest(path).with_columns(file=pl.lit(index)) for index, path in enumerate(paths)]
    )
    rows = pl.read_parquet(cli.data / "rows.parquet").select(
        "spec", "adduct", "instrument", precursor="precursor_mz", fold="fold"
    )
    entries = entries.join(rows, on="spec")
    collate = dag_data.IntenDataset.get_collate_fn()
    found = {}
    for fold in ("train", "val"):
        part = entries.filter(pl.col("fold") == fold)
        if fold == "train" and cli.limit is not None:
            part = part.sample(cli.limit, seed=cli.seed)
        workers = cli.workers if fold == "train" else min(cli.workers, max(1, cli.workers // 4))
        found[fold] = DataLoader(
            Graphs(paths, part, processor_of(hparams)),
            num_workers=workers,
            collate_fn=collate,
            shuffle=fold == "train",
            batch_size=cli.batch_size,
            persistent_workers=False,
            pin_memory=True,
            multiprocessing_context="spawn" if workers else None,
            prefetch_factor=4 if workers else None,
        )
    return found


class IsomerRead:
    def __init__(self, cli: FinetuneCLI, hparams: dict):
        self.coverage = Coverage(cli.read_set)
        path = cli.output / "dags" / f"{READ_NAME}.hdf5"
        entries = manifest(path).with_columns(
            file=pl.lit(0),
            index=pl.col("spec").str.strip_prefix(READ_NAME).cast(pl.Int64),
        )
        keys = {index: key for index, key, _ in self.coverage.conditions}
        precursors = {index: precursor for index, _, precursor in self.coverage.conditions}
        entries = entries.with_columns(
            adduct=pl.col("index").replace_strict({k: v[2] for k, v in keys.items()}, return_dtype=pl.String),
            instrument=pl.col("index").replace_strict({k: v[3] for k, v in keys.items()}, return_dtype=pl.String),
            precursor=pl.col("index").replace_strict(precursors, return_dtype=pl.Float64),
        )
        self.dataset = Graphs([path], entries, processor_of(hparams))
        self.workers = cli.read_workers
        self.batch_size = cli.batch_size

    def spectra(self, model) -> dict:
        from ms_pred.iceberg import dag_data
        from torch.utils.data import DataLoader

        loader = DataLoader(
            self.dataset,
            num_workers=self.workers,
            collate_fn=dag_data.IntenDataset.get_collate_fn(),
            batch_size=self.batch_size,
            multiprocessing_context="spawn" if self.workers else None,
        )
        found = {}
        for batch in loader:
            batch = {
                key: (value.to(model.device) if hasattr(value, "to") else value)
                for key, value in batch.items()
            }
            with torch.no_grad():
                out = model.forward(
                    batch["frag_graphs"],
                    batch["root_reprs"],
                    batch["inds"],
                    batch["num_frags"],
                    broken=batch["broken_bonds"],
                    adducts=batch["adducts"],
                    instruments=batch["instruments"],
                    collision_engs=batch["collision_engs"],
                    precursor_mzs=batch["precursor_mzs"],
                    max_remove_hs=batch["max_remove_hs"],
                    max_add_hs=batch["max_add_hs"],
                    masses=batch["masses"],
                    root_forms=batch["root_form_vecs"],
                    frag_forms=batch["frag_form_vecs"],
                )
            heights = out["output"][:, :, 0, :].float().cpu().numpy()
            masses = batch["masses"].float().cpu().numpy()
            for position, (name, frags) in enumerate(zip(batch["names"], batch["num_frags"].tolist())):
                index = int(name.removeprefix(READ_NAME))
                found[index] = merged(
                    masses[position, :frags].reshape(-1), heights[position, :frags].reshape(-1)
                )
        return found

    def read(self, model) -> dict:
        found = self.spectra(model)
        empty = (np.zeros(0), np.zeros(0))
        ranks, truths, by_adduct = [], [], {}
        for adduct, indices, _, _, raw_mzs, raw_heights in self.coverage.spectra:
            scores = np.array(
                [similarities(raw_mzs, raw_heights, *found.get(int(index), empty))[0] for index in indices]
            )
            rank = reciprocal_rank(scores)
            ranks.append(rank)
            truths.append(scores[0])
            by_adduct.setdefault(adduct, []).append(rank)
        out = {"val_rr": float(np.mean(ranks)), "val_truth_entropy": float(np.mean(truths))}
        for adduct, values in by_adduct.items():
            out[f"val_rr {adduct}"] = float(np.mean(values))
        return out


def on_validation_epoch_end(self):
    if getattr(self, "isomer_read", None) is not None:
        torch.cuda.empty_cache()
        for name, value in self.isomer_read.read(self).items():
            self.log(name, value)
        torch.cuda.empty_cache()


def patch_model() -> None:
    from ms_pred.iceberg import inten_model
    from ms_pred.nn_utils import dgl_modules

    dgl_modules.GatedGraphConv.forward = typed_convolution
    model = inten_model.IntenGNN
    model.on_validation_epoch_end = on_validation_epoch_end
    model.configure_optimizers = constant_optimizers
    model.configure_gradient_clipping = clip_by_value


def setup(cli: FinetuneCLI) -> None:
    import pytorch_lightning as L

    torch.multiprocessing.set_sharing_strategy("file_system")
    logging.basicConfig(level=logging.INFO)
    patch_model()
    L.seed_everything(cli.seed, workers=True)


def load(cli: FinetuneCLI, path: Path):
    from ms_pred.iceberg import inten_model

    model = inten_model.IntenGNN.load_from_checkpoint(
        str(path), map_location="cpu", learning_rate=cli.learning_rate
    )
    model.warmup = cli.warmup
    assert model.adduct_embedder.shape[0] == SLOTS
    model.set_supported_conditions(ADDUCTS, INSTRUMENTS)
    return model


def train(cli: FinetuneCLI) -> None:
    from pytorch_lightning.callbacks import EarlyStopping

    setup(cli)
    model = load(cli, cli.intensity)
    found = training_loaders(cli, dict(model.hparams))
    model.isomer_read = IsomerRead(cli, dict(model.hparams))
    folder = cli.output / "checkpoints"
    steps = len(found["train"])
    fit = trainer(
        cli,
        folder,
        steps,
        max_epochs=cli.max_epochs,
        max_steps=cli.max_steps,
        check_val_every_n_epoch=1,
        callbacks=[
            EarlyStopping(
                monitor="val_rr",
                mode="max",
                patience=cli.patience,
                check_on_train_epoch_end=False,
            )
        ],
    )
    saved = sorted(folder.glob("*.ckpt"), key=lambda path: path.stat().st_mtime)
    resume = str(saved[-1]) if saved else None
    print(
        json.dumps(
            {
                "train": len(found["train"].dataset),
                "val": len(found["val"].dataset),
                "steps_per_epoch": steps,
                "resume": resume,
                "settings": cli.model_dump(mode="json"),
            }
        ),
        flush=True,
    )
    if resume is None:
        fit.validate(model, found["val"])
    fit.fit(model, found["train"], found["val"], ckpt_path=resume)


def read(cli: FinetuneCLI) -> None:
    setup(cli)
    path = cli.checkpoint or cli.intensity
    model = load(cli, path).cuda().eval()
    started = time.time()
    isomer = IsomerRead(cli, dict(model.hparams))
    torch.cuda.reset_peak_memory_stats()
    found = isomer.read(model)
    found |= {
        "checkpoint": str(path),
        "spectra": len(isomer.coverage.spectra),
        "seconds": round(time.time() - started, 1),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
    }
    target = cli.output / "reads"
    target.mkdir(parents=True, exist_ok=True)
    name = "start" if cli.checkpoint is None else cli.checkpoint.stem
    (target / f"{name}.json").write_text(json.dumps(found, indent=2))
    print(json.dumps(found, indent=2))


def cooldown(cli: FinetuneCLI) -> None:
    setup(cli)
    saved = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    model = load(cli, cli.checkpoint)
    found = training_loaders(cli, dict(model.hparams))
    model.isomer_read = IsomerRead(cli, dict(model.hparams))
    steps = cli.cooldown_steps or max(1, len(found["train"]) // 10)
    model.cooldown = (steps, saved["optimizer_states"][0])
    folder = cli.output / "cooldown" / cli.checkpoint.stem
    fit = trainer(cli, folder, len(found["train"]), max_steps=steps)
    print(json.dumps({"from": str(cli.checkpoint), "steps": steps}), flush=True)
    fit.fit(model, found["train"])
    fit.validate(model, found["val"])
    fit.save_checkpoint(folder / "final.ckpt")


def export(cli: FinetuneCLI) -> None:
    target = cli.output / "export"
    for part, source in (("gen", cli.generator), ("inten_contr", cli.checkpoint)):
        saved = torch.load(source, map_location="cpu", weights_only=False)
        kept = {
            key: value
            for key, value in saved.items()
            if key not in ("optimizer_states", "lr_schedulers", "loops", "callbacks")
        }
        (target / part).mkdir(parents=True, exist_ok=True)
        torch.save(kept, target / part / "best.ckpt")
    print(json.dumps({"generator": str(cli.generator), "intensity": str(cli.checkpoint)}))


if __name__ == "__main__":
    CliApp.run(FinetuneCLI)
