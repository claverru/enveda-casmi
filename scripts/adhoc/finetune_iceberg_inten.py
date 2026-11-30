import importlib.util
import json
import logging
import pathlib
import time
from datetime import timedelta
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.multiprocessing as mp
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe

ADDUCTS = ["[M+H]+", "[M+Na]+"]
INSTRUMENTS = ["Orbitrap", "QTOF"]
MAX_FORMULAE = 50
INTEN_THRESH = 0.001
MAX_NODES = 100
SHARD = "preds_inten"


class Engine(StrEnum):
    generate = "generate"
    train = "train"
    export = "export"


class FinetuneCLI(CLISettings):
    model_config = describe(
        "ICEBERG msg_all intensity fine-tune with ms-pred's own classes, in the "
        "CUDA environment outputs/experiments/forward-models/env-cuda (PYTHONPATH=src). "
        "generate: the released generator (predict_gen.py's canonicalization and "
        "predict_mol settings: threshold 0, 100 nodes) on each unique structure x "
        "energy x adduct x instrument of --data/rows.parquet, in shards of --shard "
        "conditions that a restart skips; each spectrum is written as its own entry "
        "of the shard's PredSpecDB with its target (raw_spec) built as "
        "01_assign_subformulae.py --use-all does (peaks up to precursor + 1, max-"
        "normalised, square root, top 50 above .001), the layout add_dag_intens.py "
        "writes, to --output/dags/preds_inten_shard<N>.hdf5. train: train_inten.py's "
        "tree processing and cosine loss from the released inten_contr weights, "
        "bf16 autocast, the gated graph convolution projected per node instead of "
        "per edge (same values), tree keys held in arrays, Adam at "
        "--learning-rate with ms-pred's warm-up and step decay, validation every "
        "--val-every steps on the val fold, early stopping, full-state checkpoints "
        "every --checkpoint-minutes and every epoch, resumes from last.ckpt. export: "
        "a ckpt folder (gen/ released, inten_contr/ fine-tuned) for "
        "enveda_casmi.iceberg.model.released_weights"
    )

    engine: Engine = Field(description="generate, train or export")
    data: Path = Field(description="Dataset folder of build_iceberg_finetune_data.py")
    output: Path = Field(description="Run folder")
    released: Path = Field(description="Folder with the released gen/ and inten_contr/")
    shard: int = Field(default=20000, description="Conditions per generation shard")
    shards: int | None = Field(default=None, description="Stop after this many shards")
    limit: int | None = Field(
        default=None, description="Use only --limit random structures (profiling)"
    )
    gen_batch: int = Field(default=128, description="Conditions per generator call")
    gen_atoms: int = Field(
        default=3584, description="Heavy atoms per generator call (count x largest)"
    )
    gen_workers: int = Field(default=4, description="GPU generation processes")
    batch_size: int = Field(default=32, description="Spectra per training step")
    learning_rate: float = Field(default=1e-4, description="Peak learning rate")
    lr_decay_rate: float = Field(default=0.825, description="Decay per 5,000 steps")
    warmup: int = Field(default=1000, description="Warm-up steps")
    max_epochs: int = Field(default=4, description="Epochs")
    max_steps: int = Field(default=-1, description="Step limit (profiling)")
    val_every: int = Field(default=5000, description="Validation interval in steps")
    patience: int = Field(default=4, description="Early-stopping validations")
    checkpoint_minutes: float = Field(default=15, description="Checkpoint interval")
    workers: int = Field(default=24, description="Training loader workers")
    precision: str = Field(default="bf16-mixed", description="Lightning precision")
    seed: int = Field(default=1, description="Seed")
    checkpoint: Path | None = Field(default=None, description="Checkpoint to export")

    def cli_cmd(self) -> None:
        torch.serialization.add_safe_globals([pathlib.PosixPath])
        {"generate": generate, "train": train, "export": export}[self.engine](self)


def assign_module(released: Path):
    path = (
        released.parents[1]
        / "ms-pred"
        / "data_scripts"
        / "forms"
        / "01_assign_subformulae.py"
    )
    spec = importlib.util.spec_from_file_location("assign_subformulae", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical(smiles: str) -> str | None:
    from ms_pred import common
    from rdkit import Chem

    mol = common.smi_inchi_round_mol(common.rm_stereo(smiles))
    return None if mol is None else Chem.MolToSmiles(mol)


def target(mzs, heights, count, precursor, adduct, ce, assign) -> list | None:
    from ms_pred import common

    peaks = np.stack([mzs[:count], heights[:count]], axis=1).astype(np.float64)
    key = f"{ce}"
    processed = common.process_spec_file(
        {"parentmass": precursor}, [(key, peaks)], merge_specs=False
    )
    if not processed or key not in processed:
        return None
    table = assign.get_output_dict(
        spec_name="",
        spec=processed[key],
        form="",
        mass_diff_type="ppm",
        mass_diff_thresh=10,
        inten_thresh=INTEN_THRESH,
        adduct_type=adduct,
        max_formulae=MAX_FORMULAE,
        use_all=True,
    )["output_tbl"]
    if table is None:
        return None
    return [list(pair) for pair in zip(table["mono_mass"], table["rel_inten"])]


WORKER = {}


def node_projected(self, graph, feat, etypes=None):
    import dgl.function as fn

    with graph.local_scope():
        feat = torch.cat(
            [feat, feat.new_zeros((feat.shape[0], self._out_feats - feat.shape[1]))], -1
        )
        weight = torch.cat([linear.weight for linear in self.linears])
        bias = torch.cat([linear.bias for linear in self.linears])
        source, _ = graph.edges()
        for _ in range(self._n_steps):
            projected = torch.nn.functional.linear(feat, weight, bias).view(
                len(feat), self._n_etypes, -1
            )
            graph.edata["m"] = projected[source.long(), etypes.long()]
            graph.update_all(fn.copy_e("m", "m"), fn.sum("m", "a"))
            feat = self.gru(graph.ndata.pop("a"), feat)
        return feat


def fast_ggnn() -> None:
    from ms_pred.nn_utils import dgl_modules

    dgl_modules.GatedGraphConv.forward = node_projected


def worker_init(released: str, fraction: float) -> None:
    from ms_pred.iceberg import gen_model

    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(1)
    torch.serialization.add_safe_globals([pathlib.PosixPath])
    model = gen_model.FragGNN.load_from_checkpoint(
        str(Path(released) / "gen" / "best.ckpt"), map_location="cpu"
    )
    model.eval()
    model.freeze()
    WORKER["model"] = model.to("cuda")
    WORKER["assign"] = assign_module(Path(released))


def worker_batch(job: dict) -> list:
    from ms_pred import common

    model = WORKER["model"]
    with torch.no_grad():
        pred, _ = model.predict_mol(
            job["smiles"],
            precursor_mz=job["precursor"],
            collision_eng=job["ce"],
            adduct=job["adduct"],
            instrument=job["instrument"],
            threshold=0.0,
            device="cuda",
            max_nodes=MAX_NODES,
            decode_final_step=True,
            canonical_root_smi=True,
        )
    out = []
    for index, spectra in enumerate(job["spectra"]):
        mask = pred["probs"][index] > 0
        fields = {
            "probs": pred["probs"][index][mask].cpu().numpy(),
            "brokens": pred["brokens"][index][mask].cpu().numpy().astype(np.int64),
            "masses_no_adduct": pred["masses_no_adduct"][index][mask].cpu().numpy(),
            "frag_form_vecs": pred["frag_form_vecs"][index][mask]
            .cpu()
            .numpy()
            .astype(np.int64),
            "frags": pred["frags"][index][mask].cpu().numpy(),
            "natoms": pred["natoms"][index].item(),
        }
        for name, mzs, heights, count, precursor in spectra:
            raw = target(
                mzs,
                heights,
                count,
                precursor,
                job["adduct"][index],
                job["ce"][index],
                WORKER["assign"],
            )
            if raw is None:
                continue
            spec = common.MassSpec(
                root_canonical_smiles=job["smiles"][index],
                collision_energy=float(job["ce"][index]),
                adduct=job["adduct"][index],
                instrument=job["instrument"][index],
                remark=None,
                **fields,
            )
            spec.meta["raw_spec"] = raw
            out.append((name, spec))
    return out


def conditions(cli: FinetuneCLI) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    rows = pl.read_parquet(cli.data / "rows.parquet").with_row_index("peaks")
    if cli.limit is not None:
        keep = rows["structure"].unique().sort().sample(cli.limit, seed=cli.seed)
        rows = rows.filter(pl.col("structure").is_in(keep.implode()))
    unique = rows.select("smiles").unique()
    cache = cli.output / "canonical.parquet"
    known = (
        pl.read_parquet(cache)
        if cache.exists()
        else pl.DataFrame(
            schema={"smiles": pl.String, "canonical": pl.String, "atoms": pl.Int32}
        )
    )
    missing = unique.join(known, on="smiles", how="anti")["smiles"].to_list()
    if missing:
        from rdkit import Chem

        with mp.get_context("fork").Pool(16) as pool:
            found = list(
                tqdm(
                    pool.imap(canonical, missing, chunksize=256),
                    total=len(missing),
                    desc="canonical",
                )
            )
        atoms = [
            None if text is None else Chem.MolFromSmiles(text).GetNumAtoms()
            for text in found
        ]
        known = pl.concat(
            [
                known,
                pl.DataFrame(
                    {"smiles": missing, "canonical": found, "atoms": atoms},
                    schema={
                        "smiles": pl.String,
                        "canonical": pl.String,
                        "atoms": pl.Int32,
                    },
                ),
            ]
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        known.write_parquet(cache)
    rows = rows.join(known, on="smiles").filter(pl.col("canonical").is_not_null())
    groups = (
        rows.group_by("canonical", "ce", "adduct", "instrument")
        .agg(
            "atoms",
            pl.col("peaks"),
            pl.col("spec"),
            pl.col("precursor_mz"),
            pl.col("count"),
        )
        .with_columns(pl.col("atoms").list.first())
        .sort("canonical", "ce", "adduct", "instrument")
        .sample(fraction=1.0, shuffle=True, seed=cli.seed)
        .with_row_index("condition")
    )
    mzs = np.load(cli.data / "mzs.npy", mmap_mode="r")
    heights = np.load(cli.data / "intensities.npy", mmap_mode="r")
    return groups, mzs, heights


def shard_jobs(part: pl.DataFrame, mzs, heights, batch: int, budget: int) -> list[dict]:
    part = part.sort("atoms")
    atoms = part["atoms"].to_numpy()
    bounds, start = [], 0
    while start < part.height:
        stop = start + 1
        while (
            stop < part.height
            and stop - start < batch
            and (stop + 1 - start) * atoms[stop] <= budget
        ):
            stop += 1
        bounds.append((start, stop))
        start = stop
    jobs = []
    for start, stop in bounds:
        chunk = part.slice(start, stop - start)
        spectra = []
        for peaks, specs, precursors, counts in zip(
            chunk["peaks"], chunk["spec"], chunk["precursor_mz"], chunk["count"]
        ):
            peaks = peaks.to_numpy()
            spectra.append(
                [
                    (
                        name,
                        np.array(mzs[index]),
                        np.array(heights[index]),
                        int(count),
                        float(precursor),
                    )
                    for name, index, count, precursor in zip(
                        specs, peaks, counts, precursors
                    )
                ]
            )
        jobs.append(
            {
                "smiles": chunk["canonical"].to_list(),
                "ce": [float(value) for value in chunk["ce"]],
                "precursor": [values[0] for values in chunk["precursor_mz"].to_list()],
                "adduct": chunk["adduct"].to_list(),
                "instrument": chunk["instrument"].to_list(),
                "spectra": spectra,
            }
        )
    return jobs


def generate(cli: FinetuneCLI) -> None:
    from ms_pred import common

    groups, mzs, heights = conditions(cli)
    folder = cli.output / "dags"
    folder.mkdir(parents=True, exist_ok=True)
    total = (groups.height + cli.shard - 1) // cli.shard
    todo = [
        index
        for index in range(total)
        if not (folder / f"{SHARD}_shard{index:03d}.hdf5").exists()
    ][: cli.shards]
    print(f"{groups.height} conditions, {total} shards, {len(todo)} to run", flush=True)
    context = mp.get_context("spawn")
    with context.Pool(
        cli.gen_workers,
        initializer=worker_init,
        initargs=(str(cli.released), 0.9 / cli.gen_workers),
    ) as pool:
        for index in todo:
            started = time.time()
            part = groups.slice(index * cli.shard, cli.shard)
            jobs = shard_jobs(part, mzs, heights, cli.gen_batch, cli.gen_atoms)
            temporary = folder / f"partial-{index:03d}.hdf5"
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
            written, writing = 0, 0.0
            for out in tqdm(
                pool.imap_unordered(worker_batch, jobs),
                total=len(jobs),
                desc=f"shard {index}",
            ):
                mark = time.time()
                for name, spec in out:
                    database.write(name, spec)
                    written += 1
                writing += time.time() - mark
            database.close()
            temporary.rename(folder / f"{SHARD}_shard{index:03d}.hdf5")
            print(
                json.dumps(
                    {
                        "shard": index,
                        "conditions": part.height,
                        "spectra": int(part["spec"].list.len().sum()),
                        "written": written,
                        "seconds": round(time.time() - started, 1),
                        "writing": round(writing, 1),
                    }
                ),
                flush=True,
            )


class CompactTrees(torch.utils.data.Dataset):
    def __init__(self, source, paths: list[Path], spec_shards: dict[str, int]):
        self.processor = source.tree_processor
        self.paths = paths
        self.databases: dict[int, object] = {}
        names = source.spec_names
        self.names = np.array(names)
        self.specs = np.array(
            [source.name_to_dict[name]["magma_file"][0] for name in names]
        )
        self.shards = np.array(
            [spec_shards[str(spec)] for spec in self.specs], dtype=np.int32
        )
        self.energies = np.array(
            [source.name_to_dict[name]["magma_file"][1] for name in names]
        )
        self.adducts = np.array([source.name_to_adducts[name] for name in names])
        self.precursors = np.array([source.name_to_precursors[name] for name in names])
        self.instruments = np.array(
            [source.name_to_instruments[name] for name in names]
        )

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict:
        from ms_pred import common

        shard = int(self.shards[index])
        database = self.databases.get(shard)
        if database is None:
            database = common.PredSpecDB(self.paths[shard])
            self.databases[shard] = database
        spec = database.read(str(self.specs[index]), str(self.energies[index]), None)
        found = {
            "name": str(self.names[index]),
            "adduct": int(self.adducts[index]),
            "precursor": float(self.precursors[index]),
            "instrument": int(self.instruments[index]),
        }
        found.update(self.processor.process_tree_inten(spec)["dgl_tree"])
        return found


def datasets(cli: FinetuneCLI, hparams: dict):
    from ms_pred import common
    from ms_pred.iceberg import dag_data

    labels = pd.read_csv(cli.data / "labels.tsv", sep="\t")
    folds = pd.read_csv(cli.data / "splits" / "split.tsv", sep="\t")
    labels = labels.merge(folds, on="spec")
    dags_dir = cli.output / "dags"
    merged = dags_dir / f"{SHARD}.hdf5"
    paths = [merged] if merged.exists() else sorted(dags_dir.glob(f"{SHARD}_shard*.hdf5"))
    if not paths:
        raise FileNotFoundError(f"no {SHARD} hdf5 files under {dags_dir}")
    spec_shards: dict[str, int] = {}
    for shard_idx, path in enumerate(paths):
        db = common.PredSpecDB(path)
        for name in db.get_all_names():
            spec_shards[name] = shard_idx
        db.close()
    energies = pl.read_parquet(cli.data / "rows.parquet", columns=["spec", "ce"])
    keys = {
        f"{name}_collision {energy}": (name, str(energy), None)
        for name, energy in energies.iter_rows()
        if name in spec_shards
    }
    processor = dag_data.TreeProcessor(
        pe_embed_k=hparams["pe_embed_k"],
        root_encode=hparams["root_encode"],
        binned_targs=hparams["binned_targs"],
        add_hs=hparams["add_hs"],
        embed_elem_group=hparams["embed_elem_group"],
    )
    found = {}
    for fold in ("train", "val"):
        found[fold] = CompactTrees(
            dag_data.IntenDataset(
                labels[labels["Fold"] == fold].drop(columns="Fold"),
                magma_h5=paths[0],
                magma_map=keys,
                num_workers=cli.workers,
                tree_processor=processor,
            ),
            paths,
            spec_shards,
        )
    return found


def train(cli: FinetuneCLI) -> None:
    import pytorch_lightning as L
    from ms_pred.iceberg import dag_data, inten_model
    from pytorch_lightning.callbacks import (
        EarlyStopping,
        LearningRateMonitor,
        ModelCheckpoint,
    )
    from pytorch_lightning.loggers import CSVLogger
    from torch.utils.data import DataLoader

    torch.multiprocessing.set_sharing_strategy("file_system")
    logging.basicConfig(level=logging.INFO)
    fast_ggnn()
    L.seed_everything(cli.seed, workers=True)
    released = cli.released / "inten_contr" / "best.ckpt"
    model = inten_model.IntenGNN.load_from_checkpoint(
        str(released),
        map_location="cpu",
        learning_rate=cli.learning_rate,
        lr_decay_rate=cli.lr_decay_rate,
        warmup=cli.warmup,
    )
    model.set_supported_conditions(ADDUCTS, INSTRUMENTS)
    found = datasets(cli, dict(model.hparams))
    collate = dag_data.IntenDataset.get_collate_fn()
    loaders = {
        fold: DataLoader(
            found[fold],
            num_workers=cli.workers if fold == "train" else max(1, cli.workers // 4),
            collate_fn=collate,
            shuffle=fold == "train",
            batch_size=cli.batch_size,
            persistent_workers=cli.workers > 0,
            pin_memory=True,
            multiprocessing_context="fork" if cli.workers > 0 else None,
            prefetch_factor=4 if cli.workers > 0 else None,
        )
        for fold in ("train", "val")
    }
    folder = cli.output / "checkpoints"
    timed = ModelCheckpoint(
        dirpath=folder,
        filename="step-{step}",
        train_time_interval=timedelta(minutes=cli.checkpoint_minutes),
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    epochs = ModelCheckpoint(
        dirpath=folder,
        filename="epoch-{epoch}-step-{step}",
        every_n_train_steps=len(loaders["train"]),
        save_top_k=-1,
        auto_insert_metric_name=False,
    )
    best = ModelCheckpoint(
        dirpath=folder, filename="best", monitor="val_loss", save_top_k=1
    )
    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        precision=cli.precision,
        max_epochs=cli.max_epochs,
        max_steps=cli.max_steps,
        val_check_interval=min(cli.val_every, len(loaders["train"])),
        check_val_every_n_epoch=None if cli.val_every < len(loaders["train"]) else 1,
        gradient_clip_val=5,
        gradient_clip_algorithm="value",
        logger=CSVLogger(
            cli.output, name="metrics", version=time.strftime("launch-%Y%m%d-%H%M%S")
        ),
        callbacks=[
            timed,
            epochs,
            best,
            EarlyStopping(monitor="val_loss", patience=cli.patience),
            LearningRateMonitor("step"),
        ],
        log_every_n_steps=100,
        num_sanity_val_steps=0,
        enable_model_summary=False,
    )
    saved = sorted(
        (path for path in folder.glob("*.ckpt") if path.name != "best.ckpt"),
        key=lambda path: path.stat().st_mtime,
    )
    resume = str(saved[-1]) if saved else None
    print(
        json.dumps(
            {
                "train": len(found["train"]),
                "val": len(found["val"]),
                "steps_per_epoch": len(loaders["train"]),
                "resume": resume,
                "settings": cli.model_dump(mode="json"),
            }
        ),
        flush=True,
    )
    if resume is None:
        trainer.validate(model, loaders["val"])
    trainer.fit(model, loaders["train"], loaders["val"], ckpt_path=resume)


def export(cli: FinetuneCLI) -> None:
    target_folder = cli.output / "export"
    for part in ("gen", "inten_contr"):
        (target_folder / part).mkdir(parents=True, exist_ok=True)
    gen = target_folder / "gen" / "best.ckpt"
    if not gen.exists():
        gen.symlink_to((cli.released / "gen" / "best.ckpt").resolve())
    saved = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    kept = {
        key: value
        for key, value in saved.items()
        if key not in ("optimizer_states", "lr_schedulers", "loops", "callbacks")
    }
    torch.save(kept, target_folder / "inten_contr" / "best.ckpt")
    print(json.dumps({"checkpoint": str(cli.checkpoint), "step": saved["global_step"]}))


if __name__ == "__main__":
    CliApp.run(FinetuneCLI)
