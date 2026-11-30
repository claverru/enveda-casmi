import json
import logging
import pathlib
import sys
import time
from datetime import timedelta
from enum import StrEnum
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

ADDUCTS = [
    "[M+H]+",
    "[M-H]-",
    "[M+CHO2]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M-H2O+H]+",
    "[M+K]+",
    "[M+H-2H2O]+",
    "[M-H2O-H]-",
]
INSTRUMENTS = ["Orbitrap", "QTOF"]
SLOTS = 14
PPM = 20e-6
READ_BATCH = 128
READ_ATOMS = 2048
REOPEN = 1000
FLAGS = (
    "probs",
    "masses",
    "masses_no_adduct",
    "intens",
    "brokens",
    "frag_form_vecs",
    "frags",
    "binned_spec",
)


class Engine(StrEnum):
    train = "train"
    read = "read"
    cooldown = "cooldown"
    export = "export"


class FinetuneCLI(CLISettings):
    model_config = describe(
        "ICEBERG msg_all fragment-generator fine-tune on the MAGMa trees of "
        "claverru/casmi-magma-labels, in the CUDA environment "
        "outputs/experiments/forward-models/env-cuda (PYTHONPATH=src and ms-pred's "
        "src). Trees are read from the five shards (files held open and reopened "
        "every 1,000 reads, since open handles grow 40 MB a 1,000 reads; one group "
        "lookup a tree, PredSpecDB's decoding) by the keys of build_iceberg_gen_data.py "
        "and featurized by ms-pred's TreeProcessor without the random-walk encodings, "
        "which the forward computes on the GPU as batched dense powers of each "
        "graph's bond-type-weighted transition matrix. The "
        "training forward is FragGNN's with node, fragment and sample index vectors "
        "built in the collate instead of repeat_interleave, DGL pooling and padding "
        "(no host syncs), the gated graph convolution with edges sorted by bond type "
        "(one projection per edge, one host sync a call), bf16 autocast, fused Adam "
        "with value clipping done directly, and BCE with logits in fp32 "
        "over every fragment atom. train: "
        "from the released gen weights, ms-pred's warm-up to a constant "
        "--learning-rate, validation (overall and per adduct) before training and at "
        "every epoch, full checkpoints every epoch and every --checkpoint-minutes, "
        "read: the coverage gap of --checkpoint (released weights when unset) to "
        "reads/. Validation also runs the coverage read: ms-pred's generation (100 "
        "nodes, fp32) for each read.parquet spectrum's truth and same-formula decoys, "
        "fragment m/z at every hydrogen shift the intensity network allows, with the "
        "adduct or the bare charge; the share of the spectrum's processed intensity "
        "within 20 ppm; val_gap is truth minus the decoys' mean. Training "
        "stops after --patience epochs without a better val_gap, resumes "
        "from last.ckpt. cooldown: from --checkpoint (weights and Adam state), a "
        "linear decay to zero over --cooldown-steps, then validation and "
        "cooldown/final.ckpt. export: weights-only gen/best.ckpt"
    )

    engine: Engine = Field(description="train, cooldown or export")
    data: Path = Field(description="Dataset folder of build_iceberg_gen_data.py")
    labels: Path = Field(description="claverru/casmi-magma-labels dataset folder")
    output: Path = Field(description="Run folder")
    released: Path = Field(description="Folder with the released gen/")
    batch_size: int = Field(default=32, description="Spectra per training step")
    learning_rate: float = Field(default=1e-4, description="Constant learning rate")
    warmup: int = Field(default=1000, description="Warm-up steps")
    max_epochs: int = Field(default=12, description="Epoch limit")
    max_steps: int = Field(default=-1, description="Step limit (profiling)")
    patience: int = Field(default=1, description="Epochs without a better coverage gap")
    checkpoint_minutes: float = Field(default=15, description="Checkpoint interval")
    workers: int = Field(default=20, description="Training loader workers")
    limit: int | None = Field(
        default=None, description="Use only --limit random training spectra (profiling)"
    )
    checkpoint: Path | None = Field(
        default=None, description="Epoch checkpoint for cooldown or export"
    )
    cooldown_steps: int | None = Field(
        default=None, description="Cooldown steps; a tenth of an epoch when unset"
    )
    seed: int = Field(default=1, description="Seed")

    def cli_cmd(self) -> None:
        torch.serialization.add_safe_globals([pathlib.PosixPath])
        {"train": train, "read": read, "cooldown": cooldown, "export": export}[
            self.engine
        ](self)


def read_tree(group):
    from ms_pred import common
    from ms_pred import nn_utils
    from ms_pred.common import chem_utils

    found = dict(group.attrs.items())
    assert found.pop("override")
    found.pop("pulled_atoms", None)
    flags = {key: bool(found.get(key, False)) for key in FLAGS}
    floats = group["f"][()] if "f" in group else None
    rows = int(found.get("main_rows", floats.shape[0] if floats is not None else 0))
    column = 0
    for key in ("probs", "masses", "masses_no_adduct", "intens"):
        if flags[key]:
            found[key] = floats[:rows, column]
            column += 1
    unsigned = group["u"][()] if "u" in group else None
    column = 0
    if flags["brokens"]:
        found["brokens"] = unsigned[:rows, column]
        column += 1
    if flags["frag_form_vecs"]:
        found["frag_form_vecs"] = unsigned[:rows, column : column + chem_utils.ELEMENT_DIM]
        column += chem_utils.ELEMENT_DIM
    if flags["frags"]:
        width = -(-found["frag_bits"] // 8)
        found["frags"] = nn_utils.decode_bin_from_uint8(
            unsigned[:rows, column : column + width], found["frag_bits"]
        )
    assert not flags["binned_spec"]
    return common.MassSpec(**found)


class Trees(torch.utils.data.Dataset):
    def __init__(self, rows: pl.DataFrame, labels: Path, processor):
        from ms_pred import common

        self.processor = processor
        self.labels = labels
        self.files = None
        self.reads = 0
        self.shards = rows["shard"].to_numpy()
        self.specs = rows["spec"].to_numpy()
        self.energies = np.array(
            [float(key.split(" ")[1]) for key in rows["ce_key"].to_list()]
        )
        self.adducts = np.array(
            [common.ion2onehot_pos[name] for name in rows["ionization"].to_list()]
        )
        self.groups = np.array(
            [ADDUCTS.index(name) for name in rows["ionization"].to_list()]
        )
        self.instruments = np.array(
            [common.instrument2onehot_pos[name] for name in rows["instrument"].to_list()]
        )

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, index: int) -> dict | None:
        import h5py

        self.reads += 1
        if self.files is not None and self.reads % REOPEN == 0:
            for handle in self.files.values():
                handle.close()
            self.files = None
        if self.files is None:
            self.files = {
                shard: h5py.File(
                    self.labels / f"shard-{shard}" / "magma_outputs" / "magma_tree.hdf5",
                    "r",
                )
                for shard in np.unique(self.shards)
            }
        group = self.files[self.shards[index]][
            f"{self.specs[index]}/collision {self.energies[index]:.0f}"
        ]
        tree = self.processor.process_tree_gen(read_tree(group))["dgl_tree"]
        if not tree["dgl_frags"]:
            return None
        tree.update(
            adduct=int(self.adducts[index]),
            group=int(self.groups[index]),
            instrument=int(self.instruments[index]),
            collision_energy=float(self.energies[index]),
        )
        return tree


def collate(items: list) -> dict:
    import dgl

    items = [item for item in items if item is not None]
    frags = [graph for item in items for graph in item["dgl_frags"]]
    frag_atoms = np.array([graph.num_nodes() for graph in frags])
    root_atoms = np.array([item["root_repr"].num_nodes() for item in items])
    local = lambda sizes: torch.from_numpy(
        np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    )
    per_sample = np.array([len(item["dgl_frags"]) for item in items])
    inds = np.repeat(np.arange(len(items)), per_sample)
    return {
        "root_reprs": dgl.batch([item["root_repr"] for item in items]),
        "frag_graphs": dgl.batch(frags),
        "inds": torch.from_numpy(inds),
        "frag_of_node": torch.from_numpy(np.repeat(np.arange(len(frags)), frag_atoms)),
        "root_of_node": torch.from_numpy(
            np.repeat(np.arange(len(items)), root_atoms)
        ),
        "frag_local": local(frag_atoms),
        "root_local": local(root_atoms),
        "frag_size": int(frag_atoms.max()),
        "root_size": int(root_atoms.max()),
        "frag_counts": torch.from_numpy(frag_atoms).float(),
        "root_counts": torch.from_numpy(root_atoms).float(),
        "node_targets": torch.cat([t for item in items for t in item["targs"]]).float(),
        "node_groups": torch.from_numpy(
            np.repeat(np.array([item["group"] for item in items])[inds], frag_atoms)
        ),
        "broken_bonds": torch.from_numpy(
            np.concatenate([item["max_broken"] for item in items])
        ),
        "adducts": torch.tensor([item["adduct"] for item in items]),
        "instruments": torch.tensor([item["instrument"] for item in items]),
        "collision_engs": torch.tensor(
            [item["collision_energy"] for item in items], dtype=torch.float32
        ),
        "root_form_vecs": torch.from_numpy(
            np.array([item["root_form_vec"] for item in items])
        ).long(),
        "frag_form_vecs": torch.from_numpy(
            np.array([vec for item in items for vec in item["form_vecs"]])
        ).long(),
        "spectra": len(items),
    }


def typed_convolution(self, graph, feat, etypes=None):
    source, target = graph.edges()
    order = torch.argsort(etypes)
    counts = torch.bincount(etypes, minlength=self._n_etypes).tolist()
    source, target = source[order].long(), target[order].long()
    feat = torch.cat(
        [feat, feat.new_zeros((feat.shape[0], self._out_feats - feat.shape[1]))], -1
    )
    for _ in range(self._n_steps):
        parts, start = [], 0
        for linear, count in zip(self.linears, counts):
            if count:
                parts.append(linear(feat[source[start : start + count]]))
            start += count
        messages = torch.cat(parts)
        total = messages.new_zeros(feat.shape, dtype=torch.float32)
        total.index_add_(0, target, messages.float())
        feat = self.gru(total, feat)
    return feat


def walk_encoding(graph, graph_of_node, local, graphs: int, size: int, steps: int):
    source, target = graph.edges()
    source, target = source.long(), target.long()
    weight = graph.edata["e_ind"].float()
    total = weight.new_zeros(graph.num_nodes()).index_add_(0, source, weight)
    value = weight / (total[source] + 1e-30)
    adjacency = weight.new_zeros((graphs, size, size))
    adjacency[graph_of_node[source], local[source], local[target]] = value
    power, diagonals = adjacency, [adjacency.diagonal(dim1=1, dim2=2)]
    for _ in range(steps - 1):
        power = torch.bmm(power, adjacency)
        diagonals.append(power.diagonal(dim1=1, dim2=2))
    return torch.stack(diagonals, -1)[graph_of_node, local]


def mean_pool(values, index, counts):
    total = values.new_zeros((len(counts), values.shape[1]), dtype=torch.float32)
    total.index_add_(0, index, values.float())
    return total / counts[:, None]


def logits(self, batch: dict):
    root, graphs = batch["root_reprs"], batch["frag_graphs"]
    inds, frag_of_node = batch["inds"], batch["frag_of_node"]
    energies = batch["collision_engs"]
    ratio = energies[:, None] / self.collision_embedder_denominators[None, :]
    collision = torch.cat((torch.sin(ratio), torch.cos(ratio)), dim=1)
    collision = torch.where(
        torch.isnan(collision), self.collision_embed_merged[None, :], collision
    )
    conditions = torch.cat(
        [
            self.adduct_embedder[batch["adducts"].long()],
            collision,
            self.instrument_embedder[batch["instruments"].long()],
        ],
        -1,
    )
    steps = self.hparams["pe_embed_k"]
    with torch.autocast("cuda", enabled=False):
        root_walks = walk_encoding(
            root,
            batch["root_of_node"],
            batch["root_local"],
            len(batch["root_counts"]),
            batch["root_size"],
            steps,
        )
        frag_walks = walk_encoding(
            graphs,
            frag_of_node,
            batch["frag_local"],
            len(batch["frag_counts"]),
            batch["frag_size"],
            steps,
        )
    with root.local_scope():
        root.ndata["h"] = torch.cat(
            [root.ndata["h"], root_walks, conditions[batch["root_of_node"]]], -1
        )
        root_embeddings = mean_pool(
            self.root_module(root), batch["root_of_node"], batch["root_counts"]
        )
    node_sample = inds[frag_of_node]
    with graphs.local_scope():
        graphs.ndata["h"] = torch.cat(
            [graphs.ndata["h"], frag_walks, conditions[node_sample]], -1
        ).float()
        frag_embeddings = self.gnn(graphs)
    average = mean_pool(frag_embeddings, frag_of_node, batch["frag_counts"])
    root_atoms = root_embeddings[node_sample]
    broken = torch.clamp(batch["broken_bonds"], max=self.broken_clamp)
    pieces = [
        root_atoms,
        root_atoms - average[frag_of_node],
        frag_embeddings,
        self.broken_onehot[broken.long()][frag_of_node],
    ]
    if self.encode_forms:
        frag_forms = batch["frag_form_vecs"]
        diffs = batch["root_form_vecs"][inds] - frag_forms
        pieces.extend(
            [self.embedder(frag_forms)[frag_of_node], self.embedder(diffs)[frag_of_node]]
        )
    return self.output_map(torch.cat(pieces, dim=1)).squeeze(-1).float()


def node_losses(self, batch: dict):
    values = logits(self, batch)
    with torch.autocast("cuda", enabled=False):
        return F.binary_cross_entropy_with_logits(
            values, batch["node_targets"], reduction="none"
        )


def training_step(self, batch, batch_idx):
    loss = node_losses(self, batch).mean()
    self.log("train_loss", loss, on_step=True, on_epoch=True, batch_size=batch["spectra"])
    return loss


def validation_step(self, batch, batch_idx):
    losses = node_losses(self, batch)
    self.val_sums.index_add_(0, batch["node_groups"], losses.double())
    self.val_counts.index_add_(
        0, batch["node_groups"], torch.ones_like(losses, dtype=torch.float64)
    )


def on_validation_epoch_start(self):
    self.val_sums = torch.zeros(len(ADDUCTS), dtype=torch.float64, device=self.device)
    self.val_counts = torch.zeros_like(self.val_sums)


def on_validation_epoch_end(self):
    sums, counts = self.val_sums.cpu(), self.val_counts.cpu()
    self.log("val_loss", float(sums.sum() / counts.sum()))
    for index, name in enumerate(ADDUCTS):
        if counts[index] > 0:
            self.log(f"val_loss {name}", float(sums[index] / counts[index]))
    if getattr(self, "coverage", None) is not None:
        for name, value in self.coverage.read(self).items():
            self.log(name, value)


class Coverage:
    def __init__(self, path: Path):
        from finetune_iceberg_inten import canonical
        from rdkit import Chem

        read = pl.read_parquet(path)
        texts = sorted(set(read["candidates"].explode().to_list()))
        found = {text: canonical(text) for text in texts}
        self.spectra, keys = [], {}
        for row in read.iter_rows(named=True):
            names = [found[text] for text in row["candidates"]]
            if names[0] is None:
                continue
            indices = []
            for name in names:
                if name is None:
                    continue
                key = (name, row["ce"], row["ionization"], row["instrument"])
                if key not in keys:
                    keys[key] = (len(keys), row["precursor"])
                indices.append(keys[key][0])
            if len(indices) < 2:
                continue
            self.spectra.append(
                (
                    row["ionization"],
                    np.array(indices),
                    np.array(row["peak_mzs"]),
                    np.array(row["peak_heights"]),
                    np.array(row["raw_mzs"]),
                    np.array(row["raw_heights"]),
                )
            )
        atoms = {name: Chem.MolFromSmiles(name).GetNumAtoms() for name in found.values() if name}
        self.conditions = sorted(
            [(index, key, precursor) for key, (index, precursor) in keys.items()],
            key=lambda item: atoms[item[1][0]],
        )
        sizes = [atoms[key[0]] for _, key, _ in self.conditions]
        self.batches, start = [], 0
        while start < len(sizes):
            stop = start + 1
            while (
                stop < len(sizes)
                and stop - start < READ_BATCH
                and (stop + 1 - start) * sizes[stop] <= READ_ATOMS
            ):
                stop += 1
            self.batches.append((start, stop))
            start = stop

    def spectra_mzs(self, model) -> list:
        from ms_pred import common

        hydrogen = common.ELEMENT_TO_MASS["H"]
        column = common.element_to_ind["H"]
        shifts = np.arange(-6, 7)
        found = [None] * len(self.conditions)
        torch.cuda.empty_cache()
        for start, stop in self.batches:
            chunk = self.conditions[start:stop]
            with torch.no_grad():
                pred, _ = model.predict_mol(
                    [key[0] for _, key, _ in chunk],
                    precursor_mz=[precursor for _, _, precursor in chunk],
                    collision_eng=[key[1] for _, key, _ in chunk],
                    adduct=[key[2] for _, key, _ in chunk],
                    instrument=[key[3] for _, key, _ in chunk],
                    threshold=0.0,
                    device=model.device,
                    max_nodes=100,
                    decode_final_step=True,
                    canonical_root_smi=True,
                )
            for position, (index, key, _) in enumerate(chunk):
                mask = pred["probs"][position] > 0
                masses = pred["masses_no_adduct"][position][mask].cpu().numpy()
                brokens = pred["brokens"][position][mask].cpu().numpy()
                hydrogens = pred["frag_form_vecs"][position][mask][:, column].cpu().numpy()
                low = -np.minimum(brokens, hydrogens)
                valid = (shifts[None, :] >= low[:, None]) & (shifts[None, :] <= brokens[:, None])
                shifted = (masses[:, None] + shifts[None, :] * hydrogen)[valid]
                charge = (
                    -common.ELECTRON_MASS
                    if common.is_positive_adduct(key[2])
                    else common.ELECTRON_MASS
                )
                found[index] = np.unique(
                    np.concatenate([shifted + common.ion2mass[key[2]], shifted + charge])
                )
            del pred
        torch.cuda.empty_cache()
        return found

    def read(self, model) -> dict:
        mzs = self.spectra_mzs(model)
        gaps, ranks, truths, by_adduct = [], [], [], {}
        for adduct, indices, peaks, heights, _, _ in self.spectra:
            covered = []
            for index in indices:
                candidate = mzs[index]
                if len(candidate) == 0:
                    covered.append(0.0)
                    continue
                place = np.clip(np.searchsorted(candidate, peaks), 1, len(candidate) - 1)
                nearest = np.minimum(
                    np.abs(candidate[place] - peaks), np.abs(candidate[place - 1] - peaks)
                )
                if len(candidate) == 1:
                    nearest = np.abs(candidate[0] - peaks)
                covered.append(float(heights[nearest <= PPM * peaks].sum() / heights.sum()))
            covered = np.array(covered)
            gap = covered[0] - covered[1:].mean()
            gaps.append(gap)
            truths.append(covered[0])
            ranks.append(
                1.0
                / (1 + (covered[1:] > covered[0]).sum() + 0.5 * (covered[1:] == covered[0]).sum())
            )
            by_adduct.setdefault(adduct, []).append(gap)
        out = {
            "val_gap": float(np.mean(gaps)),
            "val_cover_rr": float(np.mean(ranks)),
            "val_truth_cover": float(np.mean(truths)),
        }
        for adduct, values in by_adduct.items():
            out[f"val_gap {adduct}"] = float(np.mean(values))
        return out


def constant_optimizers(self):
    optimizer = torch.optim.Adam(
        self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay, fused=True
    )
    if getattr(self, "cooldown", None):
        from enveda_casmi.training.runs import resumed_optimizer

        steps, state = self.cooldown
        resumed_optimizer(optimizer, state)
        rate = lambda step: max(0.0, 1.0 - step / steps)
    else:
        warmup = self.warmup
        rate = lambda step: 1 - np.exp(-step / warmup) if step < warmup else 1.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=rate)
    return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
    }


def clip_by_value(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    torch.nn.utils.clip_grad_value_(parameters, gradient_clip_val)


def patch_model() -> None:
    from ms_pred.iceberg import gen_model
    from ms_pred.nn_utils import dgl_modules

    dgl_modules.GatedGraphConv.forward = typed_convolution
    model = gen_model.FragGNN
    model.training_step = training_step
    model.validation_step = validation_step
    model.on_validation_epoch_start = on_validation_epoch_start
    model.on_validation_epoch_end = on_validation_epoch_end
    model.configure_optimizers = constant_optimizers
    model.configure_gradient_clipping = clip_by_value


def load(cli: FinetuneCLI, path: Path):
    from ms_pred.iceberg import gen_model

    model = gen_model.FragGNN.load_from_checkpoint(
        str(path), map_location="cpu", learning_rate=cli.learning_rate, warmup=cli.warmup
    )
    assert model.adduct_embedder.shape[0] == SLOTS
    model.set_supported_conditions(ADDUCTS, INSTRUMENTS)
    return model


def loaders(cli: FinetuneCLI, hparams: dict) -> dict:
    from ms_pred.iceberg import dag_data
    from torch.utils.data import DataLoader

    processor = dag_data.TreeProcessor(
        pe_embed_k=0,
        root_encode=hparams["root_encode"],
        add_hs=hparams["add_hs"],
        embed_elem_group=hparams["embed_elem_group"],
    )
    rows = pl.read_parquet(cli.data / "rows.parquet")
    found = {}
    for fold in ("train", "val"):
        part = rows.filter(pl.col("fold") == fold)
        if fold == "train" and cli.limit is not None:
            part = part.sample(cli.limit, seed=cli.seed)
        found[fold] = DataLoader(
            Trees(part, cli.labels, processor),
            num_workers=cli.workers if fold == "train" else max(1, cli.workers // 2),
            collate_fn=collate,
            shuffle=fold == "train",
            batch_size=cli.batch_size,
            persistent_workers=False,
            pin_memory=True,
            multiprocessing_context="fork",
            prefetch_factor=4,
        )
    return found


def trainer(cli: FinetuneCLI, folder: Path, steps_per_epoch: int, **settings):
    import pytorch_lightning as L
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger

    callbacks = [
        ModelCheckpoint(
            dirpath=folder,
            filename="step-{step}",
            train_time_interval=timedelta(minutes=cli.checkpoint_minutes),
            save_top_k=1,
            save_last=True,
            auto_insert_metric_name=False,
        ),
        ModelCheckpoint(
            dirpath=folder,
            filename="epoch-{epoch}-step-{step}",
            every_n_train_steps=steps_per_epoch,
            save_top_k=-1,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor("step"),
    ] + settings.pop("callbacks", [])
    return L.Trainer(
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        gradient_clip_val=5,
        gradient_clip_algorithm="value",
        logger=CSVLogger(
            folder.parent, name="metrics", version=time.strftime("%Y%m%d-%H%M%S")
        ),
        callbacks=callbacks,
        log_every_n_steps=500,
        num_sanity_val_steps=0,
        enable_model_summary=False,
        **settings,
    )


def setup(cli: FinetuneCLI) -> None:
    import pytorch_lightning as L

    torch.multiprocessing.set_sharing_strategy("file_system")
    logging.basicConfig(level=logging.INFO)
    patch_model()
    L.seed_everything(cli.seed, workers=True)


def train(cli: FinetuneCLI) -> None:
    from pytorch_lightning.callbacks import EarlyStopping

    setup(cli)
    model = load(cli, cli.released / "gen" / "best.ckpt")
    model.coverage = Coverage(cli.data / "read.parquet")
    found = loaders(cli, dict(model.hparams))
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
                monitor="val_gap",
                mode="max",
                patience=cli.patience,
                check_on_train_epoch_end=False,
            )
        ],
    )
    saved = sorted(
        (path for path in folder.glob("*.ckpt")), key=lambda path: path.stat().st_mtime
    )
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


def cooldown(cli: FinetuneCLI) -> None:
    setup(cli)
    saved = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    model = load(cli, cli.checkpoint)
    model.coverage = Coverage(cli.data / "read.parquet")
    found = loaders(cli, dict(model.hparams))
    steps = cli.cooldown_steps or max(1, len(found["train"]) // 10)
    model.cooldown = (steps, saved["optimizer_states"][0])
    folder = cli.output / "cooldown" / cli.checkpoint.stem
    fit = trainer(cli, folder, len(found["train"]), max_steps=steps)
    print(json.dumps({"from": str(cli.checkpoint), "steps": steps}), flush=True)
    fit.fit(model, found["train"])
    fit.validate(model, found["val"])
    fit.save_checkpoint(folder / "final.ckpt")


def read(cli: FinetuneCLI) -> None:
    setup(cli)
    path = cli.checkpoint or cli.released / "gen" / "best.ckpt"
    model = load(cli, path).cuda().eval()
    started = time.time()
    coverage = Coverage(cli.data / "read.parquet")
    prepared = time.time()
    torch.cuda.reset_peak_memory_stats()
    found = coverage.read(model)
    found |= {
        "checkpoint": str(path),
        "spectra": len(coverage.spectra),
        "conditions": len(coverage.conditions),
        "prepare_seconds": round(prepared - started, 1),
        "read_seconds": round(time.time() - prepared, 1),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        "batches": len(coverage.batches),
    }
    target = cli.output / "reads"
    target.mkdir(parents=True, exist_ok=True)
    name = "released" if cli.checkpoint is None else cli.checkpoint.stem
    (target / f"{name}.json").write_text(json.dumps(found, indent=2))
    print(json.dumps(found, indent=2))


def export(cli: FinetuneCLI) -> None:
    saved = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    kept = {
        key: value
        for key, value in saved.items()
        if key not in ("optimizer_states", "lr_schedulers", "loops", "callbacks")
    }
    target = cli.output / "export" / "gen"
    target.mkdir(parents=True, exist_ok=True)
    torch.save(kept, target / "best.ckpt")
    print(json.dumps({"checkpoint": str(cli.checkpoint), "step": saved["global_step"]}))


if __name__ == "__main__":
    CliApp.run(FinetuneCLI)
