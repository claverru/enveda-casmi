import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from enveda_casmi.chemistry import (
    ADDUCTS,
    MULTIPLES,
    canonical_molecule,
    formula_counts,
    graph_of,
    molecule_key,
)
from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import ExperimentConfig, load_config
from enveda_casmi.data.dataset import (
    INTENSITIES,
    MAX_SPECTRA,
    MZS,
    SIDE_STRUCTURES,
    MoleculeDataset,
    SizeBatchSampler,
    Stacked,
    batch_to,
    graph_arrays,
    graph_tensors,
    load_bond_marginals,
    load_graphs,
    spectrum_tensors,
    stacked_graphs,
    token_layout,
)
from enveda_casmi.data.spectra import (
    PEAK_COLUMNS,
    SpectrumArrays,
    mass_corrections,
    spectrum_arrays,
    spectrum_features,
)
from enveda_casmi.inference.generation import rank_by_count
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modeling.tokens import SpectrumTokens
from enveda_casmi.modular.fingerprints import blended_mist_fingerprints, group_spectra
from enveda_casmi.modular.formulas import FORMULA_TOP, formula_state, true_formulas
from enveda_casmi.modular.joint import (
    REBUILT_BUFFERS,
    JointModel,
    mist_weights,
    noised_bits,
    strip_removed_config,
)
from enveda_casmi.modular.structures import sample_structures
from enveda_casmi.training.lightning import answer_rank
from enveda_casmi.training.losses import graph_losses
from enveda_casmi.training.pretraining import DECODER_PREFIXES, bit_tokens
from enveda_casmi.training.runs import (
    COOLDOWN_SEED,
    LOG_STEPS,
    ClippedModule,
    compile_denoiser,
    configure_compiler,
    configure_process,
    constant_schedule,
    cooldown_start,
    cooldown_steps,
    linear_decay,
    resumed_optimizer,
    run_trainer,
    step_schedule,
)
from enveda_casmi.training.splits import (
    TRAINING_ROLE,
    bank_rows,
    fold_roles,
    multiplex_rows,
    role_rows,
)

MULTIPLICITY = {index: float(MULTIPLES[name]) for index, name in enumerate(ADDUCTS)}
ENCODE_BATCH = 64
MIST_BATCH = 512
OOD_VAL_BATCH = 256
UNKNOWN_STRUCTURE = -2


def load_encoder_and_mist(
    encoder_ckpt: Path, mist_ckpt: Path, device: torch.device
) -> tuple[JointModel, ExperimentConfig]:
    mist = mist_weights(mist_ckpt)
    mist.require_annotation_rule()
    saved = torch.load(encoder_ckpt, map_location="cpu", weights_only=False, mmap=True)
    resolved = strip_removed_config(saved["hyper_parameters"]["config"])
    config = ExperimentConfig.model_validate(
        resolved | {"trainer": resolved["trainer"] | {"num_workers": 0}}
    )
    model = MoleculeModel(config)
    state = {
        name.removeprefix("model."): value
        for name, value in saved["state_dict"].items()
        if name.startswith("model.")
        and not name.removeprefix("model.").startswith(DECODER_PREFIXES)
        and not name.endswith(REBUILT_BUFFERS)
    }
    loaded = model.load_state_dict(state, strict=False)
    missing = [
        name
        for name in loaded.missing_keys
        if not name.startswith(DECODER_PREFIXES) and not name.endswith(REBUILT_BUFFERS)
    ]
    if missing or loaded.unexpected_keys:
        raise ValueError(
            f"encoder weights differ: {missing[:5]} {loaded.unexpected_keys[:5]}"
        )
    model.encoder.memory.load_structures(config.structures_dir)
    joint = JointModel(model, mist, prior_only=False, fragment_tokens=False)
    joint.to(device).eval()
    return joint, config


class CachePredictions(BaseModel):
    model_config = describe(
        "Precompute 1x float16 0.5/0.5 MIST + Clean Encoder bit predictions "
        "for all graph-valid Fold-0 training structures (labelled + isomer_free Multiplex) "
        "and the external OOD decider molecules (bench-multims2, reframe-timstof and "
        "massbank-2026-np outside MassSpecGym training, graph-valid, canonical key "
        "outside the role table's training and MassSpecGym-train rows; about 587)"
    )

    encoder: Path = Field(description="Clean encoder checkpoint")
    mist: Path = Field(description="Fine-tuned MIST checkpoint")
    output: Path = Field(description="Directory to write cached predictions")
    prepared_root: Path = Field(
        default=Path("data/prepared"),
        description="Folder of bench-multims2 and bench-ext",
    )
    device: str = Field(default="cuda", description="Torch device")
    threads: int = Field(default=4, description="Torch CPU threads")

    def cli_cmd(self) -> None:
        configure_process(self.threads)
        device = torch.device(self.device)
        self.output.mkdir(parents=True, exist_ok=True)
        joint, config = load_encoder_and_mist(self.encoder, self.mist, device)
        train_rows_df, _, held = role_rows(config)
        bank_set = MoleculeDataset(bank_rows(config, held), config, training=False)
        refresh_memory(joint.model.encoder, bank_set)

        side_rows_df = multiplex_rows(config, certain_only=True)
        all_rows = pl.concat(
            [
                train_rows_df.with_columns(is_side=pl.lit(False)),
                side_rows_df.select(
                    *(
                        pl.col(c).cast(train_rows_df.schema[c])
                        for c in side_rows_df.columns
                        if c in train_rows_df.schema
                    ),
                    is_side=pl.lit(True),
                ),
            ],
            how="diagonal_relaxed",
        )
        all_rows = mass_corrections(all_rows)
        labelled_graphs = load_graphs(config.structures_dir)
        side_graphs = load_graphs(config.multiplex_dir / SIDE_STRUCTURES)
        graphs = stacked_graphs(labelled_graphs, side_graphs)
        atom_counts = np.diff(graphs.atom_offsets)
        valid_struct = np.flatnonzero(atom_counts > 0)
        valid_set = set(valid_struct.tolist())

        all_rows = all_rows.filter(pl.col("structure").is_in(list(valid_set)))
        mzs = Stacked(
            np.load(config.spectra_dir / MZS, mmap_mode="r"),
            np.load(config.multiplex_dir / MZS, mmap_mode="r"),
        )
        heights = Stacked(
            np.load(config.spectra_dir / INTENSITIES, mmap_mode="r"),
            np.load(config.multiplex_dir / INTENSITIES, mmap_mode="r"),
        )
        shifts = all_rows["precursor_shift"].to_numpy()
        arrays = SpectrumArrays(
            mzs=mzs,
            intensities=heights,
            counts=all_rows["count"].to_numpy(),
            precursors=(all_rows["precursor_mz"].to_numpy() + shifts).astype(
                np.float32
            ),
            energies=all_rows["energy"].to_numpy(),
            energy_spans=all_rows["energy_span"].to_numpy(),
            signal_levels=all_rows["signal_level"].to_numpy(),
            timstof=all_rows["timstof"].to_numpy(),
            adducts=all_rows["adduct_id"].to_numpy(),
            peak_shifts=all_rows["peak_shift"].to_numpy(),
        )
        row_positions = all_rows["row"].to_numpy()
        groups = (
            all_rows.with_row_index("pos")
            .group_by("structure", maintain_order=True)
            .agg(
                pl.col("pos").head(MAX_SPECTRA),
                (
                    pl.col("neutral_mass")
                    + pl.col("precursor_shift").cast(pl.Float64)
                    / pl.col("adduct_id").replace_strict(
                        MULTIPLICITY, default=1.0, return_dtype=pl.Float64
                    )
                )
                .median()
                .alias("neutral_mass"),
                pl.col("metric_key").first(),
                pl.col("is_side").first(),
            )
            .sort("structure")
        )
        n_train = groups.height
        train_probs = np.lib.format.open_memmap(
            self.output / "train_probs.npy",
            mode="w+",
            dtype=np.float16,
            shape=(n_train, config.fingerprint.bits),
        )
        has_mist_all = np.zeros(n_train, dtype=bool)
        tolerance = config.generation.mass_tolerance_ppm
        encoder = joint.model.encoder
        banked = len(encoder.memory.fingerprints)
        chunk_mols = 2048
        with torch.inference_mode():
            for chunk_start in tqdm(
                range(0, n_train, chunk_mols), desc="cache train probs"
            ):
                chunk_end = min(chunk_start + chunk_mols, n_train)
                sub = groups[chunk_start:chunk_end]
                lists, enc_bits = [], []
                with torch.autocast(device.type, dtype=torch.float16):
                    for part in sub.iter_slices(ENCODE_BATCH):
                        pos_lists = part["pos"].to_list()
                        flat = np.concatenate(pos_lists)
                        raw = spectrum_tensors(arrays, flat, row_positions[flat])
                        fcounts = (raw["mzs"] > 0).sum(dim=1).numpy()
                        batch = batch_to(raw, device)
                        sizes = [len(p) for p in pos_lists]
                        owners = np.repeat(np.arange(len(pos_lists)), sizes)
                        own_s = part["structure"].to_numpy().astype(np.int64)
                        own_s = np.where(own_s < banked, own_s, UNKNOWN_STRUCTURE)
                        batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
                        batch |= token_layout(fcounts, owners, len(pos_lists))
                        batch["spectrum_structures"] = torch.from_numpy(
                            own_s[owners]
                        ).to(device)
                        spectrum, _, logits, votes, _ = encoder.encode_molecule(batch)
                        state = replace(
                            formula_state(joint.model, spectrum, tolerance),
                            tolerance_ppm=tolerance,
                        )
                        part_masses = torch.tensor(
                            part["neutral_mass"].to_numpy(),
                            dtype=torch.float64,
                            device=device,
                        )
                        lists.extend(state.lists(part_masses, votes, FORMULA_TOP))
                        enc_bits.append(logits.float().sigmoid())
                flat_pos = np.concatenate(sub["pos"].to_list())
                local_arrays = SpectrumArrays(
                    mzs=np.asarray(mzs[row_positions[flat_pos]]),
                    intensities=np.asarray(heights[row_positions[flat_pos]]),
                    counts=arrays.counts[flat_pos],
                    precursors=arrays.precursors[flat_pos],
                    energies=arrays.energies[flat_pos],
                    energy_spans=arrays.energy_spans[flat_pos],
                    signal_levels=arrays.signal_levels[flat_pos],
                    timstof=arrays.timstof[flat_pos],
                    adducts=arrays.adducts[flat_pos],
                    peak_shifts=arrays.peak_shifts[flat_pos],
                )
                lengths = [len(p) for p in sub["pos"].to_list()]
                offs = np.cumsum([0, *lengths])
                local_pos = pl.Series(
                    "pos",
                    [list(range(offs[i], offs[i + 1])) for i in range(len(lengths))],
                )
                found = group_spectra(local_arrays, local_pos)
                mixed, hm = blended_mist_fingerprints(
                    joint.fingerprint,
                    found,
                    lists,
                    torch.cat(enc_bits),
                    MIST_BATCH,
                    device,
                )
                train_probs[chunk_start:chunk_end] = mixed.half().cpu().numpy()
                has_mist_all[chunk_start:chunk_end] = hm
        train_probs.flush()
        structs_np = groups["structure"].to_numpy().astype(np.int64)
        pl.DataFrame(
            {
                "structure": structs_np,
                "metric_key": groups["metric_key"],
                "is_side": groups["is_side"],
                "has_mist": has_mist_all,
                "atoms": atom_counts[structs_np].astype(np.int32),
            }
        ).write_parquet(self.output / "train_meta.parquet")
        print(
            f"cached train: {n_train} structures, mist_covered={int(has_mist_all.sum())}",
            flush=True,
        )

        ood_parts_meta, ood_parts_arrays, ood_pos = [], [], []
        offset = 0
        for suite, lib_filter in (
            ("bench-multims2", None),
            ("bench-ext", "reframe-timstof"),
            ("bench-ext", "massbank-2026-np"),
        ):
            folder = self.prepared_root / suite
            mols = pl.read_parquet(folder / "molecules.parquet").filter(
                ~pl.col("massspecgym_train")
            )
            if lib_filter is not None:
                mols = mols.filter(pl.col("library") == lib_filter)
            label = lib_filter or suite
            specs = spectrum_features(
                pl.read_parquet(
                    folder / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
                )
            ).join(mols.select("molecule_id"), on="molecule_id")
            arr = spectrum_arrays(specs, config.spectra)
            grp = (
                specs.with_row_index("pos")
                .group_by("molecule_id", maintain_order=True)
                .agg(
                    pl.col("pos").head(MAX_SPECTRA),
                    pl.col("neutral_mass").median().alias("query_mass"),
                )
            )
            joined = mols.join(grp, on="molecule_id", how="inner")
            ood_parts_meta.append(
                joined.select(
                    "molecule_id",
                    "structure",
                    "metric_key",
                    "smiles",
                    "query_mass",
                    subset=pl.lit(label),
                )
            )
            ood_parts_arrays.append(arr)
            for plist in joined["pos"].to_list():
                ood_pos.append(np.asarray(plist, dtype=np.int64) + offset)
            offset += len(arr.counts)
        ood_meta = pl.concat(ood_parts_meta)
        ood_arrays = SpectrumArrays(
            mzs=np.concatenate([a.mzs for a in ood_parts_arrays]),
            intensities=np.concatenate([a.intensities for a in ood_parts_arrays]),
            counts=np.concatenate([a.counts for a in ood_parts_arrays]),
            precursors=np.concatenate([a.precursors for a in ood_parts_arrays]),
            energies=np.concatenate([a.energies for a in ood_parts_arrays]),
            energy_spans=np.concatenate([a.energy_spans for a in ood_parts_arrays]),
            signal_levels=np.concatenate([a.signal_levels for a in ood_parts_arrays]),
            timstof=np.concatenate([a.timstof for a in ood_parts_arrays]),
            adducts=np.concatenate([a.adducts for a in ood_parts_arrays]),
            peak_shifts=np.concatenate([a.peak_shifts for a in ood_parts_arrays]),
        )
        trained_keys = set(
            fold_roles(config)
            .filter((pl.col("role") == TRAINING_ROLE) | pl.col("massspecgym_train"))[
                "metric_key"
            ]
            .to_list()
        )
        valid_ood, forms_ood, keys_ood, seen_ood = [], [], [], 0
        for idx, smi in enumerate(ood_meta["smiles"].to_list()):
            mol = canonical_molecule(smi)
            if mol is None or graph_of(mol, config.graph) is None:
                continue
            key = molecule_key(mol)
            if key is None:
                continue
            if key in trained_keys:
                seen_ood += 1
                continue
            valid_ood.append(idx)
            forms_ood.append(formula_counts(mol).astype(np.int64))
            keys_ood.append(key)
        ood_meta = ood_meta[valid_ood].with_columns(metric_key=pl.Series(keys_ood))
        ood_pos = [ood_pos[i] for i in valid_ood]
        forms_ood_np = np.stack(forms_ood)
        n_ood = ood_meta.height
        ood_lists, ood_enc_bits = [], []
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
            for start in range(0, n_ood, ENCODE_BATCH):
                end = min(start + ENCODE_BATCH, n_ood)
                plists = ood_pos[start:end]
                flat = np.concatenate(plists)
                raw = spectrum_tensors(ood_arrays, flat, flat)
                fcounts = (raw["mzs"] > 0).sum(dim=1).numpy()
                batch = batch_to(raw, device)
                sizes = [len(p) for p in plists]
                owners = np.repeat(np.arange(len(plists)), sizes)
                own_s = ood_meta["structure"][start:end].to_numpy().astype(np.int64)
                own_s = np.where(own_s < banked, own_s, UNKNOWN_STRUCTURE)
                batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
                batch |= token_layout(fcounts, owners, len(plists))
                batch["spectrum_structures"] = torch.from_numpy(own_s[owners]).to(
                    device
                )
                spectrum, _, logits, votes, _ = encoder.encode_molecule(batch)
                state = replace(
                    formula_state(joint.model, spectrum, tolerance),
                    tolerance_ppm=tolerance,
                )
                pm = torch.tensor(
                    ood_meta["query_mass"][start:end].to_numpy(),
                    dtype=torch.float64,
                    device=device,
                )
                ood_lists.extend(state.lists(pm, votes, FORMULA_TOP))
                ood_enc_bits.append(logits.float().sigmoid())
        ood_found = group_spectra(
            ood_arrays, pl.Series("pos", [p.tolist() for p in ood_pos])
        )
        ood_mixed, ood_hm = blended_mist_fingerprints(
            joint.fingerprint,
            ood_found,
            ood_lists,
            torch.cat(ood_enc_bits),
            MIST_BATCH,
            device,
        )
        np.save(self.output / "ood_probs.npy", ood_mixed.half().cpu().numpy())
        np.save(self.output / "ood_formulas.npy", forms_ood_np)
        ood_meta.with_columns(has_mist=pl.Series(ood_hm)).write_parquet(
            self.output / "ood_meta.parquet"
        )
        (self.output / "cache_info.json").write_text(
            json.dumps(
                {
                    "encoder": str(self.encoder.resolve()),
                    "mist": str(self.mist.resolve()),
                    "train_structures": n_train,
                    "train_mist_covered": int(has_mist_all.sum()),
                    "ood_molecules": n_ood,
                    "ood_seen_dropped": seen_ood,
                    "ood_mist_covered": int(ood_hm.sum()),
                },
                indent=2,
            )
        )
        print(
            f"cached ood: {n_ood} molecules, mist_covered={int(ood_hm.sum())}, "
            f"dropped {seen_ood} with a training or MassSpecGym-train key",
            flush=True,
        )


class CachedDecoderDataset(Dataset):
    def __init__(self, config: ExperimentConfig, cache_dir: Path):
        self.bits = config.fingerprint.bits
        self.meta = pl.read_parquet(cache_dir / "train_meta.parquet")
        self.structures = self.meta["structure"].to_numpy().astype(np.int64)
        self.atoms = self.meta["atoms"].to_numpy().astype(np.int64)
        self.probs = np.load(cache_dir / "train_probs.npy", mmap_mode="r")
        self.graphs = stacked_graphs(
            load_graphs(config.structures_dir),
            load_graphs(config.multiplex_dir / SIDE_STRUCTURES),
        )

    def __len__(self) -> int:
        return len(self.structures)

    def atom_counts(self) -> np.ndarray:
        return self.atoms

    def sample_weights(self) -> np.ndarray:
        return np.ones(len(self.structures), dtype=np.float64)

    def __getitem__(self, index: int) -> int:
        return index

    def collate(self, items: list[int]) -> dict:
        idx = np.asarray(items, dtype=np.int64)
        structs = self.structures[idx]
        atoms, mask, bonds = graph_arrays(self.graphs, structs)
        batch = graph_tensors(self.graphs, structs, atoms, mask, bonds, self.bits)
        batch["true_fingerprints"] = batch["fingerprints"]
        batch["fingerprints"] = torch.from_numpy(
            np.array(self.probs[idx], dtype=np.float32)
        )
        return batch


def noisy(batch: dict, bit_noise: float) -> dict:
    if bit_noise <= 0:
        return batch
    noised = noised_bits(batch["fingerprints"], batch["true_fingerprints"], bit_noise)
    return batch | {"fingerprints": noised}


def decoder_step_losses(
    model: MoleculeModel, config: ExperimentConfig, batch: dict
) -> tuple[dict, torch.Tensor]:
    tokens = bit_tokens(model, batch["fingerprints"])
    losses = graph_losses(model, config, batch, tokens, every_graph=True)
    return losses, sum(losses.values())


@torch.inference_mode()
def sampled_ood(
    model: MoleculeModel,
    config: ExperimentConfig,
    tokens_of: Callable[[slice], SpectrumTokens],
    formulas: np.ndarray,
    answers: list[str],
    subsets: list[str],
    device: torch.device,
    samples: int,
) -> dict:
    started = time.perf_counter()
    truth_rates, found_list, mrrs, valids, total_s = [], [], [], 0, 0
    with (
        torch.random.fork_rng(devices=[device] if device.type == "cuda" else []),
        torch.autocast(device.type, dtype=torch.bfloat16),
    ):
        torch.manual_seed(config.seed)
        random = np.random.default_rng(config.seed)
        for start in range(0, len(answers), OOD_VAL_BATCH):
            part = slice(start, start + OOD_VAL_BATCH)
            results = sample_structures(
                model,
                tokens_of(part),
                true_formulas(formulas[part]),
                samples,
                config,
                random,
            )
            for res, ans in zip(results, answers[part], strict=True):
                hits = sum(item.count for item in res.candidates if item.key == ans)
                truth_rates.append(hits / max(res.samples, 1))
                found_list.append(float(hits > 0))
                mrrs.append(
                    answer_rank(
                        rank_by_count(res.candidates, config.generation.guesses), ans
                    )
                )
                valids += res.valid
                total_s += res.samples
    tr_np = np.array(truth_rates)
    fd_np = np.array(found_list)
    mrr_np = np.array(mrrs)
    sub_np = np.array(subsets)
    out = {
        "samples": samples,
        "molecules": len(answers),
        "truth_rate": float(tr_np.mean()),
        "found": float(fd_np.mean()),
        "mrr25": float(mrr_np.mean()),
        "valid_fraction": float(valids / max(total_s, 1)),
        "seconds": round(time.perf_counter() - started, 2),
    }
    for label in ("bench-multims2", "reframe-timstof", "massbank-2026-np"):
        m = sub_np == label
        if m.any():
            tag = label.replace("-", "_")
            out[f"{tag}_truth_rate"] = float(tr_np[m].mean())
            out[f"{tag}_found"] = float(fd_np[m].mean())
    return out


def evaluate_decoder_ood(
    model: MoleculeModel,
    config: ExperimentConfig,
    cache_dir: Path,
    device: torch.device,
    samples: int,
) -> dict:
    training = model.training
    model.eval()
    ood_meta = pl.read_parquet(cache_dir / "ood_meta.parquet")
    ood_probs = torch.from_numpy(
        np.load(cache_dir / "ood_probs.npy").astype(np.float32)
    )
    out = sampled_ood(
        model,
        config,
        lambda part: bit_tokens(model, ood_probs[part].to(device)),
        np.load(cache_dir / "ood_formulas.npy"),
        ood_meta["metric_key"].to_list(),
        ood_meta["subset"].to_list(),
        device,
        samples,
    )
    model.train(training)
    return out


class StandaloneDecoderModule(ClippedModule):
    def __init__(
        self,
        config: dict,
        decoder_weights: Path | None,
        lr: float,
        bit_noise: float,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.config = ExperimentConfig.model_validate(config)
        self.model = MoleculeModel(self.config)
        self.model.diffusion.marginals.copy_(
            load_bond_marginals(self.config.pretraining_dir)
        )
        if decoder_weights is not None:
            state = torch.load(decoder_weights, map_location="cpu", weights_only=True)
            loaded = self.model.load_state_dict(state, strict=False)
            absent = [
                name
                for name in loaded.missing_keys
                if name.startswith(DECODER_PREFIXES)
            ]
            if absent or loaded.unexpected_keys:
                raise ValueError(
                    f"decoder weights differ: {absent[:5]} {loaded.unexpected_keys[:5]}"
                )
        self.lr = lr
        self.bit_noise = bit_noise
        self.cooldown: tuple[int, dict] | None = None

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["state_dict"] = {
            name: value
            for name, value in checkpoint["state_dict"].items()
            if name.removeprefix("model.").startswith(DECODER_PREFIXES)
        }

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["state_dict"] = self.state_dict() | checkpoint["state_dict"]

    def on_fit_start(self) -> None:
        configure_compiler()
        compile_denoiser(self.model)
        self.compiled_step = torch.compile(decoder_step_losses, dynamic=True)

    def training_step(self, batch: dict, batch_index: int) -> torch.Tensor:
        losses, total = self.compiled_step(
            self.model, self.config, noisy(batch, self.bit_noise)
        )
        if batch_index % LOG_STEPS == 0:
            for name, value in losses.items():
                self.log(f"train/{name}", value.detach(), on_step=True, on_epoch=False)
            self.log(
                "train/loss",
                total.detach(),
                prog_bar=True,
                on_step=True,
                on_epoch=False,
            )
        return total

    def configure_optimizers(self):
        params = [
            p
            for n, p in self.model.named_parameters()
            if n.startswith(DECODER_PREFIXES)
        ]
        optimizer = torch.optim.AdamW(
            params,
            lr=self.lr,
            weight_decay=self.config.trainer.weight_decay,
            fused=True,
        )
        if self.cooldown is not None:
            steps, state = self.cooldown
            resumed_optimizer(optimizer, state)
            return step_schedule(optimizer, linear_decay(optimizer, steps))
        return step_schedule(
            optimizer, constant_schedule(optimizer, self.config.trainer.warmup_steps)
        )

    def decoder_state(self) -> dict:
        return {
            name: value.detach().cpu()
            for name, value in self.model.state_dict().items()
            if name.startswith(DECODER_PREFIXES)
        }


class DecoderOODCallback(L.Callback):
    def __init__(
        self,
        config: ExperimentConfig,
        cache_dir: Path,
        output: Path,
        samples: int = 16,
        patience: int = 2,
    ):
        self.config = config
        self.cache_dir = cache_dir
        self.output = output
        self.samples = samples
        self.patience = patience
        self.history: list[float] = []

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        metrics = evaluate_decoder_ood(
            pl_module.model,
            self.config,
            self.cache_dir,
            pl_module.device,
            self.samples,
        )
        record = {
            "epoch": int(trainer.current_epoch),
            "step": int(trainer.global_step),
        } | metrics
        with (self.output / "ood-reads.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"[Decoder OOD ep={record['epoch']}] p_hat={metrics['truth_rate']:.5f} "
            f"found={metrics['found']:.4f} mrr25={metrics['mrr25']:.4f} "
            f"valid={metrics['valid_fraction']:.4f} ({metrics['seconds']:.1f}s)",
            flush=True,
        )
        self.history.append(metrics["truth_rate"])
        best = max(self.history)
        if len(self.history) > self.patience and all(
            x < best for x in self.history[-self.patience :]
        ):
            print(
                f"[Decoder OOD early-stop] epoch={record['epoch']} best={best:.5f}",
                flush=True,
            )
            trainer.should_stop = True


class ProfileDecoder(BaseModel):
    model_config = describe(
        "Mandatory 400-step profile of standalone Decoder finetuning on cached predictions: "
        "measures ms/step, peak_cuda_gib, loader wait, and ETA before full training"
    )

    config: Path = Field(
        default=Path("configs/baseline.yaml"), description="Experiment config"
    )
    cache_dir: Path = Field(description="Directory from cache subcommand")
    decoder_weights: Path = Field(
        default=Path("outputs/training/pretrain-full-t512-cool2-s1500000/decoder.pt"),
        description="Structure-only pretrained decoder.pt to start from",
    )
    output: Path = Field(description="Profile output directory")
    steps: int = Field(default=400, description="Optimizer steps to run")
    warmup: int = Field(default=50, description="First steps left out of the timing")
    batch_size: int = Field(default=128, description="Largest graphs per batch")
    workers: int = Field(default=8, description="Loader workers")
    lr: float = Field(default=1e-4, description="AdamW learning rate")
    bit_noise: float = Field(
        default=0.0, description="Strength of noised_bits on the cached probabilities"
    )

    def cli_cmd(self) -> None:
        configure_process(1)
        self.output.mkdir(parents=True, exist_ok=True)
        config = load_config(self.config)
        device = torch.device("cuda")
        dataset = CachedDecoderDataset(config, self.cache_dir)
        sampler = SizeBatchSampler(
            dataset.atom_counts(), dataset.sample_weights(), self.batch_size
        )
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=dataset.collate,
            num_workers=self.workers,
            persistent_workers=self.workers > 0,
            pin_memory=True,
        )
        module = StandaloneDecoderModule(
            config.model_dump(mode="json"),
            self.decoder_weights,
            self.lr,
            self.bit_noise,
        ).to(device)
        configure_compiler()
        compile_denoiser(module.model)
        compiled = torch.compile(decoder_step_losses, dynamic=True)
        params = [
            p
            for n, p in module.model.named_parameters()
            if n.startswith(DECODER_PREFIXES)
        ]
        opt = torch.optim.AdamW(
            params, lr=self.lr, weight_decay=config.trainer.weight_decay, fused=True
        )
        torch.cuda.reset_peak_memory_stats(device)
        it = iter(loader)
        wait_s = 0.0
        t0 = None
        for step in range(self.steps):
            tw = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            if step >= self.warmup:
                wait_s += time.perf_counter() - tw
            batch = batch_to(batch, device)
            if step == self.warmup:
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                _, loss = compiled(module.model, config, noisy(batch, self.bit_noise))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        measured = self.steps - self.warmup
        ms_step = 1000.0 * elapsed / measured
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        steps_per_epoch = len(sampler)
        epoch_min = (steps_per_epoch * ms_step / 1000.0) / 60.0
        report = {
            "steps_measured": measured,
            "ms_per_step": round(ms_step, 2),
            "loader_wait_ms": round(1000.0 * wait_s / measured, 2),
            "peak_cuda_gib": round(peak_gib, 2),
            "steps_per_epoch": steps_per_epoch,
            "est_min_per_epoch": round(epoch_min, 2),
            "est_min_8_epochs": round(epoch_min * 8, 1),
        }
        text = json.dumps(report, indent=2)
        (self.output / "speed.txt").write_text(text + "\n")
        print(text, flush=True)


class TrainDecoder(BaseModel):
    model_config = describe(
        "Finetune standalone Decoder (GraphDenoiser + bit tokens) on cached "
        "MIST + Clean Encoder predictions with per-epoch external OOD validation"
    )

    config: Path = Field(
        default=Path("configs/baseline.yaml"), description="Experiment config"
    )
    cache_dir: Path = Field(description="Directory from cache subcommand")
    decoder_weights: Path = Field(
        default=Path("outputs/training/pretrain-full-t512-cool2-s1500000/decoder.pt"),
        description="Structure-only pretrained decoder.pt to start from",
    )
    output: Path = Field(description="Run directory to write")
    epochs: int = Field(default=10, description="Most epochs at the constant rate")
    batch_size: int = Field(default=128, description="Largest graphs per batch")
    workers: int = Field(default=8, description="Loader workers")
    lr: float = Field(default=1e-4, description="AdamW learning rate")
    bit_noise: float = Field(
        default=0.0, description="Strength of noised_bits on the cached probabilities"
    )
    val_samples: int = Field(
        default=16, description="Decoder samples per molecule in the epoch OOD read"
    )
    cooldown_from: Path | None = Field(
        default=None,
        description="Epoch checkpoint of --output to branch a linear decay to zero from",
    )
    cooldown_epochs: float = Field(default=1.0, description="Cooldown length in epochs")
    cooldown_samples: int = Field(
        default=64, description="Decoder samples per molecule in the cooldown OOD read"
    )

    def cli_cmd(self) -> None:
        configure_process(1)
        config = load_config(self.config)
        resolved = config.model_dump(mode="json")
        L.seed_everything(
            config.seed + (COOLDOWN_SEED if self.cooldown_from is not None else 0),
            workers=True,
        )
        dataset = CachedDecoderDataset(config, self.cache_dir)
        sampler = SizeBatchSampler(
            dataset.atom_counts(), dataset.sample_weights(), self.batch_size
        )
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=dataset.collate,
            num_workers=self.workers,
            persistent_workers=self.workers > 0,
            pin_memory=True,
        )
        if self.cooldown_from is not None:
            branch = self.output / "cooldown" / self.cooldown_from.stem
            branch.mkdir(parents=True, exist_ok=False)
            steps = cooldown_steps(len(sampler), self.cooldown_epochs)
            module = StandaloneDecoderModule(resolved, None, self.lr, self.bit_noise)
            state, _ = cooldown_start(module, self.cooldown_from)
            module.cooldown = (steps, state)
            trainer = run_trainer(
                branch,
                config.trainer.precision,
                max(1, -(-steps // len(sampler))),
                [],
                max_steps=steps,
                limit_val_batches=0,
                num_sanity_val_steps=0,
                enable_checkpointing=False,
            )
            trainer.fit(module, loader)
            torch.save(module.decoder_state(), branch / "decoder.pt")
            trainer.save_checkpoint(branch / "final.ckpt")
            device = torch.device("cuda")
            module.to(device)
            metrics = evaluate_decoder_ood(
                module.model, config, self.cache_dir, device, self.cooldown_samples
            )
            (branch / "ood-64.json").write_text(json.dumps(metrics, indent=2))
            print(json.dumps(metrics, indent=2), flush=True)
            return
        self.output.mkdir(parents=True, exist_ok=False)
        module = StandaloneDecoderModule(
            resolved, self.decoder_weights, self.lr, self.bit_noise
        )
        callbacks = [
            ModelCheckpoint(
                dirpath=self.output / "checkpoints",
                filename="epoch-{epoch}",
                save_top_k=-1,
                save_last="link",
                enable_version_counter=False,
            ),
            DecoderOODCallback(
                config,
                self.cache_dir,
                self.output,
                samples=self.val_samples,
                patience=2,
            ),
        ]
        trainer = run_trainer(
            self.output,
            config.trainer.precision,
            self.epochs,
            callbacks,
            limit_val_batches=0,
            num_sanity_val_steps=0,
        )
        trainer.fit(module, loader)
        torch.save(module.decoder_state(), self.output / "decoder.pt")


class AssembleJoint(BaseModel):
    model_config = describe(
        "Assemble Clean Encoder + Fold-0 MIST + Finetuned standalone Decoder into a "
        "JointModel checkpoint ready for scripts/pipeline/export_joint.py"
    )

    encoder: Path = Field(description="Clean encoder checkpoint")
    mist: Path = Field(description="Fine-tuned MIST checkpoint")
    decoder: Path = Field(
        description="Finetuned standalone decoder.pt or Lightning ckpt"
    )
    output: Path = Field(description="Output assembled joint.ckpt path")

    def cli_cmd(self) -> None:
        mist = mist_weights(self.mist)
        mist.require_annotation_rule()
        saved = torch.load(self.encoder, map_location="cpu", weights_only=False)
        resolved = strip_removed_config(saved["hyper_parameters"]["config"])
        config = ExperimentConfig.model_validate(
            resolved | {"trainer": resolved["trainer"] | {"num_workers": 0}}
        )
        model = MoleculeModel(config)
        enc_state = {
            k.removeprefix("model."): v
            for k, v in saved["state_dict"].items()
            if k.startswith("model.")
            and not k.removeprefix("model.").startswith(DECODER_PREFIXES)
            and not k.endswith(REBUILT_BUFFERS)
        }
        dec_raw = torch.load(self.decoder, map_location="cpu", weights_only=False)
        dec_sd = dec_raw.get("state_dict", dec_raw)
        dec_state = {
            k.removeprefix("model."): v
            for k, v in dec_sd.items()
            if k.removeprefix("model.").startswith(DECODER_PREFIXES)
        }
        loaded = model.load_state_dict(enc_state | dec_state, strict=False)
        missing = [k for k in loaded.missing_keys if not k.endswith(REBUILT_BUFFERS)]
        if missing or loaded.unexpected_keys:
            raise ValueError(
                f"assembled weights mismatch: {missing[:5]} {loaded.unexpected_keys[:5]}"
            )
        model.diffusion.marginals.copy_(load_bond_marginals(config.pretraining_dir))
        joint = JointModel(model, mist, prior_only=False, fragment_tokens=False)
        state_dict = {
            f"joint.{k}": v.cpu()
            for k, v in joint.state_dict().items()
            if not k.endswith(REBUILT_BUFFERS)
        }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": state_dict,
                "fingerprint_settings": mist.settings,
                "hyper_parameters": {"config": resolved},
                "retrieval_only": False,
            },
            self.output,
        )
        print(f"assembled joint checkpoint -> {self.output}", flush=True)


class StandaloneDecoderCLI(CLISettings):
    model_config = describe(
        "Phase 3 standalone Decoder finetuning on cached 0.5/0.5 MIST + Clean Encoder "
        "predictions: cache, profile, train, and assemble for export_joint.py"
    )

    cache: CliSubCommand[CachePredictions] = command(CachePredictions)
    profile: CliSubCommand[ProfileDecoder] = command(ProfileDecoder)
    train: CliSubCommand[TrainDecoder] = command(TrainDecoder)
    assemble: CliSubCommand[AssembleJoint] = command(AssembleJoint)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(StandaloneDecoderCLI)
