import json
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp
from torch.utils.data import DataLoader, Dataset

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig, load_config
from enveda_casmi.data.dataset import (
    INTENSITIES,
    MAX_FORMULA_CANDIDATES,
    MZS,
    candidate_formulas,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import SpectrumArrays
from enveda_casmi.formulas import EXACT_MASSES, FORMULA_SCALE
from enveda_casmi.modeling.encoder import PRIOR_RANGE
from enveda_casmi.modeling.model import LOG_VARIANCE_RANGE, MoleculeModel
from enveda_casmi.training.losses import chosen_nll
from enveda_casmi.training.runs import (
    LOG_STEPS,
    ClippedModule,
    cosine_schedule,
    run_trainer,
    step_schedule,
    write_run,
)

HANDED = ("encoder.", "formula.")
PEAK_WEIGHT = 0.5


class StageCLI(CLISettings):
    model_config = describe(
        "Trains the encoder on simulated spectra (simulate_fragment_spectra.py), the "
        "simulated-fragment stage of docs/research/encoder/"
        "encoder-identity-objective.md: from an encoder.pt, the fine-tune's direct "
        "path only, the bit predictor's peak logits pooled per molecule with the "
        "fingerprint marginal as the prior (BCE, weight 1) and the formula loss on the "
        "spectrum memory summary (the YAML's formula weight); no kNN memory, no "
        "retrieval loss. Writes encoder.pt with the encoder and formula weights for "
        "--paths.encoder-weights"
    )

    config: Path = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    simulated: Path = Field(description="Folder of simulate_fragment_spectra.py")
    encoder: Path | None = Field(
        default=None, description="encoder.pt to start from; random weights without it"
    )
    epochs: int = Field(default=3, description="Passes over the simulated structures")
    batch: int = Field(default=128, description="Structures per step")

    def cli_cmd(self) -> None:
        run(self)


class SimulatedSpectra(Dataset):
    def __init__(self, directory: Path, tolerance: float, bits: int):
        spectra = pl.read_parquet(directory / "spectra.parquet")
        counts = spectra["count"].to_numpy()
        self.arrays = SpectrumArrays(
            mzs=np.load(directory / MZS, mmap_mode="r"),
            intensities=np.load(directory / INTENSITIES, mmap_mode="r"),
            counts=counts,
            precursors=spectra["precursor_mz"].to_numpy().astype(np.float32),
            energies=spectra["energy"].to_numpy().astype(np.float32),
            energy_spans=spectra["energy_span"].to_numpy().astype(np.float32),
            signal_levels=spectra["signal_level"].to_numpy().astype(np.float32),
            timstof=spectra["timstof"].to_numpy().astype(np.float32),
            adducts=spectra["adduct_id"].to_numpy(),
            peak_shifts=np.zeros(len(counts), dtype=np.float32),
        )
        owners = spectra["structure"].to_numpy()
        self.offsets = np.searchsorted(owners, np.arange(owners.max() + 2))
        self.fingerprints = np.load(directory / "fingerprints.npy", mmap_mode="r")
        self.formulas = np.load(directory / "formulas.npy")
        self.tolerance = tolerance
        self.bits = bits
        self.cache = {}
        self.targets = None
        if (directory / "target_lengths.npy").exists():
            self.targets = (
                np.load(directory / "target_lengths.npy", mmap_mode="r"),
                np.load(directory / "target_bits.npy", mmap_mode="r"),
                np.cumsum(np.r_[0, counts]),
                np.cumsum(np.r_[0, spectra["targets"].to_numpy()]),
            )

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, index: int) -> int:
        return index

    def choices(self, truth: np.ndarray) -> np.ndarray:
        key = truth.tobytes()
        others = self.cache.get(key)
        if others is None:
            others = candidate_formulas(float(truth @ EXACT_MASSES), self.tolerance)
            others = others[(others != truth).any(axis=1)]
            if len(others) > MAX_FORMULA_CANDIDATES:
                chosen = np.random.choice(len(others), MAX_FORMULA_CANDIDATES, False)
                others = others[chosen]
            self.cache[key] = others
        return np.concatenate([truth[None], others]).astype(np.float32)

    def peak_targets(self, spectra: np.ndarray) -> dict:
        lengths, bits, peak_offsets, bit_offsets = self.targets
        rows, places, owners, found = [], [], [], []
        explained = 0
        for row, spectrum in enumerate(spectra):
            sizes = np.asarray(
                lengths[peak_offsets[spectrum] : peak_offsets[spectrum + 1]]
            )
            held = np.flatnonzero(sizes > 0)
            rows.append(np.full(len(held), row))
            places.append(held)
            owners.append(np.repeat(np.arange(len(held)) + explained, sizes[held]))
            found.append(
                np.asarray(bits[bit_offsets[spectrum] : bit_offsets[spectrum + 1]])
            )
            explained += len(held)
        return {
            "target_rows": torch.from_numpy(np.concatenate(rows)),
            "target_places": torch.from_numpy(np.concatenate(places)),
            "target_owners": torch.from_numpy(np.concatenate(owners)),
            "target_bits": torch.from_numpy(np.concatenate(found).astype(np.int64)),
        }

    def collate(self, items: list[int]) -> dict:
        spectra = np.concatenate(
            [np.arange(self.offsets[item], self.offsets[item + 1]) for item in items]
        )
        sizes = [self.offsets[item + 1] - self.offsets[item] for item in items]
        batch = spectrum_tensors(self.arrays, spectra, spectra)
        owners = np.repeat(np.arange(len(items)), sizes)
        batch["spectrum_molecule"] = torch.from_numpy(owners)
        batch |= token_layout(self.arrays.counts[spectra], owners, len(items))
        packed = np.array(self.fingerprints[items])
        batch["fingerprints"] = torch.from_numpy(
            np.unpackbits(packed, axis=1)[:, : self.bits].astype(np.float32)
        )
        if self.targets is not None:
            batch |= self.peak_targets(spectra)
        choices = [self.choices(self.formulas[item]) for item in items]
        batch["formula_choices"] = torch.from_numpy(np.concatenate(choices))
        batch["formula_sizes"] = torch.tensor([len(item) for item in choices])
        batch["formula_owners"] = torch.from_numpy(
            np.repeat(np.arange(len(choices)), [len(item) for item in choices])
        )
        return batch


class SimulatedStage(ClippedModule):
    def __init__(self, config: dict, encoder: str | None):
        super().__init__()
        self.save_hyperparameters()
        self.config = ExperimentConfig.model_validate(config)
        self.model = MoleculeModel(self.config)
        if encoder is None:
            return
        state = torch.load(encoder, map_location="cpu", weights_only=True)
        loaded = self.model.load_state_dict(state, strict=False)
        if loaded.unexpected_keys:
            raise ValueError(f"unknown weights: {loaded.unexpected_keys[:5]}")

    def on_fit_start(self) -> None:
        self.model.encoder.memory.load_structures(self.config.structures_dir)

    def training_step(self, batch: dict, batch_index: int) -> torch.Tensor:
        encoder = self.model.encoder
        peaks, padding, strengths, _ = encoder.backbone_tokens(batch)
        owners = batch["spectrum_molecule"]
        molecules = batch["molecules"]
        prior = torch.logit(encoder.memory.marginal().float().clamp(*PRIOR_RANGE))
        logits = encoder.predictor.logits(
            peaks, padding, owners, prior.expand(molecules, -1), batch["peak_tokens"]
        )
        fingerprint = F.binary_cross_entropy_with_logits(
            logits.float(), batch["fingerprints"]
        )
        spectrum = encoder.spectrum_memory(
            peaks, padding, strengths, owners, molecules, batch["token_width"]
        )
        mean, log_variance = self.model.formula(spectrum.summary()).chunk(2, dim=-1)
        log_variance = log_variance.clamp(*LOG_VARIANCE_RANGE)
        choice_owners = batch["formula_owners"]
        residual = batch["formula_choices"] / FORMULA_SCALE - mean[choice_owners]
        scores = -0.5 * (
            residual**2 * (-log_variance[choice_owners]).exp()
            + log_variance[choice_owners]
        ).sum(dim=-1)
        formula = chosen_nll(scores.float(), choice_owners, batch["formula_sizes"])
        total = fingerprint + self.config.trainer.formula_weight * formula
        peak = None
        if "target_rows" in batch:
            chosen = peaks[batch["target_rows"], batch["target_places"] + 1]
            predictor = encoder.predictor
            scores = predictor.head(
                predictor.norm(chosen.to(predictor.head.weight.dtype))
            ).float()
            wanted = torch.zeros_like(scores)
            wanted[batch["target_owners"], batch["target_bits"]] = 1.0
            peak = F.binary_cross_entropy_with_logits(scores, wanted)
            total = total + PEAK_WEIGHT * peak
        if batch_index % LOG_STEPS == 0:
            if peak is not None:
                self.log("train/peak", peak, on_step=True, on_epoch=False)
            self.log("train/fingerprint", fingerprint, on_step=True, on_epoch=False)
            self.log("train/formula", formula, on_step=True, on_epoch=False)
            self.log("train/loss", total, prog_bar=True, on_step=True, on_epoch=False)
        return total

    def configure_optimizers(self):
        parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if name.startswith(HANDED)
        ]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=self.config.trainer.learning_rate,
            weight_decay=self.config.trainer.weight_decay,
            fused=True,
        )
        scheduler = cosine_schedule(
            optimizer,
            int(self.trainer.estimated_stepping_batches),
            self.config.trainer.warmup_fraction,
        )
        return step_schedule(optimizer, scheduler)


def run(cli: StageCLI) -> None:
    config = load_config(cli.config)
    run_dir = config.paths.output_root / cli.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, cli.config, {}, resolved)
    L.seed_everything(config.seed, workers=True)
    dataset = SimulatedSpectra(
        cli.simulated, config.generation.mass_tolerance_ppm, config.fingerprint.bits
    )
    loader = DataLoader(
        dataset,
        batch_size=cli.batch,
        shuffle=True,
        drop_last=True,
        collate_fn=dataset.collate,
        num_workers=config.trainer.num_workers,
        persistent_workers=True,
        pin_memory=True,
    )
    module = SimulatedStage(resolved, None if cli.encoder is None else str(cli.encoder))
    trainer = run_trainer(
        run_dir, config.trainer.precision, cli.epochs, [], enable_checkpointing=False
    )
    trainer.fit(module, loader)
    state = {
        name: value
        for name, value in module.model.state_dict().items()
        if name.startswith(HANDED) and not name.startswith("encoder.memory.")
    }
    torch.save(state, run_dir / "encoder.pt")
    (run_dir / "handed.json").write_text(json.dumps(sorted(state), indent=1) + "\n")


if __name__ == "__main__":
    CliApp.run(StageCLI)
