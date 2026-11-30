import json
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import STRUCTURES, MoleculeDataset
from enveda_casmi.modular.formulas import true_formulas
from enveda_casmi.modular.structures import sample_structures
from enveda_casmi.training.lightning import role_rows
from enveda_casmi.training.pretraining import bit_tokens

READ_MOLECULES = 1024
READ_SPECTRUM_MOLECULES = 1280
READ_SAMPLES = 16
READ_BATCH = 256
READS = "decoder-reads.jsonl"


class DecoderRead:
    def __init__(self, config: ExperimentConfig):
        resolved = config.model_dump(mode="json")
        resolved["validation"] |= {
            "subset": "deciding",
            "molecules": READ_SPECTRUM_MOLECULES,
        }
        self.config = ExperimentConfig.model_validate(resolved)
        _, validation, _ = role_rows(self.config)
        dataset = MoleculeDataset(validation, self.config, training=False)
        structures = np.unique(dataset.group_structures)[:READ_MOLECULES]
        graphs = dataset.graphs
        self.structures = structures
        self.formulas = np.asarray(graphs.formulas[structures]).astype(np.int64)
        self.fingerprints = torch.from_numpy(
            np.unpackbits(np.array(graphs.fingerprints[structures]), axis=1)[
                :, : self.config.fingerprint.bits
            ].astype(np.float32)
        )
        self.answers = (
            pl.read_parquet(
                self.config.structures_dir / STRUCTURES, columns=["metric_key"]
            )["metric_key"]
            .gather(structures)
            .to_list()
        )

    @torch.inference_mode()
    def rates(self, model, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
        training = model.training
        model.eval()
        truth_rates, found = [], []
        with (
            torch.random.fork_rng(devices=[device]),
            torch.autocast(device.type, dtype=torch.bfloat16),
        ):
            torch.manual_seed(self.config.seed)
            random = np.random.default_rng(self.config.seed)
            for start in range(0, len(self.structures), READ_BATCH):
                part = slice(start, start + READ_BATCH)
                tokens = bit_tokens(model, self.fingerprints[part].to(device))
                results = sample_structures(
                    model,
                    tokens,
                    true_formulas(self.formulas[part]),
                    READ_SAMPLES,
                    self.config,
                    random,
                )
                for result, answer in zip(results, self.answers[part], strict=True):
                    hits = sum(
                        item.count for item in result.candidates if item.key == answer
                    )
                    truth_rates.append(hits / max(result.samples, 1))
                    found.append(hits > 0)
        model.train(training)
        return np.array(truth_rates), np.array(found)

    def measure(self, model, device: torch.device) -> dict:
        truth_rates, found = self.rates(model, device)
        return {
            "novel_truth_rate": float(truth_rates.mean()),
            "novel_found": float(found.mean()),
            "molecules": len(truth_rates),
        }


class DecoderReads(L.Callback):
    def __init__(self, config: ExperimentConfig, every: int, output: Path):
        self.read = DecoderRead(config)
        self.every = every
        self.output = output

    def on_train_batch_end(self, trainer, module, outputs, batch, index) -> None:
        step = trainer.global_step
        if step and not step % self.every:
            self.record(module, step)

    def record(self, module, step: int) -> None:
        device = torch.device("cuda") if torch.cuda.is_available() else module.device
        module.to(device)
        found = self.read.measure(module.model, device)
        with self.output.open("a") as file:
            file.write(json.dumps({"step": step} | found) + "\n")
