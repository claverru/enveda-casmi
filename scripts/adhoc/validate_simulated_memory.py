import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_same_molecule as same
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import INTENSITIES, MZS, batch_to, spectrum_tensors
from enveda_casmi.data.spectra import ADDUCT_IDS, SpectrumArrays
from enveda_casmi.modeling.memory import REFRESH_BATCH, SHARPNESS, refresh_memory
from enveda_casmi.training.lightning import (
    RELATIVE_SIMILARITY,
    MoleculeDataModule,
    MoleculeModule,
)
from enveda_casmi.training.runs import run_trainer

MISSING = -1.0
STRUCTURE_CHUNK = 32_768
METRICS = (
    "val/bit_recall",
    "val/bit_recall_novel",
    "val/bit_recall_relative",
    "val/true_mass",
    "val/true_mass_novel",
    "val/true_mass_relative",
    "val/rare_recall_novel",
    "val/formula_top1",
)


class SimulatedMemoryCLI(CLISettings):
    model_config = describe(
        "Bet 3 step 2: validates a finished encoder-only screen, frozen, with "
        "GLACIER-simulated spectra of pool structures (simulate_glacier_pool.py) "
        "added to its kNN memory as extra rows owned by new structures that carry "
        "their fingerprints and formulas; the fingerprint marginal stays the labelled "
        "one. First the screen as it is, then once per weight w on simulated rows in "
        "the neighbour prior (their kernel weight × w; neighbour search unchanged). "
        "Per variant: the validation metrics, the true fingerprint's Tanimoto hit@10 "
        "among the labelled structures (top round(Σp) bits, per molecule) and memory "
        "hit@1 (leave one validation spectrum out: a sibling spectrum above every "
        "memory row, any and same adduct). Writes one validation run per variant and "
        "summary.json"
    )

    run: Path = Field(description="Run folder of the screen")
    simulated: Path = Field(description="Output folder of simulate_glacier_pool.py")
    weights: tuple[float, ...] = Field(description="Weights on simulated rows")
    output: Path = Field(description="Folder to write")

    def cli_cmd(self) -> None:
        run(self)


def simulated_store(
    directory: Path,
) -> tuple[SpectrumArrays, np.ndarray, np.ndarray, np.ndarray]:
    mzs, heights, owners, fingerprints, formulas, frames = [], [], [], [], [], []
    offset = 0
    for shard in sorted(directory.glob("shard-[0-9][0-9][0-9][0-9]")):
        rows = pl.read_parquet(shard / "rows.parquet").with_row_index("index")
        kept = rows.filter(pl.col("count") > 0)
        index = kept["index"].to_numpy()
        mzs.append(np.load(shard / MZS, mmap_mode="r")[index])
        heights.append(np.load(shard / INTENSITIES, mmap_mode="r")[index])
        owners.append(kept["structure"].to_numpy().astype(np.int64) + offset)
        fingerprints.append(np.load(shard / "fingerprints.npy"))
        formulas.append(np.load(shard / "formulas.npy"))
        frames.append(kept.select("adduct", "energy", "precursor_mz", "count"))
        offset += len(fingerprints[-1])
    frame = pl.concat(frames)
    size = frame.height
    arrays = SpectrumArrays(
        mzs=np.concatenate(mzs),
        intensities=np.concatenate(heights),
        counts=frame["count"].to_numpy(),
        precursors=frame["precursor_mz"].to_numpy().astype(np.float32),
        energies=frame["energy"].to_numpy().astype(np.float32),
        energy_spans=np.zeros(size, dtype=np.float32),
        signal_levels=np.full(size, MISSING, dtype=np.float32),
        timstof=np.zeros(size, dtype=np.float32),
        adducts=frame["adduct"]
        .replace_strict(ADDUCT_IDS, return_dtype=pl.Int8)
        .to_numpy(),
        peak_shifts=np.zeros(size, dtype=np.float32),
    )
    return (
        arrays,
        np.concatenate(owners),
        np.concatenate(fingerprints),
        np.concatenate(formulas),
    )


class SimulatedMemory:
    def __init__(self, module: MoleculeModule, directory: Path):
        self.module = module
        self.store = simulated_store(directory)
        self.refreshed = False
        self.wanted = False
        self.added = False
        self.weight = 1.0
        self.base_structures = None
        self.marginal = None
        memory = module.model.encoder.memory
        self.search = memory.search
        memory.search = self.weighted_search
        module.on_validation_start = self.on_validation_start

    def on_validation_start(self) -> None:
        encoder = self.module.model.encoder
        if not self.refreshed:
            refresh_memory(encoder, self.module.trainer.datamodule.bank_set)
            self.refreshed = True
        if self.wanted and not self.added:
            self.add()
        self.restore()

    def restore(self) -> None:
        memory = self.module.model.encoder.memory
        if self.marginal is None:
            self.marginal = memory.marginal().clone()
        memory.average = self.marginal.to(memory.fingerprints.device)

    @torch.inference_mode()
    def add(self) -> None:
        encoder = self.module.model.encoder
        memory = encoder.memory
        device = memory.embeddings.device
        arrays, owners, fingerprints, formulas = self.store
        self.restore()
        self.base_structures = len(memory.fingerprints)
        queries = []
        indices = np.arange(len(owners))
        for start in tqdm(range(0, len(indices), REFRESH_BATCH), desc="simulated rows"):
            chosen = indices[start : start + REFRESH_BATCH]
            batch = batch_to(spectrum_tensors(arrays, chosen, chosen), device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                _, _, _, precursor = encoder.backbone_tokens(batch)
                queries.append(memory.encode(precursor).to(memory.embeddings.dtype))
        memory.embeddings = torch.cat([memory.embeddings, torch.cat(queries)])
        memory.owners = torch.cat(
            [
                memory.owners,
                torch.from_numpy(owners + self.base_structures).to(
                    device, memory.owners.dtype
                ),
            ]
        )
        memory.fingerprints = torch.cat(
            [memory.fingerprints, torch.from_numpy(fingerprints).to(device)]
        )
        memory.formulas = torch.cat(
            [
                memory.formulas,
                torch.from_numpy(formulas).to(device, memory.formulas.dtype),
            ]
        )
        self.added = True

    def weighted_search(self, queries: torch.Tensor, structures: torch.Tensor):
        found, scores, fetched, fetched_owners = self.search(queries, structures)
        if self.added and self.weight != 1.0:
            shift = math.log(self.weight) / SHARPNESS if self.weight > 0 else -math.inf
            scores = torch.where(found >= self.base_structures, scores + shift, scores)
        return found, scores, fetched, fetched_owners


class Logits:
    def __init__(self, module: MoleculeModule):
        self.rows = module.encoder_rows
        self.logits, self.groups = [], []
        module.encoder_rows = self.encoder_rows

    def encoder_rows(self, batch, tokens, dataset, precisions, bit_metrics) -> None:
        self.logits.append(tokens.logits.float().cpu())
        self.groups += batch["groups"].tolist()
        self.rows(batch, tokens, dataset, precisions, bit_metrics)

    def take(self) -> tuple[torch.Tensor, list]:
        found = torch.cat(self.logits), self.groups
        self.logits, self.groups = [], []
        return found


@torch.inference_mode()
def fingerprint_ranks(
    memory, logits: torch.Tensor, truths: torch.Tensor, structures: int
) -> np.ndarray:
    bits = pool_prior.query_bits(logits.sigmoid()).float()
    truth = memory.unpack(truths)
    shared = (bits * truth).sum(dim=1)
    target = shared / (bits.sum(dim=1) + truth.sum(dim=1) - shared).clamp(min=1)
    above = torch.zeros(len(logits), device=logits.device)
    equal = torch.zeros(len(logits), device=logits.device)
    sizes = bits.sum(dim=1, keepdim=True)
    for start in range(0, structures, STRUCTURE_CHUNK):
        candidates = torch.arange(
            start, min(start + STRUCTURE_CHUNK, structures), device=logits.device
        )
        bank = memory.unpack(candidates)
        common = bits @ bank.T
        values = common / (sizes + bank.sum(dim=1) - common).clamp(min=1)
        above += (values > target.unsqueeze(1)).sum(dim=1)
        equal += (values == target.unsqueeze(1)).sum(dim=1)
    return (1 + above + 0.5 * (equal - 1)).cpu().numpy()


def readouts(module, data, logits: torch.Tensor, groups: list, structures: int) -> dict:
    encoder = module.model.encoder
    memory = encoder.memory
    dataset = data.validation_set
    truths = dataset.group_structures[groups]
    novel = np.array(
        [data.nearest[item] < RELATIVE_SIMILARITY for item in truths.tolist()]
    )
    ranks = fingerprint_ranks(
        memory,
        logits,
        torch.from_numpy(truths.astype(np.int64)).to(logits.device),
        structures,
    )
    frame = same.validation_spectra(dataset, module.config.spectra_dir, data.nearest)
    found, _ = same.encode_spectra(encoder, dataset, frame, False)
    queries = found["query"]
    bank, _ = same.bank_scores(memory.embeddings, memory.owners, queries)
    references = same.reference_scores(frame, queries)
    bank = bank.cpu().numpy()
    spectra_novel = frame["novel"].to_numpy()
    result = {}
    for subset, keep in (
        ("all", np.ones_like(novel)),
        ("novel", novel),
        ("relative", ~novel),
    ):
        result[f"fingerprint_hit10_{subset}"] = float((ranks[keep] <= 10).mean())
        result[f"fingerprint_median_rank_{subset}"] = float(np.median(ranks[keep]))
    for pairing in ("any", "same_adduct"):
        place = same.reference_ranks(references[pairing], bank)
        for subset, keep in (
            ("all", np.ones_like(spectra_novel)),
            ("novel", spectra_novel),
            ("relative", ~spectra_novel),
        ):
            chosen = place[keep & ~np.isnan(place)]
            result[f"memory_hit1_{pairing}_{subset}"] = float((chosen <= 1).mean())
    return result


def run(cli: SimulatedMemoryCLI) -> None:
    config = load_config(cli.run / "config.yaml")
    resolved = config.model_dump(mode="json")
    resolved["paths"]["encoder_weights"] = None
    resolved["paths"]["decoder_weights"] = None
    L.seed_everything(config.seed, workers=True)
    module = MoleculeModule(resolved)
    state = torch.load(
        cli.run / "fold-0" / "checkpoints" / "last.ckpt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )["state_dict"]
    loaded = module.load_state_dict(state, strict=False)
    if loaded.unexpected_keys or loaded.missing_keys:
        raise ValueError(f"checkpoint mismatch: {loaded}")
    del state
    module.model.encoder.memory.load_structures(config.structures_dir)
    structures = len(module.model.encoder.memory.fingerprints)
    memory = SimulatedMemory(module, cli.simulated)
    logits = Logits(module)
    data = MoleculeDataModule(module.config, 0)
    data.setup("validate")
    data.setup = lambda stage: None
    variants = [
        ("screen", None),
        *[(f"simulated-weight-{weight}", weight) for weight in cli.weights],
    ]
    summary = {
        "simulated_rows": len(memory.store[1]),
        "simulated_structures": len(memory.store[2]),
        "variants": {},
    }
    cli.output.mkdir(parents=True, exist_ok=True)
    for name, weight in variants:
        if weight is not None:
            memory.wanted = True
            memory.weight = weight
        trainer = run_trainer(cli.output / name, config.trainer.precision, 1, [])
        metrics = trainer.validate(module, data)[0]
        found, groups = logits.take()
        module.cuda().eval()
        memory.restore()
        found = found.cuda()
        row = {key: float(metrics[key]) for key in METRICS if key in metrics}
        row.update(readouts(module, data, found, groups, structures))
        summary["variants"][name] = row
        (cli.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({name: row}), flush=True)
    table = pl.DataFrame(
        [{"variant": name, **row} for name, row in summary["variants"].items()]
    )
    with pl.Config(tbl_cols=40, tbl_width_chars=400, float_precision=4):
        print(table.transpose(include_header=True, column_names="variant"))


if __name__ == "__main__":
    CliApp.run(SimulatedMemoryCLI)
