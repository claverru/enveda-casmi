import hashlib
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

import scripts.adhoc.probe_pool_prior as pool_prior
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import batch_to, peak_hashes, spectrum_tensors

BANKS = "banks"
SPECTRUM_BATCH = 2048
QUERY_CHUNK = 256
BANK_QUERIES = 1024
BANK_CHUNK = 262_144
STRUCTURE_CHUNK = 16_384
BANK_TOP = 100
POOL_SCALE = 320
SCORES = ("tanimoto", "likelihood", "cosine")
EMBEDDINGS = {"query": "memory query", "pooled": "peak-token mean"}
SUBSETS = ("all", "novel", "relative")
PAIRINGS = {
    "any": "any",
    "same_adduct": "same adduct",
    "other_adduct": "other adduct, same polarity",
    "opposite_polarity": "opposite polarity",
    "same_energy": "same energy",
    "other_energy": "different energy",
    "same_adduct_energy": "same adduct and energy",
    "same_adduct_other_energy": "same adduct, different energy",
    "other_adduct_energy": "different adduct and energy",
}

TIMSTOF_OFF = False


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Same-molecule recognition probe, no training: encode the "
            "fold-0 validation spectra one by one with an encoder taken from a Lightning "
            "checkpoint (encoder-only screen or fine-tune) or from a GeMS-pretrained "
            "encoder.pt (backbone only), and rebuild the training bank with it. (a) "
            "leave one spectrum out and score it against the molecule's other spectra "
            "and every training bank row by cosine, for the memory query and for the "
            "normalised mean of the peak tokens: hit@1, hit@10, MRR, and best reference "
            "against best bank row, by shared adduct, polarity and collision energy; (b) "
            "checkpoints only: rank the true fingerprint among all structure "
            "fingerprints by Tanimoto of the top round(Σp) bits, Bernoulli "
            "log-likelihood and cosine, per molecule and per spectrum; writes per-query "
            "rows and a summary under the output root's run folder"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path | None = Field(
        default=None,
        description="Lightning checkpoint of an encoder-only screen or a fine-tune; "
        "exclusive with --encoder-weights",
    )
    timstof_off: bool = Field(
        default=False,
        description="Set every query's timsTOF input to 0 (prior, bits, formula and "
        "query embedding); the bank keeps its own flags",
    )
    encoder_weights: Path | None = Field(
        default=None,
        description="encoder.pt of an encoder pretraining; the bit head stays "
        "untrained, so only part (a) runs; exclusive with --checkpoint",
    )


def load_backbone(path: Path, resolved: dict):
    from enveda_casmi.training.lightning import MoleculeModule

    module = MoleculeModule(resolved)
    state = torch.load(path, map_location="cpu", weights_only=True)
    loaded = module.model.load_state_dict(state, strict=False)
    if loaded.unexpected_keys:
        raise ValueError(f"unknown weights in {path}: {loaded.unexpected_keys[:5]}")
    return module.eval()


def embeddings(encoder, batch: dict):
    peaks, padding, _, precursor = encoder.backbone_tokens(batch)
    valid = ~padding[:, 1:]
    total = (peaks[:, 1:].float() * valid.unsqueeze(-1)).sum(dim=1)
    pooled = F.normalize(total / valid.sum(dim=1, keepdim=True).clamp(min=1), dim=-1)
    return peaks, padding, encoder.memory.encode(precursor), pooled


@torch.inference_mode()
def build_banks(encoder, dataset) -> torch.Tensor:
    from enveda_casmi.modeling.memory import REFRESH_BATCH

    memory = encoder.memory
    device = memory.embeddings.device
    pooled_bank = torch.zeros_like(memory.embeddings)
    owners = np.repeat(dataset.group_structures, np.diff(dataset.offsets))
    for start in tqdm(range(0, len(dataset.positions), REFRESH_BATCH), desc="bank"):
        spectra = dataset.positions[start : start + REFRESH_BATCH]
        rows = dataset.row_positions[spectra]
        batch = batch_to(spectrum_tensors(dataset.arrays, spectra, rows), device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            _, _, queries, pooled = embeddings(encoder, batch)
        slots = torch.from_numpy(rows.astype(np.int64)).to(device)
        structures = torch.from_numpy(
            owners[start : start + REFRESH_BATCH].astype(np.int64)
        ).to(device)
        memory.update(slots, queries, structures)
        pooled_bank[slots] = pooled.to(pooled_bank.dtype)
    return pooled_bank


def cached_banks(encoder, dataset, checkpoint: Path, output_root: Path) -> None:
    memory = encoder.memory
    rows = dataset.row_positions[dataset.positions].astype(np.int64)
    status = checkpoint.resolve().stat()
    digest = hashlib.sha1(
        f"{checkpoint.resolve()}|{status.st_size}|{status.st_mtime_ns}".encode()
        + rows.tobytes()
    ).hexdigest()[:16]
    path = output_root / BANKS / f"{digest}.pt"
    if path.exists():
        saved = torch.load(
            path, map_location=memory.embeddings.device, weights_only=True
        )
        memory.update(saved["rows"], saved["embeddings"], saved["owners"])
        return
    build_banks(encoder, dataset)
    slots = torch.from_numpy(rows).to(memory.embeddings.device)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save(
        {
            "rows": slots.cpu(),
            "embeddings": memory.embeddings[slots].cpu(),
            "owners": memory.owners[slots].cpu(),
        },
        partial,
    )
    partial.rename(path)


def validation_spectra(dataset, directory: Path, nearest: dict) -> pl.DataFrame:
    from enveda_casmi.data.spectra import POSITIVE_ADDUCT_IDS
    from enveda_casmi.training.lightning import RELATIVE_SIMILARITY

    sizes = np.diff(dataset.offsets)
    arrays = dataset.arrays
    frame = pl.DataFrame(
        {
            "spectrum": dataset.positions,
            "structure": np.repeat(dataset.group_structures, sizes),
            "library": np.repeat(np.array(dataset.group_libraries), sizes),
        }
    ).sort("spectrum")
    spectra = frame["spectrum"].to_numpy()
    rows = dataset.row_positions[spectra]
    return (
        frame.with_columns(
            row=pl.Series(rows),
            peaks=pl.Series(peak_hashes(directory)[rows]),
            adduct=pl.Series(arrays.adducts[spectra]),
            energy=pl.Series(arrays.energies[spectra]),
            energy_span=pl.Series(arrays.energy_spans[spectra]),
            count=pl.Series(arrays.counts[spectra]),
            nearest=pl.Series([nearest[item] for item in frame["structure"].to_list()]),
        )
        .unique(["structure", "peaks"], keep="first", maintain_order=True)
        .drop("peaks")
        .with_columns(
            positive=pl.col("adduct").is_in(POSITIVE_ADDUCT_IDS),
            novel=pl.col("nearest") < RELATIVE_SIMILARITY,
            spectra=pl.len().over("structure"),
        )
    )


@torch.inference_mode()
def encode_spectra(encoder, dataset, frame: pl.DataFrame, fingerprints: bool):
    memory = encoder.memory
    device = memory.embeddings.device
    spectra = frame["spectrum"].to_numpy()
    structures = torch.from_numpy(frame["structure"].to_numpy().astype(np.int64))
    queries, pooled, logits = [], [], []
    for start in tqdm(range(0, len(spectra), SPECTRUM_BATCH), desc="spectra"):
        chosen = spectra[start : start + SPECTRUM_BATCH]
        batch = spectrum_tensors(dataset.arrays, chosen, dataset.row_positions[chosen])
        batch = batch_to(batch, device)
        if TIMSTOF_OFF:
            batch["timstof"] = torch.zeros_like(batch["timstof"])
        owners = torch.arange(len(chosen), device=device)
        own = structures[start : start + SPECTRUM_BATCH].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            peaks, padding, query, mean = embeddings(encoder, batch)
            if fingerprints:
                found, scores, _, _ = memory.search(query, own)
                prior = memory.prior(found, scores, owners, len(chosen))
                logit = encoder.predictor.logits(
                    peaks,
                    padding,
                    owners,
                    pool_prior.prior_logit(prior),
                    batch["peak_tokens"],
                )
                logits.append(logit.float())
        queries.append(query.float())
        pooled.append(mean.float())
    found = {"query": torch.cat(queries), "pooled": torch.cat(pooled)}
    return found, torch.cat(logits) if fingerprints else None


@torch.inference_mode()
def encode_molecules(encoder, loader, dataset, nearest: dict, device):
    from enveda_casmi.training.lightning import RELATIVE_SIMILARITY

    logits, groups = [], []
    for batch in tqdm(loader, desc="molecules"):
        batch = batch_to(batch, device)
        if TIMSTOF_OFF:
            batch["timstof"] = torch.zeros_like(batch["timstof"])
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits.append(encoder(batch).logits.float())
        groups += batch["groups"].tolist()
    structures = dataset.group_structures[groups]
    frame = pl.DataFrame(
        {
            "structure": structures,
            "library": [dataset.group_libraries[group] for group in groups],
            "nearest": [nearest[item] for item in structures.tolist()],
        }
    ).with_columns(novel=pl.col("nearest") < RELATIVE_SIMILARITY)
    return frame, torch.cat(logits)


@torch.inference_mode()
def bank_scores(bank: torch.Tensor, owners: torch.Tensor, queries: torch.Tensor):
    rows = len(bank)
    best, slots = [], []
    for start in tqdm(range(0, len(queries), BANK_QUERIES), desc="search"):
        part = queries[start : start + BANK_QUERIES]
        values, places = [], []
        for first in range(0, rows, BANK_CHUNK):
            keys = bank[first : first + BANK_CHUNK].float()
            scores = part @ keys.T
            empty = owners[first : first + BANK_CHUNK] < 0
            scores.masked_fill_(empty.unsqueeze(0), -torch.inf)
            top = scores.topk(min(BANK_TOP, scores.shape[1]), dim=1)
            values.append(top.values)
            places.append(top.indices + first)
        values = torch.cat(values, dim=1)
        top = values.topk(min(BANK_TOP, values.shape[1]), dim=1)
        best.append(top.values)
        slots.append(torch.cat(places, dim=1).gather(1, top.indices[:, :1]))
    return torch.cat(best), torch.cat(slots).squeeze(1)


def pairings(adducts, positive, energies, spans) -> dict:
    same_adduct = adducts[:, None] == adducts[None]
    same_polarity = positive[:, None] == positive[None]
    known = energies >= 0
    both = known[:, None] & known[None]
    same_energy = (
        both & (energies[:, None] == energies[None]) & (spans[:, None] == spans[None])
    )
    other_energy = both & ~same_energy
    others = ~np.eye(len(adducts), dtype=bool)
    masks = {
        "any": np.ones_like(others),
        "same_adduct": same_adduct,
        "other_adduct": ~same_adduct & same_polarity,
        "opposite_polarity": ~same_polarity,
        "same_energy": same_energy,
        "other_energy": other_energy,
        "same_adduct_energy": same_adduct & same_energy,
        "same_adduct_other_energy": same_adduct & other_energy,
        "other_adduct_energy": ~same_adduct & other_energy,
    }
    return {name: mask & others for name, mask in masks.items()}


@torch.inference_mode()
def reference_scores(frame: pl.DataFrame, queries: torch.Tensor) -> dict:
    stored = queries.bfloat16().float()
    best = {name: np.full(frame.height, np.nan, dtype=np.float32) for name in PAIRINGS}
    structures = frame["structure"].to_numpy()
    adducts = frame["adduct"].to_numpy()
    positive = frame["positive"].to_numpy()
    energies = frame["energy"].to_numpy()
    spans = frame["energy_span"].to_numpy()
    order = np.argsort(structures, kind="stable")
    bounds = np.flatnonzero(np.diff(structures[order])) + 1
    for members in tqdm(np.split(order, bounds), desc="references"):
        if len(members) < 2:
            continue
        index = torch.from_numpy(members).to(queries.device)
        scores = (queries[index] @ stored[index].T).cpu().numpy()
        masks = pairings(
            adducts[members], positive[members], energies[members], spans[members]
        )
        for name, mask in masks.items():
            top = np.where(mask, scores, -np.inf).max(axis=1)
            best[name][members] = np.where(np.isfinite(top), top, np.nan)
    return best


def reference_ranks(best: np.ndarray, bank: np.ndarray) -> np.ndarray:
    above = (bank > best[:, None]).sum(axis=1)
    equal = (bank == best[:, None]).sum(axis=1)
    return np.where(np.isnan(best), np.nan, 1 + above + 0.5 * equal)


def candidate_structures(memory) -> torch.Tensor:
    return torch.arange(len(memory.fingerprints), device=memory.fingerprints.device)


@torch.inference_mode()
def rank_fingerprints(memory, logits: torch.Tensor, structures: np.ndarray) -> dict:
    device = logits.device
    candidates = candidate_structures(memory)
    bank = torch.cat(
        [
            memory.unpack(candidates[start : start + STRUCTURE_CHUNK])
            for start in range(0, len(candidates), STRUCTURE_CHUNK)
        ]
    )
    sizes = bank.sum(dim=1)
    truths = torch.from_numpy(structures.astype(np.int64)).to(device)
    places = torch.searchsorted(candidates, truths)
    if not torch.equal(candidates[places], truths):
        raise ValueError("a true structure is missing from the candidates")
    columns = {
        f"{name}_{field}": []
        for name in SCORES
        for field in ("truth", "other", "rank", "ties")
    }
    columns["query_bits"] = []
    for start in tqdm(range(0, len(logits), QUERY_CHUNK), desc="fingerprints"):
        part = logits[start : start + QUERY_CHUNK]
        place = places[start : start + QUERY_CHUNK].unsqueeze(1)
        probabilities = part.sigmoid()
        bits = pool_prior.query_bits(probabilities).float()
        shared = bits @ bank.T
        union = bits.sum(dim=1, keepdim=True) + sizes - shared
        norms = probabilities.norm(dim=1, keepdim=True) * sizes.sqrt()
        scores = {
            "tanimoto": shared / union.clamp(min=1),
            "likelihood": F.logsigmoid(-part).sum(dim=1, keepdim=True) + part @ bank.T,
            "cosine": (probabilities @ bank.T) / norms.clamp(min=1e-9),
        }
        columns["query_bits"].append(bits.sum(dim=1))
        for name, values in scores.items():
            truth = values.gather(1, place)
            above = (values > truth).sum(dim=1)
            equal = (values == truth).sum(dim=1) - 1
            other = values.scatter(1, place, -torch.inf).max(dim=1).values
            columns[f"{name}_truth"].append(truth.squeeze(1))
            columns[f"{name}_other"].append(other)
            columns[f"{name}_rank"].append(1 + above + 0.5 * equal)
            columns[f"{name}_ties"].append(equal)
    return {name: torch.cat(values).cpu().numpy() for name, values in columns.items()}


def auc(positives: np.ndarray, negatives: np.ndarray) -> float:
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    values = np.concatenate([positives, negatives]).astype(np.float64)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    wins = ranks[: len(positives)].sum() - len(positives) * (len(positives) + 1) / 2
    return float(wins / (len(positives) * len(negatives)))


def subset_masks(novel: np.ndarray) -> dict:
    return {"all": np.ones_like(novel), "novel": novel, "relative": ~novel}


def retrieval_table(frame: pl.DataFrame) -> list[str]:
    lines = [
        (
            "| Embedding | reference | subset | queries | molecules | hit@1, beats every "
            "bank row ↑ | hit@10 ↑ | MRR ↑ | AUC, best reference against best bank row ↑ "
            "| best reference, mean ↑ | best bank row, mean |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    structures = frame["structure"].to_numpy()
    for embedding, title in EMBEDDINGS.items():
        bank = frame[f"{embedding}_best_bank"].to_numpy()
        for name, label in PAIRINGS.items():
            best = frame[f"{embedding}_reference_{name}"].to_numpy()
            ranks = frame[f"{embedding}_rank_{name}"].to_numpy()
            for subset, keep in subset_masks(frame["novel"].to_numpy()).items():
                keep = keep & ~np.isnan(best)
                if not keep.any():
                    continue
                lines.append(
                    f"| {title} | {label} | {subset} | {int(keep.sum())} | "
                    f"{len(np.unique(structures[keep]))} | "
                    f"{(ranks[keep] <= 1).mean():.4f} | {(ranks[keep] <= 10).mean():.4f} "
                    f"| {(1 / ranks[keep]).mean():.4f} | "
                    f"{auc(best[keep], bank[keep]):.4f} | {best[keep].mean():.4f} | "
                    f"{bank[keep].mean():.4f} |"
                )
    return lines


def molecule_average(frame: pl.DataFrame, embedding: str) -> str:
    rank = pl.col(f"{embedding}_rank_any")
    means = (
        frame.filter(rank.is_not_nan())
        .group_by("structure")
        .agg(
            (rank <= 1).mean().alias("hit1"),
            (rank <= 10).mean().alias("hit10"),
            (1 / rank).mean().alias("mrr"),
        )
        .select(pl.all().exclude("structure").mean())
        .row(0)
    )
    return (
        f"{EMBEDDINGS[embedding]}, molecule-averaged, any reference: hit@1 "
        f"{means[0]:.4f}, hit@10 {means[1]:.4f}, MRR {means[2]:.4f}; best bank row's "
        f"Tanimoto to the truth, mean {frame[f'{embedding}_bank_tanimoto'].mean():.3f}"
    )


def fingerprint_table(frames: dict) -> list[str]:
    lines = [
        (
            "| Query | score | subset | queries | hit@1 ↑ | hit@10 ↑ | median rank ↓ | "
            f"median rank × {POOL_SCALE} ↓ | AUC, truth against best other ↑ | "
            "truth score, mean | best other score, mean |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for level, frame in frames.items():
        for name in SCORES:
            ranks = frame[f"{name}_rank"].to_numpy()
            truth = frame[f"{name}_truth"].to_numpy()
            other = frame[f"{name}_other"].to_numpy()
            for subset, keep in subset_masks(frame["novel"].to_numpy()).items():
                if not keep.any():
                    continue
                median = np.median(ranks[keep])
                lines.append(
                    f"| {level} | {name} | {subset} | {int(keep.sum())} | "
                    f"{(ranks[keep] <= 1).mean():.4f} | {(ranks[keep] <= 10).mean():.4f} "
                    f"| {median:.1f} | {median * POOL_SCALE:,.0f} | "
                    f"{auc(truth[keep], other[keep]):.4f} | {truth[keep].mean():.4f} | "
                    f"{other[keep].mean():.4f} |"
                )
    return lines


def retrieval_rows(frame, memory, banks: dict, found: dict) -> pl.DataFrame:
    device = memory.embeddings.device
    structures = torch.from_numpy(frame["structure"].to_numpy().astype(np.int64))
    columns = {}
    for embedding in EMBEDDINGS:
        queries = found[embedding]
        bank, slots = bank_scores(banks[embedding], memory.owners, queries)
        owners = memory.owners[slots].long().unsqueeze(1)
        tanimoto = memory.tanimoto(structures.to(device), owners).squeeze(1)
        bank = bank.cpu().numpy()
        best = reference_scores(frame, queries)
        columns[f"{embedding}_best_bank"] = bank[:, 0]
        columns[f"{embedding}_bank_structure"] = owners.squeeze(1).cpu().numpy()
        columns[f"{embedding}_bank_tanimoto"] = tanimoto.cpu().numpy()
        for name in PAIRINGS:
            columns[f"{embedding}_reference_{name}"] = best[name]
            columns[f"{embedding}_rank_{name}"] = reference_ranks(best[name], bank)
    return frame.with_columns(
        **{name: pl.Series(values) for name, values in columns.items()}
    ).filter(pl.col("spectra") >= 2)


def fingerprint_rows(frame: pl.DataFrame, memory, logits) -> pl.DataFrame:
    structures = frame["structure"].to_numpy()
    ranked = rank_fingerprints(memory, logits, structures)
    truth = torch.cat(
        [
            memory.unpack(
                torch.from_numpy(
                    structures[start : start + STRUCTURE_CHUNK].astype(np.int64)
                ).to(logits.device)
            )
            for start in range(0, len(structures), STRUCTURE_CHUNK)
        ]
    ).bool()
    predicted = logits > 0
    hits = (predicted & truth).sum(dim=1).float()
    ranked["bit_recall"] = (hits / truth.sum(dim=1).clamp(min=1)).cpu().numpy()
    ranked["bit_precision"] = (hits / predicted.sum(dim=1).clamp(min=1)).cpu().numpy()
    return frame.with_columns(
        **{name: pl.Series(values) for name, values in ranked.items()}
    )


def probe(config, encoder, data, pooled_bank, run_dir, source, fingerprints) -> str:
    from enveda_casmi.training.lightning import RELATIVE_SIMILARITY

    memory = encoder.memory
    dataset = data.validation_set
    frame = validation_spectra(dataset, config.spectra_dir, data.nearest)
    found, logits = encode_spectra(encoder, dataset, frame, fingerprints)
    banks = {"query": memory.embeddings, "pooled": pooled_bank}
    retrieval = retrieval_rows(frame, memory, banks, found)
    retrieval.write_parquet(run_dir / "retrieval.parquet")
    lines = [
        "# Same-molecule recognition probe",
        "",
        f"encoder {source}",
        (
            f"validation: {len(dataset)} molecules, {frame['structure'].n_unique()} "
            f"structures, {frame.height} spectra after dropping repeated peak lists "
            f"within a structure; novel: nearest training Tanimoto < "
            f"{RELATIVE_SIMILARITY}"
        ),
        "",
        "## Spectra: leave one out against the training bank",
        "",
        (
            f"Every spectrum of a structure with at least two spectra is a query "
            f"({retrieval.height} queries, {retrieval['structure'].n_unique()} "
            f"structures); its references are the structure's other validation spectra "
            f"that fit the row's pairing, stored as the bank stores them (bfloat16). "
            f"Two embeddings, each against a bank of the same embedding rebuilt with "
            f"this encoder: the memory query (normalised precursor token) and the "
            f"normalised mean of the valid peak tokens. Scores are cosines in float32 "
            f"against {int((memory.owners >= 0).sum()):,} bank rows, none of the query's "
            f"structure. The rank of the best reference counts bank rows above it "
            f"(ties count half), capped at {BANK_TOP + 1}. Energy pairings need both "
            "energies known; same energy means equal mean and span."
        ),
        "",
        *retrieval_table(retrieval),
        "",
        *[molecule_average(retrieval, embedding) for embedding in EMBEDDINGS],
    ]
    if fingerprints:
        spectrum_rows = fingerprint_rows(frame, memory, logits)
        spectrum_rows.write_parquet(run_dir / "fingerprint-spectra.parquet")
        molecules, logits = encode_molecules(
            encoder,
            data.val_dataloader(),
            dataset,
            data.nearest,
            memory.embeddings.device,
        )
        molecule_rows = fingerprint_rows(molecules, memory, logits)
        molecule_rows.write_parquet(run_dir / "fingerprint-molecules.parquet")
        lines += [
            "",
            "## Fingerprint: rank of the truth among the structure fingerprints",
            "",
            (
                f"Predicted bit probabilities of the model's forward, per molecule (the "
                f"validation loader's spectrum sets) and per spectrum (one-spectrum "
                f"molecules), scored against {len(candidate_structures(memory)):,} "
                f"structure fingerprints, the truth among them. tanimoto: top round(Σp) "
                f"bits; likelihood: Σ[y log p + (1 − y) log(1 − p)]; cosine: "
                f"probabilities against bits. Ties rank in the middle, so structures "
                f"sharing the truth's fingerprint cost hit@1. The 85.8M pool is about "
                f"{POOL_SCALE}× this set, so rank × {POOL_SCALE} is a crude estimate of "
                "the rank at that scale."
            ),
            "",
            *fingerprint_table({"molecule": molecule_rows, "spectrum": spectrum_rows}),
        ]
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    return summary


def main() -> None:
    from enveda_casmi.training.lightning import MoleculeDataModule
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    if (args.checkpoint is None) == (args.encoder_weights is None):
        raise ValueError("give exactly one of --checkpoint and --encoder-weights")
    global TIMSTOF_OFF
    TIMSTOF_OFF = args.timstof_off
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    device = torch.device("cuda")
    if args.checkpoint is None:
        module = load_backbone(args.encoder_weights, resolved)
    else:
        module = pool_prior.load_module(
            args.checkpoint, resolved, config.validation.molecules
        )
    module.to(device)
    encoder = module.model.encoder
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    encoder.memory.load_structures(config.structures_dir)
    pooled_bank = build_banks(encoder, data.train_set)
    summary = probe(
        config,
        encoder,
        data,
        pooled_bank,
        run_dir,
        args.checkpoint or args.encoder_weights,
        args.checkpoint is not None,
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
