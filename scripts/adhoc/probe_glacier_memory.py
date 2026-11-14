import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from tqdm import tqdm

from enveda_casmi.chemistry import SHIFTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import INTENSITIES, MZS, SPECTRA, spectrum_tensors
from enveda_casmi.data.spectra import ADDUCT_IDS, SpectrumArrays, mass_corrections
from enveda_casmi.modeling.encoder import SpectrumEncoder

ADDUCT = "[M+H]+"
PEAKS = 100
DECIMALS = 4
NOVEL = 0.7
BATCH = 256
NEIGHBOURS = 32
FETCHED = 256
BANK_CHUNK = 131072
QUERY_CHUNK = 512
SIMULATED_OWNERS = 10**8
MISSING = -1.0
PREFIX = "model.encoder."


class MemoryCLI(CLISettings):
    model_config = describe(
        "Bet 3 step 0, project environment, CPU: GLACIER-predicted [M+H]+ spectra of "
        "the validation-300 truths and their mined isomers are encoded as memory rows "
        "(normalised precursor embedding) by a finished encoder screen, beside the "
        "molecules' real [M+H]+ query spectra. Reads (1) the truth's reciprocal rank "
        "among its isomers by cosine between each real query and each candidate's "
        "simulated row (nearest grid energy, all energies averaged when the query has "
        "none; also the best energy and the mean embedding), averaged over the "
        "molecule's spectra; (2) with the simulated rows added to the screen's saved "
        "memory bank, whether the truth's simulated row is among the query's 32 "
        "nearest structures (one row per structure, the search's deduplication), its "
        "top-1 rate and the simulated share of the 32. Writes molecules.parquet, "
        "queries.parquet and summary.json"
    )

    run: Path = Field(description="Run folder of the encoder screen")
    data: Path = Field(description="Folder of probe_forward_model_export.py")
    predictions: Path = Field(description="Folder of predict_forward_spectra.py")
    isomers: Path = Field(
        description="molecules.parquet of probe_forward_model_isomers.py"
    )
    output: Path = Field(description="Directory to write")

    def cli_cmd(self) -> None:
        run(self)


def load_encoder(cli: MemoryCLI) -> tuple[SpectrumEncoder, dict, object]:
    config = load_config(cli.run / "config.yaml")
    small = config.model_copy(
        update={
            "model": config.model.model_copy(
                update={"memory_rows": 1, "memory_structures": 1}
            )
        }
    )
    encoder = SpectrumEncoder(small)
    state = torch.load(
        cli.run / "fold-0" / "checkpoints" / "last.ckpt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )["state_dict"]
    own = {
        key[len(PREFIX) :]: value
        for key, value in state.items()
        if key.startswith(PREFIX) and not key.startswith(PREFIX + "memory.")
    }
    loaded = encoder.load_state_dict(own, strict=False)
    missing = [key for key in loaded.missing_keys if not key.startswith("memory.")]
    if missing or loaded.unexpected_keys:
        raise ValueError(f"checkpoint mismatch: {missing} {loaded.unexpected_keys}")
    return encoder.eval(), state, config


def merged(mzs: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kept = heights > 0
    keys, inverse = np.unique(np.round(mzs[kept], DECIMALS), return_inverse=True)
    sums = np.bincount(inverse, weights=heights[kept], minlength=len(keys))
    order = np.argsort(-sums)[:PEAKS]
    return keys[order], sums[order] / sums.max()


def simulated_arrays(rows: pl.DataFrame, predictions: Path) -> SpectrumArrays:
    source_mzs = np.load(predictions / "mzs.npy", mmap_mode="r")
    source_heights = np.load(predictions / "intensities.npy", mmap_mode="r")
    mzs = np.zeros((rows.height, PEAKS), dtype=np.float32)
    heights = np.zeros_like(mzs)
    counts = np.zeros(rows.height, dtype=np.int16)
    for place, index in enumerate(rows["index"].to_numpy()):
        keys, sums = merged(source_mzs[index], source_heights[index])
        mzs[place, : len(keys)] = keys
        heights[place, : len(keys)] = sums
        counts[place] = len(keys)
    masses = {
        text: ExactMolWt(Chem.MolFromSmiles(text)) + SHIFTS[ADDUCT]
        for text in rows["smiles"].unique().to_list()
    }
    size = rows.height
    return SpectrumArrays(
        mzs=mzs,
        intensities=heights,
        counts=counts,
        precursors=np.array(
            [masses[text] for text in rows["smiles"]], dtype=np.float32
        ),
        energies=rows["energy"].to_numpy().astype(np.float32),
        energy_spans=np.zeros(size, dtype=np.float32),
        signal_levels=np.full(size, MISSING, dtype=np.float32),
        timstof=np.zeros(size, dtype=np.float32),
        adducts=np.full(size, ADDUCT_IDS[ADDUCT], dtype=np.int8),
        peak_shifts=np.zeros(size, dtype=np.float32),
    )


def real_arrays(spectra: pl.DataFrame, config) -> tuple[SpectrumArrays, np.ndarray]:
    extra = (
        pl.scan_parquet(config.spectra_dir / SPECTRA)
        .select("row", "energy_span", "signal_level", "timstof")
        .filter(pl.col("row").is_in(spectra["row"].implode()))
        .collect()
    )
    rows = mass_corrections(
        spectra.join(extra, on="row").with_columns(
            adduct_id=pl.col("adduct").replace_strict(ADDUCT_IDS, return_dtype=pl.Int8)
        )
    ).sort("row")
    shifts = rows["precursor_shift"].to_numpy()
    arrays = SpectrumArrays(
        mzs=np.load(config.spectra_dir / MZS, mmap_mode="r"),
        intensities=np.load(config.spectra_dir / INTENSITIES, mmap_mode="r"),
        counts=rows["count"].to_numpy(),
        precursors=(rows["precursor_mz"].to_numpy() + shifts).astype(np.float32),
        energies=rows["energy"].to_numpy(),
        energy_spans=rows["energy_span"].to_numpy(),
        signal_levels=rows["signal_level"].to_numpy(),
        timstof=rows["timstof"].to_numpy(),
        adducts=rows["adduct_id"].to_numpy(),
        peak_shifts=rows["peak_shift"].to_numpy(),
    )
    return arrays, rows


@torch.inference_mode()
def encode(
    encoder: SpectrumEncoder,
    arrays: SpectrumArrays,
    positions: np.ndarray,
    description: str,
) -> torch.Tensor:
    vectors = []
    for start in tqdm(range(0, len(positions), BATCH), desc=description):
        indices = np.arange(start, min(start + BATCH, len(positions)))
        batch = spectrum_tensors(arrays, indices, positions[indices])
        _, _, _, precursor = encoder.backbone_tokens(batch)
        vectors.append(F.normalize(precursor.float(), dim=-1))
    return torch.cat(vectors)


def reciprocal_rank(scores: np.ndarray) -> float:
    return 1.0 / (1 + int((scores[1:] >= scores[0]).sum()))


@torch.inference_mode()
def bank_search(
    queries: torch.Tensor, embeddings: torch.Tensor, owners: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    best_scores = torch.full((len(queries), FETCHED), -2.0)
    best_owners = torch.full((len(queries), FETCHED), -1, dtype=torch.long)
    for start in tqdm(range(0, len(embeddings), BANK_CHUNK), desc="bank"):
        keys = embeddings[start : start + BANK_CHUNK].float()
        chunk_owners = owners[start : start + BANK_CHUNK].long()
        empty = chunk_owners < 0
        for first in range(0, len(queries), QUERY_CHUNK):
            part = slice(first, first + QUERY_CHUNK)
            scores = (queries[part] @ keys.T).masked_fill(empty, -2.0)
            values, slots = scores.topk(min(FETCHED, scores.shape[1]), dim=1)
            pooled = torch.cat([best_scores[part], values], dim=1)
            pooled_owners = torch.cat([best_owners[part], chunk_owners[slots]], dim=1)
            kept, order = pooled.topk(FETCHED, dim=1)
            best_scores[part] = kept
            best_owners[part] = pooled_owners.gather(1, order)
    return best_scores, best_owners


def run(cli: MemoryCLI) -> None:
    torch.set_num_threads(4)
    encoder, state, config = load_encoder(cli)
    spectra = pl.read_parquet(
        cli.data / "spectra.parquet",
        columns=[
            "row",
            "structure",
            "ingest_lib",
            "adduct",
            "energy",
            "precursor_mz",
            "count",
        ],
    ).filter(pl.col("adduct") == ADDUCT)
    candidates = pl.read_parquet(cli.data / "candidates.parquet")
    predicted = (
        pl.read_parquet(cli.predictions / "rows.parquet")
        .with_row_index("index")
        .filter(pl.col("adduct") == ADDUCT, pl.col("count") > 0)
    )
    grid = np.array(sorted(predicted["energy"].unique().to_list()))
    complete = (
        predicted.group_by("smiles")
        .agg(pl.len().alias("energies"))
        .filter(pl.col("energies") == len(grid))
        .select("smiles")
    )
    predicted = predicted.join(complete, on="smiles").sort("smiles", "energy")
    texts = predicted["smiles"].unique(maintain_order=True)
    text_ids = {text: place for place, text in enumerate(texts.to_list())}
    simulated = encode(
        encoder,
        simulated_arrays(predicted, cli.predictions),
        np.arange(predicted.height),
        "simulated",
    ).view(len(texts), len(grid), -1)
    arrays, real_rows = real_arrays(spectra, config)
    queries = encode(encoder, arrays, real_rows["row"].to_numpy(), "real")
    query_structures = real_rows["structure"].to_numpy()
    query_energies = real_rows["energy"].to_numpy()
    structure_ids = dict(
        pl.read_parquet(
            config.structures_dir / "structures.parquet",
            columns=["smiles", "structure"],
        )
        .filter(pl.col("smiles").is_in(texts.implode()))
        .iter_rows()
    )
    text_owner = np.array(
        [
            structure_ids.get(text, SIMULATED_OWNERS + place)
            for place, text in enumerate(texts.to_list())
        ],
        dtype=np.int64,
    )
    records = []
    lists = {}
    for (structure,), group in candidates.group_by("structure", maintain_order=True):
        ordered = [
            text for text in group.sort("slot")["smiles"].to_list() if text in text_ids
        ]
        mask = query_structures == structure
        if (
            len(ordered) < 2
            or ordered[0] != group.sort("slot")["smiles"][0]
            or not mask.any()
        ):
            continue
        lists[structure] = ordered
        keys = simulated[[text_ids[text] for text in ordered]]
        cosines = torch.einsum("qd,ced->qce", queries[mask], keys).numpy()
        nearest = np.zeros(len(ordered))
        best = np.zeros(len(ordered))
        for row, energy in enumerate(query_energies[mask]):
            nearest += (
                cosines[row, :, int(np.abs(grid - energy).argmin())]
                if energy > 0
                else cosines[row].mean(axis=1)
            )
            best += cosines[row].max(axis=1)
        mean_keys = F.normalize(keys.mean(dim=1), dim=-1)
        averaged = (queries[mask] @ mean_keys.T).numpy().sum(axis=0)
        records.append(
            {
                "structure": structure,
                "candidates": len(ordered) - 1,
                "embedding_nearest_rr": reciprocal_rank(nearest),
                "embedding_best_rr": reciprocal_rank(best),
                "embedding_mean_rr": reciprocal_rank(averaged),
                "embedding_truth": float(nearest[0] / mask.sum()),
                "embedding_others": float(nearest[1:].mean() / mask.sum()),
            }
        )
    embeddings = state[PREFIX + "memory.embeddings"]
    owners = state[PREFIX + "memory.owners"]
    validation = torch.from_numpy(np.unique(query_structures).astype(np.int64))
    leaked = int(torch.isin(owners.long(), validation).sum())
    real_scores, real_owners = bank_search(queries, embeddings, owners)
    flat = simulated.reshape(-1, simulated.shape[-1])
    flat_owners = torch.from_numpy(np.repeat(text_owner, len(grid)))
    simulated_scores = queries @ flat.T
    values, slots = simulated_scores.topk(FETCHED, dim=1)
    scores = torch.cat([real_scores, values], dim=1)
    found = torch.cat([real_owners, flat_owners[slots]], dim=1)
    origin = torch.cat(
        [
            torch.zeros_like(real_owners, dtype=torch.bool),
            torch.ones_like(slots, dtype=torch.bool),
        ],
        dim=1,
    )
    order = scores.argsort(dim=1, descending=True)
    scores, found, origin = (
        scores.gather(1, order),
        found.gather(1, order),
        origin.gather(1, order),
    )
    rows = []
    for index in range(len(queries)):
        owners_seen, sources = [], []
        for owner, source in zip(found[index].tolist(), origin[index].tolist()):
            if owner < 0 or owner in owners_seen:
                continue
            owners_seen.append(owner)
            sources.append(source)
            if len(owners_seen) == NEIGHBOURS:
                break
        truth = int(query_structures[index])
        position = owners_seen.index(truth) if truth in owners_seen else -1
        rows.append(
            {
                "row": int(real_rows["row"][index]),
                "structure": truth,
                "truth_top1": position == 0,
                "truth_top32": position >= 0,
                "truth_position": position,
                "simulated_share": float(np.mean(sources)),
            }
        )
    per_query = pl.DataFrame(rows)
    molecules = (
        pl.read_parquet(cli.isomers)
        .select(
            "structure",
            "nearest",
            "fingerprint_rr",
            "massspecgym",
            "entropy_kept_nearest_rr",
        )
        .join(pl.DataFrame(records), on="structure")
    )
    per_query = per_query.join(
        molecules.select("structure", "nearest", "massspecgym"), on="structure"
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    molecules.write_parquet(cli.output / "molecules.parquet")
    per_query.write_parquet(cli.output / "queries.parquet")
    groups = {
        "all": pl.lit(True),
        "novel": pl.col("nearest") < NOVEL,
        "not in MassSpecGym train": pl.col("massspecgym") != "train",
        "not in MassSpecGym train, novel": (pl.col("massspecgym") != "train")
        & (pl.col("nearest") < NOVEL),
    }
    isomer_table = pl.concat(
        [
            molecules.filter(mask).select(
                pl.lit(name).alias("group"),
                pl.len().alias("molecules"),
                pl.col("fingerprint_rr").mean().alias("fingerprint"),
                pl.col("entropy_kept_nearest_rr").mean().alias("glacier_entropy"),
                pl.col("embedding_nearest_rr").mean().alias("embedding_nearest"),
                pl.col("embedding_best_rr").mean().alias("embedding_best"),
                pl.col("embedding_mean_rr").mean().alias("embedding_mean"),
                pl.col("embedding_truth").mean().alias("truth_cosine"),
                pl.col("embedding_others").mean().alias("others_cosine"),
            )
            for name, mask in groups.items()
        ]
    )
    memory_table = pl.concat(
        [
            per_query.filter(mask)
            .select(
                pl.lit(name).alias("group"),
                pl.len().alias("queries"),
                pl.col("structure").n_unique().alias("molecules"),
                pl.col("truth_top1").mean().alias("top1"),
                pl.col("truth_top32").mean().alias("top32"),
                pl.col("simulated_share").mean().alias("simulated_share"),
                pl.col("truth_position")
                .filter(pl.col("truth_position") >= 0)
                .median()
                .alias("median_position"),
            )
            .with_columns(
                molecule_top32=per_query.filter(mask)
                .group_by("structure")
                .agg(pl.col("truth_top32").mean())["truth_top32"]
                .mean()
            )
            for name, mask in groups.items()
        ]
    )
    summary = {
        "bank_rows": int((owners >= 0).sum()),
        "bank_rows_of_validation_structures": leaked,
        "simulated_rows": int(flat.shape[0]),
        "isomers": isomer_table.to_dicts(),
        "memory": memory_table.to_dicts(),
    }
    (cli.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with pl.Config(tbl_cols=20, tbl_width_chars=240, float_precision=3):
        print(f"bank rows {summary['bank_rows']}, of validation structures {leaked}")
        print(isomer_table)
        print(memory_table)


if __name__ == "__main__":
    CliApp.run(MemoryCLI)
