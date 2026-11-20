import multiprocessing
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import TEST_ADDUCT_IDS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.spectra import mass_corrections
from enveda_casmi.flare.data import SPECTRA, graph_batch, peak_batch
from enveda_casmi.flare.graphs import GraphStore, graph_of, write_graphs
from enveda_casmi.flare.model import FlareScorer
from enveda_casmi.flare.peaks import annotate_peaks
from enveda_casmi.training.lightning import fold_rows

sys.path.insert(0, str(Path(__file__).parent))
from build_mist_annotations import BAND_WIDTH, MISSING_ENERGY, TOP_BAND
from read_glacier_finetune import peaks_of

MAX_SPECTRA = 16
CHUNK = 20000


class ScoreCLI(CLISettings):
    model_config = describe(
        "Scores validation candidates with a FLARE scorer of train_flare_scorer.py: "
        "for the open-regime rows of a union.parquet of probe_bet4_mist_rerank.py, "
        "each molecule's fold-0 validation spectra (test adducts, at most 16) are "
        "annotated with each candidate formula, split in groups of four spectra, "
        "and every candidate with that formula gets its mean alignment score over "
        "the groups. Writes flare_features.parquet (structure, library, smiles, "
        "flare, peaks) for probe_flare_rerank.py"
    )

    config: Path = Field(description="Experiment YAML file")
    union: Path = Field(description="union.parquet of probe_bet4_mist_rerank.py")
    checkpoint: Path = Field(description="Checkpoint of train_flare_scorer.py")
    output: Path = Field(description="Directory to write")
    batch: int = Field(default=512, description="Candidates per forward")
    workers: int = Field(default=4, description="Graph processes")
    threads: int = Field(default=4, description="Torch CPU threads")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        run(self)


def candidate_graphs(cli: ScoreCLI, texts: list[str]) -> pl.DataFrame:
    with multiprocessing.get_context("spawn").Pool(cli.workers) as pool:
        found = list(
            tqdm(
                pool.imap(graph_of, texts, chunksize=1024),
                total=len(texts),
                desc="graphs",
            )
        )
    kept = [index for index, item in enumerate(found) if item is not None]
    write_graphs(cli.output, [found[index][:2] for index in kept])
    return pl.DataFrame(
        {
            "smiles": [texts[index] for index in kept],
            "formula": [",".join(map(str, found[index][2])) for index in kept],
        }
    ).with_row_index("graph")


def spectra_of(config, molecules: pl.DataFrame) -> pl.DataFrame:
    _, validation, _ = fold_rows(config, 0)
    rows = (
        validation.filter(
            pl.col("adduct_id").is_in(TEST_ADDUCT_IDS), pl.col("count") > 0
        )
        .with_columns(pl.col("structure").cast(pl.Int32))
        .join(
            molecules,
            left_on=["structure", "ingest_lib"],
            right_on=["structure", "library"],
        )
        .sort("row")
    )
    rows = rows.filter(
        pl.int_range(pl.len()).over("structure", "ingest_lib") < MAX_SPECTRA
    )
    return mass_corrections(rows).with_columns(
        band=pl.when(pl.col("energy") == MISSING_ENERGY)
        .then(-1)
        .otherwise((pl.col("energy") / BAND_WIDTH).floor().clip(0, TOP_BAND))
        .cast(pl.Int64)
    )


def annotated(config, jobs: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    forms, intensities = [], []
    for start in tqdm(range(0, jobs.height, CHUNK), desc="annotate"):
        part = jobs.slice(start, CHUNK)
        mzs, heights = peaks_of(part["row"].to_numpy(), config.spectra_dir)
        found, values = annotate_peaks(
            np.array([text.split(",") for text in part["formula"]], np.int16),
            part["adduct_id"].to_numpy(),
            mzs + part["peak_shift"].to_numpy()[:, None],
            heights,
            part["count"].to_numpy(),
            (part["precursor_mz"] + part["precursor_shift"]).to_numpy(),
        )
        forms.append(found)
        intensities.append(values)
    return np.concatenate(forms), np.concatenate(intensities)


def grouped(values: np.ndarray, fill) -> np.ndarray:
    groups = -(-len(values) // SPECTRA)
    padded = np.full((groups * SPECTRA, *values.shape[1:]), fill, values.dtype)
    padded[: len(values)] = values
    return padded.reshape(groups, SPECTRA, *values.shape[1:])


@torch.inference_mode()
def scores(model, store, device, cli, peaks: dict, graphs: np.ndarray) -> np.ndarray:
    peaks = {name: value.to(device) for name, value in peaks.items()}
    embedded = model.peak_embeddings(peaks)
    found = []
    for start in range(0, len(graphs), cli.batch):
        ids = graphs[start : start + cli.batch]
        batch = graph_batch(store, ids[None])
        graph = {name: value.to(device) for name, value in batch["graph"].items()}
        atoms, present = model.atom_embeddings(graph, len(ids))
        aligned = model.alignment(
            embedded,
            peaks["intensities"],
            atoms.unsqueeze(0).expand(len(embedded), -1, -1, -1),
            present.unsqueeze(0).expand(len(embedded), -1, -1),
        )
        found.append(aligned.mean(dim=0).float().cpu().numpy())
    return np.concatenate(found)


def run(cli: ScoreCLI) -> None:
    torch.set_num_threads(cli.threads)
    config = load_config(cli.config, overrides={"validation": {"molecules": 2048}})
    cli.output.mkdir(parents=True, exist_ok=False)
    union = (
        pl.read_parquet(cli.union, columns=["structure", "library", "smiles", "regime"])
        .filter(pl.col("regime") == "open", pl.col("smiles").is_not_null())
        .select("structure", "library", "smiles")
        .unique()
    )
    table = candidate_graphs(cli, union["smiles"].unique().sort().to_list())
    candidates = union.join(table, on="smiles").sort(
        "structure", "library", "formula", "graph"
    )
    spectra = spectra_of(config, candidates.select("structure", "library").unique())
    pairs = candidates.select("structure", "library", "formula").unique()
    jobs = spectra.join(
        pairs, left_on=["structure", "ingest_lib"], right_on=["structure", "library"]
    ).sort("structure", "ingest_lib", "formula", "row")
    forms, intensities = annotated(config, jobs)
    jobs = jobs.with_row_index("job").filter(pl.Series((intensities > 0).any(axis=1)))
    device = torch.device(cli.device)
    model = FlareScorer()
    model.load_state_dict(
        torch.load(cli.checkpoint, map_location="cpu", weights_only=False)["flare"]
    )
    model.eval().to(device)
    store = GraphStore(cli.output)
    listed = {
        key: part["graph"].to_numpy()
        for key, part in candidates.group_by(
            "structure", "library", "formula", maintain_order=True
        )
    }
    parts = []
    groups = jobs.group_by("structure", "ingest_lib", "formula", maintain_order=True)
    for key, part in tqdm(groups, total=len(listed), desc="score"):
        chosen = part["job"].to_numpy()
        measured = grouped(intensities[chosen], 0)
        peaks = peak_batch(
            grouped(forms[chosen], 0),
            measured,
            grouped(part["adduct_id"].to_numpy().astype(np.int64), 0),
            grouped(part["band"].to_numpy(), -1),
            np.tile(np.array(key[2].split(","), np.int16), (len(measured), 1)),
        )
        graphs = listed[key]
        parts.append(
            pl.DataFrame(
                {
                    "structure": key[0],
                    "library": key[1],
                    "graph": graphs,
                    "flare": scores(model, store, device, cli, peaks, graphs),
                    "peaks": int((measured > 0).sum()),
                },
                schema_overrides={"structure": pl.Int32, "graph": pl.UInt32},
            )
        )
    found = pl.concat(parts).join(table.select("graph", "smiles"), on="graph")
    found.select("structure", "library", "smiles", "flare", "peaks").write_parquet(
        cli.output / "flare_features.parquet"
    )
    print(
        {
            "candidates": union.height,
            "scored": found.height,
            "molecules": found.select("structure", "library").unique().height,
            "molecule-formula pairs": len(parts),
        },
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(ScoreCLI)
