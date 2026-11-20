import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder import batches
from enveda_casmi.crossencoder.batches import TOKEN_BUDGET, ListBatches, evaluation_plan
from enveda_casmi.crossencoder.references import bank_spectra
from enveda_casmi.crossencoder.store import MEASURED_SPECTRA, WORLDS
from enveda_casmi.crossencoder.training import RankerModule, loader
from scripts.adhoc.replay_ranker_kernel import PREFIX, TIMSTOF

sys.path.insert(0, str(Path(__file__).parent))
from probe_forward_model_isomers import similarities

CLASS_TWO = WORLDS.index("class 2")
MEMORY_OWNERS = "memory_owners.npy"


class ReadCLI(CLISettings):
    model_config = describe(
        "Per-molecule read of the tims_ kernel replay (replay_ranker_kernel.py's work "
        "directory): for each checkpoint, every class-2 list candidate's ranker score; "
        "per molecule the truth's rank, labelled and bank flags, spectral rank and "
        "score, fingerprint and de novo ranks, the winner's same fields, and the "
        "full-resolution best cosine of the truth's and the winner's bank spectra "
        "against the query's merged peaks. Writes candidates.parquet and "
        "molecules.parquet"
    )

    work: Path = Field(description="replay_ranker_kernel.py --work directory")
    checkpoints: dict[str, Path] = Field(description="Run name to ranker checkpoint")
    spectra: dict[str, int] = Field(
        default_factory=dict, description="Measured spectra a block per run name"
    )
    joint: Path = Field(
        default=Path("outputs/kaggle/joint-novo-v4/dataset"),
        description="Folder of scripts.pipeline.export_joint (memory owners)",
    )
    output: Path = Field(description="Directory to write")
    config: Path = Field(
        default=Path("configs/baseline.yaml"), description="Local config (bank spectra)"
    )
    threads: int = Field(default=8, description="Torch threads")

    def cli_cmd(self) -> None:
        run(self)


def scored(run_dir: Path, checkpoint: Path) -> pl.DataFrame:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    options = saved["hyper_parameters"]["options"] | {
        "root": str(run_dir),
        "pack": str(run_dir / "packs" / "joint"),
        "compile": False,
    }
    module = RankerModule.load_from_checkpoint(
        checkpoint, map_location="cpu", options=options
    )
    module.setup("test")
    module.eval()
    cache = module.cache
    lists = cache.lists[CLASS_TWO]
    present = cache.eligible(CLASS_TWO, cache.split("test"))
    plan, worlds = evaluation_plan(cache, present, CLASS_TWO, TOKEN_BUDGET)
    dataset = ListBatches(cache, plan, worlds, 0, False, False, False, 0.0, 0.0, 0.0)
    rows = []
    for batch in tqdm(loader(dataset, 0), desc=checkpoint.parent.parent.name):
        with torch.inference_mode():
            scores = module.model(batch).float().numpy()
        for place, item in enumerate(batch["molecules"].numpy()):
            span = lists.span(int(item))
            size = span.stop - span.start
            rows.append(
                pl.DataFrame(
                    {
                        "molecule": np.full(size, int(item), np.int32),
                        "sid": lists.sids[span].astype(np.int32),
                        "score": scores[place, :size].astype(np.float32),
                    }
                )
            )
    return pl.concat(rows)


def run(cli: ReadCLI) -> None:
    torch.set_num_threads(cli.threads)
    run_dir = cli.work / "run"
    molecules = (
        pl.read_parquet(run_dir / "molecules.parquet")
        .with_row_index("molecule")
        .select(pl.col("molecule").cast(pl.Int32), "molecule_id")
    )
    structures = pl.read_parquet(run_dir / "structures.parquet").select(
        "sid", "key", "labelled"
    )
    candidates = pl.read_parquet(
        run_dir / "packs" / "joint" / "candidates-class2.parquet"
    ).drop("truth")
    solution = pl.read_csv(TIMSTOF / "solution.csv").select(
        molecule_id=pl.lit(PREFIX) + pl.col("molecule_id"),
        answer=pl.col("smiles").map_elements(metric_key, return_dtype=pl.String),
    )
    sources = pl.read_parquet(TIMSTOF / "molecules.parquet").select(
        molecule_id=pl.lit(PREFIX) + pl.col("molecule_id"), source="source"
    )
    base = (
        candidates.join(structures, on="sid")
        .join(molecules, on="molecule")
        .join(solution, on="molecule_id")
        .with_columns(truth=pl.col("key") == pl.col("answer"))
    )
    saved = cli.output / "candidates.parquet"
    done = (
        pl.read_parquet(saved, columns=["run"])["run"].unique().to_list()
        if saved.exists()
        else []
    )
    frames = [pl.read_parquet(saved)] if done else []
    for name, checkpoint in cli.checkpoints.items():
        if name in done:
            continue
        batches.MEASURED_SPECTRA = cli.spectra.get(name, MEASURED_SPECTRA)
        fresh = scored(run_dir, checkpoint).with_columns(run=pl.lit(name))
        frames.append(
            fresh.join(base, on=["molecule", "sid"]).with_columns(
                place=pl.col("score")
                .rank("ordinal", descending=True)
                .over("run", "molecule")
            )
        )
    batches.MEASURED_SPECTRA = MEASURED_SPECTRA
    table = pl.concat(frames, how="diagonal_relaxed").filter(
        pl.col("run").is_in(list(cli.checkpoints))
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    table.write_parquet(saved)
    truth = table.filter("truth").select(
        "run",
        "molecule",
        truth_place="place",
        truth_score="score",
        truth_labelled=pl.col("labelled") >= 0,
        truth_bank="bank",
        truth_spectral_rank="spectral_rank",
        truth_spectral_score="spectral_score",
        truth_fingerprint_rank="fingerprint_rank",
        truth_novo_rank="novo_rank",
        truth_labelled_id="labelled",
    )
    winner = (
        table.filter(~pl.col("truth"))
        .sort("score", descending=True)
        .group_by("run", "molecule", maintain_order=True)
        .first()
        .select(
            "run",
            "molecule",
            winner_score="score",
            winner_labelled=pl.col("labelled") >= 0,
            winner_bank="bank",
            winner_spectral_rank="spectral_rank",
            winner_spectral_score="spectral_score",
            winner_fingerprint_rank="fingerprint_rank",
            winner_novo_rank="novo_rank",
            winner_formula="formula_match",
            winner_labelled_id="labelled",
        )
    )
    per = (
        molecules.join(solution, on="molecule_id")
        .join(sources, on="molecule_id")
        .join(truth, on="molecule", how="left")
        .join(winner, on=["run", "molecule"], how="left")
        .filter(pl.col("run").is_not_null())
    )
    config = load_config(cli.config)
    bank = bank_spectra(config, np.load(cli.joint / MEMORY_OWNERS))
    rows_of = dict(
        bank.group_by("structure")
        .agg("row", "count")
        .select("structure", pl.struct("row", "count"))
        .iter_rows()
    )
    mzs = np.load(config.spectra_dir / "mzs.npy", mmap_mode="r")
    heights = np.load(config.spectra_dir / "intensities.npy", mmap_mode="r")
    match_mz = np.load(run_dir / "match_mz.npy", mmap_mode="r")
    match_height = np.load(run_dir / "match_height.npy", mmap_mode="r")

    def best(molecule: int, labelled: int | None) -> float | None:
        if labelled is None or labelled < 0 or labelled not in rows_of:
            return None
        found = rows_of[labelled]
        top = 0.0
        for slot in range(match_mz.shape[1]):
            heights_q = np.asarray(match_height[molecule, slot], np.float64)
            kept = heights_q > 0
            if not kept.any():
                continue
            mz_q = np.asarray(match_mz[molecule, slot], np.float64)[kept]
            order = np.argsort(mz_q)
            query = (mz_q[order], np.sqrt(heights_q[kept][order]))
            for row, count in zip(found["row"], found["count"], strict=True):
                ref_mz = np.asarray(mzs[row, :count], np.float64)
                ref_h = np.sqrt(np.asarray(heights[row, :count], np.float64))
                top = max(top, similarities(*query, ref_mz, ref_h)[1])
        return top

    pairs = per.select("molecule", "truth_labelled_id", "winner_labelled_id").unique()
    truth_cos, winner_cos = {}, {}
    for molecule, truth_id, winner_id in tqdm(
        pairs.iter_rows(), total=pairs.height, desc="cosine"
    ):
        truth_cos[(molecule, truth_id)] = best(molecule, truth_id)
        winner_cos[(molecule, winner_id)] = best(molecule, winner_id)
    per = per.with_columns(
        truth_cosine=pl.Series(
            [
                truth_cos.get((m, t))
                for m, t in zip(per["molecule"], per["truth_labelled_id"], strict=True)
            ],
            dtype=pl.Float64,
        ),
        winner_cosine=pl.Series(
            [
                winner_cos.get((m, w))
                for m, w in zip(per["molecule"], per["winner_labelled_id"], strict=True)
            ],
            dtype=pl.Float64,
        ),
    )
    per.write_parquet(cli.output / "molecules.parquet")
    summary = per.group_by("run").agg(
        molecules=pl.len(),
        first=(pl.col("truth_place") == 1).mean(),
        listed=pl.col("truth_place").is_not_null().mean(),
        truth_labelled=pl.col("truth_labelled").mean(),
        truth_bank=pl.col("truth_bank").mean(),
        lost_winner_labelled=pl.col("winner_labelled")
        .filter(pl.col("truth_place") > 1)
        .mean(),
        lost_winner_bank=pl.col("winner_bank").filter(pl.col("truth_place") > 1).mean(),
        lost_truth_cosine=pl.col("truth_cosine")
        .filter(pl.col("truth_place") > 1)
        .median(),
        lost_winner_cosine=pl.col("winner_cosine")
        .filter(pl.col("truth_place") > 1)
        .median(),
    )
    with pl.Config(tbl_cols=-1, tbl_width_chars=240, float_precision=3):
        print(summary)


if __name__ == "__main__":
    CliApp.run(ReadCLI)
