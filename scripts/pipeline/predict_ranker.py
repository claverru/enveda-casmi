import gc
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.batches import TOKEN_BUDGET, ListBatches, evaluation_plan
from enveda_casmi.crossencoder.peaks import (
    assemble,
    glacier_predictor,
    predict_missing,
    predicted_folder,
    query_arrays,
    wanted_pairs,
)
from enveda_casmi.crossencoder.store import (
    CONDITION_CLASSES,
    CONDITION_SLOTS,
    MEMBERS,
    MOLECULES,
    OWN_ROWS,
    PAIR_ROWS,
    PARTNERS,
    REFERENCE,
    REFERENCE_DIR,
    REFERENCE_HEIGHT,
    REFERENCE_INSTRUMENT,
    REFERENCE_MZ,
    STRUCTURES,
    STRUCTURES_DIR,
    WORLDS,
    candidate_file,
    novo_file,
    pack_directory,
)
from enveda_casmi.crossencoder.training import RankerModule, loader
from enveda_casmi.crossencoder.worlds import BANNED, query_frame
from enveda_casmi.data.spectra import (
    NEGATIVE_ADDUCT_IDS,
    POSITIVE_ADDUCT_IDS,
    spectrum_features,
)
from enveda_casmi.evaluation.metrics import SEPARATOR, validate_submission
from enveda_casmi.glacier.training import ConditionedGlacier
from enveda_casmi.inference.generation import FALLBACK_SMILES
from enveda_casmi.kaggle import discover_data_root
from scripts.adhoc.build_crossencoder_caches import Candidates, Encode, Pool

PACK = "joint"
SPLIT = "test"
CLASS_TWO = WORLDS.index("class 2")
CONFIG = "config.yaml"
GUESSES = 25


class PredictRankerCLI(CLISettings):
    model_config = describe(
        "Write submission.csv with the one-model ranker: the test molecules become a "
        "truth-less cross-encoder set (structure -1, split test) and run the training "
        "caches' own stages for the class-2 world, where nothing is masked: raw query "
        "peaks and conditions, the joint model's fused probabilities, encoder tokens "
        "and spectral lists (Encode), the pool lists cut by the pre-ranker "
        "(Pool), the joint_novo.py de novo lists (merged-64 recipe, top 25 by count), "
        "the merged candidate tables with priors and scalars (Candidates), the "
        "GLACIER peaks of every candidate under the query's conditions and the bank's "
        "measured-peak store (bank-references of build_crossencoder_caches.py) linked "
        "as the set's reference store; the ranker scores the class-2 lists and the "
        "top 25 by score are written"
    )

    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")
    checkpoint: Path = Field(description="Ranker Lightning checkpoint")
    novo: tuple[Path, ...] = Field(
        description="joint_novo.py outputs (--samples 64), one per GPU share, as a "
        "JSON list"
    )
    glacier: Path = Field(description="Fine-tuned ten-adduct GLACIER glacier.pt")
    references: Path = Field(
        description="Folder holding reference/ written by build_crossencoder_caches.py "
        "bank-references"
    )
    output: Path = Field(description="Submission CSV to write")
    work: Path = Field(description="Directory for the set and its caches")
    data_root: Path | None = Field(
        default=None,
        description="Directory of test.parquet; defaults to the Kaggle input mount",
    )
    pool: Path = Field(
        default=Path("data/prepared/pretraining-v1.1-da70167cce11"),
        description="Structure pool directory",
    )
    retrieval: Path = Field(
        default=Path("data/prepared/retrieval-v1-62af54aa18f0"),
        description="Retrieval cache directory",
    )
    structures: Path = Field(
        default=STRUCTURES_DIR,
        description="Bundle with the labelled structure keys and prior arrays",
    )
    members: Path = Field(default=MEMBERS, description="Database members parquet")
    member_names: Path | None = Field(
        default=None,
        description="Stored member names read in place of decoding the pool rows",
    )
    device: str = Field(default="cuda", description="Torch device")
    threads: int = Field(default=4, description="Torch threads")
    workers: int = Field(
        default=4, description="Decoding, parsing and GLACIER featurization processes"
    )
    glacier_batch: int = Field(default=64, description="GLACIER batch")
    tokens: int = Field(
        default=TOKEN_BUDGET, description="Padded stream tokens a batch"
    )

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        device = torch.device(self.device if torch.cuda.is_available() else "cpu")
        data_root = self.data_root or discover_data_root()
        timings = {}

        def timed(name, action):
            started = time.perf_counter()
            action()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            timings[name] = round(time.perf_counter() - started, 1)
            print(json.dumps({name: timings[name]}), flush=True)

        config = written_config(self.joint, self.work)
        common = {"output": self.work, "config": config, "threads": self.threads}
        packed = common | {"pack": PACK}
        timed("set", lambda: build_set(data_root, self.work, config))
        timed("references", lambda: link_references(self.references, self.work))
        timed(
            "encode",
            lambda: Encode(**packed, joint=self.joint, device=str(device)).cli_cmd(),
        )
        sources = {
            "pool": self.pool,
            "retrieval_dir": self.retrieval,
            "structures": self.structures,
            "workers": self.workers,
        }
        timed(
            "pool",
            lambda: Pool(**packed, **sources, device=str(device)).cli_cmd(),
        )
        timed("novo", lambda: stage_novo(self.novo, self.work))
        timed(
            "candidates",
            lambda: Candidates(
                **packed,
                **sources,
                members=self.members,
                member_names=self.member_names,
            ).cli_cmd(),
        )
        timed(
            "predicted",
            lambda: predicted_peaks(
                self.work, self.glacier, self.glacier_batch, self.workers, device
            ),
        )
        ranked = {}
        timed(
            "score",
            lambda: ranked.update(
                ranker_lists(self.work, self.checkpoint, self.tokens, device)
            ),
        )
        molecules = pl.read_parquet(self.work / MOLECULES)["molecule_id"].to_list()
        submission = pl.DataFrame(
            [
                (name, SEPARATOR.join(ranked.get(name) or [FALLBACK_SMILES]))
                for name in molecules
            ],
            schema=["molecule_id", "smiles"],
            orient="row",
        )
        validate_submission(
            submission, pl.read_csv(data_root / "sample_submission.csv")
        )
        self.output.parent.mkdir(parents=True, exist_ok=True)
        submission.write_csv(self.output)
        print(json.dumps({"timings": timings}), flush=True)


def written_config(joint: Path, work: Path) -> Path:
    resolved = yaml.safe_load((joint / CONFIG).read_text())
    resolved["paths"]["data_root"] = str(joint.resolve())
    resolved["trainer"]["num_workers"] = 0
    work.mkdir(parents=True, exist_ok=True)
    target = work / CONFIG
    target.write_text(yaml.safe_dump(resolved))
    return target


def build_set(data_root: Path, work: Path, config: Path) -> None:
    from enveda_casmi.config import load_config

    spectra = pl.read_parquet(data_root / "test.parquet")
    features = spectrum_features(spectra)
    grouped = features.group_by("molecule_id", maintain_order=True).agg(
        pl.col("neutral_mass").median().alias("mass"),
        positive=pl.col("adduct_id").is_in(POSITIVE_ADDUCT_IDS).any(),
        negative=pl.col("adduct_id").is_in(NEGATIVE_ADDUCT_IDS).any(),
    )
    molecules = grouped.select(
        "molecule_id",
        structure=pl.lit(-1, pl.Int32),
        library=pl.lit(SPLIT),
        metric_key=pl.lit(None, pl.String),
        mass=pl.col("mass").cast(pl.Float64),
        polarity=(
            pl.col("positive").cast(pl.Int8) + 2 * pl.col("negative").cast(pl.Int8)
        ),
        documented=pl.lit(False),
        coconut=pl.lit(False),
        novel=pl.lit(False),
        nearest=pl.lit(0.0),
        split=pl.lit(SPLIT),
        exact_copy=pl.lit(False),
    )
    molecules.write_parquet(work / MOLECULES)
    spectra.write_parquet(work / "test.parquet")
    size = molecules.height
    np.savez(
        work / BANNED, lengths=np.zeros(size, np.int64), rows=np.zeros(0, np.int64)
    )
    np.save(work / REFERENCE, np.zeros((size, 2), bool))
    np.save(work / PARTNERS, np.arange(size))
    molecules, spectra = query_frame(work)
    for name, array in query_arrays(spectra, load_config(config), size).items():
        np.save(work / name, array)


def link_references(source: Path, work: Path) -> None:
    folder = work / REFERENCE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for name in (PAIR_ROWS, REFERENCE_MZ, REFERENCE_HEIGHT, REFERENCE_INSTRUMENT):
        target = folder / name
        target.unlink(missing_ok=True)
        target.symlink_to((source / REFERENCE_DIR / name).resolve())
    size = pl.read_parquet(work / MOLECULES).height
    np.save(folder / OWN_ROWS, np.full((size, CONDITION_CLASSES), -1, np.int32))


def stage_novo(paths: tuple[Path, ...], work: Path) -> None:
    frame = pl.concat(
        [
            pl.read_parquet(
                path, columns=["molecule_id", "novo_smiles", "novo_counts", "samples"]
            )
            for path in paths
        ]
    ).with_columns(
        pl.col("novo_smiles").list.head(GUESSES),
        pl.col("novo_counts").list.head(GUESSES),
    )
    target = pack_directory(work, PACK)
    target.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(target / novo_file(True, SPLIT))


def predicted_peaks(
    work: Path, weights: Path, batch: int, workers: int, device: torch.device
) -> None:
    table = pl.read_parquet(work / STRUCTURES, columns=["smiles"])
    candidates = [
        pl.read_parquet(
            pack_directory(work, PACK) / candidate_file(world),
            columns=["molecule", "sid"],
        )
        for world in range(len(WORLDS))
    ]
    pairs = wanted_pairs(candidates, np.load(work / CONDITION_SLOTS), table.height)
    folder = predicted_folder(work)
    model = ConditionedGlacier.load(weights, device)
    added = predict_missing(
        folder,
        pairs,
        table["smiles"].to_list(),
        glacier_predictor(model, batch, workers, device),
        "glacier",
    )
    assemble(folder, table.height)
    print(f"{len(pairs)} pairs wanted, {added} predicted", flush=True)


def ranker_lists(
    work: Path, checkpoint: Path, tokens: int, device: torch.device
) -> dict[str, list[str]]:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    options = saved["hyper_parameters"]["options"] | {
        "root": str(work),
        "pack": str(pack_directory(work, PACK)),
        "compile": False,
    }
    module = RankerModule.load_from_checkpoint(
        checkpoint, map_location="cpu", options=options
    )
    module.setup("test")
    module.to(device).eval()
    cache = module.cache
    lists = cache.lists[CLASS_TWO]
    present = cache.eligible(CLASS_TWO, cache.split(SPLIT))
    smiles = cache.structures["smiles"].to_list()
    names = cache.molecules["molecule_id"].to_list()
    found = {}
    if not len(present):
        return found
    plan, worlds = evaluation_plan(cache, present, CLASS_TWO, tokens)
    dataset = ListBatches(cache, plan, worlds, 0, False, False, False, 0.0, 0.0, 0.0)
    half = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    for batch in tqdm(loader(dataset, 0), desc="ranker"):
        batch = {name: value.to(device) for name, value in batch.items()}
        with (
            torch.inference_mode(),
            torch.autocast(device.type, dtype=torch.bfloat16, enabled=half),
        ):
            scores = module.model(batch).float().cpu().numpy()
        for place, item in enumerate(batch["molecules"].cpu().numpy()):
            span = lists.span(int(item))
            size = span.stop - span.start
            order = np.argsort(-scores[place, :size], kind="stable")[:GUESSES]
            found[names[int(item)]] = [
                smiles[lists.sids[span][index]] for index in order
            ]
    return found


if __name__ == "__main__":
    CliApp.run(PredictRankerCLI)
