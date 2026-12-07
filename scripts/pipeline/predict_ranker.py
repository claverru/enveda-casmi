import gc
import json
import shutil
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
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.analogue_match import write_analogue_match
from enveda_casmi.crossencoder.batches import TOKEN_BUDGET, ListBatches, evaluation_plan
from enveda_casmi.crossencoder.derivatives import write_derivatives
from enveda_casmi.crossencoder.library_match import (
    BANK_PEAKS_DIR,
    write_library_match,
)
from enveda_casmi.crossencoder.peaks import (
    assemble,
    check_store,
    glacier_predictor,
    iceberg_predictor,
    predict_missing,
    predicted_folder,
    query_arrays,
    wanted_pairs,
)
from enveda_casmi.crossencoder.priors import write_set_priors
from enveda_casmi.crossencoder.stages import Candidates, Encode, Pool
from enveda_casmi.crossencoder.store import (
    CONDITION_CLASSES,
    CONDITION_SLOTS,
    DEFAULT_PRIOR_WIDTH,
    DEPTH_LISTED,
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
    WIDE_DIR,
    WIDE_EACH,
    WIDE_ENERGIES,
    WIDE_PEAKS,
    WIDE_TOKENS_DIR,
    WORLDS,
    candidate_file,
    channel_enabled,
    novo_file,
    pack_directory,
    prior_width_of,
    validate_prior_width,
)
from enveda_casmi.crossencoder.training import RankerModule, excluded, loader
from enveda_casmi.crossencoder.wide_match import write_wide_match, write_wide_tokens
from enveda_casmi.crossencoder.worlds import BANNED, query_frame
from enveda_casmi.data.dataset import KEYS
from enveda_casmi.data.spectra import (
    NEGATIVE_ADDUCT_IDS,
    POSITIVE_ADDUCT_IDS,
    spectrum_features,
)
from enveda_casmi.evaluation.metrics import SEPARATOR, validate_submission
from enveda_casmi.glacier.training import ConditionedGlacier
from enveda_casmi.iceberg.model import Iceberg
from enveda_casmi.inference.generation import FALLBACK_SMILES
from enveda_casmi.inference.library_shield import apply_library_shield
from enveda_casmi.inference.ranker_iceberg import RankedList, RankerIceberg
from enveda_casmi.inference.test_network import network_lists
from enveda_casmi.kaggle import discover_data_root
from enveda_casmi.modular.joint import strip_removed_config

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
        "the merged candidate tables with priors and scalars (Candidates), direct "
        "raw-peak library matching and cross-mass analogue propagation (when enabled "
        "by the checkpoint, using --bank-peaks and bank_extra's bank_peaks/), the "
        "predicted peaks of every candidate under the query's conditions from each "
        "forward model the checkpoint was trained with (GLACIER, ICEBERG; none when it "
        "excludes the predicted family), the extra "
        "candidate priors (depositor classes, adduct-pattern likelihoods), and the "
        "bank's measured-peak store (bank-references of "
        "build_crossencoder_caches.py) linked as the set's reference store; the "
        "ranker scores the class-2 lists and the top 25 by score are written"
    )

    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")
    checkpoints: tuple[Path, ...] = Field(
        description="Ranker Lightning checkpoints, JSON list; their raw logits are "
        "averaged per candidate before ranking and the network step"
    )
    member_temperature: float | None = Field(
        default=None,
        description="Combine the checkpoints by the log of the mean over members of "
        "each list's softmax(logit / T) instead of the mean logit",
    )
    attention_temperature: float = Field(
        default=1.0,
        description="Divide attention logits in Attention.attend by this temperature",
    )
    novo: tuple[Path, ...] = Field(
        description="joint_novo.py outputs (--samples 64), one per GPU share, as a "
        "JSON list"
    )
    glacier: Path | None = Field(
        default=None,
        description="Fine-tuned ten-adduct GLACIER glacier.pt (rankers with predicted "
        "GLACIER peaks)",
    )
    iceberg: Path | None = Field(
        default=None,
        description="Fine-tuned ICEBERG iceberg.pt, needed when the checkpoint's "
        "forward models include iceberg",
    )
    references: Path = Field(
        description="Folder holding reference/ written by build_crossencoder_caches.py "
        "bank-references"
    )
    priors: Path = Field(
        description="Folder with depositors.parquet and adducts.npz from "
        "fit_adduct_prior.py, for the candidate priors"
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
    pool_keys: Path | None = Field(
        default=None,
        description="Metric-key codes of the structure pool in pool order "
        "(claverru/casmi-pool-keys keys.parquet); defaults to the pool's",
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
    depth: int | None = Field(
        default=None,
        description="Pre-ranker candidates kept per molecule in the pool lists; "
        "defaults to the checkpoint's training depth",
    )
    rerank: bool = Field(
        default=False,
        description="The champion's ICEBERG step after the ranker: on lists whose best "
        "spectral score is under .90, reorder the top 25 by ICEBERG's entropy "
        "similarity at each spectrum's own energy, z-scored at share .5 of the spread "
        "of the ranker's GLACIER vote (score minus the score with predicted peaks "
        "dropped), rank 1 locked at whole-list softmax .5; needs --iceberg",
    )
    device: str = Field(default="cuda", description="Torch device")
    threads: int = Field(default=4, description="Torch threads")
    workers: int = Field(
        default=4, description="Decoding, parsing and GLACIER featurization processes"
    )
    glacier_batch: int = Field(default=64, description="GLACIER batch")
    iceberg_batch: int = Field(
        default=128, description="Structures per ICEBERG forward pass"
    )
    tokens: int = Field(
        default=TOKEN_BUDGET, description="Padded stream tokens a batch"
    )
    bank_extra: Path | None = Field(
        default=None,
        description="Outside bank rows of export_bank_extra.py, merged into the "
        "spectral lists and the structure set; pass the same folder as --references",
    )
    bank_peaks: Path | None = Field(
        default=None,
        description="Folder holding bank_peaks/ from build_crossencoder_caches.py "
        "bank-peaks, required when the checkpoint uses direct raw-peak library matching",
    )
    scored: Path | None = Field(
        default=None,
        description="Parquet of every molecule's whole scored list (keys, SMILES, "
        "ranker scores and log-sum-exp), after the network step when --network: its "
        "updated top-25 scores in its order (capped at the locked rank 1), then the "
        "rest in score order",
    )
    network: bool = Field(
        default=False,
        description="Rerank positions 2-25 with test-set molecular networking: "
        "spectral cousins among the test molecules lend Tanimoto support from their "
        "top candidates",
    )
    library_shield: bool = Field(
        default=False,
        description="Inference-only raw-peak library matching and Class-1 rank-1 shield "
        "over bank_peaks and bank_extra within +-10 ppm neutral mass; needs --bank-peaks",
    )

    def validate_inputs(self) -> tuple[dict, int, list[str]]:
        if self.attention_temperature <= 0:
            raise ValueError("attention_temperature must be positive")
        options = checkpoint_options(self.checkpoints[0])
        validate_checkpoint_options(options, self.priors)
        for path in self.checkpoints[1:]:
            other = checkpoint_options(path)
            differing = sorted(
                key
                for key in set(options) | set(other)
                if key not in TRAINING_ONLY and options.get(key) != other.get(key)
            )
            if differing:
                raise ValueError(
                    f"{path} differs from {self.checkpoints[0]} in {differing}"
                )
        if self.rerank and len(self.checkpoints) > 1:
            raise ValueError("the ICEBERG rerank takes a single checkpoint")
        depth = self.depth or options.get("depth", DEPTH_LISTED)
        forward = (
            []
            if "predicted" in options["exclude"]
            else options.get("forward_models", ["glacier"])
        )
        if "glacier" in forward and self.glacier is None:
            raise ValueError("the ranker reads GLACIER peaks: pass --glacier")
        if (options.get("wide_match", False) or options.get("wide_tokens", False)) and (
            "glacier" not in forward or self.glacier is None
        ):
            raise ValueError(
                "wide_match and wide_tokens need GLACIER peaks: pass --glacier"
            )
        if "iceberg" in forward and self.iceberg is None:
            raise ValueError("the ranker reads ICEBERG peaks: pass --iceberg")
        if self.rerank and self.iceberg is None:
            raise ValueError("the ICEBERG rerank needs --iceberg")
        if (
            self.rerank
            and "predicted" in options["exclude"]
            and not options.get("reference_peaks", False)
        ):
            raise ValueError(
                "the ICEBERG rerank votes on predicted peaks, which this checkpoint excludes"
            )
        keys = self.pool / KEYS if self.pool_keys is None else self.pool_keys
        if not keys.is_file():
            raise FileNotFoundError(
                f"{keys} is missing: mount claverru/casmi-pool-keys and pass --pool-keys"
            )
        excluded_channels = tuple(options["exclude"])
        use_library_match = channel_enabled(
            options.get("library_match", False), "library_match", excluded_channels
        )
        use_analogue_match = channel_enabled(
            options.get("analogue_match", False), "analogue_match", excluded_channels
        )
        if use_library_match or use_analogue_match or self.library_shield:
            if self.bank_peaks is None:
                raise ValueError("raw-peak library matching/shield needs --bank-peaks")
            if (
                self.bank_extra is not None
                and not (self.bank_extra / BANK_PEAKS_DIR).is_dir()
            ):
                raise ValueError(
                    f"{self.bank_extra} misses {BANK_PEAKS_DIR}/: run "
                    "build_crossencoder_caches.py bank-peaks --extra"
                )
        return options, depth, forward

    def build_caches(
        self,
        data_root: Path,
        config: Path,
        options: dict,
        depth: int,
        forward: list[str],
        device: torch.device,
        timed,
    ) -> None:
        packed = {
            "output": self.work,
            "config": config,
            "threads": self.threads,
            "pack": PACK,
            "bank_extra": self.bank_extra,
        }
        sources = {
            "pool": self.pool,
            "retrieval_dir": self.retrieval,
            "structures": self.structures,
            "workers": self.workers,
            "depth": depth,
        }
        timed("set", lambda: build_set(data_root, self.work, config))
        timed("references", lambda: link_references(self.references, self.work))
        timed(
            "encode",
            lambda: Encode(**packed, joint=self.joint, device=str(device)).cli_cmd(),
        )
        timed(
            "pool",
            lambda: Pool(**packed, **sources, device=str(device)).cli_cmd(),
        )
        timed("novo", lambda: stage_novo(self.novo, self.work))
        excluded_channels = tuple(options["exclude"])
        timed(
            "derivatives",
            lambda: write_derivatives(
                self.work,
                pack_directory(self.work, PACK),
                load_config(config),
                self.pool,
                self.retrieval,
                self.member_names,
                self.workers,
                worlds=(1,),
                split=SPLIT,
            ),
        )
        timed(
            "candidates",
            lambda: Candidates(
                **packed,
                **sources,
                members=self.members,
                member_names=self.member_names,
                pool_keys=self.pool_keys,
            ).cli_cmd(),
        )
        if channel_enabled(
            options.get("library_match", False), "library_match", excluded_channels
        ):
            timed(
                "library_match",
                lambda: write_library_match(
                    self.work,
                    pack_directory(self.work, PACK),
                    self.bank_peaks,
                    load_config(config),
                    device,
                    extra_peaks_path=self.bank_extra,
                ),
            )
        if channel_enabled(
            options.get("analogue_match", False), "analogue_match", excluded_channels
        ):
            timed(
                "analogue_match",
                lambda: write_analogue_match(
                    self.work,
                    pack_directory(self.work, PACK),
                    self.bank_peaks,
                    load_config(config),
                    device,
                    extra_peaks_path=self.bank_extra,
                ),
            )
        if "priors" not in options["exclude"]:
            timed("priors", lambda: write_set_priors(self.work, self.priors))
        predictors = {
            "glacier": lambda: glacier_predictor(
                ConditionedGlacier.load(self.glacier, device),
                self.glacier_batch,
                self.workers,
                device,
            ),
            "iceberg": lambda: iceberg_predictor(
                Iceberg.load(self.iceberg, device), self.iceberg_batch
            ),
        }
        weights = {"glacier": self.glacier, "iceberg": self.iceberg}
        made = {}

        def predictor(name: str):
            if name not in made:
                made[name] = predictors[name]()
            return made[name]

        wide_tokens = options.get("wide_tokens", False)
        for name in [] if wide_tokens else forward:
            timed(
                "predicted" if name == "glacier" else name,
                lambda name=name: predicted_peaks(
                    self.work, name, predictor(name), weights[name]
                ),
            )
        if options.get("wide_match", False) or wide_tokens:
            timed(
                "wide_predicted",
                lambda: wide_peaks(self.work, predictor("glacier"), self.glacier),
            )
            made.clear()
            gc.collect()
        if wide_tokens:
            shutil.rmtree(self.work / WIDE_TOKENS_DIR, ignore_errors=True)
            timed(
                "wide_tokens",
                lambda: print(write_wide_tokens(self.work), flush=True),
            )
        if options.get("wide_match", False):
            timed(
                "wide_match",
                lambda: print(
                    write_wide_match(
                        self.work, pack_directory(self.work, PACK), self.workers
                    ),
                    flush=True,
                ),
            )

    def score_molecules(
        self,
        data_root: Path,
        config: Path,
        options: dict,
        depth: int,
        device: torch.device,
        timed,
    ) -> dict[str, list[str]]:
        ranked: dict[str, RankedList] = {}
        whole: dict[str, tuple[list, list, np.ndarray, float]] = {}
        timed(
            "score",
            lambda: ranked.update(
                ranker_lists(
                    self.work,
                    self.checkpoints,
                    options,
                    depth,
                    self.tokens,
                    device,
                    self.rerank,
                    whole,
                    self.member_temperature,
                    self.attention_temperature,
                )
            ),
        )
        if self.library_shield:
            timed(
                "library_shield",
                lambda: ranked.update(
                    apply_library_shield(
                        data_root,
                        load_config(config),
                        ranked,
                        self.bank_peaks,
                        device,
                        extra_peaks_path=self.bank_extra,
                    )[0]
                ),
            )
        if not self.rerank:
            found = {name: item.smiles for name, item in ranked.items()}
            updated: dict = {}
            if self.network:
                timed(
                    "network",
                    lambda: found.update(
                        network_lists(self.work, ranked, device, updated)
                    ),
                )
            if self.scored is not None:
                write_scored(self.work, networked(whole, updated), self.scored)
            return found
        reranked: dict[str, list[str]] = {}
        timed(
            "rerank",
            lambda: reranked.update(
                rerank_iceberg(
                    self.iceberg,
                    self.iceberg_batch,
                    data_root,
                    config,
                    ranked,
                    device,
                )
            ),
        )
        return reranked

    def write_submission(self, data_root: Path, found: dict[str, list[str]]) -> None:
        molecules = pl.read_parquet(self.work / MOLECULES)["molecule_id"].to_list()
        submission = pl.DataFrame(
            [
                (name, SEPARATOR.join(found.get(name) or [FALLBACK_SMILES]))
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

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        device = torch.device(self.device if torch.cuda.is_available() else "cpu")
        data_root = self.data_root or discover_data_root()
        timings: dict[str, float] = {}

        def timed(name: str, action) -> None:
            started = time.perf_counter()
            action()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            timings[name] = round(time.perf_counter() - started, 1)
            print(json.dumps({name: timings[name]}), flush=True)

        options, depth, forward = self.validate_inputs()
        config = written_config(self.joint, self.work)
        self.build_caches(data_root, config, options, depth, forward, device, timed)
        found = self.score_molecules(data_root, config, options, depth, device, timed)
        self.write_submission(data_root, found)
        print(json.dumps({"timings": timings}), flush=True)


def networked(
    whole: dict[str, tuple[list, list, np.ndarray, float]], updated: dict
) -> dict[str, tuple[list, list, np.ndarray, float]]:
    found = {}
    for name, (keys, smiles, scores, total) in whole.items():
        if name not in updated:
            found[name] = (keys, smiles, scores, total)
            continue
        order, changed = updated[name]
        values = scores.astype(np.float64)
        changed = np.minimum(changed, values[0])
        changed[0] = values[0]
        values[: len(changed)] = changed
        order = np.concatenate([order, np.arange(len(changed), len(values))])
        values = values[order]
        top = values.max()
        found[name] = (
            [keys[index] for index in order],
            [smiles[index] for index in order],
            values,
            float(top + np.log(np.exp(values - top).sum())),
        )
    return found


def write_scored(
    work: Path, whole: dict[str, tuple[list, list, np.ndarray, float]], path: Path
) -> None:
    names = pl.read_parquet(work / MOLECULES)["molecule_id"].to_list()
    empty = ([], [], np.zeros(0, np.float32), 0.0)
    rows = [(name, *whole.get(name, empty)) for name in names]
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "molecule_id": [row[0] for row in rows],
            "keys": [row[1] for row in rows],
            "smiles": [row[2] for row in rows],
            "scores": [row[3].astype(np.float64).tolist() for row in rows],
            "logsumexp": [row[4] for row in rows],
        },
        schema={
            "molecule_id": pl.String,
            "keys": pl.List(pl.String),
            "smiles": pl.List(pl.String),
            "scores": pl.List(pl.Float64),
            "logsumexp": pl.Float64,
        },
    ).write_parquet(path)


def written_config(joint: Path, work: Path) -> Path:
    resolved = strip_removed_config(yaml.safe_load((joint / CONFIG).read_text()))
    resolved["paths"]["data_root"] = str(joint.resolve())
    resolved["trainer"]["num_workers"] = 0
    work.mkdir(parents=True, exist_ok=True)
    target = work / CONFIG
    target.write_text(yaml.safe_dump(resolved))
    return target


def build_set(data_root: Path, work: Path, config: Path) -> None:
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
        massspecgym_train=pl.lit(False),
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
    _, spectra = query_frame(work)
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


def rerank_iceberg(
    path: Path,
    batch: int,
    data_root: Path,
    config: Path,
    ranked: dict[str, RankedList],
    device: torch.device,
) -> dict[str, list[str]]:
    found, counts = RankerIceberg.load(path, batch, device).reordered(
        data_root, load_config(config), ranked
    )
    print(json.dumps({"rerank": counts}), flush=True)
    return found


def stage_novo(paths: tuple[Path, ...], work: Path) -> None:
    if not paths:
        raise ValueError("at least one --novo shard is required")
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
    dups = frame.filter(pl.col("molecule_id").is_duplicated())["molecule_id"].unique()
    if len(dups):
        raise ValueError(
            f"overlapping --novo shards: {len(dups)} duplicate molecule_ids "
            f"(e.g. {dups.head(5).to_list()})"
        )
    expected = set(
        pl.read_parquet(work / MOLECULES, columns=["molecule_id"])[
            "molecule_id"
        ].to_list()
    )
    missing = sorted(expected - set(frame["molecule_id"].to_list()))
    if missing:
        raise ValueError(
            f"incomplete --novo shards: {len(missing)} missing molecule_ids "
            f"(e.g. {missing[:5]})"
        )
    target = pack_directory(work, PACK)
    target.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(target / novo_file(True, SPLIT))


def validate_checkpoint_options(options: dict, priors: Path) -> None:
    if options.get("analogues") or options.get("own_reference"):
        raise ValueError(
            "predict_ranker.py does not support checkpoints with analogues or "
            "own_reference enabled"
        )
    if "priors" not in options["exclude"]:
        validate_prior_width(
            prior_width_of(priors),
            options.get("prior_width", DEFAULT_PRIOR_WIDTH),
            f"--priors {priors}",
        )


def checkpoint_options(checkpoint: Path) -> dict:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return saved["hyper_parameters"]["options"]


def predicted_peaks(
    work: Path, forward: str, predictor, weights: Path | None = None
) -> None:
    table = pl.read_parquet(work / STRUCTURES, columns=["key", "smiles"])
    candidates = [
        pl.read_parquet(
            pack_directory(work, PACK) / candidate_file(world),
            columns=["molecule", "sid"],
        )
        for world in range(len(WORLDS))
        if (pack_directory(work, PACK) / candidate_file(world)).exists()
    ]
    pairs = wanted_pairs(candidates, np.load(work / CONDITION_SLOTS))
    folder = predicted_folder(work, forward)
    if weights is not None:
        check_store(folder, {"model": forward, "weights": str(weights.resolve())})
    added = predict_missing(folder, table, pairs, predictor, forward)
    assemble(folder, folder, table["key"])
    print(f"{len(pairs)} pairs wanted, {added} predicted", flush=True)


def wide_peaks(work: Path, predictor, weights: Path) -> None:
    table = pl.read_parquet(work / STRUCTURES, columns=["key", "smiles"])
    candidates = [
        pl.read_parquet(
            pack_directory(work, PACK) / candidate_file(world),
            columns=["molecule", "sid"],
        )
        for world in range(len(WORLDS))
        if (pack_directory(work, PACK) / candidate_file(world)).exists()
    ]
    pairs = wanted_pairs(candidates, np.load(work / CONDITION_SLOTS))
    folder = work / WIDE_DIR
    check_store(
        folder,
        {
            "model": "glacier",
            "weights": str(weights.resolve()),
            "energies": list(WIDE_ENERGIES),
            "peaks": WIDE_EACH,
        },
    )
    added = predict_missing(
        folder, table, pairs, predictor, "glacier-wide", 0, 1, WIDE_ENERGIES, WIDE_EACH
    )
    kept = assemble(folder, folder, table["key"], WIDE_PEAKS)
    print(f"{len(pairs)} pairs wanted, {added} predicted, {kept} wide", flush=True)


TRAINING_ONLY = {
    "add_roots",
    "compile",
    "pack",
    "read_fold",
    "root",
    "second_weight",
    "shares",
    "steps",
    "steps_per_epoch",
    "val_root",
}


def member_log_mean(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits.astype(np.float64) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    logs = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
    top = logs.max(axis=0)
    return (top + np.log(np.exp(logs - top).mean(axis=0))).astype(np.float32)


def ranker_lists(
    work: Path,
    checkpoints: Path | tuple[Path, ...],
    options: dict,
    depth: int,
    tokens: int,
    device: torch.device,
    vote: bool = False,
    whole: dict | None = None,
    temperature: float | None = None,
    attention_temperature: float = 1.0,
    amp_dtype: str = "auto",
) -> dict[str, RankedList]:
    if isinstance(checkpoints, Path):
        checkpoints = (checkpoints,)
    options = options | {
        "root": str(work),
        "pack": str(pack_directory(work, PACK)),
        "compile": False,
        "depth": depth,
        "worlds": (CLASS_TWO,),
    }
    module = RankerModule.load_from_checkpoint(
        checkpoints[0], map_location="cpu", options=options
    )
    module.setup("test")
    module.to(device).eval()
    models = [module.model]
    for path in checkpoints[1:]:
        other = RankerModule.load_from_checkpoint(
            path, map_location="cpu", options=options
        ).model
        if not torch.equal(other.bit_table, module.model.bit_table.cpu()):
            raise ValueError(f"{path} carries another bit table")
        models.append(other.to(device).eval())
    if attention_temperature != 1.0:
        for model in models:
            model.set_attention_temperature(attention_temperature)
    print(
        json.dumps(
            {
                "rankers": [str(path) for path in checkpoints],
                "attention_temperature": attention_temperature,
            }
        ),
        flush=True,
    )
    cache = module.cache
    lists = cache.lists[CLASS_TWO]
    split_indices = cache.split(SPLIT)
    present = cache.eligible(CLASS_TWO, split_indices)
    smiles = cache.structures["smiles"].to_list()
    keys = cache.structures["key"].to_list()
    names = cache.molecules["molecule_id"].to_list()
    found = {
        names[int(index)]: RankedList(
            [],
            np.zeros(0, np.float32),
            np.zeros(0, np.float32) if vote else None,
            0.0,
            0.0,
        )
        for index in split_indices
    }
    if not len(present):
        return found
    plan, worlds = evaluation_plan(cache, present, CLASS_TWO, tokens)
    dataset = ListBatches(cache, plan, worlds, 0, False, False, False, 0.0, 0.0, 0.0)
    if amp_dtype == "auto":
        if device.type == "cuda":
            cast_dtype = (
                torch.bfloat16
                if torch.cuda.get_device_capability(device)[0] >= 8
                else torch.float16
            )
            half = True
        else:
            cast_dtype = torch.bfloat16
            half = False
    elif amp_dtype == "bf16":
        cast_dtype = torch.bfloat16
        half = device.type == "cuda"
    elif amp_dtype == "fp16":
        cast_dtype = torch.float16
        half = device.type == "cuda"
    elif amp_dtype == "fp32":
        cast_dtype = torch.bfloat16
        half = False
    else:
        raise ValueError(f"Unsupported amp_dtype: {amp_dtype}")
    for batch in tqdm(loader(dataset, 0), desc="ranker"):
        batch = {name: value.to(device) for name, value in batch.items()}
        with (
            torch.inference_mode(),
            torch.autocast(device.type, dtype=cast_dtype, enabled=half),
        ):
            members = (
                torch.stack([model(batch).float() for model in models]).cpu().numpy()
            )
            scores = members.mean(axis=0)
            if vote:
                blind = excluded(
                    batch | {"drops": batch["drops"].clone()}, ["predicted"]
                )
                delta = scores - module.model(blind).float().cpu().numpy()
        scalars = batch["scalars"].float().cpu().numpy()
        for place, item in enumerate(batch["molecules"].cpu().numpy()):
            span = lists.span(int(item))
            size = span.stop - span.start
            row = (
                scores[place, :size]
                if temperature is None
                else member_log_mean(members[:, place, :size], temperature)
            )
            ranking = np.argsort(-row, kind="stable")
            order = ranking[:GUESSES]
            spectral = scalars[place, :size, 0] > 0
            total = float(row.max() + np.log(np.exp(row - row.max()).sum()))
            if whole is not None:
                sids = lists.sids[span][ranking]
                whole[names[int(item)]] = (
                    [keys[sid] for sid in sids],
                    [smiles[sid] for sid in sids],
                    row[ranking],
                    total,
                )
            found[names[int(item)]] = RankedList(
                [smiles[lists.sids[span][index]] for index in order],
                row[order],
                delta[place, :size][order] if vote else None,
                total,
                float(scalars[place, :size, 1][spectral].max(initial=0.0)),
            )
    return found


if __name__ == "__main__":
    CliApp.run(PredictRankerCLI)
