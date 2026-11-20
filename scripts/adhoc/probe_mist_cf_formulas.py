import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig, load_config
from enveda_casmi.data.spectra import mass_corrections
from enveda_casmi.formulas import EXACT_MASSES, formula_keys, formula_scores
from enveda_casmi.inference.generation import (
    MASS_ERROR_PPM,
    VOTE_FLOOR,
    VOTE_WEIGHT,
    ranked_formulas,
    vote_shares,
)
from enveda_casmi.mist_cf.inference import (
    RELEASED_LIMITS,
    filter_logits,
    load_models,
    mist_cf_candidates,
    rank_formulas,
)
from enveda_casmi.mist_cf.model import RELEASED_IONS, TRAINED_IONS

sys.path.insert(0, str(Path(__file__).parent))
from read_glacier_finetune import peaks_of

NOVEL = 0.7
ENCODER_SHORTLIST = 32
TOP = 5
BATCH = 16
VALIDATION_MOLECULES = 2048
SUPPORTED = [index for index, name in enumerate(ADDUCTS) if name in RELEASED_IONS]


class MistCFFormulaCLI(CLISettings):
    model_config = describe(
        "MIST-CF against the encoder's formula ranking, CPU only: on fold-0 validation "
        "units (structure, library, positive adduct) with the encoder screen's own "
        "spectrum subsample, both models rank the same mass-consistent candidates "
        "(10 ppm, our enumeration); MIST-CF through its fast filter (top 256) and its "
        "transformer pooled over the unit's spectra, the encoder by its Gaussian count "
        "head, mass error and kNN votes. Prints top-1, top-5, reciprocal rank and the "
        "no-fit fusion (encoder score plus pooled MIST-CF log-probability over the fast "
        "filter's 256 and the encoder's 32), split by adduct, novel/relative and "
        "MassSpecGym membership. Writes encoder.parquet, units-{alphabet,full}.parquet and summary-{alphabet,full}.json"
    )

    config: Path = Field(description="Experiment YAML file")
    encoder: Path = Field(description="Lightning checkpoint of the encoder screen")
    scorer: Path = Field(description="MIST-CF transformer checkpoint")
    fast_filter: Path = Field(description="MIST-CF fast-filter checkpoint")
    massspecgym: Path = Field(description="MassSpecGym labels.parquet")
    validation: Path = Field(description="Encoder validation rows with nearest")
    subset: Path = Field(description="validation-300 molecules.parquet")
    subset_only: bool = Field(default=False, description="Score validation-300 only")
    alphabet: bool = Field(
        default=True,
        description="Shared candidates within MIST-CF's decomposition alphabet "
        "(S 5, P 3, F, Cl, Br, I 1 each); else our full enumeration",
    )
    device: str = Field(default="cpu", description="Device of the MIST-CF models")
    output: Path = Field(description="Directory to write")
    threads: int = Field(default=4, description="Torch CPU threads")

    def cli_cmd(self) -> None:
        run(self)


def encoder_module(path: Path):
    from enveda_casmi.training.lightning import MoleculeModule

    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    resolved = checkpoint["hyper_parameters"]["config"]
    resolved["validation"]["molecules"] = VALIDATION_MOLECULES
    resolved["trainer"]["num_workers"] = 0
    config = ExperimentConfig.model_validate(resolved)
    module = MoleculeModule(resolved)
    loaded = module.load_state_dict(checkpoint["state_dict"], strict=False)
    if loaded.unexpected_keys or loaded.missing_keys:
        raise ValueError(
            f"weights differ: {loaded.unexpected_keys[:5]} {loaded.missing_keys[:5]}"
        )
    module.eval()
    module.model.encoder.memory.load_structures(config.structures_dir)
    return module, config


def encoder_units(cli: MistCFFormulaCLI, validation: pl.DataFrame) -> pl.DataFrame:
    cached = cli.output / "encoder.parquet"
    if cached.exists():
        return pl.read_parquet(cached)
    from enveda_casmi.data.dataset import MoleculeDataset, batch_to
    from enveda_casmi.training.lightning import formula_rank

    module, config = encoder_module(cli.encoder)
    records = []
    started, spectra = time.time(), 0
    for adduct in SUPPORTED:
        rows = validation.filter(pl.col("adduct_id") == adduct)
        if not rows.height:
            continue
        dataset = MoleculeDataset(rows, config, training=False)
        items = [dataset[index] for index in range(len(dataset))]
        for start in tqdm(range(0, len(items), BATCH), desc=ADDUCTS[adduct]):
            chunk = items[start : start + BATCH]
            batch = batch_to(dataset.collate(chunk), torch.device("cpu"))
            with torch.inference_mode():
                tokens = module.model.encoder(batch)
                means, log_variances = module.model.predict_formula(tokens)
            means = means.float().numpy()
            log_variances = log_variances.float().numpy()
            masses = batch["neutral_masses"].tolist()
            truths = batch["formulas"].numpy().astype(np.int16)
            for index, item in enumerate(chunk):
                votes = None if tokens.votes is None else tokens.votes[index]
                formulas, _ = ranked_formulas(
                    means[index],
                    log_variances[index],
                    masses[index],
                    config.generation.mass_tolerance_ppm,
                    votes,
                )
                group = int(item["group"])
                spectra += len(item["spectra"])
                records.append(
                    {
                        "structure": int(dataset.group_structures[group]),
                        "library": dataset.group_libraries[group],
                        "adduct": ADDUCTS[adduct],
                        "rows": dataset.row_positions[item["spectra"]].tolist(),
                        "mass": masses[index],
                        "truth": truths[index].tolist(),
                        "candidates": len(formulas),
                        "encoder_rank": formula_rank(formulas, truths[index]) + 1,
                        "mean": means[index].tolist(),
                        "log_variance": log_variances[index].tolist(),
                        "voters": []
                        if votes is None
                        else votes[0].astype(np.int16).ravel().tolist(),
                        "vote_weights": [] if votes is None else votes[1].tolist(),
                        "shortlist": formulas[:ENCODER_SHORTLIST]
                        .astype(np.int16)
                        .ravel()
                        .tolist(),
                    }
                )
    elapsed = time.time() - started
    units = pl.DataFrame(records).with_columns(
        encoder_seconds=pl.lit(elapsed), encoder_spectra=pl.lit(spectra)
    )
    units.write_parquet(cached)
    return units


def encoder_scores(unit: dict, formulas: np.ndarray) -> np.ndarray:
    scores = formula_scores(
        formulas.astype(np.float64),
        np.array(unit["mean"]),
        np.array(unit["log_variance"]),
    )
    errors = (formulas @ EXACT_MASSES - unit["mass"]) / unit["mass"] * 1e6
    scores = scores - 0.5 * (errors / MASS_ERROR_PPM) ** 2
    if len(unit["vote_weights"]):
        voters = np.array(unit["voters"], np.int16).reshape(-1, formulas.shape[1])
        shares = vote_shares(
            formulas, voters, np.array(unit["vote_weights"], np.float32)
        )
        scores = scores + VOTE_WEIGHT * np.log(shares + VOTE_FLOOR)
    return scores


def rank_of(scores: np.ndarray, position: int) -> int:
    return 1 + int((np.delete(scores, position) >= scores[position]).sum())


def unit_ranks(unit: dict, ranking) -> dict:
    truth = np.array(unit["truth"], np.int16)
    keys = formula_keys(ranking.formulas)
    found = np.flatnonzero(keys == formula_keys(truth[None])[0])
    logp = np.log(np.maximum(ranking.probabilities, 1e-300))
    errors = (ranking.formulas @ EXACT_MASSES - unit["mass"]) / unit["mass"] * 1e6
    filtered = ranking.filtered
    record = {
        "in_filter": bool(len(found) and filtered[found[0]]),
        "in_scored": bool(len(found)),
        "mist_rank": None,
        "mist_mass_rank": None,
        "fusion_rank": None,
    }
    if record["in_filter"]:
        inside = np.flatnonzero(filtered)
        place = int(np.flatnonzero(inside == found[0])[0])
        record["mist_rank"] = rank_of(logp[inside], place)
        prior = logp - 0.5 * (errors / MASS_ERROR_PPM) ** 2
        record["mist_mass_rank"] = rank_of(prior[inside], place)
    if record["in_scored"]:
        fused = encoder_scores(unit, ranking.formulas) + logp
        record["fusion_rank"] = rank_of(fused, int(found[0]))
    elif unit["encoder_rank"] > 0:
        record["fusion_rank"] = len(ranking.formulas) + unit["encoder_rank"]
    record["mist_top_probability"] = (
        float(ranking.probabilities[0]) if len(logp) else None
    )
    return record


def inchikey_block(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    return None if molecule is None else Chem.MolToInchiKey(molecule)[:14]


def massspecgym_folds(validation: pl.DataFrame, path: Path) -> pl.DataFrame:
    folds = (
        pl.read_parquet(path)
        .with_columns(key=pl.col("inchikey").str.slice(0, 14))
        .group_by("key")
        .agg(
            msg_train=(pl.col("fold") == "train").any(),
            msg_val=(pl.col("fold") == "val").any(),
            msg_test=(pl.col("fold") == "test").any(),
        )
    )
    structures = validation.select(
        "structure", "metric_key", "normalized_smiles"
    ).unique("structure")
    raw = [inchikey_block(text) for text in structures["normalized_smiles"]]
    keys = (
        structures.with_columns(raw=pl.Series(raw, dtype=pl.String))
        .select(
            "structure",
            key=pl.concat_list("metric_key", "raw").list.drop_nulls().list.unique(),
        )
        .explode("key")
        .join(folds, on="key", how="left")
        .group_by("structure")
        .agg(pl.col("msg_train", "msg_val", "msg_test").fill_null(False).any())
    )
    return keys.with_columns(pl.col("structure").cast(pl.Int64))


def metrics(part: pl.DataFrame) -> dict:
    out = {"units": part.height, "structures": part["structure"].n_unique()}
    for name in ("encoder", "mist", "mist_mass", "fusion"):
        ranks = part[f"{name}_rank"].fill_null(0).to_numpy()
        hit = ranks > 0
        out[f"{name}_top1"] = float((hit & (ranks == 1)).mean())
        out[f"{name}_top5"] = float((hit & (ranks <= TOP)).mean())
        out[f"{name}_rr"] = float(np.where(hit, 1.0 / np.maximum(ranks, 1), 0.0).mean())
        out[f"{name}_median_rank"] = float(np.median(np.where(hit, ranks, np.inf)))
    encoder = (part["encoder_rank"].fill_null(0) == 1).cast(pl.Float64).to_numpy()
    for name in ("mist", "fusion"):
        other = (part[f"{name}_rank"].fill_null(0) == 1).cast(pl.Float64).to_numpy()
        difference = other - encoder
        out[f"{name}_minus_encoder_top1"] = float(difference.mean())
        out[f"{name}_minus_encoder_top1_se"] = (
            float(difference.std(ddof=1) / np.sqrt(len(difference)))
            if len(difference) > 1
            else None
        )
    out["listed"] = float((part["encoder_rank"].fill_null(0) > 0).mean())
    out["in_filter"] = float(part["in_filter"].mean())
    return out


def run(cli: MistCFFormulaCLI) -> None:
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(cli.threads)
    cli.output.mkdir(parents=True, exist_ok=True)
    from enveda_casmi.training.lightning import fold_rows

    config = load_config(
        cli.config, overrides={"validation": {"molecules": VALIDATION_MOLECULES}}
    )
    _, validation, _ = fold_rows(config, 0)
    validation = validation.filter(pl.col("adduct_id").is_in(SUPPORTED))
    subset = pl.read_parquet(cli.subset).select(pl.col("structure").cast(pl.Int64))
    if cli.subset_only:
        validation = validation.filter(
            pl.col("structure").is_in(subset["structure"].to_list())
        )
    units = encoder_units(cli, validation)
    if cli.subset_only:
        units = units.filter(pl.col("structure").is_in(subset["structure"].to_list()))
    corrected = mass_corrections(validation).select(
        "row",
        "count",
        "peak_shift",
        "adduct_id",
        precursor=pl.col("precursor_mz") + pl.col("precursor_shift"),
    )
    spectra = (
        units.with_row_index("unit")
        .select("unit", row=pl.col("rows"))
        .explode("row")
        .join(corrected, on="row")
        .sort("row")
    )
    mzs, heights = peaks_of(spectra["row"].to_numpy(), config.spectra_dir)
    mzs = mzs + spectra["peak_shift"].to_numpy()[:, None]
    records = units.to_dicts()
    limits = RELEASED_LIMITS if cli.alphabet else None
    extra = {}
    for index, unit in enumerate(tqdm(records, desc="encoder ranks")):
        candidates = mist_cf_candidates(
            unit["mass"], config.generation.mass_tolerance_ppm, limits
        )
        scores = encoder_scores(unit, candidates)
        order = np.argsort(-scores, kind="stable")
        truth = formula_keys(np.array(unit["truth"], np.int16)[None])[0]
        found = np.flatnonzero(formula_keys(candidates[order]) == truth)
        unit["encoder_rank"] = int(found[0]) + 1 if len(found) else 0
        unit["candidates"] = len(candidates)
        extra[index] = candidates[order[:ENCODER_SHORTLIST]]
    models = load_models(cli.scorer, cli.fast_filter, torch.device(cli.device))
    probe = np.concatenate([extra[index] for index in range(min(len(records), 4000))])
    started = time.time()
    filter_logits(models, np.tile(probe, (max(1, 200000 // len(probe)), 1)))
    filter_rate = max(1, 200000 // len(probe)) * len(probe) / (time.time() - started)
    started = time.time()
    rankings = rank_formulas(
        models,
        mzs,
        heights,
        spectra["count"].to_numpy(),
        spectra["precursor"].to_numpy(),
        spectra["adduct_id"].to_numpy(),
        spectra["unit"].to_numpy(),
        top_k=None,
        tolerance_ppm=config.generation.mass_tolerance_ppm,
        limits=limits,
        extra=extra,
    )
    mist_seconds = time.time() - started
    ranked = [
        {
            **{
                key: unit[key]
                for key in (
                    "structure",
                    "library",
                    "adduct",
                    "candidates",
                    "encoder_rank",
                )
            },
            "spectra": len(unit["rows"]),
            **unit_ranks(unit, rankings[index]),
        }
        for index, unit in enumerate(records)
        if index in rankings
    ]
    nearest = (
        pl.read_parquet(cli.validation)
        .select(pl.col("structure").cast(pl.Int64), "nearest")
        .unique("structure")
    )
    results = (
        pl.DataFrame(ranked, infer_schema_length=None)
        .with_columns(
            pl.col("structure").cast(pl.Int64),
            pl.col("encoder_rank").replace(0, None),
        )
        .join(nearest, on="structure", how="left")
        .join(
            massspecgym_folds(validation, cli.massspecgym), on="structure", how="left"
        )
        .with_columns(
            validation_300=pl.col("structure").is_in(subset["structure"].to_list()),
            msg_seen=pl.col("msg_train") | pl.col("msg_val"),
        )
    )
    space = "alphabet" if cli.alphabet else "full"
    results.write_parquet(cli.output / f"units-{space}.parquet")
    encoder_seconds = float(units["encoder_seconds"][0])
    encoder_spectra = int(units["encoder_spectra"][0])
    summary = {
        "throughput": {
            "encoder_units_per_second": units.height / encoder_seconds,
            "encoder_spectra_per_second": encoder_spectra / encoder_seconds,
            "mist_cf_units_per_second": len(rankings) / mist_seconds,
            "mist_cf_spectra_per_second": spectra.height / mist_seconds,
            "fast_filter_formulas_per_second": filter_rate,
            "mean_candidates": float(results["candidates"].mean()),
            "threads": cli.threads,
            "device": cli.device,
            "alphabet": cli.alphabet,
        },
        "groups": {},
    }
    splits = {"all": pl.lit(True)}
    for name in TRAINED_IONS + tuple(
        sorted(set(results["adduct"]) - set(TRAINED_IONS))
    ):
        splits[name] = pl.col("adduct") == name
    trained = pl.col("adduct").is_in(TRAINED_IONS)
    for label, condition in {
        "trained ions": trained,
        "trained ions, truth listed": trained & pl.col("encoder_rank").is_not_null(),
        "trained ions novel": trained & (pl.col("nearest") < NOVEL),
        "trained ions relative": trained & (pl.col("nearest") >= NOVEL),
        "trained ions outside MassSpecGym": trained & ~pl.col("msg_seen"),
        "trained ions in MassSpecGym train or val": trained & pl.col("msg_seen"),
        "trained ions outside MassSpecGym novel": trained
        & ~pl.col("msg_seen")
        & (pl.col("nearest") < NOVEL),
        "trained ions outside MassSpecGym relative": trained
        & ~pl.col("msg_seen")
        & (pl.col("nearest") >= NOVEL),
        "validation-300 trained ions": trained & pl.col("validation_300"),
        "validation-300 trained ions outside MassSpecGym": trained
        & pl.col("validation_300")
        & ~pl.col("msg_seen"),
    }.items():
        splits[label] = condition
    for label, condition in splits.items():
        part = results.filter(condition)
        if part.height:
            summary["groups"][label] = metrics(part)
    (cli.output / f"summary-{space}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    CliApp.run(MistCFFormulaCLI)
