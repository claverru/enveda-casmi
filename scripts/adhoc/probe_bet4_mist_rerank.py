import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import (
    ADDUCTS,
    ELEMENT_IDS,
    FORMULA_ELEMENTS,
    morgan_generator,
)
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig, load_config
from enveda_casmi.inference.forward_rerank import EMPTY, STATISTICS
from enveda_casmi.mist.annotation import ADDUCTS as MIST_ADDUCTS
from enveda_casmi.mist.annotation import annotate
from enveda_casmi.mist.model import Mist, predict
from scripts.adhoc import probe_formula_wide_rerank as wide
from scripts.adhoc import probe_forward_rerank as rerank

BITS = 4096
MIST_SPECTRA = ("[M+H]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
MAX_SPECTRA = 16
CHUNK = 20000
UNION = ("score", "unscored", "prior", *STATISTICS)
HEAD = ("score", *STATISTICS)
MIST_FEATURES = ("mist_cosine", "blend_cosine")


class Bet4MistCLI(CLISettings):
    model_config = describe(
        "Refit of the version-3 GLACIER rerank with the same-formula pool candidates "
        "(bet 4) and the fine-tuned MIST fingerprint, CPU only, on a code overlay of "
        "the levers copy plus enveda_casmi.mist on PYTHONPATH. Matched regime (best "
        "spectral cosine at least the gate) keeps the scorer order; the open regime "
        "gets one conditional logit (board rows x10, 5-fold by structure) over the "
        "version-3 top 25 or their union with the top-1 formula's pool members "
        "(probe_formula_wide_rerank.py caches, cap 2,000), with or without two "
        "MIST features: cosine of MIST's pooled probabilities (annotated with each "
        "candidate's own formula, [M+H]+ and negative adducts, at most 16 spectra) "
        "and of their mean with the encoder's probabilities, to the candidate's "
        "Morgan 4,096 r2. Stages are cached in the output folder"
    )

    config: Path = Field(description="Experiment YAML file")
    rerank: Path = Field(description="Output folder of probe_forward_rerank.py")
    wide: Path = Field(description="Output folder of probe_formula_wide_rerank.py")
    tables: Path = Field(description="Folder of probe_analogue_tables.py")
    preranker: Path = Field(description="preranker.json of probe_preranker.py")
    encoder: Path = Field(description="Lightning checkpoint of the fold-0 encoder")
    mist: Path = Field(description="Checkpoint of finetune_mist.py")
    output: Path = Field(description="Directory to write")
    cap: int = Field(default=2000, description="Members per formula, as the wide run")
    workers: int = Field(default=4, description="Fingerprint processes")
    threads: int = Field(default=4, description="Torch CPU threads")
    batch: int = Field(default=256, description="MIST batch")

    def cli_cmd(self) -> None:
        run(self)


def union_frame(cli: Bet4MistCLI, config) -> pl.DataFrame:
    path = cli.output / "union.parquet"
    if path.exists():
        return pl.read_parquet(path)
    names = SimpleNamespace(
        output=cli.wide,
        rerank=cli.rerank,
        tables=cli.tables,
        preranker=cli.preranker,
        cap=cli.cap,
        workers=cli.workers,
    )
    found = pl.read_parquet(cli.wide / "reranked.parquet")
    rows = pl.read_parquet(cli.wide / "headroom.parquet").filter(
        pl.col("top").is_not_null() & (pl.col("top") >= 0)
    )
    _, queries = rerank.molecules(
        SimpleNamespace(
            output=cli.rerank,
            adducts=wide.FormulaWideCLI.model_fields["adducts"].default,
        ),
        config,
    )
    chosen = (
        rows.select("structure", "library")
        .unique()
        .filter(
            pl.struct("structure", "library").map_elements(
                lambda item: (item["structure"], item["library"]) in queries,
                return_dtype=pl.Boolean,
            )
        )
        .sort("structure", "library")
    )
    frame = wide.union(names, config, found, rows, chosen)
    extra = frame.filter(~pl.col("head"))
    shards = pl.concat(
        [
            pl.read_parquet(item)
            for item in sorted(
                (cli.wide / f"statistics-{cli.cap}").glob("shard-*.parquet")
            )
        ]
    )
    statistics = (
        extra.select("row", "key", "structure", "library", "smiles")
        .join(shards, on=["structure", "library", "smiles"])
        .pipe(
            rerank.combined, list(wide.FormulaWideCLI.model_fields["adducts"].default)
        )
    )
    head = found.filter(pl.col("rank") <= rerank.DEPTH).select(
        "row", "key", *STATISTICS
    )
    filled = pl.concat([head, statistics.select("row", "key", *STATISTICS)])
    frame = (
        frame.join(filled, on=["row", "key"], how="left")
        .with_columns(
            unscored=pl.col("score").is_null().cast(pl.Float64),
            score=pl.col("score").fill_null(pl.col("score").min().over("row")),
            prior=pl.col("prior").fill_null(pl.col("prior").min().over("row")),
        )
        .with_columns(
            pl.col(name).fill_null(value) for name, value in zip(STATISTICS, EMPTY)
        )
    )
    frame.write_parquet(path)
    return frame


def encoder_probabilities(cli: Bet4MistCLI, molecules: set) -> dict:
    path = cli.output / "encoder.npz"
    if not path.exists():
        from enveda_casmi.data.dataset import MoleculeDataset, batch_to
        from enveda_casmi.training.lightning import fold_rows
        from scripts.adhoc.probe_pool_prior import load_module

        checkpoint = torch.load(
            cli.encoder, map_location="cpu", weights_only=False, mmap=True
        )
        resolved = checkpoint["hyper_parameters"]["config"]
        del checkpoint
        resolved["validation"]["molecules"] = 2048
        resolved["trainer"]["num_workers"] = 0
        config = ExperimentConfig.model_validate(resolved)
        module = load_module(cli.encoder, resolved, 2048)
        module.model.encoder.memory.load_structures(config.structures_dir)
        _, validation, _ = fold_rows(config, 0)
        dataset = MoleculeDataset(validation, config, training=False)
        wanted = [
            index
            for index in range(len(dataset))
            if (int(dataset.group_structures[index]), dataset.group_libraries[index])
            in molecules
        ]
        keys, values = [], []
        with torch.inference_mode():
            for start in tqdm(range(0, len(wanted), 16), desc="encoder"):
                part = wanted[start : start + 16]
                batch = batch_to(
                    dataset.collate([dataset[index] for index in part]),
                    torch.device("cpu"),
                )
                tokens = module.model.encoder(batch)
                values.append(tokens.logits.float().sigmoid().numpy())
                keys.extend(
                    (
                        int(dataset.group_structures[group]),
                        dataset.group_libraries[group],
                    )
                    for group in batch["groups"].tolist()
                )
        np.savez(
            path,
            structures=np.array([key[0] for key in keys]),
            libraries=np.array([key[1] for key in keys]),
            probabilities=np.concatenate(values).astype(np.float32),
        )
    saved = np.load(path)
    return {
        (int(structure), str(library)): saved["probabilities"][index]
        for index, (structure, library) in enumerate(
            zip(saved["structures"], saved["libraries"], strict=True)
        )
    }


def smiles_bits(text: str) -> tuple[bytes | None, tuple | None]:
    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        return None, None
    counts = [0] * len(FORMULA_ELEMENTS)
    for atom in molecule.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in ELEMENT_IDS:
            return None, None
        counts[ELEMENT_IDS[symbol] + 1] += 1
        counts[0] += atom.GetTotalNumHs()
    bits = morgan_generator(2, BITS).GetFingerprintAsNumPy(molecule).astype(np.uint8)
    return np.packbits(bits).tobytes(), tuple(counts)


def fingerprints(cli: Bet4MistCLI, texts: list[str]) -> pl.DataFrame:
    path = cli.output / "fingerprints.parquet"
    if path.exists():
        return pl.read_parquet(path)
    with multiprocessing.get_context("spawn").Pool(cli.workers) as pool:
        found = list(
            tqdm(
                pool.imap(smiles_bits, texts, chunksize=512),
                total=len(texts),
                desc="morgan",
            )
        )
    frame = pl.DataFrame(
        {
            "smiles": texts,
            "bits": [item[0] for item in found],
            "formula": [
                None if item[1] is None else ",".join(map(str, item[1]))
                for item in found
            ],
        },
        schema={"smiles": pl.String, "bits": pl.Binary, "formula": pl.String},
    )
    frame.write_parquet(path)
    return frame


def mist_spectra(config, molecules: set) -> dict:
    from enveda_casmi.training.lightning import fold_rows

    _, validation, _ = fold_rows(config, 0)
    rows = (
        validation.with_columns(
            pl.col("structure").cast(pl.Int64),
            adduct=pl.col("adduct_id").replace_strict(
                dict(enumerate(ADDUCTS)), return_dtype=pl.String
            ),
        )
        .filter(pl.col("adduct").is_in(MIST_SPECTRA), pl.col("count") > 0)
        .sort("row")
    )
    rows = rows.filter(
        pl.struct("structure", "ingest_lib").map_elements(
            lambda item: (item["structure"], item["ingest_lib"]) in molecules,
            return_dtype=pl.Boolean,
        )
    )
    rows = rows.filter(
        pl.int_range(pl.len()).over("structure", "ingest_lib") < MAX_SPECTRA
    )
    index = rows["row"].to_numpy()
    mzs = np.asarray(np.load(config.spectra_dir / "mzs.npy", mmap_mode="r")[index])
    heights = np.asarray(
        np.load(config.spectra_dir / "intensities.npy", mmap_mode="r")[index]
    )
    found = {}
    for position, (structure, library, count, precursor, adduct) in enumerate(
        rows.select(
            "structure", "ingest_lib", "count", "precursor_mz", "adduct"
        ).iter_rows()
    ):
        found.setdefault((structure, library), []).append(
            (
                mzs[position],
                heights[position],
                count,
                precursor,
                MIST_ADDUCTS.index(adduct),
            )
        )
    return found


def mist_probabilities(cli: Bet4MistCLI, config, pairs: pl.DataFrame) -> dict:
    path = cli.output / "mist.npz"
    if not path.exists():
        molecules = set(pairs.select("structure", "library").unique().iter_rows())
        spectra = mist_spectra(config, molecules)
        pairs = pairs.filter(
            pl.struct("structure", "library").map_elements(
                lambda item: (item["structure"], item["library"]) in spectra,
                return_dtype=pl.Boolean,
            )
        )
        jobs = []
        for structure, library, formula in pairs.iter_rows():
            for item in spectra[(structure, library)]:
                jobs.append((len(jobs), formula, item))
        owners = np.repeat(
            np.arange(pairs.height),
            [len(spectra[(s, l)]) for s, l, _ in pairs.iter_rows()],
        )
        print(
            f"MIST: {pairs.height} molecule-formula pairs, {len(jobs)} spectra",
            flush=True,
        )
        model = Mist.load(cli.mist, torch.device("cpu"))
        model.eval()
        totals = np.zeros((pairs.height, BITS), np.float32)
        for start in tqdm(range(0, len(jobs), CHUNK), desc="mist"):
            part = jobs[start : start + CHUNK]
            tokens, intensities = annotate(
                np.array([formula.split(",") for _, formula, _ in part], np.int16),
                np.array([item[4] for _, _, item in part]),
                np.stack([item[0] for _, _, item in part]),
                np.stack([item[1] for _, _, item in part]),
                np.array([item[2] for _, _, item in part]),
                np.array([item[3] for _, _, item in part]),
            )
            values = predict(
                model,
                tokens,
                intensities,
                np.array([item[4] for _, _, item in part]),
                cli.batch,
                torch.device("cpu"),
            )
            np.add.at(totals, owners[start : start + len(part)], values)
        counts = np.bincount(owners, minlength=pairs.height)
        np.savez(
            path,
            structures=pairs["structure"].to_numpy(),
            libraries=pairs["library"].to_numpy().astype(str),
            formulas=pairs["formula"].to_numpy().astype(str),
            probabilities=(totals / counts[:, None]).astype(np.float16),
        )
    saved = np.load(path)
    return {
        (int(s), str(l), str(f)): saved["probabilities"][index].astype(np.float32)
        for index, (s, l, f) in enumerate(
            zip(saved["structures"], saved["libraries"], saved["formulas"], strict=True)
        )
    }


def cosine(probabilities: np.ndarray, packed: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(packed, axis=1).astype(np.float32)
    norms = np.sqrt(bits.sum(axis=1)) * np.linalg.norm(probabilities)
    return bits @ probabilities / np.maximum(norms, 1e-9)


def mist_features(cli: Bet4MistCLI, config, frame: pl.DataFrame) -> pl.DataFrame:
    path = cli.output / "mist_features.parquet"
    if path.exists():
        return pl.read_parquet(path)
    texts = frame["smiles"].drop_nulls().unique().sort().to_list()
    prints = fingerprints(cli, texts)
    candidates = (
        frame.select("structure", "library", "row", "key", "smiles")
        .join(prints, on="smiles", how="left")
        .filter(pl.col("bits").is_not_null())
    )
    pairs = (
        candidates.select("structure", "library", "formula")
        .unique()
        .sort("structure", "library", "formula")
    )
    mist = mist_probabilities(cli, config, pairs)
    encoder = encoder_probabilities(
        cli, set(pairs.select("structure", "library").unique().iter_rows())
    )
    parts = []
    groups = candidates.group_by("structure", "library", "formula")
    for (structure, library, formula), part in tqdm(
        groups, total=pairs.height, desc="cosines"
    ):
        values = mist.get((structure, library, formula))
        if values is None or (structure, library) not in encoder:
            continue
        unique = part.unique("smiles", maintain_order=True)
        packed = np.frombuffer(b"".join(unique["bits"].to_list()), np.uint8).reshape(
            unique.height, -1
        )
        blend = (values + encoder[(structure, library)]) / 2
        parts.append(
            unique.select("structure", "library", "smiles").with_columns(
                mist_cosine=pl.Series(cosine(values, packed)),
                blend_cosine=pl.Series(cosine(blend, packed)),
            )
        )
    found = pl.concat(parts)
    found.write_parquet(path)
    return found


def fit(frame: pl.DataFrame, names: tuple[str, ...]) -> dict:
    usable = frame.filter(pl.col("truth").any().over("row")).sort("row")
    return rerank.fit_regime(usable, list(names))


def held_out(frame: pl.DataFrame, names: tuple[str, ...]) -> tuple[pl.DataFrame, dict]:
    parts = []
    for fold in range(rerank.FOLDS):
        weights = fit(frame.filter(pl.col("fold") != fold), names)
        part = frame.filter(pl.col("fold") == fold).with_columns(
            fused=sum(
                (value * pl.col(name) for name, value in weights.items()), pl.lit(0.0)
            )
        )
        parts.append(rerank.ranks(part, "fused"))
    return pl.concat(parts), fit(frame, names)


def run(cli: Bet4MistCLI) -> None:
    torch.set_num_threads(cli.threads)
    cli.output.mkdir(parents=True, exist_ok=True)
    config = load_config(cli.config, overrides={"validation": {"molecules": 2048}})
    found = pl.read_parquet(cli.wide / "reranked.parquet").with_columns(
        version_3=pl.when(pl.col("regime") == "matched")
        .then(pl.col("score"))
        .otherwise(pl.col("fused"))
    )
    union = union_frame(cli, config).filter(pl.col("regime") == "open")
    features = mist_features(cli, config, union)
    union = union.join(
        features, on=["structure", "library", "smiles"], how="left"
    ).with_columns(pl.col(name).fill_null(0.0) for name in MIST_FEATURES)
    extended = union["row"].unique().implode()
    kept = rerank.ranks(found.filter(~pl.col("row").is_in(extended)), "version_3")
    head = union.filter(pl.col("head"))
    variants = {
        "version 3 refit": (head, HEAD),
        "version 3 + MIST": (head, (*HEAD, *MIST_FEATURES)),
        "version 3 + MIST alone": (head, (*HEAD, "mist_cosine")),
        "version 3 + bet 4": (union, UNION),
        "version 3 + bet 4 + MIST": (union, (*UNION, *MIST_FEATURES)),
    }
    report = {
        "rows": found["row"].n_unique(),
        "open rows reranked": int(union["row"].n_unique()),
        "open rows with MIST features": int(
            union.filter(pl.col("mist_cosine") != 0)["row"].n_unique()
        ),
        "union size": {
            "median": float(union.group_by("row").len()["len"].median()),
            "p90": float(union.group_by("row").len()["len"].quantile(0.9)),
        },
        "version 2": rerank.summary(rerank.ranks(found, "fused"), "reciprocal"),
        "version 3": rerank.summary(rerank.ranks(found, "version_3"), "reciprocal"),
    }
    for name, (frame, names) in variants.items():
        ranked, weights = held_out(frame, names)
        report[name] = rerank.summary(pl.concat([ranked, kept]), "reciprocal") | {
            "weights, all rows": weights
        }
        print(name, json.dumps(report[name]), flush=True)
    (cli.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    CliApp.run(Bet4MistCLI)
