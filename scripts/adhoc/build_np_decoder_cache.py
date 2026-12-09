import json
import re
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import (
    RULE_VERSIONS,
    ExperimentConfig,
    load_config,
    settings_hash,
)
from enveda_casmi.data.dataset import (
    ATOM_COUNTS,
    KEYS,
    MANIFEST,
    SAMPLE_ROWS,
    SizeBatchSampler,
)
from enveda_casmi.data.sources import coconut_smiles
from enveda_casmi.data.structures import (
    add_described,
    describe_smiles,
    excluded_mask,
    key_codes,
    rejected_rows,
    store_parts,
    stored_keys,
    unknown,
    write_described,
)

TEAM = Path("outputs/experiments/team-merge")
BENCHES = ("bench-main", "bench-ead-confirm")
BENCH_KEYS = ("metric_key", "metric_key_rdkit26", "raw_ik14")
FOLD0 = Path("outputs/experiments/one-model-ranker/fold0-definitive-v2/holdout")
BENCHMARK_KEYS = Path("outputs/experiments/decoder-inpaint/reference/excluded.json")
LOTUS = Path(
    "outputs/teammate-kaggle/input/casmi26-lotus-candidates/candidates_lotus.parquet"
)
VT0 = Path("outputs/teammate-kaggle/input/casmi26-vt0")
KEY = re.compile(r"[A-Z]{14}")
HEAVY_LETTERS = b"CNOSPFIBcnosp"
VT0_BLOCK = 1_000_000
VT0_MIN_HEAVY = 6
VT0_MAX_HEAVY = 75
LARGE_HEAVY = 35
LARGE_WEIGHT = 3.0
DESCRIBE_CHUNK = 250_000
REPEATS = {"coconut": 4, "lotus": 4, "vt0": 2, "pubchem": 1}


def excluded_keys() -> set[str]:
    keys = set(
        pl.read_parquet(FOLD0 / "molecules.parquet", columns=["metric_key"])[
            "metric_key"
        ].drop_nulls()
    )
    for bench in BENCHES:
        table = pl.read_parquet(TEAM / bench / "metadata.parquet", columns=BENCH_KEYS)
        for column in BENCH_KEYS:
            keys |= set(table[column].drop_nulls())
    keys |= set(json.loads(BENCHMARK_KEYS.read_text()))
    return {key for key in keys if KEY.fullmatch(key)}


def vt0_smiles(count: int, seed: int) -> pl.Series:
    offsets = np.load(VT0 / "vt_off.npy", mmap_mode="r")
    text = np.load(VT0 / "vt_smiles.npy", mmap_mode="r")
    table = np.zeros(256, dtype=np.uint8)
    table[np.frombuffer(HEAVY_LETTERS, dtype=np.uint8)] = 1
    total = len(offsets) - 1
    heavy = np.zeros(total, dtype=np.int64)
    for start in tqdm(range(0, total, VT0_BLOCK), desc="vt0 sizes"):
        bounds = np.asarray(offsets[start : min(start + VT0_BLOCK, total) + 1]).astype(
            np.int64
        )
        letters = table[np.asarray(text[bounds[0] : bounds[-1]])]
        heavy[start : start + len(bounds) - 1] = np.add.reduceat(
            letters, bounds[:-1] - bounds[0], dtype=np.int64
        )
    weights = np.where(heavy >= LARGE_HEAVY, LARGE_WEIGHT, 1.0)
    weights[(heavy < VT0_MIN_HEAVY) | (heavy > VT0_MAX_HEAVY)] = 0.0
    draws = np.random.default_rng(seed).random(total)
    ranks = np.where(weights > 0, draws ** (1.0 / np.maximum(weights, 1e-9)), -1.0)
    chosen = np.sort(np.argpartition(-ranks, count)[:count])
    return pl.Series(
        "smiles",
        [bytes(text[offsets[i] : offsets[i + 1]]).decode() for i in chosen],
        dtype=pl.String,
    )


def describe_into(
    store: Path, smiles: pl.Series, config: ExperimentConfig, workers: int
) -> None:
    known = stored_keys(store, public=False)
    missing = unknown(smiles, known).unique(maintain_order=True)
    for start in tqdm(range(0, len(missing), DESCRIBE_CHUNK), desc="describe chunks"):
        chunk = missing.slice(start, DESCRIBE_CHUNK)
        described = describe_smiles(
            chunk.to_list(), config.fingerprint, config.graph, workers
        )
        known = add_described(store, described, True, known)
        known = add_described(store, rejected_rows(unknown(chunk, known)), True, known)


def accepted_rows(store: Path) -> int:
    return (
        pl.scan_parquet([store / part["name"] for part in store_parts(store)])
        .select(pl.col("metric_key").count())
        .collect()
        .item()
    )


def hashes(smiles: pl.Series) -> pl.DataFrame:
    return pl.DataFrame({"first": smiles.hash(0), "second": smiles.hash(1)}).unique()


def located(
    store: Path, sources: dict[str, pl.DataFrame], share: float, first_index: int
) -> tuple[list[pl.LazyFrame], pl.DataFrame, dict[str, int]]:
    parts, repeats, found = [], [], dict.fromkeys(REPEATS, 0)
    index = first_index
    threshold = int(share * 2**32)
    for part in tqdm(store_parts(store), desc=f"locate {store.name}"):
        rows = (
            pl.read_parquet(
                store / part["name"], columns=["normalized_smiles", "metric_key"]
            )
            .with_row_index("row")
            .filter(pl.col("metric_key").is_not_null())
            .select(
                "row",
                "metric_key",
                first=pl.col("normalized_smiles").hash(0),
                second=pl.col("normalized_smiles").hash(1),
            )
        )
        chosen = [
            rows.join(wanted, on=["first", "second"], how="semi").with_columns(
                source=pl.lit(name)
            )
            for name, wanted in sources.items()
        ]
        if share > 0:
            chosen.append(
                rows.filter(pl.col("first") % 2**32 < threshold).with_columns(
                    source=pl.lit("pubchem")
                )
            )
        kept = (
            pl.concat(chosen)
            .with_columns(
                repeat=pl.col("source").replace_strict(REPEATS, return_dtype=pl.Int8)
            )
            .sort("row", "repeat", descending=[False, True])
            .unique("row", keep="first", maintain_order=True)
        )
        if kept.is_empty():
            continue
        for name, count in kept.group_by("source").len().iter_rows():
            found[name] += count
        kept = kept.with_columns(
            index=pl.int_range(index, index + kept.height, dtype=pl.UInt32)
        )
        index += kept.height
        repeats.append(kept.filter(pl.col("repeat") > 1).select("metric_key", "repeat"))
        parts.append(
            pl.scan_parquet(store / part["name"])
            .with_row_index("row")
            .join(kept.select("row", "index").lazy(), on="row", maintain_order="left")
        )
    return parts, pl.concat(repeats), found


class BuildNpDecoderCache(CLISettings):
    model_config = describe(
        "Build the natural-product-heavy decoder cache of the scaffold-inpainting pilot: COCONUT and LOTUS "
        "(4 sample rows each), a vt0 sample of 6-75 heavy atoms weighted 3x towards 35 or more (2 rows each) "
        "and a PubChem sample of the frozen described store (1 row), in the compact pretraining format with "
        "sample_rows.npy. Fold-0, bench-main, bench-ead-confirm and benchmark keys are excluded and checked"
    )
    config: Path = Field(default=Path("configs/baseline.yaml"), description="Config")
    vt0: int = Field(default=1_500_000, description="vt0 molecules to describe")
    pubchem: int = Field(default=8_400_000, description="PubChem store rows to sample")
    seed: int = Field(default=20261209, description="Seed of the vt0 sample")
    workers: int = Field(default=8, le=8, description="Describing processes")

    def cli_cmd(self) -> None:
        config = load_config(self.config)
        settings = {
            "vt0": self.vt0,
            "pubchem": self.pubchem,
            "seed": self.seed,
            "repeats": REPEATS,
            "large": [LARGE_HEAVY, LARGE_WEIGHT, VT0_MIN_HEAVY, VT0_MAX_HEAVY],
        }
        version = f"{RULE_VERSIONS['described']}.{RULE_VERSIONS['pretraining']}"
        directory = (
            config.prepared_root
            / f"pretraining-np-v{version}-{settings_hash(settings)}"
        )
        if (directory / SAMPLE_ROWS).exists():
            raise ValueError(f"{directory} is already built")
        store = (
            config.prepared_root
            / f"described-np-v{RULE_VERSIONS['structures']}-{settings_hash(config.structure_settings)}"
        )
        excluded = excluded_keys()
        print(f"{len(excluded)} excluded keys -> {directory}", flush=True)
        lotus = pl.read_parquet(LOTUS, columns=["smiles"])["smiles"].drop_nulls()
        vt0 = vt0_smiles(self.vt0, self.seed)
        describe_into(store, pl.concat([lotus, vt0]), config, self.workers)
        coconut = pl.Series("smiles", coconut_smiles(config), dtype=pl.String)
        main, main_repeats, main_found = located(
            config.described_dir,
            {"coconut": hashes(coconut)},
            self.pubchem / accepted_rows(config.described_dir),
            0,
        )
        extra, extra_repeats, extra_found = located(
            store,
            {"lotus": hashes(lotus), "vt0": hashes(vt0)},
            0.0,
            sum(main_found.values()),
        )
        write_described(main + extra, directory, config, excluded, labelled=False)
        keys = pl.read_parquet(directory / KEYS)
        overlap = int(excluded_mask(keys, excluded).sum())
        if overlap:
            raise ValueError(f"{overlap} excluded keys are in {directory}")
        repeats = pl.concat([main_repeats, extra_repeats])
        repeats = (
            pl.concat(
                [key_codes(repeats["metric_key"]), repeats.select("repeat")],
                how="horizontal",
            )
            .group_by("k1", "k2")
            .agg(pl.col("repeat").max())
        )
        counts = (
            keys.join(repeats, on=["k1", "k2"], how="left", maintain_order="left")[
                "repeat"
            ]
            .fill_null(1)
            .to_numpy()
        )
        rows = np.repeat(np.arange(keys.height, dtype=np.uint32), counts)
        sizes = np.load(directory / ATOM_COUNTS)
        steps = SizeBatchSampler(
            sizes[rows], np.ones(len(rows)), config.trainer.batch_size
        ).length
        mix = {
            "settings": settings,
            "stores": [config.described_dir.name, store.name],
            "located": {name: main_found[name] + extra_found[name] for name in REPEATS},
            "structures": keys.height,
            "sample_rows": len(rows),
            "rows_by_repeat": {
                str(repeat): int((counts == repeat).sum() * repeat)
                for repeat in sorted(set(REPEATS.values()))
            },
            "excluded_keys": len(excluded),
            "excluded_overlap": overlap,
            "atoms_quantiles": np.quantile(
                sizes[rows], [0.1, 0.25, 0.5, 0.75, 0.9]
            ).tolist(),
            "rows_35_atoms": float((sizes[rows] >= LARGE_HEAVY).mean()),
            "steps_per_pass": steps,
        }
        manifest = json.loads((directory / MANIFEST).read_text())
        (directory / MANIFEST).write_text(
            json.dumps(manifest | {"mix": mix}, indent=2) + "\n"
        )
        np.save(directory / SAMPLE_ROWS, rows)
        print(json.dumps(mix, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(BuildNpDecoderCache)
