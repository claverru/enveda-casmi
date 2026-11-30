import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.priors import (
    ADDUCT_MODEL,
    DEPOSITORS,
    E180_ONLY_NON_NP,
    NPX_DIR,
    NPX_KEY_FOLDS,
    NPX_META,
)
from enveda_casmi.data.dataset import FINGERPRINTS, CompactGraphs
from enveda_casmi.training.lightning import LABELLED_SOURCE, role_table

FOLDS = 5
POOL_NEGATIVES = 80_000
SEED = 20261126


class BuildNpxV2PriorsCLI(CLISettings):
    model_config = describe(
        "Build priors-v3 directory (CPU): hard-links depositors.parquet and "
        "adducts.npz from --base-priors, builds e180_only_non_np.parquet "
        "(labelled structures exclusively in enveda-180 and not natural products), "
        "and trains a leak-free 5-fold OOF LightGBM natural-product-likeness "
        "model (npx_v2) on stereo-free Morgan 4096 bits separating natural "
        "products (COCONUT / enveda-np-examples / PubChem NP depositors) from "
        "hard-negative non-NP enveda-180 and non-COCONUT pool molecules"
    )

    config: Path = Field(
        default=Path("configs/baseline.yaml"), description="Experiment config"
    )
    base_priors: Path = Field(
        default=Path("outputs/experiments/one-model-ranker/priors-v2"),
        description="Existing priors directory with depositors.parquet and adducts.npz",
    )
    pool: Path = Field(
        default=Path("data/prepared/pretraining-v1.1-da70167cce11"),
        description="Structure pool directory for hard-negative pool fingerprints",
    )
    retrieval: Path = Field(
        default=Path("data/prepared/retrieval-v1-62af54aa18f0"),
        description="Retrieval cache directory for pool coconut flags",
    )
    output: Path = Field(
        default=Path("outputs/experiments/one-model-ranker/priors-v3"),
        description="Output priors directory",
    )
    threads: int = Field(default=12, description="LightGBM CPU threads")

    def cli_cmd(self) -> None:
        run(self)


def roc_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    n_pos = float((y_true > 0).sum())
    n_neg = float(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pl.Series(scores).rank("average").to_numpy().astype(np.float64)
    return float((ranks[y_true > 0].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def decode_keys(k1: np.ndarray, k2: np.ndarray) -> list[str]:
    digits = np.empty((len(k1), 14), dtype=np.uint8)
    rem = k1.astype(np.uint64, copy=True)
    for col in range(11, -1, -1):
        digits[:, col] = (rem % 26) + ord("A")
        rem //= 26
    digits[:, 12] = (k2.astype(np.uint64) // 26) + ord("A")
    digits[:, 13] = (k2.astype(np.uint64) % 26) + ord("A")
    return [row.tobytes().decode("ascii") for row in digits]


def run(cli: BuildNpxV2PriorsCLI) -> None:
    config = load_config(cli.config)
    cli.output.mkdir(parents=True, exist_ok=True)
    npx_dir = cli.output / NPX_DIR
    npx_dir.mkdir(parents=True, exist_ok=True)
    for name in (DEPOSITORS, ADDUCT_MODEL):
        target = cli.output / name
        if target.exists():
            target.unlink()
        os.link(cli.base_priors / name, target)

    roles = role_table(config).filter(pl.col("source") == LABELLED_SOURCE)
    dep_np = (
        pl.scan_parquet(cli.base_priors / DEPOSITORS)
        .select("key", "natural_products")
        .join(roles.select(key="metric_key").lazy(), on="key", how="semi")
        .collect(engine="streaming")
    )
    labelled = roles.join(
        dep_np, left_on="metric_key", right_on="key", how="left"
    ).with_columns(
        pl.col("natural_products").fill_null(0),
        e180_only=(pl.col("libraries").list.len() == 1)
        & pl.col("libraries").list.contains("enveda-180"),
    )
    is_np = (
        labelled["coconut"]
        | labelled["np_examples"]
        | (labelled["natural_products"] > 0)
    )
    e180_only_non_np = labelled.filter(labelled["e180_only"] & ~is_np).select(
        key=pl.col("metric_key")
    ).unique()
    e180_only_non_np.write_parquet(cli.output / E180_ONLY_NON_NP)

    key_folds = (
        labelled.select(key="metric_key", hash_fold=pl.col("hash_fold").cast(pl.Int8))
        .unique("key", keep="first")
    )
    key_folds.write_parquet(npx_dir / NPX_KEY_FOLDS)

    pos = labelled.filter(is_np)
    neg_e180 = labelled.filter(~is_np & labelled["e180_only"])
    neg_other = labelled.filter(~is_np & ~labelled["e180_only"])

    labelled_fp = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    pos_idx = pos["structure"].to_numpy()
    neg_e180_idx = neg_e180["structure"].to_numpy()
    neg_other_idx = neg_other["structure"].to_numpy()

    rng = np.random.default_rng(SEED)
    pool_coc = np.load(cli.retrieval / "pool" / "coconut.npy", mmap_mode="r")
    non_coc_pool = np.flatnonzero(pool_coc == 0)
    pool_keys_path = cli.pool / "keys.parquet"
    pool_key_table = (
        pl.read_parquet(pool_keys_path, columns=["k1", "k2"])
        if pool_keys_path.exists()
        else None
    )
    if pool_key_table is not None:
        from enveda_casmi.data.structures import key_codes

        np_dep_keys = (
            pl.scan_parquet(cli.base_priors / DEPOSITORS)
            .filter(pl.col("natural_products") > 0)
            .select("key")
            .collect(engine="streaming")["key"]
        )
        np_dep_codes = key_codes(np_dep_keys)
        non_coc_codes = pool_key_table.select(
            pl.all().gather(non_coc_pool)
        ).with_row_index("pos")
        clean_pos = non_coc_codes.join(
            np_dep_codes, on=["k1", "k2"], how="anti"
        )["pos"].to_numpy()
        non_coc_pool = non_coc_pool[clean_pos]
    chosen_pool = np.sort(
        rng.choice(
            non_coc_pool,
            size=min(POOL_NEGATIVES, len(non_coc_pool)),
            replace=False,
        )
    )
    graphs = CompactGraphs(cli.pool, config.fingerprint.bits)
    pool_bits = graphs.fingerprints(chosen_pool).astype(np.float32)
    pool_folds = (chosen_pool % FOLDS).astype(np.int8)
    if pool_key_table is not None:
        picked_codes = pool_key_table.select(pl.all().gather(chosen_pool))
        pool_key_folds = pl.DataFrame(
            {
                "key": decode_keys(
                    picked_codes["k1"].to_numpy(), picked_codes["k2"].to_numpy()
                ),
                "hash_fold": pool_folds,
            }
        )
        key_folds = pl.concat([key_folds, pool_key_folds]).unique("key", keep="first")
        key_folds.write_parquet(npx_dir / NPX_KEY_FOLDS)

    X_parts = [
        np.unpackbits(np.asarray(labelled_fp[pos_idx]), axis=1).astype(np.float32),
        np.unpackbits(np.asarray(labelled_fp[neg_e180_idx]), axis=1).astype(np.float32),
        np.unpackbits(np.asarray(labelled_fp[neg_other_idx]), axis=1).astype(np.float32),
        pool_bits,
    ]
    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(
        [
            np.ones(len(pos_idx), np.float32),
            np.zeros(len(neg_e180_idx), np.float32),
            np.zeros(len(neg_other_idx), np.float32),
            np.zeros(len(chosen_pool), np.float32),
        ]
    )
    folds = np.concatenate(
        [
            pos["hash_fold"].to_numpy().astype(np.int8),
            neg_e180["hash_fold"].to_numpy().astype(np.int8),
            neg_other["hash_fold"].to_numpy().astype(np.int8),
            pool_folds,
        ]
    )
    groups = np.concatenate(
        [
            np.zeros(len(pos_idx), np.int8),
            np.ones(len(neg_e180_idx), np.int8),
            np.full(len(neg_other_idx), 2, np.int8),
            np.full(len(chosen_pool), 3, np.int8),
        ]
    )
    weights = np.where(groups == 1, 2.0, 1.0).astype(np.float32)

    oof = np.zeros(len(y), np.float64)
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.3,
        "reg_lambda": 5.0,
        "is_unbalance": True,
        "n_jobs": cli.threads,
        "verbose": -1,
        "seed": SEED,
    }
    for fold in range(FOLDS):
        val_mask = folds == fold
        tr_mask = ~val_mask
        dtrain = lgb.Dataset(
            X[tr_mask], label=y[tr_mask], weight=weights[tr_mask], free_raw_data=False
        )
        dval = lgb.Dataset(
            X[val_mask], label=y[val_mask], weight=weights[val_mask], reference=dtrain
        )
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=600,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        booster.save_model(str(npx_dir / f"fold-{fold}.txt"))
        oof[val_mask] = booster.predict(X[val_mask], raw_score=True)

    mean = float(oof.mean())
    std = float(oof.std())
    (npx_dir / NPX_META).write_text(
        json.dumps({"folds": FOLDS, "mean": mean, "std": std}, indent=2)
    )
    mask_e180 = (groups == 0) | (groups == 1)
    mask_other = (groups == 0) | (groups == 2)
    mask_pool = (groups == 0) | (groups == 3)
    report = {
        "pos_np": len(pos_idx),
        "neg_e180": len(neg_e180_idx),
        "neg_other_labelled": len(neg_other_idx),
        "neg_pool": len(chosen_pool),
        "e180_only_non_np_keys": e180_only_non_np.height,
        "oof_mean": mean,
        "oof_std": std,
        "auroc_all": round(float(roc_auc_score(y, oof)), 5),
        "auroc_np_vs_e180": round(float(roc_auc_score(y[mask_e180], oof[mask_e180])), 5),
        "auroc_np_vs_other_labelled": round(
            float(roc_auc_score(y[mask_other], oof[mask_other])), 5
        ),
        "auroc_np_vs_pool": round(float(roc_auc_score(y[mask_pool], oof[mask_pool])), 5),
    }
    (cli.output / "npx-v2-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    CliApp.run(BuildNpxV2PriorsCLI)
