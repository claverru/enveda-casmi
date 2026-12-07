import json
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc.mine_glacier_decoys import key_codes

RDLogger.DisableLog("rdApp.*")


def _raw_ik14(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return Chem.MolToInchiKey(mol)[:14]
    except (ValueError, RuntimeError):
        return ""


class BuildEadBenchCLI(CLISettings):
    model_config = describe("Build strictly held-out zero-tuning EAD confirmation benchmark")

    repo: Path = Field(default=Path("."))
    output: Path = Field(
        default=Path("outputs/experiments/team-merge/bench-ead-confirm")
    )
    class1_count: int = Field(default=100)
    seed: int = Field(default=20261207)

    def cli_cmd(self) -> None:
        repo = self.repo
        out = self.output
        out.mkdir(parents=True, exist_ok=True)

        tr_keys = set(
            pl.read_parquet(repo / "data/raw/train.parquet", columns=["inchikey14"])["inchikey14"]
            .unique()
            .to_list()
        )
        ea_df = pl.read_parquet(
            repo / "outputs/teammate-kaggle/input/casmi26-extlib-gnps-full/ext_meta.parquet",
            columns=["inchikey14", "source_library"],
        ).filter(~pl.col("source_library").cast(pl.String).str.to_lowercase().str.contains("nist"))
        ea_keys = set(ea_df["inchikey14"].drop_nulls().unique().to_list())

        eb_df = pl.read_parquet(
            repo / "outputs/teammate-kaggle/input/casmi-2026-spectral-library-massbankharmonized/spectra.parquet",
            columns=["inchikey", "is_casmi_subset"],
        ).filter(~pl.col("is_casmi_subset").cast(pl.Boolean))
        eb_keys = set(eb_df["inchikey"].drop_nulls().str.slice(0, 14).unique().to_list())

        be_keys = set(
            pl.read_parquet(repo / "data/prepared/bank-extra-v2/structures.parquet", columns=["metric_key"])[
                "metric_key"
            ]
            .drop_nulls()
            .unique()
            .to_list()
        )
        pk = pl.read_parquet(repo / "outputs/kaggle/pool-keys-v2/dataset/keys.parquet")
        raw_schema = pl.read_parquet(repo / "data/raw/test.parquet", n_rows=1).schema

        bdir = repo / "data/prepared/bench-ead"
        mols = pl.read_parquet(bdir / "molecules.parquet")
        specs = pl.read_parquet(bdir / "test.parquet")

        unseen = mols.filter(~pl.col("metric_key").is_in(tr_keys))
        holdout = mols.filter(pl.col("metric_key").is_in(tr_keys)).sort("molecule_id")
        rng = np.random.default_rng(self.seed)
        idx = np.sort(rng.choice(holdout.height, size=min(self.class1_count, holdout.height), replace=False))
        chosen = pl.concat([unseen, holdout[idx.tolist()]]).unique(subset=["metric_key"], keep="first").sort("molecule_id")

        keep_ids = chosen["molecule_id"].to_list()
        test_df = (
            specs.filter(pl.col("molecule_id").is_in(keep_ids))
            .select(list(raw_schema.keys()))
            .cast(raw_schema)
            .sort(["molecule_id", "spectrum_id"])
        )

        raw_iks = [_raw_ik14(s) for s in chosen["smiles"].to_list()]
        recomputed_mks = [metric_key(s) or "" for s in chosen["smiles"].to_list()]
        codes = key_codes(chosen["metric_key"]).with_row_index("ridx")
        in_pool_idx = set(codes.join(pk, on=["k1", "k2"], how="semi")["ridx"].to_list())

        spec_agg = test_df.group_by("molecule_id").agg(
            pl.len().alias("n_spectra"),
            pl.col("instrument_type").first().alias("instrument"),
            pl.col("adduct").unique().sort().str.join(",").alias("adducts"),
            pl.col("ionization_mode").str.to_lowercase().str.starts_with("pos").all().alias("is_pos_only"),
            pl.col("ionization_mode").str.to_lowercase().str.starts_with("neg").any().alias("has_neg"),
        )

        meta = (
            chosen.select("molecule_id", "library", "metric_key", "smiles", "coconut", "documented")
            .with_row_index("ridx")
            .with_columns(
                pl.Series("raw_ik14", raw_iks),
                pl.Series("metric_key_rdkit26", recomputed_mks),
                pl.col("ridx").is_in(in_pool_idx).alias("in_86m_pool"),
                pl.col("metric_key").is_in(tr_keys).alias("in_train"),
                pl.col("metric_key").is_in(be_keys).alias("in_s98_bank_extra"),
            )
            .with_columns(
                (pl.col("metric_key").is_in(ea_keys) | pl.col("raw_ik14").is_in(ea_keys)).alias("in_extA"),
                (pl.col("metric_key").is_in(eb_keys) | pl.col("raw_ik14").is_in(eb_keys)).alias("in_extB"),
            )
            .with_columns(
                ((~pl.col("in_train")) & (~pl.col("in_extA")) & (~pl.col("in_extB"))).alias("zero_lib")
            )
            .with_columns(
                (pl.col("zero_lib") & (~pl.col("in_s98_bank_extra"))).alias("strict_zero_all")
            )
            .with_columns(
                pl.when(pl.col("in_train"))
                .then(pl.lit("class1_ead"))
                .when(pl.col("in_extA") | pl.col("in_extB"))
                .then(pl.lit("extlib_hit"))
                .when(pl.col("in_86m_pool"))
                .then(pl.lit("zero_lib_class2"))
                .otherwise(pl.lit("zero_lib_class3"))
                .alias("stratum")
            )
            .drop("ridx")
            .join(spec_agg, on="molecule_id", how="left")
        )

        test_df.write_parquet(out / "test.parquet")
        meta.write_parquet(out / "metadata.parquet")
        pl.DataFrame({"molecule_id": meta["molecule_id"], "smiles": ["CCO"] * meta.height}).write_csv(
            out / "sample_submission.csv"
        )
        pl.DataFrame({"molecule_id": meta["molecule_id"], "smiles": meta["smiles"]}).write_csv(
            out / "solution.csv"
        )
        summary = {
            "n_molecules": meta.height,
            "n_spectra": test_df.height,
            "strict_zero_all": int(meta["strict_zero_all"].sum()),
            "strata": meta.group_by("stratum").len().sort("len", descending=True).to_dicts(),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    CliApp.run(BuildEadBenchCLI)
