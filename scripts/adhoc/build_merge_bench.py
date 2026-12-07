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


class BuildMergeBenchCLI(CLISettings):
    model_config = describe("Build leak-free multi-stratum merge benchmark")

    repo: Path = Field(default=Path("."))
    output: Path = Field(
        default=Path("outputs/experiments/team-merge/bench-main")
    )
    class1_count: int = Field(default=122)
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
        ea_path = repo / "outputs/teammate-kaggle/input/casmi26-extlib-gnps-full/ext_meta.parquet"
        ea_df = pl.read_parquet(ea_path, columns=["inchikey14", "source_library"]).filter(
            ~pl.col("source_library").cast(pl.String).str.to_lowercase().str.contains("nist")
        )
        ea_keys = set(ea_df["inchikey14"].drop_nulls().unique().to_list())

        eb_path = (
            repo
            / "outputs/teammate-kaggle/input/casmi-2026-spectral-library-massbankharmonized/spectra.parquet"
        )
        eb_df = pl.read_parquet(eb_path, columns=["inchikey", "is_casmi_subset"]).filter(
            ~pl.col("is_casmi_subset").cast(pl.Boolean)
        )
        eb_keys = set(eb_df["inchikey"].drop_nulls().str.slice(0, 14).unique().to_list())

        pk = pl.read_parquet(repo / "outputs/kaggle/pool-keys-v2/dataset/keys.parquet")

        raw_schema = pl.read_parquet(repo / "data/raw/test.parquet", n_rows=1).schema

        selected_mols = []
        selected_specs = []
        seen_keys: set[str] = set()

        def add_slice(bench_name: str, prefix: str, mol_df: pl.DataFrame, spec_df: pl.DataFrame) -> int:
            added = 0
            keep_ids = []
            id_map = {}
            rows = []
            for r in mol_df.iter_rows(named=True):
                mk = r["metric_key"]
                if not mk or mk in seen_keys:
                    continue
                seen_keys.add(mk)
                new_id = f"{prefix}_{r['molecule_id']}"
                keep_ids.append(r["molecule_id"])
                id_map[r["molecule_id"]] = new_id
                rows.append(
                    {
                        "molecule_id": new_id,
                        "orig_bench": bench_name,
                        "orig_id": str(r["molecule_id"]),
                        "library": str(r["library"]),
                        "metric_key": mk,
                        "smiles": str(r["smiles"]),
                        "coconut": bool(r["coconut"]),
                        "documented": bool(r["documented"]),
                        "novel_flag": bool(r["novel"]),
                    }
                )
                added += 1
            if not rows:
                return 0
            selected_mols.append(pl.DataFrame(rows))
            sub_spec = (
                spec_df.filter(pl.col("molecule_id").is_in(keep_ids))
                .with_columns(
                    pl.col("molecule_id").replace_strict(id_map).alias("molecule_id"),
                    (pl.lit(f"{prefix}_") + pl.col("spectrum_id").cast(pl.String)).alias(
                        "spectrum_id"
                    ),
                )
                .select(list(raw_schema.keys()))
                .cast(raw_schema)
            )
            selected_specs.append(sub_spec)
            return added

        for bench_name, prefix in (
            ("bench-ext", "ext"),
            ("bench-multims2", "mm2"),
            ("bench-ead", "ead"),
        ):
            bdir = repo / "data/prepared" / bench_name
            mdf = pl.read_parquet(bdir / "molecules.parquet").filter(
                ~pl.col("metric_key").is_in(tr_keys)
            )
            sdf = pl.read_parquet(bdir / "test.parquet")
            add_slice(bench_name, prefix, mdf, sdf)

        ext_dir = repo / "data/prepared/bench-ext"
        ext_m = pl.read_parquet(ext_dir / "molecules.parquet").filter(
            (pl.col("library") == "reframe-timstof") & pl.col("metric_key").is_in(tr_keys)
        )
        ext_s = pl.read_parquet(ext_dir / "test.parquet")
        rng = np.random.default_rng(self.seed)
        c1_parts = []
        half = self.class1_count // 2
        for flag, take in ((True, half), (False, self.class1_count - half)):
            sub = ext_m.filter(pl.col("coconut") == flag).sort("molecule_id")
            idx = np.sort(rng.choice(sub.height, size=min(take, sub.height), replace=False))
            c1_parts.append(sub[idx.tolist()])
        add_slice("bench-ext", "c1tims", pl.concat(c1_parts), ext_s)

        meta = pl.concat(selected_mols).sort("molecule_id")
        test_df = pl.concat(selected_specs).sort(["molecule_id", "spectrum_id"])

        raw_iks = [_raw_ik14(s) for s in meta["smiles"].to_list()]
        recomputed_mks = [metric_key(s) or "" for s in meta["smiles"].to_list()]
        codes = key_codes(meta["metric_key"]).with_row_index("ridx")
        in_pool_idx = set(codes.join(pk, on=["k1", "k2"], how="semi")["ridx"].to_list())

        spec_agg = test_df.group_by("molecule_id").agg(
            pl.len().alias("n_spectra"),
            pl.col("instrument_type").first().alias("instrument"),
            pl.col("adduct").unique().sort().str.join(",").alias("adducts"),
            pl.col("ionization_mode")
            .str.to_lowercase()
            .str.starts_with("pos")
            .all()
            .alias("is_pos_only"),
            pl.col("ionization_mode")
            .str.to_lowercase()
            .str.starts_with("neg")
            .any()
            .alias("has_neg"),
        )

        meta = (
            meta.with_row_index("ridx")
            .with_columns(
                pl.Series("raw_ik14", raw_iks),
                pl.Series("metric_key_rdkit26", recomputed_mks),
                pl.col("ridx").is_in(in_pool_idx).alias("in_86m_pool"),
                pl.col("metric_key").is_in(tr_keys).alias("in_train"),
            )
            .with_columns(
                (pl.col("metric_key").is_in(ea_keys) | pl.col("raw_ik14").is_in(ea_keys)).alias(
                    "in_extA"
                ),
                (pl.col("metric_key").is_in(eb_keys) | pl.col("raw_ik14").is_in(eb_keys)).alias(
                    "in_extB"
                ),
            )
            .with_columns(
                ((~pl.col("in_train")) & (~pl.col("in_extA")) & (~pl.col("in_extB"))).alias(
                    "zero_lib"
                )
            )
            .with_columns(
                pl.when(pl.col("in_train"))
                .then(pl.lit("class1_timstof"))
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

        assert meta["metric_key"].n_unique() == meta.height
        assert set(meta["molecule_id"].to_list()) == set(test_df["molecule_id"].unique().to_list())

        test_df.write_parquet(out / "test.parquet")
        meta.write_parquet(out / "metadata.parquet")
        pl.DataFrame(
            {"molecule_id": meta["molecule_id"], "smiles": ["CCO"] * meta.height}
        ).write_csv(out / "sample_submission.csv")
        pl.DataFrame(
            {"molecule_id": meta["molecule_id"], "smiles": meta["smiles"]}
        ).write_csv(out / "solution.csv")

        summary = {
            "n_molecules": meta.height,
            "n_spectra": test_df.height,
            "strata": meta.group_by("stratum").len().sort("len", descending=True).to_dicts(),
            "by_library_stratum": meta.group_by(["library", "stratum", "coconut"])
            .len()
            .sort(["stratum", "len"], descending=[False, True])
            .to_dicts(),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    CliApp.run(BuildMergeBenchCLI)
