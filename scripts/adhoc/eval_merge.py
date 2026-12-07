import json
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import MAX_GUESSES, parse_guesses, reciprocal_rank

DEFAULT_KEY_CACHE_PATH = Path(
    "outputs/experiments/team-merge/key_cache.parquet"
)

MIXES = {
    "mix_a_mid_20_35_45": (0.20, 0.35, 0.45),
    "mix_b_c2heavy_22_45_33": (0.22, 0.45, 0.33),
    "mix_c_c3heavy_18_27_55": (0.18, 0.27, 0.55),
}


def _clean_col(df: pl.DataFrame) -> str:
    if "true_zero_leak" in df.columns:
        return "true_zero_leak"
    if "strict_zero_all" in df.columns:
        return "strict_zero_all"
    return "zero_lib"


def _mk_chunk(smis: list[str]) -> list[tuple[str, str | None]]:
    return [(s, metric_key(s)) for s in smis]


def _warm_key_cache(
    smis: set[str],
    key_cache: dict[str, str | None],
    disk_path: Path = DEFAULT_KEY_CACHE_PATH,
    workers: int = 12,
) -> None:
    if not key_cache and disk_path.is_file():
        df = pl.read_parquet(disk_path)
        for s, k in df.select("smiles", "key").iter_rows():
            key_cache[str(s)] = str(k) if k is not None else None
    missing = sorted(s for s in smis if s and s not in key_cache)
    if not missing:
        return
    if len(missing) <= 64 or workers <= 1:
        new_items = [(s, metric_key(s)) for s in missing]
    else:
        chunks = [missing[i : i + 32] for i in range(0, len(missing), 32)]
        new_items = []
        with multiprocessing.get_context("fork").Pool(min(workers, len(chunks))) as pool:
            for part in pool.imap_unordered(_mk_chunk, chunks):
                new_items.extend(part)
    for s, k in new_items:
        key_cache[s] = k
    disk_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {"smiles": list(key_cache.keys()), "key": list(key_cache.values())},
        schema={"smiles": pl.String, "key": pl.String},
    ).write_parquet(disk_path)


def score_submission(
    meta: pl.DataFrame, sub_path: Path, key_cache: dict[str, str | None]
) -> pl.DataFrame:
    sub = pl.read_csv(sub_path, schema_overrides={"molecule_id": pl.String, "smiles": pl.String})
    guesses = dict(sub.select("molecule_id", "smiles").iter_rows())

    needed: set[str] = set()
    parsed: dict[str, list[str]] = {}
    for r in meta.iter_rows(named=True):
        mid = str(r["molecule_id"])
        if not r.get("metric_key_rdkit26"):
            needed.add(str(r["smiles"]))
        toks = parse_guesses(guesses.get(mid, ""))[:MAX_GUESSES]
        parsed[mid] = toks
        needed.update(toks)
    _warm_key_cache(needed, key_cache)

    rows = []
    for r in meta.iter_rows(named=True):
        mid = str(r["molecule_id"])
        ans_key = r.get("metric_key_rdkit26") or key_cache.get(str(r["smiles"]))
        toks = parsed[mid]
        gkeys = [key_cache.get(t) for t in toks]
        non_null = [k for k in gkeys if k is not None]
        dup = len(non_null) - len(set(non_null))
        rr = reciprocal_rank(gkeys, ans_key) if ans_key else 0.0
        rank = round(1.0 / rr) if rr > 0 else 0
        rows.append(
            {
                "molecule_id": mid,
                "rr": rr,
                "hit1": int(rank == 1),
                "hit2": int(1 <= rank <= 2),
                "hit5": int(1 <= rank <= 5),
                "hit25": int(rank > 0),
                "rank": rank,
                "n_guesses": len(toks),
                "dup_keys": dup,
                "r1_key": gkeys[0] if gkeys else "",
            }
        )
    return meta.join(pl.DataFrame(rows), on="molecule_id", how="left")


def summarize(df: pl.DataFrame) -> dict:
    def stats(sub: pl.DataFrame) -> dict:
        if sub.height == 0:
            return {"n": 0}
        return {
            "n": sub.height,
            "mrr25": round(float(sub["rr"].mean()), 5),
            "hit1": round(float(sub["hit1"].mean()), 5),
            "hit2": round(float(sub["hit2"].mean()), 5),
            "hit5": round(float(sub["hit5"].mean()), 5),
            "hit25": round(float(sub["hit25"].mean()), 5),
        }

    sz = df.filter(pl.col(_clean_col(df)))
    out = {
        "overall": stats(df),
        "dup_keys_total": int(df["dup_keys"].sum()),
        "strict_zero_all": stats(sz),
        "strict_zero_class2": stats(sz.filter(pl.col("in_86m_pool_rdkit26") if "in_86m_pool_rdkit26" in df.columns else (pl.col("stratum") == "zero_lib_class2"))),
        "strict_zero_class3": stats(sz.filter(~pl.col("in_86m_pool_rdkit26") if "in_86m_pool_rdkit26" in df.columns else (pl.col("stratum") == "zero_lib_class3"))),
        "strict_zero_coconut": stats(sz.filter(pl.col("coconut"))),
        "strict_zero_non_coconut": stats(sz.filter(~pl.col("coconut"))),
        "strict_zero_pos_only": stats(sz.filter(pl.col("is_pos_only"))),
        "strict_zero_has_neg": stats(sz.filter(pl.col("has_neg"))),
        "strict_zero_no_mh": stats(sz.filter(~pl.col("adducts").str.contains("[M+H]+", literal=True))),
        "by_stratum": {},
        "by_library": {},
    }
    for s in sorted(df["stratum"].unique().to_list()):
        out["by_stratum"][s] = stats(df.filter(pl.col("stratum") == s))
    for lib in sorted(df["library"].unique().to_list()):
        out["by_library"][lib] = stats(df.filter(pl.col("library") == lib))
    return out


def shakeup_bootstrap(
    j: pl.DataFrame, n_boot: int = 10000, seed: int = 42
) -> dict:
    rng = np.random.default_rng(seed)
    cc = _clean_col(j)
    c1 = j.filter(pl.col("stratum") == "class1_timstof")["delta"].to_numpy()
    if "in_86m_pool_rdkit26" in j.columns:
        c2 = j.filter(pl.col(cc) & pl.col("in_86m_pool_rdkit26"))["delta"].to_numpy()
        c3 = j.filter(pl.col(cc) & (~pl.col("in_86m_pool_rdkit26")))["delta"].to_numpy()
    else:
        c2 = j.filter(pl.col(cc) & (pl.col("stratum") == "zero_lib_class2"))["delta"].to_numpy()
        c3 = j.filter(pl.col(cc) & (pl.col("stratum") == "zero_lib_class3"))["delta"].to_numpy()
    if not (len(c1) and len(c2) and len(c3)):
        return {}
    out = {}
    for mix_name, (w1, w2, w3) in MIXES.items():
        out[mix_name] = {}
        for total_n in (130, 276):
            n1 = max(1, round(total_n * w1))
            n2 = max(1, round(total_n * w2))
            n3 = max(1, total_n - n1 - n2)
            s1 = c1[rng.integers(0, len(c1), size=(n_boot, n1))].sum(axis=1)
            s2 = c2[rng.integers(0, len(c2), size=(n_boot, n2))].sum(axis=1)
            s3 = c3[rng.integers(0, len(c3), size=(n_boot, n3))].sum(axis=1)
            d = (s1 + s2 + s3) / total_n
            out[mix_name][f"n{total_n}"] = {
                "mean_delta": round(float(d.mean()), 5),
                "p_gt0": round(float((d > 0).mean()), 4),
                "p_lt_neg5m": round(float((d < -0.005).mean()), 4),
                "ci95": [round(float(np.quantile(d, 0.025)), 5), round(float(np.quantile(d, 0.975)), 5)],
            }
    return out


def compare_pair(
    base_df: pl.DataFrame, cand_df: pl.DataFrame, n_boot: int = 5000, seed: int = 42
) -> dict:
    cols = ["molecule_id", "stratum", "zero_lib", "coconut", "is_pos_only", "has_neg", "adducts"]
    for extra in ("strict_zero_all", "true_zero_leak", "in_86m_pool_rdkit26"):
        if extra in base_df.columns:
            cols.append(extra)
    j = base_df.select(
        *cols,
        pl.col("rr").alias("rr_base"),
        pl.col("hit1").alias("h1_base"),
        pl.col("r1_key").alias("r1_base"),
    ).join(
        cand_df.select(
            "molecule_id",
            pl.col("rr").alias("rr_cand"),
            pl.col("hit1").alias("h1_cand"),
            pl.col("r1_key").alias("r1_cand"),
        ),
        on="molecule_id",
        how="inner",
    ).with_columns((pl.col("rr_cand") - pl.col("rr_base")).alias("delta"))
    if "strict_zero_all" not in j.columns:
        j = j.with_columns(pl.col("zero_lib").alias("strict_zero_all"))
    rng = np.random.default_rng(seed)

    def block(sub: pl.DataFrame) -> dict:
        if sub.height == 0:
            return {"n": 0}
        b = sub["rr_base"].to_numpy()
        c = sub["rr_cand"].to_numpy()
        d = c - b
        h1b = sub["h1_base"].to_numpy()
        h1c = sub["h1_cand"].to_numpy()
        r1_chg = int((sub["r1_base"] != sub["r1_cand"]).sum())
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        boots = d[idx].mean(axis=1)
        return {
            "n": len(d),
            "base_mrr": round(float(b.mean()), 5),
            "cand_mrr": round(float(c.mean()), 5),
            "delta_mrr": round(float(d.mean()), 5),
            "wins": int((d > 1e-12).sum()),
            "losses": int((d < -1e-12).sum()),
            "r1_changed": r1_chg,
            "r1_wins": int(((h1c == 1) & (h1b == 0)).sum()),
            "r1_losses": int(((h1c == 0) & (h1b == 1)).sum()),
            "p_boot_gt0": round(float((boots > 0).mean()), 4),
            "ci95": [round(float(np.quantile(boots, 0.025)), 5), round(float(np.quantile(boots, 0.975)), 5)],
        }

    cc = _clean_col(j)
    sz = j.filter(pl.col(cc))
    out = {
        "overall": block(j),
        "strict_zero_all": block(sz),
        "strict_zero_class2": block(sz.filter(pl.col("in_86m_pool_rdkit26") if "in_86m_pool_rdkit26" in j.columns else (pl.col("stratum") == "zero_lib_class2"))),
        "strict_zero_class3": block(sz.filter(~pl.col("in_86m_pool_rdkit26") if "in_86m_pool_rdkit26" in j.columns else (pl.col("stratum") == "zero_lib_class3"))),
        "strict_zero_has_neg": block(sz.filter(pl.col("has_neg"))),
        "strict_zero_pos_only": block(sz.filter(pl.col("is_pos_only"))),
        "strict_zero_no_mh": block(sz.filter(~pl.col("adducts").str.contains("[M+H]+", literal=True))),
        "by_stratum": {},
        "shakeup_bootstrap": shakeup_bootstrap(j),
    }
    for s in sorted(j["stratum"].unique().to_list()):
        out["by_stratum"][s] = block(j.filter(pl.col("stratum") == s))
    return out


class EvalMergeCLI(CLISettings):
    model_config = describe("Evaluate submission(s) on leak-free merge benchmark")

    bench: Path = Field(
        default=Path("outputs/experiments/team-merge/bench-main")
    )
    submission: Path = Field(description="Candidate submission CSV")
    baseline: Path | None = Field(default=None, description="Optional baseline CSV for paired comparison")
    output: Path | None = Field(default=None, description="Optional JSON report path")

    def cli_cmd(self) -> None:
        meta = pl.read_parquet(self.bench / "metadata.parquet")
        cache: dict[str, str | None] = {}
        cand_df = score_submission(meta, self.submission, cache)
        report = {"submission": str(self.submission), "summary": summarize(cand_df)}
        if self.baseline is not None:
            base_df = score_submission(meta, self.baseline, cache)
            report["baseline"] = str(self.baseline)
            report["baseline_summary"] = summarize(base_df)
            report["paired"] = compare_pair(base_df, cand_df)
        text = json.dumps(report, indent=2)
        if self.output is not None:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(text)
        print(text)


if __name__ == "__main__":
    CliApp.run(EvalMergeCLI)
