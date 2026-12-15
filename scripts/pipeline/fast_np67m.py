import json
import time
from multiprocessing import TimeoutError as PoolTimeout
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from enveda_casmi.chemistry import metric_key, morgan_generator
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.structures import key_codes
from enveda_casmi.evaluation.metrics import MAX_GUESSES, validate_submission

SHIFT = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}
STORE: dict = {}


def load_store(folder: Path) -> None:
    STORE["mass"] = np.load(folder / "np_mass.npy")
    STORE["count"] = np.load(folder / "np_cnt.npy")
    STORE["offsets"] = np.load(folder / "np_off.npy", mmap_mode="r")
    STORE["smiles"] = np.load(folder / "np_smiles.npy", mmap_mode="r")
    if not (len(STORE["mass"]) == len(STORE["count"]) == len(STORE["offsets"]) - 1):
        raise ValueError("np67m store arrays disagree in length")


def window(neutral: float, ppm: float, min_count: int, max_window: int) -> np.ndarray:
    mass, count = STORE["mass"], STORE["count"]
    lo, hi = (int(x) for x in np.searchsorted(mass, [neutral * (1 - ppm * 1e-6), neutral * (1 + ppm * 1e-6)]))
    rows = np.arange(lo, hi)[count[lo:hi] >= min_count]
    if len(rows) > max_window:
        rows = np.sort(rows[np.argsort(np.abs(mass[rows] - neutral), kind="stable")[:max_window]])
    return rows


def candidates(job: tuple) -> tuple:
    mid, neutral, weights, listed, cfg = job
    rows = window(neutral, cfg["ppm"], cfg["min_count"], cfg["max_window"])
    offsets, blob = STORE["offsets"], STORE["smiles"]
    gen = morgan_generator(cfg["radius"], cfg["bits"])
    smiles, scores = [], []
    for j in rows:
        text = bytes(blob[int(offsets[j]):int(offsets[j + 1])]).decode()
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            continue
        smiles.append(text)
        scores.append(float(weights[list(gen.GetFingerprint(mol).GetOnBits())].sum()))
    order = np.argsort(-np.asarray(scores), kind="stable")[: cfg["top"]]
    found = [(smiles[i], metric_key(smiles[i])) for i in order]
    return mid, len(rows), [(s, k) for s, k in found if k], [metric_key(s) for s in listed]


def neutral_masses(test: pl.DataFrame) -> dict[str, float]:
    known = test.filter(pl.col("adduct").is_in(list(SHIFT)))
    shifted = known.with_columns(
        neutral=pl.col("precursor_mz") - pl.col("adduct").replace_strict(SHIFT, return_dtype=pl.Float64)
    )
    return dict(shifted.group_by("molecule_id").agg(pl.col("neutral").median()).iter_rows())


def unit_weights(works: tuple[Path, ...]) -> dict[str, np.ndarray]:
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for work in works:
        ids = pl.read_parquet(work / "molecules.parquet", columns=["molecule_id"])["molecule_id"].to_list()
        probs = np.load(work / "packs" / "joint" / "probabilities.npy", mmap_mode="r")
        if probs.shape[0] != len(ids):
            raise ValueError(f"{work}: probabilities rows {probs.shape[0]} != molecules {len(ids)}")
        for i, mid in enumerate(ids):
            p = probs[i, 0].astype(np.float64)
            sums[mid] = sums.get(mid, 0.0) + p
            counts[mid] = counts.get(mid, 0) + 1
    out = {}
    for mid, total in sums.items():
        p = np.clip(total / counts[mid], 1e-4, 1 - 1e-4)
        out[mid] = np.log(p) - np.log1p(-p)
    return out


def spectral_tops(works: tuple[Path, ...]) -> dict[str, float]:
    tops: dict[str, float] = {}
    for work in works:
        path = work / "packs" / "joint" / "spectral-class2.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        for mid, scores in pl.read_parquet(path, columns=["molecule_id", "spectral_scores"]).iter_rows():
            top = float(max(scores)) if scores else 0.0
            tops[mid] = max(top, tops.get(mid, 0.0))
    return tops


def known_keys(keys: set[str], pool_keys: Path, train: Path) -> set[str]:
    valid = pl.Series("key", sorted(k for k in keys if len(k) == 14 and k.isalpha() and k.isupper()), dtype=pl.String)
    if valid.is_empty():
        return set()
    codes = key_codes(valid).with_columns(key=valid)
    pooled = pl.scan_parquet(pool_keys).join(codes.lazy(), on=["k1", "k2"], how="inner").select("key").collect()
    labelled = pl.scan_parquet(train).select("inchikey14").unique().collect()["inchikey14"]
    return set(pooled["key"].to_list()) | (keys & set(labelled.to_list()))


def train_keys(formulas: set[str], train: Path) -> set[str]:
    smiles = (
        pl.scan_parquet(train)
        .select("normalized_smiles", "molecular_formula")
        .filter(pl.col("molecular_formula").is_in(list(formulas)))
        .select("normalized_smiles")
        .unique()
        .collect()["normalized_smiles"]
    )
    return {k for k in (metric_key(s) for s in smiles.to_list()) if k}


def formula(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else CalcMolFormula(mol)


def pick(found: dict, excluded: set[str], rows: int) -> dict[str, list[tuple]]:
    picks = {}
    for mid, (_, cands, list_keys) in found.items():
        seen = excluded | {k for k in list_keys if k}
        chosen = []
        for s, k in cands:
            if k in seen:
                continue
            seen.add(k)
            chosen.append((s, k))
            if len(chosen) == rows:
                break
        picks[mid] = chosen
    return picks


class FastNp67mCLI(CLISettings):
    model_config = describe(
        "Insert prior-free np67m natural-product candidates after the locked top ranks of a submission (fail-closed)"
    )

    data_root: Path = Field(description="Directory containing test.parquet and sample_submission.csv")
    train: Path = Field(description="Labelled spectra parquet whose inchikey14 structures are never inserted")
    input_sub: Path = Field(description="Input submission CSV")
    output_sub: Path = Field(description="Output submission CSV")
    works: tuple[Path, ...] = Field(description="Unit work directories with packs/joint probabilities and spectral-class2")
    store: Path = Field(description="np67m store directory (np_mass, np_off, np_smiles, np_cnt .npy)")
    pool_keys: Path = Field(description="Structure pool keys.parquet (k1, k2 metric-key codes)")
    keep: int = Field(default=2, description="Locked top ranks left in place")
    rows: int = Field(default=1, description="np67m rows inserted after the locked ranks")
    top: int = Field(default=60, description="Fingerprint-ranked store rows keyed per molecule")
    min_count: int = Field(default=2, description="Minimum generator sample count")
    max_window: int = Field(default=12000, description="Store rows scored per molecule, nearest in mass first")
    ppm: float = Field(default=10.0, description="Neutral-mass window half-width in ppm")
    gate: float = Field(default=0.90, description="Open only molecules whose best spectral-library score is below this")
    workers: int = Field(default=4, description="CPU worker processes")
    budget_s: float = Field(default=1200.0, description="Wall-clock budget; molecules not finished keep their list")
    report: Path | None = Field(default=None, description="Optional per-molecule report parquet")

    def cli_cmd(self) -> None:
        RDLogger.DisableLog("rdApp.*")
        t0 = time.perf_counter()
        sample = pl.read_csv(self.data_root / "sample_submission.csv")
        listed = {mid: (text or "").split(";") for mid, text in pl.read_csv(self.input_sub).iter_rows()}
        test = pl.read_parquet(self.data_root / "test.parquet", columns=["molecule_id", "adduct", "precursor_mz"])
        cfg_fp = yaml.safe_load((self.works[0] / "config.yaml").read_text())["fingerprint"]
        weights = unit_weights(self.works)
        if any(len(w) != cfg_fp["bits"] for w in weights.values()):
            raise ValueError("probability width differs from the fingerprint config")
        tops = spectral_tops(self.works)
        neutral = neutral_masses(test)
        load_store(self.store)
        lo_mass, hi_mass = float(STORE["mass"][0]), float(STORE["mass"][-1])
        cfg = {
            "ppm": self.ppm,
            "min_count": self.min_count,
            "max_window": self.max_window,
            "top": self.top,
            "radius": cfg_fp["radius"],
            "bits": cfg_fp["bits"],
        }
        jobs = [
            (mid, neutral[mid], weights[mid], listed[mid][: MAX_GUESSES], cfg)
            for mid in sample["molecule_id"].to_list()
            if mid in neutral
            and mid in weights
            and mid in listed
            and listed[mid][0]
            and len(listed[mid]) >= self.keep
            and tops.get(mid, 0.0) < self.gate
            and lo_mass <= neutral[mid] <= hi_mass
        ]
        print(f"np67m: {len(jobs)} of {sample.height} molecules open, store loaded in {time.perf_counter() - t0:.1f}s", flush=True)
        found: dict[str, tuple] = {}
        pool = get_context("fork").Pool(self.workers)
        try:
            results = pool.imap_unordered(candidates, jobs, chunksize=1)
            for _ in jobs:
                try:
                    mid, size, cands, list_keys = results.next(timeout=max(self.budget_s - (time.perf_counter() - t0), 0.001))
                except PoolTimeout:
                    print(f"np67m: budget reached after {len(found)} molecules", flush=True)
                    break
                found[mid] = (size, cands, list_keys)
        finally:
            pool.terminate()
            pool.join()
        excluded = known_keys({k for _, c, _ in found.values() for _, k in c}, self.pool_keys, self.train)
        checked: set[str] = set()
        t_train = time.perf_counter()
        while True:
            picks = pick(found, excluded, self.rows)
            formulas = {f for chosen in picks.values() for s, _ in chosen if (f := formula(s))} - checked
            if not formulas:
                break
            excluded |= train_keys(formulas, self.train)
            checked |= formulas
        train_s = time.perf_counter() - t_train
        out, report = {}, []
        for mid, (size, cands, _) in found.items():
            chosen = [s for s, _ in picks[mid]]
            base = listed[mid][: MAX_GUESSES]
            out[mid] = ";".join((base[: self.keep] + chosen + base[self.keep:])[:MAX_GUESSES])
            report.append({"molecule_id": mid, "window": size, "keyed": len(cands), "inserted": len(chosen)})
        result = pl.DataFrame(
            {
                "molecule_id": sample["molecule_id"],
                "smiles": [out.get(mid, ";".join(listed.get(mid, [""]))) for mid in sample["molecule_id"].to_list()],
            }
        )
        validate_submission(result, sample)
        for mid in out:
            before, after = listed[mid][: self.keep], out[mid].split(";")[: self.keep]
            if before != after:
                raise RuntimeError(f"{mid}: locked ranks changed")
        result.write_csv(self.output_sub)
        if self.report is not None:
            pl.DataFrame(report, schema={"molecule_id": pl.String, "window": pl.Int64, "keyed": pl.Int64, "inserted": pl.Int64}).write_parquet(self.report)
        inserted = sum(r["inserted"] for r in report)
        print(
            json.dumps(
                {
                    "open": len(jobs),
                    "finished": len(found),
                    "changed": sum(r["inserted"] > 0 for r in report),
                    "inserted": inserted,
                    "train_formulas": len(checked),
                    "train_check_s": round(train_s, 1),
                    "wall_s": round(time.perf_counter() - t0, 1),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    CliApp.run(FastNp67mCLI)
