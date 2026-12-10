import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolHash
from tqdm import tqdm

from enveda_casmi.chemistry import ELEMENT_IDS, formula_counts, morgan_generator
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data import safe
from enveda_casmi.data.sources import coconut_smiles
from enveda_casmi.modeling import msgpt

TEAM = Path("outputs/experiments/team-merge")
BENCHES = ("bench-main", "bench-ead-confirm")
BENCH_KEYS = ("metric_key", "metric_key_rdkit26", "raw_ik14")
ROLES = Path("data/prepared/roles-v2-b3578b55c159")
FOLDS = (0, 1, 2, 3, 4)
HOLDOUTS = [
    Path("outputs/experiments/one-model-ranker/fold0-definitive-v2/holdout"),
    *(
        Path(f"outputs/experiments/one-model-ranker/fold{k}-definitive/holdout")
        for k in range(1, 5)
    ),
]
PREDICTED_BITS = Path("packs/definitive/probabilities.npy")
MASKED_WORLD = 1
STRUCTURES = Path("data/prepared/structures-v2-8b38dd6ea23b/structures.parquet")
BENCHMARK_KEYS = Path("outputs/experiments/decoder-inpaint/reference/excluded.json")
DESCRIBED_NP = Path("data/prepared/described-np-v2-8b38dd6ea23b")
NP67M = Path("data/external/np67m")
TOKENIZER = Path("data/external/msgpt/msgpt_tokenizer.json")
REPEATS = {"coconut": 4, "described-np": 2, "np67m": 1, "oof": 4}
NP67M_MIN_COUNT = 2
LARGE_MASS = 500.0
LARGE_WEIGHT = 3.0
MAX_HEAVY = 75
MIN_HEAVY = 6
MAX_TOKENS = msgpt.MAX_LENGTH - 2
MIN_PROBABILITY = 0.02
CHUNK = 5_000
STATE: dict = {}


def graph_hash(molecule: Chem.Mol) -> str:
    graph = rdMolHash.MolHash(molecule, rdMolHash.HashFunction.ElementGraph)
    return f"{graph}|{sum(atom.GetTotalNumHs() for atom in molecule.GetAtoms())}"


def graph_hashes(smiles: str) -> list[str]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return []
    return [graph_hash(part) for part in Chem.GetMolFrags(molecule, asMols=True)]


def role_path(roles_dir: Path, fold: int) -> Path:
    return roles_dir / ("roles.parquet" if fold == 0 else f"fold-{fold}/roles.parquet")


def sigmoid(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    pos = x >= 0
    out = np.empty_like(x)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _hash_smiles_chunk(smiles_list: list[str]) -> tuple[list[str], list[str]]:
    RDLogger.DisableLog("rdApp.*")
    keys, hashes = [], []
    for text in smiles_list:
        hashes.extend(graph_hashes(text))
        molecule = Chem.MolFromSmiles(text)
        if molecule is not None:
            keys.append(Chem.MolToInchiKey(molecule)[:14])
    return keys, hashes


def exclusions(
    path: Path,
    fold: int,
    exclude_all_folds: bool,
    roles_dir: Path,
    workers: int,
) -> tuple[set[str], set[str]]:
    expected_fold = None if exclude_all_folds else fold
    if path.exists():
        saved = json.loads(path.read_text())
        if (
            saved.get("fold") == expected_fold
            and saved.get("exclude_all_folds") == exclude_all_folds
        ):
            return set(saved["keys"]), set(saved["graphs"])
    structures = pl.read_parquet(STRUCTURES, columns=["structure", "smiles"])
    benchmark = set(json.loads(BENCHMARK_KEYS.read_text()))
    if exclude_all_folds:
        role0 = pl.read_parquet(
            role_path(roles_dir, 0), columns=["structure", "metric_key", "source"]
        ).filter(pl.col("source") == "labelled")
        keys = set(role0["metric_key"].drop_nulls())
        smiles = (
            role0.join(structures, on="structure", how="left")["smiles"]
            .drop_nulls()
            .to_list()
        )
        smiles.extend(structures["smiles"].drop_nulls().to_list())
    else:
        role_k = (
            pl.read_parquet(
                role_path(roles_dir, fold),
                columns=["structure", "metric_key", "source", "role"],
            )
            .filter((pl.col("source") == "labelled") & (pl.col("role") == "hold-out"))
            .join(structures, on="structure", how="left")
        )
        keys = set(role_k["metric_key"].drop_nulls())
        smiles = role_k["smiles"].drop_nulls().to_list()
        bench_struct = (
            pl.read_parquet(
                role_path(roles_dir, 0), columns=["structure", "metric_key", "source"]
            )
            .filter(
                (pl.col("source") == "labelled")
                & pl.col("metric_key").is_in(list(benchmark))
            )
            .join(structures, on="structure", how="left")
        )
        keys |= set(bench_struct["metric_key"].drop_nulls())
        smiles.extend(bench_struct["smiles"].drop_nulls().to_list())
    for bench in BENCHES:
        table = pl.read_parquet(
            TEAM / bench / "metadata.parquet", columns=[*BENCH_KEYS, "smiles"]
        )
        for column in BENCH_KEYS:
            keys |= set(table[column].drop_nulls())
        smiles += table["smiles"].drop_nulls().to_list()
    unique_smiles = list(dict.fromkeys(smiles))
    hashes = set()
    if workers > 1 and len(unique_smiles) > CHUNK:
        chunks = [
            unique_smiles[i : i + CHUNK] for i in range(0, len(unique_smiles), CHUNK)
        ]
        with mp.get_context("fork").Pool(workers) as pool:
            for part_keys, part_hashes in tqdm(
                pool.imap(_hash_smiles_chunk, chunks, chunksize=1),
                total=len(chunks),
                desc="excluded structures",
            ):
                keys.update(part_keys)
                hashes.update(part_hashes)
    else:
        part_keys, part_hashes = _hash_smiles_chunk(unique_smiles)
        keys.update(part_keys)
        hashes.update(part_hashes)
    keys |= benchmark
    if not benchmark <= keys:
        raise ValueError(f"{len(benchmark - keys)} benchmark keys have no structure")
    min_keys = 250_000 if exclude_all_folds else 50_000
    if len(keys) < min_keys:
        raise ValueError(f"only {len(keys)} excluded keys built")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "fold": expected_fold,
                "exclude_all_folds": exclude_all_folds,
                "keys": sorted(keys),
                "graphs": sorted(hashes),
            }
        )
    )
    return keys, hashes


def described(smiles: str) -> tuple | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        return None
    if not MIN_HEAVY <= molecule.GetNumHeavyAtoms() <= MAX_HEAVY or any(
        a.GetSymbol() not in ELEMENT_IDS
        or a.GetFormalCharge()
        or a.GetNumRadicalElectrons()
        or a.GetIsotope()
        for a in molecule.GetAtoms()
    ):
        return None
    Chem.RemoveStereochemistry(molecule)
    text = Chem.MolToSmiles(molecule)
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        return None
    return molecule, text


def encode_chunk(job: tuple[int, list[str], list[int]]) -> dict:
    RDLogger.DisableLog("rdApp.*")
    number, smiles, repeats = job
    random = np.random.default_rng([STATE["seed"], number])
    generator = morgan_generator(2, msgpt.FINGERPRINT_BITS)
    vocabulary = STATE["vocabulary"]
    out = {
        name: []
        for name in (
            "place",
            "key",
            "graph",
            "bits",
            "formula",
            "heavy",
            "tokens",
            "owner",
        )
    }
    counts = dict.fromkeys(
        ("rejected", "excluded", "key_only", "unencodable", "long", "round_trip"), 0
    )
    for place, (text, repeat) in enumerate(zip(smiles, repeats, strict=True)):
        found = described(text)
        if found is None:
            counts["rejected"] += 1
            continue
        molecule, canonical = found
        graph = graph_hash(molecule)
        key = Chem.MolToInchiKey(molecule)[:14]
        if graph in STATE["hashes"] or key in STATE["keys"]:
            counts["excluded"] += 1
            counts["key_only"] += graph not in STATE["hashes"]
            continue
        rows = []
        for _ in range(repeat):
            written = safe.scaffold_first(molecule, random)
            tokens = None if written is None else safe.tokens_of(written, vocabulary)
            if tokens is None:
                counts["unencodable"] += 1
                continue
            if len(tokens) > MAX_TOKENS:
                counts["long"] += 1
                continue
            back = msgpt.safe_molecule(written)
            if back is None or Chem.MolToSmiles(back) != canonical:
                counts["round_trip"] += 1
                continue
            rows.append(np.asarray(tokens, dtype=np.uint16))
        if not rows:
            continue
        formula = formula_counts(molecule)
        vector = np.zeros(len(msgpt.ELEMENTS), dtype=np.uint8)
        vector[msgpt.ELEMENTS.index("H")] = formula[0]
        for element, index in ELEMENT_IDS.items():
            vector[msgpt.ELEMENTS.index(element)] = formula[index + 1]
        out["owner"] += [len(out["place"])] * len(rows)
        out["tokens"] += rows
        out["place"].append(place)
        out["key"].append(key)
        out["graph"].append(graph)
        out["bits"].append(
            np.flatnonzero(generator.GetFingerprintAsNumPy(molecule)).astype(np.uint16)
        )
        out["formula"].append(vector)
        out["heavy"].append(molecule.GetNumHeavyAtoms())
    return {"number": number, "counts": counts, **out}


def ragged(parts: list[np.ndarray], dtype) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(parts) + 1, dtype=np.int64)
    np.cumsum([len(part) for part in parts], out=offsets[1:])
    flat = np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype=dtype)
    return flat, offsets


def np67m_smiles(
    np67m_dir: Path, count: int, seed: int, limit: int | None
) -> list[str]:
    offsets = np.load(np67m_dir / "np_off.npy", mmap_mode="r")
    text = np.load(np67m_dir / "np_smiles.npy", mmap_mode="r")
    seen = np.load(np67m_dir / "np_cnt.npy", mmap_mode="r")
    mass = np.load(np67m_dir / "np_mass.npy", mmap_mode="r")
    total = len(seen) if limit is None else min(len(seen), 20 * limit)
    weights = np.where(np.asarray(mass[:total]) > LARGE_MASS, LARGE_WEIGHT, 1.0)
    weights[np.asarray(seen[:total]) < NP67M_MIN_COUNT] = 0.0
    draws = np.random.default_rng(seed).random(total)
    ranks = np.where(weights > 0, draws ** (1.0 / np.maximum(weights, 1e-9)), -1.0)
    count = min(count if limit is None else limit, int((weights > 0).sum()))
    chosen = np.sort(np.argpartition(-ranks, count - 1)[:count])
    bounds = np.asarray(offsets[: total + 1])
    return [bytes(text[bounds[i] : bounds[i + 1]]).decode() for i in chosen]


def np_sources(
    np67m_dir: Path, count: int, seed: int, limit: int | None
) -> pl.DataFrame:
    frames = []
    if limit is None:
        coconut = coconut_smiles(load_config(Path("configs/baseline.yaml")))
        frames.append(pl.DataFrame({"smiles": coconut, "source": "coconut"}))
    names = sorted(DESCRIBED_NP.glob("part-*.parquet"))
    store = (
        pl.scan_parquet(names[: 1 if limit else None])
        .filter(pl.col("metric_key").is_not_null())
        .select(smiles="normalized_smiles")
    )
    store = (store if limit is None else store.head(limit)).collect()
    frames.append(store.with_columns(source=pl.lit("described-np")))
    frames.append(
        pl.DataFrame(
            {"smiles": np67m_smiles(np67m_dir, count, seed, limit), "source": "np67m"}
        )
    )
    return pl.concat(frames).unique("smiles", keep="first", maintain_order=True)


def fpmax_oof_sources(
    root: Path, fold: int, static_mix: float, limit: int | None
) -> tuple[pl.DataFrame, list[np.ndarray]]:
    if fold not in FOLDS:
        raise ValueError(f"invalid fold {fold}")
    if not 0.0 <= static_mix <= 1.0:
        raise ValueError(f"invalid static_mix {static_mix}")
    structures = pl.read_parquet(STRUCTURES, columns=["structure", "smiles"])
    frames, saved = [], []
    for other in FOLDS:
        if other == fold:
            continue
        folder = root / f"fold{other}" / "oof-full"
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest.get("fold") != other:
            raise ValueError(f"{folder} manifest fold {manifest.get('fold')} != {other}")
        z = np.load(folder / "oof_full.npz", allow_pickle=True)
        meta = pl.read_parquet(folder / "meta.parquet", columns=["structure"])
        if not np.array_equal(z["structures"], meta["structure"].to_numpy()):
            raise ValueError(f"{folder} structures differ from meta.parquet")
        has_spectra = z["has_spectra"].astype(bool)
        molecules = (
            pl.DataFrame(
                {
                    "structure": z["structures"],
                    "row": np.arange(len(has_spectra), dtype=np.int64),
                    "has_spectra": has_spectra,
                }
            )
            .filter(pl.col("has_spectra"))
            .join(structures, on="structure", how="left", maintain_order="left")
            .filter(pl.col("smiles").is_not_null())
        )
        molecules = molecules if limit is None else molecules.head(limit)
        selected = molecules["row"].to_numpy()
        logits = z["oof_refiner_logits"][selected].astype(np.float32)
        if static_mix > 0.0:
            static = z["static_logits"][selected].astype(np.float32)
            logits = (1.0 - static_mix) * logits + static_mix * static
        if not np.isfinite(logits).all():
            raise ValueError(f"{folder} contains non-finite logits")
        probs = sigmoid(logits).astype(np.float16)
        saved.append(probs)
        frames.append(
            molecules.select("smiles").with_columns(
                row=pl.arange(len(molecules), dtype=pl.Int64),
                source=pl.lit("oof"),
                holdout=pl.lit(len(saved) - 1),
            )
        )
    return pl.concat(frames), saved


def oof_sources(limit: int | None) -> tuple[pl.DataFrame, list[np.ndarray]]:
    structures = pl.read_parquet(STRUCTURES, columns=["structure", "smiles"])
    frames, saved = [], []
    for number, holdout in enumerate(HOLDOUTS[1:]):
        molecules = (
            pl.read_parquet(holdout / "molecules.parquet", columns=["structure"])
            .with_row_index("row")
            .join(structures, on="structure", maintain_order="left")
            .filter(pl.col("smiles").is_not_null())
        )
        molecules = molecules if limit is None else molecules.head(limit)
        probabilities = np.load(holdout / PREDICTED_BITS, mmap_mode="r")
        if probabilities.shape[2] != msgpt.FINGERPRINT_BITS:
            raise ValueError(f"{holdout} predictions are not 4096 bits")
        saved.append(probabilities)
        frames.append(
            molecules.select("smiles", "row").with_columns(
                source=pl.lit("oof"), holdout=pl.lit(number)
            )
        )
    return pl.concat(frames), saved


def top_bits(probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(probabilities, dtype=np.float32)
    order = np.argsort(-values, kind="stable")[: msgpt.MAX_ACTIVE_BITS]
    order = np.sort(order[values[order] >= MIN_PROBABILITY])
    return order.astype(np.uint16), values[order].astype(np.float16)


def build(
    folder: Path,
    table: pl.DataFrame,
    saved: list[np.ndarray] | None,
    workers: int,
    settings: dict,
) -> None:
    started = time.perf_counter()
    smiles = table["smiles"].to_list()
    repeats = table["source"].replace_strict(REPEATS, return_dtype=pl.Int64).to_list()
    jobs = [
        (number, smiles[start : start + CHUNK], repeats[start : start + CHUNK])
        for number, start in enumerate(range(0, len(smiles), CHUNK))
    ]
    with mp.get_context("fork").Pool(workers) as pool:
        parts = list(
            tqdm(
                pool.imap(encode_chunk, jobs, chunksize=1),
                total=len(jobs),
                desc=folder.name,
            )
        )
    counts = {
        name: sum(part["counts"][name] for part in parts) for name in parts[0]["counts"]
    }
    places = np.concatenate(
        [
            np.asarray(part["place"], dtype=np.int64) + part["number"] * CHUNK
            for part in parts
            if part["place"]
        ]
    )
    if len(places) == 0:
        raise ValueError(f"no molecules survived for {folder}")
    keys = pl.Series("key", [key for part in parts for key in part["key"]])
    graphs = pl.Series("graph", [graph for part in parts for graph in part["graph"]])
    first = (
        keys.is_first_distinct().to_numpy()
        if saved is None
        else np.ones(len(keys), dtype=bool)
    )
    base = np.cumsum([0] + [len(part["place"]) for part in parts])
    owners = np.concatenate(
        [
            np.asarray(part["owner"], dtype=np.int64) + base[i]
            for i, part in enumerate(parts)
            if part["owner"]
        ]
    )
    kept_rows = first[owners]
    renumbered = np.cumsum(first) - 1
    tokens = [row for part in parts for row in part["tokens"]]
    tokens = [row for row, kept in zip(tokens, kept_rows, strict=True) if kept]
    if saved is None:
        bits = [row for part in parts for row in part["bits"]]
        bits = [row for row, kept in zip(bits, first, strict=True) if kept]
    else:
        bits, values = [], []
        holdouts = table["holdout"].to_numpy()
        rows = table["row"].to_numpy()
        for place in places[first]:
            source_arr = saved[holdouts[place]]
            row_probs = (
                source_arr[rows[place], MASKED_WORLD]
                if source_arr.ndim == 3
                else source_arr[rows[place]]
            )
            found = top_bits(row_probs)
            bits.append(found[0])
            values.append(found[1])
    folder.mkdir(parents=True, exist_ok=True)
    flat, offsets = ragged(tokens, np.uint16)
    np.save(folder / "tokens.npy", flat)
    np.save(folder / "token_offsets.npy", offsets)
    np.save(folder / "owners.npy", renumbered[owners[kept_rows]].astype(np.uint32))
    flat, offsets = ragged(bits, np.uint16)
    np.save(folder / "bits.npy", flat)
    np.save(folder / "bit_offsets.npy", offsets)
    if saved is not None:
        np.save(folder / "values.npy", ragged(values, np.float16)[0])
    formulas = np.stack([row for part in parts for row in part["formula"]])[first]
    np.save(folder / "formulas.npy", formulas)
    heavy = np.array([size for part in parts for size in part["heavy"]])[first]
    sources = table["source"].to_numpy()[places[first]]
    kept_keys = keys.filter(pl.Series(first))
    kept_graphs = graphs.filter(pl.Series(first))
    pl.DataFrame({"key": kept_keys, "source": sources, "heavy": heavy}).write_parquet(
        folder / "keys.parquet"
    )
    overlap = int(kept_keys.is_in(list(STATE["keys"])).sum())
    graph_overlap = int(kept_graphs.is_in(list(STATE["hashes"])).sum())
    if overlap or graph_overlap:
        raise ValueError(
            f"{overlap} excluded keys and {graph_overlap} excluded graphs in {folder}"
        )
    lengths = np.diff(np.load(folder / "token_offsets.npy"))
    seconds = time.perf_counter() - started
    manifest = {
        "settings": settings,
        "input_molecules": len(smiles),
        "molecules": int(first.sum()),
        "rows": len(tokens),
        "molecules_by_source": {
            name: int((sources == name).sum()) for name in sorted(set(sources))
        },
        "duplicate_molecules": int((~first).sum()),
        "dropped": counts,
        "excluded_keys": len(STATE["keys"]),
        "excluded_graphs": len(STATE["hashes"]),
        "excluded_overlap": overlap,
        "excluded_graph_overlap": graph_overlap,
        "token_quantiles": np.quantile(lengths, [0.1, 0.5, 0.9, 0.99, 1.0]).tolist(),
        "heavy_quantiles": np.quantile(heavy, [0.1, 0.5, 0.9, 0.99]).tolist(),
        "rows_35_heavy": float((heavy[renumbered[owners[kept_rows]]] >= 35).mean()),
        "seconds": round(seconds, 1),
        "molecules_per_second_per_worker": round(len(smiles) / seconds / workers, 1),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1), flush=True)


class BuildMsGptSafeData(CLISettings):
    model_config = describe(
        "Build the MS-GPT adaptation data in scaffold-first SAFE: the Murcko scaffold as the first block "
        "(side chains cut off and split on single BRICS bonds, in random order, with unpaired open "
        "attachment points on part of the rows), tokenised with the MS-GPT vocabulary and round-trip "
        "checked. `np` holds COCONUT (4 encodings each), the described NP store (2) and an np67m sample "
        "seen twice or more, weighted 3x above 500 Da (1); `oof` holds the labelled structures of ranker "
        "hold-outs 1-4 (4 encodings) with their bank-masked predicted bits. Structures sharing an "
        "element graph or a key with the fold-0 hold-out, bench-main, bench-ead-confirm or the 133 "
        "benchmark molecules are dropped and the result is checked"
    )
    output: Path = Field(
        default=Path("outputs/experiments/msgpt-np/data"),
        description="Folder for the np and oof stores",
    )
    stage: Literal["np", "oof", "both"] = Field(
        default="both", description="Which store to build"
    )
    fold: int = Field(
        default=0, ge=0, le=4, description="Hold-out fold to exclude and hold out of oof"
    )
    np_exclude_all_folds: bool = Field(
        default=False,
        description="Exclude all labelled structures across folds 0..4 for a shared Stage-1 store",
    )
    fpmax_oof_root: Path | None = Field(
        default=None,
        description="FP-Max root containing fold{0..4}/oof-full/oof_full.npz",
    )
    static_mix: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional logit blend weight on static_logits vs oof_refiner_logits",
    )
    np67m_dir: Path = Field(default=NP67M, description="Folder of the np67m arrays")
    roles_dir: Path = Field(default=ROLES, description="Folder of roles-v2 parquets")
    np67m: int = Field(default=3_500_000, description="np67m molecules to sample")
    seed: int = Field(default=20261209, description="Seed of the sample and encodings")
    workers: int = Field(default=2, le=64, description="Encoding processes")
    limit: int | None = Field(
        default=None, description="Molecules per source, for a smoke test"
    )

    def cli_cmd(self) -> None:
        if self.stage == "both" and self.np_exclude_all_folds:
            raise ValueError("np_exclude_all_folds cannot be combined with stage=both")
        RDLogger.DisableLog("rdApp.*")
        keys, hashes = exclusions(
            self.output / "exclusions.json",
            self.fold,
            self.np_exclude_all_folds,
            self.roles_dir,
            self.workers,
        )
        STATE.update(
            seed=self.seed,
            keys=keys,
            hashes=hashes,
            vocabulary=msgpt.Tokenizer(TOKENIZER).vocabulary,
        )
        settings = self.model_dump(mode="json") | {"repeats": REPEATS}
        print(f"{len(keys)} excluded keys, {len(hashes)} excluded graphs", flush=True)
        if (
            self.stage in ("np", "both")
            and not (self.output / "np" / "manifest.json").exists()
        ):
            table = np_sources(self.np67m_dir, self.np67m, self.seed, self.limit)
            build(self.output / "np", table, None, self.workers, settings)
        if (
            self.stage in ("oof", "both")
            and not (self.output / "oof" / "manifest.json").exists()
        ):
            table, saved = (
                fpmax_oof_sources(
                    self.fpmax_oof_root, self.fold, self.static_mix, self.limit
                )
                if self.fpmax_oof_root is not None
                else oof_sources(self.limit)
            )
            build(self.output / "oof", table, saved, self.workers, settings)


if __name__ == "__main__":
    CliApp.run(BuildMsGptSafeData)
