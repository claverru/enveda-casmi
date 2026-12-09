import json
import multiprocessing as mp
import time
from pathlib import Path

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


def exclusions(path: Path) -> tuple[set[str], set[str]]:
    if path.exists():
        saved = json.loads(path.read_text())
        return set(saved["keys"]), set(saved["graphs"])
    structures = pl.read_parquet(STRUCTURES, columns=["structure", "smiles"])
    fold0 = pl.read_parquet(
        HOLDOUTS[0] / "molecules.parquet", columns=["structure", "metric_key"]
    ).join(structures, on="structure")
    keys = set(fold0["metric_key"].drop_nulls())
    smiles = fold0["smiles"].drop_nulls().to_list()
    for bench in BENCHES:
        table = pl.read_parquet(
            TEAM / bench / "metadata.parquet", columns=[*BENCH_KEYS, "smiles"]
        )
        for column in BENCH_KEYS:
            keys |= set(table[column].drop_nulls())
        smiles += table["smiles"].drop_nulls().to_list()
    hashes = set()
    for text in tqdm(smiles, desc="excluded structures"):
        hashes.update(graph_hashes(text))
        molecule = Chem.MolFromSmiles(text)
        if molecule is not None:
            keys.add(Chem.MolToInchiKey(molecule)[:14])
    benchmark = set(json.loads(BENCHMARK_KEYS.read_text()))
    if not benchmark <= keys:
        raise ValueError(f"{len(benchmark - keys)} benchmark keys have no structure")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"keys": sorted(keys), "graphs": sorted(hashes)}))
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
        for name in ("place", "key", "bits", "formula", "heavy", "tokens", "owner")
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


def np67m_smiles(count: int, seed: int, limit: int | None) -> list[str]:
    offsets = np.load(NP67M / "np_off.npy", mmap_mode="r")
    text = np.load(NP67M / "np_smiles.npy", mmap_mode="r")
    seen = np.load(NP67M / "np_cnt.npy", mmap_mode="r")
    mass = np.load(NP67M / "np_mass.npy", mmap_mode="r")
    total = len(seen) if limit is None else min(len(seen), 20 * limit)
    weights = np.where(np.asarray(mass[:total]) > LARGE_MASS, LARGE_WEIGHT, 1.0)
    weights[np.asarray(seen[:total]) < NP67M_MIN_COUNT] = 0.0
    draws = np.random.default_rng(seed).random(total)
    ranks = np.where(weights > 0, draws ** (1.0 / np.maximum(weights, 1e-9)), -1.0)
    count = min(count if limit is None else limit, int((weights > 0).sum()))
    chosen = np.sort(np.argpartition(-ranks, count - 1)[:count])
    bounds = np.asarray(offsets[: total + 1])
    return [bytes(text[bounds[i] : bounds[i + 1]]).decode() for i in chosen]


def np_sources(count: int, seed: int, limit: int | None) -> pl.DataFrame:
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
        pl.DataFrame({"smiles": np67m_smiles(count, seed, limit), "source": "np67m"})
    )
    return pl.concat(frames).unique("smiles", keep="first", maintain_order=True)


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
    if counts["key_only"]:
        raise ValueError(f"{counts['key_only']} excluded keys escaped the graph hash")
    places = np.concatenate(
        [
            np.asarray(part["place"], dtype=np.int64) + part["number"] * CHUNK
            for part in parts
        ]
    )
    keys = pl.Series("key", [key for part in parts for key in part["key"]])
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
            found = top_bits(saved[holdouts[place]][rows[place], MASKED_WORLD])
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
    pl.DataFrame({"key": kept_keys, "source": sources, "heavy": heavy}).write_parquet(
        folder / "keys.parquet"
    )
    overlap = int(kept_keys.is_in(list(STATE["keys"])).sum())
    if overlap:
        raise ValueError(f"{overlap} excluded keys are in {folder}")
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
    np67m: int = Field(default=3_500_000, description="np67m molecules to sample")
    seed: int = Field(default=20261209, description="Seed of the sample and encodings")
    workers: int = Field(default=2, le=64, description="Encoding processes")
    limit: int | None = Field(
        default=None, description="Molecules per source, for a smoke test"
    )

    def cli_cmd(self) -> None:
        RDLogger.DisableLog("rdApp.*")
        keys, hashes = exclusions(self.output / "exclusions.json")
        STATE.update(
            seed=self.seed,
            keys=keys,
            hashes=hashes,
            vocabulary=msgpt.Tokenizer(TOKENIZER).vocabulary,
        )
        settings = self.model_dump(mode="json") | {"repeats": REPEATS}
        print(f"{len(keys)} excluded keys, {len(hashes)} excluded graphs", flush=True)
        if not (self.output / "np" / "manifest.json").exists():
            table = np_sources(self.np67m, self.seed, self.limit)
            build(self.output / "np", table, None, self.workers, settings)
        if not (self.output / "oof" / "manifest.json").exists():
            table, saved = oof_sources(self.limit)
            build(self.output / "oof", table, saved, self.workers, settings)


if __name__ == "__main__":
    CliApp.run(BuildMsGptSafeData)
