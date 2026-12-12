import json
import multiprocessing as mp
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm

import enveda_casmi
from enveda_casmi.chemistry import (
    ELEMENT_IDS,
    FORMULA_ELEMENTS,
    canonical_molecule,
    formula_counts,
    molecule_key,
    morgan_generator,
    packed_fingerprint,
)
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.queries import CHECKPOINT, joint_config
from enveda_casmi.data import safe
from enveda_casmi.data.dataset import (
    MAX_SPECTRA,
    batch_to,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_arrays, spectrum_features
from enveda_casmi.evaluation.metrics import MAX_GUESSES
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.modeling import msgpt
from enveda_casmi.modular.fingerprints import (
    blended_mist_fingerprints,
    group_spectra,
)
from enveda_casmi.modular.formulas import FORMULA_TOP
from enveda_casmi.modular.joint import JointModel, load_memory
from enveda_casmi.ranking.cleavage import cleavage_of
from enveda_casmi.ranking.dataset import (
    VALIDATION_ROOT,
    heavy_signature,
    molecule_spectra,
)
from scripts.pipeline.cleavage_rerank import (
    Candidate,
    Gates,
    Molecule,
    load_model,
    rerank,
    score_groups,
)

TEAM = Path("outputs/experiments/team-merge")
UNITS = [Path(f"outputs/kaggle/joint-definitive-fold{k}/dataset") for k in range(5)]
HOLDOUTS = [
    Path("outputs/experiments/one-model-ranker/fold0-definitive-v2/holdout"),
    *(
        Path(f"outputs/experiments/one-model-ranker/fold{k}-definitive/holdout")
        for k in range(1, 5)
    ),
]
STRUCTURES = Path("data/prepared/structures-v2-8b38dd6ea23b/structures.parquet")
COCONUT = Path("data/external/coconut/coconut_csv-11-2026.zip")
MSGPT = Path("data/external/msgpt")
GRAPH = Path("outputs/experiments/decoder-inpaint/phase1-top64")
CHECKPOINTS = {
    "stock": "ms_gpt_mlm.pt",
    "nplib1-adapter": "ms_gpt_mlm_ad.pt",
    "mist-oof-adapter": "ms_gpt_mlm_b3a2.pt",
}
COHORTS = ("out86_tz", "in86_tz_np", "f0_np_ex_clean", "f0_large_np")
BENCH = ("out86_tz", "in86_tz_np")
COHORT_SIZE = 133
REFERENCE_COCONUT = 250_000
ANALOGUES = 400
SCAFFOLDS = 4
SEED = 42
DRAWS = 64
QUERIES = 16
BAND = (1.25, 0.85)
ORACLE_DRAWS = 16
SITES = 4
MIST_BATCH = 256
ENCODE_BATCH = 16
SAMPLE_BATCH = 256
ADAPTERS = ("nplib1-adapter", "mist-oof-adapter")
S117 = Gates(0.25, 1.5, 0.85, 5, 2.0, "tail", "centred")
TOP_SEATS = (1, 3)
EXPERIMENT = Path("configs/baseline.yaml")
RANKER = Path("outputs/kaggle/cleavage-ranker-v2/dataset/cleavage-ranker.pt")


def murcko(molecule: Chem.Mol, least: int) -> str:
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
        if scaffold is None or scaffold.GetNumAtoms() < least:
            return ""
        return Chem.MolToSmiles(scaffold, isomericSmiles=False, canonical=True)
    except (RuntimeError, ValueError):
        return ""


def scaffold_smiles(molecule: Chem.Mol) -> str:
    return murcko(molecule, 3)


def any_scaffold(molecule: Chem.Mol) -> str:
    return murcko(molecule, 1)


def ring_flags(molecule: Chem.Mol) -> tuple[bool, bool, bool]:
    rings = molecule.GetRingInfo().AtomRings()
    bridged = rdMolDescriptors.CalcNumBridgeheadAtoms(molecule) > 0
    if not bridged:
        sets = [set(ring) for ring in rings]
        bridged = any(
            len(sets[i] & sets[j]) >= 3
            for i in range(len(sets))
            for j in range(i + 1, len(sets))
        )
    return (
        any(len(ring) >= 7 for ring in rings),
        any(8 <= len(ring) <= 11 for ring in rings),
        bridged,
    )


def load_cohort() -> tuple[list[dict], pl.DataFrame]:
    def table(path: Path) -> pl.DataFrame:
        return pl.read_parquet(path).with_columns(pl.col("molecule_id").cast(pl.String))

    main, main_spectra = (
        table(TEAM / "bench-main/metadata.parquet"),
        table(TEAM / "bench-main/test.parquet"),
    )
    ead, ead_spectra = (
        table(TEAM / "bench-ead-confirm/metadata.parquet"),
        table(TEAM / "bench-ead-confirm/test.parquet"),
    )
    structures = pl.read_parquet(
        STRUCTURES, columns=["structure", "smiles", "metric_key"]
    )
    fold0 = table(HOLDOUTS[0] / "molecules.parquet").join(structures, on="structure")
    outside = pl.col("true_zero_leak") & ~pl.col("in_86m_pool_rdkit26")
    inside = (
        pl.col("true_zero_leak") & pl.col("coconut") & pl.col("in_86m_pool_rdkit26")
    )
    examples = (
        fold0.filter(pl.col("np_examples"))
        .unique("metric_key", maintain_order=True)
        .head(40)
    )
    coconut = fold0.filter(
        pl.col("novel") & pl.col("coconut") & ~pl.col("np_examples")
    ).unique("metric_key", maintain_order=True)
    large = []
    for row in coconut.iter_rows(named=True):
        molecule = canonical_molecule(row["smiles"])
        if molecule is not None and 35 <= molecule.GetNumHeavyAtoms() <= 68:
            large.append(row["molecule_id"])
            if len(large) >= 35:
                break
    large = coconut.filter(pl.col("molecule_id").is_in(large))
    wanted = examples["molecule_id"].to_list() + large["molecule_id"].to_list()
    fold0_spectra = (
        pl.scan_parquet(HOLDOUTS[0] / "test.parquet")
        .with_columns(pl.col("molecule_id").cast(pl.String))
        .filter(pl.col("molecule_id").is_in(wanted))
        .collect()
    )
    cohort, frames, seen = [], [], set()
    for tag, rows, spectra in (
        ("out86_tz", main.filter(outside), main_spectra),
        ("out86_tz", ead.filter(outside), ead_spectra),
        ("in86_tz_np", main.filter(inside), main_spectra),
        ("in86_tz_np", ead.filter(inside), ead_spectra),
        ("f0_np_ex_clean", examples, fold0_spectra),
        ("f0_large_np", large, fold0_spectra),
    ):
        kept = []
        for row in rows.iter_rows(named=True):
            molecule = canonical_molecule(row["smiles"])
            if molecule is None or not msgpt.allowed(molecule):
                continue
            key = molecule_key(molecule)
            if key is None or key in seen:
                continue
            seen.add(key)
            cohort.append(
                {
                    "mid": f"{tag}::{row['molecule_id']}",
                    "source": str(row["molecule_id"]),
                    "tag": tag,
                    "smiles": Chem.MolToSmiles(molecule),
                    "key": key,
                    "ik14": Chem.MolToInchiKey(molecule)[:14],
                    "formula": formula_counts(molecule).astype(np.int16),
                    "heavy": molecule.GetNumHeavyAtoms(),
                    "scaffold": scaffold_smiles(molecule),
                }
            )
            kept.append(str(row["molecule_id"]))
        if kept:
            frames.append(
                spectra.filter(pl.col("molecule_id").is_in(kept))
                .select(["molecule_id", *PEAK_COLUMNS])
                .with_columns(
                    (pl.lit(f"{tag}::") + pl.col("molecule_id")).alias("molecule_id")
                )
            )
    return cohort, pl.concat(frames, how="vertical_relaxed")


def trained_units(cohort: list[dict]) -> list[list[int]]:
    labelled = set(pl.read_parquet(STRUCTURES, columns=["metric_key"])["metric_key"])
    held = [
        set(
            pl.read_parquet(folder / "molecules.parquet", columns=["metric_key"])[
                "metric_key"
            ].drop_nulls()
        )
        for folder in HOLDOUTS
    ]
    return [
        [
            unit
            for unit in range(len(UNITS))
            if any(k in labelled and k not in held[unit] for k in (c["key"], c["ik14"]))
        ]
        for c in cohort
    ]


def describe_reference(smiles: list[str]) -> list[tuple]:
    RDLogger.DisableLog("rdApp.*")
    generator = morgan_generator(2, 4096)
    found = []
    for text in smiles:
        molecule = Chem.MolFromSmiles(text)
        if molecule is None or not msgpt.allowed(molecule):
            continue
        scaffold, scaffold_formula = scaffold_smiles(molecule), None
        parsed = Chem.MolFromSmiles(scaffold) if scaffold else None
        if parsed is None:
            scaffold = ""
        else:
            scaffold_formula = formula_counts(parsed).astype(np.int16)
        found.append(
            (
                np.packbits(generator.GetFingerprintAsNumPy(molecule).astype(np.uint8)),
                scaffold,
                scaffold_formula,
            )
        )
    return found


def reference_index(folder: Path, excluded: set[str], workers: int) -> dict:
    files = folder / "fingerprints.npy", folder / "scaffolds.parquet"
    if all(path.exists() for path in files):
        saved = json.loads((folder / "excluded.json").read_text())
        if set(saved) != excluded:
            raise ValueError(f"{folder} was built for another exclusion set")
        return {
            "fingerprints": np.load(files[0]),
            "scaffolds": pl.read_parquet(files[1]),
        }
    seen, smiles = set(excluded), []
    labelled = pl.read_parquet(STRUCTURES, columns=["metric_key", "smiles"])
    for key, text in labelled.iter_rows():
        if key not in seen and text:
            seen.add(key)
            smiles.append(text)
    with zipfile.ZipFile(COCONUT) as archive, archive.open(archive.namelist()[0]) as f:
        coconut = pl.read_csv(
            f.read(),
            columns=["canonical_smiles", "standard_inchi_key"],
            ignore_errors=True,
        )
    added = 0
    for text, key in coconut.iter_rows():
        if not text or not key or key[:14] in seen:
            continue
        seen.add(key[:14])
        smiles.append(text)
        added += 1
        if added >= REFERENCE_COCONUT:
            break
    chunks = [smiles[start : start + 2000] for start in range(0, len(smiles), 2000)]
    with mp.Pool(workers) as pool:
        parts = list(
            tqdm(
                pool.imap(describe_reference, chunks),
                total=len(chunks),
                desc="reference index",
            )
        )
    rows = [row for part in parts for row in part]
    index = {
        "fingerprints": np.stack([row[0] for row in rows]),
        "scaffolds": pl.DataFrame(
            {
                "scaffold": [row[1] for row in rows],
                "formula": [
                    None if row[2] is None else row[2].tolist() for row in rows
                ],
            },
            schema={"scaffold": pl.String, "formula": pl.List(pl.Int16)},
        ),
    }
    folder.mkdir(parents=True, exist_ok=True)
    np.save(files[0], index["fingerprints"])
    index["scaffolds"].write_parquet(files[1])
    (folder / "excluded.json").write_text(json.dumps(sorted(excluded)))
    return index


def retrieved_scaffolds(
    probabilities: torch.Tensor, index: dict, formulas: list[np.ndarray]
) -> list[list[str]]:
    device = probabilities.device
    queries = torch.nn.functional.normalize(probabilities.float(), dim=1).half()
    shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=device)
    scores = torch.full((len(queries), ANALOGUES), -1e9, device=device)
    places = torch.zeros((len(queries), ANALOGUES), dtype=torch.int64, device=device)
    packed = index["fingerprints"]
    for start in range(0, len(packed), 32768):
        chunk = torch.from_numpy(packed[start : start + 32768]).to(device)
        bits = ((chunk.unsqueeze(-1) >> shifts) & 1).flatten(1).float()
        bits = torch.nn.functional.normalize(bits, dim=1).half()
        found = (queries @ bits.T).float().topk(min(ANALOGUES, len(chunk)), dim=1)
        merged = torch.cat([scores, found.values], dim=1)
        scores, kept = merged.topk(ANALOGUES, dim=1)
        places = torch.cat([places, found.indices + start], dim=1).gather(1, kept)
    scaffolds = index["scaffolds"]["scaffold"].to_list()
    scaffold_formulas = index["scaffolds"]["formula"].to_list()
    chosen = []
    for row, formula in zip(places.cpu().numpy(), formulas, strict=True):
        picked = []
        for place in row:
            scaffold = scaffolds[place]
            if not scaffold or scaffold in picked:
                continue
            own = np.asarray(scaffold_formulas[place], dtype=np.int16)
            smaller = (own[1:] <= formula[1:]).all() and own[1:].sum() < formula[
                1:
            ].sum()
            if smaller or (own == formula).all():
                picked.append(scaffold)
                if len(picked) == SCAFFOLDS:
                    break
        chosen.append(picked)
    return chosen


def mask_bank(joint: JointModel, excluded: set[str], device: torch.device) -> int:
    structures = pl.read_parquet(STRUCTURES, columns=["structure", "metric_key"])
    banned = structures.filter(pl.col("metric_key").is_in(list(excluded)))[
        "structure"
    ].to_numpy()
    owners = joint.model.encoder.memory.owners.cpu().numpy()
    hit = np.isin(owners, banned)
    owners[hit] = -1
    joint.model.encoder.memory.owners.copy_(torch.from_numpy(owners).to(device))
    return int(hit.sum())


def encode(
    folder: Path,
    cohort: list[dict],
    spectra_table: pl.DataFrame,
    excluded: set[str],
    device: torch.device,
) -> dict:
    config = joint_config(folder)
    joint = JointModel.load(folder / CHECKPOINT, config, False).to(device).eval()
    load_memory(joint, folder, folder / CHECKPOINT, device)
    masked = mask_bank(joint, excluded, device)
    spectra = spectrum_features(spectra_table)
    arrays = spectrum_arrays(spectra, config.spectra)
    grouped = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position").head(MAX_SPECTRA), pl.col("neutral_mass").median())
    )
    places = {
        row["molecule_id"]: (row["position"], float(row["neutral_mass"]))
        for row in grouped.iter_rows(named=True)
    }
    positions = [places[c["mid"]][0] for c in cohort]
    masses = [places[c["mid"]][1] for c in cohort]
    lists, bits = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for start in range(0, len(cohort), ENCODE_BATCH):
            part = positions[start : start + ENCODE_BATCH]
            indices = np.concatenate(part)
            raw = spectrum_tensors(arrays, indices, indices)
            counts = (raw["mzs"] > 0).sum(dim=1).numpy()
            batch = batch_to(raw, device)
            owners = np.repeat(np.arange(len(part)), [len(p) for p in part])
            batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
            batch |= token_layout(counts, owners, len(part))
            batch["spectrum_structures"] = torch.full(
                (len(indices),), -2, device=device
            )
            out = joint.formula(batch)
            mass = torch.tensor(
                masses[start : start + ENCODE_BATCH], dtype=torch.float64, device=device
            )
            lists.extend(out.formula.lists(mass, out.votes, FORMULA_TOP))
            bits.append(out.bits.float())
    grouped_spectra = group_spectra(arrays, pl.Series(positions))
    probabilities, _ = blended_mist_fingerprints(
        joint.fingerprint, grouped_spectra, lists, torch.cat(bits), MIST_BATCH, device
    )
    return {
        "joint": joint,
        "config": config,
        "lists": lists,
        "probabilities": probabilities.float(),
        "masked": masked,
    }


def encoded(
    output: Path,
    cohort: list[dict],
    spectra: pl.DataFrame,
    excluded: set[str],
    device: torch.device,
) -> dict:
    path = output / "encoded.npz"
    if path.exists():
        return dict(np.load(path))
    first = encode(UNITS[0], cohort, spectra, excluded, device)
    config = first["config"].fingerprint
    if (config.radius, config.bits) != (2, msgpt.FINGERPRINT_BITS):
        raise ValueError("the joint's fingerprint is not MS-GPT's Morgan r=2 4096")
    lists = first["lists"]
    probabilities = [first["probabilities"].cpu().numpy()]
    masked = [first["masked"]]
    del first
    torch.cuda.empty_cache()
    for folder in UNITS[1:]:
        unit = encode(folder, cohort, spectra, excluded, device)
        probabilities.append(unit["probabilities"].cpu().numpy())
        masked.append(unit["masked"])
        del unit
        torch.cuda.empty_cache()
    listed = np.array([len(found.formulas) > 0 for found in lists])
    drawn = {}
    for samples in (DRAWS, DRAWS // 2):
        random = np.random.default_rng(SEED)
        drawn[samples] = np.stack(
            [
                found.draw(samples, random)
                if len(found.formulas)
                else np.zeros((samples, len(FORMULA_ELEMENTS)), dtype=np.int64)
                for found in lists
            ]
        )
    values = {
        "fold0": probabilities[0],
        "mean": np.mean(probabilities, axis=0),
        "draws": drawn[DRAWS],
        "half": drawn[DRAWS // 2],
        "top": np.stack(
            [
                found.formulas[0] if len(found.formulas) else c["formula"]
                for found, c in zip(lists, cohort, strict=True)
            ]
        ).astype(np.int64),
        "listed": listed,
        "masked": np.array(masked),
        "truth": np.stack(
            [
                np.unpackbits(
                    packed_fingerprint(Chem.MolFromSmiles(c["smiles"]), config)
                )[: config.bits]
                for c in cohort
            ]
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez(path, **values)
    return values


def band_queries(probabilities: np.ndarray, draws: int) -> np.ndarray:
    expected = probabilities.sum(axis=1)
    order = np.argsort(-probabilities, axis=1, kind="stable")
    queries = np.zeros((len(probabilities), draws, probabilities.shape[1]), np.float32)
    each = draws // QUERIES
    for row in range(len(probabilities)):
        counts = np.linspace(BAND[0] * expected[row], BAND[1] * expected[row], QUERIES)
        counts = np.clip(np.rint(counts), 1, msgpt.MAX_ACTIVE_BITS).astype(np.int64)
        for query, count in enumerate(counts):
            queries[row, query * each : (query + 1) * each, order[row, :count]] = 1.0
    return queries


def open_scaffold(scaffold: str, spare: int, random: np.random.Generator) -> str | None:
    molecule = Chem.MolFromSmiles(scaffold)
    if molecule is None:
        return None
    free = [a.GetIdx() for a in molecule.GetAtoms() if a.GetTotalNumHs() > 0]
    most = min(SITES, len(free), spare)
    if most < 1:
        return None
    sites = random.choice(free, int(random.integers(1, most + 1)), replace=False)
    editable = Chem.RWMol(molecule)
    for number, site in enumerate(sites):
        dummy = Chem.Atom(0)
        dummy.SetAtomMapNum(number + 1)
        editable.AddBond(int(site), editable.AddAtom(dummy), Chem.BondType.SINGLE)
    try:
        Chem.SanitizeMol(editable)
        text = Chem.MolToSmiles(editable, rootedAtAtom=int(sites[0]))
    except (RuntimeError, ValueError):
        return None
    used = set(msgpt.branch_numbers(re.sub(r"\[\*:\d+\]", "", text)))
    for number in range(len(sites)):
        closure = max(used, default=0) + 1
        used.add(closure)
        label = str(closure) if closure < 10 else f"%{closure}"
        text = text.replace(f"[*:{number + 1}]", label)
    return re.sub(r"\(([%\d]+)\)", r"\1", text)


@torch.inference_mode()
def sample(
    model: msgpt.MsGpt,
    tokenizer: msgpt.Tokenizer,
    fingerprints: np.ndarray,
    formulas: np.ndarray,
    prefixes: list[list[int]],
    device: torch.device,
    name: str,
) -> list[str]:
    torch.manual_seed(SEED)
    heavy = formulas.sum(axis=1) - formulas[:, msgpt.ELEMENTS.index("H")]
    order = sorted(range(len(prefixes)), key=lambda r: (len(prefixes[r]), heavy[r]))
    batches, current = [], []
    for row in order:
        if current and (
            len(current) == SAMPLE_BATCH
            or len(prefixes[row]) != len(prefixes[current[0]])
        ):
            batches.append(current)
            current = []
        current.append(row)
    batches.append(current)
    out = [""] * len(prefixes)
    with torch.autocast("cuda", dtype=torch.float16):
        for rows in tqdm(batches, desc=name):
            bits, values, mask = msgpt.active_bits(
                torch.from_numpy(fingerprints[rows]).to(device)
            )
            start = torch.tensor(
                [[tokenizer.start, *prefixes[row]] for row in rows], device=device
            )
            tokens = model.generate(
                bits,
                values,
                mask,
                torch.from_numpy(formulas[rows]).to(device),
                start,
                tokenizer.end,
            )
            for row, sequence in zip(rows, tokens.cpu().tolist(), strict=True):
                out[row] = tokenizer.decode(sequence[1:])
    return out


def score(cohort: list[dict], drawn: list[list[str]]) -> tuple[list[dict], list]:
    generator = morgan_generator(2, 2048)
    rows, unique = [], []
    for item, samples in zip(cohort, drawn, strict=True):
        truth = Chem.MolFromSmiles(item["smiles"])
        truth_bits = generator.GetFingerprint(truth)
        truth_scaffold = any_scaffold(truth)
        seen: dict[str, dict] = {}
        parsed = valid = matched = rings7 = rings8 = bridged = 0
        best, scaffold_hit = 0.0, False
        for place, written in enumerate(samples):
            molecule = msgpt.safe_molecule(written)
            if molecule is None:
                continue
            parsed += 1
            if implausible(molecule):
                continue
            valid += 1
            flags = ring_flags(molecule)
            rings7, rings8, bridged = (
                rings7 + flags[0],
                rings8 + flags[1],
                bridged + flags[2],
            )
            text = Chem.MolToSmiles(molecule, isomericSmiles=False)
            if text in seen:
                seen[text]["count"] += 1
                matched += seen[text]["formula"]
                continue
            similarity = DataStructs.TanimotoSimilarity(
                truth_bits, generator.GetFingerprint(molecule)
            )
            best = max(best, similarity)
            scaffold_hit |= bool(truth_scaffold) and any_scaffold(molecule) == (
                truth_scaffold
            )
            hit = False
            same = all(
                a.GetSymbol() in ELEMENT_IDS for a in molecule.GetAtoms()
            ) and bool((formula_counts(molecule) == item["formula"]).all())
            matched += same
            if same:
                hit = Chem.MolToInchiKey(molecule)[:14] in (item["key"], item["ik14"])
                if not hit and similarity >= 0.40:
                    canonical = canonical_molecule(Chem.MolToSmiles(molecule))
                    hit = (
                        canonical is not None and molecule_key(canonical) == item["key"]
                    )
            seen[text] = {"count": 1, "first": place, "truth": hit, "formula": same}
        rows.append(
            {
                "mid": item["mid"],
                "tag": item["tag"],
                "heavy": item["heavy"],
                "hit": any(entry["truth"] for entry in seen.values()),
                "scaffold_hit": scaffold_hit,
                "best_tanimoto": best,
                "parsed": parsed / max(len(samples), 1),
                "valid": valid / max(len(samples), 1),
                "true_formula": matched / max(len(samples), 1),
                "rings7": rings7 / max(valid, 1),
                "rings8_11": rings8 / max(valid, 1),
                "bridged": bridged / max(valid, 1),
            }
        )
        unique.extend(
            {"mid": item["mid"], "smiles": text, **entry}
            for text, entry in seen.items()
        )
    return rows, unique


def summary(rows: list[dict]) -> dict:
    out = {}
    for tag in (*COHORTS, "bench", "all"):
        part = [
            row
            for row in rows
            if tag == "all"
            or row["tag"] == tag
            or (tag == "bench" and row["tag"] in BENCH)
        ]
        if not part:
            continue
        out[tag] = {
            "molecules": len(part),
            "hits": sum(row["hit"] for row in part),
            "hit": float(np.mean([row["hit"] for row in part])),
            "scaffold_hit": float(np.mean([row["scaffold_hit"] for row in part])),
            "median_tanimoto": float(np.median([row["best_tanimoto"] for row in part])),
            "parsed": float(np.mean([row["parsed"] for row in part])),
            "valid": float(np.mean([row["valid"] for row in part])),
            "true_formula": float(np.mean([row["true_formula"] for row in part])),
            "rings7": float(np.mean([row["rings7"] for row in part])),
            "rings8_11": float(np.mean([row["rings8_11"] for row in part])),
            "bridged": float(np.mean([row["bridged"] for row in part])),
        }
    return out


def generate(
    output: Path,
    cohort: list[dict],
    values: dict,
    index: dict,
    device: torch.device,
    adapted: Path | None,
    stock_only: bool,
) -> pl.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "samples.parquet"
    frames = [pl.read_parquet(path)] if path.exists() else []
    done = {
        row
        for frame in frames
        for row in frame.select(["checkpoint", "arm", "kind"]).unique().iter_rows()
    }
    loaded = {}
    tokenizer = msgpt.Tokenizer(MSGPT / "msgpt_tokenizer.json")
    bench = [i for i, c in enumerate(cohort) if c["tag"] in BENCH]
    everyone = list(range(len(cohort)))
    listed = values["listed"]

    def run(checkpoint, arm, kind, members, fingerprints, formulas, prefixes):
        if (checkpoint, arm, kind) in done:
            return
        if checkpoint not in loaded:
            loaded.clear()
            torch.cuda.empty_cache()
            loaded[checkpoint] = (
                msgpt.MsGpt.from_checkpoint(checkpoints[checkpoint], tokenizer.size)
                .to(device)
                .eval()
            )
        model = loaded[checkpoint]
        members = np.asarray(members)
        keep = listed[members] | (kind == "oracle")
        draws = fingerprints.shape[1]
        texts = sample(
            model,
            tokenizer,
            fingerprints[keep].reshape(-1, fingerprints.shape[2]),
            msgpt.formula_vectors(formulas[keep].reshape(-1, formulas.shape[2])),
            [p for row, kept in zip(prefixes, keep, strict=True) if kept for p in row],
            device,
            f"{checkpoint} {arm} {kind}",
        )
        frames.append(
            pl.DataFrame(
                {
                    "checkpoint": checkpoint,
                    "arm": arm,
                    "kind": kind,
                    "mid": np.repeat([cohort[i]["mid"] for i in members[keep]], draws),
                    "place": np.tile(np.arange(draws), int(keep.sum())),
                    "prefix": [
                        tokenizer.decode(p)
                        for row, kept in zip(prefixes, keep, strict=True)
                        if kept
                        for p in row
                    ],
                    "safe": texts,
                }
            )
        )

    def blank(members, draws):
        return [[[] for _ in range(draws)] for _ in members]

    checkpoints = (
        {"stock": MSGPT / CHECKPOINTS["stock"]}
        if adapted is None and stock_only
        else (
            {name: MSGPT / file for name, file in CHECKPOINTS.items()}
            if adapted is None
            else {"adapted": adapted}
        )
    )
    same_fp = bool(np.array_equal(values["fold0"], values["mean"]))
    fp_names = ("fold0",) if same_fp else ("fold0", "mean")
    queries = {
        (name, draws): band_queries(values[name], draws)
        if adapted is None
        else msgpt.soft_queries(values[name], draws)
        for name in fp_names
        for draws in (DRAWS, DRAWS // 2)
    }
    formulas = {DRAWS: values["draws"], DRAWS // 2: values["half"]}
    half = DRAWS // 2
    each = half // SCAFFOLDS
    retrieved = {}

    def prefixes(name):
        scaffolds = retrieved_scaffolds(
            torch.from_numpy(values[name]).to(device),
            index,
            [row.astype(np.int16) for row in values["top"]],
        )
        retrieved[name] = scaffolds
        random = np.random.default_rng(SEED)
        rows = []
        for i, found in enumerate(scaffolds):
            row = []
            heavy = int(values["top"][i, 1:].sum())
            for slot in range(SCAFFOLDS):
                for _ in range(each):
                    text = None
                    if slot < len(found):
                        parsed = Chem.MolFromSmiles(found[slot])
                        if adapted is None:
                            spare = heavy - parsed.GetNumHeavyAtoms()
                            text = open_scaffold(found[slot], spare, random)
                            text = None if text is None else f"{text}."
                        else:
                            text = safe.scaffold_prefix(parsed, random)
                    tokens = text and safe.tokens_of(text, tokenizer.vocabulary)
                    row.append(tokens or [])
            rows.append(row)
        return rows

    for checkpoint in checkpoints:
        if checkpoint == "stock":
            exact = np.stack([c["formula"] for c in cohort]).astype(np.int64)
            truth = values["truth"].astype(np.float32)[:, None]
            run(
                checkpoint,
                "oracle-fp",
                "oracle-fp",
                everyone,
                truth.repeat(DRAWS, 1),
                formulas[DRAWS],
                blank(everyone, DRAWS),
            )
            run(
                checkpoint,
                "oracle",
                "oracle",
                everyone,
                truth.repeat(ORACLE_DRAWS, 1),
                exact[:, None].repeat(ORACLE_DRAWS, 1),
                blank(everyone, ORACLE_DRAWS),
            )
        members = bench if checkpoint in ADAPTERS else everyone
        flat_arms = (
            (("fold0", "flat-fold0"),)
            if same_fp
            else (("fold0", "flat-fold0"), ("mean", "flat-5fold"))
        )
        prefix_arms = (
            (("fold0", "prefix-fold0"),)
            if same_fp
            else (("fold0", "prefix-fold0"), ("mean", "prefix-5fold"))
        )
        for name, arm in flat_arms:
            run(
                checkpoint,
                arm,
                "flat",
                members,
                queries[name, DRAWS][members],
                formulas[DRAWS][members],
                blank(members, DRAWS),
            )
        if checkpoint in ADAPTERS:
            continue
        for name, arm in prefix_arms:
            run(
                checkpoint,
                arm,
                "flat",
                everyone,
                queries[name, half],
                formulas[half],
                blank(everyone, half),
            )
            if (checkpoint, arm, "prefix") not in done:
                run(
                    checkpoint,
                    arm,
                    "prefix",
                    everyone,
                    queries[name, half],
                    values["top"][:, None].repeat(half, 1),
                    prefixes(name),
                )
    loaded.clear()
    torch.cuda.empty_cache()
    samples = pl.concat(frames)
    samples.write_parquet(path)
    if retrieved:
        (output / "scaffolds.json").write_text(
            json.dumps(
                {
                    name: {
                        c["mid"]: found
                        for c, found in zip(cohort, scaffolds, strict=True)
                    }
                    for name, scaffolds in retrieved.items()
                }
            )
        )
    return samples


def ranked_crv2(
    draws: pl.DataFrame,
    cohort: list[dict],
    ranker: Path,
    experiment: Path,
    device: torch.device,
) -> dict:
    def first_hit(flags: list[bool]) -> float:
        return next((1 / place for place, hit in enumerate(flags, 1) if hit), 0.0)

    def open_molecule(name: str, smiles: list[str]) -> Molecule:
        cleavages = [cleavage_of(text) for text in smiles]
        members: dict[tuple, list[int]] = {}
        for seat, found in enumerate(cleavages):
            if found is not None:
                members.setdefault(heavy_signature(found.graph), []).append(seat)
        return Molecule(
            name,
            ";".join(smiles),
            [
                Candidate(text, None, 0.0, False, False, False, False, False)
                for text in smiles
            ],
            0,
            0.0,
            0.0,
            [seats for seats in members.values() if len(seats) >= 2],
            cleavages,
        )

    tags = {c["mid"]: c["tag"] for c in cohort}
    source = {mid: mid.split("::", 1)[1] for mid in tags}
    model = load_model(ranker, experiment, device)
    spectra = {}
    for bench_name in ("bench-main", "bench-ead-confirm"):
        spectra |= molecule_spectra(TEAM / bench_name / "test.parquet")
    fold0 = [source[mid] for mid, tag in tags.items() if tag not in BENCH]
    spectra |= molecule_spectra(VALIDATION_ROOT / "test.parquet", fold0)
    exact = draws.group_by("arm", "mid").agg(pl.col("truth").any())
    exact = {(arm, mid): hit for arm, mid, hit in exact.iter_rows()}
    ordered = draws.sort(["count", "first"], descending=[True, False])
    lists = {
        key: part.head(MAX_GUESSES)
        for key, part in ordered.partition_by(
            ["arm", "mid"], as_dict=True, maintain_order=True
        ).items()
    }
    opened = {
        key: open_molecule("|".join(key), part["smiles"].to_list())
        for key, part in lists.items()
    }
    own = {
        m.mid: spectra[source[key[1]]]
        for key, m in opened.items()
        if source[key[1]] in spectra
    }
    logits = score_groups(model, list(opened.values()), own, device)
    report = {}
    for arm in sorted({arm for arm, _ in lists}):
        scopes: dict[str, list[dict]] = {}
        for mid, tag in tags.items():
            part = lists.get((arm, mid))
            flags = [] if part is None else part["truth"].to_list()
            order = [] if part is None else rerank(opened[(arm, mid)], logits, S117)[0]
            after = first_hit([flags[seat] for seat in order])
            row = {
                "exact": bool(exact.get((arm, mid), False)),
                "mrr25_draw_count": first_hit(flags),
                "mrr25_crv2": after,
                **{f"crv2_top{seat}": after >= 1 / seat for seat in TOP_SEATS},
            }
            for scope in (tag, *(["bench"] if tag in BENCH else []), "all"):
                scopes.setdefault(scope, []).append(row)
        report[arm] = {
            scope: {
                "molecules": len(rows),
                "exact_hits": sum(r["exact"] for r in rows),
                **{
                    f"crv2_top{seat}_hits": sum(r[f"crv2_top{seat}"] for r in rows)
                    for seat in TOP_SEATS
                },
                "mrr25_draw_count": round(
                    float(np.mean([r["mrr25_draw_count"] for r in rows])), 4
                ),
                "mrr25_crv2": round(float(np.mean([r["mrr25_crv2"] for r in rows])), 4),
            }
            for scope, rows in scopes.items()
        }
    return report


def apply_bench(
    cohort: list[dict], values: dict, bench: Path, arm: str, static_mix: float
) -> dict:
    saved = np.load(bench)
    if [c["mid"] for c in cohort] != list(saved["mids"]):
        raise ValueError("bench133.npz rows differ from the MSGPT cohort")
    if static_mix > 0.0:
        if arm != "oof_refiner":
            raise ValueError("--static-mix > 0 requires --arm oof_refiner")
        oof = np.clip(saved["arm_oof_refiner"].astype(np.float32), 1e-6, 1.0 - 1e-6)
        base = np.clip(saved["arm_base"].astype(np.float32), 1e-6, 1.0 - 1e-6)
        blend = (1.0 - static_mix) * np.log(oof / (1.0 - oof)) + static_mix * np.log(
            base / (1.0 - base)
        )
        fp = (1.0 / (1.0 + np.exp(-blend))).astype(np.float32)
    else:
        fp = saved[f"arm_{arm}"].astype(np.float32)
    values = dict(values)
    values["fold0"] = values["mean"] = fp
    return values


def inputs(folder: Path, device: torch.device) -> tuple[list[dict], dict]:
    path = folder / "cohort.json"
    if path.exists():
        cohort = json.loads(path.read_text())
        for item in cohort:
            item["formula"] = np.array(item["formula"], dtype=np.int16)
        return cohort, dict(np.load(folder / "encoded.npz"))
    cohort, spectra = load_cohort()
    if len(cohort) != COHORT_SIZE:
        raise ValueError(f"cohort has {len(cohort)} molecules, not {COHORT_SIZE}")
    excluded = {c["key"] for c in cohort} | {c["ik14"] for c in cohort}
    values = encoded(folder, cohort, spectra, excluded, device)
    truth = values["truth"].astype(np.float32)
    graph = json.loads((GRAPH / "results.json").read_text())
    gaps = []
    for name in ("fold0", "mean"):
        cosine = (
            (values[name] * truth).sum(1)
            / np.linalg.norm(values[name], axis=1)
            / np.linalg.norm(truth, axis=1)
        )
        for item, read, value in zip(cohort, graph["molecules"], cosine, strict=True):
            if item["mid"] != read["mid"]:
                raise ValueError("the cohort is not the graph decoder's")
            item[f"cosine_{name}"] = float(value)
            gaps.append(abs(value - read[f"cosine_{name}"]))
    print(
        f"bank spectra masked {values['masked'].tolist()} "
        f"largest cosine gap to the graph decoder's read {max(gaps):.4f} "
        f"expected bits / true bits fold0 {values['fold0'].sum() / truth.sum():.3f} "
        f"mean {values['mean'].sum() / truth.sum():.3f}",
        flush=True,
    )
    if max(gaps) > 5e-3:
        raise ValueError("the encoding does not reproduce the graph decoder's read")
    for item, units in zip(cohort, trained_units(cohort), strict=True):
        item["trained_units"] = units
    path.write_text(
        json.dumps([c | {"formula": c["formula"].tolist()} for c in cohort], indent=1)
    )
    return cohort, values


class EvalMsGpt(CLISettings):
    model_config = describe(
        "Does the stock MS-GPT SAFE decoder find the 133 bank-masked zero-leak natural products? Same "
        "cohort, bank masking, reference index, formula draws and hit rule as the graph decoder's "
        "eval_decoder_inpaint.py. Arms: 64 flat draws on the fold-0 and on the five-unit mean fingerprint, "
        "32 flat plus 32 scaffold-prefix draws (top-4 retrieved Murcko scaffolds with random open "
        "attachment points), a true-fingerprint true-formula oracle, and the two adapter checkpoints on "
        "the 59 bench molecules. Encoding, sampling and scoring are cached stages; only the first two "
        "use the GPU"
    )
    output: Path = Field(
        default=Path("outputs/experiments/msgpt-np/phase1-stock"),
        description="Folder for samples.parquet, results.json and draws.parquet",
    )
    inputs: Path = Field(
        default=Path("outputs/experiments/msgpt-np/phase1-stock"),
        description="Folder of cohort.json and encoded.npz, built when absent",
    )
    adapted: Path | None = Field(
        default=None,
        description="msgpt.pt of train_msgpt_np.py: replaces the stock arms with soft predicted bits "
        "and scaffold prefixes with every free site open",
    )
    stock_only: bool = Field(
        default=False,
        description="When --adapted is omitted, evaluate only stock ms_gpt_mlm.pt",
    )
    bench: Path | None = Field(
        default=None,
        description="Optional bench133.npz to swap fold0/mean fingerprints to an FP-Max arm",
    )
    arm: str = Field(default="oof_refiner", description="Arm of bench133.npz")
    static_mix: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional logit blend weight on arm_base vs arm_oof_refiner",
    )
    rank_crv2: bool = Field(
        default=False,
        description="Also rank draws.parquet with CleavageRanker v2 and write crv2.json",
    )
    ranker: Path = Field(
        default=RANKER, description="Packaged cleavage-ranker.pt for --rank-crv2"
    )
    experiment: Path = Field(
        default=EXPERIMENT, description="Experiment config for --rank-crv2"
    )
    reference: Path = Field(
        default=Path("outputs/experiments/decoder-inpaint/reference"),
        description="Folder of the masked reference index",
    )

    def cli_cmd(self) -> None:
        RDLogger.DisableLog("rdApp.*")
        started = time.perf_counter()
        print(f"code {enveda_casmi.__file__}", flush=True)
        device = torch.device("cuda")
        cohort, values = inputs(self.inputs, device)
        if self.bench is not None:
            values = apply_bench(cohort, values, self.bench, self.arm, self.static_mix)
        excluded = {c["key"] for c in cohort} | {c["ik14"] for c in cohort}
        index = reference_index(self.reference, excluded, 2)
        print(f"encoded at {time.perf_counter() - started:.0f}s", flush=True)
        samples = generate(
            self.output, cohort, values, index, device, self.adapted, self.stock_only
        )
        print(f"sampled at {time.perf_counter() - started:.0f}s", flush=True)
        results = {
            "code": enveda_casmi.__file__,
            "adapted": None if self.adapted is None else str(self.adapted),
            "bank_spectra_masked": values["masked"].tolist(),
            "molecules": [
                {
                    name: c[name]
                    for name in (
                        "mid",
                        "tag",
                        "heavy",
                        "trained_units",
                        "cosine_fold0",
                        "cosine_mean",
                    )
                }
                for c in cohort
            ],
            "arms": {},
        }
        places = {c["mid"]: i for i, c in enumerate(cohort)}
        draws = []
        for (checkpoint, arm), part in samples.group_by(
            ["checkpoint", "arm"], maintain_order=True
        ):
            drawn = [[] for _ in cohort]
            for mid, written in part.select(["mid", "safe"]).iter_rows():
                drawn[places[mid]].append(written)
            kept = (
                [i for i, texts in enumerate(drawn) if texts]
                if checkpoint in ADAPTERS
                else list(range(len(cohort)))
            )
            rows, unique = score([cohort[i] for i in kept], [drawn[i] for i in kept])
            name = f"{checkpoint}/{arm}"
            results["arms"][name] = {"summary": summary(rows), "rows": rows}
            draws.extend({"arm": name, **entry} for entry in unique)
            for tag, found in results["arms"][name]["summary"].items():
                print(
                    f"{name:32s} {tag:15s} n={found['molecules']:3d} "
                    f"hit {found['hits']:3d} {found['hit']:.3f} "
                    f"scaffold {found['scaffold_hit']:.3f} "
                    f"tanimoto {found['median_tanimoto']:.3f} "
                    f"parsed {found['parsed']:.2f} valid {found['valid']:.2f} "
                    f"formula {found['true_formula']:.2f} "
                    f"7+ {found['rings7']:.2f} bridged {found['bridged']:.2f}",
                    flush=True,
                )
        (self.output / "results.json").write_text(json.dumps(results, indent=1))
        draws_df = pl.DataFrame(draws)
        draws_df.write_parquet(self.output / "draws.parquet")
        if self.rank_crv2:
            report = ranked_crv2(draws_df, cohort, self.ranker, self.experiment, device)
            for arm, scopes in report.items():
                for scope in (*COHORTS, "bench", "all"):
                    if scope in scopes:
                        print(
                            f"crv2 {arm:24s} {scope:15s} {json.dumps(scopes[scope])}",
                            flush=True,
                        )
            (self.output / "crv2.json").write_text(
                json.dumps(
                    {
                        "adapted": None if self.adapted is None else str(self.adapted),
                        "bench": None if self.bench is None else str(self.bench),
                        "arm": self.arm if self.bench is not None else None,
                        "static_mix": self.static_mix if self.bench is not None else None,
                        "ranker": str(self.ranker),
                        "arms": report,
                    },
                    indent=1,
                )
            )
        print(
            f"done in {time.perf_counter() - started:.0f}s -> {self.output}", flush=True
        )


if __name__ == "__main__":
    CliApp.run(EvalMsGpt)
