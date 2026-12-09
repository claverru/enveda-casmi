import json
import multiprocessing as mp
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
    BOND_CLASSES,
    ELEMENT_IDS,
    canonical_molecule,
    formula_counts,
    molecule_from_graph,
    molecule_key,
    morgan_generator,
    packed_fingerprint,
)
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.queries import CHECKPOINT, joint_config
from enveda_casmi.data.dataset import (
    MAX_SPECTRA,
    batch_to,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_arrays, spectrum_features
from enveda_casmi.inference.constraints import solve_bonds
from enveda_casmi.inference.generation import atom_tensors, denoise_bonds, sample_chunks
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.modeling.bits import TOP_BITS
from enveda_casmi.modular.fingerprints import (
    blended_mist_fingerprints,
    group_spectra,
    mist_fragments,
)
from enveda_casmi.modular.formulas import FORMULA_TOP
from enveda_casmi.modular.joint import FragmentStates, JointModel, load_memory
from enveda_casmi.training.pretraining import DECODER_PREFIXES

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
COHORTS = ("out86_tz", "in86_tz_np", "f0_np_ex_clean", "f0_large_np")
COHORT_SIZE = 133
REFERENCE_COCONUT = 250_000
ANALOGUES = 400
SCAFFOLDS = 4
RELEASE_STEP = 10
SEED = 42
DRAWS = 64
MAX_HEAVY = 75
MIST_BATCH = 256
ENCODE_BATCH = 16


def allowed(molecule: Chem.Mol) -> bool:
    if molecule.GetNumHeavyAtoms() > MAX_HEAVY or len(Chem.GetMolFrags(molecule)) != 1:
        return False
    return not any(
        a.GetSymbol() not in ELEMENT_IDS
        or a.GetFormalCharge()
        or a.GetNumRadicalElectrons()
        or a.GetIsotope()
        for a in molecule.GetAtoms()
    )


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


def scaffold_graph(smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
    scaffold = Chem.MolFromSmiles(smiles)
    if scaffold is None or scaffold.GetNumHeavyAtoms() < 3:
        return None
    try:
        Chem.Kekulize(scaffold, clearAromaticFlags=True)
    except (RuntimeError, ValueError):
        return None
    size = scaffold.GetNumAtoms()
    atoms = np.array(
        [ELEMENT_IDS[a.GetSymbol()] for a in scaffold.GetAtoms()], dtype=np.int64
    )
    bonds = np.zeros((size, size), dtype=np.int64)
    for bond in scaffold.GetBonds():
        kind = BOND_CLASSES.get(bond.GetBondType())
        if kind is None:
            return None
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bonds[first, second] = bonds[second, first] = kind
    return atoms, bonds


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
            if molecule is None or not allowed(molecule):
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
        if molecule is None or not allowed(molecule):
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
    probabilities, has_mist = blended_mist_fingerprints(
        joint.fingerprint, grouped_spectra, lists, torch.cat(bits), MIST_BATCH, device
    )
    fragments = None
    if joint.fragments is not None and has_mist.any():
        fragments = FragmentStates(
            *mist_fragments(
                joint.fingerprint, grouped_spectra, lists, MIST_BATCH, device
            )
        )
    return {
        "joint": joint,
        "config": config,
        "lists": lists,
        "probabilities": probabilities.float(),
        "fragments": fragments,
        "masked": masked,
    }


@torch.inference_mode()
def denoise_inpaint(
    model,
    condition,
    atoms: torch.Tensor,
    mask: torch.Tensor,
    formulas: torch.Tensor,
    scaffold: torch.Tensor,
    locked: torch.Tensor,
    release: int,
) -> torch.Tensor:
    diffusion = model.diffusion
    bonds = torch.where(locked, scaffold, diffusion.prior(mask))
    hydrogens = diffusion.prior_hydrogens(atoms, mask)
    one_hot = torch.nn.functional.one_hot(scaffold, 4).float()
    for step in range(diffusion.steps, 0, -1):
        held = step >= release
        if held:
            bonds = torch.where(locked, scaffold, bonds)
        time_ = torch.full((len(atoms),), step / diffusion.steps, device=atoms.device)
        logits, hydrogen_logits = model.denoiser(
            atoms, bonds, hydrogens, time_, formulas, condition, mask
        )
        clean = logits.float().softmax(-1)
        if held:
            clean = torch.where(locked.unsqueeze(-1), one_hot, clean)
        if step > 1:
            bonds, hydrogens = diffusion.step_previous(
                bonds, clean, hydrogens, hydrogen_logits, atoms, step, mask
            )
    return solve_bonds(clean, hydrogen_logits, atoms, mask, formulas[:, 0].long())


def flat_draws(
    unit: dict, tokens, cohort: list[dict], samples: int, device: torch.device
) -> list[list[tuple]]:
    torch.manual_seed(SEED)
    random = np.random.default_rng(SEED)
    model = unit["joint"].model
    formulas, owners = [], []
    for index, found in enumerate(unit["lists"]):
        if len(found.formulas):
            formulas.append(found.draw(samples, random))
            owners.append(np.full(samples, index, dtype=np.int64))
    formulas, owners = np.concatenate(formulas), np.concatenate(owners)
    sizes = formulas[:, 1:].sum(axis=1)
    order = np.argsort(sizes, kind="stable")
    drawn = [[] for _ in cohort]
    chunks = sample_chunks(sizes[order], unit["config"].generation.sample_batch)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for chunk in tqdm(chunks, desc="flat draws"):
            rows = order[chunk]
            atoms, mask, tensors = atom_tensors(formulas[rows], device)
            owned = torch.from_numpy(owners[rows]).to(device)
            bonds = denoise_bonds(
                model,
                model.denoiser.prepare(tokens.select(owned)),
                atoms,
                mask,
                tensors,
                model.diffusion.prior(mask),
                model.diffusion.prior_hydrogens(atoms, mask),
                model.diffusion.steps,
            )
            atoms, bonds = atoms.cpu().numpy(), bonds.to(torch.uint8).cpu().numpy()
            for row, size in enumerate(mask.sum(dim=1).cpu().numpy()):
                drawn[int(owners[rows[row]])].append(
                    (atoms[row, :size], bonds[row, :size, :size])
                )
    return drawn


def inpaint_draws(
    unit: dict,
    tokens,
    cohort: list[dict],
    scaffolds: list[list[str]],
    samples: int,
    device: torch.device,
) -> tuple[list[list[tuple]], list[int]]:
    torch.manual_seed(SEED)
    model = unit["joint"].model
    each = samples // SCAFFOLDS
    drawn, used = [[] for _ in cohort], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for index in tqdm(range(len(cohort)), desc="inpainting draws"):
            found = unit["lists"][index].formulas
            formula = (
                found[0].astype(np.int64)
                if len(found)
                else cohort[index]["formula"].astype(np.int64)
            )
            heavy = formula[1:]
            size = int(heavy.sum())
            free = np.repeat(np.arange(len(heavy)), heavy)
            atoms = np.tile(free, (samples, 1))
            scaffold = np.zeros((samples, size, size), dtype=np.int64)
            locked = np.zeros((samples, size, size), dtype=bool)
            count = 0
            for text in scaffolds[index]:
                graph = scaffold_graph(text)
                if graph is None:
                    continue
                rest = heavy - np.bincount(graph[0], minlength=len(heavy))
                if (rest < 0).any():
                    continue
                rows = slice(count * each, (count + 1) * each)
                width = len(graph[0])
                atoms[rows] = np.concatenate(
                    [graph[0], np.repeat(np.arange(len(rest)), rest)]
                )
                scaffold[rows, :width, :width] = graph[1]
                locked[rows, :width, :width] = True
                count += 1
            used.append(count)
            atoms = torch.from_numpy(atoms).to(device)
            owned = torch.full((samples,), index, dtype=torch.int64, device=device)
            bonds = denoise_inpaint(
                model,
                model.denoiser.prepare(tokens.select(owned)),
                atoms,
                torch.ones_like(atoms, dtype=torch.bool),
                torch.from_numpy(np.tile(formula.astype(np.float32), (samples, 1))).to(
                    device
                ),
                torch.from_numpy(scaffold).to(device),
                torch.from_numpy(locked).to(device),
                RELEASE_STEP,
            )
            atoms, bonds = atoms.cpu().numpy(), bonds.to(torch.uint8).cpu().numpy()
            drawn[index] = [(atoms[row], bonds[row]) for row in range(samples)]
    return drawn, used


def score(cohort: list[dict], drawn: list[list[tuple]]) -> tuple[list[dict], list]:
    generator = morgan_generator(2, 2048)
    rows, unique = [], []
    for item, samples in zip(cohort, drawn, strict=True):
        truth = Chem.MolFromSmiles(item["smiles"])
        truth_bits = generator.GetFingerprint(truth)
        truth_scaffold = any_scaffold(truth)
        seen: dict[str, dict] = {}
        valid = rings7 = rings8 = bridged = 0
        best, scaffold_hit = 0.0, False
        for place, (atoms, bonds) in enumerate(samples):
            molecule = molecule_from_graph(atoms, bonds)
            if molecule is None or implausible(molecule):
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
                continue
            similarity = DataStructs.TanimotoSimilarity(
                truth_bits, generator.GetFingerprint(molecule)
            )
            best = max(best, similarity)
            scaffold_hit |= bool(truth_scaffold) and any_scaffold(molecule) == (
                truth_scaffold
            )
            hit = False
            if (formula_counts(molecule) == item["formula"]).all():
                hit = Chem.MolToInchiKey(molecule)[:14] in (item["key"], item["ik14"])
                if not hit and similarity >= 0.40:
                    canonical = canonical_molecule(Chem.MolToSmiles(molecule))
                    hit = (
                        canonical is not None and molecule_key(canonical) == item["key"]
                    )
            seen[text] = {"count": 1, "first": place, "truth": hit}
        rows.append(
            {
                "mid": item["mid"],
                "tag": item["tag"],
                "heavy": item["heavy"],
                "hit": any(entry["truth"] for entry in seen.values()),
                "scaffold_hit": scaffold_hit,
                "best_tanimoto": best,
                "valid": valid / max(len(samples), 1),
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
    for tag in (*COHORTS, "all"):
        part = [row for row in rows if tag in ("all", row["tag"])]
        out[tag] = {
            "molecules": len(part),
            "hits": sum(row["hit"] for row in part),
            "hit": float(np.mean([row["hit"] for row in part])),
            "scaffold_hit": float(np.mean([row["scaffold_hit"] for row in part])),
            "median_tanimoto": float(np.median([row["best_tanimoto"] for row in part])),
            "valid": float(np.mean([row["valid"] for row in part])),
            "rings7": float(np.mean([row["rings7"] for row in part])),
            "rings8_11": float(np.mean([row["rings8_11"] for row in part])),
            "bridged": float(np.mean([row["bridged"] for row in part])),
        }
    return out


class EvalDecoderInpaint(CLISettings):
    model_config = describe(
        "Does the graph decoder find the 133 bank-masked zero-leak natural products? Three arms on the "
        "fold-0 decoder: 64 flat draws on the fold-0 fingerprint, 64 flat draws on the five-unit mean "
        "fingerprint, and 32 flat plus 32 retrieved-scaffold inpainting draws (release step 10, top-4 "
        "formula-compatible Murcko scaffolds) on the mean fingerprint. Reports exact, scaffold, Tanimoto "
        "and ring rates by cohort and writes each arm's distinct draws"
    )
    output: Path = Field(description="Folder for results.json and draws.parquet")
    decoder: Path | None = Field(
        default=None,
        description="Decoder weights (decoder.pt of a pretraining run) loaded over the fold-0 decoder",
    )
    fragments: bool = Field(
        default=True,
        description="Condition on the MIST fragment tokens as the joint does",
    )
    reference: Path = Field(
        default=Path("outputs/experiments/decoder-inpaint/reference"),
        description="Folder of the masked reference index, built when absent",
    )
    workers: int = Field(
        default=8, le=8, description="Processes for the reference index"
    )

    def cli_cmd(self) -> None:
        RDLogger.DisableLog("rdApp.*")
        started = time.perf_counter()
        print(f"code {enveda_casmi.__file__} top bits {TOP_BITS}", flush=True)
        cohort, spectra = load_cohort()
        if len(cohort) != COHORT_SIZE:
            raise ValueError(f"cohort has {len(cohort)} molecules, not {COHORT_SIZE}")
        excluded = {c["key"] for c in cohort} | {c["ik14"] for c in cohort}
        trained = trained_units(cohort)
        index = reference_index(self.reference, excluded, self.workers)
        device = torch.device("cuda")
        first = encode(UNITS[0], cohort, spectra, excluded, device)
        model = first["joint"].model
        if self.decoder is not None:
            state = torch.load(self.decoder, map_location="cpu", weights_only=True)
            wanted = {
                name for name in model.state_dict() if name.startswith(DECODER_PREFIXES)
            }
            if set(state) != wanted:
                raise ValueError("decoder weights do not match the decoder's keys")
            model.load_state_dict(state, strict=False)
        mean = first["probabilities"].clone()
        masked = [first["masked"]]
        for folder in UNITS[1:]:
            unit = encode(folder, cohort, spectra, excluded, device)
            mean += unit["probabilities"]
            masked.append(unit["masked"])
            del unit
            torch.cuda.empty_cache()
        mean /= len(UNITS)
        print(f"bank spectra masked per unit {masked}", flush=True)
        generator_bits = first["config"].fingerprint
        truth = torch.from_numpy(
            np.stack(
                [
                    np.unpackbits(
                        packed_fingerprint(
                            Chem.MolFromSmiles(c["smiles"]), generator_bits
                        )
                    )[: generator_bits.bits]
                    for c in cohort
                ]
            )
        ).to(device, torch.float32)
        cosine = {
            name: torch.nn.functional.cosine_similarity(values, truth).cpu().numpy()
            for name, values in (("fold0", first["probabilities"]), ("mean", mean))
        }
        fragments = first["fragments"] if self.fragments else None

        def tokens(probabilities: torch.Tensor):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                return first["joint"].tokens(probabilities, fragments)

        formulas = [
            found.formulas[0].astype(np.int16) if len(found.formulas) else c["formula"]
            for found, c in zip(first["lists"], cohort, strict=True)
        ]
        scaffolds = retrieved_scaffolds(mean, index, formulas)
        own, averaged = tokens(first["probabilities"]), tokens(mean)
        arms, draws = {}, []
        flat = flat_draws(first, own, cohort, DRAWS, device)
        arms["flat-fold0"] = flat
        arms["flat-5fold"] = flat_draws(first, averaged, cohort, DRAWS, device)
        half = flat_draws(first, averaged, cohort, DRAWS // 2, device)
        inpainted, used = inpaint_draws(
            first, averaged, cohort, scaffolds, DRAWS // 2, device
        )
        arms["mixed-5fold"] = [a + b for a, b in zip(half, inpainted, strict=True)]
        results = {
            "code": enveda_casmi.__file__,
            "top_bits": TOP_BITS,
            "decoder": None if self.decoder is None else str(self.decoder),
            "fragments": self.fragments,
            "bank_spectra_masked": masked,
            "molecules": [
                {
                    "mid": c["mid"],
                    "tag": c["tag"],
                    "heavy": c["heavy"],
                    "trained_units": units,
                    "cosine_fold0": float(cosine["fold0"][i]),
                    "cosine_mean": float(cosine["mean"][i]),
                    "scaffolds_used": used[i],
                    "true_scaffold_retrieved": bool(c["scaffold"])
                    and c["scaffold"] in scaffolds[i],
                }
                for i, (c, units) in enumerate(zip(cohort, trained, strict=True))
            ],
            "arms": {},
        }
        for name, drawn in arms.items():
            rows, unique = score(cohort, drawn)
            results["arms"][name] = {"summary": summary(rows), "rows": rows}
            draws.extend({"arm": name, **entry} for entry in unique)
            for tag, values in results["arms"][name]["summary"].items():
                print(
                    f"{name:12s} {tag:15s} n={values['molecules']:3d} "
                    f"hit {values['hits']:3d} {values['hit']:.3f} "
                    f"scaffold {values['scaffold_hit']:.3f} "
                    f"tanimoto {values['median_tanimoto']:.3f} "
                    f"7+ {values['rings7']:.2f} 8-11 {values['rings8_11']:.2f} "
                    f"bridged {values['bridged']:.2f}",
                    flush=True,
                )
        for tag in COHORTS:
            part = [m for m in results["molecules"] if m["tag"] == tag]
            print(
                f"{tag:15s} cosine fold0 {np.mean([m['cosine_fold0'] for m in part]):.3f} "
                f"mean {np.mean([m['cosine_mean'] for m in part]):.3f} "
                f"trained by units 1-4 {sum(len(set(m['trained_units']) - {0}) > 0 for m in part)}/{len(part)} "
                f"true scaffold in top {SCAFFOLDS} {sum(m['true_scaffold_retrieved'] for m in part)}/{len(part)}",
                flush=True,
            )
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "results.json").write_text(json.dumps(results, indent=1))
        pl.DataFrame(draws).write_parquet(self.output / "draws.parquet")
        print(
            f"done in {time.perf_counter() - started:.0f}s -> {self.output}", flush=True
        )


if __name__ == "__main__":
    CliApp.run(EvalDecoderInpaint)
