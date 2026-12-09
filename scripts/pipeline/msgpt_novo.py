import gc
import json
import os
import time
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from enveda_casmi.chemistry import canonical_molecule, formula_counts, molecule_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.queries import CHECKPOINT, joint_config
from enveda_casmi.data.dataset import (
    MAX_SPECTRA,
    batch_to,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_arrays, spectrum_features
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.kaggle import discover_data_root
from enveda_casmi.modeling import msgpt
from enveda_casmi.modular.fingerprints import blended_mist_fingerprints, group_spectra
from enveda_casmi.modular.formulas import FORMULA_TOP
from enveda_casmi.modular.joint import JointModel, load_memory

MOLECULE_BATCH = 16
MIST_BATCH = 512
SAMPLE_BATCH = 256
UNKNOWN_STRUCTURE = -2
SEED = 42
COLUMNS = ["group", "molecule_id", "novo_smiles", "novo_counts", "samples"]


class MsGptNovoCLI(CLISettings):
    model_config = describe(
        "MS-GPT de novo draws pooled into a joint_novo share: the unit's encoder and "
        "MIST give the same blended fingerprint and formula lists as joint_novo, MS-GPT "
        "samples flat soft-fingerprint queries with one formula drawn per sample, valid "
        "structures are deduplicated by molecule key and their counts added to the "
        "share's, the pooled list is ordered by count then first appearance, and "
        "samples grows by the draws made; molecules without a formula list keep "
        "their row"
    )

    joint: Path = Field(description="Unit folder of scripts.pipeline.export_joint")
    msgpt: Path = Field(description="Folder with msgpt.pt and msgpt_tokenizer.json")
    merge_into: Path = Field(description="joint_novo share to pool into, rewritten")
    samples: int = Field(default=64, description="MS-GPT samples per molecule")
    data_root: Path | None = Field(
        default=None,
        description="Directory of test.parquet; defaults to the Kaggle input mount",
    )
    device: str = Field(default="cuda", description="Torch device")
    part: int = Field(default=0, description="Share of the molecules (index)")
    parts: int = Field(default=1, description="Number of shares (one per GPU)")
    precision: Literal["auto", "fp16", "bf16"] = Field(
        default="auto",
        description="MS-GPT autocast dtype; auto is fp16 below compute capability 8",
    )

    def cli_cmd(self) -> None:
        run(self)


def encode(cli: MsGptNovoCLI, device: torch.device, groups: pl.DataFrame, spectra):
    config = joint_config(cli.joint)
    fingerprint = config.fingerprint
    if (fingerprint.radius, fingerprint.bits) != (2, msgpt.FINGERPRINT_BITS):
        raise ValueError("the joint's fingerprint is not MS-GPT's Morgan r=2 4096")
    joint = JointModel.load(cli.joint / CHECKPOINT, config, False)
    joint.model.denoiser = None
    joint.to(device).eval()
    load_memory(joint, cli.joint, cli.joint / CHECKPOINT, device)
    arrays = spectrum_arrays(spectra, config.spectra)
    lists, bits = [], []
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
        for part in groups.iter_slices(MOLECULE_BATCH):
            positions = part["position"].to_list()
            indices = np.concatenate(positions)
            raw = spectrum_tensors(arrays, indices, indices)
            filtered_counts = (raw["mzs"] > 0).sum(dim=1).numpy()
            batch = batch_to(raw, device)
            owners = np.repeat(
                np.arange(len(positions)), [len(item) for item in positions]
            )
            batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
            batch |= token_layout(filtered_counts, owners, len(positions))
            batch["spectrum_structures"] = torch.full(
                (len(indices),), UNKNOWN_STRUCTURE, device=device
            )
            outputs = joint.formula(batch)
            masses = torch.tensor(
                part["neutral_mass"].to_numpy(), dtype=torch.float64, device=device
            )
            lists.extend(outputs.formula.lists(masses, outputs.votes, FORMULA_TOP))
            bits.append(outputs.bits.float())
    probabilities, _ = blended_mist_fingerprints(
        joint.fingerprint,
        group_spectra(arrays, groups["position"]),
        lists,
        torch.cat(bits),
        MIST_BATCH,
        device,
    )
    probabilities = probabilities.float().cpu().numpy()
    del joint
    gc.collect()
    torch.cuda.empty_cache()
    return lists, probabilities, config.generation.mass_tolerance_ppm


def draw(model, tokenizer, fingerprints, formulas, device, dtype) -> list[str]:
    torch.manual_seed(SEED)
    heavy = formulas.sum(axis=1) - formulas[:, msgpt.ELEMENTS.index("H")]
    order = np.argsort(heavy, kind="stable")
    texts = [""] * len(formulas)
    nonfinite = 0
    with torch.inference_mode(), torch.autocast(device.type, dtype=dtype):
        for start in range(0, len(order), SAMPLE_BATCH):
            rows = order[start : start + SAMPLE_BATCH]
            bits, values, mask = msgpt.active_bits(
                torch.from_numpy(fingerprints[rows]).to(device)
            )
            tokens = model.generate(
                bits,
                values,
                mask,
                torch.from_numpy(formulas[rows]).to(device),
                torch.full((len(rows), 1), tokenizer.start, device=device),
                tokenizer.end,
            )
            nonfinite += int(model.nonfinite)
            for row, sequence in zip(rows, tokens.cpu().tolist(), strict=True):
                texts[row] = tokenizer.decode(sequence[1:])
    if nonfinite:
        raise FloatingPointError(f"{nonfinite} non-finite MS-GPT logits under {dtype}")
    return texts


def key_of(smiles: str, cache: dict) -> str | None:
    if smiles not in cache:
        canonical = canonical_molecule(smiles)
        cache[smiles] = None if canonical is None else molecule_key(canonical)
    return cache[smiles]


def structure(text: str, cache: dict) -> tuple[str, str, Chem.Mol] | None:
    molecule = msgpt.safe_molecule(text)
    if molecule is None or not msgpt.allowed(molecule) or implausible(molecule):
        return None
    smiles = Chem.MolToSmiles(molecule)
    key = key_of(smiles, cache)
    return None if key is None else (key, smiles, molecule)


def fits(molecule: Chem.Mol, formulas: set, mass: float, tolerance: float) -> bool:
    if tuple(formula_counts(molecule).tolist()) in formulas:
        return True
    return abs(Descriptors.ExactMolWt(molecule) - mass) <= mass * tolerance * 1e-6


def pooled(existing: dict, found: list[tuple[str, str]], cache: dict):
    entries = {}
    for smiles, count in zip(existing["novo_smiles"], existing["novo_counts"]):
        key = key_of(smiles, cache) or f"raw:{smiles}"
        if key in entries:
            entries[key][1] += count
        else:
            entries[key] = [smiles, count, len(entries)]
    added = 0
    for key, smiles in found:
        if key in entries:
            entries[key][1] += 1
        else:
            entries[key] = [smiles, 1, len(entries)]
            added += 1
    ordered = sorted(entries.values(), key=lambda entry: (-entry[1], entry[2]))
    return [entry[0] for entry in ordered], [entry[1] for entry in ordered], added


def run(cli: MsGptNovoCLI) -> None:
    RDLogger.DisableLog("rdApp.*")
    device = torch.device(cli.device if torch.cuda.is_available() else "cpu")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(cli.precision)
    if dtype is None:
        dtype = (
            torch.float16
            if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8
            else torch.bfloat16
        )
    timings, report, started = {}, {"precision": str(dtype)}, time.perf_counter()
    existing = pl.read_parquet(cli.merge_into)
    if existing.columns != COLUMNS:
        raise ValueError(f"{cli.merge_into} columns {existing.columns}")
    data_root = cli.data_root or discover_data_root()
    spectra = spectrum_features(
        pl.read_parquet(
            data_root / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
        )
    )
    groups = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position").head(MAX_SPECTRA), pl.col("neutral_mass").median())
        .with_row_index("group")
        .filter(pl.col("group") % cli.parts == cli.part)
    )
    if groups["molecule_id"].to_list() != existing["molecule_id"].to_list():
        raise ValueError(f"{cli.merge_into} molecules differ from share {cli.part}")
    if not groups.height:
        print(json.dumps(report | {"molecules": 0}), flush=True)
        return
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    lists, probabilities, tolerance = encode(cli, device, groups, spectra)
    timings["encode"] = time.perf_counter() - started
    if device.type == "cuda":
        report["encode_vram_gib"] = round(
            torch.cuda.max_memory_allocated(device) / 2**30, 2
        )
        report["held_after_encode_gib"] = round(
            torch.cuda.memory_allocated(device) / 2**30, 2
        )
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    tokenizer = msgpt.Tokenizer(cli.msgpt / "msgpt_tokenizer.json")
    model = msgpt.MsGpt.from_checkpoint(cli.msgpt / "msgpt.pt", tokenizer.size)
    model = model.to(device).eval()
    listed = np.array([len(found.formulas) > 0 for found in lists])
    random = np.random.default_rng(SEED)
    formulas = np.concatenate(
        [found.draw(cli.samples, random) for found in lists if len(found.formulas)]
        or [np.zeros((0, len(msgpt.ELEMENTS)), dtype=np.int64)]
    )
    queries = msgpt.soft_queries(probabilities[listed], cli.samples)
    timings["load_msgpt"] = time.perf_counter() - started
    started = time.perf_counter()
    texts = (
        draw(
            model,
            tokenizer,
            queries.reshape(-1, queries.shape[2]),
            msgpt.formula_vectors(formulas),
            device,
            dtype,
        )
        if len(formulas)
        else []
    )
    timings["sample"] = time.perf_counter() - started
    started = time.perf_counter()
    cache, rows, valid, fitting, added = {}, [], 0, 0, 0
    drawn = iter(range(0, len(texts), cli.samples))
    for row, has, found_formulas, mass in zip(
        existing.iter_rows(named=True),
        listed,
        lists,
        groups["neutral_mass"].to_list(),
        strict=True,
    ):
        if not has:
            rows.append(row)
            continue
        start = next(drawn)
        formulas = {tuple(formula.tolist()) for formula in found_formulas.formulas}
        parsed = [
            item
            for item in (
                structure(text, cache) for text in texts[start : start + cli.samples]
            )
            if item is not None
        ]
        found = [
            (key, smiles)
            for key, smiles, molecule in parsed
            if fits(molecule, formulas, mass, tolerance)
        ]
        valid += len(parsed)
        fitting += len(found)
        smiles, counts, new = pooled(row, found, cache)
        added += new
        rows.append(
            row
            | {
                "novo_smiles": smiles,
                "novo_counts": counts,
                "samples": row["samples"] + cli.samples,
            }
        )
    frame = pl.DataFrame(rows, schema=existing.schema)
    temporary = cli.merge_into.with_name(f"{cli.merge_into.stem}.msgpt-tmp.parquet")
    frame.write_parquet(temporary)
    os.replace(temporary, cli.merge_into)
    timings["pool"] = time.perf_counter() - started
    report |= {
        "molecules": groups.height,
        "listed": int(listed.sum()),
        "draws": len(texts),
        "valid": valid,
        "fitting": fitting,
        "new_structures": added,
        "sample_vram_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        if device.type == "cuda"
        else 0.0,
        "timings": {name: round(value, 1) for name, value in timings.items()},
    }
    print("msgpt_novo", json.dumps(report), flush=True)


if __name__ == "__main__":
    CliApp.run(MsGptNovoCLI)
