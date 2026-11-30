import multiprocessing
import time
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import canonical_molecule, packed_fingerprint
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import FINGERPRINTS
from enveda_casmi.provenance import write_manifest

KIND = "mist-decoys"
DECOYS = 16
CHUNK = 20000
STATE = {}


class DecoyCLI(CLISettings):
    model_config = describe(
        "Builds the isomer decoys of finetune_mist.py --isomer-weight once, CPU: for "
        "every structure of a build_mist_annotations.py cache, its same-formula pool "
        "decoys from mine_glacier_decoys.py (up to 16, highest Tanimoto to the "
        "truth; the GLACIER fine-tune's held-out keys, the validation-300 candidates "
        "and the 20k probe's negatives already excluded there), each as a packed "
        "Morgan fingerprint of its SMILES (packed_fingerprint; the stored SMILES are "
        "canonical, so no tautomer pass). Decoys whose fingerprint equals the truth's, "
        "a --held-out structure's or a --candidates SMILES' are dropped, so no "
        "validation fingerprint is ever pushed down. Writes fingerprints.npy (decoys x packed bits), slots.npy "
        "(every structure row x 16 decoy indexes, -1 for none) and manifest.json"
    )

    config: Path = Field(description="Experiment YAML file")
    annotations: Path = Field(description="Folder of build_mist_annotations.py")
    decoys: Path = Field(description="decoys.parquet of mine_glacier_decoys.py")
    held_out: Path = Field(description="held_out.parquet of the GLACIER fine-tune")
    candidates: Path = Field(description="candidates.parquet of validation-300")
    output: Path = Field(description="Directory to write")
    workers: int = Field(default=4, description="CPU processes")

    def cli_cmd(self) -> None:
        run(self)


def fingerprints(task: tuple) -> tuple[int, np.ndarray]:
    start, smiles, owners = task
    RDLogger.DisableLog("rdApp.*")
    found = np.zeros((len(smiles), STATE["width"]), np.uint8)
    for index, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is not None:
            found[index] = packed_fingerprint(molecule, STATE["fingerprint"])
    stored = np.load(STATE["stored"], mmap_mode="r")
    usable = (
        found.any(axis=1)
        & (found != np.asarray(stored[owners])).any(axis=1)
        & np.array([row.tobytes() not in STATE["excluded"] for row in found])
    )
    packed = np.load(STATE["output"], mmap_mode="r+")
    packed[start : start + len(smiles)] = found
    packed.flush()
    return start, usable


def run(cli: DecoyCLI) -> None:
    started = time.time()
    config = load_config(cli.config)
    STATE["fingerprint"] = config.fingerprint
    STATE["stored"] = config.structures_dir / FINGERPRINTS
    STATE["output"] = cli.output / "fingerprints.npy"
    stored = np.load(STATE["stored"], mmap_mode="r")
    STATE["width"] = stored.shape[1]
    held = pl.read_parquet(cli.held_out, columns=["structure"])["structure"].to_numpy()
    excluded = {row.tobytes() for row in np.asarray(stored[np.sort(held)])}
    for text in pl.read_parquet(cli.candidates, columns=["smiles"])["smiles"].unique():
        molecule = canonical_molecule(text)
        if molecule is not None:
            excluded.add(packed_fingerprint(molecule, config.fingerprint).tobytes())
    STATE["excluded"] = excluded
    structures = pl.read_parquet(
        cli.annotations / "rows.parquet", columns=["structure"]
    )["structure"].unique()
    decoys = (
        pl.read_parquet(cli.decoys, columns=["structure", "rank", "smiles"])
        .filter(pl.col("structure").is_in(structures.implode()))
        .sort("structure", "rank")
    )
    smiles = decoys["smiles"].to_list()
    owners = decoys["structure"].to_numpy()
    del decoys
    cli.output.mkdir(parents=True, exist_ok=False)
    np.lib.format.open_memmap(
        STATE["output"], "w+", np.uint8, (len(smiles), STATE["width"])
    ).flush()
    tasks = [
        (start, smiles[start : start + CHUNK], owners[start : start + CHUNK])
        for start in range(0, len(smiles), CHUNK)
    ]
    usable = np.zeros(len(smiles), bool)
    with multiprocessing.get_context("fork").Pool(cli.workers) as pool:
        for start, found in tqdm(
            pool.imap_unordered(fingerprints, tasks),
            total=len(tasks),
            desc="fingerprints",
        ):
            usable[start : start + len(found)] = found
    kept_indices = np.flatnonzero(usable)
    kept_owners = owners[kept_indices]
    places = np.arange(len(kept_owners)) - np.searchsorted(kept_owners, kept_owners)
    within = places < DECOYS
    ann_fp = cli.annotations / FINGERPRINTS
    total_structures = (
        len(np.load(ann_fp, mmap_mode="r")) if ann_fp.exists() else len(stored)
    )
    slots = np.full((total_structures, DECOYS), -1, np.int32)
    slots[kept_owners[within], places[within]] = kept_indices[within]
    np.save(cli.output / "slots.npy", slots)
    counts = (slots[structures.to_numpy()] >= 0).sum(axis=1)
    stats = {
        "structures": structures.len(),
        "structures_with_decoys": int((counts > 0).sum()),
        "mean_decoys": float(counts.mean()),
        "decoys": int(usable.sum()),
        "excluded_fingerprints": len(excluded),
        "dropped_unparsed_truth_or_validation_fingerprint": int((~usable).sum()),
        "seconds": round(time.time() - started, 1),
        "settings": cli.model_dump(mode="json"),
    }
    write_manifest(
        cli.output,
        KIND,
        stats,
        inputs=[
            str(cli.annotations),
            str(cli.decoys),
            str(cli.held_out),
            str(cli.candidates),
            str(config.structures_dir),
        ],
    )
    print({key: value for key, value in stats.items() if key != "settings"})


if __name__ == "__main__":
    CliApp.run(DecoyCLI)
