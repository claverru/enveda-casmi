import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.extra import (
    EXTRA_EMBEDDINGS,
    EXTRA_FINGERPRINTS,
    EXTRA_FORMULAS,
    EXTRA_OWNERS,
    EXTRA_STRUCTURES,
)
from enveda_casmi.crossencoder.library_match import build_extra_bank_peaks
from enveda_casmi.crossencoder.queries import load_joint
from enveda_casmi.crossencoder.store import (
    PAIR_ROWS,
    REFERENCE_DIR,
    REFERENCE_HEIGHT,
    REFERENCE_INSTRUMENT,
    REFERENCE_MZ,
)
from enveda_casmi.data.dataset import (
    INTENSITIES,
    MZS,
    SPECTRA,
    batch_to,
    spectrum_tensors,
)
from enveda_casmi.data.spectra import SpectrumArrays
from enveda_casmi.modular.bundles import token_batches
from enveda_casmi.provenance import MANIFEST, write_manifest


class ExportBankExtraCLI(CLISettings):
    model_config = describe(
        "Package the outside bank rows of scripts.tools.build_bank_extra for "
        "predict_ranker.py --bank-extra (GPU): every row embedded by the joint "
        "export's encoder exactly as export_joint.py embeds the bank (float16 after "
        "the memory's bfloat16), its owners (labelled ids or the new structures' ids "
        "after them), the new structures' keys, SMILES, database priors, "
        "fingerprints and formulas, the extended measured-peak store (hard "
        "links) and the extra bank's raw-peak store (bank_peaks/); the manifest names "
        "the joint checkpoint"
    )

    joint: Path = Field(description="Folder of scripts.pipeline.export_joint")
    extra: Path = Field(description="Folder of scripts.tools.build_bank_extra")
    output: Path = Field(description="New dataset directory")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        device = torch.device(self.device)
        joint, _ = load_joint(self.joint, device)
        rows = pl.read_parquet(self.extra / SPECTRA).sort("row")
        arrays = SpectrumArrays(
            mzs=np.load(self.extra / MZS, mmap_mode="r"),
            intensities=np.load(self.extra / INTENSITIES, mmap_mode="r"),
            counts=rows["count"].to_numpy(),
            precursors=rows["precursor_mz"].to_numpy().astype(np.float32),
            energies=rows["energy"].to_numpy(),
            energy_spans=rows["energy_span"].to_numpy(),
            signal_levels=rows["signal_level"].to_numpy(),
            timstof=rows["timstof"].to_numpy(),
            adducts=rows["adduct_id"].to_numpy(),
            peak_shifts=np.zeros(rows.height, np.float32),
        )
        encoder = joint.model.encoder
        embeddings = np.zeros(
            (rows.height, encoder.memory.embeddings.shape[1]), np.float16
        )
        order = np.argsort(arrays.counts, kind="stable")
        bounds = token_batches(arrays.counts[order].astype(np.int64) + 1)
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
            for start, end in tqdm(bounds, desc="extra memory", mininterval=30):
                spectra = order[start:end]
                batch = batch_to(spectrum_tensors(arrays, spectra, spectra), device)
                queries = encoder.memory.encode(encoder.backbone_tokens(batch)[3])
                embeddings[spectra] = queries.to(torch.bfloat16).half().cpu().numpy()
        self.output.mkdir(parents=True)
        np.save(self.output / EXTRA_EMBEDDINGS, embeddings)
        np.save(
            self.output / EXTRA_OWNERS, rows["structure"].to_numpy().astype(np.int32)
        )
        for name in (EXTRA_STRUCTURES, EXTRA_FINGERPRINTS, EXTRA_FORMULAS):
            os.link(self.extra / name, self.output / name)
        (self.output / REFERENCE_DIR).mkdir()
        for name in (PAIR_ROWS, REFERENCE_MZ, REFERENCE_HEIGHT, REFERENCE_INSTRUMENT):
            os.link(
                self.extra / REFERENCE_DIR / name, self.output / REFERENCE_DIR / name
            )
        built = json.loads((self.extra / MANIFEST).read_text())
        build_extra_bank_peaks(
            self.extra,
            self.output,
            built["structure_offset"] + built["new_structures"],
        )
        write_manifest(
            self.output,
            "bank-extra",
            {
                "checkpoint_sha256": json.loads((self.joint / MANIFEST).read_text())[
                    "checkpoint_sha256"
                ],
                "structure_offset": built["structure_offset"],
                "new_structures": built["new_structures"],
                "spectra": rows.height,
                "built": str(self.extra.resolve()),
            },
            [str(self.joint.resolve()), str(self.extra.resolve())],
            rule_version=1,
        )


if __name__ == "__main__":
    CliApp.run(ExportBankExtraCLI)
