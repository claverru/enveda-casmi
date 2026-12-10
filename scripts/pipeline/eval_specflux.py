import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem
from rdkit.Chem import Descriptors

from enveda_casmi.chemistry import ADDUCT_SHIFTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.glacier_ood import (
    E180_CLASS,
    E180_MOLECULES,
    PACK,
    SEED,
    WEIGHTS,
    load_entries,
    metrics,
    seen_keys,
    stratified,
)
from enveda_casmi.specflux.data import find_prepared_dir
from enveda_casmi.specflux.inference import SpecFluxPredictor


def _truth_precursor_mz(truth_smiles: str, adduct: str) -> float:
    mol = Chem.MolFromSmiles(truth_smiles)
    if mol is None:
        return 300.0
    return float(Descriptors.ExactMolWt(mol)) + float(
        ADDUCT_SHIFTS.get(adduct, 1.007276)
    )


def _eval_entries(
    predictor: SpecFluxPredictor,
    entries: list,
    batch_size: int,
    activation: str = "CID",
    swap: bool = False,
    cand_cache: dict | None = None,
) -> list[tuple[bool, list]]:
    if cand_cache is None:
        all_smis = [t for e in entries for t in e.texts]
        cand_cache = predictor.prepare_candidate_cache(all_smis, batch_size=batch_size)
    out = []
    n = len(entries)
    for idx, entry in enumerate(entries):
        src_entry = entries[(idx + 1) % n] if swap and n > 1 else entry
        cond_reads = []
        for adduct, instrument, q_mz, q_int in src_entry.queries:
            prec_mz = _truth_precursor_mz(src_entry.texts[0], adduct)
            queries = [
                {
                    "mzs": q_mz,
                    "intensities": q_int,
                    "ce_steps": [-1.0],
                    "adduct": adduct,
                    "activation": activation,
                    "instrument": instrument,
                    "timstof": "tims" in instrument.lower()
                    or "tof" in instrument.lower(),
                    "precursor_mz": prec_mz,
                }
            ]
            _, z_s, cov = predictor.score_smiles_against_queries(
                entry.texts,
                queries,
                batch_size=batch_size,
                cache=cand_cache,
                return_truth_coverage=True,
            )
            cond_reads.append((adduct, z_s, cov))
        out.append((entry.strict, cond_reads))
    return out


class EvalSpecFluxCLI(CLISettings):
    model_config = describe(
        "Evaluate 1-fold or 5-fold SpecFlux v2 checkpoints on strict OOD benchmarks, swapped-spectrum control, and batch invariance"
    )

    checkpoints: list[Path] = Field(
        description="One or five SpecFlux .pt checkpoint paths"
    )
    data_root: Path = Field(default=Path("data"), description="Data root")
    fold: int = Field(
        default=0, ge=0, le=4, description="Reference fold for role table"
    )
    v14_held_out: Path = Field(
        default=Path(
            "outputs/experiments/forward-models/glacier-finetune-all-adducts-tail/held_out.parquet"
        ),
        description="Glacier v14 held_out.parquet for strict OOD filtering",
    )
    e180_root: Path = Field(
        default=Path("outputs/experiments/one-model-ranker/external/e180-replay-roles"),
        description="e180 replay directory",
    )
    batch_size: int = Field(default=64, gt=0, description="Inference batch size")
    fp16: bool = Field(default=True, description="Run CUDA inference in fp16")
    ead: bool = Field(default=True, description="Also evaluate bench-ead")
    swapped: bool = Field(
        default=True, description="Run swapped-spectrum shortcut check"
    )
    check_batch_invariance: bool = Field(
        default=True, description="Verify batch size 1 vs 16 vs 64 score invariance"
    )
    output: Path | None = Field(default=None, description="Optional JSON report path")

    def cli_cmd(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        predictor = SpecFluxPredictor.load(
            self.checkpoints, device=device, use_fp16=(self.fp16 and device == "cuda")
        )
        roles_dir = find_prepared_dir(self.data_root, "roles-v2")
        roles_path = (
            roles_dir / "roles.parquet"
            if self.fold == 0
            else roles_dir / f"fold-{self.fold}" / "roles.parquet"
        )
        roles = pl.read_parquet(roles_path)
        seen = seen_keys(roles, self.v14_held_out)
        prepared = self.data_root / "prepared"
        ext = prepared / "bench-ext"

        suites = {
            "reframe_timstof": load_entries(
                ext, pl.col("library") == "reframe-timstof", PACK, seen
            ),
            "ext_np": load_entries(
                prepared / "bench-multims2", pl.lit(True), PACK, seen
            )
            + load_entries(
                ext,
                pl.col("library").is_in(["massbank-2026-np", "casmi2022"]),
                PACK,
                seen,
            ),
            "e180_timstof": stratified(
                load_entries(self.e180_root, pl.col("class") == E180_CLASS, PACK, seen),
                E180_MOLECULES,
                SEED,
            ),
        }

        all_suite_smis = [
            t for items in suites.values() for e in items for t in e.texts
        ]
        suite_cache = predictor.prepare_candidate_cache(
            all_suite_smis, batch_size=self.batch_size
        )

        reads = {
            name: _eval_entries(
                predictor,
                items,
                self.batch_size,
                activation="CID",
                swap=False,
                cand_cache=suite_cache,
            )
            for name, items in suites.items()
        }
        report = {}
        for prefix, strict in (("ood", False), ("ood/strict", True)):
            found = metrics(reads, strict)
            found["ood/glacier_score"] = float(
                sum(w * found[f"ood/{n}_mrr"] for n, w in WEIGHTS.items())
            )
            report |= {k.replace("ood/", f"{prefix}/", 1): v for k, v in found.items()}

        if self.ead:
            ead_entries = load_entries(prepared / "bench-ead", pl.lit(True), PACK, seen)
            ead_reads = {
                "ead": _eval_entries(
                    predictor, ead_entries, self.batch_size, activation="EAD"
                )
            }
            for prefix, strict in (("ead", False), ("ead/strict", True)):
                report |= {
                    k.replace("ood/", f"{prefix}/", 1): v
                    for k, v in metrics(ead_reads, strict).items()
                }

        if self.swapped:
            sw_reads = {
                name: _eval_entries(
                    predictor,
                    items[:100],
                    self.batch_size,
                    activation="CID",
                    swap=True,
                    cand_cache=suite_cache,
                )
                for name, items in suites.items()
            }
            sw_m = metrics(sw_reads, False)
            report["swapped/reframe_mrr"] = sw_m["ood/reframe_timstof_mrr"]
            report["swapped/ext_np_mrr"] = sw_m["ood/ext_np_mrr"]
            report["swapped/e180_timstof_mrr"] = sw_m["ood/e180_timstof_mrr"]

        if self.check_batch_invariance and suites["reframe_timstof"]:
            probe = suites["reframe_timstof"][:8]
            ref_reads = _eval_entries(
                predictor, probe, 1, activation="CID", cand_cache=suite_cache
            )
            max_diff = 0.0
            for bs in (16, 64):
                alt_reads = _eval_entries(
                    predictor, probe, bs, activation="CID", cand_cache=suite_cache
                )
                for (_, r_c), (_, a_c) in zip(ref_reads, alt_reads, strict=True):
                    for (_, rs, _), (_, as_, _) in zip(r_c, a_c, strict=True):
                        max_diff = max(max_diff, float(np.max(np.abs(rs - as_))))
            report["batch_invariance/max_abs_diff"] = max_diff

        if self.output is not None:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    CliApp.run(EvalSpecFluxCLI)
