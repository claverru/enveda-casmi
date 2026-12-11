import gc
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
from enveda_casmi.specflux.scoring import standardize_query_scores

BLEND_WEIGHTS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0)


def _truth_precursor_mz(truth_smiles: str, adduct: str) -> float:
    mol = Chem.MolFromSmiles(truth_smiles)
    if mol is None:
        return 300.0
    return float(Descriptors.ExactMolWt(mol)) + float(
        ADDUCT_SHIFTS.get(adduct, 1.007276)
    )


def load_glacier_ref(ref_path: Path) -> tuple[dict, dict, dict]:
    with np.load(ref_path, allow_pickle=False) as data:
        meta = json.loads(bytes(data["meta_json"]).decode("utf-8"))

        def unpack(names: tuple[str, ...]) -> dict:
            out = {}
            for name in names:
                if f"{name}__scores" not in data:
                    continue
                flat = np.asarray(data[f"{name}__scores"], dtype=np.float64)
                pos = 0
                entries = []
                for item in meta[name]:
                    conds = []
                    for adduct, cov, n in zip(
                        item["adducts"], item["coverages"], item["lengths"], strict=True
                    ):
                        sc = flat[pos : pos + n].copy()
                        pos += n
                        conds.append((adduct, sc, float(cov)))
                    entries.append((bool(item["strict"]), conds))
                assert pos == len(flat)
                out[name] = entries
            return out

        ood_reads = unpack(("reframe_timstof", "ext_np", "e180_timstof"))
        ead_reads = unpack(("ead",))
    return ood_reads, ead_reads, meta


def _summarize_reads(reads: dict, prefix: str, add_glacier_score: bool) -> dict:
    out = {}
    for pfx, strict in ((prefix, False), (f"{prefix}/strict", True)):
        found = metrics(reads, strict)
        if add_glacier_score:
            found["ood/glacier_score"] = float(
                sum(w * found[f"ood/{n}_mrr"] for n, w in WEIGHTS.items())
            )
        out |= {k.replace("ood/", f"{pfx}/", 1): v for k, v in found.items()}
    return out


def blend_with_glacier_ref(
    gl_reads: dict,
    sf_reads: dict,
    suites: dict[str, list],
    ref_meta: dict,
    w_sf: float,
) -> dict:
    blended = {}
    for s_name, gl_items in gl_reads.items():
        sf_items = sf_reads[s_name]
        suite_entries = suites[s_name]
        suite_meta = ref_meta[s_name]
        assert len(gl_items) == len(sf_items) == len(suite_entries) == len(suite_meta)
        s_out = []
        for entry, rm, (g_strict, gl_conds), (sf_strict, sf_conds) in zip(
            suite_entries, suite_meta, gl_items, sf_items, strict=True
        ):
            assert str(entry.metric_key) == str(rm["metric_key"])
            assert bool(g_strict) == bool(sf_strict) == bool(rm["strict"])
            assert len(entry.texts) == int(rm["n_cand"])
            c_out = []
            for (g_add, gl_sc, gl_cov), (s_add, sf_z, _) in zip(
                gl_conds, sf_conds, strict=True
            ):
                assert g_add == s_add
                assert len(gl_sc) == len(sf_z)
                c_out.append(
                    (g_add, standardize_query_scores(gl_sc) + w_sf * sf_z, gl_cov)
                )
            s_out.append((g_strict, c_out))
        blended[s_name] = s_out
    return blended


def _eval_entries(
    predictor: SpecFluxPredictor,
    entries: list,
    batch_size: int,
    activation: str = "CID",
    swap: bool = False,
    cand_cache: dict | None = None,
    model_indices: list[int] | None = None,
) -> list[tuple[bool, list]]:
    if cand_cache is None:
        all_smis = [t for e in entries for t in e.texts]
        cand_cache = predictor.prepare_candidate_cache(
            all_smis, batch_size=batch_size, model_indices=model_indices
        )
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
                model_indices=model_indices,
            )
            cond_reads.append((adduct, z_s, cov))
        out.append((entry.strict, cond_reads))
    return out


def _slice_parsed_cache(parsed_cache: dict, smis: list[str]) -> dict:
    sub_parsed = []
    sub_by = {}
    sub_valid = set()
    by_all = parsed_cache["by_smi"]
    all_p = parsed_cache["parsed"]
    for smi in sorted(set(smis)):
        idx = by_all.get(smi)
        if idx is not None:
            sub_by[smi] = len(sub_parsed)
            sub_parsed.append(all_p[idx])
            sub_valid.add(smi)
    return {"parsed": sub_parsed, "by_smi": sub_by, "valid_smis": sub_valid}


def _eval_suites_folded(
    predictor: SpecFluxPredictor,
    suites: dict[str, list],
    batch_size: int,
    activation: str = "CID",
    swap: bool = False,
    entry_chunk_size: int = 120,
    parsed_cache: dict | None = None,
) -> tuple[dict[str, list], dict[str, list], dict[str, float]]:
    n_models = len(predictor.models)

    def init_acc() -> dict[str, list[list[list]]]:
        return {
            name: [
                [
                    [np.zeros(len(e.texts), dtype=np.float64), 0.0]
                    for _ in (
                        items[(i + 1) % len(items)] if swap and len(items) > 1 else e
                    ).queries
                ]
                for i, e in enumerate(items)
            ]
            for name, items in suites.items()
        }

    native_acc = init_acc()
    gl_sqrt_acc = init_acc()
    valid_masks: dict[str, list[np.ndarray]] = {
        name: [np.zeros(len(e.texts), dtype=bool) for e in items]
        for name, items in suites.items()
    }
    has_vmask = {name: [False] * len(items) for name, items in suites.items()}
    tel_lists: dict[str, list[float]] = {
        "top100_cov": [],
        "all_bins_cov": [],
        "ab_bins_cov": [],
        "p_sqrt_top100_mass": [],
        "c_lin_mass": [],
        "c_sqrt_mass": [],
        "eff_peaks": [],
    }

    jobs = [
        (
            s_name,
            idx,
            entry,
            items[(idx + 1) % len(items)] if swap and len(items) > 1 else entry,
        )
        for s_name, items in suites.items()
        for idx, entry in enumerate(items)
    ]

    for start in range(0, len(jobs), entry_chunk_size):
        chunk_jobs = jobs[start : start + entry_chunk_size]
        chunk_smis = [t for _, _, entry, _ in chunk_jobs for t in entry.texts]
        chunk_parsed = (
            _slice_parsed_cache(parsed_cache, chunk_smis)
            if parsed_cache is not None
            else predictor.parse_unique_smiles(chunk_smis)
        )

        for m_idx in range(n_models):
            fold_cache = predictor.prepare_candidate_cache(
                chunk_smis,
                batch_size=batch_size,
                model_indices=[m_idx],
                parsed_cache=chunk_parsed,
            )
            for s_name, idx, entry, src_entry in chunk_jobs:
                if not has_vmask[s_name][idx]:
                    valid_masks[s_name][idx] = np.array(
                        [t in fold_cache["by_smi"] for t in entry.texts], dtype=bool
                    )
                    has_vmask[s_name][idx] = True
                for c_idx, (adduct, instrument, q_mz, q_int) in enumerate(
                    src_entry.queries
                ):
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
                    res = predictor.score_smiles_with_details(
                        entry.texts,
                        queries,
                        batch_size=batch_size,
                        cache=fold_cache,
                        model_indices=[m_idx],
                    )
                    native_acc[s_name][idx][c_idx][0] += res["raw_scores"]
                    native_acc[s_name][idx][c_idx][1] += res["truth_cov"]
                    gl_sqrt_acc[s_name][idx][c_idx][0] += res["raw_gl_sqrt"]
                    gl_sqrt_acc[s_name][idx][c_idx][1] += res["truth_cov"]
                    for tk, tv in res["details"].items():
                        tel_lists[tk].append(tv)
            del fold_cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del chunk_parsed
        gc.collect()

    def finalize(
        acc: dict[str, list[list[list]]],
    ) -> dict[str, list[tuple[bool, list]]]:
        reads: dict[str, list[tuple[bool, list]]] = {}
        for s_name, items in suites.items():
            s_out = []
            for idx, entry in enumerate(items):
                vmask = valid_masks[s_name][idx]
                src_entry = (
                    items[(idx + 1) % len(items)] if swap and len(items) > 1 else entry
                )
                cond_reads = []
                for c_idx, (adduct, _, _, _) in enumerate(src_entry.queries):
                    raw_sum, cov_sum = acc[s_name][idx][c_idx]
                    raw_mean = raw_sum / float(n_models)
                    z_s = standardize_query_scores(raw_mean, vmask)
                    cond_reads.append((adduct, z_s, cov_sum / float(n_models)))
                s_out.append((entry.strict, cond_reads))
            reads[s_name] = s_out
        return reads

    telemetry = {k: float(np.mean(v)) if v else 0.0 for k, v in tel_lists.items()}
    return finalize(native_acc), finalize(gl_sqrt_acc), telemetry


def load_eval_suites(
    data_root: Path,
    fold: int,
    v14_held_out: Path,
    e180_root: Path,
    include_ead: bool = True,
) -> tuple[dict[str, list], dict[str, list]]:
    roles_dir = find_prepared_dir(data_root, "roles-v2")
    roles_path = (
        roles_dir / "roles.parquet"
        if fold == 0
        else roles_dir / f"fold-{fold}" / "roles.parquet"
    )
    roles = pl.read_parquet(roles_path)
    seen = seen_keys(roles, v14_held_out)
    prepared = data_root / "prepared"
    ext = prepared / "bench-ext"

    suites = {
        "reframe_timstof": load_entries(
            ext, pl.col("library") == "reframe-timstof", PACK, seen
        ),
        "ext_np": load_entries(prepared / "bench-multims2", pl.lit(True), PACK, seen)
        + load_entries(
            ext,
            pl.col("library").is_in(["massbank-2026-np", "casmi2022"]),
            PACK,
            seen,
        ),
        "e180_timstof": stratified(
            load_entries(e180_root, pl.col("class") == E180_CLASS, PACK, seen),
            E180_MOLECULES,
            SEED,
        ),
    }
    ead_suites = (
        {"ead": load_entries(prepared / "bench-ead", pl.lit(True), PACK, seen)}
        if include_ead
        else {}
    )
    return suites, ead_suites


def evaluate_specflux_report(
    predictor: SpecFluxPredictor,
    suites: dict[str, list],
    ead_suites: dict[str, list] | None = None,
    batch_size: int = 64,
    entry_chunk_size: int = 120,
    swapped: bool = True,
    check_batch_invariance: bool = True,
    glacier_ref_data: tuple[dict, dict, dict] | None = None,
    parsed_ood: dict | None = None,
    parsed_ead: dict | None = None,
) -> dict:
    prev_prec = torch.get_float32_matmul_precision()
    if not predictor.use_fp16 and torch.cuda.is_available():
        torch.set_float32_matmul_precision("highest")
    try:
        return _evaluate_specflux_report_inner(
            predictor,
            suites,
            ead_suites=ead_suites,
            batch_size=batch_size,
            entry_chunk_size=entry_chunk_size,
            swapped=swapped,
            check_batch_invariance=check_batch_invariance,
            glacier_ref_data=glacier_ref_data,
            parsed_ood=parsed_ood,
            parsed_ead=parsed_ead,
        )
    finally:
        if torch.cuda.is_available():
            torch.set_float32_matmul_precision(prev_prec)


def _evaluate_specflux_report_inner(
    predictor: SpecFluxPredictor,
    suites: dict[str, list],
    ead_suites: dict[str, list] | None = None,
    batch_size: int = 64,
    entry_chunk_size: int = 120,
    swapped: bool = True,
    check_batch_invariance: bool = True,
    glacier_ref_data: tuple[dict, dict, dict] | None = None,
    parsed_ood: dict | None = None,
    parsed_ead: dict | None = None,
) -> dict:
    native_reads, gl_sqrt_reads, ood_tel = _eval_suites_folded(
        predictor,
        suites,
        batch_size,
        activation="CID",
        swap=False,
        entry_chunk_size=entry_chunk_size,
        parsed_cache=parsed_ood,
    )
    report: dict = {}
    report |= _summarize_reads(native_reads, "ood", add_glacier_score=True)
    report |= {
        f"gl_ent_sqrt/{k}": v
        for k, v in _summarize_reads(
            gl_sqrt_reads, "ood", add_glacier_score=True
        ).items()
    }
    for tk, tv in ood_tel.items():
        report[f"telemetry/{tk}"] = tv

    ead_native, ead_gl_sqrt = None, None
    if ead_suites:
        ead_native, ead_gl_sqrt, ead_tel = _eval_suites_folded(
            predictor,
            ead_suites,
            batch_size,
            activation="EAD",
            swap=False,
            entry_chunk_size=entry_chunk_size,
            parsed_cache=parsed_ead,
        )
        report |= _summarize_reads(ead_native, "ead", add_glacier_score=False)
        report |= {
            f"gl_ent_sqrt/{k}": v
            for k, v in _summarize_reads(
                ead_gl_sqrt, "ead", add_glacier_score=False
            ).items()
        }
        for tk, tv in ead_tel.items():
            report[f"telemetry/ead_{tk}"] = tv

    if glacier_ref_data is not None:
        gl_ood_reads, gl_ead_reads, ref_meta = glacier_ref_data
        for tag, sf_ood, sf_ead in (
            ("gl_ent_sqrt", gl_sqrt_reads, ead_gl_sqrt),
            ("native", native_reads, ead_native),
        ):
            best_w = 0.0
            best_strict = -1.0
            best_ood = -1.0
            for w in BLEND_WEIGHTS:
                bl = blend_with_glacier_ref(gl_ood_reads, sf_ood, suites, ref_meta, w)
                bm = _summarize_reads(bl, "ood", add_glacier_score=True)
                for mk, mv in bm.items():
                    report[f"blend/{tag}/w={w}/{mk}"] = mv
                if bm["ood/strict/glacier_score"] > best_strict:
                    best_strict = bm["ood/strict/glacier_score"]
                    best_ood = bm["ood/glacier_score"]
                    best_w = w
                if ead_suites and sf_ead is not None and gl_ead_reads:
                    bl_ead = blend_with_glacier_ref(
                        gl_ead_reads, sf_ead, ead_suites, ref_meta, w
                    )
                    bm_ead = _summarize_reads(bl_ead, "ead", add_glacier_score=False)
                    for mk, mv in bm_ead.items():
                        report[f"blend/{tag}/w={w}/{mk}"] = mv
            report[f"blend/{tag}/best_w"] = best_w
            report[f"blend/{tag}/best_ood"] = best_ood
            report[f"blend/{tag}/best_strict_ood"] = best_strict

    if swapped:
        swapped_suites = {name: items[:100] for name, items in suites.items()}
        sw_native, _, _ = _eval_suites_folded(
            predictor,
            swapped_suites,
            batch_size,
            activation="CID",
            swap=True,
            entry_chunk_size=entry_chunk_size,
            parsed_cache=parsed_ood,
        )
        sw_m = metrics(sw_native, False)
        report["swapped/reframe_mrr"] = sw_m["ood/reframe_timstof_mrr"]
        report["swapped/ext_np_mrr"] = sw_m["ood/ext_np_mrr"]
        report["swapped/e180_timstof_mrr"] = sw_m["ood/e180_timstof_mrr"]

    if check_batch_invariance and suites["reframe_timstof"]:
        probe = suites["reframe_timstof"][:8]
        ref_reads = _eval_entries(
            predictor, probe, 1, activation="CID", cand_cache=None
        )
        max_diff = 0.0
        for bs in (16, 64):
            alt_reads = _eval_entries(
                predictor, probe, bs, activation="CID", cand_cache=None
            )
            for (_, r_c), (_, a_c) in zip(ref_reads, alt_reads, strict=True):
                for (_, rs, _), (_, as_, _) in zip(r_c, a_c, strict=True):
                    max_diff = max(max_diff, float(np.max(np.abs(rs - as_))))
        report["batch_invariance/max_abs_diff"] = max_diff

    return report


class EvalSpecFluxCLI(CLISettings):
    model_config = describe(
        "Evaluate 1-fold or 5-fold SpecFlux v2 checkpoints on strict OOD benchmarks, swapped-spectrum control, batch invariance, and optional GLACIER blend"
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
    glacier_ref: Path | None = Field(
        default=None,
        description="Optional cached glacier_f0_ref.npz for paired blend reads",
    )
    batch_size: int = Field(default=64, gt=0, description="Inference batch size")
    entry_chunk_size: int = Field(
        default=120, gt=0, description="Entry chunk size for RAM-safe evaluation"
    )
    fp16: bool = Field(default=False, description="Run CUDA inference in fp16")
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
        suites, ead_suites = load_eval_suites(
            self.data_root,
            self.fold,
            self.v14_held_out,
            self.e180_root,
            include_ead=self.ead,
        )
        glacier_ref_data = (
            load_glacier_ref(self.glacier_ref) if self.glacier_ref is not None else None
        )
        report = evaluate_specflux_report(
            predictor,
            suites,
            ead_suites=ead_suites,
            batch_size=self.batch_size,
            entry_chunk_size=self.entry_chunk_size,
            swapped=self.swapped,
            check_batch_invariance=self.check_batch_invariance,
            glacier_ref_data=glacier_ref_data,
        )
        if self.output is not None:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    CliApp.run(EvalSpecFluxCLI)
