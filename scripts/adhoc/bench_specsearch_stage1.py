import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import enveda_casmi

SPECFLUX_PKG = Path("../enveda-CASMI-specflux/src/enveda_casmi")
if SPECFLUX_PKG.exists():
    if str(SPECFLUX_PKG) not in enveda_casmi.__path__:
        enveda_casmi.__path__.append(str(SPECFLUX_PKG))
    os.environ.setdefault("ENVEDA_SPECFLUX_PKG", str(SPECFLUX_PKG))

from enveda_casmi.specflux.inference import SpecFluxPredictor

from enveda_casmi.chemistry import ELEMENTS, formula_counts
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.ranking.cleavage import cleavage_of
from enveda_casmi.ranking.dataset import (
    NO_RANK,
    assemble,
    collate,
    heavy_signature,
    molecule_spectra,
)
from enveda_casmi.ranking.model import CleavageRanker, RankerSettings
from enveda_casmi.specsearch.graft import RGroupIndex
from enveda_casmi.specsearch.grammar import metric_and_ik14
from enveda_casmi.specsearch.phase4_runner import _is_base_tautomer_dup
from enveda_casmi.specsearch.search import (
    CORE_DELTAS,
    FastRefIndex,
    create_specsearch_pool,
    rescore_finalists_multifold,
    run_specsearch_batch,
)

RDLogger.DisableLog("rdApp.*")

CRV2_BATCH = 4
_LAST_CRV2_ASM_S = [0.0]
ALLOWED_SYMBOLS = set(ELEMENTS)


def _mem_avail_gib() -> float:
    info = dict(
        line.split(":", 1)
        for line in Path("/proc/meminfo").read_text().splitlines()
        if ":" in line
    )
    return int(info["MemAvailable"].split()[0]) / (1024 * 1024)


def _formula_str_from_vec(vec: np.ndarray) -> str:
    elems = ("H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I")
    m = {e: int(v) for e, v in zip(elems, vec, strict=True) if int(v) > 0}
    if "C" in m:
        order = ("C", "H", "Br", "Cl", "F", "I", "N", "O", "P", "S")
    else:
        order = ("Br", "Cl", "F", "H", "I", "N", "O", "P", "S")
    return "".join(f"{e}{m[e] if m[e] > 1 else ''}" for e in order if e in m)


def _safe_formula_counts(mol: Chem.Mol) -> tuple[int, ...] | None:
    if any(a.GetSymbol() not in ALLOWED_SYMBOLS for a in mol.GetAtoms()):
        return None
    try:
        return tuple(int(v) for v in formula_counts(mol).tolist())
    except KeyError:
        return None


def _load_crv2_fold(checkpoint: Path, experiment: Path, device: torch.device) -> CleavageRanker:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = dict(saved["settings"])
    cfg["experiment"] = str(experiment)
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save({"config": saved["graph_config"]}, tmp.name)
        cfg["graph_weights"] = tmp.name
        options = RankerSettings.model_validate(cfg)
        model = CleavageRanker(options, pretrained=False)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()


def _load_specflux_queries(
    parquet_paths: tuple[Path, ...], source_ids: set[str]
) -> dict[str, list[dict]]:
    dfs = []
    for p in parquet_paths:
        sc = pl.scan_parquet(p)
        names = set(sc.collect_schema().names())
        cols = [
            c
            for c in (
                "molecule_id",
                "adduct",
                "precursor_mz",
                "instrument_type",
                "collision_energy_ev",
                "collision_energy_orig",
                "ms2_mzs",
                "ms2_normalized_intensities",
            )
            if c in names
        ]
        sub = (
            sc.select(cols)
            .with_columns(pl.col("molecule_id").cast(pl.String))
            .filter(pl.col("molecule_id").is_in(source_ids))
            .collect()
        )
        dfs.append(sub)
    spec_df = pl.concat(dfs, how="diagonal_relaxed")
    q_by_src: dict[str, list[dict]] = {}
    for row in spec_df.iter_rows(named=True):
        sid = row["molecule_id"]
        add = row.get("adduct") or "[M+H]+"
        pmz = float(row.get("precursor_mz") or 0.0)
        inst = str(row.get("instrument_type") or "")
        ce_ev = row.get("collision_energy_ev") or []
        ce_orig = str(row.get("collision_energy_orig") or "")
        act = "EAD" if ("EAD" in ce_orig.upper() or "EAD" in inst.upper()) else "CID"
        mzs = np.asarray(row["ms2_mzs"], dtype=np.float32)
        ints = np.asarray(row["ms2_normalized_intensities"], dtype=np.float32)
        if len(mzs) == 0:
            continue
        q_by_src.setdefault(sid, []).append(
            {
                "adduct": add,
                "activation": act,
                "instrument": inst,
                "timstof": "tims" in inst.lower(),
                "precursor_mz": pmz,
                "mzs": mzs,
                "intensities": ints,
                "ce_steps": list(ce_ev),
            }
        )
    return q_by_src


def _load_crv2_spectra(parquet_paths: tuple[Path, ...], wanted: set[str]) -> dict:
    spec_map: dict = {}
    wanted_list = sorted(wanted)
    for p in parquet_paths:
        sub_map = molecule_spectra(p, molecules=wanted_list)
        for k, v in sub_map.items():
            if k in wanted and k not in spec_map:
                spec_map[k] = v
    return spec_map


def _score_groups_crv2(
    groups: list[dict],
    spec_map: dict,
    crv2_dir: Path,
    folds: tuple[int, ...],
    device: torch.device,
) -> tuple[dict[tuple[str, int], list[float]], float, float]:
    t0 = time.perf_counter()
    items = []
    valid_groups = []
    t_asm0 = time.perf_counter()
    for g in groups:
        sid = g["source_id"]
        if sid not in spec_map:
            continue
        cleavages = g["cleavages"]
        if any(c is None for c in cleavages):
            continue
        sigs = {heavy_signature(c.graph) for c in cleavages}
        if len(sigs) != 1:
            continue
        items.append(
            assemble(
                cleavages,
                spec_map[sid],
                0,
                False,
                np.full(len(cleavages), NO_RANK, np.int32),
            )
        )
        valid_groups.append(g)
    asm_s = round(time.perf_counter() - t_asm0, 2)

    if not items:
        return {}, 0.0, 0.0

    experiment = crv2_dir / "config" / "baseline.yaml"
    acc = [np.zeros(len(g["smiles"]), dtype=np.float64) for g in valid_groups]
    infer_s = 0.0

    for fold in folds:
        model = _load_crv2_fold(
            crv2_dir / f"fold{fold}" / "cleavage-ranker.pt", experiment, device
        )
        t_inf = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, len(items), CRV2_BATCH):
                chunk = items[start : start + CRV2_BATCH]
                batch = {
                    k: (v.to(device) if torch.is_tensor(v) else v)
                    for k, v in collate(chunk).items()
                }
                vals, _ = model(batch)
                for offset in range(len(chunk)):
                    g_idx = start + offset
                    k_len = len(valid_groups[g_idx]["smiles"])
                    arr = vals[offset, :k_len].float().cpu().numpy()
                    acc[g_idx] += arr / len(folds)
        infer_s += time.perf_counter() - t_inf
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    scores = {
        (g["mid"], g["group_id"]): acc[idx].tolist()
        for idx, g in enumerate(valid_groups)
    }
    _LAST_CRV2_ASM_S[0] = asm_s
    return scores, round(time.perf_counter() - t0, 2), round(infer_s, 2)


def _build_joint_groups(
    mids: list[str],
    source_by_mid: dict[str, str],
    base_lists: dict[str, list[str]],
    ss_by_mid: dict[str, list[dict]],
    e180_only: set[str],
    max_ss_per_group: int = 8,
    min_sf_delta_for_crv2: float = 0.0,
    min_db_rivals: int = 2,
    graft_sf_min: float = 0.20,
    min_sf_raw: float = 0.50,
    min_d_bern: float = -12.0,
    centroid_min_seeds: int = 4,
    centroid_min_s98: int = 2,
    centroid_min_w_inv: float = 0.90,
    centroid_sf_min: float = -0.05,
    centroid_sf_raw_min: float = 0.90,
) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    joint_groups: list[dict] = []
    key_cache: dict[str, tuple[str | None, str | None]] = {}

    def cached_keys(smi: str) -> tuple[str | None, str | None]:
        got = key_cache.get(smi)
        if got is None:
            got = metric_and_ik14(smi)
            key_cache[smi] = got
        return got

    for mid in mids:
        passing = []
        for c in ss_by_mid.get(mid, []):
            sf_d = float(c.get("sf_delta", -999.0))
            sf_r = float(c.get("sf_raw", -999.0))
            d_b = float(c.get("d_bern_max", 0.0))
            n_s = int(c.get("n_seeds", 1))
            n_s98 = int(c.get("n_s98", 0))
            w_inv = float(c.get("w_inv", 0.0))
            ok_a = (
                sf_d
                >= (
                    max(min_sf_delta_for_crv2, graft_sf_min)
                    if c.get("op") == "rgroup_graft"
                    else min_sf_delta_for_crv2
                )
                and sf_r >= min_sf_raw
            )
            ok_b = (
                centroid_min_seeds > 0
                and c.get("op") != "rgroup_graft"
                and n_s >= centroid_min_seeds
                and n_s98 >= centroid_min_s98
                and w_inv >= centroid_min_w_inv
                and sf_d >= centroid_sf_min
                and sf_r >= centroid_sf_raw_min
            )
            if (ok_a or ok_b) and d_b >= min_d_bern:
                passing.append(c)
        if not passing:
            continue
        passing.sort(
            key=lambda c: (
                1 if c.get("op") == "rgroup_graft" else 0,
                -float(c.get("sf_delta", -999.0)),
            )
        )
        cand_mfs: set[str] = set()
        cand_parsed: list[tuple[dict, str | None, str, str]] = []
        for cand in passing:
            csmi = cand["smiles"]
            mk, rk = cached_keys(csmi)
            if not rk or (mk and mk in e180_only) or rk in e180_only:
                continue
            mol = Chem.MolFromSmiles(csmi)
            if mol is None:
                continue
            mf_str = rdMolDescriptors.CalcMolFormula(mol)
            cand_mfs.add(mf_str)
            cand_parsed.append((cand, mk, rk, mf_str))
        if not cand_parsed:
            continue

        smis = base_lists.get(mid, [])
        existing_raw: set[str] = set()
        db_by_f_sig: dict[tuple[str, tuple], list[tuple[int, str, object]]] = {}
        for pos, smi in enumerate(smis):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            try:
                rk_fast = Chem.MolToInchiKey(mol)[:14]
            except (ValueError, RuntimeError, TypeError):
                rk_fast = None
            if rk_fast:
                existing_raw.add(rk_fast)
            mf_str = rdMolDescriptors.CalcMolFormula(mol)
            if mf_str not in cand_mfs:
                continue
            cl = cleavage_of(smi)
            if cl is None:
                continue
            sig = heavy_signature(cl.graph)
            db_by_f_sig.setdefault((mf_str, sig), []).append((pos, smi, cl))

        novel_by_f_sig: dict[tuple[str, tuple], list[tuple[dict, object]]] = {}
        seen_novel: set[str] = set()
        seen_novel_mk: set[str] = set()
        for cand, mk, rk, mf_str in cand_parsed:
            if rk in existing_raw or rk in seen_novel or (mk and mk in seen_novel_mk):
                continue
            cl = cleavage_of(cand["smiles"])
            if cl is None:
                continue
            sig = heavy_signature(cl.graph)
            if len(db_by_f_sig.get((mf_str, sig), ())) < min_db_rivals:
                continue
            seen_novel.add(rk)
            if mk:
                seen_novel_mk.add(mk)
            lst = novel_by_f_sig.setdefault((mf_str, sig), [])
            if len(lst) < max_ss_per_group:
                rec = dict(cand)
                rec["key"] = mk or rk
                rec["raw_ik14"] = rk
                lst.append((rec, cl))

        gid = 0
        for (mf_str, sig), ss_pairs in novel_by_f_sig.items():
            db_rows = db_by_f_sig[(mf_str, sig)][:24]
            db_smis = [s for _, s, _ in db_rows]
            db_clvs = [cl for _, _, cl in db_rows]
            for cand_rec, cand_cl in ss_pairs:
                joint_groups.append(
                    {
                        "mid": mid,
                        "source_id": source_by_mid[mid],
                        "group_id": gid,
                        "n_db": len(db_smis),
                        "smiles": db_smis + [cand_rec["smiles"]],
                        "cleavages": db_clvs + [cand_cl],
                        "ss_meta": [cand_rec],
                    }
                )
                gid += 1
    return joint_groups, round(time.perf_counter() - t0, 2)


def _mrr25_of(smis: list[str], truth_keys: set[str]) -> float:
    for rank, s in enumerate(smis[:25], start=1):
        mk, rk = metric_and_ik14(s)
        if (mk and mk in truth_keys) or (rk and rk in truth_keys):
            return 1.0 / rank
    return 0.0


def _matches_truth(smiles: str, truth_keys: set[str]) -> bool:
    mk, rk = metric_and_ik14(smiles)
    return bool((mk and mk in truth_keys) or (rk and rk in truth_keys))


class Stage1BenchCLI(CLISettings):
    model_config = describe("Benchmark SpecSearch v4 on bench133 and s98-bench-main")

    cohort: Path = Field(
        default=REPO_ROOT / "outputs/experiments/fp-max/oof-refiner-v2/msgpt-oof_refiner/cohort.json"
    )
    bench_npz: Path = Field(
        default=REPO_ROOT / "outputs/experiments/fp-max/oof-refiner-v2/eval/bench133.npz"
    )
    digress_results: Path = Field(
        default=REPO_ROOT / "outputs/experiments/digress-128-fpmax/eval-f0-nppass-inpaint/results.json"
    )
    digress_draws: Path = Field(
        default=REPO_ROOT / "outputs/experiments/digress-128-fpmax/eval-f0-nppass-inpaint/draws.parquet"
    )
    msgpt_results: Path = Field(
        default=REPO_ROOT / "outputs/experiments/fp-max/oof-refiner-v2/msgpt-oof_refiner/results.json"
    )
    msgpt_draws: Path = Field(
        default=REPO_ROOT / "outputs/experiments/fp-max/oof-refiner-v2/msgpt-oof_refiner/draws.parquet"
    )
    ref_dir: Path = Field(default=REPO_ROOT / "data/prepared/class3-index-v1")
    specflux_dir: Path = Field(default=REPO_ROOT / "outputs/kaggle/specflux-w4-5fold/dataset")
    crv2_dir: Path = Field(default=REPO_ROOT / "outputs/kaggle/cleavage-ranker-v2-5fold/dataset")
    e180_only_path: Path = Field(
        default=REPO_ROOT / "outputs/kaggle/e305-fpmax-safe-5fold/out_v3/e180_only.json"
    )
    s98_dir: Path = Field(default=REPO_ROOT / "outputs/experiments/team-merge/s98-bench-main")
    bench_main_dir: Path = Field(default=REPO_ROOT / "outputs/experiments/team-merge/bench-main")
    out: Path = Field(default=REPO_ROOT / "outputs/experiments/specsearch")
    workers: int = Field(default=4, ge=1, le=8)
    limit: int = Field(default=0, ge=0)
    s98_max_seeds: int = Field(default=6, ge=1, le=25)
    d1_budget: int = Field(default=40, ge=8, le=200)
    bo_quota: int = Field(default=8, ge=0, le=64)
    alt_quota: int = Field(default=5, ge=0, le=32)
    graft_quota: int = Field(default=0, ge=0, le=48)
    graft_k_cos: int = Field(default=8, ge=0, le=40)
    graft_k_rec: int = Field(default=10, ge=0, le=40)
    graft_k_bern: int = Field(default=0, ge=0, le=40)
    graft_max_db_cos: float = Field(default=0.60, ge=0.0, le=1.0)
    graft_sf_min: float = Field(default=0.20)
    top_k_out: int = Field(default=8, ge=1, le=20)
    per_delta_cos: int = Field(default=2, ge=1, le=8)
    per_delta_bern: int = Field(default=2, ge=1, le=8)
    crv2_sf_prefilter: float = Field(default=0.0)
    min_sf_raw: float = Field(default=0.50)
    min_d_bern: float = Field(default=-12.0)
    min_db_rivals: int = Field(default=2)
    centroid_min_seeds: int = Field(default=4, ge=0)
    centroid_min_s98: int = Field(default=2, ge=0)
    centroid_min_w_inv: float = Field(default=0.90, ge=0.0)
    centroid_sf_raw_min: float = Field(default=0.90)
    use_missing_token: bool = Field(default=True)
    report_tag: str = Field(default="v11")

    def cli_cmd(self) -> None:
        t_all = time.perf_counter()
        self.out.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        e180_only = set(json.loads(self.e180_only_path.read_text()))

        ref = pl.read_parquet(self.ref_dir / "reference.parquet")
        ref_f = np.load(self.ref_dir / "formulas.npy")
        ref_bits = np.load(self.ref_dir / "bits.npy")
        ref_off = np.load(self.ref_dir / "offsets.npy")
        ref_ik = ref["ik14"].to_list()
        ref_mk = ref["metric_key"].to_list()
        ref_smi = ref["smiles"].to_list()

        sf_paths = [self.specflux_dir / f"fold-{k}.pt" for k in range(5)]
        sf_pred = SpecFluxPredictor.load(sf_paths, device=device, use_fp16=True)

        cohort = json.loads(self.cohort.read_text())
        b133 = np.load(self.bench_npz, allow_pickle=True)
        mid_to_i = {str(m): i for i, m in enumerate(b133["mids"])}
        fp_pred_b133 = b133["arm_oof_refiner"].astype(np.float32)
        pred_formulas_b133 = b133["formulas"]

        dg_res = json.loads(self.digress_results.read_text())
        ms_res = json.loads(self.msgpt_results.read_text())
        dg_hits = {r["mid"] for r in dg_res["arms"]["mixed-fold0"]["rows"] if r.get("hit")}
        ms_hits = {r["mid"] for r in ms_res["arms"]["adapted/flat-fold0"]["rows"] if r.get("hit")}
        base_union = dg_hits | ms_hits

        dg_df = pl.read_parquet(self.digress_draws).filter(pl.col("arm") == "mixed-fold0")
        dg_map: dict[str, list[tuple[str, int]]] = {}
        for mid, smi, cnt in zip(
            dg_df["mid"].to_list(), dg_df["smiles"].to_list(), dg_df["count"].to_list(), strict=True
        ):
            dg_map.setdefault(mid, []).append((smi, int(cnt)))

        ms_df = pl.read_parquet(self.msgpt_draws).filter(pl.col("arm") == "adapted/flat-fold0")
        ms_map: dict[str, list[tuple[str, int]]] = {}
        for mid, smi, cnt in zip(
            ms_df["mid"].to_list(), ms_df["smiles"].to_list(), ms_df["count"].to_list(), strict=True
        ):
            ms_map.setdefault(mid, []).append((smi, int(cnt)))

        b133_items = cohort[: self.limit] if self.limit > 0 else cohort
        mask_b133 = {x["ik14"] for x in cohort} | {x["key"] for x in cohort}
        ref_b133 = FastRefIndex(ref_f, ref_bits, ref_off, ref_smi, ref_ik, ref_mk, mask_b133)

        rg_b133: RGroupIndex | None = None
        if self.graft_quota > 0:
            rg_b133_path = self.out / "rgroups_rh_228k_b133.npz"
            if rg_b133_path.exists():
                rg_b133 = RGroupIndex.load(rg_b133_path)
            else:
                valid_b133_smis = [
                    s for s, ok in zip(ref_smi, ref_b133.valid_mask, strict=True) if ok
                ]
                rg_b133 = RGroupIndex.build_from_smiles(
                    valid_b133_smis, min_count=2, workers=self.workers, stride=3
                )
                rg_b133.save(rg_b133_path)

        b133_spec_paths = (
            REPO_ROOT / "outputs/experiments/team-merge/bench-main/test.parquet",
            REPO_ROOT / "outputs/experiments/one-model-ranker/fold0-definitive-v2/holdout/test.parquet",
        )
        q_b133 = _load_specflux_queries(b133_spec_paths, {x["source"] for x in b133_items})

        b133_specs: list[dict] = []
        b133_base_lists: dict[str, list[str]] = {}
        b133_truth_keys: dict[str, set[str]] = {}
        b133_source_map: dict[str, str] = {}

        t_b_prep = time.perf_counter()
        for x in b133_items:
            mid = x["mid"]
            i = mid_to_i[mid]
            pf0 = pred_formulas_b133[i][0]
            pf0_t = tuple(pf0.tolist())
            target_mf = _formula_str_from_vec(pf0)
            tkeys = {k for k in (x.get("key"), x.get("ik14")) if k}
            b133_truth_keys[mid] = tkeys
            b133_source_map[mid] = x["source"]

            db_top15 = []
            for s in ref_b133.top_same(fp_pred_b133[i], pf0_t, 15):
                if _matches_truth(s, tkeys):
                    continue
                dm = Chem.MolFromSmiles(s)
                if dm is None:
                    continue
                Chem.RemoveStereochemistry(dm)
                ds = Chem.MolToSmiles(dm, isomericSmiles=False)
                if ds not in db_top15:
                    db_top15.append(ds)
            same_seeds: list[tuple[str, str]] = []
            seen_s: set[str] = set()
            for s in db_top15[: self.s98_max_seeds]:
                if s not in seen_s:
                    same_seeds.append((s, "s98_list"))
                    seen_s.add(s)

            dec_for_list: list[str] = []
            for src_name, mp in (("digress", dg_map), ("msgpt", ms_map)):
                for s, _ in sorted(mp.get(mid, []), key=lambda z: -z[1])[:4]:
                    mol = Chem.MolFromSmiles(s)
                    if mol is None:
                        continue
                    Chem.RemoveStereochemistry(mol)
                    cs = Chem.MolToSmiles(mol, isomericSmiles=False)
                    if rdMolDescriptors.CalcMolFormula(mol) == target_mf:
                        is_t = _matches_truth(cs, tkeys)
                        if cs not in seen_s and not is_t:
                            same_seeds.append((cs, src_name))
                            seen_s.add(cs)
                        if cs not in dec_for_list and (mid in base_union or not is_t):
                            dec_for_list.append(cs)

            b133_base_lists[mid] = db_top15 + [s for s in dec_for_list if s not in set(db_top15)]
            delta_seeds = ref_b133.select_per_delta(
                fp_pred_b133[i],
                pf0_t,
                per_delta_cos=self.per_delta_cos,
                per_delta_bern=self.per_delta_bern,
            )
            alt_same_seeds: list[str] = []
            alt_delta_seeds: list[tuple[str, str, str]] = []
            if len(pred_formulas_b133[i]) > 1:
                pf1 = pred_formulas_b133[i][1]
                pf1_t = tuple(pf1.tolist())
                if pf1_t != pf0_t and sum(pf1_t) > 0:
                    alt_mf = _formula_str_from_vec(pf1)
                    db_pf1 = [
                        s
                        for s in ref_b133.top_same(fp_pred_b133[i], pf1_t, 5)
                        if not _matches_truth(s, tkeys)
                    ]
                    if len(db_pf1) >= 2:
                        alt_same_seeds = db_pf1
                        for s in db_pf1:
                            if s not in b133_base_lists[mid]:
                                b133_base_lists[mid].append(s)
                        for dsmi, dname in ref_b133.select_per_delta(
                            fp_pred_b133[i],
                            pf1_t,
                            per_delta_cos=2,
                            per_delta_bern=2,
                            sec_cos=0,
                            sec_bern=0,
                            deltas=CORE_DELTAS,
                        ):
                            alt_delta_seeds.append((dsmi, dname, alt_mf))

            b133_specs.append(
                {
                    "mid": mid,
                    "tag": x["tag"],
                    "target_mf": target_mf,
                    "pf0": pf0_t,
                    "pred_fp": fp_pred_b133[i],
                    "queries": q_b133.get(x["source"], []),
                    "same_seeds": same_seeds,
                    "excl_smis": list(db_top15),
                    "alt_same_seeds": alt_same_seeds,
                    "delta_seeds": delta_seeds,
                    "alt_delta_seeds": alt_delta_seeds,
                }
            )

        if rg_b133 is not None and b133_specs:
            need_idx = [
                k
                for k, ms in enumerate(b133_specs)
                if ref_b133.max_same_cos(ms["pred_fp"], ms["pf0"]) < self.graft_max_db_cos
            ]
            if need_idx:
                b133_donors = ref_b133.retrieve_graft_donors(
                    [b133_specs[k]["pred_fp"] for k in need_idx],
                    k_cos=self.graft_k_cos,
                    k_rec=self.graft_k_rec,
                    k_bern=self.graft_k_bern,
                )
                for k, donors in zip(need_idx, b133_donors, strict=True):
                    b133_specs[k]["graft_donors"] = donors

        b133_prep_s = round(time.perf_counter() - t_b_prep, 2)
        b133_cache: dict[str, tuple[object, object]] = {}
        b133_sf0: dict[str, dict[str, float]] = {}
        b133_pool = create_specsearch_pool(sf_pred, workers=self.workers, rg_index=rg_b133)
        try:
            b133_ss, b133_stats = run_specsearch_batch(
                b133_specs,
                sf_pred,
                workers=self.workers,
                d1_budget=self.d1_budget,
                bo_quota=self.bo_quota,
                alt_quota=self.alt_quota,
                graft_quota=self.graft_quota,
                top_k_out=self.top_k_out,
                use_missing_token=self.use_missing_token,
                rg_index=rg_b133,
                executor=b133_pool,
                parsed_cache=b133_cache,
                min_d_bern=self.min_d_bern,
                sf0_cache=b133_sf0,
            )

            b133_tz_specs = [ms for ms in b133_specs if ms["tag"] in ("in86_tz_np", "out86_tz")]
            b133_ss_tz5 = {
                ms["mid"]: [dict(c) for c in b133_ss.get(ms["mid"], [])] for ms in b133_tz_specs
            }
            b133_tz5_n, b133_tz5_cpu_s, b133_tz5_gpu_s = rescore_finalists_multifold(
                b133_tz_specs,
                b133_ss_tz5,
                sf_pred,
                model_indices=[0, 1, 2, 3, 4],
                min_sf1_delta=min(self.crv2_sf_prefilter - 0.05, -0.05),
                workers=self.workers,
                use_missing_token=self.use_missing_token,
                min_sf1_raw=max(0.0, self.min_sf_raw - 0.05),
                min_d_bern=self.min_d_bern,
                graft_sf1_min=self.graft_sf_min,
                centroid_min_seeds=self.centroid_min_seeds,
                centroid_min_s98=self.centroid_min_s98,
                centroid_min_w_inv=self.centroid_min_w_inv,
                centroid_min_sf1_raw=max(0.0, self.centroid_sf_raw_min - 0.05),
                executor=b133_pool,
                parsed_cache=b133_cache,
                sf0_cache=b133_sf0,
            )
        finally:
            if b133_pool is not None:
                b133_pool.shutdown(wait=True)

        s98_meta = pl.read_parquet(self.bench_main_dir / "metadata.parquet").filter(
            pl.col("true_zero_leak")
        )
        if self.limit > 0:
            s98_meta = s98_meta.head(self.limit)
        s98_mids = s98_meta["molecule_id"].to_list()
        s98_mid_set = set(s98_mids)

        s98_sub_df = pl.read_csv(
            self.s98_dir / "submission-s98.csv",
            schema_overrides={"molecule_id": pl.String, "smiles": pl.String},
        ).filter(pl.col("molecule_id").is_in(s98_mids))
        s98_sub_lists: dict[str, list[str]] = {
            mid: [s for s in (smis or "").split(";") if s]
            for mid, smis in zip(
                s98_sub_df["molecule_id"].to_list(), s98_sub_df["smiles"].to_list(), strict=True
            )
        }

        s98_mols = pl.read_parquet(self.s98_dir / "work-0/molecules.parquet")["molecule_id"].to_list()
        s98_pos = {m: idx for idx, m in enumerate(s98_mols)}
        probs_acc = np.zeros((len(s98_mols), 4096), dtype=np.float32)
        for u in range(5):
            p_u = np.load(self.s98_dir / f"work-{u}/packs/joint/probabilities.npy")
            probs_acc += p_u[:, 1, :].astype(np.float32) / 5.0

        sp_df = pl.read_parquet(self.s98_dir / "work-0/packs/joint/spectral-class2.parquet")
        lib_max_s98: dict[str, float] = {}
        for mid, scores in zip(
            sp_df["molecule_id"].to_list(), sp_df["spectral_scores"].to_list(), strict=True
        ):
            lib_max_s98[mid] = float(max(scores)) if scores else 0.0

        t_idx = time.perf_counter()
        ref_unmasked = FastRefIndex(ref_f, ref_bits, ref_off, ref_smi, ref_ik, ref_mk, set())
        ref_index_init_s = round(time.perf_counter() - t_idx, 2)
        rg_unmasked: RGroupIndex | None = None
        rg_load_s = 0.0
        if self.graft_quota > 0:
            rg_unm_path = self.out / "rgroups_rh_228k_unmasked.npz"
            if not rg_unm_path.exists():
                rg_tmp = RGroupIndex.build_from_smiles(
                    ref_smi, min_count=2, workers=self.workers, stride=3
                )
                rg_tmp.save(rg_unm_path)
            t_rgl = time.perf_counter()
            rg_unmasked = RGroupIndex.load(rg_unm_path)
            rg_load_s = round(time.perf_counter() - t_rgl, 2)
        q_s98 = _load_specflux_queries((self.bench_main_dir / "test.parquet",), s98_mid_set)

        s98_specs: list[dict] = []
        s98_source_map = {m: m for m in s98_mids}
        t_s_prep = time.perf_counter()
        for mid in s98_mids:
            p_vec = probs_acc[s98_pos[mid]]
            sub_smis = s98_sub_lists.get(mid, [])
            if not sub_smis:
                continue
            top_mol = Chem.MolFromSmiles(sub_smis[0])
            if top_mol is None:
                continue
            pf0_t = _safe_formula_counts(top_mol)
            if pf0_t is None:
                continue
            target_mf = rdMolDescriptors.CalcMolFormula(top_mol)

            excl_smis: list[str] = []
            same_seeds = []
            seen_s = set()
            for s in sub_smis:
                cm = Chem.MolFromSmiles(s)
                if cm is None:
                    continue
                Chem.RemoveStereochemistry(cm)
                cs = Chem.MolToSmiles(cm, isomericSmiles=False)
                excl_smis.append(cs)
                if (
                    len(same_seeds) < self.s98_max_seeds
                    and rdMolDescriptors.CalcMolFormula(cm) == target_mf
                    and cs not in seen_s
                ):
                    same_seeds.append((cs, "s98_list"))
                    seen_s.add(cs)

            delta_seeds = ref_unmasked.select_per_delta(
                p_vec,
                pf0_t,
                per_delta_cos=self.per_delta_cos,
                per_delta_bern=self.per_delta_bern,
            )
            alt_same_seeds_s98: list[str] = []
            alt_delta_seeds_s98: list[tuple[str, str, str]] = []
            alt_counts: dict[tuple[int, ...], list[str]] = {}
            for s in sub_smis[1:15]:
                cm2 = Chem.MolFromSmiles(s)
                if cm2 is None:
                    continue
                pf1_t = _safe_formula_counts(cm2)
                if pf1_t is not None and pf1_t != pf0_t:
                    Chem.RemoveStereochemistry(cm2)
                    alt_counts.setdefault(pf1_t, []).append(
                        Chem.MolToSmiles(cm2, isomericSmiles=False)
                    )
            for pf1_t, s_list in alt_counts.items():
                if len(s_list) >= 2:
                    alt_same_seeds_s98 = s_list[:5]
                    alt_mf = _formula_str_from_vec(np.asarray(pf1_t))
                    for dsmi, dname in ref_unmasked.select_per_delta(
                        p_vec,
                        pf1_t,
                        per_delta_cos=2,
                        per_delta_bern=2,
                        sec_cos=0,
                        sec_bern=0,
                        deltas=CORE_DELTAS,
                    ):
                        alt_delta_seeds_s98.append((dsmi, dname, alt_mf))
                    break

            s98_specs.append(
                {
                    "mid": mid,
                    "target_mf": target_mf,
                    "pf0": pf0_t,
                    "pred_fp": p_vec,
                    "queries": q_s98.get(mid, []),
                    "same_seeds": same_seeds,
                    "excl_smis": excl_smis,
                    "base_bern_smis": sub_smis[:6],
                    "alt_same_seeds": alt_same_seeds_s98,
                    "delta_seeds": delta_seeds,
                    "alt_delta_seeds": alt_delta_seeds_s98,
                }
            )

        if rg_unmasked is not None and s98_specs:
            need_s98 = [
                k
                for k, ms in enumerate(s98_specs)
                if ref_unmasked.max_same_cos(ms["pred_fp"], ms["pf0"]) < self.graft_max_db_cos
            ]
            if need_s98:
                s98_donors = ref_unmasked.retrieve_graft_donors(
                    [s98_specs[k]["pred_fp"] for k in need_s98],
                    k_cos=self.graft_k_cos,
                    k_rec=self.graft_k_rec,
                    k_bern=self.graft_k_bern,
                )
                for k, donors in zip(need_s98, s98_donors, strict=True):
                    s98_specs[k]["graft_donors"] = donors

        s98_prep_s = round(time.perf_counter() - t_s_prep, 2)
        t_s98_pool = time.perf_counter()
        s98_cache: dict[str, tuple[object, object]] = {}
        s98_sf0: dict[str, dict[str, float]] = {}
        s98_pool = create_specsearch_pool(sf_pred, workers=self.workers, rg_index=rg_unmasked)
        s98_pool_init_s = round(time.perf_counter() - t_s98_pool, 2)
        try:
            s98_ss, s98_stats = run_specsearch_batch(
                s98_specs,
                sf_pred,
                workers=self.workers,
                d1_budget=self.d1_budget,
                bo_quota=self.bo_quota,
                alt_quota=self.alt_quota,
                graft_quota=self.graft_quota,
                top_k_out=self.top_k_out,
                use_missing_token=self.use_missing_token,
                rg_index=rg_unmasked,
                executor=s98_pool,
                parsed_cache=s98_cache,
                min_d_bern=self.min_d_bern,
                sf0_cache=s98_sf0,
            )
            s98_open_specs = [ms for ms in s98_specs if lib_max_s98.get(ms["mid"], 0.0) < 0.90]
            s98_sf5_n, s98_sf5_cpu_s, s98_sf5_gpu_s = rescore_finalists_multifold(
                s98_open_specs,
                s98_ss,
                sf_pred,
                model_indices=[0, 1, 2, 3, 4],
                min_sf1_delta=min(self.crv2_sf_prefilter - 0.05, -0.05),
                workers=self.workers,
                use_missing_token=self.use_missing_token,
                min_sf1_raw=max(0.0, self.min_sf_raw - 0.05),
                min_d_bern=self.min_d_bern,
                graft_sf1_min=self.graft_sf_min,
                centroid_min_seeds=self.centroid_min_seeds,
                centroid_min_s98=self.centroid_min_s98,
                centroid_min_w_inv=self.centroid_min_w_inv,
                centroid_min_sf1_raw=max(0.0, self.centroid_sf_raw_min - 0.05),
                executor=s98_pool,
                parsed_cache=s98_cache,
                sf0_cache=s98_sf0,
            )
        finally:
            if s98_pool is not None:
                s98_pool.shutdown(wait=True)

        del sf_pred
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        max_ss_grp = self.top_k_out + (3 if self.graft_quota > 0 else 0)
        b133_groups, b133_grp_s = _build_joint_groups(
            [x["mid"] for x in b133_items],
            b133_source_map,
            b133_base_lists,
            b133_ss,
            e180_only,
            max_ss_per_group=max_ss_grp,
            min_sf_delta_for_crv2=self.crv2_sf_prefilter,
            min_db_rivals=self.min_db_rivals,
            graft_sf_min=self.graft_sf_min,
            min_sf_raw=self.min_sf_raw,
            min_d_bern=self.min_d_bern,
            centroid_min_seeds=self.centroid_min_seeds,
            centroid_min_s98=self.centroid_min_s98,
            centroid_min_w_inv=self.centroid_min_w_inv,
            centroid_sf_raw_min=self.centroid_sf_raw_min,
        )
        b133_cr_specs = _load_crv2_spectra(b133_spec_paths, {x["source"] for x in b133_items})
        b133_scores_f0, b133_cr_f0_s, b133_cr_inf_s = _score_groups_crv2(
            b133_groups, b133_cr_specs, self.crv2_dir, (0,), device
        )

        b133_tz_mids = [ms["mid"] for ms in b133_tz_specs]
        b133_tz5_groups, _ = _build_joint_groups(
            b133_tz_mids,
            b133_source_map,
            b133_base_lists,
            b133_ss_tz5,
            e180_only,
            max_ss_per_group=max_ss_grp,
            min_sf_delta_for_crv2=self.crv2_sf_prefilter,
            min_db_rivals=self.min_db_rivals,
            graft_sf_min=self.graft_sf_min,
            min_sf_raw=self.min_sf_raw,
            min_d_bern=self.min_d_bern,
            centroid_min_seeds=self.centroid_min_seeds,
            centroid_min_s98=self.centroid_min_s98,
            centroid_min_w_inv=self.centroid_min_w_inv,
            centroid_sf_raw_min=self.centroid_sf_raw_min,
        )
        b133_scores_tz5, _, _ = _score_groups_crv2(
            b133_tz5_groups, b133_cr_specs, self.crv2_dir, (0, 1, 2, 3, 4), device
        )

        s98_open_mids = [m for m in s98_mids if lib_max_s98.get(m, 0.0) < 0.90]
        s98_groups, s98_grp_s = _build_joint_groups(
            s98_open_mids,
            s98_source_map,
            s98_sub_lists,
            s98_ss,
            e180_only,
            max_ss_per_group=max_ss_grp,
            min_sf_delta_for_crv2=self.crv2_sf_prefilter,
            min_db_rivals=self.min_db_rivals,
            graft_sf_min=self.graft_sf_min,
            min_sf_raw=self.min_sf_raw,
            min_d_bern=self.min_d_bern,
            centroid_min_seeds=self.centroid_min_seeds,
            centroid_min_s98=self.centroid_min_s98,
            centroid_min_w_inv=self.centroid_min_w_inv,
            centroid_sf_raw_min=self.centroid_sf_raw_min,
        )
        s98_cr_specs = _load_crv2_spectra((self.bench_main_dir / "test.parquet",), s98_mid_set)
        s98_scores_5f, s98_cr_5f_s, s98_cr_inf_s = _score_groups_crv2(
            s98_groups, s98_cr_specs, self.crv2_dir, (0, 1, 2, 3, 4), device
        )
        s98_cr_asm_s = _LAST_CRV2_ASM_S[0]

        def collect_best_by_mol(groups: list[dict], scores_map: dict) -> dict[str, list[dict]]:
            by_mid: dict[str, list[dict]] = {}
            for g in groups:
                sc = scores_map.get((g["mid"], g["group_id"]))
                if sc is None:
                    continue
                n_db = g["n_db"]
                db_best = float(max(sc[:n_db]))
                for off, meta in enumerate(g["ss_meta"]):
                    cr_val = float(sc[n_db + off])
                    rec = dict(meta)
                    rec["cr_val"] = cr_val
                    rec["db_best_cr"] = db_best
                    rec["rel_margin"] = cr_val - db_best
                    by_mid.setdefault(g["mid"], []).append(rec)
            return by_mid

        b133_scored = collect_best_by_mol(b133_groups, b133_scores_f0)
        b133_tz5_scored = collect_best_by_mol(b133_tz5_groups, b133_scores_tz5)
        s98_scored = collect_best_by_mol(s98_groups, s98_scores_5f)

        s98_meta_rows = {r["molecule_id"]: r for r in s98_meta.iter_rows(named=True)}
        s98_truth_keys: dict[str, set[str]] = {}
        s98_base_mrr: dict[str, float] = {}
        for mid, row in s98_meta_rows.items():
            tks = {
                k
                for k in (row.get("metric_key"), row.get("raw_ik14"), row.get("metric_key_rdkit26"))
                if k
            }
            s98_truth_keys[mid] = tks
            s98_base_mrr[mid] = _mrr25_of(s98_sub_lists.get(mid, []), tks)

        b133_misses = [x for x in b133_items if x["mid"] not in base_union]
        guided_hits = 0
        guided_by_bucket: dict[str, int] = {}
        guided_hit_audit = []
        for x in b133_misses:
            mid = x["mid"]
            tkeys = b133_truth_keys[mid]
            hits_here = [c for c in b133_ss.get(mid, []) if _matches_truth(c["smiles"], tkeys)]
            if hits_here:
                guided_hits += 1
                guided_by_bucket[x["tag"]] = guided_by_bucket.get(x["tag"], 0) + 1
                h0 = hits_here[0]
                cr_matches = [
                    c for c in b133_scored.get(mid, []) if _matches_truth(c["smiles"], tkeys)
                ]
                guided_hit_audit.append(
                    {
                        "mid": mid,
                        "tag": x["tag"],
                        "src": h0["src"],
                        "op": h0["op"],
                        "sf_delta": round(h0["sf_delta"], 3),
                        "cr_rel_margin": round(cr_matches[0]["rel_margin"], 3) if cr_matches else None,
                    }
                )

        sfx_pq = f"_limit{self.limit}" if self.limit > 0 else f"_{self.report_tag}"
        b133_flat_rows = []
        for x in b133_misses:
            mid = x["mid"]
            tkeys = b133_truth_keys[mid]
            for c in b133_scored.get(mid, []):
                b133_flat_rows.append(
                    {
                        "mid": mid,
                        "tag": x["tag"],
                        "smiles": c["smiles"],
                        "is_truth": _matches_truth(c["smiles"], tkeys),
                        "src": c["src"],
                        "op": c["op"],
                        "sub": c["sub"],
                        "n_seeds": int(c["n_seeds"]),
                        "n_s98": int(c.get("n_s98", 0)),
                        "w_inv": float(c.get("w_inv", 0.0)),
                        "sf_raw": float(c["sf_raw"]),
                        "sf_delta": float(c["sf_delta"]),
                        "cr_val": float(c["cr_val"]),
                        "db_best_cr": float(c["db_best_cr"]),
                        "rel_margin": float(c["rel_margin"]),
                        "fp_bern": float(c["fp_bern"]),
                    }
                )
        if b133_flat_rows:
            pl.DataFrame(b133_flat_rows).write_parquet(self.out / f"b133_scored{sfx_pq}.parquet")

        b133_tz5_rows = []
        for x in b133_misses:
            if x["tag"] not in ("in86_tz_np", "out86_tz"):
                continue
            mid = x["mid"]
            tkeys = b133_truth_keys[mid]
            for c in b133_tz5_scored.get(mid, []):
                b133_tz5_rows.append(
                    {
                        "mid": mid,
                        "tag": x["tag"],
                        "smiles": c["smiles"],
                        "is_truth": _matches_truth(c["smiles"], tkeys),
                        "src": c["src"],
                        "op": c["op"],
                        "sf_delta": float(c["sf_delta"]),
                        "rel_margin": float(c["rel_margin"]),
                    }
                )
        if b133_tz5_rows:
            pl.DataFrame(b133_tz5_rows).write_parquet(self.out / f"b133_tz5_scored{sfx_pq}.parquet")

        s98_flat_rows = []
        for mid in s98_mids:
            row = s98_meta_rows[mid]
            is_open = lib_max_s98.get(mid, 0.0) < 0.90
            in86 = bool(row["in_86m_pool_rdkit26"])
            for c in s98_scored.get(mid, []):
                is_hit = (c["key"] in s98_truth_keys[mid]) or (c["raw_ik14"] in s98_truth_keys[mid])
                s98_flat_rows.append(
                    {
                        "mid": mid,
                        "in86": in86,
                        "is_open": is_open,
                        "smiles": c["smiles"],
                        "is_truth": is_hit,
                        "src": c["src"],
                        "op": c["op"],
                        "n_seeds": int(c.get("n_seeds", 0)),
                        "n_s98": int(c.get("n_s98", 0)),
                        "w_inv": float(c.get("w_inv", 0.0)),
                        "sf_raw": float(c["sf_raw"]),
                        "sf_delta": float(c["sf_delta"]),
                        "cr_val": float(c["cr_val"]),
                        "db_best_cr": float(c["db_best_cr"]),
                        "rel_margin": float(c["rel_margin"]),
                    }
                )
        if s98_flat_rows:
            pl.DataFrame(s98_flat_rows).write_parquet(self.out / f"s98_scored{sfx_pq}.parquet")

        pick_kc: dict[str, tuple[str | None, str | None]] = {}

        def pick_best(
            rows: list[dict], sf_min: float, tau: float, base_smis: list[str] | None = None
        ) -> dict | None:
            def rank_key(r: dict) -> tuple:
                return (
                    -(r["rel_margin"] + 6.0 * r["sf_delta"] + 0.1 * float(r.get("d_bern_max", 0.0))),
                    -r["sf_raw"],
                    -r["n_seeds"],
                    str(r["smiles"]),
                )

            def first_novel(pool: list[dict]) -> dict | None:
                pool.sort(key=rank_key)
                for c in pool:
                    if base_smis is not None and _is_base_tautomer_dup(c, base_smis, pick_kc):
                        continue
                    return c
                return None

            t1 = [
                c
                for c in rows
                if c["op"] != "rgroup_graft"
                and c["rel_margin"] >= tau
                and c["sf_delta"] >= sf_min
                and c["sf_raw"] >= self.min_sf_raw
                and float(c.get("d_bern_max", 0.0)) >= self.min_d_bern
            ]
            if t1:
                got = first_novel(t1)
                if got is not None:
                    return got
            t1_b = (
                [
                    c
                    for c in rows
                    if c["op"] != "rgroup_graft"
                    and int(c.get("n_seeds", 1)) >= self.centroid_min_seeds
                    and int(c.get("n_s98", 0)) >= self.centroid_min_s98
                    and float(c.get("w_inv", 0.0)) >= self.centroid_min_w_inv
                    and c["rel_margin"] >= -1.00
                    and c["sf_delta"] >= -0.05
                    and c["sf_raw"] >= self.centroid_sf_raw_min
                    and float(c.get("d_bern_max", 0.0)) >= self.min_d_bern
                ]
                if self.centroid_min_seeds > 0
                else []
            )
            if t1_b:
                got = first_novel(t1_b)
                if got is not None:
                    return got
            t2 = [
                c
                for c in rows
                if c["op"] == "rgroup_graft"
                and c["rel_margin"] >= tau
                and c["sf_delta"] >= max(sf_min, self.graft_sf_min)
                and c["sf_raw"] >= self.min_sf_raw
                and float(c.get("d_bern_max", 0.0)) >= self.min_d_bern
            ]
            return first_novel(t2) if t2 else None

        sweep_rows = []
        for sf_min in (0.0, 0.02, 0.06, 0.12, 0.20):
            for tau in (0.0, 0.05, 0.15, 0.25, 0.40, 0.65):
                b133_added = 0
                b133_added_pf0 = 0
                b133_added_by_bucket: dict[str, int] = {}
                b133_fired_misses = 0
                b133_hit_details = []
                for x in b133_misses:
                    mid = x["mid"]
                    tkeys = b133_truth_keys[mid]
                    pick = pick_best(b133_scored.get(mid, []), sf_min, tau, b133_base_lists.get(mid))
                    if pick is None:
                        continue
                    b133_fired_misses += 1
                    if _matches_truth(pick["smiles"], tkeys):
                        b133_added += 1
                        if pick["src"] != "db_delta_pf1":
                            b133_added_pf0 += 1
                        b133_added_by_bucket[x["tag"]] = b133_added_by_bucket.get(x["tag"], 0) + 1
                        b133_hit_details.append(
                            {
                                "mid": mid,
                                "tag": x["tag"],
                                "src": pick["src"],
                                "op": pick["op"],
                                "rel_margin": round(pick["rel_margin"], 3),
                                "sf_delta": round(pick["sf_delta"], 3),
                            }
                        )

                tz5_added = 0
                tz5_hits = []
                for x in b133_misses:
                    if x["tag"] not in ("in86_tz_np", "out86_tz"):
                        continue
                    mid = x["mid"]
                    tkeys = b133_truth_keys[mid]
                    pick5 = pick_best(b133_tz5_scored.get(mid, []), sf_min, tau, b133_base_lists.get(mid))
                    if pick5 is not None and _matches_truth(pick5["smiles"], tkeys):
                        tz5_added += 1
                        tz5_hits.append(mid)

                s98_open = 0
                s98_fires_all = 0
                s98_ff_all = 0
                s98_ff_in86 = 0
                s98_ff_out86 = 0
                s98_hits_new = 0
                dmrr_sum = 0.0
                wins = 0
                losses = 0
                n_in86 = 0
                n_out86 = 0
                for mid in s98_mids:
                    row = s98_meta_rows[mid]
                    in86 = bool(row["in_86m_pool_rdkit26"])
                    if in86:
                        n_in86 += 1
                    else:
                        n_out86 += 1
                    if lib_max_s98.get(mid, 0.0) >= 0.90:
                        continue
                    s98_open += 1
                    pick = pick_best(s98_scored.get(mid, []), sf_min, tau, s98_sub_lists.get(mid))
                    if pick is None:
                        continue
                    s98_fires_all += 1
                    old_list = s98_sub_lists[mid]
                    new_list = (old_list[:2] + [pick["smiles"]] + old_list[2:])[:25]
                    dm = _mrr25_of(new_list, s98_truth_keys[mid]) - s98_base_mrr[mid]
                    dmrr_sum += dm
                    is_hit = (pick["key"] in s98_truth_keys[mid]) or (
                        pick["raw_ik14"] in s98_truth_keys[mid]
                    )
                    if is_hit:
                        s98_hits_new += 1
                    else:
                        s98_ff_all += 1
                        if in86:
                            s98_ff_in86 += 1
                        else:
                            s98_ff_out86 += 1
                    if dm > 1e-9:
                        wins += 1
                    elif dm < -1e-9:
                        losses += 1

                n_s98 = max(len(s98_mids), 1)
                sweep_rows.append(
                    {
                        "sf_delta_min": sf_min,
                        "cr_rel_tau": tau,
                        "b133_added_r3_hits": b133_added,
                        "b133_added_pf0_only": b133_added_pf0,
                        "b133_fired_misses": b133_fired_misses,
                        "b133_added_by_bucket": b133_added_by_bucket,
                        "b133_tz5_hits": tz5_added,
                        "b133_tz5_mids": tz5_hits,
                        "s98_open": s98_open,
                        "s98_fires": s98_fires_all,
                        "s98_ff_per_100": round(100.0 * s98_ff_all / n_s98, 2),
                        "s98_ff_in86_per_100": round(100.0 * s98_ff_in86 / max(n_in86, 1), 2),
                        "s98_ff_out86_per_100": round(100.0 * s98_ff_out86 / max(n_out86, 1), 2),
                        "s98_new_hits": s98_hits_new,
                        "s98_dmrr25": round(dmrr_sum / n_s98, 5),
                        "s98_wins": wins,
                        "s98_losses": losses,
                        "b133_hit_details": b133_hit_details,
                    }
                )

        n_s98_specs = max(len(s98_specs), 1)
        n_s98_open = max(len(s98_open_specs), 1)
        cpu_s_per_mol = (
            (s98_prep_s + s98_stats["d1_cpu_s"] + s98_stats["sf_cpu_s"]) / n_s98_specs
            + (s98_sf5_cpu_s + s98_grp_s + s98_cr_asm_s) / n_s98_open
        )
        gpu_s_per_mol = (
            s98_stats["sf_gpu_s"] / n_s98_specs
            + (s98_sf5_gpu_s + s98_cr_inf_s) / n_s98_open
        )
        proj_1400_xeon_2xt4_min = round(
            (
                1400.0 * (2.5 * cpu_s_per_mol + 1.0 * gpu_s_per_mol)
                + (ref_index_init_s + rg_load_s + s98_pool_init_s) * 2.5
                + 30.0
            )
            / 60.0,
            2,
        )

        report = {
            "config": {
                "workers": self.workers,
                "limit": self.limit,
                "s98_max_seeds": self.s98_max_seeds,
                "d1_budget": self.d1_budget,
                "bo_quota": self.bo_quota,
                "alt_quota": self.alt_quota,
                "graft_quota": self.graft_quota,
                "graft_k_cos": self.graft_k_cos,
                "graft_k_rec": self.graft_k_rec,
                "graft_k_bern": self.graft_k_bern,
                "graft_max_db_cos": self.graft_max_db_cos,
                "graft_sf_min": self.graft_sf_min,
                "top_k_out": self.top_k_out,
                "per_delta_cos": self.per_delta_cos,
                "per_delta_bern": self.per_delta_bern,
                "crv2_sf_prefilter": self.crv2_sf_prefilter,
                "centroid_min_seeds": self.centroid_min_seeds,
                "centroid_min_s98": self.centroid_min_s98,
                "centroid_min_w_inv": self.centroid_min_w_inv,
                "centroid_sf_raw_min": self.centroid_sf_raw_min,
                "use_missing_token": self.use_missing_token,
                "report_tag": self.report_tag,
            },
            "timing": {
                "total_s": round(time.perf_counter() - t_all, 2),
                "ref_index_init_s": ref_index_init_s,
                "rg_load_s": rg_load_s,
                "b133_prep_s": b133_prep_s,
                "b133_search": b133_stats,
                "b133_tz5_mols": b133_tz5_n,
                "b133_tz5_cpu_s": b133_tz5_cpu_s,
                "b133_tz5_gpu_s": b133_tz5_gpu_s,
                "b133_group_build_s": b133_grp_s,
                "b133_crv2_f0_s": b133_cr_f0_s,
                "b133_crv2_f0_infer_s": b133_cr_inf_s,
                "s98_prep_s": s98_prep_s,
                "s98_pool_init_s": s98_pool_init_s,
                "s98_search": s98_stats,
                "s98_sf5_mols": s98_sf5_n,
                "s98_sf5_cpu_s": s98_sf5_cpu_s,
                "s98_sf5_gpu_s": s98_sf5_gpu_s,
                "s98_group_build_s": s98_grp_s,
                "s98_crv2_5f_s": s98_cr_5f_s,
                "s98_crv2_5f_infer_s": s98_cr_inf_s,
                "s98_cpu_s_per_mol_local": round(cpu_s_per_mol, 4),
                "s98_gpu_s_per_mol_local": round(gpu_s_per_mol, 4),
                "proj_1400_open_2xt4_honest_min": proj_1400_xeon_2xt4_min,
                "mem_avail_gib": round(_mem_avail_gib(), 2),
            },
            "bench133_guided": {
                "n_items": len(b133_items),
                "base_union_hits": len(base_union),
                "n_misses": len(b133_misses),
                "guided_top8_hits_on_misses": guided_hits,
                "guided_by_bucket": guided_by_bucket,
                "guided_hit_audit": guided_hit_audit,
                "crv2_groups": len(b133_groups),
            },
            "s98_baseline": {
                "n_tz": len(s98_mids),
                "base_mrr25": round(float(np.mean(list(s98_base_mrr.values()))), 5),
                "crv2_groups": len(s98_groups),
            },
            "sweep": sweep_rows,
        }

        (self.out / f"stage1_report{sfx_pq}.json").write_text(json.dumps(report, indent=2) + "\n")
        compact = {k: v for k, v in report.items() if k != "sweep"}
        compact["sweep_summary"] = [
            {k: v for k, v in r.items() if k != "b133_hit_details"} for r in sweep_rows
        ]
        print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    CliApp.run(Stage1BenchCLI)
