import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_features
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.training import instrument_class
from enveda_casmi.iceberg.model import Iceberg, predict_spectra
from enveda_casmi.inference.forward_rerank import match_statistics
from enveda_casmi.inference.ranker_iceberg import (
    ICEBERG_ADDUCTS,
    ICEBERG_INSTRUMENTS,
    ICEBERG_RANGE,
    combined,
)

RDLogger.DisableLog("rdApp.*")

SUM_CE = (20.0, 40.0, 60.0)
TWO_CE = (20.0, 40.0)
LOG4 = math.log(4.0)


def _ce_bucket(energy: float) -> float | None:
    if energy <= 0 or not math.isfinite(energy):
        return None
    val = float(np.round(energy / 5.0) * 5.0)
    return float(np.clip(max(val, 5.0), *ICEBERG_RANGE))


def _prep_query(
    mz: np.ndarray,
    it: np.ndarray,
    floor: float = 0.002,
    topk: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    if len(mz) == 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    mx = float(it.max())
    if mx <= 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    keep = np.flatnonzero(it >= floor * mx)
    if len(keep) == 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    if len(keep) > topk:
        keep = keep[np.argsort(it[keep])[-topk:]]
        keep = np.sort(keep)
    om = mz[keep].astype(np.float64)
    oi = it[keep].astype(np.float64)
    p = oi / float(oi.sum())
    pos = p > 0
    ent = -float((p[pos] * np.log(p[pos])).sum())
    if ent < 3.0:
        p = np.power(p, 0.25 + 0.25 * ent)
        s2 = float(p.sum())
        if s2 > 0:
            p = p / s2
    return om, p


def _entropy_sim_20ppm(
    qmz: np.ndarray,
    qp: np.ndarray,
    cmz: np.ndarray,
    cp: np.ndarray,
    tol: float = 0.01,
    ppm_tol: float = 20.0,
) -> float:
    n = len(qmz)
    m = len(cmz)
    if n == 0 or m == 0:
        return 0.0
    sa = -float((qp[qp > 0] * np.log(qp[qp > 0])).sum())
    sb = -float((cp[cp > 0] * np.log(cp[cp > 0])).sum())
    sab = 0.0
    i = 0
    j = 0
    while i < n and j < m:
        t = max(tol, qmz[i] * ppm_tol * 1e-6)
        d = qmz[i] - cmz[j]
        if d < -t:
            v = qp[i] * 0.5
            i += 1
        elif d > t:
            v = cp[j] * 0.5
            j += 1
        else:
            v = (qp[i] + cp[j]) * 0.5
            i += 1
            j += 1
        if v > 0:
            sab -= v * math.log(v)
    while i < n:
        v = qp[i] * 0.5
        if v > 0:
            sab -= v * math.log(v)
        i += 1
    while j < m:
        v = cp[j] * 0.5
        if v > 0:
            sab -= v * math.log(v)
        j += 1
    s = 1.0 - (2.0 * sab - sa - sb) / LOG4
    if s < 1e-9:
        return 0.0
    if s > 1.0:
        return 1.0
    return float(s)


def _clean_ice_query(
    mz_raw: np.ndarray,
    it_raw: np.ndarray,
    prec: float,
    floor: float = 0.001,
    topk: int = 512,
    max_over_prec: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    valid = (mz_raw > 0) & (mz_raw <= prec + max_over_prec) & np.isfinite(mz_raw) & np.isfinite(it_raw) & (it_raw > 0)
    mz = mz_raw[valid]
    it = it_raw[valid]
    if len(mz) == 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    mx = float(it.max())
    if mx <= 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    keep = np.flatnonzero(it >= floor * mx)
    if len(keep) > topk:
        keep = keep[np.argsort(it[keep])[-topk:]]
    om = mz[keep].astype(np.float64)
    oi = (it[keep] / mx).astype(np.float64)
    order = np.argsort(om)
    return _prep_query(om[order], oi[order], 0.002, 256)


def _load_queries(
    data_root: Path, molecule_ids: list[str]
) -> dict[str, list[tuple]]:
    rows = spectrum_features(
        pl.read_parquet(
            data_root / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
        ).filter(pl.col("adduct").is_in(ICEBERG_ADDUCTS))
    )
    found: dict[str, list[tuple]] = {mid: [] for mid in molecule_ids}
    for mid, mzs_raw, hts_raw, prec, energy, adduct, inst_raw, tims in zip(
        rows["molecule_id"].to_list(),
        rows["ms2_mzs"].to_list(),
        rows["ms2_normalized_intensities"].to_list(),
        rows["precursor_mz"].to_list(),
        rows["energy"].to_list(),
        rows["adduct"].to_list(),
        rows["instrument_type"].to_list(),
        rows["timstof"].to_list(),
        strict=True,
    ):
        if mid not in found or mzs_raw is None or hts_raw is None or prec is None:
            continue
        qm, qp = _clean_ice_query(
            np.asarray(mzs_raw, np.float64),
            np.asarray(hts_raw, np.float64),
            float(prec),
        )
        if len(qm) == 0:
            continue
        inst = instrument_class(inst_raw, bool(tims))
        if inst not in ICEBERG_INSTRUMENTS:
            inst = "Orbitrap"
        found[mid].append((qm, qp, float(energy), str(adduct), inst))
    return found


def _collect_bench_plans(
    subs: list[Path],
    data_root: Path,
    fcache: dict[str, str],
    cscache: dict[str, str | None],
    mkcache: dict[str, str | None],
) -> tuple[dict[str, list[tuple]], dict[str, dict[str, tuple[str, str | None]]]]:
    cands_by_mid: dict[str, dict[str, tuple[str, str | None]]] = {}
    for sub_p in subs:
        if not sub_p.is_file():
            continue
        df = pl.read_csv(
            sub_p, schema_overrides={"molecule_id": pl.String, "smiles": pl.String}
        )
        for mid, raw in df.select("molecule_id", "smiles").iter_rows():
            mid_s = str(mid)
            top25 = [s for s in str(raw).split(";") if s][:25]
            fms = []
            for s in top25:
                if s not in fcache:
                    m = Chem.MolFromSmiles(s)
                    fcache[s] = rdmd.CalcMolFormula(m) if m is not None else ""
                fms.append(fcache[s])
            fc: dict[str, int] = {}
            for f in fms:
                if f:
                    fc[f] = fc.get(f, 0) + 1
            bucket = cands_by_mid.setdefault(mid_s, {})
            for s, f in zip(top25, fms):
                if not (f and fc.get(f, 0) >= 2):
                    continue
                if s in bucket:
                    continue
                if s not in cscache:
                    cscache[s] = canonical_smiles(s)
                if s not in mkcache:
                    mkcache[s] = metric_key(s)
                bucket[s] = (cscache[s] or "", mkcache[s])
    queries = _load_queries(data_root, sorted(cands_by_mid))
    return queries, cands_by_mid


def _predict_keys(
    weights: Path,
    keys: list[tuple[str, str, str, float]],
    batch: int,
    atoms: int,
    label: str,
) -> dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if not keys:
        return {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    model = Iceberg.load(weights, device)
    mzs, heights = predict_spectra(
        model,
        [k[0] for k in keys],
        [k[3] for k in keys],
        [k[1] for k in keys],
        [k[2] for k in keys],
        batch,
        True,
        atoms=atoms,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"[{label}] predicted {len(keys)} keys in {dt:.1f}s ({len(keys)/max(dt, 1e-6):.1f} keys/s)", flush=True)
    out = {}
    for idx, k in enumerate(keys):
        cnt = int((heights[idx] > 0).sum())
        mz = mzs[idx, :cnt].astype(np.float64)
        ht = heights[idx, :cnt].astype(np.float64)
        if cnt > 0:
            order = np.argsort(mz)
            mz, ht = mz[order], ht[order]
        pm, pp = _prep_query(mz, ht, 0.002, 256)
        out[k] = (mz, ht, pm, pp)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _score_spectrum_pred(
    qm: np.ndarray,
    qp: np.ndarray,
    adduct: str,
    inst: str,
    ce: float,
    cs: str,
    preds: dict,
    ces: tuple[float, ...],
) -> tuple[float, float, float] | None:
    eb = _ce_bucket(ce)
    if eb is not None:
        rec = preds.get((cs, adduct, inst, eb))
        if rec is None or len(rec[2]) == 0:
            return None
        ent20 = _entropy_sim_20ppm(qm, qp, rec[2], rec[3])
        st = match_statistics(qm, qp, rec[0], rec[1])
        return ent20, st[0], st[1]
    raw_parts = []
    e20_list = []
    for ev in ces:
        rec = preds.get((cs, adduct, inst, ev))
        if rec is not None and len(rec[0]) > 0:
            raw_parts.append((rec[0], rec[1] / max(float(rec[1].max()), 1e-12)))
            if len(rec[2]) > 0:
                e20_list.append(_entropy_sim_20ppm(qm, qp, rec[2], rec[3]))
    if len(raw_parts) != len(ces):
        return None
    cm, ch = combined(raw_parts)
    ch = ch / max(float(ch.max()), 1e-12)
    ord_c = np.argsort(cm)
    cm, ch = cm[ord_c], ch[ord_c]
    pm, pp = _prep_query(cm, ch, 0.002, 256)
    ent20 = _entropy_sim_20ppm(qm, qp, pm, pp)
    st = match_statistics(qm, qp, cm, ch)
    max_e20 = max(e20_list) if e20_list else ent20
    return ent20, max_e20, st[1]


class ScoreIcebergMultiCECLI(CLISettings):
    model_config = describe("Score multi-isomer top-25 candidates with plain-PyTorch ICEBERG (msg_all + 03d0610e)")

    out_dir: Path = Field(default=Path("outputs/experiments/forward-rerank-v2"))
    msg_weights: Path = Field(
        default=Path("outputs/experiments/forward-models/glacier-iceberg-released-blend/iceberg-released.pt")
    )
    ft_weights: Path = Field(default=Path("/tmp/iceberg_03d0610e/iceberg.pt"))
    batch: int = Field(default=64)
    atoms: int = Field(default=2048)
    recipe_check: bool = Field(default=False)
    profile_n: int = Field(default=0)
    skip_ft_mh_main: bool = Field(default=False)

    def cli_cmd(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        main_subs = [
            Path("outputs/experiments/team-merge/s98-bench-main/submission-s98.csv"),
            Path("outputs/teammate-kaggle/bench-main-root/working/submission_pre_icegl2.csv"),
            Path("outputs/experiments/team-merge/m3b-plus-s98/2_m3b.csv"),
            Path("outputs/experiments/team-merge/m3b-plus-s98/8_m3b.csv"),
        ]
        ead_subs = [
            Path("outputs/experiments/team-merge/s98-bench-ead/submission-s98.csv"),
            Path("outputs/teammate-kaggle/bench-ead-confirm-root/working/submission_pre_icegl2.csv"),
            Path("outputs/experiments/team-merge/gate4-ead-results/cand_b_m3b_rrf.csv"),
            Path("outputs/experiments/team-merge/gate4-ead-results/cand_c_m3b_triple_lock.csv"),
        ]
        fcache: dict[str, str] = {}
        cscache: dict[str, str | None] = {}
        mkcache: dict[str, str | None] = {}
        key_cache_p = Path("outputs/experiments/team-merge/key_cache.parquet")
        if key_cache_p.is_file():
            for s, k in pl.read_parquet(key_cache_p).select("smiles", "key").iter_rows():
                mkcache[str(s)] = str(k) if k is not None else None
        benches = {
            "main": _collect_bench_plans(
                main_subs, Path("outputs/experiments/team-merge/bench-main"), fcache, cscache, mkcache
            ),
        }
        if not self.recipe_check and self.profile_n == 0:
            benches["ead"] = _collect_bench_plans(
                ead_subs, Path("outputs/experiments/team-merge/bench-ead-confirm"), fcache, cscache, mkcache
            )

        if self.recipe_check:
            queries_m, cands_m = benches["main"]
            ice_pub = json.loads(
                Path("outputs/teammate-kaggle/bench-main-root/working/ice_work/ice_out.json").read_text()
            )
            missing_ce_mids = [
                mid
                for mid, qs in queries_m.items()
                if qs and all(q[2] <= 0 and q[3] == "[M+H]+" for q in qs) and ice_pub.get(mid)
            ]
            keys_check = sorted(
                {
                    (cs, q[3], q[4], ev)
                    for mid in missing_ce_mids
                    for _smi, (cs, _mk) in cands_m[mid].items()
                    if cs
                    for q in queries_m[mid]
                    for ev in (*SUM_CE, float(np.clip(np.round(q[2]), *ICEBERG_RANGE)) if q[2] > 0 else 20.0)
                    if ev in SUM_CE
                }
            )
            print(f"Recipe check: {len(missing_ce_mids)} missing-CE [M+H]+ mols, {len(keys_check)} unique keys")
            preds = _predict_keys(self.msg_weights, keys_check, self.batch, self.atoms, "msg_check")
            pairs_20_40, pairs_20_40_60, pairs_max3 = [], [], []
            for mid in missing_ce_mids:
                pub = ice_pub[mid]
                for smi, (cs, _mk) in cands_m[mid].items():
                    pv = pub.get(smi)
                    if pv is None or not cs:
                        continue
                    s2040 = [
                        _score_spectrum_pred(q[0], q[1], q[3], q[4], q[2], cs, preds, TWO_CE)
                        for q in queries_m[mid]
                    ]
                    s204060 = [
                        _score_spectrum_pred(q[0], q[1], q[3], q[4], q[2], cs, preds, SUM_CE)
                        for q in queries_m[mid]
                    ]
                    if all(x is not None for x in s2040) and all(x is not None for x in s204060):
                        v2040 = float(np.mean([x[0] for x in s2040]))
                        v3 = float(np.mean([x[0] for x in s204060]))
                        vmax = float(np.mean([x[1] for x in s204060]))
                        pairs_20_40.append((float(pv), v2040))
                        pairs_20_40_60.append((float(pv), v3))
                        pairs_max3.append((float(pv), vmax))
            for name, arr in [
                ("20+40 merge vs ice_out", pairs_20_40),
                ("20+40+60 merge vs ice_out", pairs_20_40_60),
                ("max(20,40,60) vs ice_out", pairs_max3),
            ]:
                a = np.array(arr)
                r = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
                mae = float(np.abs(a[:, 0] - a[:, 1]).mean())
                print(f"  {name}: n={len(a)}, r={r:.5f}, MAE={mae:.5f}")
            for ex_mid in ("ext_c22_casmi2022_318",):
                if ex_mid in cands_m:
                    pub = ice_pub.get(ex_mid, {})
                    print(f"  Sample {ex_mid}:")
                    for smi, (cs, _mk) in list(cands_m[ex_mid].items())[:5]:
                        q = queries_m[ex_mid][0]
                        r2 = _score_spectrum_pred(q[0], q[1], q[3], q[4], q[2], cs, preds, TWO_CE)
                        r3 = _score_spectrum_pred(q[0], q[1], q[3], q[4], q[2], cs, preds, SUM_CE)
                        print(f"    pub={pub.get(smi)} | 20+40={r2[0] if r2 else None:.4f} | 20+40+60={r3[0] if r3 else None:.4f}")
            return

        if self.profile_n > 0:
            keys_prof = sorted(
                {
                    (cs, q[3], q[4], _ce_bucket(q[2]) or 20.0)
                    for mid, qs in benches["main"][0].items()
                    for _smi, (cs, _mk) in benches["main"][1][mid].items()
                    if cs
                    for q in qs
                    if q[3] == "[M+H]+"
                }
            )[: self.profile_n]
            _predict_keys(self.msg_weights, keys_prof, self.batch, self.atoms, f"profile_{len(keys_prof)}")
            return

        msg_keys: set[tuple[str, str, str, float]] = set()
        ft_keys: set[tuple[str, str, str, float]] = set()
        for bname, (queries, cands) in benches.items():
            for mid, qs in queries.items():
                for cs, _mk in cands[mid].values():
                    if not cs:
                        continue
                    for _, _, ce, a, i in qs:
                        eb = _ce_bucket(ce)
                        ces = (eb,) if eb is not None else SUM_CE
                        if a in ("[M+H]+", "[M+Na]+"):
                            for ev in ces:
                                msg_keys.add((cs, a, i, ev))
                            if eb is None:
                                for ev in TWO_CE:
                                    msg_keys.add((cs, a, i, ev))
                        if a != "[M+H]+" or bname == "ead" or not self.skip_ft_mh_main:
                            for ev in ces:
                                ft_keys.add((cs, a, i, ev))

        print(f"Unique ICEBERG keys: released={len(msg_keys)}, finetuned={len(ft_keys)}", flush=True)
        msg_preds = _predict_keys(self.msg_weights, sorted(msg_keys), self.batch, self.atoms, "released")
        ft_preds = _predict_keys(self.ft_weights, sorted(ft_keys), self.batch, self.atoms, "finetuned")

        for bname, (queries, cands) in benches.items():
            rows = []
            for mid in sorted(cands):
                qs = queries.get(mid, [])
                if not qs:
                    continue
                for smi, (cs, mk) in cands[mid].items():
                    if not cs:
                        continue
                    msg_mh_e, msg_mh_2040_e, msg_mh_max_e, msg_mh_c = [], [], [], []
                    ft_all_e, ft_nomh_e, ft_mh_e = [], [], []
                    hyb_spec_e, hyb_spec_c = [], []
                    has_mh_q = any(q[3] == "[M+H]+" for q in qs)
                    for qm, qp, ce, a, i in qs:
                        r_ft = _score_spectrum_pred(qm, qp, a, i, ce, cs, ft_preds, SUM_CE)
                        if r_ft is not None:
                            ft_all_e.append(r_ft[0])
                            if a == "[M+H]+":
                                ft_mh_e.append(r_ft[0])
                            else:
                                ft_nomh_e.append(r_ft[0])
                        r_msg = None
                        if a in ("[M+H]+", "[M+Na]+"):
                            r_msg = _score_spectrum_pred(qm, qp, a, i, ce, cs, msg_preds, SUM_CE)
                            r_msg2 = _score_spectrum_pred(qm, qp, a, i, ce, cs, msg_preds, TWO_CE)
                            if r_msg is not None and a == "[M+H]+":
                                msg_mh_e.append(r_msg[0])
                                msg_mh_max_e.append(r_msg[1])
                                msg_mh_c.append(r_msg[2])
                            if r_msg2 is not None and a == "[M+H]+":
                                msg_mh_2040_e.append(r_msg2[0])
                        if a == "[M+H]+":
                            chosen = r_msg
                        else:
                            chosen = r_ft if r_ft is not None else r_msg
                        if chosen is not None:
                            hyb_spec_e.append(chosen[0])
                            hyb_spec_c.append(chosen[2])

                    hyb_mol_e = (
                        float(np.mean(msg_mh_e))
                        if has_mh_q and msg_mh_e
                        else (float(np.mean(ft_all_e)) if not has_mh_q and ft_all_e else None)
                    )
                    rows.append(
                        {
                            "molecule_id": mid,
                            "smiles": smi,
                            "metric_key": mk,
                            "msg_mh_ent": float(np.mean(msg_mh_e)) if msg_mh_e else None,
                            "msg_mh_ent_20_40": float(np.mean(msg_mh_2040_e)) if msg_mh_2040_e else None,
                            "msg_mh_max_ent": float(np.mean(msg_mh_max_e)) if msg_mh_max_e else None,
                            "msg_mh_cos": float(np.mean(msg_mh_c)) if msg_mh_c else None,
                            "ft_all_ent": float(np.mean(ft_all_e)) if ft_all_e else None,
                            "ft_nomh_ent": float(np.mean(ft_nomh_e)) if ft_nomh_e else None,
                            "ft_mh_ent": float(np.mean(ft_mh_e)) if ft_mh_e else None,
                            "hybrid_spec_ent": float(np.mean(hyb_spec_e)) if hyb_spec_e else None,
                            "hybrid_mol_ent": hyb_mol_e,
                            "hybrid_spec_cos": float(np.mean(hyb_spec_c)) if hyb_spec_c else None,
                        }
                    )
            out_p = self.out_dir / f"iceberg_scores_{bname}.parquet"
            pl.DataFrame(
                rows,
                schema_overrides={
                    "molecule_id": pl.String,
                    "smiles": pl.String,
                    "metric_key": pl.String,
                    "msg_mh_ent": pl.Float64,
                    "msg_mh_ent_20_40": pl.Float64,
                    "msg_mh_max_ent": pl.Float64,
                    "msg_mh_cos": pl.Float64,
                    "ft_all_ent": pl.Float64,
                    "ft_nomh_ent": pl.Float64,
                    "ft_mh_ent": pl.Float64,
                    "hybrid_spec_ent": pl.Float64,
                    "hybrid_mol_ent": pl.Float64,
                    "hybrid_spec_cos": pl.Float64,
                },
            ).write_parquet(out_p)
            print(f"Wrote {out_p} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    CliApp.run(ScoreIcebergMultiCECLI)
