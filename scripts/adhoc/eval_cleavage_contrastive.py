import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, DataStructs
from torch.utils.data import DataLoader

from enveda_casmi.chemistry import morgan_generator
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import MAX_GUESSES, parse_guesses, reciprocal_rank
from enveda_casmi.ranking.cleavage import (
    GRAPH_SCALARS,
    PEAKS,
    POINTWISE_PHYSICS,
    PPM_CLIP,
    cleavage_of,
)
from enveda_casmi.ranking.contrastive import (
    ContrastiveSettings,
    PointwiseCleavageScorer,
    binary_auroc,
)
from enveda_casmi.ranking.contrastive_data import (
    ContrastiveLists,
    ContrastiveStructures,
    assemble_pointwise,
    collate_eval,
    validation_batches_contrastive,
)
from enveda_casmi.ranking.dataset import (
    NO_RANK,
    assemble,
    collate,
    heavy_signature,
    molecule_spectra,
    regioisomers,
    transform_pairs,
)
from enveda_casmi.ranking.model import (
    MASKED,
    CleavageRanker,
    RankerSettings,
    cosine,
    list_losses,
    listed,
    ranks,
)
from scripts.adhoc.eval_cleavage_ranker import (
    BENCHES,
    blind,
    rank_of,
    s98_logprobs,
    s98_score,
    scaled,
    slice_masks,
)
from scripts.adhoc.eval_merge import _warm_key_cache

DEFAULT_DATA = Path("outputs/experiments/cleavage-contrastive/data-v1")
DEFAULT_CRV2 = Path("outputs/training/cleavage-ranker-v2/cleavage-ranker.pt")
DEFAULT_BENCH57_PARQUET = Path("outputs/experiments/specsearch/bench57_c3_v13.parquet")
DEFAULT_BENCH57_C2_PARQUET = Path("outputs/experiments/specsearch/bench57_c2_v13.parquet")
DEFAULT_BENCH57_GUARD = Path(
    "outputs/experiments/specsearch/bench57_real_s98_guard.json"
)
LISTS_PER_BATCH = 8
BENCH_MODES = ("real", "swapped", "blind")
FUSION_LAMBDAS = (0.0, 0.05, 0.10, 0.15, 0.25, 0.50)
FUSION_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def load_pointwise(path: Path, device: torch.device) -> PointwiseCleavageScorer:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    options = ContrastiveSettings.model_validate(saved["settings"]["model"])
    model = PointwiseCleavageScorer(
        options, pretrained=False, graph_config=saved.get("graph_config")
    )
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()


def load_crv2(path: Path, device: torch.device) -> CleavageRanker:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    options = RankerSettings.model_validate(saved["settings"]["model"])
    model = CleavageRanker(options, pretrained=False)
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()


def batch_to(batch: dict, device: torch.device) -> dict:
    return {
        name: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for name, value in batch.items()
    }


def score_lists_pointwise_detailed(
    model: PointwiseCleavageScorer,
    lists: list[tuple[list, dict]],
    device: torch.device,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    float,
]:
    raw_out, cal_out, bi_out, fcos_out, seconds = [], [], [], [], 0.0
    for start in range(0, len(lists), LISTS_PER_BATCH):
        chunk = lists[start : start + LISTS_PER_BATCH]
        items = [
            assemble_pointwise(cleavages, spectra, 0, False)
            for cleavages, spectra in chunk
        ]
        batch = batch_to(collate_eval(items), device)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            spec = model.encode_spectra(batch)
            cand_valid = batch["candidate_valid"]
            n_items, slots = cand_valid.shape
            rows = batch["valid_rows"]
            owner = batch["valid_owner"]
            _, atoms, edges, z_m = model.encode_graphs(
                batch["atoms"],
                batch["bonds"],
                batch["hydrogens"],
                batch["atom_mask"],
            )
            flat_scores, _, frag_strength = model.score_from_encoded(
                spec, owner, batch, atoms, edges, z_m
            )
            scores = listed(flat_scores, rows, n_items, slots).float()
            cal = model.calibrated(scores)
            bi_flat = (spec.z_s[owner] * z_m).sum(dim=-1).float()
            bi = listed(bi_flat, rows, n_items, slots).float()
            fvalid = batch["frag_valid"].float()
            fcos_flat = cosine(
                frag_strength.float() * fvalid,
                batch["frag_obs"].float() * fvalid,
            )
            fcos = listed(fcos_flat, rows, n_items, slots).float()
        torch.cuda.synchronize()
        seconds += time.perf_counter() - started
        for row, (cleavages, _) in enumerate(chunk):
            n = len(cleavages)
            raw_out.append(scores[row, :n].cpu().numpy())
            cal_out.append(cal[row, :n].cpu().numpy())
            bi_out.append(bi[row, :n].cpu().numpy())
            fcos_out.append(fcos[row, :n].cpu().numpy())
    return raw_out, cal_out, bi_out, fcos_out, seconds


def expand_cr_batch(pc_batch: dict) -> dict:
    cand_valid = pc_batch["candidate_valid"]
    items, slots = cand_valid.shape
    rows = pc_batch["valid_rows"]
    w = pc_batch["atoms"].shape[1]
    dev = cand_valid.device

    def scatter_grid(tensor: torch.Tensor, fill=0):
        out = torch.full(
            (items * slots, *tensor.shape[1:]), fill, dtype=tensor.dtype, device=dev
        )
        out[rows] = tensor
        return out.view(items, slots, *tensor.shape[1:])

    n_cand = pc_batch["atoms"].shape[0]
    exp0_mask = pc_batch["exp_k"] == 0
    ep = pc_batch["exp_pair"][exp0_mask]
    epk = pc_batch["exp_peak"][exp0_mask]
    eu = pc_batch["exp_u"][exp0_mask]
    eph = pc_batch["exp_phys"][exp0_mask]
    members_flat = torch.zeros((n_cand, PEAKS, w), dtype=torch.bool, device=dev)
    ends_flat = torch.full((n_cand, PEAKS, 2, 2), -1, dtype=torch.int16, device=dev)
    scalars_flat = torch.zeros(
        (n_cand, PEAKS, GRAPH_SCALARS), dtype=torch.float32, device=dev
    )
    phys_flat = torch.zeros(
        (n_cand, PEAKS, POINTWISE_PHYSICS), dtype=torch.float32, device=dev
    )
    phys_flat[:, :, 5] = PPM_CLIP
    exp_flat = torch.zeros((n_cand, PEAKS), dtype=torch.bool, device=dev)
    if ep.numel() > 0:
        members_flat[ep, epk] = pc_batch["u_members"][ep, eu]
        ends_flat[ep, epk] = pc_batch["u_ends"][ep, eu]
        scalars_flat[ep, epk] = pc_batch["u_scalars"][ep, eu]
        phys_flat[ep, epk] = eph
        exp_flat[ep, epk] = True
    phys = scatter_grid(phys_flat)
    exp0 = scatter_grid(exp_flat, False)
    explained = exp0.float()
    valid_c = cand_valid.float()
    share = (explained * valid_c[:, :, None]).sum(dim=1, keepdim=True) / valid_c.sum(
        dim=1, keepdim=True
    ).clamp(min=1)[:, :, None]
    kinds_oh = phys[..., 1:4]
    order_idx = torch.where(
        exp0,
        kinds_oh.argmax(dim=-1),
        torch.full_like(exp0, 3, dtype=torch.long),
    )
    order_masked = order_idx.masked_fill(~cand_valid[:, :, None], 3)
    best_ord = order_masked.min(dim=1, keepdim=True).values
    rel_ord = torch.where(best_ord < 3, (order_idx - best_ord).float() / 2.0, 0.0)
    phys14 = torch.cat(
        [phys, share.expand_as(explained).unsqueeze(-1), rel_ord.unsqueeze(-1)], dim=-1
    )
    return pc_batch | {
        "atoms": scatter_grid(pc_batch["atoms"]),
        "hydrogens": scatter_grid(pc_batch["hydrogens"]),
        "atom_mask": scatter_grid(pc_batch["atom_mask"], False),
        "bonds": scatter_grid(pc_batch["bonds"]),
        "frag_members": scatter_grid(pc_batch["frag_members"], False),
        "frag_ends": scatter_grid(pc_batch["frag_ends"], -1),
        "frag_scalars": scatter_grid(pc_batch["frag_scalars"]),
        "frag_valid": scatter_grid(pc_batch["frag_valid"], False),
        "frag_hit": scatter_grid(pc_batch["frag_hit"], False),
        "frag_obs": scatter_grid(pc_batch["frag_obs"]),
        "physics": phys14,
        "explained": exp0,
        "members": scatter_grid(members_flat, False),
        "ends": scatter_grid(ends_flat, -1),
        "scalars": scatter_grid(scalars_flat),
    }


def score_lists_pointwise(
    model: PointwiseCleavageScorer,
    lists: list[tuple[list, dict]],
    device: torch.device,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    raw_out, cal_out, _, _, seconds = score_lists_pointwise_detailed(
        model, lists, device
    )
    return raw_out, cal_out, seconds


def score_lists_crv2(
    model: CleavageRanker,
    lists: list[tuple[list, dict]],
    device: torch.device,
) -> tuple[list[np.ndarray], float]:
    out, seconds = [], 0.0
    for start in range(0, len(lists), LISTS_PER_BATCH):
        chunk = lists[start : start + LISTS_PER_BATCH]
        items = [
            assemble(
                cleavages,
                spectra,
                0,
                False,
                np.full(len(cleavages), NO_RANK, np.int32),
            )
            for cleavages, spectra in chunk
        ]
        batch = batch_to(collate(items), device)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(batch)
        torch.cuda.synchronize()
        seconds += time.perf_counter() - started
        for row, (cleavages, _) in enumerate(chunk):
            out.append(logits[row, : len(cleavages)].float().cpu().numpy())
    return out, seconds


def eval_fold0_val(
    pc_model: PointwiseCleavageScorer,
    cr_model: CleavageRanker | None,
    data: Path,
    device: torch.device,
) -> dict:
    structs = ContrastiveStructures(data)
    pc_report: dict = {}
    cr_report: dict = {}
    real_pos_z, real_hard_z, swap_pos_z = [], [], []
    for mode, prefix in (("real", ""), ("swapped", "swapped_"), ("blind", "blind_")):
        ds = ContrastiveLists(data, "validation", structs, mode=mode)
        loader = DataLoader(
            ds,
            batch_sampler=validation_batches_contrastive(ds),
            num_workers=8,
            collate_fn=collate_eval,
            pin_memory=True,
        )
        pc_tops, pc_kinds, pc_losses, pc_mrrs, pc_bi = [], [], [], [], []
        pc_bce, pc_int, pc_cos, pc_seen = [], [], [], []
        cr_tops, cr_losses, cr_mrrs = [], [], []
        cr_bce, cr_int, cr_cos, cr_seen = [], [], [], []
        for pc_batch in loader:
            pc_batch = batch_to(pc_batch, device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = pc_model(pc_batch)
                scores = out["scores"]
                rank = ranks(scores, pc_batch["label"])
                pc_tops.append((rank == 1).cpu())
                pc_kinds.append(pc_batch["coconut"].cpu())
                z = pc_model.calibrated(scores)
                pos_z = z.gather(1, pc_batch["label"][:, None]).squeeze(1)
                if mode == "swapped":
                    swap_pos_z.append(pos_z.cpu())
                if mode == "real":
                    pc_losses.append(
                        list_losses(
                            scores, pc_batch["candidate_valid"], pc_batch["label"], 0.0
                        ).cpu()
                    )
                    pc_mrrs.append((1.0 / rank.float()).cpu())
                    bi_sim = (out["z_s"][:, None, :] * out["z_m"]).sum(dim=-1)
                    bi_sim = bi_sim.masked_fill(~pc_batch["candidate_valid"], MASKED)
                    pc_bi.append((ranks(bi_sim, pc_batch["label"]) == 1).cpu())
                    slots = scores.shape[1]
                    decoy_mask = pc_batch["candidate_valid"] & ~torch.nn.functional.one_hot(
                        pc_batch["label"], slots
                    ).bool()
                    hard_z = z.masked_fill(~decoy_mask, -1e9).amax(dim=1)
                    real_pos_z.append(pos_z.cpu())
                    real_hard_z.append(hard_z.cpu())
                    fwd = out["forward"]
                    pc_bce.append(fwd["bce"].cpu())
                    pc_int.append(fwd["intensity"].cpu())
                    pc_cos.append(fwd["cosine"].cpu())
                    pc_seen.append(fwd["seen"].cpu())
            if cr_model is not None:
                cr_batch = expand_cr_batch(pc_batch)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    cr_logits, cr_fwd = cr_model(cr_batch)
                    cr_rank = ranks(cr_logits, cr_batch["label"])
                    cr_tops.append((cr_rank == 1).cpu())
                    if mode == "real":
                        cr_losses.append(
                            list_losses(
                                cr_logits,
                                cr_batch["candidate_valid"],
                                cr_batch["label"],
                                0.0,
                            ).cpu()
                        )
                        cr_mrrs.append((1.0 / cr_rank.float()).cpu())
                        cr_bce.append(cr_fwd["bce"].cpu())
                        cr_int.append(cr_fwd["intensity"].cpu())
                        cr_cos.append(cr_fwd["cosine"].cpu())
                        cr_seen.append(cr_fwd["seen"].cpu())
        top = torch.cat(pc_tops).float()
        coco = torch.cat(pc_kinds)
        pc_report[f"{prefix}top1"] = float(top.mean())
        pc_report[f"{prefix}coconut_top1"] = float(top[coco].mean())
        pc_report[f"{prefix}other_top1"] = float(top[~coco].mean())
        if mode == "real":
            pc_report["loss"] = float(torch.cat(pc_losses).mean())
            pc_report["mrr25"] = float(torch.cat(pc_mrrs).mean())
            pc_report["bi_top1"] = float(torch.cat(pc_bi).float().mean())
            pc_report["fwd_bce"] = float(torch.cat(pc_bce).mean())
            pc_report["fwd_int"] = float(torch.cat(pc_int).mean())
            seen = torch.cat(pc_seen)
            pc_report["fwd_cos"] = float(torch.cat(pc_cos)[seen].mean())
        if cr_model is not None:
            ctop = torch.cat(cr_tops).float()
            cr_report[f"{prefix}top1"] = float(ctop.mean())
            cr_report[f"{prefix}coconut_top1"] = float(ctop[coco].mean())
            cr_report[f"{prefix}other_top1"] = float(ctop[~coco].mean())
            if mode == "real":
                cr_report["loss"] = float(torch.cat(cr_losses).mean())
                cr_report["mrr25"] = float(torch.cat(cr_mrrs).mean())
                cr_report["fwd_bce"] = float(torch.cat(cr_bce).mean())
                cr_report["fwd_int"] = float(torch.cat(cr_int).mean())
                cseen = torch.cat(cr_seen)
                cr_report["fwd_cos"] = float(torch.cat(cr_cos)[cseen].mean())
    pos_all = torch.cat(real_pos_z)
    hard_all = torch.cat(real_hard_z)
    swap_all = torch.cat(swap_pos_z)
    pc_report["cal_auroc_iso"] = binary_auroc(pos_all, hard_all)
    pc_report["cal_auroc_swap"] = binary_auroc(pos_all, swap_all)
    pc_report["cal_auroc"] = 0.5 * (
        pc_report["cal_auroc_iso"] + pc_report["cal_auroc_swap"]
    )
    out = {"pointwise": pc_report}
    if cr_model is not None:
        out["crv2"] = cr_report
    return out


def eval_s98_bench(
    name: str,
    pc_model: PointwiseCleavageScorer,
    cr_model: CleavageRanker | None,
    device: torch.device,
) -> dict:
    folder, run = BENCHES[name]
    logprobs = s98_logprobs(run)
    meta = pl.read_parquet(folder / "metadata.parquet").with_columns(
        pl.col("molecule_id").cast(pl.String)
    )
    spectra = molecule_spectra(folder / "test.parquet")
    guesses = {
        str(mid): parse_guesses(smiles or "")[:MAX_GUESSES]
        for mid, smiles in pl.read_csv(
            run / "submission-s98.csv", schema_overrides={"molecule_id": pl.String}
        ).iter_rows()
    }
    keys: dict[str, str | None] = {}
    _warm_key_cache(
        {s for items in guesses.values() for s in items} | set(meta["smiles"]), keys
    )
    seat_keys = {mid: [keys.get(s) for s in items] for mid, items in guesses.items()}
    seat_logprobs = {
        mid: [s98_score(logprobs[mid], key) for key in found]
        for mid, found in seat_keys.items()
        if mid in logprobs
    }
    truth_keys = {
        r["molecule_id"]: r.get("metric_key_rdkit26") or keys.get(r["smiles"])
        for r in meta.iter_rows(named=True)
    }
    cleavages: dict[str, object] = {}
    for items in guesses.values():
        for smi in items:
            if smi not in cleavages:
                cleavages[smi] = cleavage_of(smi)

    order = meta["molecule_id"].to_list()
    groups, group_lists = [], {m: [] for m in BENCH_MODES}
    full_mols, full_lists = [], []
    for place, mid in enumerate(order):
        if mid not in spectra:
            continue
        other = next(
            (
                cand
                for step in range(1, len(order))
                if (cand := order[(place + step) % len(order)]) in spectra
                and truth_keys.get(cand) != truth_keys.get(mid)
            ),
            None,
        )
        members: dict[tuple, list[int]] = {}
        valid_full_seats, valid_full_cl = [], []
        for seat, smi in enumerate(guesses.get(mid, [])):
            found = cleavages[smi]
            if found is not None:
                members.setdefault(heavy_signature(found.graph), []).append(seat)
                valid_full_seats.append(seat)
                valid_full_cl.append(found)
        if valid_full_cl:
            full_mols.append((mid, valid_full_seats))
            full_lists.append((valid_full_cl, spectra[mid]))
        for seats in members.values():
            if len(seats) < 2 or other not in spectra:
                continue
            grp = [cleavages[guesses[mid][s]] for s in seats]
            groups.append((mid, seats))
            group_lists["real"].append((grp, spectra[mid]))
            group_lists["swapped"].append((grp, spectra[other]))
            group_lists["blind"].append((grp, blind(spectra[mid])))

    pc_scores, pc_cals, pc_time = {}, {}, 0.0
    for mode in BENCH_MODES:
        raw, cal, sec = score_lists_pointwise(pc_model, group_lists[mode], device)
        pc_scores[mode], pc_cals[mode] = raw, cal
        if mode == "real":
            pc_time = sec
    cr_scores, cr_time = {}, 0.0
    if cr_model is not None:
        for mode in BENCH_MODES:
            raw, sec = score_lists_crv2(cr_model, group_lists[mode], device)
            cr_scores[mode] = raw
            if mode == "real":
                cr_time = sec

    records = []
    for idx, (mid, seats) in enumerate(groups):
        found = [seat_keys[mid][s] for s in seats]
        truth = found.index(truth_keys[mid]) if truth_keys.get(mid) in found else -1
        rec = {
            "molecule_id": mid,
            "seats": seats,
            "size": len(seats),
            "truth": truth,
            "pc_real": pc_scores["real"][idx].tolist(),
            "pc_swapped": pc_scores["swapped"][idx].tolist(),
            "pc_blind": pc_scores["blind"][idx].tolist(),
            "pc_cal": pc_cals["real"][idx].tolist(),
            "s98_logprob": [seat_logprobs[mid][s] for s in seats],
        }
        if cr_model is not None:
            rec["cr_real"] = cr_scores["real"][idx].tolist()
            rec["cr_swapped"] = cr_scores["swapped"][idx].tolist()
            rec["cr_blind"] = cr_scores["blind"][idx].tolist()
        records.append(rec)
    frame = pl.DataFrame(records).join(
        meta.select("molecule_id", "true_zero_leak", "coconut", "stratum"),
        on="molecule_id",
    )

    within_rows = []
    for rec in frame.filter(pl.col("truth") >= 0).iter_rows(named=True):
        truth = rec["truth"]
        row = {"molecule_id": rec["molecule_id"], "size": rec["size"]}
        systems = {
            "s98": -np.arange(rec["size"], dtype=np.float64),
            "pc": rec["pc_real"],
            "pc_swapped": rec["pc_swapped"],
            "pc_blind": rec["pc_blind"],
        }
        if cr_model is not None:
            systems |= {
                "cr": rec["cr_real"],
                "cr_swapped": rec["cr_swapped"],
                "cr_blind": rec["cr_blind"],
                "pc_plus_cr_z": (
                    scaled(np.array(rec["pc_real"]), "zscore")
                    + scaled(np.array(rec["cr_real"]), "zscore")
                ),
            }
        for label, vals in systems.items():
            rk = rank_of(np.asarray(vals, np.float64), truth)
            row[f"{label}_top1"] = float(rk == 1)
            row[f"{label}_rr"] = 1.0 / rk
        within_rows.append(row)
    within = (
        frame.select("molecule_id", "true_zero_leak", "coconut", "stratum")
        .unique("molecule_id")
        .join(pl.DataFrame(within_rows), on="molecule_id")
    )
    within_report = {}
    for sl, mask in slice_masks(within).items():
        part = within.filter(mask)
        if part.height == 0:
            continue
        entry = {
            "molecules": part.height,
            "chance_top1": float((1 / part["size"]).mean()),
        }
        for col in part.columns:
            if col.endswith(("_top1", "_rr")):
                entry[col] = float(part[col].mean())
        within_report[sl] = entry

    by_mid: dict[str, list[dict]] = {}
    for rec in frame.iter_rows(named=True):
        by_mid.setdefault(rec["molecule_id"], []).append(rec)
    molecules = meta.select("molecule_id", "true_zero_leak", "coconut", "stratum").with_columns(
        listed=pl.Series([list(guesses.get(m, [])) for m in order]),
        keys=pl.Series([list(seat_keys.get(m, [])) for m in order]),
        truth_key=pl.Series([truth_keys.get(m) for m in order]),
    )

    def eval_fusion(lam_pc: float, lam_cr: float, family: str, scaling: str) -> dict:
        rrs = []
        for rec in molecules.iter_rows(named=True):
            reordered = list(range(len(rec["listed"])))
            for grp in by_mid.get(rec["molecule_id"], []):
                seats = grp["seats"]
                base = (
                    -np.log(np.array(seats) + 1.0)
                    if family == "rank"
                    else np.array(grp["s98_logprob"])
                )
                fused = base + lam_pc * scaled(np.array(grp["pc_real"]), scaling)
                if lam_cr > 0 and cr_model is not None:
                    fused = fused + lam_cr * scaled(np.array(grp["cr_real"]), scaling)
                ord_g = np.argsort(-fused, kind="stable")
                for seat, picked in zip(seats, ord_g.tolist(), strict=True):
                    reordered[seat] = seats[picked]
            rrs.append(
                reciprocal_rank(
                    [rec["keys"][i] for i in reordered], rec["truth_key"]
                )
            )
        f = molecules.select("true_zero_leak", "coconut", "stratum").with_columns(
            rr=pl.Series(rrs)
        )
        return {
            sl: float(f.filter(mask)["rr"].mean())
            for sl, mask in slice_masks(f).items()
            if f.filter(mask).height > 0
        }

    fusion_rows = []
    cr_lams = FUSION_LAMBDAS if cr_model is not None else (0.0,)
    for family, scaling, l_pc, l_cr in product(
        ("rank", "logprob"), ("centred", "zscore"), FUSION_LAMBDAS, cr_lams
    ):
        fusion_rows.append(
            {
                "family": family,
                "scaling": scaling,
                "lambda_pc": l_pc,
                "lambda_cr": l_cr,
                **eval_fusion(l_pc, l_cr, family, scaling),
            }
        )

    full_raw, full_cal, full_bi, full_fcos, full_sec = score_lists_pointwise_detailed(
        pc_model, full_lists, device
    )
    full_map = {
        mid: (seats, raw, cal, bi, fcos)
        for (mid, seats), raw, cal, bi, fcos in zip(
            full_mols, full_raw, full_cal, full_bi, full_fcos, strict=True
        )
    }
    cross_rows = []
    pos_cal_all, neg_cal_all = [], []
    for rec in molecules.iter_rows(named=True):
        mid = rec["molecule_id"]
        if mid not in full_map:
            continue
        seats, raw, cal, bi, fcos = full_map[mid]
        tk = rec["truth_key"]
        skeys = [rec["keys"][s] for s in seats]
        s98_rr = reciprocal_rank(rec["keys"], tk)
        pc_order = [skeys[i] for i in np.argsort(-raw, kind="stable").tolist()]
        pc_rr = reciprocal_rank(pc_order, tk)
        present = tk in skeys
        if present:
            ti = skeys.index(tk)
            pos_cal_all.append(float(cal[ti]))
            others = [float(cal[j]) for j in range(len(cal)) if j != ti]
            if others:
                neg_cal_all.append(max(others))
        order_cal = np.argsort(-cal, kind="stable")
        top1_i = int(order_cal[0])
        max_cal = float(cal[top1_i])
        max_raw = float(raw[top1_i])
        margin12 = float(cal[top1_i] - cal[int(order_cal[1])]) if len(cal) >= 2 else 0.0
        cross_rows.append(
            {
                "molecule_id": mid,
                "s98_rr": s98_rr,
                "pc_full25_rr": pc_rr,
                "pc_full25_top1": float(pc_rr == 1.0),
                "truth_present": present,
                "max_pc_cal": max_cal,
                "max_pc_raw": max_raw,
                "margin_1_2": margin12,
                "top1_fwd_cos": float(fcos[top1_i]),
                "max_fwd_cos": float(np.max(fcos)),
                "max_bi_cos": float(np.max(bi)),
            }
        )
    cross_df = meta.select("molecule_id", "true_zero_leak", "coconut", "stratum").join(
        pl.DataFrame(cross_rows), on="molecule_id"
    )
    cross_summary = {
        sl: {
            "n": cross_df.filter(mask).height,
            "s98_mrr25": float(cross_df.filter(mask)["s98_rr"].mean()),
            "pc_full25_mrr25": float(cross_df.filter(mask)["pc_full25_rr"].mean()),
            "pc_full25_top1": float(cross_df.filter(mask)["pc_full25_top1"].mean()),
        }
        for sl, mask in slice_masks(cross_df).items()
        if cross_df.filter(mask).height > 0
    }
    cross_summary["full25_cal_auroc_vs_hardest"] = (
        binary_auroc(torch.tensor(pos_cal_all), torch.tensor(neg_cal_all))
        if pos_cal_all and neg_cal_all
        else None
    )

    absent_auroc: dict = {}
    for sl_name, sl_df in (
        ("all", cross_df),
        ("true_zero_leak", cross_df.filter(pl.col("true_zero_leak"))),
    ):
        pres = sl_df.filter(pl.col("truth_present"))
        abse = sl_df.filter(~pl.col("truth_present"))
        if pres.height > 0 and abse.height > 0:
            entry: dict = {"n_present": pres.height, "n_absent": abse.height}
            for col in (
                "max_pc_cal",
                "max_pc_raw",
                "margin_1_2",
                "top1_fwd_cos",
                "max_fwd_cos",
                "max_bi_cos",
            ):
                entry[f"auroc_{col}"] = binary_auroc(
                    torch.tensor(pres[col].to_numpy()),
                    torch.tensor(abse[col].to_numpy()),
                )
            absent_auroc[sl_name] = entry
    if (
        name == "main"
        and DEFAULT_BENCH57_C2_PARQUET.is_file()
        and DEFAULT_BENCH57_PARQUET.is_file()
    ):
        c2_ids = {
            m.split("::", 1)[1] if "::" in m else m
            for m in pl.read_parquet(DEFAULT_BENCH57_C2_PARQUET)["mid"].unique().to_list()
        }
        c3_ids = {
            m.split("::", 1)[1] if "::" in m else m
            for m in pl.read_parquet(DEFAULT_BENCH57_PARQUET)["mid"].unique().to_list()
        } - c2_ids
        pres = cross_df.filter(pl.col("molecule_id").is_in(sorted(c2_ids)))
        abse = cross_df.filter(pl.col("molecule_id").is_in(sorted(c3_ids)))
        if pres.height > 0 and abse.height > 0:
            entry = {"n_c2": pres.height, "n_c3": abse.height}
            for col in (
                "max_pc_cal",
                "max_pc_raw",
                "margin_1_2",
                "top1_fwd_cos",
                "max_fwd_cos",
                "max_bi_cos",
            ):
                entry[f"auroc_{col}"] = binary_auroc(
                    torch.tensor(pres[col].to_numpy()),
                    torch.tensor(abse[col].to_numpy()),
                )
            absent_auroc["bench57_c2_vs_c3"] = entry

    return {
        "groups": len(groups),
        "pc_gpu_seconds": pc_time,
        "cr_gpu_seconds": cr_time,
        "full25_gpu_seconds": full_sec,
        "within_group": within_report,
        "cross_formula_full25": cross_summary,
        "absent_truth_auroc": absent_auroc,
        "best_pc_only": max(
            (r for r in fusion_rows if r["lambda_pc"] > 0 and r["lambda_cr"] == 0),
            key=lambda r: r["all"],
        ),
        "best_cr_only": max(
            (r for r in fusion_rows if r["lambda_pc"] == 0 and r["lambda_cr"] > 0),
            key=lambda r: r["all"],
        )
        if cr_model is not None
        else None,
        "best_pc_plus_cr": max(
            (r for r in fusion_rows if r["lambda_pc"] > 0 and r["lambda_cr"] > 0),
            key=lambda r: r["all"],
        )
        if cr_model is not None
        else None,
        "s98_baseline": next(
            r
            for r in fusion_rows
            if r["family"] == "rank" and r["lambda_pc"] == 0 and r["lambda_cr"] == 0
        ),
    }


def eval_bench57(
    pc_model: PointwiseCleavageScorer,
    bench57_parquet: Path,
    bench57_guard: Path,
    device: torch.device,
) -> dict:
    report: dict = {}
    spectra = molecule_spectra(BENCHES["main"][0] / "test.parquet")
    s98_sub = {
        str(mid): parse_guesses(smiles or "")[:MAX_GUESSES]
        for mid, smiles in pl.read_csv(
            BENCHES["main"][1] / "submission-s98.csv",
            schema_overrides={"molecule_id": pl.String},
        ).iter_rows()
    }
    s98_pc_cache: dict[str, tuple[list[tuple | None], np.ndarray]] = {}

    def s98_pc_of(src: str) -> tuple[list[tuple | None], np.ndarray]:
        if src not in s98_pc_cache:
            smis = s98_sub.get(src, [])
            cls = [cleavage_of(s) for s in smis]
            valid_idx = [i for i, c in enumerate(cls) if c is not None]
            sigs = [heavy_signature(c.graph) if c is not None else None for c in cls]
            scores = np.full(len(smis), np.nan, dtype=np.float64)
            if valid_idx and src in spectra:
                raw_s, _, _ = score_lists_pointwise(
                    pc_model, [([cls[i] for i in valid_idx], spectra[src])], device
                )
                for pos_v, val in zip(valid_idx, raw_s[0].tolist(), strict=True):
                    scores[pos_v] = val
            s98_pc_cache[src] = (sigs, scores)
        return s98_pc_cache[src]

    if bench57_parquet.exists():
        df = pl.read_parquet(bench57_parquet)
        mids = [m.split("::", 1)[1] if "::" in m else m for m in df["mid"].to_list()]
        smiles_list = df["smiles"].to_list()
        pair_lists = []
        keep_idx = []
        cand_sigs = []
        for i, (src, smi) in enumerate(zip(mids, smiles_list, strict=True)):
            cl = cleavage_of(smi)
            if cl is not None and src in spectra:
                pair_lists.append(([cl], spectra[src]))
                keep_idx.append(i)
                cand_sigs.append((src, heavy_signature(cl.graph)))
        raw, cal, sec = score_lists_pointwise(pc_model, pair_lists, device)
        pc_raw = np.array([r[0] for r in raw], dtype=np.float64)
        pc_cal = np.array([c[0] for c in cal], dtype=np.float64)
        pc_rel = np.empty(len(pc_raw), dtype=np.float64)
        pc_vs_top1 = np.empty(len(pc_raw), dtype=np.float64)
        for i, (src, sig) in enumerate(cand_sigs):
            sigs, db_scores = s98_pc_of(src)
            same_scores = [
                db_scores[j]
                for j, s in enumerate(sigs)
                if s == sig and np.isfinite(db_scores[j])
            ]
            pc_rel[i] = pc_raw[i] - max(same_scores) if same_scores else np.nan
            pc_vs_top1[i] = (
                pc_raw[i] - db_scores[0]
                if len(db_scores) and np.isfinite(db_scores[0])
                else np.nan
            )
        sub = df[keep_idx].with_columns(
            pc_raw=pl.Series(pc_raw),
            pc_cal=pl.Series(pc_cal),
            pc_rel_margin=pl.Series(pc_rel),
            pc_vs_s98_top1=pl.Series(pc_vs_top1),
        )
        hits = sub["is_hit"].to_numpy()
        cr_margin = sub["rel_margin"].to_numpy()
        cr_val = sub["cr_val"].to_numpy()
        ok_rel = np.isfinite(pc_rel)
        fusion_cal = {}
        fusion_rel = {}
        for alpha in FUSION_ALPHAS:
            comb = (1 - alpha) * cr_margin + alpha * pc_cal
            fusion_cal[f"alpha_{alpha:.2f}"] = binary_auroc(
                torch.tensor(comb[hits]), torch.tensor(comb[~hits])
            )
            if (hits & ok_rel).sum() > 0 and ((~hits) & ok_rel).sum() > 0:
                comb_r = (1 - alpha) * cr_margin[ok_rel] + alpha * pc_rel[ok_rel]
                h_r = hits[ok_rel]
                fusion_rel[f"alpha_{alpha:.2f}"] = binary_auroc(
                    torch.tensor(comb_r[h_r]), torch.tensor(comb_r[~h_r])
                )
        report["specsearch_candidates"] = {
            "source": str(bench57_parquet),
            "rows": int(sub.height),
            "hits": int(hits.sum()),
            "gpu_seconds": sec,
            "auroc_pc_raw": binary_auroc(
                torch.tensor(pc_raw[hits]), torch.tensor(pc_raw[~hits])
            ),
            "auroc_pc_cal": binary_auroc(
                torch.tensor(pc_cal[hits]), torch.tensor(pc_cal[~hits])
            ),
            "auroc_pc_rel_margin": binary_auroc(
                torch.tensor(pc_rel[hits & ok_rel]),
                torch.tensor(pc_rel[(~hits) & ok_rel]),
            )
            if (hits & ok_rel).sum() > 0 and ((~hits) & ok_rel).sum() > 0
            else None,
            "auroc_pc_vs_s98_top1": binary_auroc(
                torch.tensor(pc_vs_top1[hits & np.isfinite(pc_vs_top1)]),
                torch.tensor(pc_vs_top1[(~hits) & np.isfinite(pc_vs_top1)]),
            ),
            "auroc_crv2_val": binary_auroc(
                torch.tensor(cr_val[hits]), torch.tensor(cr_val[~hits])
            ),
            "auroc_crv2_rel_margin": binary_auroc(
                torch.tensor(cr_margin[hits]), torch.tensor(cr_margin[~hits])
            ),
            "fusion_auroc_cr_margin_plus_pc_cal": fusion_cal,
            "fusion_auroc_cr_margin_plus_pc_rel": fusion_rel,
        }
    if bench57_guard.exists():
        guard = json.loads(bench57_guard.read_text())
        rows = []
        score_jobs = []
        for item in guard:
            mid = item["mid"]
            src = mid.split("::", 1)[1] if "::" in mid else mid
            if src not in spectra:
                continue
            gt_k = item["gt_k"]
            s98_sigs, _ = s98_pc_of(src)
            cands = item.get("safe_cands", [])
            if not cands:
                continue
            all_cl = []
            cand_meta = []
            for c in cands:
                cl = cleavage_of(c["smiles"])
                if cl is None:
                    continue
                sig = heavy_signature(cl.graph)
                n_db = sum(1 for s in s98_sigs if s == sig)
                is_hit = bool(c.get("is_gt")) or (c.get("ik14") == gt_k)
                cr_v = float(c["crv2"]) if c.get("crv2") is not None else np.nan
                cand_meta.append((len(all_cl), n_db, is_hit, sig, cr_v))
                all_cl.append(cl)
            if cand_meta:
                score_jobs.append((all_cl, spectra[src]))
                rows.append((mid, src, cand_meta))
        raw_list, cal_list, sec = score_lists_pointwise(pc_model, score_jobs, device)
        flat = []
        for (mid, src, cand_meta), raw_arr, cal_arr in zip(
            rows, raw_list, cal_list, strict=True
        ):
            s98_sigs, db_scores = s98_pc_of(src)
            top0_raw = float(db_scores[0]) if len(db_scores) and np.isfinite(db_scores[0]) else np.nan
            for pos, n_db, is_hit, sig, cr_v in cand_meta:
                same_db = [
                    db_scores[j]
                    for j, s in enumerate(s98_sigs)
                    if s == sig and np.isfinite(db_scores[j])
                ]
                flat.append(
                    {
                        "mid": mid,
                        "n_db": n_db,
                        "is_hit": is_hit,
                        "pc_raw": float(raw_arr[pos]),
                        "pc_cal": float(cal_arr[pos]),
                        "pc_rel_margin": float(raw_arr[pos] - max(same_db))
                        if same_db
                        else np.nan,
                        "margin_vs_s98_top1": float(raw_arr[pos] - top0_raw)
                        if np.isfinite(top0_raw)
                        else np.nan,
                        "crv2": cr_v,
                    }
                )
        if flat:
            fdf = pl.DataFrame(flat)
            slices = {}
            for label, expr in (
                ("all", pl.lit(True)),
                ("n_db_0", pl.col("n_db") == 0),
                ("n_db_1", pl.col("n_db") == 1),
                ("n_db_0_or_1", pl.col("n_db") <= 1),
                ("n_db_ge_2", pl.col("n_db") >= 2),
            ):
                part = fdf.filter(expr)
                if part.height == 0:
                    continue
                h = part["is_hit"].to_numpy()
                entry = {"rows": int(part.height), "hits": int(h.sum())}
                if h.sum() > 0 and (~h).sum() > 0:
                    for col in ("pc_raw", "pc_cal", "pc_rel_margin", "margin_vs_s98_top1", "crv2"):
                        vals = part[col].to_numpy()
                        ok = np.isfinite(vals)
                        if (h & ok).sum() > 0 and ((~h) & ok).sum() > 0:
                            entry[f"auroc_{col}"] = binary_auroc(
                                torch.tensor(vals[h & ok]),
                                torch.tensor(vals[(~h) & ok]),
                            )
                slices[label] = entry
            report["guard_safe_cands_by_ndb"] = {
                "source": str(bench57_guard),
                "gpu_seconds": sec,
                "slices": slices,
            }
    return report


def eval_edit_monotonicity(
    pc_model: PointwiseCleavageScorer,
    data: Path,
    device: torch.device,
    max_molecules: int = 200,
    max_triples_per_mol: int = 4,
) -> dict:
    structs = ContrastiveStructures(data)
    val = ContrastiveLists(data, "validation", structs, mode="real")
    pairs = transform_pairs()
    fp_gen = morgan_generator(2, 2048)
    rng = np.random.default_rng(0)
    coco_idx = [i for i in range(len(val)) if val.items["coconut"][i]]
    other_idx = [i for i in range(len(val)) if not val.items["coconut"][i]]
    chosen_idx = coco_idx[: max_molecules // 2] + other_idx[: max_molecules // 2]

    triples_lists: list[tuple[list, dict]] = []
    triples_meta: list[tuple[bool, float, float]] = []
    mol_used = 0
    for idx in chosen_idx:
        tid = val.items["truth"][idx]
        smi_c = val.smiles[tid]
        key_c = val.keys[tid]
        cl_c = val.cleavage(tid)
        mol_c = Chem.MolFromSmiles(smi_c)
        if cl_c is None or mol_c is None:
            continue
        fp_c = fp_gen.GetFingerprint(mol_c)
        sig = heavy_signature(cl_c.graph)
        seen_b = {key_c}
        one_edits = regioisomers(smi_c, pairs, sig, set(), seen_b, 4, rng)
        if not one_edits:
            continue
        spectra = val.spectra_of(idx, rng)
        added_here = 0
        for key_b, smi_b in one_edits:
            cl_b = cleavage_of(smi_b)
            mol_b = Chem.MolFromSmiles(smi_b)
            if cl_b is None or mol_b is None:
                continue
            tan_bc = float(DataStructs.TanimotoSimilarity(fp_c, fp_gen.GetFingerprint(mol_b)))
            seen_a = {key_c, key_b}
            two_edits = regioisomers(smi_b, pairs, sig, set(), seen_a, 4, rng)
            for _, smi_a in two_edits:
                cl_a = cleavage_of(smi_a)
                mol_a = Chem.MolFromSmiles(smi_a)
                if cl_a is None or mol_a is None:
                    continue
                tan_ac = float(
                    DataStructs.TanimotoSimilarity(fp_c, fp_gen.GetFingerprint(mol_a))
                )
                if tan_ac >= tan_bc:
                    continue
                triples_lists.append(([cl_c, cl_b, cl_a], spectra))
                triples_meta.append((bool(val.items["coconut"][idx]), tan_bc, tan_ac))
                added_here += 1
                if added_here >= max_triples_per_mol:
                    break
            if added_here >= max_triples_per_mol:
                break
        if added_here > 0:
            mol_used += 1

    if not triples_lists:
        return {"n_molecules": 0, "n_triples": 0}
    raw_s, _, bi_s, fcos_s, sec = score_lists_pointwise_detailed(
        pc_model, triples_lists, device
    )
    arrs = {
        "pc_raw": np.stack(raw_s),
        "bi_embed": np.stack(bi_s),
        "fwd_cos": np.stack(fcos_s),
    }
    coco_mask = np.array([m[0] for m in triples_meta], dtype=bool)
    tan_bc_arr = np.array([m[1] for m in triples_meta], dtype=np.float64)
    tan_ac_arr = np.array([m[2] for m in triples_meta], dtype=np.float64)

    def summarize(mask: np.ndarray) -> dict:
        out: dict = {
            "n_triples": int(mask.sum()),
            "median_tan_BC": float(np.median(tan_bc_arr[mask])),
            "median_tan_AC": float(np.median(tan_ac_arr[mask])),
        }
        for name, a in arrs.items():
            sub = a[mask]
            c, b, a_val = sub[:, 0], sub[:, 1], sub[:, 2]
            out[name] = {
                "p_C_gt_B": float((c > b).mean()),
                "p_B_gt_A": float((b > a_val).mean()),
                "p_C_gt_A": float((c > a_val).mean()),
                "p_C_gt_B_gt_A": float(((c > b) & (b > a_val)).mean()),
                "mean_C_minus_B": float((c - b).mean()),
                "mean_B_minus_A": float((b - a_val).mean()),
            }
        return out

    res: dict = {
        "n_molecules": mol_used,
        "gpu_seconds": sec,
        "all": summarize(np.ones(len(triples_meta), dtype=bool)),
    }
    if coco_mask.any():
        res["coconut"] = summarize(coco_mask)
    if (~coco_mask).any():
        res["other"] = summarize(~coco_mask)
    return res


class EvalCleavageContrastive(CLISettings):
    model_config = describe(
        "Compare a Pointwise Contrastive Cleavage Scorer directly against "
        "cleavage-ranker-v2 on fold-0 val/*, bench-main (370 groups), "
        "bench-ead-confirm (143 groups), full-25 cross-formula scoring, "
        "fusion with CRv2, and bench57 (n_db = 0/1 and >=2)"
    )

    weights: Path = Field(description="cleavage-contrastive.pt")
    output: Path = Field(description="Report JSON path")
    data: Path = Field(default=DEFAULT_DATA, description="Contrastive data-v1 cache")
    crv2_weights: Path | None = Field(
        default=DEFAULT_CRV2, description="CleavageRanker v2 checkpoint for comparison"
    )
    bench57_parquet: Path = Field(
        default=DEFAULT_BENCH57_PARQUET, description="SpecSearch bench57 parquet"
    )
    bench57_guard: Path = Field(
        default=DEFAULT_BENCH57_GUARD, description="Bench57 real S98 guard JSON"
    )

    def cli_cmd(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pc_model = load_pointwise(self.weights, device)
        cr_model = (
            load_crv2(self.crv2_weights, device)
            if self.crv2_weights is not None and self.crv2_weights.is_file()
            else None
        )
        report = {
            "weights": str(self.weights),
            "crv2_weights": str(self.crv2_weights) if cr_model is not None else None,
            "checkpoint_mb": self.weights.stat().st_size / 2**20,
            "fold0_val": eval_fold0_val(pc_model, cr_model, self.data, device),
            "bench_main": eval_s98_bench("main", pc_model, cr_model, device),
            "bench_ead": eval_s98_bench("ead", pc_model, cr_model, device),
            "bench57": eval_bench57(
                pc_model, self.bench57_parquet, self.bench57_guard, device
            ),
            "edit_monotonicity": eval_edit_monotonicity(pc_model, self.data, device),
        }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    CliApp.run(EvalCleavageContrastive)
