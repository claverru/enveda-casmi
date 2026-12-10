import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.crossencoder.lists import spectral_frame
from enveda_casmi.crossencoder.queries import load_joint
from enveda_casmi.crossencoder.stages import POOL_MASSES, structure_holder
from enveda_casmi.crossencoder.store import MOLECULES, REFERENCE, STRUCTURES_DIR
from enveda_casmi.crossencoder.worlds import (
    BANNED,
    Exclusion,
    load_banned,
    query_frame,
)
from enveda_casmi.data.dataset import MAX_SPECTRA, batch_to, spectrum_tensors, token_layout
from enveda_casmi.data.spectra import spectrum_arrays
from enveda_casmi.data.structures import key_codes
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.retrieval import (
    CANDIDATE_CHUNK,
    EPSILON,
    MOLECULE_BATCH,
    PRERANKER,
    PoolIndex,
    Preranker,
    RetrievalPool,
    formula_masses,
    merged_top,
    prior_columns,
    prior_features,
    window,
)
from enveda_casmi.mist.model import Mist
from enveda_casmi.modular.bundles import bank_memory
from enveda_casmi.modular.fp_union import BitRefiner, ContextGate
from enveda_casmi.modular.joint import JointModel, load_memory
from enveda_casmi.training.runs import configure_process
from scripts.adhoc.eval_fp_max import (
    HOLDOUT,
    PEAK_COLUMNS,
    SpectraSet,
    banned_blocks,
    calibrated,
    checkpoint_config,
    excluded_structures,
    holdout_suites,
)
from scripts.adhoc.train_oof_refiner import predict_ensemble

POOL_DIR = Path("data/prepared/pretraining-v1.1-da70167cce11")
RETRIEVAL_DIR = Path("data/prepared/retrieval-v1-62af54aa18f0")
BENCH_ROOT = Path("data/prepared/bench-definitive")
ROLES_PATH = Path("data/prepared/roles-v2-b3578b55c159/roles.parquet")
MULTIPLEX_STRUCTS = Path("data/prepared/multiplex-v2-e76d05f6bc97/structures/structures.parquet")
STATIC_PARAMS = (0.6899076104164124, -0.3156900405883789, 0.7)
DEPTH = 150
KS = (1, 5, 25, 100, 150)
SPECTRAL_SAMPLE = 2000
SEED = 20261210


def load_oof_ensemble(
    path: Path, device: torch.device
) -> tuple[list[ContextGate], list[BitRefiner]]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    gates, refiners = [], []
    for g_sd, r_sd, mean, scale in zip(
        saved["gates"], saved["refiners"], saved["means"], saved["scales"], strict=True
    ):
        gate = ContextGate(mean, scale)
        gate.load_state_dict(g_sd)
        refiner = BitRefiner(saved["shares"], saved["marginal"])
        refiner.load_state_dict(r_sd)
        gates.append(gate.to(device).eval())
        refiners.append(refiner.to(device).eval())
    return gates, refiners


def training_and_oof_blocks(
    config: ExperimentConfig, oof_logits_path: Path
) -> tuple[set[str], set[str]]:
    structs = pl.read_parquet(
        config.structures_dir / "structures.parquet", columns=["structure", "metric_key"]
    )
    roles = pl.read_parquet(ROLES_PATH, columns=["structure", "role"])
    train_ids = set(roles.filter(pl.col("role") == "training")["structure"].to_list())
    train_blocks = set(
        structs.filter(pl.col("structure").is_in(train_ids))["metric_key"]
        .str.slice(0, 14)
        .to_list()
    )
    mplex = pl.read_parquet(MULTIPLEX_STRUCTS, columns=["metric_key"])
    train_blocks |= set(mplex["metric_key"].str.slice(0, 14).to_list())
    oof_ids = set(np.load(oof_logits_path)["structures"].tolist())
    oof_blocks = set(
        structs.filter(pl.col("structure").is_in(oof_ids))["metric_key"]
        .str.slice(0, 14)
        .to_list()
    )
    return train_blocks, oof_blocks


def build_class2_benchmark(
    config: ExperimentConfig, train_blocks: set[str], oof_blocks: set[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    meta_parts = []
    spec_parts = []
    ho = holdout_suites()
    ho_mids = ho["molecule_id"].to_list()
    ho_spec = (
        pl.read_parquet(HOLDOUT / "test.parquet")
        .filter(pl.col("molecule_id").is_in(ho_mids))
        .select(["molecule_id", *PEAK_COLUMNS])
    )
    ho_id_map = dict(zip(ho["molecule_id"].to_list(), ho["mid"].to_list(), strict=True))
    ho_spec = ho_spec.with_columns(
        pl.col("molecule_id").replace_strict(ho_id_map).alias("molecule_id")
    )
    spec_parts.append(ho_spec)
    meta_parts.append(
        ho.select(
            pl.col("mid"),
            pl.col("suite"),
            pl.col("library").cast(pl.String),
            pl.col("metric_key").cast(pl.String),
            pl.col("mass").cast(pl.Float64),
            pl.col("structure").cast(pl.Int64),
            pl.col("coconut").cast(pl.Boolean),
            pl.col("nearest").cast(pl.Float64),
        )
    )
    banned_ext = train_blocks | oof_blocks
    for name in ("bench-multims2", "bench-ext", "bench-ead"):
        folder = BENCH_ROOT / name
        mols = pl.read_parquet(folder / MOLECULES)
        mols = mols.filter(
            ~pl.col("metric_key").str.slice(0, 14).is_in(list(banned_ext))
        )
        mids_orig = mols["molecule_id"].to_list()
        mols = mols.with_columns(
            (pl.lit(f"{name}::") + pl.col("molecule_id")).alias("mid"),
            pl.lit(name).alias("suite"),
        )
        spec = (
            pl.read_parquet(folder / "test.parquet")
            .filter(pl.col("molecule_id").is_in(mids_orig))
            .select(["molecule_id", *PEAK_COLUMNS])
            .with_columns(
                (pl.lit(f"{name}::") + pl.col("molecule_id")).alias("molecule_id")
            )
        )
        spec_parts.append(spec)
        meta_parts.append(
            mols.select(
                pl.col("mid"),
                pl.col("suite"),
                pl.col("library").cast(pl.String),
                pl.col("metric_key").cast(pl.String),
                pl.col("mass").cast(pl.Float64),
                pl.lit(-1, dtype=pl.Int64).alias("structure"),
                pl.col("coconut").cast(pl.Boolean),
                pl.col("nearest").cast(pl.Float64),
            )
        )
    meta = pl.concat(meta_parts, how="vertical")
    specs = pl.concat(spec_parts, how="vertical_relaxed")
    return meta, specs


def encode_class2_arms(
    base_joint_dir: Path,
    new_export_dir: Path,
    oof_path: Path,
    config: ExperimentConfig,
    meta: pl.DataFrame,
    specs: pl.DataFrame,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    n = meta.height
    mids = meta["mid"].to_list()
    dummy_truth = np.zeros((n, config.fingerprint.bits), np.uint8)
    dummy_formulas = np.zeros((n, 10), np.int16)
    sset = SpectraSet()
    sset.build(config, specs, mids, dummy_truth, dummy_formulas)
    extra_blocks = set(meta["metric_key"].str.slice(0, 14).to_list())
    banned = banned_blocks(config, extra_blocks)
    excl_df = excluded_structures(config, banned)
    sset.masked_structures = excl_df["structure"].to_numpy()

    joint_base, _ = load_joint(base_joint_dir, device)
    joint_base.model.denoiser = None
    joint_base.model.diffusion = None
    enc_base, masked_base = sset.masked_encoded(joint_base, device)
    base_enc_p = enc_base.encoder_logits.float().sigmoid()
    base_blend = torch.where(
        enc_base.has_mist[:, None],
        0.5 * base_enc_p + 0.5 * enc_base.mist.float(),
        base_enc_p,
    )
    probs_base = base_blend.float().cpu().numpy()
    del joint_base, enc_base, base_enc_p, base_blend
    torch.cuda.empty_cache()

    joint_new, _ = load_joint(new_export_dir, device)
    joint_new.model.denoiser = None
    joint_new.model.diffusion = None
    enc_new, masked_new = sset.masked_encoded(joint_new, device)
    new_enc_p = enc_new.encoder_logits.float().sigmoid()
    probs_static = (
        calibrated(new_enc_p, enc_new.mist.float(), enc_new.has_mist, STATIC_PARAMS)
        .float()
        .cpu()
        .numpy()
    )
    gates, refiners = load_oof_ensemble(oof_path, device)
    probs_oof = predict_ensemble(gates, refiners, enc_new, device).float().cpu().numpy()
    del joint_new, enc_new, new_enc_p, gates, refiners
    torch.cuda.empty_cache()

    info = {
        "masked_base_bank": int(masked_base),
        "masked_new_bank": int(masked_new),
        "molecules": int(n),
    }
    return (
        {
            "base": probs_base,
            "static": probs_static,
            "oof_refiner": probs_oof,
        },
        sset.masses,
        info,
    )


@torch.inference_mode()
def multi_arm_pool_lists(
    index: PoolIndex,
    holder,
    arm_probs: dict[str, np.ndarray],
    masses: np.ndarray,
    listed: int,
    device: torch.device,
) -> dict[str, list[list[int]]]:
    arm_names = list(arm_probs.keys())
    noprior_weights = index.preranker.weights.clone()
    noprior_weights[3:] = 0.0
    noprior = Preranker(index.preranker.mean, index.preranker.scale, noprior_weights)
    scorers = [("preranker", index.preranker), ("noprior", noprior)]

    prep = {}
    for arm in arm_names:
        p = torch.from_numpy(arm_probs[arm]).float().to(device).clamp(EPSILON, 1 - EPSILON)
        unit = p / p.norm(dim=1, keepdim=True)
        log_odds = p.log() - (1 - p).log()
        log_rest = (1 - p).log().sum(dim=1, keepdim=True)
        prep[arm] = (unit, log_odds, log_rest)

    labelled_masses = formula_masses(holder.formulas).cpu().numpy()
    labelled_order = np.argsort(labelled_masses, kind="stable")
    pool_lows, pool_highs = window(index.sorted_masses, masses, index.ppm)
    own_lows, own_highs = window(labelled_masses[labelled_order], masses, index.ppm)

    keys = [f"{sc}_{arm}" for sc, _ in scorers for arm in arm_names]
    found: dict[str, list[list[int] | None]] = {k: [None] * len(masses) for k in keys}
    batches = np.argsort(masses, kind="stable")
    for start in tqdm(range(0, len(batches), MOLECULE_BATCH), desc="pool-multi"):
        chosen = batches[start : start + MOLECULE_BATCH]
        mass = torch.from_numpy(masses[chosen]).to(device).unsqueeze(1)
        reach = mass * index.ppm * 1e-6
        best = {
            k: (
                torch.full((len(chosen), 0), -torch.inf, device=device),
                torch.zeros((len(chosen), 0), dtype=torch.int64, device=device),
            )
            for k in keys
        }
        sources = (
            (
                labelled_order,
                own_lows,
                own_highs,
                lambda ids: holder.unpack(torch.from_numpy(ids).to(device)),
                labelled_masses,
                lambda ids: prior_columns(index.labelled_priors, ids),
                1,
            ),
            (
                index.order,
                pool_lows,
                pool_highs,
                lambda ids: torch.from_numpy(index.pool.fingerprints(ids)).to(device),
                index.masses,
                lambda ids: prior_features(index.pool.priors(ids)),
                -1,
            ),
        )
        for order, lows, highs, decode, source_masses, prior_of, sign in sources:
            ids_all = np.unique(
                np.concatenate([order[lows[item] : highs[item]] for item in chosen])
            )
            for first in range(0, len(ids_all), CANDIDATE_CHUNK):
                ids = ids_all[first : first + CANDIDATE_CHUNK]
                candidate_masses = torch.from_numpy(source_masses[ids]).to(device)
                priors = torch.from_numpy(prior_of(ids)).float().to(device)
                bits = decode(ids).float()
                names = torch.from_numpy(ids).to(device)
                coded_names = names if sign > 0 else -1 - names
                for arm in arm_names:
                    unit, log_odds, log_rest = prep[arm]
                    u_c = unit[chosen]
                    lo_c = log_odds[chosen]
                    lr_c = log_rest[chosen]
                    for sc_name, scorer in scorers:
                        k = f"{sc_name}_{arm}"
                        values = scorer.scores(
                            u_c, lo_c, lr_c, bits, candidate_masses, mass, priors
                        )
                        best[k] = merged_top(
                            best[k],
                            listed,
                            values,
                            candidate_masses,
                            mass,
                            reach,
                            coded_names,
                        )
        for k in keys:
            b_val, b_id = best[k]
            for row, item in enumerate(chosen):
                keep = torch.isfinite(b_val[row])
                found[k][item] = b_id[row][keep].tolist()
    return found


def build_key_lookup(
    config: ExperimentConfig, pool: RetrievalPool, truth_keys: pl.Series
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], np.ndarray]:
    labelled = pl.read_parquet(
        config.structures_dir / "structures.parquet", columns=["metric_key"]
    )
    lab_codes = key_codes(labelled["metric_key"])
    lab_k1 = lab_codes["k1"].to_numpy()
    lab_k2 = lab_codes["k2"].to_numpy()

    extra_codes = key_codes(pool.extra_rows["metric_key"])
    ext_k1 = extra_codes["k1"].to_numpy()
    ext_k2 = extra_codes["k2"].to_numpy()

    pk = pl.read_parquet(POOL_DIR / "keys.parquet", columns=["k1", "k2"])
    pool_k1 = pk["k1"].to_numpy()
    pool_k2 = pk["k2"].to_numpy()

    t_codes = key_codes(truth_keys)
    tk1 = t_codes["k1"].to_numpy()
    tk2 = t_codes["k2"].to_numpy()

    in_univ = np.zeros(len(tk1), dtype=bool)
    wanted = pl.DataFrame({"k1": tk1, "k2": tk2}).unique()
    lab_hits = set(
        zip(
            lab_codes.join(wanted, on=["k1", "k2"], how="semi")["k1"].to_list(),
            lab_codes.join(wanted, on=["k1", "k2"], how="semi")["k2"].to_list(),
            strict=True,
        )
    )
    ext_hits = set(
        zip(
            extra_codes.join(wanted, on=["k1", "k2"], how="semi")["k1"].to_list(),
            extra_codes.join(wanted, on=["k1", "k2"], how="semi")["k2"].to_list(),
            strict=True,
        )
    )
    pool_hits_df = pk.join(wanted, on=["k1", "k2"], how="semi")
    pool_hits = set(
        zip(pool_hits_df["k1"].to_list(), pool_hits_df["k2"].to_list(), strict=True)
    )
    all_hits = lab_hits | ext_hits | pool_hits
    for i in range(len(tk1)):
        in_univ[i] = (int(tk1[i]), int(tk2[i])) in all_hits
    return (lab_k1, lab_k2), (pool_k1, pool_k2), (ext_k1, ext_k2), in_univ


def eval_ranks(
    lists: list[list[int]],
    tk1: np.ndarray,
    tk2: np.ndarray,
    lab_codes: tuple[np.ndarray, np.ndarray],
    pool_codes: tuple[np.ndarray, np.ndarray],
    ext_codes: tuple[np.ndarray, np.ndarray],
    pool_size: int,
) -> np.ndarray:
    lab_k1, lab_k2 = lab_codes
    pool_k1, pool_k2 = pool_codes
    ext_k1, ext_k2 = ext_codes
    ranks = np.zeros(len(lists), dtype=np.int32)
    for i, cands in enumerate(lists):
        target = (int(tk1[i]), int(tk2[i]))
        seen = set()
        rank = 0
        for cid in cands:
            if cid >= 0:
                code = (int(lab_k1[cid]), int(lab_k2[cid]))
            else:
                pid = -1 - cid
                if pid < pool_size:
                    code = (int(pool_k1[pid]), int(pool_k2[pid]))
                else:
                    ei = pid - pool_size
                    code = (int(ext_k1[ei]), int(ext_k2[ei]))
            if code in seen:
                continue
            seen.add(code)
            rank += 1
            if code == target:
                ranks[i] = rank
                break
    return ranks


def summarize_ranks(ranks: np.ndarray, mask: np.ndarray) -> dict:
    r = ranks[mask]
    n = len(r)
    if n == 0:
        return {"n": 0}
    out = {"n": int(n)}
    for k in KS:
        out[f"r@{k}"] = round(float(((r > 0) & (r <= k)).mean()), 4)
    mrr25 = np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0).mean()
    out["mrr@25"] = round(float(mrr25), 4)
    return out


def paired_delta(base_r: np.ndarray, new_r: np.ndarray, mask: np.ndarray, k: int) -> dict:
    b = (base_r[mask] > 0) & (base_r[mask] <= k)
    n = (new_r[mask] > 0) & (new_r[mask] <= k)
    return {
        f"win@{k}": int((n & ~b).sum()),
        f"loss@{k}": int((b & ~n).sum()),
    }


@torch.inference_mode()
def check_class1_spectral(
    base_joint_dir: Path,
    new_export_dir: Path,
    device: torch.device,
) -> dict:
    molecules, spectra = query_frame(HOLDOUT)
    ref = np.load(HOLDOUT / REFERENCE)
    has_ref = ref.any(axis=1)
    banned = load_banned(HOLDOUT / BANNED)

    c1_idx = np.flatnonzero(has_ref)
    c1_mols = molecules[c1_idx.tolist()]
    tims_idx = c1_idx[c1_mols["timstof_share"].to_numpy() > 0]
    coc_idx = c1_idx[c1_mols["coconut"].to_numpy()]
    rng = np.random.default_rng(SEED)
    rest = np.setdiff1d(c1_idx, np.union1d(tims_idx, coc_idx))
    extra = rng.choice(rest, size=min(SPECTRAL_SAMPLE, len(rest)), replace=False)
    chosen = np.sort(np.unique(np.concatenate([tims_idx, coc_idx, extra])))

    sub_mols = molecules[chosen.tolist()]
    sub_ids = sub_mols["molecule_id"].to_list()
    sub_structs = sub_mols["structure"].to_numpy().astype(np.int64)
    sub_banned = [banned[i] for i in chosen.tolist()]
    sub_spec = spectra.filter(pl.col("molecule_id").is_in(sub_ids))

    groups = (
        sub_spec.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position").head(MAX_SPECTRA), pl.col("neutral_mass").median())
    )
    order_map = {mid: pos for pos, mid in enumerate(groups["molecule_id"].to_list())}
    perm = [order_map[mid] for mid in sub_ids]
    groups = groups[perm]

    def run_one(joint_dir: Path) -> np.ndarray:
        joint, cfg = load_joint(joint_dir, device)
        joint.model.denoiser = None
        joint.model.diffusion = None
        arrays = spectrum_arrays(sub_spec, cfg.spectra)
        exclusion = Exclusion(sub_banned, device)
        queries, query_owners = [], []
        slices = list(groups.iter_slices(16))
        with (
            exclusion.installed(joint.model.encoder.memory),
            torch.autocast(device.type, dtype=torch.float16),
        ):
            for first, part in enumerate(tqdm(slices, desc=f"c1-{joint_dir.name}")):
                positions = part["position"].to_list()
                indices = np.concatenate(positions)
                raw = spectrum_tensors(arrays, indices, indices)
                filtered_counts = (raw["mzs"] > 0).sum(dim=1).numpy()
                batch = batch_to(raw, device)
                sizes = [len(item) for item in positions]
                owners = np.repeat(np.arange(len(positions)), sizes)
                batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
                batch |= token_layout(filtered_counts, owners, len(positions))
                start = first * 16
                own = exclusion.ids()[start : start + len(positions)]
                batch["spectrum_structures"] = torch.from_numpy(own[owners]).to(device)
                q = joint.model.encoder.memory.encode(
                    joint.model.encoder.backbone_tokens(batch)[3]
                ).float()
                queries.append(q)
                query_owners.append(batch["spectrum_molecule"] + start)
        masses = groups["neutral_mass"].to_numpy().astype(np.float64)
        frame = spectral_frame(
            joint.model.encoder.memory,
            cfg.generation.mass_tolerance_ppm,
            torch.cat(queries),
            torch.cat(query_owners),
            masses,
            sub_ids,
            sub_structs,
            sub_banned,
        )
        del joint
        torch.cuda.empty_cache()
        ranks = np.zeros(len(sub_ids), dtype=np.int32)
        for i, (sids, truth) in enumerate(
            zip(frame["spectral_ids"].to_list(), sub_structs.tolist(), strict=True)
        ):
            if truth in sids:
                ranks[i] = sids.index(truth) + 1
        return ranks

    r_base = run_one(base_joint_dir)
    r_new = run_one(new_export_dir)

    libs = sub_mols["library"].to_numpy()
    is_coc = sub_mols["coconut"].to_numpy()
    is_e180 = np.array([str(x) == "enveda-180" for x in libs])
    is_tims = sub_mols["timstof_share"].to_numpy() > 0
    slices = {
        "all": np.ones(len(sub_ids), dtype=bool),
        "coconut": is_coc,
        "non_e180": ~is_e180,
        "e180": is_e180,
    }
    if is_tims.any():
        slices["timstof"] = is_tims

    report = {}
    for sname, smask in slices.items():
        if not smask.any():
            continue
        def stat(r):
            rr = r[smask]
            return {
                "n": int(len(rr)),
                "hit@1": round(float((rr == 1).mean()), 4),
                "hit@5": round(float(((rr > 0) & (rr <= 5)).mean()), 4),
                "hit@25": round(float(((rr > 0) & (rr <= 25)).mean()), 4),
                "mrr@25": round(
                    float(np.where((rr > 0) & (rr <= 25), 1.0 / np.maximum(rr, 1), 0.0).mean()),
                    4,
                ),
            }
        report[sname] = {
            "base": stat(r_base),
            "fp_max": stat(r_new),
            "win@1": int(((r_new[smask] == 1) & (r_base[smask] != 1)).sum()),
            "loss@1": int(((r_base[smask] == 1) & (r_new[smask] != 1)).sum()),
        }
    return report


class RetrievalGateCLI(CLISettings):
    model_config = describe(
        "Fold-0 retrieval gate for locked FP-Max v4: exports retrieval bundle via "
        "export_retrieval.py, checks Class-1 2.5M spectral kNN guardrail vs "
        "joint-definitive-fold0, and measures Class-2 85.8M PoolIndex Recall@1/5/25/100/150 "
        "and MRR@25 (both S98 Preranker and zero-prior FP-only) across five 100%-zero-leak "
        "suites (fold0 novel_coconut, fold0 novel_other, bench-multims2, bench-ext, bench-ead)"
    )

    encoder: Path = Field(
        default=Path("outputs/experiments/fp-max/enc-wiseft/wiseft_25base_75v3.ckpt")
    )
    mist: Path = Field(
        default=Path("outputs/experiments/fp-max/mist-np-v4/checkpoints/best_wiseft_25.ckpt")
    )
    oof_refiner: Path = Field(
        default=Path("outputs/experiments/fp-max/oof-refiner-v2/oof-refiner.pt")
    )
    oof_logits: Path = Field(
        default=Path("outputs/experiments/fp-max/oof-refiner-v2/oof_logits.npz")
    )
    base_joint: Path = Field(
        default=Path("outputs/kaggle/joint-definitive-fold0/dataset")
    )
    output: Path = Field(default=Path("outputs/experiments/fp-max/fold0-retrieval-gate"))

    def cli_cmd(self) -> None:
        started = time.perf_counter()
        configure_process(4)
        device = torch.device("cuda")
        self.output.mkdir(parents=True, exist_ok=True)
        export_dir = self.output / "export-f0"
        if not (export_dir / "joint.pt").exists():
            t0 = time.perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parents[1] / "pipeline/export_retrieval.py"),
                    "--encoder",
                    str(self.encoder),
                    "--mist",
                    str(self.mist),
                    "--output",
                    str(export_dir),
                ],
                check=True,
            )
            print(f"export_retrieval done in {time.perf_counter() - t0:.1f}s", flush=True)
        else:
            print("reusing existing export-f0", flush=True)

        t1 = time.perf_counter()
        c1_report = check_class1_spectral(self.base_joint, export_dir, device)
        print(f"class1 spectral done in {time.perf_counter() - t1:.1f}s", flush=True)
        print("CLASS1:", json.dumps(c1_report, indent=2), flush=True)

        t2 = time.perf_counter()
        config = checkpoint_config(export_dir / "joint.pt")
        train_blocks, oof_blocks = training_and_oof_blocks(config, self.oof_logits)
        meta, specs = build_class2_benchmark(config, train_blocks, oof_blocks)
        arm_probs, masses, enc_info = encode_class2_arms(
            self.base_joint, export_dir, self.oof_refiner, config, meta, specs, device
        )
        print(
            f"class2 encode done in {time.perf_counter() - t2:.1f}s {enc_info}",
            flush=True,
        )

        t3 = time.perf_counter()
        pool_masses_path = HOLDOUT / POOL_MASSES
        if pool_masses_path.exists():
            retrieval.pool_masses = lambda directory, dev: np.load(pool_masses_path)
        pool = RetrievalPool(POOL_DIR, RETRIEVAL_DIR, config.fingerprint.bits, device)
        holder = structure_holder(config, config.fingerprint.bits)
        holder.fingerprints, holder.formulas, holder.shifts = (
            item.to(device)
            for item in (holder.fingerprints, holder.formulas, holder.shifts)
        )
        index = PoolIndex(
            pool,
            config.generation.mass_tolerance_ppm,
            Preranker.load(STRUCTURES_DIR / PRERANKER, device),
            STRUCTURES_DIR,
        )
        lists = multi_arm_pool_lists(index, holder, arm_probs, masses, DEPTH, device)
        print(f"pool search done in {time.perf_counter() - t3:.1f}s", flush=True)

        t4 = time.perf_counter()
        t_codes = key_codes(meta["metric_key"])
        tk1 = t_codes["k1"].to_numpy()
        tk2 = t_codes["k2"].to_numpy()
        lab_c, pool_c, ext_c, in_univ = build_key_lookup(
            config, pool, meta["metric_key"]
        )
        ranks = {
            k: eval_ranks(v, tk1, tk2, lab_c, pool_c, ext_c, pool.size)
            for k, v in lists.items()
        }
        print(f"rank matching done in {time.perf_counter() - t4:.1f}s", flush=True)

        suite_arr = meta["suite"].to_numpy()
        lib_arr = meta["library"].to_numpy()
        nearest_arr = meta["nearest"].to_numpy()
        mass_arr = meta["mass"].to_numpy()
        slice_masks = {
            "novel_coconut": suite_arr == "novel_coconut",
            "novel_coconut/hard_knn": (suite_arr == "novel_coconut") & (nearest_arr < 0.65),
            "novel_coconut/mass>500": (suite_arr == "novel_coconut") & (mass_arr > 500.0),
            "novel_other": suite_arr == "novel_other",
            "bench_multims2": suite_arr == "bench-multims2",
            "bench_ext": suite_arr == "bench-ext",
            "bench_ext/reframe-timstof": (suite_arr == "bench-ext") & (lib_arr == "reframe-timstof"),
            "bench_ext/casmi2022": (suite_arr == "bench-ext") & (lib_arr == "casmi2022"),
            "bench_ext/massbank-2026-np": (suite_arr == "bench-ext") & (lib_arr == "massbank-2026-np"),
            "bench_ead": suite_arr == "bench-ead",
        }
        c2_report = {}
        for sc in ("preranker", "noprior"):
            c2_report[sc] = {}
            for sname, smask in slice_masks.items():
                in_mask = smask & in_univ
                entry = {
                    "n_total": int(smask.sum()),
                    "n_in_universe": int(in_mask.sum()),
                    "arms": {},
                    "paired_vs_base": {},
                }
                for arm in ("base", "static", "oof_refiner"):
                    entry["arms"][arm] = summarize_ranks(ranks[f"{sc}_{arm}"], in_mask)
                for arm in ("static", "oof_refiner"):
                    entry["paired_vs_base"][arm] = (
                        paired_delta(ranks[f"{sc}_base"], ranks[f"{sc}_{arm}"], in_mask, 25)
                        | paired_delta(ranks[f"{sc}_base"], ranks[f"{sc}_{arm}"], in_mask, 100)
                    )
                c2_report[sc][sname] = entry

        out = {
            "encoder": str(self.encoder),
            "mist": str(self.mist),
            "oof_refiner": str(self.oof_refiner),
            "base_joint": str(self.base_joint),
            "encode_info": enc_info,
            "class1_spectral": c1_report,
            "class2_pool": c2_report,
            "seconds": round(time.perf_counter() - started, 1),
        }
        (self.output / "report.json").write_text(json.dumps(out, indent=2))
        for sc in ("preranker", "noprior"):
            print(f"\n=== CLASS 2 POOL ({sc}, conditioned on in-universe) ===", flush=True)
            for sname, entry in c2_report[sc].items():
                b = entry["arms"]["base"]
                s = entry["arms"]["static"]
                o = entry["arms"]["oof_refiner"]
                ps = entry["paired_vs_base"]["static"]
                po = entry["paired_vs_base"]["oof_refiner"]
                print(
                    f"{sname:26s} (n={entry['n_in_universe']:4d}/{entry['n_total']:4d}) | "
                    f"base @1/.@25/@100/mrr: {b['r@1']:.4f}/{b['r@25']:.4f}/{b['r@100']:.4f}/{b['mrr@25']:.4f} | "
                    f"stat: {s['r@1']:.4f}/{s['r@25']:.4f}/{s['r@100']:.4f}/{s['mrr@25']:.4f} (W/L@100 {ps['win@100']}/{ps['loss@100']}) | "
                    f"oof: {o['r@1']:.4f}/{o['r@25']:.4f}/{o['r@100']:.4f}/{o['mrr@25']:.4f} (W/L@100 {po['win@100']}/{po['loss@100']})",
                    flush=True,
                )
        print(f"\ndone in {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    CliApp.run(RetrievalGateCLI)
