import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from tqdm import tqdm

from enveda_casmi.chemistry import canonical_molecule, packed_fingerprint
from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import FingerprintConfig
from enveda_casmi.crossencoder.batches import TOKEN_BUDGET, ListBatches, evaluation_plan
from enveda_casmi.crossencoder.store import (
    BITS,
    GLACIER,
    PAIR_ROWS,
    PREDICTED_HEIGHT,
    PREDICTED_MZ,
    WORLDS,
    pack_directory,
)
from enveda_casmi.crossencoder.training import RankerModule, excluded, loader
from enveda_casmi.crossencoder.worlds import roll_partners

BLK_TOKENS = ("layers.", "blocks.", "transformer.", "self_attn", "cross_attn", "ffn")


def checkpoint_blk_norm(saved: dict) -> float:
    sd = saved.get("state_dict", saved)
    sq = 0.0
    for k, v in sd.items():
        if torch.is_floating_point(v) and any(tok in k for tok in BLK_TOKENS):
            sq += float(v.float().pow(2).sum())
    return float(sq**0.5)

COHORT_13 = (
    ("s53", "roles", 0.449),
    ("s41", "roles", 0.442),
    ("s63", "roles", 0.441),
    ("s42", "roles", 0.440),
    ("s50", "roles", 0.432),
    ("s60", "roles-deriv", 0.426),
    ("s56", "roles", 0.426),
    ("s62", "roles", 0.422),
    ("s58", "roles", 0.421),
    ("s67", "v3", 0.416),
    ("s59", "roles", 0.414),
    ("s61", "e2e-dca", 0.406),
    ("s57", "roles", 0.405),
)
RANK_CAP = 25
MODES = ("normal", "rolled_true", "nopred", "nopriors")
ROLLED_SEED = 20261127


def distinct_partners(partners: np.ndarray, molecules: pl.DataFrame) -> np.ndarray:
    stuck = np.flatnonzero(partners == np.arange(len(partners)))
    if len(stuck) < 2:
        return partners
    settings = FingerprintConfig(radius=2, bits=BITS)
    bits = np.zeros((len(stuck), BITS), np.uint8)
    for row, text in enumerate(molecules["smiles"].gather(stuck).to_list()):
        molecule = canonical_molecule(text)
        if molecule is not None:
            bits[row] = np.unpackbits(packed_fingerprint(molecule, settings))[:BITS]
    keys = molecules["metric_key"].to_numpy()[stuck]
    partners = partners.copy()
    partners[stuck] = stuck[roll_partners(bits, keys, ROLLED_SEED)]
    return partners


def world_mrr(
    df: pl.DataFrame, world: int, eligible: list[int], total_mols: int
) -> tuple[float, float, float, float, float]:
    sub = df.filter((pl.col("world") == world) & pl.col("molecule").is_in(eligible))
    if not sub.height or not eligible:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    truth = sub.filter("truth", ~pl.col("score").is_nan()).select("molecule", t="score")
    ranks = (
        sub.join(truth, on="molecule")
        .group_by("molecule")
        .agg(rank=1 + ((pl.col("score") >= pl.col("t")) & ~pl.col("truth")).sum())
        .with_columns(
            rr=pl.when(pl.col("rank") <= RANK_CAP)
            .then(1.0 / pl.col("rank"))
            .otherwise(0.0)
        )
    )
    n_elig = len(eligible)
    mrr_elig = float(ranks["rr"].sum()) / n_elig
    mrr_all = float(ranks["rr"].sum()) / total_mols
    hit_elig = ranks.height / n_elig
    top1_elig = int((ranks["rank"] == 1).sum()) / n_elig
    mrr_tr = float(ranks["rr"].mean()) if ranks.height else 0.0
    return mrr_elig, mrr_all, hit_elig, top1_elig, mrr_tr


def world_zstats(
    df: pl.DataFrame, world: int, eligible: list[int]
) -> tuple[float, float, float]:
    sub = df.filter((pl.col("world") == world) & pl.col("molecule").is_in(eligible))
    if not sub.height:
        return float("nan"), float("nan"), float("nan")
    grouped = (
        sub.group_by("molecule")
        .agg(
            n=pl.len(),
            mu=pl.col("score").mean(),
            sd=pl.col("score").std(ddof=0),
            s1=pl.col("score").max(),
            s2=pl.col("score").top_k(2).min(),
            rng=pl.col("score").max() - pl.col("score").min(),
        )
        .filter((pl.col("n") >= 2) & (pl.col("sd") > 0))
    )
    if not grouped.height:
        return float("nan"), float("nan"), float("nan")
    zm12 = float(((grouped["s1"] - grouped["s2"]) / grouped["sd"]).mean())
    zt1 = float(((grouped["s1"] - grouped["mu"]) / grouped["sd"]).mean())
    rng = float(grouped["rng"].mean())
    return zm12, zt1, rng


def suite_metrics(root: Path, suite: str, name: str, pack: str) -> dict:
    base = root / suite
    mols = (
        pl.read_parquet(base / "molecules.parquet")
        .with_row_index("molecule")
        .with_columns(pl.col("molecule").cast(pl.Int32))
    )
    scores_dir = base / "scores"
    norm = pl.read_parquet(scores_dir / f"{name}-normal.parquet")
    rt = pl.read_parquet(scores_dir / f"{name}-rolled_true.parquet")
    nopred = pl.read_parquet(scores_dir / f"{name}-nopred.parquet")
    nopriors = pl.read_parquet(scores_dir / f"{name}-nopriors.parquet")
    c2 = pl.read_parquet(
        base / "packs" / pack / "candidates-class2.parquet",
        columns=["molecule", "sid", "novo"],
    )
    w0_mols = norm.filter(pl.col("world") == 0)["molecule"].unique().to_list()
    w1_mols = mols.filter(~pl.col("massspecgym_train"))["molecule"].to_list()
    w0_mrr, _, _, _, _ = world_mrr(norm, 0, w0_mols, mols.height)
    w1_mrr, _, w1_hit, _, _ = world_mrr(norm, 1, w1_mols, mols.height)
    w2_mrr, _, _, _, _ = world_mrr(norm, 2, w1_mols, mols.height)
    _, p1_all, _, _, p1_tr = world_mrr(rt, 2, w1_mols, len(w1_mols))
    w1_np_mrr, _, _, p3b, _ = world_mrr(nopred, 1, w1_mols, mols.height)
    w0_zm12, w0_zt1, w0_rng = world_zstats(norm, 0, w0_mols)
    w1_zm12, w1_zt1, _ = world_zstats(norm, 1, w1_mols)
    sub_np = nopriors.filter(
        (pl.col("world") == 1) & pl.col("molecule").is_in(w1_mols)
    ).join(c2, on=["molecule", "sid"])
    stats = sub_np.group_by("molecule").agg(
        mu=pl.col("score").mean(), sd=pl.col("score").std(ddof=0)
    )
    sub_np = (
        sub_np.join(stats, on="molecule")
        .filter(pl.col("sd") > 0)
        .with_columns(z=(pl.col("score") - pl.col("mu")) / pl.col("sd"))
    )
    per_mol = (
        sub_np.group_by("molecule")
        .agg(
            z_novo=pl.col("z").filter("novo").mean(),
            z_other=pl.col("z").filter(~pl.col("novo")).mean(),
        )
        .drop_nulls()
    )
    p4 = (
        float((per_mol["z_novo"] - per_mol["z_other"]).mean())
        if per_mol.height
        else float("nan")
    )
    result = {
        "W0_MRR": w0_mrr,
        "W1_MRR": w1_mrr,
        "W1_Hit": w1_hit,
        "W2_MRR": w2_mrr,
        "P1_tr": p1_tr,
        "P1_all": p1_all,
        "P2_zm12": w0_zm12 - w1_zm12,
        "P2b_zt1": w0_zt1 - w1_zt1,
        "P3_dPr": w1_mrr - w1_np_mrr,
        "P3b_np1": p3b,
        "P4_novZ": p4,
        "W0_rng": w0_rng,
    }
    if suite == "bench-ext":
        reframe = mols.filter(pl.col("library") == "reframe-timstof")
        rf_w0 = sorted(set(w0_mols) & set(reframe["molecule"].to_list()))
        rf_w1 = reframe.filter(~pl.col("massspecgym_train"))["molecule"].to_list()
        rf_w0_mrr, _, _, _, _ = world_mrr(norm, 0, rf_w0, reframe.height)
        rf_w1_mrr, _, rf_w1_hit, _, _ = world_mrr(norm, 1, rf_w1, reframe.height)
        result["rf_W0_MRR"] = rf_w0_mrr
        result["rf_W1_Hit"] = rf_w1_hit
        result["rf_W1_MRR"] = rf_w1_mrr
    return result


def cohort_composites(
    all_metrics: dict[str, dict[str, dict]],
    ref_names: list[str],
    suites: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    stats = {}
    for suite in suites:
        for pillar in ("P1_tr", "P2_zm12", "P2b_zt1", "P3_dPr", "P4_novZ"):
            vals = np.array([all_metrics[m][suite][pillar] for m in ref_names], float)
            stats[(suite, pillar)] = (float(vals.mean()), float(vals.std(ddof=0)))

    def z(model: str, suite: str, pillar: str) -> float:
        mu, sd = stats[(suite, pillar)]
        return (all_metrics[model][suite][pillar] - mu) / sd

    out = {}
    for model in all_metrics:
        p3 = np.mean(
            [
                (-z(model, s, "P1_tr") - z(model, s, "P2_zm12") + z(model, s, "P3_dPr"))
                / 3.0
                for s in suites
            ]
        )
        p3z = np.mean(
            [
                (-z(model, s, "P1_tr") - z(model, s, "P2b_zt1") + z(model, s, "P3_dPr"))
                / 3.0
                for s in suites
            ]
        )
        p4 = np.mean(
            [
                (
                    -z(model, s, "P1_tr")
                    - z(model, s, "P2_zm12")
                    + z(model, s, "P3_dPr")
                    + z(model, s, "P4_novZ")
                )
                / 4.0
                for s in suites
            ]
        )
        p4z = np.mean(
            [
                (
                    -z(model, s, "P1_tr")
                    - z(model, s, "P2b_zt1")
                    + z(model, s, "P3_dPr")
                    + z(model, s, "P4_novZ")
                )
                / 4.0
                for s in suites
            ]
        )
        out[model] = {
            "3P": float(p3),
            "3P_zt1": float(p3z),
            "4P": float(p4),
            "4P_zt1": float(p4z),
        }
    return out


class Score(BaseModel):
    model_config = describe(
        "Score a ranker checkpoint across external OOD suites in all 4 modes "
        "(normal, rolled_true, nopred, nopriors) and print Stage A/B metrics"
    )

    checkpoint: Path = Field(description="Ranker Lightning checkpoint")
    name: str = Field(description="Score file tag under <suite>/scores/<name>-<mode>.parquet")
    pack: str = Field(description="Pack name under <suite>/packs/")
    predicted_dir: str | None = Field(
        default=None,
        description="Predicted peaks directory name under <suite>/ (default: predicted)",
    )
    suites: tuple[str, ...] = Field(
        default=("bench-multims2", "bench-ext"),
        description="Suites under --root to score",
    )
    root: Path = Field(default=Path("data/prepared"), description="Prepared data root")
    depth: int | None = Field(default=None, description="Optional depth override")
    tokens: int = Field(default=TOKEN_BUDGET, description="Padded stream tokens per batch")
    workers: int = Field(default=4, description="Loader workers")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        device = torch.device(self.device)
        saved = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        blk_norm = checkpoint_blk_norm(saved)
        print(f"checkpoint={self.checkpoint} blk_norm={blk_norm:.2f}", flush=True)
        for suite in self.suites:
            suite_root = self.root / suite
            options = saved["hyper_parameters"]["options"] | {
                "root": str(suite_root),
                "pack": str(pack_directory(suite_root, self.pack)),
                "compile": False,
            }
            if self.depth is not None:
                options["depth"] = self.depth
            module = RankerModule.load_from_checkpoint(
                self.checkpoint, map_location="cpu", options=options
            )
            module.setup("test")
            module.to(device).eval()
            cache = module.cache
            cache.open()
            cache.partners = distinct_partners(cache.partners, cache.molecules)
            if cache.forward_models:
                folder = suite_root / (self.predicted_dir or "predicted")
                print(
                    f"{suite}: predicted_dir={folder.name} -> {folder.resolve().name}",
                    flush=True,
                )
                if self.predicted_dir is not None and GLACIER in cache.forward_models:
                    glacier = tuple(
                        np.load(folder / part, mmap_mode="r")
                        for part in (PAIR_ROWS, PREDICTED_MZ, PREDICTED_HEIGHT)
                    )
                    cache.forward[cache.forward_models.index(GLACIER)] = glacier
                    cache.pair_rows, cache.predicted_mz, cache.predicted_height = (
                        cache.forward[0]
                    )
            members = np.arange(cache.size, dtype=np.int64)
            parts = {mode: [] for mode in MODES}
            for world in range(len(WORLDS)):
                lists = cache.lists[world]
                present = cache.eligible(world, members)
                if not len(present):
                    continue
                plan, worlds = evaluation_plan(cache, present, world, self.tokens)
                dataset = ListBatches(
                    cache, plan, worlds, 0, False, True, False, 0.0, 0.0, 0.0
                )
                for batch in tqdm(
                    loader(dataset, self.workers),
                    desc=f"{suite}:{WORLDS[world]}",
                    leave=False,
                ):
                    batch = {k: v.to(device) for k, v in batch.items()}
                    with (
                        torch.inference_mode(),
                        torch.autocast(device.type, dtype=torch.bfloat16),
                    ):
                        out_scores = {
                            "normal": module.model(batch, rolled=False)
                            .float()
                            .cpu()
                            .numpy(),
                            "rolled_true": module.model(batch, rolled=True)
                            .float()
                            .cpu()
                            .numpy(),
                        }
                        for mode, drop_name in (
                            ("nopred", "predicted"),
                            ("nopriors", "priors"),
                        ):
                            copy = dict(batch)
                            copy["drops"] = batch["drops"].clone()
                            copy["scalars"] = batch["scalars"].clone()
                            excluded(copy, (drop_name,))
                            out_scores[mode] = (
                                module.model(copy, rolled=False).float().cpu().numpy()
                            )
                    mol_ids = batch["molecules"].cpu().numpy()
                    for place, item in enumerate(mol_ids):
                        span = lists.span(int(item))
                        size = span.stop - span.start
                        base_cols = {
                            "molecule": np.full(size, item, np.int32),
                            "world": np.full(size, world, np.int8),
                            "sid": lists.sids[span],
                            "truth": lists.truth[span],
                        }
                        for mode in MODES:
                            parts[mode].append(
                                pl.DataFrame(
                                    base_cols | {"score": out_scores[mode][place, :size]}
                                )
                            )
            out_dir = suite_root / "scores"
            out_dir.mkdir(parents=True, exist_ok=True)
            for mode in MODES:
                pl.concat(parts[mode]).write_parquet(
                    out_dir / f"{self.name}-{mode}.parquet"
                )
            print(f"wrote {suite}/scores/{self.name}-*.parquet", flush=True)
        if all(
            (self.root / suite / "scores" / f"{self.name}-normal.parquet").exists()
            for suite in ("bench-multims2", "bench-ext")
        ):
            print_report(
                self.root, (f"{self.name}:{self.pack}",), "bench-ead" in self.suites
            )


def print_report(
    root: Path, extras: tuple[str, ...], include_ead: bool = False
) -> dict:
    suites = ("bench-multims2", "bench-ext")
    models = [(name, pack, lb) for name, pack, lb in COHORT_13]
    for item in extras:
        name, pack = item.split(":", 1)
        models.append((name, pack, None))
    metrics = {}
    for name, pack, _ in models:
        metrics[name] = {
            s: suite_metrics(root, s, name, pack) for s in suites
        }
        if include_ead and (root / "bench-ead/scores" / f"{name}-normal.parquet").exists():
            metrics[name]["bench-ead"] = suite_metrics(root, "bench-ead", name, pack)
    ref_names = [name for name, _, _ in COHORT_13]
    comp = cohort_composites(metrics, ref_names, suites)
    header = (
        f"{'Model':18} {'LB':>5} {'3P_ME':>8} {'3Pz_ME':>8} {'4P_ME':>8} {'4Pz_ME':>8} "
        f"{'rfHit':>6} {'rfW0':>6} {'MM2_P1':>6} {'MM2_P2':>7} {'MM2_P3':>7} "
        f"{'EXT_P1':>6} {'EXT_P2':>7} {'EXT_P3':>7}"
    )
    print(header)
    print("-" * len(header))
    for name, _, lb in models:
        m_mm2 = metrics[name]["bench-multims2"]
        m_ext = metrics[name]["bench-ext"]
        c = comp[name]
        lb_s = f"{lb:.3f}" if lb is not None else "  —  "
        print(
            f"{name:18} {lb_s:>5} {c['3P']:+8.4f} {c['3P_zt1']:+8.4f} {c['4P']:+8.4f} "
            f"{c['4P_zt1']:+8.4f} {m_ext['rf_W1_Hit']:6.4f} {m_ext['rf_W0_MRR']:6.4f} "
            f"{m_mm2['P1_tr']:6.4f} {m_mm2['P2_zm12']:+7.4f} {m_mm2['P3_dPr']:+7.4f} "
            f"{m_ext['P1_tr']:6.4f} {m_ext['P2_zm12']:+7.4f} {m_ext['P3_dPr']:+7.4f}"
        )
    if include_ead:
        ead_refs = [name for name, _, _ in COHORT_13 if name != "s61"]
        ead_metrics = {k: v for k, v in metrics.items() if "bench-ead" in v}
        ead_comp = cohort_composites(ead_metrics, ead_refs, ("bench-ead",))
        print("\n--- EAD Hold-out (n=12 ref) ---")
        for name, _, lb in models:
            if name not in ead_comp:
                continue
            m = ead_metrics[name]["bench-ead"]
            c = ead_comp[name]
            lb_s = f"{lb:.3f}" if lb is not None else "  —  "
            print(
                f"{name:18} {lb_s:>5} 3P={c['3P']:+7.4f} 3Pz={c['3P_zt1']:+7.4f} "
                f"4P={c['4P']:+7.4f} W0={m['W0_MRR']:.4f} W1={m['W1_MRR']:.4f} "
                f"Hit={m['W1_Hit']:.4f} P1={m['P1_tr']:.4f} P2={m['P2_zm12']:+.4f} "
                f"P3={m['P3_dPr']:+.4f} P4={m['P4_novZ']:+.4f}"
            )
    return {"metrics": metrics, "composites": comp}


class Report(BaseModel):
    model_config = describe(
        "Print Stage A and Stage B 13-model OOD calibration report for reference cohort plus --extras"
    )

    extras: tuple[str, ...] = Field(
        default=(),
        description="Extra models to include as name:pack pairs",
    )
    include_ead: bool = Field(default=False, description="Also print bench-ead table")
    root: Path = Field(default=Path("data/prepared"), description="Prepared data root")
    output: Path | None = Field(default=None, description="Optional JSON report path")

    def cli_cmd(self) -> None:
        report = print_report(self.root, self.extras, self.include_ead)
        if self.output is not None:
            self.output.write_text(json.dumps(report, indent=2))


class OODCLI(CLISettings):
    model_config = describe(
        "Score and report one-model rankers on the permanent external OOD suites "
        "(bench-multims2, bench-ext, bench-ead)"
    )

    score: CliSubCommand[Score] = command(Score)
    report: CliSubCommand[Report] = command(Report)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(OODCLI)
