import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from enveda_casmi.modular.fp_union import (
    ADDUCT_SHARES,
    BitRefiner,
    ContextGate,
    fingerprint_terms,
)
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.dataset import FINGERPRINTS, FORMULAS
from enveda_casmi.data.spectra import PEAK_COLUMNS
from enveda_casmi.mist.model import Mist
from enveda_casmi.modular.bundles import bank_memory
from enveda_casmi.modular.joint import JointModel
from enveda_casmi.training.splits import LABELLED_SOURCE, fold_blocks, fold_role_table

sys.path.insert(0, str(Path(__file__).parent))
from eval_fp_max import (
    HOLDOUT,
    FpSuites,
    SpectraSet,
    bench_blocks,
    checkpoint_config,
)
from train_fp_max import fold_training_rows, leak_free

SHARES = Path("outputs/experiments/mist/bit-radii/shares.npy")
VALIDATION_SHARE = 0.10
SEED = 20261209
GATE_LEARNING_RATE = 3e-3
GATE_BATCH = 1024
GATE_EPOCHS = 40
GATE_PATIENCE = 4
REFINER_LEARNING_RATE = 3e-4
REFINER_DECAY = 1e-2
REFINER_BATCH = 256
REFINER_EPOCHS = 30
REFINER_PATIENCE = 3
SCALE_FLOOR = 0.1
CACHE = "cache.npz"
HALF = ("encoder_logits",)


class StageB(CLISettings):
    model_config = describe(
        "FP-Max v3 Stage B: strictly out-of-sample calibration and a top-256 bit "
        "refiner on a frozen Stage-A checkpoint. Stage-B molecules are fold-0 hold-out "
        "strictly novel molecules (novel, not MassSpecGym training; one per structure, "
        "most spectra) whose metric-key or raw-key InChIKey blocks miss every block of "
        "the eval suites (novel COCONUT, 2,000 novel other, the 133 cohort), "
        "bench-main and bench-ead-confirm; 0 block overlap with those and with Stage A's "
        "leak-free training rows is asserted. 90/10 train / inner-validation split by "
        "metric-key block. The checkpoint's encoder and frozen MIST run once on the "
        "strict bank (cache.npz: encoder_logits float16, mist, context and formula "
        "float32, truth bool). B1: a ContextGate (encoder and MIST scale + shift from "
        "1 / 0 / .642 / -.417, context MLP 17 -> 32 -> alpha, gamma starting at .65 / "
        ".25, adduct shares unscaled and continuous scalars standardised with floor .1 "
        "and clipped to [-5, 5]) mixes the calibrated logits in probability and logit "
        "space (encoder alone without MIST); AdamW 3e-3, batch 1,024. B2: a BitRefiner "
        "on B1's top-256 bits (bit embedding + calibrated encoder, MIST and B1 logits, "
        "radius-0/1 share, bank marginal logit; formula and context tokens; 2 pre-norm "
        "transformer layers, width 256, zero-initialised residual) on frozen B1; AdamW "
        "3e-4, decay 1e-2, batch 256. Both minimise cosine + .25 soft Tanimoto + .5 BCE "
        "and keep the best inner-validation cosine (patience 4 / 3). Writes stage-b.pt "
        "(eval_fp_max.py --stage-b) and report.json"
    )

    checkpoint: Path = Field(description="train_fp_max.py final_cooldown.ckpt")
    annotations: Path = Field(
        description="build_joint_annotations.py folder of the Stage-A run"
    )
    output: Path = Field(description="Folder to write")
    mist: Path | None = Field(
        default=None,
        description="Standalone Mist.load checkpoint to replace joint.fingerprint",
    )
    limit: int | None = Field(
        default=None, description="Use this many Stage-B molecules (smoke)"
    )
    fold: int = Field(
        default=0, ge=0, description="Validation fold held out (0..fold_count-1)"
    )

    def cli_cmd(self) -> None:
        run(self)


def holdout_dir(fold: int) -> Path:
    if fold == 0:
        return HOLDOUT
    return Path(f"outputs/experiments/one-model-ranker/fold{fold}-definitive/holdout")


def stage_b_molecules(
    config, suites: FpSuites, annotations: Path, limit: int | None, fold: int = 0
) -> tuple[pl.DataFrame, dict]:
    molecules = pl.read_parquet(holdout_dir(fold) / "molecules.parquet").filter(
        pl.col("novel") & ~pl.col("massspecgym_train")
    )
    picked = molecules.sort(
        ["structure", "spectra", "molecule_id"], descending=[False, True, False]
    ).unique("structure", keep="first", maintain_order=True)
    roles = fold_role_table(config, fold).filter(pl.col("source") == LABELLED_SOURCE)
    suite_structures = pl.DataFrame({"structure": suites.structures}).cast(
        {"structure": roles["structure"].dtype}
    )
    forbidden = (
        set(fold_blocks(roles.join(suite_structures, on="structure")).to_list())
        | {block for block in suites.blocks if block}
        | suites.cohort_blocks
        | bench_blocks()
    )
    listed = pl.Series(sorted(forbidden)).implode()
    blocks = roles.select(
        "structure",
        blocks=pl.concat_list(pl.col("metric_key").str.slice(0, 14), "raw_keys"),
    )
    tagged = picked.join(blocks, on="structure", how="left")
    hit = (
        pl.col("blocks")
        .list.eval(pl.element().is_in(listed))
        .list.any()
        .fill_null(True)
    )
    kept = tagged.filter(~hit)
    if limit is not None:
        kept = kept.sample(min(limit, kept.height), seed=SEED)
    kept = kept.sort("structure")
    kept_blocks = set(
        kept.select(pl.col("blocks").explode().drop_nulls())["blocks"].to_list()
    )
    rows, _ = leak_free(
        fold_training_rows(config, annotations, fold), config, suites.banned, fold
    )
    trained = set(
        fold_blocks(
            roles.join(rows.select("metric_key").unique(), on="metric_key")
        ).to_list()
    ) | set(rows["metric_key"].drop_nulls().str.slice(0, 14).unique().to_list())
    stats = {
        "candidates": picked.height,
        "dropped_for_suite_blocks": tagged.height - tagged.filter(~hit).height,
        "kept": kept.height,
        "suite_block_overlap": len(kept_blocks & forbidden),
        "stage_a_block_overlap": len(kept_blocks & trained),
    }
    if stats["suite_block_overlap"] or stats["stage_a_block_overlap"]:
        raise ValueError(f"Stage-B blocks leak: {stats}")
    keys = kept["metric_key"].str.slice(0, 14).to_list()
    validation = np.array(
        [
            int.from_bytes(key.encode()[-4:], "little") % 1000 < VALIDATION_SHARE * 1000
            for key in keys
        ]
    )
    return kept.with_columns(validation=pl.Series(validation)), stats


def stage_b_set(
    config, suites: FpSuites, kept: pl.DataFrame, fold: int = 0
) -> SpectraSet:
    mids = ("stage_b::" + kept["molecule_id"].cast(pl.String)).to_list()
    spectra = (
        pl.scan_parquet(holdout_dir(fold) / "test.parquet")
        .select("molecule_id", *PEAK_COLUMNS)
        .with_columns(pl.col("molecule_id").cast(pl.String))
        .join(
            kept.lazy().select(
                pl.col("molecule_id").cast(pl.String),
                mid=pl.lit("stage_b::") + pl.col("molecule_id").cast(pl.String),
            ),
            on="molecule_id",
            maintain_order="left",
        )
        .with_columns(molecule_id=pl.col("mid"))
        .drop("mid")
        .collect()
    )
    fingerprints = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    formulas = np.load(config.structures_dir / FORMULAS, mmap_mode="r")
    structures = kept["structure"].to_numpy()
    truth = np.unpackbits(np.asarray(fingerprints[structures]), axis=1)[
        :, : config.fingerprint.bits
    ]
    found = SpectraSet()
    found.build(config, spectra, mids, truth, np.asarray(formulas[structures]))
    found.masked_structures = suites.masked_structures
    return found


def cosine(logits: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(logits.float().sigmoid(), truth, dim=1)


def gate_inputs(cache: dict, index: torch.Tensor) -> tuple:
    return (
        cache["encoder_logits"][index].float(),
        cache["mist"][index].float(),
        cache["context"][index].float(),
        cache["has_mist"][index],
    )


@torch.no_grad()
def gate_score(gate: ContextGate, cache: dict, rows: torch.Tensor) -> float:
    gate.eval()
    scores = [
        cosine(gate(*gate_inputs(cache, part))[0], cache["truth"][part].float())
        for part in rows.split(GATE_BATCH)
    ]
    return float(torch.cat(scores).mean())


def refiner_logits(
    gate: ContextGate, refiner: BitRefiner, cache: dict, index: torch.Tensor
) -> torch.Tensor:
    with torch.no_grad():
        one, encoder, mist = gate(*gate_inputs(cache, index))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return refiner(
            one,
            encoder,
            mist,
            cache["formula"][index].float(),
            gate.normalized(cache["context"][index].float()),
        )


@torch.no_grad()
def refiner_score(
    gate: ContextGate, refiner: BitRefiner, cache: dict, rows: torch.Tensor
) -> float:
    refiner.eval()
    scores = [
        cosine(refiner_logits(gate, refiner, cache, part), cache["truth"][part].float())
        for part in rows.split(REFINER_BATCH * 4)
    ]
    return float(torch.cat(scores).mean())


def fitted(
    name: str,
    module: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_of,
    score_of,
    train: torch.Tensor,
    validation: torch.Tensor,
    batch: int,
    epochs: int,
    patience: int,
) -> dict:
    generator = torch.Generator(device=train.device).manual_seed(SEED)
    start = score_of(validation)
    best, best_epoch, stale = start, 0, 0
    best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}
    history = []
    for epoch in tqdm(range(1, epochs + 1), desc=name):
        module.train()
        order = train[
            torch.randperm(len(train), device=train.device, generator=generator)
        ]
        total = 0.0
        for part in order.split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_of(part)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(part)
        score = score_of(validation)
        history.append({"epoch": epoch, "loss": total / len(train), "val_cos": score})
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    module.load_state_dict(best_state)
    module.eval()
    return {
        "val_cos_start": start,
        "val_cos_best": best,
        "best_epoch": best_epoch,
        "history": history,
    }


def run(cli: StageB) -> None:
    started = time.perf_counter()
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    config = checkpoint_config(cli.checkpoint)
    joint = JointModel.load(cli.checkpoint, config, False)
    joint.model.denoiser = None
    joint.model.diffusion = None
    if cli.mist is not None:
        joint.fingerprint = Mist.load(cli.mist, device)
    joint.to(device).eval()
    suites = FpSuites(config, fold=cli.fold)
    kept, stats = stage_b_molecules(
        config, suites, cli.annotations, cli.limit, fold=cli.fold
    )
    print(json.dumps(stats), flush=True)
    bank_memory(joint, config, device, suites.excluded)
    molecules = stage_b_set(config, suites, kept, fold=cli.fold)
    encoding = time.perf_counter()
    encoded, masked = molecules.masked_encoded(joint, device)
    encode_seconds = time.perf_counter() - encoding
    marginal = joint.model.encoder.memory.marginal().float().cpu()
    shares = torch.from_numpy(np.load(SHARES)).float()
    cli.output.mkdir(parents=True, exist_ok=True)
    arrays = {
        "encoder_logits": encoded.encoder_logits,
        "mist": encoded.mist,
        "context": encoded.context,
        "formula": encoded.formula,
        "has_mist": encoded.has_mist,
        "truth": molecules.truth.to(device).bool(),
    }
    np.savez(
        cli.output / CACHE,
        validation=kept["validation"].to_numpy(),
        mids=np.array(molecules.mids),
        **{
            name: (value.half() if name in HALF else value).cpu().numpy()
            for name, value in arrays.items()
        },
    )
    del joint, encoded
    torch.cuda.empty_cache()
    cache = {
        name: value.half() if name in HALF else value for name, value in arrays.items()
    }
    validation = torch.from_numpy(kept["validation"].to_numpy()).to(device)
    train_rows = torch.nonzero(~validation, as_tuple=False).flatten()
    validation_rows = torch.nonzero(validation, as_tuple=False).flatten()
    context = cache["context"][train_rows].float()
    mean = context.mean(dim=0).cpu()
    scale = context.std(dim=0).clamp_min(SCALE_FLOOR).cpu()
    mean[:ADDUCT_SHARES] = 0.0
    scale[:ADDUCT_SHARES] = 1.0
    gate = ContextGate(mean, scale).to(device)

    def gate_loss(index: torch.Tensor) -> torch.Tensor:
        logits = gate(*gate_inputs(cache, index))[0]
        return fingerprint_terms(
            logits.sigmoid(), logits, cache["truth"][index].float()
        )

    one = fitted(
        "B1",
        gate,
        torch.optim.AdamW(gate.parameters(), lr=GATE_LEARNING_RATE, weight_decay=0.0),
        gate_loss,
        lambda rows: gate_score(gate, cache, rows),
        train_rows,
        validation_rows,
        GATE_BATCH,
        GATE_EPOCHS,
        GATE_PATIENCE,
    )
    gate.requires_grad_(False)
    refiner = BitRefiner(shares, marginal).to(device)

    def refiner_loss(index: torch.Tensor) -> torch.Tensor:
        logits = refiner_logits(gate, refiner, cache, index).float()
        return fingerprint_terms(
            logits.sigmoid(), logits, cache["truth"][index].float()
        )

    two = fitted(
        "B2",
        refiner,
        torch.optim.AdamW(
            refiner.parameters(),
            lr=REFINER_LEARNING_RATE,
            weight_decay=REFINER_DECAY,
            fused=True,
        ),
        refiner_loss,
        lambda rows: refiner_score(gate, refiner, cache, rows),
        train_rows,
        validation_rows,
        REFINER_BATCH,
        REFINER_EPOCHS,
        REFINER_PATIENCE,
    )
    report = {
        "checkpoint": str(cli.checkpoint),
        "mist": None if cli.mist is None else str(cli.mist),
        "molecules": stats,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "bank_spectra_masked": masked,
        "has_mist_share": float(cache["has_mist"].float().mean()),
        "encode_seconds": round(encode_seconds, 1),
        "gate": {k: v for k, v in one.items() if k != "history"},
        "gate_parameters": {
            name: round(float(value), 4)
            for name, value in gate.named_parameters()
            if value.numel() == 1
        },
        "refiner": {k: v for k, v in two.items() if k != "history"},
        "history": {"gate": one["history"], "refiner": two["history"]},
        "seconds": round(time.perf_counter() - started, 1),
    }
    torch.save(
        {
            "gate": gate.state_dict(),
            "refiner": refiner.state_dict(),
            "mean": gate.mean.cpu(),
            "scale": gate.scale.cpu(),
            "shares": shares,
            "marginal": marginal,
            "report": report,
        },
        cli.output / "stage-b.pt",
    )
    (cli.output / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    CliApp.run(StageB)
