import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import RDLogger
from scripts.adhoc.eval_decoder_inpaint import (
    COHORT_SIZE,
    COHORTS,
    DRAWS,
    UNITS,
    flat_draws,
    inpaint_draws,
    load_cohort,
    reference_index,
    retrieved_scaffolds,
    score,
)
from scripts.adhoc.eval_decoder_inpaint_rank import (
    BENCH_TAGS,
    S117,
    decoder_lists,
    first_hit,
    open_molecule,
)

import enveda_casmi
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.queries import CHECKPOINT, joint_config
from enveda_casmi.modeling.bits import TOP_BITS
from enveda_casmi.modular.formulas import FormulaList
from enveda_casmi.modular.joint import JointModel
from enveda_casmi.ranking.dataset import VALIDATION_ROOT, molecule_spectra
from enveda_casmi.training.pretraining import DECODER_PREFIXES
from scripts.adhoc.eval_cleavage_rerank import BENCHES, TEAM
from scripts.pipeline.cleavage_rerank import load_model, rerank, score_groups

DECODER_TOP_BITS = 128
DECODER = Path("outputs/training/decoder-inpaint-oof-cooldown/decoder.pt")
REFERENCE = Path("outputs/experiments/decoder-inpaint/reference")
RANKER = Path("outputs/kaggle/cleavage-ranker-v2/dataset/cleavage-ranker.pt")
EXPERIMENT = Path("configs/baseline.yaml")
TOP_SEATS = (1, 3)


def decoded(
    bench: Path, arms: list[str], cohort: list[dict]
) -> tuple[pl.DataFrame, dict]:
    saved = np.load(bench)
    if [c["mid"] for c in cohort] != list(saved["mids"]):
        raise ValueError("bench133.npz rows differ from the gate cohort")
    excluded = {c["key"] for c in cohort} | {c["ik14"] for c in cohort}
    index = reference_index(REFERENCE, excluded, 8)
    device = torch.device("cuda")
    config = joint_config(UNITS[0])
    joint = JointModel.load(UNITS[0] / CHECKPOINT, config, False).to(device).eval()
    state = torch.load(DECODER, map_location="cpu", weights_only=True)
    wanted = {
        name for name in joint.model.state_dict() if name.startswith(DECODER_PREFIXES)
    }
    if set(state) != wanted:
        raise ValueError("decoder weights do not match the decoder's keys")
    joint.model.load_state_dict(state, strict=False)
    lists = [
        FormulaList(formulas[:size], weights[:size] / max(weights[:size].sum(), 1e-300))
        for formulas, weights, size in zip(
            saved["formulas"], saved["weights"], saved["sizes"], strict=True
        )
    ]
    unit = {"joint": joint, "config": config, "lists": lists}
    formulas = [
        found.formulas[0].astype(np.int16) if len(found.formulas) else c["formula"]
        for found, c in zip(lists, cohort, strict=True)
    ]
    draws, scaffolds_hit = [], {}
    for arm in arms:
        probabilities = torch.from_numpy(saved[f"arm_{arm}"]).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            tokens = joint.tokens(probabilities)
        scaffolds = retrieved_scaffolds(probabilities, index, formulas)
        half = flat_draws(unit, tokens, cohort, DRAWS // 2, device)
        inpainted, _ = inpaint_draws(
            unit, tokens, cohort, scaffolds, DRAWS // 2, device
        )
        rows, unique = score(
            cohort, [a + b for a, b in zip(half, inpainted, strict=True)]
        )
        scaffolds_hit[arm] = {row["mid"]: row["scaffold_hit"] for row in rows}
        draws.extend({"arm": arm, **entry} for entry in unique)
    del joint
    torch.cuda.empty_cache()
    return pl.DataFrame(draws), scaffolds_hit


def ranked(draws: pl.DataFrame, cohort: list[dict], scaffolds: dict) -> dict:
    tags = {c["mid"]: c["tag"] for c in cohort}
    source = {mid: mid.split("::", 1)[1] for mid in tags}
    device = torch.device("cuda")
    model = load_model(RANKER, EXPERIMENT, device)
    spectra = {}
    for name in BENCHES:
        spectra |= molecule_spectra(TEAM / BENCHES[name] / "test.parquet")
    fold0 = [source[mid] for mid, tag in tags.items() if tag not in BENCH_TAGS]
    spectra |= molecule_spectra(VALIDATION_ROOT / "test.parquet", fold0)
    exact = draws.group_by("arm", "mid").agg(pl.col("truth").any())
    exact = {(arm, mid): hit for arm, mid, hit in exact.iter_rows()}
    lists = decoder_lists(draws)
    opened = {
        key: open_molecule("|".join(key), part["smiles"].to_list())
        for key, part in lists.items()
    }
    own = {
        m.mid: spectra[source[key[1]]]
        for key, m in opened.items()
        if source[key[1]] in spectra
    }
    logits = score_groups(model, list(opened.values()), own, device)
    report = {}
    for arm in sorted({arm for arm, _ in lists}):
        scopes = {}
        for mid, tag in tags.items():
            part = lists.get((arm, mid))
            flags = [] if part is None else part["truth"].to_list()
            order = [] if part is None else rerank(opened[(arm, mid)], logits, S117)[0]
            after = first_hit([flags[seat] for seat in order])
            row = {
                "exact": bool(exact.get((arm, mid), False)),
                "scaffold": bool(scaffolds.get(arm, {}).get(mid, False)),
                "mrr25_draw_count": first_hit(flags),
                "mrr25_crv2": after,
                **{f"crv2_top{seat}": after >= 1 / seat for seat in TOP_SEATS},
            }
            for scope in (tag, "all"):
                scopes.setdefault(scope, []).append(row)
        report[arm] = {
            scope: {
                "molecules": len(rows),
                "exact_hits": sum(r["exact"] for r in rows),
                "scaffold_hits": sum(r["scaffold"] for r in rows),
                **{
                    f"crv2_top{seat}_hits": sum(r[f"crv2_top{seat}"] for r in rows)
                    for seat in TOP_SEATS
                },
                "mrr25_draw_count": round(
                    float(np.mean([r["mrr25_draw_count"] for r in rows])), 4
                ),
                "mrr25_crv2": round(float(np.mean([r["mrr25_crv2"] for r in rows])), 4),
            }
            for scope, rows in scopes.items()
        }
    return report


class DecodeFpMaxBench(CLISettings):
    model_config = describe(
        "End-count gate of eval_fp_max.py fingerprints on the 133 zero-leak rows. With "
        "--bench: the frozen decoder-inpaint-oof-cooldown decoder (128 condition bits, so "
        "run it with the idea/graph-denoiser-inpaint worktree first on PYTHONPATH) over "
        "the fold-0 joint, each arm's fingerprints and the checkpoint's formula lists, "
        "the gate's mixed-fold0 arm (32 flat + 32 inpainting draws on the top-4 "
        "formula-compatible Murcko scaffolds retrieved with the arm's fingerprint), "
        "draws in draws.parquet. With --draws instead: an existing draws.parquet (an "
        "eval_msgpt.py output). Then CleavageRanker v2 (outputs/training/"
        "cleavage-ranker-v2, as packaged) reorders each arm's own top 25 by draw count "
        "under S117's gates: exact hits over every draw, post-CRv2 rank-1 and rank-1-3 "
        "hits, own-list MRR@25 by draw count and after CRv2, by cohort, into "
        "decode.json"
    )

    output: Path = Field(description="Folder for decode.json and draws.parquet")
    bench: Path | None = Field(
        default=None, description="bench133.npz of eval_fp_max.py"
    )
    draws: Path | None = Field(default=None, description="draws.parquet to rank only")
    arms: list[str] | None = Field(
        default=None, description="Arms of bench133.npz (all by default)"
    )

    def cli_cmd(self) -> None:
        RDLogger.DisableLog("rdApp.*")
        started = time.perf_counter()
        print(f"code {enveda_casmi.__file__} top bits {TOP_BITS}", flush=True)
        if (self.bench is None) == (self.draws is None):
            raise ValueError("pass exactly one of --bench and --draws")
        cohort, _ = load_cohort()
        if len(cohort) != COHORT_SIZE:
            raise ValueError(f"cohort has {len(cohort)} molecules, not {COHORT_SIZE}")
        self.output.mkdir(parents=True, exist_ok=True)
        scaffolds = {}
        if self.bench is not None:
            if TOP_BITS != DECODER_TOP_BITS:
                raise ValueError(
                    "put the graph-inpaint worktree's src first on PYTHONPATH"
                )
            arms = self.arms or [
                name.removeprefix("arm_")
                for name in np.load(self.bench).files
                if name.startswith("arm_")
            ]
            draws, scaffolds = decoded(self.bench, arms, cohort)
            draws.write_parquet(self.output / "draws.parquet")
        else:
            draws = pl.read_parquet(self.draws)
        report = ranked(draws, cohort, scaffolds)
        for arm, scopes in report.items():
            for scope in (*COHORTS, "all"):
                values = scopes.get(scope)
                if values:
                    print(f"{arm:24s} {scope:15s} {json.dumps(values)}", flush=True)
        (self.output / "decode.json").write_text(
            json.dumps(
                {
                    "source": str(self.bench or self.draws),
                    "decoder": str(DECODER),
                    "ranker": str(RANKER),
                    "arms": report,
                },
                indent=1,
            )
        )
        print(f"done in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    CliApp.run(DecodeFpMaxBench)
