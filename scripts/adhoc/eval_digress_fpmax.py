import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import RDLogger

import enveda_casmi
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.crossencoder.queries import CHECKPOINT, CONFIG
from enveda_casmi.evaluation.metrics import MAX_GUESSES
from enveda_casmi.modeling.bits import TOP_BITS
from enveda_casmi.modular.formulas import FormulaList
from enveda_casmi.modular.joint import JointModel, strip_removed_config
from enveda_casmi.ranking.cleavage import cleavage_of
from enveda_casmi.ranking.dataset import (
    VALIDATION_ROOT,
    heavy_signature,
    molecule_spectra,
)
from enveda_casmi.training.pretraining import DECODER_PREFIXES
from scripts.adhoc.eval_decoder_inpaint import (
    COHORT_SIZE,
    COHORTS,
    DRAWS,
    TEAM,
    flat_draws,
    inpaint_draws,
    reference_index,
    retrieved_scaffolds,
    score,
    summary,
)
from scripts.pipeline.cleavage_rerank import (
    Candidate,
    Gates,
    Molecule,
    load_model,
    rerank,
    score_groups,
)

BENCH_TAGS = ("out86_tz", "in86_tz_np")
S117 = Gates(0.25, 1.5, 0.85, 5, 2.0, "tail", "centred")
TOP_SEATS = (1, 3)


def bench_fingerprint(saved, arm: str, static_mix: float) -> np.ndarray:
    if static_mix > 0.0:
        if arm != "oof_refiner":
            raise ValueError("--static-mix > 0 requires --arm oof_refiner")
        oof = np.clip(saved["arm_oof_refiner"].astype(np.float32), 1e-6, 1.0 - 1e-6)
        base = np.clip(saved["arm_base"].astype(np.float32), 1e-6, 1.0 - 1e-6)
        blend = (1.0 - static_mix) * np.log(oof / (1.0 - oof)) + static_mix * np.log(
            base / (1.0 - base)
        )
        return (1.0 / (1.0 + np.exp(-blend))).astype(np.float32)
    return saved[f"arm_{arm}"].astype(np.float32)


def ranked_crv2(
    draws: pl.DataFrame,
    cohort: list[dict],
    ranker: Path,
    experiment: Path,
    device: torch.device,
) -> dict:
    def first_hit(flags: list[bool]) -> float:
        return next((1 / place for place, hit in enumerate(flags, 1) if hit), 0.0)

    def open_molecule(name: str, smiles: list[str]) -> Molecule:
        cleavages = [cleavage_of(text) for text in smiles]
        members: dict[tuple, list[int]] = {}
        for seat, found in enumerate(cleavages):
            if found is not None:
                members.setdefault(heavy_signature(found.graph), []).append(seat)
        return Molecule(
            name,
            ";".join(smiles),
            [
                Candidate(text, None, 0.0, False, False, False, False, False)
                for text in smiles
            ],
            0,
            0.0,
            0.0,
            [seats for seats in members.values() if len(seats) >= 2],
            cleavages,
        )

    tags = {c["mid"]: c["tag"] for c in cohort}
    source = {mid: mid.split("::", 1)[1] for mid in tags}
    model = load_model(ranker, experiment, device)
    spectra = {}
    for name in ("bench-main", "bench-ead-confirm"):
        spectra |= molecule_spectra(TEAM / name / "test.parquet")
    fold0 = [source[mid] for mid, tag in tags.items() if tag not in BENCH_TAGS]
    spectra |= molecule_spectra(VALIDATION_ROOT / "test.parquet", fold0)
    exact = draws.group_by("arm", "mid").agg(pl.col("truth").any())
    exact = {(arm, mid): hit for arm, mid, hit in exact.iter_rows()}
    ordered = draws.sort(["count", "first"], descending=[True, False])
    lists = {
        key: part.head(MAX_GUESSES)
        for key, part in ordered.partition_by(
            ["arm", "mid"], as_dict=True, maintain_order=True
        ).items()
    }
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
        scopes: dict[str, list[dict]] = {}
        for mid, tag in tags.items():
            part = lists.get((arm, mid))
            flags = [] if part is None else part["truth"].to_list()
            order = [] if part is None else rerank(opened[(arm, mid)], logits, S117)[0]
            after = first_hit([flags[seat] for seat in order])
            row = {
                "exact": bool(exact.get((arm, mid), False)),
                "mrr25_draw_count": first_hit(flags),
                "mrr25_crv2": after,
                **{f"crv2_top{seat}": after >= 1 / seat for seat in TOP_SEATS},
            }
            for scope in (tag, *(["bench"] if tag in BENCH_TAGS else []), "all"):
                scopes.setdefault(scope, []).append(row)
        report[arm] = {
            scope: {
                "molecules": len(rows),
                "exact_hits": sum(r["exact"] for r in rows),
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


class EvalDigressFpMax(CLISettings):
    model_config = describe(
        "Evaluate a 128-bit DiGress decoder.pt (or baseline joint decoder) directly on FP-Max v4 "
        "bench133.npz fingerprints across flat-fold0 (64 flat) and mixed-fold0 (32 flat + 32 inpaint), "
        "with CleavageRanker v2 MRR@25 scoring"
    )
    output: Path = Field(description="Output directory")
    bench: Path = Field(
        default=Path("outputs/experiments/fp-max/oof-refiner-v2/eval/bench133.npz"),
        description="bench133.npz of eval_fp_max.py",
    )
    cohort: Path = Field(
        default=Path(
            "outputs/experiments/fp-max/oof-refiner-v2/msgpt-oof_refiner/cohort.json"
        ),
        description="cohort.json matching bench133.npz rows",
    )
    arm: str = Field(default="oof_refiner", description="Arm of bench133.npz")
    static_mix: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional logit blend weight on arm_base vs arm_oof_refiner",
    )
    joint: Path = Field(
        default=Path("outputs/kaggle/joint-definitive-fold0/dataset"),
        description="Fold-0 joint folder providing architecture and diffusion schedule",
    )
    data_root: Path = Field(default=Path("data"), description="Repository data root")
    decoder: Path | None = Field(
        default=None,
        description="Optional trained decoder.pt overriding joint decoder weights",
    )
    reference: Path = Field(
        default=Path("outputs/experiments/decoder-inpaint/reference"),
        description="Masked reference index for scaffold retrieval",
    )
    workers: int = Field(default=4, le=16, description="Workers for reference index")
    rank_crv2: bool = Field(default=True, description="Run CleavageRanker v2 scoring")
    ranker: Path = Field(
        default=Path("outputs/kaggle/cleavage-ranker-v2/dataset/cleavage-ranker.pt"),
        description="Packaged cleavage-ranker.pt",
    )
    experiment: Path = Field(
        default=Path("configs/baseline.yaml"), description="Experiment config for CRv2"
    )
    msgpt_results: Path | None = Field(
        default=Path("outputs/experiments/msgpt-fpmax-5fold/eval-fold0/results.json"),
        description="Optional MS-GPT Fold-0 results.json to print union hits",
    )

    def cli_cmd(self) -> None:
        if TOP_BITS != 128:
            raise ValueError(f"expected TOP_BITS=128, got {TOP_BITS}")
        RDLogger.DisableLog("rdApp.*")
        started = time.perf_counter()
        print(f"code {enveda_casmi.__file__} top_bits={TOP_BITS}", flush=True)
        cohort = json.loads(self.cohort.read_text())
        for item in cohort:
            item["formula"] = np.array(item["formula"], dtype=np.int16)
        if len(cohort) != COHORT_SIZE:
            raise ValueError(f"cohort has {len(cohort)} molecules, not {COHORT_SIZE}")
        saved = np.load(self.bench)
        if [c["mid"] for c in cohort] != list(saved["mids"]):
            raise ValueError("bench133.npz rows differ from cohort.json")
        excluded = {c["key"] for c in cohort} | {c["ik14"] for c in cohort}
        index = reference_index(self.reference, excluded, self.workers)
        device = torch.device("cuda")
        raw = strip_removed_config(yaml.safe_load((self.joint / CONFIG).read_text()))
        raw["paths"]["data_root"] = str(self.data_root)
        raw["trainer"]["num_workers"] = 0
        config = ExperimentConfig.model_validate(raw)
        joint = (
            JointModel.load(self.joint / CHECKPOINT, config, False).to(device).eval()
        )
        if self.decoder is not None:
            state = torch.load(self.decoder, map_location="cpu", weights_only=True)
            wanted = {
                name
                for name in joint.model.state_dict()
                if name.startswith(DECODER_PREFIXES)
            }
            if set(state) != wanted:
                raise ValueError("decoder weights do not match model decoder keys")
            joint.model.load_state_dict(state, strict=False)
        lists = [
            FormulaList(
                formulas[:size], weights[:size] / max(weights[:size].sum(), 1e-300)
            )
            for formulas, weights, size in zip(
                saved["formulas"], saved["weights"], saved["sizes"], strict=True
            )
        ]
        unit = {"joint": joint, "config": config, "lists": lists}
        formulas = [
            found.formulas[0].astype(np.int16) if len(found.formulas) else c["formula"]
            for found, c in zip(lists, cohort, strict=True)
        ]
        probs = torch.from_numpy(
            bench_fingerprint(saved, self.arm, self.static_mix)
        ).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            tokens = joint.tokens(probs)
        scaffolds = retrieved_scaffolds(probs, index, formulas)
        arms = {"flat-fold0": flat_draws(unit, tokens, cohort, DRAWS, device)}
        half = flat_draws(unit, tokens, cohort, DRAWS // 2, device)
        inpainted, _ = inpaint_draws(
            unit, tokens, cohort, scaffolds, DRAWS // 2, device
        )
        arms["mixed-fold0"] = [a + b for a, b in zip(half, inpainted, strict=True)]
        del joint, unit, probs, tokens, lists
        torch.cuda.empty_cache()

        results = {
            "code": enveda_casmi.__file__,
            "top_bits": TOP_BITS,
            "decoder": None if self.decoder is None else str(self.decoder),
            "arm": self.arm,
            "static_mix": self.static_mix,
            "arms": {},
        }
        draws = []
        for name, drawn in arms.items():
            rows, unique = score(cohort, drawn)
            results["arms"][name] = {"summary": summary(rows), "rows": rows}
            draws.extend({"arm": name, **entry} for entry in unique)
            for tag, values in results["arms"][name]["summary"].items():
                print(
                    f"{name:12s} {tag:15s} n={values['molecules']:3d} "
                    f"hit {values['hits']:3d} {values['hit']:.3f} "
                    f"scaffold {values['scaffold_hit']:.3f} "
                    f"tanimoto {values['median_tanimoto']:.3f} "
                    f"valid {values['valid']:.2f} "
                    f"7+ {values['rings7']:.2f} 8-11 {values['rings8_11']:.2f} "
                    f"bridged {values['bridged']:.2f}",
                    flush=True,
                )
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "results.json").write_text(json.dumps(results, indent=1))
        draws_df = pl.DataFrame(draws)
        draws_df.write_parquet(self.output / "draws.parquet")

        if self.msgpt_results is not None and self.msgpt_results.exists():
            ms_rows = json.loads(self.msgpt_results.read_text())["arms"][
                "adapted/flat-fold0"
            ]["rows"]
            ms_hits = {r["mid"] for r in ms_rows if r["hit"]}
            for name in ("flat-fold0", "mixed-fold0"):
                dg_hits = {r["mid"] for r in results["arms"][name]["rows"] if r["hit"]}
                print(
                    f"union({name}, msgpt-f0): DG={len(dg_hits)} MS={len(ms_hits)} union={len(dg_hits | ms_hits)}/133",
                    flush=True,
                )

        if self.rank_crv2:
            report = ranked_crv2(draws_df, cohort, self.ranker, self.experiment, device)
            for name, scopes in report.items():
                for scope in (*COHORTS, "bench", "all"):
                    if scope in scopes:
                        print(
                            f"crv2 {name:12s} {scope:15s} {json.dumps(scopes[scope])}",
                            flush=True,
                        )
            (self.output / "crv2.json").write_text(
                json.dumps(
                    {
                        "decoder": None if self.decoder is None else str(self.decoder),
                        "arm": self.arm,
                        "static_mix": self.static_mix,
                        "ranker": str(self.ranker),
                        "arms": report,
                    },
                    indent=1,
                )
            )
        print(
            f"done in {time.perf_counter() - started:.0f}s -> {self.output}", flush=True
        )


if __name__ == "__main__":
    CliApp.run(EvalDigressFpMax)
