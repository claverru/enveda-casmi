import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import MAX_GUESSES, parse_guesses
from enveda_casmi.ranking.cleavage import cleavage_of
from enveda_casmi.ranking.dataset import (
    VALIDATION_ROOT,
    heavy_signature,
    molecule_spectra,
)
from scripts.adhoc.eval_cleavage_rerank import BENCHES, RUNS, TEAM
from scripts.adhoc.eval_merge import _warm_key_cache
from scripts.pipeline.cleavage_rerank import (
    Candidate,
    Gates,
    Molecule,
    load_model,
    molecules,
    rerank,
    score_groups,
    train_keys,
    unit_meta,
    unit_tables,
)

S117 = Gates(0.25, 1.5, 0.85, 5, 2.0, "tail", "centred")
KEPT_SEATS = 20
BENCH_TAGS = ("out86_tz", "in86_tz_np")


def decoder_lists(draws: pl.DataFrame) -> dict[tuple[str, str], pl.DataFrame]:
    ordered = draws.sort(["count", "first"], descending=[True, False])
    return {
        key: part.head(MAX_GUESSES)
        for key, part in ordered.partition_by(
            ["arm", "mid"], as_dict=True, maintain_order=True
        ).items()
    }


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


def first_hit(flags: list[bool]) -> float:
    return next((1 / place for place, hit in enumerate(flags, 1) if hit), 0.0)


def mean(values: list[float]) -> float | None:
    return round(float(np.mean(values)), 4) if values else None


class EvalDecoderInpaintRank(CLISettings):
    model_config = describe(
        "What do the decoder arms of eval_decoder_inpaint.py rank after CleavageRanker v2? MRR@25 of each "
        "arm's own top 25 by draw count before and after the same-formula reorder (all 133), and on the 59 "
        "bench molecules S98's list with seats 21-25 given to the arm's top unlisted draws, reordered by "
        "S117's gated post-step, against S98 and S117"
    )
    draws: Path = Field(description="Folder with results.json and draws.parquet")
    weights: Path = Field(
        default=Path("outputs/kaggle/cleavage-ranker-v2/dataset/cleavage-ranker.pt"),
        description="Packaged cleavage-ranker.pt",
    )
    experiment: Path = Field(
        default=Path("configs/baseline.yaml"), description="Spectrum backbone config"
    )
    train: Path = Field(
        default=Path("data/raw/train.parquet"), description="Competition train.parquet"
    )
    workers: int = Field(default=8, le=8, description="Processes for metric keys")

    def cli_cmd(self) -> None:
        device = torch.device("cuda")
        tags = {
            m["mid"]: m["tag"]
            for m in json.loads((self.draws / "results.json").read_text())["molecules"]
        }
        source = {mid: mid.split("::", 1)[1] for mid in tags}
        lists = decoder_lists(pl.read_parquet(self.draws / "draws.parquet"))
        arms = sorted({arm for arm, _ in lists})
        model = load_model(self.weights, self.experiment, device)
        spectra = {}
        for name in BENCHES:
            spectra |= molecule_spectra(TEAM / BENCHES[name] / "test.parquet")
        fold0 = [source[mid] for mid, tag in tags.items() if tag not in BENCH_TAGS]
        spectra |= molecule_spectra(VALIDATION_ROOT / "test.parquet", fold0)
        report = {"draws": str(self.draws), "own_list": {}, "s117_tail": {}}
        opened = {
            key: open_molecule("|".join(key), part["smiles"].to_list())
            for key, part in lists.items()
        }
        own_spectra = {
            m.mid: spectra[source[key[1]]]
            for key, m in opened.items()
            if source[key[1]] in spectra
        }
        logits = score_groups(model, list(opened.values()), own_spectra, device)
        for arm in arms:
            before, after = {}, {}
            for mid, tag in tags.items():
                part = lists.get((arm, mid))
                flags = [] if part is None else part["truth"].to_list()
                order = (
                    [] if part is None else rerank(opened[(arm, mid)], logits, S117)[0]
                )
                for scope in (tag, "all"):
                    before.setdefault(scope, []).append(first_hit(flags))
                    after.setdefault(scope, []).append(
                        first_hit([flags[seat] for seat in order])
                    )
            report["own_list"][arm] = {
                scope: {
                    "draw_count": mean(before[scope]),
                    "cleavage": mean(after[scope]),
                }
                for scope in before
            }
        e180, trained = train_keys(self.train)
        cache: dict[str, str | None] = {}
        rows = []
        for name in BENCHES:
            run, folder = TEAM / RUNS[name], TEAM / BENCHES[name]
            meta = pl.read_parquet(folder / "metadata.parquet").with_columns(
                pl.col("molecule_id").cast(pl.String)
            )
            wanted = {
                source[mid]: mid
                for mid, tag in tags.items()
                if tag in BENCH_TAGS and source[mid] in set(meta["molecule_id"])
            }
            submission = pl.read_csv(
                run / "submission-s98.csv",
                schema_overrides={"molecule_id": pl.String, "smiles": pl.String},
            ).filter(pl.col("molecule_id").is_in(list(wanted)))
            tables, keys_of = unit_tables(
                [run / "scored" / f"scored-{k}.parquet" for k in range(5)]
            )
            units = unit_meta([run / f"work-{k}" for k in range(5)])
            drawn = {
                text
                for (_, mid), part in lists.items()
                if mid in wanted.values()
                for text in part["smiles"].to_list()
            }
            listed = {
                text
                for raw in submission["smiles"]
                for text in parse_guesses(raw or "")
            }
            _warm_key_cache(
                drawn | listed | set(meta["smiles"]),
                cache,
                self.draws / "key_cache.parquet",
                self.workers,
            )
            keys_of = {text: cache.get(text) for text in drawn} | keys_of
            truths = {
                row["molecule_id"]: row["metric_key_rdkit26"]
                or cache.get(row["smiles"])
                for row in meta.iter_rows(named=True)
            }
            variants = {"s98": submission}
            for arm in arms:
                changed = []
                for molecule, raw in submission.iter_rows():
                    seats = parse_guesses(raw or "")
                    held = {keys_of.get(text) for text in seats}
                    part = lists.get((arm, wanted[molecule]))
                    fresh = [
                        text
                        for text in ([] if part is None else part["smiles"].to_list())
                        if keys_of.get(text) and keys_of[text] not in held
                    ][: MAX_GUESSES - KEPT_SEATS]
                    changed.append(
                        ";".join(seats[:KEPT_SEATS] + fresh + seats[KEPT_SEATS:])
                    )
                variants[arm] = submission.with_columns(smiles=pl.Series(changed))
            for variant, table in variants.items():
                found = molecules(table, tables, keys_of, units, e180, trained)
                scored = score_groups(model, found, spectra, device)
                for m in found:
                    order = rerank(m, scored, S117)[0]
                    keys = [c.key for c in m.candidates]
                    truth = truths.get(m.mid)
                    rows.append(
                        {
                            "variant": variant,
                            "mid": wanted[m.mid],
                            "tag": tags[wanted[m.mid]],
                            "listed": first_hit([k == truth for k in keys]),
                            "reranked": first_hit([keys[s] == truth for s in order]),
                        }
                    )
        frame = pl.DataFrame(rows)
        for variant in ["s98", *arms]:
            part = frame.filter(pl.col("variant") == variant)
            report["s117_tail"][variant] = {
                scope: {
                    "molecules": sub.height,
                    "before_post_step": mean(sub["listed"].to_list()),
                    "after_post_step": mean(sub["reranked"].to_list()),
                    "found": int((sub["reranked"] > 0).sum()),
                }
                for scope, sub in (
                    *((tag, part.filter(pl.col("tag") == tag)) for tag in BENCH_TAGS),
                    ("bench", part),
                )
            }
        (self.draws / "rank.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(EvalDecoderInpaintRank)
