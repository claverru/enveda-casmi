import json
import math
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import (
    MAX_GUESSES,
    parse_guesses,
    validate_submission,
)
from enveda_casmi.ranking.cleavage import cleavage_of
from enveda_casmi.ranking.dataset import (
    NO_RANK,
    assemble,
    collate,
    heavy_signature,
    molecule_spectra,
)
from enveda_casmi.ranking.model import CleavageRanker, RankerSettings

E180 = "enveda-180"
MIN_E180_KEYS = 100_000
LISTS_PER_BATCH = 1
REASONS = ("same_tier", "upward_tier", "deriv_exception")


@dataclass(frozen=True)
class Candidate:
    smiles: str
    key: str | None
    logprob: float
    deriv: bool
    coconut: bool
    labelled: bool
    e180: bool
    trained: bool


@dataclass
class Molecule:
    mid: str
    raw: str
    candidates: list[Candidate]
    unit_agree: int
    delta_lp: float
    best_spectral: float
    groups: list[list[int]]
    cleavages: list


@dataclass(frozen=True)
class Gates:
    lam: float
    tau_deriv: float
    library_lock: float
    agree_lock: int
    delta_lock: float
    locked: str
    scaling: str


def documented(c: Candidate) -> bool:
    return c.coconut or ((c.labelled or c.trained) and not c.e180)


def low(c: Candidate, exempt: bool) -> bool:
    return not (c.coconut or c.labelled or c.trained or exempt)


def illegal(mover: Candidate, leader: Candidate, exempt: bool) -> bool:
    return (mover.e180 and not leader.e180) or (
        low(mover, exempt) and documented(leader)
    )


def train_keys(train: Path) -> tuple[set[str], set[str]]:
    table = (
        pl.scan_parquet(train)
        .select("inchikey14", "ingest_lib")
        .unique()
        .group_by("inchikey14")
        .agg(only=(pl.col("ingest_lib") == E180).all())
        .collect()
    )
    only = set(table.filter("only")["inchikey14"].to_list())
    if len(only) <= MIN_E180_KEYS:
        raise ValueError(f"only {len(only)} Enveda-180-only training keys")
    return only, set(table["inchikey14"].to_list())


def unit_tables(scored: list[Path]) -> tuple[list[dict], dict[str, str]]:
    tables, keys_of = [], {}
    for path in scored:
        found = {}
        for mid, keys, smiles, scores, total in pl.read_parquet(
            path, columns=["molecule_id", "keys", "smiles", "scores", "logsumexp"]
        ).iter_rows():
            values = np.asarray(scores, np.float64) - total
            found[str(mid)] = (
                dict(zip(keys, values.tolist(), strict=True)),
                float(values.min()),
                keys[int(np.argmax(values))],
            )
            for s, k in zip(smiles, keys, strict=True):
                keys_of.setdefault(s, k)
        tables.append(found)
    return tables, keys_of


def unit_meta(works: list[Path]) -> pl.DataFrame:
    frames = []
    for work in works:
        ids = (
            pl.read_parquet(work / "molecules.parquet", columns=["molecule_id"])
            .with_row_index("molecule")
            .with_columns(
                pl.col("molecule").cast(pl.Int32), pl.col("molecule_id").cast(pl.String)
            )
        )
        packs = sorted((work / "packs").glob("*/candidates-class2.parquet"))
        if len(packs) != 1:
            raise FileNotFoundError(f"{work}: candidates-class2 packs {packs}")
        structures = pl.read_parquet(
            work / "structures.parquet", columns=["sid", "key", "coconut", "labelled"]
        )
        frames.append(
            pl.read_parquet(
                packs[0],
                columns=[
                    "molecule",
                    "sid",
                    "spectral_rank",
                    "spectral_score",
                    "deriv_rank",
                ],
            )
            .join(ids, on="molecule")
            .join(structures, on="sid")
            .select(
                "molecule_id",
                "key",
                spectral=pl.when(pl.col("spectral_rank") >= 0)
                .then(pl.col("spectral_score"))
                .otherwise(0.0),
                deriv=pl.col("deriv_rank") >= 0,
                coconut=pl.col("coconut") > 0,
                labelled=pl.col("labelled") >= 0,
            )
        )
    return (
        pl.concat(frames)
        .group_by("molecule_id", "key")
        .agg(
            pl.col("spectral").max(),
            pl.col("deriv").any(),
            pl.col("coconut").any(),
            pl.col("labelled").any(),
        )
    )


def molecules(
    submission: pl.DataFrame,
    tables: list[dict],
    keys_of: dict[str, str],
    meta: pl.DataFrame,
    e180: set[str],
    trained: set[str],
) -> list[Molecule]:
    flags = {(m, k): (d, c, lab) for m, k, _, d, c, lab in meta.iter_rows()}
    best = dict(
        meta.filter(~pl.col("key").is_in(list(e180)))
        .group_by("molecule_id")
        .agg(pl.col("spectral").max())
        .iter_rows()
    )
    covered = set(meta["molecule_id"].to_list())
    cleavages: dict[str, object] = {}
    found = []
    for mid, raw in submission.iter_rows():
        listed = parse_guesses(raw or "")[:MAX_GUESSES]
        units = [table[mid] for table in tables if mid in table]
        if len(units) != len(tables) or not listed:
            continue
        candidates = []
        for smiles in listed:
            key = keys_of.get(smiles)
            deriv, coconut, labelled = flags.get((mid, key), (False, False, False))
            candidates.append(
                Candidate(
                    smiles,
                    key,
                    float(
                        np.mean([values.get(key, floor) for values, floor, _ in units])
                    ),
                    deriv,
                    coconut,
                    labelled,
                    key in e180,
                    key in trained,
                )
            )
        rivals = [c.logprob for c in candidates[1:]]
        members: dict[tuple, list[int]] = {}
        for seat, smiles in enumerate(listed):
            if smiles not in cleavages:
                cleavages[smiles] = cleavage_of(smiles)
            if cleavages[smiles] is not None:
                members.setdefault(heavy_signature(cleavages[smiles].graph), []).append(
                    seat
                )
        found.append(
            Molecule(
                mid,
                raw,
                candidates,
                sum(top == candidates[0].key for _, _, top in units),
                candidates[0].logprob - max(rivals) if rivals else math.inf,
                float(best.get(mid, 0.0))
                if mid in covered and all(c.key for c in candidates)
                else math.inf,
                [seats for seats in members.values() if len(seats) >= 2],
                [cleavages[s] for s in listed],
            )
        )
    return found


def load_model(weights: Path, experiment: Path, device: torch.device) -> CleavageRanker:
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    with tempfile.TemporaryDirectory() as folder:
        config = Path(folder) / "graph-config.pt"
        torch.save({"config": saved["graph_config"]}, config)
        options = RankerSettings.model_validate(
            saved["settings"]
            | {"graph_weights": str(config), "experiment": str(experiment)}
        )
        model = CleavageRanker(options, pretrained=False)
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()


def score_groups(
    model, found: list[Molecule], spectra: dict, device: torch.device
) -> dict[tuple[str, int], np.ndarray]:
    lists = [
        ((m.mid, g), [m.cleavages[s] for s in seats], spectra[m.mid])
        for m in found
        if m.mid in spectra
        for g, seats in enumerate(m.groups)
    ]
    logits = {}
    for start in range(0, len(lists), LISTS_PER_BATCH):
        chunk = lists[start : start + LISTS_PER_BATCH]
        items = [
            assemble(group, sp, 0, False, np.full(len(group), NO_RANK, np.int32))
            for _, group, sp in chunk
        ]
        batch = {
            name: v.to(device) if torch.is_tensor(v) else v
            for name, v in collate(items).items()
        }
        with torch.inference_mode():
            values, _ = model(batch)
        for row, (name, group, _) in enumerate(chunk):
            logits[name] = values[row, : len(group)].float().cpu().numpy()
    return logits


def scaled(values: np.ndarray, scaling: str) -> np.ndarray:
    centred = values - values.mean()
    if scaling == "centred":
        return centred
    spread = centred.std()
    return centred / spread if spread > 0 else np.zeros(len(values))


def rerank(m: Molecule, logits: dict, gates: Gates) -> tuple[list[int], str, set[int]]:
    count = len(m.candidates)
    order = list(range(count))
    if m.best_spectral >= gates.library_lock:
        return order, "library", set()
    locked = m.unit_agree >= gates.agree_lock and m.delta_lp >= gates.delta_lock
    if locked and gates.locked == "keep":
        return order, "confidence", set()
    c = m.candidates
    scored = [
        (seats, logits[(m.mid, g)])
        for g, seats in enumerate(m.groups)
        if (m.mid, g) in logits
    ]
    exempt: set[int] = set()
    for seats, values in scored:
        top = seats[int(np.argmax(values))]
        rivals = [v for s, v in zip(seats, values, strict=True) if not c[s].deriv] or [
            np.sort(values)[-2]
        ]
        if c[top].deriv and values.max() - max(rivals) >= gates.tau_deriv:
            exempt.add(top)

    def bad(ahead: int, behind: int) -> bool:
        return illegal(c[behind], c[ahead], behind in exempt)

    def valid(seats: list[int], sequence: list[int], others: list[tuple]) -> bool:
        placed = list(zip(sequence, seats, strict=True))
        if any(y < x and px < py and bad(y, x) for x, px in placed for y, py in placed):
            return False
        return not any(
            (y < x and px < p and bad(y, x)) or (x < y and p < px and bad(x, y))
            for x, px in placed
            for y, p in others
        )

    for seats, values in scored:
        cleave = dict(zip(seats, scaled(values, gates.scaling).tolist(), strict=True))
        fused = {s: -math.log(s + 1) + gates.lam * cleave[s] for s in seats}
        members = set(seats)
        others = [(order[p], p) for p in range(count) if order[p] not in members]
        remaining, picked = list(seats), []
        for seat in seats:
            allowed = (
                [0]
                if locked and seat == 0
                else [
                    x
                    for x in remaining
                    if valid(
                        seats,
                        [*picked, x, *sorted(set(remaining) - {x})],
                        others,
                    )
                ]
            )
            choice = max(allowed, key=lambda x: (fused[x], -x))
            picked.append(choice)
            remaining.remove(choice)
        for seat, choice in zip(seats, picked, strict=True):
            order[seat] = choice
    return order, "locked" if locked else "open", exempt


def apply(
    found: list[Molecule], logits: dict, gates: Gates
) -> tuple[dict[str, str], dict]:
    out, stats = (
        {},
        {
            "molecules": len(found),
            "library": 0,
            "confidence": 0,
            "locked": 0,
            "open": 0,
            "eligible": 0,
            "groups": 0,
            "rank1_moves": 0,
            "tail_moves": 0,
            **{f"rank1_{r}": 0 for r in REASONS},
            "e180_promotions": 0,
            "low_over_documented": 0,
        },
    )
    for m in found:
        order, state, exempt = rerank(m, logits, gates)
        stats[state] += 1
        if state in ("locked", "open") and m.groups:
            stats["eligible"] += 1
            stats["groups"] += len(m.groups)
        if order == list(range(len(order))):
            continue
        listed = [m.candidates[i] for i in order]
        place = {item: p for p, item in enumerate(order)}
        for a in range(len(order)):
            for b in range(a + 1, len(order)):
                if place[b] < place[a]:
                    stats["e180_promotions"] += (
                        m.candidates[b].e180 and not m.candidates[a].e180
                    )
                    stats["low_over_documented"] += low(
                        m.candidates[b], b in exempt
                    ) and documented(m.candidates[a])
        if order[0] != 0:
            stats["rank1_moves"] += 1
            new, old = m.candidates[order[0]], m.candidates[0]
            reason = (
                "deriv_exception"
                if order[0] in exempt
                else "upward_tier"
                if documented(new) and not documented(old)
                else "same_tier"
            )
            stats[f"rank1_{reason}"] += 1
        stats["tail_moves"] += sum(order[p] != p for p in range(1, len(order)))
        rest = parse_guesses(m.raw)[MAX_GUESSES:]
        out[m.mid] = ";".join([c.smiles for c in listed] + rest)
    return out, stats


class CleavageRerank(CLISettings):
    model_config = describe(
        "Reorder same-formula groups inside S98's merged top 25 by -ln(S98 seat + 1) plus lambda x "
        "CleavageRanker logits, behind a library lock on the best non-Enveda-180 spectral match, a rank-1 lock on "
        "five-unit agreement with a wide log-probability margin, an Enveda-180 and documentation-tier guard and a "
        "derivative exception; writes the submission and a JSON report"
    )

    submission: Path = Field(description="S98 merged submission CSV")
    output: Path = Field(description="Reranked submission CSV")
    template: Path = Field(description="sample_submission.csv for validate_submission")
    scored: list[Path] = Field(
        description="scored-{k}.parquet of the five units, JSON list"
    )
    works: list[Path] = Field(
        description="Unit work folders (molecules, structures, packs/*/candidates-class2), JSON list"
    )
    test: Path = Field(description="test.parquet with the spectra")
    train: Path = Field(
        description="Competition train.parquet for the Enveda-180-only key set"
    )
    weights: Path = Field(description="Packaged cleavage-ranker.pt with graph_config")
    experiment: Path = Field(
        description="baseline.yaml giving the spectrum backbone shape"
    )
    report: Path = Field(description="Report JSON")
    lam: float = Field(
        default=0.25, ge=0, description="Weight of the scaled cleavage logits"
    )
    tau_deriv: float = Field(
        default=1.5, ge=0, description="Cleavage top-1 margin exempting a derivative"
    )
    library_lock: float = Field(
        default=0.85,
        description="Skip molecules whose best non-Enveda-180 spectral score reaches this",
    )
    agree_lock: int = Field(
        default=5, description="Units agreeing on rank 1 for the rank-1 lock"
    )
    delta_lock: float = Field(
        default=2.0, description="Rank-1 log-probability margin for the rank-1 lock"
    )
    locked: str = Field(
        default="tail",
        description="keep: leave locked lists unchanged; tail: reorder ranks 2-25",
    )
    scaling: str = Field(
        default="centred",
        description="centred or zscore cleavage logits within a group",
    )

    def gates(self) -> Gates:
        return Gates(
            self.lam,
            self.tau_deriv,
            self.library_lock,
            self.agree_lock,
            self.delta_lock,
            self.locked,
            self.scaling,
        )

    def cli_cmd(self) -> None:
        started = time.perf_counter()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        submission = pl.read_csv(
            self.submission,
            schema_overrides={"molecule_id": pl.String, "smiles": pl.String},
        )
        e180, trained = train_keys(self.train)
        tables, keys_of = unit_tables(self.scored)
        found = molecules(
            submission, tables, keys_of, unit_meta(self.works), e180, trained
        )
        gates = self.gates()
        scoring = [
            m
            for m in found
            if m.groups
            and m.best_spectral < gates.library_lock
            and not (
                gates.locked == "keep"
                and m.unit_agree >= gates.agree_lock
                and m.delta_lp >= gates.delta_lock
            )
        ]
        prepared = time.perf_counter() - started
        probe = (
            scoring
            or [m for m in found if m.groups][:1]
            or [
                replace(m, groups=[[i, i]])
                for m in found
                for i, found_cleavage in enumerate(m.cleavages)
                if found_cleavage is not None
            ][:1]
        )
        spectra = molecule_spectra(self.test, [m.mid for m in probe])
        model = load_model(self.weights, self.experiment, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        scoring_started = time.perf_counter()
        logits = score_groups(model, probe, spectra, device)
        if not scoring:
            logits = {}
        scoring_s = time.perf_counter() - scoring_started
        changed, stats = apply(found, logits, gates)
        result = submission.with_columns(
            pl.col("molecule_id")
            .replace_strict(changed, default=pl.col("smiles"))
            .alias("smiles")
            if changed
            else pl.col("smiles")
        )
        rows = sum(
            a != b for a, b in zip(submission["smiles"], result["smiles"], strict=True)
        )
        if rows != len(changed):
            raise RuntimeError(f"{rows} rows changed, expected {len(changed)}")
        validate_submission(
            result,
            pl.read_csv(self.template, schema_overrides={"molecule_id": pl.String}),
        )
        if stats["e180_promotions"] or stats["low_over_documented"]:
            raise RuntimeError(f"guard breach {stats}")
        result.write_csv(self.output)
        stats |= {
            "gates": gates.__dict__,
            "e180_keys": len(e180),
            "submission_rows": submission.height,
            "unmetered": sum(math.isinf(m.best_spectral) for m in found),
            "changed": len(changed),
            "probe_only": not scoring and bool(probe),
            "probe_groups": sum(len(m.groups) for m in probe),
            "prepare_s": round(prepared, 2),
            "score_s": round(scoring_s, 2),
            "total_s": round(time.perf_counter() - started, 2),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)
            if device.type == "cuda"
            else 0.0,
        }
        self.report.write_text(json.dumps(stats, indent=1))
        print("cleavage_rerank", json.dumps(stats), flush=True)


if __name__ == "__main__":
    CliApp.run(CleavageRerank)
