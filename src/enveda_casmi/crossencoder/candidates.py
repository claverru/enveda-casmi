import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from enveda_casmi.chemistry import (
    canonical_molecule,
    formula_counts,
    molecule_key,
    packed_fingerprint,
)
from enveda_casmi.crossencoder.model import bernoulli_scores, unpacked
from enveda_casmi.crossencoder.store import (
    BITS,
    DEPTH_LISTED,
    FINGERPRINTS,
    MEMBERS,
    PRIORS,
    STRUCTURES,
    TOP_SPECTRAL,
    TRAINING_SPLITS,
)
from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.inference.analogues import POWER, SAME
from enveda_casmi.inference.member_names import MemberNames
from enveda_casmi.inference.ranking import MISSING_CID, Structure, StructureSources
from enveda_casmi.inference.retrieval import RetrievalPool

CHUNK = 500
PARSE_CHUNK = 256
PARSING = {}
NAME_SCHEMA = {"pool_id": pl.Int64, "smiles": pl.String, "key": pl.String}
MISSING = 10**6
FORMULA_WEIGHTS = np.random.default_rng(0).integers(1, 2**40, 10)
DATABASE_NAMES = PRIORS[4:7]
PPM = 1e6


def formula_hash(formula: np.ndarray) -> int:
    return int(np.round(formula).astype(np.int64) @ FORMULA_WEIGHTS)


class Registry:
    def __init__(self):
        self.index = {}
        self.keys = []
        self.smiles = []
        self.packed = []
        self.formulas = []
        self.masses = []
        self.labelled = []
        self.priors = []
        self.base = None

    @classmethod
    def load(cls, root: Path) -> "Registry":
        found = cls()
        path = root / STRUCTURES
        if not path.exists():
            return found
        table = pl.read_parquet(path)
        found.keys = table["key"].to_list()
        found.index = {key: place for place, key in enumerate(found.keys)}
        found.smiles = table["smiles"].to_list()
        found.formulas = table["formula"].to_list()
        found.masses = table["mass"].to_list()
        found.labelled = table["labelled"].to_list()
        found.priors = list(
            zip(
                table["coconut"].to_list(),
                table["log_cid"].to_list(),
                table["substances"].to_list(),
                table["articles"].to_list(),
                strict=True,
            )
        )
        found.base = np.load(root / FINGERPRINTS)
        return found

    def add(self, record: Structure, labelled: int) -> int:
        found = self.index.get(record.key)
        if found is not None:
            informed = record.log_cid != MISSING_CID or record.coconut > 0
            empty = self.priors[found][1] == MISSING_CID and self.priors[found][0] == 0
            if informed and empty:
                self.priors[found] = (
                    record.coconut,
                    record.log_cid,
                    record.substances,
                    record.articles,
                )
            if self.labelled[found] < 0 <= labelled:
                self.labelled[found] = labelled
            return found
        found = len(self.keys)
        self.index[record.key] = found
        self.keys.append(record.key)
        self.smiles.append(record.smiles)
        self.packed.append(np.packbits(record.bits.astype(np.uint8)))
        self.formulas.append(formula_hash(record.formula))
        self.masses.append(float(np.asarray(record.formula, np.float64) @ EXACT_MASSES))
        self.labelled.append(labelled)
        self.priors.append(
            (record.coconut, record.log_cid, record.substances, record.articles)
        )
        return found

    def table(self, members: pl.DataFrame) -> pl.DataFrame:
        priors = np.array(self.priors, dtype=np.float32)
        frame = pl.DataFrame(
            {
                "sid": np.arange(len(self.keys), dtype=np.int32),
                "key": self.keys,
                "smiles": self.smiles,
                "labelled": np.array(self.labelled, dtype=np.int64),
                "formula": np.array(self.formulas, dtype=np.int64),
                "mass": np.array(self.masses, dtype=np.float64),
                "coconut": priors[:, 0],
                "log_cid": priors[:, 1],
                "substances": priors[:, 2],
                "articles": priors[:, 3],
            }
        )
        return frame.join(
            members.rename({"metric_key": "key"}), on="key", how="left"
        ).with_columns(
            pl.col(name).cast(pl.Float32).fill_null(0.0) for name in DATABASE_NAMES
        )

    def fingerprints(self) -> np.ndarray:
        new = np.stack(self.packed) if self.packed else None
        if self.base is None:
            return new
        return self.base if new is None else np.concatenate([self.base, new])

    def save(self, root: Path, members: pl.DataFrame) -> None:
        staged = root / f"{STRUCTURES}.partial"
        self.table(members).write_parquet(staged)
        staged.rename(root / STRUCTURES)
        staged = root / f"{FINGERPRINTS}.partial"
        with staged.open("wb") as handle:
            np.save(handle, self.fingerprints())
        staged.rename(root / FINGERPRINTS)


class NamedPool(RetrievalPool):
    def stored_names(self, ids: np.ndarray, directory: Path) -> list[tuple]:
        found = MemberNames.load(directory)
        offset = len(found) - len(self.masses)
        return [item or (None, None) for item in found.names(ids + offset)]

    def remember(
        self, path: Path, ids: np.ndarray, member_names: Path | None = None
    ) -> None:
        known = (
            pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=NAME_SCHEMA)
        )
        wanted = np.setdiff1d(np.unique(ids), known["pool_id"].to_numpy())
        if len(wanted):
            names = (
                super().names(wanted)
                if member_names is None
                else self.stored_names(wanted, member_names)
            )
            known = pl.concat(
                [
                    known,
                    pl.DataFrame(
                        {
                            "pool_id": wanted,
                            "smiles": [smiles for smiles, _ in names],
                            "key": [key for _, key in names],
                        },
                        schema=NAME_SCHEMA,
                    ),
                ]
            )
            known.write_parquet(path.with_suffix(".partial"))
            path.with_suffix(".partial").rename(path)
        print(f"pool names: {len(wanted)} decoded, {known.height} cached", flush=True)
        self.found = dict(
            zip(
                known["pool_id"].to_list(),
                zip(known["smiles"].to_list(), known["key"].to_list(), strict=True),
                strict=True,
            )
        )

    def names(self, ids: np.ndarray) -> list[tuple[str | None, str | None]]:
        return [self.found[item] for item in ids.tolist()]


def parsed_part(texts: list[str]) -> list[tuple | None]:
    found = []
    for text in texts:
        molecule = canonical_molecule(text)
        key = None if molecule is None else molecule_key(molecule)
        found.append(
            None
            if key is None
            else (
                key,
                packed_fingerprint(molecule, PARSING["fingerprint"]),
                formula_counts(molecule),
            )
        )
    return found


def parsed_novo(draws: list[pl.DataFrame | None], config, workers: int) -> dict:
    texts = sorted(
        {
            text
            for frame in draws
            if frame is not None
            for row in frame["novo_smiles"].to_list()
            for text in row
        }
    )
    parts = [
        texts[start : start + PARSE_CHUNK]
        for start in range(0, len(texts), PARSE_CHUNK)
    ]
    PARSING["fingerprint"] = config.fingerprint
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        found = [item for part in pool.imap(parsed_part, parts) for item in part]
    return dict(zip(texts, found, strict=True))


def load_members(path: Path = MEMBERS) -> pl.DataFrame:
    return pl.read_parquet(path, columns=["metric_key", *DATABASE_NAMES]).unique(
        "metric_key"
    )


def novo_records(
    smiles: list[str],
    counts: list[int],
    samples: int,
    sources: StructureSources,
    parsed: dict,
) -> list[tuple[Structure, int, int, float]]:
    merged = {}
    for text, count in zip(smiles, counts, strict=True):
        found = parsed[text]
        if found is None:
            continue
        key, packed, formula = found
        if key in merged:
            merged[key][2] += count
            continue
        known = sources.labelled.get(key)
        if known is None:
            record = Structure(
                key,
                text,
                np.unpackbits(packed).astype(bool),
                formula.astype(np.float32),
                0.0,
                MISSING_CID,
                0.0,
                0.0,
            )
        else:
            record = sources.labelled_structures(np.array([known]))[known]
        merged[key] = [record, -1 if known is None else known, count]
    return [
        (record, labelled, rank, count / max(samples, 1))
        for rank, (record, labelled, count) in enumerate(merged.values())
    ]


def molecule_entries(
    row: dict,
    labelled: dict,
    pooled: dict,
    sources: StructureSources,
    novo: tuple | None,
    parsed: dict,
    depth: int = DEPTH_LISTED,
) -> dict:
    entries = {}

    def entry(record: Structure, identity: int) -> dict:
        return entries.setdefault(
            record.key,
            {
                "record": record,
                "labelled": identity,
                "spectral": -1,
                "score": 0.0,
                "fingerprint": -1,
                "novo": -1,
                "share": 0.0,
            },
        )

    for rank, (item, score) in enumerate(
        zip(row["spectral_ids"], row["spectral_scores"], strict=True)
    ):
        found = entry(labelled[item], item)
        found["spectral"], found["score"] = rank, float(score)
    place = 0
    for item in row["fingerprint_ids"]:
        if place >= depth:
            break
        record = labelled[item] if item >= 0 else pooled.get(-1 - item)
        if record is None:
            continue
        identity = item if item >= 0 else sources.labelled.get(record.key, -1)
        found = entry(record, identity)
        if found["fingerprint"] < 0:
            found["fingerprint"] = place
            place += 1
    if novo is not None:
        for record, identity, rank, share in novo_records(*novo, sources, parsed):
            found = entry(record, identity)
            found["novo"], found["share"] = rank, share
    return entries


COLUMNS = (
    "molecule",
    "sid",
    "truth",
    "novo",
    "spectral_rank",
    "spectral_score",
    "fingerprint_rank",
    "novo_rank",
    "novo_share",
    "bank",
    "prior_masked",
)
SCHEMA = {
    "molecule": pl.Int32,
    "sid": pl.Int32,
    "truth": pl.Boolean,
    "novo": pl.Boolean,
    "spectral_rank": pl.Int16,
    "spectral_score": pl.Float32,
    "fingerprint_rank": pl.Int16,
    "novo_rank": pl.Int16,
    "novo_share": pl.Float32,
    "bank": pl.Boolean,
    "prior_masked": pl.Boolean,
}


def world_frame(
    molecules: pl.DataFrame,
    lists: pl.DataFrame,
    novo: pl.DataFrame | None,
    sources: StructureSources,
    registry: Registry,
    parsed: dict,
    world: int,
    depth: int = DEPTH_LISTED,
) -> pl.DataFrame:
    asked = dict(zip(molecules["molecule_id"], range(molecules.height), strict=True))
    rows = {name: [] for name in COLUMNS}
    table = molecules.to_dicts()
    novo_by_id = (
        {}
        if novo is None
        else {
            row["molecule_id"]: (row["novo_smiles"], row["novo_counts"], row["samples"])
            for row in novo.iter_rows(named=True)
        }
    )
    frame_rows = lists.filter(pl.col("molecule_id").is_in(list(asked))).to_dicts()
    for start in tqdm(range(0, len(frame_rows), CHUNK), desc=f"candidates {world + 1}"):
        part = frame_rows[start : start + CHUNK]
        ids = np.array([item for row in part for item in row["spectral_ids"]], np.int64)
        merged = np.array(
            [item for row in part for item in row["fingerprint_ids"]], np.int64
        )
        labelled = sources.labelled_structures(
            np.concatenate([ids, merged[merged >= 0]])
        )
        pooled = sources.pool_structures(-1 - merged[merged < 0])
        for row in part:
            index = asked[row["molecule_id"]]
            info = table[index]
            entries = molecule_entries(
                row,
                labelled,
                pooled,
                sources,
                novo_by_id.get(row["molecule_id"]),
                parsed,
                depth,
            )
            items = list(entries.values())
            hit = any(item["record"].key == info["metric_key"] for item in items)
            if info["split"] in TRAINING_SPLITS and not hit:
                items = []
            for item in items:
                record = item["record"]
                truth = record.key == info["metric_key"]
                rows["molecule"].append(index)
                rows["sid"].append(registry.add(record, item["labelled"]))
                rows["truth"].append(truth)
                rows["novo"].append(item["novo"] >= 0)
                rows["spectral_rank"].append(item["spectral"])
                rows["spectral_score"].append(item["score"])
                rows["fingerprint_rank"].append(item["fingerprint"])
                rows["novo_rank"].append(item["novo"])
                rows["novo_share"].append(item["share"])
                rows["bank"].append(item["labelled"] >= 0 and not (truth and world > 0))
                rows["prior_masked"].append(truth and world == 2)
    return pl.DataFrame(rows, schema=SCHEMA)


def class_three(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(~pl.col("truth") | pl.col("novo")).with_columns(
        spectral_rank=pl.when(pl.col("truth"))
        .then(-1)
        .otherwise(pl.col("spectral_rank")),
        fingerprint_rank=pl.when(pl.col("truth"))
        .then(-1)
        .otherwise(pl.col("fingerprint_rank")),
        spectral_score=pl.when(pl.col("truth"))
        .then(0.0)
        .otherwise(pl.col("spectral_score")),
        bank=pl.col("bank") & ~pl.col("truth"),
        prior_masked=pl.col("truth"),
    )


def analogue_scores(
    bits: torch.Tensor, packed: np.ndarray, similarity: np.ndarray
) -> np.ndarray:
    others = unpacked(torch.from_numpy(packed))[:, :BITS]
    shared = bits @ others.T
    union = bits.sum(dim=1, keepdim=True) + others.sum(dim=1) - shared
    tanimoto = shared / union.clamp(min=1)
    tanimoto = tanimoto.masked_fill(tanimoto >= SAME, 0.0)
    weight = torch.from_numpy(similarity.astype(np.float32)) ** POWER
    return (tanimoto * weight).max(dim=1).values.numpy()


def finished(
    frame: pl.DataFrame,
    registry: Registry,
    probabilities: np.ndarray,
    masses: np.ndarray,
    top_formulas: np.ndarray,
    analogues: tuple[np.ndarray, np.ndarray] | None = None,
) -> pl.DataFrame:
    frame = frame.sort("molecule", maintain_order=True)
    owners = frame["molecule"].to_numpy()
    sids = frame["sid"].to_numpy()
    starts = np.searchsorted(owners, np.arange(len(probabilities) + 1))
    fingerprints = registry.fingerprints()
    registry_masses = np.array(registry.masses)
    registry_formulas = np.array(registry.formulas)
    rank = frame["spectral_rank"].to_numpy()
    bernoulli = np.zeros(frame.height, np.float32)
    neighbour = np.zeros(frame.height, np.float32)
    analogue = np.zeros(frame.height, np.float32)
    for molecule in tqdm(range(len(probabilities)), desc="base scores"):
        span = slice(starts[molecule], starts[molecule + 1])
        if span.start == span.stop:
            continue
        bits = unpacked(torch.from_numpy(fingerprints[sids[span]]))[:, :BITS]
        found = torch.from_numpy(probabilities[molecule].astype(np.float32))
        bernoulli[span] = bernoulli_scores(found[None], bits[None])[0].numpy()
        top = (rank[span] >= 0) & (rank[span] < TOP_SPECTRAL)
        if top.any():
            leaders = bits[torch.from_numpy(top)]
            shared = bits @ leaders.T
            union = bits.sum(dim=1, keepdim=True) + leaders.sum(dim=1) - shared
            score = shared / union.clamp(min=1)
            own = torch.from_numpy(top).nonzero().squeeze(1)
            score[own, torch.arange(len(own))] = 0.0
            neighbour[span] = score.max(dim=1).values.numpy()
        if analogues is not None:
            analogue[span] = analogue_scores(
                bits, analogues[0][molecule], analogues[1][molecule]
            )
    error = np.abs(registry_masses[sids] - masses[owners]) / masses[owners] * PPM
    frame = frame.with_columns(
        bernoulli=pl.Series(bernoulli),
        neighbour=pl.Series(neighbour),
        mass_error=pl.Series(error.astype(np.float32)),
        formula_match=pl.Series(registry_formulas[sids] == top_formulas[owners]),
    )
    if analogues is None:
        return frame
    return frame.with_columns(analogue=pl.Series(analogue))
