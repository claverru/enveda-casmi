import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from tqdm import tqdm

from enveda_casmi.chemistry import (
    ELEMENT_IDS,
    canonical_molecule,
    formula_counts,
    molecule_key,
    packed_fingerprint,
)
from enveda_casmi.crossencoder.model import bernoulli_scores, unpacked
from enveda_casmi.crossencoder.store import (
    BITS,
    DEPTH_LISTED,
    EXTRA_SPLIT,
    FINGERPRINTS,
    MEMBERS,
    PRIORS,
    STRUCTURES,
    TOP_SPECTRAL,
)
from enveda_casmi.data.structures import KEY_LETTERS, key_codes
from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.inference.analogues import POWER, SAME
from enveda_casmi.inference.member_names import MemberNames
from enveda_casmi.inference.ranking import MISSING_CID, Structure, StructureSources
from enveda_casmi.inference.retrieval import RetrievalPool, prior_features

CHUNK = 500
PARSE_CHUNK = 256
PARSING = {}
NAME_SCHEMA = {"pool_id": pl.Int64, "smiles": pl.String, "key": pl.String}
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
        priors = np.array(self.priors, dtype=np.float32).reshape(-1, 4)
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
            },
            schema_overrides={"key": pl.String, "smiles": pl.String},
        )
        return frame.join(
            members.rename({"metric_key": "key"}), on="key", how="left"
        ).with_columns(
            pl.col(name).cast(pl.Float32).fill_null(0.0) for name in DATABASE_NAMES
        )

    def fingerprints(self) -> np.ndarray:
        new = np.stack(self.packed) if self.packed else None
        if self.base is None:
            return np.zeros((0, BITS // 8), dtype=np.uint8) if new is None else new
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


def _init_parsing(fingerprint) -> None:
    PARSING["fingerprint"] = fingerprint


def _parse_molecule(molecule: Chem.Mol | None) -> tuple | None:
    if molecule is None or not all(
        atom.GetSymbol() in ELEMENT_IDS for atom in molecule.GetAtoms()
    ):
        return None
    key = molecule_key(molecule)
    if key is None:
        return None
    return (
        key,
        packed_fingerprint(molecule, PARSING["fingerprint"]),
        formula_counts(molecule),
    )


def parsed_part(texts: list[str]) -> list[tuple | None]:
    return [_parse_molecule(canonical_molecule(text)) for text in texts]


def parsed_deriv_part(texts: list[str]) -> list[tuple | None]:
    return [_parse_molecule(canonical_molecule(text)) for text in texts]


def parsed_novo(
    draws: list[pl.DataFrame | None],
    config,
    workers: int,
    derivs: list[pl.DataFrame | None] | None = None,
) -> dict:
    novo_texts = sorted(
        {
            text
            for frame in draws
            if frame is not None
            for row in frame["novo_smiles"].to_list()
            for text in row
        }
    )
    deriv_texts = (
        sorted(
            {
                text
                for frame in derivs
                if frame is not None
                for row in frame["deriv_smiles"].to_list()
                for text in row
            }
            - set(novo_texts)
        )
        if derivs is not None
        else []
    )
    result = {}
    if not novo_texts and not deriv_texts:
        return result
    if workers > 1:
        with multiprocessing.get_context("spawn").Pool(
            workers, initializer=_init_parsing, initargs=(config.fingerprint,)
        ) as pool:
            if novo_texts:
                parts = [
                    novo_texts[start : start + PARSE_CHUNK]
                    for start in range(0, len(novo_texts), PARSE_CHUNK)
                ]
                found = [
                    item for part in pool.imap(parsed_part, parts) for item in part
                ]
                result.update(zip(novo_texts, found, strict=True))
            if deriv_texts:
                parts = [
                    deriv_texts[start : start + PARSE_CHUNK]
                    for start in range(0, len(deriv_texts), PARSE_CHUNK)
                ]
                found = [
                    item
                    for part in pool.imap(parsed_deriv_part, parts)
                    for item in part
                ]
                result.update(zip(deriv_texts, found, strict=True))
    else:
        _init_parsing(config.fingerprint)
        if novo_texts:
            result.update(zip(novo_texts, parsed_part(novo_texts), strict=True))
        if deriv_texts:
            result.update(zip(deriv_texts, parsed_deriv_part(deriv_texts), strict=True))
    return result


def load_members(path: Path = MEMBERS) -> pl.DataFrame:
    return pl.read_parquet(path, columns=["metric_key", *DATABASE_NAMES]).unique(
        "metric_key"
    )


def pool_key_priors(
    parsed: dict, sources: StructureSources, pool: RetrievalPool, pool_keys: Path
) -> dict[str, tuple[float, float, float, float]]:
    keys = sorted(
        {
            found[0]
            for found in parsed.values()
            if found is not None and found[0] not in sources.labelled
        }
    )
    pattern = f"^[A-Z]{{{KEY_LETTERS}}}$"
    wanted = pl.Series("key", keys, dtype=pl.String)
    wanted = wanted.filter(wanted.str.contains(pattern))
    if wanted.is_empty():
        return {}
    codes = key_codes(wanted).with_row_index("place")
    graph = (
        pl.scan_parquet(pool_keys)
        .with_row_index("pool")
        .join(codes.lazy(), on=["k1", "k2"], how="inner")
        .group_by("place")
        .agg(pl.col("pool").min().cast(pl.Int64))
        .collect(engine="streaming")
    )
    rows = (
        pool.extra_rows.select("metric_key")
        .with_row_index("pool")
        .filter(pl.col("metric_key").str.contains(pattern))
    )
    extra = (
        key_codes(rows["metric_key"])
        .with_columns(pool=rows["pool"].cast(pl.Int64) + pool.size)
        .join(codes, on=["k1", "k2"], how="inner")
        .group_by("place")
        .agg(pl.col("pool").min())
        .join(graph, on="place", how="anti")
    )
    found = pl.concat([graph, extra])
    if found.is_empty():
        return {}
    values = prior_features(pool.priors(found["pool"].to_numpy()))
    return dict(
        zip(
            wanted.gather(found["place"]).to_list(),
            map(tuple, values.tolist()),
            strict=True,
        )
    )


def unlabelled_record(
    key: str, text: str, packed: np.ndarray, formula: np.ndarray, priors: dict
) -> Structure:
    coconut, cid, substances, articles = priors.get(key, (0.0, MISSING_CID, 0.0, 0.0))
    return Structure(
        key,
        text,
        np.unpackbits(packed).astype(bool),
        formula.astype(np.float32),
        float(coconut),
        float(cid),
        float(substances),
        float(articles),
    )


def novo_records(
    smiles: list[str],
    counts: list[int],
    samples: int,
    sources: StructureSources,
    parsed: dict,
    priors: dict,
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
            record = unlabelled_record(key, text, packed, formula, priors)
        else:
            record = sources.labelled_structures(np.array([known]))[known]
        merged[key] = [record, -1 if known is None else known, count]
    return [
        (record, labelled, rank, count / max(samples, 1))
        for rank, (record, labelled, count) in enumerate(merged.values())
    ]


def deriv_records(
    smiles: list[str],
    cosines: list[float],
    sources: StructureSources,
    parsed: dict,
    priors: dict,
) -> list[tuple[Structure, int, int, float]]:
    merged = {}
    for text, cos in zip(smiles, cosines, strict=True):
        found = parsed.get(text)
        if found is None:
            continue
        key, packed, formula = found
        if key in merged:
            merged[key][2] = max(merged[key][2], cos)
            continue
        known = sources.labelled.get(key)
        if known is None:
            record = unlabelled_record(key, text, packed, formula, priors)
        else:
            record = sources.labelled_structures(np.array([known]))[known]
        merged[key] = [record, -1 if known is None else known, float(cos)]
    return [
        (record, labelled, rank, cos)
        for rank, (record, labelled, cos) in enumerate(merged.values())
    ]


def molecule_entries(
    row: dict,
    labelled: dict,
    pooled: dict,
    sources: StructureSources,
    novo: tuple | None,
    parsed: dict,
    priors: dict,
    depth: int = DEPTH_LISTED,
    deriv: tuple | None = None,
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
                "deriv_rank": -1,
                "deriv_cos": 0.0,
            },
        )

    for rank, (item, score) in enumerate(
        zip(row["spectral_ids"], row["spectral_scores"], strict=True)
    ):
        found = entry(labelled[item], item)
        if found["spectral"] < 0:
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
        for record, identity, rank, share in novo_records(
            *novo, sources, parsed, priors
        ):
            found = entry(record, identity)
            found["novo"], found["share"] = rank, share
    if deriv is not None:
        for record, identity, rank, cos in deriv_records(
            *deriv, sources, parsed, priors
        ):
            found = entry(record, identity)
            found["deriv_rank"], found["deriv_cos"] = rank, cos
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
    "deriv_rank",
    "deriv_cos",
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
    "deriv_rank": pl.Int16,
    "deriv_cos": pl.Float32,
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
    priors: dict,
    world: int,
    depth: int = DEPTH_LISTED,
    deriv: pl.DataFrame | None = None,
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
    deriv_by_id = (
        {}
        if deriv is None
        else {
            row["molecule_id"]: (row["deriv_smiles"], row["deriv_cos"])
            for row in deriv.iter_rows(named=True)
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
                priors,
                depth,
                deriv_by_id.get(row["molecule_id"]),
            )
            items = list(entries.values())
            hit = any(item["record"].key == info["metric_key"] for item in items)
            if info["split"] == EXTRA_SPLIT and not hit:
                items = []
            if world > 0 and info["massspecgym_train"]:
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
                rows["deriv_rank"].append(item["deriv_rank"])
                rows["deriv_cos"].append(item["deriv_cos"])
                rows["bank"].append(item["labelled"] >= 0 and not (truth and world > 0))
                rows["prior_masked"].append(truth and world == 2)
    return pl.DataFrame(rows, schema=SCHEMA)


def class_three(frame: pl.DataFrame) -> pl.DataFrame:
    removed = (
        frame.filter(pl.col("truth") & (pl.col("fingerprint_rank") >= 0))
        .group_by("molecule")
        .agg(removed=pl.col("fingerprint_rank").min())
    )
    shifted = (
        frame.join(removed, on="molecule", how="left", maintain_order="left")
        .with_columns(
            fingerprint_rank=pl.when(
                ~pl.col("truth") & (pl.col("fingerprint_rank") > pl.col("removed"))
            )
            .then(pl.col("fingerprint_rank") - 1)
            .otherwise(pl.col("fingerprint_rank"))
        )
        .drop("removed")
    )
    keep_truth = pl.col("novo") | (
        pl.col("deriv_rank") >= 0 if "deriv_rank" in frame.columns else pl.lit(False)
    )
    return shifted.filter(~pl.col("truth") | keep_truth).with_columns(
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
    owner_masses = masses[owners]
    valid = np.isfinite(owner_masses) & (owner_masses > 0)
    error = np.full(len(owners), np.inf)
    error[valid] = (
        np.abs(registry_masses[sids[valid]] - owner_masses[valid])
        / owner_masses[valid]
        * PPM
    )
    frame = frame.with_columns(
        bernoulli=pl.Series(bernoulli),
        neighbour=pl.Series(neighbour),
        mass_error=pl.Series(error.astype(np.float32)),
        formula_match=pl.Series(registry_formulas[sids] == top_formulas[owners]),
    )
    if analogues is None:
        return frame
    return frame.with_columns(analogue=pl.Series(analogue))
