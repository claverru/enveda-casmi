import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rdkit import Chem

from enveda_casmi.chemistry import formula_counts
from enveda_casmi.formulas import EXACT_MASSES, FORMULA_SCALE
from enveda_casmi.inference.retrieval import RetrievalPool

LISTED = 25
NEIGHBOURS = 5
EPSILON = 1e-6
COCONUT = "coconut.npy"
CIDS = "cids.npy"
SUBSTANCES = "substances.npy"
ARTICLES = "articles.npy"
PRIORS = (COCONUT, CIDS, SUBSTANCES, ARTICLES)
MISSING_CID = 9.5
FEATURES = (
    "in_spectral",
    "spectral_cosine",
    "spectral_gap",
    "in_fingerprint",
    "fingerprint_reciprocal",
    "in_novo",
    "novo_share",
    "novo_reciprocal",
    "cosine",
    "bernoulli",
    "on_bit_log_p",
    "unexplained_mass",
    "tanimoto_top_bits",
    "formula_density",
    "mass_error_ppm",
    "spectral_neighbour_tanimoto",
    "coconut",
    "log_cid",
    "substances",
    "articles",
    "explained",
    "spectral_top",
    "fingerprint_top",
    "novo_top_share",
    "spectral_reciprocal",
    "spectral_leader",
    "leader_cosine",
    "leader_margin",
    "cosine_gap",
    "bernoulli_gap",
    "on_bit_log_p_gap",
    "explained_gap",
    "formula_density_gap",
    "tanimoto_top_bits_gap",
    "spectral_neighbour_tanimoto_gap",
)
GAP_BASES = (
    "cosine",
    "bernoulli",
    "on_bit_log_p",
    "explained",
    "formula_density",
    "tanimoto_top_bits",
    "spectral_neighbour_tanimoto",
)
UNKNOWN_PRIORS = {
    "coconut": 0.0,
    "log_cid": MISSING_CID,
    "substances": 0.0,
    "articles": 0.0,
}


@dataclass
class Structure:
    key: str
    smiles: str
    bits: np.ndarray
    formula: np.ndarray
    coconut: float
    log_cid: float
    substances: float
    articles: float


@dataclass
class MoleculeLists:
    spectral: list[tuple[str, float]]
    fingerprint: list[str]
    novo: list[tuple[str, int]]
    samples: int


@dataclass
class MoleculeInputs:
    probabilities: np.ndarray
    formula_mean: np.ndarray
    formula_log_variance: np.ndarray
    mass: float
    structures: dict[str, Structure] = field(default_factory=dict)
    explained: dict[str, float] = field(default_factory=dict)


class StructureSources:
    def __init__(self, memory, keys, smiles, priors_dir, pool: RetrievalPool):
        self.memory = memory
        self.keys = keys
        self.smiles = smiles
        self.coconut = np.load(priors_dir / COCONUT)
        self.cids = np.load(priors_dir / CIDS)
        self.substances = np.load(priors_dir / SUBSTANCES)
        self.articles = np.load(priors_dir / ARTICLES)
        self.pool = pool
        self.labelled = {key: index for index, key in enumerate(keys)}

    def labelled_structures(self, ids: np.ndarray) -> dict[int, Structure]:
        import torch

        unique = np.unique(ids)
        if len(unique) == 0:
            return {}
        tensor = torch.from_numpy(unique).to(self.memory.fingerprints.device)
        bits = self.memory.unpack(tensor).bool().cpu().numpy()
        formulas = self.memory.formulas[tensor].float().cpu().numpy()
        return {
            int(item): Structure(
                self.keys[item],
                self.smiles[item],
                bits[row],
                formulas[row],
                float(self.coconut[item]),
                log_cid(self.cids[item]),
                float(np.log1p(self.substances[item])),
                float(np.log1p(self.articles[item])),
            )
            for row, item in enumerate(unique.tolist())
        }

    def pool_structures(self, ids: np.ndarray) -> dict[int, Structure]:
        unique = np.unique(ids)
        if len(unique) == 0:
            return {}
        names = self.pool.names(unique)
        bits = self.pool.fingerprints(unique).astype(bool)
        formulas = self.pool.formulas(unique)
        priors = self.pool.priors(unique)
        found = {}
        for row, (item, (smiles, key)) in enumerate(
            zip(unique.tolist(), names, strict=True)
        ):
            if key is not None:
                coconut, cid, substances, articles = priors[row]
                found[item] = Structure(
                    key,
                    smiles,
                    bits[row],
                    formulas[row],
                    float(coconut),
                    log_cid(cid),
                    float(np.log1p(substances)),
                    float(np.log1p(articles)),
                )
        return found

    def generated(self, candidate) -> Structure | None:
        molecule = Chem.MolFromSmiles(candidate.smiles)
        if molecule is None:
            return None
        known = self.labelled.get(candidate.key)
        return Structure(
            candidate.key,
            candidate.smiles,
            candidate.bits.astype(bool),
            formula_counts(molecule).astype(np.float32),
            0.0 if known is None else float(self.coconut[known]),
            MISSING_CID if known is None else log_cid(self.cids[known]),
            0.0 if known is None else float(np.log1p(self.substances[known])),
            0.0 if known is None else float(np.log1p(self.articles[known])),
        )


def log_cid(cid) -> float:
    return float(np.log10(cid)) if cid > 0 else MISSING_CID


def tanimoto(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    shared = first.astype(np.float32) @ second.astype(np.float32).T
    union = first.sum(1, keepdims=True) + second.sum(1) - shared
    return shared / np.maximum(union, 1)


def candidate_table(
    inputs: MoleculeInputs, lists: MoleculeLists
) -> tuple[list[str], np.ndarray]:
    spectral = {}
    for rank, (key, value) in enumerate(lists.spectral):
        spectral.setdefault(key, (rank, value))
    fingerprint = {}
    for rank, key in enumerate(lists.fingerprint):
        fingerprint.setdefault(key, rank)
    novo = {}
    for rank, (key, count) in enumerate(lists.novo):
        novo.setdefault(key, (rank, count))
    keys = [
        key
        for key in dict.fromkeys(
            [*spectral, *fingerprint, *novo],
        )
        if key in inputs.structures
    ]
    if not keys:
        return [], np.zeros((0, len(FEATURES)))
    records = [inputs.structures[key] for key in keys]
    bits = np.stack([record.bits for record in records]).astype(np.float32)
    formulas = np.stack([record.formula for record in records]).astype(np.float64)
    probabilities = np.clip(inputs.probabilities, EPSILON, 1 - EPSILON)
    log_p, log_q = np.log(probabilities), np.log(1 - probabilities)
    on = bits.sum(1)
    chosen = np.zeros_like(probabilities)
    size = max(round(float(probabilities.sum())), 1)
    chosen[np.argsort(-probabilities)[:size]] = 1
    shared = bits @ chosen
    residual = formulas / FORMULA_SCALE - inputs.formula_mean
    density = -0.5 * (
        residual**2 * np.exp(-inputs.formula_log_variance) + inputs.formula_log_variance
    ).sum(1)
    masses = formulas @ EXACT_MASSES
    neighbours = [
        inputs.structures[key].bits
        for key, _ in lists.spectral[:NEIGHBOURS]
        if key in inputs.structures
    ]
    if neighbours:
        similarity = tanimoto(bits, np.stack(neighbours))
        own = np.array(
            [
                [
                    key == other
                    for other, _ in lists.spectral[:NEIGHBOURS]
                    if other in inputs.structures
                ]
                for key in keys
            ]
        )
        neighbour = np.where(own, 0.0, similarity).max(1)
    else:
        neighbour = np.zeros(len(keys))
    spectral_top = lists.spectral[0][1] if lists.spectral else -1.0
    spectral_margin = (
        lists.spectral[0][1] - lists.spectral[1][1]
        if len(lists.spectral) > 1
        else float(bool(lists.spectral))
    )
    leader = np.array(
        [float(bool(lists.spectral) and key == lists.spectral[0][0]) for key in keys]
    )
    samples = max(lists.samples, 1)
    novo_top = lists.novo[0][1] / samples if lists.novo else 0.0
    cosine = (bits @ probabilities) / np.maximum(
        np.sqrt(on) * np.linalg.norm(probabilities), 1e-9
    )
    fingerprint_cosines = [
        cosine[index] for index, key in enumerate(keys) if key in fingerprint
    ]
    columns = {
        "in_spectral": [float(key in spectral) for key in keys],
        "spectral_cosine": [
            spectral[key][1] if key in spectral else -1.0 for key in keys
        ],
        "spectral_gap": [
            spectral[key][1] - spectral_top if key in spectral else -2.0 for key in keys
        ],
        "in_fingerprint": [float(key in fingerprint) for key in keys],
        "fingerprint_reciprocal": [
            1 / (fingerprint[key] + 1) if key in fingerprint else 0.0 for key in keys
        ],
        "in_novo": [float(key in novo) for key in keys],
        "novo_share": [novo[key][1] / samples if key in novo else 0.0 for key in keys],
        "novo_reciprocal": [
            1 / (novo[key][0] + 1) if key in novo else 0.0 for key in keys
        ],
        "cosine": cosine,
        "bernoulli": bits @ (log_p - log_q) + log_q.sum(),
        "on_bit_log_p": (bits @ log_p) / np.maximum(on, 1),
        "unexplained_mass": probabilities.sum() - bits @ probabilities,
        "tanimoto_top_bits": shared / np.maximum(chosen.sum() + on - shared, 1),
        "formula_density": density,
        "mass_error_ppm": np.abs(masses - inputs.mass) / inputs.mass * 1e6,
        "spectral_neighbour_tanimoto": neighbour,
        "coconut": [record.coconut for record in records],
        "log_cid": [record.log_cid for record in records],
        "substances": [record.substances for record in records],
        "articles": [record.articles for record in records],
        "explained": [inputs.explained.get(key, 0.0) for key in keys],
        "spectral_top": np.full(len(keys), spectral_top),
        "fingerprint_top": np.full(len(keys), max(fingerprint_cosines, default=-1.0)),
        "novo_top_share": np.full(len(keys), novo_top),
        "spectral_reciprocal": [
            1 / (spectral[key][0] + 1) if key in spectral else 0.0 for key in keys
        ],
        "spectral_leader": leader,
        "leader_cosine": leader * spectral_top,
        "leader_margin": leader * spectral_margin,
    }
    for name in GAP_BASES:
        values = np.asarray(columns[name], dtype=np.float64)
        columns[f"{name}_gap"] = values - values.max()
    return keys, np.column_stack(
        [np.asarray(columns[name], dtype=np.float64) for name in FEATURES]
    )


@dataclass
class CandidateScorer:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    @classmethod
    def from_values(cls, values: dict) -> "CandidateScorer":
        if values["features"] != list(FEATURES):
            raise ValueError("the scorer was fitted on other features")
        return cls(*(np.array(values[name]) for name in ("mean", "scale", "weights")))

    @classmethod
    def load(cls, path: Path) -> "CandidateScorer":
        return cls.from_values(json.loads(path.read_text()))

    def scores(self, features: np.ndarray) -> np.ndarray:
        return ((features - self.mean) / self.scale) @ self.weights

    def ranked(self, keys: list[str], features: np.ndarray, guesses: int) -> list[str]:
        if not keys:
            return []
        order = np.argsort(-self.scores(features), kind="stable")
        return [keys[index] for index in order[:guesses]]
