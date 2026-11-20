import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem

from enveda_casmi.inference.fragments import (
    ATOM_MASSES,
    HYDROGEN,
    PROTON,
    explained,
    fragment_masses,
    mask_mass,
    reached,
)

TUNED_SHIFTS = np.arange(-2, 4) * HYDROGEN
TUNED_TOLERANCE = 0.005
TUNED_BONDS = 100
SECOND_CUT = 0.6
SHARP = 6.0
GATE = 0.9
EXTRAS = ("tuned_fragments", "analogue_sharp", "library_shifted", "log_spectra")
EPSILON = 1e-6
FINGERPRINT_NAMES = (
    "cosine",
    "bernoulli",
    "on_bit_log_p",
    "unexplained_mass",
    "tanimoto_top_bits",
    "formula_density",
    "mass_error_ppm",
)
STATISTIC_NAMES = (
    "entropy",
    "glacier_cosine",
    "predicted_matched",
    "measured_explained",
    "strong_absent",
)
MIST_COLUMNS = ("mist_cosine", "blend_cosine")
ANALOGUE_NAMES = tuple(
    f"analogue_{name}{suffix}"
    for suffix in ("", "_foreign")
    for name in ("strong", "linear", "best", "weighted", "top")
)
LIST_NAMES = (
    "in_spectral",
    "spectral_cosine",
    "fingerprint_reciprocal",
    "in_novo",
    "novo_share",
)
UNION_EVIDENCE = (
    "score",
    "unscored",
    "head",
    "matched",
    *LIST_NAMES,
    *FINGERPRINT_NAMES,
    "explained",
    *ANALOGUE_NAMES,
    *EXTRAS,
    *STATISTIC_NAMES,
    *MIST_COLUMNS,
    "spectral_top",
)
UNION_SCALED = (
    "score",
    "cosine",
    "bernoulli",
    "formula_density",
    "explained",
    "tuned_fragments",
    "analogue_strong_foreign",
    "analogue_sharp",
    "library_shifted",
    "entropy",
    "glacier_cosine",
    "predicted_matched",
    "mist_cosine",
    "blend_cosine",
)
UNION_DERIVED = (
    *(f"{name}_rank" for name in UNION_SCALED),
    *(f"{name}_z" for name in UNION_SCALED),
    *(f"{name}_gap" for name in UNION_SCALED),
    "library_by_fingerprint",
    "analogue_by_fingerprint",
    "glacier_by_fingerprint",
    "log_candidates",
)
UNION_INPUTS = (*UNION_EVIDENCE, *UNION_DERIVED)
PRIOR_COLUMNS = ("prior", "chebi", "pubchemlite", "annotations")
SCALED = (
    "cosine",
    "bernoulli",
    "spectral_cosine",
    "formula_density",
    "explained",
    "analogue_strong",
    "analogue_strong_foreign",
    *EXTRAS,
)
GAPPED = ("analogue_strong", "analogue_strong_foreign", *EXTRAS)
DERIVED = (
    *EXTRAS,
    *(f"{name}_rank" for name in SCALED),
    *(f"{name}_z" for name in SCALED),
    *(f"{name}_gap" for name in GAPPED),
    "library_by_fingerprint",
    "analogue_by_fingerprint",
    "spectral_by_fingerprint",
    "library_leader_agreement",
    "analogue_leader_agreement",
    "library_leader_fingerprint",
    "analogue_leader_fingerprint",
    "library_agreement_by_top",
    "library_fingerprint_correlation",
    "log_candidates",
)


def weighted_fragments(smiles: str | None) -> tuple[np.ndarray, np.ndarray] | None:
    molecule = None if smiles is None else Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumBonds() > TUNED_BONDS:
        return None
    masses = [
        ATOM_MASSES.get(atom.GetSymbol(), 0.0) + atom.GetTotalNumHs() * HYDROGEN
        for atom in molecule.GetAtoms()
    ]
    full = (1 << len(masses)) - 1
    edges = [
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds()
    ]
    neighbours = [0] * len(masses)
    for first, second in edges:
        neighbours[first] |= 1 << second
        neighbours[second] |= 1 << first
    parts = {}
    cuts = [(index,) for index in range(len(edges))]
    cuts += list(itertools.combinations(range(len(edges)), 2))
    for cut in cuts:
        weight = 1.0 if len(cut) == 1 else SECOND_CUT
        for index in cut:
            first, second = edges[index]
            neighbours[first] &= ~(1 << second)
            neighbours[second] &= ~(1 << first)
        covered = 0
        for index in cut:
            for atom in edges[index]:
                if covered >> atom & 1:
                    continue
                part = reached(neighbours, atom)
                covered |= part
                if part != full and parts.get(part, 0.0) < weight:
                    parts[part] = weight
        for index in cut:
            first, second = edges[index]
            neighbours[first] |= 1 << second
            neighbours[second] |= 1 << first
    found = {round(sum(masses), 5): 1.0}
    for part, weight in parts.items():
        mass = round(mask_mass(part, masses), 5)
        found[mass] = max(found.get(mass, 0.0), weight)
    ordered = sorted(found)
    return np.array(ordered), np.array([found[mass] for mass in ordered])


def matched(options: np.ndarray, mzs: np.ndarray) -> np.ndarray:
    low = np.searchsorted(options, mzs - TUNED_TOLERANCE, side="left")
    high = np.searchsorted(options, mzs + TUNED_TOLERANCE, side="right")
    return high > low


def tuned_score(fragments: np.ndarray, weights: np.ndarray, spectra: list) -> float:
    strong = fragments[weights >= 1.0]
    shares = []
    for mzs, intensities, ion, polarity in spectra:
        found = []
        for values in (strong, fragments):
            options = (values[:, None] + TUNED_SHIFTS[None]).ravel()
            options = np.sort(
                np.concatenate([options + PROTON * polarity, options + ion])
            )
            found.append(matched(options, mzs))
        credit = np.where(found[0], 1.0, np.where(found[1], SECOND_CUT, 0.0))
        shares.append(
            float((intensities * credit).sum() / max(intensities.sum(), 1e-9))
        )
    return float(np.mean(shares)) if shares else 0.0


def tuned_share(item: tuple[str | None, list[tuple]]) -> float:
    smiles, spectra = item
    found = weighted_fragments(smiles)
    if found is None:
        return 0.0
    return tuned_score(*found, spectra)


def fragment_shares(item: tuple[str | None, list[tuple]]) -> tuple[float, float]:
    smiles, spectra = item
    found = weighted_fragments(smiles)
    if found is None:
        fragments = fragment_masses(smiles)
        if fragments is None or len(fragments) == 0:
            return 0.0, 0.0
        return explained(fragments, spectra), 0.0
    return explained(found[0], spectra), tuned_score(*found, spectra)


def tanimoto(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first, second = first.astype(np.float32), second.astype(np.float32)
    shared = first @ second.T
    union = first.sum(1, keepdims=True) + second.sum(1) - shared
    return shared / np.maximum(union, 1)


def extra_columns(
    bits: np.ndarray,
    structures: np.ndarray,
    analogue_ids: np.ndarray,
    analogue_bits: np.ndarray,
    analogue_similarities: np.ndarray,
    spectra: np.ndarray,
    tuned: np.ndarray,
) -> np.ndarray:
    count = len(structures)
    if len(analogue_ids):
        similarity = tanimoto(bits, analogue_bits)
        sharp = (similarity * analogue_similarities**SHARP).max(1)
        own = (structures[:, None] >= 0) & (structures[:, None] == analogue_ids[None])
        library = np.where(own, analogue_similarities[None], 0.0).max(1)
    else:
        sharp = library = np.zeros(count)
    return np.column_stack([tuned, sharp, library, np.log1p(spectra)])


def rank_fraction(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values))
    return ranks / max(len(values) - 1, 1)


def boosted_inputs(
    names: tuple[str, ...], features: np.ndarray, extras: np.ndarray
) -> np.ndarray:
    columns = {name: features[:, index] for index, name in enumerate(names)}
    columns |= {name: extras[:, index] for index, name in enumerate(EXTRAS)}
    count = len(features)
    fingerprint = 1.0 - rank_fraction(columns["cosine"])
    derived = {name: columns[name] for name in EXTRAS}
    for name in SCALED:
        values = columns[name]
        derived[f"{name}_rank"] = rank_fraction(values)
        derived[f"{name}_z"] = (values - values.mean()) / max(values.std(), 1e-9)
    for name in GAPPED:
        derived[f"{name}_gap"] = columns[name] - columns[name].max()
    library = columns["library_shifted"]
    analogue = columns["analogue_strong_foreign"]
    derived["library_by_fingerprint"] = library * fingerprint
    derived["analogue_by_fingerprint"] = analogue * fingerprint
    derived["spectral_by_fingerprint"] = np.maximum(columns["spectral_cosine"], 0.0) * (
        fingerprint
    )
    for label, values in (("library", library), ("analogue", analogue)):
        leader = int(np.argmax(values))
        present = values[leader] > 0
        agreement = fingerprint[leader] if present else 0.0
        own = np.zeros(count)
        if present:
            own[leader] = fingerprint[leader]
        derived[f"{label}_leader_agreement"] = own
        derived[f"{label}_leader_fingerprint"] = np.full(count, agreement)
        if label == "library":
            derived["library_agreement_by_top"] = np.full(
                count, agreement * values[leader]
            )
    spread = library.std() * fingerprint.std()
    correlation = (
        float(((library - library.mean()) * (fingerprint - fingerprint.mean())).mean())
        / spread
        if spread > 1e-12
        else 0.0
    )
    derived["library_fingerprint_correlation"] = np.full(count, correlation)
    derived["log_candidates"] = np.full(count, np.log(count))
    return np.column_stack(
        [features, *(np.asarray(derived[name], dtype=np.float64) for name in DERIVED)]
    )


def fingerprint_columns(
    bits: np.ndarray,
    formulas: np.ndarray,
    probabilities: np.ndarray,
    formula_mean: np.ndarray,
    formula_log_variance: np.ndarray,
    mass: float,
) -> np.ndarray:
    from enveda_casmi.formulas import EXACT_MASSES, FORMULA_SCALE

    bits = bits.astype(np.float32)
    probabilities = np.clip(probabilities, EPSILON, 1 - EPSILON)
    log_p, log_q = np.log(probabilities), np.log(1 - probabilities)
    on = bits.sum(1)
    chosen = np.zeros_like(probabilities)
    chosen[np.argsort(-probabilities)[: max(round(float(probabilities.sum())), 1)]] = 1
    shared = bits @ chosen
    residual = formulas.astype(np.float64) / FORMULA_SCALE - formula_mean
    density = -0.5 * (
        residual**2 * np.exp(-formula_log_variance) + formula_log_variance
    ).sum(1)
    masses = formulas.astype(np.float64) @ EXACT_MASSES
    return np.column_stack(
        [
            (bits @ probabilities)
            / np.maximum(np.sqrt(on) * np.linalg.norm(probabilities), 1e-9),
            bits @ (log_p - log_q) + log_q.sum(),
            (bits @ log_p) / np.maximum(on, 1),
            probabilities.sum() - bits @ probabilities,
            shared / np.maximum(chosen.sum() + on - shared, 1),
            density,
            np.abs(masses - mass) / mass * 1e6,
        ]
    )


def union_inputs(evidence: np.ndarray) -> np.ndarray:
    columns = {name: evidence[:, index] for index, name in enumerate(UNION_EVIDENCE)}
    count = len(evidence)
    fingerprint = 1.0 - rank_fraction(columns["cosine"])
    derived = {}
    for name in UNION_SCALED:
        values = columns[name]
        derived[f"{name}_rank"] = rank_fraction(values)
        derived[f"{name}_z"] = (values - values.mean()) / max(values.std(), 1e-9)
        derived[f"{name}_gap"] = values - values.max()
    derived["library_by_fingerprint"] = columns["library_shifted"] * fingerprint
    derived["analogue_by_fingerprint"] = (
        columns["analogue_strong_foreign"] * fingerprint
    )
    derived["glacier_by_fingerprint"] = columns["entropy"] * fingerprint
    derived["log_candidates"] = np.full(count, np.log(count))
    return np.column_stack(
        [
            evidence,
            *(np.asarray(derived[name], dtype=np.float64) for name in UNION_DERIVED),
        ]
    )


def mist_inputs(values: np.ndarray) -> np.ndarray:
    columns = []
    count = len(values)
    for column in values.T:
        order = np.argsort(-column, kind="stable")
        ranks = np.empty(count)
        ranks[order] = np.arange(count)
        spread = column.std(ddof=1) if count > 1 else 0.0
        columns += [
            column,
            ranks / max(count - 1, 1),
            (column - column.mean()) / max(spread, 1e-9)
            if count > 1
            else np.zeros(count),
            column - column.max(),
        ]
    return np.column_stack(columns)


@dataclass
class BoostedScorer:
    names: tuple[str, ...]
    matched_columns: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    booster: object
    mist: bool

    @classmethod
    def load(cls, path: Path, names: tuple[str, ...]) -> "BoostedScorer":
        import lightgbm

        values = json.loads(path.read_text())
        if values["features"] != list(names) or values["gate"] != GATE:
            raise ValueError("the scorer was fitted on other features")
        matched = values["matched"]
        return cls(
            names,
            np.array([names.index(name) for name in matched["features"]]),
            *(np.array(matched[name]) for name in ("mean", "scale", "weights")),
            lightgbm.Booster(model_str=values["open"]["booster"]),
            "mist" in values["open"],
        )

    def scores(
        self, features: np.ndarray, extras: np.ndarray, mist: np.ndarray | None = None
    ) -> np.ndarray:
        if features[0, self.names.index("spectral_top")] >= GATE:
            inputs = features[:, self.matched_columns]
            return ((inputs - self.mean) / self.scale) @ self.weights
        inputs = boosted_inputs(self.names, features, extras)
        if self.mist:
            inputs = np.hstack([inputs, mist_inputs(mist)])
        return self.booster.predict(inputs, num_threads=1)
