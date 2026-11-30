import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

from enveda_casmi.chemistry import ELEMENT_IDS, FORMULA_ELEMENTS
from enveda_casmi.data.dataset import FORMULAS
from enveda_casmi.formulas import formula_keys
from enveda_casmi.inference.member_names import MemberNames
from enveda_casmi.inference.retrieval import (
    POOL_PRIORS,
    PRERANKER,
    ROWS,
    prior_features,
    raw_priors,
)

POOL_KEYS = "pool_keys.npy"
PRIOR_TERMS = ("coconut", "log_cid", "substances", "articles")
MODEL = "model.pt"
MEMORY_FORMULAS = "encoder.memory.formulas"


def smiles_key(text: str) -> int:
    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(text)
    if molecule is None or Chem.GetFormalCharge(molecule) != 0:
        return -1
    counts = np.zeros(len(FORMULA_ELEMENTS), dtype=np.int64)
    for atom in molecule.GetAtoms():
        if atom.GetSymbol() not in ELEMENT_IDS:
            return -1
        counts[ELEMENT_IDS[atom.GetSymbol()] + 1] += 1
        counts[0] += atom.GetTotalNumHs()
    return int(formula_keys(counts[None])[0])


@dataclass
class FormulaPool:
    keys: np.ndarray
    labelled: int
    size: int
    cap: int
    bundle: Path
    retrieval_dir: Path
    names: MemberNames
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    @classmethod
    def load(
        cls,
        bundle: Path,
        directory: Path,
        names_dir: Path,
        retrieval_dir: Path,
        cap: int,
    ) -> "FormulaPool":
        state = torch.load(
            bundle / MODEL, map_location="cpu", weights_only=True, mmap=True
        )
        labelled = formula_keys(state[MEMORY_FORMULAS].numpy())
        pool = np.load(directory / POOL_KEYS)
        extra = formula_keys(np.load(retrieval_dir / ROWS / FORMULAS))
        names = MemberNames.load(names_dir)
        if len(names) != len(labelled) + len(pool) + len(extra):
            raise ValueError("the member names do not match the formula pool")
        values = json.loads((bundle / PRERANKER).read_text())
        places = [values["features"].index(name) for name in PRIOR_TERMS]
        mean, scale, weights = (
            np.array(values[name])[places] for name in ("mean", "scale", "weights")
        )
        return cls(
            np.concatenate([labelled, pool, extra]),
            len(labelled),
            len(pool),
            cap,
            bundle,
            retrieval_dir,
            names,
            mean,
            scale,
            weights,
        )

    def prior(self, terms: np.ndarray) -> np.ndarray:
        return ((terms - self.mean) / self.scale) @ self.weights

    def members(
        self, wanted: np.ndarray
    ) -> dict[int, list[tuple[str, str, float, float]]]:
        ids = np.flatnonzero(np.isin(self.keys, wanted))
        formulas = self.keys[ids]
        labelled = ids < self.labelled
        pooled = ids - self.labelled
        inside = ~labelled & (pooled < self.size)
        raw = np.zeros((len(ids), 4))
        raw[labelled] = raw_priors(self.bundle, ids[labelled])
        raw[inside] = raw_priors(self.retrieval_dir / POOL_PRIORS, pooled[inside])
        outside = ~labelled & ~inside
        raw[outside] = raw_priors(
            self.retrieval_dir / ROWS, pooled[outside] - self.size
        )
        prior = self.prior(prior_features(raw))
        order = np.lexsort((np.arange(len(ids)), -prior, formulas))
        starts = np.searchsorted(formulas[order], formulas[order], side="left")
        order = order[np.arange(len(order)) - starts < self.cap]
        found = {int(key): [] for key in np.unique(wanted)}
        for item, name in zip(
            order.tolist(), self.names.names(ids[order]), strict=True
        ):
            if name is not None:
                found[int(formulas[item])].append(
                    (*name, float(prior[item]), float(raw[item, 0] > 0))
                )
        return found
