import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from enveda_casmi.crossencoder.store import GUESSES, PAIR_ROWS, REFERENCE_DIR
from enveda_casmi.inference.retrieval import SpectralIndex
from enveda_casmi.provenance import MANIFEST

EXTRA_EMBEDDINGS = "embeddings.npy"
EXTRA_OWNERS = "owners.npy"
EXTRA_STRUCTURES = "structures.parquet"
EXTRA_FINGERPRINTS = "fingerprints.npy"
EXTRA_FORMULAS = "formulas.npy"
PRIOR_COLUMNS = ("coconut", "cids", "substances", "articles")


def extra_manifest(folder: Path) -> dict:
    return json.loads((folder / MANIFEST).read_text())


def check_extra(folder: Path, joint: Path, structures: int) -> dict:
    found = extra_manifest(folder)
    built = json.loads((joint / MANIFEST).read_text())["checkpoint_sha256"]
    if found["checkpoint_sha256"] != built:
        raise ValueError(f"{folder} was embedded by another joint checkpoint")
    if found["structure_offset"] != structures:
        raise ValueError(
            f"{folder} numbers its structures after {found['structure_offset']}, "
            f"the bank has {structures}"
        )
    return found


@dataclass
class ExtraBank:
    embeddings: torch.Tensor
    owners: torch.Tensor
    formulas: torch.Tensor
    keys: dict[int, str]

    @classmethod
    def load(
        cls, folder: Path, joint: Path, memory, root: Path, device: torch.device
    ) -> "ExtraBank":
        found = check_extra(folder, joint, len(memory.formulas))
        total = found["structure_offset"] + found["new_structures"]
        stored = np.load(root / REFERENCE_DIR / PAIR_ROWS, mmap_mode="r").shape[0]
        if stored < total:
            raise ValueError(
                f"the reference store covers {stored} structures, the extra bank "
                f"{total}: pass --references {folder}"
            )
        extra = torch.from_numpy(np.load(folder / EXTRA_FORMULAS).astype(np.int16))
        table = pl.read_parquet(
            folder / EXTRA_STRUCTURES, columns=["structure", "metric_key"]
        )
        return cls(
            torch.from_numpy(np.load(folder / EXTRA_EMBEDDINGS)).to(device),
            torch.from_numpy(np.load(folder / EXTRA_OWNERS).astype(np.int64)).to(
                device
            ),
            torch.cat([memory.formulas, extra.to(memory.formulas.device)]),
            dict(
                zip(
                    table["structure"].to_list(),
                    table["metric_key"].to_list(),
                    strict=True,
                )
            ),
        )

    def merged(
        self,
        frame: pl.DataFrame,
        tolerance: float,
        queries: torch.Tensor,
        owners: torch.Tensor,
        masses: np.ndarray,
        structures: np.ndarray,
        truth_keys: list[str | None],
        keep_truth: bool,
    ) -> pl.DataFrame:
        index = SpectralIndex(
            SimpleNamespace(
                owners=self.owners, formulas=self.formulas, embeddings=self.embeddings
            ),
            tolerance,
        )
        with torch.inference_mode():
            found = index.lists(queries, owners, masses, GUESSES + 1)
        ids, scores = [], []
        for place, (row, (extra_ids, extra_scores)) in enumerate(
            zip(frame.iter_rows(named=True), found, strict=True)
        ):
            best = dict(zip(row["spectral_ids"], row["spectral_scores"], strict=True))
            for item, score in zip(extra_ids, extra_scores, strict=True):
                truth_key = truth_keys[place]
                if keep_truth or (
                    item != structures[place]
                    and (truth_key is None or self.keys.get(item) != truth_key)
                ):
                    best[item] = max(best.get(item, -np.inf), float(score))
            kept = sorted(best.items(), key=lambda pair: -pair[1])[:GUESSES]
            ids.append([item for item, _ in kept])
            scores.append([score for _, score in kept])
        return frame.with_columns(
            spectral_ids=pl.Series(ids, dtype=pl.List(pl.Int64)),
            spectral_scores=pl.Series(scores, dtype=pl.List(pl.Float64)),
        )


def extend_sources(sources, folder: Path) -> None:
    table = pl.read_parquet(folder / EXTRA_STRUCTURES).sort("structure")
    offset = len(sources.keys)
    if table.height and table["structure"][0] != offset:
        raise ValueError(f"{folder} numbers its structures after {offset}")
    holder = sources.memory
    holder.fingerprints = torch.cat(
        [
            holder.fingerprints,
            torch.from_numpy(np.load(folder / EXTRA_FINGERPRINTS)).to(
                holder.fingerprints.device
            ),
        ]
    )
    holder.formulas = torch.cat(
        [
            holder.formulas,
            torch.from_numpy(np.load(folder / EXTRA_FORMULAS).astype(np.int16)).to(
                holder.formulas.device
            ),
        ]
    )
    keys = table["metric_key"].to_list()
    sources.keys = list(sources.keys) + keys
    sources.smiles = list(sources.smiles) + table["smiles"].to_list()
    for name in PRIOR_COLUMNS:
        current = getattr(sources, name)
        setattr(
            sources,
            name,
            np.concatenate([current, table[name].to_numpy().astype(current.dtype)]),
        )
    for place, key in enumerate(keys, start=offset):
        sources.labelled.setdefault(key, place)
