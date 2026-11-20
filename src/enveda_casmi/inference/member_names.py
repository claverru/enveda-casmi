import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rdkit

KEYS = "keys.npy"
OFFSETS = "offsets.npy"
SMILES = "smiles.npy"
MANIFEST = "manifest.json"
KEY_WIDTH = 14


def encoded(names: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kept = [
        (smiles.encode(), key.encode())
        if smiles is not None and key is not None
        else (b"", b"")
        for smiles, key in names
    ]
    keys = np.array([key for _, key in kept], dtype=f"S{KEY_WIDTH}")
    lengths = np.array([len(smiles) for smiles, _ in kept], dtype=np.int64)
    blob = np.frombuffer(b"".join(smiles for smiles, _ in kept), dtype=np.uint8)
    return keys, lengths, blob


@dataclass
class MemberNames:
    keys: np.ndarray
    offsets: np.ndarray
    smiles: np.ndarray

    @classmethod
    def load(cls, directory: Path) -> "MemberNames":
        built = json.loads((directory / MANIFEST).read_text())["rdkit"]
        if built != rdkit.__version__:
            raise ValueError(
                f"member names built with rdkit {built}, running {rdkit.__version__}"
            )
        return cls(
            np.load(directory / KEYS, mmap_mode="r"),
            np.load(directory / OFFSETS, mmap_mode="r"),
            np.load(directory / SMILES, mmap_mode="r"),
        )

    def __len__(self) -> int:
        return len(self.keys)

    def names(self, ids: np.ndarray) -> list[tuple[str, str] | None]:
        keys = self.keys[ids].tolist()
        starts = self.offsets[ids].tolist()
        ends = self.offsets[ids + 1].tolist()
        return [
            (self.smiles[start:end].tobytes().decode(), key.decode()) if key else None
            for key, start, end in zip(keys, starts, ends, strict=True)
        ]
