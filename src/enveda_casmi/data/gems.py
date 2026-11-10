from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from enveda_casmi.chemistry import OTHER_ADDUCT

MISSING = -1.0


class GemsSpectra(Dataset):
    def __init__(self, directory: Path, min_peaks: int):
        self.mzs = np.load(directory / "mzs.npy", mmap_mode="r")
        self.intensities = np.load(directory / "intensities.npy", mmap_mode="r")
        self.counts = np.load(directory / "counts.npy")
        self.precursors = np.load(directory / "precursors.npy")
        self.rows = np.flatnonzero(self.counts >= min_peaks)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> int:
        return int(self.rows[index])

    def collate(self, items: list[int]) -> dict:
        rows = np.sort(np.array(items))
        width = int(self.counts[rows].max())
        size = len(rows)
        zeros = torch.zeros(size)
        missing = torch.full((size,), MISSING)
        return {
            "precursors": torch.from_numpy(self.precursors[rows]),
            "mzs": torch.from_numpy(np.array(self.mzs[rows, :width])),
            "intensities": torch.from_numpy(np.array(self.intensities[rows, :width])),
            "energies": missing,
            "energy_spans": zeros,
            "signal_levels": missing,
            "timstof": zeros,
            "adducts": torch.full((size,), OTHER_ADDUCT, dtype=torch.long),
        }


def gems_loader(dataset: GemsSpectra, batch_size: int, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=dataset.collate,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=True,
    )
