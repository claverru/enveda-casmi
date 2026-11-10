from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from enveda_casmi.chemistry import OTHER_ADDUCT

MISSING = -1.0


class GemsSpectra(Dataset):
    def __init__(self, directory: Path, min_peaks: int):
        self.mzs = np.load(directory / "mzs.npy", mmap_mode="r")
        self.intensities = np.load(directory / "intensities.npy", mmap_mode="r")
        self.counts = np.load(directory / "counts.npy")
        self.precursors = np.load(directory / "precursors.npy")
        times = directory / "rt.npy"
        self.times = np.load(times, mmap_mode="r") if times.exists() else None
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
        batch = {
            "precursors": torch.from_numpy(self.precursors[rows]),
            "mzs": torch.from_numpy(np.array(self.mzs[rows, :width])),
            "intensities": torch.from_numpy(np.array(self.intensities[rows, :width])),
            "energies": missing,
            "energy_spans": zeros,
            "signal_levels": missing,
            "timstof": zeros,
            "adducts": torch.full((size,), OTHER_ADDUCT, dtype=torch.long),
        }
        if self.times is not None:
            batch["times"] = torch.from_numpy(np.array(self.times[rows]))
        return batch


class WindowSampler(Sampler):
    def __init__(self, length: int, batch_size: int):
        self.length = length
        self.batch_size = batch_size

    def __len__(self) -> int:
        return self.length // self.batch_size

    def __iter__(self):
        starts = torch.randint(0, self.length - self.batch_size + 1, (len(self),))
        for start in starts.tolist():
            yield list(range(start, start + self.batch_size))


def gems_loader(
    dataset: GemsSpectra, batch_size: int, workers: int, windows: bool
) -> DataLoader:
    settings = {
        "collate_fn": dataset.collate,
        "num_workers": workers,
        "persistent_workers": workers > 0,
        "pin_memory": True,
    }
    if windows:
        sampler = WindowSampler(len(dataset), batch_size)
        return DataLoader(dataset, batch_sampler=sampler, **settings)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True, **settings
    )
