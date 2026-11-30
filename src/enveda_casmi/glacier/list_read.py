import numpy as np
import polars as pl
import torch

from enveda_casmi.crossencoder.peaks import strongest
from enveda_casmi.crossencoder.store import (
    CONDITIONS,
    ENERGIES,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    MATCH_HEIGHT,
    MATCH_MZ,
    PREDICTED_PEAKS,
)
from enveda_casmi.glacier.training import predict_conditioned
from enveda_casmi.inference.forward_rerank import entropy_similarity, merged

LIST_SIZE = 25
DECIDING = "coconut novel"
CANDIDATES = "packs/{pack}/candidates-class{world}.parquet"


def read_lists(
    root,
    pack: str,
    coconut: int,
    other: int,
    seed: int,
    massspecgym: bool = False,
    world: int = 2,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    molecules = (
        pl.read_parquet(root / "molecules.parquet")
        .with_row_index("molecule")
        .with_columns(pl.col("molecule").cast(pl.Int32))
        .filter(pl.col("massspecgym_train") == massspecgym)
    )
    candidates = pl.read_parquet(
        root / CANDIDATES.format(pack=pack, world=world),
        columns=["molecule", "sid", "truth", "bernoulli"],
    )
    listed = candidates.filter("truth").select("molecule").unique()
    molecules = molecules.join(listed, on="molecule").sort("molecule")
    chosen = pl.concat(
        [
            molecules.filter(pl.col("coconut")).sample(
                min(coconut, molecules.filter(pl.col("coconut")).height), seed=seed
            ),
            molecules.filter(~pl.col("coconut")).sample(
                min(other, molecules.filter(~pl.col("coconut")).height), seed=seed
            ),
        ]
    ).select("molecule", "metric_key", "coconut", "novel", "timstof_share")
    lists = (
        candidates.join(chosen.select("molecule"), on="molecule")
        .sort("molecule", "truth", "bernoulli", descending=[False, True, True])
        .group_by("molecule", maintain_order=True)
        .head(LIST_SIZE)
        .with_columns(slot=pl.int_range(pl.len()).over("molecule"))
    )
    return chosen.sort("molecule"), lists


class ListRead:
    def __init__(
        self,
        root,
        pack: str,
        coconut: int,
        other: int,
        seed: int,
        massspecgym: bool = False,
        world: int = 2,
    ):
        self.molecules, self.lists = read_lists(
            root, pack, coconut, other, seed, massspecgym, world
        )
        slots = np.load(root / "condition_slots.npy", mmap_mode="r")
        match_mz = np.load(root / MATCH_MZ, mmap_mode="r")
        match_height = np.load(root / MATCH_HEIGHT, mmap_mode="r")
        smiles = pl.read_parquet(
            root / "structures.parquet", columns=["sid", "smiles"]
        ).join(self.lists.select("sid").unique(), on="sid")
        self.smiles = dict(smiles.iter_rows())
        self.queries = {}
        pairs = set()
        for molecule, sids in (
            self.lists.group_by("molecule", maintain_order=True).agg("sid").iter_rows()
        ):
            found = []
            for place in range(CONDITIONS):
                adduct, instrument = (int(item) for item in slots[molecule, place])
                if adduct < 0:
                    continue
                kept = match_height[molecule, place] > 0
                found.append(
                    (
                        (adduct, instrument),
                        np.asarray(match_mz[molecule, place][kept], np.float64),
                        np.asarray(match_height[molecule, place][kept], np.float64),
                    )
                )
                pairs.update((sid, adduct, instrument) for sid in sids)
            if found:
                self.queries[molecule] = found
        kept = pl.col("molecule").is_in(list(self.queries))
        self.molecules = self.molecules.filter(kept)
        self.lists = self.lists.filter(kept)
        self.pairs = sorted(pairs)

    def predicted(self, model, batch: int, device: torch.device, workers: int) -> dict:
        texts = [self.smiles[sid] for sid, _, _ in self.pairs for _ in ENERGIES]
        energies = [energy for _ in self.pairs for energy in ENERGIES]
        adducts = [
            GLACIER_ADDUCTS[adduct] for _, adduct, _ in self.pairs for _ in ENERGIES
        ]
        instruments = [
            INSTRUMENTS[instrument] for _, _, instrument in self.pairs for _ in ENERGIES
        ]
        mzs, heights = predict_conditioned(
            model, texts, energies, adducts, instruments, batch, device, workers=workers
        )
        peaks, tops = strongest(mzs, heights)
        peaks = peaks.reshape(len(self.pairs), PREDICTED_PEAKS)
        tops = tops.reshape(len(self.pairs), PREDICTED_PEAKS)
        return {
            pair: (peaks[index], tops[index]) for index, pair in enumerate(self.pairs)
        }

    def rows(
        self, model, batch: int, device: torch.device, workers: int
    ) -> pl.DataFrame:
        states = [(module, module.training) for module in model.modules()]
        model.eval()
        try:
            with torch.no_grad():
                spectra = self.predicted(model, batch, device, workers)
        finally:
            for module, training in states:
                module.training = training
        ranks = {}
        for molecule, sids in (
            self.lists.group_by("molecule", maintain_order=True).agg("sid").iter_rows()
        ):
            scores = np.zeros(len(sids))
            for (adduct, instrument), query_mz, query_height in self.queries[molecule]:
                for position, sid in enumerate(sids):
                    mzs, heights = merged(
                        *(
                            values.astype(np.float64)
                            for values in spectra[(sid, adduct, instrument)]
                        )
                    )
                    scores[position] += entropy_similarity(
                        query_mz, query_height, mzs, heights
                    )
            ranks[molecule] = 1.0 / (1 + int((scores[1:] >= scores[0]).sum()))
        return self.molecules.with_columns(
            rr=pl.col("molecule").replace_strict(ranks, return_dtype=pl.Float64)
        )

    def read(self, model, batch: int, device: torch.device, workers: int) -> dict:
        return summary(self.rows(model, batch, device, workers))


def summary(frame: pl.DataFrame) -> dict:
    masks = {
        DECIDING: pl.col("coconut") & pl.col("novel"),
        "coconut": pl.col("coconut"),
        "coconut timsTOF": pl.col("coconut") & (pl.col("timstof_share") > 0.5),
        "other novel": ~pl.col("coconut") & pl.col("novel"),
        "other": ~pl.col("coconut"),
    }
    return {
        name: {
            "molecules": frame.filter(mask).height,
            "rr": frame.filter(mask)["rr"].mean(),
        }
        for name, mask in masks.items()
    }
