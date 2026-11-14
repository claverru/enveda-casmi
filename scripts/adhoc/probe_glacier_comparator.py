from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe

TOLERANCE = 0.01
DECIMALS = 4
NOVEL = 0.7
STRONG = 16
FOLDS = 5
PENALTY = 1e-3
FEATURES = (
    "entropy",
    "cosine",
    "predicted_matched",
    "measured_explained",
    "strong_absent",
)


class ComparatorCLI(CLISettings):
    model_config = describe(
        "Bet 2 kill test, project environment, CPU: does a cross-fitted listwise "
        "linear scorer over a few match statistics between each measured [M+H]+ "
        "spectrum and a candidate's GLACIER-predicted spectrum (entropy similarity, "
        "cosine, share of predicted intensity matched, share of measured intensity "
        "explained, share of the 16 strongest predicted peaks absent; 0.01 Da, grid "
        "energy nearest the spectrum's or all merged, averaged over the molecule's "
        "spectra) rank the truth among its mined isomers better than entropy "
        "similarity alone? 5 folds by molecule. Writes molecules.parquet and "
        "features.parquet"
    )

    data: Path = Field(description="Folder of probe_forward_model_export.py")
    predictions: Path = Field(description="Folder of predict_forward_spectra.py")
    isomers: Path = Field(
        description="molecules.parquet of probe_forward_model_isomers.py"
    )
    output: Path = Field(description="Directory to write")
    seed: int = Field(default=0, description="Fold assignment seed")

    def cli_cmd(self) -> None:
        run(self)


def weighted(values: np.ndarray) -> np.ndarray:
    total = values.sum()
    if total <= 0:
        return values
    share = values / total
    kept = share[share > 0]
    entropy = -(kept * np.log(kept)).sum()
    if entropy < 3:
        share = share ** (0.25 + 0.25 * entropy)
        share = share / share.sum()
    return share


def nearest_hits(
    sorted_mzs: np.ndarray, mzs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    grid = np.append(sorted_mzs, np.inf)
    place = np.searchsorted(grid, mzs).clip(1, len(grid) - 1)
    near = np.where(
        np.abs(mzs - grid[place - 1]) <= np.abs(mzs - grid[place]), place - 1, place
    )
    return near, np.abs(mzs - grid[near]) <= TOLERANCE


def statistics(
    query_mzs: np.ndarray,
    query_heights: np.ndarray,
    mzs: np.ndarray,
    heights: np.ndarray,
) -> list[float]:
    if not len(query_mzs) or not len(mzs):
        return [0.0, 0.0, 0.0, 0.0, 1.0]
    near, hit = nearest_hits(query_mzs, mzs)
    matched = np.bincount(near[hit], weights=heights[hit], minlength=len(query_mzs) + 1)
    matched = matched[:-1]
    rest = heights[~hit]
    norm = np.sqrt((query_heights**2).sum() * ((matched**2).sum() + (rest**2).sum()))
    cosine = float((query_heights * matched).sum() / norm) if norm > 0 else 0.0
    left = weighted(query_heights)
    right = weighted(np.concatenate([matched, rest]))[: len(matched)]
    both = (left > 0) & (right > 0)
    left, right = left[both], right[both]
    total = left + right
    entropy = float(
        (total * np.log2(total) - left * np.log2(left) - right * np.log2(right)).sum()
        / 2
    )
    predicted_matched = float(heights[hit].sum() / max(heights.sum(), 1e-12))
    order = np.argsort(mzs)
    _, explained = nearest_hits(mzs[order], query_mzs)
    measured_explained = float(
        query_heights[explained].sum() / max(query_heights.sum(), 1e-12)
    )
    strong = np.argsort(-heights)[:STRONG]
    strong_absent = float((~hit[strong]).mean())
    return [entropy, cosine, predicted_matched, measured_explained, strong_absent]


def merged(mzs: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kept = heights > 0
    keys, inverse = np.unique(np.round(mzs[kept], DECIMALS), return_inverse=True)
    return keys, np.bincount(inverse, weights=heights[kept], minlength=len(keys))


def reciprocal_rank(scores: np.ndarray) -> float:
    return 1.0 / (1 + int((scores[1:] >= scores[0]).sum()))


def fit(lists: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    stacked = np.concatenate(lists)
    mean, scale = stacked.mean(axis=0), stacked.std(axis=0) + 1e-9
    tensors = [torch.from_numpy((item - mean) / scale).double() for item in lists]
    weights = torch.zeros(stacked.shape[1], dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS(
        [weights], max_iter=500, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        loss = (
            torch.stack(
                [-(item @ weights).log_softmax(dim=0)[0] for item in tensors]
            ).mean()
            + PENALTY * (weights**2).sum()
        )
        loss.backward()
        return loss

    optimiser.step(closure)
    return mean, scale, weights.detach().numpy()


def run(cli: ComparatorCLI) -> None:
    torch.set_num_threads(4)
    spectra = pl.read_parquet(cli.data / "spectra.parquet").filter(
        pl.col("adduct") == "[M+H]+"
    )
    candidates = pl.read_parquet(cli.data / "candidates.parquet")
    rows = pl.read_parquet(cli.predictions / "rows.parquet").with_row_index("index")
    rows = rows.filter(pl.col("adduct") == "[M+H]+", pl.col("count") > 0)
    grid = np.array(sorted(rows["energy"].unique().to_list()))
    predicted_mzs = np.load(cli.predictions / "mzs.npy", mmap_mode="r")
    predicted_heights = np.load(cli.predictions / "intensities.npy", mmap_mode="r")
    lookup = {
        (smiles, energy): index
        for smiles, energy, index in zip(rows["smiles"], rows["energy"], rows["index"])
    }
    by_structure = dict(spectra.group_by("structure", maintain_order=True))
    structures, lists = [], []
    for (structure,), group in tqdm(
        candidates.group_by("structure", maintain_order=True),
        total=candidates["structure"].n_unique(),
        desc="molecules",
    ):
        queries = by_structure.get((structure,))
        texts = group.sort("slot")["smiles"].to_list()
        if queries is None or (texts[0], grid[0]) not in lookup:
            continue
        texts = [text for text in texts if (text, grid[0]) in lookup]
        if len(texts) < 2:
            continue
        per_energy = [
            [
                merged(
                    predicted_mzs[lookup[(text, energy)]],
                    predicted_heights[lookup[(text, energy)]],
                )
                for energy in grid
            ]
            for text in texts
        ]
        pooled = [
            merged(
                np.concatenate([item[0] for item in energy_spectra]),
                np.concatenate([item[1] for item in energy_spectra]),
            )
            for energy_spectra in per_energy
        ]
        totals = np.zeros((len(texts), len(FEATURES)))
        query_mzs = queries["mzs"].to_numpy()
        query_heights = queries["intensities"].to_numpy()
        for row in range(queries.height):
            count = int(queries["count"][row])
            order = np.argsort(query_mzs[row, :count])
            real = (
                query_mzs[row, :count][order].astype(np.float64),
                query_heights[row, :count][order].astype(np.float64),
            )
            energy = float(queries["energy"][row])
            nearest = int(np.abs(grid - energy).argmin()) if energy > 0 else None
            for position in range(len(texts)):
                chosen = (
                    pooled[position]
                    if nearest is None
                    else per_energy[position][nearest]
                )
                totals[position] += statistics(*real, *chosen)
        structures.append(structure)
        lists.append(totals / queries.height)
    folds = np.random.default_rng(cli.seed).permutation(len(lists)) % FOLDS
    learned = np.zeros(len(lists))
    coefficients = []
    for fold in range(FOLDS):
        train = [lists[index] for index in np.flatnonzero(folds != fold)]
        mean, scale, weights = fit(train)
        coefficients.append(weights / scale)
        for index in np.flatnonzero(folds == fold):
            learned[index] = reciprocal_rank(((lists[index] - mean) / scale) @ weights)
    records = []
    for index, structure in enumerate(structures):
        record = {
            "structure": structure,
            "candidates": len(lists[index]) - 1,
            "learned_rr": learned[index],
        }
        for column, name in enumerate(FEATURES):
            sign = -1.0 if name == "strong_absent" else 1.0
            record[f"{name}_rr"] = reciprocal_rank(sign * lists[index][:, column])
        records.append(record)
    molecules = pl.read_parquet(cli.isomers).select(
        "structure",
        "nearest",
        "fingerprint_rr",
        "massspecgym",
        "entropy_kept_nearest_rr",
    )
    results = molecules.join(pl.DataFrame(records), on="structure")
    features = pl.concat(
        [
            pl.DataFrame(lists[index], schema=list(FEATURES)).with_columns(
                structure=pl.lit(structure), slot=pl.int_range(pl.len())
            )
            for index, structure in enumerate(structures)
        ]
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    results.write_parquet(cli.output / "molecules.parquet")
    features.write_parquet(cli.output / "features.parquet")
    groups = {
        "all": pl.lit(True),
        "novel": pl.col("nearest") < NOVEL,
        "not in MassSpecGym train": pl.col("massspecgym") != "train",
        "not in MassSpecGym train, novel": (pl.col("massspecgym") != "train")
        & (pl.col("nearest") < NOVEL),
    }
    table = pl.concat(
        [
            results.filter(mask).select(
                pl.lit(name).alias("group"),
                pl.len().alias("molecules"),
                pl.col("fingerprint_rr").mean().alias("fingerprint"),
                pl.col("entropy_kept_nearest_rr").mean().alias("probe_entropy"),
                *[pl.col(f"{item}_rr").mean().alias(item) for item in FEATURES],
                pl.col("learned_rr").mean().alias("learned"),
                (pl.col("learned_rr") - pl.col("entropy_rr")).mean().alias("gain"),
                (
                    (pl.col("learned_rr") - pl.col("entropy_rr")).std()
                    / pl.len().sqrt()
                ).alias("gain_se"),
            )
            for name, mask in groups.items()
        ]
    )
    with pl.Config(tbl_cols=20, tbl_width_chars=240, float_precision=3):
        print(table)
    print("weights per raw feature unit, by fold")
    print(pl.DataFrame(np.array(coefficients), schema=list(FEATURES)))


if __name__ == "__main__":
    CliApp.run(ComparatorCLI)
