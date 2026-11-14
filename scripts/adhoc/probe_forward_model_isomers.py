from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from tqdm import tqdm

TOLERANCE = 0.01
PRECURSOR_WINDOW = 0.5
DECIMALS = 4
NOVEL = 0.7
PROTON = 1.007276
SODIUM = 22.989218
SHIFTS = {"[M+H]+": PROTON, "[M+Na]+": SODIUM}


class IsomerCLI(BaseSettings):
    model_config = SettingsConfigDict(
        cli_parse_args=True,
        cli_kebab_case=True,
        cli_enforce_required=True,
        cli_implicit_flags=True,
        json_schema_extra={
            "description": "Does a forward model's predicted spectrum tell the true "
            "structure from its mined same-formula candidates? CPU only, isolated "
            "environment, from the export of probe_forward_model_export.py and the "
            "spectra of predict_forward_spectra.py: every real spectrum of a molecule "
            "is compared with each candidate's predicted spectrum (entropy similarity "
            "with entropy weighting and cosine, 0.01 Da, precursor kept or removed; "
            "the grid energy nearest the spectrum's, or the grid merged), similarities "
            "are averaged over the molecule's spectra, and the truth's reciprocal rank "
            "is printed beside the encoder's fingerprint_rr on the same molecules, by "
            "novelty and by MassSpecGym fold. Also prints the truth's similarity "
            "(realism) and the candidates' mean. Writes molecules.parquet"
        },
    )

    data: Path = Field(description="Folder of probe_forward_model_export.py")
    predictions: Path = Field(description="Folder of predict_forward_spectra.py")
    massspecgym: Path = Field(description="Parquet of MassSpecGym inchikey and fold")
    adduct: str = Field(default="[M+H]+", description="Adduct of the real spectra")
    energies: tuple[float, ...] | None = Field(
        default=None, description="Grid energies to use; all predicted when omitted"
    )
    output: Path = Field(description="Directory to write")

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


def similarities(
    query_mzs: np.ndarray,
    query_heights: np.ndarray,
    mzs: np.ndarray,
    heights: np.ndarray,
) -> tuple[float, float]:
    if not len(query_mzs) or not len(mzs):
        return 0.0, 0.0
    grid = np.append(query_mzs, np.inf)
    place = np.searchsorted(grid, mzs).clip(1, len(grid) - 1)
    near = np.where(
        np.abs(mzs - grid[place - 1]) <= np.abs(mzs - grid[place]), place - 1, place
    )
    hit = np.abs(mzs - grid[near]) <= TOLERANCE
    matched = np.bincount(near[hit], weights=heights[hit], minlength=len(grid))[:-1]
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
    return entropy, cosine


def merged(mzs: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kept = heights > 0
    keys, inverse = np.unique(np.round(mzs[kept], DECIMALS), return_inverse=True)
    return keys, np.bincount(inverse, weights=heights[kept], minlength=len(keys))


def without_precursor(
    mzs: np.ndarray, heights: np.ndarray, precursor: float
) -> tuple[np.ndarray, np.ndarray]:
    kept = mzs < precursor - PRECURSOR_WINDOW
    return mzs[kept], heights[kept]


def reciprocal_rank(scores: np.ndarray) -> float:
    return 1.0 / (1 + int((scores[1:] >= scores[0]).sum()))


def run(cli: IsomerCLI) -> None:
    molecules = pl.read_parquet(cli.data / "molecules.parquet")
    spectra = pl.read_parquet(cli.data / "spectra.parquet").filter(
        pl.col("adduct") == cli.adduct
    )
    candidates = pl.read_parquet(cli.data / "candidates.parquet")
    rows = pl.read_parquet(cli.predictions / "rows.parquet").with_row_index("index")
    rows = rows.filter(pl.col("adduct") == cli.adduct, pl.col("count") > 0)
    if cli.energies:
        rows = rows.filter(pl.col("energy").is_in(cli.energies))
    grid = np.array(sorted(rows["energy"].unique().to_list()))
    predicted_mzs = np.load(cli.predictions / "mzs.npy", mmap_mode="r")
    predicted_heights = np.load(cli.predictions / "intensities.npy", mmap_mode="r")
    lookup = {
        (smiles, energy): index
        for smiles, energy, index in zip(rows["smiles"], rows["energy"], rows["index"])
    }
    folds = (
        pl.read_parquet(cli.massspecgym)
        .with_columns(key=pl.col("inchikey").str.slice(0, 14))
        .group_by("key")
        .agg(
            train=(pl.col("fold") == "train").any(),
            simulation_train=(
                (pl.col("fold") == "train") & pl.col("simulation_challenge")
            ).any(),
        )
    )
    membership = (
        molecules.select(
            "structure",
            key=pl.concat_list("raw_keys", pl.col("metric_key")).list.unique(),
        )
        .explode("key")
        .join(folds, on="key")
        .group_by("structure")
        .agg(pl.col("train").any(), pl.col("simulation_train").any())
    )
    molecules = molecules.join(membership, on="structure", how="left").with_columns(
        massspecgym=pl.when(pl.col("train").is_null())
        .then(pl.lit("absent"))
        .when(pl.col("train"))
        .then(pl.lit("train"))
        .otherwise(pl.lit("validation or test")),
        simulation_train=pl.col("simulation_train").fill_null(False),
    )
    names = [
        f"{metric}_{precursor}_{energy}"
        for energy in ("nearest", "merged")
        for precursor in ("kept", "removed")
        for metric in ("entropy", "cosine")
    ]
    records = []
    by_structure = dict(spectra.group_by("structure", maintain_order=True))
    for (structure,), group in tqdm(
        candidates.group_by("structure", maintain_order=True),
        total=candidates["structure"].n_unique(),
        desc="molecules",
    ):
        queries = by_structure.get((structure,))
        texts = group.sort("slot")["smiles"].to_list()
        if queries is None or any((text, grid[0]) not in lookup for text in texts[:1]):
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
        totals = np.zeros((len(names), len(texts)))
        query_mzs = queries["mzs"].to_numpy()
        query_heights = queries["intensities"].to_numpy()
        precursor = float(queries["precursor_mz"][0])
        for row in range(queries.height):
            count = int(queries["count"][row])
            order = np.argsort(query_mzs[row, :count])
            real = (query_mzs[row, :count][order], query_heights[row, :count][order])
            energy = float(queries["energy"][row])
            nearest = int(np.abs(grid - energy).argmin()) if energy > 0 else None
            for position in range(len(texts)):
                chosen = (
                    pooled[position]
                    if nearest is None
                    else per_energy[position][nearest]
                )
                column = 0
                for prediction in (chosen, pooled[position]):
                    for trimmed in (False, True):
                        left = without_precursor(*real, precursor) if trimmed else real
                        right = (
                            without_precursor(*prediction, precursor)
                            if trimmed
                            else prediction
                        )
                        entropy, cosine = similarities(*left, *right)
                        totals[column, position] += entropy
                        totals[column + 1, position] += cosine
                        column += 2
        totals /= queries.height
        record = {"structure": structure, "candidates": len(texts) - 1}
        for name, scores in zip(names, totals):
            record[f"{name}_rr"] = reciprocal_rank(scores)
            record[f"{name}_truth"] = float(scores[0])
            record[f"{name}_others"] = float(scores[1:].mean())
        records.append(record)
    results = molecules.join(pl.DataFrame(records), on="structure")
    cli.output.mkdir(parents=True, exist_ok=True)
    results.write_parquet(cli.output / "molecules.parquet")
    groups = {
        "all": pl.lit(True),
        "novel": pl.col("nearest") < NOVEL,
        "relative": pl.col("nearest") >= NOVEL,
        "MassSpecGym train": pl.col("massspecgym") == "train",
        "MassSpecGym simulation train": pl.col("simulation_train"),
        "MassSpecGym validation or test": pl.col("massspecgym") == "validation or test",
        "MassSpecGym absent": pl.col("massspecgym") == "absent",
        "not in MassSpecGym train": pl.col("massspecgym") != "train",
        "not in MassSpecGym train, novel": (pl.col("massspecgym") != "train")
        & (pl.col("nearest") < NOVEL),
    }
    print(f"adduct {cli.adduct}, grid {grid.tolist()}, molecules {results.height}")
    with pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=220, float_precision=3):
        for title, suffix in (
            ("truth reciprocal rank", "rr"),
            ("truth similarity", "truth"),
            ("other candidates' similarity", "others"),
        ):
            table = pl.concat(
                [
                    results.filter(mask).select(
                        pl.lit(name).alias("group"),
                        pl.len().alias("molecules"),
                        pl.col("fingerprint_rr").mean().alias("fingerprint"),
                        *[
                            pl.col(f"{item}_{suffix}").mean().alias(item)
                            for item in names
                        ],
                    )
                    for name, mask in groups.items()
                ]
            )
            print(title)
            print(table)


if __name__ == "__main__":
    CliApp.run(IsomerCLI)
