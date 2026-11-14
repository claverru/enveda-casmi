from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.model import Glacier, predict_spectra
from enveda_casmi.inference.forward_rerank import entropy_similarity

ADDUCT = "[M+H]+"
DECIMALS = 4


class CompareCLI(CLISettings):
    model_config = describe(
        "Checks the plain-torch GLACIER port (enveda_casmi.glacier, project "
        "environment, CPU) against the original ms-pred model: predicts the [M+H]+ "
        "rows of an output folder of predict_forward_spectra.py (isolated "
        "environment) in the same size-sorted batches, writes mzs.npy, "
        "intensities.npy and rows.parquet in the same layout, and prints the share "
        "of spectra with identical peaks, the largest m/z and intensity differences "
        "on identical peak sets, and the entropy similarity between the two"
    )

    reference: Path = Field(description="Folder of predict_forward_spectra.py")
    weights: Path = Field(description="glacier.pt of build_glacier_dataset.py")
    output: Path = Field(description="Directory to write")
    instrument: str = Field(default="Orbitrap", description="Orbitrap or QTOF")
    batch: int = Field(default=16, description="Spectra per forward pass")
    threads: int = Field(default=4, description="Torch CPU threads")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: CompareCLI) -> None:
    torch.set_num_threads(cli.threads)
    rows = pl.read_parquet(cli.reference / "rows.parquet")
    texts = {text: canonical_smiles(text) for text in rows["smiles"].unique()}
    rows = rows.with_columns(
        canonical=pl.col("smiles").replace_strict(texts, return_dtype=pl.String)
    )
    usable = rows.with_row_index("index").filter(
        pl.col("adduct") == ADDUCT, pl.col("canonical").is_not_null()
    )
    model = Glacier.load(cli.weights, torch.device("cpu"))
    found_mzs, found_heights = predict_spectra(
        model,
        usable["canonical"].to_list(),
        usable["energy"].to_list(),
        cli.instrument,
        cli.batch,
        torch.device("cpu"),
        progress=True,
    )
    mzs = np.zeros((rows.height, found_mzs.shape[1]), dtype=np.float32)
    heights = np.zeros_like(mzs)
    index = usable["index"].to_numpy()
    mzs[index], heights[index] = found_mzs, found_heights
    cli.output.mkdir(parents=True, exist_ok=True)
    np.save(cli.output / "mzs.npy", mzs)
    np.save(cli.output / "intensities.npy", heights)
    counts = (heights > 0).sum(axis=1).astype(np.int16)
    rows.drop("canonical", "count").with_columns(
        pl.Series("count", counts)
    ).write_parquet(cli.output / "rows.parquet")
    reference_mzs = np.load(cli.reference / "mzs.npy")
    reference_heights = np.load(cli.reference / "intensities.npy")
    reference_counts = rows["count"].to_numpy()
    both = np.flatnonzero((counts > 0) & (reference_counts > 0))
    same, mz_gap, height_gap, entropy = [], 0.0, 0.0, []
    for row in both:
        left = np.round(reference_mzs[row, : reference_counts[row]], DECIMALS)
        right = np.round(mzs[row, : counts[row]], DECIMALS)
        left_order, right_order = np.argsort(left), np.argsort(right)
        identical = len(left) == len(right) and np.array_equal(
            left[left_order], right[right_order]
        )
        same.append(identical)
        if identical:
            mz_gap = max(
                mz_gap,
                float(
                    np.abs(
                        reference_mzs[row, : reference_counts[row]][left_order]
                        - mzs[row, : counts[row]][right_order]
                    ).max()
                ),
            )
            height_gap = max(
                height_gap,
                float(
                    np.abs(
                        reference_heights[row, : reference_counts[row]][left_order]
                        - heights[row, : counts[row]][right_order]
                    ).max()
                ),
            )
        entropy.append(
            entropy_similarity(
                left[left_order],
                reference_heights[row, : reference_counts[row]][left_order],
                right[right_order],
                heights[row, : counts[row]][right_order],
            )
        )
    entropy = np.array(entropy)
    print(
        f"rows {rows.height}, predicted reference {int((reference_counts > 0).sum())}, "
        f"port {int((counts > 0).sum())}, both {len(both)}; identical peak sets "
        f"{np.mean(same):.4f}; on those, max m/z difference {mz_gap:.2e}, max "
        f"intensity difference {height_gap:.2e}; entropy similarity port against "
        f"reference: mean {entropy.mean():.5f}, 1st percentile "
        f"{np.percentile(entropy, 1):.4f}, min {entropy.min():.4f}, below .99 "
        f"{int((entropy < 0.99).sum())}",
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(CompareCLI)
