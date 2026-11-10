import sys
from pathlib import Path

import matplotlib
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOSSES = [
    "train/loss",
    "train/graph",
    "train/hydrogens",
    "train/valence",
    "train/hydrogen_total",
]
BUCKET = 2000
SMOOTHING = 15

run = Path(sys.argv[1])
output = Path(sys.argv[2])
markers = [int(step) for step in sys.argv[3:]]
folder = run / "metrics"
parts = sorted(folder.glob("metrics-part-*.csv")) + [folder / "metrics.csv"]
rows = (
    pl.concat(
        [pl.read_csv(part) for part in parts if part.exists()], how="diagonal_relaxed"
    )
    .filter(pl.col("train/loss").is_not_null())
    .unique("step", keep="last", maintain_order=True)
)
buckets = (
    rows.with_columns((pl.col("step") // BUCKET * BUCKET).alias("bucket"))
    .group_by("bucket")
    .agg(pl.col(LOSSES).mean())
    .sort("bucket")
    .filter(pl.col("bucket") > 0)
)
figure, axes = plt.subplots(1, len(LOSSES), figsize=(20, 3.6))
for axis, name in zip(axes, LOSSES):
    steps = buckets["bucket"] / 1000
    axis.plot(steps, buckets[name], color="#2a6fdb", lw=1, alpha=0.35)
    axis.plot(
        steps,
        buckets[name].rolling_mean(SMOOTHING, min_samples=1, center=True),
        color="#1a3f8f",
        lw=2.2,
    )
    axis.set_yscale("log")
    axis.set_title(name.removeprefix("train/") + " ↓", fontsize=12)
    axis.set_xlabel("step (k)")
    for marker in markers:
        axis.axvline(marker / 1000, color="#999", lw=1, ls="--")
    axis.grid(alpha=0.25)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
figure.suptitle(
    f"{run.name}: mean per {BUCKET // 1000}k steps (faint) and its "
    f"{SMOOTHING * BUCKET // 1000}k-step rolling mean, log scale; dashed at steps "
    f"{', '.join(f'{m // 1000}k' for m in markers)}; latest "
    f"{int(rows['step'].max()) // 1000}k",
    fontsize=12,
)
figure.tight_layout()
figure.savefig(output, dpi=110)
