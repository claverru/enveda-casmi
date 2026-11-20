import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from scipy.special import gammaln

from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc.build_topology_targets import topology

EPSILON = 1e-4


class TopologyTermCLI(CLISettings):
    model_config = describe(
        "Diagnostic topology term for the union candidates of a refit work folder, "
        "CPU: log p(candidate topology | spectrum) from topology_head_outputs.py, the "
        "Bernoulli log-likelihood of the candidate's ring-system labels plus the "
        "Poisson log-likelihood of its twelve counts under the heads' predictions for "
        "the row's molecule; written per (row, key) for refit_coconut_class2.py "
        "REFIT_TOPOLOGY"
    )

    work: Path = Field(description="refit_coconut_class2.py work folder")
    heads: Path = Field(description="topology_head_outputs.py folder")
    targets: Path = Field(description="build_topology_targets.py folder")
    output: Path = Field(description="Parquet to write")
    workers: int = Field(default=12, description="RDKit processes")
    rings: bool = Field(default=True, description="Include the ring-system term")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: TopologyTermCLI) -> None:
    vocabulary = json.loads((cli.targets / "vocabulary.json").read_text())
    labels = json.loads((cli.targets / "report.json").read_text())["ring labels"]
    index = {code: position for position, code in enumerate(vocabulary)}
    heads = np.load(cli.heads / "heads.npz")
    place = {int(s): i for i, s in reversed(list(enumerate(heads["structures"])))}
    rows = (
        pl.read_parquet(
            cli.work / "head-old.parquet", columns=["row", "source", "structure"]
        )
        .filter(pl.col("source") == "validation")
        .unique("row")
        .select("row", "structure")
    )
    rows = rows.filter(pl.col("structure").is_in(list(place)))
    union = pl.read_parquet(
        cli.work / "union-old.parquet", columns=["row", "key", "smiles"]
    ).join(rows, on="row")
    texts = union["smiles"].unique().to_list()
    with Pool(cli.workers) as pool:
        found = dict(zip(texts, pool.map(topology, texts, chunksize=512), strict=True))
    rings = np.clip(heads["rings"], EPSILON, 1 - EPSILON)
    log_on, log_off = np.log(rings), np.log(1 - rings)
    off_total = log_off.sum(1)
    rates = np.maximum(heads["counts"], EPSILON)
    values = np.zeros(union.height)
    for position, (text, structure) in enumerate(
        zip(union["smiles"].to_list(), union["structure"].to_list(), strict=True)
    ):
        systems, counts = found[text]
        if counts is None:
            values[position] = np.nan
            continue
        molecule = place[structure]
        on = {index.get(code, labels - 1) for code in systems}
        on = np.fromiter(on, dtype=np.int64, count=len(on))
        ring_term = (
            off_total[molecule] + (log_on[molecule, on] - log_off[molecule, on]).sum()
        )
        k = np.asarray(counts, dtype=np.float64)
        rate = rates[molecule]
        count_term = (k * np.log(rate) - rate - gammaln(k + 1)).sum()
        values[position] = (ring_term if cli.rings else 0.0) + count_term
    frame = union.select("row", "key").with_columns(
        topology_logp=pl.Series(values).fill_nan(None)
    )
    frame = frame.with_columns(
        pl.col("topology_logp").fill_null(pl.col("topology_logp").min().over("row"))
    )
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(cli.output)
    print(
        f"{frame.height} candidates in {frame['row'].n_unique()} rows -> {cli.output}",
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(TopologyTermCLI)
