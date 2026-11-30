import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import RDLogger

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import MAX_GUESSES, parse_guesses, reciprocal_rank

WORKERS = 4
DRAWS = 1000
SEED = 0
GLACIER_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
OLD_PRIOR = {"class 1": 0.22, "class 2": 0.325, "class 3": 0.455}
NEW_PRIOR = {"class 1": 0.17, "class 2": 0.45, "class 3": 0.38}
METRICS = {
    "board-like (.22/.325/.455)": (OLD_PRIOR, False),
    "board-like (.17/.45/.38)": (NEW_PRIOR, False),
    "COCONUT (.17/.45/.38, class 2 novel undocumented COCONUT)": (NEW_PRIOR, True),
}


class ScoreCLI(CLISettings):
    model_config = describe(
        "Score submissions on the E180 replay set: MRR@25 by board class and "
        "subgroup (novel, documented, GLACIER adducts, polarity, adduct), the "
        "board-like metric (novel rows, class 2 undocumented) under both class "
        "weightings, renormalised over the classes present, and the COCONUT metric "
        "(class 2 novel undocumented COCONUT truths); paired bootstrap sd of each "
        "submission's gap to the first; writes rows.parquet and summary.json"
    )

    replay: Path = Field(description="Replay directory with molecules.parquet")
    submissions: list[Path] = Field(
        description="Submission CSVs, named by their parent directory"
    )
    output: Path = Field(description="Directory for rows.parquet and summary.json")

    def cli_cmd(self) -> None:
        molecules = pl.read_parquet(self.replay / "molecules.parquet")
        names = [path.parent.name for path in self.submissions]
        frames = [pl.read_csv(path) for path in self.submissions]
        guesses = {
            name: dict(frame.select("molecule_id", "smiles").iter_rows())
            for name, frame in zip(names, frames, strict=True)
        }
        texts = sorted(
            {
                item
                for table in guesses.values()
                for raw in table.values()
                for item in parse_guesses(raw)
            }
        )
        with Pool(WORKERS) as pool:
            keys = dict(zip(texts, pool.map(keyed, texts, chunksize=256), strict=True))
        rows = molecules.with_columns(
            glacier=pl.col("adducts")
            .list.eval(pl.element().is_in(list(GLACIER_ADDUCTS)))
            .list.any(),
            **{
                name: pl.Series(
                    [
                        reciprocal_rank(
                            [
                                keys[item]
                                for item in parse_guesses(table.get(molecule, ""))[
                                    :MAX_GUESSES
                                ]
                            ],
                            answer,
                        )
                        for molecule, answer in molecules.select(
                            "molecule_id", "metric_key"
                        ).iter_rows()
                    ]
                )
                for name, table in guesses.items()
            },
        )
        summary = scores(rows, names)
        self.output.mkdir(parents=True, exist_ok=True)
        rows.write_parquet(self.output / "rows.parquet")
        (self.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        show(summary, names)


def keyed(smiles: str) -> str | None:
    RDLogger.DisableLog("rdApp.*")
    return metric_key(smiles)


def groups(rows: pl.DataFrame) -> dict[str, pl.Expr]:
    class_2 = pl.col("class") == "class 2"
    class_3 = pl.col("class") == "class 3"
    found = {
        "all": pl.lit(True),
        "class 1": pl.col("class") == "class 1",
        "class 2": class_2,
        "class 3": class_3,
        "class 2, novel": class_2 & pl.col("novel"),
        "class 2, novel undocumented": class_2
        & pl.col("novel")
        & ~pl.col("documented"),
        "class 2, relative (nearest >= .7)": class_2 & ~pl.col("novel"),
        "class 2, documented": class_2 & pl.col("documented"),
        "class 2, novel undocumented COCONUT": class_2
        & pl.col("novel")
        & ~pl.col("documented")
        & pl.col("coconut"),
        "class 3, novel": class_3 & pl.col("novel"),
        "GLACIER adduct present": pl.col("glacier"),
        "no GLACIER adduct": ~pl.col("glacier"),
        "class 2, GLACIER adduct present": class_2 & pl.col("glacier"),
        "class 3, GLACIER adduct present": class_3 & pl.col("glacier"),
    }
    for polarity in rows["polarity"].unique().sort().to_list():
        found[f"polarity {polarity}"] = pl.col("polarity") == polarity
    for adduct in rows["adducts"].explode().unique().sort().to_list():
        found[f"has {adduct}"] = pl.col("adducts").list.contains(adduct)
    return found


def weighted(rows: pl.DataFrame, name: str, label: str) -> tuple[float | None, dict]:
    weights, coconut = METRICS[label]
    class_2 = ~pl.col("documented") & (pl.col("coconut") if coconut else pl.lit(True))
    kept = rows.filter(pl.col("novel") & ((pl.col("class") != "class 2") | class_2))
    means, counts = {}, {}
    for group in weights:
        part = kept.filter(pl.col("class") == group)
        counts[group] = part.height
        if part.height:
            means[group] = part[name].mean()
    if "class 2" not in means:
        return None, counts
    total = sum(weights[group] for group in means)
    return sum(weights[group] * means[group] for group in means) / total, counts


def scores(rows: pl.DataFrame, names: list[str]) -> dict:
    found = {"groups": {}, "metrics": {}, "counts": {}, "gaps": {}}
    for label, condition in groups(rows).items():
        part = rows.filter(condition)
        found["groups"][label] = {
            "molecules": part.height,
            **{name: part[name].mean() if part.height else None for name in names},
        }
    for label in METRICS:
        found["counts"][label] = weighted(rows, names[0], label)[1]
    found["metrics"] = {
        name: {label: weighted(rows, name, label)[0] for label in METRICS}
        for name in names
    }
    generator = np.random.default_rng(SEED)
    draws = [generator.integers(0, rows.height, rows.height) for _ in range(DRAWS)]
    for name in names[1:]:
        gaps = {}
        for label in METRICS:
            value, base = (
                found["metrics"][name][label],
                found["metrics"][names[0]][label],
            )
            if value is None or base is None:
                continue
            samples = []
            for draw in draws:
                drawn, first = (
                    weighted(rows[draw], name, label)[0],
                    weighted(rows[draw], names[0], label)[0],
                )
                if drawn is not None and first is not None:
                    samples.append(drawn - first)
            gaps[label] = {"gap": value - base, "sd": float(np.std(samples))}
        found["gaps"][name] = gaps
    return found


def show(summary: dict, names: list[str]) -> None:
    def cell(value) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    print("| MRR@25 ↑ | molecules | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for label, values in summary["groups"].items():
        print(
            f"| {label} | {values['molecules']} | "
            + " | ".join(cell(values[name]) for name in names)
            + " |"
        )
    for label in summary["metrics"][names[0]]:
        print(
            f"| {label} | — | "
            + " | ".join(cell(summary["metrics"][name][label]) for name in names)
            + " |"
        )
    for name, gaps in summary["gaps"].items():
        for label, values in gaps.items():
            print(
                f"{name} − {names[0]}, {label}: {values['gap']:+.3f} (sd {values['sd']:.3f})"
            )


if __name__ == "__main__":
    CliApp.run(ScoreCLI)
