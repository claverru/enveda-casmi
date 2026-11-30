import json
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.store import (
    STRUCTURES,
    STRUCTURES_DIR,
    WORLDS,
    pack_directory,
)
from enveda_casmi.evaluation.metrics import SEPARATOR, metric_key

GUESSES = 25
LEADER = 0.90
FAST_BASE = Path(
    "outputs/kaggle/ranker-inference/held-full-e4/result-check/result/submission-base.csv"
)
STACK = {
    "np-replay": Path(
        "outputs/experiments/np-replay/np59-fusion/reciprocal-ranks.parquet"
    ),
    "timstof-heldout": Path(
        "outputs/experiments/np-replay/heldout/reciprocal-ranks.parquet"
    ),
}
SOLUTION = {
    "np-replay": Path("data/prepared/np-replay/solution.csv"),
    "timstof-heldout": Path("data/prepared/timstof-heldout/solution.csv"),
    "e180-replay": Path("data/prepared/e180-replay/solution.csv"),
}


class ReadCLI(CLISettings):
    model_config = describe(
        "External-truth read of ranker runs against the stack, per set (np-replay and "
        "timstof-heldout as class 2 by exclusion, e180-replay by pool class): the share "
        "of lists whose spectral leader scores at least .90 (always a decoy, the own "
        "structure being masked) and whether it shares the truth's formula (twin), then "
        "per run and class the reciprocal rank within 25 of the truth against the stack "
        "(sub 21's kernel replay, v4-blend, for np-replay and timstof-heldout; the fast "
        "base's pseudo-hidden output for e180-replay), with better / worse counts and the "
        "leader rows apart. Writes a JSON summary"
    )

    root: Path = Field(description="Folder holding one set directory per source")
    sources: tuple[str, ...] = Field(
        default=("np-replay", "timstof-heldout", "e180-replay"), description="Set names"
    )
    runs: tuple[Path, ...] = Field(
        description="Run directories with scores-<source>.parquet"
    )
    pack: str = Field(default="v4-preranker-100", description="Pack of the sets")
    output: Path = Field(description="JSON to write")

    def cli_cmd(self) -> None:
        run(self)


def formula(smiles: str | None) -> str | None:
    if not smiles:
        return None
    molecule = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(molecule) if molecule is not None else None


def reciprocal(scores: pl.DataFrame, worlds: dict[int, int]) -> pl.DataFrame:
    rows = []
    for (molecule, world), group in scores.group_by(
        ["molecule", "world"], maintain_order=True
    ):
        if worlds.get(molecule) != world:
            continue
        x = group["score"].to_numpy().astype(np.float64)
        t = group["truth"].to_numpy().astype(bool)
        if not t.any():
            rows.append({"molecule": molecule, "ranker": 0.0})
            continue
        ti = int(np.argmax(t))
        if not np.isfinite(x[ti]):
            rows.append({"molecule": molecule, "ranker": 0.0})
            continue
        rank = 1 + int(((x >= x[ti]) & ~t).sum())
        rows.append(
            {"molecule": molecule, "ranker": 1.0 / rank if rank <= GUESSES else 0.0}
        )
    return pl.DataFrame(rows, schema={"molecule": pl.Int32, "ranker": pl.Float64})


def stack_ranks(source: str, molecules: pl.DataFrame) -> pl.DataFrame:
    if source in STACK:
        return pl.read_parquet(STACK[source]).select("molecule_id", stack="v4-blend")
    truth = {
        name: metric_key(smiles)
        for name, smiles in pl.read_csv(SOLUTION[source]).iter_rows()
    }
    guesses = {
        name.removeprefix("e180_"): text
        for name, text in pl.read_csv(FAST_BASE).iter_rows()
        if name.startswith("e180_")
    }
    rows = []
    for name in molecules["molecule_id"].to_list():
        keys = [
            metric_key(item)
            for item in guesses.get(name, "").split(SEPARATOR)[:GUESSES]
            if item
        ]
        answer = truth[name]
        rows.append(
            {
                "molecule_id": name,
                "stack": 1.0 / (keys.index(answer) + 1) if answer in keys else 0.0,
            }
        )
    return pl.DataFrame(rows)


def run(cli: ReadCLI) -> None:
    RDLogger.DisableLog("rdApp.*")
    bundle = pl.read_parquet(STRUCTURES_DIR / STRUCTURES, columns=["smiles"])[
        "smiles"
    ].to_list()
    summary = {}
    for source in cli.sources:
        root = cli.root / source
        molecules = pl.read_parquet(root / "molecules.parquet").with_row_index(
            "molecule"
        )
        truth_formula = {
            name: formula(smiles)
            for name, smiles in pl.read_csv(SOLUTION[source]).iter_rows()
        }
        spectral = pl.read_parquet(
            pack_directory(root, cli.pack) / "spectral-class2.parquet"
        )
        leaders = spectral.select(
            "molecule_id",
            leader=pl.col("spectral_ids").list.first(),
            cosine=pl.col("spectral_scores").list.first(),
        )
        leaders = leaders.with_columns(
            twin=pl.Series(
                [
                    leader is not None
                    and formula(bundle[leader]) == truth_formula.get(name)
                    for name, leader in zip(
                        leaders["molecule_id"].to_list(),
                        leaders["leader"].to_list(),
                        strict=True,
                    )
                ],
                dtype=pl.Boolean,
            )
        )
        frame = molecules.join(leaders, on="molecule_id", how="left").with_columns(
            strong=pl.col("cosine").fill_null(0.0) >= LEADER
        )
        frame = frame.join(stack_ranks(source, molecules), on="molecule_id", how="left")
        worlds = dict(
            zip(
                frame["molecule"].cast(pl.Int32).to_list(),
                [WORLDS.index(name) for name in frame["class"].to_list()],
                strict=True,
            )
        )
        entry = {
            "molecules": frame.height,
            "leader_at_90": float(frame["strong"].mean()),
            "twin_leader_at_90": float(
                (frame["strong"] & frame["twin"].fill_null(False)).mean()
            ),
            "stack_mrr": float(frame["stack"].mean()),
            "runs": {},
        }
        for directory in cli.runs:
            path = directory / f"scores-{source}.parquet"
            if not path.exists():
                continue
            ranked = reciprocal(pl.read_parquet(path), worlds)
            table = (
                frame.with_columns(pl.col("molecule").cast(pl.Int32))
                .join(ranked, on="molecule", how="left")
                .with_columns(pl.col("ranker").fill_null(0.0))
            )
            parts = {}
            for label, mask in (
                ("all", pl.lit(True)),
                ("class 2", pl.col("class") == "class 2"),
                ("class 3", pl.col("class") == "class 3"),
                ("leader rows", pl.col("strong")),
                ("other rows", ~pl.col("strong")),
            ):
                part = table.filter(mask)
                if not part.height:
                    continue
                delta = (part["ranker"] - part["stack"]).to_numpy()
                parts[label] = {
                    "rows": part.height,
                    "ranker": float(part["ranker"].mean()),
                    "stack": float(part["stack"].mean()),
                    "points": float(100 * delta.mean()),
                    "better": int((delta > 0).sum()),
                    "worse": int((delta < 0).sum()),
                }
            entry["runs"][directory.name] = parts
        summary[source] = entry
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    cli.output.write_text(json.dumps(summary, indent=2))
    for source, entry in summary.items():
        print(
            f"{source}: {entry['molecules']} molecules, leader >= .90 {entry['leader_at_90']:.3f}, "
            f"twin leader >= .90 {entry['twin_leader_at_90']:.3f}, stack MRR {entry['stack_mrr']:.3f}"
        )
        for name, parts in entry["runs"].items():
            print(
                "  "
                + name
                + " | "
                + " | ".join(
                    f"{label} {item['ranker']:.3f} vs {item['stack']:.3f} ({item['points']:+.1f}, {item['better']}/{item['worse']}, n {item['rows']})"
                    for label, item in parts.items()
                )
            )


if __name__ == "__main__":
    CliApp.run(ReadCLI)
