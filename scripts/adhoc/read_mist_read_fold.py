import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig, load_config
from enveda_casmi.data.dataset import INTENSITIES, MZS
from enveda_casmi.data.spectra import mass_corrections
from enveda_casmi.mist.annotation import ADDUCTS as MIST_ADDUCTS
from enveda_casmi.mist.model import Mist
from enveda_casmi.modular.fingerprints import MoleculeSpectra, mist_fingerprints
from enveda_casmi.training.lightning import (
    LABELLED_SOURCE,
    ROLE_FLAGS,
    role_rows,
    role_table,
)
from enveda_casmi.training.runs import configure_process

PROTONATED = "[M+H]+"
SCOPES = ("all adducts", PROTONATED)
HEADLINE = "deciding"
SCORE_ROWS = 16384


class MistReadFoldCLI(CLISettings):
    model_config = describe(
        "MIST isomer read on the read fold's deciding slice (novel, non-Enamine, "
        "outside MassSpecGym training), CPU by default: for every such molecule with "
        "a build_mist_read_fold.py list, ranks the truth "
        "against its same-formula decoys by the cosine of each finetune_mist.py "
        "checkpoint's predicted fingerprint (annotated with the true formula, pooled "
        "over the molecule's read-fold spectra as the joint pipeline pools them; "
        "--merged checkpoints read one merged input per molecule and adduct), ties "
        "against the truth. Scopes: all test adducts and [M+H]+ alone. Reports isomer "
        "reciprocal rank on that slice. Writes molecules.parquet (per checkpoint, scope "
        "and molecule) "
        "and summary.json"
    )

    config: Path = Field(description="Experiment YAML file")
    checkpoints: tuple[Path, ...] = Field(
        description="Checkpoints of finetune_mist.py, named by their path"
    )
    output: Path = Field(description="Directory to write")
    lists: Path = Field(
        default=Path("outputs/experiments/mist-read-fold"),
        description="Folder of build_mist_read_fold.py",
    )
    device: str = Field(default="cpu", description="Torch device")
    batch: int = Field(default=128, description="MIST prediction batch")
    threads: int = Field(default=4, description="Torch CPU threads")

    def cli_cmd(self) -> None:
        run(self)


def read_config(config: ExperimentConfig) -> tuple[ExperimentConfig, pl.DataFrame]:
    roles = role_table(config).filter(pl.col("source") == LABELLED_SOURCE, "read")
    resolved = config.model_dump(mode="json")
    resolved["validation"] |= {"subset": HEADLINE, "molecules": roles.height}
    return ExperimentConfig.model_validate(resolved), roles


def read_inputs(config: ExperimentConfig, lists: Path) -> dict:
    config, roles = read_config(config)
    molecules = (
        pl.read_parquet(lists / "molecules.parquet")
        .filter(pl.col("decoys") > 0)
        .sort("structure")
    )
    _, validation, _ = role_rows(config)
    rows = (
        mass_corrections(validation)
        .with_columns(
            pl.col("structure").cast(pl.Int64),
            adduct=pl.col("adduct_id").replace_strict(
                dict(enumerate(ADDUCTS)), return_dtype=pl.String
            ),
        )
        .filter(pl.col("adduct").is_in(MIST_ADDUCTS))
        .join(molecules.select("structure"), on="structure")
        .sort("row")
    )
    molecules = molecules.join(rows.select("structure").unique(), on="structure")
    candidates = pl.read_parquet(lists / "candidates.parquet").with_row_index(
        "position"
    )
    candidates = candidates.join(molecules.select("structure"), on="structure").sort(
        "structure", "slot"
    )
    return {
        "config": config,
        "roles": roles,
        "molecules": molecules,
        "rows": rows,
        "candidates": candidates,
    }


def unit_spectra(inputs: dict) -> tuple[MoleculeSpectra, pl.DataFrame, list]:
    config, rows, molecules = inputs["config"], inputs["rows"], inputs["molecules"]
    units = (
        rows.group_by("structure", "adduct")
        .agg(spectra=pl.len())
        .sort("structure", "adduct")
        .with_row_index("unit")
    )
    owners = rows.join(
        units, on=["structure", "adduct"], how="left", maintain_order="left"
    )["unit"]
    index = rows["row"].to_numpy()
    mzs = np.load(config.spectra_dir / MZS, mmap_mode="r")[index]
    heights = np.load(config.spectra_dir / INTENSITIES, mmap_mode="r")[index]
    shifts = rows["peak_shift"].to_numpy()[:, None]
    spectra = MoleculeSpectra(
        owners=owners.to_numpy().astype(np.int64),
        mzs=mzs + shifts * (mzs > 0),
        heights=heights,
        counts=rows["count"].to_numpy().astype(np.int64),
        precursors=(rows["precursor_mz"] + rows["precursor_shift"])
        .to_numpy()
        .astype(np.float64),
        adducts=np.array([MIST_ADDUCTS.index(name) for name in rows["adduct"]]),
    )
    formulas = dict(
        zip(
            molecules["structure"].to_list(),
            molecules["formula"].to_list(),
            strict=True,
        )
    )
    lists = [
        SimpleNamespace(
            formulas=[np.asarray(formulas[structure], np.int16)], probabilities=[1.0]
        )
        for structure in units["structure"].to_list()
    ]
    return spectra, units, lists


def pooled(units: pl.DataFrame, predictions: np.ndarray, scope: str) -> tuple:
    chosen = units if scope != PROTONATED else units.filter(pl.col("adduct") == scope)
    structures, owners = np.unique(chosen["structure"].to_numpy(), return_inverse=True)
    weights = chosen["spectra"].to_numpy().astype(np.float32)
    found = np.zeros((len(structures), predictions.shape[1]), np.float32)
    np.add.at(found, owners, predictions[chosen["unit"].to_numpy()] * weights[:, None])
    return structures, found / np.bincount(owners, weights)[:, None]


def truth_ranks(
    candidates: pl.DataFrame,
    prints: np.ndarray,
    structures: np.ndarray,
    predictions: np.ndarray,
) -> pl.DataFrame:
    places = dict(zip(structures.tolist(), range(len(structures))))
    chosen = candidates.filter(pl.col("structure").is_in(structures.tolist()))
    owners = np.array([places[item] for item in chosen["structure"].to_list()])
    positions = chosen["position"].to_numpy()
    scores = np.empty(len(chosen), np.float32)
    norms = np.linalg.norm(predictions, axis=1)
    for start in range(0, len(chosen), SCORE_ROWS):
        part = slice(start, start + SCORE_ROWS)
        bits = np.unpackbits(prints[positions[part]], axis=1).astype(np.float32)
        dots = (bits * predictions[owners[part]]).sum(axis=1)
        scores[part] = dots / np.maximum(
            np.sqrt(bits.sum(axis=1)) * norms[owners[part]], 1e-9
        )
    scored = chosen.select("structure", "slot").with_columns(score=pl.Series(scores))
    truth = scored.filter(pl.col("slot") == 0).select("structure", truth="score")
    return (
        scored.filter(pl.col("slot") > 0)
        .join(truth, on="structure")
        .group_by("structure")
        .agg(
            candidates=pl.len(),
            rank=1 + (pl.col("score") >= pl.col("truth")).sum().cast(pl.Int64),
        )
        .with_columns(rr=1.0 / pl.col("rank"))
    )


def summary_of(results: pl.DataFrame) -> dict:
    found = {}
    for (checkpoint, scope), part in results.group_by(
        "checkpoint", "scope", maintain_order=True
    ):
        groups = {HEADLINE: pl.lit(True)}
        found.setdefault(checkpoint, {})[scope] = {
            name: {
                "molecules": (chosen := part.filter(mask)).height,
                "isomer_rr": chosen["rr"].mean(),
            }
            for name, mask in groups.items()
        }
    return found


def printed(summary: dict) -> None:
    names = list(summary)
    for scope in SCOPES:
        print(f"\nisomer RR, {scope}")
        print("| slice | n | " + " | ".join(names) + " |")
        first = summary[names[0]][scope]
        for group in first:
            values = [summary[name][scope][group]["isomer_rr"] for name in names]
            cells = " | ".join(
                "—" if value is None else f"{value:.3f}" for value in values
            )
            print(f"| {group} | {first[group]['molecules']} | {cells} |")


class IsomerRead:
    def __init__(self, config: ExperimentConfig, lists: Path):
        self.inputs = read_inputs(config, lists)
        self.prints = np.load(lists / "fingerprints.npy", mmap_mode="r")
        self.spectra, self.units, self.lists = unit_spectra(self.inputs)

    def tables(self, model: Mist, batch: int, device: torch.device) -> dict:
        predictions = mist_fingerprints(model, self.spectra, self.lists, batch, device)
        found = {}
        for scope in SCOPES:
            structures, molecule_predictions = pooled(self.units, predictions, scope)
            found[scope] = truth_ranks(
                self.inputs["candidates"], self.prints, structures, molecule_predictions
            )
        return found


def run(cli: MistReadFoldCLI) -> None:
    configure_process(cli.threads)
    device = torch.device(cli.device)
    cli.output.mkdir(parents=True, exist_ok=True)
    read = IsomerRead(load_config(cli.config), cli.lists)
    inputs = read.inputs
    flags = inputs["roles"].select(pl.col("structure").cast(pl.Int64), *ROLE_FLAGS)
    print(
        f"molecules {inputs['molecules'].height}, spectra {len(inputs['rows'])}, "
        f"molecule x adduct units {read.units.height}, candidates "
        f"{inputs['candidates'].height}",
        flush=True,
    )
    tables = []
    for path in tqdm(cli.checkpoints, desc="checkpoints"):
        model = Mist.load(path, device)
        for scope, table in read.tables(model, cli.batch, device).items():
            tables.append(
                table.with_columns(checkpoint=pl.lit(str(path)), scope=pl.lit(scope))
            )
        del model
    results = (
        pl.concat(tables)
        .join(flags, on="structure")
        .sort("checkpoint", "scope", "structure")
    )
    results.write_parquet(cli.output / "molecules.parquet")
    summary = summary_of(results)
    (cli.output / "summary.json").write_text(json.dumps(summary, indent=2))
    printed(summary)


if __name__ == "__main__":
    CliApp.run(MistReadFoldCLI)
