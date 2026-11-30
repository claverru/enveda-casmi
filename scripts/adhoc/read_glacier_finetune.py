import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.spectra import mass_corrections
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.training import load_finetuned, predict_conditioned

sys.path.insert(0, str(Path(__file__).parent))
from probe_forward_model_isomers import (
    NOVEL,
    merged,
    reciprocal_rank,
    similarities,
)

from enveda_casmi.training.lightning import role_rows

READ_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+Na]+")
ENVEDA_ADDUCTS = ("[M+H]+", "[M-H]-")
MIN_PEAKS = 5


class ReadCLI(CLISettings):
    model_config = describe(
        "Reads a GLACIER fine-tune checkpoint (or the released weights when "
        "--checkpoint is omitted, the step-0 baseline) through the project port, CPU "
        "or GPU: (a) the truth's isomer reciprocal rank by entropy similarity on "
        "validation-300 molecules not in MassSpecGym training, per adduct ([M+H]+, "
        "[M-H]-, [M+Na]+; the fold-0 validation spectra of the 300 molecules), "
        "beside the encoder's fingerprint_rr on the same molecules; candidates "
        "predicted at the --energies grid and the spectrum's nearest grid energy "
        "(grid merged when the energy is missing); (b) the truth's predicted-against-"
        "real entropy similarity and cosine on held-out enveda-180 spectra (one per "
        "structure, own energy, QTOF) of the probe-isomer-negatives-20k molecules, "
        "[M+H]+ and [M-H]-. Prints the bars and the 30-minute kill test of "
        "forward-model-bets.md, with deltas against --reference. Writes summary.json "
        "and molecules.parquet"
    )

    config: Path = Field(description="Experiment YAML file")
    released: Path = Field(description="Released GLACIER best.ckpt")
    checkpoint: Path | None = Field(
        default=None, description="Fine-tune checkpoint; released weights when omitted"
    )
    data: Path = Field(description="validation-300 folder of the forward-model probe")
    massspecgym: Path = Field(description="MassSpecGym labels.parquet")
    held_out: Path = Field(
        description="molecules.parquet of probe-isomer-negatives-20k (library column)"
    )
    output: Path = Field(description="Directory to write")
    reference: Path | None = Field(
        default=None, description="summary.json of the step-0 read, for deltas"
    )
    energies: tuple[float, ...] = Field(
        default=(20.0, 40.0), description="Grid energies for the candidates"
    )
    instrument: str = Field(
        default="Orbitrap", description="Instrument input for validation candidates"
    )
    enveda_spectra: int = Field(
        default=500, description="Held-out enveda-180 spectra per polarity"
    )
    device: str = Field(default="cpu", description="cpu or cuda")
    batch: int = Field(default=32, description="Prediction batch")
    threads: int = Field(default=4, description="Torch CPU threads")
    seed: int = Field(default=0, description="Sampling seed of the enveda-180 slice")

    def cli_cmd(self) -> None:
        run(self)


def membership(molecules: pl.DataFrame, path: Path) -> pl.DataFrame:
    folds = (
        pl.read_parquet(path)
        .with_columns(key=pl.col("inchikey").str.slice(0, 14))
        .group_by("key")
        .agg(train=(pl.col("fold") == "train").any())
    )
    found = (
        molecules.select(
            "structure",
            key=pl.concat_list("raw_keys", pl.col("metric_key")).list.unique(),
        )
        .explode("key")
        .join(folds, on="key")
        .group_by("structure")
        .agg(pl.col("train").any())
    )
    return molecules.join(found, on="structure", how="left").with_columns(
        pl.col("train").fill_null(False)
    )


def peaks_of(rows: pl.DataFrame, spectra: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = mass_corrections(rows)
    positions = rows["row"].to_numpy()
    order = np.argsort(positions)
    mzs = np.empty((len(positions), 100), dtype=np.float32)
    heights = np.empty_like(mzs)
    mzs[order] = np.load(spectra / "mzs.npy", mmap_mode="r")[positions[order]]
    heights[order] = np.load(spectra / "intensities.npy", mmap_mode="r")[
        positions[order]
    ]
    return mzs + rows["peak_shift"].to_numpy()[:, None], heights


def real_peaks(mzs: np.ndarray, heights: np.ndarray, count: int):
    order = np.argsort(mzs[:count])
    return mzs[:count][order], heights[:count][order]


def isomer_read(
    cli, config, predict, adducts=READ_ADDUCTS
) -> tuple[pl.DataFrame, dict]:
    molecules = membership(
        pl.read_parquet(cli.data / "molecules.parquet"), cli.massspecgym
    ).filter(~pl.col("train"))
    _, validation, _ = role_rows(
        load_config(cli.config, overrides={"validation": {"molecules": 20000}})
    )
    spectra = (
        validation.with_columns(
            pl.col("structure").cast(pl.Int64),
            adduct=pl.col("adduct_id").replace_strict(
                dict(enumerate(ADDUCTS)), return_dtype=pl.String
            ),
        )
        .filter(pl.col("adduct").is_in(adducts))
        .join(molecules.select("structure"), on="structure")
        .sort("row")
    )
    mzs, heights = peaks_of(spectra, config.spectra_dir)
    spectra = spectra.with_row_index("peaks")
    candidates = (
        pl.read_parquet(cli.data / "candidates.parquet")
        .join(molecules.select("structure"), on="structure")
        .sort("structure", "slot")
    )
    texts = {text: canonical_smiles(text) for text in candidates["smiles"].unique()}
    candidates = candidates.with_columns(
        canonical=pl.col("smiles").replace_strict(texts, return_dtype=pl.String)
    )
    grid = np.array(sorted(cli.energies))
    records = []
    for adduct in adducts:
        queries = spectra.filter(pl.col("adduct") == adduct)
        chosen = candidates.join(
            queries.select("structure").unique(), on="structure"
        ).filter(pl.col("canonical").is_not_null())
        jobs = sorted(set(chosen["canonical"].to_list()))
        smiles = [text for text in jobs for _ in grid]
        energies = [float(energy) for _ in jobs for energy in grid]
        predicted_mzs, predicted_heights = predict(
            smiles,
            energies,
            [adduct] * len(smiles),
            [cli.instrument] * len(smiles),
            f"predict {adduct}",
        )
        lookup = {
            (text, energy): index
            for index, (text, energy) in enumerate(zip(smiles, energies, strict=True))
        }
        by_structure = dict(queries.group_by("structure", maintain_order=True))
        for (structure,), group in chosen.group_by("structure", maintain_order=True):
            group = group.sort("slot")
            if group["slot"][0] != 0 or group.height < 2:
                continue
            names = group["canonical"].to_list()
            per_energy = [
                [
                    merged(
                        predicted_mzs[lookup[(text, float(energy))]],
                        predicted_heights[lookup[(text, float(energy))]],
                    )
                    for energy in grid
                ]
                for text in names
            ]
            pooled = [
                merged(
                    np.concatenate([item[0] for item in items]),
                    np.concatenate([item[1] for item in items]),
                )
                for items in per_energy
            ]
            rows = by_structure[(structure,)]
            totals = np.zeros(len(names))
            for index, energy, count in zip(
                rows["peaks"], rows["energy"], rows["count"], strict=True
            ):
                real = real_peaks(mzs[index], heights[index], int(count))
                nearest = int(np.abs(grid - energy).argmin()) if energy > 0 else None
                for position in range(len(names)):
                    prediction = (
                        pooled[position]
                        if nearest is None
                        else per_energy[position][nearest]
                    )
                    totals[position] += similarities(*real, *prediction)[0]
            totals /= rows.height
            records.append(
                {
                    "structure": structure,
                    "adduct": adduct,
                    "spectra": rows.height,
                    "candidates": len(names) - 1,
                    "glacier_rr": reciprocal_rank(totals),
                    "truth": float(totals[0]),
                    "others": float(totals[1:].mean()),
                    "scores": totals.tolist(),
                }
            )
    results = pl.DataFrame(records).join(
        molecules.select("structure", "nearest", "fingerprint_rr"), on="structure"
    )
    summary = {}
    for adduct in adducts:
        for label, mask in (
            ("not in MassSpecGym train", pl.lit(True)),
            ("not in MassSpecGym train, novel", pl.col("nearest") < NOVEL),
        ):
            part = results.filter(pl.col("adduct") == adduct, mask)
            summary[f"{adduct} {label}"] = {
                "molecules": part.height,
                "fingerprint_rr": part["fingerprint_rr"].mean(),
                "glacier_rr": part["glacier_rr"].mean(),
                "truth": part["truth"].mean(),
                "others": part["others"].mean(),
            }
    return results, summary


def enveda_read(cli, config, predict, adducts=ENVEDA_ADDUCTS) -> dict:
    held = (
        pl.read_parquet(cli.held_out)
        .filter(pl.col("library") == "enveda-180")
        .select(pl.col("structure").cast(pl.Int64))
    )
    labels = pl.read_parquet(config.structures_dir / "labels.parquet").with_columns(
        pl.col("structure").cast(pl.Int64)
    )
    rows = (
        pl.read_parquet(
            config.spectra_dir / "spectra.parquet",
            columns=[
                "row",
                "count",
                "normalized_smiles",
                "ingest_lib",
                "energy",
                "adduct_id",
            ],
        )
        .filter(
            pl.col("ingest_lib") == "enveda-180",
            pl.col("count") >= MIN_PEAKS,
            pl.col("adduct_id").is_in([ADDUCTS.index(name) for name in adducts]),
        )
        .join(labels, on="normalized_smiles")
        .join(held, on="structure")
        .with_columns(
            adduct=pl.col("adduct_id").replace_strict(
                dict(enumerate(ADDUCTS)), return_dtype=pl.String
            )
        )
        .filter(pl.col("adduct").is_in(adducts))
    )
    structures = pl.read_parquet(
        config.structures_dir / "structures.parquet", columns=["structure", "smiles"]
    ).with_columns(pl.col("structure").cast(pl.Int64))
    summary = {}
    for adduct in adducts:
        sample = (
            rows.filter(pl.col("adduct") == adduct)
            .sort("row")
            .group_by("structure", maintain_order=True)
            .agg(pl.all().sample(1, seed=cli.seed).first())
            .sort("structure")
        )
        sample = sample.sample(min(cli.enveda_spectra, sample.height), seed=cli.seed)
        sample = (
            sample.join(structures, on="structure")
            .with_columns(
                canonical=pl.col("smiles").map_elements(
                    canonical_smiles, return_dtype=pl.String
                )
            )
            .filter(pl.col("canonical").is_not_null())
        )
        mzs, heights = peaks_of(sample, config.spectra_dir)
        predicted_mzs, predicted_heights = predict(
            sample["canonical"].to_list(),
            sample["energy"].to_list(),
            [adduct] * sample.height,
            ["QTOF"] * sample.height,
            f"enveda-180 {adduct}",
        )
        scores = np.array(
            [
                similarities(
                    *real_peaks(mzs[index], heights[index], int(count)),
                    *merged(predicted_mzs[index], predicted_heights[index]),
                )
                for index, count in enumerate(sample["count"].to_list())
            ]
        )
        summary[f"enveda-180 {adduct}"] = {
            "spectra": sample.height,
            "entropy": float(scores[:, 0].mean()),
            "cosine": float(scores[:, 1].mean()),
        }
    return summary


def value(summary: dict, key: str, field: str) -> float:
    found = summary.get(key, {}).get(field)
    return float("nan") if found is None else float(found)


def verdicts(summary: dict, reference: dict | None) -> list[str]:
    lines = []
    protonated = value(summary, "[M+H]+ not in MassSpecGym train", "glacier_rr")
    novel = value(summary, "[M+H]+ not in MassSpecGym train, novel", "glacier_rr")
    lines.append(
        f"[M+H]+ isomer RR not in MSG train {protonated:.3f}: released .651, go >= .68, "
        f"stop < .64, kill test not below .63"
    )
    lines.append(f"same, novel {novel:.3f}: released .610, go >= .64, stop < .59")
    for adduct, rule in (
        ("[M-H]-", "go >= fingerprint + .05, stop below fingerprint"),
        ("[M+Na]+", "go at or above fingerprint, else sodium stays off"),
    ):
        key = f"{adduct} not in MassSpecGym train"
        lines.append(
            f"{adduct} isomer RR {value(summary, key, 'glacier_rr'):.3f} "
            f"against fingerprint {value(summary, key, 'fingerprint_rr'):.3f} "
            f"({summary[key]['molecules']} molecules): {rule}"
        )
    for adduct, rule in (
        ("[M+H]+", "go step 0 + .05, stop not above step 0, kill test >= step 0 + .03"),
        ("[M-H]-", "go >= .40, kill test above .25 and rising"),
    ):
        key = f"enveda-180 {adduct}"
        now = value(summary, key, "entropy")
        before = value(reference, key, "entropy") if reference else None
        delta = (
            f", step 0 {before:.3f}, delta {now - before:+.3f}"
            if before is not None
            else ""
        )
        lines.append(f"enveda-180 {adduct} truth entropy {now:.3f}{delta}: {rule}")
    return lines


def run(cli: ReadCLI) -> None:
    torch.set_num_threads(cli.threads)
    device = torch.device(cli.device)
    config = load_config(cli.config)
    model = load_finetuned(cli.checkpoint, cli.released, device)
    cli.output.mkdir(parents=True, exist_ok=True)

    def predict(smiles, energies, adducts, instruments, desc):
        return predict_conditioned(
            model,
            smiles,
            energies,
            adducts,
            instruments,
            cli.batch,
            device,
            lambda items: tqdm(items, desc=desc),
        )

    results, summary = isomer_read(cli, config, predict)
    results.write_parquet(cli.output / "molecules.parquet")
    summary |= enveda_read(cli, config, predict)
    reference = json.loads(cli.reference.read_text()) if cli.reference else None
    (cli.output / "summary.json").write_text(json.dumps(summary, indent=2))
    table = pl.DataFrame(
        [
            {
                "read": key,
                **{
                    name: None if item is None else float(item)
                    for name, item in values.items()
                },
            }
            for key, values in summary.items()
        ],
        strict=False,
    )
    print(f"checkpoint {cli.checkpoint or 'released'}")
    with pl.Config(tbl_rows=20, tbl_cols=10, tbl_width_chars=200, float_precision=3):
        print(table)
    for line in verdicts(summary, reference):
        print(line)


if __name__ == "__main__":
    CliApp.run(ReadCLI)
