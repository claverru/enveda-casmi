import multiprocessing
import pathlib
from enum import StrEnum
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from rdkit import Chem, RDLogger
from tqdm import tqdm

MAX_PEAKS = 100
MAX_ATOMS = 100
RAW_PEAKS = 400
FLOOR = 1e-3
DECIMALS = 4
CHUNK = 32
STATE = {}
FAILURES = (ValueError, RuntimeError, KeyError, IndexError, AssertionError)

RDLogger.DisableLog("rdApp.*")


class Model(StrEnum):
    glacier = "glacier"
    iceberg = "iceberg"


class PredictCLI(BaseSettings):
    model_config = SettingsConfigDict(
        cli_parse_args=True,
        cli_kebab_case=True,
        cli_enforce_required=True,
        cli_implicit_flags=True,
        json_schema_extra={
            "description": "Predicts MS/MS spectra with GLACIER or ICEBERG (ms-pred, "
            "MassSpecGym weights) for a table of structures, in the isolated "
            "environment of outputs/experiments/forward-models (not the project "
            "one). Input: a parquet with smiles, adduct and energy columns (energy "
            "in the units of MassSpecGym's collision_energy). Output: mzs.npy and "
            "intensities.npy in the prepared-spectra layout (rows x 100, float32, "
            "intensity descending, base peak 1, zero padded) and rows.parquet (the "
            "input plus count; 0 marks an unsupported adduct or a failed structure). "
            "Peaks of equal m/z are summed. CPU: one single-thread process per "
            "worker; cuda: one process, workers featurize for GLACIER"
        },
    )

    model: Model = Field(description="Forward model")
    checkpoint: Path = Field(
        description="GLACIER best.ckpt, or the ICEBERG folder with gen/ and inten_contr/"
    )
    input: Path = Field(description="Parquet with smiles, adduct, energy")
    output: Path = Field(description="Directory to write")
    instrument: str = Field(default="Orbitrap", description="Orbitrap or QTOF")
    device: str = Field(default="cpu", description="cpu or cuda")
    workers: int = Field(default=8, description="Processes (cpu) or loader workers")
    batch: int = Field(default=16, description="Spectra per forward pass")

    def cli_cmd(self) -> None:
        run(self)


def load(cli: PredictCLI):
    torch.serialization.add_safe_globals([pathlib.PosixPath])
    if cli.model == Model.glacier:
        from ms_pred.glacier import dataset, joint_model

        model = joint_model.JointModel.load_from_checkpoint(
            cli.checkpoint, map_location="cpu"
        )
        processor = dataset.TreeProcessor(
            pe_embed_k=model.pe_embed_k,
            root_encode="graphormer",
            embed_elem_group=model.embed_elem_group,
            multi_hop_max_dist=model.multi_hop_max_dist,
        )
    else:
        from ms_pred.iceberg import joint_model

        model = joint_model.JointModel.from_checkpoints(
            cli.checkpoint / "gen" / "best.ckpt",
            cli.checkpoint / "inten_contr" / "best.ckpt",
        )
        processor = None
    model.eval()
    model.freeze()
    return model.to(cli.device), processor


def supported_adducts(cli: PredictCLI) -> set[str]:
    path = (
        cli.checkpoint
        if cli.model == Model.glacier
        else cli.checkpoint / "inten_contr" / "best.ckpt"
    )
    state = torch.load(path, map_location="cpu", weights_only=False)
    return set(state["training_metadata"]["supported_adducts"])


def canonical(smiles: str) -> str | None:
    from ms_pred import common

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() > MAX_ATOMS:
        return None
    if len(Chem.GetMolFrags(molecule)) > 1 or any(
        atom.GetSymbol() not in common.VALID_ELEMENTS for atom in molecule.GetAtoms()
    ):
        return None
    return Chem.MolToSmiles(Chem.RemoveHs(molecule))


def packed(
    masses: np.ndarray, intensities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mzs = np.zeros(MAX_PEAKS, dtype=np.float32)
    heights = np.zeros(MAX_PEAKS, dtype=np.float32)
    keys, inverse = np.unique(np.round(masses, DECIMALS), return_inverse=True)
    summed = np.bincount(inverse, weights=np.clip(intensities, 0, None))
    if not len(keys) or summed.max() <= 0:
        return mzs, heights
    summed = summed / summed.max()
    order = np.argsort(-summed)[:MAX_PEAKS]
    order = order[summed[order] >= FLOOR]
    mzs[: len(order)] = keys[order]
    heights[: len(order)] = summed[order]
    return mzs, heights


def glacier_spectra(entries: list[tuple], loader_workers: int) -> list[tuple]:
    from ms_pred.glacier import predict_smis_joint as upstream

    cli, model, processor = STATE["cli"], STATE["model"], STATE["processor"]
    upstream._lazy_imports()
    data = upstream.GraphormerFeatDataset(
        [
            (smiles, str(index), energy, adduct, cli.instrument, "")
            for index, smiles, adduct, energy in entries
        ],
        tree_processor=processor,
    )
    options = (
        {"num_workers": loader_workers, "multiprocessing_context": "fork"}
        if loader_workers
        else {}
    )
    loader = torch.utils.data.DataLoader(
        data,
        batch_size=cli.batch,
        collate_fn=upstream.collate_predict,
        shuffle=False,
        **options,
    )
    found = []
    progress = tqdm(loader, desc="glacier") if loader_workers else loader
    with torch.inference_mode():
        for batch in progress:
            batch = upstream._batch_to_device(batch, cli.device)
            result = model.predict_inten_frag_batch_sparse(batch, RAW_PEAKS)
            for position, name in enumerate(batch["pred_names"]):
                count = int(result["counts"][position])
                found.append(
                    (
                        int(name),
                        *packed(
                            result["masses"][position, :count],
                            result["intens"][position, :count],
                        ),
                    )
                )
    return found


def iceberg_spectra(entries: list[tuple]) -> list[tuple]:
    from ms_pred import common

    cli, model = STATE["cli"], STATE["model"]
    found = []
    for start in range(0, len(entries), cli.batch):
        part = entries[start : start + cli.batch]
        indices, smiles, adducts, energies = zip(*part)
        output = model.predict_mol(
            list(smiles),
            collision_eng=list(energies),
            precursor_mz=[
                common.mass_from_smi(text) + common.ion2mass[adduct]
                for text, adduct in zip(smiles, adducts)
            ],
            adduct=list(adducts),
            threshold=0.0,
            device=cli.device,
            max_nodes=100,
            instrument=[cli.instrument] * len(part),
            canonical_root_smi=True,
        )
        for index, spectrum in zip(indices, output["spec"]):
            spectrum = spectrum.cpu().numpy()
            found.append((index, *packed(spectrum[:, 0], spectrum[:, 1])))
    return found


def spectra(entries: list[tuple], loader_workers: int = 0) -> list[tuple]:
    if STATE["cli"].model == Model.glacier:
        return glacier_spectra(entries, loader_workers)
    return iceberg_spectra(entries)


def attempted(entries: list[tuple]) -> list[tuple] | None:
    try:
        return spectra(entries)
    except FAILURES:
        return None


def chunk_spectra(entries: list[tuple]) -> list[tuple]:
    if "model" not in STATE:
        torch.set_num_threads(1)
        STATE["model"], STATE["processor"] = load(STATE["cli"])
    found = attempted(entries)
    if found is not None:
        return found
    return [item for entry in entries for item in attempted([entry]) or []]


def run(cli: PredictCLI) -> None:
    STATE["cli"] = cli
    rows = pl.read_parquet(cli.input)
    known = supported_adducts(cli)
    texts = {text: canonical(text) for text in rows["smiles"].unique().to_list()}
    entries = [
        (index, texts[smiles], adduct, float(energy))
        for index, (smiles, adduct, energy) in enumerate(
            zip(rows["smiles"], rows["adduct"], rows["energy"])
        )
        if texts[smiles] is not None and adduct in known
    ]
    sizes = {text: Chem.MolFromSmiles(text).GetNumAtoms() for _, text, _, _ in entries}
    entries.sort(key=lambda entry: (sizes[entry[1]], entry[1], entry[2], entry[3]))
    mzs = np.zeros((rows.height, MAX_PEAKS), dtype=np.float32)
    intensities = np.zeros((rows.height, MAX_PEAKS), dtype=np.float32)
    print(
        f"rows {rows.height}, to predict {len(entries)}, supported adducts "
        f"{sorted(known)}",
        flush=True,
    )
    if cli.device == "cpu":
        chunks = [
            entries[start : start + CHUNK] for start in range(0, len(entries), CHUNK)
        ]
        with multiprocessing.get_context("fork").Pool(cli.workers) as workers:
            results = (
                item
                for part in tqdm(
                    workers.imap_unordered(chunk_spectra, chunks),
                    total=len(chunks),
                    desc=cli.model.value,
                )
                for item in part
            )
            for index, masses, heights in results:
                mzs[index], intensities[index] = masses, heights
    else:
        STATE["model"], STATE["processor"] = load(cli)
        for index, masses, heights in spectra(entries, cli.workers):
            mzs[index], intensities[index] = masses, heights
    cli.output.mkdir(parents=True, exist_ok=True)
    np.save(cli.output / "mzs.npy", mzs)
    np.save(cli.output / "intensities.npy", intensities)
    counts = (intensities > 0).sum(axis=1).astype(np.int16)
    rows.with_columns(pl.Series("count", counts)).write_parquet(
        cli.output / "rows.parquet"
    )
    print(
        f"predicted {int((counts > 0).sum())} of {rows.height}, mean peaks "
        f"{counts[counts > 0].mean():.1f}",
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(PredictCLI)
