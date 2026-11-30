import pickle
import time
from enum import StrEnum
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

INSTRUMENTS = ("Orbitrap", "QTOF")
MS_PRED_NAMES = {"[M+CH2O2-H]-": "[M+CHO2]-", "[M-2H2O+H]+": "[M+H-2H2O]+"}
DECIMALS = 4


class Engine(StrEnum):
    reference = "reference"
    port = "port"
    compare = "compare"
    spectra = "spectra"


class CompareCLI(CLISettings):
    model_config = describe(
        "Checks the plain-torch ICEBERG port (enveda_casmi.iceberg) against ms-pred "
        "with real DGL. reference (isolated environment of "
        "outputs/experiments/forward-models): draws --molecules --adduct structures of "
        "--input, canonicalizes them, and writes ms-pred's raw fragments, masses and "
        "intensities at --energies, half Orbitrap and half QTOF, to "
        "--output/raw.pkl with rows.parquet; port (either environment): the same "
        "rows of --rows with the port and --weights; compare: fragment sets, masses "
        "and intensities of --output against --against, and the cosine of the "
        "packed spectra (--device cuda checks the GPU path); spectra (project environment): the [M+H]+ rows of --input "
        "(smiles, adduct, energy) through predict_spectra for --adduct, Orbitrap, written as "
        "predict_forward_spectra.py does (mzs.npy, intensities.npy, rows.parquet "
        "with count) for probe_forward_model_isomers.py. Size-sorted batches of "
        "--batch, CPU"
    )

    engine: Engine = Field(description="reference, port or compare")
    output: Path = Field(description="Directory to write (compare: the port folder)")
    input: Path | None = Field(default=None, description="Parquet with smiles, adduct")
    molecules: int = Field(default=60, description="Structures drawn (reference)")
    seed: int = Field(default=0, description="Draw seed (reference)")
    rows: Path | None = Field(default=None, description="Reference folder (port)")
    weights: Path | None = Field(default=None, description="iceberg.pt (port)")
    checkpoint: Path | None = Field(
        default=None,
        description="ICEBERG folder with gen/ and inten_contr/ (reference)",
    )
    against: Path | None = Field(default=None, description="Reference folder (compare)")
    batch: int = Field(default=8, description="Structures per forward pass")
    threads: int = Field(default=4, description="Torch CPU threads")
    device: str = Field(default="cpu", description="Torch device of the port")
    adduct: str = Field(
        default="[M+H]+", description="Adduct (project name; ms-pred's in reference)"
    )
    energies: tuple[float, ...] = Field(
        default=(20.0, 40.0), description="Collision energies in eV (reference)"
    )

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        {
            "reference": reference,
            "port": port,
            "compare": compare,
            "spectra": spectra,
        }[self.engine](self)


def spectra(cli: CompareCLI) -> None:
    from enveda_casmi.glacier.features import canonical_smiles
    from enveda_casmi.iceberg.model import Iceberg, predict_spectra

    model = Iceberg.load(cli.weights, torch.device("cpu"))
    rows = pl.read_parquet(cli.input)
    texts = {text: canonical_smiles(text) for text in rows["smiles"].unique().to_list()}
    chosen = [
        index
        for index, (text, adduct) in enumerate(zip(rows["smiles"], rows["adduct"]))
        if adduct == cli.adduct and texts[text] is not None
    ]
    started = time.perf_counter()
    found = predict_spectra(
        model,
        [texts[rows["smiles"][index]] for index in chosen],
        [rows["energy"][index] for index in chosen],
        [cli.adduct] * len(chosen),
        ["Orbitrap"] * len(chosen),
        cli.batch,
        progress=True,
    )
    print(f"spectra {len(chosen)} in {time.perf_counter() - started:.1f} s")
    mzs = np.zeros((rows.height, 100), dtype=np.float32)
    heights = np.zeros((rows.height, 100), dtype=np.float32)
    mzs[chosen], heights[chosen] = found
    cli.output.mkdir(parents=True, exist_ok=True)
    np.save(cli.output / "mzs.npy", mzs)
    np.save(cli.output / "intensities.npy", heights)
    rows.with_columns(
        pl.Series("count", (heights > 0).sum(axis=1).astype(np.int16))
    ).write_parquet(cli.output / "rows.parquet")


def batches(rows: pl.DataFrame, size: int) -> list[list[int]]:
    order = sorted(range(rows.height), key=lambda index: (rows["atoms"][index], index))
    return [order[start : start + size] for start in range(0, len(order), size)]


def reference(cli: CompareCLI) -> None:
    import pathlib

    from ms_pred import common
    from ms_pred.iceberg import joint_model
    from rdkit import Chem

    torch.serialization.add_safe_globals([pathlib.PosixPath])
    model = joint_model.JointModel.from_checkpoints(
        cli.checkpoint / "gen" / "best.ckpt",
        cli.checkpoint / "inten_contr" / "best.ckpt",
    )
    model.eval()
    texts = (
        pl.read_parquet(cli.input)
        .filter(pl.col("adduct") == cli.adduct)["smiles"]
        .unique()
        .sort()
        .sample(cli.molecules, seed=cli.seed)
        .to_list()
    )
    name = MS_PRED_NAMES.get(cli.adduct, cli.adduct)
    canonical = [
        Chem.MolToSmiles(Chem.RemoveHs(Chem.MolFromSmiles(text))) for text in texts
    ]
    rows = pl.DataFrame(
        [
            {
                "smiles": text,
                "energy": energy,
                "instrument": INSTRUMENTS[index * 2 >= len(canonical)],
                "atoms": Chem.MolFromSmiles(text).GetNumAtoms(),
            }
            for index, text in enumerate(canonical)
            for energy in cli.energies
        ]
    )
    found = [None] * rows.height
    started = time.perf_counter()
    for part in batches(rows, cli.batch):
        smiles = [rows["smiles"][index] for index in part]
        output = model.predict_mol(
            smiles,
            collision_eng=[rows["energy"][index] for index in part],
            precursor_mz=[
                common.mass_from_smi(text) + common.ion2mass[name] for text in smiles
            ],
            adduct=[name] * len(part),
            threshold=0.0,
            device="cpu",
            max_nodes=100,
            instrument=[rows["instrument"][index] for index in part],
            canonical_root_smi=True,
        )
        for index, spectrum, frags in zip(part, output["spec"], output["frag"]):
            spectrum = spectrum.numpy()
            found[index] = (
                spectrum[:, 0],
                spectrum[:, 1],
                frags[::26, : rows["atoms"][index]].numpy(),
            )
    print(f"reference {time.perf_counter() - started:.1f} s, {rows.height} spectra")
    cli.output.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(cli.output / "rows.parquet")
    (cli.output / "raw.pkl").write_bytes(pickle.dumps(found))


def port(cli: CompareCLI) -> None:
    from enveda_casmi.iceberg.model import Iceberg, root_graph

    device = torch.device(cli.device)
    model = Iceberg.load(cli.weights, device)
    rows = pl.read_parquet(cli.rows / "rows.parquet")
    graphs = {text: root_graph(text) for text in rows["smiles"].unique().to_list()}
    found = [None] * rows.height
    started = time.perf_counter()
    for part in batches(rows, cli.batch):
        items = [graphs[rows["smiles"][index]] for index in part]
        energies = [rows["energy"][index] for index in part]
        instruments = [rows["instrument"][index] for index in part]
        spectra = model.predict(items, energies, [cli.adduct] * len(part), instruments)
        with torch.inference_mode():
            frags = fragment_masks(model, items, energies, instruments, device, cli.adduct)
        for index, (masses, values), mask in zip(part, spectra, frags):
            found[index] = (masses, values, mask)
    print(f"port {time.perf_counter() - started:.1f} s (with a second fragment pass)")
    cli.output.mkdir(parents=True, exist_ok=True)
    (cli.output / "raw.pkl").write_bytes(pickle.dumps(found))


def fragment_masks(
    model, items, energies, instruments, device, adduct
) -> list[np.ndarray]:
    from enveda_casmi.iceberg.graphs import batched
    from enveda_casmi.iceberg.model import ADDUCTS
    from enveda_casmi.iceberg.model import INSTRUMENTS as CODES

    roots = batched([graph for graph, _ in items]).to(device)
    formulas = torch.tensor(
        np.array([formula for _, formula in items]),
        dtype=torch.float32,
        device=device,
    )
    conditions = model.gen.conditions(
        torch.tensor([ADDUCTS[adduct]] * len(items), device=device),
        torch.tensor(energies, dtype=torch.float32, device=device),
        torch.tensor([CODES[name] for name in instruments], device=device),
    )
    found = model.gen.fragments(roots, formulas, conditions)
    return [
        found["frags"][row, :count, : len(items[row][0].h)].cpu().numpy()
        for row, count in enumerate(found["nfrags"].tolist())
    ]


def similarities(left: tuple, right: tuple) -> tuple[float, float]:
    from enveda_casmi.glacier.model import packed
    from enveda_casmi.inference.forward_rerank import match_statistics

    a, b = packed(left[0], left[1]), packed(right[0], right[1])
    a, b = (
        (spectrum[0][spectrum[1] > 0] for spectrum in (a, b)),
        (spectrum[1][spectrum[1] > 0] for spectrum in (a, b)),
    )
    (query_mzs, mzs), (query_heights, heights) = a, b
    order = np.argsort(query_mzs)
    found = match_statistics(
        query_mzs[order].astype(np.float64),
        query_heights[order].astype(np.float64),
        mzs.astype(np.float64),
        heights.astype(np.float64),
    )
    return found[0], found[1]


def compare(cli: CompareCLI) -> None:
    mine = pickle.loads((cli.output / "raw.pkl").read_bytes())
    theirs = pickle.loads((cli.against / "raw.pkl").read_bytes())
    same_frags, mass_gap, value_gap, scores = 0, 0.0, 0.0, []
    for left, right in zip(mine, theirs, strict=True):
        scores.append(similarities(left, right))
        if left[2].shape == right[2].shape and np.array_equal(left[2], right[2]):
            same_frags += 1
            mass_gap = max(mass_gap, float(np.abs(left[0] - right[0]).max()))
            value_gap = max(value_gap, float(np.abs(left[1] - right[1]).max()))
    scores = np.array(scores)
    print(
        f"spectra {len(mine)}, identical fragment sets in identical order {same_frags}, "
        f"on those: largest m/z difference {mass_gap:.2e}, largest intensity "
        f"difference {value_gap:.2e}; packed spectra, 0.01 Da: entropy similarity "
        f"mean {scores[:, 0].mean():.4f}, 1st percentile "
        f"{np.percentile(scores[:, 0], 1):.4f}, minimum {scores[:, 0].min():.4f}; "
        f"cosine mean {scores[:, 1].mean():.4f}, minimum {scores[:, 1].min():.4f}"
    )


if __name__ == "__main__":
    CliApp.run(CompareCLI)
