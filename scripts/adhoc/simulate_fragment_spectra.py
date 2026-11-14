import json
import multiprocessing
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem
from tqdm import tqdm

from enveda_casmi.chemistry import (
    ADDUCTS,
    MULTIPLES,
    SHIFTS,
    TEST_ADDUCT_IDS,
    molecule_from_graph,
)
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import INTENSITIES, MZS, STRUCTURES
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.fragments import (
    HYDROGEN,
    ION_SHIFTS,
    POLARITIES,
    PROTON,
    TOLERANCE_DA,
    TOLERANCE_PPM,
    fragment_bits,
    fragment_table,
    inside_bits,
)
from enveda_casmi.inference.fragments import (
    SHIFTS as HYDROGEN_SHIFTS,
)
from enveda_casmi.training.lightning import fold_rows

MAX_PEAKS = 100
SHARE_BINS = np.array([0.25, 0.5, 0.75])
CLASSES = 3 * 2 * 2 * (len(SHARE_BINS) + 1)
FINGERPRINT_CHUNK = 50_000
CHUNK = 500
MODEL_WIDTH = 128
MIN_EXPLAINED = 0.05
NO_TARGET = np.zeros(0, dtype=np.int16)
MODEL_EPOCHS = 20
ENERGY_BINS = np.array([0.0, 0.15, 0.25, 0.5, 0.7])
MODEL_BATCH = 4096
FEATURES = 15 + len(ADDUCTS) + 1
STATE = {}
SPECTRUM_COLUMNS = (
    "structure",
    "adduct_id",
    "precursor_mz",
    "energy",
    "energy_span",
    "signal_level",
    "timstof",
    "count",
    "targets",
)


class SimulateCLI(CLISettings):
    model_config = describe(
        "Simulates MS/MS spectra from unmeasured pool structures for the "
        "simulated-fragment encoder stage (docs/research/encoder/"
        "encoder-identity-objective.md, design 1), CPU only. Fit: on real fold-0 "
        "training spectra of a seeded draw of molecules, the observation rate of each "
        "fragment class of fragments.fragment_table (cuts, ring cut, hetero cut, "
        "heavy-atom share), the hydrogen shift per cut count, the adduct-carrier rate, "
        "the ppm error, peak counts, the unexplained share, unexplained peak masses and "
        "intensities. Simulate: per seeded pool structure (graph rows, no labelled "
        "structure), spectra with metadata drawn from real test-adduct spectra, "
        "explained peaks drawn from its fragment table by the fitted rates and "
        "unexplained peaks from the real unexplained ones below its precursor; "
        "--coconut-share draws that share from the pool's COCONUT members. "
        "Writes mzs.npy, intensities.npy, spectra.parquet, structures.parquet "
        "(pool id, packed fingerprint, formula) and rates.json"
    )

    config: Path = Field(description="Experiment YAML file")
    output: Path = Field(description="Directory to write")
    structures: int = Field(default=1_000_000, description="Pool structures to draw")
    spectra: int = Field(default=2, description="Spectra per structure")
    fit_molecules: int = Field(default=3_000, description="Real molecules to fit on")
    fragment_model: Literal["rates", "learned"] = Field(
        default="rates",
        description="rates: observation rate per fragment class, intensities per cut "
        "count, peak count, unexplained share and metadata drawn independently; "
        "learned: a 2 x 128 MLP on fragment traits, mass, precursor, adduct and "
        "collision energy predicts whether each fragment appears (drawn independently with that "
        "probability) and its log intensity; metadata and the unexplained share come "
        "from one real spectrum",
    )
    peak_targets: bool = Field(
        default=False,
        description="Also write, for every explained peak, the Morgan bits whose atom "
        "environment lies inside the fragment that made it (target_lengths.npy, "
        "target_bits.npy, the spectra's targets column); unexplained peaks get none",
    )
    coconut_share: float = Field(
        default=0.0,
        description="Share of the draw taken from COCONUT members of the pool (as many as "
        "exist up to that share), the rest from the other pool rows",
    )
    workers: int = Field(default=16, description="Processes")

    def cli_cmd(self) -> None:
        run(self)


def fragment_class(traits: np.ndarray) -> np.ndarray:
    cuts = traits[:, 0].astype(np.int64)
    ring = traits[:, 1].astype(np.int64)
    hetero = ((traits[:, 5] + traits[:, 6]) > 0).astype(np.int64)
    share = np.searchsorted(SHARE_BINS, traits[:, 7])
    return ((cuts * 2 + ring) * 2 + hetero) * (len(SHARE_BINS) + 1) + share


def candidate_ions(masses: np.ndarray, ion: float, polarity: float) -> np.ndarray:
    carriers = np.array([PROTON * polarity, ion])
    return masses[:, None, None] + HYDROGEN_SHIFTS[None, :, None] + carriers


def fragment_inputs(
    masses: np.ndarray, traits: np.ndarray, precursor: float, meta: tuple
) -> np.ndarray:
    adduct, energy, span, _, timstof = meta
    found = np.zeros((len(masses), FEATURES), dtype=np.float32)
    found[:, :8] = traits / np.array([2, 1, 1, 1, 2, 2, 2, 1], dtype=np.float32)
    found[:, 8] = masses / precursor
    found[:, 9] = precursor / 1000
    found[:, 10] = max(energy, 0.0) / 100
    found[:, 11] = energy < 0
    found[:, 12] = max(span, 0.0) / 100
    found[:, 13] = timstof
    found[:, 14] = 1.0
    found[:, 15 + int(adduct)] = 1.0
    return found


def predicted(model: dict, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hidden = np.maximum(inputs @ model["first"] + model["first_bias"], 0)
    hidden = np.maximum(hidden @ model["second"] + model["second_bias"], 0)
    output = hidden @ model["output"] + model["output_bias"]
    return 1 / (1 + np.exp(-output[:, 0])), output[:, 1]


def fitted_spectrum(item: tuple) -> dict | None:
    smiles, spectra = item
    table = fragment_table(smiles)
    if table is None:
        return None
    masses, traits = table
    classes = fragment_class(traits)
    record = {
        "seen": np.zeros(CLASSES),
        "total": np.zeros(CLASSES),
        "shifts": [],
        "adducted": [],
        "ppm": [],
        "explained_intensity": [],
        "unexplained_relative": [],
        "unexplained_mz": [],
        "unexplained_intensity": [],
        "counts": [],
        "unexplained_share": [],
        "inputs": [],
        "observed": [],
        "strengths": [],
        "meta": [],
    }
    for mzs, intensities, adduct, precursor, meta in spectra:
        ions = candidate_ions(masses, ION_SHIFTS[adduct], POLARITIES[adduct])
        flat = ions.ravel()
        order = np.argsort(flat)
        ordered = flat[order]
        tolerance = np.maximum(mzs * TOLERANCE_PPM * 1e-6, TOLERANCE_DA)
        lows = np.searchsorted(ordered, mzs - tolerance)
        highs = np.searchsorted(ordered, mzs + tolerance, side="right")
        eligible = masses + PROTON < precursor + 0.5
        observed = np.zeros(len(masses), dtype=bool)
        strengths = np.zeros(len(masses))
        explained = np.zeros(len(mzs), dtype=bool)
        for peak in np.flatnonzero(highs > lows):
            inside = order[lows[peak] : highs[peak]]
            fragments, shift, carrier = np.unravel_index(inside, ions.shape)
            best = np.lexsort((np.abs(shift - 2), traits[fragments, 0]))[0]
            observed[fragments] = True
            strengths[fragments] = np.maximum(strengths[fragments], intensities[peak])
            explained[peak] = True
            record["shifts"].append((int(traits[fragments[best], 0]), int(shift[best])))
            record["adducted"].append(int(carrier[best]))
            error = (
                mzs[peak] - ions[fragments[best], shift[best], carrier[best]]
            ) / mzs[peak]
            record["ppm"].append(float(error * 1e6))
            record["explained_intensity"].append(
                (int(traits[fragments[best], 0]), float(intensities[peak]))
            )
        record["inputs"].append(
            fragment_inputs(masses[eligible], traits[eligible], precursor, meta)
        )
        record["observed"].append(observed[eligible])
        record["strengths"].append(strengths[eligible])
        record["meta"].append((*meta, len(mzs), float((~explained).mean())))
        np.add.at(record["total"], classes[eligible], 1)
        np.add.at(record["seen"], classes[eligible & observed], 1)
        record["counts"].append(len(mzs))
        record["unexplained_share"].append(float((~explained).mean()))
        record["unexplained_relative"] += (mzs[~explained] / precursor).tolist()
        record["unexplained_mz"] += mzs[~explained].tolist()
        record["unexplained_intensity"] += intensities[~explained].tolist()
    return record


def fit(cli: SimulateCLI, config, generator) -> tuple[dict, pl.DataFrame]:
    train, _, _ = fold_rows(config, 0)
    usable = train.filter(pl.col("adduct_id").is_in(TEST_ADDUCT_IDS))
    structures = usable["structure"].unique().sort().to_numpy()
    picked = np.sort(generator.choice(structures, cli.fit_molecules, replace=False))
    smiles = pl.read_parquet(config.structures_dir / STRUCTURES, columns=["smiles"])[
        "smiles"
    ].to_list()
    mzs = np.load(config.spectra_dir / MZS, mmap_mode="r")
    intensities = np.load(config.spectra_dir / INTENSITIES, mmap_mode="r")
    rows = usable.filter(pl.col("structure").is_in(picked)).sort("structure", "row")
    items = []
    for (structure,), part in rows.group_by("structure", maintain_order=True):
        spectra = []
        for (
            row,
            count,
            adduct,
            precursor,
            energy,
            span,
            signal,
            timstof,
        ) in part.select(
            "row",
            "count",
            "adduct_id",
            "precursor_mz",
            "energy",
            "energy_span",
            "signal_level",
            "timstof",
        ).iter_rows():
            spectra.append(
                (
                    np.asarray(mzs[row, :count], dtype=np.float64),
                    np.asarray(intensities[row, :count], dtype=np.float64),
                    int(adduct),
                    float(precursor),
                    (
                        int(adduct),
                        float(energy),
                        float(span),
                        float(signal),
                        float(timstof),
                    ),
                )
            )
        items.append((smiles[structure], spectra))
    with multiprocessing.get_context("fork").Pool(cli.workers) as workers:
        records = [
            item
            for item in tqdm(
                workers.imap(fitted_spectrum, items, chunksize=16),
                total=len(items),
                desc="fitting",
            )
            if item is not None
        ]
    seen = sum(item["seen"] for item in records)
    total = sum(item["total"] for item in records)
    shifts = np.zeros((3, 5))
    for item in records:
        for cuts, shift in item["shifts"]:
            shifts[cuts, shift] += 1
    explained = [[], [], []]
    for item in records:
        for cuts, value in item["explained_intensity"]:
            explained[cuts].append(value)
    gathered = {
        name: np.concatenate(
            [np.asarray(item[name], dtype=np.float64) for item in records]
        )
        for name in (
            "adducted",
            "ppm",
            "unexplained_relative",
            "unexplained_mz",
            "unexplained_intensity",
            "counts",
            "unexplained_share",
        )
    }
    rates = {
        "rates": (seen / np.maximum(total, 1)).tolist(),
        "class_totals": total.tolist(),
        "shifts": (shifts / np.maximum(shifts.sum(axis=1, keepdims=True), 1)).tolist(),
        "adducted": float(gathered["adducted"].mean()),
        "ppm": gathered["ppm"].tolist(),
        "explained_intensity": [values for values in explained],
        "unexplained_mz": gathered["unexplained_mz"].tolist(),
        "unexplained_intensity": gathered["unexplained_intensity"].tolist(),
        "counts": gathered["counts"].astype(int).tolist(),
        "unexplained_share": gathered["unexplained_share"].tolist(),
        "fit_molecules": len(records),
        "meta_rows": [row for item in records for row in item["meta"]],
    }
    if cli.fragment_model == "learned":
        rates["model"] = fitted_model(records)
        for row in rates["model"]["calibration"]:
            print(json.dumps(row), flush=True)
    meta = usable.select(
        "adduct_id", "energy", "energy_span", "signal_level", "timstof"
    ).sample(n=min(200_000, usable.height), seed=config.seed)
    return rates, meta


def fitted_model(records: list[dict]) -> dict:
    torch.manual_seed(0)
    inputs = torch.from_numpy(
        np.concatenate([part for item in records for part in item["inputs"]])
    )
    observed = torch.from_numpy(
        np.concatenate([part for item in records for part in item["observed"]])
    ).float()
    strengths = torch.from_numpy(
        np.concatenate([part for item in records for part in item["strengths"]])
    ).float()
    targets = strengths.clamp(min=1e-4).log()
    network = torch.nn.Sequential(
        torch.nn.Linear(FEATURES, MODEL_WIDTH),
        torch.nn.ReLU(),
        torch.nn.Linear(MODEL_WIDTH, MODEL_WIDTH),
        torch.nn.ReLU(),
        torch.nn.Linear(MODEL_WIDTH, 2),
    )
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    for _ in range(MODEL_EPOCHS):
        for batch in torch.randperm(len(inputs)).split(MODEL_BATCH):
            output = network(inputs[batch])
            seen = observed[batch]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                output[:, 0], seen
            ) + ((output[:, 1] - targets[batch]) ** 2 * seen).sum() / seen.sum().clamp(
                min=1
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        output = network(inputs)
        residuals = (targets - output[:, 1])[observed > 0]
        chances = output[:, 0].sigmoid().numpy()
    seen = observed.numpy()
    cuts = (inputs[:, 0] * 2).round().int().numpy()
    energy = np.where(
        inputs[:, 11].numpy() > 0,
        -1,
        np.searchsorted(ENERGY_BINS, inputs[:, 10].numpy(), side="right"),
    )
    calibration = [
        {
            "cuts": int(cut),
            "energy_bin": int(band),
            "rows": int(inside.sum()),
            "observed": float(seen[inside].mean()),
            "predicted": float(chances[inside].mean()),
        }
        for cut in range(3)
        for band in (-1, 1, 2, 3, 4, 5)
        if (inside := (cuts == cut) & (energy == band)).any()
    ]
    first, second, last = network[0], network[2], network[4]
    return {
        "first": first.weight.T.tolist(),
        "first_bias": first.bias.tolist(),
        "second": second.weight.T.tolist(),
        "second_bias": second.bias.tolist(),
        "output": last.weight.T.tolist(),
        "output_bias": last.bias.tolist(),
        "residuals": residuals.tolist(),
        "calibration": calibration,
    }


def pool_smiles(pool, ids: np.ndarray) -> list[str | None]:
    found = []
    for start in range(0, len(ids), retrieval.GRAPH_CHUNK):
        tensors = pool.graphs.tensors(ids[start : start + retrieval.GRAPH_CHUNK])
        for atoms, mask, bonds in zip(
            tensors["atoms"].numpy(),
            tensors["atom_mask"].numpy(),
            tensors["bonds"].numpy(),
            strict=True,
        ):
            molecule = molecule_from_graph(atoms[mask], bonds[mask][:, mask])
            found.append(None if molecule is None else Chem.MolToSmiles(molecule))
    return found


def simulated(start: int) -> list[tuple]:
    pool, ids, rates, meta, spectra = (
        STATE[name] for name in ("pool", "ids", "rates", "meta", "spectra")
    )
    generator = np.random.default_rng([STATE["seed"], start])
    part = np.sort(ids[start : start + CHUNK])
    names = pool_smiles(pool, part)
    targeted = STATE["peak_targets"]
    if targeted:
        on_bits = pool.fingerprints(part).astype(bool)
    rate = np.asarray(rates["rates"])
    shifts = np.asarray(rates["shifts"])
    cumulative = np.cumsum(shifts, axis=1)
    ppm = np.asarray(rates["ppm"])
    explained = [np.asarray(values) for values in rates["explained_intensity"]]
    unexplained_mz = np.sort(np.asarray(rates["unexplained_mz"]))
    unexplained_intensity = np.asarray(rates["unexplained_intensity"])
    counts = np.asarray(rates["counts"])
    shares = np.asarray(rates["unexplained_share"])
    model = STATE.get("model")
    meta_rows = STATE["meta_rows"]
    found = []
    for place, (pool_id, smiles) in enumerate(zip(part.tolist(), names, strict=True)):
        if targeted:
            table = fragment_bits(smiles, STATE["radius"], STATE["bits"])
            if table is None:
                continue
            masses, traits, masks, environments = table
            held = on_bits[place]
        else:
            table = fragment_table(smiles)
            if table is None:
                continue
            masses, traits = table
        weights = rate[fragment_class(traits)] if model is None else None
        neutral = float(pool.masses[pool_id])
        produced = []
        for _ in range(spectra):
            if model is None:
                row = meta[int(generator.integers(len(meta)))]
                count = int(counts[generator.integers(len(counts))])
                share = float(shares[generator.integers(len(shares))])
            else:
                row = meta_rows[int(generator.integers(len(meta_rows)))]
                count, share = int(row[5]), float(row[6])
            adduct = int(row[0])
            name = ADDUCTS[adduct]
            precursor = neutral * MULTIPLES[name] + SHIFTS[name]
            ion, polarity = ION_SHIFTS[adduct], POLARITIES[adduct]
            wanted = round(count * (1 - share))
            eligible = masses + PROTON < precursor + 0.5
            strengths = None
            if model is not None:
                weights = np.zeros(len(masses))
            if model is not None and eligible.any():
                inputs = fragment_inputs(
                    masses[eligible], traits[eligible], precursor, row[:5]
                )
                chances, strengths = predicted(model, inputs)
                weights[eligible] = chances
                logged = np.zeros(len(masses))
                logged[eligible] = strengths
                strengths = logged
            usable = np.flatnonzero(eligible & (weights > 0))
            mzs, intensities, targets = [], [], []
            if model is not None:
                picked = usable[generator.random(len(usable)) < weights[usable]]
            elif wanted and len(usable):
                odds = weights[usable] / weights[usable].sum()
                picked = generator.choice(
                    usable, min(wanted, len(usable)), replace=False, p=odds
                )
            else:
                picked = []
            if len(picked) and model is not None:
                cuts = traits[picked, 0].astype(np.int64)
                draws = generator.random(len(picked))[:, None]
                shift = (draws > cumulative[cuts][:, :-1]).sum(axis=1) - 2
                carriers = np.where(
                    generator.random(len(picked)) < rates["adducted"],
                    ion,
                    PROTON * polarity,
                )
                values = masses[picked] + shift * HYDROGEN + carriers
                values *= 1 + ppm[generator.integers(len(ppm), size=len(picked))] * 1e-6
                noise = model["residuals"][
                    generator.integers(len(model["residuals"]), size=len(picked))
                ]
                mzs = values.tolist()
                intensities = np.minimum(
                    np.exp(strengths[picked] + noise), 1.0
                ).tolist()
            elif len(picked):
                for fragment in picked:
                    cuts = int(traits[fragment, 0])
                    shift = int(generator.choice(5, p=shifts[cuts])) - 2
                    carrier = (
                        ion
                        if generator.random() < rates["adducted"]
                        else PROTON * polarity
                    )
                    value = masses[fragment] + shift * HYDROGEN + carrier
                    value *= 1 + ppm[generator.integers(len(ppm))] * 1e-6
                    mzs.append(value)
                    if targeted:
                        targets.append(
                            np.array(
                                [
                                    bit
                                    for bit in inside_bits(
                                        masks[fragment], environments
                                    )
                                    if held[bit]
                                ],
                                dtype=np.int16,
                            )
                        )
                    if strengths is None:
                        intensities.append(
                            explained[cuts][generator.integers(len(explained[cuts]))]
                        )
                    else:
                        noise = model["residuals"][
                            generator.integers(len(model["residuals"]))
                        ]
                        intensities.append(
                            min(float(np.exp(strengths[fragment] + noise)), 1.0)
                        )
            below = np.searchsorted(unexplained_mz, precursor - 0.5)
            extra = count - len(mzs)
            if model is not None:
                extra = min(
                    round(len(mzs) * share / max(1 - share, MIN_EXPLAINED)),
                    MAX_PEAKS - len(mzs),
                )
            if extra > 0 and below:
                mzs += unexplained_mz[generator.integers(below, size=extra)].tolist()
                intensities += unexplained_intensity[
                    generator.integers(len(unexplained_intensity), size=extra)
                ].tolist()
                targets += [NO_TARGET] * extra
            if not mzs:
                continue
            mzs = np.asarray(mzs, dtype=np.float64)
            intensities = np.asarray(intensities, dtype=np.float64)
            order = np.argsort(-intensities, kind="stable")[:MAX_PEAKS]
            mzs, intensities = mzs[order], intensities[order]
            intensities = intensities / intensities.max()
            peaks = None
            if targeted:
                ordered = [targets[index] for index in order]
                peaks = (
                    np.array([len(item) for item in ordered], dtype=np.int16),
                    np.concatenate([NO_TARGET, *ordered]),
                )
            produced.append(
                (
                    adduct,
                    float(precursor),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                    mzs.astype(np.float32),
                    intensities.astype(np.float32),
                    peaks,
                )
            )
        if produced:
            found.append((pool_id, produced))
    return found


def run(cli: SimulateCLI) -> None:
    config = load_config(cli.config)
    generator = np.random.default_rng(config.seed)
    cli.output.mkdir(parents=True, exist_ok=False)
    rates, meta = fit(cli, config, generator)
    (cli.output / "rates.json").write_text(json.dumps(rates) + "\n")
    print(
        json.dumps(
            {
                "fit_molecules": rates["fit_molecules"],
                "adducted": rates["adducted"],
                "unexplained_share": float(np.mean(rates["unexplained_share"])),
                "mean_count": float(np.mean(rates["counts"])),
            }
        ),
        flush=True,
    )
    pool = retrieval.RetrievalPool(
        config.pretraining_dir,
        config.retrieval_dir,
        config.fingerprint.bits,
        torch.device("cpu"),
    )
    graph_masses = pool.masses[: pool.size]
    window = (graph_masses >= 100) & (graph_masses <= 1500)
    coconut = np.load(config.retrieval_dir / "pool" / "coconut.npy", mmap_mode="r")
    natural = window & (np.asarray(coconut) > 0)
    members = np.flatnonzero(natural)
    wanted = min(round(cli.structures * cli.coconut_share), len(members))
    ids = np.concatenate(
        [
            generator.choice(members, wanted, replace=False),
            generator.choice(
                np.flatnonzero(window & ~natural),
                cli.structures - wanted,
                replace=False,
            ),
        ]
    )
    model = rates.get("model")
    STATE.update(
        model=None
        if model is None
        else {
            name: np.asarray(value, dtype=np.float32)
            for name, value in model.items()
            if name != "calibration"
        },
        meta_rows=rates["meta_rows"],
        pool=pool,
        ids=ids,
        rates=rates,
        meta=meta.to_numpy(),
        spectra=cli.spectra,
        peak_targets=cli.peak_targets,
        radius=config.fingerprint.radius,
        bits=config.fingerprint.bits,
        seed=config.seed,
    )
    torch.set_num_threads(1)
    starts = range(0, len(ids), CHUNK)
    capacity = len(ids) * cli.spectra
    mz_store = np.lib.format.open_memmap(
        cli.output / MZS, mode="w+", dtype=np.float32, shape=(capacity, MAX_PEAKS)
    )
    intensity_store = np.lib.format.open_memmap(
        cli.output / INTENSITIES,
        mode="w+",
        dtype=np.float32,
        shape=(capacity, MAX_PEAKS),
    )
    rows, structures, position = [], [], 0
    lengths, flat = [], []
    with multiprocessing.get_context("fork").Pool(cli.workers) as workers:
        for part in tqdm(
            workers.imap(simulated, starts), total=len(starts), desc="simulating"
        ):
            for pool_id, produced in part:
                index = len(structures)
                structures.append(pool_id)
                for (
                    adduct,
                    precursor,
                    energy,
                    span,
                    signal,
                    timstof,
                    mzs,
                    values,
                    peaks,
                ) in produced:
                    mz_store[position, : len(mzs)] = mzs
                    intensity_store[position, : len(mzs)] = values
                    rows.append(
                        (
                            index,
                            adduct,
                            precursor,
                            energy,
                            span,
                            signal,
                            timstof,
                            len(mzs),
                            0 if peaks is None else len(peaks[1]),
                        )
                    )
                    if peaks is not None:
                        lengths.append(peaks[0])
                        flat.append(peaks[1])
                    position += 1
    mz_store.flush()
    intensity_store.flush()
    if cli.peak_targets:
        np.save(cli.output / "target_lengths.npy", np.concatenate(lengths))
        np.save(cli.output / "target_bits.npy", np.concatenate(flat))
    pl.DataFrame(rows, schema=list(SPECTRUM_COLUMNS), orient="row").write_parquet(
        cli.output / "spectra.parquet"
    )
    pool_ids = np.array(structures, dtype=np.int64)
    fingerprints = np.concatenate(
        [
            np.packbits(
                pool.fingerprints(pool_ids[start : start + FINGERPRINT_CHUNK]).astype(
                    bool
                ),
                axis=1,
            )
            for start in range(0, len(pool_ids), FINGERPRINT_CHUNK)
        ]
    )
    np.save(cli.output / "fingerprints.npy", fingerprints)
    np.save(cli.output / "formulas.npy", pool.formulas(pool_ids).astype(np.float32))
    np.save(cli.output / "pool_ids.npy", pool_ids)
    summary = {"structures": len(structures), "spectra": position}
    (cli.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    CliApp.run(SimulateCLI)
