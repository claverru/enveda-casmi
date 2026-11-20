import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import (
    ADDUCTS,
    canonical_molecule,
    formula_counts,
    morgan_generator,
)
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig, load_config
from enveda_casmi.data.spectra import mass_corrections
from enveda_casmi.mist.annotation import ADDUCTS as MIST_ADDUCTS
from enveda_casmi.mist.annotation import annotate, merged
from enveda_casmi.mist.model import RELEASED_ADDUCTS, RELEASED_ELEMENTS, Mist, predict

sys.path.insert(0, str(Path(__file__).parent))
from read_glacier_finetune import membership, peaks_of

NOVEL = 0.7
BLEND_WEIGHTS = (0.25, 0.75)
PRECISION_BITS = 64
ENCODER_THRESHOLD = 0.5
MIST_SPECTRA = MIST_ADDUCTS
BITS = 4096
MSG_ELEMENTS = 18
VALIDATION_SPLIT = 1


class MistIsomerCLI(CLISettings):
    model_config = describe(
        "MIST kill test, CPU only: on validation-300 molecules outside MassSpecGym "
        "training, ranks each molecule's mined same-formula candidates by the cosine "
        "of a released MIST checkpoint's predicted fingerprint (probabilities pooled "
        "over the molecule's spectra of one adduct) against each candidate's Morgan "
        "4,096 r2, with the true formula and with the pipeline's top-1 formula (the "
        "class-2 shortlist leader's), beside our encoder's fingerprint cosine "
        "(recomputed from the screen checkpoint on CPU, its memory as saved) and "
        "fine-tuned GLACIER; prints isomer RR, the no-fit fusion (sum of log ranks), "
        "the Spearman correlation of the truth's ranks, fingerprint quality against "
        "the truth (Tanimoto, cosine, bit recall at top 64) and the other test "
        "adducts (released checkpoints only on the positive adducts they embed; "
        "--finetuned checkpoints of finetune_mist.py on all ten; those trained with "
        "--merged read one input per molecule and adduct, its spectra annotated with "
        "20 fragments each and merged as in training). MIST's Tanimoto "
        "threshold is calibrated on MassSpecGym validation as MIST evaluates. "
        "Writes molecules.parquet, encoder.npz, thresholds.json and summary.json"
    )

    config: Path = Field(description="Experiment YAML file")
    encoder: Path = Field(description="Lightning checkpoint of the encoder screen")
    checkpoints: tuple[Path, ...] = Field(description="Released MIST checkpoints")
    finetuned: tuple[Path, ...] = Field(
        default=(), description="Checkpoints of finetune_mist.py, named by run folder"
    )
    calibration: Path = Field(description="MIST compact MassSpecGym validation part")
    data: Path = Field(description="validation-300 folder of the forward-model probe")
    massspecgym: Path = Field(description="MassSpecGym labels.parquet")
    shortlist: Path = Field(description="shortlist.parquet of the 512-b3 rerank")
    glacier: Path = Field(
        description="molecules.parquet of the fine-tuned GLACIER read"
    )
    output: Path = Field(description="Directory to write")
    fpnet: Path | None = Field(
        default=None,
        description="Folder of the public fold-safe FPNet (fpnet_fold{k}.pt, fp_bits.npy); "
        "each molecule is read by the model of its identity fold, offline comparison only",
    )
    fpnet_code: Path | None = Field(
        default=None,
        description="Folder holding the public casmi package (fpnet.py, chem.py)",
    )
    fpnet_folds: Path | None = Field(
        default=None,
        description="structures.parquet of the public identity-disjoint folds",
    )
    raw: Path = Field(
        default=Path("data/raw/train.parquet"),
        description="Competition train.parquet, FPNet's raw peaks",
    )
    batch: int = Field(default=128, description="MIST prediction batch")
    threads: int = Field(default=4, description="Torch CPU threads")

    def cli_cmd(self) -> None:
        run(self)


def dense(smiles: str) -> np.ndarray | None:
    molecule = canonical_molecule(smiles)
    if molecule is None:
        return None
    return morgan_generator(2, BITS).GetFingerprintAsNumPy(molecule).astype(np.float32)


def formula_of(smiles: str) -> np.ndarray | None:
    molecule = canonical_molecule(smiles)
    return None if molecule is None else formula_counts(molecule)


def cosines(prediction: np.ndarray, bits: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(bits, axis=1) * np.linalg.norm(prediction)
    return bits @ prediction / np.maximum(norms, 1e-9)


def ranks(scores: np.ndarray) -> np.ndarray:
    return 1 + (scores[None, :] > scores[:, None]).sum(axis=1)


def truth_rr(scores: np.ndarray) -> float:
    return 1.0 / (1 + int((scores[1:] >= scores[0]).sum()))


def fused_rr(first: np.ndarray, second: np.ndarray) -> float:
    fused = np.log(ranks(first)) + np.log(ranks(second))
    return 1.0 / (1 + int((fused[1:] <= fused[0]).sum()))


def quality(prediction: np.ndarray, truth: np.ndarray, threshold: float) -> dict:
    on = prediction >= threshold
    union = np.logical_or(on, truth > 0).sum()
    top = np.argsort(-prediction, kind="stable")[:PRECISION_BITS]
    return {
        "tanimoto": float(np.logical_and(on, truth > 0).sum() / max(union, 1)),
        "cosine": float(cosines(prediction, truth[None])[0]),
        "bit_recall": float(truth[top].sum() / max(truth.sum(), 1)),
        "bit_precision": float(truth[top].mean()),
    }


def shared_precision(prediction: np.ndarray, truth: np.ndarray) -> float:
    wanted = int(truth.sum())
    top = np.argsort(-prediction, kind="stable")[:wanted]
    return float(truth[top].sum() / max(wanted, 1))


def clean_peaks(mz: np.ndarray, it: np.ndarray, precursor: float) -> tuple:
    keep = (mz <= precursor + 2.0) & (mz > 0)
    mz, it = mz[keep], it[keep]
    if not len(mz) or it.max() <= 0:
        return mz[:0], it[:0]
    it = it / it.max()
    keep = it >= 1e-3
    mz, it = mz[keep], it[keep]
    if len(mz) > 512:
        top = np.argsort(-it)[:512]
        mz, it = mz[top], it[top]
    order = np.argsort(mz)
    return mz[order], it[order]


def merge_peaks(pairs: list, tolerance: float = 0.005) -> tuple:
    pairs = [(mz, it / it.max()) for mz, it in pairs if len(mz) and it.max() > 0]
    if not pairs:
        return np.zeros(0), np.zeros(0)
    mz = np.concatenate([mz for mz, _ in pairs])
    it = np.concatenate([it for _, it in pairs])
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], it[order]
    keep = np.ones(len(mz), bool)
    last = 0
    for index in range(1, len(mz)):
        if mz[index] - mz[last] < tolerance:
            if it[index] >= it[last]:
                keep[last] = False
                last = index
            else:
                keep[index] = False
        else:
            last = index
    return mz[keep], it[keep]


class PublicFPNet:
    def __init__(
        self, cli: MistIsomerCLI, molecules: pl.DataFrame, rows: pl.DataFrame, config
    ):
        sys.path.insert(0, str(cli.fpnet_code))
        from casmi import chem, fpnet

        self.chem, self.fpnet, self.folder = chem, fpnet, cli.fpnet
        self.bits = np.load(cli.fpnet / "fp_bits.npy")
        self.morgan = np.flatnonzero(self.bits < BITS)
        self.models = {}
        self.folds, self.nearest = self.assign(cli, molecules, config)
        wanted = pl.Series(rows["row"].to_numpy().astype(np.uint32))
        raw = (
            pl.scan_parquet(cli.raw)
            .with_row_index("row")
            .filter(pl.col("row").is_in(wanted))
            .select(
                "row",
                "precursor_mz",
                "adduct",
                "ionization_mode",
                "collision_energy_ev",
                "ms2_mzs",
                "ms2_normalized_intensities",
            )
            .collect(engine="streaming")
        )
        self.spectra = {}
        for row, precursor, adduct, mode, energies, mz, it in raw.iter_rows():
            mz, it = clean_peaks(np.asarray(mz), np.asarray(it), precursor)
            energies = [value for value in energies or [] if value is not None]
            self.spectra[row] = {
                "mz": mz,
                "it": it,
                "prec": precursor,
                "adduct": adduct,
                "mode": 1.0 if mode == "positive" else -1.0,
                "ce": float(np.mean(energies)) if energies else None,
                "ce_n": len(energies),
            }

    def assign(self, cli: MistIsomerCLI, molecules: pl.DataFrame, config) -> tuple:
        folds = pl.read_parquet(
            cli.fpnet_folds,
            columns=[
                "inchikey14",
                "scorer_key",
                "identity_group",
                "fold_identity",
                "libs",
            ],
        )
        panel = folds.filter(pl.col("libs").str.contains("enveda-np-examples"))[
            "identity_group"
        ].unique()
        folds = folds.with_columns(
            excluded=pl.when(pl.col("identity_group").is_in(panel.implode()))
            .then(pl.lit(-1, pl.Int8))
            .otherwise(pl.col("fold_identity"))
        )
        chosen = {}
        for structure, keys, metric in molecules.select(
            "structure", "raw_keys", "metric_key"
        ).iter_rows():
            found = folds.filter(
                pl.col("inchikey14").is_in(keys + [metric])
                | (pl.col("scorer_key") == metric)
            )["excluded"].unique()
            valid = [
                fold
                for fold in range(5)
                if found.len() and found.is_in([fold, -1]).all()
            ]
            if valid:
                chosen[structure] = valid[0]
        table = pl.read_parquet(
            config.structures_dir / "structures.parquet",
            columns=["structure", "metric_key"],
        )
        train = (
            folds.filter(pl.col("excluded") >= 0)
            .join(table, left_on="scorer_key", right_on="metric_key")
            .group_by("structure")
            .agg(pl.col("excluded").unique())
        )
        stored = np.load(config.structures_dir / "fingerprints.npy", mmap_mode="r")
        names = list(chosen)
        queries = np.unpackbits(np.asarray(stored[np.array(names)]), axis=1)[
            :, :BITS
        ].astype(np.float32)
        sizes = queries.sum(axis=1)
        own = np.array([chosen[name] for name in names])
        nearest = np.zeros(len(names), np.float32)
        ids = train["structure"].to_numpy()
        member = np.zeros((len(ids), 5), bool)
        for index, values in enumerate(train["excluded"].to_list()):
            member[index, values] = True
        order = np.argsort(ids)
        ids, member = ids[order], member[order]
        for start in tqdm(range(0, len(ids), 20000), desc="fpnet nearest"):
            block = np.unpackbits(
                np.asarray(stored[ids[start : start + 20000]]), axis=1
            )[:, :BITS].astype(np.float32)
            shared = queries @ block.T
            similarity = shared / np.maximum(
                sizes[:, None] + block.sum(axis=1)[None] - shared, 1
            )
            seen = ~member[start : start + 20000][:, own].T
            nearest = np.maximum(nearest, np.where(seen, similarity, 0).max(axis=1))
        return chosen, dict(zip(names, nearest.tolist()))

    def model(self, fold: int):
        if fold not in self.models:
            saved = torch.load(
                self.folder / f"fpnet_fold{fold}.pt",
                map_location="cpu",
                weights_only=True,
            )
            model = self.fpnet.FPNet(
                saved["nbits"],
                d=saved["d"],
                layers=saved["layers"],
                heads=saved["heads"],
            )
            model.load_state_dict(saved["model"])
            self.models[fold] = model.eval()
        return self.models[fold]

    def item(self, spectra: list) -> dict:
        if len(spectra) == 1:
            mz, it = spectra[0]["mz"], spectra[0]["it"]
            precursor = spectra[0]["prec"]
            merged = max(1, spectra[0]["ce_n"])
        else:
            mz, it = merge_peaks([(s["mz"], s["it"]) for s in spectra])
            precursor = float(np.median([s["prec"] for s in spectra]))
            merged = sum(max(1, s["ce_n"]) for s in spectra)
        energies = [s["ce"] for s in spectra if s["ce"] is not None]
        adducts = [s["adduct"] for s in spectra]
        mz, it = self.fpnet.prep_peaks(mz, it, precursor)
        return {
            "mz": mz,
            "it": it,
            "prec": precursor,
            "adduct_ix": self.chem.adduct_index(max(set(adducts), key=adducts.count)),
            "ce": float(np.mean(energies)) if energies else 0.0,
            "ce_known": 1.0 if energies else 0.0,
            "n_merged": min(merged, 8),
            "mode": spectra[0]["mode"],
        }

    def logits(self, structure: int, rows: list) -> np.ndarray:
        spectra = [self.spectra[row] for row in rows]
        items = [self.item([spectrum]) for spectrum in spectra] + [self.item(spectra)]
        with torch.inference_mode():
            found = self.model(self.folds[structure])(
                *self.fpnet.collate(items, "cpu")
            )[0]
        found = found.float().numpy()
        return 0.5 * (found[:-1].mean(axis=0) + found[-1])

    def fingerprint(self, text: str) -> np.ndarray:
        return self.chem.raw_fingerprint(text)[self.bits].astype(np.float32)


def mist_threshold(model: Mist, part: Path, batch: int) -> float:
    forms = np.load(part / "form_vec.npy")
    lengths = np.load(part / "lengths.npy").astype(np.int64)
    ions = np.load(part / "ion_vec.npy")[:, 0]
    heights = np.load(part / "intens.npy").astype(np.float32)
    targets = np.unpackbits(
        np.load(part / "fingerprints.npy"), axis=1, count=BITS, bitorder="little"
    )
    others = [index for index in range(MSG_ELEMENTS) if index not in RELEASED_ELEMENTS]
    kept = (forms[..., others] == 0).all(axis=(1, 2))
    forms, lengths, ions, heights, targets = (
        values[kept] for values in (forms, lengths, ions, heights, targets)
    )
    rows = np.arange(len(forms))
    last = lengths - 1
    tokens = np.zeros((len(forms), forms.shape[1], len(RELEASED_ELEMENTS)), np.uint8)
    intensities = np.zeros(tokens.shape[:2], np.float32)
    tokens[:, 0] = forms[rows, last][:, list(RELEASED_ELEMENTS)]
    intensities[:, 0] = heights[rows, last]
    shifted = np.arange(forms.shape[1])[None, :-1]
    fragments = shifted < last[:, None]
    tokens[:, 1:] = np.where(
        fragments[..., None], forms[:, :-1][..., list(RELEASED_ELEMENTS)], 0
    )
    intensities[:, 1:] = np.where(fragments, heights[:, :-1], 0)
    names = {0: "[M+H]+", 1: "[M+Na]+"}
    adducts = np.array([MIST_ADDUCTS.index(names[int(ion)]) for ion in ions])
    probabilities = predict(
        model, tokens, intensities, adducts, batch, torch.device("cpu")
    )
    flat = probabilities.reshape(-1)
    wanted = int(targets.sum())
    boundary = flat.size - wanted
    parts = np.partition(flat, (boundary - 1, boundary))
    low, high = float(parts[boundary - 1]), float(parts[boundary])
    return (low + high) / 2 if high > low else high


def encoder_outputs(cli: MistIsomerCLI, structures: set) -> dict:
    cached = cli.output / "encoder.npz"
    if cached.exists():
        saved = np.load(cached)
        return {
            int(structure): (saved["probabilities"][index], saved["formulas"][index])
            for index, structure in enumerate(saved["structures"])
        }
    pooled = encoder_probabilities(
        cli.encoder, structures, VALIDATION_SPLIT, torch.device("cpu")
    )
    names = sorted(pooled)
    np.savez(
        cached,
        structures=np.array(names),
        probabilities=np.stack([pooled[name][0] for name in names]),
        formulas=np.stack([pooled[name][1] for name in names]),
    )
    return pooled


def encoder_probabilities(
    path: Path, structures: set, split: int, device: torch.device, batch: int = 16
) -> dict:
    from enveda_casmi.data.dataset import MoleculeDataset, batch_to
    from enveda_casmi.inference.generation import ranked_formulas
    from enveda_casmi.training.lightning import MoleculeModule, fold_rows

    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    resolved = checkpoint["hyper_parameters"]["config"]
    resolved["validation"]["molecules"] = 2048
    resolved["trainer"]["num_workers"] = 0
    config = ExperimentConfig.model_validate(resolved)
    module = MoleculeModule(resolved)
    loaded = module.load_state_dict(checkpoint["state_dict"], strict=False)
    if loaded.unexpected_keys or loaded.missing_keys:
        raise ValueError(
            f"weights differ: {loaded.unexpected_keys[:5]} {loaded.missing_keys[:5]}"
        )
    del checkpoint
    module.eval()
    module.model.encoder.memory.load_structures(config.structures_dir)
    module.to(device)
    rows = fold_rows(config, 0)[split]
    rows = rows.filter(pl.col("structure").is_in(list(structures)))
    dataset = MoleculeDataset(rows, config, training=False)
    found = {}
    with torch.inference_mode():
        for start in tqdm(range(0, len(dataset), batch), desc="encoder"):
            items = dataset.collate(
                [
                    dataset[index]
                    for index in range(start, min(start + batch, len(dataset)))
                ]
            )
            items = batch_to(items, device)
            tokens = module.model.encoder(items)
            probabilities = tokens.logits.float().sigmoid().cpu().numpy()
            means, log_variances = module.model.predict_formula(tokens)
            for index, group in enumerate(items["groups"].tolist()):
                formulas, _ = ranked_formulas(
                    means[index].float().cpu().numpy(),
                    log_variances[index].float().cpu().numpy(),
                    float(items["neutral_masses"][index]),
                    config.generation.mass_tolerance_ppm,
                    None if tokens.votes is None else tokens.votes[index],
                )
                structure = int(dataset.group_structures[group])
                found.setdefault(structure, []).append(
                    (probabilities[index], formulas[0] if len(formulas) else None)
                )
    return {
        structure: (np.mean([item[0] for item in items], axis=0), items[0][1])
        for structure, items in found.items()
    }


def spectrum_rows(
    config: ExperimentConfig, structures: list, split: int = 1
) -> pl.DataFrame:
    from enveda_casmi.training.lightning import fold_rows

    rows = mass_corrections(
        fold_rows(config, 0)[split].filter(pl.col("structure").is_in(structures))
    ).with_columns(
        pl.col("structure").cast(pl.Int64),
        adduct=pl.col("adduct_id").replace_strict(
            dict(enumerate(ADDUCTS)), return_dtype=pl.String
        ),
    )
    return rows.filter(pl.col("adduct").is_in(MIST_SPECTRA)).sort("row")


def run(cli: MistIsomerCLI) -> None:
    torch.set_num_threads(cli.threads)
    cli.output.mkdir(parents=True, exist_ok=True)
    config = load_config(cli.config, overrides={"validation": {"molecules": 2048}})
    molecules = membership(
        pl.read_parquet(cli.data / "molecules.parquet"), cli.massspecgym
    ).filter(~pl.col("train"))
    candidates = (
        pl.read_parquet(cli.data / "candidates.parquet")
        .join(molecules.select("structure"), on="structure")
        .sort("structure", "slot")
    )
    texts = candidates["smiles"].unique().to_list()
    fingerprints = {text: dense(text) for text in tqdm(texts, desc="fingerprints")}
    leaders = (
        pl.read_parquet(cli.shortlist)
        .filter(pl.col("class") == "class 2")
        .with_columns(pl.col("structure").cast(pl.Int64))
        .sort("structure", "row", "place")
        .group_by("structure", maintain_order=True)
        .first()
        .select("structure", leader="smiles")
    )
    molecules = molecules.join(leaders, on="structure", how="left")
    structures = molecules["structure"].to_list()
    encoder = encoder_outputs(cli, set(structures))
    rows = spectrum_rows(config, structures)
    public = None if cli.fpnet is None else PublicFPNet(cli, molecules, rows, config)
    mzs, heights = peaks_of(rows["row"].to_numpy(), config.spectra_dir)
    counts = rows["count"].to_numpy()
    mzs = mzs + rows["peak_shift"].to_numpy()[:, None]
    precursors = (rows["precursor_mz"] + rows["precursor_shift"]).to_numpy()
    adducts = np.array([MIST_ADDUCTS.index(name) for name in rows["adduct"]])
    truths = {
        structure: formula_of(text)
        for structure, text in candidates.filter(pl.col("slot") == 0)
        .select("structure", "smiles")
        .iter_rows()
    }
    predicted = {
        structure: None if text is None else formula_of(text)
        for structure, text in molecules.select("structure", "leader").iter_rows()
    }
    models = {
        path.stem.removeprefix("mist_msg_"): Mist.released(path, torch.device("cpu"))
        for path in cli.checkpoints
    }
    for path in cli.finetuned:
        models[path.parent.parent.name] = Mist.load(path, torch.device("cpu"))
    merged_models = {
        name: model.settings["merged_fragments"]
        for name, model in models.items()
        if model.settings["merged"]
    }
    owners = rows["structure"].to_list()
    inputs = (
        rows.select(pl.struct("structure", "adduct").rank("dense") - 1)
        .to_series()
        .to_numpy()
        .astype(np.int64)
    )
    first = np.unique(inputs, return_index=True)[1]
    annotations, merged_annotations = {}, {}
    started = time.time()
    for name, table in (("true", truths), ("predicted", predicted)):
        formulas = np.stack(
            [
                truths[owner] if table.get(owner) is None else table[owner]
                for owner in owners
            ]
        )
        annotations[name] = annotate(
            formulas, adducts, mzs, heights, counts, precursors
        )
        for cap in set(merged_models.values()):
            merged_annotations[name, cap] = merged(
                *annotate(formulas, adducts, mzs, heights, counts, precursors, cap),
                inputs,
                len(first),
                cap,
            )
    annotation_rate = 2 * len(owners) / (time.time() - started)
    explained = float((annotations["true"][1][:, 1:] > 0).sum(axis=1).mean())
    released = {path.stem.removeprefix("mist_msg_") for path in cli.checkpoints}
    calibrated = cli.output / "thresholds.json"
    thresholds = json.loads(calibrated.read_text()) if calibrated.exists() else {}
    for name, model in models.items():
        if name not in thresholds:
            thresholds[name] = mist_threshold(model, cli.calibration, cli.batch)
    calibrated.write_text(json.dumps(thresholds))
    mist_rate = None
    predictions = {}
    for model_name, model in models.items():
        for formula_name, (tokens, intensities) in annotations.items():
            started = time.time()
            if model_name in merged_models:
                predictions[(model_name, formula_name)] = predict(
                    model,
                    *merged_annotations[formula_name, merged_models[model_name]],
                    adducts[first],
                    cli.batch,
                    torch.device("cpu"),
                )[inputs]
                continue
            predictions[(model_name, formula_name)] = predict(
                model,
                tokens,
                intensities,
                adducts,
                cli.batch,
                torch.device("cpu"),
            )
            mist_rate = len(tokens) / (time.time() - started)
    glacier = pl.read_parquet(cli.glacier)
    glacier = {
        (structure, adduct): value
        for structure, adduct, value in glacier.select(
            "structure", "adduct", "glacier_rr"
        ).iter_rows()
    }
    records = []
    for adduct in MIST_SPECTRA:
        chosen = rows.with_row_index("position").filter(pl.col("adduct") == adduct)
        for (structure,), group in chosen.group_by("structure", maintain_order=True):
            texts = candidates.filter(pl.col("structure") == structure)[
                "smiles"
            ].to_list()
            bits = [fingerprints[text] for text in texts]
            if bits[0] is None or len(bits) < 2 or structure not in encoder:
                continue
            texts = [text for text, item in zip(texts, bits) if item is not None]
            bits = np.stack([item for item in bits if item is not None])
            indices = group["position"].to_numpy()
            probabilities, encoder_formula = encoder[structure]
            encoder_scores = cosines(probabilities, bits)
            truth_formula = truths[structure]
            leader = predicted[structure]
            record = {
                "structure": structure,
                "adduct": adduct,
                "spectra": len(indices),
                "candidates": len(bits) - 1,
                "encoder_rr": truth_rr(encoder_scores),
                "encoder_rank": int(ranks(encoder_scores)[0]),
                "glacier_rr": glacier.get((structure, adduct)),
                "leader_right": None
                if leader is None
                else bool(np.array_equal(leader, truth_formula)),
                "encoder_formula_right": bool(
                    np.array_equal(encoder_formula, truth_formula)
                ),
                **{
                    f"encoder_{key}": value
                    for key, value in quality(
                        probabilities, bits[0], ENCODER_THRESHOLD
                    ).items()
                },
            }
            if public is not None:
                shared = bits[0][public.bits[public.morgan]]
                record["encoder_shared_precision"] = shared_precision(
                    probabilities[public.bits[public.morgan]], shared
                )
                record["fpnet_fold"] = public.folds.get(structure)
                record["fpnet_nearest"] = public.nearest.get(structure)
            if public is not None and structure in public.folds:
                logits = public.logits(structure, group["row"].to_list())
                own = np.stack([public.fingerprint(text) for text in texts])
                public_scores = own @ logits
                record["fpnet_rr"] = truth_rr(public_scores)
                record["fpnet_rank"] = int(ranks(public_scores)[0])
                record["fpnet_encoder_fusion_rr"] = fused_rr(
                    encoder_scores, public_scores
                )
                chances = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
                for key, value in quality(chances, own[0], 0.5).items():
                    record[f"fpnet_{key}"] = value
                record["fpnet_shared_precision"] = shared_precision(
                    chances[public.morgan], shared
                )
            for (model_name, formula_name), values in predictions.items():
                if formula_name == "predicted" and leader is None:
                    continue
                if model_name in released and adduct not in RELEASED_ADDUCTS:
                    continue
                pooled = values[indices].mean(axis=0)
                scores = cosines(pooled, bits)
                prefix = f"{model_name}_{formula_name}"
                record[f"{prefix}_rr"] = truth_rr(scores)
                record[f"{prefix}_rank"] = int(ranks(scores)[0])
                record[f"{prefix}_fusion_rr"] = fused_rr(encoder_scores, scores)
                record[f"{prefix}_mean_rr"] = truth_rr(
                    cosines((probabilities + pooled) / 2, bits)
                )
                for weight in BLEND_WEIGHTS:
                    record[f"{prefix}_blend{weight}_rr"] = truth_rr(
                        cosines((1 - weight) * probabilities + weight * pooled, bits)
                    )
                if public is not None:
                    record[f"{prefix}_shared_precision"] = shared_precision(
                        pooled[public.bits[public.morgan]], shared
                    )
                if public is not None and structure in public.folds:
                    record[f"{prefix}_fpnet_fusion_rr"] = fused_rr(
                        public_scores, scores
                    )
                for key, value in quality(
                    pooled, bits[0], thresholds[model_name]
                ).items():
                    record[f"{prefix}_{key}"] = value
            records.append(record)
    results = pl.DataFrame(records, infer_schema_length=None).join(
        molecules.select("structure", "nearest", "fingerprint_rr"), on="structure"
    )
    results.write_parquet(cli.output / "molecules.parquet")
    summary = {
        "annotation_spectra_per_second": annotation_rate,
        "mist_spectra_per_second_cpu": mist_rate,
        "fragments_per_spectrum_true_formula": explained,
        "fragments_per_merged_input_true_formula": {
            str(cap): float((values[:, 1:] > 0).sum(axis=1).mean())
            for (formula_name, cap), (_, values) in merged_annotations.items()
            if formula_name == "true"
        },
        "thresholds": thresholds,
        "fpnet_molecules": None if public is None else len(public.folds),
        "groups": {},
    }
    for adduct in MIST_SPECTRA:
        for label, mask in (
            ("all", pl.lit(True)),
            ("novel", pl.col("nearest") < NOVEL),
            ("relative", pl.col("nearest") >= NOVEL),
            *(
                (
                    ("fpnet all", pl.col("fpnet_rr").is_not_null()),
                    (
                        "fpnet novel",
                        pl.col("fpnet_rr").is_not_null() & (pl.col("nearest") < NOVEL),
                    ),
                    (
                        "fpnet relative",
                        pl.col("fpnet_rr").is_not_null() & (pl.col("nearest") >= NOVEL),
                    ),
                    (
                        "fpnet novel to both",
                        pl.col("fpnet_rr").is_not_null()
                        & (pl.col("nearest") < NOVEL)
                        & (pl.col("fpnet_nearest") < NOVEL),
                    ),
                )
                if public is not None
                else ()
            ),
        ):
            part = results.filter(pl.col("adduct") == adduct, mask)
            if not part.height:
                continue
            means = {
                column: part[column].mean()
                for column in part.columns
                if column.endswith(
                    ("_rr", "_tanimoto", "_cosine", "_recall", "_precision", "_right")
                )
            }
            for model_name in models:
                for formula_name in annotations:
                    column = f"{model_name}_{formula_name}_rank"
                    if column in part.columns:
                        paired = part.drop_nulls(column)
                        means[f"{model_name}_{formula_name}_spearman"] = (
                            paired.select(
                                pl.corr(column, "encoder_rank", method="spearman")
                            ).item()
                            if paired.height > 2
                            else None
                        )
            summary["groups"][f"{adduct} {label}"] = {"molecules": part.height, **means}
    (cli.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    CliApp.run(MistIsomerCLI)
