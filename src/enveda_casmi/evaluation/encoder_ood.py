import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
import torch.nn.functional as F

from enveda_casmi.chemistry import (
    ELEMENT_IDS,
    FORMULA_ELEMENTS,
    canonical_molecule,
    formula_counts,
    metric_key,
    packed_fingerprint,
)
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.crossencoder.worlds import (
    BANNED,
    ExcludingSpectralIndex,
    load_banned,
)
from enveda_casmi.data.dataset import (
    FINGERPRINTS,
    INTENSITIES,
    MAX_SPECTRA,
    MZS,
    STRUCTURES,
    BitGaps,
    batch_to,
    spectrum_tensors,
    token_layout,
)
from enveda_casmi.data.spectra import (
    PEAK_COLUMNS,
    SpectrumArrays,
    mass_corrections,
    spectrum_arrays,
    spectrum_features,
)
from enveda_casmi.inference.retrieval import EPSILON, MASSES, ROWS, window
from enveda_casmi.modeling.formula_chain import CHAINS, DEAD, candidate_keys
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modular.formulas import decoded_ranked
from enveda_casmi.training.lightning import (
    FORMULA_LIST,
    PRECISION_BITS,
    RARE_BIT,
    formula_rank,
)
from enveda_casmi.training.splits import (
    LABELLED_SOURCE,
    TRAINING_ROLE,
    fold_roles,
    labelled_spectra,
)

OOD_BATCH = 64
REFERENCE_BATCH = 512
CANDIDATE_CHUNK = 8192
W1_TOP = 100
W0_TOP = 25
REFRAME = "reframe-timstof"
SUITES = (
    ("bench-multims2", None),
    ("bench-ext", REFRAME),
    ("bench-ext", "massbank-2026-np"),
)
SUBSETS = tuple(library or suite for suite, library in SUITES)
POOL_MASSES = "pool_masses.npy"


class EncoderOODEvaluator:
    def __init__(
        self,
        config: ExperimentConfig,
        prepared_root: Path = Path("data/prepared"),
    ):
        if config.model.formula_head != "listfree":
            raise ValueError("the OOD read decodes the listfree formula head")
        self.config = config
        self.prepared_root = prepared_root
        self.bits = config.fingerprint.bits
        self.tolerance = config.generation.mass_tolerance_ppm
        self._load_suites()
        self._load_reframe_references()
        self._load_reframe_w1_candidates()

    def _load_suites(self) -> None:
        parts_meta, parts_arrays, parts_positions = [], [], []
        offset = 0
        trained = (
            fold_roles(self.config)
            .filter(
                pl.col("source") == LABELLED_SOURCE, pl.col("role") == TRAINING_ROLE
            )["metric_key"]
            .str.slice(0, 14)
            .unique()
        )
        for suite, lib_filter in SUITES:
            folder = self.prepared_root / suite
            mols = pl.read_parquet(folder / "molecules.parquet").with_row_index(
                "suite_idx"
            )
            if lib_filter is not None:
                mols = mols.filter(pl.col("library") == lib_filter)
            mols = mols.filter(
                ~pl.Series(
                    [metric_key(text) for text in mols["smiles"].to_list()],
                    dtype=pl.String,
                )
                .is_in(trained.implode())
                .fill_null(False)
            )
            label = lib_filter or suite
            specs = spectrum_features(
                pl.read_parquet(
                    folder / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
                )
            )
            specs = specs.join(
                mols.select("molecule_id"), on="molecule_id", maintain_order="left"
            )
            arrays = spectrum_arrays(specs, self.config.spectra)
            groups = (
                specs.with_row_index("pos")
                .group_by("molecule_id", maintain_order=True)
                .agg(
                    pl.col("pos").head(MAX_SPECTRA),
                    pl.col("neutral_mass").median().alias("query_mass"),
                )
            )
            joined = mols.join(groups, on="molecule_id", maintain_order="left")
            parts_meta.append(
                joined.select(
                    "molecule_id",
                    "suite_idx",
                    "structure",
                    "metric_key",
                    "smiles",
                    "mass",
                    "query_mass",
                    "massspecgym_train",
                    subset=pl.lit(label),
                )
            )
            parts_arrays.append(arrays)
            for pos_list in joined["pos"].to_list():
                parts_positions.append(np.asarray(pos_list, dtype=np.int64) + offset)
            offset += len(arrays.counts)

        self.meta = pl.concat(parts_meta)
        self.positions = parts_positions
        self.arrays = SpectrumArrays(
            mzs=np.concatenate([a.mzs for a in parts_arrays]),
            intensities=np.concatenate([a.intensities for a in parts_arrays]),
            counts=np.concatenate([a.counts for a in parts_arrays]),
            precursors=np.concatenate([a.precursors for a in parts_arrays]),
            energies=np.concatenate([a.energies for a in parts_arrays]),
            energy_spans=np.concatenate([a.energy_spans for a in parts_arrays]),
            signal_levels=np.concatenate([a.signal_levels for a in parts_arrays]),
            timstof=np.concatenate([a.timstof for a in parts_arrays]),
            adducts=np.concatenate([a.adducts for a in parts_arrays]),
            peak_shifts=np.concatenate([a.peak_shifts for a in parts_arrays]),
        )
        fps, forms, valid = [], [], []
        for smi in self.meta["smiles"].to_list():
            mol = canonical_molecule(smi)
            valid.append(
                mol is not None
                and all(atom.GetSymbol() in ELEMENT_IDS for atom in mol.GetAtoms())
            )
            if not valid[-1]:
                fps.append(np.zeros(self.bits, dtype=np.float32))
                forms.append(np.zeros(len(FORMULA_ELEMENTS), dtype=np.int64))
            else:
                fps.append(
                    np.unpackbits(packed_fingerprint(mol, self.config.fingerprint))[
                        : self.bits
                    ].astype(np.float32)
                )
                forms.append(formula_counts(mol).astype(np.int64))
        self.fingerprints = np.stack(fps)
        self.formulas = np.stack(forms)
        self.valid = np.array(valid)

    def _load_reframe_references(self) -> None:
        banned = load_banned(self.prepared_root / "bench-ext" / BANNED)
        reframe = self.meta.with_row_index("global_idx").filter(
            pl.col("subset") == REFRAME
        )
        self.reframe_place = np.full(self.meta.height, -1, dtype=np.int64)
        self.reframe_place[reframe["global_idx"].to_numpy()] = np.arange(reframe.height)
        self.reframe_structures = reframe["structure"].to_list()
        self.reframe_masses = reframe["query_mass"].to_numpy().astype(np.float64)
        self.reframe_banned = [
            banned[index] for index in reframe["suite_idx"].to_list()
        ]
        references = mass_corrections(
            labelled_spectra(self.config).filter(
                pl.col("structure").is_in(
                    [item for item in self.reframe_structures if item >= 0]
                ),
                pl.col("count") > 0,
            )
        ).sort("row")
        self.ref_rows = references["row"].to_numpy().astype(np.int64)
        self.ref_owners = references["structure"].to_numpy().astype(np.int32)
        same_instrument = references["timstof"].to_numpy() > 0.5
        self.reframe_cross_banned = [
            np.concatenate(
                [own, self.ref_rows[same_instrument & (self.ref_owners == structure)]]
            ).astype(np.int64)
            for own, structure in zip(
                self.reframe_banned, self.reframe_structures, strict=True
            )
        ]
        self.reframe_cross = np.isin(
            self.reframe_structures, self.ref_owners[~same_instrument]
        )
        mzs = np.load(self.config.spectra_dir / MZS, mmap_mode="r")
        heights = np.load(self.config.spectra_dir / INTENSITIES, mmap_mode="r")
        shifts = references["precursor_shift"].to_numpy()
        self.ref_arrays = SpectrumArrays(
            mzs=np.asarray(mzs[self.ref_rows]),
            intensities=np.asarray(heights[self.ref_rows]),
            counts=references["count"].to_numpy(),
            precursors=(references["precursor_mz"].to_numpy() + shifts).astype(
                np.float32
            ),
            energies=references["energy"].to_numpy(),
            energy_spans=references["energy_span"].to_numpy(),
            signal_levels=references["signal_level"].to_numpy(),
            timstof=references["timstof"].to_numpy(),
            adducts=references["adduct_id"].to_numpy(),
            peak_shifts=references["peak_shift"].to_numpy(),
        )

    def _load_reframe_w1_candidates(self) -> None:
        reframe = self.meta.with_row_index("global_idx").filter(
            (pl.col("subset") == REFRAME) & ~pl.col("massspecgym_train")
        )
        self.w1_indices = reframe["global_idx"].to_numpy().astype(np.int64)
        labelled = pl.read_parquet(
            self.config.structures_dir / STRUCTURES, columns=["metric_key", "mass"]
        )
        labelled_fps = np.load(self.config.structures_dir / FINGERPRINTS, mmap_mode="r")
        labelled_keys = labelled["metric_key"].to_numpy()
        graph_bits = BitGaps(self.config.pretraining_dir, self.bits)
        extra_bits = BitGaps(self.config.retrieval_dir / ROWS, self.bits)
        pool_masses = np.load(self.prepared_root / "bench-ext" / POOL_MASSES)
        if len(pool_masses) != len(graph_bits.gap_offsets) - 1:
            raise ValueError(
                f"{POOL_MASSES} does not match {self.config.pretraining_dir}"
            )
        sources = []
        for masses, decode in (
            (labelled["mass"].to_numpy(), lambda ids: np.asarray(labelled_fps[ids])),
            (pool_masses, lambda ids: packed_rows(graph_bits, ids)),
            (
                np.load(self.config.retrieval_dir / ROWS / MASSES),
                lambda ids: packed_rows(extra_bits, ids),
            ),
        ):
            order = np.argsort(masses, kind="stable")
            sources.append((masses[order], order, decode))
        self.w1_candidates = []
        for index, mass, key, structure in zip(
            self.w1_indices.tolist(),
            reframe["query_mass"].to_list(),
            reframe["metric_key"].to_list(),
            reframe["structure"].to_list(),
            strict=True,
        ):
            truth = (
                np.asarray(labelled_fps[structure])
                if structure >= 0
                else np.packbits(self.fingerprints[index] > 0)
            )
            parts = []
            for place, (sorted_masses, order, decode) in enumerate(sources):
                low, high = window(sorted_masses, np.array([mass]), self.tolerance)
                ids = np.sort(order[low[0] : high[0]])
                if place == 0:
                    ids = ids[(ids != structure) & (labelled_keys[ids] != key)]
                if len(ids):
                    parts.append(decode(ids))
            decoys = np.concatenate(parts or [truth[None][:0]])
            decoys = np.unique(decoys[(decoys != truth).any(axis=1)], axis=0)
            self.w1_candidates.append(np.concatenate([truth[None], decoys]))

    def reframe_w0(
        self,
        encoder,
        queries: torch.Tensor,
        query_molecules: np.ndarray,
        device: torch.device,
    ) -> tuple[float, float]:
        memory = encoder.memory
        places = self.reframe_place[query_molecules]
        chosen = torch.from_numpy(places >= 0).to(device)
        molecules = torch.from_numpy(places).to(device)[chosen]
        rows = torch.from_numpy(self.ref_rows).to(device)
        owners = torch.from_numpy(self.ref_owners).to(device)
        kept = memory.embeddings[rows].clone(), memory.owners[rows].clone()
        try:
            for start in range(0, len(rows), REFERENCE_BATCH):
                stop = min(start + REFERENCE_BATCH, len(rows))
                positions = np.arange(start, stop)
                batch = batch_to(
                    spectrum_tensors(self.ref_arrays, positions, positions), device
                )
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    precursor = encoder.backbone_tokens(batch)[3]
                memory.embeddings[rows[start:stop]] = memory.encode(precursor).to(
                    memory.embeddings.dtype
                )
                memory.owners[rows[start:stop]] = owners[start:stop]
            index = ExcludingSpectralIndex(memory, self.tolerance)
            exact, cross = (
                self.reciprocal_ranks(
                    index.excluding(
                        queries[chosen], molecules, self.reframe_masses, W0_TOP, banned
                    )
                )
                for banned in (self.reframe_banned, self.reframe_cross_banned)
            )
        finally:
            memory.embeddings[rows], memory.owners[rows] = kept
        return float(exact.mean()), float(cross[self.reframe_cross].mean())

    def reciprocal_ranks(self, found: list[tuple[list, list]]) -> np.ndarray:
        return np.array(
            [
                1.0 / (1 + listed.index(truth)) if truth in listed else 0.0
                for (listed, _), truth in zip(
                    found, self.reframe_structures, strict=True
                )
            ]
        )

    def reframe_w1(self, memory, logits: torch.Tensor, device: torch.device) -> float:
        probabilities = logits[self.w1_indices].to(device).sigmoid()
        probabilities = probabilities.clamp(EPSILON, 1 - EPSILON)
        log_odds = probabilities.log() - (1 - probabilities).log()
        hits = []
        for odds, packed in zip(log_odds, self.w1_candidates, strict=True):
            scores = torch.cat(
                [
                    unpacked(
                        torch.from_numpy(packed[start : start + CANDIDATE_CHUNK]).to(
                            device
                        ),
                        memory.shifts,
                        self.bits,
                    )
                    @ odds
                    for start in range(0, len(packed), CANDIDATE_CHUNK)
                ]
            )
            hits.append(int((scores[1:] >= scores[0]).sum()) < W1_TOP)
        return float(np.mean(hits))

    @torch.inference_mode()
    def evaluate(self, model, device: torch.device) -> dict:
        started = time.perf_counter()
        training = model.training
        model.eval()
        encoder = model.encoder
        memory = encoder.memory
        n = self.meta.height
        all_logits = np.empty((n, self.bits), dtype=np.float32)
        all_queries = []
        all_query_mols = []
        formula_top1 = np.zeros(n, dtype=np.float32)
        formula_top5 = np.zeros(n, dtype=np.float32)
        formula_head_top1 = np.zeros(n, dtype=np.float32)
        chain_spec = CHAINS["listfree"]
        masses_all = self.meta["query_mass"].to_numpy().astype(np.float64)
        structs_all = self.meta["structure"].to_numpy().astype(np.int64)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            for start in range(0, n, OOD_BATCH):
                end = min(start + OOD_BATCH, n)
                pos_lists = self.positions[start:end]
                flat = np.concatenate(pos_lists)
                raw = spectrum_tensors(self.arrays, flat, flat)
                filtered_counts = (raw["mzs"] > 0).sum(dim=1).numpy()
                batch = batch_to(raw, device)
                sizes = [len(p) for p in pos_lists]
                owners = np.repeat(np.arange(len(pos_lists)), sizes)
                batch["spectrum_molecule"] = torch.from_numpy(owners).to(device)
                batch |= token_layout(filtered_counts, owners, len(pos_lists))
                own_structs = structs_all[start:end]
                batch["spectrum_structures"] = torch.from_numpy(own_structs[owners]).to(
                    device
                )
                spectrum, _, logits, votes, _ = encoder.encode_molecule(batch)
                _, _, _, precursor = encoder.backbone_tokens(batch)
                all_queries.append(memory.encode(precursor).float())
                all_query_mols.append(owners + start)
                all_logits[start:end] = logits.float().cpu().numpy()
                summaries = spectrum.summary()
                m_t = torch.tensor(
                    masses_all[start:end], dtype=torch.float64, device=device
                )
                keys, errors, rest = candidate_keys(chain_spec, m_t, self.tolerance)
                decoded, totals = model.formula_chain.decode(
                    summaries, spectrum.values, spectrum.padding, keys, errors, rest
                )
                dec_np, tot_np = decoded.cpu().numpy(), totals.cpu().numpy()
                for loc in range(end - start):
                    alive = tot_np[loc] > DEAD / 2
                    r_vote = formula_rank(
                        decoded_ranked(
                            dec_np[loc][alive],
                            tot_np[loc][alive],
                            None if votes is None else votes[loc],
                        )[0],
                        self.formulas[start + loc],
                    )
                    r_head = formula_rank(
                        decoded_ranked(dec_np[loc][alive], tot_np[loc][alive], None)[0],
                        self.formulas[start + loc],
                    )
                    formula_top1[start + loc] = float(r_vote == 0)
                    formula_top5[start + loc] = float(0 <= r_vote < FORMULA_LIST)
                    formula_head_top1[start + loc] = float(r_head == 0)

        logits_t = torch.from_numpy(all_logits)
        truth_t = torch.from_numpy(self.fingerprints)
        chosen = logits_t.topk(PRECISION_BITS, dim=1).indices
        hits = truth_t.gather(1, chosen)
        on_bits = truth_t.sum(dim=1).clamp(min=1)
        bit_prec = hits.mean(dim=1).numpy()
        bit_rec = (hits.sum(dim=1) / on_bits).numpy()
        rare = (memory.marginal().cpu() < RARE_BIT).float()
        rare_bits = (truth_t * rare).sum(dim=1)
        rare_rec = ((hits * rare[chosen]).sum(dim=1) / rare_bits.clamp(min=1)).numpy()
        bit_bce = (
            F.binary_cross_entropy_with_logits(logits_t, truth_t, reduction="none")
            .mean(dim=1)
            .numpy()
        )

        valid = self.valid
        subsets = self.meta["subset"].to_numpy()
        out = {
            "ood/formula_top1": float(formula_top1[valid].mean()),
            "ood/formula_top5": float(formula_top5[valid].mean()),
            "ood/formula_head_top1": float(formula_head_top1[valid].mean()),
            "ood/bit_recall": float(bit_rec[valid].mean()),
            "ood/bit_precision": float(bit_prec[valid].mean()),
            "ood/rare_recall": float(rare_rec[valid & (rare_bits.numpy() > 0)].mean()),
            "ood/bit_bce": float(bit_bce[valid].mean()),
            "ood/score": float(
                0.5 * formula_top1[valid].mean() + 0.5 * bit_rec[valid].mean()
            ),
        }
        if self.reframe_structures:
            out["ood/reframe_w0_mrr"], out["ood/reframe_w0_cross_mrr"] = (
                self.reframe_w0(
                    encoder,
                    torch.cat(all_queries),
                    np.concatenate(all_query_mols),
                    device,
                )
            )
            out["ood/reframe_w1_hit100"] = self.reframe_w1(memory, logits_t, device)
        for label in SUBSETS:
            m = valid & (subsets == label)
            if not m.any():
                continue
            tag = label.replace("-", "_")
            out[f"ood/{tag}_formula_top1"] = float(formula_top1[m].mean())
            out[f"ood/{tag}_bit_recall"] = float(bit_rec[m].mean())
            out[f"ood/{tag}_bit_bce"] = float(bit_bce[m].mean())
        model.train(training)
        out["ood/seconds"] = round(time.perf_counter() - started, 2)
        return out


def packed_rows(store: BitGaps, ids: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            np.packbits(
                store.fingerprints(ids[start : start + CANDIDATE_CHUNK]) > 0, axis=1
            )
            for start in range(0, len(ids), CANDIDATE_CHUNK)
        ]
    )


def unpacked(packed: torch.Tensor, shifts: torch.Tensor, bits: int) -> torch.Tensor:
    return ((packed.unsqueeze(-1) >> shifts) & 1).flatten(-2)[:, :bits].float()


class EncoderOODCallback(L.Callback):
    def __init__(
        self,
        config: ExperimentConfig,
        output: Path,
        patience: int = 2,
    ):
        self.evaluator = EncoderOODEvaluator(config)
        self.output = output
        self.patience = patience
        self.history: list[float] = []

    def state_dict(self) -> dict:
        return {"history": self.history}

    def load_state_dict(self, state_dict: dict) -> None:
        self.history = list(state_dict["history"])

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        refresh_memory(pl_module.model.encoder, trainer.datamodule.bank_set)
        metrics = self.evaluator.evaluate(pl_module.model, pl_module.device)
        for k, v in metrics.items():
            pl_module.log(k, v, sync_dist=False)
        record = {
            "epoch": int(trainer.current_epoch),
            "step": int(trainer.global_step),
        } | metrics
        with (self.output / "ood-reads.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"[OOD ep={record['epoch']}] f_top1={metrics['ood/formula_top1']:.4f} "
            f"bit_rec={metrics['ood/bit_recall']:.4f} bce={metrics['ood/bit_bce']:.5f} "
            f"rf_W0={metrics.get('ood/reframe_w0_mrr', float('nan')):.4f} "
            f"rf_W0x={metrics.get('ood/reframe_w0_cross_mrr', float('nan')):.4f} "
            f"rf_W1@100={metrics.get('ood/reframe_w1_hit100', float('nan')):.4f} "
            f"({metrics['ood/seconds']:.1f}s)",
            flush=True,
        )
        score = metrics["ood/score"]
        self.history.append(score)
        best = max(self.history)
        if len(self.history) > self.patience and all(
            x < best for x in self.history[-self.patience :]
        ):
            print(
                f"[OOD early-stop] epoch={record['epoch']} best={best:.5f}",
                flush=True,
            )
            trainer.should_stop = True
