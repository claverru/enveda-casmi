import gc
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from torch.utils.data import Dataset, Sampler

from enveda_casmi.ranking.cleavage import (
    FRAGMENTS,
    GRAPH_SCALARS,
    PEAKS,
    POINTWISE_PHYSICS,
    PPM,
    PPM_CLIP,
    Cleavage,
    Peaks,
    cut_endpoints,
    fragment_scalars,
    match_topk_and_hits,
    precursor_survival,
    query_peaks,
    tolerance,
)
from enveda_casmi.ranking.contrastive_data import EXCLUDED_FILE, packed_width
from enveda_casmi.ranking.dataset import (
    ENERGY_DROPOUT,
    ITEMS,
    JITTER,
    MAX_SPECTRA,
    MISSING_ENERGY,
    SINGLE_SHARE,
    SPECTRUM_ARRAYS,
    STRUCTURES,
)
from enveda_casmi.rl.env import (
    BRANCH_HYPER,
    BRANCH_SWITCH,
    BRANCH_TRANSFER,
    BRANCH_UNIT,
    BRANCH_WAVESWAP,
    BRANCH_XFORM,
    NUM_BRANCHES,
    XFORM_GLOBAL_DIM,
    XFORM_MS2_ATOM_DIM,
    Action,
    GraphState,
    _load_lib,
    analyze_state,
    apply_action,
    augment_kekule_6rings,
    cleave_fast,
    compute_hydrogens,
    expand_symmetry_targets,
    formula_and_ihd,
    formula_delta_mass,
    formula_residual_vec,
    graph_arrays_from_mol,
    graph_arrays_from_smiles,
    pair_tables,
    permute_graph,
    sample_tier0_example,
    sample_tier1a_example,
    sample_tier2_example,
    sample_xform_example,
    tautomer_wl3_hashes,
    unpack_action,
    wl2_jaccard,
    wl_kekule_invariant,
)
from enveda_casmi.rl.fp import (
    FP_ATOM_DIM,
    FP_EDGE_DIM,
    FP_GLOBAL_DIM,
    FP_MISS_K,
    FP_MOTIF_DIM,
    compute_fp_features,
    perturb_fp_probs,
)
from enveda_casmi.rl.motifs import NUM_MOTIFS
from enveda_casmi.rl.v15_grammar import (
    op_bond_order_shifts,
    op_bridge_and_pendant,
    prepare_kekule,
)

RDLogger.DisableLog("rdApp.*")

WIDTH_BUCKET_STEP = 8


def _extract_graphs_chunk(
    chunk: list[tuple[int, str, str, bool]],
) -> list[tuple[int, bytes, bytes, int, bytes, list[int]]]:
    out: list[tuple[int, bytes, bytes, int, bytes, list[int]]] = []
    for gid, smi, ik14, need_taut in chunk:
        arr = graph_arrays_from_smiles(smi)
        if arr is None:
            continue
        atoms, bonds, _ = arr
        hres = compute_hydrogens(atoms, bonds)
        if hres is None:
            continue
        wl3, _, _ = wl_kekule_invariant(atoms, bonds, hres[1])
        us, vs = np.nonzero(np.triu(bonds, 1))
        ords = bonds[us, vs]
        triples = np.stack(
            [us.astype(np.uint8), vs.astype(np.uint8), ords.astype(np.uint8)], axis=1
        )
        tauts = sorted(tautomer_wl3_hashes(smi, max_tautomers=16)) if need_taut else []
        ik_bytes = ik14[:14].ljust(14, "A").encode("ascii", errors="ignore")[:14]
        out.append((gid, atoms.tobytes(), triples.tobytes(), wl3, ik_bytes, tauts))
    return out


def _count_wl2_chunk(smiles_list: list[str]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for smi in smiles_list:
        arr = graph_arrays_from_smiles(smi)
        if arr is None:
            continue
        atoms, bonds, _ = arr
        hres = compute_hydrogens(atoms, bonds)
        if hres is None:
            continue
        _, wl2, _ = wl_kekule_invariant(atoms, bonds, hres[1])
        for h in np.unique(wl2).tolist():
            counts[int(h)] += 1
    return counts


def _build_tier1b_start(
    truth_mol: Chem.Mol,
    truth_wl3: int,
    truth_tauts: set[int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray] | None:
    smi = Chem.MolToSmiles(truth_mol)
    prep = prepare_kekule(smi)
    if prep is None:
        return None
    work, arom_mol, _, target_formula, orbits, seed_sizes, seed_bridged = prep
    cands: list[Chem.Mol] = []
    for item in op_bond_order_shifts(
        work,
        arom_mol,
        target_formula,
        orbits,
        seed_sizes,
        seed_bridged,
        return_mols=True,
    ):
        if len(item) == 3 and item[2] is not None:
            cands.append(item[2])
    for item in op_bridge_and_pendant(
        work,
        target_formula,
        orbits,
        seed_sizes,
        seed_bridged,
        return_mols=True,
        arom_mol=arom_mol,
    ):
        if len(item) == 3 and item[2] is not None:
            cands.append(item[2])
    if not cands:
        return None
    order = rng.permutation(len(cands))
    for idx in order.tolist():
        arr = graph_arrays_from_mol(cands[idx])
        if arr is None:
            continue
        atoms, bonds, _ = arr
        hres = compute_hydrogens(atoms, bonds)
        if hres is None:
            continue
        gh, _, _ = wl_kekule_invariant(atoms, bonds, hres[1])
        if gh == truth_wl3 or gh in truth_tauts:
            continue
        try:
            st = analyze_state(atoms, bonds)
        except ValueError:
            continue
        if st.n_transfers == 0 and len(st.switches) == 0:
            continue
        pa, pb, _ = permute_graph(atoms, bonds, rng)
        return pa, pb
    return None


def _pack_graph_list(
    graphs: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    atom_parts: list[np.ndarray] = []
    bond_parts: list[np.ndarray] = []
    atom_off = [0]
    bond_off = [0]
    for a, b in graphs:
        atom_parts.append(a.astype(np.uint8))
        us, vs = np.nonzero(np.triu(b, 1))
        ords = b[us, vs]
        tri = np.stack(
            [us.astype(np.uint8), vs.astype(np.uint8), ords.astype(np.uint8)], axis=1
        )
        bond_parts.append(tri)
        atom_off.append(atom_off[-1] + len(a))
        bond_off.append(bond_off[-1] + len(tri))
    atoms_arr = (
        np.concatenate(atom_parts) if atom_parts else np.zeros(0, dtype=np.uint8)
    )
    bonds_arr = (
        np.concatenate(bond_parts, axis=0)
        if bond_parts
        else np.zeros((0, 3), dtype=np.uint8)
    )
    return (
        atoms_arr,
        np.asarray(atom_off, dtype=np.int64),
        bonds_arr,
        np.asarray(bond_off, dtype=np.int64),
    )


def prepare_rl_cache(
    data_dir: Path,
    out_dir: Path,
    max_train_rivals: int = 4,
    max_val_rivals: int = 16,
    motif_sample: int = 600_000,
    motif_min_count: int = 5,
    workers: int = 4,
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = pl.read_parquet(data_dir / ITEMS)
    excluded = set(pl.read_parquet(data_dir / EXCLUDED_FILE)["key"].to_list())
    train_df = items.filter(pl.col("split") == "train")
    val_df = items.filter(pl.col("split") == "validation")

    tr_truths = set(train_df["truth"].to_list())
    va_truths = set(val_df["truth"].to_list())
    all_truths = tr_truths | va_truths
    tr_rivals = set(
        train_df.select(pl.col("rivals").list.head(max_train_rivals).explode())[
            "rivals"
        ]
        .drop_nulls()
        .to_list()
    )
    va_rivals = set(
        val_df.select(pl.col("rivals").list.head(max_val_rivals).explode())["rivals"]
        .drop_nulls()
        .to_list()
    )
    needed_ids = sorted(all_truths | tr_rivals | va_rivals)

    structs = pl.read_parquet(data_dir / STRUCTURES)
    needed_sub = structs[needed_ids]
    needed_smiles = needed_sub["smiles"].to_list()
    needed_keys = needed_sub["key"].to_list()
    del needed_sub

    rng = np.random.default_rng(seed)
    doc_mask = structs["documented"].to_numpy()
    doc_ids = np.flatnonzero(doc_mask)
    draw_n = min(len(doc_ids), int(motif_sample * 1.15))
    picked_doc = np.sort(rng.choice(doc_ids, size=draw_n, replace=False))
    doc_sub = structs[picked_doc.tolist()]
    doc_keys = doc_sub["key"].to_list()
    doc_smiles_all = doc_sub["smiles"].to_list()
    motif_smiles_pool = [
        smi
        for k, smi in zip(doc_keys, doc_smiles_all, strict=True)
        if k not in excluded
    ]
    if len(motif_smiles_pool) > motif_sample:
        keep_idx = rng.choice(
            len(motif_smiles_pool), size=motif_sample, replace=False
        )
        motif_smiles = [motif_smiles_pool[i] for i in keep_idx.tolist()]
    else:
        motif_smiles = motif_smiles_pool
    del doc_sub, doc_keys, doc_smiles_all, motif_smiles_pool, structs
    gc.collect()

    _load_lib()
    mp_ctx = multiprocessing.get_context("spawn")

    tasks = [
        (old_id, smi, ik, old_id in all_truths)
        for old_id, smi, ik in zip(needed_ids, needed_smiles, needed_keys, strict=True)
    ]
    del needed_smiles, needed_keys
    chunk_size = 4096
    chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]
    del tasks

    extracted: list[tuple[int, bytes, bytes, int, bytes, list[int]]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        for part in pool.map(_extract_graphs_chunk, chunks):
            extracted.extend(part)
    del chunks
    gc.collect()

    old_to_new: dict[int, int] = {}
    atom_chunks: list[np.ndarray] = []
    bond_chunks: list[np.ndarray] = []
    atom_offsets = [0]
    bond_offsets = [0]
    wl3_list: list[int] = []
    ik14_list: list[bytes] = []
    taut_map: dict[int, list[int]] = {}

    for new_gid, (old_id, ab, bb, wl3, ikb, tauts) in enumerate(extracted):
        old_to_new[old_id] = new_gid
        a_arr = np.frombuffer(ab, dtype=np.uint8)
        b_arr = np.frombuffer(bb, dtype=np.uint8).reshape(-1, 3)
        atom_chunks.append(a_arr)
        bond_chunks.append(b_arr)
        atom_offsets.append(atom_offsets[-1] + len(a_arr))
        bond_offsets.append(bond_offsets[-1] + len(b_arr))
        wl3_list.append(wl3)
        ik14_list.append(ikb)
        if tauts:
            taut_map[new_gid] = tauts
    del extracted
    gc.collect()

    np.save(out_dir / "graph_atoms.npy", np.concatenate(atom_chunks))
    np.save(out_dir / "graph_atom_offsets.npy", np.asarray(atom_offsets, dtype=np.int64))
    np.save(out_dir / "graph_bonds.npy", np.concatenate(bond_chunks, axis=0))
    np.save(out_dir / "graph_bond_offsets.npy", np.asarray(bond_offsets, dtype=np.int64))
    np.save(out_dir / "graph_wl3.npy", np.asarray(wl3_list, dtype=np.uint64))
    ik14_arr = np.frombuffer(b"".join(ik14_list), dtype=np.uint8).reshape(-1, 14)
    np.save(out_dir / "graph_ik14.npy", ik14_arr)
    del atom_chunks, bond_chunks, ik14_list

    n_graphs = len(wl3_list)
    taut_hashes: list[int] = []
    taut_offsets = np.zeros(n_graphs + 1, dtype=np.int64)
    for gid in range(n_graphs):
        ts = taut_map.get(gid)
        if ts:
            taut_hashes.extend(ts)
        taut_offsets[gid + 1] = len(taut_hashes)
    np.save(out_dir / "truth_taut_hashes.npy", np.asarray(taut_hashes, dtype=np.uint64))
    np.save(out_dir / "truth_taut_offsets.npy", taut_offsets)
    del taut_map, taut_hashes

    motif_chunks = [
        motif_smiles[i : i + 8192] for i in range(0, len(motif_smiles), 8192)
    ]
    del motif_smiles
    total_counts: Counter[int] = Counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        for c in pool.map(_count_wl2_chunk, motif_chunks):
            total_counts.update(c)
    del motif_chunks
    kept_motifs = sorted(h for h, cnt in total_counts.items() if cnt >= motif_min_count)
    motif_arr = np.asarray(kept_motifs, dtype=np.uint64)
    np.save(out_dir / "wl2_motif_hashes.npy", motif_arr)
    del total_counts, kept_motifs
    gc.collect()

    def remap_items(df: pl.DataFrame, max_r: int) -> pl.DataFrame:
        rows = []
        for row in df.iter_rows(named=True):
            tid = old_to_new.get(int(row["truth"]))
            if tid is None:
                continue
            rivals = [
                old_to_new[int(r)]
                for r in row["rivals"][:max_r]
                if int(r) in old_to_new and old_to_new[int(r)] != tid
            ]
            rows.append(
                {
                    "truth_gid": tid,
                    "rival_gids": rivals,
                    "metric_key": str(row["metric_key"]),
                    "coconut": bool(row["coconut"]),
                    "atoms": int(row["atoms"]),
                    "spectra_start": int(row["spectra_start"]),
                    "spectra_count": int(row["spectra_count"]),
                    "weight": float(row["weight"]),
                }
            )
        return pl.DataFrame(
            rows,
            schema={
                "truth_gid": pl.Int32,
                "rival_gids": pl.List(pl.Int32),
                "metric_key": pl.String,
                "coconut": pl.Boolean,
                "atoms": pl.Int16,
                "spectra_start": pl.Int64,
                "spectra_count": pl.Int32,
                "weight": pl.Float32,
            },
        )

    tr_out = remap_items(train_df, max_train_rivals)
    va_out = remap_items(val_df, max_val_rivals)
    tr_out.write_parquet(out_dir / "train_items.parquet")
    va_out.write_parquet(out_dir / "val_items.parquet")

    spec_link = out_dir / "spectra"
    if not spec_link.exists():
        spec_link.symlink_to((data_dir / "spectra").resolve())

    cache = CompactRLCache(out_dir)
    suites_rng = np.random.default_rng(seed + 101)
    coco_idxs = np.flatnonzero(va_out["coconut"].to_numpy()).tolist()
    non_coco_idxs = np.flatnonzero(~va_out["coconut"].to_numpy()).tolist()

    def balanced_indices(per_kind: int) -> list[int]:
        return [
            idx
            for pair in zip(coco_idxs[:per_kind], non_coco_idxs[:per_kind], strict=False)
            for idx in pair
        ]

    suite_data: dict[str, np.ndarray] = {}

    t1a_items: list[int] = []
    t1a_graphs: list[tuple[np.ndarray, np.ndarray]] = []
    for v_idx in balanced_indices(256):
        tid = int(va_out["truth_gid"][v_idx])
        st = cache.get_state(tid)
        ex = sample_tier1a_example(
            st,
            suites_rng,
            motif_table=cache.motif_table,
            tautomer_hashes=cache.get_tautomer_hashes(tid),
        )
        if ex is None:
            continue
        t1a_items.append(v_idx)
        t1a_graphs.append((ex[0].atoms, ex[0].bonds))
    a, ao, b, bo = _pack_graph_list(t1a_graphs)
    suite_data["tier1a_items"] = np.asarray(t1a_items, dtype=np.int32)
    suite_data["tier1a_atoms"] = a
    suite_data["tier1a_atom_off"] = ao
    suite_data["tier1a_bonds"] = b
    suite_data["tier1a_bond_off"] = bo

    t1b_items: list[int] = []
    t1b_graphs: list[tuple[np.ndarray, np.ndarray]] = []
    for v_idx in balanced_indices(200):
        if len(t1b_items) >= 256:
            break
        tid = int(va_out["truth_gid"][v_idx])
        st = cache.get_state(tid)
        mol = st.to_rdkit_mol()
        if mol is None:
            continue
        res = _build_tier1b_start(
            mol, st.wl3_ki, cache.get_tautomer_hashes(tid), suites_rng
        )
        if res is None:
            continue
        t1b_items.append(v_idx)
        t1b_graphs.append(res)
    if not t1b_items:
        raise RuntimeError("tier1b validation suite is empty")
    a, ao, b, bo = _pack_graph_list(t1b_graphs)
    suite_data["tier1b_items"] = np.asarray(t1b_items, dtype=np.int32)
    suite_data["tier1b_atoms"] = a
    suite_data["tier1b_atom_off"] = ao
    suite_data["tier1b_bonds"] = b
    suite_data["tier1b_bond_off"] = bo

    for d in (1, 2, 4):
        t2_items: list[int] = []
        t2_graphs: list[tuple[np.ndarray, np.ndarray]] = []
        for v_idx in balanced_indices(128):
            tid = int(va_out["truth_gid"][v_idx])
            st = cache.get_state(tid)
            ex = sample_tier2_example(
                st,
                d,
                suites_rng,
                motif_table=cache.motif_table,
                tautomer_hashes=cache.get_tautomer_hashes(tid),
            )
            if ex is None or ex[3] != d:
                continue
            t2_items.append(v_idx)
            t2_graphs.append((ex[0].atoms, ex[0].bonds))
        a, ao, b, bo = _pack_graph_list(t2_graphs)
        suite_data[f"tier2_d{d}_items"] = np.asarray(t2_items, dtype=np.int32)
        suite_data[f"tier2_d{d}_atoms"] = a
        suite_data[f"tier2_d{d}_atom_off"] = ao
        suite_data[f"tier2_d{d}_bonds"] = b
        suite_data[f"tier2_d{d}_bond_off"] = bo

    t3_items: list[int] = []
    t3_graphs: list[tuple[np.ndarray, np.ndarray]] = []
    for v_idx in balanced_indices(160):
        if len(t3_items) >= 256:
            break
        tid = int(va_out["truth_gid"][v_idx])
        tauts = cache.get_tautomer_hashes(tid)
        rivals = va_out["rival_gids"][v_idx]
        if rivals is None or len(rivals) == 0:
            continue
        picked_r = None
        for r in rivals:
            rgid = int(r)
            if int(cache.wl3[rgid]) not in tauts:
                picked_r = rgid
                break
        if picked_r is None:
            continue
        ra, rb = cache.get_graph(picked_r)
        pa, pb, _ = permute_graph(ra, rb, suites_rng)
        t3_items.append(v_idx)
        t3_graphs.append((pa, pb))
    a, ao, b, bo = _pack_graph_list(t3_graphs)
    suite_data["tier3_items"] = np.asarray(t3_items, dtype=np.int32)
    suite_data["tier3_atoms"] = a
    suite_data["tier3_atom_off"] = ao
    suite_data["tier3_bonds"] = b
    suite_data["tier3_bond_off"] = bo

    np.savez(out_dir / "val_suites.npz", **suite_data)

    manifest = {
        "source": str(data_dir),
        "n_graphs": n_graphs,
        "n_train_items": int(tr_out.height),
        "n_val_items": int(va_out.height),
        "n_motif_hashes": len(motif_arr),
        "suites": {
            "tier1a": len(t1a_items),
            "tier1b": len(t1b_items),
            "tier2_d1": len(suite_data["tier2_d1_items"]),
            "tier2_d2": len(suite_data["tier2_d2_items"]),
            "tier2_d4": len(suite_data["tier2_d4_items"]),
            "tier3": len(t3_items),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class CompactRLCache:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.atoms = np.load(self.directory / "graph_atoms.npy", mmap_mode="r")
        self.atom_off = np.load(
            self.directory / "graph_atom_offsets.npy", mmap_mode="r"
        )
        self.bonds = np.load(self.directory / "graph_bonds.npy", mmap_mode="r")
        self.bond_off = np.load(
            self.directory / "graph_bond_offsets.npy", mmap_mode="r"
        )
        self.wl3 = np.load(self.directory / "graph_wl3.npy", mmap_mode="r")
        self.ik14 = np.load(self.directory / "graph_ik14.npy", mmap_mode="r")
        self.taut_hashes = np.load(
            self.directory / "truth_taut_hashes.npy", mmap_mode="r"
        )
        self.taut_off = np.load(
            self.directory / "truth_taut_offsets.npy", mmap_mode="r"
        )
        self.motif_table = np.load(
            self.directory / "wl2_motif_hashes.npy", mmap_mode="r"
        )
        fp_path = self.directory / "fp_oof_probs.npy"
        self._fp_probs = (
            np.load(fp_path, mmap_mode="r") if fp_path.exists() else None
        )
        self._train_fp_idx = (
            np.load(self.directory / "train_fp_idx.npy")
            if (self.directory / "train_fp_idx.npy").exists()
            else None
        )
        self._val_fp_idx = (
            np.load(self.directory / "val_fp_idx.npy")
            if (self.directory / "val_fp_idx.npy").exists()
            else None
        )
        self._spectra: dict[str, np.ndarray] | None = None
        self._suites: dict[str, np.ndarray] | None = None

    def get_fp(self, split: str, item_idx: int) -> np.ndarray | None:
        if self._fp_probs is None:
            return None
        idx_arr = self._train_fp_idx if split == "train" else self._val_fp_idx
        if idx_arr is None:
            return None
        slot = int(idx_arr[item_idx])
        if slot < 0:
            return None
        return self._fp_probs[slot].astype(np.float32)

    def spectra_arrays(self) -> dict[str, np.ndarray]:
        if self._spectra is None:
            folder = self.directory / "spectra"
            self._spectra = {
                name: np.load(folder / f"{name}.npy", mmap_mode="r")
                for name in SPECTRUM_ARRAYS
            }
        return self._spectra

    def get_graph(self, gid: int) -> tuple[np.ndarray, np.ndarray]:
        a0, a1 = int(self.atom_off[gid]), int(self.atom_off[gid + 1])
        b0, b1 = int(self.bond_off[gid]), int(self.bond_off[gid + 1])
        atoms = np.array(self.atoms[a0:a1], dtype=np.uint8, copy=True)
        n = len(atoms)
        dense = np.zeros((n, n), dtype=np.uint8)
        if b1 > b0:
            tri = self.bonds[b0:b1]
            dense[tri[:, 0], tri[:, 1]] = tri[:, 2]
            dense[tri[:, 1], tri[:, 0]] = tri[:, 2]
        return atoms, dense

    def get_state(self, gid: int) -> GraphState:
        a, b = self.get_graph(gid)
        return analyze_state(a, b)

    def get_tautomer_hashes(self, gid: int) -> set[int]:
        s0, s1 = int(self.taut_off[gid]), int(self.taut_off[gid + 1])
        out = {int(self.wl3[gid])}
        if s1 > s0:
            out.update(int(x) for x in self.taut_hashes[s0:s1].tolist())
        return out

    def get_spectra(
        self,
        start: int,
        count: int,
        training: bool,
        rng: np.random.Generator,
        blind: bool = False,
    ) -> dict[str, np.ndarray]:
        arrays = self.spectra_arrays()
        rows = np.arange(start, start + count)
        if not training:
            rows = rows[:MAX_SPECTRA]
        else:
            if rng.random() < SINGLE_SHARE or count == 1:
                wanted = 1
            else:
                wanted = int(rng.integers(2, MAX_SPECTRA + 1))
            rows = np.sort(rng.choice(rows, min(wanted, count), replace=False))
        found = {name: np.array(arrays[name][rows]) for name in SPECTRUM_ARRAYS}
        width = max(1, int((found["mzs"] > 0).sum(axis=1).max()))
        found["mzs"] = found["mzs"][:, :width]
        found["intensities"] = found["intensities"][:, :width]
        if training and not blind:
            jitter = rng.uniform(1 - JITTER, 1 + JITTER, found["intensities"].shape)
            found["intensities"] = (found["intensities"] * jitter).astype(np.float32)
            dropped = rng.random(len(rows)) < ENERGY_DROPOUT
            found["energies"] = np.where(
                dropped, MISSING_ENERGY, found["energies"]
            ).astype(np.float32)
            found["spans"] = np.where(dropped, 0.0, found["spans"]).astype(np.float32)
        if blind:
            empty = np.zeros((len(rows), 1), np.float32)
            found["mzs"] = empty
            found["intensities"] = empty
        return found

    def load_suite(self, name: str) -> list[tuple[int, np.ndarray, np.ndarray]]:
        if self._suites is None:
            self._suites = dict(np.load(self.directory / "val_suites.npz"))
        items = self._suites[f"{name}_items"]
        atoms = self._suites[f"{name}_atoms"]
        ao = self._suites[f"{name}_atom_off"]
        bonds = self._suites[f"{name}_bonds"]
        bo = self._suites[f"{name}_bond_off"]
        out: list[tuple[int, np.ndarray, np.ndarray]] = []
        for i in range(len(items)):
            a = atoms[int(ao[i]) : int(ao[i + 1])].copy()
            n = len(a)
            dense = np.zeros((n, n), dtype=np.uint8)
            tri = bonds[int(bo[i]) : int(bo[i + 1])]
            if len(tri):
                dense[tri[:, 0], tri[:, 1]] = tri[:, 2]
                dense[tri[:, 1], tri[:, 0]] = tri[:, 2]
            out.append((int(items[i]), a, dense))
        return out


def spectrum_peaks_and_survival(
    spectra: dict[str, np.ndarray],
) -> tuple[Peaks, np.ndarray]:
    survival = precursor_survival(
        spectra["mzs"], spectra["intensities"], spectra["precursors"]
    )
    peaks = query_peaks(
        spectra["mzs"],
        spectra["intensities"],
        spectra["precursors"],
        spectra["adducts"],
    )
    return peaks, survival


def collate_spectra_np(
    spectra_list: list[dict[str, np.ndarray]],
) -> tuple[dict, list[Peaks]]:
    batch = len(spectra_list)
    width = max(s["mzs"].shape[1] for s in spectra_list)
    counts = [len(s["precursors"]) for s in spectra_list]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    merged = {}
    for name in SPECTRUM_ARRAYS:
        parts = [s[name] for s in spectra_list]
        if name in ("mzs", "intensities"):
            parts = [np.pad(p, ((0, 0), (0, width - p.shape[1]))) for p in parts]
        merged[name] = np.concatenate(parts)
    peaks_list: list[Peaks] = []
    survivals: list[np.ndarray] = []
    peak_spectrum = np.zeros((batch, PEAKS), np.int64)
    peak_position = np.zeros((batch, PEAKS), np.int64)
    peak_score = np.zeros((batch, PEAKS), np.float32)
    peak_valid = np.zeros((batch, PEAKS), bool)
    for i, sp in enumerate(spectra_list):
        pks, surv = spectrum_peaks_and_survival(sp)
        peaks_list.append(pks)
        survivals.append(surv)
        found = len(pks.mzs)
        if found:
            peak_spectrum[i, :found] = pks.spectra + offsets[i]
            peak_position[i, :found] = pks.positions
            peak_score[i, :found] = pks.scores
        else:
            peak_spectrum[i, 0] = offsets[i]
        peak_valid[i, : max(1, found)] = True
    out = {
        "precursors": merged["precursors"],
        "mzs": merged["mzs"],
        "intensities": merged["intensities"],
        "energies": merged["energies"],
        "energy_spans": merged["spans"],
        "adducts": merged["adducts"].astype(np.int64),
        "peak_tokens": int((merged["mzs"] > 0).sum())
        + int((merged["precursors"] > 0).sum()),
        "owners": np.repeat(np.arange(batch, dtype=np.int64), counts),
        "survival": np.stack(survivals),
        "peak_valid": peak_valid,
        "peak_spectrum": peak_spectrum,
        "peak_position": peak_position,
        "peak_score": peak_score,
    }
    return out, peaks_list


def np_batch_to_torch(batch: dict) -> dict:
    return {
        k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
        for k, v in batch.items()
    }


def collate_spectra(spectra_list: list[dict[str, np.ndarray]]) -> tuple[dict, list[Peaks]]:
    out_np, peaks_list = collate_spectra_np(spectra_list)
    return np_batch_to_torch(out_np), peaks_list


def _signed_subshifts(df_heavy: np.ndarray, dihd: int) -> list[float]:
    dc = int(df_heavy[0])
    dn = int(df_heavy[1])
    do = int(df_heavy[2])
    out: list[float] = []
    if dc > 0:
        out.append(14.01565)
    elif dc < 0:
        out.append(-14.01565)
    if do > 0:
        out.append(15.99491)
    elif do < 0:
        out.append(-15.99491)
    if dn > 0:
        out.append(15.01090)
    elif dn < 0:
        out.append(-15.01090)
    if dihd < 0:
        out.append(2.01565)
    elif dihd > 0:
        out.append(-2.01565)
    if dc > 0 and do > 0 and dihd >= 1:
        out.append(27.99491)
    elif dc < 0 and do < 0 and dihd <= -1:
        out.append(-27.99491)
    if dc >= 1 and do >= 1:
        out.append(30.01056)
    elif dc <= -1 and do <= -1:
        out.append(-30.01056)
    if dc >= 2 and do >= 1 and dihd >= 0:
        out.append(42.01056)
    elif dc <= -2 and do <= -1 and dihd <= 0:
        out.append(-42.01056)
    if dc >= 1 and do >= 2 and dihd >= 0:
        out.append(43.98983)
    elif dc <= -1 and do <= -2 and dihd <= 0:
        out.append(-43.98983)
    if dc >= 2 and do >= 2 and dihd >= 0:
        out.append(58.00548)
    elif dc <= -2 and do <= -2 and dihd <= 0:
        out.append(-58.00548)
    if dc >= 5 and dihd >= 0:
        out.append(68.06260)
    elif dc <= -5 and dihd <= 0:
        out.append(-68.06260)
    if dc >= 5 and do >= 4:
        out.append(132.04226)
    elif dc <= -5 and do <= -4:
        out.append(-132.04226)
    if dc >= 6 and do >= 4:
        out.append(146.05791)
    elif dc <= -6 and do <= -4:
        out.append(-146.05791)
    if dc >= 6 and do >= 5:
        out.append(162.05282)
    elif dc <= -6 and do <= -5:
        out.append(-162.05282)
    if dc >= 6 and do >= 6:
        out.append(176.03209)
    elif dc <= -6 and do <= -6:
        out.append(-176.03209)
    return out


def compute_xform_ms2_features(
    state,
    cl: Cleavage,
    peaks: Peaks,
    f_obs: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    n = state.n
    xform_atom_ms2 = np.zeros((n, XFORM_MS2_ATOM_DIM), dtype=np.float32)
    exp_int_dm = 0.0
    exp_int_sub = 0.0
    if state.is_exact_formula or len(cl.ions) == 0 or len(peaks.mzs) == 0:
        return xform_atom_ms2, exp_int_dm, exp_int_sub

    known = ~np.isnan(peaks.shifts)
    base_mz = peaks.mzs[:, None] - np.nan_to_num(peaks.shifts)
    width = tolerance(peaks.mzs)[:, None]
    tot_sc = max(float(peaks.scores.sum()), 1e-6)

    def _match_shift(shift_da: float) -> tuple[np.ndarray, np.ndarray]:
        s_targets = np.where(known, base_mz - shift_da, -1e9)
        low = np.searchsorted(cl.ions, s_targets - width, "left").ravel()
        high = np.searchsorted(cl.ions, s_targets + width, "right").ravel()
        sizes = high - low
        s_cnt = int(sizes.sum())
        sh_obs = np.zeros(len(cl.masses), dtype=np.float32)
        pk_hit = np.zeros(len(peaks.mzs), dtype=bool)
        if s_cnt:
            cells = np.repeat(np.arange(sizes.size), sizes)
            offsets = np.arange(s_cnt) - np.repeat(np.cumsum(sizes) - sizes, sizes)
            s_frags = cl.ion_fragments[np.repeat(low, sizes) + offsets]
            p_ids = cells // 2
            np.maximum.at(sh_obs, s_frags, peaks.scores[p_ids])
            pk_hit[p_ids] = True
        return sh_obs, pk_hit

    dm = formula_delta_mass(state)
    shifted_obs, dm_pk_hit = _match_shift(dm)
    exp_int_dm = float(peaks.scores[dm_pk_hit].sum()) / tot_sc

    sub_obs = np.zeros(len(cl.masses), dtype=np.float32)
    sub_pk_hit = np.zeros(len(peaks.mzs), dtype=bool)
    if state.formula_l1 >= 2 or abs(dm) > 20.0:
        for s_da in _signed_subshifts(state.df_heavy, state.dihd):
            if abs(s_da - dm) < 0.2:
                continue
            o_s, p_s = _match_shift(s_da)
            np.maximum(sub_obs, o_s, out=sub_obs)
            sub_pk_hit |= p_s
        exp_int_sub = float(peaks.scores[sub_pk_hit].sum()) / tot_sc

    frag_w = np.ones(len(cl.masses), dtype=np.float32)
    if len(cl.kinds) == len(cl.masses):
        frag_w = np.where(cl.kinds == 0, 3.5, 1.0).astype(np.float32)
    if cl.bcost is not None and len(cl.bcost) == len(cl.masses):
        frag_w = frag_w / (1.0 + np.maximum(cl.bcost.astype(np.float32), 0.0))
    w_mem = cl.members.astype(np.float32) * frag_w[:, None]
    denom = np.maximum(w_mem.sum(axis=0), 1e-6)
    unsh_a = (f_obs @ w_mem) / denom
    sh_a = (shifted_obs @ w_mem) / denom
    sub_a = (sub_obs @ w_mem) / denom
    contrast = (sh_a - unsh_a) / (sh_a + unsh_a + 1e-3)
    sub_contrast = (sub_a - unsh_a) / (sub_a + unsh_a + 1e-3)
    xform_atom_ms2[:, 0] = np.log1p(unsh_a * 10.0)
    xform_atom_ms2[:, 1] = np.log1p(sh_a * 10.0)
    xform_atom_ms2[:, 2] = contrast
    xform_atom_ms2[:, 3] = np.log1p(sub_a * 10.0)
    xform_atom_ms2[:, 4] = sub_contrast
    return xform_atom_ms2, exp_int_dm, exp_int_sub


def pack_state_for_peaks(
    state: GraphState,
    peaks: Peaks,
    cleavage: Cleavage | None = None,
    targets: list[Action] | None = None,
    prox: float = 0.0,
    is_exact: bool = False,
    target_value: float = 0.0,
    pred_fp: np.ndarray | None = None,
) -> dict:
    cl = cleave_fast(state.to_cleavage_graph()) if cleavage is None else cleavage
    hit, f_hit, f_obs = match_topk_and_hits(cl, peaks)
    n = state.n
    if len(peaks.scores) > 0:
        pk_exp = hit.explained.any(axis=1)
        exp_int = float(peaks.scores[pk_exp].sum()) / max(
            float(peaks.scores.sum()), 1e-6
        )
    else:
        exp_int = 0.0
    if hit.explained.any():
        er, ek = np.nonzero(hit.explained)
        ef = hit.fragments[er, ek]
        u_frags, inv = np.unique(ef, return_inverse=True)
        u_mem = cl.members[u_frags].copy()
        u_ends = cut_endpoints(cl, u_frags).astype(np.int16)
        u_scal = fragment_scalars(cl, u_frags)
        e_scal = u_scal[inv]
        e_phys = np.zeros((len(er), POINTWISE_PHYSICS), np.float32)
        e_phys[:, 0] = 1.0
        e_phys[:, 1:4] = e_scal[:, :3]
        e_phys[:, 4] = hit.hydrogen_shifts[er, ek] / 2.0
        e_phys[:, 5] = np.clip(hit.ppm[er, ek] / PPM, -PPM_CLIP, PPM_CLIP)
        e_phys[:, 6] = np.log1p(hit.multiplicity[er])
        e_phys[:, 7] = e_scal[:, 3]
        e_phys[:, 8:10] = e_scal[:, 4:6]
        e_phys[:, 10:12] = e_scal[:, 6:8]
        exp_peak = er.astype(np.int64)
        exp_k = ek.astype(np.int64)
        exp_u = inv.astype(np.int64)
    else:
        u_mem = np.zeros((0, n), bool)
        u_ends = np.zeros((0, 2, 2), np.int16)
        u_scal = np.zeros((0, GRAPH_SCALARS), np.float32)
        e_phys = np.zeros((0, POINTWISE_PHYSICS), np.float32)
        exp_peak = np.zeros(0, np.int64)
        exp_k = np.zeros(0, np.int64)
        exp_u = np.zeros(0, np.int64)
    listed = min(len(f_hit), FRAGMENTS)
    frag_members = np.zeros((FRAGMENTS, n), bool)
    frag_ends = np.full((FRAGMENTS, 2, 2), -1, np.int16)
    frag_scalars = np.zeros((FRAGMENTS, GRAPH_SCALARS), np.float32)
    frag_valid = np.zeros(FRAGMENTS, bool)
    frag_hit = np.zeros(FRAGMENTS, bool)
    frag_obs = np.zeros(FRAGMENTS, np.float32)
    if listed:
        frag_members[:listed] = cl.members[:listed]
        frag_ends[:listed] = (
            cl.frag_ends_128
            if cl.frag_ends_128 is not None
            else cut_endpoints(cl, np.arange(listed))
        )
        frag_scalars[:listed] = (
            cl.frag_scalars_128
            if cl.frag_scalars_128 is not None
            else fragment_scalars(cl, np.arange(listed))
        )
        frag_valid[:listed] = True
        frag_hit[:listed] = f_hit[:listed]
        frag_obs[:listed] = f_obs[:listed]

    target_locs: list[tuple[int, int, int]] = []
    if targets is not None:
        for act in targets:
            loc = state.locate_action(act)
            if loc is not None:
                target_locs.append(loc)

    xform_atom_ms2, exp_int_dm, exp_int_sub = compute_xform_ms2_features(
        state, cl, peaks, f_obs
    )

    fp_feats = compute_fp_features(state, pred_fp)

    return {
        "state": state,
        "delta_f": formula_residual_vec(
            state.df_heavy,
            state.dihd,
            state.is_exact_formula,
            exp_int_unsh=exp_int,
            exp_int_dm_sh=exp_int_dm,
            exp_int_sub_sh=exp_int_sub,
        ),
        "xform_atom_ms2": xform_atom_ms2,
        "u_members": u_mem,
        "u_ends": u_ends,
        "u_scalars": u_scal,
        "exp_peak": exp_peak,
        "exp_k": exp_k,
        "exp_u": exp_u,
        "exp_phys": e_phys,
        "frag_members": frag_members,
        "frag_ends": frag_ends,
        "frag_scalars": frag_scalars,
        "frag_valid": frag_valid,
        "frag_hit": frag_hit,
        "frag_obs": frag_obs,
        "target_locs": target_locs,
        "prox": float(prox),
        "is_exact": bool(is_exact),
        "target_value": float(target_value),
        "exp_int": float(exp_int),
        "fp_valid": fp_feats["fp_valid"],
        "fp_atom": fp_feats["fp_atom"],
        "fp_edge": fp_feats["fp_edge"],
        "fp_miss_bits": fp_feats["fp_miss_bits"],
        "fp_miss_probs": fp_feats["fp_miss_probs"],
        "fp_miss_valid": fp_feats["fp_miss_valid"],
        "fp_global": fp_feats["fp_global"],
        "fp_motif": fp_feats["fp_motif"],
        "fp_bern": fp_feats["fp_bern"],
    }


def collate_packed_steps_np(
    steps: list[dict],
    spec_idx: list[int] | np.ndarray | None = None,
    include_targets: bool = False,
    score_only: bool = False,
) -> dict[str, np.ndarray]:
    b = len(steps)
    max_n = max(s["state"].n for s in steps)
    size = packed_width(max_n)
    max_e = max(1, max(s["state"].m for s in steps))
    n_pairs_pad = size * (size - 1) // 2
    _, _, pad_plut = pair_tables(size)

    atoms = np.zeros((b, size), np.int64)
    hydrogens = np.zeros((b, size), np.int64)
    atom_mask = np.zeros((b, size), bool)
    bonds = np.zeros((b, size, size), np.int8)
    dists = np.full((b, size, size), 9, np.uint8)
    edge_u = np.zeros((b, max_e), np.int64)
    edge_v = np.zeros((b, max_e), np.int64)
    edge_ord = np.zeros((b, max_e), np.int64)
    edge_valid = np.zeros((b, max_e), bool)
    edge_bridge = np.zeros((b, max_e), bool)
    edge_sides = np.zeros((b, max_e, size), bool) if not score_only else np.zeros((0, 0, 0), bool)
    transfer_dec_valid = (
        np.zeros((b, max_e), bool) if not score_only else np.zeros((0, 0), bool)
    )
    transfer_inc_mask = (
        np.zeros((b, max_e, n_pairs_pad), bool)
        if not score_only
        else np.zeros((0, 0, 0), bool)
    )
    branch_mask = np.zeros((b, NUM_BRANCHES), bool)
    delta_f = np.zeros((b, XFORM_GLOBAL_DIM), np.float32)
    xform_atom_ms2 = np.zeros((b, size, XFORM_MS2_ATOM_DIM), np.float32)

    frag_members = np.zeros((b, FRAGMENTS, size), bool)
    frag_ends = np.full((b, FRAGMENTS, 2, 2), -1, np.int16)
    frag_scalars = np.zeros((b, FRAGMENTS, GRAPH_SCALARS), np.float32)
    frag_valid = np.zeros((b, FRAGMENTS), bool)
    frag_hit = np.zeros((b, FRAGMENTS), bool)
    frag_obs = np.zeros((b, FRAGMENTS), np.float32)

    fp_valid = np.zeros(b, bool)
    fp_atom = np.zeros((b, size, FP_ATOM_DIM), np.float32)
    fp_edge = np.zeros((b, max_e, FP_EDGE_DIM), np.float32)
    fp_miss_bits = np.zeros((b, FP_MISS_K), np.int64)
    fp_miss_probs = np.zeros((b, FP_MISS_K), np.float32)
    fp_miss_valid = np.zeros((b, FP_MISS_K), bool)
    fp_global = np.zeros((b, FP_GLOBAL_DIM), np.float32)
    fp_motif = np.zeros((b, NUM_MOTIFS, FP_MOTIF_DIM), np.float32)

    u_max = max(1, max(len(s["u_members"]) for s in steps))
    u_members = np.zeros((b, u_max, size), bool)
    u_ends = np.full((b, u_max, 2, 2), -1, np.int16)
    u_scalars = np.zeros((b, u_max, GRAPH_SCALARS), np.float32)

    exp_pair_parts: list[np.ndarray] = []
    exp_peak_parts: list[np.ndarray] = []
    exp_k_parts: list[np.ndarray] = []
    exp_u_parts: list[np.ndarray] = []
    exp_phys_parts: list[np.ndarray] = []

    sw_parts: list[np.ndarray] = []
    hyp_parts: list[np.ndarray] = []
    unit_parts: list[np.ndarray] = []
    ws_parts: list[np.ndarray] = []
    xf_parts: list[np.ndarray] = []
    sw_offsets = np.zeros(b + 1, dtype=np.int64)
    hyp_offsets = np.zeros(b + 1, dtype=np.int64)
    unit_offsets = np.zeros(b + 1, dtype=np.int64)
    ws_offsets = np.zeros(b + 1, dtype=np.int64)
    xf_offsets = np.zeros(b + 1, dtype=np.int64)

    for i, step in enumerate(steps):
        st: GraphState = step["state"]
        n, m = st.n, st.m
        atoms[i, :n] = st.atoms
        hydrogens[i, :n] = st.hydrogens
        atom_mask[i, :n] = True
        bonds[i, :n, :n] = st.bonds
        dists[i, :n, :n] = st.dists
        edge_u[i, :m] = st.edge_u
        edge_v[i, :m] = st.edge_v
        edge_ord[i, :m] = st.edge_ord
        edge_valid[i, :m] = True
        edge_bridge[i, :m] = st.bridge.astype(bool)
        if not score_only:
            if m:
                lo = st.sides_lo[:, None]
                hi = st.sides_hi[:, None]
                ar = np.arange(n, dtype=np.uint64)[None, :]
                lo_bits = ((lo >> np.minimum(ar, 63)) & 1).astype(bool)
                hi_bits = ((hi >> np.maximum(ar.astype(np.int64) - 64, 0).astype(np.uint64)) & 1).astype(bool)
                edge_sides[i, :m, :n] = np.where(ar < 64, lo_bits, hi_bits)
            transfer_dec_valid[i, :m] = st.transfer_dec_valid.astype(bool)
            if m:
                xs_n, ys_n, _ = pair_tables(n)
                mapped_p = pad_plut[xs_n, ys_n]
                transfer_inc_mask[i][:m, mapped_p] = st.transfer_inc_mask.astype(bool)
            branch_mask[i] = st.branch_mask()
        delta_f[i] = step["delta_f"]
        xform_atom_ms2[i, :n] = step["xform_atom_ms2"]

        frag_members[i, :, :n] = step["frag_members"]
        frag_ends[i] = step["frag_ends"]
        frag_scalars[i] = step["frag_scalars"]
        frag_valid[i] = step["frag_valid"]
        frag_hit[i] = step["frag_hit"]
        frag_obs[i] = step["frag_obs"]

        fp_valid[i] = bool(step["fp_valid"])
        fp_atom[i, :n] = step["fp_atom"]
        if m:
            fp_edge[i, :m] = step["fp_edge"]
        fp_miss_bits[i] = step["fp_miss_bits"]
        fp_miss_probs[i] = step["fp_miss_probs"]
        fp_miss_valid[i] = step["fp_miss_valid"]
        fp_global[i] = step["fp_global"]
        fp_motif[i] = step["fp_motif"]

        ul = len(step["u_members"])
        if ul:
            u_members[i, :ul, :n] = step["u_members"]
            u_ends[i, :ul] = step["u_ends"]
            u_scalars[i, :ul] = step["u_scalars"]
        if len(step["exp_peak"]):
            exp_pair_parts.append(np.full(len(step["exp_peak"]), i, np.int64))
            exp_peak_parts.append(step["exp_peak"])
            exp_k_parts.append(step["exp_k"])
            exp_u_parts.append(step["exp_u"])
            exp_phys_parts.append(step["exp_phys"])

        if not score_only:
            n_sw = len(st.switches)
            sw_offsets[i + 1] = sw_offsets[i] + n_sw
            if n_sw:
                bcol = np.full((n_sw, 1), i, dtype=np.int64)
                sw_parts.append(np.concatenate([bcol, st.switches.astype(np.int64)], axis=1))

            n_hyp = len(st.hypers)
            hyp_offsets[i + 1] = hyp_offsets[i] + n_hyp
            if n_hyp:
                bcol = np.full((n_hyp, 1), i, dtype=np.int64)
                hyp_parts.append(np.concatenate([bcol, st.hypers.astype(np.int64)], axis=1))

            n_u = len(st.units)
            unit_offsets[i + 1] = unit_offsets[i] + n_u
            if n_u:
                bcol = np.full((n_u, 1), i, dtype=np.int64)
                unit_parts.append(np.concatenate([bcol, st.units.astype(np.int64)], axis=1))

            n_ws = len(st.waveswaps)
            ws_offsets[i + 1] = ws_offsets[i] + n_ws
            if n_ws:
                bcol = np.full((n_ws, 1), i, dtype=np.int64)
                ws_parts.append(np.concatenate([bcol, st.waveswaps.astype(np.int64)], axis=1))

            n_xf = len(st.xforms)
            xf_offsets[i + 1] = xf_offsets[i] + n_xf
            if n_xf:
                bcol = np.full((n_xf, 1), i, dtype=np.int64)
                xf_parts.append(np.concatenate([bcol, st.xforms.astype(np.int64)], axis=1))

    switches = (
        np.concatenate(sw_parts, axis=0) if sw_parts else np.zeros((0, 7), np.int64)
    )
    hypers = (
        np.concatenate(hyp_parts, axis=0) if hyp_parts else np.zeros((0, 5), np.int64)
    )
    units = (
        np.concatenate(unit_parts, axis=0) if unit_parts else np.zeros((0, 7), np.int64)
    )
    waveswaps = (
        np.concatenate(ws_parts, axis=0) if ws_parts else np.zeros((0, 13), np.int64)
    )
    xforms = (
        np.concatenate(xf_parts, axis=0) if xf_parts else np.zeros((0, 6), np.int64)
    )
    sp_idx = (
        np.arange(b, dtype=np.int64)
        if spec_idx is None
        else np.asarray(spec_idx, dtype=np.int64)
    )

    out: dict[str, np.ndarray] = {
        "spec_idx": sp_idx,
        "atoms": atoms,
        "hydrogens": hydrogens,
        "atom_mask": atom_mask,
        "bonds": bonds,
        "dists": dists,
        "edge_u": edge_u,
        "edge_v": edge_v,
        "edge_ord": edge_ord,
        "edge_valid": edge_valid,
        "edge_bridge": edge_bridge,
        "edge_sides": edge_sides,
        "transfer_dec_valid": transfer_dec_valid,
        "transfer_inc_mask": transfer_inc_mask,
        "branch_mask": branch_mask,
        "delta_f": delta_f,
        "xform_atom_ms2": xform_atom_ms2,
        "switches": switches,
        "hypers": hypers,
        "units": units,
        "waveswaps": waveswaps,
        "xforms": xforms,
        "sw_offsets": sw_offsets,
        "hyp_offsets": hyp_offsets,
        "unit_offsets": unit_offsets,
        "ws_offsets": ws_offsets,
        "xf_offsets": xf_offsets,
        "u_members": u_members,
        "u_ends": u_ends,
        "u_scalars": u_scalars,
        "exp_pair": (
            np.concatenate(exp_pair_parts) if exp_pair_parts else np.zeros(0, np.int64)
        ),
        "exp_peak": (
            np.concatenate(exp_peak_parts) if exp_peak_parts else np.zeros(0, np.int64)
        ),
        "exp_k": (
            np.concatenate(exp_k_parts) if exp_k_parts else np.zeros(0, np.int64)
        ),
        "exp_u": (
            np.concatenate(exp_u_parts) if exp_u_parts else np.zeros(0, np.int64)
        ),
        "exp_phys": (
            np.concatenate(exp_phys_parts)
            if exp_phys_parts
            else np.zeros((0, POINTWISE_PHYSICS), np.float32)
        ),
        "frag_members": frag_members,
        "frag_ends": frag_ends,
        "frag_scalars": frag_scalars,
        "frag_valid": frag_valid,
        "frag_hit": frag_hit,
        "frag_obs": frag_obs,
        "fp_valid": fp_valid,
        "fp_atom": fp_atom,
        "fp_edge": fp_edge,
        "fp_miss_bits": fp_miss_bits,
        "fp_miss_probs": fp_miss_probs,
        "fp_miss_valid": fp_miss_valid,
        "fp_global": fp_global,
        "fp_motif": fp_motif,
    }

    if include_targets:
        t_b: list[int] = []
        t_br: list[int] = []
        t_i1: list[int] = []
        t_i2: list[int] = []
        for i, step in enumerate(steps):
            st = step["state"]
            xs_n, ys_n, _ = pair_tables(st.n)
            mapped_p = pad_plut[xs_n, ys_n]
            for br, i1, i2 in step["target_locs"]:
                t_b.append(i)
                t_br.append(br)
                if br == BRANCH_TRANSFER:
                    t_i1.append(i1)
                    t_i2.append(int(mapped_p[i2]))
                elif br == BRANCH_SWITCH:
                    t_i1.append(int(sw_offsets[i]) + i1)
                    t_i2.append(0)
                elif br == BRANCH_HYPER:
                    t_i1.append(int(hyp_offsets[i]) + i1)
                    t_i2.append(0)
                elif br == BRANCH_UNIT:
                    t_i1.append(int(unit_offsets[i]) + i1)
                    t_i2.append(0)
                elif br == BRANCH_WAVESWAP:
                    t_i1.append(int(ws_offsets[i]) + i1)
                    t_i2.append(0)
                elif br == BRANCH_XFORM:
                    t_i1.append(int(xf_offsets[i]) + i1)
                    t_i2.append(0)
                else:
                    t_i1.append(0)
                    t_i2.append(0)
        out["target_b"] = np.asarray(t_b, dtype=np.int64)
        out["target_branch"] = np.asarray(t_br, dtype=np.int64)
        out["target_idx1"] = np.asarray(t_i1, dtype=np.int64)
        out["target_idx2"] = np.asarray(t_i2, dtype=np.int64)
        out["target_prox"] = np.asarray([s["prox"] for s in steps], dtype=np.float32)
        out["target_exact"] = np.asarray(
            [1.0 if s["is_exact"] else 0.0 for s in steps], dtype=np.float32
        )
        out["target_value"] = np.asarray(
            [float(s.get("target_value", 0.0)) for s in steps], dtype=np.float32
        )
    return out


def collate_packed_steps(
    steps: list[dict],
    spec_idx: list[int] | np.ndarray | None = None,
    include_targets: bool = False,
    score_only: bool = False,
) -> dict:
    return np_batch_to_torch(
        collate_packed_steps_np(
            steps,
            spec_idx=spec_idx,
            include_targets=include_targets,
            score_only=score_only,
        )
    )


class RLSFTDataset(Dataset):
    def __init__(
        self,
        cache_dir: Path,
        split: str = "train",
        max_depth: int = 2,
        tier0_prob: float = 0.08,
        tier1a_prob: float = 0.20,
        rival_neg_prob: float = 0.06,
        xform_neg_prob: float = 0.06,
        xform_prob: float = 0.22,
        mitm_prob: float = 0.20,
        fp_dropout: float = 0.30,
        use_fp: bool = True,
        mode: str = "real",
    ):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.training = split == "train"
        self.max_depth = max_depth
        self.tier0_prob = tier0_prob
        self.tier1a_prob = tier1a_prob
        self.rival_neg_prob = rival_neg_prob if self.training else 0.0
        self.xform_neg_prob = xform_neg_prob if self.training else 0.0
        self.xform_prob = xform_prob
        self.mitm_path = self.cache_dir / "mitm_paths_v5.npz"
        if self.training and mitm_prob > 0.0 and not self.mitm_path.exists():
            raise FileNotFoundError(
                f"mitm_prob={mitm_prob} requires {self.mitm_path}; run harvest-mitm first"
            )
        self.mitm_prob = mitm_prob if self.training else 0.0
        self.fp_dropout = fp_dropout if self.training else 0.0
        self.use_fp = use_fp
        self.mode = mode
        fname = "train_items.parquet" if split == "train" else "val_items.parquet"
        frame = pl.read_parquet(self.cache_dir / fname)
        self.truth_gid = frame["truth_gid"].to_numpy()
        self.rival_gids = frame["rival_gids"].to_list()
        self.atoms = frame["atoms"].to_numpy()
        self.coconut = frame["coconut"].to_numpy()
        w_raw = frame["weight"].to_numpy().astype(np.float64)
        if self.training:
            w_raw = np.where(self.atoms >= 35, w_raw * 2.2, np.where(self.atoms >= 30, w_raw * 1.5, w_raw))
        self.weight = w_raw
        self.spec_start = frame["spectra_start"].to_numpy()
        self.spec_count = frame["spectra_count"].to_numpy()
        self._cache: CompactRLCache | None = None
        self._mitm: dict | None = None

    def _get_cache(self) -> CompactRLCache:
        if self._cache is None:
            self._cache = CompactRLCache(self.cache_dir)
        return self._cache

    def _get_mitm(self) -> dict | None:
        if self.mitm_prob <= 0.0:
            return None
        if self._mitm is None:
            with np.load(self.mitm_path) as z:
                items = z["items"].copy()
                ao = z["atom_off"].copy()
                atoms = z["atoms"].copy()
                bonds = z["bonds"].copy()
                bo = z["bond_off"].copy()
                actions = z["actions"].copy()
                rem_steps = z["rem_steps"].copy()
                prox = z["prox"].copy()
            ns = ao[1:] - ao[:-1]
            buckets: dict[int, list[int]] = {}
            for i, n_a in enumerate(ns.tolist()):
                w = max(16, -(-int(n_a) // WIDTH_BUCKET_STEP) * WIDTH_BUCKET_STEP)
                buckets.setdefault(w, []).append(i)
            self._mitm = {
                "items": items,
                "atoms": atoms,
                "atom_off": ao,
                "bonds": bonds,
                "bond_off": bo,
                "actions": actions,
                "rem_steps": rem_steps,
                "prox": prox,
                "buckets": {
                    k: np.asarray(v, dtype=np.int32) for k, v in buckets.items()
                },
            }
        return self._mitm

    def __len__(self) -> int:
        return len(self.truth_gid)

    def __getitem__(self, req: tuple[int, int]) -> dict:
        idx, seed = req
        rng = np.random.default_rng(seed)
        cache = self._get_cache()
        u = float(rng.random())
        c_mitm = self.mitm_prob
        used_mitm = False
        state: GraphState | None = None
        targets: list[Action] = []
        prox = 0.0
        is_exact = False
        target_value = 0.0
        tier = 0

        w_cur = max(
            16,
            -(-int(self.atoms[idx]) // WIDTH_BUCKET_STEP) * WIDTH_BUCKET_STEP,
        )
        max_n_allowed = min(96, w_cur + (12 if w_cur <= 48 else 8))

        if u < c_mitm:
            mitm = self._get_mitm()
            if mitm is not None and len(mitm["items"]) > 0:
                pool = mitm["buckets"].get(w_cur)
                if pool is None or len(pool) == 0:
                    le_keys = [k for k in mitm["buckets"] if k <= w_cur]
                    if le_keys:
                        pool = mitm["buckets"][max(le_keys)]
                if pool is not None and len(pool) > 0:
                    m_i = int(pool[int(rng.integers(len(pool)))])
                    m_item = int(mitm["items"][m_i])
                    tid_m = int(self.truth_gid[m_item])
                    ta_m, tb_m = cache.get_graph(tid_m)
                    fi_m = formula_and_ihd(ta_m, tb_m)
                    if fi_m is not None:
                        tf_m, ti_m = fi_m
                        try:
                            a0, a1 = int(mitm["atom_off"][m_i]), int(mitm["atom_off"][m_i + 1])
                            b0, b1 = int(mitm["bond_off"][m_i]), int(mitm["bond_off"][m_i + 1])
                            ma = mitm["atoms"][a0:a1].copy()
                            mn = len(ma)
                            mb = np.zeros((mn, mn), dtype=np.uint8)
                            if b1 > b0:
                                tri = mitm["bonds"][b0:b1]
                                mb[tri[:, 0], tri[:, 1]] = tri[:, 2]
                                mb[tri[:, 1], tri[:, 0]] = tri[:, 2]
                            act_m = unpack_action(mitm["actions"][m_i])
                            pa, pb, inv_perm = permute_graph(ma, mb, rng)
                            p_act = act_m.permute(inv_perm)
                            st_m = analyze_state(
                                pa,
                                pb,
                                target_f_heavy=tf_m,
                                target_ihd=ti_m,
                            )
                            if st_m.n <= max_n_allowed and st_m.is_legal(p_act):
                                tgts_m = expand_symmetry_targets(st_m, [p_act], max_targets=16)
                                if tgts_m:
                                    idx = m_item
                                    state = st_m
                                    targets = tgts_m
                                    prox = float(mitm["prox"][m_i])
                                    rem = max(1, int(mitm["rem_steps"][m_i]))
                                    target_value = float(0.90**rem)
                                    is_exact = False
                                    tier = 5
                                    used_mitm = True
                        except ValueError:
                            used_mitm = False

        tid = int(self.truth_gid[idx])
        if not used_mitm:
            ta, tb = cache.get_graph(tid)
            if self.training:
                tb = augment_kekule_6rings(ta, tb, rng)
            truth = analyze_state(ta, tb)
            tauts = cache.get_tautomer_hashes(tid)
            u2 = float(rng.random())
            c0 = self.tier0_prob
            c_riv = c0 + self.rival_neg_prob
            c_xneg = c_riv + self.xform_neg_prob
            c_t1a = c_xneg + self.tier1a_prob
            c_xf = c_t1a + self.xform_prob
            if u2 < c0:
                state, targets, prox = sample_tier0_example(
                    truth, rng, kekule_aug=False
                )
                is_exact = True
                target_value = 1.0
                tier = 0
            elif u2 < c_riv and self.rival_gids[idx]:
                rivals = self.rival_gids[idx]
                rgid = int(rivals[int(rng.integers(len(rivals)))])
                if int(cache.wl3[rgid]) not in tauts:
                    ra, rb = cache.get_graph(rgid)
                    if self.training:
                        rb = augment_kekule_6rings(ra, rb, rng)
                    pa, pb, _ = permute_graph(ra, rb, rng)
                    try:
                        state = analyze_state(pa, pb)
                        targets = []
                        prox = wl2_jaccard(state.wl2_sorted, truth.wl2_sorted)
                        is_exact = False
                        target_value = 0.05
                        tier = 3
                    except ValueError:
                        state, targets, prox = sample_tier0_example(
                            truth, rng, kekule_aug=False
                        )
                        is_exact = True
                        target_value = 1.0
                        tier = 0
                else:
                    state, targets, prox = sample_tier0_example(
                        truth, rng, kekule_aug=False
                    )
                    is_exact = True
                    target_value = 1.0
                    tier = 0
            elif u2 < c_xneg:
                neg_st = None
                if self.rival_gids[idx]:
                    rivals = self.rival_gids[idx]
                    rgid = int(rivals[int(rng.integers(len(rivals)))])
                    if int(cache.wl3[rgid]) not in tauts:
                        ra, rb = cache.get_graph(rgid)
                        try:
                            rst = analyze_state(ra, rb, unconstrained_xform=True)
                            if len(rst.xforms) > 0:
                                xi = int(rng.integers(len(rst.xforms)))
                                act_x = rst.action_from_xform(xi)
                                na, nb = apply_action(rst.atoms, rst.bonds, act_x)
                                if len(na) <= max_n_allowed:
                                    pa, pb, _ = permute_graph(na, nb, rng)
                                    cand_st = analyze_state(
                                        pa,
                                        pb,
                                        target_f_heavy=truth.f_heavy,
                                        target_ihd=truth.ihd_eff,
                                    )
                                    if (
                                        not cand_st.is_exact_formula
                                        and cand_st.wl3_ki not in tauts
                                    ):
                                        neg_st = cand_st
                        except ValueError:
                            neg_st = None
                if neg_st is None:
                    n_it = len(self.truth_gid)
                    for _ in range(8):
                        o_i = int(rng.integers(n_it))
                        o_gid = int(self.truth_gid[o_i])
                        if (
                            o_gid == tid
                            or int(self.atoms[o_i]) > max_n_allowed
                            or int(cache.wl3[o_gid]) in tauts
                        ):
                            continue
                        oa, ob = cache.get_graph(o_gid)
                        pa, pb, _ = permute_graph(oa, ob, rng)
                        try:
                            cand_st = analyze_state(
                                pa,
                                pb,
                                target_f_heavy=truth.f_heavy,
                                target_ihd=truth.ihd_eff,
                            )
                            if not cand_st.is_exact_formula:
                                neg_st = cand_st
                                break
                        except ValueError:
                            continue
                if neg_st is not None:
                    state = neg_st
                    targets = []
                    prox = wl2_jaccard(state.wl2_sorted, truth.wl2_sorted)
                    is_exact = False
                    target_value = 0.05
                    tier = 6
                else:
                    state, targets, prox = sample_tier0_example(
                        truth, rng, kekule_aug=False
                    )
                    is_exact = True
                    target_value = 1.0
                    tier = 0
            elif u2 < c_t1a:
                ex = sample_tier1a_example(
                    truth, rng, motif_table=cache.motif_table, tautomer_hashes=tauts
                )
                if ex is not None:
                    state, targets, prox = ex
                    is_exact = False
                    target_value = 0.90
                    tier = 1
                else:
                    state, targets, prox = sample_tier0_example(
                        truth, rng, kekule_aug=False
                    )
                    is_exact = True
                    target_value = 1.0
                    tier = 0
            elif u2 < c_xf:
                d_xf = int(rng.integers(1, min(4, max(1, self.max_depth)) + 1))
                ex_xf = None
                for attempt in range(3):
                    cur_d = d_xf if attempt == 0 else 1
                    cand_xf = sample_xform_example(
                        truth,
                        cur_d,
                        rng,
                        motif_table=cache.motif_table,
                        tautomer_hashes=tauts,
                    )
                    if cand_xf is not None and cand_xf[0].n <= max_n_allowed:
                        ex_xf = cand_xf
                        break
                if ex_xf is not None:
                    state, targets, prox, eff_d = ex_xf
                    is_exact = False
                    target_value = float(0.90 ** max(1, eff_d))
                    tier = 4
                else:
                    ex = sample_tier1a_example(
                        truth, rng, motif_table=cache.motif_table, tautomer_hashes=tauts
                    )
                    if ex is not None:
                        state, targets, prox = ex
                        is_exact = False
                        target_value = 0.90
                        tier = 1
                    else:
                        state, targets, prox = sample_tier0_example(
                            truth, rng, kekule_aug=False
                        )
                        is_exact = True
                        target_value = 1.0
                        tier = 0
            else:
                d = int(rng.integers(1, self.max_depth + 1))
                ex2 = sample_tier2_example(
                    truth,
                    d,
                    rng,
                    motif_table=cache.motif_table,
                    tautomer_hashes=tauts,
                )
                if ex2 is not None:
                    state, targets, prox, eff_d = ex2
                    is_exact = False
                    target_value = float(0.90 ** max(1, eff_d))
                    tier = 2
                else:
                    state, targets, prox = sample_tier0_example(
                        truth, rng, kekule_aug=False
                    )
                    is_exact = True
                    target_value = 1.0
                    tier = 0
        assert state is not None
        src = idx
        if self.mode == "swapped":
            n_items = len(self)
            for step in range(1, n_items):
                cand = (idx + step) % n_items
                if int(self.truth_gid[cand]) != tid:
                    src = cand
                    break
        sp = cache.get_spectra(
            int(self.spec_start[src]),
            int(self.spec_count[src]),
            training=self.training,
            rng=rng,
            blind=(self.mode == "blind"),
        )
        pred_fp = None
        if (
            self.use_fp
            and self.mode != "blind"
            and not (self.training and rng.random() < self.fp_dropout)
        ):
            raw_fp = cache.get_fp(self.split, src)
            if raw_fp is not None:
                pred_fp = perturb_fp_probs(raw_fp, rng) if self.training else raw_fp
        pks, _ = spectrum_peaks_and_survival(sp)
        step = pack_state_for_peaks(
            state,
            pks,
            targets=targets,
            prox=prox,
            is_exact=is_exact,
            target_value=target_value,
            pred_fp=pred_fp,
        )
        step["spectra"] = sp
        step["tier"] = tier
        step["coconut"] = bool(self.coconut[idx])
        return step


def collate_sft_batch(items: list[dict]) -> dict:
    spec_batch, _ = collate_spectra([it["spectra"] for it in items])
    step_batch = collate_packed_steps(items, include_targets=True)
    step_batch["spectra_batch"] = spec_batch
    step_batch["tier"] = torch.tensor([it["tier"] for it in items], dtype=torch.long)
    step_batch["coconut"] = torch.tensor(
        [it["coconut"] for it in items], dtype=torch.bool
    )
    return step_batch


def sft_batch_size(width: int) -> int:
    if width <= 32:
        return 96
    if width <= 48:
        return 64
    if width <= 64:
        return 40
    return 20


class WidthBucketSFTBatchSampler(Sampler[list[tuple[int, int]]]):
    def __init__(
        self,
        atoms: np.ndarray,
        weights: np.ndarray,
        steps_per_epoch: int,
        seed: int = 42,
    ):
        self.atoms = atoms
        self.weights = weights / np.maximum(weights.sum(), 1e-12)
        self.steps_per_epoch = steps_per_epoch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 10007)
        n_draw = max(self.steps_per_epoch * 96 + 1024, 4096)
        drawn = rng.choice(len(self.atoms), size=n_draw, replace=True, p=self.weights)
        buckets: dict[int, list[int]] = {}
        for idx in drawn.tolist():
            w = max(16, -(-int(self.atoms[idx]) // WIDTH_BUCKET_STEP) * WIDTH_BUCKET_STEP)
            buckets.setdefault(w, []).append(idx)
        batches: list[list[tuple[int, int]]] = []
        for w, idxs in buckets.items():
            bs = sft_batch_size(w)
            for s in range(0, len(idxs) - bs + 1, bs):
                batch_idxs = idxs[s : s + bs]
                seeds = rng.integers(0, 2**31 - 1, size=bs).tolist()
                batches.append(list(zip(batch_idxs, seeds, strict=True)))
        order = rng.permutation(len(batches))[: self.steps_per_epoch]
        for b_i in order.tolist():
            yield batches[b_i]
