from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from enveda_casmi.inference.forward_rerank import match_statistics
from enveda_casmi.modeling.graph_encoder import GraphEncoderConfig
from enveda_casmi.specflux.chemistry import (
    ACTIVATION_TO_ID,
    ADDUCT_TO_ID,
    ChannelCVocab,
    CleavedMol,
    MolGraph,
    SparseSpecLayout,
    bucket_width,
    build_sparse_layout,
    cleave_lability_sorted,
    featurize_molecule,
)
from enveda_casmi.specflux.data import (
    MAX_SPECTRA_PER_BUNDLE,
    _collate_spectra_fields,
    _filter_peaks_arr,
    _truncate_ce_steps,
    classify_instrument,
    collate_candidate_graphs,
    width_scaled_batch_size,
)
from enveda_casmi.specflux.model import (
    EnergyDepthClassifier,
    SpecFluxConfig,
    SpecFluxModel,
)
from enveda_casmi.specflux.scoring import (
    resolve_batch_energies,
    score_candidate_bundle,
    standardize_query_scores,
)


def _cov_within_tol(pred_mzs: np.ndarray, qm: np.ndarray, qp: np.ndarray) -> float:
    if len(pred_mzs) == 0 or len(qm) == 0:
        return 0.0
    s_mzs = np.sort(pred_mzs.astype(np.float64))
    tols = np.maximum(15e-6 * qm, 0.010)
    lo = np.searchsorted(s_mzs, qm - tols, side="left")
    hi = np.searchsorted(s_mzs, qm + tols, side="right")
    return float(qp[hi > lo].sum() / max(float(qp.sum()), 1e-12))


def _decode_vocab(vc) -> ChannelCVocab | None:
    if vc is None:
        return None
    frag_f = vc["frag_formulas"]
    nl_f = vc["nl_formulas"]
    frag_m = vc["frag_masses"]
    nl_m = vc["nl_masses"]
    if torch.is_tensor(frag_f):
        frag_f = frag_f.cpu().numpy()
        nl_f = nl_f.cpu().numpy()
        frag_m = frag_m.cpu().numpy()
        nl_m = nl_m.cpu().numpy()
    return ChannelCVocab(
        frag_formulas=np.asarray(frag_f, dtype=np.int16),
        nl_formulas=np.asarray(nl_f, dtype=np.int16),
        frag_masses=np.asarray(frag_m, dtype=np.float64),
        nl_masses=np.asarray(nl_m, dtype=np.float64),
    )


class SpecFluxPredictor:
    def __init__(
        self,
        models: list[SpecFluxModel],
        energy_clfs: list[EnergyDepthClassifier | None],
        vocabs: list[ChannelCVocab | None],
        device: torch.device,
        use_fp16: bool = True,
    ):
        self.device = device
        self.use_fp16 = bool(use_fp16 and device.type == "cuda")
        self.models = []
        for m in models:
            m.eval()
            m.to(device=device, dtype=torch.float32)
            self.models.append(m)
        self.energy_clfs: list[EnergyDepthClassifier | None] = []
        for clf in energy_clfs:
            if clf is not None:
                clf.eval()
                clf.to(device=device, dtype=torch.float32)
            self.energy_clfs.append(clf)
        self.vocabs = vocabs

    @classmethod
    def load(
        cls,
        bundle_paths: list[Path],
        device: torch.device | str = "cpu",
        use_fp16: bool = True,
    ) -> "SpecFluxPredictor":
        dev = torch.device(device)
        resolved_paths: list[Path] = []
        for path in bundle_paths:
            if path.is_dir():
                folds = sorted(path.glob("fold-*.pt"))
                if folds:
                    resolved_paths.extend(folds)
                elif (path / "stage2.pt").exists():
                    resolved_paths.append(path / "stage2.pt")
                elif (path / "stage1.pt").exists():
                    resolved_paths.append(path / "stage1.pt")
                else:
                    raise FileNotFoundError(
                        f"No fold-*.pt, stage2.pt, or stage1.pt found in {path}"
                    )
            else:
                resolved_paths.append(path)

        models: list[SpecFluxModel] = []
        clfs: list[EnergyDepthClassifier | None] = []
        vocabs: list[ChannelCVocab | None] = []
        for ckpt_path in resolved_paths:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            cfg = SpecFluxConfig.model_validate(payload["config"])
            g_cfg = (
                GraphEncoderConfig.model_validate(payload["graph_config"])
                if payload.get("graph_config") is not None
                else None
            )
            model = SpecFluxModel(cfg, pretrained=False, graph_config=g_cfg)
            model.load_state_dict(payload["state_dict"], strict=True)
            models.append(model)

            if "energy_clf" in payload and payload["energy_clf"] is not None:
                clf = EnergyDepthClassifier()
                clf.load_state_dict(payload["energy_clf"], strict=True)
                clfs.append(clf)
            else:
                clfs.append(None)

            vocab = _decode_vocab(payload.get("vocab_c"))
            if cfg.vocab_c_size > 0 and vocab is None:
                raise ValueError(
                    f"Checkpoint {ckpt_path} has vocab_c_size={cfg.vocab_c_size} but missing vocab_c"
                )
            vocabs.append(vocab)
        return cls(models, clfs, vocabs, dev, use_fp16=use_fp16)

    def _autocast_ctx(self):
        if self.use_fp16:
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def _to_device(self, batch: dict) -> dict:
        out = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                if v.is_floating_point():
                    out[k] = v.to(device=self.device, dtype=torch.float32)
                else:
                    out[k] = v.to(device=self.device)
            else:
                out[k] = v
        return out

    @torch.inference_mode()
    def encode_unique_molecules(
        self,
        mol_graphs: list[MolGraph],
        batch_size: int = 64,
        model_indices: list[int] | None = None,
    ) -> dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        buckets: dict[int, list[int]] = {}
        for idx, g in enumerate(mol_graphs):
            buckets.setdefault(bucket_width(len(g.atoms)), []).append(idx)

        m_indices = (
            list(range(len(self.models)))
            if model_indices is None
            else [int(i) for i in model_indices]
        )
        n_mols = len(mol_graphs)
        per_model_cache: dict[
            int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]
        ] = {m_idx: [None] * n_mols for m_idx in m_indices}
        cache_dtype = torch.float16 if self.use_fp16 else torch.float32
        for width, indices in buckets.items():
            for start in range(0, len(indices), batch_size):
                chunk_idx = indices[start : start + batch_size]
                b = len(chunk_idx)
                atoms = torch.zeros((b, width), dtype=torch.long)
                charges = torch.full((b, width), 2, dtype=torch.long)
                hydrogens = torch.zeros((b, width), dtype=torch.long)
                atom_masses = torch.zeros((b, width), dtype=torch.float32)
                bonds = torch.zeros((b, width, width), dtype=torch.long)
                atom_mask = torch.zeros((b, width), dtype=torch.bool)
                for row_i, m_i in enumerate(chunk_idx):
                    g = mol_graphs[m_i]
                    n = len(g.atoms)
                    atoms[row_i, :n] = torch.from_numpy(g.atoms)
                    charges[row_i, :n] = torch.from_numpy(g.charges)
                    hydrogens[row_i, :n] = torch.from_numpy(g.hydrogens)
                    atom_masses[row_i, :n] = torch.from_numpy(g.atom_exact_masses)
                    atom_mask[row_i, :n] = True
                    if len(g.bonds):
                        u = torch.from_numpy(g.bonds[:, 0].astype(np.int64))
                        v = torch.from_numpy(g.bonds[:, 1].astype(np.int64))
                        o = torch.from_numpy(g.bonds[:, 2].astype(np.int64))
                        bonds[row_i, u, v] = o
                        bonds[row_i, v, u] = o

                atoms_d = atoms.to(self.device)
                charges_d = charges.to(self.device)
                bonds_d = bonds.to(self.device)
                hydrogens_d = hydrogens.to(self.device)
                masses_d = atom_masses.to(device=self.device, dtype=torch.float32)
                mask_d = atom_mask.to(self.device)

                with self._autocast_ctx():
                    for m_idx in m_indices:
                        model = self.models[m_idx]
                        mg, nd, ed = model.encode_candidates(
                            atoms_d, charges_d, bonds_d, hydrogens_d, masses_d, mask_d
                        )
                        mg_cpu = mg.detach().to(device="cpu", dtype=cache_dtype)
                        nd_cpu = nd.detach().to(device="cpu", dtype=cache_dtype)
                        ed_cpu = ed.detach().to(device="cpu", dtype=cache_dtype)
                        for row_i, orig_i in enumerate(chunk_idx):
                            n = len(mol_graphs[orig_i].atoms)
                            per_model_cache[m_idx][orig_i] = (
                                mg_cpu[row_i].clone(),
                                nd_cpu[row_i, :n].clone(),
                                ed_cpu[row_i, :n, :n].clone(),
                            )
        return {
            m_idx: [item for item in cache if item is not None]
            for m_idx, cache in per_model_cache.items()
        }

    @torch.inference_mode()
    def _predict_collated(
        self,
        collated: dict,
        ce_vals: torch.Tensor,
        ce_mask: torch.Tensor,
        obs_mz: torch.Tensor,
        obs_prob: torch.Tensor,
        obs_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        prec_surv: torch.Tensor,
        model_idx: int = 0,
        cached_backbone: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        has_missing_ce: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = self._to_device(collated)
        model = self.models[model_idx]
        clf = self.energy_clfs[model_idx]
        ce_vals_d = ce_vals.to(self.device)
        ce_mask_d = ce_mask.to(self.device)
        obs_mz_d = obs_mz.to(self.device)
        obs_prob_d = obs_prob.to(self.device)
        obs_mask_d = obs_mask.to(self.device)
        prec_mz_d = precursor_mz.to(self.device)
        prec_surv_d = prec_surv.to(self.device)

        resolved_ce, resolved_w = resolve_batch_energies(
            ce_vals_d,
            ce_mask_d,
            batch["instrument_id"],
            batch["activation_id"],
            obs_mz_d,
            obs_prob_d,
            obs_mask_d,
            prec_mz_d,
            prec_surv_d,
            energy_clf=clf,
            has_missing_ce=has_missing_ce,
        )
        with self._autocast_ctx():
            if cached_backbone is None:
                mg, nd, ed = model.encode_candidates(
                    batch["atoms"],
                    batch["charges"],
                    batch["bonds"],
                    batch["hydrogens"],
                    batch["atom_exact_masses"],
                    batch["atom_mask"],
                )
            else:
                mg, nd, ed = cached_backbone
            ab_p, c_p = model.predict_condition_params(
                mg, nd, ed, batch, freeze_channel_c=False
            )
            out = model.evaluate_energies(
                ab_p, c_p, batch, resolved_ce, resolved_w, use_channel_c=True
            )
        out["bin_mz"] = batch["bin_mz"]
        out["bin_valid"] = batch["bin_valid"]
        return out

    @torch.inference_mode()
    def predict_batch(
        self,
        items: list[dict],
        ce_vals: torch.Tensor,
        ce_mask: torch.Tensor,
        obs_mz: torch.Tensor,
        obs_prob: torch.Tensor,
        obs_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        prec_surv: torch.Tensor,
        model_idx: int = 0,
        cached_backbone: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        has_missing_ce: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        return self._predict_collated(
            collate_candidate_graphs(items),
            ce_vals,
            ce_mask,
            obs_mz,
            obs_prob,
            obs_mask,
            precursor_mz,
            prec_surv,
            model_idx=model_idx,
            cached_backbone=cached_backbone,
            has_missing_ce=has_missing_ce,
        )

    def parse_unique_smiles(self, smiles_list: list[str]) -> dict:
        unique_smis = sorted(set(smiles_list))
        parsed: list[tuple[str, MolGraph, CleavedMol]] = []
        valid_smis: set[str] = set()
        for smi in unique_smis:
            g = featurize_molecule(smi)
            if g is not None:
                cl = cleave_lability_sorted(g)
                g_slim = replace(g, mol=None)
                parsed.append((smi, g_slim, replace(cl, graph=g_slim)))
                valid_smis.add(smi)
        by_smi = {smi: i for i, (smi, _, _) in enumerate(parsed)}
        return {"parsed": parsed, "by_smi": by_smi, "valid_smis": valid_smis}

    def prepare_candidate_cache(
        self,
        smiles_list: list[str],
        batch_size: int = 64,
        model_indices: list[int] | None = None,
        parsed_cache: dict | None = None,
    ) -> dict:
        if parsed_cache is None:
            parsed_cache = self.parse_unique_smiles(smiles_list)
        parsed = parsed_cache["parsed"]
        encoded = (
            self.encode_unique_molecules(
                [p[1] for p in parsed],
                batch_size=batch_size,
                model_indices=model_indices,
            )
            if parsed
            else {
                m_idx: []
                for m_idx in (
                    list(range(len(self.models)))
                    if model_indices is None
                    else [int(i) for i in model_indices]
                )
            }
        )
        return {
            "parsed": parsed,
            "by_smi": parsed_cache["by_smi"],
            "valid_smis": parsed_cache["valid_smis"],
            "encoded": encoded,
        }

    @torch.inference_mode()
    def _score_smiles(
        self,
        smiles_list: list[str],
        queries: list[dict],
        batch_size: int = 32,
        cache: dict | None = None,
        return_truth_coverage: bool = False,
        model_indices: list[int] | None = None,
        collect_details: bool = False,
    ) -> dict:
        n_cand = len(smiles_list)
        empty_z = np.zeros(n_cand, dtype=np.float64)
        empty_out = {
            "raw_scores": empty_z,
            "z_scores": empty_z,
            "raw_gl_sqrt": empty_z.copy(),
            "z_gl_sqrt": empty_z.copy(),
            "truth_cov": 0.0,
            "details": {},
        }
        if n_cand == 0 or not queries:
            return empty_out

        active_models = (
            list(range(len(self.models)))
            if model_indices is None
            else [int(i) for i in model_indices]
        )
        if cache is None:
            cache = self.prepare_candidate_cache(
                smiles_list, batch_size=batch_size, model_indices=active_models
            )

        parsed: list[tuple[int, MolGraph, CleavedMol, int]] = []
        valid_mask = np.zeros(n_cand, dtype=bool)
        for idx, smi in enumerate(smiles_list):
            if smi in cache["by_smi"]:
                c_i = cache["by_smi"][smi]
                _, g, cl = cache["parsed"][c_i]
                parsed.append((idx, g, cl, c_i))
                valid_mask[idx] = True

        if not parsed:
            return empty_out

        bundles: dict[tuple[int, int, int], list[dict]] = {}
        for q in queries:
            adduct_id = ADDUCT_TO_ID.get(q["adduct"], -1)
            if adduct_id < 0:
                continue
            act_id = ACTIVATION_TO_ID.get(q.get("activation", "CID"), 0)
            inst_id = classify_instrument(
                q.get("instrument", ""), bool(q.get("timstof", False))
            )
            bundles.setdefault((adduct_id, act_id, inst_id), []).append(q)

        if not bundles:
            return empty_out

        raw_scores = np.zeros(n_cand, dtype=np.float64)
        raw_gl_sqrt = np.zeros(n_cand, dtype=np.float64)
        truth_covs: list[float] = []
        detail_lists: dict[str, list[float]] = {
            "top100_cov": [],
            "all_bins_cov": [],
            "ab_bins_cov": [],
            "p_sqrt_top100_mass": [],
            "c_lin_mass": [],
            "c_sqrt_mass": [],
            "eff_peaks": [],
        }
        for m_idx in active_models:
            vocab_c = self.vocabs[m_idx]
            model_cache = cache["encoded"][m_idx]
            for (adduct_id, act_id, inst_id), q_group in bundles.items():
                q_sorted = sorted(
                    q_group,
                    key=lambda x: (
                        0
                        if any(
                            c >= 0 for c in _truncate_ce_steps(x.get("ce_steps"), -1.0)
                        )
                        else 1,
                        float(
                            np.mean(
                                [
                                    c
                                    for c in _truncate_ce_steps(x.get("ce_steps"), -1.0)
                                    if c >= 0
                                ]
                                or [0.0]
                            )
                        ),
                    ),
                )
                chunks = [
                    q_sorted[i : i + MAX_SPECTRA_PER_BUNDLE]
                    for i in range(0, len(q_sorted), MAX_SPECTRA_PER_BUNDLE)
                ]
                cond_scores = np.zeros(n_cand, dtype=np.float64)
                cond_gl_sqrt = np.zeros(n_cand, dtype=np.float64)
                cond_weight_sum = 0.0
                for q_chunk in chunks:
                    s_cnt = len(q_chunk)
                    obs_mzs, obs_probs, prec_survs, tau_ms, ce_lists = (
                        [],
                        [],
                        [],
                        [],
                        [],
                    )
                    max_o = 1
                    max_e = 1
                    has_missing_ce = False
                    known_means = []
                    for q in q_chunk:
                        pm, pp, ps, tm = _filter_peaks_arr(
                            np.asarray(q["mzs"], dtype=np.float32),
                            np.asarray(q["intensities"], dtype=np.float32),
                            float(q["precursor_mz"]),
                        )
                        max_o = max(max_o, len(pm))
                        obs_mzs.append(pm)
                        obs_probs.append(pp)
                        prec_survs.append(ps)
                        tau_ms.append(tm)
                        steps = _truncate_ce_steps(q.get("ce_steps"), -1.0)
                        ce_lists.append(steps)
                        max_e = max(max_e, len(steps))
                        sk = [v for v in steps if v >= 0.0]
                        if not sk and len(pm) > 0:
                            has_missing_ce = True
                        elif sk:
                            known_means.append(float(np.mean(sk)))
                    n_valid_specs = sum(1 for pm in obs_mzs if len(pm) > 0)
                    if n_valid_specs == 0:
                        continue
                    cond_weight_sum += float(n_valid_specs)
                    has_multi_ce = len(known_means) >= 2 and (
                        max(known_means) - min(known_means) > 1.0
                    )

                    layout_cache = cache.setdefault("layouts", {})
                    if len(layout_cache) > 100_000:
                        layout_cache.clear()
                    for start in range(0, len(parsed), batch_size):
                        chunk = parsed[start : start + batch_size]
                        b = len(chunk)
                        items = []
                        for _, g, cl, c_i in chunk:
                            l_key = (m_idx, adduct_id, act_id, c_i)
                            ly = layout_cache.get(l_key)
                            if ly is None:
                                ly = build_sparse_layout(cl, adduct_id, act_id, vocab_c)
                                layout_cache[l_key] = ly
                            items.append(
                                {
                                    "graph": g,
                                    "cleaved": cl,
                                    "layout": ly,
                                    "adduct_id": adduct_id,
                                    "activation_id": act_id,
                                    "instrument_id": inst_id,
                                }
                            )
                        collated = collate_candidate_graphs(items)
                        max_n = collated["atoms"].shape[1]
                        dim_n = model_cache[0][1].shape[-1]
                        dim_e = model_cache[0][2].shape[-1]
                        c_dtype = model_cache[0][0].dtype

                        mg_cpu = torch.stack(
                            [model_cache[c_i][0] for _, _, _, c_i in chunk]
                        )
                        nd_cpu = torch.zeros((b, max_n, dim_n), dtype=c_dtype)
                        ed_cpu = torch.zeros((b, max_n, max_n, dim_e), dtype=c_dtype)
                        for i, (_, g, _, c_i) in enumerate(chunk):
                            n = len(g.atoms)
                            nd_cpu[i, :n] = model_cache[c_i][1]
                            ed_cpu[i, :n, :n] = model_cache[c_i][2]
                        mg_b = mg_cpu.to(device=self.device, dtype=torch.float32)
                        nd_b = nd_cpu.to(device=self.device, dtype=torch.float32)
                        ed_b = ed_cpu.to(device=self.device, dtype=torch.float32)

                        ce_vals_t = torch.full(
                            (b, s_cnt, max_e), -1.0, dtype=torch.float32
                        )
                        ce_mask_t = torch.zeros((b, s_cnt, max_e), dtype=torch.bool)
                        spec_mask_t = torch.zeros((b, s_cnt), dtype=torch.bool)
                        obs_mz_t = torch.zeros((b, s_cnt, max_o), dtype=torch.float32)
                        obs_prob_t = torch.zeros((b, s_cnt, max_o), dtype=torch.float32)
                        obs_mask_t = torch.zeros((b, s_cnt, max_o), dtype=torch.bool)
                        prec_surv_t = torch.zeros((b, s_cnt), dtype=torch.float32)
                        prec_mz_val = float(
                            np.mean([float(q["precursor_mz"]) for q in q_chunk])
                        )
                        prec_mz_t = torch.tensor([prec_mz_val] * b, dtype=torch.float32)

                        for s_i in range(s_cnt):
                            for e_i, e_v in enumerate(ce_lists[s_i][:max_e]):
                                ce_vals_t[:, s_i, e_i] = float(e_v)
                                ce_mask_t[:, s_i, e_i] = True
                            o_n = len(obs_mzs[s_i])
                            spec_mask_t[:, s_i] = o_n > 0
                            if o_n > 0:
                                obs_mz_t[:, s_i, :o_n] = torch.from_numpy(obs_mzs[s_i])
                                obs_prob_t[:, s_i, :o_n] = torch.from_numpy(
                                    obs_probs[s_i]
                                )
                                obs_mask_t[:, s_i, :o_n] = True
                            prec_surv_t[:, s_i] = float(prec_survs[s_i])

                        preds = self._predict_collated(
                            collated,
                            ce_vals_t,
                            ce_mask_t,
                            obs_mz_t,
                            obs_prob_t,
                            obs_mask_t,
                            prec_mz_t,
                            prec_surv_t,
                            model_idx=m_idx,
                            cached_backbone=(mg_b, nd_b, ed_b),
                            has_missing_ce=has_missing_ce,
                        )
                        b_scores = score_candidate_bundle(
                            preds,
                            preds["bin_mz"],
                            preds["bin_valid"],
                            obs_mz_t.to(self.device),
                            obs_prob_t.to(self.device),
                            obs_mask_t.to(self.device),
                            prec_surv_t.to(self.device),
                            ce_vals_t.to(self.device),
                            ce_mask_t.to(self.device),
                            spec_mask_t.to(self.device),
                            precursor_mz=prec_mz_t.to(self.device),
                            has_multi_ce=has_multi_ce,
                        )

                        if collect_details:
                            p_mz_np = preds["bin_mz"].detach().cpu().numpy()
                            p_val_np = preds["bin_valid"].detach().cpu().numpy()
                            p_lin_np = preds["p_lin"].detach().cpu().numpy()
                            p_sqrt_np = preds["p_sqrt"].detach().cpu().numpy()
                            c_lin_np = preds["c_lin_mass"].detach().cpu().numpy()
                            c_sqrt_np = preds["c_sqrt_mass"].detach().cpu().numpy()
                            sorted_queries = []
                            for q_item in q_chunk:
                                qm = np.asarray(q_item["mzs"], dtype=np.float64)
                                qh = np.asarray(q_item["intensities"], dtype=np.float64)
                                q_ord = np.argsort(qm)
                                sorted_queries.append((qm[q_ord], qh[q_ord]))

                        for i, (orig_i, _, _, _) in enumerate(chunk):
                            cond_scores[orig_i] += float(b_scores[i]) * float(
                                n_valid_specs
                            )
                            if collect_details:
                                vm = p_val_np[i]
                                bmz = p_mz_np[i, vm].astype(np.float64)
                                spec_gl = []
                                for s_i in range(s_cnt):
                                    if not len(obs_mzs[s_i]):
                                        continue
                                    blin = p_lin_np[i, s_i, vm].astype(np.float64)
                                    bsqrt = p_sqrt_np[i, s_i, vm].astype(np.float64)
                                    top_idx = np.argsort(-blin)[:100]
                                    qm64, qh64 = sorted_queries[s_i]
                                    spec_gl.append(
                                        float(
                                            match_statistics(
                                                qm64, qh64, bmz[top_idx], bsqrt[top_idx]
                                            )[0]
                                        )
                                    )
                                    if orig_i == 0:
                                        qm_f = obs_mzs[s_i].astype(np.float64)
                                        qp_f = obs_probs[s_i].astype(np.float64)
                                        top100_cov = _cov_within_tol(
                                            bmz[top_idx], qm_f, qp_f
                                        )
                                        truth_covs.append(top100_cov)
                                        detail_lists["top100_cov"].append(top100_cov)
                                        detail_lists["all_bins_cov"].append(
                                            _cov_within_tol(bmz, qm_f, qp_f)
                                        )
                                        ly = items[i]["layout"]
                                        ab_idx = np.unique(
                                            ly.ab_scatter_idx[ly.ab_scatter_idx >= 0]
                                        )
                                        ab_mzs = (
                                            ly.bin_mz[ab_idx]
                                            if len(ab_idx)
                                            else np.zeros(0, dtype=np.float64)
                                        )
                                        detail_lists["ab_bins_cov"].append(
                                            _cov_within_tol(ab_mzs, qm_f, qp_f)
                                        )
                                        detail_lists["p_sqrt_top100_mass"].append(
                                            float(bsqrt[top_idx].sum())
                                        )
                                        detail_lists["c_lin_mass"].append(
                                            float(c_lin_np[i, s_i])
                                        )
                                        detail_lists["c_sqrt_mass"].append(
                                            float(c_sqrt_np[i, s_i])
                                        )
                                        nz = blin[blin > 1e-12]
                                        detail_lists["eff_peaks"].append(
                                            float(np.exp(-(nz * np.log(nz)).sum()))
                                            if len(nz)
                                            else 0.0
                                        )
                                if spec_gl:
                                    cond_gl_sqrt[orig_i] += float(
                                        np.mean(spec_gl)
                                    ) * float(n_valid_specs)
                            elif return_truth_coverage and orig_i == 0:
                                p_mz_0 = preds["bin_mz"][i].detach().cpu().numpy()
                                p_lin_0 = preds["p_lin"][i].detach().cpu().numpy()
                                p_val_0 = preds["bin_valid"][i].detach().cpu().numpy()
                                valid_mzs = p_mz_0[p_val_0]
                                for s_i in range(s_cnt):
                                    if not len(obs_mzs[s_i]):
                                        continue
                                    top_k = np.argsort(-p_lin_0[s_i, p_val_0])[:100]
                                    truth_covs.append(
                                        _cov_within_tol(
                                            valid_mzs[top_k],
                                            obs_mzs[s_i].astype(np.float64),
                                            obs_probs[s_i].astype(np.float64),
                                        )
                                    )
                if cond_weight_sum > 0:
                    raw_scores += (cond_scores / cond_weight_sum) / float(
                        len(active_models)
                    )
                    if collect_details:
                        raw_gl_sqrt += (cond_gl_sqrt / cond_weight_sum) / float(
                            len(active_models)
                        )

        z_scores = standardize_query_scores(raw_scores, valid_mask)
        z_gl_sqrt = (
            standardize_query_scores(raw_gl_sqrt, valid_mask)
            if collect_details
            else empty_z
        )
        if valid_mask.any() and (~valid_mask).any():
            raw_scores[~valid_mask] = float(raw_scores[valid_mask].min()) - 1.0
            if collect_details:
                raw_gl_sqrt[~valid_mask] = float(raw_gl_sqrt[valid_mask].min()) - 1.0
        cov = float(np.mean(truth_covs)) if truth_covs else 0.0
        details = {k: float(np.mean(v)) for k, v in detail_lists.items() if v}
        return {
            "raw_scores": raw_scores,
            "z_scores": z_scores,
            "raw_gl_sqrt": raw_gl_sqrt,
            "z_gl_sqrt": z_gl_sqrt,
            "truth_cov": cov,
            "details": details,
        }

    @torch.inference_mode()
    def score_smiles_against_queries(
        self,
        smiles_list: list[str],
        queries: list[dict],
        batch_size: int = 32,
        cache: dict | None = None,
        return_truth_coverage: bool = False,
        model_indices: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, float]:
        res = self._score_smiles(
            smiles_list,
            queries,
            batch_size=batch_size,
            cache=cache,
            return_truth_coverage=return_truth_coverage,
            model_indices=model_indices,
            collect_details=False,
        )
        if return_truth_coverage:
            return res["raw_scores"], res["z_scores"], res["truth_cov"]
        return res["raw_scores"], res["z_scores"]

    @torch.inference_mode()
    def score_smiles_with_details(
        self,
        smiles_list: list[str],
        queries: list[dict],
        batch_size: int = 32,
        cache: dict | None = None,
        model_indices: list[int] | None = None,
    ) -> dict:
        return self._score_smiles(
            smiles_list,
            queries,
            batch_size=batch_size,
            cache=cache,
            return_truth_coverage=True,
            model_indices=model_indices,
            collect_details=True,
        )

    @torch.inference_mode()
    def score_bundles_batched(
        self,
        bundle_specs: list[dict],
        parsed_by_smi: dict[str, tuple[MolGraph, CleavedMol]],
        layouts_by_key: dict[tuple[str, int, int], SparseSpecLayout],
        encoded_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        smi_to_enc_idx: dict[str, int],
        model_idx: int = 0,
        base_graph_batch: int = 128,
    ) -> list[np.ndarray]:
        scores_out = [
            np.full(len(bs["cands"]), -1e9, dtype=np.float64) for bs in bundle_specs
        ]
        width_groups: dict[int, list[tuple[int, list[tuple[int, str]]]]] = {}
        for bi, bs in enumerate(bundle_specs):
            aid = int(bs["adduct_id"])
            act_id = int(bs["activation_id"])
            valid_slots = [
                (ci, smi)
                for ci, smi in enumerate(bs["cands"])
                if smi in parsed_by_smi
                and smi in smi_to_enc_idx
                and (smi, aid, act_id) in layouts_by_key
            ]
            if not valid_slots or not any(len(m) > 0 for m in bs["obs_mzs"]):
                continue
            max_n = max(len(parsed_by_smi[smi][0].atoms) for _, smi in valid_slots)
            w = bucket_width(max_n)
            width_groups.setdefault(w, []).append((bi, valid_slots))

        if not width_groups:
            return scores_out

        c_dtype = encoded_cache[0][0].dtype
        dim_n = encoded_cache[0][1].shape[-1]
        dim_e = encoded_cache[0][2].shape[-1]

        for w in sorted(width_groups):
            entries = width_groups[w]
            max_graphs = max(34, width_scaled_batch_size(w, base_graph_batch))
            batches: list[list[tuple[int, list[tuple[int, str]]]]] = []
            cur_batch: list[tuple[int, list[tuple[int, str]]]] = []
            cur_g = 0
            for item in entries:
                ng = len(item[1])
                if cur_batch and cur_g + ng > max_graphs:
                    batches.append(cur_batch)
                    cur_batch = [item]
                    cur_g = ng
                else:
                    cur_batch.append(item)
                    cur_g += ng
            if cur_batch:
                batches.append(cur_batch)

            for batch_bundles in batches:
                flat_items: list[dict] = []
                flat_enc: list[int] = []
                flat_n: list[int] = []
                owner_list: list[int] = []
                spec_items: list[dict] = []
                slot_map: list[tuple[int, int]] = []
                for q_i, (bi, valid_slots) in enumerate(batch_bundles):
                    bs = bundle_specs[bi]
                    aid = int(bs["adduct_id"])
                    act_id = int(bs["activation_id"])
                    inst_id = int(bs["instrument_id"])
                    spec_items.append(
                        {
                            "obs_mzs": bs["obs_mzs"],
                            "obs_probs": bs["obs_probs"],
                            "ce_steps": bs["ce_steps"],
                            "prec_surv": bs["prec_surv"],
                            "tau_m": bs["tau_m"],
                            "precursor_mz": bs["precursor_mz"],
                        }
                    )
                    for orig_ci, smi in valid_slots:
                        g, cl = parsed_by_smi[smi]
                        ly = layouts_by_key[(smi, aid, act_id)]
                        flat_items.append(
                            {
                                "graph": g,
                                "cleaved": cl,
                                "layout": ly,
                                "adduct_id": aid,
                                "activation_id": act_id,
                                "instrument_id": inst_id,
                            }
                        )
                        flat_enc.append(smi_to_enc_idx[smi])
                        flat_n.append(len(g.atoms))
                        owner_list.append(q_i)
                        slot_map.append((bi, orig_ci))

                collated = collate_candidate_graphs(flat_items)
                spec_fields = _collate_spectra_fields(spec_items)
                total_g = len(flat_items)
                max_n = int(collated["atoms"].shape[1])

                mg_cpu = torch.stack([encoded_cache[e_i][0] for e_i in flat_enc])
                nd_cpu = torch.zeros((total_g, max_n, dim_n), dtype=c_dtype)
                ed_cpu = torch.zeros((total_g, max_n, max_n, dim_e), dtype=c_dtype)
                for row_i, (e_i, n_at) in enumerate(zip(flat_enc, flat_n, strict=True)):
                    nd_cpu[row_i, :n_at] = encoded_cache[e_i][1]
                    ed_cpu[row_i, :n_at, :n_at] = encoded_cache[e_i][2]

                mg_b = mg_cpu.to(device=self.device, dtype=torch.float32)
                nd_b = nd_cpu.to(device=self.device, dtype=torch.float32)
                ed_b = ed_cpu.to(device=self.device, dtype=torch.float32)
                owner = torch.tensor(owner_list, device=self.device, dtype=torch.long)

                ce_vals_b = spec_fields["ce_vals"].to(self.device)[owner]
                ce_mask_b = spec_fields["ce_mask"].to(self.device)[owner]
                obs_mz_b = spec_fields["obs_mz"].to(self.device)[owner]
                obs_prob_b = spec_fields["obs_prob"].to(self.device)[owner]
                obs_mask_b = spec_fields["obs_mask"].to(self.device)[owner]
                prec_surv_b = spec_fields["prec_surv"].to(self.device)[owner]
                spec_mask_b = spec_fields["spec_mask"].to(self.device)[owner]
                prec_mz_b = spec_fields["precursor_mz"].to(self.device)[owner]

                preds = self._predict_collated(
                    collated,
                    ce_vals_b,
                    ce_mask_b,
                    obs_mz_b,
                    obs_prob_b,
                    obs_mask_b,
                    prec_mz_b,
                    prec_surv_b,
                    model_idx=model_idx,
                    cached_backbone=(mg_b, nd_b, ed_b),
                    has_missing_ce=spec_fields["has_missing_ce"],
                )
                flat_scores = (
                    score_candidate_bundle(
                        preds,
                        preds["bin_mz"],
                        preds["bin_valid"],
                        obs_mz_b,
                        obs_prob_b,
                        obs_mask_b,
                        prec_surv_b,
                        ce_vals_b,
                        ce_mask_b,
                        spec_mask_b,
                        precursor_mz=prec_mz_b,
                        has_multi_ce=spec_fields["has_multi_ce"],
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                for row_i, (bi, orig_ci) in enumerate(slot_map):
                    scores_out[bi][orig_ci] = float(flat_scores[row_i])
        return scores_out
