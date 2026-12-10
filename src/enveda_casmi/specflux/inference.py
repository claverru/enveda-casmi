from pathlib import Path

import numpy as np
import torch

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
    MAX_CE_STEPS,
    _filter_peaks_arr,
    _truncate_ce_steps,
    classify_instrument,
    collate_candidate_graphs,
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


class SpecFluxPredictor:
    def __init__(
        self,
        models: list[SpecFluxModel],
        energy_clfs: list[EnergyDepthClassifier],
        vocabs: list[ChannelCVocab | None],
        device: torch.device,
        use_fp16: bool = True,
    ):
        self.device = device
        self.use_fp16 = bool(use_fp16 and device.type == "cuda")
        self.dtype = torch.float16 if self.use_fp16 else torch.float32
        self.models = []
        for m in models:
            m.eval()
            m.to(device=device, dtype=self.dtype)
            self.models.append(m)
        self.energy_clfs = []
        for clf in energy_clfs:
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
        models: list[SpecFluxModel] = []
        clfs: list[EnergyDepthClassifier] = []
        vocabs: list[ChannelCVocab | None] = []
        for path in bundle_paths:
            ckpt_path = path / "model.pt" if path.is_dir() else path
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = SpecFluxConfig.model_validate(payload["config"])
            model = SpecFluxModel(cfg, pretrained=False)
            model.load_state_dict(payload["state_dict"], strict=True)
            models.append(model)

            clf = EnergyDepthClassifier()
            if "energy_clf" in payload and payload["energy_clf"] is not None:
                clf.load_state_dict(payload["energy_clf"], strict=True)
            clfs.append(clf)

            if "vocab_c" in payload and payload["vocab_c"] is not None:
                vc = payload["vocab_c"]
                vocabs.append(
                    ChannelCVocab(
                        frag_formulas=np.asarray(vc["frag_formulas"], dtype=np.int16),
                        nl_formulas=np.asarray(vc["nl_formulas"], dtype=np.int16),
                        frag_masses=np.asarray(vc["frag_masses"], dtype=np.float64),
                        nl_masses=np.asarray(vc["nl_masses"], dtype=np.float64),
                    )
                )
            else:
                vocabs.append(None)
        return cls(models, clfs, vocabs, dev, use_fp16=use_fp16)

    def _to_device(self, batch: dict) -> dict:
        out = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                if v.is_floating_point():
                    target_dtype = (
                        torch.float32
                        if k in ("bin_mz", "atom_exact_masses")
                        else self.dtype
                    )
                    out[k] = v.to(device=self.device, dtype=target_dtype)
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
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        buckets: dict[int, list[int]] = {}
        for idx, g in enumerate(mol_graphs):
            buckets.setdefault(bucket_width(len(g.atoms)), []).append(idx)

        n_mols = len(mol_graphs)
        per_model_cache: list[
            list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]
        ] = [[None] * n_mols for _ in self.models]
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

                for m_idx, model in enumerate(self.models):
                    mg, nd, ed = model.encode_candidates(
                        atoms_d, charges_d, bonds_d, hydrogens_d, masses_d, mask_d
                    )
                    for row_i, orig_i in enumerate(chunk_idx):
                        n = len(mol_graphs[orig_i].atoms)
                        per_model_cache[m_idx][orig_i] = (
                            mg[row_i],
                            nd[row_i, :n],
                            ed[row_i, :n, :n],
                        )
        return [
            [item for item in cache if item is not None] for cache in per_model_cache
        ]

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
            obs_mz_d,
            obs_prob_d,
            obs_mask_d,
            prec_mz_d,
            prec_surv_d,
            energy_clf=clf,
        )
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
        out = model.evaluate_energies(ab_p, c_p, batch, resolved_ce, resolved_w)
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
        )

    @torch.inference_mode()
    def score_smiles_against_queries(
        self,
        smiles_list: list[str],
        queries: list[dict],
        batch_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_cand = len(smiles_list)
        if n_cand == 0 or not queries:
            zeros = np.zeros(n_cand, dtype=np.float64)
            return zeros, zeros

        parsed: list[tuple[int, MolGraph, CleavedMol]] = []
        valid_mask = np.zeros(n_cand, dtype=bool)
        for idx, smi in enumerate(smiles_list):
            g = featurize_molecule(smi)
            if g is not None:
                parsed.append((idx, g, cleave_lability_sorted(g)))
                valid_mask[idx] = True

        if not parsed:
            zeros = np.zeros(n_cand, dtype=np.float64)
            return zeros, zeros

        mol_graphs = [p[1] for p in parsed]
        encoded_per_model = self.encode_unique_molecules(
            mol_graphs, batch_size=batch_size
        )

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

        raw_scores = np.zeros(n_cand, dtype=np.float64)
        for m_idx in range(len(self.models)):
            vocab_c = self.vocabs[m_idx]
            model_cache = encoded_per_model[m_idx]
            for (adduct_id, act_id, inst_id), q_group in bundles.items():
                q_sorted = sorted(
                    q_group,
                    key=lambda x: float(
                        np.mean(_truncate_ce_steps(x.get("ce_steps"), -1.0))
                    ),
                )
                s_cnt = len(q_sorted)
                obs_mzs, obs_probs, prec_survs, tau_ms, ce_lists = [], [], [], [], []
                max_o = 1
                for q in q_sorted:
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
                    ce_lists.append(_truncate_ce_steps(q.get("ce_steps"), -1.0))

                for start in range(0, len(parsed), batch_size):
                    chunk = parsed[start : start + batch_size]
                    b = len(chunk)
                    items = []
                    for orig_i, g, cl in chunk:
                        ly: SparseSpecLayout = build_sparse_layout(
                            cl, adduct_id, act_id, vocab_c
                        )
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

                    mg_b = torch.stack([model_cache[start + i][0] for i in range(b)])
                    nd_b = torch.zeros(
                        (b, max_n, dim_n), device=self.device, dtype=self.dtype
                    )
                    ed_b = torch.zeros(
                        (b, max_n, max_n, dim_e), device=self.device, dtype=self.dtype
                    )
                    for i, (_, g, _) in enumerate(chunk):
                        n = len(g.atoms)
                        nd_b[i, :n] = model_cache[start + i][1]
                        ed_b[i, :n, :n] = model_cache[start + i][2]

                    ce_vals_t = torch.full(
                        (b, s_cnt, MAX_CE_STEPS), -1.0, dtype=torch.float32
                    )
                    ce_mask_t = torch.zeros((b, s_cnt, MAX_CE_STEPS), dtype=torch.bool)
                    spec_mask_t = torch.ones((b, s_cnt), dtype=torch.bool)
                    obs_mz_t = torch.zeros((b, s_cnt, max_o), dtype=torch.float32)
                    obs_prob_t = torch.zeros((b, s_cnt, max_o), dtype=torch.float32)
                    obs_mask_t = torch.zeros((b, s_cnt, max_o), dtype=torch.bool)
                    prec_surv_t = torch.zeros((b, s_cnt), dtype=torch.float32)
                    tau_m_t = torch.ones((b, s_cnt), dtype=torch.float32)
                    prec_mz_val = float(
                        np.mean([float(q["precursor_mz"]) for q in q_sorted])
                    )
                    prec_mz_t = torch.tensor([prec_mz_val] * b, dtype=torch.float32)

                    for s_i in range(s_cnt):
                        for e_i, e_v in enumerate(ce_lists[s_i][:MAX_CE_STEPS]):
                            ce_vals_t[:, s_i, e_i] = float(e_v)
                            ce_mask_t[:, s_i, e_i] = True
                        o_n = len(obs_mzs[s_i])
                        if o_n > 0:
                            obs_mz_t[:, s_i, :o_n] = torch.from_numpy(obs_mzs[s_i])
                            obs_prob_t[:, s_i, :o_n] = torch.from_numpy(obs_probs[s_i])
                            obs_mask_t[:, s_i, :o_n] = True
                        prec_surv_t[:, s_i] = float(prec_survs[s_i])
                        tau_m_t[:, s_i] = float(tau_ms[s_i])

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
                    )
                    b_scores = score_candidate_bundle(
                        preds,
                        preds["bin_mz"],
                        preds["bin_valid"],
                        obs_mz_t.to(self.device),
                        obs_prob_t.to(self.device),
                        obs_mask_t.to(self.device),
                        tau_m_t.to(self.device),
                        prec_surv_t.to(self.device),
                        ce_vals_t.to(self.device),
                        ce_mask_t.to(self.device),
                        spec_mask_t.to(self.device),
                        precursor_mz=prec_mz_t.to(self.device),
                    )
                    for i, (orig_i, _, _) in enumerate(chunk):
                        raw_scores[orig_i] += float(b_scores[i]) / float(
                            len(self.models)
                        )

        if (~valid_mask).any() and valid_mask.any():
            raw_scores[~valid_mask] = float(raw_scores[valid_mask].min()) - 1.0
        z_scores = standardize_query_scores(raw_scores, valid_mask)
        return raw_scores, z_scores
