import math
from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from enveda_casmi.modeling.graph_encoder import GraphEncoderConfig
from enveda_casmi.specflux.losses import stage1_loss, stage2_loss
from enveda_casmi.specflux.model import SpecFluxConfig, SpecFluxModel
from enveda_casmi.specflux.scoring import (
    resolve_batch_energies,
    score_candidate_bundle,
)
from enveda_casmi.training.runs import ClippedModule, step_schedule


class SpecFluxTrainSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: SpecFluxConfig = Field(default_factory=SpecFluxConfig)
    backbone_lr: float = Field(default=5e-5, gt=0)
    upper_backbone_lr: float = Field(default=1.5e-4, gt=0)
    head_lr: float = Field(default=3e-4, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    warmup_steps: int = Field(default=1000, gt=0)
    total_steps: int = Field(default=34_690, gt=0)
    freeze_c_steps: int = Field(default=1950, ge=0)
    c_mass_weight: float = Field(default=0.02, ge=0)
    stage: Literal[1, 2] = 1
    stage2_smoothing: float = Field(default=0.02, ge=0, lt=1)
    stage2_anchor_weight: float = Field(default=0.5, ge=0)
    tau_init: float = Field(default=0.15, gt=0.03)
    precision: str = Field(default="bf16-mixed")


def _compute_gt_c_hit(
    bin_mz: torch.Tensor,
    c_scatter_idx: torch.Tensor,
    c_valid_mask: torch.Tensor,
    obs_mz: torch.Tensor,
    obs_mask: torch.Tensor,
    spec_mask: torch.Tensor,
) -> torch.Tensor:
    b, c_max = c_valid_mask.shape
    s, p_obs = obs_mz.shape[1], obs_mz.shape[2]
    max_p = bin_mz.shape[1]
    safe_idx = torch.where(c_valid_mask, c_scatter_idx.clamp(0, max(max_p - 1, 0)), 0)
    c_mz = bin_mz.gather(1, safe_idx).float()
    c_mz_exp = c_mz.unsqueeze(1).expand(b, s, c_max).reshape(b * s, c_max).contiguous()

    obs_safe = (
        torch.where(
            obs_mask, obs_mz.float(), torch.full_like(obs_mz, 1e9, dtype=torch.float32)
        )
        .reshape(b * s, p_obs)
        .contiguous()
    )
    obs_m_flat = obs_mask.reshape(b * s, p_obs)
    n_valid = obs_m_flat.sum(dim=-1, keepdim=True)
    max_v_idx = (n_valid - 1).clamp(min=0)
    idx_r = torch.minimum(
        torch.searchsorted(obs_safe, c_mz_exp).clamp(0, max(p_obs - 1, 0)),
        max_v_idx,
    )
    idx_l = (idx_r - 1).clamp(min=0)
    mz_l = obs_safe.gather(-1, idx_l)
    mz_r = obs_safe.gather(-1, idx_r)
    v_l = obs_m_flat.gather(-1, idx_l)
    v_r = obs_m_flat.gather(-1, idx_r)
    tol = torch.maximum(20e-6 * c_mz_exp, torch.full_like(c_mz_exp, 0.015))
    hit_l = ((c_mz_exp - mz_l).abs() <= tol) & v_l
    hit_r = ((c_mz_exp - mz_r).abs() <= tol) & v_r
    hit_spec = (hit_l | hit_r).view(b, s, c_max) & spec_mask.view(b, s, 1)
    return hit_spec.any(dim=1) & c_valid_mask


class SpecFluxLightningModule(ClippedModule):
    def __init__(
        self,
        settings: SpecFluxTrainSettings,
        pretrained: bool = True,
        graph_config: GraphEncoderConfig | None = None,
    ):
        super().__init__()
        self.settings = settings
        self.model = SpecFluxModel(
            settings.model, pretrained=pretrained, graph_config=graph_config
        )
        if settings.stage == 2:
            init_val = math.log(math.expm1(max(settings.tau_init - 0.03, 1e-3)))
            self.raw_tau = nn.Parameter(torch.tensor(init_val, dtype=torch.float32))
        else:
            self.raw_tau = None

    def current_tau(self) -> torch.Tensor:
        assert self.raw_tau is not None
        return F.softplus(self.raw_tau) + 0.03

    def stage1_step(
        self, batch: dict, freeze_c: bool, use_gt_c_union: bool = True
    ) -> tuple[torch.Tensor, dict]:
        ce_vals, ce_weights = resolve_batch_energies(
            batch["ce_vals"],
            batch["ce_mask"],
            batch["activation_id"],
            has_missing_ce=batch.get("has_missing_ce"),
            use_missing_token=True,
        )
        gt_c_hit = (
            None
            if freeze_c
            else _compute_gt_c_hit(
                batch["bin_mz"],
                batch["c_scatter_idx"],
                batch["c_valid_mask"],
                batch["obs_mz"],
                batch["obs_mask"],
                batch["spec_mask"],
            )
        )
        preds = self.model(
            batch,
            ce_vals,
            ce_weights,
            freeze_channel_c=freeze_c,
            gt_c_hit=(gt_c_hit if use_gt_c_union else None),
        )
        return stage1_loss(
            preds,
            batch,
            c_mass_weight=self.settings.c_mass_weight,
            gt_c_hit=gt_c_hit,
            c_top_k=self.settings.model.c_top_k,
        )

    def stage2_step(self, batch: dict) -> tuple[torch.Tensor, dict]:
        gb = batch["graph_batch"]
        owner = batch["cand_owner"]
        slot = batch["cand_slot"]
        q_count, k_max = batch["cand_valid"].shape

        ce_vals_b = batch["ce_vals"][owner]
        ce_mask_b = batch["ce_mask"][owner]
        obs_mz_b = batch["obs_mz"][owner]
        obs_prob_b = batch["obs_prob"][owner]
        obs_mask_b = batch["obs_mask"][owner]
        prec_surv_b = batch["prec_surv"][owner]
        spec_mask_b = batch["spec_mask"][owner]
        precursor_mz_b = batch["precursor_mz"][owner]

        resolved_ce, resolved_w = resolve_batch_energies(
            ce_vals_b,
            ce_mask_b,
            gb["activation_id"],
            has_missing_ce=batch.get("has_missing_ce"),
            use_missing_token=True,
        )
        gt_c_hit_b = _compute_gt_c_hit(
            gb["bin_mz"],
            gb["c_scatter_idx"],
            gb["c_valid_mask"],
            obs_mz_b,
            obs_mask_b,
            spec_mask_b,
        )
        preds = self.model(
            gb,
            resolved_ce,
            resolved_w,
            freeze_channel_c=False,
            gt_c_hit=None,
        )
        flat_scores = score_candidate_bundle(
            preds,
            gb["bin_mz"],
            gb["bin_valid"],
            obs_mz_b,
            obs_prob_b,
            obs_mask_b,
            prec_surv_b,
            ce_vals_b,
            ce_mask_b,
            spec_mask_b,
            precursor_mz=precursor_mz_b,
            has_multi_ce=batch.get("has_multi_ce"),
        )

        score_grid = torch.full(
            (q_count, k_max), -1e4, dtype=torch.float32, device=flat_scores.device
        )
        score_grid[owner, slot] = flat_scores

        truth_mask = slot == 0
        truth_preds = {
            k: v[truth_mask]
            for k, v in preds.items()
            if torch.is_tensor(v) and v.shape[0] == len(truth_mask)
        }
        truth_gb = {
            "bin_mz": gb["bin_mz"][truth_mask],
            "bin_valid": gb["bin_valid"][truth_mask],
            "c_valid_mask": gb["c_valid_mask"][truth_mask],
            "obs_mz": batch["obs_mz"],
            "obs_prob": batch["obs_prob"],
            "obs_mask": batch["obs_mask"],
            "precursor_mz": batch["precursor_mz"],
            "tau_m": batch["tau_m"],
            "spec_mask": batch["spec_mask"],
            "prec_surv": batch["prec_surv"],
            "ce_vals": batch["ce_vals"],
            "ce_mask": batch["ce_mask"],
        }
        t_stage1, _ = stage1_loss(
            truth_preds,
            truth_gb,
            c_mass_weight=self.settings.c_mass_weight,
            gt_c_hit=gt_c_hit_b[truth_mask],
            c_top_k=self.settings.model.c_top_k,
        )
        return stage2_loss(
            score_grid,
            batch["cand_valid"],
            self.current_tau(),
            t_stage1,
            smoothing=self.settings.stage2_smoothing,
            stage1_weight=self.settings.stage2_anchor_weight,
        )

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        if self.settings.stage == 1:
            freeze_c = self.global_step < self.settings.freeze_c_steps
            loss, metrics = self.stage1_step(
                batch, freeze_c=freeze_c, use_gt_c_union=True
            )
            bs = int(batch["atoms"].shape[0])
        else:
            loss, metrics = self.stage2_step(batch)
            bs = int(batch["cand_valid"].shape[0])
        for k, v in metrics.items():
            self.log(f"train/{k}", v, prog_bar=(k == "loss"), batch_size=bs)
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        if self.settings.stage == 1:
            _, metrics = self.stage1_step(batch, freeze_c=False, use_gt_c_union=False)
            bs = int(batch["atoms"].shape[0])
        else:
            _, metrics = self.stage2_step(batch)
            bs = int(batch["cand_valid"].shape[0])
        for k, v in metrics.items():
            self.log(
                f"val/{k}", v, prog_bar=(k == "loss"), sync_dist=False, batch_size=bs
            )

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        if self.trainer is not None and self.trainer.train_dataloader is not None:
            bs = getattr(self.trainer.train_dataloader, "batch_sampler", None)
            if bs is not None and hasattr(bs, "epoch"):
                checkpoint["sampler_epoch"] = int(bs.epoch)

    def configure_optimizers(self):
        bb = self.model.backbone
        enc = bb.encoder
        split = bb.split_layer
        lower_modules = (
            bb.atom_ext,
            bb.charge_emb,
            enc.hydrogen,
            enc.node_in,
            enc.bond,
            enc.pair_in,
            enc.global_in,
            *enc.layers[:split],
        )
        upper_modules = (
            *enc.layers[split:],
            enc.readout,
            enc.readout_norm,
        )
        lower_params = {p for m in lower_modules for p in m.parameters()}
        upper_params = {p for m in upper_modules for p in m.parameters()}
        linear_weights = {
            m.weight for m in self.model.modules() if isinstance(m, nn.Linear)
        }

        groups = []
        role_map = {}
        for p in self.parameters():
            if not p.requires_grad:
                continue
            if p in lower_params:
                role_map[p] = "lower"
            elif p in upper_params:
                role_map[p] = "upper"
            else:
                role_map[p] = "head"

        for role, lr in (
            ("lower", self.settings.backbone_lr),
            ("upper", self.settings.upper_backbone_lr),
            ("head", self.settings.head_lr),
        ):
            w_decay = [
                p
                for p in self.parameters()
                if p.requires_grad and role_map[p] == role and (p in linear_weights)
            ]
            no_decay = [
                p
                for p in self.parameters()
                if p.requires_grad and role_map[p] == role and (p not in linear_weights)
            ]
            if w_decay:
                groups.append(
                    {
                        "params": w_decay,
                        "lr": lr,
                        "weight_decay": self.settings.weight_decay,
                    }
                )
            if no_decay:
                groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})

        use_fused = torch.cuda.is_available() and self.settings.precision != "16-mixed"
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=use_fused)
        warmup = max(
            1, min(self.settings.warmup_steps, max(1, self.settings.total_steps // 10))
        )
        total = max(warmup + 1, self.settings.total_steps)

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            progress = min(1.0, float(step - warmup) / float(total - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

        return step_schedule(opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda))
