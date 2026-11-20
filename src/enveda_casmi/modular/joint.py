import json
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import load_bond_marginals
from enveda_casmi.mist.model import Mist
from enveda_casmi.modeling.encoder import PRIOR_RANGE
from enveda_casmi.modeling.memory import STRUCTURE_BUFFERS
from enveda_casmi.modeling.model import LOG_VARIANCE_RANGE, MoleculeModel
from enveda_casmi.modeling.tokens import SpectrumTokens
from enveda_casmi.modular.fingerprints import FRAGMENT_SPECTRA
from enveda_casmi.modular.formulas import candidate_scores
from enveda_casmi.provenance import MANIFEST, sha256_file
from enveda_casmi.training.pretraining import DECODER_PREFIXES, bit_tokens

REBUILT_BUFFERS = (*STRUCTURE_BUFFERS, "memory.embeddings")
UNCHUNKED_TOKENS = 21
PAIR_BUDGET = 300_000
NOVEL_DROP_RATE = 0.2
NOVEL_INJECT_RATE = 0.25
MEMORY_EMBEDDINGS = "memory_embeddings.npy"
MEMORY_OWNERS = "memory_owners.npy"


def mist_weights(path: Path) -> Mist:
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    device = torch.device("cpu")
    return Mist.load(path, device) if "mist" in saved else Mist.released(path, device)


def load_memory(
    joint: "JointModel", folder: Path, checkpoint: Path, device: torch.device
) -> None:
    built_from = json.loads((folder / MANIFEST).read_text())["checkpoint_sha256"]
    if sha256_file(checkpoint) != built_from:
        raise ValueError(f"{folder} holds the bank memory of another checkpoint")
    memory = joint.model.encoder.memory
    memory.embeddings = torch.from_numpy(np.load(folder / MEMORY_EMBEDDINGS)).to(device)
    memory.owners.copy_(torch.from_numpy(np.load(folder / MEMORY_OWNERS)))


def blend(bits: torch.Tensor, mist: torch.Tensor, weight: float) -> torch.Tensor:
    return (1 - weight) * bits.float() + weight * mist.float()


def noised_bits(
    probabilities: torch.Tensor, truth: torch.Tensor, strength: float
) -> torch.Tensor:
    drop = (truth > 0) & (torch.rand_like(probabilities) < strength * NOVEL_DROP_RATE)
    inject = torch.rand_like(probabilities) < strength * NOVEL_INJECT_RATE
    partners = torch.randperm(len(probabilities), device=probabilities.device)
    other = probabilities.detach()[partners]
    return torch.maximum(probabilities.masked_fill(drop, 0.0), other * inject)


@dataclass(frozen=True)
class FragmentedTokens(SpectrumTokens):
    bits: int

    def select(self, index) -> "FragmentedTokens":
        return FragmentedTokens(self.values[index], self.padding[index], self.bits)

    def summary(self) -> torch.Tensor:
        return SpectrumTokens(
            self.values[:, : self.bits], self.padding[:, : self.bits]
        ).summary()


@dataclass(frozen=True)
class Switches:
    fragment_cap: int | None
    mist_weight: float
    frozen_encoder: bool
    detach_encoder_bits: bool
    detach_mist: bool
    frozen_mist: bool


@dataclass(frozen=True)
class FragmentStates:
    states: torch.Tensor
    intensities: torch.Tensor
    owners: torch.Tensor
    slots: torch.Tensor


@dataclass(frozen=True)
class EncoderOutputs:
    mean: torch.Tensor
    log_variance: torch.Tensor
    retrieval: torch.Tensor
    votes: list | None
    logits: torch.Tensor | None
    bits: torch.Tensor


@dataclass(frozen=True)
class JointOutputs:
    encoded: EncoderOutputs
    weights: torch.Tensor
    fingerprints: list[torch.Tensor]
    probabilities: torch.Tensor
    fragments: FragmentStates | None


class JointModel(nn.Module):
    def __init__(
        self,
        model: MoleculeModel,
        fingerprint: Mist,
        prior_only: bool,
        fragment_tokens: bool,
    ):
        super().__init__()
        self.model = model
        self.fingerprint = fingerprint
        self.prior_only = prior_only
        self.fragments = None
        if fragment_tokens:
            self.fragments = nn.Linear(
                fingerprint.settings["hidden"],
                model.encoder.predictor.embedding.embedding_dim,
            )
            nn.init.zeros_(self.fragments.weight)
            nn.init.zeros_(self.fragments.bias)

    @classmethod
    def released(
        cls,
        config: ExperimentConfig,
        encoder: Path,
        decoder: Path,
        fingerprint: Path,
        prior_only: bool,
        fragment_tokens: bool,
    ) -> "JointModel":
        model = MoleculeModel(config)
        saved = torch.load(encoder, map_location="cpu", weights_only=False, mmap=True)
        state = {
            name.removeprefix("model."): value
            for name, value in saved["state_dict"].items()
            if not name.removeprefix("model.").startswith(DECODER_PREFIXES)
        }
        decoded = torch.load(decoder, map_location="cpu", weights_only=True)
        if not all(name.startswith(DECODER_PREFIXES) for name in decoded):
            raise ValueError(f"not a decoder file: {decoder}")
        loaded = model.load_state_dict(state | decoded, strict=False)
        if loaded.unexpected_keys:
            raise ValueError(f"unknown weights: {loaded.unexpected_keys[:5]}")
        model.diffusion.marginals.copy_(load_bond_marginals(config.pretraining_dir))
        model.encoder.memory.load_structures(config.structures_dir)
        return cls(model, mist_weights(fingerprint), prior_only, fragment_tokens)

    @classmethod
    def load(
        cls, path: Path, config: ExperimentConfig, prior_only: bool
    ) -> "JointModel":
        saved = torch.load(path, map_location="cpu", weights_only=False)
        joint = cls(
            MoleculeModel(config),
            Mist(**saved["fingerprint_settings"]),
            prior_only,
            "joint.fragments.weight" in saved["state_dict"],
        )
        loaded = joint.load_state_dict(
            {
                name.removeprefix("joint."): value
                for name, value in saved["state_dict"].items()
            },
            strict=False,
        )
        missing = [
            name for name in loaded.missing_keys if not name.endswith(REBUILT_BUFFERS)
        ]
        if missing or loaded.unexpected_keys:
            raise ValueError(
                f"weights differ: {missing[:5]} {loaded.unexpected_keys[:5]}"
            )
        joint.model.encoder.memory.load_structures(config.structures_dir)
        return joint

    def formula(self, batch: dict, formula_only: bool = False) -> EncoderOutputs:
        encoder = self.model.encoder
        tokens, padding, strengths, precursor = encoder.backbone_tokens(batch)
        spectrum, readout = encoder.mixed_memory(
            tokens,
            padding,
            strengths,
            batch["spectrum_molecule"],
            batch["molecules"],
            batch["token_width"],
        )
        mean, log_variance = self.model.formula(spectrum.summary()).chunk(2, dim=-1)
        log_variance = log_variance.clamp(*LOG_VARIANCE_RANGE)
        if formula_only:
            return EncoderOutputs(mean, log_variance, None, None, None, None)
        prior, votes, retrieval = encoder.neighbour_prior(batch, precursor)
        if self.prior_only:
            return EncoderOutputs(mean, log_variance, retrieval, votes, None, prior)
        logits = encoder.predictor.logits(
            readout,
            padding,
            batch["spectrum_molecule"],
            torch.logit(prior.clamp(*PRIOR_RANGE)),
            batch["peak_tokens"],
            spectrum,
        )
        return EncoderOutputs(
            mean, log_variance, retrieval, votes, logits, logits.float().sigmoid()
        )

    def candidate_fingerprints(
        self, tokens: torch.Tensor, intensities: torch.Tensor, adducts: torch.Tensor
    ) -> list[torch.Tensor]:
        size, count, width = tokens.shape[:3]
        flat = (
            tokens.flatten(0, 1),
            intensities.flatten(0, 1),
            adducts.repeat_interleave(count),
        )
        if width <= UNCHUNKED_TOKENS or not torch.is_grad_enabled():
            outputs = self.fingerprint(*flat)
        else:
            rows = max(1, PAIR_BUDGET // width**2)
            parts = [
                checkpoint(
                    self.fingerprint,
                    *(value[start : start + rows].clone() for value in flat),
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
                for start in range(0, len(flat[0]), rows)
            ]
            outputs = [torch.cat(level) for level in zip(*parts, strict=True)]
        return [part.view(size, count, -1) for part in outputs]

    def forward(self, batch: dict, switches: Switches) -> JointOutputs:
        fragment_cap = switches.fragment_cap
        with torch.no_grad() if switches.frozen_encoder else nullcontext():
            encoded = self.formula(
                batch, switches.frozen_encoder and switches.mist_weight == 1
            )
        valid = batch["candidate_valid"]
        scores = candidate_scores(
            batch["candidates"],
            valid,
            encoded.mean,
            encoded.log_variance,
            batch["neutral_masses"],
        )
        weights = scores.softmax(dim=1)
        tokens, intensities = batch["mist_tokens"], batch["mist_intensities"]
        adducts = batch["mist_adducts"]
        fragments = None
        with torch.no_grad() if switches.frozen_mist else nullcontext():
            if self.fragments is not None:
                outputs, fragments = self.fragment_pass(batch)
                truth = [part[:, 0] for part in outputs]
            elif fragment_cap is None:
                outputs = self.candidate_fingerprints(tokens, intensities, adducts)
                truth = [part[:, 0] for part in outputs]
            else:
                truth = self.fingerprint(tokens[:, 0], intensities[:, 0], adducts)
                kept = fragment_cap + 1
                outputs = self.candidate_fingerprints(
                    tokens[:, :, :kept].contiguous(),
                    intensities[:, :, :kept].contiguous(),
                    adducts,
                )
        shares = weights[batch["mist_owners"]] * batch["mist_shares"].unsqueeze(-1)
        mixed = weights.new_zeros(len(weights), outputs[-1].shape[-1]).index_add_(
            0,
            batch["mist_owners"],
            (shares.unsqueeze(-1) * outputs[-1].float()).sum(dim=1),
        )
        if switches.detach_mist:
            mixed = mixed.detach()
            if fragments is not None:
                fragments = replace(fragments, states=fragments.states.detach())
        if encoded.bits is None:
            return JointOutputs(encoded, weights, truth, mixed, fragments)
        bits = encoded.bits.detach() if switches.detach_encoder_bits else encoded.bits
        return JointOutputs(
            encoded,
            weights,
            truth,
            blend(bits, mixed, switches.mist_weight),
            fragments,
        )

    def fragment_pass(self, batch: dict) -> tuple[list, FragmentStates]:
        tokens, intensities = batch["mist_tokens"], batch["mist_intensities"]
        size, count = tokens.shape[:2]
        flat = size * count
        hidden, states = self.fingerprint.encode(
            torch.cat([tokens.flatten(0, 1), batch["fragment_tokens"]]),
            torch.cat([intensities.flatten(0, 1), batch["fragment_intensities"]]),
            torch.cat(
                [
                    batch["mist_adducts"].repeat_interleave(count),
                    batch["fragment_adducts"],
                ]
            ),
        )
        outputs = [
            part[:flat].view(size, count, -1)
            for part in self.fingerprint.predicted(hidden)
        ]
        states = torch.cat(
            [states[:flat].view(size, count, *states.shape[1:])[:, 0], states[flat:]]
        )
        return outputs, FragmentStates(
            states,
            torch.cat([intensities[:, 0], batch["fragment_intensities"]]),
            torch.cat([batch["mist_owners"], batch["fragment_owners"]]),
            batch["fragment_slots"],
        )

    def tokens(
        self, probabilities: torch.Tensor, fragments: FragmentStates | None = None
    ) -> SpectrumTokens:
        bits = bit_tokens(self.model, probabilities)
        if fragments is None:
            return bits
        projected = self.fragments(fragments.states)
        molecules, width = len(probabilities), projected.shape[1]
        index = (fragments.owners, fragments.slots)
        values = projected.new_zeros(
            molecules, FRAGMENT_SPECTRA, width, projected.shape[-1]
        ).index_put(index, projected)
        padding = torch.ones(
            molecules,
            FRAGMENT_SPECTRA,
            width,
            dtype=torch.bool,
            device=projected.device,
        ).index_put(index, fragments.intensities <= 0)
        return FragmentedTokens(
            torch.cat([bits.values, values.flatten(1, 2).to(bits.values.dtype)], dim=1),
            torch.cat([bits.padding, padding.flatten(1, 2)], dim=1),
            bits.values.shape[1],
        )
