import re
from functools import partial
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from enveda_casmi.glacier.features import (
    ELECTRON_MASS,
    MASSES,
    MAX_ATOMS,
    MIN_ATOMS,
    collate,
)
from enveda_casmi.glacier.model import (
    Glacier,
    atom_counts,
    patterns,
    predicted_batches,
)

NUM_BINS = 150000
UPPER_LIMIT = 1500.0
INSTRUMENT_IDS = {"Orbitrap": 0, "QTOF": 1, "IT-FT": 2, "Unknown": 3}
ADDUCT_POSITIONS = {
    "[M+H]+": 0,
    "[M+Na]+": 1,
    "[M+K]+": 2,
    "[M-H2O+H]+": 3,
    "[M+NH4]+": 4,
    "[M-2H2O+H]+": 6,
    "[M+CH2O2-H]-": 9,
    "[M-H]-": 10,
    "[M+Cl]-": 11,
    "[M-H2O-H]-": 12,
}
H, C, N, O = MASSES["H"], MASSES["C"], MASSES["N"], MASSES["O"]
ADDUCT_MASSES = {
    "[M+H]+": H - ELECTRON_MASS,
    "[M+Na]+": MASSES["Na"] - ELECTRON_MASS,
    "[M+K]+": MASSES["K"] - ELECTRON_MASS,
    "[M-H2O+H]+": -O - H - ELECTRON_MASS,
    "[M+NH4]+": N + 4 * H - ELECTRON_MASS,
    "[M-2H2O+H]+": -2 * O - 3 * H - ELECTRON_MASS,
    "[M+CH2O2-H]-": C + 2 * O + H + ELECTRON_MASS,
    "[M-H]-": -H + ELECTRON_MASS,
    "[M+Cl]-": MASSES["Cl"] + ELECTRON_MASS,
    "[M-H2O-H]-": -O - 3 * H + ELECTRON_MASS,
}
TOF = re.compile(r"tof")
ORBITRAP = re.compile(r"orbitrap|qft|exactive|qehf|hybrid ft|-ft$|\bft\b")


def instrument_class(text: str | None, timstof: bool) -> str:
    if timstof:
        return "QTOF"
    value = (text or "").strip().lower()
    if "itft" in value or "it-ft" in value:
        return "IT-FT"
    if TOF.search(value):
        return "QTOF"
    if ORBITRAP.search(value):
        return "Orbitrap"
    return "Unknown"


def prepared(smiles: str) -> tuple[str | None, int]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None, 0
    molecule = Chem.RemoveHs(molecule)
    count = molecule.GetNumAtoms()
    if not MIN_ATOMS <= count <= MAX_ATOMS:
        return None, 0
    if len(Chem.GetMolFrags(molecule)) > 1 or any(
        atom.GetSymbol() not in MASSES for atom in molecule.GetAtoms()
    ):
        return None, 0
    return Chem.MolToSmiles(molecule), count


class ConditionedGlacier(Glacier):
    def embedding(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        graph = dict(batch["graphormer_input"])
        nodes = graph["x"].shape[1]
        size = graph["x"].shape[0]
        energies = batch["collision_engs"].unsqueeze(1).float()
        denominators = self.collision_embedder_denominators.unsqueeze(0)
        collision = torch.cat(
            (torch.sin(energies / denominators), torch.cos(energies / denominators)),
            dim=1,
        )
        collision = torch.where(
            torch.isnan(collision), self.collision_embed_merged.unsqueeze(0), collision
        )
        extra = torch.cat(
            (
                self.adduct_embedder[batch["adducts"]],
                collision,
                self.instrument_embedder[batch["instruments"]],
            ),
            dim=-1,
        )
        graph["x"] = torch.cat(
            [graph["x"], extra.unsqueeze(1).expand(size, nodes, -1)], dim=-1
        )
        states = self.root_module(graph)
        return states[0].unsqueeze(1), states[1:].transpose(0, 1)

    def fragments(self, root, nodes, batch) -> tuple[torch.Tensor, torch.Tensor, int]:
        with torch.no_grad(), torch.autocast(nodes.device.type, enabled=False):
            breakpoints = self.breakpoints(root.float(), nodes.float(), batch)
            return patterns(breakpoints, batch["adj_matrices"], batch["num_atoms"])

    def spectra(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        root, nodes = self.embedding(batch)
        fragments, counts, slots = self.fragments(root, nodes, batch)
        return self.intensities(root, nodes, fragments, counts, slots, batch)


def conditioned_collate(
    items: list[dict],
    energies: list[float],
    adducts: list[str],
    instruments: list[str],
) -> dict:
    batch = collate(items, energies, "Orbitrap")
    batch["adducts"] = torch.tensor(
        [ADDUCT_POSITIONS[name] for name in adducts], dtype=torch.long
    )
    batch["instruments"] = torch.tensor(
        [INSTRUMENT_IDS[name] for name in instruments], dtype=torch.long
    )
    batch["adduct_mass_shifts"] = torch.tensor(
        [
            [ADDUCT_MASSES[name], ELECTRON_MASS * (1 if name.endswith("-") else -1)]
            for name in adducts
        ],
        dtype=torch.float32,
    )
    return batch


def binned_keys(mzs: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    bins = torch.floor(mzs.float() * ((NUM_BINS - 1) / UPPER_LIMIT)).long() + 1
    valid = valid & (bins >= 0) & (bins < NUM_BINS)
    rows = torch.arange(mzs.shape[0], device=mzs.device).unsqueeze(1).expand_as(bins)
    return torch.where(valid, rows * NUM_BINS + bins, -1)


def cosine_loss(
    masses: torch.Tensor,
    values: torch.Tensor,
    target_mzs: torch.Tensor,
    target_heights: torch.Tensor,
) -> torch.Tensor:
    size = masses.shape[0]
    values = values.float()
    target_heights = target_heights.float()
    spare = size * NUM_BINS
    predicted = binned_keys(masses, values > 0)
    measured = binned_keys(target_mzs, target_heights > 0)
    left = values.new_zeros(spare + 1).scatter_reduce(
        0,
        torch.where(predicted >= 0, predicted, spare).reshape(-1),
        torch.where(predicted >= 0, values, 0).reshape(-1),
        "amax",
    )[:spare]
    right = values.new_zeros(spare + 1).scatter_reduce(
        0,
        torch.where(measured >= 0, measured, spare).reshape(-1),
        torch.where(measured >= 0, target_heights, 0).reshape(-1),
        "amax",
    )[:spare]
    left = left.view(size, NUM_BINS)
    right = right.view(size, NUM_BINS)
    dot = (left * right).sum(dim=1)
    left_sq = (left**2).sum(dim=1)
    right_sq = (right**2).sum(dim=1)
    positive = (left_sq > 0) & (right_sq > 0)
    norm = torch.sqrt(
        torch.where(positive, left_sq.clamp(min=1e-24), 1.0)
    ) * torch.sqrt(torch.where(positive, right_sq.clamp(min=1e-24), 1.0))
    return torch.where(positive, 1 - dot / (norm + 1e-22), torch.ones_like(norm))


def load_finetuned(
    checkpoint: Path | None, released: Path, device: torch.device
) -> ConditionedGlacier:
    saved = torch.load(released, map_location="cpu", weights_only=True)
    state = saved["state_dict"]
    model = ConditionedGlacier(
        saved["hyper_parameters"],
        {name: tuple(value.shape) for name, value in state.items()},
    )
    if checkpoint is not None:
        tuned = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = {
            name.removeprefix("model."): value
            for name, value in tuned["state_dict"].items()
            if name.startswith("model.")
        }
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False)


def conditioned_collate_repeated(
    unique_items: list[dict],
    energies: list[float],
    adducts: list[str],
    instruments: list[str],
    repeat: int,
) -> dict:
    batch = collate(unique_items, [0.0] * len(unique_items), "Orbitrap")
    graph = batch["graphormer_input"]
    graph["x"] = graph["x"].repeat_interleave(repeat, dim=0)
    graph["degree"] = graph["degree"].repeat_interleave(repeat, dim=0)
    graph["attn_bias_repeat"] = repeat
    batch["num_atoms"] = batch["num_atoms"].repeat_interleave(repeat, dim=0)
    batch["masses"] = batch["masses"].repeat_interleave(repeat, dim=0)
    batch["root_form_vecs"] = batch["root_form_vecs"].repeat_interleave(repeat, dim=0)
    batch["atom_form_vecs"] = torch.cat(
        [item["atom_form_vecs"] for item in unique_items for _ in range(repeat)]
    )
    batch["adj_matrices"] = batch["adj_matrices"].repeat_interleave(repeat, dim=0)
    batch["atom_hs"] = batch["atom_hs"].repeat_interleave(repeat, dim=0)
    batch["total_hs"] = batch["total_hs"].repeat_interleave(repeat, dim=0)
    batch["collision_engs"] = torch.tensor(energies, dtype=torch.float32)
    batch["adducts"] = torch.tensor(
        [ADDUCT_POSITIONS[name] for name in adducts], dtype=torch.long
    )
    batch["instruments"] = torch.tensor(
        [INSTRUMENT_IDS[name] for name in instruments], dtype=torch.long
    )
    batch["adduct_mass_shifts"] = torch.tensor(
        [
            [ADDUCT_MASSES[name], ELECTRON_MASS * (1 if name.endswith("-") else -1)]
            for name in adducts
        ],
        dtype=torch.float32,
    )
    return batch


def rows_collate(
    energies: list[float],
    adducts: list[str],
    instruments: list[str],
    items: list,
    rows: list[int],
) -> dict:
    return conditioned_collate(
        items,
        [energies[row] for row in rows],
        [adducts[row] for row in rows],
        [instruments[row] for row in rows],
    )


def predict_conditioned(
    model: ConditionedGlacier,
    smiles: list[str],
    energies: list[float],
    adducts: list[str],
    instruments: list[str],
    batch: int,
    device: torch.device,
    progress=None,
    workers: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    texts = sorted(set(smiles))
    sizes = dict(zip(texts, atom_counts(texts, workers), strict=True))
    order = sorted(range(len(smiles)), key=lambda index: (sizes[smiles[index]], index))
    return predicted_batches(
        model,
        smiles,
        order,
        partial(rows_collate, energies, adducts, instruments),
        batch,
        device,
        workers,
        progress,
    )
