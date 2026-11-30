import math
import pathlib
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from torch import nn
from tqdm import tqdm

from enveda_casmi.glacier.features import (
    ELECTRON_MASS,
    ELEMENT_GROUPS,
    ELEMENTS,
    MASSES,
    dense_formula,
)
from enveda_casmi.glacier.model import Embedder, packed
from enveda_casmi.iceberg.graphs import (
    Graphs,
    batched,
    first_rows,
    graph_hash,
    incoming,
    masked_subgraph,
    mean_nodes,
    owners,
    random_walk_pe,
    remove_single_atoms,
    segment_sum,
    sliced,
)

BOND_ORDERS = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 2,
}
BOND_TYPES = 4
MAX_HYDROGENS = 6
GROUP_DIM = len(set(ELEMENT_GROUPS.values()))
HEAVY = len(ELEMENTS)
HYDROGEN = ELEMENTS.index("H")
MAX_BROKEN = 6
TREE_DEPTH = 3
MAX_NODES = 100
SHIFTS = 2 * MAX_BROKEN + 1
WALK_STEPS = 14
COLLISION_DIM = 64
ADDUCTS = {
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
INSTRUMENTS = {"Orbitrap": 0, "QTOF": 1}
ADDUCT_MASSES = {
    "[M+H]+": MASSES["H"] - ELECTRON_MASS,
    "[M+Na]+": MASSES["Na"] - ELECTRON_MASS,
    "[M+K]+": MASSES["K"] - ELECTRON_MASS,
    "[M-H2O+H]+": -MASSES["O"] - MASSES["H"] - ELECTRON_MASS,
    "[M+NH4]+": MASSES["N"] + 4 * MASSES["H"] - ELECTRON_MASS,
    "[M-2H2O+H]+": -2 * MASSES["O"] - 3 * MASSES["H"] - ELECTRON_MASS,
    "[M+CH2O2-H]-": MASSES["C"] + 2 * MASSES["O"] + MASSES["H"] + ELECTRON_MASS,
    "[M-H]-": -MASSES["H"] + ELECTRON_MASS,
    "[M+Cl]-": MASSES["Cl"] + ELECTRON_MASS,
    "[M-H2O-H]-": -MASSES["O"] - 3 * MASSES["H"] + ELECTRON_MASS,
}
CHARGE_MASSES = {
    name: ELECTRON_MASS if name.endswith("-") else -ELECTRON_MASS for name in ADDUCTS
}
HEADS = 8
BATCH_ATOMS = 4096
CHARGE = re.compile(r"^([^\+,^\-]*)")
FIXED = {
    "gen": {
        "mpnn_type": "GGNN",
        "pool_op": "avg",
        "pe_embed_k": WALK_STEPS,
        "set_layers": 0,
        "root_encode": "gnn",
        "inject_early": False,
        "embed_adduct": True,
        "embed_collision": True,
        "embed_instrument": True,
        "embed_elem_group": True,
        "encode_forms": True,
        "add_hs": True,
    },
    "inten": {
        "mpnn_type": "GGNN",
        "pool_op": "avg",
        "pe_embed_k": 0,
        "set_layers": 0,
        "mlp_layers": 1,
        "root_encode": "gnn",
        "inject_early": False,
        "embed_adduct": True,
        "embed_collision": True,
        "embed_instrument": True,
        "embed_elem_group": True,
        "encode_forms": True,
        "add_hs": True,
        "include_unshifted_mz": True,
        "loss_fn": "cosine",
    },
}


def root_graph(smiles: str) -> tuple[Graphs, np.ndarray] | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None
    if any(atom.GetSymbol() not in ELEMENT_GROUPS for atom in molecule.GetAtoms()):
        return None
    try:
        formula = dense_formula(CHARGE.findall(CalcMolFormula(molecule))[0])
        Chem.Kekulize(molecule, clearAromaticFlags=True)
    except (ValueError, Chem.KekulizeException):
        return None
    atoms = list(molecule.GetAtoms())
    hydrogens = [atom.GetNumImplicitHs() + atom.GetNumExplicitHs() for atom in atoms]
    if max(hydrogens) >= MAX_HYDROGENS:
        return None
    features = np.zeros((len(atoms), HEAVY + GROUP_DIM + MAX_HYDROGENS), np.float32)
    for index, (atom, count) in enumerate(zip(atoms, hydrogens)):
        symbol = atom.GetSymbol()
        features[index, ELEMENTS.index(symbol)] = 1
        features[index, HEAVY + ELEMENT_GROUPS[symbol]] = 1
        features[index, HEAVY + GROUP_DIM + count] = 1
    begins, ends, orders = [], [], []
    for bond in molecule.GetBonds():
        if bond.GetBondType() not in BOND_ORDERS:
            return None
        begins.append(bond.GetBeginAtomIdx())
        ends.append(bond.GetEndAtomIdx())
        orders.append(BOND_ORDERS[bond.GetBondType()])
    src = torch.tensor(begins + ends, dtype=torch.long)
    return (
        Graphs(
            torch.from_numpy(features),
            torch.arange(len(atoms)),
            src,
            torch.tensor(ends + begins, dtype=torch.long),
            torch.tensor(orders + orders, dtype=torch.long),
            torch.tensor([len(atoms)]),
            torch.tensor([len(src)]),
        ),
        formula,
    )


class GatedGraphConv(nn.Module):
    def __init__(self, width: int, steps: int):
        super().__init__()
        self.steps = steps
        self.linears = nn.ModuleList(
            [nn.Linear(width, width) for _ in range(BOND_TYPES)]
        )
        self.gru = nn.GRUCell(width, width)

    def forward(self, graph: Graphs, feat: torch.Tensor) -> torch.Tensor:
        weight = torch.cat([linear.weight for linear in self.linears[1:]])
        bias = torch.cat([linear.bias for linear in self.linears[1:]])
        for _ in range(self.steps):
            projected = F.linear(feat, weight, bias).view(len(feat), BOND_TYPES - 1, -1)
            feat = self.gru(
                incoming(graph, projected[graph.src, graph.e_ind - 1]), feat
            )
        return feat


class Ggnn(nn.Module):
    def __init__(self, width: int, steps: int):
        super().__init__()
        self.model = GatedGraphConv(width, steps)


class MoleculeGnn(nn.Module):
    def __init__(self, inputs: int, width: int, steps: int):
        super().__init__()
        self.input_project = nn.Linear(inputs, width)
        self.gnn = Ggnn(width, steps)

    def forward(self, graph: Graphs) -> torch.Tensor:
        return self.gnn.model(graph, self.input_project(graph.h))


class MlpBlock(nn.Module):
    def __init__(self, inputs: int, width: int, outputs: int):
        super().__init__()
        self.input_layer = nn.Linear(inputs, width)
        self.output_layer = nn.Linear(width, outputs)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.output_layer(F.relu(self.input_layer(values)))


class SelfAttention(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.in_proj_weight = nn.Parameter(torch.zeros(3 * width, width))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * width))
        self.out_proj = nn.Linear(width, width)

    def forward(self, values: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        batch, length, width = values.shape
        head = width // HEADS
        q, k, v = (
            part.reshape(batch, length, HEADS, head).transpose(1, 2)
            for part in F.linear(values, self.in_proj_weight, self.in_proj_bias).chunk(
                3, dim=-1
            )
        )
        scores = (q / math.sqrt(head)) @ k.transpose(-2, -1)
        scores = scores.masked_fill(padding[:, None, None, :], float("-inf"))
        found = torch.softmax(scores, dim=-1) @ v
        return self.out_proj(found.transpose(1, 2).reshape(batch, length, width))


class EncoderLayer(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.self_attn = SelfAttention(width)
        self.linear1 = nn.Linear(width, 4 * width)
        self.linear2 = nn.Linear(4 * width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, values: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        values = self.norm1(values + self.self_attn(values, padding))
        return self.norm2(values + self.linear2(F.relu(self.linear1(values))))


class Conditioned(nn.Module):
    def __init__(self, inputs: int, width: int, steps: int):
        super().__init__()
        self.broken_onehot = nn.Parameter(torch.zeros(MAX_BROKEN + 1, MAX_BROKEN + 1))
        self.adduct_embedder = nn.Parameter(torch.zeros(14, 22))
        self.collision_embedder_denominators = nn.Parameter(
            torch.zeros(COLLISION_DIM // 2)
        )
        self.collision_embed_merged = nn.Parameter(torch.zeros(COLLISION_DIM))
        self.instrument_embedder = nn.Parameter(torch.zeros(4, 4))
        self.embedder = Embedder(8)
        self.gnn = MoleculeGnn(inputs + 22 + COLLISION_DIM + 4, width, steps)

    def conditions(self, adducts, energies, instruments) -> torch.Tensor:
        ratio = energies.unsqueeze(1) / self.collision_embedder_denominators.unsqueeze(
            0
        )
        collision = torch.cat((torch.sin(ratio), torch.cos(ratio)), dim=1)
        collision = torch.where(
            torch.isnan(collision), self.collision_embed_merged.unsqueeze(0), collision
        )
        return torch.cat(
            [
                self.adduct_embedder[adducts],
                collision,
                self.instrument_embedder[instruments],
            ],
            dim=1,
        )

    def embedded(self, graph: Graphs, conditions: torch.Tensor) -> torch.Tensor:
        expanded = conditions.repeat_interleave(
            graph.nodes, 0, output_size=len(graph.h)
        )
        return self.gnn(graph.with_h(torch.cat([graph.h, expanded], -1).float()))


class FragGnn(Conditioned):
    def __init__(self, width: int, steps: int):
        super().__init__(HEAVY + GROUP_DIM + MAX_HYDROGENS + WALK_STEPS, width, steps)
        self.output_map = MlpBlock(3 * width + MAX_BROKEN + 1 + 2 * HEAVY * 8, width, 1)

    def forward(
        self,
        graphs,
        root,
        root_embeddings,
        ind_maps,
        broken,
        conditions,
        root_forms,
        frag_forms,
    ):
        count = len(graphs.h)
        ext_root_atoms = root_embeddings[ind_maps].repeat_interleave(
            graphs.nodes, 0, output_size=count
        )
        frag_embeddings = self.embedded(graphs, conditions[ind_maps])
        ext_frag_atoms = mean_nodes(graphs, frag_embeddings).repeat_interleave(
            graphs.nodes, 0, output_size=count
        )
        broken = torch.clamp(broken, max=MAX_BROKEN).repeat_interleave(
            graphs.nodes, 0, output_size=count
        )
        hidden = torch.cat(
            [
                ext_root_atoms,
                ext_root_atoms - ext_frag_atoms,
                frag_embeddings,
                self.broken_onehot[broken.long()],
                self.embedder(frag_forms).repeat_interleave(
                    graphs.nodes, 0, output_size=count
                ),
                self.embedder(root_forms[ind_maps] - frag_forms).repeat_interleave(
                    graphs.nodes, 0, output_size=count
                ),
            ],
            dim=1,
        )
        output = torch.sigmoid(self.output_map(hidden))
        return padded_rows(output.squeeze(-1), graphs.nodes, 0)

    def fragments(
        self, roots: Graphs, formulas: torch.Tensor, conditions: torch.Tensor
    ) -> dict:
        device = roots.device
        batch = len(roots.nodes)
        natoms = roots.nodes
        max_atoms = int(natoms.max())
        root = roots.with_h(torch.cat([roots.h, random_walk_pe(roots, WALK_STEPS)], -1))
        root_embeddings = mean_nodes(root, self.embedded(root, conditions))
        mol_ids = torch.arange(batch, device=device)
        frags_bin = torch.arange(max_atoms, device=device)[None, :] < natoms[:, None]
        broken_nums = torch.zeros(batch, device=device)
        frag_forms = formulas
        accu_prob = torch.ones(batch, device=device)
        all_prob = torch.zeros((batch, MAX_NODES), device=device)
        all_broken = torch.zeros((batch, MAX_NODES), device=device)
        all_frags = torch.zeros(
            (batch, MAX_NODES, max_atoms), device=device, dtype=torch.bool
        )
        all_mass = torch.zeros((batch, MAX_NODES), device=device)
        all_forms = torch.zeros((batch, MAX_NODES, HEAVY), device=device)
        all_prob[:, 0] = accu_prob
        all_frags[:, 0, :] = frags_bin
        all_mass[:, 0] = formula_mass(formulas)
        all_forms[:, 0, :] = formulas
        frag_batch = roots
        all_hash = torch.zeros((batch, MAX_NODES, roots.h.shape[1]), device=device)
        all_hash[:, 0, :] = graph_hash(frag_batch)
        for _ in range(TREE_DEPTH):
            walked = frag_batch.with_h(
                torch.cat([frag_batch.h, random_walk_pe(frag_batch, WALK_STEPS)], -1)
            )
            leaving = self(
                walked,
                root,
                root_embeddings,
                mol_ids,
                broken_nums,
                conditions,
                formulas,
                frag_forms,
            )
            width = leaving.shape[1]
            accu_prob = accu_prob.unsqueeze(-1) * leaving
            sizes = torch.bincount(mol_ids, minlength=batch)
            accu_prob = padded_rows(accu_prob, sizes, 0).view(batch, -1)
            previous = torch.cat((all_prob, accu_prob), dim=1)
            kept_indices = torch.argsort(previous, dim=1, descending=True)[
                :, : 2 * MAX_NODES
            ]
            select = (kept_indices >= MAX_NODES) & (
                previous[torch.arange(batch, device=device).unsqueeze(-1), kept_indices]
                > 0
            )
            select_mol, positions = select.nonzero(as_tuple=True)
            chosen = kept_indices[select_mol, positions] - MAX_NODES
            chosen_prob = accu_prob[select_mol, chosen]
            frag_ids = (torch.cumsum(sizes, 0) - sizes).repeat_interleave(
                torch.bincount(select_mol, minlength=batch), output_size=len(chosen)
            ) + torch.div(chosen, width, rounding_mode="floor")
            if len(chosen) == 0:
                break
            new_batch, broken_orders, info = remove_single_atoms(
                walked,
                frag_ids,
                chosen % width,
                {
                    "sel_prob": chosen_prob,
                    "mol_batch_id": select_mol,
                    "broken_bonds": broken_nums[frag_ids],
                },
            )
            if new_batch is None:
                break
            broken_orders = broken_orders + info["broken_bonds"]
            counts = torch.bincount(info["mol_batch_id"], minlength=batch)
            fragments = len(new_batch.nodes)
            frag_pos = torch.arange(fragments, device=device) - (
                torch.cumsum(counts, 0) - counts
            ).repeat_interleave(counts, output_size=fragments)
            frag_of_node = owners(new_batch.nodes, len(new_batch.h))
            new_bin = torch.zeros(
                (batch, int(counts.max()), max_atoms), device=device, dtype=torch.bool
            )
            new_bin[
                info["mol_batch_id"][frag_of_node],
                frag_pos[frag_of_node],
                new_batch.n_id,
            ] = True
            new_bin = torch.cat((all_frags, new_bin), dim=1)
            new_prob = torch.cat(
                (all_prob, padded_rows(info["sel_prob"], counts, 0)), dim=1
            )
            new_batch = new_batch.with_h(new_batch.h[:, :-WALK_STEPS])
            new_hash = graph_hash(new_batch)
            joined_hash = torch.cat((all_hash, padded_rows(new_hash, counts, 0)), dim=1)
            total = joined_hash.shape[1]
            rows = torch.cat(
                (
                    torch.arange(batch, device=device)
                    .unsqueeze(-1)
                    .expand(-1, total)
                    .unsqueeze(-1)
                    .float(),
                    joined_hash,
                ),
                dim=-1,
            ).view(-1, joined_hash.shape[-1] + 1)
            first = first_rows(rows)
            unique = torch.zeros_like(new_prob, dtype=torch.bool)
            unique[torch.div(first, total, rounding_mode="floor"), first % total] = True
            new_prob[~unique & (new_prob > 0)] = -1
            new_kept = torch.argsort(new_prob, dim=1, descending=True, stable=True)[
                :, :MAX_NODES
            ]
            all_prob = torch.gather(new_prob, 1, new_kept)
            rows_index = (
                torch.arange(batch, device=device).unsqueeze(1).expand(-1, MAX_NODES)
            )
            all_frags = new_bin[rows_index, new_kept]
            new_broken = torch.cat(
                (all_broken, padded_rows(broken_orders, counts, 0)), dim=1
            )
            all_broken = torch.gather(new_broken, 1, new_kept)
            old = new_kept < MAX_NODES
            old_mol, _ = old.nonzero(as_tuple=True)
            all_mass[old] = all_mass[old_mol, new_kept[old]]
            all_forms[old] = all_forms[old_mol, new_kept[old]]
            all_hash[old] = all_hash[old_mol, new_kept[old]]
            fresh = (new_kept >= MAX_NODES) & (all_prob > 0)
            fresh_mol, fresh_pos = fresh.nonzero(as_tuple=True)
            flat = (
                new_kept[fresh_mol, fresh_pos]
                - MAX_NODES
                + (torch.cumsum(counts, 0) - counts).repeat_interleave(
                    torch.bincount(fresh_mol, minlength=batch),
                    output_size=len(fresh_mol),
                )
            )
            if len(flat) == 0:
                break
            frag_batch, _, _ = sliced(new_batch, flat)
            mol_ids = info["mol_batch_id"][flat]
            broken_nums = broken_orders[flat]
            accu_prob = info["sel_prob"][flat]
            frag_forms = fragment_formulas(frag_batch)
            all_mass[fresh_mol, fresh_pos] = formula_mass(frag_forms)
            all_forms[fresh_mol, fresh_pos] = frag_forms
            all_hash[fresh_mol, fresh_pos] = new_hash[flat]
        return {
            "frags": all_frags,
            "brokens": all_broken,
            "masses": all_mass,
            "forms": all_forms,
            "nfrags": torch.sum(all_prob > 0, dim=-1),
        }


class IntenGnn(Conditioned):
    def __init__(self, width: int, steps: int, layers: int):
        super().__init__(HEAVY + GROUP_DIM + MAX_HYDROGENS, width, steps)
        self.intermediate_out = MlpBlock(
            3 * width + MAX_BROKEN + 1 + 2 * HEAVY * 8, width, width
        )
        self.trans_layers = nn.ModuleList([EncoderLayer(width) for _ in range(layers)])
        self.output_map = nn.Linear(width, 2 * SHIFTS)
        self.isomer_attn_out = nn.Linear(width, 2 * SHIFTS)
        self.inten_buckets = nn.Parameter(torch.zeros(15000, dtype=torch.float64))

    def forward(
        self,
        graphs,
        roots,
        ind_maps,
        num_frags,
        broken,
        conditions,
        max_add_hs,
        max_remove_hs,
        masses,
        root_forms,
        frag_forms,
    ) -> torch.Tensor:
        device = num_frags.device
        root_embeddings = mean_nodes(roots, self.embedded(roots, conditions))
        ext_root = root_embeddings[ind_maps]
        avg_frags = mean_nodes(graphs, self.embedded(graphs, conditions[ind_maps]))
        broken_mask = (
            torch.arange(broken.shape[-1], device=device)[None, :] < num_frags[:, None]
        )
        broken = torch.clamp(broken[broken_mask], max=MAX_BROKEN)
        hidden = torch.cat(
            [
                ext_root,
                ext_root - avg_frags,
                avg_frags,
                self.broken_onehot[broken.long()],
            ],
            dim=1,
        )
        hidden = padded_rows(hidden, num_frags, 0)
        hidden = torch.cat(
            [
                hidden,
                self.embedder(frag_forms),
                self.embedder(root_forms[:, None, :] - frag_forms),
            ],
            dim=-1,
        )
        hidden = self.intermediate_out(hidden)
        batch, max_frags, _ = hidden.shape
        padding = ~(
            torch.arange(max_frags, device=device)[None, :] < num_frags[:, None]
        )
        for layer in self.trans_layers:
            hidden = layer(hidden, padding)
        shift_range = torch.arange(SHIFTS, device=device)[None, None, :]
        valid = (shift_range <= (max_add_hs + MAX_BROKEN)[:, :, None]) & (
            shift_range >= (-max_remove_hs + MAX_BROKEN)[:, :, None]
        )
        valid = valid & ~padding[:, :, None]
        valid = valid[:, :, None, :].expand(batch, max_frags, 2, SHIFTS)
        valid = valid & (masses > 0)
        output = self.output_map(hidden).reshape(batch, max_frags, 2, SHIFTS)
        weights = self.isomer_attn_out(hidden).reshape(batch, max_frags, 2, SHIFTS)
        weights = weights.masked_fill(~valid, -99999)
        bins = torch.clamp(
            torch.bucketize(masses.double(), self.inten_buckets, right=False),
            max=len(self.inten_buckets) - 1,
        ).reshape(batch, -1)
        weights = weights.reshape(batch, -1)
        output = output.reshape(batch, -1)
        valid = valid.reshape(batch, -1)
        size = len(self.inten_buckets)
        peak = torch.full((batch, size), float("-inf"), device=device).scatter_reduce(
            1, bins, weights, "amax", include_self=True
        )
        exponent = (weights - peak.gather(1, bins)).exp()
        totals = torch.zeros((batch, size), device=device).scatter_add(
            1, bins, exponent
        )
        pool = exponent / totals.gather(1, bins)
        binned = torch.zeros((batch, size), device=device).scatter_add(
            1, bins, pool * output
        )
        valid_binned = (
            torch.zeros((batch, size), device=device, dtype=torch.long)
            .scatter_reduce(1, bins, valid.long(), "amax", include_self=True)
            .bool()
        )
        binned = torch.sigmoid(binned).masked_fill(~valid_binned, 0)
        return (binned.gather(1, bins) * pool).reshape(batch, max_frags, 2 * SHIFTS)


def padded_rows(
    values: torch.Tensor, lengths: torch.Tensor, fill: float
) -> torch.Tensor:
    width = int(lengths.max())
    found = values.new_full((len(lengths) * width, *values.shape[1:]), fill)
    owner = owners(lengths, len(values))
    position = (
        torch.arange(len(values), device=values.device)
        - (torch.cumsum(lengths, 0) - lengths)[owner]
    )
    found[owner * width + position] = values
    return found.view(len(lengths), width, *values.shape[1:])


def formula_mass(formulas: torch.Tensor) -> torch.Tensor:
    masses = torch.tensor(
        [MASSES[symbol] for symbol in ELEMENTS],
        device=formulas.device,
        dtype=formulas.dtype,
    )
    return (formulas[:, :HEAVY] * masses).sum(dim=-1)


def fragment_formulas(graph: Graphs) -> torch.Tensor:
    forms = segment_sum(graph, graph.h[:, :HEAVY])
    start = HEAVY + GROUP_DIM
    hydrogens = torch.sum(
        graph.h[:, start : start + MAX_HYDROGENS]
        * torch.arange(MAX_HYDROGENS, device=graph.device),
        dim=1,
        keepdim=True,
    )
    forms[:, HYDROGEN] += segment_sum(graph, hydrogens).squeeze(1)
    return forms


class Iceberg(nn.Module):
    def __init__(self, gen: dict, inten: dict):
        super().__init__()
        for name, hyper in (("gen", gen), ("inten", inten)):
            if any(hyper.get(key) != value for key, value in FIXED[name].items()):
                raise ValueError(f"unsupported ICEBERG {name} settings")
        self.gen = FragGnn(gen["hidden_size"], gen["layers"])
        self.inten = IntenGnn(
            inten["hidden_size"], inten["gnn_layers"], inten["frag_set_layers"]
        )

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "Iceberg":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(
            saved["gen"]["hyper_parameters"], saved["inten"]["hyper_parameters"]
        )
        model.gen.load_state_dict(saved["gen"]["state_dict"])
        model.inten.load_state_dict(saved["inten"]["state_dict"])
        return model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(
        self,
        items: list[tuple[Graphs, np.ndarray]],
        energies: list[float],
        adducts: list[str],
        instruments: list[str],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        device = self.gen.broken_onehot.device
        roots = batched([graph for graph, _ in items]).to(device)
        formulas = torch.tensor(
            np.array([formula for _, formula in items]),
            dtype=torch.float32,
            device=device,
        )
        conditions = self.gen.conditions(
            torch.tensor([ADDUCTS[name] for name in adducts], device=device),
            torch.tensor(energies, dtype=torch.float32, device=device),
            torch.tensor([INSTRUMENTS[name] for name in instruments], device=device),
        )
        found = self.gen.fragments(roots, formulas, conditions)
        num_frags = found["nfrags"]
        max_frags = int(num_frags.max())
        ind_maps = torch.arange(len(items), device=device).repeat_interleave(num_frags)
        repeated, _, _ = sliced(roots, ind_maps)
        masks = found["frags"][
            torch.arange(MAX_NODES, device=device)[None, :] < num_frags[:, None]
        ]
        atoms = roots.nodes.repeat_interleave(num_frags, output_size=len(masks))
        flat = masks[
            torch.arange(masks.shape[1], device=device)[None, :] < atoms[:, None]
        ]
        frag_graphs = masked_subgraph(repeated, flat, masks.sum(dim=-1))
        broken = found["brokens"]
        hydrogens = found["forms"][:, :, HYDROGEN]
        offsets = (
            torch.tensor(
                [(ADDUCT_MASSES[name], CHARGE_MASSES[name]) for name in adducts],
                device=device,
            )[:, :, None]
            + (torch.arange(SHIFTS, device=device)[None, None, :] - MAX_BROKEN)
            * MASSES["H"]
        )
        masses = found["masses"][:, :max_frags, None, None] + offsets[:, None, :, :]
        intensities = self.inten(
            frag_graphs,
            roots,
            ind_maps,
            num_frags,
            broken,
            self.inten.conditions(
                torch.tensor([ADDUCTS[name] for name in adducts], device=device),
                torch.tensor(energies, dtype=torch.float32, device=device),
                torch.tensor(
                    [INSTRUMENTS[name] for name in instruments], device=device
                ),
            ),
            broken[:, :max_frags],
            torch.min(broken, hydrogens)[:, :max_frags],
            masses,
            formulas,
            found["forms"][:, :max_frags],
        )
        masses = masses.cpu().numpy()
        intensities = intensities.cpu().numpy()
        return [
            (masses[row, :count].reshape(-1), intensities[row, :count].reshape(-1))
            for row, count in enumerate(num_frags.tolist())
        ]


def released_weights(folder: Path) -> dict:
    torch.serialization.add_safe_globals([pathlib.PosixPath])
    found = {}
    for name, part in (("gen", "gen"), ("inten", "inten_contr")):
        saved = torch.load(
            folder / part / "best.ckpt", map_location="cpu", weights_only=False
        )
        state = saved["state_dict"]
        for key, value in state.items():
            if key.startswith("root_module.") and not torch.equal(
                value, state["gnn." + key.removeprefix("root_module.")]
            ):
                raise ValueError("root module differs from the fragment GNN")
        found[name] = {
            "state_dict": {
                key: value
                for key, value in state.items()
                if not key.startswith("root_module.")
            },
            "hyper_parameters": dict(saved["hyper_parameters"]),
            "training_metadata": saved["training_metadata"],
        }
    return found


def predict_spectra(
    model: Iceberg,
    smiles: list[str],
    energies: list[float],
    adducts: list[str],
    instruments: list[str],
    batch: int,
    progress: bool = False,
    atoms: int = BATCH_ATOMS,
) -> tuple[np.ndarray, np.ndarray]:
    graphs = {text: root_graph(text) for text in sorted(set(smiles))}
    rows = [index for index, text in enumerate(smiles) if graphs[text] is not None]
    rows.sort(key=lambda index: (len(graphs[smiles[index]][0].h), index))
    sizes = [len(graphs[smiles[index]][0].h) for index in rows]
    parts, start = [], 0
    while start < len(rows):
        stop = start + 1
        while (
            stop < len(rows)
            and stop - start < batch
            and (stop + 1 - start) * sizes[stop] <= atoms
        ):
            stop += 1
        parts.append(rows[start:stop])
        start = stop
    mzs = np.zeros((len(smiles), 100), dtype=np.float32)
    heights = np.zeros((len(smiles), 100), dtype=np.float32)
    for part in tqdm(parts, desc="iceberg", disable=not progress):
        spectra = model.predict(
            [graphs[smiles[index]] for index in part],
            [energies[index] for index in part],
            [adducts[index] for index in part],
            [instruments[index] for index in part],
        )
        for index, (masses, values) in zip(part, spectra):
            mzs[index], heights[index] = packed(masses, values)
    return mzs, heights
