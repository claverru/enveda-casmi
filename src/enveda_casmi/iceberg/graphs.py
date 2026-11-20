from dataclasses import dataclass, replace

import torch


@dataclass
class Graphs:
    h: torch.Tensor
    n_id: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    e_ind: torch.Tensor
    nodes: torch.Tensor
    edges: torch.Tensor

    @property
    def device(self) -> torch.device:
        return self.h.device

    def to(self, device: torch.device) -> "Graphs":
        return Graphs(
            *(
                getattr(self, name).to(device, non_blocking=True)
                for name in ("h", "n_id", "src", "dst", "e_ind", "nodes", "edges")
            )
        )

    def with_h(self, h: torch.Tensor) -> "Graphs":
        return replace(self, h=h)


def offsets(counts: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(counts, 0) - counts


def owners(counts: torch.Tensor, total: int | None = None) -> torch.Tensor:
    return torch.repeat_interleave(
        torch.arange(len(counts), device=counts.device), counts, output_size=total
    )


def batched(graphs: list[Graphs]) -> Graphs:
    nodes = torch.cat([graph.nodes for graph in graphs])
    shifts = offsets(torch.tensor([len(graph.h) for graph in graphs]))
    return Graphs(
        torch.cat([graph.h for graph in graphs]),
        torch.cat([graph.n_id for graph in graphs]),
        torch.cat([graph.src + shift for graph, shift in zip(graphs, shifts)]),
        torch.cat([graph.dst + shift for graph, shift in zip(graphs, shifts)]),
        torch.cat([graph.e_ind for graph in graphs]),
        nodes,
        torch.cat([graph.edges for graph in graphs]),
    )


def node_subgraph(graph: Graphs, keep: torch.Tensor) -> tuple[Graphs, torch.Tensor]:
    kept = torch.nonzero(keep).squeeze(1)
    places = torch.full((len(keep),), -1, dtype=torch.long, device=keep.device)
    places[kept] = torch.arange(len(kept), device=keep.device)
    inside = keep[graph.src] & keep[graph.dst]
    return (
        Graphs(
            graph.h[kept],
            graph.n_id[kept],
            places[graph.src[inside]],
            places[graph.dst[inside]],
            graph.e_ind[inside],
            graph.nodes,
            graph.edges,
        ),
        kept,
    )


def segment_sum(graph: Graphs, values: torch.Tensor) -> torch.Tensor:
    found = values.new_zeros((len(graph.nodes), *values.shape[1:]))
    return found.index_add_(0, owners(graph.nodes, len(values)), values)


def mean_nodes(graph: Graphs, values: torch.Tensor) -> torch.Tensor:
    return segment_sum(graph, values) / graph.nodes.unsqueeze(1).to(values.dtype)


def incoming(graph: Graphs, messages: torch.Tensor) -> torch.Tensor:
    found = messages.new_zeros((len(graph.h), messages.shape[1]))
    return found.index_add_(0, graph.dst, messages)


def random_walk_pe(graph: Graphs, steps: int) -> torch.Tensor:
    device = graph.device
    count = len(graph.h)
    value = graph.e_ind.to(torch.float32)
    norm = torch.zeros(count, device=device).index_add_(0, graph.src, value)
    value = value / (norm[graph.src] + 1e-30)
    starts = offsets(graph.nodes)
    owner = owners(graph.nodes, count)
    local = torch.arange(count, device=device) - starts[owner]
    width = int(graph.nodes.max()) if len(graph.nodes) else 0
    adjacency = torch.zeros((len(graph.nodes), width, width), device=device)
    adjacency[owner[graph.src], local[graph.src], local[graph.dst]] = value
    found = []
    power = adjacency
    for step in range(steps):
        if step:
            power = power @ adjacency
        found.append(power.diagonal(dim1=1, dim2=2)[owner, local])
    return torch.stack(found, dim=-1)


def connected_components(
    src: torch.Tensor, dst: torch.Tensor, count: int
) -> torch.Tensor:
    device = src.device
    labels = torch.arange(1, count + 1, device=device)
    while True:
        to_dst = torch.full_like(labels, count + 1).scatter_reduce_(
            0, dst, labels[src], "amin"
        )
        to_src = torch.full_like(labels, count + 1).scatter_reduce_(
            0, src, labels[dst], "amin"
        )
        updated = torch.minimum(labels, torch.minimum(to_dst, to_src))
        if torch.equal(updated, labels):
            break
        labels = updated
    degree = torch.zeros(count, device=device, dtype=torch.long)
    degree.index_add_(0, src, torch.ones_like(src))
    degree.index_add_(0, dst, torch.ones_like(dst))
    isolated = degree == 0
    found = torch.zeros(count, device=device, dtype=torch.long)
    found[~isolated] = torch.unique(labels[~isolated], return_inverse=True)[1] + 1
    return found


def sliced(
    graph: Graphs, chosen: torch.Tensor
) -> tuple[Graphs, torch.Tensor, torch.Tensor]:
    device = chosen.device
    node_starts = offsets(graph.nodes)
    edge_starts = offsets(graph.edges)
    sizes = graph.nodes[chosen]
    edge_sizes = graph.edges[chosen]
    starts = offsets(sizes)
    edge_new_starts = offsets(edge_sizes)
    total = int(sizes.sum())
    edge_total = int(edge_sizes.sum())
    node_owner = owners(sizes, total)
    old_nodes = (
        torch.arange(total, device=device)
        - starts[node_owner]
        + node_starts[chosen][node_owner]
    )
    edge_owner = owners(edge_sizes, edge_total)
    old_edges = (
        torch.arange(edge_total, device=device)
        - edge_new_starts[edge_owner]
        + edge_starts[chosen][edge_owner]
    )
    shift = starts[edge_owner] - node_starts[chosen][edge_owner]
    return (
        Graphs(
            graph.h[old_nodes],
            graph.n_id[old_nodes],
            graph.src[old_edges] + shift,
            graph.dst[old_edges] + shift,
            graph.e_ind[old_edges],
            sizes,
            edge_sizes,
        ),
        sizes,
        starts,
    )


def remove_single_atoms(
    graph: Graphs,
    chosen: torch.Tensor,
    atoms: torch.Tensor,
    info: dict[str, torch.Tensor],
) -> tuple[Graphs | None, torch.Tensor | None, dict | None]:
    device = graph.device
    jobs, sizes, starts = sliced(graph, chosen)
    total = len(jobs.h)
    removed = torch.zeros(total, dtype=torch.bool, device=device)
    removed[starts + atoms] = True
    cut = removed[jobs.src] ^ removed[jobs.dst]
    cut_src, cut_dst = jobs.src[cut], jobs.dst[cut]
    kept_nodes = torch.where(removed[cut_src], cut_dst, cut_src)
    bond_types = jobs.e_ind[cut]
    rest, kept = node_subgraph(jobs, ~removed)
    places = torch.full((total,), -1, dtype=torch.long, device=device)
    places[kept] = torch.arange(len(kept), device=device)
    components = connected_components(rest.src, rest.dst, len(rest.h))
    cut_components = components[places[kept_nodes]]
    keep = (components > 0) & torch.isin(components, cut_components)
    rest, _ = node_subgraph(rest, keep)
    components = components[keep] - 1
    if len(components) == 0:
        return None, None, None
    values, cut_components = torch.unique(cut_components, return_inverse=True)
    if values.min() > 0:
        cut_components = cut_components + 1
    components = torch.unique(components, return_inverse=True)[1]
    order = torch.argsort(components)
    places = torch.empty_like(order)
    places[order] = torch.arange(len(order), device=device)
    src, dst = places[rest.src], places[rest.dst]
    edge_order = torch.sort(src, stable=True)[1]
    components = components[order]
    fragments = int(components.max()) + 1
    rest = Graphs(
        rest.h[order],
        rest.n_id[order],
        src[edge_order],
        dst[edge_order],
        rest.e_ind[edge_order],
        torch.bincount(components, minlength=fragments),
        torch.bincount(components[src[edge_order]], minlength=fragments),
    )
    job_of = owners(sizes, total)

    def aggregate(values: torch.Tensor, reduce: str) -> torch.Tensor:
        found = torch.full((fragments + 1,), -1, device=device, dtype=values.dtype)
        found.scatter_reduce_(0, cut_components, values, reduce, include_self=False)
        return found[1:]

    broken = torch.floor(aggregate(bond_types, "sum").float() / 2)
    mapped = {
        key: aggregate(value[job_of[kept_nodes]], "amax") for key, value in info.items()
    }
    return rest, broken, mapped


def masked_subgraph(graph: Graphs, mask: torch.Tensor, counts: torch.Tensor) -> Graphs:
    rest, _ = node_subgraph(graph, mask)
    owner = owners(counts, len(rest.h))
    edges = torch.bincount(owner[rest.src], minlength=len(counts))
    return Graphs(rest.h, rest.n_id, rest.src, rest.dst, rest.e_ind, counts, edges)


def graph_hash(graph: Graphs) -> torch.Tensor:
    messages = graph.h[graph.src] * graph.e_ind.to(torch.float32).unsqueeze(1)
    return segment_sum(graph, incoming(graph, messages))


def first_rows(rows: torch.Tensor) -> torch.Tensor:
    unique, inverse = torch.unique(rows, return_inverse=True, dim=0)
    positions = torch.arange(len(inverse), dtype=inverse.dtype, device=inverse.device)
    return inverse.new_full((len(unique),), len(inverse)).scatter_reduce_(
        0, inverse, positions, "amin"
    )
