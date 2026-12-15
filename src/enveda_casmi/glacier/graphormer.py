import torch
import torch.nn.functional as F
from torch import nn


class GraphNodeFeature(nn.Module):
    def __init__(self, num_atom_features: int, num_degree: int, hidden_dim: int):
        super().__init__()
        self.atom_encoder = nn.Linear(num_atom_features, hidden_dim)
        self.degree_encoder = nn.Embedding(num_degree, hidden_dim, padding_idx=0)
        self.graph_token = nn.Embedding(1, hidden_dim)

    def forward(self, data: dict) -> torch.Tensor:
        x = data["x"]
        nodes = self.atom_encoder(x) + self.degree_encoder(data["degree"])
        token = self.graph_token.weight.unsqueeze(0).repeat(x.shape[0], 1, 1)
        return torch.cat([token, nodes], dim=1)


class GraphAttnBias(nn.Module):
    def __init__(
        self,
        num_heads: int,
        num_edge_features: int,
        num_spatial: int,
        num_edge_dis: int,
        multi_hop_max_dist: int,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.multi_hop_max_dist = multi_hop_max_dist
        self.edge_encoder = nn.Linear(num_edge_features, num_heads)
        self.edge_dis_encoder = nn.Embedding(num_edge_dis * num_heads * num_heads, 1)
        self.spatial_pos_encoder = nn.Embedding(num_spatial, num_heads, padding_idx=0)
        self.graph_token_virtual_distance = nn.Embedding(1, num_heads)

    def forward(self, data: dict) -> torch.Tensor:
        attn_bias, spatial_pos, x = data["attn_bias"], data["spatial_pos"], data["x"]
        edge_input = data["edge_input"]
        repeat = int(data.get("attn_bias_repeat", 1))
        n_graph, n_node = attn_bias.shape[0], x.shape[1]
        bias = attn_bias.clone().unsqueeze(1).repeat(1, self.num_heads, 1, 1)
        spatial = self.spatial_pos_encoder(spatial_pos).permute(0, 3, 1, 2)
        bias[:, :, 1:, 1:] = bias[:, :, 1:, 1:] + spatial
        token = self.graph_token_virtual_distance.weight.view(1, self.num_heads, 1)
        bias[:, :, 1:, 0] = bias[:, :, 1:, 0] + token
        bias[:, :, 0, :] = bias[:, :, 0, :] + token
        hops = spatial_pos.clone()
        hops[hops == 0] = 1
        hops = torch.where(hops > 1, hops - 1, hops)
        hops = hops.clamp(0, self.multi_hop_max_dist)
        edge_input = edge_input[:, :, :, : self.multi_hop_max_dist, :]
        max_dist = edge_input.shape[-2]
        edge_input = self.edge_encoder(edge_input.float())
        flat = edge_input.permute(3, 0, 1, 2, 4).reshape(max_dist, -1, self.num_heads)
        flat = torch.bmm(
            flat,
            self.edge_dis_encoder.weight.reshape(-1, self.num_heads, self.num_heads)[
                :max_dist
            ],
        )
        edge_input = flat.reshape(
            max_dist, n_graph, n_node, n_node, self.num_heads
        ).permute(1, 2, 3, 0, 4)
        edge_input = (edge_input.sum(-2) / hops.float().unsqueeze(-1)).permute(
            0, 3, 1, 2
        )
        bias[:, :, 1:, 1:] = bias[:, :, 1:, 1:] + edge_input
        out = bias + attn_bias.unsqueeze(1)
        return out.repeat_interleave(repeat, dim=0) if repeat > 1 else out


class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, query: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        length, batch, dim = query.shape
        q, k, v = self.qkv_proj(query).chunk(3, dim=-1)
        q = q.view(length, batch, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k = k.view(-1, batch, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        v = v.view(-1, batch, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        attn_bias = attn_bias.view(batch, self.num_heads, length, -1)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        return self.out_proj(attended.permute(2, 0, 1, 3).reshape(length, batch, dim))


class GraphormerGraphEncoderLayer(nn.Module):
    def __init__(self, embedding_dim: int, ffn_embedding_dim: int, num_heads: int):
        super().__init__()
        self.self_attn = MultiheadAttention(embedding_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, ffn_embedding_dim),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(ffn_embedding_dim, embedding_dim),
            nn.Dropout(0.0),
        )
        self.final_layer_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x: torch.Tensor, self_attn_bias: torch.Tensor) -> torch.Tensor:
        x = self.self_attn_layer_norm(x + self.self_attn(x, self_attn_bias))
        return self.final_layer_norm(x + self.mlp(x))


class GraphormerGraphEncoder(nn.Module):
    def __init__(
        self,
        num_atom_features: int,
        num_degree: int,
        num_edge_features: int,
        num_spatial: int,
        num_edge_dis: int,
        multi_hop_max_dist: int,
        num_encoder_layers: int,
        embedding_dim: int,
        ffn_embedding_dim: int,
        num_attention_heads: int,
    ):
        super().__init__()
        self.graph_node_feature = GraphNodeFeature(
            num_atom_features, num_degree, embedding_dim
        )
        self.graph_attn_bias = GraphAttnBias(
            num_attention_heads,
            num_edge_features,
            num_spatial,
            num_edge_dis,
            multi_hop_max_dist,
        )
        self.layers = nn.ModuleList(
            GraphormerGraphEncoderLayer(
                embedding_dim, ffn_embedding_dim, num_attention_heads
            )
            for _ in range(num_encoder_layers)
        )

    def forward(self, data: dict) -> torch.Tensor:
        x = self.graph_node_feature(data)
        attn_bias = self.graph_attn_bias(data)
        x = x.transpose(0, 1)
        for layer in self.layers:
            x = layer(x, attn_bias)
        return x
