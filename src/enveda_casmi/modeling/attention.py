from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.varlen import varlen_attn

HALF = (torch.float16, torch.bfloat16)


def fused_kernels(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 0)


def heads_of(projected: torch.Tensor, parts: int, heads: int) -> tuple:
    batch, width, dim = projected.shape
    return (
        projected.view(batch, width, parts, heads, dim // (parts * heads))
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )


def projection_weights(attention: nn.MultiheadAttention) -> tuple:
    if attention.in_proj_weight is not None:
        return attention.in_proj_weight.chunk(3)
    return attention.q_proj_weight, attention.k_proj_weight, attention.v_proj_weight


def projected_heads(
    tokens: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, heads: int
) -> torch.Tensor:
    return heads_of(F.linear(tokens, weight, bias), 1, heads)[0]


def attend(
    attention: nn.MultiheadAttention,
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    padding: torch.Tensor | None,
) -> torch.Tensor:
    batch, width, dim = queries.shape[0], queries.shape[2], attention.embed_dim
    mask = None if padding is None else (~padding)[:, None, None, :]
    drop = attention.dropout if attention.training else 0.0
    mixed = F.scaled_dot_product_attention(
        queries, keys, values, attn_mask=mask, dropout_p=drop
    )
    return attention.out_proj(mixed.transpose(1, 2).reshape(batch, width, dim))


def self_attention(
    attention: nn.MultiheadAttention,
    tokens: torch.Tensor,
    padding: torch.Tensor | None,
) -> torch.Tensor:
    projected = F.linear(tokens, attention.in_proj_weight, attention.in_proj_bias)
    return attend(attention, *heads_of(projected, 3, attention.num_heads), padding)


def cross_attention(
    attention: nn.MultiheadAttention,
    tokens: torch.Tensor,
    memory: torch.Tensor,
    padding: torch.Tensor,
) -> torch.Tensor:
    dim, heads = attention.embed_dim, attention.num_heads
    weight, bias = attention.in_proj_weight, attention.in_proj_bias
    queries = projected_heads(tokens, weight[:dim], bias[:dim], heads)
    keys, values = heads_of(F.linear(memory, weight[dim:], bias[dim:]), 2, heads)
    return attend(attention, queries, keys, values, padding)


def feed_forward(layer: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    return layer.linear2(layer.dropout(layer.activation(layer.linear1(tokens))))


def encoder_layer(
    layer: nn.TransformerEncoderLayer, tokens: torch.Tensor, padding: torch.Tensor
) -> torch.Tensor:
    mixed = self_attention(layer.self_attn, layer.norm1(tokens), padding)
    tokens = tokens + layer.dropout1(mixed)
    return tokens + layer.dropout2(feed_forward(layer, layer.norm2(tokens)))


def decoder_layer(
    layer: nn.TransformerDecoderLayer,
    tokens: torch.Tensor,
    memory: torch.Tensor,
    padding: torch.Tensor,
) -> torch.Tensor:
    mixed = self_attention(layer.self_attn, layer.norm1(tokens), None)
    tokens = tokens + layer.dropout1(mixed)
    crossed = cross_attention(
        layer.multihead_attn, layer.norm2(tokens), memory, padding
    )
    tokens = tokens + layer.dropout2(crossed)
    return tokens + layer.dropout3(feed_forward(layer, layer.norm3(tokens)))


@dataclass(frozen=True)
class PackedLayout:
    rows: torch.Tensor
    flat: torch.Tensor
    starts: torch.Tensor
    valid: torch.Tensor

    @staticmethod
    def of(valid: torch.Tensor, total: int) -> "PackedLayout":
        width = valid.shape[1]
        kept = valid.flatten()
        slots = torch.where(kept, kept.cumsum(0) - 1, total)
        flat = kept.new_zeros(total + 1, dtype=torch.long).scatter_(
            0, slots, torch.arange(len(kept), device=valid.device)
        )[:total]
        starts = F.pad(valid.sum(dim=1).cumsum(0), (1, 0)).int()
        return PackedLayout(flat // width, flat, starts, valid)

    def unpack(self, packed: torch.Tensor) -> torch.Tensor:
        batch, width = self.valid.shape
        padded = packed.new_zeros(batch * width, *packed.shape[1:])
        return padded.index_copy(0, self.flat, packed).view(
            batch, width, *packed.shape[1:]
        )


def packed_attention(
    attention: nn.MultiheadAttention,
    tokens: torch.Tensor,
    layout: PackedLayout,
    norms: tuple[nn.Module, nn.Module],
) -> torch.Tensor:
    total, dim = tokens.shape
    projected = F.linear(tokens, attention.in_proj_weight, attention.in_proj_bias)
    queries, keys, values = projected.view(total, 3, attention.num_heads, -1).unbind(1)
    parts = (
        norms[0](queries).to(values.dtype),
        norms[1](keys).to(values.dtype),
        values,
    )
    drop = attention.dropout if attention.training else 0.0
    width = layout.valid.shape[1]
    if parts[0].dtype in HALF and not drop and fused_kernels(tokens.device):
        mixed = varlen_attn(*parts, layout.starts, layout.starts, width, width)
    else:
        padded = [layout.unpack(part).transpose(1, 2) for part in parts]
        mixed = F.scaled_dot_product_attention(
            *padded, attn_mask=layout.valid[:, None, None, :], dropout_p=drop
        )
        mixed = mixed.transpose(1, 2).flatten(0, 1)[layout.flat]
    return attention.out_proj(mixed.reshape(total, dim))


def packed_layer(
    layer: nn.TransformerEncoderLayer,
    tokens: torch.Tensor,
    layout: PackedLayout,
    norms: tuple[nn.Module, nn.Module],
) -> torch.Tensor:
    mixed = packed_attention(layer.self_attn, layer.norm1(tokens), layout, norms)
    tokens = tokens + layer.dropout1(mixed)
    return tokens + layer.dropout2(feed_forward(layer, layer.norm2(tokens)))
