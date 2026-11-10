import json
import math
import re
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from tokenizers import Tokenizer
from tokenizers.pre_tokenizers import PreTokenizer
from torch import nn
from transformers.models.bert.configuration_bert import BertConfig
from transformers.models.bert.modeling_bert import (
    BertEmbeddings,
    BertLayer,
    BertOnlyMLMHead,
    BertPreTrainedModel,
)

from enveda_casmi.chemistry import FORMULA_ELEMENTS
from enveda_casmi.representations.safe import decode

BERT_CONFIG = {
    "attention_probs_dropout_prob": 0.1,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "hidden_size": 896,
    "initializer_range": 0.02,
    "intermediate_size": 3584,
    "layer_norm_eps": 1e-12,
    "max_position_embeddings": 256,
    "num_attention_heads": 14,
    "num_hidden_layers": 12,
    "pad_token_id": 3,
    "position_embedding_type": "absolute",
    "type_vocab_size": 2,
    "vocab_size": 1880,
}
FINGERPRINT_BITS = 4096
FINGERPRINT_SEQ_MAX_LEN = 256
FINGERPRINT_NUM_SELF_ATTENTION_LAYERS = 3
FINGERPRINT_ACTIVATION_THRESHOLD = 0.0
MIN_ADD_LEN = 40
SOFTMAX_TEMP = 1.0
RANDOMNESS = 10.0
ATOM_VOCAB = [
    "C",
    "H",
    "N",
    "O",
    "F",
    "S",
    "P",
    "Cl",
    "Br",
    "I",
    "B",
    "Si",
    "Se",
    "As",
    "Al",
    "Sn",
    "Li",
    "Na",
    "K",
    "Mg",
    "Ca",
    "Fe",
    "Zn",
    "Cu",
    "Mn",
    "Co",
    "Ni",
    "Pt",
    "Pd",
    "Au",
]
FORMULA_COLUMNS = [ATOM_VOCAB.index(element) for element in FORMULA_ELEMENTS]
MASK_TOKEN = "[MASK]"
BOS_TOKEN = "[CLS]"
EOS_TOKEN = "[SEP]"
PADDING_TOKEN = "[PAD]"
SAFE_REGEX_PATTERN = r"""(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9])"""
CHECKPOINT_STUBS = (
    "omegaconf.dictconfig.DictConfig",
    "omegaconf.base.ContainerMetadata",
    "omegaconf.base.Metadata",
    "omegaconf.nodes.AnyNode",
)
TIED_WEIGHTS = {
    "backbone.cls.predictions.decoder.weight": (
        "backbone.bert.embeddings.word_embeddings.weight"
    ),
    "backbone.cls.predictions.decoder.bias": "backbone.cls.predictions.bias",
}
SHARED_CROSS_ATTENTION = re.compile(
    r"^formula_conditioner\.cross_attention_layers\.(\d+)\.(.+)$"
)


class FormulaSequenceEncoder(nn.Module):
    def __init__(
        self,
        num_atom_types: int = 30,
        embedding_dim: int = 768,
        max_count: int = 200,
        use_count_embedding: bool = True,
    ):
        super().__init__()
        self.num_atom_types = num_atom_types
        self.embedding_dim = embedding_dim
        self.use_count_embedding = use_count_embedding
        self.atom_embeddings = nn.Embedding(num_atom_types, embedding_dim)
        if use_count_embedding:
            self.count_embeddings = nn.Embedding(max_count + 1, embedding_dim)
        self.position_embeddings = nn.Embedding(num_atom_types, embedding_dim)
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.atom_embeddings.weight, mean=0.0, std=0.02)
        if self.use_count_embedding:
            nn.init.normal_(self.count_embeddings.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embeddings.weight, mean=0.0, std=0.02)

    def forward(self, formula_vectors: torch.Tensor) -> tuple:
        batch_size = formula_vectors.shape[0]
        device = formula_vectors.device
        seq_len = self.num_atom_types
        atom_indices = (
            torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        )
        atom_emb = self.atom_embeddings(atom_indices)
        counts = formula_vectors
        if self.use_count_embedding:
            counts_clipped = counts.clamp(0, 200).long()
            count_emb = self.count_embeddings(counts_clipped)
        else:
            count_emb = counts.unsqueeze(-1) * atom_emb
        pos_emb = self.position_embeddings(atom_indices)
        embeddings = atom_emb + count_emb + pos_emb
        embeddings = self.layer_norm(embeddings)
        mask = (counts > 0).float()
        return embeddings, mask


class CrossAttentionLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        self.output_dense = nn.Linear(hidden_size, hidden_size)
        self.output_dropout = nn.Dropout(dropout)
        self.output_layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_shape)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states: torch.Tensor,
        condition_embeddings: torch.Tensor,
        condition_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(condition_embeddings))
        value_layer = self.transpose_for_scores(self.value(condition_embeddings))
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        if condition_mask is not None:
            extended_mask = condition_mask.unsqueeze(1).unsqueeze(2)
            extended_mask = (1.0 - extended_mask) * -10000.0
            attention_scores = attention_scores + extended_mask
        attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_shape)
        output = self.output_dense(context_layer)
        output = self.output_dropout(output)
        output = self.output_layer_norm(hidden_states + output)
        return output


class CrossAttentionFormulaConditioner(nn.Module):
    def __init__(
        self,
        num_atom_types: int = 30,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        num_layers: int = 12,
        dropout: float = 0.1,
        use_count_embedding: bool = True,
    ):
        super().__init__()
        self.num_atom_types = num_atom_types
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.formula_encoder = FormulaSequenceEncoder(
            num_atom_types=num_atom_types,
            embedding_dim=hidden_size,
            use_count_embedding=use_count_embedding,
        )
        self.cross_attention_layers = nn.ModuleList(
            [
                CrossAttentionLayer(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def encode_formula(self, formula_vectors: torch.Tensor) -> tuple:
        return self.formula_encoder(formula_vectors)


class SetSelfAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        self.output_dense = nn.Linear(hidden_size, hidden_size)
        self.output_dropout = nn.Dropout(dropout)
        self.output_layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_shape)
        return x.permute(0, 2, 1, 3)

    def forward(
        self, hidden_states: torch.Tensor, mask: torch.Tensor = None
    ) -> torch.Tensor:
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        if mask is not None:
            extended_mask = mask.unsqueeze(1).unsqueeze(2)
            extended_mask = (1.0 - extended_mask) * -10000.0
            attention_scores = attention_scores + extended_mask
        attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_shape)
        output = self.output_dense(context_layer)
        output = self.output_dropout(output)
        output = self.output_layer_norm(hidden_states + output)
        return output


class FingerprintSequenceEncoder(nn.Module):
    def __init__(
        self,
        num_bits: int = 4096,
        embedding_dim: int = 768,
        max_seq_len: int = 256,
        activation_threshold: float = 0.0,
        dropout: float = 0.1,
        num_self_attention_layers: int = 2,
        num_attention_heads: int = 12,
        use_value_projection: bool = True,
    ):
        super().__init__()
        self.num_bits = num_bits
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        self.activation_threshold = activation_threshold
        self.num_self_attention_layers = num_self_attention_layers
        self.bit_embeddings = nn.Embedding(num_bits, embedding_dim)
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.self_attention_layers = nn.ModuleList(
            [
                SetSelfAttention(
                    hidden_size=embedding_dim,
                    num_attention_heads=num_attention_heads,
                    dropout=dropout,
                )
                for _ in range(num_self_attention_layers)
            ]
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.bit_embeddings.weight, mean=0.0, std=0.02)

    def forward(self, fingerprint: torch.Tensor) -> tuple:
        if fingerprint is None:
            raise ValueError("Fingerprint tensor is required for sequence encoding.")
        if not torch.is_tensor(fingerprint):
            fingerprint = torch.as_tensor(fingerprint, dtype=torch.float32)
        fingerprint = fingerprint.to(dtype=torch.float32)
        single_example = fingerprint.dim() == 1
        if single_example:
            fingerprint = fingerprint.unsqueeze(0)
        batch_size, _ = fingerprint.shape
        device = fingerprint.device
        active_mask = fingerprint > self.activation_threshold
        num_active_per_sample = active_mask.sum(dim=1)
        max_active = min(self.max_seq_len, int(num_active_per_sample.max().item()))
        max_active = max(max_active, 1)
        scores = active_mask.float()
        if self.training:
            scores = scores + torch.rand_like(scores) * 0.5
        _, topk_indices = torch.topk(scores, k=max_active, dim=1, sorted=False)
        position_indices = (
            torch.arange(max_active, device=device).unsqueeze(0).expand(batch_size, -1)
        )
        mask = (position_indices < num_active_per_sample.unsqueeze(1)).float()
        no_active = num_active_per_sample == 0
        if no_active.any():
            topk_indices[no_active, 0] = 0
            mask[no_active] = 0.0
        embeddings = self.bit_embeddings(topk_indices)
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        for self_attn in self.self_attention_layers:
            embeddings = self_attn(embeddings, mask)
        embeddings = embeddings * mask.unsqueeze(-1)
        if single_example:
            embeddings = embeddings.squeeze(0)
            mask = mask.squeeze(0)
        return embeddings, mask


class CrossAttentionFingerprintConditioner(nn.Module):
    def __init__(
        self,
        num_bits: int = 4096,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        num_layers: int = 12,
        max_seq_len: int = 256,
        activation_threshold: float = 0.0,
        dropout: float = 0.1,
        num_self_attention_layers: int = 2,
        use_value_projection: bool = True,
        create_cross_attention_layers: bool = True,
    ):
        super().__init__()
        self.fingerprint_encoder = FingerprintSequenceEncoder(
            num_bits=num_bits,
            embedding_dim=hidden_size,
            max_seq_len=max_seq_len,
            activation_threshold=activation_threshold,
            dropout=dropout,
            num_self_attention_layers=num_self_attention_layers,
            num_attention_heads=num_attention_heads,
        )
        if create_cross_attention_layers:
            self.cross_attention_layers = nn.ModuleList(
                [
                    CrossAttentionLayer(
                        hidden_size=hidden_size,
                        num_attention_heads=num_attention_heads,
                        dropout=dropout,
                    )
                    for _ in range(num_layers)
                ]
            )
        else:
            self.cross_attention_layers = None

    def encode_fingerprint(self, fingerprint_vectors: torch.Tensor) -> tuple:
        return self.fingerprint_encoder(fingerprint_vectors)


class BertLayerWithCrossAttention(nn.Module):
    def __init__(
        self, config, cross_attention_layer=None, fingerprint_cross_attention_layer=None
    ):
        super().__init__()
        self.bert_layer = BertLayer(config)
        self.cross_attention = cross_attention_layer
        self.has_cross_attention = cross_attention_layer is not None
        self.fingerprint_cross_attention = fingerprint_cross_attention_layer
        self.has_fingerprint_cross_attention = (
            fingerprint_cross_attention_layer is not None
        )

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        condition_embeddings=None,
        condition_mask=None,
        fingerprint_embeddings=None,
        fingerprint_mask=None,
    ):
        hidden_states = self.bert_layer(hidden_states, attention_mask=attention_mask)
        if self.has_cross_attention and condition_embeddings is not None:
            hidden_states = self.cross_attention(
                hidden_states=hidden_states,
                condition_embeddings=condition_embeddings,
                condition_mask=condition_mask,
            )
        if self.has_fingerprint_cross_attention and fingerprint_embeddings is not None:
            hidden_states = self.fingerprint_cross_attention(
                hidden_states=hidden_states,
                condition_embeddings=fingerprint_embeddings,
                condition_mask=fingerprint_mask,
            )
        return (hidden_states,)


class BertEncoderWithCrossAttention(nn.Module):
    def __init__(
        self,
        config,
        cross_attention_layers=None,
        fingerprint_cross_attention_layers=None,
    ):
        super().__init__()
        self.config = config
        self.layer = nn.ModuleList()
        for i in range(config.num_hidden_layers):
            cross_attn = cross_attention_layers[i] if cross_attention_layers else None
            fp_cross_attn = (
                fingerprint_cross_attention_layers[i]
                if fingerprint_cross_attention_layers
                else None
            )
            self.layer.append(
                BertLayerWithCrossAttention(
                    config,
                    cross_attention_layer=cross_attn,
                    fingerprint_cross_attention_layer=fp_cross_attn,
                )
            )
        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        condition_embeddings=None,
        condition_mask=None,
        fingerprint_embeddings=None,
        fingerprint_mask=None,
    ):
        for layer_module in self.layer:
            layer_outputs = layer_module(
                hidden_states,
                attention_mask=attention_mask,
                condition_embeddings=condition_embeddings,
                condition_mask=condition_mask,
                fingerprint_embeddings=fingerprint_embeddings,
                fingerprint_mask=fingerprint_mask,
            )
            hidden_states = layer_outputs[0]
        return (hidden_states,)


class BertModelWithCrossAttention(BertPreTrainedModel):
    def __init__(
        self,
        config,
        cross_attention_layers=None,
        fingerprint_cross_attention_layers=None,
        use_shared_cross_attention=False,
    ):
        super().__init__(config)
        self.config = config
        self.use_shared_cross_attention = use_shared_cross_attention
        self.embeddings = BertEmbeddings(config)
        if use_shared_cross_attention:
            fingerprint_cross_attention_layers = None
        self.encoder = BertEncoderWithCrossAttention(
            config, cross_attention_layers, fingerprint_cross_attention_layers
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value


class BertForMaskedLMWithCrossAttention(BertPreTrainedModel):
    _tied_weights_keys: ClassVar[dict[str, str]] = {
        "cls.predictions.decoder.weight": "bert.embeddings.word_embeddings.weight",
        "cls.predictions.decoder.bias": "cls.predictions.bias",
    }

    def __init__(
        self,
        config,
        cross_attention_layers=None,
        fingerprint_cross_attention_layers=None,
        use_shared_cross_attention=False,
    ):
        super().__init__(config)
        self.use_shared_cross_attention = use_shared_cross_attention
        self.bert = BertModelWithCrossAttention(
            config,
            cross_attention_layers=cross_attention_layers,
            fingerprint_cross_attention_layers=fingerprint_cross_attention_layers,
            use_shared_cross_attention=use_shared_cross_attention,
        )
        self.cls = BertOnlyMLMHead(config)
        self.post_init()

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    def set_output_embeddings(self, new_embeddings):
        self.cls.predictions.decoder = new_embeddings


def get_extended_attention_mask(attention_mask: torch.Tensor, dtype) -> torch.Tensor:
    extended_attention_mask = attention_mask[:, None, None, :].to(dtype=dtype)
    return (1.0 - extended_attention_mask) * torch.finfo(dtype).min


class MDLM:
    def __init__(self, mask_index: int):
        self.mask_index = mask_index

    def _subs_parameterization(
        self, logits: torch.Tensor, xt: torch.Tensor
    ) -> torch.Tensor:
        logits[..., self.mask_index] += -1000000.0
        logprobs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        unmasked_indices = xt != self.mask_index
        logprobs[unmasked_indices] = -1000000.0
        logprobs[unmasked_indices, xt[unmasked_indices]] = 0
        return logprobs

    def get_num_steps_confidence(self, xt: torch.Tensor, num_tokens_unmask: int = 1):
        nsteps = (xt == self.mask_index).sum(-1).max().item()
        if num_tokens_unmask == 1:
            return int(nsteps)
        return int(max(math.ceil(nsteps // num_tokens_unmask), 1))

    def step_confidence(
        self,
        logits: torch.Tensor,
        xt: torch.Tensor,
        curr_step: int,
        num_steps: int,
        logit_temperature: float = 1.0,
        randomness: float = 1.0,
        confidence_temperature: float = 1.0,
        num_tokens_unmask: int = 1,
        rng_generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if xt.ndim > 3:
            raise NotImplementedError(
                "step_confidence is implemented for Batch x Sequence x State Space "
                "shaped tensors."
            )
        if curr_step < 0 or num_steps < 1 or num_tokens_unmask < 1:
            raise ValueError(
                "Invalid input values for curr_step, num_steps, or num_tokens_unmask."
            )
        xt = xt.clone()
        log_p_x0 = self._subs_parameterization(logits, xt)
        probs = torch.softmax(log_p_x0 / logit_temperature, dim=-1)
        preds = torch.multinomial(
            probs.flatten(0, -2), 1, generator=rng_generator
        ).view(xt.shape)
        confidence = probs.gather(-1, preds.unsqueeze(-1)).squeeze(-1)
        ratio = curr_step / (num_steps - 1)
        gumbel_sample = -torch.log(
            -torch.log(
                torch.rand(xt.shape, device=logits.device, generator=rng_generator)
            )
        )
        gumbel_noise = gumbel_sample * randomness * (1 - ratio)
        confidence = (torch.log(confidence) + gumbel_noise) / confidence_temperature
        mask = xt == self.mask_index
        confidence[~mask] = -torch.inf
        confidence_threshold, _ = torch.topk(confidence, k=num_tokens_unmask, dim=-1)
        confidence_threshold = confidence_threshold[:, -1].unsqueeze(-1)
        to_replace = confidence >= confidence_threshold
        to_replace = (mask.float() * to_replace.float()).bool()
        xt[to_replace] = preds[to_replace]
        return xt


class DLM(nn.Module):
    def __init__(self, tokenizer: Tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.mask_index = tokenizer.token_to_id(MASK_TOKEN)
        self.bos_index = tokenizer.token_to_id(BOS_TOKEN)
        self.eos_index = tokenizer.token_to_id(EOS_TOKEN)
        config = BertConfig(**BERT_CONFIG)
        self.formula_conditioner = CrossAttentionFormulaConditioner(
            num_atom_types=len(ATOM_VOCAB),
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_layers=config.num_hidden_layers,
            dropout=config.hidden_dropout_prob,
            use_count_embedding=True,
        )
        self.fingerprint_conditioner = CrossAttentionFingerprintConditioner(
            num_bits=FINGERPRINT_BITS,
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_layers=config.num_hidden_layers,
            max_seq_len=FINGERPRINT_SEQ_MAX_LEN,
            activation_threshold=FINGERPRINT_ACTIVATION_THRESHOLD,
            dropout=config.hidden_dropout_prob,
            num_self_attention_layers=FINGERPRINT_NUM_SELF_ATTENTION_LAYERS,
            create_cross_attention_layers=False,
        )
        self.backbone = BertForMaskedLMWithCrossAttention(
            config,
            cross_attention_layers=self.formula_conditioner.cross_attention_layers,
            use_shared_cross_attention=True,
        )
        self.mdlm = MDLM(self.mask_index)

    def _build_token_embeddings(self, x):
        token_embeddings = self.backbone.bert.embeddings.word_embeddings(x)
        position_embeddings = self.backbone.bert.embeddings.position_embeddings(
            torch.arange(x.size(1), device=x.device).unsqueeze(0).expand_as(x)
        )
        token_type_ids = torch.zeros_like(x)
        token_type_embeddings = self.backbone.bert.embeddings.token_type_embeddings(
            token_type_ids
        )
        embeddings = token_embeddings + position_embeddings + token_type_embeddings
        return embeddings

    def _encode_with_backbone(
        self,
        embeddings,
        attention_mask,
        x,
        condition_embeddings=None,
        condition_mask=None,
    ):
        embeddings = self.backbone.bert.embeddings.LayerNorm(embeddings)
        embeddings = self.backbone.bert.embeddings.dropout(embeddings)
        if attention_mask is None:
            attention_mask = torch.ones_like(x)
        extended_attention_mask = get_extended_attention_mask(
            attention_mask, embeddings.dtype
        )
        encoder_outputs = self.backbone.bert.encoder(
            embeddings,
            attention_mask=extended_attention_mask,
            condition_embeddings=condition_embeddings,
            condition_mask=condition_mask,
        )
        sequence_output = encoder_outputs[0]
        logits = self.backbone.cls(sequence_output)
        return logits

    def _prepare_formula_sequence_embeddings(self, formula_vectors):
        return self.formula_conditioner.encode_formula(formula_vectors)

    def _prepare_fingerprint_sequence_embeddings(self, fingerprint):
        fp_vectors = fingerprint.to(dtype=torch.float32)
        return self.fingerprint_conditioner.encode_fingerprint(fp_vectors)

    def forward(self, x, attention_mask, formula, fingerprint):
        formula_cond_embeddings, formula_cond_mask = (
            self._prepare_formula_sequence_embeddings(formula)
        )
        fp_cond_embeddings, fp_cond_mask = (
            self._prepare_fingerprint_sequence_embeddings(fingerprint)
        )
        embeddings = self._build_token_embeddings(x)
        condition_embeddings = torch.cat(
            [formula_cond_embeddings, fp_cond_embeddings], dim=1
        )
        condition_mask = torch.cat([formula_cond_mask, fp_cond_mask], dim=1)
        return self._encode_with_backbone(
            embeddings,
            attention_mask,
            x,
            condition_embeddings=condition_embeddings,
            condition_mask=condition_mask,
        )


class SAFESplitter:
    def __init__(self):
        self.regex = re.compile(SAFE_REGEX_PATTERN)

    def tokenize(self, line):
        idxs = re.finditer(self.regex, str(line))
        return [line[m.start(0) : m.end(0)] for m in idxs]

    def split(self, n, normalized):
        return self.tokenize(normalized)

    def pre_tokenize(self, pretok):
        pretok.split(self.split)


def load_tokenizer(path: Path) -> Tokenizer:
    data = json.loads(Path(path).read_text())
    for key in ("tokenizer_type", "tokenizer_attrs", "custom_pre_tokenizer"):
        data.pop(key, None)
    tokenizer = Tokenizer.from_str(json.dumps(data))
    tokenizer.pre_tokenizer = PreTokenizer.custom(SAFESplitter())
    return tokenizer


def decode_safe(text: str) -> str | None:
    molecule = decode(text)
    if molecule is None:
        return None
    try:
        return rdMolStandardize.StandardizeSmiles(Chem.MolToSmiles(molecule))
    except (ValueError, RuntimeError):
        return None


def safe_to_smiles(safe_str: str) -> str | None:
    safe_str = ".".join(
        frag for frag in safe_str.split(".") if decode_safe(frag) is not None
    )
    return decode_safe(safe_str) if safe_str else None


class CheckpointStub:
    def __setstate__(self, state):
        self.state = state


def checkpoint_stub(qualified: str) -> type:
    module, name = qualified.rsplit(".", 1)
    return type(name, (CheckpointStub,), {"__module__": module, "__qualname__": name})


def plain_dict(*args) -> dict:
    return {}


def ema_weights(path: Path) -> dict[str, torch.Tensor]:
    allowed = [
        *(checkpoint_stub(name) for name in CHECKPOINT_STUBS),
        dict,
        (plain_dict, "collections.defaultdict"),
        (object(), "typing.Any"),
    ]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    weights = dict(checkpoint["state_dict"])
    names = [
        name
        for name in weights
        if name.startswith("backbone.") and name not in TIED_WEIGHTS
    ]
    shadow = checkpoint["ema"]["shadow_params"]
    if len(names) != len(shadow) or any(
        weights[name].shape != value.shape
        for name, value in zip(names, shadow, strict=False)
    ):
        raise ValueError("EMA parameters do not match the backbone")
    weights.update(zip(names, shadow, strict=True))
    return weights


def source_name(name: str) -> str:
    name = TIED_WEIGHTS.get(name, name)
    shared = SHARED_CROSS_ATTENTION.match(name)
    if shared is None:
        return name
    return f"backbone.bert.encoder.layer.{shared[1]}.cross_attention.{shared[2]}"


def model_state(model: DLM, weights: dict[str, torch.Tensor]) -> dict:
    return {name: weights[source_name(name)] for name in model.state_dict()}


class FrigidDecoder:
    def __init__(
        self,
        checkpoint: Path,
        tokenizer: Path,
        lengths: Path,
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.tokenizer = load_tokenizer(tokenizer)
        self.model = DLM(self.tokenizer)
        self.model.load_state_dict(model_state(self.model, ema_weights(checkpoint)))
        self.model.to(self.device).eval().requires_grad_(False)
        self.pad_index = self.tokenizer.token_to_id(PADDING_TOKEN)
        self.max_position_embeddings = BERT_CONFIG["max_position_embeddings"]
        self.lengths = torch.from_numpy(np.load(lengths)).double().to(self.device)
        self.length_rows = torch.nonzero(self.lengths.sum(dim=1) > 0).squeeze(1)

    def target_lengths(
        self,
        heavy_atoms: torch.Tensor,
        samples: int,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        distance = (heavy_atoms[:, None] - self.length_rows[None]).abs()
        rows = self.length_rows[distance.argmin(dim=1)]
        return torch.multinomial(
            self.lengths[rows], samples, replacement=True, generator=generator
        )

    def mask_counts(self, target_lengths: torch.Tensor) -> torch.Tensor:
        current_len = 2
        add_seq_len = (target_lengths - current_len).clamp(min=MIN_ADD_LEN)
        add_seq_len = add_seq_len.clamp(max=self.max_position_embeddings - current_len)
        return add_seq_len.clamp(min=MIN_ADD_LEN)

    def masked_inputs(self, mask_counts: torch.Tensor) -> torch.Tensor:
        width = int(mask_counts.max()) + 2
        positions = torch.arange(width, device=self.device)
        x = torch.full((len(mask_counts), width), self.pad_index, device=self.device)
        x[positions[None] <= mask_counts[:, None]] = self.model.mask_index
        x[:, 0] = self.model.bos_index
        x[torch.arange(len(x), device=self.device), mask_counts + 1] = (
            self.model.eos_index
        )
        return x

    @torch.no_grad()
    def generate(
        self,
        x: torch.Tensor,
        formula: torch.Tensor,
        fingerprint: torch.Tensor,
        softmax_temp: float,
        randomness: float,
        generator: torch.Generator | None,
    ) -> list[str | None]:
        num_steps = max(self.model.mdlm.get_num_steps_confidence(x), 2)
        attention_mask = x != self.pad_index
        for i in range(num_steps):
            logits = self.model(
                x, attention_mask, formula=formula, fingerprint=fingerprint
            )
            x = self.model.mdlm.step_confidence(
                logits,
                x,
                i,
                num_steps,
                softmax_temp,
                randomness,
                rng_generator=generator,
            )
        samples = self.tokenizer.decode_batch(x.tolist(), skip_special_tokens=True)
        samples = [safe_to_smiles(s) for s in samples]
        return [max(reversed(s.split(".")), key=len) if s else None for s in samples]

    @torch.no_grad()
    def sample(
        self,
        fingerprints: torch.Tensor,
        formulas: torch.Tensor,
        samples: int,
        batch_size: int = 128,
        softmax_temp: float = SOFTMAX_TEMP,
        randomness: float = RANDOMNESS,
        generator: torch.Generator | None = None,
    ) -> list[list[str]]:
        fingerprints = torch.as_tensor(fingerprints, device=self.device).float()
        formulas = torch.as_tensor(formulas, device=self.device).long()
        if fingerprints.shape[1] != FINGERPRINT_BITS or formulas.shape[1] != len(
            FORMULA_ELEMENTS
        ):
            raise ValueError("Expected 4096 fingerprint bits and 10 formula counts")
        formula_vectors = torch.zeros(
            len(formulas), len(ATOM_VOCAB), device=self.device
        )
        formula_vectors[:, FORMULA_COLUMNS] = formulas.float()
        lengths = self.target_lengths(formulas[:, 1:].sum(dim=1), samples, generator)
        mask_counts = self.mask_counts(lengths).flatten()
        rows = torch.arange(len(formulas), device=self.device).repeat_interleave(
            samples
        )
        order = torch.argsort(mask_counts, stable=True)
        results = [[] for _ in range(len(formulas))]
        for chunk in order.split(batch_size):
            chunk_rows = rows[chunk]
            smiles = self.generate(
                self.masked_inputs(mask_counts[chunk]),
                formula_vectors[chunk_rows],
                fingerprints[chunk_rows],
                softmax_temp,
                randomness,
                generator,
            )
            for row, text in zip(chunk_rows.tolist(), smiles, strict=True):
                if text:
                    results[row].append(text)
        return results
