import math
from typing import Optional, Tuple

import torch
from torch import nn
from transformers.cache_utils import Cache
from transformers.models.mistral.modeling_mistral import repeat_kv
from transformers.cache_utils import Cache
from asymkv.util.cache_utils import apply_rotary_pos_emb_single_withpos, CompressCache

import types
import logging

logger = logging.getLogger(__name__)

cumsum_pos = True


def compute_casual_mask(lens, q_len, start_pos):
    # lens: bs * head_num * seq_len
    lens = lens.to(torch.int32)
    real_pos = (lens.cumsum(dim=-1) - lens[:, :, :1]).unsqueeze(-2)  # bs, head, 1, key_len
    pos_idx = torch.arange(q_len, device=lens.device).unsqueeze(0).unsqueeze(0).unsqueeze(-1)  # 1,1,q_len,1
    pos_idx += start_pos
    causal_mask = torch.where(
        real_pos <= pos_idx,
        torch.tensor(0.0, device=lens.device),
        torch.tensor(-1e20, device=lens.device),
    )
    return causal_mask.to(torch.bfloat16)


def _get_qkv_projections(self, hidden_states, bsz, q_len):
    """
    Qwen3.5 full-attention path:
      - q_proj output is split into [query, gate]
      - q/k go through q_norm/k_norm
      - return gate for final gated output
    Shapes:
      query_states: [bsz, q_heads, q_len, head_dim]
      key_states:   [bsz, kv_heads, q_len, head_dim]
      value_states: [bsz, kv_heads, q_len, head_dim]
      gate:         [bsz, q_len, q_heads * head_dim]
    """
    head_dim = self.head_dim

    # derive head counts from projection sizes instead of relying on self.num_heads
    q_proj_out = self.q_proj.out_features
    k_proj_out = self.k_proj.out_features
    v_proj_out = self.v_proj.out_features

    # q_proj = num_attention_heads * head_dim * 2  (query + gate)
    num_q_heads = q_proj_out // (2 * head_dim)
    num_kv_heads = k_proj_out // head_dim
    num_v_heads = v_proj_out // head_dim

    if num_kv_heads != num_v_heads:
        raise ValueError(
            f"Qwen3.5 expects kv head counts to match, got k={num_kv_heads}, v={num_v_heads}"
        )

    q_and_gate = self.q_proj(hidden_states).view(bsz, q_len, num_q_heads, head_dim * 2)
    query_states, gate = torch.chunk(q_and_gate, 2, dim=-1)
    gate = gate.reshape(bsz, q_len, num_q_heads * head_dim)

    query_states = self.q_norm(query_states).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)

    return query_states, key_states, value_states, gate, num_q_heads, num_kv_heads


def _get_rotary_emb(self, query_states, key_states, query_position_ids, key_position_ids, full_len):
    """
    Return rotated q/k directly.
    Compatible with versions exposing either:
      - self.rotary_fn(...)
      - self.rotary_emb(...)
    """
    if hasattr(self, "rotary_fn"):
        try:
            q_out, k_out = self.rotary_fn(
                query_states, key_states, query_position_ids, key_position_ids
            )
            return q_out, k_out
        except TypeError:
            q_out, k_out = self.rotary_fn(
                query_states, key_states, query_position_ids
            )
            return q_out, k_out

    if hasattr(self, "rotary_emb"):
        try:
            cos, sin = self.rotary_emb(key_states, seq_len=full_len)
        except TypeError:
            cos, sin = self.rotary_emb(key_states, query_position_ids)

        q_out = apply_rotary_pos_emb_single_withpos(
            query_states, cos, sin, position_ids=query_position_ids
        )
        k_out = apply_rotary_pos_emb_single_withpos(
            key_states, cos, sin, position_ids=key_position_ids
        )
        return q_out, k_out

    raise AttributeError("Qwen3.5 attention has neither rotary_fn nor rotary_emb")


def Qwen3_5FullAttention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
):
    if past_key_value is None and "past_key_values" in kwargs:
        past_key_value = kwargs["past_key_values"]

    print("DEBUG attn got cache?", past_key_value is not None, "layer", getattr(self, "layer_idx", -1))

    if not hasattr(self, "layer_idx"):
        raise ValueError("Qwen3.5 attention layer_idx is missing")

    bsz, q_len, _ = hidden_states.size()

    query_states, key_states, value_states, gate, num_q_heads, num_kv_heads = _get_qkv_projections(
    self, hidden_states, bsz, q_len
    )

    if position_embeddings is None and "position_embeddings" in kwargs:
        position_embeddings = kwargs["position_embeddings"]

    if position_embeddings is None:
        raise ValueError("Qwen3.5 full attention requires position_embeddings")

    cos, sin = position_embeddings
    query_states, key_states = self.rotary_fn(query_states, key_states, cos, sin)

    # native cache update first
    if past_key_value is not None:
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_idx
        )

    # AsymKV extra len cache
    len_states = torch.ones(
        (key_states.shape[0], key_states.shape[1], key_states.shape[2]),
        device=key_states.device,
        dtype=key_states.dtype,
    )

    if past_key_value is not None:
        if not hasattr(past_key_value, "len_cache"):
            past_key_value.len_cache = [None for _ in range(len(past_key_value.key_cache))]
        while len(past_key_value.len_cache) <= self.layer_idx:
            past_key_value.len_cache.append(None)
        past_key_value.len_cache[self.layer_idx] = len_states.detach()



    # repeat k/v heads if n_kv_heads < n_heads
    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)
    len_states = repeat_kv(len_states.unsqueeze(-1), self.num_key_value_groups).squeeze(-1)

    # save original dtype
    orig_dtype = query_states.dtype

    # do the whole attention core in fp32 for stability
    query_states = query_states.to(torch.float32)
    key_states = key_states.to(torch.float32)
    value_states = value_states.to(torch.float32)

    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * getattr(self, "scaling", self.head_dim ** -0.5)

    if attention_mask is not None:
        start_pos = key_states.shape[-2] - q_len
        causal_mask = compute_casual_mask(len_states, q_len, start_pos).to(torch.float32)
        attn_weights = attn_weights + causal_mask

    # finite guard before softmax
    attn_weights = torch.nan_to_num(attn_weights, nan=-1e4, posinf=1e4, neginf=-1e4)

    # stable softmax
    attn_weights = torch.softmax(attn_weights, dim=-1)

    # apply valid-length mask
    len_mask = len_states.unsqueeze(-2).to(torch.float32)
    attn_weights = attn_weights * len_mask

    # denominator protection
    denom = attn_weights.sum(dim=-1, keepdim=True).clamp_min(1e-4)
    attn_weights = attn_weights / denom

    # clip to avoid backward explosion
    attn_weights = torch.clamp(attn_weights, min=0.0, max=1.0)

    # finite guard again
    attn_weights = torch.nan_to_num(attn_weights, nan=0.0, posinf=0.0, neginf=0.0)

    dropout_p = getattr(self, "attention_dropout", 0.0)
    attn_weights = nn.functional.dropout(
        attn_weights, p=dropout_p, training=self.training
    )

    attn_output = torch.matmul(attn_weights, value_states)

    # finite guard on output
    attn_output = torch.nan_to_num(attn_output, nan=0.0, posinf=0.0, neginf=0.0)

    # cast back
    attn_output = attn_output.to(orig_dtype)
    attn_output = torch.nan_to_num(attn_output, nan=0.0, posinf=0.0, neginf=0.0)

    if attn_output.size() != (bsz, num_q_heads, q_len, self.head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, "
            f"but is {attn_output.size()}"
        )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, num_q_heads * self.head_dim)
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights


def Qwen3_5Model_forward_wrapper(self, *args, **kwargs):
    """
    Keep the native Qwen3.5 DynamicCache untouched.
    We do NOT convert it to CompressCache, because linear attention
    depends on native cache fields such as has_previous_state.
    """
    return self._orig_forward(*args, **kwargs)


def enable_qwen3_5_asymkv_attention(model):
    """
    Patch only full_attention layers according to Qwen3.5 layer_types.
    """
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    layer_types = getattr(text_cfg, "layer_types", None)

    if layer_types is None:
        raise ValueError("Qwen3.5 layer_types not found in config")

    if not hasattr(model, "model"):
        raise ValueError("Expected model.model to exist for Qwen3.5 text backbone")

    # wrap text model forward once
    if not hasattr(model.model, "_orig_forward"):
        model.model._orig_forward = model.model.forward
        model.model.forward = types.MethodType(Qwen3_5Model_forward_wrapper, model.model)

    # patch only full-attention layers
    for i, layer in enumerate(model.model.layers):
        if layer_types[i] != "full_attention":
            continue

        attn = layer.self_attn
        attn.layer_idx = i
        attn.forward = types.MethodType(Qwen3_5FullAttention_forward, attn)

    logger.warning("Qwen3.5 AsymKV enabled on full_attention layers only.")