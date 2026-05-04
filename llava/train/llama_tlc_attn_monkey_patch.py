"""
TLC v1: type-aware attention bias for LLaMA/LLaVA.

This patch monkey-patches `transformers.models.llama.modeling_llama.LlamaAttention.forward`
with a reference (matmul + softmax) attention implementation, and injects an additive
"type compatibility bias" before softmax.

Design goals:
- Works with current LLaVA pipeline where image features are appended as `inputs_embeds`
  (so we cannot rely on token ids / embedding table rows for image tokens).
- Avoids hard masking that can break compositional reasoning; uses a soft bias with a
  tunable strength `tlc_alpha`.
- Minimal additional parameters: a small linear router to predict type distribution
  per token and a learnable compatibility matrix (can also be frozen).

Limitations (v1):
- With KV cache (`past_key_value`), we do not have hidden states for past keys, so bias
  for past keys falls back to uniform (no strong preference). Training in this repo
  already sets `model.config.use_cache = False`.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

import transformers
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv


def _iter_llama_attention_modules(model):
    attn_cls = transformers.models.llama.modeling_llama.LlamaAttention
    for module in model.modules():
        if isinstance(module, attn_cls):
            yield module


def _build_tlc_compat(num_types: int, init_mode: str, *, device, dtype) -> torch.Tensor:
    compat = torch.zeros(num_types, num_types, device=device, dtype=dtype)
    if init_mode == "diag_plus":
        compat.fill_(-0.25)
        compat.fill_diagonal_(1.0)
    elif init_mode == "zeros":
        pass
    else:
        raise ValueError(f"Unknown tlc_compat_init={init_mode}")
    return compat


def init_tlc_modules(model, *, tlc_num_types: int, tlc_compat_init: str = "diag_plus"):
    """Register TLC trainables on every LLaMA attention module before optimizer build."""
    num_inited = 0
    for attn in _iter_llama_attention_modules(model):
        base_weight = attn.q_proj.weight
        tlc_dtype = base_weight.dtype if torch.is_floating_point(base_weight) else torch.float32
        hidden_size = attn.hidden_size
        if not hasattr(attn, "tlc_type_proj"):
            type_proj = nn.Linear(hidden_size, tlc_num_types, bias=False, device=base_weight.device, dtype=tlc_dtype)
            attn.add_module("tlc_type_proj", type_proj)
        elif attn.tlc_type_proj.out_features != tlc_num_types:
            raise RuntimeError(
                f"Existing tlc_type_proj out_features={attn.tlc_type_proj.out_features} "
                f"but tlc_num_types={tlc_num_types}"
            )

        if not hasattr(attn, "tlc_compat"):
            compat = _build_tlc_compat(
                tlc_num_types,
                tlc_compat_init,
                device=base_weight.device,
                dtype=tlc_dtype,
            )
            attn.register_parameter("tlc_compat", nn.Parameter(compat))
        elif tuple(attn.tlc_compat.shape) != (tlc_num_types, tlc_num_types):
            raise RuntimeError(
                f"Existing tlc_compat shape={tuple(attn.tlc_compat.shape)} "
                f"but expected {(tlc_num_types, tlc_num_types)}"
            )
        num_inited += 1

    if num_inited == 0:
        raise RuntimeError("No LlamaAttention module found; cannot initialize TLC modules.")


def verify_tlc_modules(model):
    total = 0
    missing = []
    for idx, attn in enumerate(_iter_llama_attention_modules(model)):
        total += 1
        if not hasattr(attn, "tlc_type_proj") or not hasattr(attn, "tlc_compat"):
            missing.append(idx)
    if total == 0:
        raise RuntimeError("No LlamaAttention module found; cannot verify TLC coverage.")
    if missing:
        raise RuntimeError(
            f"TLC modules missing in attention layers: {missing}. "
            "Expected every LlamaAttention layer to have tlc_type_proj and tlc_compat."
        )
    return total


def extract_tlc_state_dict(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".tlc_" in k}


def load_tlc_state_dict(model, state_dict):
    if not state_dict:
        return
    incompatible = model.load_state_dict(state_dict, strict=False)
    unexpected_tlc = [k for k in incompatible.unexpected_keys if ".tlc_" in k]
    missing_tlc = [k for k in incompatible.missing_keys if ".tlc_" in k]
    if unexpected_tlc or missing_tlc:
        raise RuntimeError(
            f"Failed loading TLC state. unexpected_tlc={unexpected_tlc}, missing_tlc={missing_tlc}"
        )


def replace_llama_attn_with_tlc_attn(
    *,
    tlc_num_types: int = 4,
    tlc_alpha: float = 2.0,
    tlc_bias_temperature: float = 1.0,
    tlc_compat_init: str = "diag_plus",
    tlc_comp_beta: float = 0.6,
    tlc_comp_eps: float = 1e-6,
    tlc_res_gamma: float = 0.4,
    tlc_res_eps: float = 1e-6,
    tlc_obj_type_index: int = 0,
):
    """
    Args:
        tlc_num_types: Number of latent "types" (default 4: obj/attr/rel/action).
        tlc_alpha: Strength of additive bias added to attention logits (pre-softmax).
        tlc_bias_temperature: Softmax temperature for type router distribution.
        tlc_compat_init: How to initialize compatibility matrix.
            - "diag_plus": start with strong self-type compatibility, mild cross-type.
            - "zeros": start with no bias (safe baseline).
        tlc_comp_beta: Strength of compositional (category-theory) bias.
        tlc_comp_eps: Numerical stabilizer for log in compositional bias.
        tlc_res_gamma: Strength of resource-conservation calibration (linear-logic inspired).
        tlc_res_eps: Numerical stabilizer for resource-conservation normalization.
        tlc_obj_type_index: Which latent type index is treated as "object" resource.
    """
    def _forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                 output_attentions: bool = False, use_cache: bool = False):
        # Reference attention forward with TLC bias. This intentionally does not call
        # flash-attn/xformers kernels because they don't support arbitrary additive bias.
        bsz, q_len, _ = hidden_states.size()

        query_states = (
            self.q_proj(hidden_states)
            .view(bsz, q_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        key_states = (
            self.k_proj(hidden_states)
            .view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        value_states = (
            self.v_proj(hidden_states)
            .view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )

        kv_seq_len = key_states.shape[-2]
        past_len = 0
        if past_key_value is not None:
            past_len = past_key_value[0].shape[-2]
            kv_seq_len += past_len

        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin, position_ids
        )

        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value_out = (key_states, value_states) if use_cache else None

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        # Keep a snapshot of base logits for compositional prior construction.
        # This is the "one-hop relation" proxy before adding TLC priors.
        base_attn_logits = attn_weights

        if attention_mask is not None:
            # In HF LLaMA, attention_mask is usually additive mask of shape [bsz, 1, q_len, kv_len]
            attn_weights = attn_weights + attention_mask

        # -------------------- TLC bias (additive, pre-softmax) --------------------
        type_prob = None
        key_type_prob = None
        if tlc_alpha != 0:
            if not hasattr(self, "tlc_type_proj") or not hasattr(self, "tlc_compat"):
                raise RuntimeError(
                    "TLC modules are missing on LlamaAttention. "
                    "Call init_tlc_modules(model, ...) before running forward()."
                )
            module_num_types = self.tlc_type_proj.out_features

            type_logits = self.tlc_type_proj(hidden_states)  # [b, q_len, T]
            if tlc_bias_temperature != 1.0:
                type_logits = type_logits / float(tlc_bias_temperature)
            type_prob = torch.softmax(type_logits, dim=-1)  # [b, q_len, T]

            # For past keys we don't have hidden_states, so fall back to uniform distribution.
            if past_len > 0:
                uniform = torch.full(
                    (bsz, past_len, module_num_types),
                    1.0 / module_num_types,
                    device=hidden_states.device,
                    dtype=type_prob.dtype,
                )
                key_type_prob = torch.cat([uniform, type_prob], dim=1)  # [b, kv_len, T]
            else:
                key_type_prob = type_prob  # [b, kv_len, T]

            # Expected compatibility: E[ C[t_q, t_k] ] = p_q^T C p_k
            # shapes: [b, q_len, T] x [T, T] x [b, kv_len, T] -> [b, q_len, kv_len]
            compat = self.tlc_compat.to(dtype=type_prob.dtype)
            comp_q = torch.matmul(type_prob, compat)  # [b, q_len, T]
            tlc_bias = torch.matmul(comp_q, key_type_prob.transpose(1, 2))  # [b, q_len, kv_len]
            tlc_bias = tlc_bias.unsqueeze(1)  # [b, 1, q_len, kv_len]
            # Old v1 behavior (kept as commented history, do not delete):
            # attn_weights = attn_weights + float(tlc_alpha) * tlc_bias
            # New behavior: still add type bias, but we may additionally add
            # compositional bias (category-theory inspired) below.
            attn_weights = attn_weights + float(tlc_alpha) * tlc_bias

        # -------------------- Compositional bias (improvement #2) -----------------
        # Category-theory intuition:
        # If relation i->k and k->j are both likely, then i->j should be
        # encouraged (morphism composition). We implement this as a soft, 2-hop
        # prior from current attention graph instead of hard masking.
        if tlc_comp_beta != 0 and q_len == kv_seq_len:
            # One-hop relation distribution (detached for stability in v1.5).
            hop1_prob = torch.softmax(base_attn_logits.detach(), dim=-1)  # [b, h, q, q]
            # Two-hop compositional reachability proxy: P2 = P @ P
            hop2_prob = torch.matmul(hop1_prob, hop1_prob)  # [b, h, q, q]
            # Convert to additive logits bias. log(.) keeps range controlled.
            comp_bias = torch.log(hop2_prob + float(tlc_comp_eps))
            attn_weights = attn_weights + float(tlc_comp_beta) * comp_bias
        # -------------------------------------------------------------------------
        # -------------------------------------------------------------------------

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

        # -------------------- Resource conservation (improvement #3) --------------
        # Linear-logic intuition in a differentiable form:
        # - Old hard idea (do not delete): force sum == N and one-hot uniqueness.
        #   e.g. "attn_weight *= N/object_total" and argmax/one_hot masking.
        # - New feasible idea: softly calibrate object-related attention mass.
        #   This preserves gradients and avoids hard discontinuities.
        if tlc_res_gamma != 0 and type_prob is not None and key_type_prob is not None:
            # Query-side "objectness": how much each query token behaves like an object.
            q_obj_prob = type_prob[..., tlc_obj_type_index].unsqueeze(1)  # [b,1,q]
            # Key-side object prior (includes uniform fallback for cached past keys).
            k_obj_prob = key_type_prob[..., tlc_obj_type_index].unsqueeze(1)  # [b,1,kv]

            # Current object mass for each query/head: sum_j a_ij * p_obj(key_j).
            cur_obj_mass = torch.sum(attn_weights * k_obj_prob.unsqueeze(2), dim=-1)  # [b,h,q]
            # Sequence-level target object mass: average objectness over keys.
            # This is a soft target replacing the old non-differentiable hard count N.
            target_obj_mass = torch.mean(k_obj_prob, dim=-1, keepdim=True)  # [b,1,1]

            # Calibrate object-key logits in probability space:
            # if current mass < target, upweight object keys; else downweight.
            # Exponential scaling keeps factors positive and smooth.
            delta = (target_obj_mass - cur_obj_mass).unsqueeze(-1)  # [b,h,q,1]
            obj_scale = torch.exp(float(tlc_res_gamma) * delta)  # [b,h,q,1]

            # Apply only on object-like keys. Non-object keys keep scale 1.
            old_attn = attn_weights
            scaled_attn = old_attn * (1.0 + (obj_scale - 1.0) * k_obj_prob.unsqueeze(2))

            # Re-normalize to keep a valid probability distribution per query row.
            calibrated_attn = scaled_attn / (torch.sum(scaled_attn, dim=-1, keepdim=True) + float(tlc_res_eps))

            # Optional: weak query-side gating so only object-like queries receive
            # strong conservation correction; non-object queries mostly unchanged.
            # This keeps compositional flexibility for attr/rel/action queries.
            if q_obj_prob is not None:
                mixed = q_obj_prob.unsqueeze(-1) * calibrated_attn + (1.0 - q_obj_prob.unsqueeze(-1)) * old_attn
                attn_weights = mixed / (torch.sum(mixed, dim=-1, keepdim=True) + float(tlc_res_eps))
            else:
                attn_weights = calibrated_attn
        # -------------------------------------------------------------------------

        attn_output = torch.matmul(attn_weights, value_states)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights_out = None
        else:
            attn_weights_out = attn_weights

        return attn_output, attn_weights_out, past_key_value_out

    transformers.models.llama.modeling_llama.LlamaAttention.forward = _forward

