from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import DeepseekV3Config, validate_config


NumpyStateDict = Dict[str, np.ndarray]


def as_numpy_array(value: Any, dtype=np.float64) -> np.ndarray:
    """Convert a tensor-like object to a NumPy array."""

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def torch_state_dict_to_numpy(state_dict: Dict[str, Any], dtype=np.float64) -> NumpyStateDict:
    """Convert a PyTorch state_dict to float64 NumPy arrays."""

    return {name: as_numpy_array(value, dtype=dtype).copy() for name, value in state_dict.items()}


def clone_numpy_state(state: NumpyStateDict) -> NumpyStateDict:
    return {name: value.copy() for name, value in state.items()}


def get_qk_head_dim(config: DeepseekV3Config) -> int:
    return getattr(config, "qk_head_dim", config.qk_nope_head_dim + config.qk_rope_head_dim)


def silu_numpy(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def linear_numpy(x: np.ndarray, weight: np.ndarray, bias: Optional[np.ndarray] = None) -> np.ndarray:
    out = np.matmul(x, np.swapaxes(weight, -1, -2))
    if bias is not None:
        out = out + bias
    return out


def embedding_numpy(input_ids: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return weight[input_ids]


def rms_norm_numpy(hidden_states: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    hidden_states_fp64 = hidden_states.astype(np.float64)
    variance = np.mean(np.square(hidden_states_fp64), axis=-1, keepdims=True)
    hidden_states_fp64 = hidden_states_fp64 * (1.0 / np.sqrt(variance + eps))
    return hidden_states_fp64 * weight


def rotate_half_numpy(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate((-x2, x1), axis=-1)


def rotary_embedding_numpy(
    config: DeepseekV3Config,
    position_ids: np.ndarray,
    dtype=np.float64,
) -> Tuple[np.ndarray, np.ndarray]:
    rope_parameters = config.rope_parameters
    rope_type = rope_parameters.get("rope_type", "default")
    if rope_type != "default":
        raise NotImplementedError("NumPy oracle currently implements default RoPE only.")

    base = rope_parameters.get("rope_theta", 10000.0)
    dim = config.qk_rope_head_dim
    inv_freq = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    freqs = position_ids.astype(np.float64)[..., None] * inv_freq[None, None, :]
    emb = np.concatenate((freqs, freqs), axis=-1)
    return np.cos(emb).astype(dtype), np.sin(emb).astype(dtype)


def apply_rotary_numpy(
    q: np.ndarray,
    k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    unsqueeze_dim: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    cos = np.expand_dims(cos, axis=unsqueeze_dim)
    sin = np.expand_dims(sin, axis=unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half_numpy(q) * sin)
    k_embed = (k * cos) + (rotate_half_numpy(k) * sin)
    return q_embed, k_embed


def apply_rotary_interleave_numpy(
    q: np.ndarray,
    k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    unsqueeze_dim: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    half = cos.shape[-1] // 2
    cos = np.expand_dims(cos[..., :half], axis=unsqueeze_dim)
    sin = np.expand_dims(sin[..., :half], axis=unsqueeze_dim)

    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]
    q_embed = np.concatenate((q1 * cos - q2 * sin, q2 * cos + q1 * sin), axis=-1)
    k_embed = np.concatenate((k1 * cos - k2 * sin, k2 * cos + k1 * sin), axis=-1)
    return q_embed, k_embed


def causal_mask_numpy(
    inputs_embeds: np.ndarray,
    attention_mask: Optional[np.ndarray],
    past_key_values_length: int = 0,
) -> np.ndarray:
    batch_size, query_length = inputs_embeds.shape[:2]
    key_length = past_key_values_length + query_length
    dtype = inputs_embeds.dtype
    min_value = -np.finfo(dtype).max

    query_pos = np.arange(query_length)[:, None] + past_key_values_length
    key_pos = np.arange(key_length)[None, :]
    causal = key_pos > query_pos

    mask = np.zeros((query_length, key_length), dtype=dtype)
    mask = np.where(causal, min_value, mask)
    mask = np.broadcast_to(mask[None, None, :, :], (batch_size, 1, query_length, key_length)).copy()

    if attention_mask is not None:
        if attention_mask.ndim != 2:
            raise ValueError(f"attention_mask should be [B, K], got {attention_mask.shape}")
        if attention_mask.shape[1] != key_length:
            raise ValueError(
                f"attention_mask length {attention_mask.shape[1]} should equal key_length {key_length}"
            )
        padding_mask = attention_mask[:, None, None, :].astype(bool)
        mask = np.where(padding_mask, mask, min_value)

    return mask


def softmax_numpy(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x64 = x.astype(np.float64)
    x64 = x64 - np.max(x64, axis=axis, keepdims=True)
    exp = np.exp(x64)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def causal_lm_loss_numpy(
    logits: np.ndarray,
    labels: np.ndarray,
    ignore_index: int = -100,
) -> float:
    shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1]).astype(np.float64)
    shift_labels = labels[:, 1:].reshape(-1)
    valid = shift_labels != ignore_index
    if not np.any(valid):
        return 0.0

    valid_logits = shift_logits[valid]
    valid_labels = shift_labels[valid].astype(np.int64)
    max_logits = np.max(valid_logits, axis=-1, keepdims=True)
    log_probs = valid_logits - max_logits - np.log(np.sum(np.exp(valid_logits - max_logits), axis=-1, keepdims=True))
    nll = -log_probs[np.arange(valid_labels.shape[0]), valid_labels]
    return float(np.mean(nll))


def _state_get_optional(state: NumpyStateDict, name: str) -> Optional[np.ndarray]:
    return state[name] if name in state else None


def mlp_numpy(
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
) -> np.ndarray:
    gate = linear_numpy(hidden_states, state[f"{prefix}.gate_proj.weight"])
    up = linear_numpy(hidden_states, state[f"{prefix}.up_proj.weight"])
    return linear_numpy(silu_numpy(gate) * up, state[f"{prefix}.down_proj.weight"])


def topk_router_numpy(
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV3Config,
) -> np.ndarray:
    hidden_flat = hidden_states.reshape(-1, config.hidden_size).astype(np.float64)
    return linear_numpy(hidden_flat, state[f"{prefix}.weight"])


def _topk_indices(x: np.ndarray, k: int, axis: int = -1) -> np.ndarray:
    return np.argsort(-x, axis=axis)[..., :k]


def moe_route_tokens_numpy(
    router_logits: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV3Config,
) -> Tuple[np.ndarray, np.ndarray]:
    n_routed_experts = config.n_routed_experts
    n_group = config.n_group
    topk_group = config.topk_group
    top_k = config.num_experts_per_tok
    experts_per_group = n_routed_experts // n_group

    router_scores = 1.0 / (1.0 + np.exp(-router_logits))
    correction_bias = state[f"{prefix}.e_score_correction_bias"]
    router_scores_for_choice = router_scores + correction_bias

    grouped = router_scores_for_choice.reshape(-1, n_group, experts_per_group)
    top2_idx = _topk_indices(grouped, k=2, axis=-1)
    top2_scores = np.take_along_axis(grouped, top2_idx, axis=-1)
    group_scores = np.sum(top2_scores, axis=-1)

    group_idx = _topk_indices(group_scores, k=topk_group, axis=-1)
    group_mask = np.zeros_like(group_scores, dtype=bool)
    np.put_along_axis(group_mask, group_idx, True, axis=1)

    score_mask = np.broadcast_to(
        group_mask[..., None],
        (group_mask.shape[0], n_group, experts_per_group),
    ).reshape(-1, n_routed_experts)
    scores_for_choice = np.where(score_mask, router_scores_for_choice, -np.inf)
    topk_indices = _topk_indices(scores_for_choice, k=top_k, axis=-1)
    topk_weights = np.take_along_axis(router_scores, topk_indices, axis=-1)

    if config.norm_topk_prob:
        topk_weights = topk_weights / (np.sum(topk_weights, axis=-1, keepdims=True) + 1e-20)

    topk_weights = topk_weights * config.routed_scaling_factor
    return topk_indices.astype(np.int64), topk_weights


def naive_moe_numpy(
    hidden_states_flat: np.ndarray,
    topk_indices: np.ndarray,
    topk_weights: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV3Config,
) -> np.ndarray:
    final_hidden_states = np.zeros_like(hidden_states_flat)
    gate_up_proj = state[f"{prefix}.gate_up_proj"]
    down_proj = state[f"{prefix}.down_proj"]

    for expert_idx in range(config.num_local_experts):
        for topk_pos in range(topk_indices.shape[1]):
            token_idx = np.where(topk_indices[:, topk_pos] == expert_idx)[0]
            if token_idx.size == 0:
                continue

            current_state = hidden_states_flat[token_idx]
            gate_up = linear_numpy(current_state, gate_up_proj[expert_idx])
            gate, up = np.split(gate_up, 2, axis=-1)
            current_hidden_states = silu_numpy(gate) * up
            current_hidden_states = linear_numpy(current_hidden_states, down_proj[expert_idx])
            current_hidden_states = current_hidden_states * topk_weights[token_idx, topk_pos, None]
            final_hidden_states[token_idx] += current_hidden_states

    return final_hidden_states


def moe_numpy(
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV3Config,
) -> np.ndarray:
    orig_shape = hidden_states.shape
    router_logits = topk_router_numpy(hidden_states, state, f"{prefix}.gate", config)
    topk_indices, topk_weights = moe_route_tokens_numpy(router_logits, state, f"{prefix}.gate", config)

    hidden_states_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    routed = naive_moe_numpy(
        hidden_states_flat,
        topk_indices,
        topk_weights,
        state,
        f"{prefix}.experts",
        config,
    ).reshape(orig_shape)
    shared = mlp_numpy(hidden_states, state, f"{prefix}.shared_experts")
    return routed + shared


def eager_attention_numpy(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    attention_mask: Optional[np.ndarray],
    scaling: float,
) -> Tuple[np.ndarray, np.ndarray]:
    attn_weights = np.matmul(query, np.swapaxes(key, -1, -2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = softmax_numpy(attn_weights, axis=-1)
    attn_output = np.matmul(attn_weights, value)
    attn_output = np.transpose(attn_output, (0, 2, 1, 3))
    return attn_output, attn_weights


def attention_numpy(
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV3Config,
    position_embeddings: Tuple[np.ndarray, np.ndarray],
    attention_mask: Optional[np.ndarray],
    past_key_value: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    output_attentions: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Tuple[np.ndarray, np.ndarray]]]:
    if past_key_value is not None:
        raise NotImplementedError("NumPy oracle does not implement cache replay yet.")

    batch_size, seq_length = hidden_states.shape[:2]
    num_heads = config.num_attention_heads
    qk_head_dim = get_qk_head_dim(config)
    qk_nope_head_dim = config.qk_nope_head_dim
    qk_rope_head_dim = config.qk_rope_head_dim

    if config.q_lora_rank is None:
        q_states = linear_numpy(
            hidden_states,
            state[f"{prefix}.q_proj.weight"],
            _state_get_optional(state, f"{prefix}.q_proj.bias"),
        )
    else:
        q_states = linear_numpy(
            hidden_states,
            state[f"{prefix}.q_a_proj.weight"],
            _state_get_optional(state, f"{prefix}.q_a_proj.bias"),
        )
        q_states = rms_norm_numpy(q_states, state[f"{prefix}.q_a_layernorm.weight"], eps=1e-6)
        q_states = linear_numpy(q_states, state[f"{prefix}.q_b_proj.weight"])

    q_states = q_states.reshape(batch_size, seq_length, num_heads, qk_head_dim).transpose(0, 2, 1, 3)
    q_pass, q_rot = np.split(q_states, [qk_nope_head_dim], axis=-1)

    compressed_kv = linear_numpy(
        hidden_states,
        state[f"{prefix}.kv_a_proj_with_mqa.weight"],
        _state_get_optional(state, f"{prefix}.kv_a_proj_with_mqa.bias"),
    )
    k_pass, k_rot = np.split(compressed_kv, [config.kv_lora_rank], axis=-1)

    k_pass = rms_norm_numpy(k_pass, state[f"{prefix}.kv_a_layernorm.weight"], eps=1e-6)
    k_pass = linear_numpy(k_pass, state[f"{prefix}.kv_b_proj.weight"])
    k_pass = k_pass.reshape(batch_size, seq_length, num_heads, qk_nope_head_dim + config.v_head_dim)
    k_pass = k_pass.transpose(0, 2, 1, 3)
    k_pass, value_states = np.split(k_pass, [qk_nope_head_dim], axis=-1)

    k_rot = k_rot.reshape(batch_size, 1, seq_length, qk_rope_head_dim)
    cos, sin = position_embeddings
    if config.rope_interleave:
        q_rot, k_rot = apply_rotary_interleave_numpy(q_rot, k_rot, cos, sin)
    else:
        q_rot, k_rot = apply_rotary_numpy(q_rot, k_rot, cos, sin)

    k_rot = np.broadcast_to(k_rot, (*k_pass.shape[:-1], qk_rope_head_dim))
    query_states = np.concatenate((q_pass, q_rot), axis=-1)
    key_states = np.concatenate((k_pass, k_rot), axis=-1)

    scaling = qk_head_dim ** (-0.5)
    attn_output, attn_weights = eager_attention_numpy(
        query_states,
        key_states,
        value_states,
        attention_mask,
        scaling=scaling,
    )
    attn_output = attn_output.reshape(batch_size, seq_length, num_heads * config.v_head_dim)
    attn_output = linear_numpy(
        attn_output,
        state[f"{prefix}.o_proj.weight"],
        _state_get_optional(state, f"{prefix}.o_proj.bias"),
    )
    return attn_output, attn_weights if output_attentions else None, None


def decoder_layer_numpy(
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    layer_idx: int,
    config: DeepseekV3Config,
    attention_mask: Optional[np.ndarray],
    position_embeddings: Tuple[np.ndarray, np.ndarray],
    output_attentions: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Tuple[np.ndarray, np.ndarray]]]:
    prefix = f"model.layers.{layer_idx}"
    residual = hidden_states
    hidden_states = rms_norm_numpy(
        hidden_states,
        state[f"{prefix}.input_layernorm.weight"],
        eps=config.rms_norm_eps,
    )
    attn_output, attn_weights, present_key_value = attention_numpy(
        hidden_states,
        state,
        f"{prefix}.self_attn",
        config,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        output_attentions=output_attentions,
    )
    hidden_states = residual + attn_output

    residual = hidden_states
    hidden_states = rms_norm_numpy(
        hidden_states,
        state[f"{prefix}.post_attention_layernorm.weight"],
        eps=config.rms_norm_eps,
    )
    if layer_idx >= config.first_k_dense_replace:
        mlp_output = moe_numpy(hidden_states, state, f"{prefix}.mlp", config)
    else:
        mlp_output = mlp_numpy(hidden_states, state, f"{prefix}.mlp")

    hidden_states = residual + mlp_output
    return hidden_states, attn_weights, present_key_value


def model_numpy(
    input_ids: np.ndarray,
    state: NumpyStateDict,
    config: DeepseekV3Config,
    attention_mask: Optional[np.ndarray] = None,
    position_ids: Optional[np.ndarray] = None,
    output_hidden_states: bool = False,
    output_attentions: bool = False,
) -> Dict[str, Any]:
    validate_config(config)
    input_ids = np.asarray(input_ids, dtype=np.int64)
    if attention_mask is not None:
        attention_mask = np.asarray(attention_mask)

    inputs_embeds = embedding_numpy(input_ids, state["model.embed_tokens.weight"])
    batch_size, seq_length = inputs_embeds.shape[:2]
    if position_ids is None:
        position_ids = np.broadcast_to(np.arange(seq_length, dtype=np.int64)[None, :], (batch_size, seq_length))
    else:
        position_ids = np.asarray(position_ids, dtype=np.int64)

    causal_mask = causal_mask_numpy(inputs_embeds, attention_mask, past_key_values_length=0)
    position_embeddings = rotary_embedding_numpy(config, position_ids, dtype=inputs_embeds.dtype)

    hidden_states = inputs_embeds
    all_hidden_states: Optional[List[np.ndarray]] = [] if output_hidden_states else None
    all_attentions: Optional[List[np.ndarray]] = [] if output_attentions else None

    for layer_idx in range(config.num_hidden_layers):
        if output_hidden_states:
            all_hidden_states.append(hidden_states.copy())

        hidden_states, attn_weights, _ = decoder_layer_numpy(
            hidden_states,
            state,
            layer_idx,
            config,
            attention_mask=causal_mask,
            position_embeddings=position_embeddings,
            output_attentions=output_attentions,
        )
        if output_attentions:
            all_attentions.append(attn_weights)

    hidden_states = rms_norm_numpy(hidden_states, state["model.norm.weight"], eps=config.rms_norm_eps)
    if output_hidden_states:
        all_hidden_states.append(hidden_states.copy())

    return {
        "last_hidden_state": hidden_states,
        "past_key_values": None,
        "hidden_states": all_hidden_states,
        "attentions": all_attentions,
    }


def causal_lm_numpy(
    input_ids: np.ndarray,
    state: NumpyStateDict,
    config: DeepseekV3Config,
    attention_mask: Optional[np.ndarray] = None,
    position_ids: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    logits_to_keep: int = 0,
    output_hidden_states: bool = False,
    output_attentions: bool = False,
) -> Dict[str, Any]:
    model_outputs = model_numpy(
        input_ids=input_ids,
        state=state,
        config=config,
        attention_mask=attention_mask,
        position_ids=position_ids,
        output_hidden_states=output_hidden_states,
        output_attentions=output_attentions,
    )
    hidden_states = model_outputs["last_hidden_state"]
    if logits_to_keep and logits_to_keep > 0:
        hidden_for_logits = hidden_states[:, -logits_to_keep:, :]
    else:
        hidden_for_logits = hidden_states
    logits = linear_numpy(hidden_for_logits, state["lm_head.weight"])

    loss = None
    if labels is not None:
        if logits_to_keep and logits_to_keep > 0:
            raise ValueError("Training loss with logits_to_keep is not supported in the NumPy oracle.")
        loss = causal_lm_loss_numpy(logits, np.asarray(labels, dtype=np.int64))

    return {
        "loss": loss,
        "logits": logits,
        "last_hidden_state": hidden_states,
        "past_key_values": model_outputs["past_key_values"],
        "hidden_states": model_outputs["hidden_states"],
        "attentions": model_outputs["attentions"],
    }


def router_fingerprint_numpy(
    input_ids: np.ndarray,
    state: NumpyStateDict,
    config: DeepseekV3Config,
    attention_mask: Optional[np.ndarray] = None,
    position_ids: Optional[np.ndarray] = None,
) -> Tuple[Tuple[int, ...], ...]:
    """Return routed expert choices for MoE layers, used to detect finite-diff discontinuities."""

    validate_config(config)
    input_ids = np.asarray(input_ids, dtype=np.int64)
    inputs_embeds = embedding_numpy(input_ids, state["model.embed_tokens.weight"])
    batch_size, seq_length = inputs_embeds.shape[:2]
    if position_ids is None:
        position_ids = np.broadcast_to(np.arange(seq_length, dtype=np.int64)[None, :], (batch_size, seq_length))
    if attention_mask is not None:
        attention_mask = np.asarray(attention_mask)

    causal_mask = causal_mask_numpy(inputs_embeds, attention_mask, past_key_values_length=0)
    position_embeddings = rotary_embedding_numpy(config, position_ids, dtype=inputs_embeds.dtype)
    hidden_states = inputs_embeds
    fingerprints: List[Tuple[int, ...]] = []

    for layer_idx in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}"
        residual = hidden_states
        normed = rms_norm_numpy(hidden_states, state[f"{prefix}.input_layernorm.weight"], eps=config.rms_norm_eps)
        attn_output, _, _ = attention_numpy(
            normed,
            state,
            f"{prefix}.self_attn",
            config,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask,
            output_attentions=False,
        )
        hidden_states = residual + attn_output

        residual = hidden_states
        normed = rms_norm_numpy(hidden_states, state[f"{prefix}.post_attention_layernorm.weight"], eps=config.rms_norm_eps)
        if layer_idx >= config.first_k_dense_replace:
            router_logits = topk_router_numpy(normed, state, f"{prefix}.mlp.gate", config)
            topk_indices, _ = moe_route_tokens_numpy(router_logits, state, f"{prefix}.mlp.gate", config)
            canonical_topk_indices = np.sort(topk_indices, axis=-1)
            fingerprints.append(tuple(canonical_topk_indices.reshape(-1).tolist()))
            mlp_output = moe_numpy(normed, state, f"{prefix}.mlp", config)
        else:
            mlp_output = mlp_numpy(normed, state, f"{prefix}.mlp")
        hidden_states = residual + mlp_output

    return tuple(fingerprints)


__all__ = [
    "NumpyStateDict",
    "as_numpy_array",
    "torch_state_dict_to_numpy",
    "clone_numpy_state",
    "silu_numpy",
    "linear_numpy",
    "embedding_numpy",
    "rms_norm_numpy",
    "rotary_embedding_numpy",
    "apply_rotary_numpy",
    "apply_rotary_interleave_numpy",
    "causal_mask_numpy",
    "softmax_numpy",
    "causal_lm_loss_numpy",
    "mlp_numpy",
    "topk_router_numpy",
    "moe_route_tokens_numpy",
    "naive_moe_numpy",
    "moe_numpy",
    "attention_numpy",
    "decoder_layer_numpy",
    "model_numpy",
    "causal_lm_numpy",
    "router_fingerprint_numpy",
]
