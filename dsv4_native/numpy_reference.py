from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import DeepseekV4Config, validate_config


NumpyStateDict = Dict[str, np.ndarray]


def as_numpy_array(value: Any, dtype=np.float64) -> np.ndarray:
    """Convert a tensor-like object to a NumPy array."""

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def torch_state_dict_to_numpy(state_dict: Dict[str, Any], dtype=np.float64) -> NumpyStateDict:
    """Convert a PyTorch state_dict to NumPy arrays."""

    arrays: NumpyStateDict = {}
    for name, value in state_dict.items():
        if hasattr(value, "dtype") and str(value.dtype).endswith("int64"):
            arrays[name] = as_numpy_array(value, dtype=np.int64).copy()
        else:
            arrays[name] = as_numpy_array(value, dtype=dtype).copy()
    return arrays


def clone_numpy_state(state: NumpyStateDict) -> NumpyStateDict:
    return {name: value.copy() for name, value in state.items()}


def _torch_float_dtype(x: np.ndarray) -> np.dtype:
    return np.dtype(np.float32 if x.dtype == np.float32 else np.float64)


def sigmoid_numpy(x: np.ndarray) -> np.ndarray:
    work = x.astype(_torch_float_dtype(x), copy=False)
    return 1.0 / (1.0 + np.exp(-work))


def silu_numpy(x: np.ndarray) -> np.ndarray:
    return x * sigmoid_numpy(x)


def sqrtsoftplus_numpy(x: np.ndarray) -> np.ndarray:
    work = x.astype(_torch_float_dtype(x), copy=False)
    zero = np.array(0.0, dtype=work.dtype)
    return np.sqrt(np.logaddexp(zero, work))


def router_activation_numpy(x: np.ndarray, name: str) -> np.ndarray:
    if name == "sqrtsoftplus":
        return sqrtsoftplus_numpy(x)
    if name == "softmax":
        return softmax_numpy(x, axis=-1)
    if name == "sigmoid":
        return sigmoid_numpy(x)
    raise ValueError(f"unsupported V4 router scoring_func: {name}")


def linear_numpy(x: np.ndarray, weight: np.ndarray, bias: Optional[np.ndarray] = None) -> np.ndarray:
    compute_dtype = _torch_float_dtype(x) if np.issubdtype(x.dtype, np.floating) else _torch_float_dtype(weight)
    x_work = x.astype(compute_dtype, copy=False)
    weight_work = weight.astype(compute_dtype, copy=False)
    out = np.matmul(x_work, np.swapaxes(weight_work, -1, -2))
    if bias is not None:
        out = out + bias.astype(compute_dtype, copy=False)
    return out


def embedding_numpy(input_ids: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return weight[input_ids]


def rms_norm_numpy(hidden_states: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    input_dtype = _torch_float_dtype(hidden_states)
    hidden_states_fp32 = hidden_states.astype(np.float32, copy=False)
    variance = np.mean(np.square(hidden_states_fp32), axis=-1, keepdims=True)
    normalized = hidden_states_fp32 * (1.0 / np.sqrt(variance + eps))
    return normalized.astype(input_dtype, copy=False) * weight.astype(input_dtype, copy=False)


def unweighted_rms_norm_numpy(hidden_states: np.ndarray, eps: float) -> np.ndarray:
    input_dtype = _torch_float_dtype(hidden_states)
    hidden_states_fp32 = hidden_states.astype(np.float32, copy=False)
    variance = np.mean(np.square(hidden_states_fp32), axis=-1, keepdims=True)
    normalized = hidden_states_fp32 * (1.0 / np.sqrt(variance + eps))
    return normalized.astype(input_dtype, copy=False)


def rotate_half_interleaved_numpy(x: np.ndarray) -> np.ndarray:
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    return np.stack((-x_odd, x_even), axis=-1).reshape(*x.shape[:-1], x.shape[-1])


def rotary_embedding_numpy(
    config: DeepseekV4Config,
    position_ids: np.ndarray,
    layer_type: str,
    dtype=np.float64,
) -> Tuple[np.ndarray, np.ndarray]:
    rope_parameters = config.rope_parameters[layer_type]
    rope_type = rope_parameters.get("rope_type", "default")
    if rope_type != "default":
        raise NotImplementedError("NumPy oracle currently implements default RoPE only.")

    base = rope_parameters.get("rope_theta", 10000.0)
    partial_rotary_factor = rope_parameters.get("partial_rotary_factor", config.partial_rotary_factor)
    dim = int(config.head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    freqs = position_ids.astype(np.float32)[..., None] * inv_freq[None, None, :]
    return np.cos(freqs).astype(dtype), np.sin(freqs).astype(dtype)


def apply_rotary_pos_emb_numpy(
    x: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    unsqueeze_dim: int = 1,
) -> np.ndarray:
    cos = np.expand_dims(np.repeat(cos, 2, axis=-1), axis=unsqueeze_dim)
    sin = np.expand_dims(np.repeat(sin, 2, axis=-1), axis=unsqueeze_dim)
    rope_dim = cos.shape[-1]
    nope = x[..., :-rope_dim] if rope_dim < x.shape[-1] else x[..., :0]
    rope = x[..., -rope_dim:]
    compute_dtype = _torch_float_dtype(x)
    rotated = (
        rope.astype(compute_dtype, copy=False) * cos.astype(compute_dtype, copy=False)
        + rotate_half_interleaved_numpy(rope).astype(compute_dtype, copy=False) * sin.astype(compute_dtype, copy=False)
    )
    return np.concatenate((nope, rotated.astype(x.dtype, copy=False)), axis=-1)


def create_sliding_window_causal_mask_numpy(
    inputs_embeds: np.ndarray,
    attention_mask: Optional[np.ndarray],
    position_ids: np.ndarray,
    sliding_window: int,
) -> np.ndarray:
    batch_size, seq_len = inputs_embeds.shape[:2]
    min_value = -np.finfo(inputs_embeds.dtype).max
    query_pos = position_ids[:, :, None]
    key_pos = np.arange(seq_len, dtype=np.int64)[None, None, :]
    future = key_pos > query_pos
    too_old = key_pos < (query_pos - sliding_window + 1)
    mask = np.zeros((batch_size, 1, seq_len, seq_len), dtype=inputs_embeds.dtype)
    mask = np.where((future | too_old)[:, None, :, :], min_value, mask)
    if attention_mask is not None:
        padding_mask = attention_mask[:, None, None, :].astype(bool)
        mask = np.where(padding_mask, mask, min_value)
    return mask


def softmax_numpy(x: np.ndarray, axis: int = -1, dtype: Optional[np.dtype] = None) -> np.ndarray:
    compute_dtype = np.dtype(dtype) if dtype is not None else _torch_float_dtype(x)
    work = x.astype(compute_dtype, copy=False)
    work = work - np.max(work, axis=axis, keepdims=True)
    exp = np.exp(work)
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


def grouped_linear_numpy(
    x: np.ndarray,
    weight: np.ndarray,
    n_groups: int,
    bias: Optional[np.ndarray] = None,
) -> np.ndarray:
    compute_dtype = _torch_float_dtype(x)
    input_shape = x.shape[:-2]
    hidden_dim = x.shape[-1]
    w = weight.astype(compute_dtype, copy=False).reshape(n_groups, -1, hidden_dim).transpose(0, 2, 1)
    flat = x.astype(compute_dtype, copy=False).reshape(-1, n_groups, hidden_dim).transpose(1, 0, 2)
    y = np.matmul(flat, w).transpose(1, 0, 2).reshape(*input_shape, n_groups, -1)
    if bias is not None:
        y = y + bias.astype(compute_dtype, copy=False).reshape(n_groups, -1)
    return y


def _compress_hca_numpy(
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
) -> np.ndarray:
    batch = hidden_states.shape[0]
    compress_rate = config.compress_rates["heavily_compressed_attention"]
    kv = linear_numpy(hidden_states, state[f"{prefix}.kv_proj.weight"])
    gate = linear_numpy(hidden_states, state[f"{prefix}.gate_proj.weight"])
    usable = (kv.shape[1] // compress_rate) * compress_rate
    chunk_kv = kv[:, :usable]
    chunk_gate = gate[:, :usable]
    if chunk_kv.shape[1] == 0:
        return chunk_kv.reshape(batch, 0, config.head_dim)

    n_windows = chunk_kv.shape[1] // compress_rate
    chunk_kv = chunk_kv.reshape(batch, n_windows, compress_rate, -1)
    position_bias = state[f"{prefix}.position_bias"].astype(chunk_gate.dtype, copy=False)
    chunk_gate = chunk_gate.reshape(batch, n_windows, compress_rate, -1) + position_bias
    compressed = (chunk_kv * softmax_numpy(chunk_gate, axis=2, dtype=np.float32).astype(chunk_kv.dtype)).sum(axis=2)
    compressed = rms_norm_numpy(compressed, state[f"{prefix}.kv_norm.weight"], eps=config.rms_norm_eps)
    positions = np.broadcast_to(
        (np.arange(n_windows, dtype=np.int64) * compress_rate)[None, :],
        (batch, n_windows),
    )
    cos, sin = rotary_embedding_numpy(config, position_ids=positions, layer_type="compress", dtype=compressed.dtype)
    return apply_rotary_pos_emb_numpy(compressed[:, None], cos, sin).squeeze(1)


def hca_compressor_numpy(
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
    position_ids: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    compressed = _compress_hca_numpy(hidden_states, state, prefix, config)
    compressed_kv = compressed[:, None]
    compressed_len = compressed_kv.shape[2]
    seq_len = position_ids.shape[1]
    if seq_len == 1 or compressed_len == 0:
        return compressed_kv, None

    entry_indices = np.arange(compressed_len, dtype=np.int64)
    causal_threshold = (position_ids + 1) // config.compress_rates["heavily_compressed_attention"]
    block_bias = np.zeros((hidden_states.shape[0], 1, seq_len, compressed_len), dtype=hidden_states.dtype)
    block_bias = np.where(
        entry_indices[None, None, None, :] >= causal_threshold[:, None, :, None],
        -np.inf,
        block_bias,
    )
    return compressed_kv, block_bias


def _compress_csa_numpy(
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
) -> np.ndarray:
    batch = hidden_states.shape[0]
    compress_rate = config.compress_rates["compressed_sparse_attention"]
    head_dim = state[f"{prefix}.position_bias"].shape[-1] // 2
    kv = linear_numpy(hidden_states, state[f"{prefix}.kv_proj.weight"])
    gate = linear_numpy(hidden_states, state[f"{prefix}.gate_proj.weight"])
    usable = (kv.shape[1] // compress_rate) * compress_rate
    chunk_kv = kv[:, :usable]
    chunk_gate = gate[:, :usable]
    if chunk_kv.shape[1] == 0:
        return chunk_kv.reshape(batch, 0, head_dim)

    n_windows = chunk_kv.shape[1] // compress_rate
    chunk_kv = chunk_kv.reshape(batch, n_windows, compress_rate, -1)
    position_bias = state[f"{prefix}.position_bias"].astype(chunk_gate.dtype, copy=False)
    chunk_gate = chunk_gate.reshape(batch, n_windows, compress_rate, -1) + position_bias
    new_kv = np.zeros((batch, n_windows, 2 * compress_rate, head_dim), dtype=chunk_kv.dtype)
    new_gate = np.full((batch, n_windows, 2 * compress_rate, head_dim), -np.inf, dtype=chunk_gate.dtype)
    new_kv[:, :, compress_rate:] = chunk_kv[..., head_dim:]
    new_gate[:, :, compress_rate:] = chunk_gate[..., head_dim:]
    if n_windows > 1:
        new_kv[:, 1:, :compress_rate] = chunk_kv[:, :-1, :, :head_dim]
        new_gate[:, 1:, :compress_rate] = chunk_gate[:, :-1, :, :head_dim]
    compressed = (new_kv * softmax_numpy(new_gate, axis=2, dtype=np.float32).astype(new_kv.dtype)).sum(axis=2)
    compressed = rms_norm_numpy(compressed, state[f"{prefix}.kv_norm.weight"], eps=config.rms_norm_eps)
    positions = np.broadcast_to(
        (np.arange(n_windows, dtype=np.int64) * compress_rate)[None, :],
        (batch, n_windows),
    )
    cos, sin = rotary_embedding_numpy(config, position_ids=positions, layer_type="compress", dtype=compressed.dtype)
    return apply_rotary_pos_emb_numpy(compressed[:, None], cos, sin).squeeze(1)


def indexer_scorer_numpy(
    q: np.ndarray,
    compressed_kv: np.ndarray,
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
) -> np.ndarray:
    scores = np.matmul(q.astype(np.float32, copy=False), compressed_kv.astype(np.float32, copy=False).transpose(0, 2, 1)[:, None])
    scores = np.maximum(scores, 0.0) * (config.index_head_dim**-0.5)
    weights = linear_numpy(hidden_states, state[f"{prefix}.weights_proj.weight"]).astype(np.float32, copy=False)
    weights = weights * (config.index_n_heads**-0.5)
    return (scores * weights[..., None]).sum(axis=2)


def indexer_numpy(
    hidden_states: np.ndarray,
    q_residual: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
    position_ids: np.ndarray,
) -> np.ndarray:
    batch, seq_len = hidden_states.shape[:2]
    compressed_kv = _compress_csa_numpy(hidden_states, state, prefix, config)
    compressed_len = compressed_kv.shape[1]
    if compressed_len == 0:
        return np.empty((batch, seq_len, 0), dtype=np.int64)

    cos_q, sin_q = rotary_embedding_numpy(config, position_ids=position_ids, layer_type="compress", dtype=hidden_states.dtype)
    q = linear_numpy(q_residual, state[f"{prefix}.q_b_proj.weight"])
    q = q.reshape(batch, seq_len, config.index_n_heads, config.index_head_dim).transpose(0, 2, 1, 3)
    q = apply_rotary_pos_emb_numpy(q, cos_q, sin_q).transpose(0, 2, 1, 3)
    index_scores = indexer_scorer_numpy(
        q,
        compressed_kv,
        hidden_states,
        state,
        f"{prefix}.scorer",
        config,
    )
    top_k = min(config.index_topk, compressed_len)
    if top_k == 0:
        return np.empty((batch, seq_len, 0), dtype=np.int64)

    causal_threshold = (position_ids + 1) // config.compress_rates["compressed_sparse_attention"]
    entry_indices = np.arange(compressed_len, dtype=np.int64)
    future_mask = entry_indices[None, None, :] >= causal_threshold[..., None]
    index_scores = np.where(future_mask, -np.inf, index_scores)
    top_k_indices = np.argsort(-index_scores, axis=-1, kind="stable")[..., :top_k].astype(np.int64)
    invalid = top_k_indices >= causal_threshold[..., None]
    return np.where(invalid, -1, top_k_indices)


def csa_compressor_numpy(
    hidden_states: np.ndarray,
    q_residual: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
    position_ids: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    batch, seq_len = hidden_states.shape[:2]
    compressed = _compress_csa_numpy(hidden_states, state, prefix, config)
    compressed_kv = compressed[:, None]
    compressed_len = compressed_kv.shape[2]
    if compressed_len == 0:
        return compressed_kv, None

    top_k_indices = indexer_numpy(
        hidden_states,
        q_residual,
        state,
        f"{prefix}.indexer",
        config,
        position_ids,
    )
    valid = top_k_indices >= 0
    safe_indices = np.where(valid, top_k_indices, compressed_len)
    block_bias = np.full((batch, 1, seq_len, compressed_len + 1), -np.inf, dtype=hidden_states.dtype)
    for b in range(batch):
        for s in range(seq_len):
            block_bias[b, 0, s, safe_indices[b, s]] = 0.0
    return compressed_kv, block_bias[..., :compressed_len]


def repeat_kv_numpy(hidden_states: np.ndarray, n_rep: int) -> np.ndarray:
    if n_rep == 1:
        return hidden_states
    batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = np.broadcast_to(
        hidden_states[:, :, None, :, :],
        (batch, num_key_value_heads, n_rep, seq_len, head_dim),
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, seq_len, head_dim)


def eager_attention_numpy(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    attention_mask: Optional[np.ndarray],
    scaling: float,
    sinks: np.ndarray,
    num_key_value_groups: int,
) -> Tuple[np.ndarray, np.ndarray]:
    key_states = repeat_kv_numpy(key, num_key_value_groups)
    value_states = repeat_kv_numpy(value, num_key_value_groups)
    attn_weights = np.matmul(query, np.swapaxes(key_states, -1, -2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    sink_logits = np.broadcast_to(
        sinks.astype(query.dtype, copy=False).reshape(1, -1, 1, 1),
        (query.shape[0], query.shape[1], query.shape[-2], 1),
    )
    combined_logits = np.concatenate((attn_weights, sink_logits), axis=-1)
    combined_logits = combined_logits - np.max(combined_logits, axis=-1, keepdims=True)
    probs = softmax_numpy(combined_logits, axis=-1, dtype=combined_logits.dtype)
    scores = probs[..., :-1]
    attn_output = np.matmul(scores, value_states).transpose(0, 2, 1, 3)
    return attn_output, scores


def attention_numpy(
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
    layer_idx: int,
    position_embeddings: Dict[str, Tuple[np.ndarray, np.ndarray]],
    position_ids: np.ndarray,
    attention_mask: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    batch_size, seq_length = hidden_states.shape[:2]
    num_heads = config.num_attention_heads
    layer_type = config.layer_types[layer_idx]
    rope_layer_type = "main" if layer_type == "sliding_attention" else "compress"
    cos, sin = position_embeddings[rope_layer_type]

    q_residual = linear_numpy(hidden_states, state[f"{prefix}.q_a_proj.weight"])
    q_residual = rms_norm_numpy(q_residual, state[f"{prefix}.q_a_norm.weight"], eps=config.rms_norm_eps)
    q = linear_numpy(q_residual, state[f"{prefix}.q_b_proj.weight"])
    q = q.reshape(batch_size, seq_length, num_heads, config.head_dim).transpose(0, 2, 1, 3)
    q = unweighted_rms_norm_numpy(q, eps=config.rms_norm_eps)
    q = apply_rotary_pos_emb_numpy(q, cos, sin)

    kv = linear_numpy(hidden_states, state[f"{prefix}.kv_proj.weight"])
    kv = rms_norm_numpy(kv, state[f"{prefix}.kv_norm.weight"], eps=config.rms_norm_eps)
    kv = kv.reshape(batch_size, seq_length, 1, config.head_dim).transpose(0, 2, 1, 3)
    kv = apply_rotary_pos_emb_numpy(kv, cos, sin)

    block_bias = None
    if layer_type == "heavily_compressed_attention":
        compressed_kv, block_bias = hca_compressor_numpy(
            hidden_states,
            state,
            f"{prefix}.compressor",
            config,
            position_ids,
        )
        kv = np.concatenate((kv, compressed_kv), axis=2)
    elif layer_type == "compressed_sparse_attention":
        compressed_kv, block_bias = csa_compressor_numpy(
            hidden_states,
            q_residual,
            state,
            f"{prefix}.compressor",
            config,
            position_ids,
        )
        kv = np.concatenate((kv, compressed_kv), axis=2)

    if attention_mask is not None and kv.shape[2] > attention_mask.shape[-1]:
        if block_bias is not None:
            attention_mask = np.concatenate((attention_mask, block_bias.astype(attention_mask.dtype)), axis=-1)
        else:
            pad_width = kv.shape[2] - attention_mask.shape[-1]
            attention_mask = np.pad(attention_mask, ((0, 0), (0, 0), (0, 0), (0, pad_width)), constant_values=0.0)

    attn_output, attn_weights = eager_attention_numpy(
        q,
        kv,
        kv,
        attention_mask,
        scaling=config.head_dim**-0.5,
        sinks=state[f"{prefix}.sinks"],
        num_key_value_groups=config.num_attention_heads,
    )
    attn_output = apply_rotary_pos_emb_numpy(attn_output.transpose(0, 2, 1, 3), cos, -sin).transpose(0, 2, 1, 3)
    grouped = attn_output.reshape(batch_size, seq_length, config.o_groups, -1)
    grouped = grouped_linear_numpy(
        grouped,
        state[f"{prefix}.o_a_proj.weight"],
        n_groups=config.o_groups,
        bias=_state_get_optional(state, f"{prefix}.o_a_proj.bias"),
    ).reshape(batch_size, seq_length, -1)
    output = linear_numpy(grouped, state[f"{prefix}.o_b_proj.weight"])
    return output, attn_weights


def hyper_connection_numpy(
    hidden_streams: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    hc = config.hc_mult
    flat = unweighted_rms_norm_numpy(hidden_streams.reshape(*hidden_streams.shape[:2], -1), eps=config.rms_norm_eps)
    mixes = linear_numpy(flat, state[f"{prefix}.fn"])
    pre_w, post_w, comb_w = np.split(mixes, [hc, 2 * hc], axis=-1)
    base = state[f"{prefix}.base"].astype(mixes.dtype, copy=False)
    scale = state[f"{prefix}.scale"].astype(mixes.dtype, copy=False)
    pre_b, post_b, comb_b = np.split(base, [hc, 2 * hc], axis=0)
    pre_scale, post_scale, comb_scale = scale
    pre = sigmoid_numpy(pre_w * pre_scale + pre_b) + config.hc_eps
    post = 2.0 * sigmoid_numpy(post_w * post_scale + post_b)
    comb_logits = comb_w.reshape(*comb_w.shape[:-1], hc, hc) * comb_scale + comb_b.reshape(hc, hc)
    comb = softmax_numpy(comb_logits, axis=-1, dtype=comb_logits.dtype) + config.hc_eps
    comb = comb / (comb.sum(axis=-2, keepdims=True) + config.hc_eps)
    for _ in range(config.hc_sinkhorn_iters - 1):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + config.hc_eps)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + config.hc_eps)
    collapsed = (pre[..., None] * hidden_streams).sum(axis=2)
    return post, comb, collapsed


def hyper_head_numpy(
    hidden_streams: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
) -> np.ndarray:
    flat = unweighted_rms_norm_numpy(hidden_streams.reshape(*hidden_streams.shape[:2], -1), eps=config.rms_norm_eps)
    mixes = linear_numpy(flat, state[f"{prefix}.hc_fn"])
    hc_scale = state[f"{prefix}.hc_scale"].astype(mixes.dtype, copy=False)
    hc_base = state[f"{prefix}.hc_base"].astype(mixes.dtype, copy=False)
    pre = sigmoid_numpy(mixes * hc_scale + hc_base) + config.hc_eps
    return (pre[..., None] * hidden_streams).sum(axis=2)


def mlp_numpy(
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
) -> np.ndarray:
    gate = np.minimum(linear_numpy(hidden_states, state[f"{prefix}.gate_proj.weight"]), config.swiglu_limit)
    up = np.clip(linear_numpy(hidden_states, state[f"{prefix}.up_proj.weight"]), -config.swiglu_limit, config.swiglu_limit)
    return linear_numpy(silu_numpy(gate) * up, state[f"{prefix}.down_proj.weight"])


def _topk_indices(x: np.ndarray, k: int, axis: int = -1) -> np.ndarray:
    return np.argsort(-x, axis=axis, kind="stable")[..., :k]


def topk_router_numpy(
    hidden_states: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    hidden_flat = hidden_states.reshape(-1, config.hidden_size).astype(_torch_float_dtype(hidden_states), copy=False)
    logits = linear_numpy(hidden_flat, state[f"{prefix}.weight"])
    scores = router_activation_numpy(logits, config.scoring_func)
    choice_scores = scores + state[f"{prefix}.e_score_correction_bias"].astype(scores.dtype, copy=False)
    indices = _topk_indices(choice_scores, config.num_experts_per_tok, axis=-1).astype(np.int64)
    weights = np.take_along_axis(scores, indices, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    return logits, weights * config.routed_scaling_factor, indices


def hash_router_numpy(
    hidden_states: np.ndarray,
    input_ids: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    hidden_flat = hidden_states.reshape(-1, config.hidden_size).astype(_torch_float_dtype(hidden_states), copy=False)
    logits = linear_numpy(hidden_flat, state[f"{prefix}.weight"])
    scores = router_activation_numpy(logits, config.scoring_func)
    indices = state[f"{prefix}.tid2eid"][input_ids.reshape(-1)].astype(np.int64)
    weights = np.take_along_axis(scores, indices, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    return logits, weights * config.routed_scaling_factor, indices


def experts_numpy(
    hidden_states_flat: np.ndarray,
    topk_indices: np.ndarray,
    topk_weights: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
) -> np.ndarray:
    final_hidden_states = np.zeros_like(hidden_states_flat)
    gate_up_proj = state[f"{prefix}.gate_up_proj"]
    down_proj = state[f"{prefix}.down_proj"]

    for expert_idx in range(config.n_routed_experts):
        for topk_pos in range(topk_indices.shape[1]):
            token_idx = np.where(topk_indices[:, topk_pos] == expert_idx)[0]
            if token_idx.size == 0:
                continue
            current_state = hidden_states_flat[token_idx]
            gate_up = linear_numpy(current_state, gate_up_proj[expert_idx])
            gate, up = np.split(gate_up, 2, axis=-1)
            current_hidden_states = silu_numpy(np.minimum(gate, config.swiglu_limit)) * np.clip(
                up,
                -config.swiglu_limit,
                config.swiglu_limit,
            )
            current_hidden_states = linear_numpy(current_hidden_states, down_proj[expert_idx])
            current_hidden_states = current_hidden_states * topk_weights[token_idx, topk_pos, None]
            np.add.at(final_hidden_states, token_idx, current_hidden_states)

    return final_hidden_states


def sparse_moe_numpy(
    hidden_states: np.ndarray,
    input_ids: np.ndarray,
    state: NumpyStateDict,
    prefix: str,
    config: DeepseekV4Config,
    layer_idx: int,
) -> np.ndarray:
    orig_shape = hidden_states.shape
    is_hash = config.mlp_layer_types[layer_idx] == "hash_moe"
    if is_hash:
        _, topk_weights, topk_indices = hash_router_numpy(hidden_states, input_ids, state, f"{prefix}.gate", config)
    else:
        _, topk_weights, topk_indices = topk_router_numpy(hidden_states, state, f"{prefix}.gate", config)
    hidden_states_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    routed = experts_numpy(
        hidden_states_flat,
        topk_indices,
        topk_weights,
        state,
        f"{prefix}.experts",
        config,
    ).reshape(orig_shape)
    shared = mlp_numpy(hidden_states, state, f"{prefix}.shared_experts", config)
    return routed + shared


def decoder_layer_numpy(
    hidden_states: np.ndarray,
    input_ids: np.ndarray,
    state: NumpyStateDict,
    layer_idx: int,
    config: DeepseekV4Config,
    attention_mask: Optional[np.ndarray],
    position_embeddings: Dict[str, Tuple[np.ndarray, np.ndarray]],
    position_ids: np.ndarray,
) -> np.ndarray:
    prefix = f"model.layers.{layer_idx}"
    post, comb, collapsed = hyper_connection_numpy(hidden_states, state, f"{prefix}.attn_hc", config)
    attn_input = rms_norm_numpy(collapsed, state[f"{prefix}.input_layernorm.weight"], eps=config.rms_norm_eps)
    attn_output, _ = attention_numpy(
        attn_input,
        state,
        f"{prefix}.self_attn",
        config,
        layer_idx=layer_idx,
        position_embeddings=position_embeddings,
        position_ids=position_ids,
        attention_mask=attention_mask,
    )
    hidden_states = post[..., None] * attn_output[:, :, None, :] + np.matmul(
        comb.transpose(0, 1, 3, 2),
        hidden_states,
    )

    post, comb, collapsed = hyper_connection_numpy(hidden_states, state, f"{prefix}.ffn_hc", config)
    mlp_input = rms_norm_numpy(collapsed, state[f"{prefix}.post_attention_layernorm.weight"], eps=config.rms_norm_eps)
    mlp_output = sparse_moe_numpy(mlp_input, input_ids, state, f"{prefix}.mlp", config, layer_idx=layer_idx)
    return post[..., None] * mlp_output[:, :, None, :] + np.matmul(
        comb.transpose(0, 1, 3, 2),
        hidden_states,
    )


def model_numpy(
    input_ids: np.ndarray,
    state: NumpyStateDict,
    config: DeepseekV4Config,
    attention_mask: Optional[np.ndarray] = None,
    position_ids: Optional[np.ndarray] = None,
    output_hidden_states: bool = False,
    output_attentions: bool = False,
) -> Dict[str, Any]:
    validate_config(config)
    if output_attentions:
        raise NotImplementedError("NumPy V4 oracle does not return attention tensors yet.")

    input_ids = np.asarray(input_ids, dtype=np.int64)
    if attention_mask is not None:
        attention_mask = np.asarray(attention_mask)

    inputs_embeds = embedding_numpy(input_ids, state["model.embed_tokens.weight"]).astype(np.float32, copy=False)
    batch_size, seq_length = inputs_embeds.shape[:2]
    if position_ids is None:
        position_ids = np.broadcast_to(np.arange(seq_length, dtype=np.int64)[None, :], (batch_size, seq_length))
    else:
        position_ids = np.asarray(position_ids, dtype=np.int64)

    causal_mask = create_sliding_window_causal_mask_numpy(
        inputs_embeds,
        attention_mask,
        position_ids,
        sliding_window=config.sliding_window,
    )
    position_embeddings = {
        "main": rotary_embedding_numpy(config, position_ids=position_ids, layer_type="main", dtype=inputs_embeds.dtype),
        "compress": rotary_embedding_numpy(
            config,
            position_ids=position_ids,
            layer_type="compress",
            dtype=inputs_embeds.dtype,
        ),
    }

    hidden_states = np.broadcast_to(
        inputs_embeds[:, :, None, :],
        (batch_size, seq_length, config.hc_mult, config.hidden_size),
    ).copy()
    all_hidden_states: Optional[List[np.ndarray]] = [] if output_hidden_states else None

    for layer_idx in range(config.num_hidden_layers):
        if output_hidden_states:
            all_hidden_states.append(hyper_head_numpy(hidden_states, state, "model.hc_head", config).copy())
        hidden_states = decoder_layer_numpy(
            hidden_states,
            input_ids,
            state,
            layer_idx,
            config,
            attention_mask=causal_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
        )

    hidden_states = hyper_head_numpy(hidden_states, state, "model.hc_head", config)
    hidden_states = rms_norm_numpy(hidden_states, state["model.norm.weight"], eps=config.rms_norm_eps)
    if output_hidden_states:
        all_hidden_states.append(hidden_states.copy())

    return {
        "last_hidden_state": hidden_states,
        "past_key_values": None,
        "hidden_states": tuple(all_hidden_states) if output_hidden_states else None,
        "attentions": None,
    }


def causal_lm_numpy(
    input_ids: np.ndarray,
    state: NumpyStateDict,
    config: DeepseekV4Config,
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
    hidden_for_logits = hidden_states[:, -logits_to_keep:, :] if logits_to_keep and logits_to_keep > 0 else hidden_states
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
    config: DeepseekV4Config,
    attention_mask: Optional[np.ndarray] = None,
    position_ids: Optional[np.ndarray] = None,
) -> Tuple[Tuple[int, ...], ...]:
    """Return discrete MoE and CSA choices, used to detect finite-diff discontinuities."""

    validate_config(config)
    input_ids = np.asarray(input_ids, dtype=np.int64)
    inputs_embeds = embedding_numpy(input_ids, state["model.embed_tokens.weight"]).astype(np.float32, copy=False)
    batch_size, seq_length = inputs_embeds.shape[:2]
    if position_ids is None:
        position_ids = np.broadcast_to(np.arange(seq_length, dtype=np.int64)[None, :], (batch_size, seq_length))
    else:
        position_ids = np.asarray(position_ids, dtype=np.int64)
    if attention_mask is not None:
        attention_mask = np.asarray(attention_mask)

    causal_mask = create_sliding_window_causal_mask_numpy(
        inputs_embeds,
        attention_mask,
        position_ids,
        sliding_window=config.sliding_window,
    )
    position_embeddings = {
        "main": rotary_embedding_numpy(config, position_ids=position_ids, layer_type="main", dtype=inputs_embeds.dtype),
        "compress": rotary_embedding_numpy(
            config,
            position_ids=position_ids,
            layer_type="compress",
            dtype=inputs_embeds.dtype,
        ),
    }
    hidden_states = np.broadcast_to(
        inputs_embeds[:, :, None, :],
        (batch_size, seq_length, config.hc_mult, config.hidden_size),
    ).copy()
    fingerprints: List[Tuple[int, ...]] = []

    for layer_idx in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}"
        post, comb, collapsed = hyper_connection_numpy(hidden_states, state, f"{prefix}.attn_hc", config)
        attn_input = rms_norm_numpy(collapsed, state[f"{prefix}.input_layernorm.weight"], eps=config.rms_norm_eps)
        if config.layer_types[layer_idx] == "compressed_sparse_attention":
            attn_prefix = f"{prefix}.self_attn"
            q_residual = linear_numpy(attn_input, state[f"{attn_prefix}.q_a_proj.weight"])
            q_residual = rms_norm_numpy(q_residual, state[f"{attn_prefix}.q_a_norm.weight"], eps=config.rms_norm_eps)
            csa_indices = indexer_numpy(
                attn_input,
                q_residual,
                state,
                f"{attn_prefix}.compressor.indexer",
                config,
                position_ids,
            )
            fingerprints.append(tuple(np.sort(csa_indices, axis=-1).reshape(-1).tolist()))
        attn_output, _ = attention_numpy(
            attn_input,
            state,
            f"{prefix}.self_attn",
            config,
            layer_idx=layer_idx,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            attention_mask=causal_mask,
        )
        hidden_states = post[..., None] * attn_output[:, :, None, :] + np.matmul(
            comb.transpose(0, 1, 3, 2),
            hidden_states,
        )

        post, comb, collapsed = hyper_connection_numpy(hidden_states, state, f"{prefix}.ffn_hc", config)
        mlp_input = rms_norm_numpy(collapsed, state[f"{prefix}.post_attention_layernorm.weight"], eps=config.rms_norm_eps)
        if config.mlp_layer_types[layer_idx] == "hash_moe":
            _, _, topk_indices = hash_router_numpy(mlp_input, input_ids, state, f"{prefix}.mlp.gate", config)
        else:
            _, _, topk_indices = topk_router_numpy(mlp_input, state, f"{prefix}.mlp.gate", config)
        fingerprints.append(tuple(np.sort(topk_indices, axis=-1).reshape(-1).tolist()))
        mlp_output = sparse_moe_numpy(mlp_input, input_ids, state, f"{prefix}.mlp", config, layer_idx=layer_idx)
        hidden_states = post[..., None] * mlp_output[:, :, None, :] + np.matmul(
            comb.transpose(0, 1, 3, 2),
            hidden_states,
        )

    return tuple(fingerprints)


__all__ = [
    "NumpyStateDict",
    "as_numpy_array",
    "torch_state_dict_to_numpy",
    "clone_numpy_state",
    "sigmoid_numpy",
    "silu_numpy",
    "sqrtsoftplus_numpy",
    "linear_numpy",
    "embedding_numpy",
    "rms_norm_numpy",
    "unweighted_rms_norm_numpy",
    "rotary_embedding_numpy",
    "apply_rotary_pos_emb_numpy",
    "create_sliding_window_causal_mask_numpy",
    "softmax_numpy",
    "causal_lm_loss_numpy",
    "grouped_linear_numpy",
    "hca_compressor_numpy",
    "indexer_numpy",
    "csa_compressor_numpy",
    "eager_attention_numpy",
    "attention_numpy",
    "hyper_connection_numpy",
    "hyper_head_numpy",
    "mlp_numpy",
    "topk_router_numpy",
    "hash_router_numpy",
    "experts_numpy",
    "sparse_moe_numpy",
    "decoder_layer_numpy",
    "model_numpy",
    "causal_lm_numpy",
    "router_fingerprint_numpy",
]
