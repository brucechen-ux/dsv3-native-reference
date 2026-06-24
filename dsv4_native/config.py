from __future__ import annotations

from typing import Any

from .configuration_deepseek_v4 import (
    DEEPSEEK_V4_LAYER_TYPES,
    DEEPSEEK_V4_MLP_LAYER_TYPES,
    DeepseekV4Config,
)


DSV4Config = DeepseekV4Config


def _require(config: Any, name: str) -> Any:
    if not hasattr(config, name):
        raise AttributeError(f"DeepseekV4Config-compatible object is missing required field: {name}")
    return getattr(config, name)


def validate_config(config: Any) -> None:
    vocab_size = _require(config, "vocab_size")
    hidden_size = _require(config, "hidden_size")
    num_hidden_layers = _require(config, "num_hidden_layers")
    num_attention_heads = _require(config, "num_attention_heads")
    num_key_value_heads = _require(config, "num_key_value_heads")
    head_dim = _require(config, "head_dim")
    q_lora_rank = _require(config, "q_lora_rank")
    qk_rope_head_dim = _require(config, "qk_rope_head_dim")
    n_routed_experts = _require(config, "n_routed_experts")
    num_experts_per_tok = _require(config, "num_experts_per_tok")
    layer_types = _require(config, "layer_types")
    mlp_layer_types = _require(config, "mlp_layer_types")
    compress_rates = _require(config, "compress_rates")
    rope_parameters = _require(config, "rope_parameters")
    hc_mult = _require(config, "hc_mult")
    o_groups = _require(config, "o_groups")
    o_lora_rank = _require(config, "o_lora_rank")
    index_n_heads = _require(config, "index_n_heads")
    index_head_dim = _require(config, "index_head_dim")
    index_topk = _require(config, "index_topk")

    if vocab_size <= 0 or hidden_size <= 0 or num_hidden_layers <= 0:
        raise ValueError("vocab_size, hidden_size, and num_hidden_layers must be positive")
    if num_attention_heads <= 0 or num_key_value_heads <= 0:
        raise ValueError("num_attention_heads and num_key_value_heads must be positive")
    if num_key_value_heads != 1:
        raise ValueError("DeepSeek-V4 native reference expects shared-KV MQA with num_key_value_heads == 1")
    if head_dim <= 0 or q_lora_rank <= 0:
        raise ValueError("head_dim and q_lora_rank must be positive")
    if qk_rope_head_dim <= 0 or qk_rope_head_dim > head_dim or qk_rope_head_dim % 2 != 0:
        raise ValueError("qk_rope_head_dim must be even and in (0, head_dim]")
    if n_routed_experts <= 0 or num_experts_per_tok <= 0 or num_experts_per_tok > n_routed_experts:
        raise ValueError("invalid MoE expert/top-k configuration")
    if len(layer_types) != num_hidden_layers or any(t not in DEEPSEEK_V4_LAYER_TYPES for t in layer_types):
        raise ValueError("layer_types must match num_hidden_layers and contain only DeepSeek-V4 attention types")
    if len(mlp_layer_types) != num_hidden_layers or any(t not in DEEPSEEK_V4_MLP_LAYER_TYPES for t in mlp_layer_types):
        raise ValueError("mlp_layer_types must match num_hidden_layers and contain only DeepSeek-V4 MLP types")
    if "compressed_sparse_attention" not in compress_rates or "heavily_compressed_attention" not in compress_rates:
        raise ValueError("compress_rates must include compressed_sparse_attention and heavily_compressed_attention")
    if compress_rates["compressed_sparse_attention"] <= 0 or compress_rates["heavily_compressed_attention"] <= 0:
        raise ValueError("compress rates must be positive")
    if not isinstance(rope_parameters, dict) or "main" not in rope_parameters or "compress" not in rope_parameters:
        raise ValueError("rope_parameters must be nested with main/compress entries")
    for name in ("main", "compress"):
        rope = rope_parameters[name]
        if rope.get("rope_type", "default") != "default":
            raise NotImplementedError("Only default RoPE is supported by this native reference")
        if "rope_theta" not in rope:
            raise ValueError(f"rope_parameters[{name!r}] must include rope_theta")
    if hc_mult <= 0:
        raise ValueError("hc_mult must be positive")
    if num_attention_heads * head_dim % o_groups != 0:
        raise ValueError("num_attention_heads * head_dim must be divisible by o_groups")
    if o_lora_rank <= 0 or index_n_heads <= 0 or index_head_dim <= 0 or index_topk <= 0:
        raise ValueError("o_lora_rank, index_n_heads, index_head_dim, and index_topk must be positive")


def tiny_dsv4_config() -> DeepseekV4Config:
    """Tiny official-field config for CPU/GPU smoke tests."""

    cfg = DeepseekV4Config(
        vocab_size=257,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        q_lora_rank=12,
        num_experts_per_tok=2,
        n_routed_experts=4,
        n_shared_experts=1,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        max_position_embeddings=256,
        rope_theta=10000.0,
        layer_types=[
            "sliding_attention",
            "heavily_compressed_attention",
            "compressed_sparse_attention",
        ],
        compress_rates={
            "compressed_sparse_attention": 4,
            "heavily_compressed_attention": 8,
        },
        compress_rope_theta=10000.0,
        hc_mult=2,
        hc_sinkhorn_iters=4,
        hc_eps=1e-6,
        mlp_layer_types=["hash_moe", "moe", "moe"],
        swiglu_limit=10.0,
        sliding_window=16,
        o_groups=4,
        o_lora_rank=8,
        index_n_heads=2,
        index_head_dim=4,
        index_topk=4,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        partial_rotary_factor=0.5,
        rope_parameters=None,
    )
    validate_config(cfg)
    return cfg


__all__ = ["DeepseekV4Config", "DSV4Config", "tiny_dsv4_config", "validate_config"]
