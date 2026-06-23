from __future__ import annotations

from typing import Any

from .configuration_deepseek_v3 import DeepseekV3Config


DSV3Config = DeepseekV3Config


def _require(config: Any, name: str) -> Any:
    if not hasattr(config, name):
        raise AttributeError(f"DeepseekV3Config-compatible object is missing required field: {name}")
    return getattr(config, name)


def validate_config(config: Any) -> None:
    """Validate fields used by this single-card native reference."""

    vocab_size = _require(config, "vocab_size")
    hidden_size = _require(config, "hidden_size")
    num_hidden_layers = _require(config, "num_hidden_layers")
    num_attention_heads = _require(config, "num_attention_heads")
    num_key_value_heads = _require(config, "num_key_value_heads")
    qk_nope_head_dim = _require(config, "qk_nope_head_dim")
    qk_rope_head_dim = _require(config, "qk_rope_head_dim")
    v_head_dim = _require(config, "v_head_dim")
    kv_lora_rank = _require(config, "kv_lora_rank")
    n_routed_experts = _require(config, "n_routed_experts")
    n_group = _require(config, "n_group")
    topk_group = _require(config, "topk_group")
    num_experts_per_tok = _require(config, "num_experts_per_tok")
    first_k_dense_replace = _require(config, "first_k_dense_replace")
    rope_parameters = _require(config, "rope_parameters")

    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if hidden_size <= 0:
        raise ValueError("hidden_size must be positive")
    if num_hidden_layers <= 0:
        raise ValueError("num_hidden_layers must be positive")
    if num_attention_heads <= 0:
        raise ValueError("num_attention_heads must be positive")
    if num_key_value_heads <= 0:
        raise ValueError("num_key_value_heads must be positive")
    if num_attention_heads % num_key_value_heads != 0:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    if num_key_value_heads != num_attention_heads:
        raise ValueError(
            "This native DeepSeek-V3 MLA reference expects num_key_value_heads == "
            "num_attention_heads, matching the official DSV3 configs used for alignment."
        )
    if qk_nope_head_dim <= 0 or qk_rope_head_dim <= 0 or v_head_dim <= 0:
        raise ValueError("qk_nope_head_dim, qk_rope_head_dim, and v_head_dim must be positive")
    if qk_rope_head_dim % 2 != 0:
        raise ValueError("qk_rope_head_dim must be even for RoPE")
    if kv_lora_rank <= 0:
        raise ValueError("kv_lora_rank must be positive")
    if first_k_dense_replace < 0:
        raise ValueError("first_k_dense_replace must be non-negative")
    if n_routed_experts <= 0:
        raise ValueError("n_routed_experts must be positive")
    if n_group <= 0:
        raise ValueError("n_group must be positive")
    if n_routed_experts % n_group != 0:
        raise ValueError("n_routed_experts must be divisible by n_group")
    experts_per_group = n_routed_experts // n_group
    if experts_per_group < 2:
        raise ValueError("DeepSeek-V3 grouped routing needs at least 2 experts per group")
    if topk_group <= 0 or topk_group > n_group:
        raise ValueError("topk_group must be in [1, n_group]")
    if num_experts_per_tok <= 0 or num_experts_per_tok > n_routed_experts:
        raise ValueError("num_experts_per_tok must be in [1, n_routed_experts]")
    if not isinstance(rope_parameters, dict):
        raise TypeError("rope_parameters must be a dict in this native reference")
    if "rope_theta" not in rope_parameters:
        raise ValueError("rope_parameters must include rope_theta")
    if rope_parameters.get("rope_type", "default") != "default":
        raise NotImplementedError("Only default RoPE is supported by this native reference")

    qk_head_dim = getattr(config, "qk_head_dim", qk_nope_head_dim + qk_rope_head_dim)
    expected_qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
    if qk_head_dim != expected_qk_head_dim:
        raise ValueError(
            f"qk_head_dim must equal qk_nope_head_dim + qk_rope_head_dim "
            f"({expected_qk_head_dim}), got {qk_head_dim}"
        )


def tiny_dsv3_config() -> DeepseekV3Config:
    """Tiny official-field config for CPU/GPU smoke tests."""

    cfg = DeepseekV3Config(
        vocab_size=257,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=16,
        first_k_dense_replace=2,
        moe_intermediate_size=32,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        max_position_embeddings=128,
        attention_dropout=0.0,
        attention_bias=False,
        tie_word_embeddings=False,
        rope_interleave=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
        },
    )
    validate_config(cfg)
    return cfg


__all__ = ["DeepseekV3Config", "DSV3Config", "tiny_dsv3_config", "validate_config"]
