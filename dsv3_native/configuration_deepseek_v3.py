from __future__ import annotations

from copy import deepcopy
from typing import Any, ClassVar


class DeepseekV3Config:
    """Self-contained DeepSeek-V3 config compatible with the HF field surface.

    The upstream HuggingFace class inherits from ``PreTrainedConfig``. This local
    version intentionally keeps only the configuration data needed by the native
    PyTorch reference so the project does not depend on the HF model stack.
    """

    model_type: ClassVar[str] = "deepseek_v3"
    keys_to_ignore_at_inference: ClassVar[list[str]] = ["past_key_values"]
    attribute_map: ClassVar[dict[str, str]] = {
        "num_local_experts": "n_routed_experts",
    }

    _defaults: ClassVar[dict[str, Any]] = {
        "vocab_size": 129280,
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "n_shared_experts": 1,
        "n_routed_experts": 256,
        "routed_scaling_factor": 2.5,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "qk_nope_head_dim": 128,
        "n_group": 8,
        "topk_group": 4,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 3,
        "norm_topk_prob": True,
        "hidden_act": "silu",
        "max_position_embeddings": 4096,
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-6,
        "use_cache": True,
        "pad_token_id": None,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pretraining_tp": 1,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
        },
        "rope_interleave": True,
        "attention_bias": False,
        "attention_dropout": 0.0,
    }

    def __init__(self, **kwargs: Any) -> None:
        values = deepcopy(self._defaults)

        # Match HF's attribute_map behavior for callers that pass the public alias.
        if "num_local_experts" in kwargs and "n_routed_experts" not in kwargs:
            kwargs["n_routed_experts"] = kwargs.pop("num_local_experts")

        values.update(kwargs)
        for key, value in values.items():
            setattr(self, key, value)

        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

        if self.rope_parameters is None:
            self.rope_parameters = deepcopy(self._defaults["rope_parameters"])
        else:
            self.rope_parameters = dict(self.rope_parameters)
            self.rope_parameters.setdefault("rope_type", "default")
            self.rope_parameters.setdefault("rope_theta", 10000.0)

        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.qk_rope_head_dim

    @property
    def num_local_experts(self) -> int:
        return self.n_routed_experts

    @num_local_experts.setter
    def num_local_experts(self, value: int) -> None:
        self.n_routed_experts = value
        self._refresh_derived_fields()

    def _refresh_derived_fields(self) -> None:
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.qk_rope_head_dim

    def to_dict(self) -> dict[str, Any]:
        data = {
            key: deepcopy(value)
            for key, value in self.__dict__.items()
            if not key.startswith("_")
        }
        data["model_type"] = self.model_type
        return data

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "DeepseekV3Config":
        data = dict(config_dict)
        data.pop("model_type", None)
        return cls(**data)

    def update(self, config_dict: dict[str, Any]) -> None:
        for key, value in config_dict.items():
            setattr(self, key, value)
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        self._refresh_derived_fields()


__all__ = ["DeepseekV3Config"]
