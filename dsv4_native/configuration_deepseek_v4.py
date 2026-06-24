from __future__ import annotations

from copy import deepcopy
from typing import Any, ClassVar


DEEPSEEK_V4_LAYER_TYPES = (
    "sliding_attention",
    "compressed_sparse_attention",
    "heavily_compressed_attention",
)

DEEPSEEK_V4_MLP_LAYER_TYPES = ("hash_moe", "moe")

_COMPRESS_RATIO_TO_LAYER_TYPE = {
    0: "sliding_attention",
    4: "compressed_sparse_attention",
    128: "heavily_compressed_attention",
}


class DeepseekV4Config:
    """Self-contained DeepSeek-V4 config compatible with the HF field surface.

    This project intentionally does not inherit from HuggingFace ``PreTrainedConfig``.
    The fields and default derivations mirror the official DeepSeek-V4 config closely
    enough for single-card native PyTorch correctness reference tests.
    """

    model_type: ClassVar[str] = "deepseek_v4"
    keys_to_ignore_at_inference: ClassVar[list[str]] = ["past_key_values"]
    attribute_map: ClassVar[dict[str, str]] = {
        "num_local_experts": "n_routed_experts",
        "intermediate_size": "moe_intermediate_size",
    }

    _defaults: ClassVar[dict[str, Any]] = {
        "vocab_size": 129280,
        "hidden_size": 4096,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": 43,
        "num_attention_heads": 64,
        "num_key_value_heads": 1,
        "head_dim": 512,
        "q_lora_rank": 1024,
        "num_experts_per_tok": 6,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "scoring_func": "sqrtsoftplus",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "max_position_embeddings": 1048576,
        "rope_theta": 10000.0,
        "layer_types": None,
        "compress_rates": None,
        "compress_rope_theta": 160000.0,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1.0e-6,
        "mlp_layer_types": None,
        "swiglu_limit": 10.0,
        "sliding_window": 128,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "index_n_heads": 64,
        "index_head_dim": 128,
        "index_topk": 512,
        "num_nextn_predict_layers": 1,
        "output_router_logits": False,
        "router_aux_loss_coef": 0.001,
        "router_jitter_noise": 0.0,
        "hidden_act": "silu",
        "initializer_range": 0.02,
        "rms_norm_eps": 1.0e-6,
        "use_cache": True,
        "pad_token_id": None,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "tie_word_embeddings": False,
        "rope_parameters": None,
        "partial_rotary_factor": None,
        "attention_bias": False,
        "mlp_bias": False,
        "attention_dropout": 0.0,
    }

    default_compress_rates: ClassVar[dict[str, int]] = {
        "compressed_sparse_attention": 4,
        "heavily_compressed_attention": 128,
    }
    default_num_hash_layers: ClassVar[int] = 3
    default_partial_rotary_factor: ClassVar[float] = 64 / 512

    def __init__(self, **kwargs: Any) -> None:
        values = deepcopy(self._defaults)

        legacy_compress_ratios = kwargs.pop("compress_ratios", None)
        legacy_compress_rate_csa = kwargs.pop("compress_rate_csa", None)
        legacy_compress_rate_hca = kwargs.pop("compress_rate_hca", None)
        legacy_num_hash_layers = kwargs.pop("num_hash_layers", None)
        legacy_qk_rope_head_dim = kwargs.pop("qk_rope_head_dim", None)
        if "num_local_experts" in kwargs and "n_routed_experts" not in kwargs:
            kwargs["n_routed_experts"] = kwargs.pop("num_local_experts")

        values.update(kwargs)
        for key, value in values.items():
            setattr(self, key, value)

        n = self.num_hidden_layers
        if self.compress_rates is None:
            self.compress_rates = deepcopy(self.default_compress_rates)
        else:
            self.compress_rates = dict(self.compress_rates)
        if legacy_compress_rate_csa is not None:
            self.compress_rates["compressed_sparse_attention"] = legacy_compress_rate_csa
        if legacy_compress_rate_hca is not None:
            self.compress_rates["heavily_compressed_attention"] = legacy_compress_rate_hca

        if self.layer_types is None and legacy_compress_ratios is not None:
            self.layer_types = [_COMPRESS_RATIO_TO_LAYER_TYPE[r] for r in legacy_compress_ratios]
        if self.layer_types is None:
            interleave = [
                "compressed_sparse_attention" if i % 2 else "heavily_compressed_attention"
                for i in range(max(n - 2, 0))
            ]
            self.layer_types = ["heavily_compressed_attention"] * min(n, 2) + interleave
        self.layer_types = list(self.layer_types[:n])

        if self.mlp_layer_types is None:
            n_hash = legacy_num_hash_layers if legacy_num_hash_layers is not None else self.default_num_hash_layers
            self.mlp_layer_types = ["hash_moe"] * min(n, n_hash) + ["moe"] * max(0, n - n_hash)
        self.mlp_layer_types = list(self.mlp_layer_types[:n])

        if self.partial_rotary_factor is None:
            self.partial_rotary_factor = (
                legacy_qk_rope_head_dim / self.head_dim
                if legacy_qk_rope_head_dim is not None
                else self.default_partial_rotary_factor
            )
        self.qk_rope_head_dim = int(self.head_dim * self.partial_rotary_factor)

        rp = deepcopy(self.rope_parameters) if self.rope_parameters is not None else {}
        if isinstance(rp.get("main"), dict) and isinstance(rp.get("compress"), dict):
            self.rope_parameters = {"main": dict(rp["main"]), "compress": dict(rp["compress"])}
        else:
            yarn = {k: v for k, v in rp.items() if k not in ("main", "compress")}
            main = {
                "rope_type": "default",
                "rope_theta": self.rope_theta,
                "partial_rotary_factor": self.partial_rotary_factor,
            }
            compress = {
                **yarn,
                "rope_theta": self.compress_rope_theta,
                "partial_rotary_factor": self.partial_rotary_factor,
            }
            compress.setdefault("rope_type", "default")
            if compress["rope_type"] == "yarn":
                compress.setdefault("attention_factor", 1.0)
            self.rope_parameters = {"main": main, "compress": compress}

        self.validate_layer_type()

    @property
    def num_local_experts(self) -> int:
        return self.n_routed_experts

    @num_local_experts.setter
    def num_local_experts(self, value: int) -> None:
        self.n_routed_experts = value

    @property
    def intermediate_size(self) -> int:
        return self.moe_intermediate_size

    @intermediate_size.setter
    def intermediate_size(self, value: int) -> None:
        self.moe_intermediate_size = value

    def validate_layer_type(self) -> None:
        if self.num_hidden_layers is None:
            return
        for name, types, allowed in (
            ("layer_types", self.layer_types, DEEPSEEK_V4_LAYER_TYPES),
            ("mlp_layer_types", self.mlp_layer_types, DEEPSEEK_V4_MLP_LAYER_TYPES),
        ):
            if types is None:
                continue
            if len(types) != self.num_hidden_layers:
                raise ValueError(
                    f"num_hidden_layers ({self.num_hidden_layers}) must equal len({name}) ({len(types)})."
                )
            bad = [t for t in types if t not in allowed]
            if bad:
                raise ValueError(f"{name} entries must be one of {allowed}, got {bad}.")

    def to_dict(self) -> dict[str, Any]:
        data = {key: deepcopy(value) for key, value in self.__dict__.items() if not key.startswith("_")}
        data["model_type"] = self.model_type
        return data

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "DeepseekV4Config":
        data = dict(config_dict)
        data.pop("model_type", None)
        return cls(**data)

    def update(self, config_dict: dict[str, Any]) -> None:
        data = self.to_dict()
        data.update(config_dict)
        data.pop("model_type", None)
        self.__init__(**data)


__all__ = ["DeepseekV4Config", "DEEPSEEK_V4_LAYER_TYPES", "DEEPSEEK_V4_MLP_LAYER_TYPES"]
