from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .config import DeepseekV3Config
from .configuration_deepseek_v3 import DeepseekV3Config as LocalDeepseekV3Config
from .numpy_reference import NumpyStateDict, clone_numpy_state


ParamIndex = Tuple[str, Tuple[int, ...]]
LossFn = Callable[[NumpyStateDict], float]
StabilityFn = Callable[[NumpyStateDict], object]
RouteClass = Literal["stable", "boundary", "unstable"]


@dataclass
class GradSample:
    name: str
    index: Tuple[int, ...]
    numeric_grad: float
    unstable: bool = False


@dataclass
class RouteClassifiedSample:
    name: str
    index: Tuple[int, ...]
    route_class: RouteClass
    stable_eps: Optional[float] = None


@dataclass
class RouteClassificationReport:
    samples: List[RouteClassifiedSample]

    @property
    def stable_samples(self) -> List[ParamIndex]:
        return [(sample.name, sample.index) for sample in self.samples if sample.route_class == "stable"]

    @property
    def boundary_samples(self) -> List[ParamIndex]:
        return [(sample.name, sample.index) for sample in self.samples if sample.route_class == "boundary"]

    @property
    def unstable_samples(self) -> List[ParamIndex]:
        return [(sample.name, sample.index) for sample in self.samples if sample.route_class == "unstable"]

    @property
    def attempted_count(self) -> int:
        return len(self.samples)

    @property
    def stable_count(self) -> int:
        return len(self.stable_samples)

    @property
    def boundary_count(self) -> int:
        return len(self.boundary_samples)

    @property
    def unstable_count(self) -> int:
        return len(self.unstable_samples)

    @property
    def boundary_ratio(self) -> float:
        return self.boundary_count / self.attempted_count if self.attempted_count else 0.0

    @property
    def unstable_rate(self) -> float:
        return self.unstable_count / self.attempted_count if self.attempted_count else 0.0


@dataclass
class AdamWResult:
    params: NumpyStateDict
    exp_avg: NumpyStateDict
    exp_avg_sq: NumpyStateDict
    deltas: NumpyStateDict


def dense_micro_config() -> DeepseekV3Config:
    return LocalDeepseekV3Config(
        vocab_size=11,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        q_lora_rank=None,
        kv_lora_rank=2,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=4,
        first_k_dense_replace=1,
        moe_intermediate_size=4,
        n_shared_experts=1,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        max_position_embeddings=16,
        attention_dropout=0.0,
        attention_bias=False,
        tie_word_embeddings=False,
        rope_interleave=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        initializer_range=0.02,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )


def moe_micro_config() -> DeepseekV3Config:
    return LocalDeepseekV3Config(
        vocab_size=13,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        q_lora_rank=None,
        kv_lora_rank=2,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=4,
        first_k_dense_replace=0,
        moe_intermediate_size=3,
        n_shared_experts=1,
        n_routed_experts=2,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        max_position_embeddings=16,
        attention_dropout=0.0,
        attention_bias=False,
        tie_word_embeddings=False,
        rope_interleave=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        initializer_range=0.02,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )


def representative_dense_lora_config(max_position_embeddings: int = 2048) -> DeepseekV3Config:
    """Small dense config for larger sequence-length NumPy oracle sweeps."""

    return LocalDeepseekV3Config(
        vocab_size=31,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=4,
        kv_lora_rank=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=4,
        first_k_dense_replace=2,
        moe_intermediate_size=8,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        max_position_embeddings=max_position_embeddings,
        attention_dropout=0.0,
        attention_bias=False,
        tie_word_embeddings=False,
        rope_interleave=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        initializer_range=0.02,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )


def representative_moe_grouped_config(max_position_embeddings: int = 2048) -> DeepseekV3Config:
    """Small mixed dense+MoE config with grouped routing for larger shape sweeps."""

    return LocalDeepseekV3Config(
        vocab_size=37,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=None,
        kv_lora_rank=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=4,
        first_k_dense_replace=1,
        moe_intermediate_size=6,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        max_position_embeddings=max_position_embeddings,
        attention_dropout=0.0,
        attention_bias=False,
        tie_word_embeddings=False,
        rope_interleave=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        initializer_range=0.02,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )


def representative_non_interleave_config(max_position_embeddings: int = 2048) -> DeepseekV3Config:
    """Small dense config that covers the non-interleaved RoPE branch."""

    return LocalDeepseekV3Config(
        vocab_size=23,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=None,
        kv_lora_rank=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=4,
        first_k_dense_replace=1,
        moe_intermediate_size=8,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        max_position_embeddings=max_position_embeddings,
        attention_dropout=0.0,
        attention_bias=False,
        tie_word_embeddings=False,
        rope_interleave=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        initializer_range=0.02,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )


def make_numpy_batch(
    config: DeepseekV3Config,
    batch_size: int = 1,
    seq_len: int = 3,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    input_ids = rng.integers(3, config.vocab_size, size=(batch_size, seq_len), dtype=np.int64)
    return {
        "input_ids": input_ids,
        "labels": input_ids.copy(),
        "attention_mask": np.ones((batch_size, seq_len), dtype=np.int64),
    }


def make_padded_numpy_batch(
    config: DeepseekV3Config,
    batch_size: int,
    seq_len: int,
    seed: int,
    pad_width: int = 1,
) -> Dict[str, np.ndarray]:
    if pad_width < 0 or pad_width >= seq_len:
        raise ValueError("pad_width must be in [0, seq_len)")

    batch = make_numpy_batch(config, batch_size=batch_size, seq_len=seq_len, seed=seed)
    if pad_width == 0:
        return batch

    batch["input_ids"][:, -pad_width:] = config.pad_token_id
    batch["attention_mask"][:, -pad_width:] = 0
    batch["labels"][:, -pad_width:] = -100
    return batch


def iter_parameter_indices(
    state: NumpyStateDict,
    param_names: Optional[Iterable[str]] = None,
) -> List[ParamIndex]:
    names = list(param_names) if param_names is not None else sorted(state.keys())
    samples: List[ParamIndex] = []
    for name in names:
        value = state[name]
        for index in np.ndindex(value.shape):
            samples.append((name, index))
    return samples


def sampled_parameter_indices(
    state: NumpyStateDict,
    param_names: Sequence[str],
    samples_per_param: int = 4,
    seed: int = 0,
) -> List[ParamIndex]:
    rng = np.random.default_rng(seed)
    samples: List[ParamIndex] = []
    for name in param_names:
        value = state[name]
        total = int(value.size)
        if total == 0:
            continue
        flat_indices = rng.choice(total, size=min(samples_per_param, total), replace=False)
        for flat_index in flat_indices:
            samples.append((name, tuple(np.unravel_index(int(flat_index), value.shape))))
    return samples


def finite_difference_samples(
    loss_fn: LossFn,
    state: NumpyStateDict,
    samples: Sequence[ParamIndex],
    eps: float = 1e-5,
    stability_fn: Optional[StabilityFn] = None,
) -> List[GradSample]:
    if eps <= 0:
        raise ValueError("eps must be positive")

    baseline_fingerprint = stability_fn(state) if stability_fn is not None else None
    results: List[GradSample] = []

    for name, index in samples:
        original = float(state[name][index])

        state[name][index] = original + eps
        loss_plus = float(loss_fn(state))
        plus_fingerprint = stability_fn(state) if stability_fn is not None else baseline_fingerprint

        state[name][index] = original - eps
        loss_minus = float(loss_fn(state))
        minus_fingerprint = stability_fn(state) if stability_fn is not None else baseline_fingerprint

        state[name][index] = original
        unstable = bool(
            stability_fn is not None
            and (plus_fingerprint != baseline_fingerprint or minus_fingerprint != baseline_fingerprint)
        )
        numeric_grad = (loss_plus - loss_minus) / (2.0 * eps)
        results.append(GradSample(name=name, index=index, numeric_grad=float(numeric_grad), unstable=unstable))

    return results


def classify_route_samples(
    state: NumpyStateDict,
    samples: Sequence[ParamIndex],
    eps: float,
    stability_fn: Optional[StabilityFn],
    classification_attempts: int = 4,
    classification_eps_decay: float = 10.0,
) -> RouteClassificationReport:
    """Classify finite-difference points by whether MoE routing stays unchanged."""

    if eps <= 0:
        raise ValueError("eps must be positive")
    if classification_attempts <= 0:
        raise ValueError("classification_attempts must be positive")
    if classification_eps_decay <= 1.0:
        raise ValueError("classification_eps_decay must be greater than 1")

    if stability_fn is None:
        return RouteClassificationReport(
            [
                RouteClassifiedSample(name=name, index=index, route_class="stable", stable_eps=eps)
                for name, index in samples
            ]
        )

    baseline_fingerprint = stability_fn(state)
    classified: List[RouteClassifiedSample] = []

    for name, index in samples:
        original = float(state[name][index])
        route_class: RouteClass = "unstable"
        stable_eps: Optional[float] = None

        try:
            for attempt in range(classification_attempts):
                current_eps = eps / (classification_eps_decay**attempt)

                state[name][index] = original + current_eps
                plus_fingerprint = stability_fn(state)

                state[name][index] = original - current_eps
                minus_fingerprint = stability_fn(state)

                state[name][index] = original
                if plus_fingerprint == baseline_fingerprint and minus_fingerprint == baseline_fingerprint:
                    route_class = "stable" if attempt == 0 else "boundary"
                    stable_eps = current_eps
                    break
        finally:
            state[name][index] = original

        classified.append(
            RouteClassifiedSample(
                name=name,
                index=index,
                route_class=route_class,
                stable_eps=stable_eps,
            )
        )

    return RouteClassificationReport(classified)


def finite_difference_stable_samples(
    loss_fn: LossFn,
    state: NumpyStateDict,
    classified_samples: Sequence[RouteClassifiedSample],
    eps: float = 1e-5,
) -> List[GradSample]:
    stable_samples = [
        (sample.name, sample.index)
        for sample in classified_samples
        if sample.route_class == "stable"
    ]
    return finite_difference_samples(loss_fn=loss_fn, state=state, samples=stable_samples, eps=eps)


def samples_to_grad_dict(
    samples: Sequence[GradSample],
    state: NumpyStateDict,
    fill_value: float = 0.0,
) -> NumpyStateDict:
    grads = {name: np.full_like(value, fill_value, dtype=np.float64) for name, value in state.items()}
    for sample in samples:
        grads[sample.name][sample.index] = sample.numeric_grad
    return grads


def adamw_numpy_step(
    params: NumpyStateDict,
    grads: NumpyStateDict,
    param_names: Iterable[str],
    lr: float,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    step: int = 1,
    exp_avg: Optional[NumpyStateDict] = None,
    exp_avg_sq: Optional[NumpyStateDict] = None,
) -> AdamWResult:
    if step <= 0:
        raise ValueError("step must be positive")

    beta1, beta2 = betas
    new_params = clone_numpy_state(params)
    next_exp_avg = {} if exp_avg is None else clone_numpy_state(exp_avg)
    next_exp_avg_sq = {} if exp_avg_sq is None else clone_numpy_state(exp_avg_sq)
    deltas: NumpyStateDict = {}

    for name in param_names:
        grad = grads.get(name)
        if grad is None:
            continue

        param = params[name]
        m_prev = next_exp_avg.get(name, np.zeros_like(param, dtype=np.float64))
        v_prev = next_exp_avg_sq.get(name, np.zeros_like(param, dtype=np.float64))

        m = beta1 * m_prev + (1.0 - beta1) * grad
        v = beta2 * v_prev + (1.0 - beta2) * np.square(grad)
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)

        updated = param * (1.0 - lr * weight_decay) - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_params[name] = updated
        next_exp_avg[name] = m
        next_exp_avg_sq[name] = v
        deltas[name] = updated - param

    return AdamWResult(params=new_params, exp_avg=next_exp_avg, exp_avg_sq=next_exp_avg_sq, deltas=deltas)


__all__ = [
    "ParamIndex",
    "RouteClass",
    "GradSample",
    "RouteClassifiedSample",
    "RouteClassificationReport",
    "AdamWResult",
    "dense_micro_config",
    "moe_micro_config",
    "representative_dense_lora_config",
    "representative_moe_grouped_config",
    "representative_non_interleave_config",
    "make_numpy_batch",
    "make_padded_numpy_batch",
    "iter_parameter_indices",
    "sampled_parameter_indices",
    "classify_route_samples",
    "finite_difference_samples",
    "finite_difference_stable_samples",
    "samples_to_grad_dict",
    "adamw_numpy_step",
]
