import numpy as np
import torch

from dsv4_native import DSV4ForCausalLM, set_seed, tiny_dsv4_config
from dsv4_native.numpy_gradcheck import (
    classify_route_samples,
    finite_difference_samples,
    finite_difference_stable_samples,
    make_numpy_batch,
    make_padded_numpy_batch,
    representative_dense_lora_config,
    representative_moe_grouped_config,
    representative_non_interleave_config,
    sampled_parameter_indices,
)
from dsv4_native.numpy_reference import causal_lm_numpy, router_fingerprint_numpy, torch_state_dict_to_numpy


def _torch_batch(batch):
    return {name: torch.from_numpy(value).long() for name, value in batch.items()}


def _torch_grad_at_sample(named_params, sample):
    param = named_params[sample.name]
    if param.grad is None:
        return np.array(0.0, dtype=np.float64)
    return param.grad.detach().cpu().numpy()[sample.index]


def _assert_forward_close(cfg, batch, atol=2e-5, rtol=2e-5):
    set_seed(2026, deterministic=True)
    model = DSV4ForCausalLM(cfg).cpu().float()
    state = torch_state_dict_to_numpy(model.state_dict(), dtype=np.float64)

    model.eval()
    with torch.no_grad():
        torch_out = model(**_torch_batch(batch), output_hidden_states=True, use_cache=False)
    numpy_out = causal_lm_numpy(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        state=state,
        config=cfg,
        output_hidden_states=True,
    )

    np.testing.assert_allclose(torch_out["logits"].numpy(), numpy_out["logits"], atol=atol, rtol=rtol)
    np.testing.assert_allclose(torch_out["loss"].item(), numpy_out["loss"], atol=1e-6, rtol=rtol)
    np.testing.assert_allclose(
        torch_out["last_hidden_state"].numpy(),
        numpy_out["last_hidden_state"],
        atol=atol,
        rtol=rtol,
    )


def test_numpy_large_shape_forward_sweep():
    cases = [
        (
            representative_dense_lora_config(max_position_embeddings=128),
            lambda cfg: make_numpy_batch(cfg, batch_size=1, seq_len=32, seed=211),
        ),
        (
            representative_non_interleave_config(max_position_embeddings=128),
            lambda cfg: make_numpy_batch(cfg, batch_size=1, seq_len=64, seed=223),
        ),
        (
            representative_moe_grouped_config(max_position_embeddings=128),
            lambda cfg: make_padded_numpy_batch(cfg, batch_size=1, seq_len=32, seed=227, pad_width=4),
        ),
    ]

    for cfg, batch_fn in cases:
        _assert_forward_close(cfg, batch_fn(cfg))


def test_numpy_large_shape_sampled_gradient_dense_lora():
    cfg = representative_dense_lora_config(max_position_embeddings=128)
    batch = make_numpy_batch(cfg, batch_size=1, seq_len=32, seed=307)

    set_seed(2026, deterministic=True)
    model = DSV4ForCausalLM(cfg).cpu().float()
    state = torch_state_dict_to_numpy(model.state_dict(), dtype=np.float64)

    model.train()
    model.zero_grad(set_to_none=True)
    torch_out = model(**_torch_batch(batch), use_cache=False)
    torch_out["loss"].backward()

    sample_names = [
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.0.self_attn.kv_proj.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.experts.gate_up_proj",
        "lm_head.weight",
    ]
    samples = sampled_parameter_indices(state, param_names=sample_names, samples_per_param=1, seed=2026)

    def loss_fn(current_state):
        return causal_lm_numpy(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            state=current_state,
            config=cfg,
        )["loss"]

    grad_samples = finite_difference_samples(loss_fn=loss_fn, state=state, samples=samples, eps=1e-4)
    named_params = dict(model.named_parameters())
    for sample in grad_samples:
        actual = _torch_grad_at_sample(named_params, sample)
        np.testing.assert_allclose(actual, sample.numeric_grad, atol=3e-3, rtol=3e-2)


def test_numpy_large_shape_moe_stable_route_sampled_gradient():
    cfg = representative_moe_grouped_config(max_position_embeddings=128)
    batch = make_padded_numpy_batch(cfg, batch_size=1, seq_len=32, seed=331, pad_width=4)

    set_seed(2026, deterministic=True)
    model = DSV4ForCausalLM(cfg).cpu().float()
    state = torch_state_dict_to_numpy(model.state_dict(), dtype=np.float64)

    model.train()
    model.zero_grad(set_to_none=True)
    torch_out = model(**_torch_batch(batch), use_cache=False)
    torch_out["loss"].backward()

    sample_names = [
        "model.layers.1.mlp.experts.gate_up_proj",
        "model.layers.1.mlp.experts.down_proj",
        "model.layers.1.mlp.shared_experts.gate_proj.weight",
        "model.layers.2.self_attn.compressor.indexer.q_b_proj.weight",
        "lm_head.weight",
    ]
    samples = sampled_parameter_indices(state, param_names=sample_names, samples_per_param=1, seed=2026)

    def loss_fn(current_state):
        return causal_lm_numpy(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            state=current_state,
            config=cfg,
        )["loss"]

    route_report = classify_route_samples(
        state=state,
        samples=samples,
        eps=1e-4,
        stability_fn=lambda current_state: router_fingerprint_numpy(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            state=current_state,
            config=cfg,
        ),
        classification_attempts=4,
        classification_eps_decay=10.0,
    )
    assert route_report.attempted_count == len(samples)
    assert route_report.stable_count > 0

    grad_samples = finite_difference_stable_samples(
        loss_fn=loss_fn,
        state=state,
        classified_samples=route_report.samples,
        eps=1e-4,
    )
    named_params = dict(model.named_parameters())
    for sample in grad_samples:
        actual = _torch_grad_at_sample(named_params, sample)
        np.testing.assert_allclose(actual, sample.numeric_grad, atol=3e-3, rtol=3e-2)


def test_numpy_tiny_mixed_medium_forward():
    cfg = tiny_dsv4_config()
    cfg.max_position_embeddings = max(cfg.max_position_embeddings, 32)
    batch = make_numpy_batch(cfg, batch_size=1, seq_len=32, seed=401)
    _assert_forward_close(cfg, batch, atol=3e-5, rtol=3e-5)
