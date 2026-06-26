import numpy as np
import torch

from dsv4_native import DSV4ForCausalLM, build_adamw, set_seed, tiny_dsv4_config
from dsv4_native.numpy_gradcheck import (
    adamw_numpy_step,
    classify_route_samples,
    dense_micro_config,
    finite_difference_samples,
    finite_difference_stable_samples,
    iter_parameter_indices,
    make_numpy_batch,
    make_padded_numpy_batch,
    moe_micro_config,
    representative_dense_lora_config,
    representative_moe_grouped_config,
    representative_non_interleave_config,
    sampled_parameter_indices,
)
from dsv4_native.numpy_reference import (
    causal_lm_loss_numpy,
    causal_lm_numpy,
    rms_norm_numpy,
    router_fingerprint_numpy,
    torch_state_dict_to_numpy,
)


def _torch_batch(batch):
    return {name: torch.from_numpy(value).long() for name, value in batch.items()}


def _torch_grads(model):
    return {
        name: param.grad.detach().cpu().numpy().astype(np.float64)
        for name, param in model.named_parameters()
        if param.grad is not None
    }


def _torch_params(model):
    return {
        name: param.detach().cpu().numpy().astype(np.float64).copy()
        for name, param in model.named_parameters()
    }


def _assert_forward_close(model, cfg, batch, np_state, atol=1e-5, rtol=1e-5):
    model.eval()
    with torch.no_grad():
        torch_out = model(**_torch_batch(batch), output_hidden_states=True)
    numpy_out = causal_lm_numpy(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        state=np_state,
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


def _loss_fn(cfg, batch):
    def fn(state):
        return causal_lm_numpy(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            state=state,
            config=cfg,
        )["loss"]

    return fn


def _torch_grad_at_sample(named_params, sample):
    param = named_params[sample.name]
    if param.grad is None:
        return np.array(0.0, dtype=np.float64)
    return param.grad.detach().cpu().numpy()[sample.index]


def _assert_grad_samples_close(model, samples, atol=3e-3, rtol=3e-2):
    named_params = dict(model.named_parameters())
    for sample in samples:
        assert not sample.unstable, f"unstable top-k route at {sample.name}{sample.index}"
        actual = _torch_grad_at_sample(named_params, sample)
        np.testing.assert_allclose(actual, sample.numeric_grad, atol=atol, rtol=rtol)


def _assert_adamw_step_close(model, before_np, torch_grads, param_names, lr=1e-3, weight_decay=0.01):
    before_torch = {name: param.detach().clone() for name, param in model.named_parameters()}
    optimizer = build_adamw(model, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95), eps=1e-8)
    optimizer.step()

    numpy_step = adamw_numpy_step(
        before_np,
        torch_grads,
        param_names=param_names,
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.95),
        eps=1e-8,
        step=1,
    )

    for name, param in model.named_parameters():
        torch_delta = (param.detach() - before_torch[name]).cpu().numpy()
        numpy_delta = numpy_step.deltas.get(name, np.zeros_like(before_np[name]))
        np.testing.assert_allclose(torch_delta, numpy_delta, atol=3e-6, rtol=3e-4)


def _run_model_gradcheck(cfg, batch, sample_names=None, samples_per_param=3):
    set_seed(2026, deterministic=True)
    model = DSV4ForCausalLM(cfg).cpu().float()
    np_state = torch_state_dict_to_numpy(model.state_dict(), dtype=np.float64)
    _assert_forward_close(model, cfg, batch, np_state)

    model.train()
    optimizer = build_adamw(model, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8)
    optimizer.zero_grad(set_to_none=True)
    out = model(**_torch_batch(batch))
    out["loss"].backward()

    param_names = [name for name, _ in model.named_parameters()]
    if sample_names is None:
        samples = iter_parameter_indices(np_state, param_names=param_names)
    else:
        samples = sampled_parameter_indices(
            np_state,
            param_names=[name for name in sample_names if name in np_state],
            samples_per_param=samples_per_param,
            seed=2026,
        )

    stability_fn = lambda state: router_fingerprint_numpy(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        state=state,
        config=cfg,
    )

    if stability_fn is not None:
        route_report = classify_route_samples(
            state=np_state,
            samples=samples,
            eps=1e-4,
            stability_fn=stability_fn,
            classification_attempts=4,
            classification_eps_decay=10.0,
        )
        assert route_report.stable_count > 0
        grad_samples = finite_difference_stable_samples(
            loss_fn=_loss_fn(cfg, batch),
            state=np_state,
            classified_samples=route_report.samples,
            eps=1e-4,
        )
    else:
        grad_samples = finite_difference_samples(
            loss_fn=_loss_fn(cfg, batch),
            state=np_state,
            samples=samples,
            eps=1e-4,
        )
    _assert_grad_samples_close(model, grad_samples)
    _assert_adamw_step_close(model, _torch_params(model), _torch_grads(model), param_names)


def test_numpy_small_ops_match_torch():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 4)).astype(np.float64)
    weight = rng.normal(size=(4,)).astype(np.float64)
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_weight = torch.tensor(weight, dtype=torch.float32)

    torch_norm = torch_weight * (torch_x * torch.rsqrt(torch_x.pow(2).mean(dim=-1, keepdim=True) + 1e-6))
    numpy_norm = rms_norm_numpy(x, weight, eps=1e-6)
    np.testing.assert_allclose(torch_norm.numpy(), numpy_norm, atol=1e-5, rtol=1e-5)

    logits = rng.normal(size=(2, 4, 7)).astype(np.float64)
    labels = rng.integers(0, 7, size=(2, 4), dtype=np.int64)
    torch_loss = torch.nn.functional.cross_entropy(
        torch.tensor(logits[:, :-1, :].reshape(-1, 7), dtype=torch.float32),
        torch.tensor(labels[:, 1:].reshape(-1), dtype=torch.long),
        ignore_index=-100,
        reduction="mean",
    )
    np.testing.assert_allclose(torch_loss.item(), causal_lm_loss_numpy(logits, labels), atol=1e-6, rtol=1e-5)


def test_route_classification_stable_boundary_unstable():
    state = {"p": np.array([0.0], dtype=np.float64)}
    samples = [("p", (0,))]

    stable = classify_route_samples(
        state=state,
        samples=samples,
        eps=1e-2,
        stability_fn=lambda current_state: ("same",),
        classification_attempts=3,
        classification_eps_decay=10.0,
    )
    assert stable.stable_count == 1
    assert stable.boundary_count == 0
    assert stable.unstable_count == 0

    def boundary_fingerprint(current_state):
        return ("base",) if abs(float(current_state["p"][0])) < 5e-3 else ("changed",)

    boundary = classify_route_samples(
        state=state,
        samples=samples,
        eps=1e-2,
        stability_fn=boundary_fingerprint,
        classification_attempts=3,
        classification_eps_decay=10.0,
    )
    assert boundary.stable_count == 0
    assert boundary.boundary_count == 1
    assert boundary.unstable_count == 0

    def unstable_fingerprint(current_state):
        return ("base",) if float(current_state["p"][0]) == 0.0 else ("changed",)

    unstable = classify_route_samples(
        state=state,
        samples=samples,
        eps=1e-2,
        stability_fn=unstable_fingerprint,
        classification_attempts=3,
        classification_eps_decay=10.0,
    )
    assert unstable.stable_count == 0
    assert unstable.boundary_count == 0
    assert unstable.unstable_count == 1


def test_numpy_dense_micro_full_train_step():
    cfg = dense_micro_config()
    batch = make_numpy_batch(cfg, batch_size=1, seq_len=3, seed=7)
    _run_model_gradcheck(cfg, batch)


def test_numpy_moe_micro_full_train_step():
    cfg = moe_micro_config()
    batch = make_numpy_batch(cfg, batch_size=1, seq_len=3, seed=11)
    _run_model_gradcheck(cfg, batch)


def test_numpy_tiny_forward_and_sampled_gradcheck():
    cfg = tiny_dsv4_config()
    batch = make_numpy_batch(cfg, batch_size=1, seq_len=4, seed=13)
    sample_names = [
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.0.self_attn.kv_proj.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.2.mlp.experts.gate_up_proj",
        "lm_head.weight",
    ]
    _run_model_gradcheck(cfg, batch, sample_names=sample_names, samples_per_param=2)


def test_numpy_representative_shape_sweep_forward():
    cases = [
        (
            "dense_lora_b2_s5",
            representative_dense_lora_config(max_position_embeddings=32),
            lambda cfg: make_numpy_batch(cfg, batch_size=2, seq_len=5, seed=101),
        ),
        (
            "dense_non_interleave_b1_s6",
            representative_non_interleave_config(max_position_embeddings=32),
            lambda cfg: make_numpy_batch(cfg, batch_size=1, seq_len=6, seed=103),
        ),
        (
            "moe_grouped_b2_s5_padded",
            representative_moe_grouped_config(max_position_embeddings=32),
            lambda cfg: make_padded_numpy_batch(cfg, batch_size=2, seq_len=5, seed=107, pad_width=2),
        ),
        (
            "tiny_mixed_b2_s8",
            tiny_dsv4_config(),
            lambda cfg: make_numpy_batch(cfg, batch_size=2, seq_len=8, seed=109),
        ),
    ]

    for name, cfg, batch_fn in cases:
        set_seed(2026, deterministic=True)
        model = DSV4ForCausalLM(cfg).cpu().float()
        np_state = torch_state_dict_to_numpy(model.state_dict(), dtype=np.float64)
        batch = batch_fn(cfg)
        _assert_forward_close(model, cfg, batch, np_state, atol=2e-5, rtol=2e-5)
