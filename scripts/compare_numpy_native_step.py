import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsv4_native import DSV4ForCausalLM, build_adamw, set_seed, tiny_dsv4_config
from dsv4_native.compare import TensorDiff, compare_tensors, print_diff_report
from dsv4_native.numpy_gradcheck import (
    adamw_numpy_step,
    classify_route_samples,
    dense_micro_config,
    finite_difference_samples,
    finite_difference_stable_samples,
    iter_parameter_indices,
    make_numpy_batch,
    moe_micro_config,
    sampled_parameter_indices,
    samples_to_grad_dict,
)
from dsv4_native.numpy_reference import causal_lm_numpy, router_fingerprint_numpy, torch_state_dict_to_numpy


def torch_batch_from_numpy(batch: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    return {name: torch.from_numpy(value).long() for name, value in batch.items()}


def torch_grads_to_numpy(model: torch.nn.Module) -> Dict[str, np.ndarray]:
    grads = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            grads[name] = param.grad.detach().cpu().numpy().astype(np.float64)
    return grads


def torch_params_to_numpy(model: torch.nn.Module) -> Dict[str, np.ndarray]:
    return {
        name: param.detach().cpu().numpy().astype(np.float64).copy()
        for name, param in model.named_parameters()
    }


def selected_tiny_param_names(state: Dict[str, np.ndarray]) -> List[str]:
    candidates = [
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.0.self_attn.q_b_proj.weight",
        "model.layers.0.self_attn.kv_proj.weight",
        "model.layers.0.self_attn.o_a_proj.weight",
        "model.layers.0.self_attn.o_b_proj.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.shared_experts.gate_proj.weight",
        "model.layers.1.self_attn.compressor.kv_proj.weight",
        "model.layers.2.mlp.experts.gate_up_proj",
        "model.layers.2.mlp.shared_experts.gate_proj.weight",
        "model.hc_head.hc_fn",
        "lm_head.weight",
    ]
    return [name for name in candidates if name in state]


def format_param_index(sample) -> str:
    return f"{sample.name}{sample.index}"


def print_route_classification_report(report, limit: int = 20) -> None:
    attempted = report.attempted_count
    print(
        "routing_classification "
        f"attempted_grad_points={attempted} "
        f"stable_grad_points={report.stable_count} "
        f"boundary_points={report.boundary_count} "
        f"unstable_points={report.unstable_count} "
        f"boundary_ratio={report.boundary_count}/{attempted}={report.boundary_ratio:.6f} "
        f"unstable_rate={report.unstable_count}/{attempted}={report.unstable_rate:.6f}"
    )
    boundary_examples = [sample for sample in report.samples if sample.route_class == "boundary"][:limit]
    unstable_examples = [sample for sample in report.samples if sample.route_class == "unstable"][:limit]
    if boundary_examples:
        print("boundary_examples=" + ", ".join(format_param_index(sample) for sample in boundary_examples))
    if unstable_examples:
        print("unstable_examples=" + ", ".join(format_param_index(sample) for sample in unstable_examples))


def assert_diffs_close(diffs: Iterable[TensorDiff], label: str) -> None:
    failed = [diff for diff in diffs if not diff.allclose]
    if failed:
        print_diff_report(list(diffs), limit=20)
        raise AssertionError(f"{label} failed: {len(failed)} tensor comparisons were not allclose")


def compare_forward(model, cfg, np_state, np_batch, atol: float, rtol: float) -> List[TensorDiff]:
    torch_batch = torch_batch_from_numpy(np_batch)
    model.eval()
    with torch.no_grad():
        torch_out = model(
            input_ids=torch_batch["input_ids"],
            attention_mask=torch_batch["attention_mask"],
            labels=torch_batch["labels"],
            output_hidden_states=True,
        )
    numpy_out = causal_lm_numpy(
        input_ids=np_batch["input_ids"],
        attention_mask=np_batch["attention_mask"],
        labels=np_batch["labels"],
        state=np_state,
        config=cfg,
        output_hidden_states=True,
    )

    diffs = [
        compare_tensors(torch_out["logits"], torch.from_numpy(numpy_out["logits"]), name="logits", atol=atol, rtol=rtol),
        compare_tensors(torch_out["loss"], torch.tensor(numpy_out["loss"]), name="loss", atol=1e-6, rtol=rtol),
        compare_tensors(
            torch_out["last_hidden_state"],
            torch.from_numpy(numpy_out["last_hidden_state"]),
            name="last_hidden_state",
            atol=atol,
            rtol=rtol,
        ),
    ]
    if torch_out["hidden_states"] is not None and numpy_out["hidden_states"] is not None:
        diffs.append(
            compare_tensors(
                torch_out["hidden_states"][-1],
                torch.from_numpy(numpy_out["hidden_states"][-1]),
                name="hidden_states[-1]",
                atol=atol,
                rtol=rtol,
            )
        )
    return diffs


def torch_grad_at_sample(param: torch.nn.Parameter, sample) -> torch.Tensor:
    if param.grad is None:
        return param.detach().new_zeros(()).cpu()
    return param.grad.detach().cpu()[sample.index]


def compare_grad_samples(model, grad_samples, grad_atol: float, grad_rtol: float) -> List[TensorDiff]:
    diffs = []
    for sample in grad_samples:
        if sample.unstable:
            raise AssertionError(
                f"Unstable top-k route during finite difference at {sample.name}{sample.index}; "
                "try another seed or increase router margins."
            )
        param = dict(model.named_parameters())[sample.name]
        torch_grad = torch_grad_at_sample(param, sample)
        numpy_grad = torch.tensor(sample.numeric_grad, dtype=torch_grad.dtype)
        diffs.append(
            compare_tensors(
                torch_grad,
                numpy_grad,
                name=f"grad:{sample.name}{sample.index}",
                atol=grad_atol,
                rtol=grad_rtol,
            )
        )
    return diffs


def compare_adamw_step(
    model,
    before_np,
    torch_grads,
    param_names,
    lr: float,
    weight_decay: float,
    adam_atol: float,
    adam_rtol: float,
) -> List[TensorDiff]:
    before_torch = {name: param.detach().cpu().clone() for name, param in model.named_parameters()}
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

    diffs = []
    for name, param in model.named_parameters():
        torch_delta = param.detach().cpu() - before_torch[name]
        numpy_delta_np = numpy_step.deltas.get(name, np.zeros_like(before_np[name]))
        numpy_delta = torch.from_numpy(numpy_delta_np).to(dtype=torch_delta.dtype)
        diffs.append(
            compare_tensors(
                torch_delta,
                numpy_delta,
                name=f"adamw_delta:{name}",
                atol=adam_atol,
                rtol=adam_rtol,
            )
        )
    return diffs


def run_case(args) -> None:
    if args.case == "dense_micro":
        cfg = dense_micro_config()
        batch = make_numpy_batch(cfg, batch_size=1, seq_len=3, seed=args.seed + 1)
        sample_mode = "full"
    elif args.case == "moe_micro":
        cfg = moe_micro_config()
        batch = make_numpy_batch(cfg, batch_size=1, seq_len=3, seed=args.seed + 2)
        sample_mode = "full"
    elif args.case == "tiny_sampled":
        cfg = tiny_dsv4_config()
        batch = make_numpy_batch(cfg, batch_size=1, seq_len=4, seed=args.seed + 3)
        sample_mode = "sampled"
    else:
        raise ValueError(f"unknown case: {args.case}")

    set_seed(args.seed, deterministic=True)
    model = DSV4ForCausalLM(cfg).cpu().float()
    model.train()

    np_state = torch_state_dict_to_numpy(model.state_dict(), dtype=np.float64)
    forward_diffs = compare_forward(model, cfg, np_state, batch, atol=args.forward_atol, rtol=args.forward_rtol)
    print_diff_report(forward_diffs, limit=20)
    assert_diffs_close(forward_diffs, "forward")

    model.train()
    torch_batch = torch_batch_from_numpy(batch)
    optimizer = build_adamw(model, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95), eps=1e-8)
    optimizer.zero_grad(set_to_none=True)
    torch_out = model(
        input_ids=torch_batch["input_ids"],
        attention_mask=torch_batch["attention_mask"],
        labels=torch_batch["labels"],
    )
    torch_out["loss"].backward()

    param_names = [name for name, _ in model.named_parameters()]
    if sample_mode == "full":
        samples = iter_parameter_indices(np_state, param_names=param_names)
    else:
        samples = sampled_parameter_indices(
            np_state,
            param_names=selected_tiny_param_names(np_state),
            samples_per_param=args.samples_per_param,
            seed=args.seed,
        )

    def loss_fn(state):
        return causal_lm_numpy(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            state=state,
            config=cfg,
        )["loss"]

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
            eps=args.fd_eps,
            stability_fn=stability_fn,
            classification_attempts=4,
            classification_eps_decay=10.0,
        )
        print_route_classification_report(route_report)
        if route_report.stable_count < 1:
            raise AssertionError("No stable route samples are available for finite-difference gradcheck.")
        print(f"finite_difference_numpy_forward_count={2 * route_report.stable_count}")
        grad_samples = finite_difference_stable_samples(
            loss_fn=loss_fn,
            state=np_state,
            classified_samples=route_report.samples,
            eps=args.fd_eps,
        )
    else:
        print(f"finite_difference_numpy_forward_count={2 * len(samples)}")
        grad_samples = finite_difference_samples(
            loss_fn=loss_fn,
            state=np_state,
            samples=samples,
            eps=args.fd_eps,
        )
    grad_diffs = compare_grad_samples(model, grad_samples, grad_atol=args.grad_atol, grad_rtol=args.grad_rtol)
    if stability_fn is not None:
        passed = sum(1 for diff in grad_diffs if diff.allclose)
        print(f"stable_grad_accuracy={passed}/{len(grad_diffs)}")
    print_diff_report(grad_diffs, limit=20)
    assert_diffs_close(grad_diffs, "gradient")

    torch_grads = torch_grads_to_numpy(model)
    before_np = torch_params_to_numpy(model)
    adam_diffs = compare_adamw_step(
        model,
        before_np=before_np,
        torch_grads=torch_grads,
        param_names=param_names,
        lr=args.lr,
        weight_decay=args.weight_decay,
        adam_atol=args.adam_atol,
        adam_rtol=args.adam_rtol,
    )
    print_diff_report(adam_diffs, limit=20)
    assert_diffs_close(adam_diffs, "adamw")

    print("NumPy oracle passed")
    print("Native PyTorch self-consistency passed")
    print("HF/Megatron alignment not yet covered by this test")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare native PyTorch DSV4 against a NumPy oracle.")
    parser.add_argument("--case", choices=["dense_micro", "moe_micro", "tiny_sampled"], default="dense_micro")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fd-eps", type=float, default=1e-4)
    parser.add_argument("--samples-per-param", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--forward-atol", type=float, default=1e-5)
    parser.add_argument("--forward-rtol", type=float, default=1e-5)
    parser.add_argument("--grad-atol", type=float, default=3e-3)
    parser.add_argument("--grad-rtol", type=float, default=3e-2)
    parser.add_argument("--adam-atol", type=float, default=3e-6)
    parser.add_argument("--adam-rtol", type=float, default=3e-4)
    args = parser.parse_args()
    run_case(args)


if __name__ == "__main__":
    main()
