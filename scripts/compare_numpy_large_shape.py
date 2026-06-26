import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsv4_native import DSV4ForCausalLM, set_seed, tiny_dsv4_config
from dsv4_native.compare import TensorDiff, compare_tensors, print_diff_report
from dsv4_native.numpy_gradcheck import (
    classify_route_samples,
    finite_difference_samples,
    finite_difference_stable_samples,
    iter_parameter_indices,
    make_numpy_batch,
    make_padded_numpy_batch,
    representative_dense_lora_config,
    representative_moe_grouped_config,
    representative_non_interleave_config,
    sampled_parameter_indices,
)
from dsv4_native.numpy_reference import causal_lm_numpy, router_fingerprint_numpy, torch_state_dict_to_numpy


def torch_batch_from_numpy(batch: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    return {name: torch.from_numpy(value).long().to(device) for name, value in batch.items()}


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def build_config(case: str, seq_len: int):
    max_positions = max(2048, seq_len)
    if case == "dense_lora":
        return representative_dense_lora_config(max_position_embeddings=max_positions)
    if case == "moe_grouped":
        return representative_moe_grouped_config(max_position_embeddings=max_positions)
    if case == "non_interleave":
        return representative_non_interleave_config(max_position_embeddings=max_positions)
    if case == "tiny_mixed":
        cfg = tiny_dsv4_config()
        cfg.max_position_embeddings = max(cfg.max_position_embeddings, seq_len)
        return cfg
    raise ValueError(f"unknown case: {case}")


def selected_large_param_names(state: Dict[str, np.ndarray]) -> List[str]:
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
        "model.layers.1.self_attn.q_a_proj.weight",
        "model.layers.1.self_attn.kv_proj.weight",
        "model.layers.1.self_attn.compressor.kv_proj.weight",
        "model.layers.1.self_attn.compressor.gate_proj.weight",
        "model.layers.1.mlp.gate.weight",
        "model.layers.1.mlp.experts.gate_up_proj",
        "model.layers.1.mlp.shared_experts.gate_proj.weight",
        "model.layers.2.self_attn.compressor.indexer.q_b_proj.weight",
        "model.layers.2.mlp.gate.weight",
        "model.layers.2.mlp.experts.gate_up_proj",
        "model.layers.2.mlp.shared_experts.gate_proj.weight",
        "model.hc_head.hc_fn",
        "lm_head.weight",
    ]
    return [name for name in candidates if name in state]


def trainable_param_names(model: torch.nn.Module) -> List[str]:
    return [name for name, _ in model.named_parameters()]


def count_param_elements(state: Dict[str, np.ndarray], param_names: Iterable[str]) -> int:
    return sum(int(state[name].size) for name in param_names)


def torch_grad_at_sample(named_params: Dict[str, torch.nn.Parameter], sample) -> torch.Tensor:
    param = named_params[sample.name]
    if param.grad is None:
        return param.detach().new_zeros(()).cpu()
    return param.grad.detach().cpu()[sample.index]


def format_param_index(sample) -> str:
    return f"{sample.name}{sample.index}"


def print_route_classification_report(report, limit: int) -> None:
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


def assert_diffs_close(diffs: Iterable[TensorDiff], label: str, limit: int) -> None:
    diffs = list(diffs)
    failed = [diff for diff in diffs if not diff.allclose]
    if failed:
        print_diff_report(diffs, limit=limit)
        raise AssertionError(f"{label} failed: {len(failed)} comparisons were not allclose")


def compare_forward(model, cfg, state, batch, device, atol, rtol):
    torch_batch = torch_batch_from_numpy(batch, device=device)

    model.eval()
    with torch.no_grad():
        start = time.perf_counter()
        torch_out = model(
            input_ids=torch_batch["input_ids"],
            attention_mask=torch_batch["attention_mask"],
            labels=torch_batch["labels"],
            output_hidden_states=True,
            use_cache=False,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        torch_elapsed = time.perf_counter() - start

    start = time.perf_counter()
    numpy_out = causal_lm_numpy(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        state=state,
        config=cfg,
        output_hidden_states=True,
    )
    numpy_elapsed = time.perf_counter() - start

    diffs = [
        compare_tensors(
            torch_out["logits"],
            torch.from_numpy(numpy_out["logits"]),
            name="logits",
            atol=atol,
            rtol=rtol,
        ),
        compare_tensors(
            torch_out["loss"],
            torch.tensor(numpy_out["loss"], device=torch_out["loss"].device),
            name="loss",
            atol=1e-6,
            rtol=rtol,
        ),
        compare_tensors(
            torch_out["last_hidden_state"],
            torch.from_numpy(numpy_out["last_hidden_state"]),
            name="last_hidden_state",
            atol=atol,
            rtol=rtol,
        ),
        compare_tensors(
            torch_out["hidden_states"][-1],
            torch.from_numpy(numpy_out["hidden_states"][-1]),
            name="hidden_states[-1]",
            atol=atol,
            rtol=rtol,
        ),
    ]
    for idx, (torch_hidden, numpy_hidden) in enumerate(zip(torch_out["hidden_states"], numpy_out["hidden_states"])):
        if idx == len(torch_out["hidden_states"]) - 1:
            continue
        diffs.append(
            compare_tensors(
                torch_hidden,
                torch.from_numpy(numpy_hidden),
                name=f"hidden_states[{idx}]",
                atol=atol,
                rtol=rtol,
            )
        )
    return diffs, torch_elapsed, numpy_elapsed


def compare_sampled_grad(model, cfg, state, batch, device, args):
    torch_batch = torch_batch_from_numpy(batch, device=device)
    model.train()
    model.zero_grad(set_to_none=True)
    start = time.perf_counter()
    torch_out = model(
        input_ids=torch_batch["input_ids"],
        attention_mask=torch_batch["attention_mask"],
        labels=torch_batch["labels"],
        use_cache=False,
    )
    torch_out["loss"].backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    torch_elapsed = time.perf_counter() - start

    if args.grad_mode == "full":
        param_names = trainable_param_names(model)
    else:
        param_names = selected_large_param_names(state)
    if not param_names:
        raise RuntimeError("No parameters found for gradient check.")

    total_param_elements = count_param_elements(state, param_names)
    if args.grad_mode == "full":
        if total_param_elements > args.full_grad_max_params and not args.allow_slow_full_grad:
            raise RuntimeError(
                f"Full finite-difference gradcheck would visit {total_param_elements} parameter elements "
                f"and run {2 * total_param_elements} NumPy forwards. This exceeds "
                f"--full-grad-max-params={args.full_grad_max_params}. Rerun with "
                "--allow-slow-full-grad if you really want the full check."
            )
        samples = iter_parameter_indices(state, param_names=param_names)
    else:
        samples = sampled_parameter_indices(
            state,
            param_names=param_names,
            samples_per_param=args.samples_per_param,
            seed=args.seed,
        )

    print(
        f"grad_mode={args.grad_mode} checked_param_tensors={len(param_names)} "
        f"checked_param_elements={total_param_elements} attempted_grad_points={len(samples)}"
    )

    def loss_fn(current_state):
        return causal_lm_numpy(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            state=current_state,
            config=cfg,
        )["loss"]

    stability_fn = lambda current_state: router_fingerprint_numpy(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        state=current_state,
        config=cfg,
    )

    start = time.perf_counter()
    route_report = None
    route_classification_enabled = args.route_classification == "on" and stability_fn is not None
    if route_classification_enabled:
        route_report = classify_route_samples(
            state=state,
            samples=samples,
            eps=args.fd_eps,
            stability_fn=stability_fn,
            classification_attempts=args.classification_attempts,
            classification_eps_decay=args.classification_eps_decay,
        )
        print_route_classification_report(route_report, limit=args.route_report_limit)
        if route_report.stable_count < args.min_stable_grad_samples:
            raise AssertionError(
                f"stable_grad_points={route_report.stable_count} is smaller than "
                f"--min-stable-grad-samples={args.min_stable_grad_samples}; try another seed, "
                "a smaller --fd-eps, fewer router-sensitive samples, or a more stable batch."
            )
        print(f"finite_difference_numpy_forward_count={2 * route_report.stable_count}")
        grad_samples = finite_difference_stable_samples(
            loss_fn=loss_fn,
            state=state,
            classified_samples=route_report.samples,
            eps=args.fd_eps,
        )
    else:
        print(f"finite_difference_numpy_forward_count={2 * len(samples)}")
        grad_samples = finite_difference_samples(
            loss_fn=loss_fn,
            state=state,
            samples=samples,
            eps=args.fd_eps,
            stability_fn=stability_fn,
        )
    numpy_elapsed = time.perf_counter() - start

    named_params = dict(model.named_parameters())
    diffs = []
    none_grad_points = 0
    for sample in grad_samples:
        if sample.unstable:
            raise AssertionError(
                f"Unstable top-k route during finite difference at {sample.name}{sample.index}; "
                "rerun with another seed, fewer router-sensitive samples, or a more stable router margin."
            )
        if named_params[sample.name].grad is None:
            none_grad_points += 1
        torch_grad = torch_grad_at_sample(named_params, sample)
        numpy_grad = torch.tensor(sample.numeric_grad, dtype=torch_grad.dtype)
        diffs.append(
            compare_tensors(
                torch_grad,
                numpy_grad,
                name=f"grad:{sample.name}{sample.index}",
                atol=args.grad_atol,
                rtol=args.grad_rtol,
            )
        )

    if none_grad_points:
        print(f"autograd_none_grad_points={none_grad_points}")

    if route_report is not None:
        passed = sum(1 for diff in diffs if diff.allclose)
        total = len(diffs)
        print(f"stable_grad_accuracy={passed}/{total}")

    return diffs, torch_elapsed, numpy_elapsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Large-sequence NumPy oracle check for native PyTorch DSV4."
    )
    parser.add_argument(
        "--case",
        choices=["dense_lora", "moe_grouped", "non_interleave", "tiny_mixed"],
        default="dense_lora",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--pad-width", type=int, default=0)
    parser.add_argument("--skip-grad", action="store_true")
    parser.add_argument("--grad-mode", choices=["sampled", "full"], default="sampled")
    parser.add_argument("--route-classification", choices=["off", "on"], default="on")
    parser.add_argument("--classification-attempts", type=int, default=4)
    parser.add_argument("--classification-eps-decay", type=float, default=10.0)
    parser.add_argument("--min-stable-grad-samples", type=int, default=1)
    parser.add_argument("--route-report-limit", type=int, default=20)
    parser.add_argument("--samples-per-param", type=int, default=1)
    parser.add_argument("--full-grad-max-params", type=int, default=20000)
    parser.add_argument("--allow-slow-full-grad", action="store_true")
    parser.add_argument("--fd-eps", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=2e-5)
    parser.add_argument("--grad-atol", type=float, default=3e-3)
    parser.add_argument("--grad-rtol", type=float, default=3e-2)
    parser.add_argument("--diff-limit", type=int, default=20)
    args = parser.parse_args()

    if args.seq_len < 2:
        raise ValueError("seq_len must be at least 2 for causal LM loss.")
    if args.grad_mode == "sampled" and args.samples_per_param < 1:
        raise ValueError("samples_per_param must be positive; use --skip-grad to disable sampled gradcheck.")

    device = resolve_device(args.device)
    cfg = build_config(args.case, seq_len=args.seq_len)
    set_seed(args.seed, deterministic=True)

    model = DSV4ForCausalLM(cfg).to(device=device, dtype=torch.float32)
    state = torch_state_dict_to_numpy(model.state_dict(), dtype=np.float64)
    if args.pad_width > 0:
        batch = make_padded_numpy_batch(
            cfg,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed + 1,
            pad_width=args.pad_width,
        )
    else:
        batch = make_numpy_batch(cfg, batch_size=args.batch_size, seq_len=args.seq_len, seed=args.seed + 1)

    print(
        f"case={args.case} batch_size={args.batch_size} seq_len={args.seq_len} "
        f"device={device} pad_width={args.pad_width}"
    )

    forward_diffs, torch_forward_s, numpy_forward_s = compare_forward(
        model=model,
        cfg=cfg,
        state=state,
        batch=batch,
        device=device,
        atol=args.atol,
        rtol=args.rtol,
    )
    print_diff_report(forward_diffs, limit=args.diff_limit)
    assert_diffs_close(forward_diffs, "large-shape forward", limit=args.diff_limit)
    print(f"forward_torch_s={torch_forward_s:.4f} forward_numpy_s={numpy_forward_s:.4f}")

    if not args.skip_grad:
        grad_diffs, torch_backward_s, numpy_fd_s = compare_sampled_grad(
            model=model,
            cfg=cfg,
            state=state,
            batch=batch,
            device=device,
            args=args,
        )
        print_diff_report(grad_diffs, limit=args.diff_limit)
        assert_diffs_close(grad_diffs, f"large-shape {args.grad_mode} gradient", limit=args.diff_limit)
        print(f"backward_torch_s={torch_backward_s:.4f} {args.grad_mode}_fd_numpy_s={numpy_fd_s:.4f}")

    print("Large-shape NumPy oracle passed")
    print("NumPy remains the oracle; HF/Megatron are not used to validate native correctness here")


if __name__ == "__main__":
    main()
