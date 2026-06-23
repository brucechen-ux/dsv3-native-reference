import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsv3_native import DSV3ForCausalLM, set_seed, tiny_dsv3_config
from dsv3_native.compare import TensorDiff, compare_state_dicts, compare_tensors, print_diff_report
from dsv3_native.data import make_random_batch
from dsv3_native.numpy_gradcheck import dense_micro_config, moe_micro_config


def import_hf_deepseek_v3():
    try:
        from transformers.models.deepseek_v3.configuration_deepseek_v3 import (
            DeepseekV3Config as HFDeepseekV3Config,
        )
        from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
            DeepseekV3ForCausalLM as HFDeepseekV3ForCausalLM,
        )
    except Exception as exc:
        raise RuntimeError(
            "This script requires a Transformers version that provides "
            "`transformers.models.deepseek_v3`. Install or upgrade transformers "
            "in the validation environment, then rerun this script."
        ) from exc

    return HFDeepseekV3Config, HFDeepseekV3ForCausalLM


def build_config(case: str):
    if case == "tiny":
        return tiny_dsv3_config()
    if case == "dense_micro":
        return dense_micro_config()
    if case == "moe_micro":
        return moe_micro_config()
    raise ValueError(f"Unknown case: {case}")


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def native_to_hf_config(native_config, HFDeepseekV3Config):
    config_dict = native_config.to_dict()
    config_dict.pop("model_type", None)
    hf_config = HFDeepseekV3Config(**config_dict)

    # These derived/local fields are harmless if the HF class already computed them,
    # and useful for versions whose RoPE helper reads `head_dim`.
    hf_config.qk_head_dim = native_config.qk_head_dim
    hf_config.head_dim = native_config.qk_rope_head_dim
    hf_config.rope_interleave = native_config.rope_interleave
    hf_config.attention_dropout = 0.0
    hf_config.use_cache = False

    # Force eager attention for transparent alignment. Different Transformers
    # versions store this switch either as a public or private config attribute.
    setattr(hf_config, "_attn_implementation", "eager")
    setattr(hf_config, "attn_implementation", "eager")
    return hf_config


def output_get(output: Any, name: str):
    if isinstance(output, dict):
        return output[name]
    return getattr(output, name)


def extract_first_tensor(value: Any) -> Optional[torch.Tensor]:
    if torch.is_tensor(value):
        return value
    if isinstance(value, dict):
        for item in value.values():
            found = extract_first_tensor(item)
            if found is not None:
                return found
    if isinstance(value, (tuple, list)):
        for item in value:
            found = extract_first_tensor(item)
            if found is not None:
                return found
    return None


class ExactActivationRecorder:
    def __init__(self, model: torch.nn.Module, names: Iterable[str]):
        self.model = model
        self.names = set(names)
        self.handles = []
        self.activations: Dict[str, torch.Tensor] = {}

    def _hook(self, name: str):
        def fn(module, inputs, output):
            value = extract_first_tensor(output)
            if value is not None:
                self.activations[name] = value.detach().cpu()

        return fn

    def __enter__(self):
        for name, module in self.model.named_modules():
            if name in self.names:
                self.handles.append(module.register_forward_hook(self._hook(name)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def activation_names(num_layers: int) -> List[str]:
    names = []
    for layer_idx in range(num_layers):
        names.append(f"model.layers.{layer_idx}.self_attn")
        names.append(f"model.layers.{layer_idx}.mlp")
    return names


def compare_forward_outputs(native_out, hf_out, atol: float, rtol: float) -> List[TensorDiff]:
    diffs = [
        compare_tensors(output_get(native_out, "logits"), output_get(hf_out, "logits"), "logits", atol=atol, rtol=rtol),
        compare_tensors(output_get(native_out, "loss"), output_get(hf_out, "loss"), "loss", atol=atol, rtol=rtol),
        compare_tensors(
            output_get(native_out, "last_hidden_state"),
            output_get(hf_out, "hidden_states")[-1],
            "last_hidden_state",
            atol=atol,
            rtol=rtol,
        ),
    ]

    native_hidden_states = output_get(native_out, "hidden_states")
    hf_hidden_states = output_get(hf_out, "hidden_states")
    if native_hidden_states is not None and hf_hidden_states is not None:
        for idx, (native_hidden, hf_hidden) in enumerate(zip(native_hidden_states, hf_hidden_states)):
            diffs.append(compare_tensors(native_hidden, hf_hidden, f"hidden_states[{idx}]", atol=atol, rtol=rtol))

    return diffs


def compare_activations(
    native_activations: Dict[str, torch.Tensor],
    hf_activations: Dict[str, torch.Tensor],
    atol: float,
    rtol: float,
) -> List[TensorDiff]:
    diffs = []
    missing = sorted(set(native_activations) - set(hf_activations))
    unexpected = sorted(set(hf_activations) - set(native_activations))
    if missing:
        raise AssertionError(f"HF activation recorder missed native names: {missing}")
    if unexpected:
        raise AssertionError(f"HF activation recorder produced unexpected names: {unexpected}")

    for name in sorted(native_activations):
        diffs.append(compare_tensors(native_activations[name], hf_activations[name], f"activation:{name}", atol=atol, rtol=rtol))
    return diffs


def compare_gradients(native_model, hf_model, atol: float, rtol: float) -> List[TensorDiff]:
    native_params = dict(native_model.named_parameters())
    hf_params = dict(hf_model.named_parameters())
    missing = sorted(set(native_params) - set(hf_params))
    unexpected = sorted(set(hf_params) - set(native_params))
    if missing:
        raise AssertionError(f"HF model is missing native parameters: {missing[:20]}")
    if unexpected:
        raise AssertionError(f"HF model has unexpected parameters: {unexpected[:20]}")

    diffs = []
    for name in sorted(native_params):
        native_grad = native_params[name].grad
        hf_grad = hf_params[name].grad
        if native_grad is None and hf_grad is None:
            continue
        if native_grad is None or hf_grad is None:
            raise AssertionError(f"Gradient None mismatch for {name}: native={native_grad is None}, hf={hf_grad is None}")
        diffs.append(compare_tensors(native_grad, hf_grad, f"grad:{name}", atol=atol, rtol=rtol))
    return diffs


def assert_allclose(diffs: List[TensorDiff], label: str, limit: int = 20) -> None:
    failed = [diff for diff in diffs if not diff.allclose]
    if failed:
        print_diff_report(diffs, limit=limit)
        raise AssertionError(f"{label} failed: {len(failed)} comparisons were not allclose")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare native DSV3 with HuggingFace DeepSeek-V3.")
    parser.add_argument("--case", choices=["tiny", "dense_micro", "moe_micro"], default="tiny")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--grad-atol", type=float, default=2e-5)
    parser.add_argument("--grad-rtol", type=float, default=2e-4)
    parser.add_argument("--no-backward", action="store_true")
    parser.add_argument("--no-activations", action="store_true")
    parser.add_argument("--diff-limit", type=int, default=20)
    args = parser.parse_args()

    HFDeepseekV3Config, HFDeepseekV3ForCausalLM = import_hf_deepseek_v3()
    device = resolve_device(args.device)
    set_seed(args.seed, deterministic=True)

    native_config = build_config(args.case)
    hf_config = native_to_hf_config(native_config, HFDeepseekV3Config)

    native_model = DSV3ForCausalLM(native_config).to(device=device, dtype=torch.float32)
    hf_model = HFDeepseekV3ForCausalLM(hf_config).to(device=device, dtype=torch.float32)

    missing, unexpected = hf_model.load_state_dict(native_model.state_dict(), strict=False)
    if missing or unexpected:
        raise AssertionError(f"HF load_state_dict mismatch: missing={missing}, unexpected={unexpected}")

    state_report = compare_state_dicts(native_model.state_dict(), hf_model.state_dict(), atol=0.0, rtol=0.0)
    print(f"state_dict_allclose={state_report.allclose}")
    if not state_report.allclose:
        print_diff_report(state_report, limit=args.diff_limit)
        raise AssertionError("Native and HF state_dict differ after loading identical weights")

    batch = make_random_batch(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vocab_size=native_config.vocab_size,
        device=device,
        seed=args.seed + 1,
    )

    native_model.eval()
    hf_model.eval()
    names = activation_names(native_config.num_hidden_layers)
    with torch.no_grad():
        if args.no_activations:
            native_out = native_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                output_hidden_states=True,
                output_attentions=False,
                use_cache=False,
            )
            hf_out = hf_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                output_hidden_states=True,
                output_attentions=False,
                use_cache=False,
                return_dict=True,
            )
            activation_diffs = []
        else:
            with ExactActivationRecorder(native_model, names) as native_rec, ExactActivationRecorder(hf_model, names) as hf_rec:
                native_out = native_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    output_hidden_states=True,
                    output_attentions=False,
                    use_cache=False,
                )
                hf_out = hf_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    output_hidden_states=True,
                    output_attentions=False,
                    use_cache=False,
                    return_dict=True,
                )
            activation_diffs = compare_activations(native_rec.activations, hf_rec.activations, atol=args.atol, rtol=args.rtol)

    forward_diffs = compare_forward_outputs(native_out, hf_out, atol=args.atol, rtol=args.rtol)
    print_diff_report(forward_diffs, limit=args.diff_limit)
    assert_allclose(forward_diffs, "forward", limit=args.diff_limit)

    if activation_diffs:
        print_diff_report(activation_diffs, limit=args.diff_limit)
        assert_allclose(activation_diffs, "activations", limit=args.diff_limit)

    if not args.no_backward:
        native_model.train()
        hf_model.train()
        native_model.zero_grad(set_to_none=True)
        hf_model.zero_grad(set_to_none=True)

        native_loss = native_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            output_hidden_states=False,
            output_attentions=False,
            use_cache=False,
        )["loss"]
        hf_loss = hf_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            output_hidden_states=False,
            output_attentions=False,
            use_cache=False,
            return_dict=True,
        ).loss

        native_loss.backward()
        hf_loss.backward()
        grad_diffs = compare_gradients(native_model, hf_model, atol=args.grad_atol, rtol=args.grad_rtol)
        print_diff_report(grad_diffs, limit=args.diff_limit)
        assert_allclose(grad_diffs, "gradients", limit=args.diff_limit)

    print("HF official DeepSeek-V3 compatibility check passed")
    print("Installed HF DeepSeek-V3 matches the native reference for the covered state_dict, forward/loss/hidden-state, activation, and gradient paths")
    print("NumPy remains the correctness oracle for native-reference math; Megatron alignment is not covered by this test")


if __name__ == "__main__":
    main()
