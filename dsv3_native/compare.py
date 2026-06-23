from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple, Union

import torch


@dataclass
class TensorDiff:
    name: str
    shape_a: Tuple[int, ...]
    shape_b: Tuple[int, ...]
    max_abs: float
    mean_abs: float
    max_rel: float
    allclose: bool
    status: str = "ok"


@dataclass
class StateDictDiffReport:
    missing_keys: List[str]
    unexpected_keys: List[str]
    tensor_diffs: List[TensorDiff]

    @property
    def allclose(self) -> bool:
        return (
            not self.missing_keys
            and not self.unexpected_keys
            and all(diff.allclose for diff in self.tensor_diffs)
        )

    @property
    def worst_diff(self) -> Optional[TensorDiff]:
        if not self.tensor_diffs:
            return None
        return max(self.tensor_diffs, key=lambda item: item.max_abs)


def compare_tensors(
    a: torch.Tensor,
    b: torch.Tensor,
    name: str = "tensor",
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> TensorDiff:
    if a.shape != b.shape:
        return TensorDiff(
            name,
            tuple(a.shape),
            tuple(b.shape),
            float("inf"),
            float("inf"),
            float("inf"),
            False,
            status="shape_mismatch",
        )

    aa = a.detach().float().cpu()
    bb = b.detach().float().cpu()
    diff = (aa - bb).abs()
    denom = bb.abs().clamp_min(1e-12)
    rel = diff / denom

    return TensorDiff(
        name=name,
        shape_a=tuple(a.shape),
        shape_b=tuple(b.shape),
        max_abs=float(diff.max().item()) if diff.numel() else 0.0,
        mean_abs=float(diff.mean().item()) if diff.numel() else 0.0,
        max_rel=float(rel.max().item()) if rel.numel() else 0.0,
        allclose=bool(torch.allclose(aa, bb, atol=atol, rtol=rtol)),
    )


def compare_state_dicts(
    state_a: Dict[str, torch.Tensor],
    state_b: Dict[str, torch.Tensor],
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> StateDictDiffReport:
    keys_a = set(state_a.keys())
    keys_b = set(state_b.keys())
    missing_keys = sorted(keys_a - keys_b)
    unexpected_keys = sorted(keys_b - keys_a)
    results = []

    for key in sorted(keys_a & keys_b):
        results.append(compare_tensors(state_a[key], state_b[key], key, atol=atol, rtol=rtol))

    return StateDictDiffReport(
        missing_keys=missing_keys,
        unexpected_keys=unexpected_keys,
        tensor_diffs=results,
    )


def print_diff_report(diffs: Union[List[TensorDiff], StateDictDiffReport], limit: int = 20) -> None:
    if isinstance(diffs, StateDictDiffReport):
        if diffs.missing_keys:
            print("missing_keys:")
            for key in diffs.missing_keys[:limit]:
                print(f"  {key}")
        if diffs.unexpected_keys:
            print("unexpected_keys:")
            for key in diffs.unexpected_keys[:limit]:
                print(f"  {key}")
        items = diffs.tensor_diffs
    else:
        items = diffs

    diffs_sorted = sorted(items, key=lambda x: x.max_abs, reverse=True)
    print(f"{'name':70s} {'max_abs':>12s} {'mean_abs':>12s} {'max_rel':>12s} {'ok':>5s} {'status':>16s}")
    print("-" * 120)
    for item in diffs_sorted[:limit]:
        print(
            f"{item.name[:70]:70s} {item.max_abs:12.5e} {item.mean_abs:12.5e} "
            f"{item.max_rel:12.5e} {str(item.allclose):>5s} {item.status:>16s}"
        )


class ActivationRecorder:
    """Simple forward-hook activation recorder.

    Example:
        recorder = ActivationRecorder(model, patterns=["layers.0", "lm_head"])
        with recorder:
            outputs = model(input_ids)
        print(recorder.activations.keys())
    """

    def __init__(
        self,
        model: torch.nn.Module,
        patterns: Optional[List[str]] = None,
        detach_cpu: bool = True,
    ):
        self.model = model
        self.patterns = patterns or []
        self.detach_cpu = detach_cpu
        self.handles = []
        self.activations: Dict[str, Any] = {}

    def _match(self, name: str) -> bool:
        if not self.patterns:
            return True
        return any(pattern in name for pattern in self.patterns)

    def _hook(self, name: str):
        def fn(module, inputs, output):
            value = output
            if isinstance(output, dict):
                value = {k: self._pack(v) for k, v in output.items()}
            elif isinstance(output, (tuple, list)):
                value = [self._pack(v) for v in output]
            else:
                value = self._pack(output)
            self.activations[name] = value
        return fn

    def _pack(self, x):
        if torch.is_tensor(x):
            y = x.detach()
            return y.cpu() if self.detach_cpu else y
        if isinstance(x, dict):
            return {k: self._pack(v) for k, v in x.items()}
        if isinstance(x, tuple):
            return tuple(self._pack(v) for v in x)
        if isinstance(x, list):
            return [self._pack(v) for v in x]
        return x

    def __enter__(self):
        for name, module in self.model.named_modules():
            if name and self._match(name):
                self.handles.append(module.register_forward_hook(self._hook(name)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
