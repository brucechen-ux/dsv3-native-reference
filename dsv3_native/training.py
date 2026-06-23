import random
from typing import Dict, Any, Optional

import torch

from .model import DSV3ForCausalLM


def configure_determinism(deterministic: bool = False) -> None:
    """Configure PyTorch knobs useful for precision alignment."""

    if hasattr(torch.backends, "cuda"):
        matmul_backend = getattr(torch.backends.cuda, "matmul", None)
        if matmul_backend is not None and hasattr(matmul_backend, "fp32_precision"):
            matmul_backend.fp32_precision = "ieee"
        elif matmul_backend is not None:
            matmul_backend.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        conv_backend = getattr(torch.backends.cudnn, "conv", None)
        if conv_backend is not None and hasattr(conv_backend, "fp32_precision"):
            conv_backend.fp32_precision = "ieee"
        else:
            torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        if deterministic:
            torch.backends.cudnn.deterministic = True

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    configure_determinism(deterministic=deterministic)


def build_adamw(
    model: torch.nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    betas=(0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
    )


def grad_global_norm(model: torch.nn.Module) -> torch.Tensor:
    total = None
    for p in model.parameters():
        if p.grad is None:
            continue
        value = p.grad.detach().float().pow(2).sum()
        total = value if total is None else total + value

    if total is None:
        return torch.tensor(0.0)
    return total.sqrt()


def train_step(
    model: DSV3ForCausalLM,
    batch: Dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    grad_clip: Optional[float] = None,
) -> Dict[str, Any]:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch.get("attention_mask"),
        labels=batch["labels"],
    )
    loss = outputs["loss"]
    if loss is None:
        raise RuntimeError("train_step expected model outputs to include a loss")
    loss.backward()

    before_clip_norm = grad_global_norm(model).detach()

    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    after_clip_norm = grad_global_norm(model).detach()
    optimizer.step()

    return {
        "loss": loss.detach(),
        "logits": outputs["logits"].detach(),
        "grad_norm_before_clip": before_clip_norm,
        "grad_norm_after_clip": after_clip_norm,
    }
