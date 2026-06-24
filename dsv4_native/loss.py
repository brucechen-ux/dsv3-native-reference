import torch
import torch.nn.functional as F


def causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """Next-token causal LM loss.

    logits: [B, S, V]
    labels: [B, S]

    Uses logits[:, :-1, :] to predict labels[:, 1:].
    """
    if logits.dim() != 3:
        raise ValueError(f"logits should be [B, S, V], got {tuple(logits.shape)}")
    if labels.dim() != 2:
        raise ValueError(f"labels should be [B, S], got {tuple(labels.shape)}")
    if logits.shape[:2] != labels.shape:
        raise ValueError(f"logits/labels sequence shape mismatch: {logits.shape[:2]} vs {labels.shape}")

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.view(-1),
        ignore_index=ignore_index,
        reduction=reduction,
    )
