"""Standard and numerically corrected cross-entropy losses.

Implements the hard-target fix from Barron, Gnanapragasam & Tschannen,
"A Fix for Softmax and Cross-Entropy" (arXiv:2610.31642), Eqs. 5–7.

The corrected formulation never forms the denominator ``1 + exp(-m)`` by
adding a tiny ``exp(-m)`` to ``1.0``. Instead the target slot is replaced
with the constant ``0``, the margin is computed from the remaining
logits, and the loss is evaluated as ``softplus(-m)`` via ``log1p``.
Autodiff then yields a target gradient equal to the negated sum of the
non-target gradients, so gradients sum to zero past the precision cliff.
"""

from __future__ import annotations

from typing import Dict, Literal, Tuple

import torch
from torch import Tensor, nn

LossName = Literal["standard", "corrected"]

# Precision cliffs reported in Barron et al. (2026), Figure 1(a).
PRECISION_CLIFFS: Dict[str, float] = {
    "bf16": 5.5,
    "fp32": 16.6,
    "fp64": 36.7,
}


def build_loss(name: LossName, *, label_smoothing: float = 0.0) -> nn.Module:
    """Factory used by both LSTM and AST training loops."""
    if name == "standard":
        if label_smoothing < 0.0:
            raise ValueError("label_smoothing must be non-negative.")
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if name == "corrected":
        if label_smoothing != 0.0:
            raise ValueError("Corrected cross-entropy does not support label smoothing.")
        return CorrectedCrossEntropyLoss()
    raise ValueError(f"Unknown loss '{name}'. Expected 'standard' or 'corrected'.")


class CorrectedCrossEntropyLoss(nn.Module):
    """Numerically corrected hard-target cross-entropy (Barron et al., 2026)."""

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        if logits.ndim != 2:
            raise ValueError("Expected logits with shape (batch, num_classes).")
        if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
            raise ValueError("Targets must be a 1-D integer tensor matching the batch size.")
        if targets.dtype not in (torch.int32, torch.int64, torch.long):
            raise ValueError("Targets must be integer class indices.")
        return corrected_cross_entropy(logits, targets).mean()


def corrected_cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """Per-example corrected CE from paper Eq. 6 / JAX listing.

    Returns a tensor of shape ``(batch,)``.
    """
    target_logits = logits.gather(dim=-1, index=targets.unsqueeze(-1))
    is_target = torch.zeros_like(logits, dtype=torch.bool)
    is_target.scatter_(dim=-1, index=targets.unsqueeze(-1), value=True)

    # Exact 0 at the target slot so autodiff attributes g_t = -sum_{j!=t} g_j.
    shifted = torch.where(is_target, torch.zeros_like(logits), logits - target_logits)
    shift_max = shifted.amax(dim=-1, keepdim=True)
    exp_others = torch.where(is_target, torch.zeros_like(shifted), torch.exp(shifted - shift_max))
    other_sum = exp_others.sum(dim=-1)
    # b + log1p(s + expm1(-b)) == log(1 + exp(-m)) with a stable max-shift.
    return shift_max.squeeze(-1) + torch.log1p(other_sum + torch.expm1(-shift_max.squeeze(-1)))


def logit_margins(logits: Tensor, targets: Tensor) -> Tensor:
    """Margin ``m = z_t - logsumexp_{j != t}(z_j)`` for each example."""
    if logits.ndim != 2:
        raise ValueError("Expected logits with shape (batch, num_classes).")
    target_logits = logits.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    masked = logits.clone()
    masked.scatter_(dim=-1, index=targets.unsqueeze(-1), value=float("-inf"))
    return target_logits - torch.logsumexp(masked, dim=-1)


def standard_ce_gradients(logits: Tensor, targets: Tensor) -> Tensor:
    """Analytic ``q - one_hot(t)`` gradients of mean-unnormalized per-example CE."""
    probabilities = torch.softmax(logits, dim=-1)
    gradients = probabilities.clone()
    gradients.scatter_add_(
        dim=-1,
        index=targets.unsqueeze(-1),
        src=torch.full((logits.shape[0], 1), -1.0, dtype=logits.dtype, device=logits.device),
    )
    return gradients


def corrected_ce_gradients(logits: Tensor, targets: Tensor) -> Tensor:
    """Analytic fixed hard-target gradients (paper Eq. 7), summing to zero."""
    with torch.enable_grad():
        working_logits = logits.detach().requires_grad_(True)
        loss = corrected_cross_entropy(working_logits, targets).sum()
        (gradients,) = torch.autograd.grad(loss, working_logits)
    return gradients


def compare_gradient_accuracy(
    logits: Tensor,
    targets: Tensor,
    *,
    reference_dtype: torch.dtype = torch.float64,
) -> Dict[str, float]:
    """Compare fp32 standard/corrected gradients against a high-precision reference."""
    reference_logits = logits.detach().to(dtype=reference_dtype)
    reference_targets = targets.detach()
    reference_grad = standard_ce_gradients(reference_logits, reference_targets)

    working = logits.detach().to(dtype=torch.float32)
    standard_grad = standard_ce_gradients(working, reference_targets).to(dtype=reference_dtype)
    corrected_grad = corrected_ce_gradients(working, reference_targets).to(dtype=reference_dtype)

    def _error(estimated: Tensor) -> Tuple[float, float]:
        delta = estimated - reference_grad
        max_abs = float(delta.abs().max().item())
        frobenius = float(torch.linalg.vector_norm(delta).item())
        return max_abs, frobenius

    standard_max, standard_fro = _error(standard_grad)
    corrected_max, corrected_fro = _error(corrected_grad)
    standard_sum = float(standard_grad.sum(dim=-1).abs().mean().item())
    corrected_sum = float(corrected_grad.sum(dim=-1).abs().mean().item())
    margins = logit_margins(working, reference_targets)
    return {
        "mean_margin": float(margins.mean().item()),
        "max_margin": float(margins.max().item()),
        "fraction_above_fp32_cliff": float((margins > PRECISION_CLIFFS["fp32"]).float().mean().item()),
        "standard_grad_max_abs_error": standard_max,
        "standard_grad_frobenius_error": standard_fro,
        "standard_grad_abs_sum_mean": standard_sum,
        "corrected_grad_max_abs_error": corrected_max,
        "corrected_grad_frobenius_error": corrected_fro,
        "corrected_grad_abs_sum_mean": corrected_sum,
    }
