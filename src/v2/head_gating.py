"""Per-axis convex mixing of frozen readout heads with delayed supervised feedback."""

from dataclasses import dataclass

import torch
from torch import Tensor


def project_simplex(weights: Tensor) -> Tensor:
    """Project the weights of each output axis onto the probability simplex."""
    ordered = weights.sort(dim=0, descending=True).values
    count = torch.arange(1, weights.shape[0] + 1, device=weights.device, dtype=weights.dtype)[:, None]
    cutoff = (ordered.cumsum(0) - 1) / count
    last = (ordered > cutoff).sum(0, keepdim=True) - 1
    return (weights - cutoff.gather(0, last)).clamp_min(0)


@dataclass(frozen=True)
class GatingResult:
    prediction: Tensor
    head_weights: Tensor
    bias: Tensor


@torch.no_grad()
def stream_head_gating(
    heads: Tensor, target: Tensor, *, delay_steps: int, rate: float,
    adapt_weights: bool, adapt_bias: bool, eps: float = 1.0e-6,
) -> GatingResult:
    """Predict with frozen heads and process each label only after its delay."""
    if delay_steps < 0 or rate <= 0 or eps <= 0:
        raise ValueError("Nonnegative delay and positive learning rate/epsilon required")
    _, n_heads, n_axes = heads.shape
    weights = heads.new_full((n_heads, n_axes), 1.0 / n_heads)
    bias = heads.new_zeros(n_axes)
    average = heads.mean(1)
    centered = heads - average.unsqueeze(1)
    # The two gating variants use the same augmented norm to isolate the bias update.
    norm = 1.0 + centered.square().sum(1) if adapt_weights else torch.ones_like(average)
    predictions = torch.empty_like(average)
    for t, features in enumerate(centered.unbind()):
        predictions[t] = average[t] + (features * weights).sum(0) + bias
        old = t - delay_steps
        if old < 0:
            continue
        old_features = centered[old]
        estimate = average[old] + (old_features * weights).sum(0) + bias
        delta = rate * (target[old] - estimate) / (norm[old] + eps)
        if adapt_weights:
            weights = project_simplex(weights + delta * old_features)
        if adapt_bias:
            bias.add_(delta)
    return GatingResult(predictions, weights, bias)
