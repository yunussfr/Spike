"""Continuous two-axis readout with immediate REINFORCE feedback."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class VelocityScale:
    mean: Tensor
    std: Tensor

    @classmethod
    def fit(cls, y: Tensor) -> "VelocityScale":
        std = y.std(dim=0, unbiased=False)
        if not (torch.isfinite(y).all() and torch.isfinite(std).all() and (std > 0).all()):
            raise ValueError("Day-0 training velocities must be finite and vary along both axes")
        return cls(y.mean(dim=0), std)

    def encode(self, y: Tensor) -> Tensor:
        return (y - self.mean) / self.std

    def decode(self, y: Tensor) -> Tensor:
        return self.mean + y * self.std


@dataclass(frozen=True)
class ReinforceStream:
    actions: Tensor
    proposals: Tensor
    weight: Tensor


@dataclass(frozen=True)
class RLNLMSConfig:
    mu: float = 1.0e-3
    anchor_rate: float = 5.0e-5
    sigma_start: float = 0.1
    sigma_end: float = 0.07
    baseline_rate: float = 0.01
    eps: float = 1.0e-6

    def __post_init__(self) -> None:
        positive = (self.mu, self.sigma_start, self.sigma_end, self.baseline_rate, self.eps)
        if not all(math.isfinite(value) and value > 0 for value in positive):
            raise ValueError("RL-NLMS rates, noise scales and epsilon must be finite and positive")
        if not 0.0 <= self.anchor_rate <= 1.0 or self.baseline_rate > 1.0:
            raise ValueError("RL-NLMS anchor and baseline rates must not exceed one")
        if self.sigma_end > self.sigma_start:
            raise ValueError("RL-NLMS exploration noise must not increase during annealing")


@torch.no_grad()
def stream_rl_nlms(
    readout: nn.Linear,
    features: Tensor,
    axis_feedback: Callable[[int, Tensor], Tensor],
    cfg: RLNLMSConfig,
    seed: int,
) -> ReinforceStream:
    """Normalize the per-axis Gaussian policy step and anchor both rows to their Day-0 weights."""
    anchor = readout.weight.detach()
    weight = anchor.clone()
    rng = torch.Generator(device=features.device).manual_seed(seed)
    sigma = torch.linspace(
        cfg.sigma_start, cfg.sigma_end, len(features), device=features.device, dtype=features.dtype,
    )
    noise = torch.randn(
        (len(features), readout.out_features), generator=rng, device=features.device, dtype=features.dtype,
    ) * sigma[:, None]
    inverse_variance = sigma.square().reciprocal()
    inverse_energy = (features.square().sum(dim=1) + cfg.eps).reciprocal()
    actions = torch.empty_like(noise)
    proposals = torch.empty_like(noise)
    baseline = noise.new_zeros(readout.out_features)
    for step, z in enumerate(features.unbind()):
        proposal = F.linear(z, weight, readout.bias)
        perturbation = noise[step]
        action = proposal + perturbation
        proposals[step], actions[step] = proposal, action

        cost = axis_feedback(step, action)
        if cost.shape != baseline.shape or not torch.isfinite(cost).all():
            raise ValueError(f"Expected one finite cost per axis at step {step}")
        # Compare against the EMA before the current action. Apply the anchor to W_t.
        advantage = baseline - cost
        score = advantage * perturbation * inverse_variance[step] * inverse_energy[step]
        weight.lerp_(anchor, cfg.anchor_rate)
        weight.addr_(score, z, alpha=cfg.mu)
        baseline.add_(advantage, alpha=-cfg.baseline_rate)
    return ReinforceStream(actions, proposals, weight)


@torch.no_grad()
def stream_reinforce(
    readout: nn.Linear,
    features: Tensor,
    *,
    feedback: Callable[[int, Tensor], float] | None = None,
    axis_feedback: Callable[[int, Tensor], Tensor] | None = None,
    sigma: float,
    rate: float,
    baseline_rate: float,
    seed: int,
) -> ReinforceStream:
    """Use one shared cost or one cost contribution per axis to adapt a private readout."""
    weight = readout.weight.detach().clone()
    if feedback is not None and axis_feedback is not None:
        raise ValueError("Choose shared-cost or axis-wise feedback")
    if feedback is None and axis_feedback is None:
        proposals = readout(features)
        return ReinforceStream(proposals, proposals, weight)
    if not all(map(math.isfinite, (sigma, rate, baseline_rate))) or min(sigma, rate) <= 0:
        raise ValueError("REINFORCE requires finite, positive sigma and rate")
    if not 0.0 < baseline_rate <= 1.0:
        raise ValueError("REINFORCE baseline_rate must be in (0, 1]")

    rng = torch.Generator(device=features.device).manual_seed(seed)
    noise = torch.randn(
        (len(features), readout.out_features), generator=rng, device=features.device, dtype=features.dtype,
    ) * sigma
    proposals = torch.empty_like(noise)
    actions = torch.empty_like(noise)
    baseline = 0.0
    axis_baseline = noise.new_zeros(readout.out_features)
    inverse_variance = 1.0 / sigma**2
    for step, z in enumerate(features.unbind()):
        proposal = F.linear(z, weight, readout.bias)
        perturbation = noise[step]
        action = proposal + perturbation
        proposals[step], actions[step] = proposal, action

        # Score function of N(W z + bias, sigma^2 I). Descend cost, so the step has a minus sign.
        if axis_feedback is not None:
            axis_cost = axis_feedback(step, action)
            if axis_cost.shape != axis_baseline.shape or not torch.isfinite(axis_cost).all():
                raise ValueError(f"Expected one finite cost per axis at step {step}")
            advantage = axis_cost - axis_baseline
            weight.addr_(perturbation * advantage, z, alpha=-rate * inverse_variance)
            axis_baseline.add_(advantage, alpha=baseline_rate)
        else:
            cost = float(feedback(step, action))
            if not math.isfinite(cost):
                raise ValueError(f"Non-finite scalar cost at step {step}")
            weight.addr_(perturbation, z, alpha=-rate * (cost - baseline) * inverse_variance)
            baseline += baseline_rate * (cost - baseline)
    return ReinforceStream(actions, proposals, weight)
