"""Small SNN and isolated causal G0/Banditron evaluation for the Indy pilot."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from src.v2.input_v9 import g0_apply, g0_block, g0_ref


@dataclass(frozen=True)
class VelocityBins:
    centers: Tensor  # [2, K], one row per axis

    @classmethod
    def fit(cls, y: Tensor, n_classes: int) -> "VelocityBins":
        lo, hi = y.amin(0), y.amax(0)
        if not bool(torch.isfinite(y).all()) or bool((lo >= hi).any()):
            raise ValueError("Day-0 training velocities must be finite and vary along both axes")
        fractions = (torch.arange(n_classes, device=y.device, dtype=y.dtype) + 0.5) / n_classes
        return cls(lo[:, None] + (hi - lo)[:, None] * fractions)

    def encode(self, y: Tensor) -> Tensor:
        # Midpoints between centers are bin edges. Nearest-center mapping also clips the tails.
        return (y.unsqueeze(-1) - self.centers).abs().argmin(dim=-1)

    def decode(self, labels: Tensor) -> Tensor:
        return self.centers[torch.arange(2, device=labels.device), labels]


class _ArctanSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voltage: Tensor) -> Tensor:
        ctx.save_for_backward(voltage)
        return (voltage > 0).to(voltage.dtype)

    @staticmethod
    def backward(ctx, grad: Tensor) -> Tensor:
        (voltage,) = ctx.saved_tensors
        return grad / (1.0 + (math.pi * voltage).square())


def lif_trace(current: Tensor, beta: float, threshold: float, *, spikes: bool) -> Tensor:
    """Time-major current. Reset uses the previous spike, including for the output layer."""
    voltage = torch.zeros_like(current[0])
    fire = torch.zeros_like(voltage)
    out = []
    for step in current.unbind():
        voltage = beta * voltage + step - threshold * fire.detach()
        fire = _ArctanSpike.apply(voltage - threshold) if torch.is_grad_enabled() else (voltage > threshold).to(step.dtype)
        out.append(fire if spikes else voltage)
    return torch.stack(out)


class PilotSNN(nn.Module):
    def __init__(self, n_inputs: int, cfg: dict, dt_ms: float, *, continuous: bool = False) -> None:
        super().__init__()
        n_hidden = int(cfg["hidden"])
        self.n_classes = None if continuous else int(cfg["classes"])
        self.h1 = nn.Linear(n_inputs, n_hidden)
        self.h2 = nn.Linear(n_hidden, n_hidden)
        self.readout = nn.Linear(n_hidden, 2 if continuous else 2 * int(cfg["classes"]))
        self.dropout = nn.Dropout(float(cfg["dropout"]))
        self.beta = math.exp(-dt_ms / float(cfg["tau_ms"]))
        self.threshold = float(cfg["threshold"])

    def features(self, x: Tensor) -> Tensor:
        h1 = self.dropout(lif_trace(self.h1(x), self.beta, self.threshold, spikes=True))
        return self.dropout(lif_trace(self.h2(h1), self.beta, self.threshold, spikes=True))

    def forward(self, x: Tensor) -> Tensor:
        current = self.readout(self.features(x))
        if self.n_classes is None:
            return current
        voltage = lif_trace(current, self.beta, self.threshold, spikes=False)
        return voltage.unflatten(-1, (2, self.n_classes))


def g0_input(x: Tensor, day0_train: Tensor, cfg9: dict, dt_ms: float, block_steps: int) -> Tensor:
    """Adapt binary channel values with the state from previous blocks only."""
    if len(day0_train) < 2 * block_steps:
        raise ValueError("G0 needs at least two complete Day-0 training blocks")
    ref = g0_ref(day0_train, [], block_steps, dt_ms, cfg9)
    m, l0 = ref.m0[None, :], ref.v0.log()[None, :]
    l, pm, pl = l0, ref.P0m[None, :], ref.P0l[None, :]
    kick, active = x.new_zeros((1, 1)), x.new_ones((1, 1))
    ls_floor = float(cfg9["g0"]["ls_floor"])
    out = []
    for block in x.split(block_steps):
        transformed, _, _ = g0_apply(block, m, l, ref.m0, l0)
        out.append(transformed)
        if len(block) == block_steps:
            m, l, pm, pl = g0_block(
                m, l, pm, pl, block.mean(0, keepdim=True), (block - m).square().mean(0, keepdim=True),
                ref, block_steps, kick, ls_floor, active,
            )
    return torch.cat(out)


def banditron_update(
    weight: Tensor, features: Tensor, greedy: Tensor, action: Tensor, correct: Tensor, epsilon: float, rate: float,
) -> None:
    """Equations 4 and 5, independently for the two axes. The bit is true for a correct action."""
    axes = torch.arange(weight.shape[0], device=weight.device)
    probability = (1.0 - epsilon) * (action == greedy) + epsilon / weight.shape[1]
    weight[axes, greedy] -= rate * features
    weight[axes, action] += (rate * correct / probability).unsqueeze(1) * features


@dataclass(frozen=True)
class StreamResult:
    action: Tensor
    greedy: Tensor
    weights: Tensor  # [2, K, hidden], private copy


@torch.no_grad()
def stream_readout(
    model: PilotSNN,
    features: Tensor,
    *,
    feedback: Callable[[int, Tensor], Tensor] | None = None,
    epsilon: float = 0.1,
    rate: float = 0.001,
    seed: int = 0,
) -> StreamResult:
    """Play frozen hidden spikes in order. The callback can return one correctness bit per axis."""
    if model.n_classes is None:
        raise ValueError("Banditron requires a discrete readout")
    if feedback is not None and (not 0.0 < epsilon <= 1.0 or rate <= 0.0):
        raise ValueError("Banditron requires 0 < epsilon <= 1 and a positive update rate")
    weight = model.readout.weight.detach().clone().unflatten(0, (2, model.n_classes))
    if feedback is None:
        voltage = lif_trace(model.readout(features), model.beta, model.threshold, spikes=False)
        greedy = voltage.unflatten(-1, (2, model.n_classes)).argmax(-1)
        return StreamResult(greedy, greedy, weight)

    rng = torch.Generator(device=features.device).manual_seed(seed)
    shape = (len(features), 2)
    explore = torch.rand(shape, device=features.device, generator=rng) < epsilon
    random_classes = torch.randint(model.n_classes, shape, device=features.device, generator=rng)
    actions = torch.empty_like(random_classes)
    greedy_actions = torch.empty_like(actions)
    bias = model.readout.bias.detach()
    voltage = torch.zeros_like(bias)
    fire = torch.zeros_like(voltage)
    flat_weight = weight.flatten(0, 1)
    for step, hidden in enumerate(features.unbind()):
        voltage = model.beta * voltage + flat_weight.mv(hidden) + bias - model.threshold * fire
        fire = (voltage > model.threshold).to(voltage.dtype)
        greedy = voltage.view_as(weight[:, :, 0]).argmax(1)
        action = torch.where(explore[step], random_classes[step], greedy)
        greedy_actions[step], actions[step] = greedy, action
        correct = feedback(step, action)
        banditron_update(weight, hidden, greedy, action, correct, epsilon, rate)
    return StreamResult(actions, greedy_actions, weight)
