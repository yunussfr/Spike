"""Causal 4 ms motor decoders for the cross-day architecture comparison."""

import math

import torch
from torch import nn
from torch.nn import functional as F


RATE_WINDOWS = (5, 20, 50)


def causal_rates(x: torch.Tensor) -> torch.Tensor:
    """Trailing rates [batch, time, channel, scale], including the current bin."""
    cumulative = F.pad(x.float().cumsum(dim=1), (0, 0, 1, 0))
    rates = []
    for window in RATE_WINDOWS:
        prefix = F.pad(cumulative, (0, 0, window - 1, 0))
        rates.append((cumulative[:, 1:] - prefix[:, :x.shape[1]]) / window)
    return torch.stack(rates, dim=-1)


def direction_profile(rate: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Channel correlations with the four half-wave rectified velocity components."""
    directions = torch.cat((y.relu(), (-y).relu()), dim=-1)
    rate = rate - rate.mean(dim=0)
    directions = directions - directions.mean(dim=0)
    scale = rate.square().mean(dim=0).sqrt().clamp_min(0.01)
    scale_y = directions.square().mean(dim=0).sqrt().clamp_min(1e-5)
    return (rate / scale).T @ (directions / scale_y) / len(rate)


def activity_profile(rate: torch.Tensor) -> torch.Tensor:
    """Unlabeled per-channel descriptors of 80 ms firing-rate windows."""
    mean = rate.mean(dim=0)
    centered = rate - mean
    std = centered.square().mean(dim=0).sqrt().clamp_min(0.01)
    population = centered.mean(dim=1, keepdim=True)
    lag = (centered[:-1] * centered[1:]).mean(dim=0) / std.square()
    coactivity = (centered * population).mean(dim=0) / (std * population.square().mean().sqrt().clamp_min(0.01))
    return torch.stack(((20 * mean).log1p() / 3, (20 * std).log1p() / 3, lag, coactivity), dim=-1)


class TemporalConv(nn.Module):
    history = 126

    def __init__(self, channels: int, width: int) -> None:
        super().__init__()
        self.input = nn.Linear(channels * len(RATE_WINDOWS), width)
        self.layers = nn.ModuleList(
            nn.Conv1d(width, width, 3, dilation=dilation)
            for dilation in (1, 2, 4, 8, 16, 32)
        )

    def forward(self, x: torch.Tensor, profile: torch.Tensor) -> torch.Tensor:
        z = self.input(x.flatten(-2)).transpose(1, 2)
        for layer in self.layers:
            z = z + F.gelu(layer(F.pad(z, (2 * layer.dilation[0], 0))))
        return z.transpose(1, 2)


class LocalAttention(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.project = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                 nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, steps, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(batch, steps, 3, 4, width // 4)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.project(attended.transpose(1, 2).reshape(batch, steps, width))
        return x + self.mlp(x)


class ProfileTransformer(nn.Module):
    """Compact set attention with context-derived keys and live rate values."""

    history = 126

    def __init__(self, width: int) -> None:
        super().__init__()
        self.keys = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 8))
        self.input = nn.Linear(8 * len(RATE_WINDOWS), width)
        self.layers = nn.ModuleList(LocalAttention(width) for _ in range(2))
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor, profile: torch.Tensor) -> torch.Tensor:
        weights = self.keys(4 * profile).softmax(dim=1).transpose(1, 2).contiguous()
        # One learned set reduction per slot, independent of channel order.
        rates = x.transpose(1, 2).flatten(2)
        slots = (weights @ rates).reshape(x.shape[0], 8, x.shape[1], x.shape[-1])
        z = self.input(slots.transpose(1, 2).flatten(-2))
        steps = torch.arange(x.shape[1], device=x.device)
        lag = steps[:, None] - steps[None, :]
        mask = (lag >= 0) & (lag <= self.history // len(self.layers))
        for layer in self.layers:
            z = layer(z, mask)
        return self.norm(z)


class SpikingEncoder(nn.Module):
    """Feed-forward spiking encoder with finite exponential filters and surrogate gradients."""

    history = 110

    def __init__(self, channels: int, width: int) -> None:
        super().__init__()
        self.input = nn.Linear(channels * len(RATE_WINDOWS), width)
        self.threshold = nn.Parameter(torch.full((width,), 0.2))
        tau = torch.linspace(math.log(3), math.log(23), width).exp()
        kernel = torch.exp(-torch.arange(80, -1, -1)[None] / tau[:, None])
        self.register_buffer("membrane", (kernel / kernel.sum(dim=1, keepdim=True))[:, None])
        output = torch.exp(-torch.arange(30, -1, -1).float() / 8)
        self.register_buffer("output", (output / output.sum()).expand(width, 1, -1).contiguous())

    def forward(self, x: torch.Tensor, profile: torch.Tensor) -> torch.Tensor:
        current = self.input(x.flatten(-2)).transpose(1, 2)
        membrane = F.conv1d(F.pad(current, (80, 0)), self.membrane, groups=current.shape[1])
        voltage = membrane - self.threshold[None, :, None]
        soft = voltage / (1 + voltage.abs())
        hard = (voltage > 0).to(voltage.dtype)
        spikes = hard + (soft - soft.detach())
        return F.conv1d(F.pad(spikes, (30, 0)), self.output, groups=current.shape[1]).transpose(1, 2)


class Decoder(nn.Module):
    def __init__(self, name: str, channels: int, width: int) -> None:
        super().__init__()
        if name == "tcn":
            self.encoder = TemporalConv(channels, width)
        elif name in ("profile_transformer", "context_transformer"):
            self.encoder = ProfileTransformer(width)
        elif name == "spiking_corinfomax":
            self.encoder = SpikingEncoder(channels, width)
        else:
            raise ValueError(f"Unknown decoder {name}")
        self.readout = nn.Linear(width, 2)

    def forward(self, x: torch.Tensor, profile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(x, profile)
        return self.readout(hidden), hidden


def corinfomax(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Match noisy views and reward covariance volume of their pooled spike traces."""
    pooled = [view[:, ::16].flatten(0, 1).float() for view in (first, second)]
    eye = torch.eye(first.shape[-1], device=first.device)
    log_volumes = []
    for view in pooled:
        centered = view - view.mean(dim=0)
        covariance = centered.T @ centered / len(view)
        log_volumes.append(torch.linalg.slogdet(covariance + 0.01 * eye).logabsdet / len(eye))
    return F.mse_loss(*pooled) - 0.05 * torch.stack(log_volumes).mean()
