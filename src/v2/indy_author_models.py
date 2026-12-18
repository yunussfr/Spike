"""Bind pinned APST and SPINT modules to Spike's chronological 4 ms windows."""

import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


AUTHOR_STRIDE = 5
AUTHOR_CONTEXT = 50


def author_bins(x: torch.Tensor) -> torch.Tensor:
    """20 ms trailing averages at 0, 5, 10, …; no output sees a later 4 ms bin."""
    x = x.transpose(1, 2)
    return F.avg_pool1d(F.pad(x, (AUTHOR_STRIDE - 1, 0)), AUTHOR_STRIDE, AUTHOR_STRIDE).transpose(1, 2)


def hold_to_spike_grid(x: torch.Tensor, length: int) -> torch.Tensor:
    return x.repeat_interleave(AUTHOR_STRIDE, dim=1)[:, :length]


def source_context(x: torch.Tensor, velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Source train only. Use isolated two-second support windows and directional OLS."""
    span, count = 500, 33
    starts = torch.linspace(0, len(x) - span, count).long()
    support = author_bins(x[starts[:, None] + torch.arange(span)])
    x_block = x[:len(x) // 25 * 25].reshape(-1, 25, x.shape[-1]).mean(dim=1)
    v_block = velocity[:len(x_block) * 25].reshape(-1, 25, 2).mean(dim=1)
    speed = v_block.norm(dim=1)
    moving = speed >= speed.quantile(0.5).clamp_min(1e-5)
    direction = v_block[moving] / speed[moving, None]
    design = F.pad(direction, (1, 0), value=1)
    baseline, *ab = torch.linalg.lstsq(design, x_block[moving]).solution
    a, b = ab
    return support, torch.stack((a, b, torch.hypot(a, b), baseline), dim=-1)


class AuthorAPST(nn.Module):
    """Author E0/profile encoder and RIFT decoder with a source-only profile bank."""

    def __init__(self, upstream: Path, seed: int) -> None:
        super().__init__()
        sys.path.insert(0, str(upstream / "apst" / "src"))
        from apst.dandi_subc.model import ProfileEncoder
        from apst.models.decoder import RiftDecoder

        self.identity = ProfileEncoder("dual_site", enable_film=True, seed=seed)
        self.decoder = RiftDecoder("m2", context_bins=AUTHOR_CONTEXT, seed=seed)

    @property
    def readout(self) -> nn.Module:
        return self.decoder.readout

    def encode_context(self, activity: torch.Tensor, profile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e0 = torch.stack([self.identity(a, p) for a, p in zip(activity, profile)])
        return e0, profile

    def forward(self, x: torch.Tensor, context: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        e0, profile = context
        keep = torch.ones_like(profile[..., 0], dtype=torch.bool)
        tokens = self.decoder._batched_proj_add_frontend(x, e0, profile, keep)
        hidden = self.decoder.final_norm(self.decoder.temporal(tokens))
        return self.readout(hidden), hidden


class AuthorSPINT(nn.Module):
    """Author SPINT encoder and attention, evaluated over rolling causal windows."""

    def __init__(self, upstream: Path) -> None:
        super().__init__()
        path = upstream / "spint" / "src" / "models" / "components" / "spint.py"
        spec = importlib.util.spec_from_file_location("author_spint", path)
        if spec is None or spec.loader is None:
            raise ImportError(path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.SpintModel(512, 2, AUTHOR_CONTEXT, num_heads=64, num_layers=1, num_id_layers=3,
                                       tf_drop_rate=0.1, dynamic_dropout=False)
        self.model.fc_id_in[0].initialize_parameters(torch.zeros(1, 100))

    @property
    def readout(self) -> nn.Module:
        return self.model.fc_out

    def encode_context(self, activity: torch.Tensor, profile: torch.Tensor) -> torch.Tensor:
        return self.model.fc_id_out(self.model.fc_id_in(activity.transpose(-1, -2)).mean(dim=1))

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time, channels = x.shape
        first, activation, second = self.model.fc_in
        # The first author linear map on every rolling window is a shared causal convolution.
        inputs = x.transpose(1, 2).reshape(batch * channels, 1, time)
        conv = F.conv1d(F.pad(inputs, (AUTHOR_CONTEXT - 1, 0)), first.weight[:, None], first.bias)
        conv = conv.reshape(batch, channels, -1, time).permute(0, 3, 1, 2)
        # Projection is linear up to this addition, so contexts are projected once per channel.
        identity = F.linear(context, first.weight).unsqueeze(1)
        values = second(activation(conv + identity)).flatten(0, 1)
        query = self.model.fc_in(self.model.rep).expand(batch * time, -1, -1)
        for layer in self.model.transformer.layers:
            q = layer.norm1(query)
            keys = layer.norm1(values)
            attended, _ = layer.cross_attn(q, keys, keys, need_weights=False)
            query = query + layer.dropout(attended)
            query = query + layer.dropout(layer.ffn(layer.norm2(query)))
        prediction = F.linear(query, self.readout.weight[-1:], self.readout.bias[-1:]).squeeze(-1)
        return prediction.reshape(batch, time, 2), query.reshape(batch, time, -1)
