"""TemporalBackbone (ARCHITECTURE.md §12.4): hızlı/yavaş alt-popülasyonlu, çevrimdışı eğitilen zamansal omurga.

N nöronun ilk yarısı hızlı (τ_mem ∈ tau_mem_fast_ms), ikinci yarısı yavaş (τ_mem ∈ tau_mem_slow_ms).
τ = τ_min + (τ_max − τ_min)·σ(λ), λ öğrenilir; τ her zaman kendi aralığında kalır.

Modlar:
  plif        I = α_syn·I + W_in·x + W_rec·s(t−1)
              V = β·V + (1−β)·I − ϑ·s(t−1)                   yumuşak sıfırlama, s(t−1) ile (snnTorch Leaky ile aynı biçim)
              s = H(V − ϑ)                                     geri yönde hızlı-sigmoid surrogate
  spiking_gru z, r, h̃ GRU kapıları; V = (1−z)·V + z·h̃ − ϑ·s(t−1); dışarıya yalnızca ikili s
  tau_gru     aynı kapılar, eşiksiz; çıktı sürekli V (üst sınır kontrolü, KV7'den muaf)

KV1: parametreler yalnızca çevrimdışı gradyanla öğrenilir. Çevrimiçi (eval) değişebilenler ϑ (`homeostasis_update`)
ve plif'te W_in'dir (KR-044, §12.13). W_in güncellemesi omurganın içinde değil akışta (`src/v2/online.py`) yapılır:
`step(x, w_in=..., theta=...)` akış başına (koşul başına) W_in ve ϑ kopyasıyla çalışır, parametrelere dokunmaz.
"""

import math
from typing import Any

import torch
from torch import nn

MODES = ("plif", "spiking_gru", "tau_gru")
TOPOLOGIES = ("dense", "single_lowrank", "hier_2layer")


class FastSigmoidSpike(torch.autograd.Function):
    """İleri: H(v); geri: 1 / (1 + k|v|)² (Zenke & Ganguli 2018)."""

    @staticmethod
    def forward(ctx: Any, v: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.save_for_backward(v)
        ctx.scale = scale
        return (v >= 0.0).to(v.dtype)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        (v,) = ctx.saved_tensors
        return grad / (1.0 + ctx.scale * v.abs()) ** 2, None


def spike_fn(v: torch.Tensor, scale: float) -> torch.Tensor:
    return FastSigmoidSpike.apply(v, scale)


class TemporalBackbone(nn.Module):
    def __init__(self, input_dim: int, cfg: dict[str, Any], dt_ms: float, mode: str | None = None) -> None:
        super().__init__()
        b = cfg                                                              # cfg["backbone"]
        self.mode = mode or b["mode"]
        if self.mode not in MODES:
            raise ValueError(f"bilinmeyen omurga modu: {self.mode}")
        self.topology = str(b.get("topology", "dense"))
        if self.topology not in TOPOLOGIES:
            raise ValueError(f"bilinmeyen topoloji: {self.topology}")
        if self.topology != "dense" and self.mode != "plif":
            raise ValueError(f"topoloji {self.topology!r} yalnızca plif modunda desteklenir")

        if self.topology == "hier_2layer":
            n_fast = int(b["n_fast"])
            n_slow = int(b["n_slow"])
            N = n_fast + n_slow
            self.n_fast, self.n_slow = n_fast, n_slow
            self.half = n_fast
        else:
            N = int(b["N"])
            if self.topology == "dense" and N % 2:
                raise ValueError("backbone.N çift olmalı (yarı hızlı, yarı yavaş)")
            self.half = N // 2
            self.n_fast, self.n_slow = self.half, N - self.half
        self.C, self.N = input_dim, N
        self.dt = dt_ms
        self.surrogate_scale = b["surrogate_scale"]
        h = b["homeostasis"]
        self.target_rate, self.homeo_lr, self.rate_decay = h["target_rate"], h["lr"], h["rate_decay"]
        self.theta_min, self.theta_max = h["theta_min"], h["theta_max"]
        self.drop = nn.Dropout(b["dropout"])

        tau_init_mode = str(b.get("tau_init_mode", "linear"))
        u_lo, u_hi = b["tau_init_u"]
        free_band = bool(b.get("free_tau_band", False))

        if free_band:
            lo_all, hi_all = b["tau_mem_free_ms"]
            t_min = torch.full((N,), float(lo_all))
            t_max = torch.full((N,), float(hi_all))
        else:
            lo_f, hi_f = b["tau_mem_fast_ms"]
            lo_s, hi_s = b["tau_mem_slow_ms"]
            t_min = torch.cat([torch.full((self.n_fast,), float(lo_f)), torch.full((self.n_slow,), float(lo_s))])
            t_max = torch.cat([torch.full((self.n_fast,), float(hi_f)), torch.full((self.n_slow,), float(hi_s))])
        self.register_buffer("tau_min", t_min)
        self.register_buffer("tau_max", t_max)

        if self.topology == "hier_2layer":
            slo_f, shi_f = b["tau_syn_fast_ms"]
            slo_s, shi_s = b["tau_syn_slow_ms"]
            syn_min = torch.cat([torch.full((self.n_fast,), float(slo_f)), torch.full((self.n_slow,), float(slo_s))])
            syn_max = torch.cat([torch.full((self.n_fast,), float(shi_f)), torch.full((self.n_slow,), float(shi_s))])
            self.register_buffer("tau_syn_min_buf", syn_min)
            self.register_buffer("tau_syn_max_buf", syn_max)
            self.syn_lo, self.syn_hi = float(slo_f), float(shi_s)
        else:
            self.syn_lo, self.syn_hi = float(b["tau_syn_ms"][0]), float(b["tau_syn_ms"][1])
            syn_min = torch.full((N,), self.syn_lo)
            syn_max = torch.full((N,), self.syn_hi)

        if tau_init_mode == "log_uniform":
            self.logit_tau_mem = nn.Parameter(self._log_uniform_logit_init(t_min, t_max, u_lo, u_hi))  # [N]
            self.logit_tau_syn = nn.Parameter(self._log_uniform_logit_init(syn_min, syn_max, u_lo, u_hi))  # [N]
        else:
            self.logit_tau_mem = nn.Parameter(self._logit_init(N, u_lo, u_hi))  # [N]
            self.logit_tau_syn = nn.Parameter(self._logit_init(N, u_lo, u_hi))  # [N]

        gain = b["w_rec_gain"]
        self.rec_rank = int(b.get("rec_rank", 0))
        if self.mode == "plif":
            if self.topology == "dense":
                self.w_in = nn.Linear(input_dim, N)
                self.w_rec = nn.Linear(N, N, bias=False)
                # dalgalanma güdümlü başlatma (Rossbroich vd. 2022)
                nn.init.normal_(self.w_in.weight, 0.0, 1.0 / math.sqrt(input_dim))
                nn.init.zeros_(self.w_in.bias)
                nn.init.orthogonal_(self.w_rec.weight, gain=gain)
            elif self.topology == "single_lowrank":
                if self.rec_rank <= 0 or self.rec_rank >= N:
                    raise ValueError(f"single_lowrank için 0 < rec_rank < N olmalı, verilen {self.rec_rank}")
                self.w_in = nn.Linear(input_dim, N)
                self.w_rec_v = nn.Linear(N, self.rec_rank, bias=False)        # Vᵀ: [r, N]
                self.w_rec_u = nn.Linear(self.rec_rank, N, bias=False)        # U:  [N, r]
                nn.init.normal_(self.w_in.weight, 0.0, 1.0 / math.sqrt(input_dim))
                nn.init.zeros_(self.w_in.bias)
                nn.init.orthogonal_(self.w_rec_v.weight, gain=1.0)
                nn.init.orthogonal_(self.w_rec_u.weight, gain=gain)
            else:  # hier_2layer: Katman 1 (hızlı, N1) -> Katman 2 (yavaş, N2, düşük-rütbeli reküran)
                self.w_in = nn.Linear(input_dim, self.n_fast)
                self.w_12 = nn.Linear(self.n_fast, self.n_slow)
                nn.init.normal_(self.w_in.weight, 0.0, 1.0 / math.sqrt(input_dim))
                nn.init.zeros_(self.w_in.bias)
                # s1 seyrek ikili (f≈0.03-0.05) olduğu için Katman 2'yi aktif aralıkta başlat
                nn.init.normal_(self.w_12.weight, 0.0, 1.0 / math.sqrt(self.n_fast * 0.08))
                nn.init.zeros_(self.w_12.bias)
                if self.rec_rank > 0:
                    self.w_rec2_v = nn.Linear(self.n_slow, self.rec_rank, bias=False)
                    self.w_rec2_u = nn.Linear(self.rec_rank, self.n_slow, bias=False)
                    nn.init.orthogonal_(self.w_rec2_v.weight, gain=1.0)
                    nn.init.orthogonal_(self.w_rec2_u.weight, gain=gain)
                else:
                    self.w_rec2 = nn.Linear(self.n_slow, self.n_slow, bias=False)
                    nn.init.orthogonal_(self.w_rec2.weight, gain=gain)
        else:
            self.w_z, self.w_r, self.w_h = (nn.Linear(input_dim, N) for _ in range(3))
            self.u_z, self.u_r, self.u_h = (nn.Linear(N, N, bias=False) for _ in range(3))
            for lin in (self.w_z, self.w_r, self.w_h):
                nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)
            for lin in (self.u_z, self.u_r, self.u_h):
                nn.init.orthogonal_(lin.weight, gain=gain)
            with torch.no_grad():                                            # chrono başlatma: z ≈ Δt/τ_mem
                tau0 = self.tau_mem()
                self.w_z.bias.copy_(-torch.log((tau0 / dt_ms - 1.0).clamp(min=b["chrono_min"])))

        th0 = b["theta_init_spiking_gru"] if self.mode == "spiking_gru" else b["theta_init"]
        self.register_buffer("theta", torch.full((N,), float(th0)))         # ϑ [N]; yalnızca homeostazla değişir
        self.register_buffer("rate_ema", torch.full((N,), float(self.target_rate)))
        self.reset_state(1)

    @staticmethod
    def _logit_init(n: int, u_lo: float, u_hi: float) -> torch.Tensor:
        u = torch.rand(n).clamp(u_lo, u_hi)
        return torch.log(u / (1.0 - u))

    @staticmethod
    def _log_uniform_logit_init(lo: torch.Tensor, hi: torch.Tensor, u_lo: float, u_hi: float) -> torch.Tensor:
        """τ ~ LogUniform(lo, hi) → logit((τ − lo) / (hi − lo))."""
        log_tau = torch.log(lo) + torch.rand_like(lo) * (torch.log(hi) - torch.log(lo))
        tau = torch.exp(log_tau)
        u = ((tau - lo) / (hi - lo).clamp(min=1e-6)).clamp(u_lo, u_hi)
        return torch.log(u / (1.0 - u))

    def tau_mem(self) -> torch.Tensor:
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.logit_tau_mem)   # [N] ms

    def tau_syn(self) -> torch.Tensor:
        if self.topology == "hier_2layer":
            return self.tau_syn_min_buf + (self.tau_syn_max_buf - self.tau_syn_min_buf) * torch.sigmoid(self.logit_tau_syn)
        return self.syn_lo + (self.syn_hi - self.syn_lo) * torch.sigmoid(self.logit_tau_syn)      # [N] ms

    @property
    def spiking(self) -> bool:
        return self.mode != "tau_gru"

    def reset_state(self, batch_size: int = 1) -> None:
        dev = self.theta.device
        self.v = torch.zeros(batch_size, self.N, device=dev)                 # [B, N]
        self.i_syn = torch.zeros(batch_size, self.N, device=dev)             # [B, N] (yalnızca plif)
        self.s = torch.zeros(batch_size, self.N, device=dev)                 # [B, N] son çıktı

    def step_from_drive(self, drive: torch.Tensor, theta: torch.Tensor | None = None) -> torch.Tensor:
        """Önceden hesaplanmış giriş akımı `drive` ([B, N] veya hier_2layer'da [B, n_fast]) ile tek PLIF adımı."""
        if self.mode != "plif":
            raise ValueError("step_from_drive yalnızca plif modunda desteklenir")
        th = self.theta if theta is None else theta
        s_prev = self.drop(self.s)
        beta = torch.exp(-self.dt / self.tau_mem())                          # [N]
        alpha = torch.exp(-self.dt / self.tau_syn())                         # [N]

        if self.topology == "dense":
            self.i_syn = alpha * self.i_syn + drive + self.w_rec(s_prev)
            self.v = beta * self.v + (1.0 - beta) * self.i_syn - th * self.s
            out = spike_fn(self.v - th, self.surrogate_scale)
        elif self.topology == "single_lowrank":
            rec = self.w_rec_u(self.w_rec_v(s_prev))
            self.i_syn = alpha * self.i_syn + drive + rec
            self.v = beta * self.v + (1.0 - beta) * self.i_syn - th * self.s
            out = spike_fn(self.v - th, self.surrogate_scale)
        else:  # hier_2layer
            n1 = self.n_fast
            i1_prev, i2_prev = self.i_syn[:, :n1], self.i_syn[:, n1:]
            v1_prev, v2_prev = self.v[:, :n1], self.v[:, n1:]
            s1_raw, s2_raw = self.s[:, :n1], self.s[:, n1:]
            s2_prev = s_prev[:, n1:]
            th1, th2 = th[:n1], th[n1:]
            # Katman 1 (hızlı duyusal): reküranssız, doğrudan W_in akımından
            i1 = alpha[:n1] * i1_prev + drive
            v1 = beta[:n1] * v1_prev + (1.0 - beta[:n1]) * i1 - th1 * s1_raw
            s1 = spike_fn(v1 - th1, self.surrogate_scale)
            # Katman 2 (yavaş motor manifold): s1'den seyrek AC ileri + düşük-rütbeli rekürans
            rec2 = self.w_rec2_u(self.w_rec2_v(s2_prev)) if self.rec_rank > 0 else self.w_rec2(s2_prev)
            i2 = alpha[n1:] * i2_prev + self.w_12(self.drop(s1)) + rec2
            v2 = beta[n1:] * v2_prev + (1.0 - beta[n1:]) * i2 - th2 * s2_raw
            s2 = spike_fn(v2 - th2, self.surrogate_scale)
            self.i_syn = torch.cat((i1, i2), dim=1)
            self.v = torch.cat((v1, v2), dim=1)
            out = torch.cat((s1, s2), dim=1)
        self.s = out
        return out

    def step(self, x: torch.Tensor, w_in: torch.Tensor | None = None, theta: torch.Tensor | None = None) -> torch.Tensor:
        """Tek adım. x: [B, C] → s: [B, N] (tau_gru'da sürekli V).

        w_in: [B, N, C] akış başına giriş ağırlığı (yalnızca plif; bias parametreden), theta: [B, N] akış başına ϑ.
        Verilmezse parametre / buffer kullanılır.
        """
        if (w_in is not None or theta is not None) and self.mode != "plif":
            raise ValueError("w_in / theta geçişi yalnızca plif modunda")
        x_in = self.drop(x)
        if self.mode == "plif":
            drive = self.w_in(x_in) if w_in is None else torch.einsum("bnc,bc->bn", w_in, x_in) + self.w_in.bias
            return self.step_from_drive(drive, theta=theta)
        s_prev = self.drop(self.s)
        z = torch.sigmoid(self.w_z(x_in) + self.u_z(s_prev))
        r = torch.sigmoid(self.w_r(x_in) + self.u_r(s_prev))
        h = torch.tanh(self.w_h(x_in) + self.u_h(r * s_prev))
        if self.mode == "spiking_gru":
            self.v = (1.0 - z) * self.v + z * h - self.theta * self.s
            out = spike_fn(self.v - self.theta, self.surrogate_scale)
        else:
            self.v = (1.0 - z) * self.v + z * h
            out = self.v
        self.s = out
        return out

    @torch.no_grad()
    def homeostasis_update(self, s: torch.Tensor) -> None:
        """Çevrimiçi yerel eşik adaptasyonu (KV1, KV7): ϑ ← clip(ϑ + η_h·(r̄ − ρ)). s: [B, N]"""
        if not self.spiking:
            return
        self.rate_ema.mul_(self.rate_decay).add_((1.0 - self.rate_decay) * s.mean(0))
        self.theta.add_(self.homeo_lr * (self.rate_ema - self.target_rate)).clamp_(self.theta_min, self.theta_max)


def homeostatic_loss(rate: torch.Tensor, f_min: float, f_max: float) -> torch.Tensor:
    """rate: [N] nöron başına ortalama oran (pencere ve batch üzerinde) → skaler."""
    return (torch.relu(f_min - rate) ** 2 + torch.relu(rate - f_max) ** 2).mean()
