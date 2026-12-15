"""Başlık başına k=64 (toplam 320) ortak PCA tabanı ile çevrimiçi NLMS, Huber kırpmalı NLMS ve V9 Kalman kıyaslaması.

Tüm yöntemler aynı sabit V9 G0 tahminini ve aynı 320 PCA özelliğini sıfır başlangıçlı düzeltme
ağırlıklarıyla kullanır; her adımda önce tahmin kaydedilir (prequential), 500 ms (125 adım) sonra
etiket gelince o örneğin hatası güncel ağırlıklarla yeniden hesaplanıp (gecikme telafili) uygulanır.
"""

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import torch

from src.v2.metrics import r2_columns
from src.v2.readout_v9 import kf_measure, kf_time, nlms_update


@dataclass
class PerHeadPCABasis:
    """Başlık başına k bileşenli (5×64 = 320) ortonormal PCA tabanı + Day-0 %95 hata kırpma eşiği."""
    mean: torch.Tensor                      # [K, N]
    components: torch.Tensor                # [K, N, k] ortonormal sütunlar
    explained_variance_ratio: torch.Tensor  # [K, k]
    day0_err_q95: torch.Tensor              # [D] Day-0 train sabit tahmin |e| %95 sınırı (standart ölçek)
    heads: int
    neurons: int
    k_per_head: int
    n_samples: int
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def total_components(self) -> int:
        return self.heads * self.k_per_head

    def to(self, device: torch.device) -> "PerHeadPCABasis":
        return PerHeadPCABasis(
            mean=self.mean.to(device),
            components=self.components.to(device),
            explained_variance_ratio=self.explained_variance_ratio.to(device),
            day0_err_q95=self.day0_err_q95.to(device),
            heads=self.heads,
            neurons=self.neurons,
            k_per_head=self.k_per_head,
            n_samples=self.n_samples,
            meta=dict(self.meta),
        )

    def project(self, trace: torch.Tensor) -> torch.Tensor:
        """trace: [T, K, N] → zeta: [T, K·k] (anlık izdüşüm, geleceğe bakmaz)."""
        if trace.ndim != 3 or trace.shape[1:] != (self.heads, self.neurons):
            raise ValueError(f"Beklenmeyen iz şekli: {tuple(trace.shape)}, beklenen [T, {self.heads}, {self.neurons}]")
        centered = trace - self.mean.unsqueeze(0)                            # [T, K, N]
        proj = torch.einsum("tkn,knj->tkj", centered, self.components)       # [T, K, k]
        return proj.reshape(trace.shape[0], self.total_components)           # [T, K·k]

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        torch.save({
            "mean": self.mean.detach().cpu(),
            "components": self.components.detach().cpu(),
            "explained_variance_ratio": self.explained_variance_ratio.detach().cpu(),
            "day0_err_q95": self.day0_err_q95.detach().cpu(),
            "heads": int(self.heads),
            "neurons": int(self.neurons),
            "k_per_head": int(self.k_per_head),
            "n_samples": int(self.n_samples),
            "meta": dict(self.meta),
        }, tmp)
        tmp.replace(p)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> "PerHeadPCABasis":
        sd = torch.load(path, map_location="cpu", weights_only=False)
        dev = torch.device(device)
        return cls(
            mean=sd["mean"].to(dev),
            components=sd["components"].to(dev),
            explained_variance_ratio=sd["explained_variance_ratio"].to(dev),
            day0_err_q95=sd["day0_err_q95"].to(dev),
            heads=int(sd["heads"]),
            neurons=int(sd["neurons"]),
            k_per_head=int(sd["k_per_head"]),
            n_samples=int(sd["n_samples"]),
            meta=dict(sd.get("meta", {})),
        )

    def summary(self) -> dict[str, Any]:
        per_head = [float(v) for v in self.explained_variance_ratio.sum(dim=1).tolist()]
        return {
            "heads": self.heads,
            "neurons": self.neurons,
            "k_per_head": self.k_per_head,
            "total_components": self.total_components,
            "basis_shape": list(self.components.shape),
            "n_samples": self.n_samples,
            "explained_variance_ratio_per_head": per_head,
            "explained_variance_ratio_mean": sum(per_head) / max(1, len(per_head)),
            "day0_err_q95_std": [float(v) for v in self.day0_err_q95.tolist()],
            "meta": dict(self.meta),
        }


def _canonicalize_signs(u: torch.Tensor) -> torch.Tensor:
    idx = u.abs().argmax(dim=0)
    signs = torch.where(u[idx, torch.arange(u.shape[1], device=u.device)] < 0, -1.0, 1.0)
    return u * signs.unsqueeze(0)


@torch.no_grad()
def fit_per_head_pca(
    traces: torch.Tensor,
    fixed_preds: torch.Tensor,
    targets: torch.Tensor,
    k_per_head: int = 64,
    *,
    error_quantile: float = 0.95,
    meta: dict[str, Any] | None = None,
) -> PerHeadPCABasis:
    """Başlık başına k bileşenli PCA (5×64=320) ve Day-0 %95 hata kırpma eşiğini yalnız Day-0 train'den çıkarır.

    traces: [m, K, N], fixed_preds: [m, D], targets: [m, D] (tümü standart ölçekte, Day-0 train).
    """
    if traces.ndim != 3:
        raise ValueError(f"traces [m, K, N] olmalı, verilen {tuple(traces.shape)}")
    m, K, N = traces.shape
    if k_per_head < 1 or k_per_head > min(m - 1, N):
        raise ValueError(f"k_per_head={k_per_head} geçersiz (m={m}, N={N})")
    means, comps, ratios = [], [], []
    denom = float(max(1, m - 1))
    for h in range(K):
        X = traces[:, h].detach().to(dtype=torch.float64)                    # [m, N]
        mu = X.mean(dim=0)                                                   # [N]
        Xc = X - mu
        if m >= N:
            cov = ((Xc.T @ Xc) / denom).cpu()
            cov = 0.5 * (cov + cov.T)
            eigvals, eigvecs = torch.linalg.eigh(cov)
            eigvals = eigvals.clamp(min=0.0)
            total = float(eigvals.sum().item())
            top_v = eigvals[-k_per_head:].flip(0)
            top_u = eigvecs[:, -k_per_head:].flip(1)
        else:
            _, svals, vh = torch.linalg.svd(Xc.cpu(), full_matrices=False)
            all_v = (svals ** 2) / denom
            total = float(all_v.sum().item())
            top_v = all_v[:k_per_head]
            top_u = vh[:k_per_head].T
        top_u = _canonicalize_signs(top_u).contiguous()
        means.append(mu.cpu().float())
        comps.append(top_u.cpu().float())
        ratios.append((top_v / max(total, 1e-30)).cpu().float())

    abs_err = (targets.detach().cpu().float() - fixed_preds.detach().cpu().float()).abs()  # [m, D]
    q95 = abs_err.quantile(error_quantile, dim=0).clamp(min=1e-4)            # [D]
    return PerHeadPCABasis(
        mean=torch.stack(means, dim=0),                                      # [K, N]
        components=torch.stack(comps, dim=0),                                # [K, N, k]
        explained_variance_ratio=torch.stack(ratios, dim=0),                 # [K, k]
        day0_err_q95=q95,                                                    # [D]
        heads=K,
        neurons=N,
        k_per_head=k_per_head,
        n_samples=m,
        meta=dict(meta or {}),
    )


@dataclass
class ReadoutStreamResult:
    """Çevrimiçi okuma adaptasyonu çıktısı."""
    prediction: torch.Tensor                # [T, D] standart hız tahmini
    updates: int
    n_params: int
    clipped_fraction: float = 0.0
    final_tr_p: float = 0.0
    final_delta_norm: float = 0.0


def _apply_huber_clip(err: torch.Tensor, limit: torch.Tensor | None) -> tuple[torch.Tensor, float]:
    """Eksen bazlı Huber kırpması: |e| <= limit ise e aynen korunur, aşarsa ±limit'e çekilir."""
    if limit is None:
        return err, 0.0
    clipped = (err.abs() > limit).float().mean().item()
    return torch.clamp(err, -limit, limit), float(clipped)


@torch.no_grad()
def stream_full_nlms(
    trace: torch.Tensor,
    target: torch.Tensor,
    w_anchor: torch.Tensor,
    b_mean: torch.Tensor,
    *,
    delay_steps: int,
    rate: float = 0.01,
    eps: float = 1.0e-6,
    compensate: bool = True,
    clip_limit: torch.Tensor | None = None,
) -> ReadoutStreamResult:
    """Beş başlığın tüm ağırlıklarında gecikme telafili (isteğe bağlı Huber kırpmalı) NLMS."""
    if delay_steps < 0:
        raise ValueError("Gecikme adımı negatif olamaz")
    dev, dtype = trace.device, trace.dtype
    weight = w_anchor.to(dev, dtype)[None].clone()                           # [1, K, D, N]
    w0 = w_anchor.to(dev, dtype)[None]
    bias = b_mean.to(dev, dtype)                                             # [D]
    rate_t = trace.new_full((1,), rate)
    on_t = trace.new_ones(1)
    lim = clip_limit.to(dev, dtype) if clip_limit is not None else None
    T = trace.shape[0]
    preds = torch.empty_like(target)                                         # [T, D]
    updates = 0
    clip_sum = 0.0
    for step in range(T):
        r = trace[step]                                                      # [K, N]
        pred = torch.einsum("kdn,kn->kd", weight[0], r).mean(0) + bias       # [D]
        preds[step] = pred
        old = step - delay_steps
        if old < 0:
            continue
        r_old = trace[old]
        ref = (torch.einsum("kdn,kn->kd", weight[0], r_old).mean(0) + bias) if (compensate and delay_steps) else preds[old]
        err = target[old] - ref
        eff_err, cf = _apply_huber_clip(err, lim)
        clip_sum += cf
        weight = nlms_update(weight, w0, eff_err[None], r_old[None], rate_t, alpha=0.0, eps=eps, on=on_t)
        updates += 1
    dnorm = float((weight[0] - w0[0]).norm().item())
    return ReadoutStreamResult(
        prediction=preds, updates=updates, n_params=int(w_anchor.numel()),
        clipped_fraction=clip_sum / max(1, updates), final_delta_norm=dnorm,
    )


@torch.no_grad()
def stream_pca_nlms_320(
    zeta: torch.Tensor,
    fixed_pred: torch.Tensor,
    target: torch.Tensor,
    *,
    delay_steps: int,
    rate: float = 0.01,
    eps: float = 1.0e-6,
    compensate: bool = True,
    clip_limit: torch.Tensor | None = None,
) -> ReadoutStreamResult:
    """Aynı 320 PCA özelliği (ζ) üzerinde sıfırdan başlayan 2×320 gecikme telafili (isteğe bağlı Huber kırpmalı) NLMS."""
    if delay_steps < 0:
        raise ValueError("Gecikme adımı negatif olamaz")
    dev, dtype = fixed_pred.device, fixed_pred.dtype
    T, kp = zeta.shape
    D = fixed_pred.shape[1]
    z = zeta.to(dev, dtype)                                                  # [T, 320]
    lim = clip_limit.to(dev, dtype) if clip_limit is not None else None
    weight = torch.zeros((D, kp), device=dev, dtype=dtype)                   # [D, 320] sıfır başlangıç
    preds = torch.empty_like(fixed_pred)                                     # [T, D]
    updates = 0
    clip_sum = 0.0
    for step in range(T):
        zt = z[step]                                                         # [320]
        pred = fixed_pred[step] + weight @ zt                                # [D]
        preds[step] = pred
        old = step - delay_steps
        if old < 0:
            continue
        z_old = z[old]
        ref = (fixed_pred[old] + weight @ z_old) if (compensate and delay_steps) else preds[old]
        err = target[old] - ref
        eff_err, cf = _apply_huber_clip(err, lim)
        clip_sum += cf
        denom = torch.dot(z_old, z_old) + eps
        weight = weight + (rate / denom) * torch.outer(eff_err, z_old)       # [D, 320]
        updates += 1
    return ReadoutStreamResult(
        prediction=preds, updates=updates, n_params=int(weight.numel()),
        clipped_fraction=clip_sum / max(1, updates), final_delta_norm=float(weight.norm().item()),
    )


@torch.no_grad()
def stream_pca_kalman_320(
    zeta: torch.Tensor,
    fixed_pred: torch.Tensor,
    target: torch.Tensor,
    *,
    delay_steps: int,
    q: float = 1.0e-5,
    r_obs: float = 0.5,
    p0: float = 1.0e-4,
    wolf_c: float = 3.0,
    damp_rate: float = 0.0,
    p_max: float = 0.0,
    alpha_calm: float = 0.0,
) -> ReadoutStreamResult:
    """Aynı 320 PCA özelliği (ζ) üzerinde V9 alt-uzay Kalman kuralı (kf_time + kf_measure: WoLF IMQ + Joseph)."""
    if delay_steps < 0:
        raise ValueError("Gecikme adımı negatif olamaz")
    dev, dtype = fixed_pred.device, fixed_pred.dtype
    T, kp = zeta.shape
    D = fixed_pred.shape[1]
    z = zeta.to(dev, dtype)                                                  # [T, 320]
    Delta = torch.zeros((1, kp, D), device=dev, dtype=dtype)                 # [1, 320, D] sıfır başlangıç
    P = p0 * torch.eye(kp, device=dev, dtype=dtype).unsqueeze(0)             # [1, 320, 320]
    a_val = math.exp(-damp_rate) if damp_rate > 0.0 else (1.0 - alpha_calm)
    a_t = torch.full((1,), a_val, device=dev, dtype=dtype)
    Q_t = torch.full((1,), q, device=dev, dtype=dtype)
    R_t = torch.full((1,), r_obs, device=dev, dtype=dtype)
    kick_0 = torch.zeros((1,), device=dev, dtype=dtype)
    on_1 = torch.ones((1,), device=dev, dtype=dtype)
    preds = torch.empty_like(fixed_pred)                                     # [T, D]
    updates = 0
    wolf_low_sum = 0.0
    for step in range(T):
        zt = z[step]                                                         # [320]
        pred = fixed_pred[step] + zt @ Delta[0]                              # [D]
        preds[step] = pred
        Delta, P = kf_time(Delta, P, a_t, Q_t, kick_0, target=None, p_max=p_max)
        old = step - delay_steps
        if old < 0:
            continue
        z_old = z[old]                                                       # [320]
        ref = fixed_pred[old] + z_old @ Delta[0]                             # gecikme telafili yenilik
        e = target[old] - ref                                                # [D]
        Delta, P, _, w = kf_measure(Delta, P, z_old[None], e[None], R_t, Q_t, delay_steps, wolf_c, on_1)
        wolf_low_sum += float((w < 0.9).float().item())
        updates += 1
    tr_p = float(torch.diagonal(P[0]).sum().item())
    return ReadoutStreamResult(
        prediction=preds, updates=updates, n_params=int(Delta.numel()),
        clipped_fraction=wolf_low_sum / max(1, updates),
        final_tr_p=tr_p, final_delta_norm=float(Delta.norm().item()),
    )


def rolling_error_curve(
    pred_real: torch.Tensor,
    y_real: torch.Tensor,
    *,
    dt_ms: float = 4.0,
    window_s: float = 16.0,
    step_s: float = 8.0,
) -> dict[str, Any]:
    """Ağır kaymalı oturumlarda hatanın zaman içindeki değişimini (pencereli MSE/R² + 3 eşit dilim) hesaplar."""
    T = len(y_real)
    w = max(10, int(round(window_s * 1000.0 / dt_ms)))
    st = max(1, int(round(step_s * 1000.0 / dt_ms)))
    windows = []
    for s in range(0, max(1, T - w + 1), st):
        e = min(T, s + w)
        py, yy = pred_real[s:e], y_real[s:e]
        rx, ry = r2_columns(py, yy)
        mse = float((py - yy).square().mean().item())
        windows.append({
            "t_start_s": round(s * dt_ms / 1000.0, 2),
            "t_end_s": round(e * dt_ms / 1000.0, 2),
            "mse": mse, "r2_x": rx, "r2_y": ry, "r2": 0.5 * (rx + ry),
        })
    # Erken / Orta / Geç üçte-bir özet
    thirds = {}
    t_len = T // 3
    for idx, label in enumerate(("early", "mid", "late")):
        s = idx * t_len
        e = T if idx == 2 else (idx + 1) * t_len
        py, yy = pred_real[s:e], y_real[s:e]
        rx, ry = r2_columns(py, yy)
        thirds[label] = {
            "t_start_s": round(s * dt_ms / 1000.0, 2),
            "t_end_s": round(e * dt_ms / 1000.0, 2),
            "mse": float((py - yy).square().mean().item()),
            "r2_x": rx, "r2_y": ry, "r2": 0.5 * (rx + ry),
        }
    return {"thirds": thirds, "windows": windows}
