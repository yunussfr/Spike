"""32 bileşenli ortak PCA tabanı ve gecikme telafili çevrimiçi PCA-NLMS düzeltmesi.

Day-0 eğitim izlerindeki tüm okuma başlıkları yan yana ([m, K·N]) birleştirilerek tek bir
ortak PCA alt-uzayı çıkarılır (KV6: yalnız Day-0 train). Çevrimiçi akışta sabit V9 hız
tahminine sıfırdan başlayan 2×k doğrusal düzeltme eklenir; yalnız bu 2×k ağırlık 500 ms
gecikmeli etiketle ve prequential (önce tahmin, sonra güncelleme) sırayla güncellenir.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class PCABasis:
    """Birleştirilmiş [K·N] okuma izleri için ortak PCA tabanı."""
    mean: torch.Tensor                      # [K·N]
    components: torch.Tensor                # [K·N, k] ortonormal sütunlar
    explained_variance: torch.Tensor        # [k]
    explained_variance_ratio: torch.Tensor  # [k]
    total_variance: float
    heads: int
    neurons: int
    n_samples: int
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_components(self) -> int:
        return int(self.components.shape[1])

    @property
    def input_dim(self) -> int:
        return int(self.components.shape[0])

    @property
    def cumulative_explained_variance_ratio(self) -> float:
        return float(self.explained_variance_ratio.sum().item())

    def to(self, device: torch.device) -> "PCABasis":
        return PCABasis(
            mean=self.mean.to(device),
            components=self.components.to(device),
            explained_variance=self.explained_variance.to(device),
            explained_variance_ratio=self.explained_variance_ratio.to(device),
            total_variance=self.total_variance,
            heads=self.heads,
            neurons=self.neurons,
            n_samples=self.n_samples,
            meta=dict(self.meta),
        )

    def project(self, trace: torch.Tensor) -> torch.Tensor:
        """trace: [..., K, N] veya [..., K·N] → ζ: [..., k] (anlık, geleceğe bakmaz)."""
        if trace.ndim >= 2 and trace.shape[-2:] == (self.heads, self.neurons):
            flat = trace.reshape(*trace.shape[:-2], self.input_dim)
        elif trace.shape[-1] == self.input_dim:
            flat = trace
        else:
            raise ValueError(f"Beklenmeyen iz şekli: {tuple(trace.shape)}, beklenen son boyut {self.input_dim}")
        return (flat - self.mean) @ self.components

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        torch.save({
            "mean": self.mean.detach().cpu(),
            "components": self.components.detach().cpu(),
            "explained_variance": self.explained_variance.detach().cpu(),
            "explained_variance_ratio": self.explained_variance_ratio.detach().cpu(),
            "total_variance": float(self.total_variance),
            "heads": int(self.heads),
            "neurons": int(self.neurons),
            "n_samples": int(self.n_samples),
            "meta": dict(self.meta),
        }, tmp)
        tmp.replace(p)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> "PCABasis":
        sd = torch.load(path, map_location="cpu", weights_only=False)
        dev = torch.device(device)
        return cls(
            mean=sd["mean"].to(dev),
            components=sd["components"].to(dev),
            explained_variance=sd["explained_variance"].to(dev),
            explained_variance_ratio=sd["explained_variance_ratio"].to(dev),
            total_variance=float(sd["total_variance"]),
            heads=int(sd["heads"]),
            neurons=int(sd["neurons"]),
            n_samples=int(sd["n_samples"]),
            meta=dict(sd.get("meta", {})),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "heads": self.heads,
            "neurons": self.neurons,
            "input_dim": self.input_dim,
            "n_components": self.n_components,
            "basis_shape": list(self.components.shape),
            "n_samples": self.n_samples,
            "total_variance": self.total_variance,
            "explained_variance_ratio_sum": self.cumulative_explained_variance_ratio,
            "explained_variance_ratio_top5": [float(v) for v in self.explained_variance_ratio[:5].tolist()],
            "meta": dict(self.meta),
        }


def _canonicalize_signs(u: torch.Tensor) -> torch.Tensor:
    """Her sütunun mutlakça en büyük elemanını pozitif yaparak işaret belirsizliğini kaldırır. u: [F, k]."""
    idx = u.abs().argmax(dim=0)                                              # [k]
    signs = torch.where(u[idx, torch.arange(u.shape[1], device=u.device)] < 0, -1.0, 1.0)
    return u * signs.unsqueeze(0)


@torch.no_grad()
def fit_joint_pca(traces: torch.Tensor, n_components: int = 32, meta: dict[str, Any] | None = None) -> PCABasis:
    """Beş başlığın izlerini yan yana ([m, K·N]) koyarak tek ortak PCA tabanı uydurur.

    traces: [m, K, N] (yalnız Day-0 eğitim diliminden). Sayısal kararlılık için float64 CPU'da çözülür.
    """
    if traces.ndim != 3:
        raise ValueError(f"traces [m, K, N] olmalı, verilen {tuple(traces.shape)}")
    m, K, N = traces.shape
    F = K * N
    if n_components < 1 or n_components > min(m - 1, F):
        raise ValueError(f"n_components={n_components} geçersiz (m={m}, K·N={F})")
    X = traces.detach().reshape(m, F).to(dtype=torch.float64)                # [m, K·N]
    mu = X.mean(dim=0)                                                       # [K·N]
    Xc = X - mu
    denom = float(max(1, m - 1))
    if m >= F:
        # Kovaryans matrisi [F, F] simetrik PSD → float64 CPU özdeğer ayrışımı tam ve hızlı.
        cov = ((Xc.T @ Xc) / denom).cpu()                                    # [F, F]
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = torch.linalg.eigh(cov)                            # artan sıra
        eigvals = eigvals.clamp(min=0.0)
        total_var = float(eigvals.sum().item())
        top_vals = eigvals[-n_components:].flip(0)                           # [k]
        top_vecs = eigvecs[:, -n_components:].flip(1)                        # [F, k]
    else:
        _, svals, vh = torch.linalg.svd(Xc.cpu(), full_matrices=False)
        all_var = (svals ** 2) / denom
        total_var = float(all_var.sum().item())
        top_vals = all_var[:n_components]                                    # [k]
        top_vecs = vh[:n_components].T                                       # [F, k]
    top_vecs = _canonicalize_signs(top_vecs).contiguous()
    ratio = top_vals / max(total_var, 1e-30)
    return PCABasis(
        mean=mu.cpu().float(),
        components=top_vecs.cpu().float(),
        explained_variance=top_vals.cpu().float(),
        explained_variance_ratio=ratio.cpu().float(),
        total_variance=total_var,
        heads=K,
        neurons=N,
        n_samples=m,
        meta=dict(meta or {}),
    )


@dataclass
class PCANLMSResult:
    """Çevrimiçi PCA-NLMS akış çıktısı."""
    prediction: torch.Tensor                # [T, D] standart hız tahmini (v0 + W·ζ)
    weight: torch.Tensor                    # [D, k] son düzeltme ağırlığı (2×32)
    updates: int
    n_params: int


@torch.no_grad()
def stream_pca_nlms(
    trace: torch.Tensor,
    fixed_pred: torch.Tensor,
    target: torch.Tensor,
    basis: PCABasis,
    *,
    delay_steps: int,
    rate: float = 0.01,
    eps: float = 1.0e-6,
    compensate: bool = True,
) -> PCANLMSResult:
    """Sabit V9 tahminine sıfırdan başlayan 2×k PCA-NLMS düzeltmesi uygular.

    Prequential sıra korunur: önce adım t tahmini kaydedilir, ardından t − delay_steps
    etiketiyle gecikme telafili (compensate=True) NLMS güncellemesi yapılır.
    trace: [T, K, N], fixed_pred: [T, D], target: [T, D].
    """
    if delay_steps < 0:
        raise ValueError("Gecikme adımı negatif olamaz")
    if trace.ndim != 3:
        raise ValueError(f"trace [T, K, N] olmalı, verilen {tuple(trace.shape)}")
    T, K, N = trace.shape
    if (K, N) != (basis.heads, basis.neurons):
        raise ValueError(f"PCA tabanı ({basis.heads}, {basis.neurons}) izle ({K}, {N}) uyuşmuyor")
    if fixed_pred.shape != target.shape or fixed_pred.shape[0] != T:
        raise ValueError(f"Boyut uyuşmazlığı: trace={T}, fixed_pred={tuple(fixed_pred.shape)}, target={tuple(target.shape)}")

    dev, dtype = fixed_pred.device, fixed_pred.dtype
    D, k = fixed_pred.shape[1], basis.n_components
    b = basis.to(dev)
    z = b.project(trace).to(dtype=dtype)                                     # [T, k] anlık izdüşüm
    weight = torch.zeros((D, k), device=dev, dtype=dtype)                    # [D, k] sıfırdan başlar
    preds = torch.empty_like(fixed_pred)                                     # [T, D]
    updates = 0
    for step in range(T):
        zt = z[step]                                                         # [k]
        pred = fixed_pred[step] + weight @ zt                                # [D]
        preds[step] = pred
        old_step = step - delay_steps
        if old_step < 0:
            continue
        z_old = z[old_step]                                                  # [k]
        if compensate and delay_steps:
            ref = fixed_pred[old_step] + weight @ z_old                      # [D]
        else:
            ref = preds[old_step]                                            # [D]
        err = target[old_step] - ref                                         # [D]
        denom = torch.dot(z_old, z_old) + eps
        weight = weight + (rate / denom) * torch.outer(err, z_old)           # [D, k]
        updates += 1
    return PCANLMSResult(prediction=preds, weight=weight, updates=updates, n_params=int(weight.numel()))
