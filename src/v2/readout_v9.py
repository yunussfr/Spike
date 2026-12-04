"""V9 okuma: gecikme telafili NLMS, alt-uzay Kalman, SmoothBatch, BF yardımcıları (ARCHITECTURE.md §12.25, KR-054).

Çevrimdışı (KV2: uydurmalar serbest, KR-033):
  `frozen_traces`  donuk modelin okuma izleri r^(k) (Day-0 / ÖN; paralel akışlı, burn-in'li)
  `ridge_readout`  ÖN günü için W*_gün (yalnız ÖN etiketleri; KR-056)
  `fit_subspace`   U_h = ortonormal [ÖN kayma yönleri {W*_gün − W0} ∪ Day-0 iz PC'leri], k sütun
Çevrimiçi (saf fonksiyonlar, koşul batch'i E; gradyan / optimizer yok):
  `kf_time`        Δ̂ ← a·Δ̂ (ya da BF hedefine), P ← a²P + Q + Q_jump·Ω
  `kf_measure`     gecikme telafili yenilik, WoLF IMQ ağırlığı, Joseph biçimi
  `nlms_update`    W ← W − α(W − W_0) + η·e·r̃ᵀ/‖r̃‖²  (e bayat ya da gecikme telafili)
"""

import math

import torch

from src.v2.model import V2Model


@torch.no_grad()
def frozen_traces(model: V2Model, x: torch.Tensor, start: int, stop: int, n_streams: int, burnin: int,
                  every: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Donuk model, [start, stop) dilimi. x: [n, C] x_norm. → (izler [m, K, N] her `every` adımda, v̂ [m, D],
    mutlak zaman indeksleri [m])"""
    model.eval()
    L = stop - start
    seg = -(-L // n_streams)
    starts = [start + i * seg for i in range(n_streams) if start + i * seg < stop]
    B = len(starts)
    begin = [max(0, s - burnin) for s in starts]
    lens = [min(seg, stop - s) for s in starts]
    pre = [s - b for s, b in zip(starts, begin)]
    total = max(p + ln for p, ln in zip(pre, lens))
    C = x.shape[1]
    xb = torch.zeros(B, total, C, device=x.device)
    for i, (b, s) in enumerate(zip(begin, starts)):
        xb[i, : s + lens[i] - b] = x[b: s + lens[i]]
    model.reset_state(B)
    ro = model.readout
    outs_r: list[list[torch.Tensor]] = [[] for _ in range(B)]
    outs_v: list[list[torch.Tensor]] = [[] for _ in range(B)]
    outs_t: list[list[int]] = [[] for _ in range(B)]
    for t in range(total):
        s_ = model.backbone.step(xb[:, t])
        v, _ = ro.step(s_)
        for i in range(B):
            k = t - pre[i]
            if 0 <= k < lens[i] and k % every == 0:
                outs_r[i].append(ro.traces[:, i].clone())
                outs_v[i].append(v[i].clone())
                outs_t[i].append(starts[i] + k)
    model.reset_state(1)
    R = torch.cat([torch.stack(r) for r in outs_r if r])                     # [m, K, N]
    V = torch.cat([torch.stack(v) for v in outs_v if v])                     # [m, D]
    idx = torch.tensor([t for ts in outs_t for t in ts], device=x.device)
    return R, V, idx


def ridge_readout(R: torch.Tensor, y: torch.Tensor, ridge: float) -> torch.Tensor:
    """R: [m, K, N] izler, y: [m, D] → W* [K, D, N], v̂ = (1/K)Σ_k W_k r_k + b (b Day-0'ınki; burada merkezli uydurma)."""
    m, K, N = R.shape
    X = R.reshape(m, K * N).double()
    Xc = X - X.mean(0)
    yc = (y - y.mean(0)).double()
    G = Xc.T @ Xc + ridge * torch.eye(K * N, dtype=torch.float64, device=R.device)
    Wf = torch.linalg.solve(G, Xc.T @ yc)                                    # [K·N, D]
    return (K * Wf.T.reshape(-1, K, N).permute(1, 0, 2)).float()             # [K, D, N] (ortalama 1/K'yı telafi)


def fit_subspace(R0: torch.Tensor, W0: torch.Tensor, Wpre: list[torch.Tensor], k: int, n_drift: int) -> torch.Tensor:
    """R0: Day-0 izleri [m, K, N], W0: [K, D, N], Wpre: ÖN günlerinin W*'ı → U [K, N, k] (başlık başına ortonormal)."""
    m, K, N = R0.shape
    Us = []
    for h in range(K):
        cols = []
        if Wpre:
            Dm = torch.cat([(W[h] - W0[h]).double() for W in Wpre], 0)       # [n_gün·D, N]
            _, S, Vh = torch.linalg.svd(Dm, full_matrices=False)
            nd = min(n_drift, int((S > 1e-9 * S.max().clamp(min=1e-30)).sum()), k)
            if nd > 0:
                cols.append(Vh[:nd].T)
        Xc = (R0[:, h] - R0[:, h].mean(0)).double()
        _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
        cols.append(Vh[: k].T)
        M = torch.cat(cols, 1)                                               # [N, ≥ k]
        Q, _ = torch.linalg.qr(M)
        Us.append(Q[:, :k].float())
    return torch.stack(Us)                                                   # [K, N, k]


def project(r: torch.Tensor, rbar: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    """r: [E, K, N], rbar: [K, N], U: [K, N, k] → ζ [E, K·k]"""
    return torch.einsum("ekn,knj->ekj", r - rbar, U).flatten(1)


def kf_cap_cov(P: torch.Tensor, p_max: float) -> torch.Tensor:
    """PSD-koruyucu konjüge kovaryans tavanı (D·P·D): her köşegen P_ii ≤ p_max, korelasyonlar ve simetri korunur.
    P: [E, k', k'] → [E, k', k']."""
    diag = torch.diagonal(P, dim1=-2, dim2=-1).clamp(min=1e-12)               # [E, k']
    d = (p_max / diag).sqrt().clamp(max=1.0)                                 # [E, k']
    P1 = P * d.unsqueeze(2) * d.unsqueeze(1)                                 # [E, k', k']
    return 0.5 * (P1 + P1.transpose(1, 2))


def kf_time(Delta: torch.Tensor, P: torch.Tensor, a: torch.Tensor, Q: torch.Tensor, kick: torch.Tensor,
            target: torch.Tensor | None = None, p_max: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Delta: [E, k', D], P: [E, k', k'], a: [E] OU/sönümleme katsayısı, Q: [E] süreç gürültüsü (I ölçekli),
    kick: [E], target: [E, k', D] (BF: Δ_s; yoksa 0 = W0), p_max: > 0 ise PSD-koruyucu kovaryans tavanı. → (Δ̂, P)"""
    av = a.view(-1, 1, 1)
    tgt = torch.zeros_like(Delta) if target is None else target
    D1 = tgt + av * (Delta - tgt)
    I = torch.eye(P.shape[1], device=P.device).unsqueeze(0)
    P1 = av.pow(2) * P + (Q + kick).view(-1, 1, 1) * I
    if p_max > 0.0:
        P1 = kf_cap_cov(P1, p_max)
    return D1, P1


def kf_measure(Delta: torch.Tensor, P: torch.Tensor, zeta: torch.Tensor, e: torch.Tensor, R: torch.Tensor,
               Q: torch.Tensor, d_delay: int, wolf_c: float, on: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gecikme telafili ölçüm güncellemesi (§12.25). zeta: [E, k'] depolanmış ζ(t−d), e: [E, D] yenilik
    (y − v0 − Δ̂(t)ᵀζ(t−d)), R: [E] gözlem gürültüsü, Q: [E], on: [E] 0/1 (etiket var ve öğrenme açık).
    → (Δ̂, P, S [E], w [E])"""
    p = torch.einsum("eij,ej->ei", P, zeta)                                  # [E, k']
    zPz = (zeta * p).sum(1)                                                  # [E]
    S0 = zPz + R
    Dd = e.shape[1]
    w = (1.0 + e.pow(2).sum(1) / (Dd * S0 * wolf_c ** 2)).rsqrt()            # WoLF IMQ
    Rt = (R + d_delay * Q * zeta.pow(2).sum(1)) / w.pow(2)
    S = zPz + Rt
    K = p / S.unsqueeze(1)                                                   # [E, k']
    onv = on.view(-1, 1)
    D1 = Delta + (onv * K).unsqueeze(2) * e.unsqueeze(1)
    # Joseph: (I − Kζᵀ) P (I − Kζᵀ)ᵀ + K R̃ Kᵀ  (rank-1 biçimi)
    Kz = torch.einsum("ei,ej->eij", K, p)                                    # K pᵀ
    P1 = P - Kz - Kz.transpose(1, 2) + (zPz + Rt).view(-1, 1, 1) * torch.einsum("ei,ej->eij", K, K)
    P1 = 0.5 * (P1 + P1.transpose(1, 2))
    P1 = torch.where(on.view(-1, 1, 1) > 0, P1, P)
    return D1, P1, S, w


def nlms_update(W: torch.Tensor, W_anc: torch.Tensor, err: torch.Tensor, r_old: torch.Tensor, eta: torch.Tensor,
                alpha: float, eps: float, on: torch.Tensor) -> torch.Tensor:
    """W: [E, K, D, N], err: [E, D], r_old: [E, K, N], eta: [E], on: [E] → W"""
    st = r_old / (r_old.pow(2).sum(-1, keepdim=True) + eps)                  # [E, K, N]
    o = on.view(-1, 1, 1, 1)
    W1 = W - alpha * o * (W - W_anc)
    return W1 + (eta.view(-1, 1, 1, 1) * o) * torch.einsum("ed,ekn->ekdn", err, st)


def sb_solve(Rzz: torch.Tensor, Rze: torch.Tensor, ridge: float) -> torch.Tensor:
    """SmoothBatch: Δ = (R_ζζ + ρI)⁻¹ R_ζe. Rzz: [E, k', k'], Rze: [E, k', D] → [E, k', D]

    CPU float64'te çözülür: CUDA 13.0 MAGMA `magma_sgetrf_batched` bellek hatasını (700) önler ve hassasiyeti artırır.
    """
    dev, dt = Rzz.device, Rzz.dtype
    A = torch.nan_to_num(Rzz.detach().to(device="cpu", dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    b = torch.nan_to_num(Rze.detach().to(device="cpu", dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    I = torch.eye(A.shape[1], dtype=torch.float64).unsqueeze(0)
    sol = torch.linalg.solve(A + ridge * I, b)
    return sol.to(device=dev, dtype=dt)


def lam_of(tau_s: float, dt_ms: float) -> float:
    """Adım başına EMA katsayısı 1 − exp(−Δt/τ)."""
    return 1.0 - math.exp(-dt_ms / (1000.0 * tau_s))
