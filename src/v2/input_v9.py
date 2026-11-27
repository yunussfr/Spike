"""V9 giriş katmanı: G0 / G1 / G1-P / G2 / G2+LR / H ve tabanlar (ARCHITECTURE.md §12.22, KR-054).

Zincir (koşul başına, kırpma öncesi z alanında; `placement: post` tabanlarında x = clip(z) alanında):
    u → [EWMA (R5/R60/R120) | G0 | yok] → ũ → [CORAL(s)] → G1: z′ = a⊙ũ + b (+ U·(Vᵀũ)) → G2 doldurma → clip → omurga
Fonksiyonlar saftır ([E, C] tensör alır, yeni tensör döndürür); durum akışta (`online_v9.py`) tutulur. Etiket ve
e_v hiçbir fonksiyona girmez (KV3); her güncelleme kanal-yerel + q boyutlu yayın (KV2, öngörücü kodlama yerelliği).
Referanslar (`G0Ref`, ε̄0 / ĉ0) yalnız Day-0 train / val ve ÖN günlerinden (KV6, KR-056).
"""

import math
from dataclasses import dataclass, fields
from typing import Any

import torch


@dataclass
class G0Ref:
    """G0 önselleri (kanal başına) — bir alan (z ya da x) için."""
    m0: torch.Tensor                      # [C] Day-0 train ortalaması
    v0: torch.Tensor                      # [C] Day-0 train varyansı
    P0m: torch.Tensor                     # [C] ortalamanın günler arası varyansı (ÖN; yoksa taban)
    P0l: torch.Tensor                     # [C] ln varyansın günler arası varyansı
    qm: torch.Tensor                      # [C] blok başına ortalama kayması (Day-0 oturum içi), τ_max tabanlı alt sınır
    ql: torch.Tensor                      # [C] blok başına ln v kayması
    F: torch.Tensor                       # [C] özilinti şişme çarpanı (blok ortalamasının varyansı · B / varyans)
    kurt: torch.Tensor                    # [C] basıklık (ln s gözlem gürültüsü için)

    def to(self, device: torch.device) -> "G0Ref":
        return G0Ref(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


def _block_stats(u: torch.Tensor, B: int) -> tuple[torch.Tensor, torch.Tensor]:
    nb = u.shape[0] // B
    blk = u[: nb * B].reshape(nb, B, u.shape[1])
    return blk.mean(1), blk.var(1, unbiased=False)                           # [nb, C], [nb, C]


def g0_ref(u_tr: torch.Tensor, pre_days: list[torch.Tensor], B: int, dt_ms: float, cfg9: dict[str, Any]) -> G0Ref:
    """u_tr: Day-0 train [n, C] (z ya da x alanı), pre_days: ÖN günlerinin aynı alandaki dizileri (Day-0 kodlamasıyla).
    q_i: Day-0'ın `q_window_s` pencere ortalamalarının ardışık farkı (rastgele yürüyüş varsayımı) − blok gürültüsü;
    alt sınır τ∞ = B·Δt·√(r/q) ≤ τ_max."""
    g = cfg9["g0"]
    u = u_tr.double()
    m0, v0 = u.mean(0), u.var(0).clamp(min=float(g["ls_floor"]))
    bm, bv = _block_stats(u, B)
    F = (bm.var(0) * B / v0).clamp(min=1.0)
    zc = (u - m0) / v0.sqrt()
    kurt = zc.pow(4).mean(0).clamp(min=1.5)
    # günler arası önsel (ÖN): kanal ortalaması ve ln varyansının günler arası varyansı
    floor = float(g["p0_floor"])
    if len(pre_days) >= 1:
        ms = torch.stack([d.double().mean(0) for d in pre_days] + [m0])
        ls = torch.stack([torch.log(d.double().var(0).clamp(min=float(g["ls_floor"]))) for d in pre_days]
                         + [torch.log(v0)])
        P0m = ms.var(0, unbiased=True).clamp(min=floor) if ms.shape[0] > 1 else torch.full_like(m0, floor)
        P0l = ls.var(0, unbiased=True).clamp(min=floor) if ls.shape[0] > 1 else torch.full_like(m0, floor)
    else:
        P0m, P0l = torch.full_like(m0, floor), torch.full_like(m0, floor)
    # oturum içi kayma hızı: W s'lik pencere ortalamalarının farkı, blok başına
    W = max(1, int(round(float(g["q_window_s"]) * 1000.0 / (B * dt_ms))))   # pencere başına blok
    nw = bm.shape[0] // W
    rm = v0 * F / B                                                          # blok ortalamasının gözlem gürültüsü
    rl = (kurt - 1.0) * F / B
    tau_max_blocks = float(g["tau_max_s"]) * 1000.0 / (B * dt_ms)
    qm_floor = rm / tau_max_blocks ** 2                                      # τ∞ ≤ τ_max
    ql_floor = rl / tau_max_blocks ** 2
    if nw >= 3:
        wm_ = bm[: nw * W].reshape(nw, W, -1).mean(1)
        wl_ = torch.log(bv[: nw * W].reshape(nw, W, -1).mean(1).clamp(min=float(g["ls_floor"])))
        qm = ((wm_[1:] - wm_[:-1]).var(0) - 2.0 * rm / W).clamp(min=0.0) / W
        ql = ((wl_[1:] - wl_[:-1]).var(0) - 2.0 * rl / W).clamp(min=0.0) / W
    else:
        qm, ql = torch.zeros_like(m0), torch.zeros_like(m0)
    return G0Ref(m0.float(), v0.float(), P0m.float(), P0l.float(), torch.maximum(qm, qm_floor).float(),
                 torch.maximum(ql, ql_floor).float(), F.float(), kurt.float())


# --- EWMA tabanları (R5 / R60 / R120, §12.14) -------------------------------------------------------------------------
def ewma_step(m: torch.Tensor, v: torch.Tensor, u: torch.Tensor, lam: torch.Tensor, act: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """m, v, u: [E, C], lam: [E, 1] (0 → donuk), act: [] → (m, v)"""
    lam = lam * act
    dm = u - m
    return m + lam * dm, v + lam * (dm.pow(2) - v)


def ewma_apply(u: torch.Tensor, m: torch.Tensor, v: torch.Tensor, m0: torch.Tensor, v0: torch.Tensor, eps: float
               ) -> torch.Tensor:
    return m0 + (u - m) * torch.sqrt(v0 / (v + eps))


# --- G0 ----------------------------------------------------------------------------------------------------------------
def g0_apply(u: torch.Tensor, m: torch.Tensor, l: torch.Tensor, m0: torch.Tensor, l0: torch.Tensor
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ũ = ã·u + b̃,  ã = exp(½(ln v0 − ℓ)),  b̃ = m0 − ã·m. → (ũ, ã, b̃) [E, C]"""
    a = torch.exp(0.5 * (l0 - l))
    b = m0 - a * m
    return a * u + b, a, b


def g0_block(m: torch.Tensor, l: torch.Tensor, Pm: torch.Tensor, Pl: torch.Tensor, ybar: torch.Tensor,
             s: torch.Tensor, ref: G0Ref, B: int, kick: torch.Tensor, ls_floor: float, act: torch.Tensor
             ) -> tuple[torch.Tensor, ...]:
    """Bir blok sonu (§12.22 G0). ybar, s: [E, C] blok ortalaması ve (u − m)²'nin blok ortalaması; kick: [E, 1] Q_jump·Ω.
    → (m, ℓ, P_m, P_ℓ)"""
    v = torch.exp(l)
    rm = v * ref.F / B
    Pm1 = Pm + ref.qm + kick
    K = Pm1 / (Pm1 + rm)
    m1 = m + K * (ybar - m)
    Pm2 = (1.0 - K) * Pm1
    rl = (ref.kurt - 1.0) * ref.F / B
    Pl1 = Pl + ref.ql + kick
    Kl = Pl1 / (Pl1 + rl)
    v1 = ((1.0 - Kl) * v + Kl * s.clamp(min=ls_floor)).clamp(min=ls_floor)   # [E, C] doğrusal varyans güncellemesi
    l1 = torch.log(v1)                                                       # [E, C]
    Pl2 = (1.0 - Kl) * Pl1
    a = act > 0
    return (torch.where(a, m1, m), torch.where(a, l1, l), torch.where(a, Pm2, Pm), torch.where(a, Pl2, Pl))


# --- G1 ----------------------------------------------------------------------------------------------------------------
@dataclass
class G1Spec:
    eta_a: float
    eta_b: float
    eta_g: float
    alpha_anc: float                      # WM adımı başına çapa (Δt_wm/τ_anc)
    lna_max: float
    b_max: float
    beta_kl: float
    lam_kl: float                         # WM adımı başına gizil moment EMA'sı
    reset_steps: int                      # pişmanlık: ΔNLL > 0 bu kadar WM adımı sürerse sıfırla
    lam_reset: float                      # ΔNLL EMA'sı
    valence_reset: bool
    lam_floor: float

    @classmethod
    def from_config(cls, cfg: dict[str, Any], wm_step_ms: float) -> "G1Spec":
        g = cfg["v9"]["g1"]
        lam = lambda tau_s: 1.0 - math.exp(-wm_step_ms / (1000.0 * float(tau_s)))   # noqa: E731
        return cls(float(g["eta_a"]), float(g["eta_b"]), float(g["eta_g"]), wm_step_ms / (1000.0 * float(g["tau_anc_s"])),
                   float(g["lna_max"]), float(g["b_max"]), float(g["beta_kl"]), lam(g["kl_tau_s"]),
                   max(1, int(round(1000.0 * float(g["reset_s"]) / wm_step_ms))), lam(g["reset_tau_s"]),
                   bool(g["valence_reset"]), float(cfg["v9"]["wm"]["lam_floor"]))


def kl_grad(h: torch.Tensor, mu: torch.Tensor, var: torch.Tensor, mu0: torch.Tensor, P0: torch.Tensor,
            d0: torch.Tensor, lam: float) -> torch.Tensor:
    """∂KL(N(μ̂, diag σ̂²) ‖ N(μ0, Σ0))/∂ĥ (μ̂, σ̂² ĥ'nin EMA'sı, adım λ). h, mu, var: [E, q]; P0 = Σ0⁻¹ [q, q];
    d0 = diag(Σ0⁻¹) [q] → [E, q]"""
    return lam * ((mu - mu0) @ P0 + (d0 - 1.0 / var.clamp(min=1e-6)) * (h - mu))


def g1_update(lna: torch.Tensor, b: torch.Tensor, eps: torch.Tensor, zp_mb: torch.Tensor, r: torch.Tensor,
              eps0: torch.Tensor, c0: torch.Tensor, gkl: torch.Tensor, eta_a: torch.Tensor, sp: G1Spec,
              logdet: torch.Tensor, use_kl: torch.Tensor, anchor: torch.Tensor, act: torch.Tensor,
              upd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """§12.22 G1 kuralları. eps: [E, C] sonsal artık ε; zp_mb: [E, C] z̄′ − b (= a⊙ũ'nin blok ortalaması);
    gkl: [E, C] K_fᵀ·∂KL/∂ĥ; eta_a: [E, 1] (kapılı η_a(t)); logdet / use_kl / anchor / upd: [E, 1] 0/1 bayrak
    (upd: G1 açık ve kanal eksik değil; [E, C] de olabilir). → (ln a, b)"""
    gk = sp.beta_kl * use_kl * gkl
    db = sp.eta_b * ((eps - eps0) / r + gk)
    dla = eta_a * (eps * zp_mb / c0 - logdet + gk * zp_mb)
    w = upd * act
    lna1 = lna - w * dla
    b1 = b - w * db
    keep = 1.0 - sp.alpha_anc * anchor * act
    lna1 = (lna1 * keep).clamp(-sp.lna_max, sp.lna_max)
    b1 = (b1 * keep).clamp(-sp.b_max, sp.b_max)
    return lna1, b1


def g1p_update(lng: torch.Tensor, n_blk: torch.Tensor, lam_hat: torch.Tensor, sp: G1Spec, anchor: torch.Tensor,
               act: torch.Tensor, upd: torch.Tensor) -> torch.Tensor:
    """G1-P: ln g ← ln g + η_g·(n − λ̂)/max(λ̂, λ_min); λ̂ = g·exp(c^Pᵀĥ⁻ + d^P) blok sayımı. [E, C]"""
    d = sp.eta_g * (n_blk - lam_hat) / lam_hat.clamp(min=sp.lam_floor)
    out = (lng + upd * act * d) * (1.0 - sp.alpha_anc * anchor * act)
    return out.clamp(-2.0 * sp.lna_max, 2.0 * sp.lna_max)


def g1p_apply(u: torch.Tensor, lng: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    """Sayım ölçeği 1/g: √(n/g) ≈ g^(−½)·√n ⇒ z′ = (g^(−½)·(σ·ũ + μ) − μ)/σ. [E, C]"""
    return (torch.exp(-0.5 * lng) * (sd * u + mu) - mu) / sd


# --- G2 ----------------------------------------------------------------------------------------------------------------
def g2_flags(u_ema: torch.Tensor, c0: torch.Tensor, fdr: torch.Tensor, dead: torch.Tensor, u_on: float,
             w_fill: float) -> tuple[torch.Tensor, torch.Tensor]:
    """u_ema: [E, C] EMA(ε²), fdr: [C] 0/1 (sensör listesi), dead: [C] 0/1 → (eksik [E, C], doldurma ağırlığı w [E, C])"""
    flag = ((u_ema / c0.clamp(min=1e-6)) >= u_on).float() * fdr
    miss = torch.maximum(flag, dead.expand_as(flag))
    w = torch.where(dead.expand_as(flag) > 0, torch.ones_like(flag), flag * w_fill)
    return miss, w


def lowrank_update(U: torch.Tensor, eps: torch.Tensor, r: torch.Tensor, vz: torch.Tensor, eta: float, alpha: float,
                   lr_max: float, gate: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
    """G2+LR: U ← (1 − α)·U − η·h_G2·(ε/r)·(Vᵀũ)ᵀ, ‖U‖_F ≤ lr_max. U: [E, C, k], vz: [E, k] → U"""
    g = (gate * act).view(-1, 1, 1)
    U1 = U * (1.0 - alpha * act) - eta * g * (eps / r).unsqueeze(2) * vz.unsqueeze(1)
    nrm = U1.flatten(1).norm(dim=1).clamp(min=1e-12)
    return U1 * (lr_max / nrm).clamp(max=1.0).view(-1, 1, 1)


# --- CORAL(s) ----------------------------------------------------------------------------------------------------------
def coral_matrix(S_t: torch.Tensor, S0: torch.Tensor, s: float, eig_floor: float) -> torch.Tensor:
    """A = Σ0^{1/2}·Σ̂^{−1/2}, Σ̂ = s·Σ0 + (1 − s)·Σ_t (Day-0 hedefli büzülme), özdeğer tabanı. [C, C]"""
    dev, dt = S_t.device, S_t.dtype
    S0c = torch.nan_to_num(S0.detach().to(device="cpu", dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Stc = torch.nan_to_num(S_t.detach().to(device="cpu", dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Sh = s * S0c + (1.0 - s) * Stc

    def mpow(M: torch.Tensor, p: float) -> torch.Tensor:
        w, V = torch.linalg.eigh(0.5 * (M + M.T))
        w = w.clamp(min=eig_floor * float(w.max().clamp(min=1e-12)))
        return (V * w.pow(p)) @ V.T

    return (mpow(S0c, 0.5) @ mpow(Sh, -0.5)).to(device=dev, dtype=dt)
