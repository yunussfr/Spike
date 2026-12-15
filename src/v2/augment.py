"""Kanal bozulması augmentation'ı (ARCHITECTURE.md §12.19, KR-049; Sussillo vd. 2016 esinli; V9 biyolojik tasarım).

Aşama 1–2'de her eğitim penceresine, x_norm alanında (CUDA Graph'ın dışında), sıfır sayım tabanı z0 korunarak:
  1. Asimetrik spike seyreltme (olasılık p_thin): delta = x − z0 üzerinde p_keep ~ U(keep_min, keep_max) ile binom
     seyreltme (Day-0 → geç gün sessiz bin artışını ve spike kaybını modeller).
  2. Sıfır-taban koruyucu log-normal kazanç (olasılık p_gain):
     g_c = exp(σ_g·ξ_c + σ_G·Ξ) > 0,   out = z0 + g_c·delta + b_c   (sessiz anlarda delta = 0 ⇒ z0 korunur).
  3. Kanal düşürme (olasılık p_drop): k ~ U{1, …, k_max} rastgele kanal doğrudan z0 tabanına çekilir.
  4. Sınırlandırma: ikinci tanh sıkıştırması yerine tepe genliğini koruyan clamp(out, −clip, clip).
  5. Kanal takası (p_swap): eğitimde varsayılan 0.0 (kapalı; M1 yön seçiciliğini korumak için yalnız F2 testinde).
Rastgelelik verilen üreteçten (eğitim seed'i). Val ve akış bozulmasız.
"""

import math
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class AugSpec:
    enabled: bool
    p_drop: float
    k_max_frac: float
    p_gain: float
    sigma_gain: float
    sigma_bias: float
    clip: float
    sigma_global: float = 0.0             # V9 #14: pencere başına log-normal küresel kazanç
    sigma_offset: float = 0.0             # V9 #14: pencere başına ortak ofset (≤ 0.05 ile sınırlı)
    p_swap: float = 0.0                   # V9 #14: kanal takası olasılığı (eğitimde 0.0 = kapalı)
    swap_frac: float = 0.0                # V9 #14: takas edilen kanal oranı
    p_thin: float = 0.0                   # V9 #14: asimetrik zamansal spike seyreltme olasılığı
    keep_min: float = 0.45                # V9 #14: seyreltmede en düşük spike tutma olasılığı
    keep_max: float = 1.0                 # V9 #14: seyreltmede en yüksek spike tutma olasılığı
    p_group_atten: float = 0.0            # Pencere boyu sabit küçük kanal grubu kazanç zayıflatması
    group_frac_min: float = 0.10          # Zayıflatılan kanal grubu alt oranı
    group_frac_max: float = 0.25          # Zayıflatılan kanal grubu üst oranı
    group_gain_min: float = 0.15          # Grup kazanç alt sınırı
    group_gain_max: float = 0.50          # Grup kazanç üst sınırı

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "AugSpec":
        a = cfg.get("augment") or {"enabled": False}
        if not a.get("enabled", False):
            return cls(False, 0.0, 0.0, 0.0, 0.0, 0.0, float(cfg["encoder"]["clip"]))
        return cls(True, float(a["p_drop"]), float(a["k_max_frac"]), float(a["p_gain"]), float(a["sigma_gain"]),
                   float(a.get("sigma_bias", 0.0)), float(cfg["encoder"]["clip"]), float(a.get("sigma_global", 0.0)),
                   float(a.get("sigma_offset", 0.0)), float(a.get("p_swap", 0.0)), float(a.get("swap_frac", 0.0)),
                   float(a.get("p_thin", 0.0)), float(a.get("keep_min", 0.45)), float(a.get("keep_max", 1.0)),
                   float(a.get("p_group_atten", 0.0)), float(a.get("group_frac_min", 0.10)),
                   float(a.get("group_frac_max", 0.25)), float(a.get("group_gain_min", 0.15)),
                   float(a.get("group_gain_max", 0.50)))


@torch.no_grad()
def augment_windows(x: torch.Tensor, z0: torch.Tensor, spec: AugSpec, gen: torch.Generator) -> torch.Tensor:
    """x: [B, L, C] x_norm pencereleri, z0: [B, C] pencerenin oturumuna ait sıfır kodu → bozulmuş kopya [B, L, C].

    Rastgele sayılar CPU üretecinden çekilir (tekrarlanabilir), sonra cihaza taşınır."""
    if not spec.enabled:
        return x
    B, L, C = x.shape
    dev = x.device
    z0_3d = z0.to(dev).unsqueeze(1)                                          # [B, 1, C]
    delta = x - z0_3d                                                        # [B, L, C] sıfır tabanı üstü spike darbesi
    k_max = max(1, math.ceil(spec.k_max_frac * C))
    # 1. kanal düşürme maskesi
    drop_w = torch.rand(B, generator=gen) < spec.p_drop                      # [B]
    k = torch.randint(1, k_max + 1, (B,), generator=gen)                     # [B]
    ranks = torch.rand(B, C, generator=gen).argsort(1).argsort(1)            # [B, C] rastgele sıra
    drop = (ranks < k.unsqueeze(1)) & drop_w.unsqueeze(1)                    # [B, C]
    # 2. asimetrik zamansal spike seyreltme (temporal spike thinning)
    thin_active = torch.zeros(B, 1, 1, dtype=torch.bool, device=dev)
    if spec.p_thin > 0.0:
        thin_w = (torch.rand(B, 1, 1, generator=gen) < spec.p_thin).float()  # [B, 1, 1]
        p_keep = spec.keep_min + (spec.keep_max - spec.keep_min) * torch.rand(B, 1, 1, generator=gen)   # [B, 1, 1]
        keep_prob = 1.0 - thin_w * (1.0 - p_keep)                            # [B, 1, 1]
        thin_mask = (torch.rand(B, L, C, generator=gen) < keep_prob).float().to(dev)   # [B, L, C]
        delta = delta * thin_mask                                            # [B, L, C]
        thin_active = thin_w.to(dev) > 0
    # 3. sıfır-taban koruyucu log-normal kazanç (g_c > 0) ve sınırlı ofset
    gain_w = (torch.rand(B, 1, generator=gen) < spec.p_gain).float()         # [B, 1]
    log_g = spec.sigma_gain * torch.randn(B, C, generator=gen)               # [B, C]
    if spec.sigma_global > 0.0:
        log_g = log_g + spec.sigma_global * torch.randn(B, 1, generator=gen) # [B, C]
    g_c = torch.exp(log_g * gain_w).to(dev).unsqueeze(1)                     # [B, 1, C] daima > 0
    b = torch.zeros(B, C)                                                    # [B, C]
    if spec.sigma_bias > 0.0:
        b = b + spec.sigma_bias * torch.randn(B, C, generator=gen)
    if spec.sigma_offset > 0.0:
        b = b + min(spec.sigma_offset, 0.05) * torch.randn(B, 1, generator=gen)
    b_c = (b * gain_w).to(dev).unsqueeze(1)                                  # [B, 1, C]
    pert = z0_3d + g_c * delta + b_c                                         # [B, L, C]
    active = (gain_w.to(dev).unsqueeze(1) > 0) | thin_active                 # [B, 1, 1]
    out = torch.where(active, pert, x.clone())                               # [B, L, C]
    # 3b. pencere boyu sabit küçük kanal grubu kazanç zayıflatması (her 4 ms'de yeniden seçilmez, z0 korunur)
    if spec.p_group_atten > 0.0:
        grp_w = torch.rand(B, generator=gen) < spec.p_group_atten            # [B]
        g_lo = max(1, math.ceil(spec.group_frac_min * C))
        g_hi = max(g_lo, math.ceil(spec.group_frac_max * C))
        k_grp = torch.randint(g_lo, g_hi + 1, (B,), generator=gen)           # [B]
        grp_ranks = torch.rand(B, C, generator=gen).argsort(1).argsort(1)    # [B, C]
        grp_mask = (grp_ranks < k_grp.unsqueeze(1)) & grp_w.unsqueeze(1)     # [B, C]
        grp_scale = spec.group_gain_min + (spec.group_gain_max - spec.group_gain_min) * torch.rand(B, 1, generator=gen)
        scale_c = torch.where(grp_mask, grp_scale.expand(B, C), torch.ones(B, C)).to(dev).unsqueeze(1)  # [B, 1, C]
        out = z0_3d + (out - z0_3d) * scale_c                                # [B, L, C]
    # 4. kanal düşürme doğrudan z0 tabanına çekilir
    out = torch.where(drop.to(dev).unsqueeze(1), z0_3d.expand_as(out), out)  # [B, L, C]
    # 5. çift tanh sıkıştırması yerine clamp
    out = torch.clamp(out, -spec.clip, spec.clip)                            # [B, L, C]
    if spec.p_swap > 0.0 and spec.swap_frac > 0.0:                           # #14: kimlik takası (eğitimde kapalı)
        n_sw = max(2, int(round(spec.swap_frac * C)))
        sw_w = torch.rand(B, generator=gen) < spec.p_swap                    # [B]
        perm = torch.arange(C).repeat(B, 1)                                  # [B, C]
        for i in torch.nonzero(sw_w).flatten().tolist():
            ch = torch.randperm(C, generator=gen)[:n_sw]
            perm[i, ch] = ch[torch.randperm(n_sw, generator=gen)]
        out = torch.gather(out, 2, perm.to(dev).unsqueeze(1).expand_as(out)) # [B, L, C]
    return out
