"""V10 Set-PLIF: Fiziksel 7 boyutlu (veya 4B) profil koşullu, sıra/sayı bağımsız FiLM-Set ön-ucu + donuk PLIF.

V10.2 düzeltmeleri:
  1. Fiziksel 7'li profil (profile_dim=7): hız yönü (a_v, b_v), ivme yönü (a_acc, b_acc),
     sürat korelasyonu (s_speed), 100 ms lag-1 ritim/otokorelasyon (lag1_ac), aktivite oynaklığı (act_feat).
     Tamamı kapalı form, 2B döndürmeye birebir eşdeğer (hız ve ivme vektörleri birlikte döner; diğer 3'ü değişmez).
  2. 96 slot (kanal sayısını 64'e indirgemeden tam kapasite W_in: 96 → 500).
  3. FiLM sadeleştirmesi: G0 ofseti zaten dengelediği için FiLM'de +beta yok; yalnız güvenilirlik kazancı (gain).
  4. Giriş profili ↔ çıkış NLMS sürtünme düzeltmesi:
     - Sağlam günlerde (cos >= cos_high) profil HİÇ kıpırdatılmaz (jump = 0).
     - Kopuk günlerde profil sıçradığında NLMS eski raflara ait ΔW birikimini sönümler ve eski-raf kuyruğunu atlar.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from src.v2.model import V2Model


@dataclass(frozen=True)
class ProfileSpec:
    """Kanal ilişki profili çıkarım ayarları (4B veya 7B fiziksel profil)."""

    profile_dim: int = 7          # 7: fiziksel 7'li [a_v, b_v, a_acc, b_acc, s_speed, lag1_ac, act_feat]; 4: klasik
    block_bins: int = 25          # 100 ms blok (4 ms * 25)
    lag_bins: int = 25            # 100 ms M1 kortikal-hız gecikmesi
    ridge: float = 40.0           # Ridge büzülmesi (~4-5 sn eşdeğer önsel)
    profile_scale: float = 4.0    # Korelasyon ölçek çarpanı (O(1) aralık)
    std_floor: float = 0.05       # Ölü kanalları sıfıra bölmekten koruyan alt sınır
    act_scale: float = 0.25       # act_std normalizasyon ölçeği
    eps: float = 1e-6


def compute_channel_profile(
    x_norm: torch.Tensor,
    y_std: torch.Tensor,
    spec: ProfileSpec = ProfileSpec(),
    *,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """Ölçekten bağımsız, nedensel 7B (veya 4B) kanal ilişki profili P ∈ R^{C × D_p}.

    7B sıra: [a_v, b_v, a_acc, b_acc, s_speed, lag1_ac, act_feat]
    4B sıra: [a_v, b_v, r_v, act_feat]
    """
    if x_norm.ndim != 2 or y_std.ndim != 2:
        raise ValueError(f"x_norm [T, C] ve y_std [T, 2] beklenir; gelen {tuple(x_norm.shape)}, {tuple(y_std.shape)}")
    if x_norm.shape[0] != y_std.shape[0] or y_std.shape[1] != 2:
        raise ValueError("x_norm ve y_std uzunluğu eşleşmeli ve y_std 2 boyutlu olmalı")
    if spec.profile_dim not in (4, 7):
        raise ValueError(f"profile_dim 4 veya 7 olmalı, verilen {spec.profile_dim}")

    T, C = x_norm.shape
    lag = int(spec.lag_bins)
    blk = int(spec.block_bins)
    dev = x_norm.device

    usable = T - lag
    n_blocks = usable // blk
    if n_blocks < 3:
        zeros = torch.zeros(C, spec.profile_dim, device=dev, dtype=torch.float32)
        if return_stats:
            return zeros, {"n_blocks": n_blocks, "mean_r": 0.0, "max_r": 0.0}
        return zeros

    end = n_blocks * blk
    xb = x_norm[:end].float().reshape(n_blocks, blk, C).mean(dim=1)          # [B_blk, C]
    yb = y_std[lag: lag + end].float().reshape(n_blocks, blk, 2).mean(dim=1)  # [B_blk, 2]

    act_std = xb.std(dim=0, unbiased=False)                                   # [C]
    xc = (xb - xb.mean(dim=0, keepdim=True)) / act_std.clamp(min=float(spec.std_floor)).unsqueeze(0)
    yc = yb - yb.mean(dim=0, keepdim=True)                                    # [B_blk, 2]
    eye2 = torch.eye(2, device=dev, dtype=torch.float32)

    # 1. Hız yönü (a_v, b_v): Ridge OLS (Y^T Y + λ I) W = Y^T X_unit
    w_v = torch.linalg.solve(yc.T @ yc + float(spec.ridge) * eye2, yc.T @ xc)  # [2, C]
    a_v = w_v[0] * float(spec.profile_scale)                                  # [C]
    b_v = w_v[1] * float(spec.profile_scale)                                  # [C]
    r_v = torch.hypot(a_v, b_v)                                               # [C]
    act_feat = (act_std / float(spec.act_scale)).clamp(max=3.0)               # [C]

    if spec.profile_dim == 4:
        profile = torch.stack((a_v, b_v, r_v, act_feat), dim=-1)              # [C, 4]
    else:
        # 2. İvme yönü (a_acc, b_acc): izotropik ölçekli hız farkı (tam 2B döndürme eşdeğerliği!)
        acc_raw = yb[1:] - yb[:-1]                                            # [B_blk-1, 2]
        acc_c = acc_raw - acc_raw.mean(dim=0, keepdim=True)
        acc_rms = (acc_c.square().mean()).sqrt().clamp(min=1e-4)              # skaler izotropik RMS
        acc_n = acc_c / acc_rms                                               # [B_blk-1, 2]
        xc_acc = xc[:-1] - xc[:-1].mean(dim=0, keepdim=True)                  # nedensel: ateşleme ivmeden önce
        w_acc = torch.linalg.solve(acc_n.T @ acc_n + float(spec.ridge) * eye2, acc_n.T @ xc_acc)  # [2, C]
        a_acc = w_acc[0] * float(spec.profile_scale)                          # [C]
        b_acc = w_acc[1] * float(spec.profile_scale)                          # [C]

        # 3. Sürat (speed = ||v||) korelasyonu (yönsüz hareket şiddeti, döndürmeye değişmez)
        spd = yb.norm(dim=-1)                                                 # [B_blk]
        spd_c = (spd - spd.mean()) / spd.std(unbiased=False).clamp(min=1e-4)  # [B_blk]
        s_speed = ((spd_c @ xc) / (spd_c @ spd_c + float(spec.ridge))) * float(spec.profile_scale)  # [C]

        # 4. Ritim / zamansal otokorelasyon (100 ms lag-1; patlayıcı vs tonik nöron ayrımı, döndürmeye değişmez)
        lag1_ac = (xc[:-1] * xc[1:]).mean(dim=0).clamp(-1.0, 1.0)             # [C]

        profile = torch.stack((a_v, b_v, a_acc, b_acc, s_speed, lag1_ac, act_feat), dim=-1)  # [C, 7]

    if return_stats:
        stats: dict[str, Any] = {
            "n_blocks": n_blocks,
            "mean_r": float(r_v.mean().item()),
            "max_r": float(r_v.max().item()),
            "mean_act": float(act_feat.mean().item()),
        }
        if spec.profile_dim == 7:
            stats["mean_r_acc"] = float(torch.hypot(profile[:, 2], profile[:, 3]).mean().item())
            stats["mean_abs_spd"] = float(profile[:, 4].abs().mean().item())
            stats["mean_lag1"] = float(profile[:, 5].mean().item())
        return profile, stats
    return profile


def rotate_profile_and_target(
    profile: torch.Tensor,
    y: torch.Tensor,
    angles: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2B hız hedefi y [B, L, 2] ile profil P [B, C, D_p]'yi aynı θ [B] açısıyla döndürür.

    4B: (a_v, b_v) döner; (r_v, act_feat) değişmez.
    7B: (a_v, b_v) ve (a_acc, b_acc) birlikte döner; (s_speed, lag1_ac, act_feat) değişmez.
    """
    c = torch.cos(angles)                                                     # [B]
    s = torch.sin(angles)                                                     # [B]

    vx, vy = y[..., 0], y[..., 1]                                             # [B, L]
    y_rot = torch.stack((c[:, None] * vx - s[:, None] * vy, s[:, None] * vx + c[:, None] * vy), dim=-1)

    av, bv = profile[..., 0], profile[..., 1]
    av_r = c[:, None] * av - s[:, None] * bv
    bv_r = s[:, None] * av + c[:, None] * bv

    if profile.shape[-1] == 4:
        p_rot = torch.stack((av_r, bv_r, profile[..., 2], profile[..., 3]), dim=-1)
    elif profile.shape[-1] == 7:
        aa, ba = profile[..., 2], profile[..., 3]
        aa_r = c[:, None] * aa - s[:, None] * ba
        ba_r = s[:, None] * aa + c[:, None] * ba
        p_rot = torch.stack(
            (av_r, bv_r, aa_r, ba_r, profile[..., 4], profile[..., 5], profile[..., 6]),
            dim=-1,
        )
    else:
        raise ValueError(f"Desteklenmeyen profil boyutu: {profile.shape[-1]}")
    return p_rot, y_rot


def perturb_profile(
    profile: torch.Tensor,
    sigma: float,
    gen: torch.Generator,
) -> torch.Tensor:
    """Eğitimde çevrimiçi profil gürültüsüne dayanıklılık için küçük Gauss gürültüsü ekler."""
    if sigma <= 0.0:
        return profile
    noise = torch.randn(profile.shape, generator=gen).to(profile.device, dtype=profile.dtype) * float(sigma)
    if profile.shape[-1] == 4:
        a = profile[..., 0] + noise[..., 0]
        b = profile[..., 1] + noise[..., 1]
        r = torch.hypot(a, b)
        act_feat = (profile[..., 3] + 0.5 * noise[..., 3]).clamp(min=0.0)
        return torch.stack((a, b, r, act_feat), dim=-1)
    if profile.shape[-1] == 7:
        out = profile + noise
        out = torch.stack(
            (
                out[..., 0],
                out[..., 1],
                out[..., 2],
                out[..., 3],
                out[..., 4],
                out[..., 5].clamp(-1.0, 1.0),
                (profile[..., 6] + 0.5 * noise[..., 6]).clamp(min=0.0),
            ),
            dim=-1,
        )
        return out
    raise ValueError(f"Desteklenmeyen profil boyutu: {profile.shape[-1]}")


class ProfileSetAdapter(nn.Module):
    """Fiziksel 7B (veya 4B) profil koşullu, sıra/sayı bağımsız, yalnız-kazanç FiLM-Set ön-uç adaptörü.

    Düzeltmeler (V10.2):
      - FiLM'den +beta kaldırıldı (G0 ofseti zaten dengeliyor); yalnız güvenilirlik kazancı: gain ∈ (0, 2).
      - Varsayılan n_slots = 96 (64'e sıkıştırma yok; W_in tam 96 → 500 genişliğinde kalır).
      - 7B profilde 6 kanonik popülasyon-vektörü çapası (v_x, v_y, acc_x, acc_y, speed, mean) + 90 öğrenilen slot.
      - 4 ms akışında tek doğrusal çarpım: u(t) = (x(t) * gain(P)) @ proj(P) + slot_bias.
    """

    def __init__(
        self,
        profile_dim: int = 7,
        hidden_dim: int = 32,
        n_slots: int = 96,
        init_slot_scale: float = 2.5,
    ) -> None:
        super().__init__()
        if profile_dim not in (4, 7):
            raise ValueError(f"profile_dim 4 veya 7 olmalı, verilen {profile_dim}")
        self.profile_dim = int(profile_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_slots = int(n_slots)
        self.n_anchor = 6 if self.profile_dim == 7 else 4
        if self.n_slots <= self.n_anchor:
            raise ValueError(f"n_slots > {self.n_anchor} olmalı, verilen {n_slots}")
        self.n_learned = self.n_slots - self.n_anchor

        self.mlp = nn.Sequential(
            nn.Linear(self.profile_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        # Yalnız güvenilirlik / önem kazancı (sıfırla başlatılır → başlangıçta gain = 1.0, +beta YOK)
        self.gain_head = nn.Linear(self.hidden_dim, 1)
        nn.init.zeros_(self.gain_head.weight)
        nn.init.zeros_(self.gain_head.bias)

        # Öğrenilebilir slot anahtar + değer başları + dustbin logit + slot ölçeği
        self.key_head = nn.Linear(self.hidden_dim, self.n_learned)
        self.val_head = nn.Linear(self.hidden_dim, self.n_learned)
        nn.init.zeros_(self.val_head.weight)
        nn.init.zeros_(self.val_head.bias)

        self.null_logit = nn.Parameter(torch.zeros(self.n_learned))           # [M_l]
        init_scales = torch.full((self.n_slots,), float(init_slot_scale))
        init_scales[:self.n_anchor] = 1.0
        self.slot_scale = nn.Parameter(init_scales)                           # [M]
        self.slot_bias = nn.Parameter(torch.zeros(self.n_slots))              # [M]

    def compute_mapping(
        self,
        profile: torch.Tensor,
        channel_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Profil P [B, C, D_p] ve aktif kanal maskesi [B, C] → (gain [B, C], proj [B, C, M])."""
        B, C, _ = profile.shape
        if channel_mask is None:
            m_bool = torch.ones(B, C, dtype=torch.bool, device=profile.device)
        else:
            m_bool = channel_mask.to(device=profile.device, dtype=torch.bool)
        m_f = m_bool.to(dtype=profile.dtype)                                  # [B, C]

        h = self.mlp(profile)                                                 # [B, C, H]
        gain = 1.0 + torch.tanh(self.gain_head(h).squeeze(-1))                # [B, C] ∈ (0, 2), ofset yok

        # 1. Kanonik popülasyon-vektörü çapaları (permütasyon/C-bağımsız, 2B döndürme eşdeğerli)
        av = profile[..., 0] * m_f
        bv = profile[..., 1] * m_f
        rv = torch.hypot(av, bv)
        rv2_n = (rv * rv).sum(dim=1, keepdim=True).clamp(min=1.0).sqrt()
        c_sum = m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        if self.profile_dim == 4:
            r1_sum = rv.sum(dim=1, keepdim=True).clamp(min=1.0)
            w_anchor = torch.stack((av / rv2_n, bv / rv2_n, rv / r1_sum, m_f / c_sum), dim=-1)  # [B, C, 4]
        else:
            aa = profile[..., 2] * m_f
            ba = profile[..., 3] * m_f
            ra = torch.hypot(aa, ba)
            ra2_n = (ra * ra).sum(dim=1, keepdim=True).clamp(min=1.0).sqrt()
            sp = profile[..., 4] * m_f
            sp2_n = (sp * sp).sum(dim=1, keepdim=True).clamp(min=1.0).sqrt()
            w_anchor = torch.stack(
                (av / rv2_n, bv / rv2_n, aa / ra2_n, ba / ra2_n, sp / sp2_n, m_f / c_sum),
                dim=-1,
            )                                                                 # [B, C, 6]

        # 2. Öğrenilebilir dustbin-softmax + işaretli değer kapılı set-attention slotları
        logits = self.key_head(h).masked_fill(~m_bool.unsqueeze(-1), -1e9)    # [B, C, M_l]
        null = self.null_logit.view(1, 1, self.n_learned).expand(B, 1, self.n_learned)
        alpha = torch.softmax(torch.cat((logits, null), dim=1), dim=1)[:, :C, :] * m_f.unsqueeze(-1)
        val = 1.0 + torch.tanh(self.val_head(h))                              # [B, C, M_l] ∈ (0, 2)
        w_learned = alpha * val                                               # [B, C, M_l]

        proj = torch.cat((w_anchor, w_learned), dim=-1) * self.slot_scale.view(1, 1, self.n_slots)  # [B, C, M]
        return gain, proj

    def apply_mapping(
        self,
        x: torch.Tensor,
        gain: torch.Tensor,
        proj: torch.Tensor,
    ) -> torch.Tensor:
        """Önceden hesaplanmış haritayı uygular (ofset yok). x: [B, L, C] → u: [B, L, M]."""
        x_mod = x * gain.unsqueeze(1)                                         # [B, L, C]
        return torch.einsum("blc,bcm->blm", x_mod, proj) + self.slot_bias.view(1, 1, self.n_slots)

    def apply_mapping_step(
        self,
        x_t: torch.Tensor,
        gain: torch.Tensor,
        proj: torch.Tensor,
    ) -> torch.Tensor:
        """Tek 4 ms adımı için. x_t: [B, C] → u_t: [B, M]."""
        return torch.einsum("bc,bcm->bm", x_t * gain, proj) + self.slot_bias.view(1, self.n_slots)

    def forward(
        self,
        x: torch.Tensor,
        profile: torch.Tensor,
        channel_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [B, L, C], profile: [B, C, D_p], channel_mask: [B, C] → u: [B, L, M]."""
        gain, proj = self.compute_mapping(profile, channel_mask)
        return self.apply_mapping(x, gain, proj)


class SetV2Model(nn.Module):
    """ProfileSetAdapter (M kanonik slot) + V2Model (500N PLIF omurga + 5 başlıklı okuma)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        out_dim: int = 2,
        *,
        profile_dim: int = 7,
        adapter_hidden: int = 32,
        n_slots: int = 96,
        mode: str | None = None,
    ) -> None:
        super().__init__()
        self.profile_dim = int(profile_dim)
        self.adapter = ProfileSetAdapter(
            profile_dim=profile_dim,
            hidden_dim=adapter_hidden,
            n_slots=n_slots,
        )
        self.core = V2Model(cfg, input_dim=n_slots, out_dim=out_dim, mode=mode)
        self.n_slots = int(n_slots)

    @property
    def backbone(self) -> nn.Module:
        return self.core.backbone

    @property
    def readout(self) -> nn.Module:
        return self.core.readout

    def reset_state(self, batch_size: int = 1) -> None:
        self.core.reset_state(batch_size)

    def forward(
        self,
        x: torch.Tensor,
        profile: torch.Tensor,
        channel_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, L, C], profile: [B, C, D_p] → v̂: [B, L, D_out], nöron başına oran: [N]."""
        u = self.adapter(x, profile, channel_mask)                            # [B, L, M]
        return self.core(u)

    def set_finetune_mode(self, mode: str) -> None:
        """full: tüm ağ eğitilir; readout: adaptör + PLIF omurgası tamamen donuk, yalnız okuma başlıkları eğitilir."""
        if mode not in ("full", "readout"):
            raise ValueError(f"mode: full | readout, verilen {mode!r}")
        train_front = mode == "full"
        for p in self.adapter.parameters():
            p.requires_grad_(train_front)
        for p in self.core.backbone.parameters():
            p.requires_grad_(train_front)
        for p in self.core.readout.parameters():
            p.requires_grad_(True)


def profile_cosine_alignment(p_ref: torch.Tensor, p_new: torch.Tensor, eps: float = 1e-6) -> float:
    """İki oturumun kanal hız-yön profilleri [C, 2] arasındaki küresel kosinüs benzerliği (ρ ∈ [-1, 1])."""
    a = p_ref[:, :2].reshape(-1).float()
    b = p_new[:, :2].reshape(-1).float()
    denom = float(a.norm().item() * b.norm().item())
    if denom < eps:
        return 0.0
    return float((a @ b).item() / denom)


def blend_profile_online(
    p_day0: torch.Tensor,
    p_curr: torch.Tensor,
    p_est: torch.Tensor,
    n_blocks: int,
    *,
    prior_blocks: float = 100.0,
    ema_alpha: float = 0.25,
    mode: str = "gated_strict",
    cos_low: float = 0.18,
    cos_high: float = 0.32,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Çevrimiçi yavaş profil güncellemesi.

    mode:
      - 'gated_strict': Sağlam günlerde (cos >= cos_high) profil HİÇ kıpırdatılmaz (jump = 0 → P = P_day0,
                        ince ayar tamamen G0 + NLMS'e bırakılır). Yalnız kimlik koptuğunda (cos < cos_high)
                        profil güncellenir ve NLMS sönümleme sinyali üretir.
      - 'direct':       Her durumda Day-0 önceli ile pencere tahminini güven oranıyla harmanlar.
      - 'soft':         Geniş pencere tahminine EMA ile yumuşak kaydırma.
    """
    conf = float(n_blocks) / (float(n_blocks) + float(prior_blocks))          # ∈ [0, 1)
    cos_sim = profile_cosine_alignment(p_day0, p_est)
    if mode == "soft":
        step = float(ema_alpha) * conf
        p_next = (1.0 - step) * p_curr + step * p_est
    elif mode == "direct":
        p_next = (1.0 - conf) * p_day0 + conf * p_est
    elif mode == "gated_strict":
        if cos_sim >= cos_high:
            # Normal gün: giriş profilini HİÇ kıpırdatma → NLMS ile sürtünme sıfır!
            p_next = p_day0.clone()
        elif cos_sim <= cos_low:
            p_next = (1.0 - conf) * p_day0 + conf * p_est
        else:
            jump = (cos_high - cos_sim) / max(1e-6, cos_high - cos_low)
            w = conf * jump
            p_next = (1.0 - w) * p_day0 + w * p_est
    else:
        raise ValueError(f"Bilinmeyen profil güncelleme modu: {mode!r}")

    if p_next.shape[-1] == 4:
        r_next = torch.hypot(p_next[:, 0], p_next[:, 1])
        p_out = torch.stack((p_next[:, 0], p_next[:, 1], r_next, p_next[:, 3]), dim=-1)
    else:
        p_out = p_next

    # NLMS sönümleme için göreli profil değişim büyüklüğü
    rel_shift = float((p_out - p_curr).norm().item() / (p_curr.norm().item() + 1e-6))
    return p_out, {"conf": conf, "cos_day0": cos_sim, "rel_shift": rel_shift}


def estimate_set_plif_ops(
    n_channels: int,
    n_slots: int,
    n_neurons: int,
    firing_rate: float,
    n_heads: int = 5,
    out_dim: int = 2,
) -> dict[str, float]:
    """45 nm CMOS (Horowitz 2014: E_AC=0.9 pJ, E_MAC=4.6 pJ) ileri yol 4 ms adım enerjisi."""
    e_ac, e_mac = 0.9e-3, 4.6e-3                                              # nJ
    # Yalnız-kazanç FiLM: C çarpma + C*M matris çarpımı (ofset yok)
    mac_adapter = float(n_channels * n_slots + n_channels)
    mac_win = float(n_slots * n_neurons)
    ac_wrec = float(firing_rate * n_neurons * n_neurons)
    mac_readout = float(n_heads * n_neurons * out_dim)
    total_mac = mac_adapter + mac_win + mac_readout
    total_ac = ac_wrec
    energy_nj = total_mac * e_mac + total_ac * e_ac
    return {
        "mac_adapter": mac_adapter,
        "mac_win": mac_win,
        "ac_wrec": ac_wrec,
        "mac_readout": mac_readout,
        "total_mac": total_mac,
        "total_ac": total_ac,
        "energy_nj_per_step": energy_nj,
        "power_uw_250hz": energy_nj * 0.25,
    }
