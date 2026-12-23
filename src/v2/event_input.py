"""Olay-tabanlı (event-driven) G0 giriş dönüşümü, önceden hesaplı sinaptik katkı tablosu A_{ji}(k) + B_j ve 45 nm CMOS enerji modeli.

Matematiksel eşdeğerlik:
  f_i(k) = clip · tanh( (ã_i · z_enc_i(k) + b̃_i) / clip )
  B_j    = b_j + Σ_{i=1}^C W_{ji} · f_i(0)
  A_{ji}(k) = W_{ji} · [f_i(k) - f_i(0)]
  I_{j,t} = B_j + Σ_{i: x_{i,t} > 0} A_{ji}(x_{i,t})

G0 blok parametreleri (m, ℓ) güncellendiğinde (ör. her 100 ms = 25 adımda) B_j ve A_{ji}(k) yeniden hesaplanır.
Pencere içinde k > K_max spike oluşursa bilgi kaybı olmadan anlık W_{ji}·[f_i(k)-f_i(0)] geri düşüşü (fallback) kullanılır.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import torch

from src.v2.data import ms_to_steps
from src.v2.encoder import SpikeEncoderV2
from src.v2.input_v9 import G0Ref, g0_apply, g0_block
from src.v2.neuromorphic_ops import E_AC_PJ, E_MAC_PJ

# Horowitz (2014) ISSCC 45 nm CMOS float32 sabitleri
E_MUL_PJ = 3.7         # 32-bit FP çarpma (E_MAC = 4.6 = 3.7 MUL + 0.9 ADD)
E_SRAM_32B_PJ = 5.0    # 32-bit lokal SRAM erişimi (~32 KB–128 KB banka, Horowitz 2014: ~5 pJ/32b)
E_SCALAR_F_PJ = 15.0   # Tek bir f_i(k) hesabı (sqrt + div + affine + tanh yaklaşık toplamı)


@dataclass
class EventInputTable:
    """Güncel G0 durumu için önceden hesaplanmış sessiz taban B_j ve aktif katkı tablosu A_{ji}(k)."""

    B: torch.Tensor       # [N]     b_j + Σ_i W_{ji} f_i(0)
    A: torch.Tensor | None  # [K_max, C, N]  W_{ji} (f_i(k) - f_i(0))  (factored modda None)
    df: torch.Tensor      # [K_max, C]     f_i(k) - f_i(0)
    f0: torch.Tensor      # [C]            f_i(0)
    a_g0: torch.Tensor    # [C]            g0 ölçeği ã
    b_g0: torch.Tensor    # [C]            g0 kayması b̃
    k_max: int


@dataclass
class EventStreamStats:
    """Olay-tabanlı giriş akışında ölçülen gerçek seyreklik ve yeniden hesaplama istatistikleri."""

    total_steps: int
    channels: int
    out_neurons: int
    block_steps: int
    k_max: int
    n_rebuilds: int
    total_active_events: int
    total_overflow_events: int
    max_observed_k: int
    mean_active_channels_per_step: float
    p_active: float
    overflow_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def channel_mapping_f(
    k_vals: torch.Tensor,
    enc: SpikeEncoderV2,
    a_g0: torch.Tensor,
    b_g0: torch.Tensor,
    clip: float,
) -> torch.Tensor:
    """k_vals: [..., C] ham spike sayımı → f_i(k) = clip · tanh((ã_i · z_enc_i(k) + b̃_i) / clip)."""
    z_enc = enc.zscore(k_vals)
    normed = a_g0 * z_enc + b_g0
    return clip * torch.tanh(normed / clip)


@torch.no_grad()
def build_event_table(
    w_in_weight: torch.Tensor,
    w_in_bias: torch.Tensor | None,
    enc: SpikeEncoderV2,
    g0_m: torch.Tensor,
    g0_l: torch.Tensor,
    m0: torch.Tensor,
    l0: torch.Tensor,
    clip: float,
    k_max: int,
    *,
    precompute_A: bool = True,
) -> EventInputTable:
    """Güncel G0 parametreleri (m, ℓ) için B_j ve A_{ji}(k) (k=1..k_max) tablolarını kurar.

    w_in_weight: [N, C], w_in_bias: [N] | None, g0_m/g0_l/m0/l0: [1, C] veya [C].
    """
    dev = w_in_weight.device
    C = w_in_weight.shape[1]
    _, a_g0, b_g0 = g0_apply(torch.zeros(1, C, device=dev), g0_m.reshape(1, C), g0_l.reshape(1, C),
                             m0.reshape(1, C), l0.reshape(1, C))
    a_1d = a_g0[0]                                                           # [C]
    b_1d = b_g0[0]                                                           # [C]

    ks = torch.arange(0, k_max + 1, device=dev, dtype=torch.float32).unsqueeze(1).expand(k_max + 1, C)  # [K+1, C]
    f_all = channel_mapping_f(ks, enc, a_1d, b_1d, clip)                     # [K+1, C]
    f0 = f_all[0]                                                            # [C]
    df = f_all[1:] - f0.unsqueeze(0)                                         # [K_max, C]

    # Sessiz taban B_j = b_j + Σ_i W_{ji} f_i(0)
    B = torch.matmul(w_in_weight, f0)                                        # [N]
    if w_in_bias is not None:
        B = B + w_in_bias

    # Aktif sinaptik katkı tablosu A_{ji}(k) = W_{ji} [f_i(k) - f_i(0)], şekil [K_max, C, N]
    A = None
    if precompute_A and k_max > 0:
        w_t = w_in_weight.transpose(0, 1).contiguous()                       # [C, N]
        A = df.unsqueeze(-1) * w_t.unsqueeze(0)                              # [K_max, C, N]

    return EventInputTable(B=B, A=A, df=df, f0=f0, a_g0=a_1d, b_g0=b_1d, k_max=k_max)


@torch.no_grad()
def _event_block_drive(
    x_blk_int: torch.Tensor,
    table: EventInputTable,
    w_in_weight: torch.Tensor,
    enc: SpikeEncoderV2,
    clip: float,
    *,
    precompute_A: bool,
) -> tuple[torch.Tensor, int, int]:
    """Tek bir G0 bloğu boyunca [T_b, C] ham spike sayımlarından olay-tabanlı I_{j,t} [T_b, N] üretir."""
    T_b, _ = x_blk_int.shape
    N = table.B.shape[0]
    drive = table.B.unsqueeze(0).expand(T_b, N).clone()                      # [T_b, N]

    nz = (x_blk_int > 0).nonzero(as_tuple=False)                             # [E, 2] -> (t, i)
    n_active = int(nz.shape[0])
    if n_active == 0:
        return drive, 0, 0

    t_idx = nz[:, 0]                                                         # [E]
    c_idx = nz[:, 1]                                                         # [E]
    k_val = x_blk_int[t_idx, c_idx]                                          # [E]

    in_tbl = k_val <= table.k_max
    n_overflow = int((~in_tbl).sum().item())

    if bool(in_tbl.any()):
        ti = t_idx[in_tbl]
        ci = c_idx[in_tbl]
        ki = k_val[in_tbl] - 1                                               # 0-tabanlı [0..k_max-1]
        if precompute_A and table.A is not None:
            contrib = table.A[ki, ci]                                        # [E_in, N] saf toplama (AC)
        else:
            w_t = w_in_weight.transpose(0, 1)                                # [C, N]
            contrib = table.df[ki, ci].unsqueeze(-1) * w_t[ci]               # [E_in, N]
        drive.index_add_(0, ti, contrib)

    if n_overflow > 0:
        to = t_idx[~in_tbl]
        co = c_idx[~in_tbl]
        ko = k_val[~in_tbl].float()
        # Yalnız taşan olaylar için tam f_i(k) - f_i(0) geri düşüşü (sıfır bilgi kaybı)
        z_ov = (torch.sqrt(ko + enc.anscombe_c) - enc.mean[co]) / (enc.std[co] + enc.eps)
        f_ov = clip * torch.tanh((table.a_g0[co] * z_ov + table.b_g0[co]) / clip)
        df_ov = f_ov - table.f0[co]
        w_t = w_in_weight.transpose(0, 1)
        drive.index_add_(0, to, df_ov.unsqueeze(-1) * w_t[co])

    return drive, n_active, n_overflow


@torch.no_grad()
def stream_event_g0_drive(
    x_raw: torch.Tensor,
    enc: SpikeEncoderV2,
    reference: G0Ref,
    cfg: dict[str, Any],
    w_in_weight: torch.Tensor,
    w_in_bias: torch.Tensor | None = None,
    *,
    k_max: int = 1,
    precompute_A: bool = True,
    block_steps_override: int | None = None,
) -> tuple[torch.Tensor, EventStreamStats]:
    """Ham spike sayımlarından [T, C] doğrudan G0 + olay-tabanlı giriş akımı I_{j,t} [T, N] üretir.

    G0 durumları her `block_steps` (varsayılan 100 ms = 25 adım) sonunda güncellenir ve her güncellemede
    `B_j` ve `A_{ji}(k)` yeniden hesaplanır. `block_g0` ile tam matematiksel eşdeğerdir.
    """
    dev = w_in_weight.device
    enc_d = copy.deepcopy(enc).to(dev)
    ref_d = reference.to(dev)
    x_dev = x_raw.to(dev)
    x_int = x_dev.round().to(torch.long).clamp(min=0)
    if not torch.equal(x_dev.float(), x_int.float()):
        raise ValueError("Olay-tabanlı tablo tamsayı spike sayımları bekler")

    opts = cfg["v9"]["g0"]
    block = int(block_steps_override) if block_steps_override is not None else ms_to_steps(opts["block_ms"], cfg["time"]["dt_ms"])
    clip = float(cfg["encoder"]["clip"])
    floor = float(opts["ls_floor"])

    m0 = ref_d.m0.unsqueeze(0)                                               # [1, C]
    l0 = ref_d.v0.clamp_min(floor).log().unsqueeze(0)                        # [1, C]
    mean, log_var = m0.clone(), l0.clone()
    pm, pl = ref_d.P0m.unsqueeze(0).clone(), ref_d.P0l.unsqueeze(0).clone()
    kick = torch.zeros(1, 1, device=dev)
    active_flag = torch.ones((), device=dev)

    T, C = x_int.shape
    N = w_in_weight.shape[0]
    drives: list[torch.Tensor] = []

    n_rebuilds = 0
    total_active = 0
    total_overflow = 0
    max_obs_k = int(x_int.max().item()) if T > 0 else 0

    # İlk blok başlangıcında tablo kurulur; ardından her G0 güncellemesinde yeniden kurulur
    table = build_event_table(w_in_weight, w_in_bias, enc_d, mean, log_var, m0, l0, clip, k_max, precompute_A=precompute_A)
    n_rebuilds += 1

    # G0 istatistik güncellemesi (z_enc üzerinde; blok ortalaması ve varyansı da olay-tabanlı hesaplanabilir)
    z0_enc = enc_d.zscore(torch.zeros(1, C, device=dev))[0]                  # [C]
    for pos in range(0, T, block):
        x_blk = x_int[pos: pos + block]                                      # [T_b, C]
        d_blk, na, no = _event_block_drive(x_blk, table, w_in_weight, enc_d, clip, precompute_A=precompute_A)
        drives.append(d_blk)
        total_active += na
        total_overflow += no

        if len(x_blk) == block:
            # G0 blok istatistikleri (mevcut `block_g0` ile bit-düzeyinde eşdeğerlik için aynı z_enc)
            z_blk = enc_d.zscore(x_blk.float())                              # [B_blk, C]
            ybar = z_blk.mean(0, keepdim=True)
            s_var = (z_blk - mean).square().mean(0, keepdim=True)
            mean, log_var, pm, pl = g0_block(mean, log_var, pm, pl, ybar, s_var, ref_d, block, kick, floor, active_flag)
            if pos + block < T:
                table = build_event_table(
                    w_in_weight, w_in_bias, enc_d, mean, log_var, m0, l0, clip, k_max, precompute_A=precompute_A
                )
                n_rebuilds += 1
    _ = z0_enc  # referans için saklandı

    out_drive = torch.cat(drives, dim=0) if drives else torch.empty(0, N, device=dev)
    p_act = float(total_active) / max(1, T * C)
    ov_rate = float(total_overflow) / max(1, T * C)
    stats = EventStreamStats(
        total_steps=T,
        channels=C,
        out_neurons=N,
        block_steps=block,
        k_max=k_max,
        n_rebuilds=n_rebuilds,
        total_active_events=total_active,
        total_overflow_events=total_overflow,
        max_observed_k=max_obs_k,
        mean_active_channels_per_step=float(total_active) / max(1, T),
        p_active=p_act,
        overflow_rate=ov_rate,
    )
    return out_drive, stats


def estimate_input_energy_45nm(
    channels: int,
    out_neurons: int,
    p_active: float,
    *,
    block_steps: int = 25,
    k_max: int = 1,
    overflow_rate: float = 0.0,
    sram_pj_per_32b: float = E_SRAM_32B_PJ,
) -> dict[str, dict[str, float]]:
    """Giriş katmanı (Anscombe+G0+tanh+W_in) için 45 nm CMOS işlem + ön-hesaplama + SRAM bellek enerjisi (nJ/adım).

    Üç yöntem karşılaştırılır:
      1. `dense`:              Her adımda 96 kanalın tümü dönüştürülüp W_in @ y_t çarpılır.
      2. `event_precomputed_A`: I = B_j + Σ_{x>0} A_{ji}(k); her G0 bloğunda B_j ve A_{ji}(k) yeniden hesaplanır.
      3. `event_factored_W`:    I = B_j + Σ_{x>0} W_{ji}·Δf_i(k); her G0 bloğunda yalnız B_j ve Δf_i(k) güncellenir.
    """
    C, N = float(channels), float(out_neurons)
    T_blk = float(max(1, block_steps))
    K = float(max(1, k_max))
    k_act = float(p_active) * C                                              # adım başına ortalama aktif kanal
    k_ov = float(overflow_rate) * C                                          # k > k_max taşma (Indy'de 0)
    k_in = max(0.0, k_act - k_ov)

    # G0 istatistik güncellemesi (tüm yöntemlerde ortak: aktif olay toplama + T_blk'da bir C skaler güncelleme)
    g0_common_compute_nj = (k_act * 2.0 * E_AC_PJ + (C * 12.0 * E_MAC_PJ) / T_blk) * 1e-3
    g0_common_sram_nj = ((C * 8.0 * sram_pj_per_32b) / T_blk) * 1e-3

    # --- 1. Yoğun (Dense) mevcut yöntem ---
    dense_enc_nj = (C * E_SCALAR_F_PJ) * 1e-3                                # 96 kanal sqrt+z+g0+tanh
    dense_mac = C * N                                                        # 96 * N MAC
    dense_compute_nj = dense_enc_nj + (dense_mac * E_MAC_PJ) * 1e-3 + g0_common_compute_nj
    # Bellek: W_in okuma (C*N) + bias okuma (N) + y okuma (C)
    dense_sram_access = C * N + N + C
    dense_sram_nj = (dense_sram_access * sram_pj_per_32b) * 1e-3 + g0_common_sram_nj
    dense_total_nj = dense_compute_nj + dense_sram_nj

    # --- 2. Önceden hesaplı A_{ji}(k) + B_j (Kullanıcının tam denklemi) ---
    # (a) Aktif adım: B_j yükle (N) + k_in aktif kanal için N AC + A[:, i, k] SRAM okuma
    evA_step_ac = k_in * N
    evA_step_ov_mac = k_ov * N
    evA_step_compute_nj = (evA_step_ac * E_AC_PJ + evA_step_ov_mac * E_MAC_PJ + k_ov * E_SCALAR_F_PJ) * 1e-3
    evA_step_sram_access = N + k_act * N                                     # B_j + k_act sütun A (veya W) okuma
    evA_step_sram_nj = (evA_step_sram_access * sram_pj_per_32b) * 1e-3

    # (b) G0 blok güncellemesinde amortize ön-hesaplama (T_blk adımda bir):
    #     - (K+1)*C adet f_i(k) skaler hesabı + K*C çıkarma
    #     - B_j = b_j + W @ f(0): C*N MAC (W tek geçişte okunup hem B_j hem A_{ji}(k) için kaynaştırılır)
    #     - A_{ji}(k) = W_{ji} * df_i(k): K*C*N MUL
    #     - Bellek: W okuma (C*N, kaynaştırılmış) + B yazma (N) + A yazma (K*C*N)
    evA_pre_compute_nj = (
        ((K + 1.0) * C * E_SCALAR_F_PJ + (C * N) * E_MAC_PJ + (K * C * N) * E_MUL_PJ) / T_blk
    ) * 1e-3
    evA_pre_sram_access = (C * N + N + K * C * N) / T_blk
    evA_pre_sram_nj = (evA_pre_sram_access * sram_pj_per_32b) * 1e-3

    evA_compute_nj = evA_step_compute_nj + evA_pre_compute_nj + g0_common_compute_nj
    evA_sram_nj = evA_step_sram_nj + evA_pre_sram_nj + g0_common_sram_nj
    evA_total_nj = evA_compute_nj + evA_sram_nj

    # --- 3. Çarpanlı (Factored) olay-tabanlı: B_j + Σ W_{ji} · Δf_i(k) (A tablosu yazımı yok!) ---
    evW_step_mac = k_act * N
    evW_step_compute_nj = (evW_step_mac * E_MAC_PJ + k_ov * E_SCALAR_F_PJ) * 1e-3
    evW_step_sram_access = N + k_act * N + k_in                              # B_j + k_act sütun W + df_i(k)
    evW_step_sram_nj = (evW_step_sram_access * sram_pj_per_32b) * 1e-3

    # Ön-hesaplama: yalnız B_j (C*N MAC, W okuma + B yazma) ve ufak df tablosu (K*C)
    evW_pre_compute_nj = (((K + 1.0) * C * E_SCALAR_F_PJ + (C * N) * E_MAC_PJ) / T_blk) * 1e-3
    evW_pre_sram_access = (C * N + N + K * C) / T_blk
    evW_pre_sram_nj = (evW_pre_sram_access * sram_pj_per_32b) * 1e-3

    evW_compute_nj = evW_step_compute_nj + evW_pre_compute_nj + g0_common_compute_nj
    evW_sram_nj = evW_step_sram_nj + evW_pre_sram_nj + g0_common_sram_nj
    evW_total_nj = evW_compute_nj + evW_sram_nj

    return {
        "dense": {
            "compute_nj": dense_compute_nj,
            "precompute_nj": 0.0,
            "sram_nj": dense_sram_nj,
            "total_nj": dense_total_nj,
            "compute_uw_250hz": dense_compute_nj * 0.25,
            "total_uw_250hz": dense_total_nj * 0.25,
            "extra_sram_bytes": 0.0,
            "ratio_vs_dense_compute": 1.0,
            "ratio_vs_dense_total": 1.0,
        },
        "event_precomputed_A": {
            "step_compute_nj": evA_step_compute_nj,
            "precompute_nj": evA_pre_compute_nj,
            "compute_nj": evA_compute_nj,
            "step_sram_nj": evA_step_sram_nj,
            "precompute_sram_nj": evA_pre_sram_nj,
            "sram_nj": evA_sram_nj,
            "total_nj": evA_total_nj,
            "compute_uw_250hz": evA_compute_nj * 0.25,
            "total_uw_250hz": evA_total_nj * 0.25,
            "extra_sram_bytes": (K * C * N + N + K * C) * 4.0,               # float32 A + B + df
            "ratio_vs_dense_compute": dense_compute_nj / max(1e-12, evA_compute_nj),
            "ratio_vs_dense_total": dense_total_nj / max(1e-12, evA_total_nj),
        },
        "event_factored_W": {
            "step_compute_nj": evW_step_compute_nj,
            "precompute_nj": evW_pre_compute_nj,
            "compute_nj": evW_compute_nj,
            "step_sram_nj": evW_step_sram_nj,
            "precompute_sram_nj": evW_pre_sram_nj,
            "sram_nj": evW_sram_nj,
            "total_nj": evW_total_nj,
            "compute_uw_250hz": evW_compute_nj * 0.25,
            "total_uw_250hz": evW_total_nj * 0.25,
            "extra_sram_bytes": (N + K * C) * 4.0,                           # float32 B + df (A yok!)
            "ratio_vs_dense_compute": dense_compute_nj / max(1e-12, evW_compute_nj),
            "ratio_vs_dense_total": dense_total_nj / max(1e-12, evW_total_nj),
        },
    }
