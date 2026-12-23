"""Nöromorfik işlem (AC / MAC / SOP) ve 45 nm CMOS enerji tahmini (NeuroBench & Horowitz 2014).

Ölçülen gerçek ortalama ateşleme oranına (`firing_rate`, adım başına nöron başına spike) göre:
  - PLIF SNN: tekrarlayan katman `W_rec @ s(t−1)` ve okuma izi spike eklemesi seyrek toplamadır (AC).
  - tau_gru ANN: 3 kapılı (`z, r, h`) sürekli durum olduğundan tüm tekrarlayan/girdi çarpımları yoğun MAC'tir.
Enerji sabitleri (Horowitz 2014, 45 nm CMOS float32):
  E_AC  = 0.9 pJ / AC
  E_MAC = 4.6 pJ / MAC
"""

from dataclasses import asdict, dataclass
from typing import Any

from src.v2.model import V2Model

E_AC_PJ = 0.9    # float32 toplama (Horowitz 2014, 45 nm)
E_MAC_PJ = 4.6   # float32 çarpma-toplama (Horowitz 2014, 45 nm)


@dataclass
class OpsBreakdown:
    mode: str
    input_dim: int
    neurons: int
    heads: int
    out_dim: int
    total_params: int
    firing_rate: float
    # Omurga (adım başına)
    backbone_input_mac: float
    backbone_rec_ac: float
    backbone_rec_mac: float
    backbone_state_ac: float
    backbone_state_mac: float
    # Okuma (5 başlık, sabit ileri yol)
    readout_trace_ac: float
    readout_trace_mac: float
    readout_linear_mac: float
    # Toplam sabit ileri yol (omurga + okuma)
    forward_ac: float
    forward_mac: float
    forward_sop: float
    forward_energy_nj: float
    # Tekrarlayan katman özel kıyas
    recurrent_energy_nj: float
    # Çevrimiçi adaptasyon eki (adım başına, isteğe bağlı)
    adapt_condition: str
    adapt_mac: float
    total_energy_nj: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_step_ops(
    model: V2Model,
    firing_rate: float,
    *,
    adapt_condition: str = "g0",
    pca_k_per_head: int = 64,
) -> OpsBreakdown:
    """Bir zaman adımındaki (4 ms) AC, MAC, SOP ve 45 nm CMOS enerji tüketimini (nJ) hesaplar."""
    bb, ro = model.backbone, model.readout
    C, N, K, D = int(bb.C), int(bb.N), int(ro.K), int(ro.weight.shape[1])
    total_params = int(sum(p.numel() for p in model.parameters()))
    f = float(firing_rate)

    if bb.mode == "plif":
        topo = getattr(bb, "topology", "dense")
        if topo == "dense":
            # Girdi projeksiyonu: sürekli x_norm [C] -> [N] yoğun MAC
            bb_in_mac = float(C * N)
            # Tekrarlayan katman: ikili s(t-1) -> yalnız ateşleyen nöronlar için toplama (AC)
            bb_rec_ac = float(f * N * N)
            bb_rec_mac = 0.0
        elif topo == "single_lowrank":
            # Girdi projeksiyonu: C -> N; düşük-rütbeli rekürans: Vᵀ·s seyrek AC + U·z yoğun MAC
            r = int(getattr(bb, "rec_rank", 32))
            bb_in_mac = float(C * N)
            bb_rec_ac = float(f * N * r)
            bb_rec_mac = float(N * r)
        elif topo == "hier_2layer":
            # Katman 1 (N1 hızlı): C -> N1 yoğun MAC; Katman 1->2 (W_12): s1 ikili → seyrek AC
            # Katman 2 (N2 yavaş): düşük-rütbeli (V2ᵀ·s2 AC + U2·z MAC) veya yoğun AC
            n1, n2 = int(bb.n_fast), int(bb.n_slow)
            r = int(getattr(bb, "rec_rank", 0))
            bb_in_mac = float(C * n1)
            w12_ac = float(f * n1 * n2)
            if r > 0:
                bb_rec_ac = w12_ac + float(f * n2 * r)
                bb_rec_mac = float(n2 * r)
            else:
                bb_rec_ac = w12_ac + float(f * n2 * n2)
                bb_rec_mac = 0.0
        else:
            raise ValueError(f"Bilinmeyen PLIF topolojisi: {topo}")
        # Durum güncellemesi: i_syn sönümleme + v sönümleme + (1-β)*i_syn (3N MAC), yumuşak sıfırlama (f*N AC)
        bb_st_ac = float(f * N)
        bb_st_mac = float(3 * N)
        # 5 başlık okuma izi: κ*r (K*N MAC) + spike anında (1-κ) ekleme (f*K*N AC)
        ro_tr_ac = float(f * K * N)
        ro_tr_mac = float(K * N)
    else:
        # tau_gru / spiking_gru: 3 kapı (z, r, h)
        bb_in_mac = float(3 * C * N)
        if bb.mode == "spiking_gru":
            bb_rec_ac = float(3 * f * N * N)
            bb_rec_mac = 0.0
            bb_st_ac = float(f * N)
            bb_st_mac = float(4 * N)
            ro_tr_ac = float(f * K * N)
            ro_tr_mac = float(K * N)
        else:
            # tau_gru: sürekli gizli durum V -> tüm tekrarlayan işlemler yoğun MAC
            bb_rec_ac = 0.0
            bb_rec_mac = float(3 * N * N)
            bb_st_ac = 0.0
            bb_st_mac = float(4 * N)
            ro_tr_ac = 0.0
            ro_tr_mac = float(2 * K * N)

    ro_lin_mac = float(K * D * N)
    fwd_ac = bb_rec_ac + bb_st_ac + ro_tr_ac
    fwd_mac = bb_in_mac + bb_rec_mac + bb_st_mac + ro_tr_mac + ro_lin_mac
    fwd_sop = fwd_ac + fwd_mac
    fwd_nj = (fwd_ac * E_AC_PJ + fwd_mac * E_MAC_PJ) * 1e-3
    rec_nj = (bb_rec_ac * E_AC_PJ + bb_rec_mac * E_MAC_PJ) * 1e-3

    # Çevrimiçi adaptasyon maliyeti (adım başına MAC)
    kp = K * pca_k_per_head
    if adapt_condition == "g0":
        adapt_mac = 0.0
    elif adapt_condition.startswith("full_nlms"):
        # Gecikme telafili ileri + norm + dış çarpım güncellemesi
        adapt_mac = float(2 * K * D * N + 2 * K * N)
    elif adapt_condition.startswith("pca_nlms"):
        # Başlık başına PCA izdüşümü (K*N*k) + D*kp ileri + gecikme telafisi + dış çarpım
        adapt_mac = float(K * N * pca_k_per_head + 3 * D * kp + kp)
    elif adapt_condition.startswith("pca_kf"):
        # PCA izdüşümü + P@z + Joseph rank-1 kovaryans güncellemesi (~4*kp^2)
        adapt_mac = float(K * N * pca_k_per_head + 4 * kp * kp + 3 * D * kp)
    else:
        raise ValueError(f"Bilinmeyen adaptasyon koşulu: {adapt_condition}")

    tot_nj = fwd_nj + (adapt_mac * E_MAC_PJ) * 1e-3
    return OpsBreakdown(
        mode=bb.mode, input_dim=C, neurons=N, heads=K, out_dim=D, total_params=total_params,
        firing_rate=f,
        backbone_input_mac=bb_in_mac, backbone_rec_ac=bb_rec_ac, backbone_rec_mac=bb_rec_mac,
        backbone_state_ac=bb_st_ac, backbone_state_mac=bb_st_mac,
        readout_trace_ac=ro_tr_ac, readout_trace_mac=ro_tr_mac, readout_linear_mac=ro_lin_mac,
        forward_ac=fwd_ac, forward_mac=fwd_mac, forward_sop=fwd_sop,
        forward_energy_nj=fwd_nj, recurrent_energy_nj=rec_nj,
        adapt_condition=adapt_condition, adapt_mac=adapt_mac, total_energy_nj=tot_nj,
    )
