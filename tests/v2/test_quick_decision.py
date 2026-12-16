"""Hızlı Karar Paketi birim testleri: SOP/enerji hesabı, tau_gru parametre eşleşmesi, Day-0-only G0 önseli."""

import torch

from experiments.v2_v9_kalman_aug_study import summarize_by_condition
from experiments.v2_v9_quick_decision import TAU_GRU_MATCHED_N, make_cfg
from src.utils.config import load_config
from src.v2.input_v9 import g0_ref
from src.v2.model import V2Model
from src.v2.neuromorphic_ops import E_AC_PJ, E_MAC_PJ, estimate_step_ops


def test_tau_gru_parameter_match_and_sop_energy() -> None:
    cfg_base = load_config("runs/colab_v9/runs_v9/v9_indy/config.yaml")
    m_plif = V2Model(make_cfg(cfg_base, n=500, mode="plif"), 96, 2)
    m_gru = V2Model(make_cfg(cfg_base, n=TAU_GRU_MATCHED_N, mode="tau_gru"), 96, 2)

    p_plif = sum(p.numel() for p in m_plif.parameters())
    p_gru = sum(p.numel() for p in m_gru.parameters())
    assert abs(p_plif - p_gru) / p_plif < 0.005  # %0.5 içinde birebir parametre eşleşmesi

    op_plif = estimate_step_ops(m_plif, firing_rate=0.025, adapt_condition="pca_nlms")
    op_gru = estimate_step_ops(m_gru, firing_rate=0.025, adapt_condition="pca_nlms")

    # PLIF tekrarlayan katman saf seyrek AC, tau_gru yoğun MAC
    assert op_plif.backbone_rec_mac == 0.0
    assert abs(op_plif.backbone_rec_ac - 0.025 * 500 * 500) < 1e-6
    assert op_gru.backbone_rec_ac == 0.0
    assert op_gru.backbone_rec_mac == 3 * TAU_GRU_MATCHED_N * TAU_GRU_MATCHED_N
    # Enerji tutarlılığı ve PLIF avantajı
    expected_rec_plif = op_plif.backbone_rec_ac * E_AC_PJ * 1e-3
    expected_rec_gru = op_gru.backbone_rec_mac * E_MAC_PJ * 1e-3
    assert abs(op_plif.recurrent_energy_nj - expected_rec_plif) < 1e-9
    assert abs(op_gru.recurrent_energy_nj - expected_rec_gru) < 1e-9
    assert op_gru.forward_energy_nj > 4.0 * op_plif.forward_energy_nj


def test_day0_only_g0_prior_without_pre_days() -> None:
    cfg = load_config("runs/colab_v9/runs_v9/v9_indy/config.yaml")
    torch.manual_seed(0)
    u = torch.randn(5000, 16)
    ref = g0_ref(u, [], B=25, dt_ms=4.0, cfg9=cfg["v9"])
    assert torch.allclose(ref.P0m, torch.full((16,), float(cfg["v9"]["g0"]["p0_floor"])))
    assert torch.allclose(ref.P0l, torch.full((16,), float(cfg["v9"]["g0"]["p0_floor"])))


def test_quick_decision_summary_schema() -> None:
    row = {
        "session": "indy_20160622_01", "condition": "pca_nlms_clip_0.01", "family": "pca_nlms",
        "online_params": 640, "r2_x": 0.75, "r2_y": 0.73, "r2": 0.74,
        "total_adapt_us_per_step": 88.0, "clipped_fraction": 0.12,
    }
    agg = summarize_by_condition([row])
    assert agg["pca_nlms_clip_0.01"]["mean_clipped_fraction"] == 0.12
    assert abs(agg["pca_nlms_clip_0.01"]["r2"] - 0.74) < 1e-9
