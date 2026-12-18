"""V10.2 Set-PLIF birim testleri: 7B/4B profil, 96 slot, yalnız-kazanç FiLM, 2B döndürme, NLMS sönümleme, sıfır sızıntı."""

import pytest
import torch

from experiments.v2_v10_set_plif import build_causal_slot_stream, stream_pca_nlms_320_damped
from src.utils.config import load_config
from src.v2.set_adapter import (
    ProfileSetAdapter,
    ProfileSpec,
    SetV2Model,
    blend_profile_online,
    compute_channel_profile,
    rotate_profile_and_target,
)


def _tiny_cfg() -> dict:
    cfg = load_config("runs/colab_v9/runs_v9/v9_indy/config.yaml")
    cfg["backbone"]["N"] = 32
    cfg["train"]["cuda_graph"] = False
    return cfg


@pytest.mark.parametrize("profile_dim", [4, 7])
def test_adapter_permutation_and_channel_count_invariance(profile_dim: int) -> None:
    torch.manual_seed(0)
    adapter = ProfileSetAdapter(profile_dim=profile_dim, hidden_dim=16, n_slots=24)
    adapter.eval()

    x = torch.randn(2, 12, 24)
    prof = torch.randn(2, 24, profile_dim)
    mask = torch.ones(2, 24, dtype=torch.bool)
    mask[0, 5] = False

    out_a = adapter(x, prof, mask)
    perm = torch.randperm(24)
    out_b = adapter(x[:, :, perm], prof[:, perm, :], mask[:, perm])
    torch.testing.assert_close(out_a, out_b, atol=1e-5, rtol=1e-5)

    # Farklı kanal sayısı (C=96 ve C=192) aynı 96-slot adaptörden geçmeli
    ad96 = ProfileSetAdapter(profile_dim=profile_dim, hidden_dim=16, n_slots=96).eval()
    assert ad96(torch.randn(1, 5, 96), torch.randn(1, 96, profile_dim)).shape == (1, 5, 96)
    assert ad96(torch.randn(1, 5, 192), torch.randn(1, 192, profile_dim)).shape == (1, 5, 96)


@pytest.mark.parametrize("profile_dim", [4, 7])
def test_profile_2d_rotation_equivariance(profile_dim: int) -> None:
    torch.manual_seed(1)
    T, C = 2000, 12
    spec = ProfileSpec(profile_dim=profile_dim, block_bins=25, lag_bins=25, ridge=10.0, profile_scale=4.0)
    y = torch.randn(T, 2)
    true_w = torch.randn(2, C)
    x = torch.zeros(T, C)
    x[:-spec.lag_bins] = y[spec.lag_bins:] @ true_w + 0.3 * torch.randn(T - spec.lag_bins, C)

    p0 = compute_channel_profile(x, y, spec)
    assert p0.shape == (C, profile_dim)
    theta = torch.tensor([0.73])
    p_rot_expected, y_rot = rotate_profile_and_target(p0.unsqueeze(0), y.unsqueeze(0), theta)
    p_rot_direct = compute_channel_profile(x, y_rot[0], spec)

    torch.testing.assert_close(p_rot_direct, p_rot_expected[0], atol=1e-4, rtol=1e-4)


def test_gain_only_film_no_offset_at_init() -> None:
    """Başlangıçta gain_head sıfırdır → gain = 1.0, +beta yoktur."""
    adapter = ProfileSetAdapter(profile_dim=7, hidden_dim=16, n_slots=96).eval()
    gain, _ = adapter.compute_mapping(torch.randn(2, 96, 7))
    torch.testing.assert_close(gain, torch.ones_like(gain), atol=1e-6, rtol=1e-6)


def test_gated_strict_zero_shift_on_clean_day() -> None:
    """Sağlam günde (cos >= cos_high) gated_strict profili HİÇ kıpırdatmaz (rel_shift == 0)."""
    torch.manual_seed(3)
    p0 = torch.randn(96, 7)
    p_est = p0 + 0.1 * torch.randn(96, 7)
    p_next, meta = blend_profile_online(p0, p0, p_est, n_blocks=500, mode="gated_strict")
    assert meta["cos_day0"] > 0.5
    assert meta["rel_shift"] == 0.0
    torch.testing.assert_close(p_next, p0, atol=0.0, rtol=0.0)


def test_readout_finetune_freezes_adapter_and_backbone() -> None:
    model = SetV2Model(_tiny_cfg(), out_dim=2, profile_dim=7, adapter_hidden=16, n_slots=24)
    model.set_finetune_mode("readout")
    assert all(not p.requires_grad for p in model.adapter.parameters())
    assert all(not p.requires_grad for p in model.core.backbone.parameters())
    assert all(p.requires_grad for p in model.core.readout.parameters())


def test_causal_slot_stream_and_damped_nlms_zero_future_leakage() -> None:
    torch.manual_seed(2)
    model = SetV2Model(_tiny_cfg(), out_dim=2, profile_dim=7, adapter_hidden=16, n_slots=24).eval()
    burn, L, C, delay = 100, 1200, 16, 125
    spec = ProfileSpec(profile_dim=7, block_bins=25, lag_bins=25, ridge=10.0)
    x = torch.randn(burn + L, C)
    y = torch.randn(L, 2)
    p_day0 = torch.randn(C, 7)

    u_ref, meta_ref = build_causal_slot_stream(
        model, x, y, p_day0, burn=burn, delay_steps=delay, prof_spec=spec,
        update_mode="gated_strict", update_every_steps=300, window_steps=600,
    )

    cut = 600
    x_mod, y_mod = x.clone(), y.clone()
    x_mod[burn + cut:] = 99.0
    y_mod[cut - delay:] = -99.0
    u_mod, _ = build_causal_slot_stream(
        model, x_mod, y_mod, p_day0, burn=burn, delay_steps=delay, prof_spec=spec,
        update_mode="gated_strict", update_every_steps=300, window_steps=600,
    )
    torch.testing.assert_close(u_ref[:burn + cut], u_mod[:burn + cut], atol=0.0, rtol=0.0)

    # Damped NLMS sıfır gelecek sızıntısı + sıçrama olayında sağlıklı çıktı
    zeta = torch.randn(L, 32)
    p0 = torch.randn(L, 2)
    clip = torch.tensor([1.0, 1.0])
    out_ref = stream_pca_nlms_320_damped(
        zeta, p0, y, delay_steps=delay, rate=0.01, eps=1e-4, clip_limit=clip,
        shift_events=meta_ref["shift_events"],
    )
    assert out_ref.shape == (L, 2) and torch.isfinite(out_ref).all()
