"""320-PCA NLMS vs Kalman, Huber hata kırpması ve Seçenek B (pencere boyu kanal grubu zayıflatma + takas) testleri."""

import torch

from src.v2.augment import AugSpec, augment_windows
from src.v2.online_readout_cmp import (
    fit_per_head_pca, rolling_error_curve, stream_full_nlms, stream_pca_kalman_320, stream_pca_nlms_320,
)


def test_option_b_augmentation_window_constant_and_z0_preserving() -> None:
    """Kanal grubu zayıflatması ve kanal takası pencere boyu sabittir (4 ms'de bir değişmez) ve z0'ı korur."""
    B, L, C = 4, 50, 32
    z0 = torch.full((B, C), -0.5)
    # Sabit sinyal: tüm adımlarda her kanal aynı değerde (delta = 1.0 + 0.01*c)
    ch_vals = 1.0 + 0.01 * torch.arange(C, dtype=torch.float32)
    x = z0.unsqueeze(1) + ch_vals.view(1, 1, C).expand(B, L, C)

    spec = AugSpec(
        enabled=True, p_drop=0.0, k_max_frac=0.0, p_gain=0.0, sigma_gain=0.0,
        sigma_bias=0.0, clip=3.0, p_group_atten=1.0, group_frac_min=0.25, group_frac_max=0.25,
        group_gain_min=0.2, group_gain_max=0.4, p_swap=0.0, swap_frac=0.0,
    )
    out = augment_windows(x, z0, spec, torch.Generator().manual_seed(100))
    # Pencere boyu sabit: zaman ekseninde sıfır varyans!
    assert (out[:, 1:, :] - out[:, :-1, :]).abs().max().item() < 1e-6
    # Zayıflatılan kanalların oranı 0.2..0.4 arasında, diğerleri 1.0
    ratios = (out[:, 0, :] - z0) / (x[:, 0, :] - z0)
    atten = ratios < 0.99
    assert (atten.sum(dim=1) == 8).all()  # %25 of 32 = 8 kanal
    assert (ratios[atten] >= 0.2 - 1e-5).all() and (ratios[atten] <= 0.4 + 1e-5).all()

    # Sıfır girdi (x == z0) zayıflatmadan etkilenmez
    x_zero = z0.unsqueeze(1).expand(B, L, C).clone()
    out_zero = augment_windows(x_zero, z0, spec, torch.Generator().manual_seed(100))
    torch.testing.assert_close(out_zero, x_zero)

    # Hafif kanal takası da pencere boyu sabit (zaman boyunca aynı permütasyon)
    spec_swap = AugSpec(
        enabled=True, p_drop=0.0, k_max_frac=0.0, p_gain=0.0, sigma_gain=0.0,
        sigma_bias=0.0, clip=3.0, p_group_atten=1.0, p_swap=1.0, swap_frac=0.25,
    )
    out_sw = augment_windows(x, z0, spec_swap, torch.Generator().manual_seed(100))
    assert (out_sw[:, 1:, :] - out_sw[:, :-1, :]).abs().max().item() < 1e-6


def test_per_head_pca_and_shared_320_delayed_prequential() -> None:
    """Başlık başına k bileşenli PCA ortonormaldir; NLMS, kırpmalı NLMS ve Kalman gecikmeli prequential sırayı korur."""
    torch.manual_seed(100)
    m, K, N, k = 120, 5, 24, 8  # 5*8 = 40 bileşen (320'nin ölçekli karşılığı)
    tr_traces = torch.randn(m, K, N)
    tr_pred = torch.randn(m, 2)
    tr_y = tr_pred + 0.3 * torch.randn(m, 2)
    basis = fit_per_head_pca(tr_traces, tr_pred, tr_y, k_per_head=k)
    assert basis.components.shape == (K, N, k)
    assert basis.total_components == K * k
    for h in range(K):
        torch.testing.assert_close(basis.components[h].T @ basis.components[h], torch.eye(k), rtol=1e-4, atol=1e-4)

    T, delay = 180, 125
    ev_traces = torch.randn(T, K, N)
    zeta = basis.project(ev_traces)
    assert zeta.shape == (T, K * k)
    fixed = torch.randn(T, 2)
    target = torch.randn(T, 2)
    w_anc = torch.randn(K, 2, N) * 0.05
    b_mean = torch.zeros(2)

    # Üç yöntemde de ilk delay+1 adım (0..125) güncelleme öncesi sabit tahminle birebir aynı!
    res_nlms = stream_pca_nlms_320(zeta, fixed, target, delay_steps=delay, rate=0.01, clip_limit=basis.day0_err_q95)
    res_kf = stream_pca_kalman_320(zeta, fixed, target, delay_steps=delay, q=1e-5, r_obs=0.5, p0=1e-4, wolf_c=3.0)
    res_full = stream_full_nlms(ev_traces, target, w_anc, b_mean, delay_steps=delay, rate=0.01, clip_limit=basis.day0_err_q95)

    torch.testing.assert_close(res_nlms.prediction[: delay + 1], fixed[: delay + 1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(res_kf.prediction[: delay + 1], fixed[: delay + 1], rtol=0.0, atol=0.0)
    assert res_nlms.n_params == 2 * K * k
    assert res_kf.n_params == 2 * K * k
    assert res_full.n_params == K * 2 * N

    # Etiket sızıntısı: target[5] değişince t <= 5 + delay (130) değişemez!
    target_mut = target.clone()
    target_mut[5] += 100.0
    for fn in (
        lambda tgt: stream_pca_nlms_320(zeta, fixed, tgt, delay_steps=delay, rate=0.01, clip_limit=basis.day0_err_q95),
        lambda tgt: stream_pca_kalman_320(zeta, fixed, tgt, delay_steps=delay, q=1e-5, r_obs=0.5, p0=1e-4, wolf_c=3.0),
        lambda tgt: stream_full_nlms(ev_traces, tgt, w_anc, b_mean, delay_steps=delay, rate=0.01, clip_limit=basis.day0_err_q95),
    ):
        a = fn(target).prediction
        b = fn(target_mut).prediction
        torch.testing.assert_close(a[: 5 + delay + 1], b[: 5 + delay + 1], rtol=0.0, atol=0.0)
        assert not torch.allclose(a[5 + delay + 1 :], b[5 + delay + 1 :])

    # Zaman içi hata eğrisi
    curve = rolling_error_curve(res_kf.prediction, target, dt_ms=4.0, window_s=0.2, step_s=0.1)
    assert set(curve["thirds"].keys()) == {"early", "mid", "late"}
    assert len(curve["windows"]) >= 1
