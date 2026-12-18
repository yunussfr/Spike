"""Causality and set-order regression tests for the cross-day comparison."""

import pytest
import torch

from experiments.v2_crossday_candidates import delay_profile, delayed_nlms, stream
from src.v2.indy_author_models import author_bins, hold_to_spike_grid
from src.v2.crossday_candidates import RATE_WINDOWS, Decoder, activity_profile, causal_rates
from src.v2.online_readout_cmp import stream_pca_nlms_320


def test_trailing_rate_includes_current_bin_only():
    x = torch.tensor([[[1.0], [2.0], [4.0], [8.0], [16.0], [32.0]]])
    expected = torch.tensor([1., 3., 7., 15., 31., 62.]) / RATE_WINDOWS[0]
    torch.testing.assert_close(causal_rates(x)[0, :, 0, 0], expected)


def test_author_bin_bridge_has_no_future_observations():
    x = torch.arange(1., 13.).reshape(1, 12, 1)
    pooled = author_bins(x)
    torch.testing.assert_close(pooled.flatten(), torch.tensor([0.2, 4., 9.]))
    expected = torch.tensor([0.2] * 5 + [4.] * 5 + [9.] * 2)
    torch.testing.assert_close(hold_to_spike_grid(pooled, 12).flatten(), expected)


@pytest.mark.parametrize("name", ("tcn", "profile_transformer", "spiking_corinfomax"))
def test_stream_has_bounded_causal_context(name):
    rng = torch.Generator().manual_seed(12)
    x = torch.rand(205, 4, generator=rng)
    y = torch.rand(175, 2, generator=rng)
    changed = x.clone()
    changed[160:] = 7
    device = torch.device("cpu")
    profile = torch.rand(4, 4, generator=rng)
    scaling = (torch.zeros(4, 3), torch.ones(4, 3), torch.zeros(2), torch.ones(2))
    model = Decoder(name, 4, 16).eval()
    full, _ = stream(model, (x, y, 30), scaling, profile, 175, device)
    chunked, _ = stream(model, (x, y, 30), scaling, profile, 61, device)
    contaminated, _ = stream(model, (changed, y, 30), scaling, profile, 61, device)
    torch.testing.assert_close(full, chunked, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(chunked[:130], contaminated[:130], atol=3e-6, rtol=2e-5)


def test_profile_transformer_invariant_to_joint_channel_permutation():
    model = Decoder("profile_transformer", 4, 16).eval()
    x = torch.rand(2, 30, 4, 3)
    profile = torch.rand(2, 4, 4)
    order = torch.tensor([3, 1, 0, 2])
    torch.testing.assert_close(model(x, profile)[0], model(x[:, :, order], profile[:, order])[0])


def test_unlabeled_context_uses_only_past_neural_activity():
    model = Decoder("context_transformer", 4, 16).eval()
    x = torch.rand(300, 4)
    y = torch.rand(270, 2)
    changed = x.clone()
    changed[180:] = 9
    profile = activity_profile(x[:30])
    scaling = (torch.zeros(4, 3), torch.ones(4, 3), torch.zeros(2), torch.ones(2))
    settings = {"update_context": (100, 50)}
    out, _ = stream(model, (x, y, 30), scaling, profile, 60, torch.device("cpu"), **settings)
    other, _ = stream(model, (changed, y + 2, 30), scaling, profile, 60, torch.device("cpu"), **settings)
    torch.testing.assert_close(out[:150], other[:150])

def test_label_delay_matches_v9_prequential_rule():
    fixed, z, y = torch.rand(80, 2), torch.rand(80, 4), torch.rand(80, 2)
    changed = y.clone()
    changed[30:] += 4
    prior = torch.zeros(4, 4)
    settings = (35, 5, 100, 10)
    torch.testing.assert_close(delay_profile(z, y, prior, *settings), delay_profile(z, changed, prior, *settings))
    clip = torch.tensor([0.5, 0.3])
    a = delayed_nlms(fixed, z, y, 5, [0.02], clip)[0]
    b = delayed_nlms(fixed, z, changed, 5, [0.02], clip)[0]
    torch.testing.assert_close(a[:36], b[:36])
    assert not torch.equal(a[36:], b[36:])
    ref = stream_pca_nlms_320(torch.cat((z, torch.ones(len(z), 1)), dim=1),
                             fixed, y, delay_steps=5, rate=0.02, clip_limit=clip)
    torch.testing.assert_close(a, ref.prediction)
    same_parameter_count = delayed_nlms(fixed, z, y, 5, [0.02], clip, add_bias=False)[0]
    ref_no_bias = stream_pca_nlms_320(z, fixed, y, delay_steps=5, rate=0.02, clip_limit=clip)
    torch.testing.assert_close(same_parameter_count, ref_no_bias.prediction)
