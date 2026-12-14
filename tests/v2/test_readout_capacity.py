import pytest
import torch

from experiments.v2_axis_reinforce import BASELINE_NLMS_EPS, BASELINE_NLMS_RATE, v9_nlms
from experiments.v2_readout_capacity import (
    NLMS_EPS,
    NLMS_RATE,
    capacity_rows,
    corrected_outputs,
    fit_corrections,
    stream_nlms_pair,
)


def test_capacity_separates_cross_axis_mixing_from_hidden_correction() -> None:
    grid = torch.arange(-1, 2, dtype=torch.float64)
    fixed = torch.cartesian_prod(grid, grid)
    extra = (fixed[:, 0] * fixed[:, 1])[:, None]
    features = torch.cat((fixed, extra), dim=1)
    matrix = torch.tensor([[1.0, 0.4], [-0.8, 0.9]], dtype=torch.float64)
    target = fixed @ matrix.T + extra * torch.tensor([0.7, 0.3], dtype=torch.float64)
    fit = fit_corrections(fixed, features, target)
    prediction = corrected_outputs(fixed, features, fit)
    mse = {key: (value - target).square().mean() for key, value in prediction.items()}
    assert mse["features"] < mse["matrix"] < mse["diagonal"]
    torch.testing.assert_close(fit["matrix"], matrix, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(prediction["features"], target, atol=1e-12, rtol=1e-12)
    for value in corrected_outputs(fixed[:1] * 0, features[:1] * 0, fit).values():
        assert not value.any()


def test_capacity_coefficients_only_use_chronological_fit_half() -> None:
    x = torch.arange(1, 15, dtype=torch.float64)
    fixed = torch.stack((x, x.square()), dim=1)
    features = torch.cat((fixed, x[:, None] ** 3), dim=1)
    target = torch.stack((x.square() * 0.7, -x * 0.4), dim=1)
    _, first = capacity_rows(fixed, features, target, cut=7)
    target[7:] += torch.flip(x[7:], dims=[0])[:, None]
    _, second = capacity_rows(fixed, features, target, cut=7)
    assert first == second


def test_clipping_keeps_small_signed_errors_and_changes_only_later_predictions() -> None:
    features = torch.ones(3, 1)
    target = torch.tensor([[10.0, -0.1], [0.0, 0.0], [0.0, 0.0]])
    weights, bias = torch.zeros(2, 1), torch.zeros(2)
    limit = torch.tensor([1.0, 0.5])
    predictions, updates, clipped = stream_nlms_pair(features, target, weights, bias, limit)
    factor = NLMS_RATE / (1.0 + NLMS_EPS)
    assert clipped[0].tolist() == [True, False]
    assert updates[0, 0, 0].item() == pytest.approx(factor * 10.0)
    assert updates[1, 0, 0].item() == pytest.approx(factor)
    torch.testing.assert_close(updates[:, 0, 1], torch.full((2,), factor * 0.1))
    torch.testing.assert_close(predictions[:, 0], torch.zeros(2, 2))
    torch.testing.assert_close(predictions[:, 1, 1], torch.full((2,), -factor * 0.1))
    assert not weights.any()
    target[-1, 0] = -100.0
    changed_predictions, changed_updates, _ = stream_nlms_pair(features, target, weights, bias, limit)
    torch.testing.assert_close(changed_predictions, predictions, rtol=0, atol=0)
    assert not torch.equal(changed_updates[:, -1], updates[:, -1])


@pytest.mark.parametrize("compensate", [False, True])
def test_delayed_nlms_updates_after_scoring_and_uses_the_waiting_features(compensate: bool) -> None:
    trace = torch.tensor([[[2.]], [[7.]], [[5.]], [[1.]]])
    target = torch.tensor([[1., -2.], [0., 0.], [0., 0.], [0., 0.]])
    initial, bias = torch.zeros(1, 2, 1), torch.zeros(2)
    result = v9_nlms(trace, target, initial, bias, delay_steps=2, compensate=compensate)
    torch.testing.assert_close(result[:3], torch.zeros_like(result[:3]))
    expected = 2 * BASELINE_NLMS_RATE / (4 + BASELINE_NLMS_EPS) * target[0]
    torch.testing.assert_close(result[3], expected)
    target[1:] += 20
    torch.testing.assert_close(
        result, v9_nlms(trace, target, initial, bias, delay_steps=2, compensate=compensate),
    )


def test_nlms_delay_compensation_recalculates_past_error_with_current_weights() -> None:
    trace = torch.ones(4, 1, 1)
    target = torch.tensor([[1., -1.]]).expand(4, -1)
    initial, bias = torch.zeros(1, 2, 1), torch.zeros(2)
    plain = v9_nlms(trace, target, initial, bias, delay_steps=1)
    corrected = v9_nlms(trace, target, initial, bias, delay_steps=1, compensate=True)
    gain = BASELINE_NLMS_RATE / (1 + BASELINE_NLMS_EPS)
    torch.testing.assert_close(plain[:3], corrected[:3])
    torch.testing.assert_close(plain[3], 2 * gain * target[0])
    torch.testing.assert_close(corrected[3], gain * (2 - gain) * target[0])
