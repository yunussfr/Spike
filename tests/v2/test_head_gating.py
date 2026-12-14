import torch

from src.v2.head_gating import project_simplex, stream_head_gating


def test_project_simplex_uses_an_independent_convex_mix_per_axis() -> None:
    weights = torch.tensor([[2., -1.], [0., 2.], [-1., 0.]])
    projected = project_simplex(weights)
    torch.testing.assert_close(projected, torch.tensor([[1., 0.], [0., 1.], [0., 0.]]))
    torch.testing.assert_close(projected.sum(0), torch.ones(2))


def test_bias_uses_delayed_label_after_scoring() -> None:
    heads = torch.zeros(4, 5, 2)
    target = torch.tensor([[1., -2.], [3., 4.], [5., 6.], [7., 8.]])
    result = stream_head_gating(heads, target, delay_steps=2, rate=.01, adapt_weights=True, adapt_bias=True)
    torch.testing.assert_close(result.prediction[:3], torch.zeros(3, 2))
    torch.testing.assert_close(result.prediction[3], .01 * target[0])
    torch.testing.assert_close(result.head_weights, torch.full((5, 2), .2))
    changed = stream_head_gating(
        heads, torch.cat((target[:1], -target[1:])), delay_steps=2, rate=.01,
        adapt_weights=True, adapt_bias=True,
    )
    torch.testing.assert_close(changed.prediction, result.prediction)


def test_gating_starts_at_the_native_mean_and_changes_only_one_axis() -> None:
    heads = torch.tensor([[[1., 1.], [-1., -1.], [0., 0.], [.5, .5], [-.5, -.5]]]).repeat(6, 1, 1)
    target = torch.tensor([[1., 0.]]).repeat(6, 1)
    result = stream_head_gating(heads, target, delay_steps=1, rate=.1, adapt_weights=True, adapt_bias=False)
    torch.testing.assert_close(result.prediction[0], heads[0].mean(0))
    torch.testing.assert_close(result.head_weights[:, 1], torch.full((5,), .2))
    assert result.head_weights[0, 0] > .2
    assert not result.bias.any()
