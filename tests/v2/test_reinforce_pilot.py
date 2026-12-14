from pathlib import Path

import torch
from torch import nn

from experiments.v2_axis_reinforce import axis_cost
from experiments.v2_banditron_pilot import evaluate_session, load_checkpoint, train_model
from src.data.primate import Session
from src.utils.config import load_config
from src.v2.banditron_pilot import PilotSNN
from src.v2.reinforce_pilot import RLNLMSConfig, VelocityScale, stream_reinforce, stream_rl_nlms

ROOT = Path(__file__).resolve().parents[2]


def test_scalar_cost_update_matches_gaussian_score_and_keeps_original_readout() -> None:
    readout = nn.Linear(3, 2)
    weight = readout.weight.detach().clone()
    bias = readout.bias.detach().clone()
    z = torch.tensor([[1., 0., 0.5]])
    seen = []

    def cost(step, action):
        seen.append((step, action.clone()))
        return 0.75

    result = stream_reinforce(readout, z, feedback=cost, sigma=0.2, rate=0.01, baseline_rate=0.1, seed=7)
    perturbation = result.actions[0] - result.proposals[0]
    expected = weight - 0.01 * 0.75 / (0.2**2) * torch.outer(perturbation, z[0])
    torch.testing.assert_close(result.weight, expected)
    torch.testing.assert_close(result.proposals[0], weight @ z[0] + bias)
    assert len(seen) == 1 and seen[0][0] == 0
    torch.testing.assert_close(seen[0][1], result.actions[0])
    torch.testing.assert_close(readout.weight, weight, rtol=0, atol=0)
    torch.testing.assert_close(readout.bias, bias, rtol=0, atol=0)


def test_cost_affects_only_later_proposals_and_same_seed_pairs_noise() -> None:
    readout = nn.Linear(2, 2, bias=False)
    z = torch.ones(8, 2)
    settings = {"sigma": 0.1, "rate": 0.01, "baseline_rate": 0.1, "seed": 7}
    a = stream_reinforce(readout, z, feedback=lambda step, _: 0.0, **settings)
    b = stream_reinforce(readout, z, feedback=lambda step, _: 1.0 if step == 3 else 0.0, **settings)
    torch.testing.assert_close(a.actions[:4], b.actions[:4], rtol=0, atol=0)
    torch.testing.assert_close(a.actions - a.proposals, b.actions - b.proposals)
    assert not torch.equal(a.proposals[4], b.proposals[4])


def test_axis_feedback_leaves_x_unchanged_when_only_y_cost_changes() -> None:
    readout = nn.Linear(2, 2, bias=False)
    features = torch.ones(8, 2)
    opts = {"sigma": 0.1, "rate": 0.01, "baseline_rate": 0.1, "seed": 7}
    target = torch.tensor([0.25, 0.5])

    def original(_step, action):
        return axis_cost(action, target)

    def changed(step, action):
        return axis_cost(action, target) + torch.tensor([0.0, 1.0 if step == 3 else 0.0])

    a = stream_reinforce(readout, features, axis_feedback=original, **opts)
    b = stream_reinforce(readout, features, axis_feedback=changed, **opts)
    torch.testing.assert_close(a.actions[:4], b.actions[:4], rtol=0, atol=0)
    torch.testing.assert_close(a.actions[:, 0], b.actions[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(a.weight[0], b.weight[0], rtol=0, atol=0)
    assert not torch.equal(a.proposals[4, 1], b.proposals[4, 1])
    torch.testing.assert_close(axis_cost(a.actions[0], target).sum(), (a.actions[0] - target).square().mean())


def test_rl_nlms_matches_two_manual_steps_and_keeps_axis_costs_independent() -> None:
    readout = nn.Linear(2, 2, bias=False, dtype=torch.float64)
    features = torch.tensor([[2., 1.], [1., 3.]], dtype=torch.float64)
    cfg = RLNLMSConfig(mu=0.02, anchor_rate=0.2, baseline_rate=0.1, sigma_start=0.2, sigma_end=0.1)
    costs = torch.tensor([[1., 2.], [1., 4.]], dtype=torch.float64)
    result = stream_rl_nlms(readout, features, lambda i, _a: costs[i], cfg, 7)
    expected = readout.weight.detach().clone()
    baseline = torch.zeros(2, dtype=torch.float64)
    for i, sigma in enumerate((cfg.sigma_start, cfg.sigma_end)):
        z = features[i]
        torch.testing.assert_close(result.proposals[i], expected @ z)
        perturbation = result.actions[i] - result.proposals[i]
        direction = (baseline - costs[i]) * perturbation / (sigma**2 * (z.square().sum() + cfg.eps))
        expected = expected + cfg.mu * torch.outer(direction, z) - cfg.anchor_rate * (expected - readout.weight)
        baseline = (1 - cfg.baseline_rate) * baseline + cfg.baseline_rate * costs[i]
    torch.testing.assert_close(result.weight, expected)
    torch.testing.assert_close(result.actions - result.proposals,
                               torch.randn((2, 2), generator=torch.Generator().manual_seed(7),
                                           dtype=torch.float64) * torch.tensor([[0.2], [0.1]], dtype=torch.float64))
    changed = stream_rl_nlms(readout, features, lambda i, _a: costs[i] + costs.new_tensor([0., 1.]), cfg, 7)
    torch.testing.assert_close(changed.weight[0], result.weight[0], rtol=0, atol=0)
    assert not torch.equal(changed.weight[1], result.weight[1])


def test_two_velocity_outputs_resume_and_evaluate_without_using_heldout_slice(tmp_path) -> None:
    cfg = load_config(ROOT / "configs/v2_reinforce_pilot.yaml")
    cfg["pilot"]["model"]["hidden"] = 4
    cfg["pilot"]["train"].update(window_steps=8, batch_windows=4)
    rng = torch.Generator().manual_seed(9)
    x_train = torch.rand((64, 4), generator=rng).gt(0.5).float()
    y_train = torch.rand((64, 2), generator=rng)
    args = (x_train, y_train, "day0", cfg, 100, torch.device("cpu"))
    full, resumed = tmp_path / "full.pt", tmp_path / "resumed.pt"
    train_model(*args, 2, full)
    train_model(*args, 1, resumed)
    train_model(*args, 2, resumed, resume=True)
    a, b = load_checkpoint(full), load_checkpoint(resumed)
    assert b["epoch"] == 2 and b["identity"]["target"] == "continuous_velocity"
    assert b["model"]["readout.weight"].shape == (2, 4)
    for name, value in a["model"].items():
        torch.testing.assert_close(value, b["model"][name], rtol=0, atol=0)

    scale = VelocityScale(b["velocity_mean"], b["velocity_std"])
    torch.testing.assert_close(scale.decode(scale.encode(y_train)), y_train)
    model = PilotSNN(4, cfg["pilot"]["model"], 4.0, continuous=True).eval()
    model.load_state_dict(b["model"])
    target = torch.rand((64, 2), generator=rng)
    tune = Session("tune", x_train, target, 20, 50)
    actual = evaluate_session(model, scale, x_train, tune, cfg, 100, None)
    target[50:] *= -100.0
    expected = evaluate_session(model, scale, x_train, tune, cfg, 100, None)
    for row, other in zip(actual, expected, strict=True):
        assert row["bins"] == 30
        assert {k: v for k, v in row.items() if k != "session_seconds"} == {
            k: v for k, v in other.items() if k != "session_seconds"
        }
    _, s1, _, s3 = actual
    assert s1["r2"] == s1["proposed_r2"]
    assert s3["matched_delta"] == s3["r2"] - s1["r2"]
    assert s3["proposed_matched_delta"] == s3["proposed_r2"] - s1["proposed_r2"]
