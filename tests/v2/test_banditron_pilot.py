from copy import deepcopy
from pathlib import Path

import pytest
import torch

from experiments.v2_banditron_pilot import (
    CONDITIONS,
    evaluate_session,
    load_checkpoint,
    load_pilot_data,
    scores,
    train_model,
)
from src.data.primate import Session
from src.utils.config import load_config
from src.v2.banditron_pilot import PilotSNN, VelocityBins, banditron_update, g0_input, stream_readout

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def cfg() -> dict:
    config = load_config(ROOT / "configs/v2_banditron_pilot.yaml")
    config["pilot"]["model"].update(hidden=4)
    config["pilot"]["train"].update(window_steps=8, batch_windows=4)
    return config


def test_equal_bins_clip_to_nearest_training_center() -> None:
    y = torch.tensor([[0.0, -4.0], [8.0, 4.0]])
    bins = VelocityBins.fit(y, 4)
    torch.testing.assert_close(bins.centers, torch.tensor([[1., 3., 5., 7.], [-3., -1., 1., 3.]]))
    sample = torch.tensor([[-100., 100.], [2.1, -2.1], [7.99, 0.01]])
    classes = bins.encode(sample)
    assert classes.tolist() == [[0, 3], [1, 0], [3, 2]]
    error = (bins.decode(classes) - sample).square()
    minimum = (sample.unsqueeze(-1) - bins.centers).square().amin(-1)
    torch.testing.assert_close(error, minimum)


def test_banditron_update_for_correct_exploration_and_incorrect_greedy() -> None:
    weight = torch.zeros(2, 3, 2)
    hidden = torch.tensor([1.0, 0.5])
    greedy, action = torch.tensor([0, 1]), torch.tensor([2, 1])
    banditron_update(weight, hidden, greedy, action, torch.tensor([True, False]), epsilon=0.3, rate=0.2)
    expected = torch.tensor([[[-0.2, -0.1], [0., 0.], [2., 1.]], [[0., 0.], [-0.2, -0.1], [0., 0.]]])
    torch.testing.assert_close(weight, expected)
    banditron_update(weight, hidden, greedy, greedy, torch.tensor([True, True]), epsilon=0.3, rate=0.2)
    expected[0, 0] += 0.05 * hidden  # pi(greedy) = 0.8; both terms modify the same row
    expected[1, 1] += 0.05 * hidden
    torch.testing.assert_close(weight, expected)


def test_readout_uses_feedback_after_current_prediction_without_mutating_model(cfg) -> None:
    model = PilotSNN(4, cfg["pilot"]["model"], 4.0).eval()
    with torch.no_grad():
        model.readout.weight.zero_()
        model.readout.bias.zero_()
    weights_before = deepcopy(model.state_dict())
    features = torch.ones((12, 4))
    a = stream_readout(model, features, feedback=lambda _, action: torch.ones_like(action, dtype=torch.bool),
                       epsilon=0.1, rate=0.5, seed=2)
    b = stream_readout(model, features, feedback=lambda _, action: torch.zeros_like(action, dtype=torch.bool),
                       epsilon=0.1, rate=0.5, seed=2)
    assert torch.equal(a.action[0], b.action[0])
    assert torch.equal(a.greedy[0], b.greedy[0])
    assert not torch.equal(a.weights, b.weights)
    assert torch.equal(a.action, stream_readout(
        model, features, feedback=lambda _, action: torch.ones_like(action, dtype=torch.bool),
        epsilon=0.1, rate=0.5, seed=2,
    ).action)
    for name, current in model.state_dict().items():
        torch.testing.assert_close(current, weights_before[name], rtol=0, atol=0)


def test_g0_uses_completed_blocks_only(cfg) -> None:
    ref = torch.arange(150).reshape(75, 2).remainder(3).eq(0).float()
    x = torch.zeros(60, 2)
    modified = x.clone()
    modified[:20, 0] = 1
    a = g0_input(x, ref, cfg["v9"], 4.0, 25)
    b = g0_input(modified, ref, cfg["v9"], 4.0, 25)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    torch.testing.assert_close(a[20:25], b[20:25])
    assert not torch.equal(a[25:], b[25:])
    with pytest.raises(ValueError, match="two complete"):
        g0_input(x, ref[:49], cfg["v9"], 4.0, 25)


def test_resume_matches_uninterrupted_training(cfg, tmp_path) -> None:
    rng = torch.Generator().manual_seed(20)
    x = (torch.rand(64, 4, generator=rng) > 0.4).float()
    y = torch.rand(64, 2, generator=rng)
    args = (x, y, "day0", cfg, 100, torch.device("cpu"))
    full, resumed = tmp_path / "full.pt", tmp_path / "resumed.pt"
    train_model(*args, 2, full)
    train_model(*args, 1, resumed)
    train_model(*args, 2, resumed, resume=True)
    a, b = load_checkpoint(full), load_checkpoint(resumed)
    assert a["epoch"] == b["epoch"] == 2
    assert torch.equal(a["order_rng"], b["order_rng"])
    for name in a["model"]:
        torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
    change = x.clone()
    change[0, 0] = 1 - change[0, 0]
    with pytest.raises(ValueError, match="same Day-0 data"):
        train_model(change, *args[1:], 3, resumed, resume=True)


def test_evaluate_scores_only_ayar_val_and_reports_matched_deltas(cfg) -> None:
    rng = torch.Generator().manual_seed(2)
    x = (torch.rand(100, 4, generator=rng) > 0.4).float()
    y = torch.rand(100, 2, generator=rng)
    model = PilotSNN(4, cfg["pilot"]["model"], 4.0).eval()
    bins = VelocityBins.fit(y[:50], 4)
    session = Session("tune", x, y, 50, 85)
    changed = y.clone()
    changed[85:] = 999.0
    rows = evaluate_session(model, bins, x[:50], session, cfg, 100, None)
    changed_rows = evaluate_session(model, bins, x[:50], Session("tune", x, changed, 50, 85), cfg, 100, None)
    assert [r["condition"] for r in rows] == list(CONDITIONS)
    for row, updated in zip(rows, changed_rows, strict=True):
        assert row["bins"] == 35
        assert {k: v for k, v in row.items() if k != "session_seconds"} == {
            k: v for k, v in updated.items() if k != "session_seconds"
        }
        assert row["r2"] <= row["oracle_r2"]
    s0, s1, s2, s3 = rows
    assert s2["matched_delta"] == s2["r2"] - s0["r2"]
    assert s3["matched_delta"] == s3["r2"] - s1["r2"]
    assert s3["g0_delta_with_banditron"] == s3["r2"] - s2["r2"]


def test_eval_rejects_test_sessions_and_missing_cache(cfg, tmp_path) -> None:
    cfg["data"]["cache_dir"] = str(tmp_path)
    tune = cfg["pilot"]["tune_sessions"]
    with pytest.raises(FileNotFoundError, match="reads local caches only"):
        load_pilot_data(cfg, include_tune=True)
    cfg["pilot"]["tune_sessions"] = [cfg["primates"]["indy"][1]]
    with pytest.raises(ValueError, match="distinct Indy AYAR"):
        load_pilot_data(cfg, include_tune=True)
    assert not list(tmp_path.iterdir()) and len(tune) == 2


def test_scores_reject_constant_targets() -> None:
    with pytest.raises(ValueError, match="nonzero variance"):
        scores(torch.ones(3, 2), torch.ones(3, 2))
