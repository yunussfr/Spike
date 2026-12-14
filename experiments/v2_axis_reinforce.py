"""Compare axis-wise reinforcement and normalized RL-NLMS on the Indy checkpoints."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_banditron_pilot import (  # noqa: E402
    load_checkpoint, load_pilot_data, scores, training_identity, training_slice, write_csv,
)
from experiments.v9_common import Sessions  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.v2.banditron_pilot import PilotSNN, g0_input  # noqa: E402
from src.v2.data import ms_to_steps  # noqa: E402
from src.v2.model import V2Model  # noqa: E402
from src.v2.online_v9 import stream_v9  # noqa: E402
from src.v2.readout_v9 import nlms_update  # noqa: E402
from src.v2.reinforce_pilot import RLNLMSConfig, VelocityScale, stream_reinforce, stream_rl_nlms  # noqa: E402
from src.v2.stream_spec_v9 import V9Cond, V9Refs  # noqa: E402

SESSION = "indy_20160927_04"
BASELINE_NLMS_RATE = 0.01
BASELINE_NLMS_EPS = 1.0e-6
NLMS_DELAYS_MS = (0, 100, 500)


def file_info(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def axis_cost(action: Tensor, target: Tensor) -> Tensor:
    """The two entries sum to the original mean squared cost for the same action."""
    return 0.5 * (action - target).square()


def result_row(
    name: str, actions: Tensor, proposals: Tensor, y: Tensor, scale: VelocityScale,
) -> dict:
    ax, ay, avg = scores(scale.decode(actions), y)
    px, py, pavg = scores(scale.decode(proposals), y)
    return {
        "session": SESSION, "condition": name, "bins": len(y), "r2_x": ax, "r2_y": ay, "r2": avg,
        "proposed_r2_x": px, "proposed_r2_y": py, "proposed_r2": pavg,
    }


@torch.no_grad()
def run_pilot(run: Path, rl_nlms: RLNLMSConfig | None = None) -> tuple[list[dict], dict]:
    cfg = load_config(run / "config.yaml")
    checkpoint_path = run / "last.pt"
    ckpt = load_checkpoint(checkpoint_path)
    identity = ckpt["identity"]
    if identity.get("target") != "continuous_velocity":
        raise ValueError("The pilot checkpoint must have continuous velocity targets")
    d0, sessions = load_pilot_data(cfg, include_tune=True)
    day0_x, day0_y = training_slice(d0, identity["bins"])
    if training_identity(day0_x, day0_y, d0.name, cfg, identity["seed"]) != identity:
        raise ValueError("Pilot configuration or Day-0 data does not match the checkpoint")
    session = next(s for s in sessions if s.name == SESSION)
    val = session.split("val")
    y = session.y[val]
    dt = cfg["time"]["dt_ms"]
    model = PilotSNN(d0.D_in, cfg["pilot"]["model"], dt, continuous=True).eval().requires_grad_(False)
    model.load_state_dict(ckpt["model"])
    block = ms_to_steps(float(cfg["v9"]["g0"]["block_ms"]), dt)
    x = session.x[val].gt(0).float()
    z = model.features(g0_input(x, day0_x, cfg["v9"], dt, block))
    scale = VelocityScale(ckpt["velocity_mean"], ckpt["velocity_std"])
    target = scale.encode(y)
    options = {"seed": identity["seed"], **cfg["pilot"]["reinforce"]}
    detail = {
        "checkpoint": file_info(checkpoint_path), "epoch": ckpt["epoch"], "hidden": model.h2.out_features,
        "eval_start": val.start, "eval_end_exclusive": val.stop, "dt_ms": dt,
        "cost_per_axis": "0.5 * standardized axis error squared", "label_delay_ms": 0,
    }
    if rl_nlms is not None:
        detail["rl_nlms"] = {"seed": options["seed"], **asdict(rl_nlms)}
        rows = rl_nlms_rows(model.readout, (model.features(x), z), y, scale, rl_nlms, options["seed"])
        return rows, detail

    fixed = model.readout(z)
    shared = stream_reinforce(
        model.readout, z, feedback=lambda i, a: (a - target[i]).square().mean().item(), **options,
    )
    separate = stream_reinforce(
        model.readout, z, axis_feedback=lambda i, a: axis_cost(a, target[i]), **options,
    )
    rows = [
        result_row("g0", fixed, fixed, y, scale),
        result_row("reinforce_shared", shared.actions, shared.proposals, y, scale),
        result_row("reinforce_per_axis", separate.actions, separate.proposals, y, scale),
    ]
    return rows, {**detail, "reinforce": options}


@torch.no_grad()
def rl_nlms_rows(
    readout: nn.Linear, features: tuple[Tensor, Tensor], y: Tensor, scale: VelocityScale,
    cfg: RLNLMSConfig, seed: int,
) -> list[dict]:
    """Compare G0 on/off with fixed readout and with RL-NLMS on the same samples."""
    target = scale.encode(y)
    rows = {}
    for use_g0, z in zip((False, True), features, strict=True):
        fixed = readout(z)
        result = stream_rl_nlms(readout, z, lambda i, a: axis_cost(a, target[i]), cfg, seed)
        rows[use_g0, False] = result_row("g0" if use_g0 else "fixed", fixed, fixed, y, scale)
        rows[use_g0, True] = result_row(
            "g0_rl_nlms" if use_g0 else "rl_nlms", result.actions, result.proposals, y, scale,
        )
    for (use_g0, adapt), row in rows.items():
        row.update(
            g0=use_g0, rl_nlms=adapt,
            delta_g0=row["r2"] - rows[False, adapt]["r2"] if use_g0 else "",
            delta_rl_nlms=row["r2"] - rows[use_g0, False]["r2"] if adapt else "",
            proposed_delta_rl_nlms=row["proposed_r2"] - rows[use_g0, False]["proposed_r2"] if adapt else "",
        )
    return list(rows.values())


@torch.no_grad()
def v9_nlms(
    trace: Tensor, target: Tensor, initial: Tensor, bias: Tensor, *,
    delay_steps: int = 0, compensate: bool = False,
) -> Tensor:
    """Score the current prediction before updating from the newly available past label."""
    if delay_steps < 0:
        raise ValueError("Feedback delay must be non-negative")
    weight = initial[None].clone()
    rate = trace.new_full((1,), BASELINE_NLMS_RATE)
    on = trace.new_ones(1)
    predictions = torch.empty_like(target)
    for step, r in enumerate(trace.unbind()):
        pred = torch.einsum("kdn,kn->kd", weight[0], r).mean(0) + bias
        predictions[step] = pred
        old_step = step - delay_steps
        if old_step < 0:
            continue
        # Index the recorded trace in chronological order, as in the native FIFO replay.
        old_r = trace[old_step]
        reference = predictions[old_step]
        if compensate and delay_steps:
            reference = torch.einsum("kdn,kn->kd", weight[0], old_r).mean(0) + bias
        weight = nlms_update(
            weight, initial[None], (target[old_step] - reference)[None], old_r[None], rate,
            alpha=0.0, eps=BASELINE_NLMS_EPS, on=on,
        )
    return predictions


def nlms_delay_rows(
    trace: Tensor, fixed: Tensor, target: Tensor, y: Tensor, scale: VelocityScale,
    initial: Tensor, bias: Tensor, dt: float,
) -> list[dict]:
    rows = [
        {**result_row("g0", fixed, fixed, y, scale), "delay_ms": "", "delay_steps": "", "feedback_updates": 0},
    ]
    for delay_ms in NLMS_DELAYS_MS:
        delay_steps = ms_to_steps(delay_ms, dt) if delay_ms else 0
        conditions = [("g0_nlms", False)]
        if delay_steps:
            conditions.append(("g0_nlms_dc", True))
        for name, compensate in conditions:
            pred = v9_nlms(trace, target, initial, bias, delay_steps=delay_steps, compensate=compensate)
            rows.append({
                **result_row(name, pred, pred, y, scale),
                "delay_ms": delay_ms, "delay_steps": delay_steps,
                "feedback_updates": max(0, len(y) - delay_steps),
            })
    return rows


@torch.no_grad()
def run_v9(
    run: Path, v9_run: Path, refs_path: Path, rl_nlms: RLNLMSConfig | None = None, *,
    nlms_delays: bool = False,
) -> tuple[list[dict], dict]:
    pilot_config = load_config(run / "config.yaml")
    seed = int(load_checkpoint(run / "last.pt")["identity"]["seed"])
    cfg = load_config(v9_run / "config.yaml")
    device = torch.device("cpu")
    sessions = Sessions(cfg, "indy", device)
    if SESSION not in sessions.roles.tune or cfg["data"]["biological_delay"] != 0:
        raise ValueError("V9 replay needs the matching AYAR session and zero biological delay")
    pr = sessions.prep(SESSION)
    val = pr.session.split("val")
    y = pr.session.y[val]
    dt = cfg["time"]["dt_ms"]
    if dt != pilot_config["time"]["dt_ms"]:
        raise ValueError("V9 and the pilot must use the same sample interval")
    checkpoint_path = v9_run / f"multiday_indy_seed{seed}.pt"
    model = V2Model(cfg, pr.session.D_in, y.shape[1]).to(device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    refs = V9Refs.load(refs_path, device)
    if refs.meta.get("day0") != sessions.roles.day0 or not model.readout.anchored.item():
        raise ValueError("V9 G0 references or readout anchor do not match the native checkpoint")
    stream = stream_v9(
        model, pr, val.start, val.stop, [V9Cond("A"), V9Cond("G0", input="g0")],
        refs, cfg, "indy", graph=False, trace_condition=1 if rl_nlms is None else (0, 1),
    )
    trace = stream.readout_trace
    weight, bias = model.readout.w_anchor, model.readout.b_anchor.mean(0)
    heads, axes, neurons = weight.shape
    flat_readout = nn.Linear(heads * neurons, axes).eval().requires_grad_(False)
    flat_readout.weight.copy_(weight.transpose(0, 1).reshape(axes, -1))
    flat_readout.bias.copy_(bias)
    scale = VelocityScale(pr.y_mu, pr.y_sd)
    options = {"seed": seed, **pilot_config["pilot"]["reinforce"]}
    detail = {
        "checkpoint": file_info(checkpoint_path), "g0_refs": file_info(refs_path),
        "g0_burnin_ms": cfg["v9"]["burnin_ms"], "neurons": neurons, "readout_heads": heads,
        "eval_start": val.start, "eval_end_exclusive": val.stop, "dt_ms": dt,
        "cost_per_axis": "0.5 * standardized axis error squared", "label_delay_ms": 0,
    }
    if rl_nlms is not None:
        trace.div_(heads)
        features = (trace[:, 0].flatten(1), trace[:, 1].flatten(1))
        for index, readout_input in enumerate(features):
            torch.testing.assert_close(flat_readout(readout_input), stream.pred[index], atol=1e-5, rtol=1e-5)
        detail["rl_nlms"] = {"seed": seed, **asdict(rl_nlms)}
        return rl_nlms_rows(flat_readout, features, y, scale, rl_nlms, seed), detail

    flat = trace.flatten(1) / heads
    fixed = stream.pred[1]
    # Verify that all native readout heads and the native bias reproduce the G0 output.
    torch.testing.assert_close(flat_readout(flat), fixed, atol=1e-5, rtol=1e-5)
    target = pr.y[val]
    nlms_settings = {"rate": BASELINE_NLMS_RATE, "eps": BASELINE_NLMS_EPS, "anchor_penalty": 0.0}
    if nlms_delays:
        detail.pop("label_delay_ms")
        detail.pop("cost_per_axis")
        detail.update(nlms=nlms_settings, label_delays_ms=list(NLMS_DELAYS_MS),
                      feedback="score current prediction before the update with the label arriving at that step")
        return nlms_delay_rows(trace, fixed, target, y, scale, weight, bias, dt), detail

    nlms = v9_nlms(trace, target, weight, bias)
    axis = stream_reinforce(
        flat_readout, flat, axis_feedback=lambda i, a: axis_cost(a, target[i]), **options,
    )
    rows = [
        result_row("g0", fixed, fixed, y, scale),
        result_row("g0_nlms", nlms, nlms, y, scale),
        result_row("g0_reinforce_per_axis", axis.actions, axis.proposals, y, scale),
    ]
    return rows, {**detail, "reinforce": options, "nlms": nlms_settings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "v9", "pilot_rl_nlms", "v9_rl_nlms", "v9_nlms_delay"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pilot-run", type=Path, default=Path("runs/reinforce_pilot_indy_20261211_203048"))
    parser.add_argument("--v9-run", type=Path, default=Path("runs/colab_v9/runs_v9/v9_indy"))
    parser.add_argument("--v9-refs", type=Path, default=Path("runs/colab_v9/v9_refs/refs_indy_v9aug_seed100.pt"))
    args = parser.parse_args()
    rl_nlms = RLNLMSConfig() if args.stage.endswith("_rl_nlms") else None
    if args.stage.startswith("pilot"):
        rows, detail = run_pilot(args.pilot_run, rl_nlms)
    else:
        rows, detail = run_v9(
            args.pilot_run, args.v9_run, args.v9_refs, rl_nlms, nlms_delays=args.stage == "v9_nlms_delay",
        )

    baseline = rows[0]["r2"]
    for row in rows:
        if rl_nlms is None:
            row["delta_vs_g0"] = row["r2"] - baseline
            row["proposed_delta_vs_g0"] = row["proposed_r2"] - baseline
        delay = f" delay_ms={row['delay_ms']}" if row.get("delay_ms", "") != "" else ""
        print(f"{row['condition']}{delay} r2={row['r2']:.6f} proposal={row['proposed_r2']:.6f}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{args.stage}.csv"
    write_csv(path, rows)
    (args.out_dir / f"{args.stage}_details.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
