"""Compare output correction capacity and clipped NLMS on the Indy pilot checkpoint."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_banditron_pilot import (  # noqa: E402
    load_checkpoint,
    load_pilot_data,
    scores,
    training_identity,
    training_slice,
    write_csv,
)
from src.utils.config import load_config  # noqa: E402
from src.v2.banditron_pilot import PilotSNN, g0_input  # noqa: E402
from src.v2.data import ms_to_steps  # noqa: E402
from src.v2.readout_v9 import nlms_update  # noqa: E402
from src.v2.reinforce_pilot import VelocityScale  # noqa: E402

NLMS_RATE = 0.01
NLMS_EPS = 1e-6
ERROR_QUANTILE = 0.95
MIN_ERROR_SCALE = 1e-6


def fit_corrections(fixed: Tensor, features: Tensor, target: Tensor) -> dict[str, Tensor]:
    """All three fits minimize squared velocity error without an added intercept."""
    energy = fixed.square().sum(0)
    diagonal = torch.zeros_like(energy)
    active = energy > 0
    diagonal[active] = (fixed[:, active] * target[:, active]).sum(0) / energy[active]
    return {
        "diagonal": diagonal,
        "matrix": torch.linalg.lstsq(fixed, target, driver="gelsd").solution.T,
        "features": torch.linalg.lstsq(features, target - fixed, driver="gelsd").solution.T,
    }


def corrected_outputs(fixed: Tensor, features: Tensor, fit: dict[str, Tensor]) -> dict[str, Tensor]:
    return {
        "fixed": fixed,
        "diagonal": fixed * fit["diagonal"],
        "matrix": fixed @ fit["matrix"].T,
        "features": fixed + features @ fit["features"].T,
    }


def measure(predictions: Tensor, target: Tensor) -> dict[str, float]:
    rx, ry, avg = scores(predictions, target)
    return {"r2_x": rx, "r2_y": ry, "r2": avg}


def capacity_rows(fixed: Tensor, features: Tensor, target: Tensor, cut: int) -> tuple[list[dict], dict]:
    fixed, features, target = fixed.double(), features.double(), target.double()
    fit = fit_corrections(fixed[:cut], features[:cut], target[:cut])
    predictions = corrected_outputs(fixed, features, fit)
    rows = []
    for condition, prediction in predictions.items():
        rows.append({
            "condition": condition,
            "parameters": fit[condition].numel() if condition in fit else 0,
            "fit_mse": (prediction[:cut] - target[:cut]).square().mean().item(),
            **measure(prediction[cut:], target[cut:]),
        })
    return rows, {name: values.tolist() for name, values in fit.items()}


@torch.no_grad()
def stream_nlms_pair(
    features: Tensor, target: Tensor, weight: Tensor, bias: Tensor, limit: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Predict first, then apply the current label to plain and clipped NLMS copies."""
    anchor = weight[None, None].expand(2, -1, -1, -1)
    weights = anchor.clone()
    rate = features.new_full((2,), NLMS_RATE)
    active = features.new_ones(2)
    predictions = features.new_empty(2, len(features), 2)
    magnitudes = torch.empty_like(predictions)
    clipped = torch.empty((len(features), 2), dtype=torch.bool, device=features.device)
    for step, z in enumerate(features.unbind()):
        prediction = weights[:, 0] @ z + bias
        predictions[:, step] = prediction
        error = target[step] - prediction
        clipped[step] = error[1].abs() > limit
        # This is s * clip(e / s, -1, 1) and preserves small errors exactly.
        effective = torch.stack((error[0], error[1].clamp(-limit, limit)))
        previous = weights
        weights = nlms_update(
            weights, anchor, effective, z[None, None].expand(2, -1, -1), rate,
            alpha=0.0, eps=NLMS_EPS, on=active,
        )
        magnitudes[:, step] = (weights[:, 0] - previous[:, 0]).norm(dim=-1)
    return predictions, magnitudes, clipped


def nlms_rows(
    model: PilotSNN, scale: VelocityScale, fixed: Tensor, features: Tensor, target: Tensor, cut: int,
) -> list[dict]:
    limit = (target[:cut] - fixed[:cut]).abs().quantile(ERROR_QUANTILE, dim=0).clamp_min(MIN_ERROR_SCALE)
    # Checkpoint weight rows operate in standardized coordinates.
    predicted, norms, clipped = stream_nlms_pair(
        features[cut:], scale.encode(target[cut:]), model.readout.weight, model.readout.bias,
        limit / scale.std,
    )
    predictions = scale.decode(predicted)
    rows = []
    for index, name in enumerate(("nlms", "nlms_clipped")):
        row = {"condition": name, **measure(predictions[index], target[cut:])}
        for axis, j in (("x", 0), ("y", 1)):
            updates = norms[index, :, j]
            largest = updates.topk(math.ceil(0.01 * len(updates))).values
            row.update({
                f"clip_limit_{axis}": limit[j].item() if index == 1 else "",
                f"clipped_fraction_{axis}": clipped[:, j].float().mean().item() if index == 1 else 0.0,
                f"update_p99_{axis}": updates.quantile(0.99).item(),
                f"update_top1pct_mean_{axis}": largest.mean().item(),
                f"update_max_{axis}": largest[0].item(),
            })
        rows.append(row)
    return rows


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capacity", "nlms"))
    parser.add_argument("--source-run", type=Path, required=True, help="Existing continuous pilot run")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.source_run.resolve() == args.out_dir.resolve():
        parser.error("--out-dir must differ from --source-run")

    config = load_config(args.source_run / "config.yaml")
    checkpoint_path = args.source_run / "last.pt"
    checkpoint = load_checkpoint(checkpoint_path)
    identity = checkpoint["identity"]
    if identity.get("target") != "continuous_velocity":
        raise ValueError("This experiment needs a continuous velocity checkpoint")
    day0, sessions = load_pilot_data(config, include_tune=True)
    day0_x, day0_y = training_slice(day0, identity["bins"])
    if training_identity(day0_x, day0_y, day0.name, config, identity["seed"]) != identity:
        raise ValueError("Configuration or Day-0 data does not match the checkpoint")
    dt = float(config["time"]["dt_ms"])
    block_steps = ms_to_steps(float(config["v9"]["g0"]["block_ms"]), dt)
    scale = VelocityScale(checkpoint["velocity_mean"], checkpoint["velocity_std"])
    model = PilotSNN(day0.D_in, config["pilot"]["model"], dt, continuous=True).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"])

    info = {
        "stage": args.stage,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "epoch": checkpoint["epoch"],
        "seed": identity["seed"],
        "dt_ms": dt,
        "g0": config["v9"]["g0"],
        "sessions": {},
    }
    if args.stage == "nlms":
        info.update(
            nlms_rate=NLMS_RATE, nlms_eps=NLMS_EPS, label_delay_ms=0,
            clip_quantile=ERROR_QUANTILE, min_error_scale=MIN_ERROR_SCALE,
            clip_reference="absolute frozen Day-0 output errors with G0 on the first half of AYAR val",
            row_update_units="L2 norm of the change in the standardized checkpoint weight row",
        )
    rows = []
    for session in sessions:
        val = session.split("val")
        target = session.y[val]
        cut = len(target) // 2
        if cut < 2:
            raise ValueError(f"{session.name}: too few AYAR validation samples for a chronological split")
        x = session.x[val].gt(0).float()
        # Run both G0 and the frozen feature extractor through the boundary without a reset.
        features = model.features(g0_input(x, day0_x, config["v9"], dt, block_steps))
        fixed = scale.decode(model.readout(features))
        session_info = {"fit_start": val.start, "eval_start": val.start + cut, "eval_end_exclusive": val.stop}
        if args.stage == "capacity":
            result, coefficients = capacity_rows(fixed, features, target, cut)
            session_info["coefficients"] = coefficients
        else:
            result = nlms_rows(model, scale, fixed, features, target, cut)
        info["sessions"][session.name] = session_info
        rows.extend({"session": session.name, "fit_bins": cut, "eval_bins": len(target) - cut, **row} for row in result)
        print(session.name + " " + " ".join(f"{row['condition']}={row['r2']:.6f}" for row in result), flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{args.stage}.csv"
    write_csv(path, rows)
    details = args.out_dir / f"{args.stage}_details.json"
    temporary = details.with_suffix(".tmp")
    temporary.write_text(json.dumps(info, indent=2), encoding="utf-8")
    temporary.replace(details)
    print(path)


if __name__ == "__main__":
    main()
