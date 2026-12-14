"""Run the cache-only S0–S3 pilot on Indy with Banditron or continuous REINFORCE."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from torch import Tensor
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.primate import Session, _cache_path  # noqa: E402
from src.utils.config import load_config, resolve_device  # noqa: E402
from src.v2.banditron_pilot import PilotSNN, VelocityBins, g0_input, stream_readout  # noqa: E402
from src.v2.data import check_time, load_v2_session, ms_to_steps, session_roles  # noqa: E402
from src.v2.metrics import r2_columns  # noqa: E402
from src.v2.reinforce_pilot import VelocityScale, stream_reinforce  # noqa: E402

CONDITIONS = {"S0": (False, False), "S1": (True, False), "S2": (False, True), "S3": (True, True)}
CHECKPOINT_VERSION = 1


def load_pilot_data(cfg: dict, *, include_tune: bool) -> tuple[Session, list[Session]]:
    if check_time(cfg) != 4.0 or cfg["data"]["biological_delay"] != 0 or not cfg["data"]["align_channels"]:
        raise ValueError("Pilot requires aligned channels, 4 ms bins and zero biological delay")
    roles = session_roles(cfg, "indy")
    tune = cfg["pilot"]["tune_sessions"]
    forbidden = {*roles.pre, roles.day0, *roles.test, *roles.ext}
    if not tune or len(tune) != len(set(tune)) or set(tune) - set(roles.tune) or set(tune) & forbidden:
        raise ValueError("Pilot sessions must be distinct Indy AYAR sessions")
    names = [roles.day0, *(tune if include_tune else [])]
    missing = [str(path) for name in names if not (path := _cache_path(cfg["data"], name)).is_file()]
    if missing:
        raise FileNotFoundError("Pilot reads local caches only. Missing: " + ", ".join(missing))
    sessions = [load_v2_session(cfg, name) for name in names]
    for s in sessions:
        if s.x.ndim != 2 or s.x.shape[1] != 96 or s.y.shape != (len(s.x), 2):
            raise ValueError(f"{s.name}: expected aligned [T,96] counts and [T,2] velocities")
        if not 0 < s.val_start < s.test_start < len(s.x):
            raise ValueError(f"{s.name}: invalid train/val/test boundaries")
    return sessions[0], sessions[1:]


def training_slice(day0: Session, limit: int | None) -> tuple[Tensor, Tensor]:
    return (day0.x[day0.split("train")][:limit] > 0).float(), day0.y[day0.split("train")][:limit]


def training_identity(x: Tensor, y: Tensor, day0: str, cfg: dict, seed: int) -> dict:
    digest = hashlib.sha256()
    for t in (x, y):
        digest.update(t.contiguous().numpy())
    identity = {
        "session": day0, "bins": len(x), "sha256": digest.hexdigest(), "seed": seed,
        "time": cfg["time"]["dt_ms"], "model": cfg["pilot"]["model"],
        "train": {k: v for k, v in cfg["pilot"]["train"].items() if k != "epochs"},
    }
    if "reinforce" in cfg["pilot"]:
        identity["target"] = "continuous_velocity"
    return identity


def load_checkpoint(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported checkpoint version in {path}")
    return state


def save_checkpoint(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train_model(
    x: Tensor, y: Tensor, day0: str, cfg: dict, seed: int, device: torch.device, epochs: int,
    path: Path, *, resume: bool = False,
) -> None:
    identity = training_identity(x, y, day0, cfg, seed)
    continuous = "reinforce" in cfg["pilot"]
    dt = float(cfg["time"]["dt_ms"])
    model_cfg, tr = cfg["pilot"]["model"], cfg["pilot"]["train"]
    n_steps, batch_windows = int(tr["window_steps"]), int(tr["batch_windows"])
    min_steps = max(n_steps, 2 * ms_to_steps(float(cfg["v9"]["g0"]["block_ms"]), dt))
    if n_steps < 1 or batch_windows < 1 or len(x) < min_steps or epochs < 1:
        raise ValueError(f"Training needs at least {min_steps} bins, positive window and batch sizes, and at least one epoch")

    if not resume and path.exists():
        raise ValueError(f"{path} already exists. Use --resume or a new --run-dir")
    saved = load_checkpoint(path) if resume else None
    if saved is not None and (saved["identity"] != identity or saved["training_device"] != device.type):
        raise ValueError("Resume requires the same Day-0 data, training settings, seed and device type")
    torch.manual_seed(seed)
    model = PilotSNN(x.shape[1], model_cfg, dt, continuous=continuous).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr["lr"]), weight_decay=float(tr["weight_decay"]))
    order_rng = torch.Generator().manual_seed(seed)
    start = 0
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        order_rng.set_state(saved["order_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        start = int(saved["epoch"])
    if start >= epochs:
        print(f"Checkpoint already completed {start} epochs", flush=True)
        return

    if model.n_classes is None:
        velocity = VelocityScale.fit(y)
        targets = velocity.encode(y)
        target_state = {"velocity_mean": velocity.mean, "velocity_std": velocity.std}
    else:
        bins = VelocityBins.fit(y, model.n_classes)
        targets = bins.encode(y)
        target_state = {"centers": bins.centers}
    n_windows = len(x) // n_steps
    used = n_windows * n_steps
    xw = x[:used].reshape(n_windows, n_steps, x.shape[1]).to(device)
    yw = targets[:used].reshape(n_windows, n_steps, 2).to(device)
    path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(start + 1, epochs + 1):
        started = time.perf_counter()
        losses = []
        for batch in torch.randperm(n_windows, generator=order_rng).split(batch_windows):
            idx = batch.to(device)
            output = model(xw[idx].transpose(0, 1))
            target = yw[idx].transpose(0, 1)
            if model.n_classes is None:
                loss = F.mse_loss(output, target)
            else:
                loss = F.cross_entropy(output.reshape(-1, model.n_classes), target.reshape(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach() * len(batch))
        mean_loss = torch.stack(losses).sum().item() / n_windows
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
        save_checkpoint(path, {
            "version": CHECKPOINT_VERSION, "identity": identity, "training_device": device.type,
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            **target_state, "torch_rng": torch.get_rng_state(), "order_rng": order_rng.get_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        })
        print(f"epoch={epoch}/{epochs} loss={mean_loss:.5f} bins={used} sec={time.perf_counter() - started:.2f}", flush=True)


def scores(pred: Tensor, y: Tensor) -> tuple[float, float, float]:
    x, y_axis = r2_columns(pred, y)
    if not math.isfinite(x) or not math.isfinite(y_axis):
        raise ValueError("R² requires finite velocities and nonzero variance along both axes")
    return x, y_axis, (x + y_axis) / 2.0


@torch.no_grad()
def evaluate_session(
    model: PilotSNN, target: VelocityBins | VelocityScale, day0_x: Tensor, session: Session,
    cfg: dict, seed: int, limit: int | None,
) -> list[dict]:
    started = time.perf_counter()
    x = (session.x[session.split("val")][:limit] > 0).float()
    y = session.y[session.split("val")][:limit]
    truth = target.encode(y)
    continuous = isinstance(target, VelocityScale)
    score_label = "proposed" if continuous else "greedy"
    extra = {} if continuous else {"oracle_r2": scores(target.decode(truth), y)[2]}
    dt = float(cfg["time"]["dt_ms"])
    block = ms_to_steps(float(cfg["v9"]["g0"]["block_ms"]), dt)
    trace = {
        False: model.features(x),
        True: model.features(g0_input(x, day0_x, cfg["v9"], dt, block)),
    }

    def correctness(step: int, action: Tensor) -> Tensor:
        return truth[step] == action

    # The normalized X/Y velocities stay in the evaluator. Only one cost reaches REINFORCE.
    def cost(step: int, action: Tensor) -> float:
        return (action - truth[step]).square().mean().item()

    rows: dict[str, dict] = {}
    for key, (use_g0, adapt) in CONDITIONS.items():
        if continuous:
            online = stream_reinforce(
                model.readout, trace[use_g0], feedback=cost if adapt else None, seed=seed,
                **cfg["pilot"]["reinforce"],
            )
            action, proposal = online.actions, online.proposals
        else:
            online = stream_readout(
                model, trace[use_g0], feedback=correctness if adapt else None, seed=seed,
                **cfg["pilot"]["banditron"],
            )
            action, proposal = online.action, online.greedy
        rx, ry, avg = scores(target.decode(action), y)
        px, py, proposal_avg = scores(target.decode(proposal), y)
        rows[key] = {
            "session": session.name, "split": "val", "seed": seed, "condition": key, "bins": len(x),
            "r2_x": rx, "r2_y": ry, "r2": avg,
            f"{score_label}_r2_x": px, f"{score_label}_r2_y": py, f"{score_label}_r2": proposal_avg,
            **extra,
        }
    elapsed = time.perf_counter() - started
    g0_delta_column = "g0_delta_with_reinforce" if continuous else "g0_delta_with_banditron"
    for key, row in rows.items():
        ref = {"S0": "S0", "S1": "S0", "S2": "S0", "S3": "S1"}[key]
        row.update(
            delta_vs_s0=row["r2"] - rows["S0"]["r2"], matched_reference=ref,
            matched_delta=row["r2"] - rows[ref]["r2"],
            **{f"{score_label}_matched_delta": row[f"{score_label}_r2"] - rows[ref][f"{score_label}_r2"],
               g0_delta_column: row["r2"] - rows["S2"]["r2"] if key == "S3" else ""},
            session_seconds=elapsed,
        )
    return list(rows.values())


def write_csv(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def positive_int(raw: str) -> int:
    number = int(raw)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "train", "evaluate"])
    parser.add_argument("--config", type=Path, default=Path("configs/v2_banditron_pilot.yaml"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=positive_int, help="Total target epochs, including already completed ones")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--train-bins", type=positive_int, help="Limit Day-0 train for a smoke run")
    parser.add_argument("--eval-bins", type=positive_int, help="Limit AYAR val for a smoke run")
    a = parser.parse_args()
    if a.command != "check" and a.run_dir is None:
        parser.error("--run-dir is required for train/evaluate")
    if a.command != "train" and (a.resume or a.device or a.epochs or a.seed is not None):
        parser.error("--resume, --device, --epochs and --seed apply to train")
    if a.command == "train" and a.eval_bins:
        parser.error("--eval-bins applies to check/evaluate")
    if a.command == "evaluate" and a.train_bins:
        parser.error("evaluate uses the training slice recorded in the checkpoint")
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(a.config)
    continuous = "reinforce" in cfg["pilot"]
    day0, tune = load_pilot_data(cfg, include_tune=a.command != "train")

    if a.command == "train":
        x, y = training_slice(day0, a.train_bins)
        seed = cfg["pilot"]["seed"] if a.seed is None else a.seed
        device = resolve_device(a.device or cfg["experiment"]["device"])
        epochs = a.epochs or int(cfg["pilot"]["train"]["epochs"])
        path = a.run_dir / "last.pt"
        print(f"Day-0={day0.name} train_bins={len(x)} seed={seed} device={device}", flush=True)
        if not a.resume and not path.exists():
            a.run_dir.mkdir(parents=True, exist_ok=True)
            (a.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
            (a.run_dir / "run.json").write_text(json.dumps({
                "base_git_commit": revision.stdout.strip(), "seed": seed, "device": str(device),
                "train_bins": len(x), "initial_target_epochs": epochs,
            }, indent=2), encoding="utf-8")
        train_model(x, y, day0.name, cfg, seed, device, epochs, path, resume=a.resume)
    elif a.command == "check":
        x, y = training_slice(day0, a.train_bins)
        print(f"Day-0={day0.name} train_bins={len(x)} channels={x.shape[1]}")
        if continuous:
            scale = VelocityScale.fit(y)
            print(f"Day-0 velocity mean={scale.mean.tolist()} std={scale.std.tolist()}")
            for session in tune:
                print(f"{session.name} val_bins={len(session.y[session.split('val')][:a.eval_bins])}")
        else:
            bins = VelocityBins.fit(y, int(cfg["pilot"]["model"]["classes"]))
            for session in tune:
                target = session.y[session.split("val")][:a.eval_bins]
                rx, ry, avg = scores(bins.decode(bins.encode(target)), target)
                print(f"{session.name} val_bins={len(target)} oracle_r2={avg:.6f} x={rx:.6f} y={ry:.6f}")
    else:
        saved = load_checkpoint(a.run_dir / "last.pt")
        identity = saved["identity"]
        x, y = training_slice(day0, identity["bins"])
        seed = identity["seed"]
        if training_identity(x, y, day0.name, cfg, seed) != identity:
            raise ValueError("Evaluation configuration or Day-0 data does not match the checkpoint")
        model = PilotSNN(day0.D_in, cfg["pilot"]["model"], float(cfg["time"]["dt_ms"]), continuous=continuous)
        model.load_state_dict(saved["model"])
        model.eval().requires_grad_(False)
        target = (
            VelocityScale(saved["velocity_mean"], saved["velocity_std"]) if continuous else VelocityBins(saved["centers"])
        )
        rows = []
        for session in tune:
            result = evaluate_session(model, target, x, session, cfg, seed, a.eval_bins)
            for row in result:
                row["epoch"] = saved["epoch"]
            rows.extend(result)
            print(f"{session.name} " + " ".join(f"{r['condition']}={r['r2']:.4f}" for r in result), flush=True)
        suffix = f"_first_{a.eval_bins}" if a.eval_bins is not None else ""
        path = a.run_dir / f"scores{suffix}.csv"
        write_csv(path, rows)
        algorithm = "reinforce" if continuous else "banditron"
        eval_config = {"epoch": saved["epoch"], "eval_bins": a.eval_bins, "tune_sessions": cfg["pilot"]["tune_sessions"],
                       algorithm: cfg["pilot"][algorithm], "g0": cfg["v9"]["g0"]}
        (a.run_dir / f"evaluation{suffix}.json").write_text(json.dumps(eval_config, indent=2), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
