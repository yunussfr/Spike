"""Train and score literature-inspired decoders on Spike's clean V9 session split."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from src.utils.config import apply_overrides, load_config, resolve_device
from src.utils.seeding import set_seed
from src.v2.crossday_candidates import RATE_WINDOWS, Decoder, activity_profile, causal_rates, corinfomax, direction_profile
from src.v2.data import check_roles, check_time, gather_windows, load_v2_session, ms_to_steps, session_date
from src.v2.data import session_roles
from src.v2.metrics import r2_columns, r2_neurobench


MODELS = ("tcn", "profile_transformer", "spiking_corinfomax", "context_transformer")


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def source_data(cfg, roles, device):
    sources, unlabeled = [], []
    for name in [*roles.pre, roles.day0]:
        session = load_v2_session(cfg, name)
        tr = session.split("train")
        x, y = session.x[tr].to(torch.float16), session.y[tr].clone()
        bins = RATE_WINDOWS[1]
        end = len(x) // bins * bins
        counts = x[:end].reshape(-1, bins, x.shape[1]).mean(dim=1, dtype=torch.float32)
        profile = direction_profile(counts, y[bins - 1:end:bins]).to(device)
        sources.append((x, y, profile))
        unlabeled.append((x, y, activity_profile(counts).to(device)))
    x, y, profile = sources[-1]
    std, mean = torch.std_mean(x.float(), dim=0)
    input_std = (std[:, None] / torch.tensor(RATE_WINDOWS).sqrt()).clamp_min(0.015)
    scaling = (mean[:, None].to(device), input_std.to(device), y.mean(0).to(device), y.std(0).to(device))
    return sources, unlabeled, scaling


def eval_data(cfg, name, part, burn):
    session = load_v2_session(cfg, name)
    sl = session.split(part)
    start = max(0, sl.start - burn)
    return session.x[start:sl.stop].to(torch.float16), session.y[sl].clone(), sl.start - start


def inputs(x, mean, std):
    return ((causal_rates(x) - mean) / std).clamp(-6, 6)


def perturb(x, strength):
    shape = (x.shape[0], 1, x.shape[2], 1)
    kwargs = {"device": x.device}
    gain = (torch.randn(shape, **kwargs) * strength).exp()
    offset = torch.randn(shape, **kwargs) * strength
    keep = torch.rand(shape, **kwargs) > 0.08
    return ((x * gain + offset) * keep).clamp(-6, 6)


def delay_profile(rates, y, prior, step, delay, window, prior_bins):
    # At prediction t, the update using y[t - delay] has yet to occur.
    stop = max(0, step - delay)
    begin = max(0, stop - window)
    if stop - begin < 20:
        return prior
    rate = rates[begin:stop:5]
    profile = direction_profile(rate, y[begin:stop:5])
    strength = (stop - begin) / (stop - begin + prior_bins)
    return prior.lerp(profile, strength)


@torch.inference_mode()
def stream(model, data, scaling, profile, chunk, device, *,
           update_profile=None, update_context=None, blind_normalization=None):
    """Score every bin with bounded causal history and fresh state per session."""
    x, y, start = data
    x = x.to(device)
    mean, std, y_mean, y_std = scaling
    y_norm = (y.to(device) - y_mean) / y_std
    history = model.encoder.history
    raw_history = max(RATE_WINDOWS) - 1
    length = len(y)
    profile_rates = torch.empty(length, x.shape[1], device=device) if update_profile or update_context else None
    predictions, features = [], []
    amp = device.type == "cuda"
    for step in range(0, length, chunk):
        end = min(step + chunk, length)
        begin = max(0, start + step - history - raw_history)
        skip = max(0, start + step - history - begin)
        local_x = x[None, begin:start + end]
        rates = causal_rates(local_x)
        current = profile
        current_mean, current_std = mean, std
        if update_profile:
            current = delay_profile(profile_rates, y_norm, profile, step, *update_profile)
        if update_context and step >= 2 * RATE_WINDOWS[1]:
            window, prior_bins = update_context
            begin = max(0, step - window)
            recent = profile_rates[begin:step:RATE_WINDOWS[1]]
            if len(recent) >= 2:
                share = (step - begin) / (step - begin + prior_bins)
                current = profile.lerp(activity_profile(recent), share)
        if profile_rates is not None:
            profile_rates[step:end] = rates[0, -(end - step):, :, 1]
        if blind_normalization and step:
            window, prior_bins = blind_normalization
            observed = x[start + max(0, step - window):start + step].float()
            share = len(observed) / (len(observed) + prior_bins)
            spread, center = torch.std_mean(observed, dim=0, unbiased=False)
            current_mean = mean.lerp(center[:, None], share)
            scaled = spread[:, None] / torch.tensor(RATE_WINDOWS, device=device).sqrt()
            current_std = std.lerp(scaled.clamp_min(0.015), share)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            pred, feature = model(((rates[:, skip:] - current_mean) / current_std).clamp(-6, 6), current[None])
        predictions.append(pred[0, -(end - step):].float())
        features.append(feature[0, -(end - step):].float())
    return torch.cat(predictions).cpu(), torch.cat(features).cpu()


def train(model, name, sources, scaling, day0_val, profile, cfg, seed, path, device, chunk):
    spec = cfg["candidates"]
    mean, std, y_mean, y_std = scaling
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], fused=device.type == "cuda")
    history, best, first = [], {}, 0
    if path.exists():
        saved = torch.load(path, map_location="cpu")
        model.load_state_dict(saved["last"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best = saved["history"], saved["best"]
        first = len(history)
    # The convolution/attention context lies completely inside the source train window.
    steps = ms_to_steps(cfg["windows"]["length_ms"], cfg["time"]["dt_ms"])
    warmup = model.encoder.history + max(RATE_WINDOWS) - 1
    batch_size = spec["batch_size"]
    for epoch in range(first, spec["epochs"]):
        set_seed(seed + 10000 * (epoch + 1))
        t0 = time.perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        for _ in range(spec["batches"]):
            idx = len(sources) - 1
            if idx and np.random.random() >= spec["day0_probability"]:
                idx = np.random.randint(idx)
            x, y, source_profile = sources[idx]
            starts = torch.randint(len(x) - steps + 1, (batch_size,))
            xb = inputs(gather_windows(x, starts, steps).to(device), mean, std)
            yb = (gather_windows(y, starts + warmup, steps - warmup).to(device) - y_mean) / y_std
            p = source_profile.expand(batch_size, -1, -1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred, z = model(perturb(xb, 0.12), p)
                loss = F.mse_loss(pred[:, warmup:], yb)
                if name == "spiking_corinfomax":
                    other, z_other = model(perturb(xb, 0.25), p)
                    loss = 0.5 * (loss + F.mse_loss(other[:, warmup:], yb))
                    loss = loss + 0.25 * corinfomax(z[:, warmup:], z_other[:, warmup:])
                    loss = loss + 0.1 * (z.float().mean() - 0.08).square()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach()
        model.eval()
        pred, _ = stream(model, day0_val, scaling, profile, chunk, device)
        score = r2_neurobench(pred * y_std.cpu() + y_mean.cpu(), day0_val[1])
        if not best or score > best["r2"]:
            best = {"r2": score, "epoch": epoch + 1,
                    "weights": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}}
        history.append({"epoch": epoch + 1, "loss": float(total) / spec["batches"], "r2": score})
        temporary = path.with_suffix(".tmp")
        torch.save({"last": model.state_dict(), "best": best, "optimizer": optimizer.state_dict(),
                    "history": history}, temporary)
        temporary.replace(path)
        print(f"  epoch {epoch + 1}: Day-0 val {score:.4f} ({time.perf_counter() - t0:.1f}s)", flush=True)
    model.load_state_dict(best["weights"])
    return best["epoch"]


def delayed_nlms(fixed, features, target, delay, rates, clip, *, add_bias=True):
    """Delay-compensated, Huber-clipped NLMS with a shared loop for the AYAR rate grid."""
    p, z, y, limit = (value.numpy() for value in (fixed, features, target, clip))
    if add_bias:
        z = np.pad(z, ((0, 0), (0, 1)), constant_values=1)
    gains = np.asarray(rates, dtype=z.dtype)[:, None, None]
    weights = np.zeros((len(rates), p.shape[-1], z.shape[-1]), dtype=z.dtype)
    prediction = np.empty((len(rates), *p.shape), dtype=p.dtype)
    normalized = z / (np.einsum("ij,ij->i", z, z)[:, None] + 1e-6)
    for t in range(len(z)):
        prediction[:, t] = p[t] + weights @ z[t]
        old = t - delay
        if old >= 0:
            err = y[old] - p[old] - weights @ z[old]
            np.clip(err, -limit, limit, out=err)
            weights += gains * err[:, :, None] * normalized[old]
    return torch.from_numpy(prediction)


def evaluate(model, name, cfg, plan, sources, day0_val, scaling, profile, device, epoch, chunk, seed, primate):
    dt = cfg["time"]["dt_ms"]
    spec = cfg["candidates"]
    burn = ms_to_steps(cfg["v9"]["burnin_ms"], dt)
    delay = ms_to_steps(cfg["v9"]["readout"]["delay_ms"], dt)
    settings = (delay, ms_to_steps(spec["profile_window_ms"], dt), ms_to_steps(spec["profile_prior_ms"], dt))
    rates = spec["nlms_rates"]
    _, _, y_mean, y_std = [v.cpu() for v in scaling]
    x, y, _ = sources[-1]
    cal_steps = ms_to_steps(60000, dt)
    x_cal, y_cal = x[-cal_steps - burn:], y[-cal_steps:]
    cal_pred, _ = stream(model, (x_cal, y_cal, len(x_cal) - len(y_cal)), scaling, profile, chunk, device)
    clip = (cal_pred - (y_cal - y_mean) / y_std).abs().quantile(0.95, dim=0).clamp_min(0.01)
    rows, val_scores = [], []
    eta = None
    source_date = session_date(plan[0][0])
    for session, split, group in plan:
        if group in ("TEST", "EK") and eta is None:
            eta = rates[int(np.asarray(val_scores).mean(axis=0).argmax())]
            print(f"  AYAR locked NLMS rate={eta:g}", flush=True)
        data = day0_val if group == "DAY0" else eval_data(cfg, session, split, burn)
        pred, z = stream(model, data, scaling, profile, chunk, device)
        y_real = data[1]
        target = (y_real - y_mean) / y_std
        conditions = {"frozen": pred}
        if group != "DAY0":
            grid = rates if group == "AYAR" else [eta]
            adapted = delayed_nlms(pred, z, target, delay, grid, clip)
            if group == "AYAR":
                val_scores.append([r2_neurobench(q * y_std + y_mean, y_real) for q in adapted])
                conditions.update({f"nlms_{r:g}": q for r, q in zip(rates, adapted)})
            else:
                conditions["nlms"] = adapted[0]
            if name == "profile_transformer":
                conditions["delayed_profile"], _ = stream(model, data, scaling, profile, chunk, device,
                                                         update_profile=settings)
            if name == "spiking_corinfomax":
                conditions["blind_normalization"], _ = stream(model, data, scaling, profile, chunk, device,
                                                             blind_normalization=settings[1:])
            if name == "context_transformer":
                conditions["unlabeled_context"], _ = stream(model, data, scaling, profile, chunk, device,
                                                           update_context=settings[1:])
        for method, q in conditions.items():
            q = q * y_std + y_mean
            rx, ry = r2_columns(q, y_real)
            rows.append({"model": name, "primate": primate, "session": session, "group": group, "split": split,
                         "gap_days": (session_date(session) - source_date).days, "bins": len(q), "seed": seed,
                         "epoch": epoch, "condition": method, "r2": r2_neurobench(q, y_real), "r2_x": rx, "r2_y": ry,
                         "nlms_rate": eta if method == "nlms" else None,
                         "parameters": sum(param.numel() for param in model.parameters())})
        print(f"  {group:4s} {session} " + " ".join(
            f"{row['condition']}={row['r2']:.4f}" for row in rows[-len(conditions):]
        ), flush=True)
    return rows


def write_table(directory):
    rows = []
    for path in sorted(directory.glob("scores_*.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    with (directory / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    keys = sorted({(r["primate"], r["model"], r["condition"]) for r in rows})
    for p, model, method in keys:
        subset = [r for r in rows if (r["primate"], r["model"], r["condition"]) == (p, model, method)]
        for groups in (("DAY0",), ("AYAR",), ("TEST",), ("EK",), ("TEST", "EK")):
            selected = [r for r in subset if r["group"] in groups]
            if not selected:
                continue
            seeds = sorted({r["seed"] for r in selected})
            averages = [np.mean([r["r2"] for r in selected if r["seed"] == s]) for s in seeds]
            summaries.append({"primate": p, "model": model, "condition": method, "group": "+".join(groups),
                              "sessions": len({r["session"] for r in selected}), "seeds": seeds,
                              "r2": float(np.mean(averages)), "seed_sd": float(np.std(averages, ddof=1)) if len(seeds) > 1 else None})
    save_json(directory / "summary.json", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/v2_crossday_candidates.yaml")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--primates", nargs="+", default=["indy", "loco"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--refresh-scores", action="store_true", help="Score saved checkpoints again")
    parser.add_argument("--set", nargs="+", default=[])
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = apply_overrides(load_config(args.config), args.set)
    device = resolve_device(args.device)
    check_roles(cfg)
    dt = check_time(cfg)
    if dt != 4 or cfg["v9"]["readout"]["delay_ms"] != 500:
        raise ValueError("This comparison requires the V9 4 ms bin and 500 ms feedback delay")
    spec = cfg["candidates"]
    seeds = args.seeds or cfg["experiment"]["seeds"]
    burn = ms_to_steps(cfg["v9"]["burnin_ms"], dt)
    chunk = ms_to_steps(spec["chunk_ms"], dt)
    output = args.out_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "config.yaml"
    resolved = yaml.safe_dump(cfg, sort_keys=True)
    if manifest.exists() and manifest.read_text(encoding="utf-8") != resolved:
        raise ValueError("Output directory already belongs to a different configuration")
    manifest.write_text(resolved, encoding="utf-8")
    for primate in args.primates:
        roles = session_roles(cfg, primate)
        plan = [(roles.day0, "val", "DAY0")]
        for names, part, group in [(roles.tune, "val", "AYAR"), (roles.test, "test", "TEST"), (roles.ext, "test", "EK")]:
            plan.extend((n, part, group) for n in names if n not in spec["excluded"])
        pending = [(name, seed) for seed in seeds for name in args.models if args.refresh_scores
                   or not (output / f"scores_{primate}_{name}_{seed}.json").exists()]
        if not pending:
            continue
        sources, unlabeled, scaling = source_data(cfg, roles, device)
        day0_val = eval_data(cfg, roles.day0, "val", burn)
        for name, seed in pending:
            print(f"{primate} {name} seed={seed} on {device}", flush=True)
            set_seed(seed)
            model = Decoder(name, sources[-1][0].shape[1], spec["width"]).to(device)
            tag = f"{primate}_{name}_{seed}"
            training_set = unlabeled if name == "context_transformer" else sources
            profile = training_set[-1][2]
            epoch = train(model, name, training_set, scaling, day0_val, profile, cfg, seed, output / f"{tag}.pt", device, chunk)
            rows = evaluate(model.eval(), name, cfg, plan, training_set, day0_val, scaling, profile, device, epoch,
                            chunk, seed, primate)
            save_json(output / f"scores_{tag}.json", rows)
            write_table(output)
    write_table(output)


if __name__ == "__main__":
    main()
