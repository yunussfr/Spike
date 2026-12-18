"""Seed-100 Indy comparison using the short V9 training schedule and the author models."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import lfilter
import torch
from torch.nn import functional as F
import yaml

from experiments.v2_crossday_candidates import delayed_nlms, save_json
from experiments.v2_v9_kalman_aug_study import SCRAMBLED_SESSIONS, make_cfg_500
from experiments.v2_v9_study import train_resumable_phase
from src.utils.config import load_config
from src.utils.seeding import set_seed
from src.v2.augment import AugSpec, augment_windows
from src.v2.data import check_roles, gather_windows, load_v2_session, ms_to_steps, session_date, session_roles
from src.v2.encoder import SpikeEncoderV2
from src.v2.indy_author_models import AUTHOR_STRIDE, AuthorAPST, AuthorSPINT, author_bins, hold_to_spike_grid, source_context
from src.v2.input_v9 import g0_apply, g0_block, g0_ref
from src.v2.metrics import r2_neurobench
from src.v2.model import V2Model
from src.v2.online_readout_cmp import fit_per_head_pca
from src.v2.readout_v9 import frozen_traces
from src.v2.train import pool, pool_z0, prepare_session


SEED = 100
PHASES = (("pretrain", 10), ("readout", 5))
RATES = (0.001, 0.005, 0.01, 0.02)
ARCHITECTURES = ("spike", "apst", "spint")
EVAL_CHUNK = 256
AUTHOR_COMMITS = {"apst": "d096fb8b61cf285839474457ff464a77dbc014a1",
                  "spint": "c1784d0f770e6df672af3cfa7391423b5e5884be"}


def save_torch(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def prepared_sources(cfg, device):
    roles = session_roles(cfg, "indy")
    day0 = load_v2_session(cfg, roles.day0)
    sources = [prepare_session(cfg, load_v2_session(cfg, name), device, stats_from=day0)
               for name in roles.pre]
    sources.append(prepare_session(cfg, day0, device))
    return sources


def train_spike(cfg, output, device):
    sources = prepared_sources(cfg, device)
    day0 = sources[-1]
    dims = {"input_dim": day0.x.shape[-1], "out_dim": day0.y.shape[-1], "seed": SEED}
    pre = train_resumable_phase("pretrain", cfg, sources, PHASES[0][1], output, device, **dims)
    del sources
    gc.collect()
    torch.cuda.empty_cache()
    train_resumable_phase("readout", cfg, day0, PHASES[1][1], output, device,
                          starting_state=pre["model"], mode="readout",
                          lr_override=cfg["multiday"]["finetune_lr"], **dims)


def banks(sources, device):
    calibration = [source_context(p.x[p.session.split("train")], p.session.y[p.session.split("train")])
                   for p in sources]
    activities, profiles = (torch.stack(items).to(device) for items in zip(*calibration))
    joined = profiles.flatten(0, 1)
    return activities, (profiles - joined.mean(dim=0)) / joined.std(dim=0).clamp_min(1e-5)


def fit_author_epoch(cfg, model, optimizer, prepared, context_bank, gen, device, microbatch):
    x, y, starts, ends, zero, window = prepared
    size = cfg["train"]["batch"]
    aug = AugSpec.from_config(cfg)
    order = starts[torch.randperm(len(starts), generator=gen)]
    losses = torch.zeros((), device=device)
    for start in range(0, len(order) - size + 1, size):
        indices = order[start:start + size]
        source = torch.searchsorted(ends, indices, right=True).to(device)
        xb = gather_windows(x, indices, window).to(device)
        xb = author_bins(augment_windows(xb, zero[source], aug, gen))
        yb = gather_windows(y, indices, window).to(device)
        optimizer.zero_grad(set_to_none=True)
        batch_mse = torch.zeros((), device=device)
        for left in range(0, size, microbatch):
            take = slice(left, min(left + microbatch, size))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                bank = tuple(value[source[take]] for value in context_bank)
                pred, _ = model(xb[take], model.encode_context(*bank))
                pred = hold_to_spike_grid(pred.float(), window)
                mse = F.mse_loss(pred, yb[take], reduction="sum") / yb.numel()
            mse.backward()
            batch_mse += mse.detach()
        rmse = (batch_mse + 1e-6).sqrt()
        scale = 0.5 / rmse
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        torch._foreach_mul_(grads, scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
        optimizer.step()
        losses += rmse
    return float(losses) / (len(starts) // size)


@torch.inference_mode()
def author_predictions(model, x, context_bank, bank_id, *, need_features=False):
    model.eval()
    device = next(model.parameters()).device
    bins = author_bins(x.to(device)[None])
    pred, features = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        context = model.encode_context(*(value[bank_id:bank_id + 1] for value in context_bank))
        for start in range(0, bins.shape[1], EVAL_CHUNK):
            end = min(start + EVAL_CHUNK, bins.shape[1])
            # Both author backbones expose a 50 x 20 ms receptive field.
            begin = max(0, start - 49)
            p, h = model(bins[:, begin:end], context)
            pred.append(p[0, start - begin:].float().cpu())
            if need_features:
                features.append(h[0, start - begin:].float().cpu())
    p = hold_to_spike_grid(torch.cat(pred)[None], len(x))[0]
    h = torch.cat(features) if need_features else None
    return p, h


def score_val(cfg, model, sources, context_bank):
    scores = []
    burn = ms_to_steps(cfg["v9"]["burnin_ms"], cfg["time"]["dt_ms"])
    for bank_id, p in enumerate(sources):
        split = p.session.split("val")
        begin = max(0, split.start - burn)
        pred, _ = author_predictions(model, p.x[begin:split.stop], context_bank, bank_id)
        scores.append(r2_neurobench(pred[split.start - begin:] * p.y_sd + p.y_mu, p.session.y[split]))
    return float(np.mean(scores))


def train_author(cfg, output, architecture, device, upstream, microbatch):
    sources = prepared_sources(cfg, torch.device("cpu"))
    window = ms_to_steps(cfg["windows"]["length_ms"], cfg["time"]["dt_ms"])
    context_bank = banks(sources, device)
    set_seed(SEED)
    model = (AuthorAPST(upstream, SEED) if architecture == "apst" else AuthorSPINT(upstream)).to(device)
    for phase, epochs in PHASES:
        path = output / f"{phase}.pt"
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state["best"])
            continue
        active = sources if phase == "pretrain" else sources[-1:]
        phase_bank = context_bank if phase == "pretrain" else tuple(v[-1:] for v in context_bank)
        if phase == "readout":
            model.requires_grad_(False)
            model.readout.requires_grad_(True)
        x, y, starts = pool(active)
        ends, zero = pool_z0(active)
        prepared = x, y, starts, ends, zero.to(device), window
        train = cfg["train"]
        lr = train["lr"] if phase == "pretrain" else cfg["multiday"]["finetune_lr"]
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                      lr=lr, weight_decay=train["weight_decay"], fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        gen = torch.Generator().manual_seed(SEED)
        resume = path.with_name(f"{phase}_resume.pt")
        logs, best, best_score = [], {}, -float("inf")
        if resume.exists():
            saved = torch.load(resume, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["last"])
            optimizer.load_state_dict(saved["optimizer"])
            schedule.load_state_dict(saved["schedule"])
            gen.set_state(saved["generator"])
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
            logs, best, best_score = saved["logs"], saved["best"], saved["best_score"]
        for epoch in range(len(logs), epochs):
            begin = time.perf_counter()
            model.train()
            loss = fit_author_epoch(cfg, model, optimizer, prepared, phase_bank, gen, device, microbatch)
            schedule.step()
            report = {"epoch": epoch + 1, "loss": loss, "train_seconds": time.perf_counter() - begin}
            if (epoch + 1) % train["eval_every"] == 0 or epoch + 1 == epochs:
                score = score_val(cfg, model, active, phase_bank)
                report["val_r2"] = score
                if score > best_score:
                    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                    best_score = score
            logs.append(report)
            save_torch(resume, {"last": model.state_dict(), "optimizer": optimizer.state_dict(),
                                "schedule": schedule.state_dict(), "generator": gen.get_state(),
                                "cuda_rng": torch.cuda.get_rng_state(device), "logs": logs,
                                "best": best, "best_score": best_score})
            print(architecture, phase, report, flush=True)
        save_torch(path, {"best": best, "logs": logs, "best_score": best_score})
        model.load_state_dict(best)
        del prepared, x, y


def block_g0(z, cfg, reference):
    """Same block update as V9, applied to all decoders before the common online readout."""
    options = cfg["v9"]["g0"]
    block = ms_to_steps(options["block_ms"], cfg["time"]["dt_ms"])
    clip, floor = cfg["encoder"]["clip"], options["ls_floor"]
    initial_mean = reference.m0[None]
    initial_log_var = reference.v0.clamp_min(floor).log()[None]
    mean, log_var = initial_mean, initial_log_var
    pm, pl = reference.P0m[None], reference.P0l[None]
    result = []
    kick, active = z.new_zeros(1, 1), z.new_ones(())
    for part in z.split(block):
        normed, _, _ = g0_apply(part, mean, log_var, initial_mean, initial_log_var)
        result.append(clip * torch.tanh(normed / clip))
        if len(part) == block:
            mean, log_var, pm, pl = g0_block(mean, log_var, pm, pl, part.mean(0, keepdim=True),
                                             (part - mean).square().mean(0, keepdim=True),
                                             reference, block, kick, floor, active)
    return torch.cat(result)


def held_ema(features, ticks, tau, dt):
    """Filter internally 20 ms features as if repeated on the 4 ms grid."""
    k = np.float32(np.exp(-dt / tau))
    decay = np.float32(k ** AUTHOR_STRIDE)
    ending = lfilter(np.array([1 - decay], dtype=np.float32), np.array([1, -decay], dtype=np.float32),
                     features.numpy(), axis=0)
    previous = np.pad(ending, ((1, 0), (0, 0)))
    native = ticks // AUTHOR_STRIDE
    weight = (k ** (ticks % AUTHOR_STRIDE + 1)).astype(np.float32)[:, None]
    return torch.from_numpy(weight * previous[native] + (1 - weight) * features.numpy()[native])


def trace_views(features, ticks, taus, dt):
    return torch.stack([held_ema(features, ticks, tau, dt) for tau in taus], dim=1)


def project_author(features, ticks, taus, dt, basis):
    # Projection commutes with the linear EMA. Center afterwards, once per 4 ms sample.
    projected = []
    for head, tau in enumerate(taus):
        directions = basis.components[head]
        centered = held_ema(features @ directions, ticks, tau, dt) - basis.mean[head] @ directions
        projected.append(centered)
    return torch.cat(projected, dim=-1)


def evaluate_all(cfg, output, device, upstream):
    roles = session_roles(cfg, "indy")
    day0 = load_v2_session(cfg, roles.day0)
    p0 = prepare_session(cfg, day0, torch.device("cpu"))
    context_bank = banks(prepared_sources(cfg, torch.device("cpu")), device)
    encoder = SpikeEncoderV2.from_config(cfg, day0.D_in)
    train = day0.split("train")
    encoder.fit(day0.x[train])
    dt = cfg["time"]["dt_ms"]
    reference = g0_ref(encoder.zscore(day0.x[train]),
                       [encoder.zscore(s.x[s.split("train")]) for s in
                        (load_v2_session(cfg, n) for n in roles.pre)],
                       ms_to_steps(cfg["v9"]["g0"]["block_ms"], dt), dt, cfg["v9"])
    burn = ms_to_steps(cfg["v9"]["burnin_ms"], dt)
    delay = ms_to_steps(cfg["v9"]["readout"]["delay_ms"], dt)
    taus = cfg["readout"]["taus_ms"]
    cal_x, cal_y = p0.x[train], p0.y[train]
    plans = [(name, "val", "AYAR") for name in roles.tune]
    plans += [(name, "test", group) for group, names in (("TEST", roles.test), ("EK", roles.ext))
              for name in names if name not in SCRAMBLED_SESSIONS]
    rows = []
    models, bases, calibration = {}, {}, {}
    source_id = len(context_bank[0]) - 1
    for architecture in ARCHITECTURES:
        ckpt = output / architecture / "readout.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        with ckpt.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if architecture == "spike":
            model = V2Model(cfg, day0.D_in, 2).to(device).eval()
            model.load_state_dict(state["model"])
            r, p, idx = frozen_traces(model, cal_x.to(device), 0, len(cal_x), 16, burn, every=16)
            basis = fit_per_head_pca(r.cpu(), p.cpu(), cal_y[idx.cpu()],
                                      meta={"checkpoint_sha256": digest, "fit_split": "Day0 train"})
            del r
        else:
            model = (AuthorAPST(upstream, SEED) if architecture == "apst" else AuthorSPINT(upstream)).to(device).eval()
            model.load_state_dict(state["best"])
            p, h = author_predictions(model, cal_x, context_bank, source_id, need_features=True)
            traces = trace_views(h, np.arange(0, len(cal_x), 16), taus, dt)
            basis = fit_per_head_pca(traces, p[::16], cal_y[::16],
                                      meta={"checkpoint_sha256": digest, "fit_split": "Day0 train"})
            del traces, h
        basis.save(output / architecture / "day0_train_pca320.pt")
        models[architecture], bases[architecture] = model, basis
        calibration[architecture] = {"checkpoint_sha256": digest,
                                     "parameters": sum(p.numel() for p in model.parameters())}
        print(f"{architecture}: fitted Day0 train PCA-320", flush=True)
    selected = {}
    for name, split, group in plans:
        if group != "AYAR" and not selected:
            for architecture in ARCHITECTURES:
                ayar = [row["nlms_r2"] for row in rows if row["model"] == architecture]
                means = np.asarray(ayar).mean(axis=0)
                selected[architecture] = RATES[int(means.argmax())]
                calibration[architecture]["ayar_rates"] = dict(zip(map(str, RATES), means.tolist()))
                calibration[architecture]["locked_rate"] = selected[architecture]
            save_json(output / "locked_before_test.json", calibration)
            print(f"AYAR locked before TEST: {selected}", flush=True)
        s = load_v2_session(cfg, name)
        sl = s.split(split)
        begin = max(0, sl.start - burn)
        prefix = sl.start - begin
        y = s.y[sl]
        z = block_g0(encoder.zscore(s.x[begin:sl.stop]), cfg, reference)
        for architecture, model in models.items():
            basis = bases[architecture]
            if architecture == "spike":
                r, p, _ = frozen_traces(model, z.to(device), prefix, len(z), 1, prefix)
                r, p = r.cpu(), p.cpu()
                features = basis.project(r)
                del r
            else:
                p, h = author_predictions(model, z, context_bank, source_id, need_features=True)
                features, p = project_author(h, np.arange(prefix, len(z)), taus, dt, basis), p[prefix:]
            scaled = (y - p0.y_mu) / p0.y_sd
            frozen = r2_neurobench(p * p0.y_sd + p0.y_mu, y)
            rates = RATES if group == "AYAR" else (selected[architecture],)
            adapted = delayed_nlms(p, features, scaled, delay, rates, basis.day0_err_q95, add_bias=False)
            scores_here = [r2_neurobench(q * p0.y_sd + p0.y_mu, y) for q in adapted]
            rows.append({"model": architecture, "session": name, "group": group, "split": split,
                         "day": (session_date(name) - session_date(roles.day0)).days,
                         "eval_start": sl.start, "eval_end_exclusive": sl.stop, "bins": len(y),
                         "frozen_r2": frozen, "rates": rates, "nlms_r2": scores_here,
                         **{k: calibration[architecture][k] for k in ("checkpoint_sha256", "parameters")}})
            print(architecture, group, name, f"frozen={frozen:.4f}", [round(v, 4) for v in scores_here], flush=True)
    return rows


def plot_test(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"spike": ("Spike 10+5", "#2459a5", "o"),
              "apst": ("APST 10+5", "#ba5b32", "D"),
              "spint": ("SPINT 10+5", "#138174", "s")}
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), layout="constrained", sharey=True)
    for ax, key, title in zip(axes, ("frozen_r2", "nlms_r2"),
                              ("G0 + donuk çıkış", "G0 + 500 ms Huber-NLMS")):
        for model, (label, color, marker) in styles.items():
            scores = sorted((r for r in rows if r["model"] == model), key=lambda r: r["day"])
            ax.plot([r["day"] for r in scores], [r[key] for r in scores], label=label, color=color,
                    marker=marker, linewidth=1.7)
        days = sorted({r["day"] for r in rows})
        ax.axhline(0, color="#888888", linewidth=0.8, linestyle=":")
        ax.set(title=title, xlabel="Day-0'dan sonraki gün", xticks=days)
        ax.grid(axis="y", color="#e3e6e9")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("NeuroBench $R^2$")
    axes[1].legend(frameon=False)
    fig.suptitle("Indy temiz TEST+EK | Eşit kısa eğitim bütçesi, seed 100", weight="bold")
    fig.savefig(output / "r2_by_gap.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--out", type=Path, default=Path("runs/indy_short_official"))
    parser.add_argument("--model", choices=ARCHITECTURES, nargs="+", default=ARCHITECTURES)
    parser.add_argument("--microbatch", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.microbatch < 1:
        parser.error("microbatch must be positive")
    device = torch.device("cuda")
    cfg = make_cfg_500(load_config("configs/v2_v9.yaml"), option_b=True)
    check_roles(cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "config.yaml"
    resolved = yaml.safe_dump(cfg, sort_keys=True)
    if manifest.exists() and manifest.read_text(encoding="utf-8") != resolved:
        raise ValueError("Output directory belongs to another training configuration")
    manifest.write_text(resolved, encoding="utf-8")
    save_json(args.out / "short_protocol.json", {
        "seed": SEED, "phases": dict(PHASES), "batch_windows": cfg["train"]["batch"],
        "window_ms": cfg["windows"]["length_ms"], "stride_ms": cfg["windows"]["stride_ms"],
        "score_ms": cfg["time"]["dt_ms"], "author_internal_ms": cfg["time"]["dt_ms"] * AUTHOR_STRIDE,
        "burnin_ms": cfg["v9"]["burnin_ms"], "label_delay_ms": cfg["v9"]["readout"]["delay_ms"],
        "nlms_rates_ayar": RATES, "online_features": 320, "excluded": sorted(SCRAMBLED_SESSIONS),
        "author_commits": AUTHOR_COMMITS, "author_support": "source train only",
    })
    upstream = args.out / "upstream"
    if not upstream.exists():
        upstream = args.out / "sources"
    if args.stage == "train":
        for architecture in args.model:
            directory = args.out / architecture
            directory.mkdir(exist_ok=True)
            if architecture == "spike":
                train_spike(cfg, directory, device)
            else:
                train_author(cfg, directory, architecture, device, upstream, args.microbatch)
            gc.collect()
            torch.cuda.empty_cache()
    else:
        rows = evaluate_all(cfg, args.out, device, upstream)
        save_json(args.out / "scores.json", rows)
        test = [{**row, "rates": row["rates"][0], "nlms_r2": row["nlms_r2"][0]}
                for row in rows if row["group"] in ("TEST", "EK")]
        with (args.out / "test_ek.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=test[0].keys())
            writer.writeheader()
            writer.writerows(sorted(test, key=lambda row: (row["day"], row["model"])))
        plot_test(test, args.out)


if __name__ == "__main__":
    main()
