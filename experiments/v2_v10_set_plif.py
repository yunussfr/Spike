"""V10.2 Set-PLIF deney sürücüsü: Fiziksel 7B (veya 4B) profil, 96 slot, yalnız-kazanç FiLM ve NLMS sönümleme.

Düzeltmeler (V10.2):
  1. Fiziksel 7'li profil [a_v, b_v, a_acc, b_acc, s_speed, lag1_ac, act_feat] (2B döndürme eşdeğerli).
  2. 96 slot (64'e indirgeme yok; W_in tam 96 → 500).
  3. Yalnız-kazanç FiLM (G0 ofsetiyle çift dikiş yok).
  4. Giriş profili ↔ çıkış NLMS sürtünme düzeltmesi:
     - Sağlam günlerde (gated_strict, cos >= 0,32) giriş profili HİÇ kıpırdamaz.
     - Kopuk günlerde profil sıçrayınca NLMS'in eski raflara ait ΔW birikimi sönümlenir ve
       eski raflardan kalan gecikmeli güncelleme kuyruğu atlanır.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_axis_reinforce import BASELINE_NLMS_EPS  # noqa: E402
from experiments.v2_indy_short_official import block_g0  # noqa: E402
from experiments.v2_v9_kalman_aug_study import K_PER_HEAD, PCA_TRACE_EVERY, SCRAMBLED_SESSIONS, make_cfg_500  # noqa: E402
from experiments.v2_v9_study import DEFAULT_CONFIG, SEED, ensure_caches, git_hash, write_csv, write_json  # noqa: E402
from src.utils.config import load_config, resolve_device  # noqa: E402
from src.utils.seeding import set_seed  # noqa: E402
from src.v2.augment import AugSpec, augment_windows  # noqa: E402
from src.v2.backbone import homeostatic_loss  # noqa: E402
from src.v2.data import check_roles, gather_windows, load_v2_session, ms_to_steps, session_roles  # noqa: E402
from src.v2.encoder import SpikeEncoderV2  # noqa: E402
from src.v2.input_v9 import G0Ref, g0_ref  # noqa: E402
from src.v2.metrics import r2_columns, r2_neurobench  # noqa: E402
from src.v2.model import stream_predict  # noqa: E402
from src.v2.online_readout_cmp import PerHeadPCABasis, fit_per_head_pca  # noqa: E402
from src.v2.readout_v9 import frozen_traces  # noqa: E402
from src.v2.set_adapter import (  # noqa: E402
    ProfileSpec,
    SetV2Model,
    blend_profile_online,
    compute_channel_profile,
    estimate_set_plif_ops,
    perturb_profile,
    profile_cosine_alignment,
    rotate_profile_and_target,
)
from src.v2.train import Prepared, pool, pool_z0, prepare_session, release_graph_memory  # noqa: E402


class SetTrainStep:
    """SetV2Model için CUDA Graph destekli eğitim adımı (ileri + BPTT + kırpma + AdamW)."""

    def __init__(
        self,
        model: SetV2Model,
        cfg: dict[str, Any],
        epochs: int,
        B: int,
        L: int,
        C: int,
        D: int,
        device: torch.device,
    ) -> None:
        t, h = cfg["train"], cfg["backbone"]["homeostasis"]
        self.model, self.B, self.clip = model, B, float(t["grad_clip"])
        self.f_min, self.f_max = float(h["f_min"]), float(h["f_max"])
        self.lam = float(h["loss_weight"]) if model.core.backbone.spiking else 0.0
        self.graph = bool(t["cuda_graph"]) and device.type == "cuda"
        lr = torch.tensor(float(t["lr"]), device=device) if self.graph else float(t["lr"])
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("Eğitilecek parametre yok")
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=float(t["weight_decay"]), capturable=self.graph)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=max(1, epochs))
        self.sx = torch.zeros(B, L, C, device=device)                         # [B, L, C]
        self.sp = torch.zeros(B, C, model.profile_dim, device=device)         # [B, C, D_p]
        self.sm = torch.ones(B, C, dtype=torch.bool, device=device)           # [B, C]
        self.sy = torch.zeros(B, L, D, device=device)                         # [B, L, D]
        self.g: torch.cuda.CUDAGraph | None = None
        self.static_loss: torch.Tensor | None = None
        self.n_warm = int(t["graph_warmup"])

    def _eager(self) -> torch.Tensor:
        self.model.reset_state(self.B)
        pred, rate = self.model(self.sx, self.sp, self.sm)
        loss = torch.sqrt(((pred - self.sy) ** 2).mean() + 1e-6)
        if self.lam:
            loss = loss + self.lam * homeostatic_loss(rate, self.f_min, self.f_max)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        return loss.detach()

    def __call__(self, xb: torch.Tensor, pb: torch.Tensor, mb: torch.Tensor, yb: torch.Tensor) -> float:
        self.sx.copy_(xb)
        self.sp.copy_(pb)
        self.sm.copy_(mb)
        self.sy.copy_(yb)
        if not self.graph:
            self.opt.zero_grad(set_to_none=True)
            return float(self._eager())
        if self.g is None and self.n_warm > 0:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self.opt.zero_grad(set_to_none=True)
                loss = self._eager()
            torch.cuda.current_stream().wait_stream(s)
            self.n_warm -= 1
            return float(loss)
        if self.g is None:
            release_graph_memory()
            self.opt.zero_grad(set_to_none=True)
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                self.static_loss = self._eager()
        self.g.replay()
        assert self.static_loss is not None
        return float(self.static_loss)

    def release(self) -> None:
        if self.g is None:
            return
        torch.cuda.synchronize()
        self.model.zero_grad(set_to_none=True)
        self.g, self.static_loss = None, None
        release_graph_memory()


@torch.no_grad()
def evaluate_set_split(
    model: SetV2Model,
    p: Prepared,
    profile: torch.Tensor,
    part: str,
    cfg: dict[str, Any],
) -> dict[str, float]:
    """Tek bir oturum dilimini donuk profil haritasıyla akış halinde skorlar."""
    model.eval()
    t = cfg["train"]
    sl = p.session.split(part)
    burnin = ms_to_steps(float(t["eval_burnin_ms"]), float(cfg["time"]["dt_ms"]))
    gain, proj = model.adapter.compute_mapping(profile.unsqueeze(0))
    u = model.adapter.apply_mapping(p.x.unsqueeze(0), gain, proj)[0]          # [n, M]
    pred, rate = stream_predict(model.core, u, sl.start, sl.stop, int(t["eval_streams"]), burnin, int(t["eval_graph_chunk"]))
    y_hat = pred * p.y_sd + p.y_mu
    y_true = p.y[sl] * p.y_sd + p.y_mu
    half = model.core.backbone.half
    return {
        "r2": r2_neurobench(y_hat.cpu(), y_true.cpu()),
        "rate_fast": float(rate[:half].mean()),
        "rate_slow": float(rate[half:].mean()),
        "rate_mean": float(rate.mean()),
    }


def make_unit_drop_mask(
    B: int,
    C: int,
    p_drop: float,
    max_frac: float,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Pencere başına rastgele kanal maskesi (whole-unit dropout); her satırda en az 1 aktif kanal garanti."""
    if p_drop <= 0.0 or max_frac <= 0.0:
        return torch.ones(B, C, dtype=torch.bool, device=device)
    active = torch.rand(B, generator=gen) < p_drop
    k_max = max(1, min(C - 1, math.ceil(max_frac * C)))
    k = torch.randint(1, k_max + 1, (B,), generator=gen)
    ranks = torch.rand(B, C, generator=gen).argsort(1).argsort(1)
    drop = (ranks < k.unsqueeze(1)) & active.unsqueeze(1)
    return (~drop).to(device)


def train_set_phase(
    name: str,
    model: SetV2Model,
    ps: list[Prepared],
    profiles: list[torch.Tensor],
    cfg: dict[str, Any],
    *,
    epochs: int,
    seed: int,
    mode: str,
    out_dir: Path,
    rotate: bool,
    profile_noise: float,
    unit_drop_p: float,
    unit_drop_frac: float,
    lr_override: float | None = None,
) -> dict[str, Any]:
    """SetV2Model için ön-eğitim (full) veya Day-0 okuma sabitleme (readout) aşamasını yürütür."""
    final_path = out_dir / f"{name}.pt"
    if final_path.is_file():
        print(f"[reusing] {final_path}", flush=True)
        ckpt = torch.load(final_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        return ckpt

    phase_cfg = copy.deepcopy(cfg)
    phase_cfg["train"]["epochs"] = int(epochs)
    if lr_override is not None:
        phase_cfg["train"]["lr"] = float(lr_override)
    phase_cfg["augment"] = {**phase_cfg.get("augment", {}), "p_swap": 0.0, "swap_frac": 0.0}

    model.set_finetune_mode(mode)
    t = phase_cfg["train"]
    L = ms_to_steps(float(phase_cfg["windows"]["length_ms"]), float(phase_cfg["time"]["dt_ms"]))
    x, y, starts = pool(ps)
    ends, z0s = pool_z0(ps)
    prof_bank = torch.stack([pr.to(x.device, dtype=torch.float32) for pr in profiles], dim=0)  # [S, C, D_p]
    aug = AugSpec.from_config(phase_cfg)
    B = min(int(t["batch"]), len(starts))
    device = x.device
    trainer = SetTrainStep(model, phase_cfg, epochs, B, L, x.shape[1], y.shape[1], device)
    gen = torch.Generator().manual_seed(seed)

    eval_every = int(t["eval_every"])
    patience = int(t["patience"])
    best_val, best_ep, best_state = -float("inf"), -1, None
    log_path = out_dir / "training.jsonl"
    started = time.perf_counter()
    epoch_secs: list[float] = []

    print(
        f"[start] {name} mode={mode} epochs={epochs} pdim={model.profile_dim} slots={model.n_slots} "
        f"rotate={rotate} prof_noise={profile_noise} unit_drop={unit_drop_p}/{unit_drop_frac} device={device}",
        flush=True,
    )

    try:
        for ep in range(epochs):
            t0 = time.perf_counter()
            model.train()
            order = starts[torch.randperm(len(starts), generator=gen)]
            n_bat = len(order) // B
            loss_sum = 0.0
            for i in range(n_bat):
                idx = order[i * B: (i + 1) * B]
                xb = gather_windows(x, idx, L)
                yb = gather_windows(y, idx, L)
                sid = torch.searchsorted(ends, idx, right=True)
                if aug.enabled:
                    xb = augment_windows(xb, z0s[sid], aug, gen)
                pb = prof_bank[sid.to(device)]
                if rotate:
                    angles = (torch.rand(B, generator=gen) * (2.0 * math.pi)).to(device)
                    pb, yb = rotate_profile_and_target(pb, yb, angles)
                if profile_noise > 0.0:
                    pb = perturb_profile(pb, profile_noise, gen)
                mb = make_unit_drop_mask(B, x.shape[1], unit_drop_p, unit_drop_frac, gen, device)
                loss_sum += trainer(xb, pb, mb, yb)
            trainer.sched.step()
            ep_sec = time.perf_counter() - t0
            epoch_secs.append(ep_sec)

            rec: dict[str, Any] = {
                "phase": name,
                "epoch": ep,
                "loss": loss_sum / max(1, n_bat),
                "train_sec": ep_sec,
            }
            if (ep + 1) % eval_every == 0 or ep == epochs - 1:
                ev_t0 = time.perf_counter()
                vals = [evaluate_set_split(model, p, pr, "val", phase_cfg) for p, pr in zip(ps, profiles)]
                mean_r2 = sum(v["r2"] for v in vals) / len(vals)
                rec["val_r2"] = mean_r2
                rec["eval_sec"] = time.perf_counter() - ev_t0
                rec["val_rate_fast"] = sum(v["rate_fast"] for v in vals) / len(vals)
                rec["val_rate_slow"] = sum(v["rate_slow"] for v in vals) / len(vals)
                rec["day0_val_r2"] = vals[-1]["r2"]
                if mean_r2 > best_val:
                    best_val = mean_r2
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"  {name} ep={ep + 1}/{epochs} loss={rec['loss']:.5f} "
                    f"val_r2={mean_r2:.5f} day0={vals[-1]['r2']:.5f} "
                    f"rate=({rec['val_rate_fast']:.3f}/{rec['val_rate_slow']:.3f}) ({ep_sec:.1f}s)",
                    flush=True,
                )
            elif ep == 0 or (ep + 1) % 5 == 0:
                print(f"  {name} ep={ep + 1}/{epochs} loss={rec['loss']:.5f} ({ep_sec:.1f}s)", flush=True)

            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            if best_ep >= 0 and (ep - best_ep) >= patience:
                print(f"  [early stop] {name} ep={ep + 1}, best_ep={best_ep + 1} ({best_val:.5f})", flush=True)
                break
    finally:
        trainer.release()

    assert best_state is not None
    model.load_state_dict(best_state)
    if mode == "readout":
        model.core.readout.save_anchor()
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    report = {
        "phase": name,
        "mode": mode,
        "seed": seed,
        "best_epoch": best_ep + 1,
        "epochs_run": len(epoch_secs),
        "best_val_r2": float(best_val),
        "sec_per_epoch": float(sum(epoch_secs) / max(1, len(epoch_secs))),
        "wall_seconds": float(time.perf_counter() - started),
        "git_hash": git_hash(),
    }
    payload = {"model": final_state, "report": report}
    tmp = final_path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(final_path)
    print(f"[saved] {final_path} best_val={best_val:.5f} @ ep {best_ep + 1} ({report['wall_seconds']:.1f}s)", flush=True)
    return payload


class CoreStreamRunner:
    """Sabit model.core için tek kez yakalanan CUDA Graph akış yürütücüsü."""

    def __init__(self, model: SetV2Model, device: torch.device, chunk: int = 500) -> None:
        self.model = model
        self.device = device
        self.chunk = int(chunk)
        self.use_graph = device.type == "cuda" and self.chunk > 0
        bb, ro = model.core.backbone, model.core.readout
        self.N, self.K, self.D = bb.N, ro.K, ro.w_anchor.shape[1]
        self.M = model.n_slots
        self.w_anc = ro.w_anchor.to(device)
        self.b_mean = ro.b_anchor.to(device).mean(0)
        self.g: torch.cuda.CUDAGraph | None = None

        if self.use_graph:
            model.eval()
            model.core.reset_state(1)
            self.su = torch.zeros(self.chunk, self.M, device=device, dtype=torch.float32)
            self.init = [bb.v.clone(), bb.i_syn.clone(), bb.s.clone(), ro.traces.clone()]
            bb.v, bb.i_syn, bb.s, ro.traces = self.init
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self._step(self.su[0:1])
            torch.cuda.current_stream().wait_stream(side)
            for t in self.init:
                t.zero_()
            bb.v, bb.i_syn, bb.s, ro.traces = self.init
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                ys_l, tr_l, sp_l = [], [], []
                for i in range(self.chunk):
                    yi, ti, si = self._step(self.su[i: i + 1])
                    ys_l.append(yi)
                    tr_l.append(ti)
                    sp_l.append(si)
                self.ys_c = torch.stack(ys_l, dim=0)
                self.tr_c = torch.stack(tr_l, dim=0)
                self.sp_c = torch.stack(sp_l, dim=0)
            self.final = [bb.v, bb.i_syn, bb.s, ro.traces]

    def _step(self, ut: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bb, ro = self.model.core.backbone, self.model.core.readout
        s = bb.step(ut)                                                       # [1, N]
        ro.traces = ro.kappa * ro.traces + (1.0 - ro.kappa) * s.unsqueeze(0)  # [K, 1, N]
        y = torch.einsum("kbn,kdn->bd", ro.traces, self.w_anc) / self.K + self.b_mean
        return y[0], ro.traces[:, 0, :], s[0]

    @torch.no_grad()
    def run(self, u_full: torch.Tensor, burn: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        self.model.eval()
        total, M = u_full.shape
        L = total - burn
        preds = torch.empty(L, self.D, dtype=torch.float32)
        traces = torch.empty(L, self.K, self.N, dtype=torch.float32)
        rate_sum = 0.0

        if self.use_graph and self.g is not None:
            for t in self.init:
                t.zero_()
            padded = -(-total // self.chunk) * self.chunk
            u_pad = torch.zeros(padded, M, device=self.device, dtype=torch.float32)
            u_pad[:total] = u_full
            for pos in range(0, padded, self.chunk):
                self.su.copy_(u_pad[pos: pos + self.chunk])
                self.g.replay()
                for a_, b_ in zip(self.init, self.final):
                    a_.copy_(b_)
                c_start = max(pos, burn)
                c_end = min(pos + self.chunk, total)
                if c_end > c_start:
                    lo, hi = c_start - pos, c_end - pos
                    dst_lo, dst_hi = c_start - burn, c_end - burn
                    preds[dst_lo:dst_hi] = self.ys_c[lo:hi].cpu()
                    traces[dst_lo:dst_hi] = self.tr_c[lo:hi].cpu()
                    rate_sum += float(self.sp_c[lo:hi].mean(dim=1).sum().item())
            torch.cuda.synchronize()
        else:
            self.model.core.reset_state(1)
            for t in range(total):
                yi, ti, si = self._step(u_full[t: t + 1])
                if t >= burn:
                    preds[t - burn] = yi.cpu()
                    traces[t - burn] = ti.cpu()
                    rate_sum += float(si.mean().item())
        return preds, traces, rate_sum / max(1, L)

    def release(self) -> None:
        if self.g is not None:
            torch.cuda.synchronize()
            self.g = None
            release_graph_memory()


@torch.no_grad()
def build_causal_slot_stream(
    model: SetV2Model,
    x_g0_full: torch.Tensor,
    y_std_eval: torch.Tensor,
    p_day0: torch.Tensor,
    *,
    burn: int,
    delay_steps: int,
    prof_spec: ProfileSpec,
    update_mode: str,
    update_every_steps: int = 2500,
    window_steps: int = 30000,
    prior_blocks: float = 100.0,
    ema_alpha: float = 0.25,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Nedensel olarak x_g0_full [burn + L, C] akışını M kanonik slot akışına dönüştürür ve profil sıçramalarını kaydeder."""
    model.eval()
    dev = x_g0_full.device
    total, C = x_g0_full.shape
    L = total - burn
    p_day0_d = p_day0.to(dev, dtype=torch.float32)
    y_eval_d = y_std_eval.to(dev, dtype=torch.float32)

    if update_mode == "frozen":
        gain, proj = model.adapter.compute_mapping(p_day0_d.unsqueeze(0))
        u_full = model.adapter.apply_mapping(x_g0_full.unsqueeze(0), gain, proj)[0]
        return u_full, {"n_updates": 0, "final_cos_day0": 1.0, "shift_events": {}}

    u_full = torch.empty(total, model.n_slots, device=dev, dtype=torch.float32)
    p_curr = p_day0_d.clone()
    gain, proj = model.adapter.compute_mapping(p_curr.unsqueeze(0))
    if burn > 0:
        u_full[:burn] = model.adapter.apply_mapping(x_g0_full[:burn].unsqueeze(0), gain, proj)[0]

    x_eval = x_g0_full[burn:]                                                 # [L, C]
    n_updates = 0
    last_cos = 1.0
    shift_events: dict[int, float] = {}
    step_sz = max(1, int(update_every_steps))

    for pos in range(0, L, step_sz):
        end = min(L, pos + step_sz)
        avail_end = pos - delay_steps
        if avail_end >= prof_spec.lag_bins + 3 * prof_spec.block_bins:
            win_start = max(0, avail_end - window_steps)
            p_est, st = compute_channel_profile(
                x_eval[win_start:avail_end],
                y_eval_d[win_start:avail_end],
                prof_spec,
                return_stats=True,
            )
            p_next, meta = blend_profile_online(
                p_day0_d,
                p_curr,
                p_est,
                int(st["n_blocks"]),
                prior_blocks=prior_blocks,
                ema_alpha=ema_alpha,
                mode=update_mode,
            )
            last_cos = meta["cos_day0"]
            if meta["rel_shift"] > 1e-4:
                p_curr = p_next
                gain, proj = model.adapter.compute_mapping(p_curr.unsqueeze(0))
                n_updates += 1
                shift_events[pos] = meta["rel_shift"]
        u_full[burn + pos: burn + end] = model.adapter.apply_mapping(
            x_eval[pos:end].unsqueeze(0), gain, proj
        )[0]

    return u_full, {"n_updates": n_updates, "final_cos_day0": last_cos, "shift_events": shift_events}


def stream_pca_nlms_320_damped(
    zeta: torch.Tensor,
    pred_v0: torch.Tensor,
    target_std: torch.Tensor,
    *,
    delay_steps: int,
    rate: float,
    eps: float,
    clip_limit: torch.Tensor,
    shift_events: dict[int, float] | None = None,
    shift_thresh: float = 0.08,
    damp_k: float = 4.0,
) -> torch.Tensor:
    """500 ms gecikme telafili, Huber kırpmalı 320-PCA NLMS + giriş profili sıçramasında sönümleme.

    Girişteki profil büyük değişim yaptığında (rel_shift >= shift_thresh):
      1. Eski raflara göre birikmiş ΔW ağırlıkları exp(-damp_k * rel_shift) ile sönümlenir.
      2. Sıçrama öncesi raflardan kalan gecikmeli kuyruk (old < last_shift_step) güncellemeye sokulmaz.
    Normal günlerde (shift_events boş) standart 320-PCA Huber-NLMS ile bit düzeyinde özdeştir.
    """
    z = zeta.detach().cpu().numpy().astype(np.float32, copy=False)            # [T, P]
    p0 = pred_v0.detach().cpu().numpy().astype(np.float32, copy=False)        # [T, D]
    y = target_std.detach().cpu().numpy().astype(np.float32, copy=False)      # [T, D]
    lim = clip_limit.detach().cpu().numpy().astype(np.float32, copy=False)    # [D]

    T, P = z.shape
    D = p0.shape[1]
    w = np.zeros((D, P), dtype=np.float32)
    out = np.empty((T, D), dtype=np.float32)
    z_norm_sq = np.einsum("ij,ij->i", z, z) + np.float32(eps)
    events = shift_events or {}
    last_shift = 0
    lr = np.float32(rate)

    for t in range(T):
        if t in events and events[t] >= shift_thresh:
            keep = np.float32(math.exp(-float(damp_k) * float(events[t])))
            w *= keep
            last_shift = t

        out[t] = p0[t] + w @ z[t]
        old = t - delay_steps
        if old >= last_shift and old >= 0:
            err = y[old] - (p0[old] + w @ z[old])
            np.clip(err, -lim, lim, out=err)
            w += (lr / z_norm_sq[old]) * np.outer(err, z[old])

    return torch.from_numpy(out)


def build_g0_reference(cfg: dict[str, Any], primate: str) -> tuple[SpikeEncoderV2, G0Ref]:
    """Day-0 train + ÖN train üzerinden V9 ile birebir aynı G0 önsel referansını üretir."""
    roles = session_roles(cfg, primate)
    day0 = load_v2_session(cfg, roles.day0)
    enc = SpikeEncoderV2.from_config(cfg, day0.D_in)
    tr = day0.split("train")
    enc.fit(day0.x[tr])
    dt = float(cfg["time"]["dt_ms"])
    blk = ms_to_steps(float(cfg["v9"]["g0"]["block_ms"]), dt)
    pre_zs = [enc.zscore(load_v2_session(cfg, n).x[load_v2_session(cfg, n).split("train")]) for n in roles.pre]
    ref = g0_ref(enc.zscore(day0.x[tr]), pre_zs, blk, dt, cfg["v9"])
    return enc, ref


@torch.no_grad()
def fit_set_pca320(
    cfg: dict[str, Any],
    model: SetV2Model,
    day0_prep: Prepared,
    p_day0: torch.Tensor,
    out_path: Path,
) -> PerHeadPCABasis:
    """Yalnız Day-0 train'den başlık başına k=64 (320) PCA + %95 Huber kırpma eşiği çıkarır."""
    if out_path.is_file():
        return PerHeadPCABasis.load(out_path, device="cpu")
    model.eval()
    tr = day0_prep.session.split("train")
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), float(cfg["time"]["dt_ms"]))
    gain, proj = model.adapter.compute_mapping(p_day0.to(day0_prep.x.device).unsqueeze(0))
    u_day0 = model.adapter.apply_mapping(day0_prep.x.unsqueeze(0), gain, proj)[0]
    traces, v0_preds, idx = frozen_traces(
        model.core, u_day0, tr.start, tr.stop, n_streams=16, burnin=burn, every=PCA_TRACE_EVERY
    )
    if int(idx.min().item()) < tr.start or int(idx.max().item()) >= tr.stop:
        raise RuntimeError("PCA veri sızıntısı tespit edildi")
    basis = fit_per_head_pca(
        traces, v0_preds, day0_prep.y[idx], k_per_head=K_PER_HEAD, error_quantile=0.95,
        meta={"day0": day0_prep.session.name, "n_slots": model.n_slots, "profile_dim": model.profile_dim},
    )
    basis.save(out_path)
    return basis


def run_experiment(args: argparse.Namespace) -> None:
    base_cfg = load_config(args.config)
    cfg = make_cfg_500(base_cfg, option_b=True)
    check_roles(cfg)
    device = resolve_device(args.device)
    primate = args.primate
    roles = session_roles(cfg, primate)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    all_sessions = [*roles.pre, roles.day0, *roles.tune, *roles.test, *roles.ext]
    ensure_caches(cfg, all_sessions)

    prof_spec = ProfileSpec(
        profile_dim=args.profile_dim,
        block_bins=args.prof_block_bins,
        lag_bins=args.prof_lag_bins,
        ridge=args.prof_ridge,
        profile_scale=args.prof_scale,
    )

    print(
        f"=== V10.2 Set-PLIF ({primate}) pdim={args.profile_dim} slots={args.n_slots} "
        f"hidden={args.adapter_hidden} pretrain={args.pretrain_epochs} readout={args.readout_epochs} "
        f"seed={args.seed} device={device} ===",
        flush=True,
    )

    day0_sess = load_v2_session(cfg, roles.day0)
    day0_prep = prepare_session(cfg, day0_sess, device)
    pre_preps = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0_sess) for n in roles.pre]
    sources = [*pre_preps, day0_prep]

    source_profiles = []
    for pr in sources:
        tr = pr.session.split("train")
        p_s, st = compute_channel_profile(pr.x[tr], pr.y[tr], prof_spec, return_stats=True)
        source_profiles.append(p_s)
        extra = f" r_acc={st['mean_r_acc']:.3f} spd={st['mean_abs_spd']:.3f} lag1={st['mean_lag1']:.3f}" if args.profile_dim == 7 else ""
        print(f"  [profile] {pr.session.name}: n_blk={st['n_blocks']} r_v={st['mean_r']:.3f}{extra}", flush=True)
    p_day0 = source_profiles[-1]

    set_seed(args.seed)
    model = SetV2Model(
        cfg,
        out_dim=day0_sess.y.shape[1],
        profile_dim=args.profile_dim,
        adapter_hidden=args.adapter_hidden,
        n_slots=args.n_slots,
    ).to(device)
    n_adapt = sum(p.numel() for p in model.adapter.parameters())
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[model] adapter_params={n_adapt:,} total_params={n_total:,}", flush=True)

    pre_res = train_set_phase(
        "set_pretrain",
        model,
        sources,
        source_profiles,
        cfg,
        epochs=args.pretrain_epochs,
        seed=args.seed,
        mode="full",
        out_dir=out_dir,
        rotate=args.rotate,
        profile_noise=args.profile_noise,
        unit_drop_p=args.unit_drop_p,
        unit_drop_frac=args.unit_drop_frac,
    )

    readout_res = train_set_phase(
        "set_readout",
        model,
        [day0_prep],
        [p_day0],
        cfg,
        epochs=args.readout_epochs,
        seed=args.seed + 1000,
        mode="readout",
        out_dir=out_dir,
        rotate=False,
        profile_noise=0.0,
        unit_drop_p=0.0,
        unit_drop_frac=0.0,
        lr_override=float(cfg["multiday"]["finetune_lr"]),
    )

    pre_sd, ro_sd = pre_res["model"], readout_res["model"]
    changed_front = [
        k for k in ro_sd
        if (k.startswith("adapter.") or k.startswith("core.backbone.")) and not torch.equal(ro_sd[k], pre_sd[k])
    ]
    if changed_front:
        raise RuntimeError(f"Readout aşamasında donuk ön-uç/omurga değişti: {changed_front}")

    # Öğrenilen A(P_day0) matrisinin etkin rütbesini logla
    with torch.no_grad():
        _, proj0 = model.adapter.compute_mapping(p_day0.to(device).unsqueeze(0))
        svals = torch.linalg.svdvals(proj0[0].float().cpu())
        eff_rank = float((svals.sum() ** 2 / svals.square().sum().clamp(min=1e-12)).item())
    print(f"[adapter] Day-0 A(P) eff_rank={eff_rank:.2f} / {args.n_slots}", flush=True)

    basis = fit_set_pca320(cfg, model, day0_prep, p_day0, out_dir / "pca320_day0.pt")
    clip_limit = basis.day0_err_q95
    print(
        f"[PCA-320] explained_var={basis.summary()['explained_variance_ratio_mean']:.4f} "
        f"q95={[round(v, 4) for v in clip_limit.tolist()]}",
        flush=True,
    )

    del pre_preps, sources
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    enc, ref_g0 = build_g0_reference(cfg, primate)
    dt = float(cfg["time"]["dt_ms"])
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), dt)
    delay = ms_to_steps(float(cfg["v9"]["readout"]["delay_ms"]), dt)
    upd_steps = ms_to_steps(float(args.update_every_s) * 1000.0, dt)
    win_steps = ms_to_steps(float(args.profile_window_s) * 1000.0, dt)
    prior_blocks = float(args.prior_s) * 1000.0 / (prof_spec.block_bins * dt)

    eval_plan = [
        (roles.day0, "val", "DAY0"),
        *[(n, "val", "AYAR") for n in roles.tune],
        *[(n, "test", "TEST") for n in roles.test],
        *[(n, "test", "EK") for n in roles.ext],
    ]
    y_mu_cpu, y_sd_cpu = day0_prep.y_mu.cpu(), day0_prep.y_sd.cpu()

    stream_modes = [
        ("frozen", "day0_prof"),
        ("direct", "online_direct"),
        ("gated_strict", "online_gated"),
    ]
    nlms_rate = float(args.nlms_rate)
    rows: list[dict[str, Any]] = []
    rates_all: list[float] = []
    runner = CoreStreamRunner(model, device, chunk=500)

    print(
        f"\n--- Değerlendirme (pdim={args.profile_dim}, slots={args.n_slots}, update={args.update_every_s}s, "
        f"window={args.profile_window_s}s, prior={args.prior_s}s, nlms_rate={nlms_rate}) ---",
        flush=True,
    )

    try:
        for sess_name, split_name, group in eval_plan:
            sess = load_v2_session(cfg, sess_name)
            sl = sess.split(split_name)
            b_start = max(0, sl.start - burn)
            actual_burn = sl.start - b_start
            z_seg = enc.zscore(sess.x[b_start:sl.stop])
            x_g0_full = block_g0(z_seg, cfg, ref_g0).to(device)
            y_real = sess.y[sl].clone()
            y_std_eval = (y_real - y_mu_cpu) / y_sd_cpu
            is_scrambled = sess_name in SCRAMBLED_SESSIONS

            p_diag = compute_channel_profile(x_g0_full[actual_burn:].cpu(), y_std_eval, prof_spec)
            true_cos = profile_cosine_alignment(p_day0.cpu(), p_diag)

            sess_summary = []
            for upd_mode, tag in stream_modes:
                u_full, upd_meta = build_causal_slot_stream(
                    model,
                    x_g0_full,
                    y_std_eval,
                    p_day0,
                    burn=actual_burn,
                    delay_steps=delay,
                    prof_spec=prof_spec,
                    update_mode=upd_mode,
                    update_every_steps=upd_steps,
                    window_steps=win_steps,
                    prior_blocks=prior_blocks,
                    ema_alpha=float(args.ema_alpha),
                )
                pred_v0, trace, mean_rate = runner.run(u_full, burn=actual_burn)
                if upd_mode == "frozen":
                    rates_all.append(mean_rate)
                pred_v0_real = pred_v0 * y_sd_cpu + y_mu_cpu
                r2_v0 = r2_neurobench(pred_v0_real, y_real)
                rx_v0, ry_v0 = r2_columns(pred_v0_real, y_real)
                rows.append({
                    "session": sess_name, "group": group, "split": split_name, "scrambled": is_scrambled,
                    "condition": f"{tag}_g0", "r2": r2_v0, "r2_x": rx_v0, "r2_y": ry_v0,
                    "firing_rate": mean_rate, "n_updates": upd_meta["n_updates"],
                    "cos_day0_online": upd_meta["final_cos_day0"], "cos_day0_full": true_cos,
                })

                zeta = basis.project(trace)
                # 1. Standart (sönümlemesiz) NLMS
                pred_raw = stream_pca_nlms_320_damped(
                    zeta, pred_v0, y_std_eval,
                    delay_steps=delay, rate=nlms_rate, eps=BASELINE_NLMS_EPS,
                    clip_limit=clip_limit, shift_events=None,
                )
                r2_raw = r2_neurobench(pred_raw * y_sd_cpu + y_mu_cpu, y_real)
                rx_r, ry_r = r2_columns(pred_raw * y_sd_cpu + y_mu_cpu, y_real)
                rows.append({
                    "session": sess_name, "group": group, "split": split_name, "scrambled": is_scrambled,
                    "condition": f"{tag}_nlms_raw", "r2": r2_raw, "r2_x": rx_r, "r2_y": ry_r,
                    "firing_rate": mean_rate, "n_updates": upd_meta["n_updates"],
                    "cos_day0_online": upd_meta["final_cos_day0"], "cos_day0_full": true_cos,
                })

                # 2. Sıçrama-sönümlemeli NLMS (yalnız büyük profil sıçramalarında devreye girer)
                if upd_mode != "frozen":
                    pred_dmp = stream_pca_nlms_320_damped(
                        zeta, pred_v0, y_std_eval,
                        delay_steps=delay, rate=nlms_rate, eps=BASELINE_NLMS_EPS,
                        clip_limit=clip_limit, shift_events=upd_meta["shift_events"],
                        shift_thresh=float(args.nlms_shift_thresh),
                        damp_k=float(args.nlms_damp_k),
                    )
                    r2_dmp = r2_neurobench(pred_dmp * y_sd_cpu + y_mu_cpu, y_real)
                    rx_d, ry_d = r2_columns(pred_dmp * y_sd_cpu + y_mu_cpu, y_real)
                    rows.append({
                        "session": sess_name, "group": group, "split": split_name, "scrambled": is_scrambled,
                        "condition": f"{tag}_nlms_damped", "r2": r2_dmp, "r2_x": rx_d, "r2_y": ry_d,
                        "firing_rate": mean_rate, "n_updates": upd_meta["n_updates"],
                        "cos_day0_online": upd_meta["final_cos_day0"], "cos_day0_full": true_cos,
                    })
                    sess_summary.append(f"{tag}:{r2_v0:.3f}/{r2_raw:.3f}/{r2_dmp:.3f}")
                else:
                    sess_summary.append(f"{tag}:{r2_v0:.3f}/{r2_raw:.3f}")

            tag_s = " [KOPUK]" if is_scrambled else ""
            print(f"  {group:4s} {sess_name}{tag_s} (cos={true_cos:+.2f}) | " + "  ".join(sess_summary), flush=True)
    finally:
        runner.release()

    write_csv(out_dir / "results.csv", rows)

    conds = sorted({r["condition"] for r in rows})
    mean_f = sum(rates_all) / max(1, len(rates_all))
    energy = estimate_set_plif_ops(day0_sess.D_in, args.n_slots, int(cfg["backbone"]["N"]), mean_f)

    summary_rows: list[dict[str, Any]] = []
    print(f"\n=== ÖZET TABLO (V10.2 Set-PLIF pdim={args.profile_dim}, slots={args.n_slots}) ===", flush=True)
    header = f"{'Koşul':<28s} | {'DAY0':>7s} | {'6-AYAR':>7s} | {'Temiz n=6':>9s} | {'Kopuk n=2':>9s} | {'Tüm n=8':>8s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for c in conds:
        sub = [r for r in rows if r["condition"] == c]
        d0 = sum(r["r2"] for r in sub if r["group"] == "DAY0") / max(1, sum(1 for r in sub if r["group"] == "DAY0"))
        ayar = [r["r2"] for r in sub if r["group"] == "AYAR"]
        te_clean = [r["r2"] for r in sub if r["group"] in ("TEST", "EK") and not r["scrambled"]]
        te_scram = [r["r2"] for r in sub if r["group"] in ("TEST", "EK") and r["scrambled"]]
        te_all = [r["r2"] for r in sub if r["group"] in ("TEST", "EK")]
        rec = {
            "condition": c,
            "day0": d0,
            "ayar_mean": sum(ayar) / max(1, len(ayar)),
            "ayar_worst": min(ayar) if ayar else float("nan"),
            "clean_te_mean": sum(te_clean) / max(1, len(te_clean)),
            "clean_te_worst": min(te_clean) if te_clean else float("nan"),
            "scrambled_te_mean": sum(te_scram) / max(1, len(te_scram)),
            "all_te_mean": sum(te_all) / max(1, len(te_all)),
        }
        summary_rows.append(rec)
        print(
            f"{c:<28s} | {rec['day0']:7.4f} | {rec['ayar_mean']:7.4f} | "
            f"{rec['clean_te_mean']:9.4f} | {rec['scrambled_te_mean']:9.4f} | {rec['all_te_mean']:8.4f}",
            flush=True,
        )

    print(
        f"\n[Enerji / Boyut] adapter={n_adapt:,} total={n_total:,} eff_rank={eff_rank:.2f}/{args.n_slots} "
        f"firing_rate={mean_f:.4f} forward={energy['energy_nj_per_step']:.1f} nJ/adım ({energy['power_uw_250hz']:.1f} µW @ 250 Hz)",
        flush=True,
    )

    write_json(out_dir / "summary.json", {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "adapter_params": n_adapt,
        "total_params": n_total,
        "eff_rank": eff_rank,
        "mean_firing_rate": mean_f,
        "energy": energy,
        "pretrain_report": pre_res["report"],
        "readout_report": readout_res["report"],
        "summary": summary_rows,
    })


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--primate", default="indy", choices=("indy", "loco"))
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--profile-dim", type=int, default=7, choices=(4, 7))
    p.add_argument("--n-slots", type=int, default=96)
    p.add_argument("--adapter-hidden", type=int, default=32)
    p.add_argument("--pretrain-epochs", type=int, default=12)
    p.add_argument("--readout-epochs", type=int, default=5)
    p.add_argument("--no-rotate", dest="rotate", action="store_false")
    p.set_defaults(rotate=True)
    p.add_argument("--profile-noise", type=float, default=0.05)
    p.add_argument("--unit-drop-p", type=float, default=0.30)
    p.add_argument("--unit-drop-frac", type=float, default=0.20)
    p.add_argument("--prof-block-bins", type=int, default=25)
    p.add_argument("--prof-lag-bins", type=int, default=25)
    p.add_argument("--prof-ridge", type=float, default=40.0)
    p.add_argument("--prof-scale", type=float, default=4.0)
    p.add_argument("--update-every-s", type=float, default=10.0)
    p.add_argument("--profile-window-s", type=float, default=120.0)
    p.add_argument("--prior-s", type=float, default=10.0)
    p.add_argument("--ema-alpha", type=float, default=0.35)
    p.add_argument("--nlms-rate", type=float, default=0.01)
    p.add_argument("--nlms-shift-thresh", type=float, default=0.25)
    p.add_argument("--nlms-damp-k", type=float, default=3.0)
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
