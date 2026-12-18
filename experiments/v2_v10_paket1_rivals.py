"""Paket 1 (Indy 2026 SOTA Kıyaslaması): ABACUS / Orijinal Reküran tinyRSNN ve Unified Tokenizer (UT).

Her iki model de Spike V9 / V10.2 ile birebir aynı kronolojik Indy V9 bölmelerinde eğitilir ve değerlendirilir:
  - Kaynak eğitim: 7 ÖN + Day-0 train (2 sn pencereler, Seçenek-B pertürbasyonu, seed=100).
  - Hiperparametre (NLMS oranı) kilidi: YALNIZ 6 AYAR val.
  - Final değerlendirme: 6 Temiz + 2 Kopuk = Tüm 8 TEST+EK oturumu (4 ms akış, G0 + 500 ms gecikmeli 320-PCA Huber-NLMS).
  - Sıfır gelecek sızıntısı: tinyRSNN 4 ms nedensel akışla, Unified Tokenizer ise 1 sn'lik nedensel kayan pencerelerle
    yalnız son adım (t) alınarak skorlanır.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_axis_reinforce import BASELINE_NLMS_EPS  # noqa: E402
from experiments.v2_crossday_candidates import delayed_nlms  # noqa: E402
from experiments.v2_indy_short_official import (  # noqa: E402
    AUTHOR_STRIDE,
    author_bins,
    block_g0,
    hold_to_spike_grid,
    project_author,
    trace_views,
)
from experiments.v2_v9_kalman_aug_study import K_PER_HEAD, SCRAMBLED_SESSIONS, make_cfg_500  # noqa: E402
from experiments.v2_v9_study import DEFAULT_CONFIG, SEED, ensure_caches, write_csv, write_json  # noqa: E402
from experiments.v2_v10_set_plif import build_g0_reference  # noqa: E402
from src.utils.config import load_config, resolve_device  # noqa: E402
from src.utils.seeding import set_seed  # noqa: E402
from src.v2.augment import AugSpec, augment_windows  # noqa: E402
from src.v2.backbone import spike_fn  # noqa: E402
from src.v2.crossday_candidates import corinfomax  # noqa: E402
from src.v2.data import check_roles, gather_windows, load_v2_session, ms_to_steps, session_roles  # noqa: E402
from src.v2.metrics import r2_columns, r2_neurobench  # noqa: E402
from src.v2.online_readout_cmp import PerHeadPCABasis, fit_per_head_pca  # noqa: E402
from src.v2.train import pool, pool_z0, prepare_session, release_graph_memory  # noqa: E402

UT_UPSTREAM = Path("runs/v10_benchmark/upstream/unified_tokenizer")
NLMS_RATES = (0.001, 0.005, 0.01, 0.02)


# ======================================================================================================================
# 1. ABACUS / Zenke Lab Orijinal Reküran tinyRSNN (CUBA-LIF, heterojen tau_mem/tau_syn, hard reset, CorInfoMax)
# ======================================================================================================================
class TinyRSNN(nn.Module):
    """Zenke Lab tinyRSNN (NeuroBench / ABACUS omurgası): N=64 CUBA-LIF, öğrenilebilir heterojen tau, sızıntılı okuma."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        out_dim: int = 2,
        dt_ms: float = 4.0,
        tau_mem_ms: float = 20.0,
        tau_syn_ms: float = 10.0,
        tau_mem_ro_ms: float = 50.0,
        tau_syn_ro_ms: float = 10.0,
        dropout_p: float = 0.3,
        sg_beta: float = 20.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.N = int(hidden_size)
        self.out_dim = int(out_dim)
        self.dt = float(dt_ms)
        self.sg_beta = float(sg_beta)
        self.drop = nn.Dropout(dropout_p)

        self.fc_in = nn.Linear(self.input_dim, self.N, bias=False)
        self.fc_rec = nn.Linear(self.N, self.N, bias=False)
        self.fc_out = nn.Linear(self.N, self.out_dim, bias=True)

        nn.init.normal_(self.fc_in.weight, 0.0, 1.0 / math.sqrt(self.input_dim))
        nn.init.orthogonal_(self.fc_rec.weight, gain=0.8)
        nn.init.normal_(self.fc_out.weight, 0.0, 1.0 / math.sqrt(self.N))
        nn.init.zeros_(self.fc_out.bias)

        # Zenke Lab softplus zaman sabitleri (tau = softplus(param) * base_tau)
        init_sp = math.log(math.e - 1.0)                                      # softplus(init_sp) == 1.0
        self.base_tau_mem = float(tau_mem_ms)
        self.base_tau_syn = float(tau_syn_ms)
        self.base_tau_mem_ro = float(tau_mem_ro_ms)
        self.base_tau_syn_ro = float(tau_syn_ro_ms)

        self.mem_param = nn.Parameter(torch.full((self.N,), init_sp) + 0.1 * torch.randn(self.N))
        self.syn_param = nn.Parameter(torch.full((self.N,), init_sp) + 0.1 * torch.randn(self.N))
        self.mem_ro_param = nn.Parameter(torch.full((self.out_dim,), init_sp))
        self.syn_ro_param = nn.Parameter(torch.full((self.out_dim,), init_sp))

        self.reset_state(1, torch.device("cpu"))

    def reset_state(self, batch_size: int, device: torch.device) -> None:
        self.syn = torch.zeros(batch_size, self.N, device=device)             # [B, N]
        self.mem = torch.zeros(batch_size, self.N, device=device)             # [B, N]
        self.spk = torch.zeros(batch_size, self.N, device=device)             # [B, N]
        self.syn_ro = torch.zeros(batch_size, self.out_dim, device=device)    # [B, D]
        self.mem_ro = torch.zeros(batch_size, self.out_dim, device=device)    # [B, D]

    def _decays(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tau_m = F.softplus(self.mem_param).clamp(min=0.15, max=15.0) * self.base_tau_mem
        tau_s = F.softplus(self.syn_param).clamp(min=0.15, max=15.0) * self.base_tau_syn
        tau_mr = F.softplus(self.mem_ro_param).clamp(min=0.15, max=15.0) * self.base_tau_mem_ro
        tau_sr = F.softplus(self.syn_ro_param).clamp(min=0.15, max=15.0) * self.base_tau_syn_ro
        return (
            torch.exp(-self.dt / tau_m),
            torch.exp(-self.dt / tau_s),
            torch.exp(-self.dt / tau_mr),
            torch.exp(-self.dt / tau_sr),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, L, C] → (pred [B, L, D], spikes [B, L, N])."""
        B, L, _ = x.shape
        self.reset_state(B, x.device)
        d_m, d_s, d_mr, d_sr = self._decays()
        s_m, s_mr = 1.0 - d_m, 1.0 - d_mr

        syn, mem, spk = self.syn, self.mem, self.spk
        syn_ro, mem_ro = self.syn_ro, self.mem_ro
        preds, spks = [], []

        for t in range(L):
            inp = self.fc_in(self.drop(x[:, t])) + self.fc_rec(self.drop(spk))
            syn = d_s * syn + inp
            mem = d_m * mem * (1.0 - spk) + s_m * syn                         # hard zero reset (tinyRSNN)
            spk = spike_fn(mem - 1.0, self.sg_beta)
            syn_ro = d_sr * syn_ro + self.fc_out(spk)
            mem_ro = d_mr * mem_ro + s_mr * syn_ro
            preds.append(mem_ro)
            spks.append(spk)

        self.syn, self.mem, self.spk, self.syn_ro, self.mem_ro = syn, mem, spk, syn_ro, mem_ro
        return torch.stack(preds, dim=1), torch.stack(spks, dim=1)

    @torch.no_grad()
    def stream_with_spikes(self, x_full: torch.Tensor, burn: int, taus_ms: list[float]) -> tuple[torch.Tensor, torch.Tensor, float]:
        """x_full: [burn + L, C] (cihazda) → (pred [L, D], 5-ölçekli izler [L, K, N], mean_rate) CPU'da."""
        self.eval()
        dev = x_full.device
        total = x_full.shape[0]
        L = total - burn
        K = len(taus_ms)
        kappa = torch.tensor([math.exp(-self.dt / t) for t in taus_ms], device=dev).view(K, 1)
        d_m, d_s, d_mr, d_sr = self._decays()
        s_m, s_mr = 1.0 - d_m, 1.0 - d_mr

        # 500 adımlık CUDA Graph ile aşırı hızlı akış
        chunk = 500
        use_graph = dev.type == "cuda"
        padded = -(-total // chunk) * chunk if use_graph else total
        x_pad = torch.zeros(padded, self.input_dim, device=dev, dtype=torch.float32)
        x_pad[:total] = x_full

        preds = torch.empty(L, self.out_dim, dtype=torch.float32)
        traces = torch.empty(L, K, self.N, dtype=torch.float32)
        rate_sum = 0.0

        syn = torch.zeros(1, self.N, device=dev)
        mem = torch.zeros(1, self.N, device=dev)
        spk = torch.zeros(1, self.N, device=dev)
        syn_ro = torch.zeros(1, self.out_dim, device=dev)
        mem_ro = torch.zeros(1, self.out_dim, device=dev)
        tr = torch.zeros(K, self.N, device=dev)

        def one_step(xt: torch.Tensor, st: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
            syn_, mem_, spk_, syn_ro_, mem_ro_, tr_ = st
            inp = self.fc_in(xt) + self.fc_rec(spk_)
            syn_ = d_s * syn_ + inp
            mem_ = d_m * mem_ * (1.0 - spk_) + s_m * syn_
            spk_ = (mem_ >= 1.0).to(mem_.dtype)
            syn_ro_ = d_sr * syn_ro_ + self.fc_out(spk_)
            mem_ro_ = d_mr * mem_ro_ + s_mr * syn_ro_
            tr_ = kappa * tr_ + (1.0 - kappa) * spk_
            return mem_ro_[0], tr_, spk_[0], [syn_, mem_, spk_, syn_ro_, mem_ro_, tr_]

        if use_graph:
            sx = torch.zeros(chunk, self.input_dim, device=dev)
            init = [syn, mem, spk, syn_ro, mem_ro, tr]
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                one_step(sx[0:1], init)
            torch.cuda.current_stream().wait_stream(side)
            for t_ in init:
                t_.zero_()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cur = list(init)
                ys_l, tr_l, sp_l = [], [], []
                for i in range(chunk):
                    yi, ti, si, cur = one_step(sx[i: i + 1], cur)
                    ys_l.append(yi)
                    tr_l.append(ti)
                    sp_l.append(si)
                ys_c = torch.stack(ys_l, dim=0)
                tr_c = torch.stack(tr_l, dim=0)
                sp_c = torch.stack(sp_l, dim=0)
            final = cur
            for pos in range(0, padded, chunk):
                sx.copy_(x_pad[pos: pos + chunk])
                g.replay()
                for a_, b_ in zip(init, final):
                    a_.copy_(b_)
                c_start = max(pos, burn)
                c_end = min(pos + chunk, total)
                if c_end > c_start:
                    lo, hi = c_start - pos, c_end - pos
                    dst_lo, dst_hi = c_start - burn, c_end - burn
                    preds[dst_lo:dst_hi] = ys_c[lo:hi].cpu()
                    traces[dst_lo:dst_hi] = tr_c[lo:hi].cpu()
                    rate_sum += float(sp_c[lo:hi].mean(dim=1).sum().item())
            torch.cuda.synchronize()
            del g, ys_c, tr_c, sp_c, final
            release_graph_memory()
        else:
            cur = [syn, mem, spk, syn_ro, mem_ro, tr]
            for t in range(total):
                yi, ti, si, cur = one_step(x_pad[t: t + 1], cur)
                if t >= burn:
                    preds[t - burn] = yi.cpu()
                    traces[t - burn] = ti.cpu()
                    rate_sum += float(si.mean().item())

        return preds, traces, rate_sum / max(1, L)


def estimate_tinyrsnn_energy(n_channels: int, n_neurons: int, firing_rate: float, out_dim: int = 2) -> dict[str, float]:
    """45 nm CMOS (Horowitz 2014: E_AC=0.9 pJ, E_MAC=4.6 pJ) ileri yol 4 ms adım enerjisi."""
    e_ac, e_mac = 0.9e-3, 4.6e-3
    mac_in = float(n_channels * n_neurons)
    ac_rec = float(firing_rate * n_neurons * n_neurons)
    ac_out = float(firing_rate * n_neurons * out_dim)
    energy_nj = mac_in * e_mac + (ac_rec + ac_out) * e_ac
    return {
        "mac_in": mac_in,
        "ac_rec": ac_rec,
        "energy_nj_per_step": energy_nj,
        "power_uw_250hz": energy_nj * 0.25,
    }


class _TinyRSNNStep:
    """TinyRSNN için CUDA Graph destekli eğitim adımı (Windows'ta ~30× hızlanma)."""

    def __init__(self, model: TinyRSNN, epochs: int, B: int, L: int, C: int, D: int, lr: float, use_corinfo: bool, device: torch.device) -> None:
        self.model, self.B, self.use_corinfo = model, B, use_corinfo
        self.graph = device.type == "cuda"
        lr_arg = torch.tensor(lr, device=device) if self.graph else lr
        params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=lr_arg, weight_decay=1e-4, capturable=self.graph)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=max(1, epochs))
        self.sx1 = torch.zeros(B, L, C, device=device)
        self.sx2 = torch.zeros(B, L, C, device=device)
        self.sy = torch.zeros(B, L, D, device=device)
        self.g: torch.cuda.CUDAGraph | None = None
        self.static_loss: torch.Tensor | None = None
        self.n_warm = 3

    def _eager(self) -> torch.Tensor:
        pred1, spk1 = self.model(self.sx1)
        loss = torch.sqrt(((pred1 - self.sy) ** 2).mean() + 1e-6)
        rate = spk1.mean(dim=(0, 1))
        loss = loss + 2.0 * F.relu(rate - 0.04).square().mean()
        if self.use_corinfo:
            pred2, spk2 = self.model(self.sx2)
            loss = 0.5 * (loss + torch.sqrt(((pred2 - self.sy) ** 2).mean() + 1e-6))
            loss = loss + 0.08 * corinfomax(spk1, spk2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        return loss.detach()

    def __call__(self, xb1: torch.Tensor, xb2: torch.Tensor, yb: torch.Tensor) -> float:
        self.sx1.copy_(xb1)
        if self.use_corinfo:
            self.sx2.copy_(xb2)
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
        if self.g is not None:
            torch.cuda.synchronize()
            self.model.zero_grad(set_to_none=True)
            self.g, self.static_loss = None, None
            release_graph_memory()


def train_and_eval_abacus_tinyrsnn(
    cfg: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    *,
    seed: int = SEED,
    pretrain_epochs: int = 55,
    readout_epochs: int = 40,
) -> dict[str, Any]:
    """ABACUS / Zenke Lab reküran tinyRSNN'i Indy ÖN+Day-0'da eğitir ve tüm 15 oturumda skorlar."""
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    roles = session_roles(cfg, "indy")
    day0 = load_v2_session(cfg, roles.day0)
    day0_prep = prepare_session(cfg, day0, device)
    pre_preps = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0) for n in roles.pre]
    sources = [*pre_preps, day0_prep]

    set_seed(seed)
    model = TinyRSNN(input_dim=day0.D_in, hidden_size=64, out_dim=2, dt_ms=float(cfg["time"]["dt_ms"])).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [Rival 1] ABACUS / tinyRSNN (N=64, params={n_params:,}) pre={pretrain_epochs} ro={readout_epochs} ===", flush=True)

    pre_ckpt = out_dir / "pretrain.pt"
    ro_ckpt = out_dir / "readout.pt"
    L = ms_to_steps(float(cfg["windows"]["length_ms"]), float(cfg["time"]["dt_ms"]))
    B = int(cfg["train"]["batch"])
    aug = AugSpec.from_config(cfg)

    def _fit_phase(name: str, ckpt_path: Path, ps_list: list, epochs: int, lr: float, freeze_backbone: bool, use_corinfo: bool) -> dict[str, Any]:
        if ckpt_path.is_file():
            print(f"[reusing] {ckpt_path}", flush=True)
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(saved["model"])
            return saved
        for k, p in model.named_parameters():
            p.requires_grad_(True if not freeze_backbone else ("fc_out" in k or "_ro_" in k))
        x, y, starts = pool(ps_list)
        ends, z0s = pool_z0(ps_list)
        step_fn = _TinyRSNNStep(model, epochs, B, L, x.shape[1], y.shape[1], lr, use_corinfo, device)
        gen = torch.Generator().manual_seed(seed + (1000 if freeze_backbone else 0))

        best_val, best_ep, best_sd = -float("inf"), -1, None
        t_ph = time.perf_counter()
        taus = cfg["readout"]["taus_ms"]
        burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), float(cfg["time"]["dt_ms"]))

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
                    xb1 = augment_windows(xb, z0s[sid], aug, gen) if aug.enabled else xb
                    xb2 = (augment_windows(xb, z0s[sid], aug, gen) if aug.enabled else xb) if use_corinfo else xb1
                    loss_sum += step_fn(xb1, xb2, yb)
                step_fn.sched.step()
                ep_s = time.perf_counter() - t0
                if (ep + 1) % 5 == 0 or ep == epochs - 1 or ep == 0:
                    if (ep + 1) % 5 == 0 or ep == epochs - 1:
                        vals = []
                        for pr in ps_list:
                            sl = pr.session.split("val")
                            b_s = max(0, sl.start - burn)
                            pv, _, rf = model.stream_with_spikes(pr.x[b_s:sl.stop], sl.start - b_s, taus)
                            vals.append(r2_neurobench(pv * pr.y_sd.cpu() + pr.y_mu.cpu(), pr.session.y[sl]))
                        mean_v = sum(vals) / len(vals)
                        if mean_v > best_val:
                            best_val, best_ep = mean_v, ep + 1
                            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        print(f"  tinyRSNN {name} ep={ep+1}/{epochs} loss={loss_sum/max(1,n_bat):.4f} val_r2={mean_v:.4f} ({ep_s:.1f}s)", flush=True)
                    else:
                        print(f"  tinyRSNN {name} ep={ep+1}/{epochs} loss={loss_sum/max(1,n_bat):.4f} ({ep_s:.1f}s)", flush=True)
        finally:
            step_fn.release()
        assert best_sd is not None
        model.load_state_dict(best_sd)
        payload = {"model": best_sd, "best_val": best_val, "best_epoch": best_ep, "wall_sec": time.perf_counter() - t_ph}
        torch.save(payload, ckpt_path)
        return payload

    pre_res = _fit_phase("pretrain", pre_ckpt, sources, pretrain_epochs, lr=2e-3, freeze_backbone=False, use_corinfo=True)
    ro_res = _fit_phase("readout", ro_ckpt, [day0_prep], readout_epochs, lr=1e-3, freeze_backbone=True, use_corinfo=False)

    # Day-0 train üzerinde 5×64=320 PCA + %95 Huber kırpma (sıfır sızıntı)
    taus = cfg["readout"]["taus_ms"]
    dt = float(cfg["time"]["dt_ms"])
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), dt)
    delay = ms_to_steps(float(cfg["v9"]["readout"]["delay_ms"]), dt)
    tr0 = day0.split("train")
    p_cal, tr_cal, _ = model.stream_with_spikes(day0_prep.x[tr0], burn=0, taus_ms=taus)
    basis = fit_per_head_pca(tr_cal[::16], p_cal[::16], day0_prep.y[tr0].cpu()[::16], k_per_head=K_PER_HEAD, error_quantile=0.95)
    basis.save(out_dir / "pca320_day0.pt")
    del pre_preps, sources, tr_cal
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    enc, ref_g0 = build_g0_reference(cfg, "indy")
    y_mu, y_sd = day0_prep.y_mu.cpu(), day0_prep.y_sd.cpu()
    eval_plan = [
        (roles.day0, "val", "DAY0"),
        *[(n, "val", "AYAR") for n in roles.tune],
        *[(n, "test", "TEST") for n in roles.test],
        *[(n, "test", "EK") for n in roles.ext],
    ]

    ayar_grid_scores: list[list[float]] = []
    locked_rate: float | None = None
    rows: list[dict[str, Any]] = []
    rates_all: list[float] = []

    for sess_name, split_name, group in eval_plan:
        if group in ("TEST", "EK") and locked_rate is None:
            means = np.asarray(ayar_grid_scores).mean(axis=0)
            locked_rate = float(NLMS_RATES[int(means.argmax())])
            print(f"  [tinyRSNN AYAR kilitli NLMS oranı] rate={locked_rate} (grid={[round(float(m),4) for m in means]})", flush=True)
        sess = load_v2_session(cfg, sess_name)
        sl = sess.split(split_name)
        b_s = max(0, sl.start - burn)
        prefix = sl.start - b_s
        x_g0 = block_g0(enc.zscore(sess.x[b_s:sl.stop]), cfg, ref_g0).to(device)
        y_real = sess.y[sl].clone()
        y_std = (y_real - y_mu) / y_sd
        is_scram = sess_name in SCRAMBLED_SESSIONS

        p_frz, tr_s, f_rate = model.stream_with_spikes(x_g0, burn=prefix, taus_ms=taus)
        rates_all.append(f_rate)
        zeta = basis.project(tr_s)
        r2_frz = r2_neurobench(p_frz * y_sd + y_mu, y_real)
        rx_f, ry_f = r2_columns(p_frz * y_sd + y_mu, y_real)

        grid = list(NLMS_RATES) if group == "AYAR" else [locked_rate if locked_rate is not None else 0.01]
        adapted = delayed_nlms(p_frz, zeta, y_std, delay, grid, basis.day0_err_q95, add_bias=False)
        grid_r2 = [r2_neurobench(q * y_sd + y_mu, y_real) for q in adapted]
        if group == "AYAR":
            ayar_grid_scores.append(grid_r2)
            # AYAR satırı için en iyi oranın tahmini sonra kilitli oranla raporlanacak; şimdilik 0.01 + tüm ızgara kaydedilir
            sel_idx = grid.index(0.01) if 0.01 in grid else 0
        else:
            sel_idx = 0

        pred_nl = adapted[sel_idx] * y_sd + y_mu
        r2_nl = grid_r2[sel_idx]
        rx_n, ry_n = r2_columns(pred_nl, y_real)

        rows.append({"model": "abacus_tinyrsnn", "session": sess_name, "group": group, "scrambled": is_scram,
                     "condition": "g0", "r2": r2_frz, "r2_x": rx_f, "r2_y": ry_f, "firing_rate": f_rate})
        rows.append({"model": "abacus_tinyrsnn", "session": sess_name, "group": group, "scrambled": is_scram,
                     "condition": "nlms", "r2": r2_nl, "r2_x": rx_n, "r2_y": ry_n, "firing_rate": f_rate,
                     "ayar_grid": grid_r2 if group == "AYAR" else None})
        tag_s = " [KOPUK]" if is_scram else ""
        print(f"  tinyRSNN {group:4s} {sess_name}{tag_s} | g0={r2_frz:+.4f}  nlms={r2_nl:+.4f} (f={f_rate:.4f})", flush=True)

    # AYAR satırlarını kilitlenen oranla güncelle
    assert locked_rate is not None
    sel_i = list(NLMS_RATES).index(locked_rate)
    for r in rows:
        if r["group"] == "AYAR" and r["condition"] == "nlms" and r.get("ayar_grid") is not None:
            r["r2"] = float(r["ayar_grid"][sel_i])
        r.pop("ayar_grid", None)

    mean_f = sum(rates_all) / max(1, len(rates_all))
    energy = estimate_tinyrsnn_energy(day0.D_in, 64, mean_f)
    summary = _summarize_model("abacus_tinyrsnn", rows, n_params, mean_f, energy, time.perf_counter() - t_start)
    write_csv(out_dir / "results.csv", rows)
    write_json(out_dir / "summary.json", summary)
    return summary


# ======================================================================================================================
# 2. Unified Tokenizer (Aralık 2026, resmi NeuralVAE + nedensel GRU dekoder)
# ======================================================================================================================
def _import_official_ut() -> Any:
    if "einops" not in sys.modules:
        e = types.ModuleType("einops")
        e.rearrange = lambda x, pat, **kw: (
            x.permute(0, 3, 1, 2).flatten(2)
            if pat == "b c h t -> b t (c h)"
            else x.reshape(x.shape[0], x.shape[1], kw["c"], kw["h"]).permute(0, 2, 3, 1)
        )
        e.repeat = None
        e.reduce = None
        sys.modules["einops"] = e
    ut_path = str(UT_UPSTREAM.resolve())
    if ut_path not in sys.path:
        sys.path.insert(0, ut_path)
    from models.ut import NeuralVAE
    return NeuralVAE


class OfficialUTDecoder(nn.Module):
    """Resmî Unified Tokenizer (NeuralVAE, Aralık 2026) + nedensel 2-katmanlı GRU hız dekoderi."""

    def __init__(self, out_dim: int = 2, latent_dim: int = 16, gru_hidden: int = 128) -> None:
        super().__init__()
        NeuralVAE = _import_official_ut()
        self.ut = NeuralVAE(
            proj_config={
                "unified_n": 64,
                "base_channel": 32,
                "kernel_size": 3,
                "num_blocks": 2,
                "dropout": 0.1,
                "use_attention": False,
            },
            encoder_config={
                "ch": 32,
                "ch_mult": (1, 2, 2),
                "num_res_blocks": (1, 1, 1),
                "attn_resolutions": [],
                "dropout": 0.1,
                "resamp_with_conv": True,
                "in_channels": 32,
                "resolution": 64,
                "z_channels": latent_dim,
                "double_z": False,
            },
            reconstructor_config={
                "base_channel": 32,
                "out_channels": 1,
                "num_blocks": 1,
                "dropout": 0.0,
                "use_attention": False,
            },
        )
        self.gru = nn.GRU(latent_dim, gru_hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.readout = nn.Linear(gru_hidden, out_dim)
        self.gru_hidden = int(gru_hidden)

    def forward_train(self, x_20ms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """x_20ms: [B, T_20, C] → (pred [B, T_20, 2], recon [B, C, T_20], mean, log_var, hidden)."""
        x_cnt = x_20ms.transpose(1, 2)                                        # [B, C, T_20]
        recon, mean, log_var, z = self.ut(x_cnt)                              # mean/z: [B, T_20, 16]
        h, _ = self.gru(z)                                                    # [B, T_20, 128]
        return self.readout(h), recon, mean, log_var, h

    @torch.inference_mode()
    def stream_causal(self, x_4ms_full: torch.Tensor, prefix: int, device: torch.device, win_20: int = 50, batch_w: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
        """Tam nedensel akış: her 20 ms adım t yalnız [t - win_20 + 1 : t + 1] geçmişini görür (sıfır gelecek sızıntısı).

        → (pred_4ms [L, 2], hidden_20ms [T_20, 128]) CPU'da.
        """
        self.eval()
        bins_20 = author_bins(x_4ms_full.to(device)[None])[0]                 # [T_20, C]
        T_20, C = bins_20.shape
        padded = F.pad(bins_20.transpose(0, 1), (win_20 - 1, 0))              # [C, T_20 + win_20 - 1]
        # unfold: [T_20, C, win_20] (her t için yalnız geçmiş win_20 bin)
        windows = padded.unfold(1, win_20, 1).permute(1, 0, 2)                # [T_20, C, win_20]

        preds_20 = torch.empty(T_20, 2, device=device, dtype=torch.float32)
        hids_20 = torch.empty(T_20, self.gru_hidden, device=device, dtype=torch.float32)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for i in range(0, T_20, batch_w):
                j = min(T_20, i + batch_w)
                mean, _ = self.ut.encode(windows[i:j].contiguous())           # [b, win_20, 16]
                h, _ = self.gru(mean)                                         # [b, win_20, 128]
                h_last = h[:, -1, :]                                          # yalnız son adım t (tam nedensel!)
                preds_20[i:j] = self.readout(h_last).float()
                hids_20[i:j] = h_last.float()

        pred_4 = hold_to_spike_grid(preds_20[None], len(x_4ms_full))[0, prefix:].cpu()
        return pred_4, hids_20.cpu()


def train_and_eval_unified_tokenizer(
    cfg: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    *,
    seed: int = SEED,
    pretrain_epochs: int = 35,
    readout_epochs: int = 10,
) -> dict[str, Any]:
    """Resmî Unified Tokenizer (NeuralVAE + Causal GRU) Indy eğitimi ve tam nedensel 15-oturum değerlendirmesi."""
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    roles = session_roles(cfg, "indy")
    day0 = load_v2_session(cfg, roles.day0)
    day0_prep = prepare_session(cfg, day0, device)
    pre_preps = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0) for n in roles.pre]
    sources = [*pre_preps, day0_prep]

    set_seed(seed)
    model = OfficialUTDecoder(out_dim=2, latent_dim=16, gru_hidden=128).to(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_infer = sum(p.numel() for k, p in model.named_parameters() if not (k.startswith("ut.decoder.") or k.startswith("ut.reconstructor.") or k.startswith("ut.proj_from_z.")))
    print(f"\n=== [Rival 2] Unified Tokenizer (train={n_total:,}, infer={n_infer:,}) pre={pretrain_epochs} ro={readout_epochs} ===", flush=True)

    pre_ckpt = out_dir / "pretrain.pt"
    ro_ckpt = out_dir / "readout.pt"
    L = ms_to_steps(float(cfg["windows"]["length_ms"]), float(cfg["time"]["dt_ms"]))  # 500 x 4ms = 100 x 20ms
    B = 32
    aug = AugSpec.from_config(cfg)
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), float(cfg["time"]["dt_ms"]))

    def _fit_phase(name: str, ckpt_path: Path, ps_list: list, epochs: int, lr: float, freeze_ut: bool) -> dict[str, Any]:
        if ckpt_path.is_file():
            print(f"[reusing] {ckpt_path}", flush=True)
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(saved["model"])
            return saved
        for k, p in model.named_parameters():
            p.requires_grad_(True if not freeze_ut else k.startswith("readout."))
        x, y, starts = pool(ps_list)
        ends, z0s = pool_z0(ps_list)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        gen = torch.Generator().manual_seed(seed + (2000 if freeze_ut else 0))

        best_val, best_ep, best_sd = -float("inf"), -1, None
        t_ph = time.perf_counter()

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
                xb_20 = author_bins(xb)                                       # [B, 100, C]
                yb_20 = yb[:, AUTHOR_STRIDE - 1::AUTHOR_STRIDE]               # [B, 100, 2]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pred, recon, mean, log_var, _ = model.forward_train(xb_20)
                    # Sadece ilk 500 ms (25 bin) ısınma sonrası hız kaybı + UT VAE rekonstrüksiyon/KL/düzgünlük kaybı
                    loss_vel = torch.sqrt(((pred[:, 25:] - yb_20[:, 25:]) ** 2).mean() + 1e-6)
                    if not freeze_ut:
                        loss_rec = F.mse_loss(recon, xb_20.transpose(1, 2))
                        loss_kl = -0.5 * (1.0 + log_var - mean.pow(2) - log_var.exp()).mean()
                        loss_smooth = (mean[:, 1:] - mean[:, :-1]).pow(2).mean()
                        loss = loss_vel + 0.25 * loss_rec + 1e-4 * loss_kl + 0.01 * loss_smooth
                    else:
                        loss = loss_vel
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_sum += float(loss.detach())
            sched.step()
            ep_s = time.perf_counter() - t0
            if (ep + 1) % 5 == 0 or ep == epochs - 1 or ep == 0:
                if (ep + 1) % 5 == 0 or ep == epochs - 1:
                    sl0 = day0.split("val")
                    b_s = max(0, sl0.start - burn)
                    pv, _ = model.stream_causal(day0_prep.x[b_s:sl0.stop], sl0.start - b_s, device)
                    v_r2 = r2_neurobench(pv * day0_prep.y_sd.cpu() + day0_prep.y_mu.cpu(), day0.y[sl0])
                    if v_r2 > best_val:
                        best_val, best_ep = v_r2, ep + 1
                        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    print(f"  UT {name} ep={ep+1}/{epochs} loss={loss_sum/max(1,n_bat):.4f} day0_val={v_r2:.4f} ({ep_s:.1f}s)", flush=True)
                else:
                    print(f"  UT {name} ep={ep+1}/{epochs} loss={loss_sum/max(1,n_bat):.4f} ({ep_s:.1f}s)", flush=True)
        assert best_sd is not None
        model.load_state_dict(best_sd)
        payload = {"model": best_sd, "best_val": best_val, "best_epoch": best_ep, "wall_sec": time.perf_counter() - t_ph}
        torch.save(payload, ckpt_path)
        return payload

    _fit_phase("pretrain", pre_ckpt, sources, pretrain_epochs, lr=1e-3, freeze_ut=False)
    _fit_phase("readout", ro_ckpt, [day0_prep], readout_epochs, lr=1e-3, freeze_ut=True)

    # Day-0 train 320-PCA (APST ile birebir aynı 5-ölçekli 20ms->4ms EMA projeksiyonu)
    taus = cfg["readout"]["taus_ms"]
    dt = float(cfg["time"]["dt_ms"])
    delay = ms_to_steps(float(cfg["v9"]["readout"]["delay_ms"]), dt)
    tr0 = day0.split("train")
    p_cal, h_cal = model.stream_causal(day0_prep.x[tr0], prefix=0, device=device)
    ticks_cal = np.arange(0, len(p_cal), 16)
    tr_cal = trace_views(h_cal, ticks_cal, taus, dt)
    basis = fit_per_head_pca(tr_cal, p_cal[::16], day0_prep.y[tr0].cpu()[::16], k_per_head=K_PER_HEAD, error_quantile=0.95)
    basis.save(out_dir / "pca320_day0.pt")
    del pre_preps, sources, tr_cal, h_cal
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    enc, ref_g0 = build_g0_reference(cfg, "indy")
    y_mu, y_sd = day0_prep.y_mu.cpu(), day0_prep.y_sd.cpu()
    eval_plan = [
        (roles.day0, "val", "DAY0"),
        *[(n, "val", "AYAR") for n in roles.tune],
        *[(n, "test", "TEST") for n in roles.test],
        *[(n, "test", "EK") for n in roles.ext],
    ]

    ayar_grid_scores: list[list[float]] = []
    locked_rate: float | None = None
    rows: list[dict[str, Any]] = []

    for sess_name, split_name, group in eval_plan:
        if group in ("TEST", "EK") and locked_rate is None:
            means = np.asarray(ayar_grid_scores).mean(axis=0)
            locked_rate = float(NLMS_RATES[int(means.argmax())])
            print(f"  [UT AYAR kilitli NLMS oranı] rate={locked_rate} (grid={[round(float(m),4) for m in means]})", flush=True)
        sess = load_v2_session(cfg, sess_name)
        sl = sess.split(split_name)
        b_s = max(0, sl.start - burn)
        prefix = sl.start - b_s
        x_g0 = block_g0(enc.zscore(sess.x[b_s:sl.stop]), cfg, ref_g0)
        y_real = sess.y[sl].clone()
        y_std = (y_real - y_mu) / y_sd
        is_scram = sess_name in SCRAMBLED_SESSIONS

        p_frz, h_20 = model.stream_causal(x_g0, prefix=prefix, device=device)
        zeta = project_author(h_20, np.arange(prefix, len(x_g0)), taus, dt, basis)
        r2_frz = r2_neurobench(p_frz * y_sd + y_mu, y_real)
        rx_f, ry_f = r2_columns(p_frz * y_sd + y_mu, y_real)

        grid = list(NLMS_RATES) if group == "AYAR" else [locked_rate if locked_rate is not None else 0.01]
        adapted = delayed_nlms(p_frz, zeta, y_std, delay, grid, basis.day0_err_q95, add_bias=False)
        grid_r2 = [r2_neurobench(q * y_sd + y_mu, y_real) for q in adapted]
        if group == "AYAR":
            ayar_grid_scores.append(grid_r2)
            sel_idx = grid.index(0.01) if 0.01 in grid else 0
        else:
            sel_idx = 0

        pred_nl = adapted[sel_idx] * y_sd + y_mu
        r2_nl = grid_r2[sel_idx]
        rx_n, ry_n = r2_columns(pred_nl, y_real)

        rows.append({"model": "unified_tokenizer", "session": sess_name, "group": group, "scrambled": is_scram,
                     "condition": "g0", "r2": r2_frz, "r2_x": rx_f, "r2_y": ry_f})
        rows.append({"model": "unified_tokenizer", "session": sess_name, "group": group, "scrambled": is_scram,
                     "condition": "nlms", "r2": r2_nl, "r2_x": rx_n, "r2_y": ry_n,
                     "ayar_grid": grid_r2 if group == "AYAR" else None})
        tag_s = " [KOPUK]" if is_scram else ""
        print(f"  UT {group:4s} {sess_name}{tag_s} | g0={r2_frz:+.4f}  nlms={r2_nl:+.4f}", flush=True)

    assert locked_rate is not None
    sel_i = list(NLMS_RATES).index(locked_rate)
    for r in rows:
        if r["group"] == "AYAR" and r["condition"] == "nlms" and r.get("ayar_grid") is not None:
            r["r2"] = float(r["ayar_grid"][sel_i])
        r.pop("ayar_grid", None)

    summary = _summarize_model("unified_tokenizer", rows, n_infer, None, None, time.perf_counter() - t_start, extra={"train_params": n_total})
    write_csv(out_dir / "results.csv", rows)
    write_json(out_dir / "summary.json", summary)
    return summary


def _summarize_model(
    name: str,
    rows: list[dict[str, Any]],
    n_params: int,
    mean_f: float | None,
    energy: dict[str, float] | None,
    wall_sec: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_rows = []
    print(f"\n=== ÖZET: {name} (params={n_params:,}, wall={wall_sec/60:.1f} dk) ===", flush=True)
    for cond in ("g0", "nlms"):
        sub = [r for r in rows if r["condition"] == cond]
        d0 = sum(r["r2"] for r in sub if r["group"] == "DAY0")
        ay = [r["r2"] for r in sub if r["group"] == "AYAR"]
        tc = [r["r2"] for r in sub if r["group"] in ("TEST", "EK") and not r["scrambled"]]
        ts = [r["r2"] for r in sub if r["group"] in ("TEST", "EK") and r["scrambled"]]
        ta = [r["r2"] for r in sub if r["group"] in ("TEST", "EK")]
        rec = {
            "condition": cond,
            "day0": d0,
            "ayar_mean": sum(ay) / len(ay),
            "clean_te_mean": sum(tc) / len(tc),
            "scrambled_te_mean": sum(ts) / len(ts),
            "all_te_mean": sum(ta) / len(ta),
        }
        out_rows.append(rec)
        print(
            f"  {cond:4s} | DAY0={rec['day0']:.4f} | 6-AYAR={rec['ayar_mean']:.4f} | "
            f"Temiz n=6={rec['clean_te_mean']:.4f} | Kopuk n=2={rec['scrambled_te_mean']:.4f} | Tüm n=8={rec['all_te_mean']:.4f}",
            flush=True,
        )
    return {
        "model": name,
        "params": n_params,
        "mean_firing_rate": mean_f,
        "energy": energy,
        "wall_seconds": wall_sec,
        "summary": out_rows,
        **(extra or {}),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=("abacus_tinyrsnn", "unified_tokenizer"), default=["abacus_tinyrsnn", "unified_tokenizer"])
    p.add_argument("--out-dir", type=Path, default=Path("runs/v10_benchmark"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--rsnn-pretrain-epochs", type=int, default=55)
    p.add_argument("--rsnn-readout-epochs", type=int, default=40)
    p.add_argument("--ut-pretrain-epochs", type=int, default=20)
    p.add_argument("--ut-readout-epochs", type=int, default=10)
    args = p.parse_args()

    cfg = make_cfg_500(load_config(DEFAULT_CONFIG), option_b=True)
    check_roles(cfg)
    roles = session_roles(cfg, "indy")
    ensure_caches(cfg, [*roles.pre, roles.day0, *roles.tune, *roles.test, *roles.ext])
    device = resolve_device(args.device)

    for m in args.models:
        if m == "abacus_tinyrsnn":
            train_and_eval_abacus_tinyrsnn(
                cfg, args.out_dir / "abacus_tinyrsnn", device,
                seed=args.seed, pretrain_epochs=args.rsnn_pretrain_epochs, readout_epochs=args.rsnn_readout_epochs,
            )
        elif m == "unified_tokenizer":
            train_and_eval_unified_tokenizer(
                cfg, args.out_dir / "unified_tokenizer", device,
                seed=args.seed, pretrain_epochs=args.ut_pretrain_epochs, readout_epochs=args.ut_readout_epochs,
            )


if __name__ == "__main__":
    main()
