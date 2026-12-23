"""Olay-tabanlı G0 giriş dönüşümü (A_{ji}(k) + B_j) ve yeni SNN topolojileri (L=1 Low-Rank + Serbest Log-τ, L=2 Hiyerarşik 256→128) deney hattı.

Aşamalar:
  part1_event       Hazır V9-500N üzerinde 15 Indy oturumunda yoğun vs olay-tabanlı (A_{ji}(k)+B_j ve factored)
                    matematiksel eşdeğerlik, R² (G0 & +320-PCA Huber-NLMS) ve 45 nm CMOS işlem + ön-hesap + SRAM enerji kıyası.
  part2_topologies  Aynı Indy V9 protokolüyle (7 ÖN + Day-0, Aug-B, readout-only Day-0, seed=100) iki yeni topolojiyi eğitir ve değerlendirir:
                      - Model 1: L=1, 500N, serbest log-tekdüze τ (τ_mem ∈ [4..300], τ_syn ∈ [4..60]) + Low-Rank W_rec (r=32)
                      - Model 2: L=2, asimetrik 256 (hızlı) → 128 (yavaş, Low-Rank W_rec r=32) + log-tekdüze τ (384N)
  all               part1_event + part2_topologies + toplu karşılaştırma özeti.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_axis_reinforce import BASELINE_NLMS_EPS  # noqa: E402
from experiments.v2_indy_short_official import block_g0  # noqa: E402
from experiments.v2_v9_kalman_aug_study import (  # noqa: E402
    K_PER_HEAD,
    OPTION_B_AUG_PATCH,
    PCA_TRACE_EVERY,
    SCRAMBLED_SESSIONS,
    make_cfg_500,
)
from experiments.v2_v9_study import (  # noqa: E402
    DEFAULT_CONFIG,
    SEED,
    ensure_caches,
    git_hash,
    train_resumable_phase,
    write_csv,
    write_json,
)
from experiments.v2_v10_set_plif import build_g0_reference  # noqa: E402
from src.utils.config import load_config, resolve_device  # noqa: E402
from src.v2.data import check_roles, load_v2_session, ms_to_steps, session_roles  # noqa: E402
from src.v2.event_input import (  # noqa: E402
    E_SRAM_32B_PJ,
    estimate_input_energy_45nm,
    stream_event_g0_drive,
)
from src.v2.metrics import r2_columns, r2_neurobench  # noqa: E402
from src.v2.model import V2Model  # noqa: E402
from src.v2.neuromorphic_ops import E_AC_PJ, E_MAC_PJ, estimate_step_ops  # noqa: E402
from src.v2.online_readout_cmp import PerHeadPCABasis, fit_per_head_pca, stream_pca_nlms_320  # noqa: E402
from src.v2.readout_v9 import frozen_traces  # noqa: E402
from src.v2.train import prepare_session, release_graph_memory  # noqa: E402

V9_500N_CKPT = Path("runs/v9_kalman_augB_20261215/part2_train_n500_augB/branch_readout_n500_augB.pt")
V9_500N_PCA = Path("runs/v9_kalman_augB_20261215/pca320/pca_perhead_k64_n500_378118bad4ca.pt")


def make_cfg_l1_lowrank_free(base_cfg: dict[str, Any], *, rec_rank: int = 32) -> dict[str, Any]:
    """Tek katman (L=1, 500N) + Öneri 2 (Low-Rank W_rec) + 50/50 bölmesiz serbest log-tekdüze τ."""
    cfg = make_cfg_500(base_cfg, option_b=True)
    cfg["backbone"]["topology"] = "single_lowrank"
    cfg["backbone"]["rec_rank"] = int(rec_rank)
    cfg["backbone"]["free_tau_band"] = True
    cfg["backbone"]["tau_mem_free_ms"] = [4.0, 300.0]
    cfg["backbone"]["tau_syn_ms"] = [4.0, 60.0]
    cfg["backbone"]["tau_init_mode"] = "log_uniform"
    return cfg


def make_cfg_l2_hier_asym(base_cfg: dict[str, Any], *, n_fast: int = 256, n_slow: int = 128, rec_rank: int = 32) -> dict[str, Any]:
    """İki katman (L=2) + Öneri 1 + Öneri 2: asimetrik 256 hızlı → 128 yavaş (Low-Rank W_rec) + log-tekdüze τ."""
    cfg = copy.deepcopy(base_cfg)
    cfg["augment"] = {**cfg.get("augment", {}), **OPTION_B_AUG_PATCH}
    cfg["backbone"]["mode"] = "plif"
    cfg["backbone"]["topology"] = "hier_2layer"
    cfg["backbone"]["n_fast"] = int(n_fast)
    cfg["backbone"]["n_slow"] = int(n_slow)
    cfg["backbone"]["N"] = int(n_fast + n_slow)
    cfg["backbone"]["rec_rank"] = int(rec_rank)
    cfg["backbone"]["free_tau_band"] = False
    cfg["backbone"]["tau_mem_fast_ms"] = [4.0, 35.0]
    cfg["backbone"]["tau_syn_fast_ms"] = [4.0, 20.0]
    cfg["backbone"]["tau_mem_slow_ms"] = [30.0, 300.0]
    cfg["backbone"]["tau_syn_slow_ms"] = [10.0, 60.0]
    cfg["backbone"]["tau_init_mode"] = "log_uniform"
    return cfg


class DriveStreamRunner:
    """Önceden hesaplanmış giriş akımı `drive [T, N_in]` üzerinden CUDA Graph ile hızlı PLIF akış yürütücüsü."""

    def __init__(self, model: V2Model, device: torch.device, chunk: int = 500) -> None:
        self.model = model
        self.device = device
        self.chunk = int(chunk)
        self.use_graph = device.type == "cuda" and self.chunk > 0
        bb, ro = model.backbone, model.readout
        self.N, self.K, self.D = int(bb.N), int(ro.K), int(ro.w_anchor.shape[1])
        self.drive_dim = int(bb.w_in.out_features)
        self.w_anc = ro.w_anchor.to(device)
        self.b_mean = ro.b_anchor.to(device).mean(0)
        self.g: torch.cuda.CUDAGraph | None = None

        if self.use_graph:
            model.eval()
            model.reset_state(1)
            self.sd = torch.zeros(self.chunk, self.drive_dim, device=device, dtype=torch.float32)
            self.init = [bb.v.clone(), bb.i_syn.clone(), bb.s.clone(), ro.traces.clone()]
            bb.v, bb.i_syn, bb.s, ro.traces = self.init
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self._step(self.sd[0:1])
            torch.cuda.current_stream().wait_stream(side)
            for t in self.init:
                t.zero_()
            bb.v, bb.i_syn, bb.s, ro.traces = self.init
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                ys_l, tr_l, sp_l = [], [], []
                for i in range(self.chunk):
                    yi, ti, si = self._step(self.sd[i: i + 1])
                    ys_l.append(yi)
                    tr_l.append(ti)
                    sp_l.append(si)
                self.ys_c = torch.stack(ys_l, dim=0)
                self.tr_c = torch.stack(tr_l, dim=0)
                self.sp_c = torch.stack(sp_l, dim=0)
            self.final = [bb.v, bb.i_syn, bb.s, ro.traces]

    def _step(self, d_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bb, ro = self.model.backbone, self.model.readout
        s = bb.step_from_drive(d_t)                                          # [1, N]
        ro.traces = ro.kappa * ro.traces + (1.0 - ro.kappa) * s.unsqueeze(0)  # [K, 1, N]
        y = torch.einsum("kbn,kdn->bd", ro.traces, self.w_anc) / self.K + self.b_mean
        return y[0], ro.traces[:, 0, :], s[0]

    @torch.no_grad()
    def run(self, drive_full: torch.Tensor, burn: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """drive_full: [burn + L, drive_dim] (cihazda) → (preds [L, D], traces [L, K, N], neuron_rates [N]) CPU'da."""
        self.model.eval()
        total, d_in = drive_full.shape
        L = total - burn
        preds = torch.empty(L, self.D, dtype=torch.float32)
        traces = torch.empty(L, self.K, self.N, dtype=torch.float32)
        rate_sum = torch.zeros(self.N, dtype=torch.float64)

        if self.use_graph and self.g is not None:
            for t in self.init:
                t.zero_()
            padded = -(-total // self.chunk) * self.chunk
            d_pad = torch.zeros(padded, d_in, device=self.device, dtype=torch.float32)
            d_pad[:total] = drive_full
            for pos in range(0, padded, self.chunk):
                self.sd.copy_(d_pad[pos: pos + self.chunk])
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
                    rate_sum += self.sp_c[lo:hi].double().sum(dim=0).cpu()
            torch.cuda.synchronize()
        else:
            self.model.reset_state(1)
            for t in range(total):
                yi, ti, si = self._step(drive_full[t: t + 1])
                if t >= burn:
                    preds[t - burn] = yi.cpu()
                    traces[t - burn] = ti.cpu()
                    rate_sum += si.double().cpu()
        return preds, traces, (rate_sum / max(1, L)).float()

    def release(self) -> None:
        if self.g is not None:
            torch.cuda.synchronize()
            self.g = None
            release_graph_memory()


def inspect_tau_distribution(model: V2Model) -> dict[str, Any]:
    """Eğitimli modelin öğrendiği τ_mem ve τ_syn dağılımlarını (hızlı/yavaş ayrımı dahil) özetler."""
    bb = model.backbone
    tm = bb.tau_mem().detach().cpu().float()
    ts = bb.tau_syn().detach().cpu().float()
    out: dict[str, Any] = {
        "topology": bb.topology,
        "N": int(bb.N),
        "tau_mem_mean": float(tm.mean()),
        "tau_mem_median": float(tm.median()),
        "tau_mem_q10": float(tm.quantile(0.10)),
        "tau_mem_q25": float(tm.quantile(0.25)),
        "tau_mem_q75": float(tm.quantile(0.75)),
        "tau_mem_q90": float(tm.quantile(0.90)),
        "tau_syn_mean": float(ts.mean()),
        "tau_syn_median": float(ts.median()),
        "frac_tau_mem_lt_40ms": float((tm < 40.0).float().mean()),
        "frac_tau_mem_40_120ms": float(((tm >= 40.0) & (tm < 120.0)).float().mean()),
        "frac_tau_mem_ge_120ms": float((tm >= 120.0).float().mean()),
    }
    if bb.topology == "hier_2layer":
        n1 = int(bb.n_fast)
        out["layer1_fast_tau_mem_median"] = float(tm[:n1].median())
        out["layer1_fast_tau_syn_median"] = float(ts[:n1].median())
        out["layer2_slow_tau_mem_median"] = float(tm[n1:].median())
        out["layer2_slow_tau_syn_median"] = float(ts[n1:].median())
    return out


def compute_full_energy_summary(
    model: V2Model,
    mean_firing_rate: float,
    p_active_in: float,
    *,
    block_steps: int = 25,
    k_max: int = 1,
    overflow_rate: float = 0.0,
) -> dict[str, Any]:
    """Tam ileri yol enerjisi (giriş katmanı + omurga çekirdeği + okuma) — hem işlem-yalnız hem işlem+SRAM."""
    bb, ro = model.backbone, model.readout
    C, N_in = int(bb.C), int(bb.w_in.out_features)
    N, K, D = int(bb.N), int(ro.K), int(ro.w_anchor.shape[1])

    ops = estimate_step_ops(model, mean_firing_rate, adapt_condition="g0")
    in_cmp = estimate_input_energy_45nm(
        C, N_in, p_active_in, block_steps=block_steps, k_max=k_max, overflow_rate=overflow_rate,
    )
    # Omurga (W_in hariç: W_rec + durum + okuma izi + okuma lineer) işlem enerjisi
    non_in_compute_nj = ops.forward_energy_nj - (ops.backbone_input_mac * E_MAC_PJ) * 1e-3
    # Omurga (W_in hariç) ağırlık + durum SRAM erişim tahmini (32-bit float):
    # - W_rec ağırlık okuma: aktif AC/MAC sayısı kadar
    # - Durum okuma/yazma: ~4*N; okuma izi+ağırlık: K*N + K*D*N
    non_in_sram_access = (
        ops.backbone_rec_ac + ops.backbone_rec_mac + 4.0 * N + K * N + K * D * N
    )
    non_in_sram_nj = (non_in_sram_access * E_SRAM_32B_PJ) * 1e-3

    out: dict[str, Any] = {
        "total_params": int(ops.total_params),
        "weight_sram_kb": float(ops.total_params * 4.0 / 1024.0),
        "firing_rate": float(mean_firing_rate),
        "input_p_active": float(p_active_in),
        "non_input_compute_nj": float(non_in_compute_nj),
        "non_input_sram_nj": float(non_in_sram_nj),
        "recurrent_compute_nj": float(ops.recurrent_energy_nj),
        "input_only": in_cmp,
        "full_forward": {},
    }
    for mode_name, in_m in in_cmp.items():
        tot_comp = in_m["compute_nj"] + non_in_compute_nj
        tot_sram = in_m["sram_nj"] + non_in_sram_nj
        tot_all = tot_comp + tot_sram
        out["full_forward"][mode_name] = {
            "compute_nj": float(tot_comp),
            "sram_nj": float(tot_sram),
            "total_nj": float(tot_all),
            "compute_uw_250hz": float(tot_comp * 0.25),
            "total_uw_250hz": float(tot_all * 0.25),
            "extra_sram_kb": float(in_m["extra_sram_bytes"] / 1024.0),
        }
    return out


@torch.no_grad()
def evaluate_model_dense_and_event(
    label: str,
    model: V2Model,
    basis: PerHeadPCABasis,
    cfg: dict[str, Any],
    device: torch.device,
    *,
    k_max_list: tuple[int, ...] = (1,),
    check_factored: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """15 Indy oturumunda hem yoğun G0 hem olay-tabanlı A_{ji}(k)+B_j ile değerlendirir ve eşdeğerliği doğrular."""
    roles = session_roles(cfg, "indy")
    dt = float(cfg["time"]["dt_ms"])
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), dt)
    delay = ms_to_steps(float(cfg["v9"]["readout"]["delay_ms"]), dt)
    enc, ref_g0 = build_g0_reference(cfg, "indy")

    day0_sess = load_v2_session(cfg, roles.day0)
    day0_prep = prepare_session(cfg, day0_sess, torch.device("cpu"))
    y_mu, y_sd = day0_prep.y_mu, day0_prep.y_sd

    eval_plan = [
        (roles.day0, "val", "DAY0"),
        *[(n, "val", "AYAR") for n in roles.tune],
        *[(n, "test", "TEST") for n in roles.test],
        *[(n, "test", "EK") for n in roles.ext],
    ]

    model = model.to(device).eval()
    w_in_w = model.backbone.w_in.weight.detach()
    w_in_b = model.backbone.w_in.bias.detach()
    runner = DriveStreamRunner(model, device, chunk=500)

    rows: list[dict[str, Any]] = []
    max_drive_err_all = 0.0
    max_r2_diff_g0 = 0.0
    max_r2_diff_nlms = 0.0
    max_factored_err = 0.0
    firing_rates_all: list[torch.Tensor] = []
    p_actives: list[float] = []
    obs_max_k = 0
    total_rebuilds = 0
    total_overflows = 0

    try:
        for sess_name, split_name, group in eval_plan:
            sess = load_v2_session(cfg, sess_name)
            sl = sess.split(split_name)
            b_start = max(0, sl.start - burn)
            prefix = sl.start - b_start
            raw_seg = sess.x[b_start:sl.stop]                                # [burn + L, C]
            y_real = sess.y[sl].clone()
            y_std = (y_real - y_mu) / y_sd
            is_scram = sess_name in SCRAMBLED_SESSIONS

            # 1. Yoğun G0 + W_in
            x_g0_dense = block_g0(enc.zscore(raw_seg), cfg, ref_g0).to(device)
            drive_dense = torch.matmul(x_g0_dense, w_in_w.T) + w_in_b
            p_dn, tr_dn, r_dn = runner.run(drive_dense, burn=prefix)
            z_dn = basis.project(tr_dn)
            nlms_dn = stream_pca_nlms_320(
                z_dn, p_dn, y_std, delay_steps=delay, rate=0.01, eps=BASELINE_NLMS_EPS,
                compensate=True, clip_limit=basis.day0_err_q95,
            ).prediction
            r2_dn_g0 = r2_neurobench(p_dn * y_sd + y_mu, y_real)
            rx_dg, ry_dg = r2_columns(p_dn * y_sd + y_mu, y_real)
            r2_dn_nl = r2_neurobench(nlms_dn * y_sd + y_mu, y_real)
            rx_dn, ry_dn = r2_columns(nlms_dn * y_sd + y_mu, y_real)
            del tr_dn, z_dn

            # 2. Olay-tabanlı A_{ji}(k) + B_j (G0 bloklarında yeniden güncellenir)
            drive_ev, ev_stats = stream_event_g0_drive(
                raw_seg, enc, ref_g0, cfg, w_in_w, w_in_b, k_max=k_max_list[0], precompute_A=True,
            )
            drv_err = float((drive_ev - drive_dense).abs().max().item())
            max_drive_err_all = max(max_drive_err_all, drv_err)
            p_actives.append(ev_stats.p_active)
            obs_max_k = max(obs_max_k, ev_stats.max_observed_k)
            total_rebuilds += ev_stats.n_rebuilds
            total_overflows += ev_stats.total_overflow_events

            if check_factored:
                drive_fac, _ = stream_event_g0_drive(
                    raw_seg, enc, ref_g0, cfg, w_in_w, w_in_b, k_max=k_max_list[-1], precompute_A=False,
                )
                max_factored_err = max(max_factored_err, float((drive_fac - drive_dense).abs().max().item()))
                del drive_fac

            p_ev, tr_ev, r_ev = runner.run(drive_ev, burn=prefix)
            firing_rates_all.append(r_ev)
            z_ev = basis.project(tr_ev)
            nlms_ev = stream_pca_nlms_320(
                z_ev, p_ev, y_std, delay_steps=delay, rate=0.01, eps=BASELINE_NLMS_EPS,
                compensate=True, clip_limit=basis.day0_err_q95,
            ).prediction
            r2_ev_g0 = r2_neurobench(p_ev * y_sd + y_mu, y_real)
            r2_ev_nl = r2_neurobench(nlms_ev * y_sd + y_mu, y_real)
            max_r2_diff_g0 = max(max_r2_diff_g0, abs(r2_ev_g0 - r2_dn_g0))
            max_r2_diff_nlms = max(max_r2_diff_nlms, abs(r2_ev_nl - r2_dn_nl))
            del tr_ev, z_ev, x_g0_dense, drive_dense, drive_ev

            f_mean = float(r_ev.mean().item())
            rows.append({
                "model": label, "session": sess_name, "group": group, "scrambled": is_scram,
                "r2_dense_g0": r2_dn_g0, "r2_event_g0": r2_ev_g0, "r2_x_g0": rx_dg, "r2_y_g0": ry_dg,
                "r2_dense_nlms": r2_dn_nl, "r2_event_nlms": r2_ev_nl, "r2_x_nlms": rx_dn, "r2_y_nlms": ry_dn,
                "max_drive_err": drv_err,
                "abs_r2_diff_g0": abs(r2_ev_g0 - r2_dn_g0),
                "abs_r2_diff_nlms": abs(r2_ev_nl - r2_dn_nl),
                "firing_rate": f_mean,
                "input_p_active": ev_stats.p_active,
                "active_ch_per_step": ev_stats.mean_active_channels_per_step,
                "n_rebuilds": ev_stats.n_rebuilds,
            })
            tag_s = " [KOPUK]" if is_scram else ""
            print(
                f"  [{label}] {group:4s} {sess_name}{tag_s} | g0={r2_dn_g0:+.4f} nlms={r2_dn_nl:+.4f} "
                f"| Δdrive={drv_err:.1e} ΔR2={abs(r2_ev_nl - r2_dn_nl):.1e} | act_ch={ev_stats.mean_active_channels_per_step:.2f}/96 f={f_mean:.4f}",
                flush=True,
            )
    finally:
        runner.release()

    mean_neuron_rates = torch.stack(firing_rates_all).mean(dim=0)
    mean_f = float(mean_neuron_rates.mean().item())
    h = int(model.backbone.half)
    mean_p_act = sum(p_actives) / max(1, len(p_actives))

    def _agg(col: str) -> dict[str, float]:
        d0 = sum(r[col] for r in rows if r["group"] == "DAY0")
        ay = [r[col] for r in rows if r["group"] == "AYAR"]
        cl = [r[col] for r in rows if r["group"] in ("TEST", "EK") and not r["scrambled"]]
        sc = [r[col] for r in rows if r["group"] in ("TEST", "EK") and r["scrambled"]]
        al = [r[col] for r in rows if r["group"] in ("TEST", "EK")]
        return {
            "day0": float(d0),
            "ayar_mean": float(sum(ay) / len(ay)),
            "ayar_worst": float(min(ay)),
            "clean_te_mean": float(sum(cl) / len(cl)),
            "clean_te_worst": float(min(cl)),
            "scrambled_te_mean": float(sum(sc) / len(sc)),
            "all_te_mean": float(sum(al) / len(al)),
        }

    energy_by_k = {
        f"k_max_{km}": compute_full_energy_summary(model, mean_f, mean_p_act, block_steps=25, k_max=km)
        for km in k_max_list
    }
    summary = {
        "model": label,
        "topology": model.backbone.topology,
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "w_in_params": int(model.backbone.w_in.weight.numel() + model.backbone.w_in.bias.numel()),
        "mean_firing_rate": mean_f,
        "rate_fast_half": float(mean_neuron_rates[:h].mean().item()),
        "rate_slow_half": float(mean_neuron_rates[h:].mean().item()),
        "tau_stats": inspect_tau_distribution(model),
        "event_equivalence": {
            "max_drive_abs_err": max_drive_err_all,
            "max_factored_drive_abs_err": max_factored_err if check_factored else None,
            "max_r2_diff_g0": max_r2_diff_g0,
            "max_r2_diff_nlms": max_r2_diff_nlms,
            "mean_input_p_active": mean_p_act,
            "mean_active_channels_per_step": mean_p_act * float(model.backbone.C),
            "max_observed_k": obs_max_k,
            "total_g0_rebuilds_15sess": total_rebuilds,
            "total_overflow_events": total_overflows,
        },
        "scores": {
            "dense_g0": _agg("r2_dense_g0"),
            "event_g0": _agg("r2_event_g0"),
            "dense_nlms": _agg("r2_dense_nlms"),
            "event_nlms": _agg("r2_event_nlms"),
        },
        "energy": energy_by_k,
    }
    return rows, summary


@torch.no_grad()
def fit_or_load_pca320_for_model(
    cfg: dict[str, Any],
    model: V2Model,
    out_path: Path,
    device: torch.device,
) -> PerHeadPCABasis:
    if out_path.is_file():
        return PerHeadPCABasis.load(out_path, device="cpu")
    roles = session_roles(cfg, "indy")
    day0 = load_v2_session(cfg, roles.day0)
    pr0 = prepare_session(cfg, day0, device)
    tr = day0.split("train")
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), float(cfg["time"]["dt_ms"]))
    traces, v0_preds, idx = frozen_traces(
        model.to(device).eval(), pr0.x, tr.start, tr.stop, n_streams=16, burnin=burn, every=PCA_TRACE_EVERY,
    )
    basis = fit_per_head_pca(
        traces.cpu(), v0_preds.cpu(), pr0.y[idx].cpu(), k_per_head=K_PER_HEAD, error_quantile=0.95,
        meta={"topology": model.backbone.topology, "N": int(model.backbone.N)},
    )
    basis.save(out_path)
    del traces, v0_preds, pr0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return basis


def run_part1_event(base_cfg: dict[str, Any], out_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n" + "=" * 88)
    print("BÖLÜM 1: Hazır V9-500N Üzerinde Olay-Tabanlı G0 (A_{ji}(k) + B_j) Eşdeğerlik, R² & Enerji Testi")
    print("=" * 88, flush=True)
    cfg = make_cfg_500(base_cfg, option_b=True)
    roles = session_roles(cfg, "indy")
    day0 = load_v2_session(cfg, roles.day0)
    sd = torch.load(V9_500N_CKPT, map_location="cpu", weights_only=False)["model"]
    model = V2Model(cfg, day0.D_in, 2).to(device).eval()
    model.load_state_dict(sd)
    basis = PerHeadPCABasis.load(V9_500N_PCA, device="cpu")

    rows, summary = evaluate_model_dense_and_event(
        "v9_500n_dense_baseline", model, basis, cfg, device,
        k_max_list=(1, 4), check_factored=True,
    )
    p1_dir = out_dir / "part1_event_v9_500n"
    p1_dir.mkdir(parents=True, exist_ok=True)
    write_csv(p1_dir / "results.csv", rows)
    write_json(p1_dir / "summary.json", summary)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def train_and_eval_topology(
    label: str,
    cfg: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    exp_dir = out_dir / label
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    roles = session_roles(cfg, "indy")
    ensure_caches(cfg, [*roles.pre, roles.day0, *roles.tune, *roles.test, *roles.ext])
    day0 = load_v2_session(cfg, roles.day0)
    prep_d0 = prepare_session(cfg, day0, device)
    md = cfg["multiday"]

    print("\n" + "=" * 88)
    print(f"TOPOLOJİ EĞİTİMİ: {label} (topology={cfg['backbone']['topology']}, N={cfg['backbone']['N']})")
    print("=" * 88, flush=True)

    pre_path = exp_dir / f"common_pretrain_{label}.pt"
    if pre_path.is_file():
        common = torch.load(pre_path, map_location="cpu", weights_only=False)
        print(f"[reusing] {pre_path}", flush=True)
    else:
        past = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0) for n in roles.pre]
        common = train_resumable_phase(
            f"common_pretrain_{label}", cfg, [*past, prep_d0], int(md["epochs"]), exp_dir, device,
            input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed, mode="full",
        )
        del past
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ro_res = train_resumable_phase(
        f"branch_readout_{label}", cfg, prep_d0, int(md["finetune_epochs"]), exp_dir, device,
        input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed,
        starting_state=common["model"], mode="readout", lr_override=float(md["finetune_lr"]),
    )

    model = V2Model(cfg, day0.D_in, day0.y.shape[1]).to(device).eval()
    model.load_state_dict(ro_res["model"])
    if not bool(model.readout.anchored.item()):
        model.readout.save_anchor()

    basis = fit_or_load_pca320_for_model(cfg, model, exp_dir / "pca320_day0.pt", device)
    rows, summary = evaluate_model_dense_and_event(
        label, model, basis, cfg, device, k_max_list=(1, 4), check_factored=True,
    )
    summary["pretrain_report"] = common.get("report", {})
    summary["readout_report"] = ro_res.get("report", {})
    write_csv(exp_dir / "results.csv", rows)
    write_json(exp_dir / "summary.json", summary)

    del model, prep_d0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("part1_event", "part2_topologies", "all"), default="all", nargs="?")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/v10_event_topology_study"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/v10_event_topology_study"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.perf_counter()
    base_cfg = load_config(args.config)
    check_roles(base_cfg)
    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    combined: dict[str, Any] = {"git_hash": git_hash(), "seed": args.seed, "models": {}}

    if args.stage in ("part1_event", "all"):
        combined["models"]["v9_500n_dense_baseline"] = run_part1_event(base_cfg, args.out_dir, device)

    if args.stage in ("part2_topologies", "all"):
        cfg_l1 = make_cfg_l1_lowrank_free(base_cfg, rec_rank=32)
        combined["models"]["l1_lowrank_free_500n"] = train_and_eval_topology(
            "l1_lowrank_free_500n", cfg_l1, args.out_dir, device, seed=args.seed,
        )
        cfg_l2 = make_cfg_l2_hier_asym(base_cfg, n_fast=256, n_slow=128, rec_rank=32)
        combined["models"]["l2_hier_256_128_lr32"] = train_and_eval_topology(
            "l2_hier_256_128_lr32", cfg_l2, args.out_dir, device, seed=args.seed,
        )

    combined["wall_seconds"] = time.perf_counter() - t0
    write_json(args.out_dir / "combined_summary.json", combined)
    write_json(args.results_dir / "combined_summary.json", combined)

    print("\n" + "=" * 96)
    print(f"ÖZET KARŞILAŞTIRMA (Indy, seed={args.seed}, toplam süre={combined['wall_seconds']/60:.1f} dk)")
    print("=" * 96)
    hdr = f"{'Model':<24s} | {'Param':>7s} | {'AYAR':>6s} | {'Temiz n=6':>9s} | {'Tüm n=8':>7s} | {'Yoğun µW':>8s} | {'Ev-A(k=1) µW':>12s} | {'Ev-W µW':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for name, s in combined["models"].items():
        sc = s["scores"]["event_nlms"]
        en = s["energy"]["k_max_1"]["full_forward"]
        print(
            f"{name:<24s} | {s['total_params']:7,d} | {sc['ayar_mean']:6.4f} | "
            f"{sc['clean_te_mean']:9.4f} | {sc['all_te_mean']:7.4f} | "
            f"{en['dense']['total_uw_250hz']:8.1f} | {en['event_precomputed_A']['total_uw_250hz']:12.1f} | "
            f"{en['event_factored_W']['total_uw_250hz']:7.1f}"
        )


if __name__ == "__main__":
    main()
