"""Adil Indy (C=96, seed=100) Karşılaştırma Paketi — Yeni Önerilen Spike (Olay-Tabanlı G0 + Serbest Log-τ) vs Tüm Rakipler.

Kapsam (yalnız Indy, tüm modeller yakınsayana kadar + teknik yanlılıklar giderilmiş):
  1. stage_spike      : Yeni önerilen Spike-500N-FreeTau (L=1 yoğun W_rec + serbest log-tekdüze τ + Olay-Tabanlı G0)
                        + boyut-eşlenikli Spike-64N-FreeTau (~10,9k param, ABACUS N=64 eşleniği)
                        + Spike V10.3 Seçenek A (Spike-500N-FreeTau + V10.2 Set-PLIF nedensel kapı)
  2. stage_taugru_optA: Set-tau_gru (N=272, 7B/96-slot) + hazır V9 tau_gru ile aynı nedensel kapı (tau_gru Seçenek A)
  3. stage_ut_causal  : Unified Tokenizer (düzeltilmiş: %100 nedensel Conv2D + adım-bazlı norm + 8-oturum val seçimi + tam bütçe)
  4. stage_spint_fair : Resmî SPINT (Transformer LR=1e-4 + 3-ep doğrusal ısınma; 15 ep tanı → yakınsarsa tam bütçe)
  5. stage_apst_full  : Resmî APST (tam bütçe max 55+40 patience=20 + düzeltilmiş çevrimiçi profil: güncel aktivite + aynı OLS + ayrı AYAR NLMS kilidi)
  6. stage_abacus_500n: ABACUS / tinyRSNN N=500 (~300k param, Spike-500N boyut eşleniği, tam bütçe)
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
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_axis_reinforce import BASELINE_NLMS_EPS  # noqa: E402
from experiments.v2_crossday_candidates import delayed_nlms  # noqa: E402
from experiments.v2_event_and_topology_study import (  # noqa: E402
    DriveStreamRunner,
    compute_full_energy_summary,
    evaluate_model_dense_and_event,
    fit_or_load_pca320_for_model,
    inspect_tau_distribution,
)
from experiments.v2_indy_short_official import (  # noqa: E402
    AUTHOR_STRIDE,
    author_bins,
    banks,
    block_g0,
    hold_to_spike_grid,
    prepared_sources,
    project_author,
    trace_views,
)
from experiments.v2_v9_kalman_aug_study import (  # noqa: E402
    K_PER_HEAD,
    OPTION_B_AUG_PATCH,
    SCRAMBLED_SESSIONS,
    make_cfg_500,
)
from experiments.v2_v9_quick_decision import TAU_GRU_MATCHED_N, make_cfg as make_cfg_qd  # noqa: E402
from experiments.v2_v9_study import (  # noqa: E402
    DEFAULT_CONFIG,
    SEED,
    ensure_caches,
    git_hash,
    train_resumable_phase,
    write_csv,
    write_json,
)
from experiments.v2_v10_optionA_and_apst import (  # noqa: E402
    APST_UPSTREAM,
    V10_CKPT,
    V10_PCA,
    causal_gate_mask,
)
from experiments.v2_v10_paket1_rivals import (  # noqa: E402
    NLMS_RATES,
    TinyRSNN,
    UT_UPSTREAM,
    _TinyRSNNStep,
    _import_official_ut,
    _summarize_model,
    estimate_tinyrsnn_energy,
)
from experiments.v2_v10_set_plif import (  # noqa: E402
    CoreStreamRunner,
    build_causal_slot_stream,
    build_g0_reference,
    fit_set_pca320,
    stream_pca_nlms_320_damped,
    train_set_phase,
)
from src.utils.config import load_config, resolve_device  # noqa: E402
from src.utils.seeding import set_seed  # noqa: E402
from src.v2.augment import AugSpec, augment_windows  # noqa: E402
from src.v2.data import check_roles, gather_windows, load_v2_session, ms_to_steps, session_roles  # noqa: E402
from src.v2.event_input import stream_event_g0_drive  # noqa: E402
from src.v2.indy_author_models import AuthorAPST, AuthorSPINT, source_context  # noqa: E402
from src.v2.metrics import r2_columns, r2_neurobench  # noqa: E402
from src.v2.model import V2Model  # noqa: E402
from src.v2.neuromorphic_ops import estimate_step_ops  # noqa: E402
from src.v2.online_readout_cmp import PerHeadPCABasis, fit_per_head_pca, stream_pca_nlms_320  # noqa: E402
from src.v2.readout_v9 import frozen_traces  # noqa: E402
from src.v2.set_adapter import ProfileSpec, SetV2Model, compute_channel_profile  # noqa: E402
from src.v2.train import pool, pool_z0, prepare_session  # noqa: E402

TAU_GRU_V9_CKPT = Path("runs/v9_quick_decision_20261216/exp2_indy_tau_gru_vs_plif/branch_readout_taugru272_augB.pt")
TAU_GRU_V9_PCA_DIR = Path("runs/v9_quick_decision_20261216/exp2_indy_tau_gru_vs_plif/pca")


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _make_cfg_plif_freetau(base_cfg: dict[str, Any], n_neurons: int) -> dict[str, Any]:
    """L=1 yoğun W_rec (ikili AC koruyan) + 50/50 bölmesiz serbest log-tekdüze τ."""
    cfg = copy.deepcopy(base_cfg)
    cfg["augment"] = {**cfg.get("augment", {}), **OPTION_B_AUG_PATCH}
    cfg["backbone"]["mode"] = "plif"
    cfg["backbone"]["topology"] = "dense"
    cfg["backbone"]["N"] = int(n_neurons)
    cfg["backbone"]["free_tau_band"] = True
    cfg["backbone"]["tau_mem_free_ms"] = [4.0, 300.0]
    cfg["backbone"]["tau_syn_ms"] = [4.0, 60.0]
    cfg["backbone"]["tau_init_mode"] = "log_uniform"
    return cfg


def _eval_plan_indy(cfg: dict[str, Any]) -> list[tuple[str, str, str]]:
    roles = session_roles(cfg, "indy")
    return [
        (roles.day0, "val", "DAY0"),
        *[(n, "val", "AYAR") for n in roles.tune],
        *[(n, "test", "TEST") for n in roles.test],
        *[(n, "test", "EK") for n in roles.ext],
    ]


def _agg_from_rows(rows: list[dict[str, Any]], cond: str, r2_col: str = "r2") -> dict[str, float]:
    sub = [r for r in rows if r["condition"] == cond]
    d0 = sum(r[r2_col] for r in sub if r["group"] == "DAY0")
    ay = [r[r2_col] for r in sub if r["group"] == "AYAR"]
    cl = [r[r2_col] for r in sub if r["group"] in ("TEST", "EK") and not r["scrambled"]]
    sc = [r[r2_col] for r in sub if r["group"] in ("TEST", "EK") and r["scrambled"]]
    al = [r[r2_col] for r in sub if r["group"] in ("TEST", "EK")]
    return {
        "day0": float(d0),
        "ayar_mean": float(sum(ay) / len(ay)),
        "ayar_worst": float(min(ay)),
        "clean_te_mean": float(sum(cl) / len(cl)),
        "clean_te_worst": float(min(cl)),
        "scrambled_te_mean": float(sum(sc) / len(sc)),
        "all_te_mean": float(sum(al) / len(al)),
    }


# ======================================================================================================================
# AŞAMA 1: Yeni Önerilen Spike-500N-FreeTau + Spike-64N-FreeTau (ABACUS eşleniği) + Spike V10.3 Seçenek A
# ======================================================================================================================
def run_stage_spike(base_cfg: dict[str, Any], out_dir: Path, device: torch.device, seed: int) -> dict[str, Any]:
    out = out_dir / "stage_spike"
    out.mkdir(parents=True, exist_ok=True)
    roles = session_roles(base_cfg, "indy")
    ensure_caches(base_cfg, [*roles.pre, roles.day0, *roles.tune, *roles.test, *roles.ext])
    results: dict[str, Any] = {}

    for label, n_neurons in (("spike_500n_freetau", 500), ("spike_64n_freetau", 64)):
        exp_dir = out / label
        exp_dir.mkdir(parents=True, exist_ok=True)
        cfg = _make_cfg_plif_freetau(base_cfg, n_neurons)
        (exp_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        day0 = load_v2_session(cfg, roles.day0)
        prep_d0 = prepare_session(cfg, day0, device)
        md = cfg["multiday"]

        print(f"\n=== [Stage 1] {label} (N={n_neurons}, serbest log-τ, yoğun AC W_rec) ===", flush=True)
        pre_path = exp_dir / f"common_pretrain_{label}.pt"
        if pre_path.is_file():
            common = torch.load(pre_path, map_location="cpu", weights_only=False)
            print(f"[reusing] {pre_path}", flush=True)
        else:
            past = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0) for n in roles.pre]
            common = train_resumable_phase(
                f"common_pretrain_{label}", cfg, [*past, prep_d0], int(md["epochs"]), exp_dir, device,
                input_dim=day0.D_in, out_dim=2, seed=seed, mode="full",
            )
            del past
            _cleanup_cuda()

        ro_res = train_resumable_phase(
            f"branch_readout_{label}", cfg, prep_d0, int(md["finetune_epochs"]), exp_dir, device,
            input_dim=day0.D_in, out_dim=2, seed=seed,
            starting_state=common["model"], mode="readout", lr_override=float(md["finetune_lr"]),
        )
        model = V2Model(cfg, day0.D_in, 2).to(device).eval()
        model.load_state_dict(ro_res["model"])
        if not bool(model.readout.anchored.item()):
            model.readout.save_anchor()

        basis = fit_or_load_pca320_for_model(cfg, model, exp_dir / "pca320_day0.pt", device)
        rows, summ = evaluate_model_dense_and_event(
            label, model, basis, cfg, device, k_max_list=(1, 4), check_factored=True,
        )
        summ["pretrain_report"] = common.get("report", {})
        summ["readout_report"] = ro_res.get("report", {})
        # +NLMS toplam enerjiyi de ekle (şeffaflık)
        ops_nlms = estimate_step_ops(model, summ["mean_firing_rate"], adapt_condition="pca_nlms", pca_k_per_head=K_PER_HEAD)
        summ["nlms_adapt_compute_uw_250hz"] = float((ops_nlms.total_energy_nj - ops_nlms.forward_energy_nj) * 0.25)
        write_csv(exp_dir / "results.csv", rows)
        write_json(exp_dir / "summary.json", summ)
        results[label] = summ
        del model, prep_d0
        _cleanup_cuda()

    # Spike V10.3 Seçenek A: Yeni Spike-500N-FreeTau (Olay-Tabanlı G0) + V10.2 Set-PLIF (Nedensel Kapı)
    print("\n=== [Stage 1b] Spike V10.3 Seçenek A (Spike-500N-FreeTau Olay-Tabanlı G0 + V10.2 Set-PLIF) ===", flush=True)
    cfg_500 = _make_cfg_plif_freetau(base_cfg, 500)
    cfg_v10 = make_cfg_500(base_cfg, option_b=True)
    dt = float(cfg_500["time"]["dt_ms"])
    burn = ms_to_steps(float(cfg_500["v9"]["burnin_ms"]), dt)
    delay = ms_to_steps(float(cfg_500["v9"]["readout"]["delay_ms"]), dt)
    prof_spec = ProfileSpec(profile_dim=7, block_bins=25, lag_bins=25, ridge=40.0, profile_scale=4.0)

    enc, ref_g0 = build_g0_reference(cfg_500, "indy")
    day0_sess = load_v2_session(cfg_500, roles.day0)
    day0_prep = prepare_session(cfg_500, day0_sess, torch.device("cpu"))
    tr0 = day0_sess.split("train")
    p_day0_7d = compute_channel_profile(day0_prep.x[tr0], day0_prep.y[tr0], prof_spec)
    y_mu, y_sd = day0_prep.y_mu, day0_prep.y_sd

    sp_ckpt = out / "spike_500n_freetau" / "branch_readout_spike_500n_freetau.pt"
    sp_sd = torch.load(sp_ckpt, map_location="cpu", weights_only=False)["model"]
    sp_model = V2Model(cfg_500, day0_sess.D_in, 2).to(device).eval()
    sp_model.load_state_dict(sp_sd)
    if not bool(sp_model.readout.anchored.item()):
        sp_model.readout.save_anchor()
    sp_basis = PerHeadPCABasis.load(out / "spike_500n_freetau" / "pca320_day0.pt", device="cpu")
    sp_runner = DriveStreamRunner(sp_model, device, chunk=500)

    v10_sd = torch.load(V10_CKPT, map_location="cpu", weights_only=False)["model"]
    v10_model = SetV2Model(cfg_v10, out_dim=2, profile_dim=7, adapter_hidden=32, n_slots=96).to(device).eval()
    v10_model.load_state_dict(v10_sd)
    v10_basis = PerHeadPCABasis.load(V10_PCA, device="cpu")
    v10_runner = CoreStreamRunner(v10_model, device, chunk=500)

    opt_rows: list[dict[str, Any]] = []
    try:
        for sess_name, split_name, group in _eval_plan_indy(cfg_500):
            sess = load_v2_session(cfg_500, sess_name)
            sl = sess.split(split_name)
            b_start = max(0, sl.start - burn)
            prefix = sl.start - b_start
            raw_seg = sess.x[b_start:sl.stop]
            x_g0_cpu = block_g0(enc.zscore(raw_seg), cfg_500, ref_g0)
            y_real = sess.y[sl].clone()
            y_std = (y_real - y_mu) / y_sd
            is_scram = sess_name in SCRAMBLED_SESSIONS

            # Ana hat: Spike-500N-FreeTau (Olay-Tabanlı G0 A_{ji}(k)+B_j)
            drv_ev, _ = stream_event_g0_drive(
                raw_seg, enc, ref_g0, cfg_500,
                sp_model.backbone.w_in.weight.detach(), sp_model.backbone.w_in.bias.detach(),
                k_max=1, precompute_A=True,
            )
            p_sp, tr_sp, _ = sp_runner.run(drv_ev, burn=prefix)
            nlms_sp = stream_pca_nlms_320(
                sp_basis.project(tr_sp), p_sp, y_std, delay_steps=delay, rate=0.01,
                eps=BASELINE_NLMS_EPS, compensate=True, clip_limit=sp_basis.day0_err_q95,
            ).prediction
            del drv_ev, tr_sp

            # Kurtarma hattı: V10.2 Set-PLIF
            u_v10, meta_v10 = build_causal_slot_stream(
                v10_model, x_g0_cpu.to(device), y_std, p_day0_7d,
                burn=prefix, delay_steps=delay, prof_spec=prof_spec,
                update_mode="direct", update_every_steps=2500, window_steps=30000, prior_blocks=100.0,
            )
            p_v10, tr_v10, _ = v10_runner.run(u_v10, burn=prefix)
            nlms_v10 = stream_pca_nlms_320_damped(
                v10_basis.project(tr_v10), p_v10, y_std, delay_steps=delay, rate=0.01,
                eps=BASELINE_NLMS_EPS, clip_limit=v10_basis.day0_err_q95,
                shift_events=meta_v10["shift_events"], shift_thresh=0.25, damp_k=3.0,
            )
            del u_v10, tr_v10

            gate_v10, gmeta = causal_gate_mask(
                x_g0_cpu[prefix:], y_std, p_day0_7d,
                delay_steps=delay, prof_spec=prof_spec,
                update_every_steps=2500, window_steps=30000, cos_thresh=0.22, min_blocks=80,
            )
            opt_g0 = torch.where(gate_v10[:, None], p_v10, p_sp)
            opt_nlms = torch.where(gate_v10[:, None], nlms_v10, nlms_sp)
            for cname, pr in (("optA_v10_3_g0", opt_g0), ("optA_v10_3_nlms", opt_nlms)):
                rp = pr * y_sd + y_mu
                r2 = r2_neurobench(rp, y_real)
                rx, ry = r2_columns(rp, y_real)
                opt_rows.append({
                    "session": sess_name, "group": group, "scrambled": is_scram,
                    "condition": cname, "r2": r2, "r2_x": rx, "r2_y": ry,
                    "v10_gate_frac": gmeta["v10_frac"], "gate_last_cos": gmeta["last_cos"],
                })
            print(
                f"  [V10.3 OptA] {group:4s} {sess_name} (v10%={gmeta['v10_frac']*100:3.0f}%) | "
                f"g0={opt_rows[-2]['r2']:+.4f} nlms={opt_rows[-1]['r2']:+.4f}",
                flush=True,
            )
    finally:
        sp_runner.release()
        v10_runner.release()

    opt_dir = out / "spike_v10_3_optionA"
    opt_dir.mkdir(parents=True, exist_ok=True)
    opt_summ = {
        "model": "spike_v10_3_optionA",
        "active_params": "304,510 – 312,205",
        "total_storage_params": 304510 + 312205,
        "g0": _agg_from_rows(opt_rows, "optA_v10_3_g0"),
        "nlms": _agg_from_rows(opt_rows, "optA_v10_3_nlms"),
    }
    write_csv(opt_dir / "results.csv", opt_rows)
    write_json(opt_dir / "summary.json", opt_summ)
    results["spike_v10_3_optionA"] = opt_summ
    del sp_model, v10_model
    _cleanup_cuda()
    return results


# ======================================================================================================================
# AŞAMA 2: tau_gru (N=272) + Set-Adaptör + Nedensel Kapı (tau_gru Seçenek A)
# ======================================================================================================================
def _find_taugru_v9_pca() -> Path:
    pts = sorted(TAU_GRU_V9_PCA_DIR.glob("pca_k64_indy_tau_gru_n272_*.pt"))
    if not pts:
        raise FileNotFoundError(f"tau_gru PCA bulunamadı: {TAU_GRU_V9_PCA_DIR}")
    return pts[-1]


def run_stage_taugru_optA(base_cfg: dict[str, Any], out_dir: Path, device: torch.device, seed: int) -> dict[str, Any]:
    exp_dir = out_dir / "stage_taugru_optA"
    exp_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_cfg_qd(base_cfg, n=TAU_GRU_MATCHED_N, mode="tau_gru", option_b=True)
    (exp_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    roles = session_roles(cfg, "indy")
    ensure_caches(cfg, [*roles.pre, roles.day0, *roles.tune, *roles.test, *roles.ext])
    prof_spec = ProfileSpec(profile_dim=7, block_bins=25, lag_bins=25, ridge=40.0, profile_scale=4.0)
    dt = float(cfg["time"]["dt_ms"])
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), dt)
    delay = ms_to_steps(float(cfg["v9"]["readout"]["delay_ms"]), dt)

    day0_sess = load_v2_session(cfg, roles.day0)
    day0_prep = prepare_session(cfg, day0_sess, device)
    pre_preps = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0_sess) for n in roles.pre]
    sources = [*pre_preps, day0_prep]
    source_profiles = [compute_channel_profile(pr.x[pr.session.split("train")], pr.y[pr.session.split("train")], prof_spec) for pr in sources]
    p_day0 = source_profiles[-1]

    print(f"\n=== [Stage 2] Set-tau_gru (N={TAU_GRU_MATCHED_N}, 7B/96-slot) + tau_gru Seçenek A ===", flush=True)
    set_seed(seed)
    set_gru = SetV2Model(cfg, out_dim=2, profile_dim=7, adapter_hidden=32, n_slots=96, mode="tau_gru").to(device)
    pre_res = train_set_phase(
        "set_pretrain", set_gru, sources, source_profiles, cfg,
        epochs=55, seed=seed, mode="full", out_dir=exp_dir,
        rotate=True, profile_noise=0.05, unit_drop_p=0.30, unit_drop_frac=0.20,
    )
    ro_res = train_set_phase(
        "set_readout", set_gru, [day0_prep], [p_day0], cfg,
        epochs=40, seed=seed + 1000, mode="readout", out_dir=exp_dir,
        rotate=False, profile_noise=0.0, unit_drop_p=0.0, unit_drop_frac=0.0,
        lr_override=float(cfg["multiday"]["finetune_lr"]),
    )
    set_basis = fit_set_pca320(cfg, set_gru, day0_prep, p_day0, exp_dir / "pca320_day0.pt")
    del pre_preps, sources
    _cleanup_cuda()

    # Hazır V9 tau_gru yükle
    v9_sd = torch.load(TAU_GRU_V9_CKPT, map_location="cpu", weights_only=False)["model"]
    v9_gru = V2Model(cfg, day0_sess.D_in, 2, mode="tau_gru").to(device).eval()
    v9_gru.load_state_dict(v9_sd)
    v9_basis = PerHeadPCABasis.load(_find_taugru_v9_pca(), device="cpu")

    enc, ref_g0 = build_g0_reference(cfg, "indy")
    y_mu, y_sd = day0_prep.y_mu.cpu(), day0_prep.y_sd.cpu()
    p_day0_cpu = p_day0.cpu()
    set_runner = CoreStreamRunner(set_gru.eval(), device, chunk=500)

    rows: list[dict[str, Any]] = []
    try:
        for sess_name, split_name, group in _eval_plan_indy(cfg):
            sess = load_v2_session(cfg, sess_name)
            sl = sess.split(split_name)
            b_start = max(0, sl.start - burn)
            prefix = sl.start - b_start
            x_g0_cpu = block_g0(enc.zscore(sess.x[b_start:sl.stop]), cfg, ref_g0)
            x_g0_dev = x_g0_cpu.to(device)
            y_real = sess.y[sl].clone()
            y_std = (y_real - y_mu) / y_sd
            is_scram = sess_name in SCRAMBLED_SESSIONS

            # V9 tau_gru
            r_v9, p_v9, _ = frozen_traces(v9_gru, x_g0_dev, prefix, len(x_g0_cpu), 1, prefix)
            r_v9, p_v9 = r_v9.cpu(), p_v9.cpu()
            nlms_v9 = stream_pca_nlms_320(
                v9_basis.project(r_v9), p_v9, y_std, delay_steps=delay, rate=0.01,
                eps=BASELINE_NLMS_EPS, compensate=True, clip_limit=v9_basis.day0_err_q95,
            ).prediction
            del r_v9

            # Set-tau_gru
            u_s, meta_s = build_causal_slot_stream(
                set_gru, x_g0_dev, y_std, p_day0_cpu,
                burn=prefix, delay_steps=delay, prof_spec=prof_spec,
                update_mode="direct", update_every_steps=2500, window_steps=30000, prior_blocks=100.0,
            )
            p_set, tr_set, _ = set_runner.run(u_s, burn=prefix)
            nlms_set = stream_pca_nlms_320_damped(
                set_basis.project(tr_set), p_set, y_std, delay_steps=delay, rate=0.01,
                eps=BASELINE_NLMS_EPS, clip_limit=set_basis.day0_err_q95,
                shift_events=meta_s["shift_events"], shift_thresh=0.25, damp_k=3.0,
            )
            del u_s, tr_set

            gate_v10, gmeta = causal_gate_mask(
                x_g0_cpu[prefix:], y_std, p_day0_cpu,
                delay_steps=delay, prof_spec=prof_spec,
                update_every_steps=2500, window_steps=30000, cos_thresh=0.22, min_blocks=80,
            )
            opt_g0 = torch.where(gate_v10[:, None], p_set, p_v9)
            opt_nlms = torch.where(gate_v10[:, None], nlms_set, nlms_v9)

            for cname, pr in (
                ("taugru_v9_g0", p_v9), ("taugru_v9_nlms", nlms_v9),
                ("set_taugru_g0", p_set), ("set_taugru_nlms", nlms_set),
                ("taugru_optA_g0", opt_g0), ("taugru_optA_nlms", opt_nlms),
            ):
                rp = pr * y_sd + y_mu
                r2 = r2_neurobench(rp, y_real)
                rx, ry = r2_columns(rp, y_real)
                rows.append({
                    "session": sess_name, "group": group, "scrambled": is_scram,
                    "condition": cname, "r2": r2, "r2_x": rx, "r2_y": ry,
                    "v10_gate_frac": gmeta["v10_frac"],
                })
            print(
                f"  [tau_gru OptA] {group:4s} {sess_name} (set%={gmeta['v10_frac']*100:3.0f}%) | "
                f"V9:{rows[-5]['r2']:+.3f} Set:{rows[-3]['r2']:+.3f} OptA:{rows[-1]['r2']:+.3f}",
                flush=True,
            )
    finally:
        set_runner.release()

    summ = {
        "model": "tau_gru_optionA",
        "v9_params": int(sum(p.numel() for p in v9_gru.parameters())),
        "set_params": int(sum(p.numel() for p in set_gru.parameters())),
        "total_storage_params": int(sum(p.numel() for p in v9_gru.parameters()) + sum(p.numel() for p in set_gru.parameters())),
        "pretrain_report": pre_res.get("report", {}),
        "readout_report": ro_res.get("report", {}),
        "taugru_v9_nlms": _agg_from_rows(rows, "taugru_v9_nlms"),
        "set_taugru_nlms": _agg_from_rows(rows, "set_taugru_nlms"),
        "taugru_optA_g0": _agg_from_rows(rows, "taugru_optA_g0"),
        "taugru_optA_nlms": _agg_from_rows(rows, "taugru_optA_nlms"),
    }
    write_csv(exp_dir / "results.csv", rows)
    write_json(exp_dir / "summary.json", summ)
    del v9_gru, set_gru, day0_prep
    _cleanup_cuda()
    return summ


# ======================================================================================================================
# AŞAMA 3: Düzeltilmiş Unified Tokenizer (%100 Nedensel Conv2D + Adım-Bazlı Norm + 8-Oturum Val Seçimi + Tam Bütçe)
# ======================================================================================================================
class CausalTimeConv2d(nn.Module):
    """Zaman ekseninde (W = dim 3) yalnız sola dolduran (%100 nedensel), kanal ekseninde simetrik Conv2d sarmalayıcı."""

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        kh, kw = conv.kernel_size
        ph, _ = conv.padding
        self.pad = (kw - 1, 0, ph, ph)                                       # (left_t, right_t=0, top_h, bot_h)
        self.conv = nn.Conv2d(
            conv.in_channels, conv.out_channels, conv.kernel_size,
            stride=conv.stride, padding=0, dilation=conv.dilation,
            groups=conv.groups, bias=(conv.bias is not None),
        )
        with torch.no_grad():
            self.conv.weight.copy_(conv.weight)
            if conv.bias is not None and self.conv.bias is not None:
                self.conv.bias.copy_(conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, self.pad))


class CausalStepGroupNorm(nn.Module):
    """[B, C, H, T] tensörünü zaman adımları arası karıştırmadan (her t bağımsız!) (C, H) üzerinde normalize eder."""

    def __init__(self, gn: nn.GroupNorm) -> None:
        super().__init__()
        self.num_groups = gn.num_groups
        self.num_channels = gn.num_channels
        self.eps = gn.eps
        self.affine = gn.affine
        if self.affine:
            self.weight = nn.Parameter(gn.weight.detach().clone())
            self.bias = nn.Parameter(gn.bias.detach().clone())
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, H, T] -> [B*T, C, H] -> GroupNorm -> [B, C, H, T] (sıfır zaman sızıntısı!)
        B, C, H, T = x.shape
        xt = x.permute(0, 3, 1, 2).reshape(B * T, C, H)
        yt = F.group_norm(xt, self.num_groups, self.weight, self.bias, self.eps)
        return yt.reshape(B, T, C, H).permute(0, 2, 3, 1)


class CausalTimeAttnBlock(nn.Module):
    """UT'deki AttnBlock'un [B, C, H, T] üzerinde yalnız t_key <= t_query gören %100 nedensel sürümü."""

    def __init__(self, attn: nn.Module) -> None:
        super().__init__()
        self.norm = copy.deepcopy(attn.norm)
        self.qkv = copy.deepcopy(attn.qkv)
        self.proj_out = copy.deepcopy(attn.proj_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        b, c, h, w = x.shape
        # [B, H*W, C]; her token'ın zaman indeksi t = idx % W
        xf = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        xf = self.norm(xf)
        qkv = self.qkv(xf).reshape(b, h * w, 3, c).permute(2, 0, 1, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.bmm(q, k.transpose(-2, -1)) * (c ** -0.5)
        t_idx = torch.arange(w, device=x.device).repeat(h)                   # [H*W]
        future = t_idx.unsqueeze(0) > t_idx.unsqueeze(1)                     # [H*W, H*W]: key_t > query_t
        scores = scores.masked_fill(future.unsqueeze(0), float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = self.proj_out(torch.bmm(weights, v))
        return residual + out.reshape(b, h, w, c).permute(0, 3, 1, 2)


def _patch_module_causal_2d(module: nn.Module) -> None:
    """Tüm Conv2d (k_t > 1), GroupNorm ve AttnBlock katmanlarını yerinde %100 zamansal-nedensel karşılıklarıyla değiştirir."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d) and child.kernel_size[1] > 1:
            setattr(module, name, CausalTimeConv2d(child))
        elif isinstance(child, nn.GroupNorm):
            setattr(module, name, CausalStepGroupNorm(child))
        elif child.__class__.__name__ == "AttnBlock":
            setattr(module, name, CausalTimeAttnBlock(child))
        else:
            _patch_module_causal_2d(child)


class CausalOfficialUTDecoder(nn.Module):
    """%100 Nedensel Resmî Unified Tokenizer (Causal NeuralVAE + Causal 2-Katmanlı GRU): eğitim ve test tam uyumlu."""

    def __init__(self, out_dim: int = 2, latent_dim: int = 16, gru_hidden: int = 128) -> None:
        super().__init__()
        NeuralVAE = _import_official_ut()
        self.ut = NeuralVAE(
            proj_config={
                "unified_n": 64, "base_channel": 32, "kernel_size": 3,
                "num_blocks": 2, "dropout": 0.1, "use_attention": False,
            },
            encoder_config={
                "ch": 32, "ch_mult": (1, 2, 2), "num_res_blocks": (1, 1, 1),
                "attn_resolutions": [], "dropout": 0.1, "resamp_with_conv": True,
                "in_channels": 32, "resolution": 64, "z_channels": latent_dim, "double_z": False,
            },
            reconstructor_config={
                "base_channel": 32, "out_channels": 1, "num_blocks": 1,
                "dropout": 0.0, "use_attention": False,
            },
        )
        # Encoder + Projector %100 nedensel yapılır (eğitim = test!)
        _patch_module_causal_2d(self.ut.projector)
        _patch_module_causal_2d(self.ut.encoder)
        self.gru = nn.GRU(latent_dim, gru_hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.readout = nn.Linear(gru_hidden, out_dim)
        self.gru_hidden = int(gru_hidden)

    def verify_strict_causality(self, device: torch.device) -> None:
        """Gelecek adımların değiştirilmesinin geçmiş çıktıya etkisinin 0,0 olduğunu doğrular."""
        self.eval()
        with torch.no_grad():
            x1 = torch.randn(1, 96, 30, device=device)
            x2 = x1.clone()
            x2[:, :, 15:] = torch.randn_like(x2[:, :, 15:]) * 5.0
            m1, _ = self.ut.encode(x1)
            m2, _ = self.ut.encode(x2)
            diff = float((m1[:, :15] - m2[:, :15]).abs().max().item())
            if diff > 1e-5:
                raise RuntimeError(f"Causal UT gelecek sızıntısı tespit edildi: diff={diff}")

    def forward_train(self, x_20ms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_cnt = x_20ms.transpose(1, 2)                                       # [B, C, T_20]
        recon, mean, log_var, z = self.ut(x_cnt)
        h, _ = self.gru(z)
        return self.readout(h), recon, mean, log_var, h

    @torch.inference_mode()
    def stream_causal(self, x_4ms_full: torch.Tensor, prefix: int, device: torch.device, chunk_20: int = 128, overlap: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
        """Tek geçişli tam nedensel akış (eğitimle birebir aynı; Conv2D alıcı alanı ~14 bin < overlap=32)."""
        self.eval()
        bins_20 = author_bins(x_4ms_full.to(device)[None])[0]                 # [T_20, C]
        T_20 = bins_20.shape[0]
        x_cnt = bins_20.transpose(0, 1).unsqueeze(0)                         # [1, C, T_20]

        latents = torch.empty(1, T_20, 16, device=device, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for start in range(0, T_20, chunk_20):
                end = min(T_20, start + chunk_20)
                left = max(0, start - overlap)
                mean_c, _ = self.ut.encode(x_cnt[:, :, left:end].contiguous())
                latents[:, start:end] = mean_c[:, start - left:].float()
        # cuDNN RNN >65k adım sınırını aşmamak için durumu kesintisiz taşıyarak parçalı GRU
        h_chunks: list[torch.Tensor] = []
        hx: torch.Tensor | None = None
        for start in range(0, T_20, 8192):
            end = min(T_20, start + 8192)
            hc, hx = self.gru(latents[:, start:end].contiguous(), hx)
            h_chunks.append(hc)
        h_all = torch.cat(h_chunks, dim=1)                                   # [1, T_20, 128]
        p_20 = self.readout(h_all).float()

        pred_4 = hold_to_spike_grid(p_20, len(x_4ms_full))[0, prefix:].cpu()
        return pred_4, h_all[0].cpu()


def run_stage_ut_causal(base_cfg: dict[str, Any], out_dir: Path, device: torch.device, seed: int) -> dict[str, Any]:
    t_start = time.perf_counter()
    exp_dir = out_dir / "stage_ut_causal"
    exp_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_cfg_500(base_cfg, option_b=True)
    roles = session_roles(cfg, "indy")
    ensure_caches(cfg, [*roles.pre, roles.day0, *roles.tune, *roles.test, *roles.ext])

    day0 = load_v2_session(cfg, roles.day0)
    day0_prep = prepare_session(cfg, day0, device)
    pre_preps = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0) for n in roles.pre]
    sources = [*pre_preps, day0_prep]

    set_seed(seed)
    model = CausalOfficialUTDecoder(out_dim=2, latent_dim=16, gru_hidden=128).to(device)
    model.verify_strict_causality(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_infer = sum(p.numel() for k, p in model.named_parameters()
                  if not (k.startswith("ut.decoder.") or k.startswith("ut.reconstructor.") or k.startswith("ut.proj_from_z.")))
    print(f"\n=== [Stage 3] Düzeltilmiş Nedensel Unified Tokenizer (infer={n_infer:,}, train={n_total:,}) ===", flush=True)

    L = ms_to_steps(float(cfg["windows"]["length_ms"]), float(cfg["time"]["dt_ms"]))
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
        patience = int(cfg["train"]["patience"])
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
                xb_20 = author_bins(xb)
                yb_20 = yb[:, AUTHOR_STRIDE - 1::AUTHOR_STRIDE]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pred, recon, mean, log_var, _ = model.forward_train(xb_20)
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
                    # TÜM kaynak oturumların (8 oturum) val ortalamasıyla seçim (Spike/APST ile birebir adil!)
                    vals = []
                    for pr in ps_list:
                        sl = pr.session.split("val")
                        b_s = max(0, sl.start - burn)
                        pv, _ = model.stream_causal(pr.x[b_s:sl.stop], sl.start - b_s, device)
                        vals.append(r2_neurobench(pv * pr.y_sd.cpu() + pr.y_mu.cpu(), pr.session.y[sl]))
                    v_r2 = sum(vals) / len(vals)
                    if v_r2 > best_val:
                        best_val, best_ep = v_r2, ep + 1
                        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    print(f"  CausalUT {name} ep={ep+1}/{epochs} loss={loss_sum/max(1,n_bat):.4f} val_r2={v_r2:.4f} ({ep_s:.1f}s)", flush=True)
                    if best_ep > 0 and (ep + 1 - best_ep) >= patience:
                        print(f"  [early stop] CausalUT {name} ep={ep+1}, best={best_ep} ({best_val:.4f})", flush=True)
                        break
                else:
                    print(f"  CausalUT {name} ep={ep+1}/{epochs} loss={loss_sum/max(1,n_bat):.4f} ({ep_s:.1f}s)", flush=True)
        assert best_sd is not None
        model.load_state_dict(best_sd)
        payload = {"model": best_sd, "best_val": best_val, "best_epoch": best_ep, "epochs_run": ep + 1, "wall_sec": time.perf_counter() - t_ph}
        torch.save(payload, ckpt_path)
        return payload

    pre_r = _fit_phase("pretrain", exp_dir / "pretrain.pt", sources, epochs=55, lr=1e-3, freeze_ut=False)
    ro_r = _fit_phase("readout", exp_dir / "readout.pt", [day0_prep], epochs=40, lr=1e-3, freeze_ut=True)

    taus = cfg["readout"]["taus_ms"]
    dt = float(cfg["time"]["dt_ms"])
    delay = ms_to_steps(float(cfg["v9"]["readout"]["delay_ms"]), dt)
    tr0 = day0.split("train")
    p_cal, h_cal = model.stream_causal(day0_prep.x[tr0], prefix=0, device=device)
    ticks_cal = np.arange(0, len(p_cal), 16)
    tr_cal = trace_views(h_cal, ticks_cal, taus, dt)
    basis = fit_per_head_pca(tr_cal, p_cal[::16], day0_prep.y[tr0].cpu()[::16], k_per_head=K_PER_HEAD, error_quantile=0.95)
    basis.save(exp_dir / "pca320_day0.pt")
    del pre_preps, sources, tr_cal, h_cal
    _cleanup_cuda()

    enc, ref_g0 = build_g0_reference(cfg, "indy")
    y_mu, y_sd = day0_prep.y_mu.cpu(), day0_prep.y_sd.cpu()
    ayar_grid_scores: list[list[float]] = []
    locked_rate: float | None = None
    rows: list[dict[str, Any]] = []

    for sess_name, split_name, group in _eval_plan_indy(cfg):
        if group in ("TEST", "EK") and locked_rate is None:
            means = np.asarray(ayar_grid_scores).mean(axis=0)
            locked_rate = float(NLMS_RATES[int(means.argmax())])
            print(f"  [CausalUT AYAR kilitli NLMS] rate={locked_rate} (grid={[round(float(m),4) for m in means]})", flush=True)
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
        sel_idx = grid.index(0.01) if (group == "AYAR" and 0.01 in grid) else 0
        if group == "AYAR":
            ayar_grid_scores.append(grid_r2)
        pred_nl = adapted[sel_idx] * y_sd + y_mu
        rx_n, ry_n = r2_columns(pred_nl, y_real)
        rows.append({"model": "causal_ut", "session": sess_name, "group": group, "scrambled": is_scram,
                     "condition": "g0", "r2": r2_frz, "r2_x": rx_f, "r2_y": ry_f})
        rows.append({"model": "causal_ut", "session": sess_name, "group": group, "scrambled": is_scram,
                     "condition": "nlms", "r2": grid_r2[sel_idx], "r2_x": rx_n, "r2_y": ry_n,
                     "ayar_grid": grid_r2 if group == "AYAR" else None})
        print(f"  CausalUT {group:4s} {sess_name} | g0={r2_frz:+.4f} nlms={grid_r2[sel_idx]:+.4f}", flush=True)

    assert locked_rate is not None
    sel_i = list(NLMS_RATES).index(locked_rate)
    for r in rows:
        if r["group"] == "AYAR" and r["condition"] == "nlms" and r.get("ayar_grid") is not None:
            r["r2"] = float(r["ayar_grid"][sel_i])
        r.pop("ayar_grid", None)

    summary = _summarize_model(
        "causal_ut", rows, n_infer, None, None, time.perf_counter() - t_start,
        extra={
            "train_params": n_total, "locked_nlms_rate": locked_rate,
            "pretrain_epochs_run": pre_r.get("epochs_run"), "pretrain_best_epoch": pre_r.get("best_epoch"),
            "readout_epochs_run": ro_r.get("epochs_run"), "readout_best_epoch": ro_r.get("best_epoch"),
        },
    )
    write_csv(exp_dir / "results.csv", rows)
    write_json(exp_dir / "summary.json", summary)
    del model, day0_prep
    _cleanup_cuda()
    return summary


# ======================================================================================================================
# AŞAMA 4 & 5: Resmî APST (Tam Bütçe + Düzeltilmiş Online Profil) ve Resmî SPINT (Transformer LR + Warmup)
# ======================================================================================================================
def _fit_author_epoch_fair(cfg: dict, model: nn.Module, optimizer: torch.optim.Optimizer, prepared: tuple,
                           context_bank: tuple, gen: torch.Generator, device: torch.device,
                           microbatch: int, use_bf16: bool = True) -> float:
    x, y, starts, ends, zero, window = prepared
    size = int(cfg["train"]["batch"])
    aug = AugSpec.from_config(cfg)
    order = starts[torch.randperm(len(starts), generator=gen)]
    losses = torch.zeros((), device=device)
    n_bat = len(order) // size
    for start in range(0, n_bat * size, size):
        indices = order[start: start + size]
        source = torch.searchsorted(ends, indices, right=True).to(device)
        xb = gather_windows(x, indices, window).to(device)
        xb = author_bins(augment_windows(xb, zero[source], aug, gen))
        yb = gather_windows(y, indices, window).to(device)
        optimizer.zero_grad(set_to_none=True)
        batch_mse = torch.zeros((), device=device)
        for left in range(0, size, microbatch):
            take = slice(left, min(left + microbatch, size))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["grad_clip"]))
        optimizer.step()
        losses += rmse
    return float(losses) / max(1, n_bat)


@torch.inference_mode()
def _author_preds(model: nn.Module, x: torch.Tensor, context_bank: tuple, bank_id: int,
                  *, need_features: bool = False, eval_chunk: int = 256, use_bf16: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
    model.eval()
    device = next(model.parameters()).device
    bins = author_bins(x.to(device)[None])
    pred, features = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
        ctx = model.encode_context(*(v[bank_id: bank_id + 1] for v in context_bank))
        for start in range(0, bins.shape[1], eval_chunk):
            end = min(start + eval_chunk, bins.shape[1])
            begin = max(0, start - 49)
            p, h = model(bins[:, begin:end], ctx)
            pred.append(p[0, start - begin:].float().cpu())
            if need_features:
                features.append(h[0, start - begin:].float().cpu())
    p_out = hold_to_spike_grid(torch.cat(pred)[None], len(x))[0]
    h_out = torch.cat(features) if need_features else None
    return p_out, h_out


def _score_author_val(cfg: dict, model: nn.Module, sources: list, context_bank: tuple, use_bf16: bool = True) -> float:
    burn = ms_to_steps(cfg["v9"]["burnin_ms"], cfg["time"]["dt_ms"])
    scores = []
    for bid, p in enumerate(sources):
        sl = p.session.split("val")
        b = max(0, sl.start - burn)
        pred, _ = _author_preds(model, p.x[b:sl.stop], context_bank, bid, use_bf16=use_bf16)
        scores.append(r2_neurobench(pred[sl.start - b:] * p.y_sd + p.y_mu, p.session.y[sl]))
    return float(np.mean(scores))


def _train_author_full(
    arch: str,
    cfg: dict[str, Any],
    exp_dir: Path,
    device: torch.device,
    *,
    seed: int,
    pretrain_epochs: int = 55,
    readout_epochs: int = 40,
    lr_pre: float = 1e-3,
    lr_ro: float = 1e-3,
    warmup_epochs: int = 2,
    microbatch: int = 16,
    use_bf16: bool = True,
    abort_if_val_below_at_ep15: float | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    sources = prepared_sources(cfg, torch.device("cpu"))
    window = ms_to_steps(cfg["windows"]["length_ms"], cfg["time"]["dt_ms"])
    context_bank = banks(sources, device)
    set_seed(seed)
    model: nn.Module = (AuthorAPST(APST_UPSTREAM, seed) if arch == "apst" else AuthorSPINT(APST_UPSTREAM)).to(device)
    meta: dict[str, Any] = {"converged": True, "phases": {}}
    patience = int(cfg["train"]["patience"])

    for phase, epochs, lr in (("pretrain", pretrain_epochs, lr_pre), ("readout", readout_epochs, lr_ro)):
        ckpt_path = exp_dir / f"{phase}.pt"
        if ckpt_path.is_file():
            print(f"[reusing] {ckpt_path}", flush=True)
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            meta["phases"][phase] = {k: saved.get(k) for k in ("best_score", "best_epoch", "epochs_run", "aborted")}
            if saved.get("aborted"):
                meta["converged"] = False
                return model, meta
            model.load_state_dict(saved["best"])
            continue

        active = sources if phase == "pretrain" else sources[-1:]
        phase_bank = context_bank if phase == "pretrain" else tuple(v[-1:] for v in context_bank)
        if phase == "readout":
            model.requires_grad_(False)
            model.readout.requires_grad_(True)
        x, y, starts = pool(active)
        ends, zero = pool_z0(active)
        prepared = x, y, starts, ends, zero.to(device), window

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        w_ep = warmup_epochs if phase == "pretrain" else 0

        def _lr_lambda(ep_idx: int) -> float:
            if w_ep > 0 and ep_idx < w_ep:
                return float(ep_idx + 1) / float(w_ep)
            prog = float(ep_idx - w_ep) / max(1.0, float(epochs - w_ep))
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        gen = torch.Generator().manual_seed(seed + (1000 if phase == "readout" else 0))

        resume_path = exp_dir / f"{phase}_resume.pt"
        logs, best, best_score, best_ep = [], {}, -float("inf"), 0
        if resume_path.is_file():
            sv = torch.load(resume_path, map_location="cpu", weights_only=False)
            model.load_state_dict(sv["last"])
            opt.load_state_dict(sv["optimizer"])
            sched.load_state_dict(sv["schedule"])
            gen.set_state(sv["generator"])
            logs, best, best_score, best_ep = sv["logs"], sv["best"], sv["best_score"], sv.get("best_epoch", 0)

        aborted = False
        for ep in range(len(logs), epochs):
            t0 = time.perf_counter()
            model.train()
            loss = _fit_author_epoch_fair(cfg, model, opt, prepared, phase_bank, gen, device, microbatch, use_bf16=use_bf16)
            sched.step()
            rep: dict[str, Any] = {"epoch": ep + 1, "loss": loss, "lr": opt.param_groups[0]["lr"], "sec": time.perf_counter() - t0}
            if (ep + 1) % 5 == 0 or ep + 1 == epochs:
                sc = _score_author_val(cfg, model, active, phase_bank, use_bf16=use_bf16)
                rep["val_r2"] = sc
                if sc > best_score:
                    best_score, best_ep = sc, ep + 1
                    best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            logs.append(rep)
            tmp = resume_path.with_suffix(".tmp")
            torch.save({"last": model.state_dict(), "optimizer": opt.state_dict(), "schedule": sched.state_dict(),
                        "generator": gen.get_state(), "logs": logs, "best": best, "best_score": best_score,
                        "best_epoch": best_ep}, tmp)
            tmp.replace(resume_path)
            print(f"  {arch.upper()} {phase} {rep}", flush=True)

            if phase == "pretrain" and abort_if_val_below_at_ep15 is not None and (ep + 1) >= 15 and best_score < abort_if_val_below_at_ep15:
                print(f"  [ABORT: yakınsamama] {arch} ep={ep+1} best_val={best_score:.4f} < {abort_if_val_below_at_ep15}", flush=True)
                aborted = True
                break
            if best_ep > 0 and (ep + 1 - best_ep) >= patience:
                print(f"  [early stop] {arch} {phase} ep={ep+1}, best={best_ep} ({best_score:.4f})", flush=True)
                break

        payload = {"best": best, "logs": logs, "best_score": best_score, "best_epoch": best_ep,
                   "epochs_run": len(logs), "aborted": aborted}
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(ckpt_path)
        meta["phases"][phase] = {k: payload[k] for k in ("best_score", "best_epoch", "epochs_run", "aborted")}
        del prepared, x, y
        _cleanup_cuda()
        if aborted:
            meta["converged"] = False
            return model, meta
        model.load_state_dict(best)

    return model, meta


def _apst_causal_context_from_window(
    x_4ms_win: torch.Tensor,
    y_real_win: torch.Tensor,
    day0_act: torch.Tensor,
    day0_prof_norm: torch.Tensor,
    prof_mean: torch.Tensor,
    prof_std: torch.Tensor,
    *,
    prior_steps: int = 2500,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Düzeltilmiş APST çevrimiçi bağlamı: HEM aktivite pencereleri (33×100×C) HEM 4B profil güncel akıştan güncellenir!

    Önceki koddaki `day0_act` donuk kalma ve ridge/ölçek uyumsuzluğu hatasını giderir.
    """
    dev = day0_act.device
    # 1. Güncel aktivite destek pencereleri (eğitimdeki `source_context` ile aynı: 33 × 500 adım = 33 × 100×20ms)
    span, count = 500, 33
    if len(x_4ms_win) >= span:
        starts = torch.linspace(0, len(x_4ms_win) - span, count).long()
        act_curr = author_bins(x_4ms_win[starts[:, None] + torch.arange(span)].to(dev))   # [33, 100, C]
    else:
        act_curr = day0_act

    # 2. Güncel 4B yön profili (eğitimdeki `source_context` ile aynı blok/OLS formülü + ufak ridge kararlılığı)
    n_blk = len(x_4ms_win) // 25
    if n_blk < 6:
        return act_curr, day0_prof_norm
    xb = x_4ms_win[: n_blk * 25].float().reshape(n_blk, 25, x_4ms_win.shape[1]).mean(dim=1)
    yb = y_real_win[: n_blk * 25].float().reshape(n_blk, 25, 2).mean(dim=1)
    speed = yb.norm(dim=1)
    moving = speed >= speed.quantile(0.5).clamp_min(1e-5)
    if int(moving.sum().item()) < 6:
        moving = torch.ones_like(speed, dtype=torch.bool)
    direction = yb[moving] / speed[moving, None].clamp_min(1e-5)
    design = F.pad(direction, (1, 0), value=1.0)
    lhs = design.T @ design + 1e-2 * torch.eye(3, dtype=torch.float32)
    rhs = design.T @ xb[moving]
    sol = torch.linalg.solve(lhs, rhs)
    raw_p = torch.stack((sol[1], sol[2], torch.hypot(sol[1], sol[2]), sol[0]), dim=-1).to(dev)
    norm_p = ((raw_p - prof_mean) / prof_std).clamp(-5.0, 5.0)
    conf = float(len(x_4ms_win)) / float(len(x_4ms_win) + prior_steps)
    prof_curr = (1.0 - conf) * day0_prof_norm + conf * norm_p
    return act_curr, prof_curr


@torch.inference_mode()
def _run_apst_stream_fixed(
    apst: AuthorAPST,
    x_g0_full_cpu: torch.Tensor,
    y_real_eval_cpu: torch.Tensor,
    day0_act: torch.Tensor,
    day0_prof_norm: torch.Tensor,
    prof_mean: torch.Tensor,
    prof_std: torch.Tensor,
    *,
    prefix: int,
    delay_steps: int,
    device: torch.device,
    online_profile: bool,
    update_every_steps: int = 2500,
    window_steps: int = 30000,
    prior_steps: int = 2500,
    eval_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    apst.eval()
    bins_20 = author_bins(x_g0_full_cpu.to(device)[None])
    T_20 = bins_20.shape[1]
    context_bins = 50

    if not online_profile:
        ctx = apst.encode_context(day0_act[None], day0_prof_norm[None])
        preds, hids = [], []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for start in range(0, T_20, eval_chunk):
                stop = min(T_20, start + eval_chunk)
                left = max(0, start - context_bins + 1)
                p_c, h_c = apst(bins_20[:, left:stop], ctx)
                keep = stop - start
                preds.append(p_c[:, -keep:].float())
                hids.append(h_c[:, -keep:].float())
        return hold_to_spike_grid(torch.cat(preds, dim=1), len(x_g0_full_cpu))[0, prefix:].cpu(), torch.cat(hids, dim=1)[0].cpu()

    x_eval_cpu = x_g0_full_cpu[prefix:]
    step_20 = max(1, update_every_steps // AUTHOR_STRIDE)
    prefix_20 = prefix // AUTHOR_STRIDE
    preds_20 = torch.empty(1, T_20, 2, device=device, dtype=torch.float32)
    hids_20 = torch.empty(1, T_20, 256, device=device, dtype=torch.float32)
    ctx = apst.encode_context(day0_act[None], day0_prof_norm[None])

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for start in range(0, prefix_20, eval_chunk):
            stop = min(prefix_20, start + eval_chunk)
            left = max(0, start - context_bins + 1)
            p_c, h_c = apst(bins_20[:, left:stop], ctx)
            keep = stop - start
            preds_20[:, start:stop] = p_c[:, -keep:].float()
            hids_20[:, start:stop] = h_c[:, -keep:].float()

        for b_pos in range(prefix_20, T_20, step_20):
            b_end = min(T_20, b_pos + step_20)
            eval_step_4ms = max(0, (b_pos - prefix_20) * AUTHOR_STRIDE)
            avail_end = eval_step_4ms - delay_steps
            if avail_end >= 500:
                win_start = max(0, avail_end - window_steps)
                act_c, prof_c = _apst_causal_context_from_window(
                    x_eval_cpu[win_start:avail_end], y_real_eval_cpu[win_start:avail_end],
                    day0_act, day0_prof_norm, prof_mean, prof_std, prior_steps=prior_steps,
                )
                ctx = apst.encode_context(act_c[None], prof_c[None])
            for start in range(b_pos, b_end, eval_chunk):
                stop = min(b_end, start + eval_chunk)
                left = max(0, start - context_bins + 1)
                p_c, h_c = apst(bins_20[:, left:stop], ctx)
                keep = stop - start
                preds_20[:, start:stop] = p_c[:, -keep:].float()
                hids_20[:, start:stop] = h_c[:, -keep:].float()

    return hold_to_spike_grid(preds_20, len(x_g0_full_cpu))[0, prefix:].cpu(), hids_20[0].cpu()


def run_stage_apst_full(base_cfg: dict[str, Any], out_dir: Path, device: torch.device, seed: int) -> dict[str, Any]:
    t_all = time.perf_counter()
    exp_dir = out_dir / "stage_apst_full"
    exp_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_cfg_500(base_cfg, option_b=True)
    print("\n=== [Stage 5] Resmî APST (Tam Bütçe max 55+40 patience=20 + Düzeltilmiş Çevrimiçi Profil) ===", flush=True)

    apst_model, train_meta = _train_author_full(
        "apst", cfg, exp_dir, device, seed=seed,
        pretrain_epochs=55, readout_epochs=40, lr_pre=1e-3, lr_ro=1e-3, warmup_epochs=2, microbatch=16,
    )
    assert isinstance(apst_model, AuthorAPST)
    apst_model.eval()

    # Kaynak profil bankası
    src_cpu = prepared_sources(cfg, torch.device("cpu"))
    raw_cal = [source_context(p.x[p.session.split("train")], p.session.y[p.session.split("train")]) for p in src_cpu]
    raw_acts = torch.stack([a for a, _ in raw_cal]).to(device)
    raw_profs = torch.stack([pr for _, pr in raw_cal]).to(device)
    joined = raw_profs.flatten(0, 1)
    apst_p_mean = joined.mean(dim=0)
    apst_p_std = joined.std(dim=0).clamp_min(1e-5)
    day0_act = raw_acts[-1]
    day0_prof = (raw_profs[-1] - apst_p_mean) / apst_p_std
    day0_prep = src_cpu[-1]
    y_mu, y_sd = day0_prep.y_mu, day0_prep.y_sd
    del src_cpu, raw_cal

    # Day-0 train 320-PCA
    taus = cfg["readout"]["taus_ms"]
    dt = float(cfg["time"]["dt_ms"])
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), dt)
    delay = ms_to_steps(float(cfg["v9"]["readout"]["delay_ms"]), dt)
    pca_path = exp_dir / "pca320_day0.pt"
    if pca_path.is_file():
        basis = PerHeadPCABasis.load(pca_path, device="cpu")
    else:
        tr0 = day0_prep.session.split("train")
        p_cal, h_cal = _run_apst_stream_fixed(
            apst_model, day0_prep.x[tr0], day0_prep.session.y[tr0],
            day0_act, day0_prof, apst_p_mean, apst_p_std,
            prefix=0, delay_steps=delay, device=device, online_profile=False,
        )
        tr_cal = trace_views(h_cal, np.arange(0, len(p_cal), 16), taus, dt)
        basis = fit_per_head_pca(tr_cal, p_cal[::16], day0_prep.y[tr0][::16], k_per_head=K_PER_HEAD, error_quantile=0.95)
        basis.save(pca_path)
        del tr_cal, h_cal
        _cleanup_cuda()

    enc, ref_g0 = build_g0_reference(cfg, "indy")
    ayar_grids: dict[str, list[list[float]]] = {"day0": [], "online": []}
    locked_rates: dict[str, float] = {}
    rows: list[dict[str, Any]] = []

    for sess_name, split_name, group in _eval_plan_indy(cfg):
        if group in ("TEST", "EK") and not locked_rates:
            for mode in ("day0", "online"):
                means = np.asarray(ayar_grids[mode]).mean(axis=0)
                locked_rates[mode] = float(NLMS_RATES[int(means.argmax())])
            print(f"  [APST AYAR kilitli NLMS] {locked_rates}", flush=True)
        sess = load_v2_session(cfg, sess_name)
        sl = sess.split(split_name)
        b_s = max(0, sl.start - burn)
        prefix = sl.start - b_s
        x_g0 = block_g0(enc.zscore(sess.x[b_s:sl.stop]), cfg, ref_g0)
        y_real = sess.y[sl].clone()
        y_std = (y_real - y_mu) / y_sd
        is_scram = sess_name in SCRAMBLED_SESSIONS
        ticks = np.arange(prefix, len(x_g0))

        for mode, is_onl in (("day0", False), ("online", True)):
            p_frz, h_20 = _run_apst_stream_fixed(
                apst_model, x_g0, y_real, day0_act, day0_prof, apst_p_mean, apst_p_std,
                prefix=prefix, delay_steps=delay, device=device, online_profile=is_onl,
            )
            zeta = project_author(h_20, ticks, taus, dt, basis)
            r2_f = r2_neurobench(p_frz * y_sd + y_mu, y_real)
            rx_f, ry_f = r2_columns(p_frz * y_sd + y_mu, y_real)

            grid = list(NLMS_RATES) if group == "AYAR" else [locked_rates.get(mode, 0.005)]
            adapted = delayed_nlms(p_frz, zeta, y_std, delay, grid, basis.day0_err_q95, add_bias=False)
            grid_r2 = [r2_neurobench(q * y_sd + y_mu, y_real) for q in adapted]
            if group == "AYAR":
                ayar_grids[mode].append(grid_r2)
            sel_idx = grid.index(0.005) if (group == "AYAR" and 0.005 in grid) else 0
            rx_n, ry_n = r2_columns(adapted[sel_idx] * y_sd + y_mu, y_real)
            rows.append({"session": sess_name, "group": group, "scrambled": is_scram,
                         "condition": f"apst_{mode}_g0", "r2": r2_f, "r2_x": rx_f, "r2_y": ry_f})
            rows.append({"session": sess_name, "group": group, "scrambled": is_scram,
                         "condition": f"apst_{mode}_nlms", "r2": grid_r2[sel_idx], "r2_x": rx_n, "r2_y": ry_n,
                         "ayar_grid": grid_r2 if group == "AYAR" else None, "mode_key": mode})
        print(
            f"  APST {group:4s} {sess_name} | d0={rows[-4]['r2']:+.3f}/{rows[-3]['r2']:+.3f} "
            f"onl_fix={rows[-2]['r2']:+.3f}/{rows[-1]['r2']:+.3f}",
            flush=True,
        )

    for r in rows:
        mk = r.pop("mode_key", None)
        ag = r.pop("ayar_grid", None)
        if r["group"] == "AYAR" and mk is not None and ag is not None:
            r["r2"] = float(ag[list(NLMS_RATES).index(locked_rates[mk])])

    summ = {
        "model": "apst_full",
        "params": int(sum(p.numel() for p in apst_model.parameters())),
        "train_meta": train_meta,
        "locked_nlms_rates": locked_rates,
        "wall_seconds": time.perf_counter() - t_all,
        "apst_day0_g0": _agg_from_rows(rows, "apst_day0_g0"),
        "apst_day0_nlms": _agg_from_rows(rows, "apst_day0_nlms"),
        "apst_online_g0": _agg_from_rows(rows, "apst_online_g0"),
        "apst_online_nlms": _agg_from_rows(rows, "apst_online_nlms"),
    }
    write_csv(exp_dir / "results.csv", rows)
    write_json(exp_dir / "summary.json", summ)
    del apst_model
    _cleanup_cuda()
    return summ


def run_stage_spint_fair(base_cfg: dict[str, Any], out_dir: Path, device: torch.device, seed: int) -> dict[str, Any]:
    t_all = time.perf_counter()
    exp_dir = out_dir / "stage_spint_fair"
    exp_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_cfg_500(base_cfg, option_b=True)
    print("\n=== [Stage 4] Resmî SPINT (Transformer LR=1e-4 + 3-ep Isınma + BF16; 15-ep Yakınsama Kontrolü) ===", flush=True)

    spint_model, train_meta = _train_author_full(
        "spint", cfg, exp_dir, device, seed=seed,
        pretrain_epochs=55, readout_epochs=40, lr_pre=1e-4, lr_ro=3e-4, warmup_epochs=3,
        microbatch=8, use_bf16=True, abort_if_val_below_at_ep15=0.10,
    )
    n_params = int(sum(p.numel() for p in spint_model.parameters()))
    if not train_meta["converged"]:
        summ = {
            "model": "spint_fair", "params": n_params, "converged": False,
            "train_meta": train_meta, "wall_seconds": time.perf_counter() - t_all,
            "note": "Transformer LR=1e-4 + 3-ep doğrusal ısınma + FP32 ile de 15 epoch sonunda val R² < 0.10 (yakınsamadı).",
        }
        write_json(exp_dir / "summary.json", summ)
        del spint_model
        _cleanup_cuda()
        return summ

    # Yakınsadıysa tam 15-oturum değerlendirmesi
    src_cpu = prepared_sources(cfg, torch.device("cpu"))
    context_bank = banks(src_cpu, device)
    day0_prep = src_cpu[-1]
    y_mu, y_sd = day0_prep.y_mu, day0_prep.y_sd
    sid = len(src_cpu) - 1
    taus = cfg["readout"]["taus_ms"]
    dt = float(cfg["time"]["dt_ms"])
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), dt)
    delay = ms_to_steps(float(cfg["v9"]["readout"]["delay_ms"]), dt)

    tr0 = day0_prep.session.split("train")
    p_cal, h_cal = _author_preds(spint_model, day0_prep.x[tr0], context_bank, sid, need_features=True, use_bf16=True)
    assert h_cal is not None
    tr_cal = trace_views(h_cal, np.arange(0, len(p_cal), 16), taus, dt)
    basis = fit_per_head_pca(tr_cal, p_cal[::16], day0_prep.y[tr0][::16], k_per_head=K_PER_HEAD, error_quantile=0.95)
    basis.save(exp_dir / "pca320_day0.pt")
    del tr_cal, h_cal, src_cpu
    _cleanup_cuda()

    enc, ref_g0 = build_g0_reference(cfg, "indy")
    ayar_grid_scores: list[list[float]] = []
    locked_rate: float | None = None
    rows: list[dict[str, Any]] = []
    for sess_name, split_name, group in _eval_plan_indy(cfg):
        if group in ("TEST", "EK") and locked_rate is None:
            means = np.asarray(ayar_grid_scores).mean(axis=0)
            locked_rate = float(NLMS_RATES[int(means.argmax())])
        sess = load_v2_session(cfg, sess_name)
        sl = sess.split(split_name)
        b_s = max(0, sl.start - burn)
        prefix = sl.start - b_s
        x_g0 = block_g0(enc.zscore(sess.x[b_s:sl.stop]), cfg, ref_g0)
        y_real = sess.y[sl].clone()
        y_std = (y_real - y_mu) / y_sd
        is_scram = sess_name in SCRAMBLED_SESSIONS

        p_all, h_20 = _author_preds(spint_model, x_g0, context_bank, sid, need_features=True, use_bf16=True)
        assert h_20 is not None
        p_frz = p_all[prefix:]
        zeta = project_author(h_20, np.arange(prefix, len(x_g0)), taus, dt, basis)
        r2_f = r2_neurobench(p_frz * y_sd + y_mu, y_real)
        grid = list(NLMS_RATES) if group == "AYAR" else [locked_rate if locked_rate is not None else 0.005]
        adapted = delayed_nlms(p_frz, zeta, y_std, delay, grid, basis.day0_err_q95, add_bias=False)
        grid_r2 = [r2_neurobench(q * y_sd + y_mu, y_real) for q in adapted]
        if group == "AYAR":
            ayar_grid_scores.append(grid_r2)
        sel_idx = 0
        rows.append({"session": sess_name, "group": group, "scrambled": is_scram, "condition": "g0", "r2": r2_f})
        rows.append({"session": sess_name, "group": group, "scrambled": is_scram, "condition": "nlms", "r2": grid_r2[sel_idx],
                     "ayar_grid": grid_r2 if group == "AYAR" else None})
        print(f"  SPINT {group:4s} {sess_name} | g0={r2_f:+.4f} nlms={grid_r2[sel_idx]:+.4f}", flush=True)

    assert locked_rate is not None
    for r in rows:
        ag = r.pop("ayar_grid", None)
        if r["group"] == "AYAR" and ag is not None:
            r["r2"] = float(ag[list(NLMS_RATES).index(locked_rate)])

    summ = {
        "model": "spint_fair", "params": n_params, "converged": True,
        "train_meta": train_meta, "locked_nlms_rate": locked_rate,
        "wall_seconds": time.perf_counter() - t_all,
        "g0": _agg_from_rows(rows, "g0"), "nlms": _agg_from_rows(rows, "nlms"),
    }
    write_csv(exp_dir / "results.csv", rows)
    write_json(exp_dir / "summary.json", summ)
    del spint_model
    _cleanup_cuda()
    return summ


# ======================================================================================================================
# AŞAMA 6: Boyut-Eşlenikli ABACUS / tinyRSNN N=500 (~300k param — Spike-500N eşleniği)
# ======================================================================================================================
def run_stage_abacus_500n(base_cfg: dict[str, Any], out_dir: Path, device: torch.device, seed: int) -> dict[str, Any]:
    t_start = time.perf_counter()
    exp_dir = out_dir / "stage_abacus_500n"
    exp_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_cfg_500(base_cfg, option_b=True)
    roles = session_roles(cfg, "indy")
    day0 = load_v2_session(cfg, roles.day0)
    day0_prep = prepare_session(cfg, day0, device)
    pre_preps = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0) for n in roles.pre]
    sources = [*pre_preps, day0_prep]

    set_seed(seed)
    N_ab = 500
    model = TinyRSNN(input_dim=day0.D_in, hidden_size=N_ab, out_dim=2, dt_ms=float(cfg["time"]["dt_ms"])).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [Stage 6] Boyut-Eşlenikli ABACUS / tinyRSNN (N={N_ab}, params={n_params:,}) ===", flush=True)

    L = ms_to_steps(float(cfg["windows"]["length_ms"]), float(cfg["time"]["dt_ms"]))
    B = int(cfg["train"]["batch"])
    aug = AugSpec.from_config(cfg)
    taus = cfg["readout"]["taus_ms"]
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), float(cfg["time"]["dt_ms"]))
    patience = int(cfg["train"]["patience"])

    def _fit_phase(name: str, ckpt_path: Path, ps_list: list, epochs: int, lr: float, freeze_bb: bool, use_ci: bool) -> dict[str, Any]:
        if ckpt_path.is_file():
            print(f"[reusing] {ckpt_path}", flush=True)
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(saved["model"])
            return saved
        for k, p in model.named_parameters():
            p.requires_grad_(True if not freeze_bb else ("fc_out" in k or "_ro_" in k))
        x, y, starts = pool(ps_list)
        ends, z0s = pool_z0(ps_list)
        step_fn = _TinyRSNNStep(model, epochs, B, L, x.shape[1], y.shape[1], lr, use_ci, device)
        gen = torch.Generator().manual_seed(seed + (1000 if freeze_bb else 0))
        best_val, best_ep, best_sd = -float("inf"), -1, None
        t_ph = time.perf_counter()
        ep_run = 0
        try:
            for ep in range(epochs):
                ep_run = ep + 1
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
                    xb2 = (augment_windows(xb, z0s[sid], aug, gen) if aug.enabled else xb) if use_ci else xb1
                    loss_sum += step_fn(xb1, xb2, yb)
                step_fn.sched.step()
                ep_s = time.perf_counter() - t0
                if (ep + 1) % 5 == 0 or ep == epochs - 1 or ep == 0:
                    if (ep + 1) % 5 == 0 or ep == epochs - 1:
                        vals = []
                        for pr in ps_list:
                            sl = pr.session.split("val")
                            b_s = max(0, sl.start - burn)
                            pv, _, _ = model.stream_with_spikes(pr.x[b_s:sl.stop], sl.start - b_s, taus)
                            vals.append(r2_neurobench(pv * pr.y_sd.cpu() + pr.y_mu.cpu(), pr.session.y[sl]))
                        mean_v = sum(vals) / len(vals)
                        if mean_v > best_val:
                            best_val, best_ep = mean_v, ep + 1
                            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        print(f"  tinyRSNN-500 {name} ep={ep+1}/{epochs} loss={loss_sum/max(1,n_bat):.4f} val_r2={mean_v:.4f} ({ep_s:.1f}s)", flush=True)
                        if best_ep > 0 and (ep + 1 - best_ep) >= patience:
                            print(f"  [early stop] tinyRSNN-500 {name} ep={ep+1}, best={best_ep} ({best_val:.4f})", flush=True)
                            break
                    else:
                        print(f"  tinyRSNN-500 {name} ep={ep+1}/{epochs} loss={loss_sum/max(1,n_bat):.4f} ({ep_s:.1f}s)", flush=True)
        finally:
            step_fn.release()
        assert best_sd is not None
        model.load_state_dict(best_sd)
        payload = {"model": best_sd, "best_val": best_val, "best_epoch": best_ep, "epochs_run": ep_run, "wall_sec": time.perf_counter() - t_ph}
        torch.save(payload, ckpt_path)
        return payload

    pre_r = _fit_phase("pretrain", exp_dir / "pretrain.pt", sources, epochs=55, lr=2e-3, freeze_bb=False, use_ci=True)
    ro_r = _fit_phase("readout", exp_dir / "readout.pt", [day0_prep], epochs=40, lr=1e-3, freeze_bb=True, use_ci=False)

    dt = float(cfg["time"]["dt_ms"])
    delay = ms_to_steps(float(cfg["v9"]["readout"]["delay_ms"]), dt)
    tr0 = day0.split("train")
    p_cal, tr_cal, _ = model.stream_with_spikes(day0_prep.x[tr0], burn=0, taus_ms=taus)
    basis = fit_per_head_pca(tr_cal[::16], p_cal[::16], day0_prep.y[tr0].cpu()[::16], k_per_head=K_PER_HEAD, error_quantile=0.95)
    basis.save(exp_dir / "pca320_day0.pt")
    del pre_preps, sources, tr_cal
    _cleanup_cuda()

    enc, ref_g0 = build_g0_reference(cfg, "indy")
    y_mu, y_sd = day0_prep.y_mu.cpu(), day0_prep.y_sd.cpu()
    ayar_grid_scores: list[list[float]] = []
    locked_rate: float | None = None
    rows: list[dict[str, Any]] = []
    rates_all: list[float] = []

    for sess_name, split_name, group in _eval_plan_indy(cfg):
        if group in ("TEST", "EK") and locked_rate is None:
            means = np.asarray(ayar_grid_scores).mean(axis=0)
            locked_rate = float(NLMS_RATES[int(means.argmax())])
            print(f"  [tinyRSNN-500 AYAR kilitli NLMS] rate={locked_rate}", flush=True)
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
        sel_idx = grid.index(0.01) if (group == "AYAR" and 0.01 in grid) else 0
        rx_n, ry_n = r2_columns(adapted[sel_idx] * y_sd + y_mu, y_real)
        rows.append({"model": "abacus_tinyrsnn_500n", "session": sess_name, "group": group, "scrambled": is_scram,
                     "condition": "g0", "r2": r2_frz, "r2_x": rx_f, "r2_y": ry_f, "firing_rate": f_rate})
        rows.append({"model": "abacus_tinyrsnn_500n", "session": sess_name, "group": group, "scrambled": is_scram,
                     "condition": "nlms", "r2": grid_r2[sel_idx], "r2_x": rx_n, "r2_y": ry_n, "firing_rate": f_rate,
                     "ayar_grid": grid_r2 if group == "AYAR" else None})
        print(f"  tinyRSNN-500 {group:4s} {sess_name} | g0={r2_frz:+.4f} nlms={grid_r2[sel_idx]:+.4f} (f={f_rate:.4f})", flush=True)

    assert locked_rate is not None
    for r in rows:
        ag = r.pop("ayar_grid", None)
        if r["group"] == "AYAR" and ag is not None:
            r["r2"] = float(ag[list(NLMS_RATES).index(locked_rate)])

    mean_f = sum(rates_all) / max(1, len(rates_all))
    energy = estimate_tinyrsnn_energy(day0.D_in, N_ab, mean_f)
    summary = _summarize_model(
        "abacus_tinyrsnn_500n", rows, n_params, mean_f, energy, time.perf_counter() - t_start,
        extra={
            "locked_nlms_rate": locked_rate,
            "pretrain_epochs_run": pre_r.get("epochs_run"), "pretrain_best_epoch": pre_r.get("best_epoch"),
            "readout_epochs_run": ro_r.get("epochs_run"), "readout_best_epoch": ro_r.get("best_epoch"),
        },
    )
    write_csv(exp_dir / "results.csv", rows)
    write_json(exp_dir / "summary.json", summary)
    del model, day0_prep
    _cleanup_cuda()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stages",
        nargs="+",
        choices=("stage_spike", "stage_taugru_optA", "stage_ut_causal", "stage_spint_fair", "stage_apst_full", "stage_abacus_500n", "all"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/v10_fair_indy"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/v10_fair_indy"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    base_cfg = load_config(args.config)
    check_roles(base_cfg)
    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    run_list = (
        ["stage_spike", "stage_taugru_optA", "stage_ut_causal", "stage_spint_fair", "stage_apst_full", "stage_abacus_500n"]
        if "all" in args.stages
        else args.stages
    )

    summary_path = args.results_dir / "fair_indy_combined.json"
    combined: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {"git_hash": git_hash(), "seed": args.seed, "stages": {}}
    )

    dispatch = {
        "stage_spike": run_stage_spike,
        "stage_taugru_optA": run_stage_taugru_optA,
        "stage_ut_causal": run_stage_ut_causal,
        "stage_spint_fair": run_stage_spint_fair,
        "stage_apst_full": run_stage_apst_full,
        "stage_abacus_500n": run_stage_abacus_500n,
    }
    for st in run_list:
        res = dispatch[st](base_cfg, args.out_dir, device, args.seed)
        combined["stages"][st] = res
        write_json(summary_path, combined)
        print(f"\n[SAVED] {st} -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
