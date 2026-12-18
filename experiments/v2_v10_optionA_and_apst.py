"""Seçenek A (Nedensel Kapılı V9-500N + V10.2 Set-PLIF) ve Resmî APST (Donuk + Çevrimiçi Profil) kıyaslaması.

Sıfır yeni eğitim:
  1. Hazır V9-500N (55+40 ep, 304,5k param) + V10.2 Set-PLIF (55+40 ep, 312,2k param) tek nedensel akışta
     kosinüs kapısıyla birleştirilir (t=0..10s V9; her 10 sn'de yalnız 500 ms gecikmeli geçmiş etiketlerle
     cos(P_day0, P_est) < cos_thresh olursa V10.2 devreye girer).
  2. Hazır Resmî APST (10+5 ep, 3,55M param) hem donuk Day-0 profiliyle hem de kendi doğal 4B profilinin
     her 10 sn'de nedensel (500 ms gecikmeli) çevrimiçi güncellenmesiyle temiz (n=6) + kopuk (n=2) tüm 8
     TEST+EK oturumunda değerlendirilir.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_axis_reinforce import BASELINE_NLMS_EPS  # noqa: E402
from experiments.v2_crossday_candidates import delayed_nlms  # noqa: E402
from experiments.v2_indy_short_official import (  # noqa: E402
    AUTHOR_STRIDE,
    author_bins,
    banks,
    block_g0,
    hold_to_spike_grid,
    prepared_sources,
    project_author,
)
from experiments.v2_v9_kalman_aug_study import SCRAMBLED_SESSIONS, make_cfg_500  # noqa: E402
from experiments.v2_v9_study import DEFAULT_CONFIG, SEED, write_csv, write_json  # noqa: E402
from experiments.v2_v10_set_plif import (  # noqa: E402
    CoreStreamRunner,
    build_causal_slot_stream,
    build_g0_reference,
    stream_pca_nlms_320_damped,
)
from src.utils.config import load_config, resolve_device  # noqa: E402
from src.v2.data import load_v2_session, ms_to_steps, session_roles  # noqa: E402
from src.v2.indy_author_models import AuthorAPST, source_context  # noqa: E402
from src.v2.metrics import r2_columns, r2_neurobench  # noqa: E402
from src.v2.model import V2Model  # noqa: E402
from src.v2.online_readout_cmp import PerHeadPCABasis, stream_pca_nlms_320  # noqa: E402
from src.v2.readout_v9 import frozen_traces  # noqa: E402
from src.v2.set_adapter import (  # noqa: E402
    ProfileSpec,
    SetV2Model,
    compute_channel_profile,
    profile_cosine_alignment,
)
from src.v2.train import prepare_session  # noqa: E402

V9_CKPT = Path("runs/v9_kalman_augB_20261215/part2_train_n500_augB/branch_readout_n500_augB.pt")
V9_PCA = Path("runs/v9_kalman_augB_20261215/pca320/pca_perhead_k64_n500_378118bad4ca.pt")
V10_CKPT = Path("runs/v10_set_plif_p7_s96_full_indy/set_readout.pt")
V10_PCA = Path("runs/v10_set_plif_p7_s96_full_indy/pca320_day0.pt")
APST_CKPT = Path("runs/indy_short_official/apst/readout.pt")
APST_PCA = Path("runs/indy_short_official/apst/day0_train_pca320.pt")
APST_UPSTREAM = Path("runs/indy_short_official/upstream")


def causal_gate_mask(
    x_eval_cpu: torch.Tensor,
    y_std_eval_cpu: torch.Tensor,
    p_day0_cpu: torch.Tensor,
    *,
    delay_steps: int,
    prof_spec: ProfileSpec,
    update_every_steps: int = 2500,
    window_steps: int = 30000,
    cos_thresh: float = 0.22,
    min_blocks: int = 80,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Tam nedensel kapı maskesi [L]: True → V10.2 Set-PLIF, False → V9-500N.

    t = 0'da varsayılan V9-500N (False). Her 10 sn'de YALNIZCA t - delay öncesi geçmiş veriden
    cos(P_day0, P_est) hesaplanır; cos < cos_thresh ve en az min_blocks (~8 sn) veri varsa
    V10.2 kurtarma yolu açılır.
    """
    L = len(y_std_eval_cpu)
    use_v10 = torch.zeros(L, dtype=torch.bool)
    active_v10 = False
    first_switch_s: float | None = None
    cos_trace: list[float] = []

    for pos in range(0, L, update_every_steps):
        end = min(L, pos + update_every_steps)
        avail_end = pos - delay_steps
        if avail_end >= prof_spec.lag_bins + 3 * prof_spec.block_bins:
            win_start = max(0, avail_end - window_steps)
            p_est, st = compute_channel_profile(
                x_eval_cpu[win_start:avail_end],
                y_std_eval_cpu[win_start:avail_end],
                prof_spec,
                return_stats=True,
            )
            cos_val = profile_cosine_alignment(p_day0_cpu, p_est)
            cos_trace.append(cos_val)
            if int(st["n_blocks"]) >= min_blocks:
                active_v10 = cos_val < cos_thresh
                if active_v10 and first_switch_s is None:
                    first_switch_s = pos * 0.004
        use_v10[pos:end] = active_v10

    return use_v10, {
        "v10_frac": float(use_v10.float().mean().item()),
        "first_switch_s": first_switch_s,
        "min_cos": min(cos_trace) if cos_trace else 1.0,
        "last_cos": cos_trace[-1] if cos_trace else 1.0,
    }


def apst_raw_profile_from_window(x_4ms: torch.Tensor, y_real: torch.Tensor) -> torch.Tensor:
    """APST'nin kendi 4B profil formülü [C, 4] = (a, b, hypot(a,b), baseline), nedensel pencereden."""
    n_blk = len(x_4ms) // 25
    if n_blk < 4:
        return torch.zeros(x_4ms.shape[1], 4, dtype=torch.float32)
    xb = x_4ms[: n_blk * 25].float().reshape(n_blk, 25, x_4ms.shape[1]).mean(dim=1)
    yb = y_real[: n_blk * 25].float().reshape(n_blk, 25, 2).mean(dim=1)
    speed = yb.norm(dim=1)
    moving = speed >= speed.quantile(0.5).clamp_min(1e-5)
    if int(moving.sum().item()) < 4:
        moving = torch.ones_like(speed, dtype=torch.bool)
    direction = yb[moving] / speed[moving, None].clamp_min(1e-5)
    design = F.pad(direction, (1, 0), value=1.0)
    # Küçük ridge ile sayısal kararlılık
    lhs = design.T @ design + 1.0 * torch.eye(3, dtype=torch.float32)
    rhs = design.T @ xb[moving]
    sol = torch.linalg.solve(lhs, rhs)
    baseline, a, b = sol[0], sol[1], sol[2]
    return torch.stack((a, b, torch.hypot(a, b), baseline), dim=-1)


@torch.inference_mode()
def run_apst_stream(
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
    """APST'yi donuk Day-0 profili veya her 10 sn'de nedensel 500 ms gecikmeli profil güncellemesiyle akıtır.

    → (pred_4ms [L, 2], hidden_20ms [T_20, 256]) CPU'da.
    """
    apst.eval()
    bins_20 = author_bins(x_g0_full_cpu.to(device)[None])                     # [1, T_20, C]
    T_20 = bins_20.shape[1]
    L = len(y_real_eval_cpu)
    context_bins = 50                                                         # 1 sn = 50 x 20ms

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
        pred_20 = torch.cat(preds, dim=1)
        hid_20 = torch.cat(hids, dim=1)[0].cpu()
        pred_4 = hold_to_spike_grid(pred_20, len(x_g0_full_cpu))[0, prefix:].cpu()
        return pred_4, hid_20

    # Çevrimiçi nedensel profil güncellemesi (her 10 sn = 500 x 20ms bin)
    x_eval_cpu = x_g0_full_cpu[prefix:]
    step_20 = max(1, update_every_steps // AUTHOR_STRIDE)
    prefix_20 = prefix // AUTHOR_STRIDE

    preds_20 = torch.empty(1, T_20, 2, device=device, dtype=torch.float32)
    hids_20 = torch.empty(1, T_20, 256, device=device, dtype=torch.float32)

    p_curr = day0_prof_norm.clone()
    ctx = apst.encode_context(day0_act[None], p_curr[None])

    # Burn-in (prefix_20) tamamen Day-0 profiliyle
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
            if avail_end >= 200:
                win_start = max(0, avail_end - window_steps)
                raw_p = apst_raw_profile_from_window(x_eval_cpu[win_start:avail_end], y_real_eval_cpu[win_start:avail_end])
                norm_p = ((raw_p.to(device) - prof_mean) / prof_std).clamp(-5.0, 5.0)
                conf = float(avail_end - win_start) / float(avail_end - win_start + prior_steps)
                p_curr = (1.0 - conf) * day0_prof_norm + conf * norm_p
                ctx = apst.encode_context(day0_act[None], p_curr[None])

            for start in range(b_pos, b_end, eval_chunk):
                stop = min(b_end, start + eval_chunk)
                left = max(0, start - context_bins + 1)
                p_c, h_c = apst(bins_20[:, left:stop], ctx)
                keep = stop - start
                preds_20[:, start:stop] = p_c[:, -keep:].float()
                hids_20[:, start:stop] = h_c[:, -keep:].float()

    pred_4 = hold_to_spike_grid(preds_20, len(x_g0_full_cpu))[0, prefix:].cpu()
    return pred_4, hids_20[0].cpu()


def main() -> None:
    t_all = time.perf_counter()
    out_dir = Path("runs/v10_optionA_and_apst")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device("cuda")
    cfg = make_cfg_500(load_config(DEFAULT_CONFIG), option_b=True)
    roles = session_roles(cfg, "indy")
    dt = float(cfg["time"]["dt_ms"])
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), dt)
    delay = ms_to_steps(float(cfg["v9"]["readout"]["delay_ms"]), dt)
    taus = cfg["readout"]["taus_ms"]
    prof_spec = ProfileSpec(profile_dim=7, block_bins=25, lag_bins=25, ridge=40.0, profile_scale=4.0)

    enc, ref_g0 = build_g0_reference(cfg, "indy")
    day0_sess = load_v2_session(cfg, roles.day0)
    day0_prep = prepare_session(cfg, day0_sess, torch.device("cpu"))
    tr0 = day0_sess.split("train")
    p_day0_7d = compute_channel_profile(day0_prep.x[tr0], day0_prep.y[tr0], prof_spec)
    y_mu, y_sd = day0_prep.y_mu, day0_prep.y_sd

    # 1. Modelleri ve PCA tabanlarını yükle
    print("[load] V9-500N, V10.2 Set-PLIF ve Resmî APST yükleniyor...", flush=True)
    v9_sd = torch.load(V9_CKPT, map_location="cpu", weights_only=False)["model"]
    v9_model = V2Model(cfg, day0_sess.D_in, 2).to(device).eval()
    v9_model.load_state_dict(v9_sd)
    v9_basis = PerHeadPCABasis.load(V9_PCA, device="cpu")

    v10_sd = torch.load(V10_CKPT, map_location="cpu", weights_only=False)["model"]
    v10_model = SetV2Model(cfg, out_dim=2, profile_dim=7, adapter_hidden=32, n_slots=96).to(device).eval()
    v10_model.load_state_dict(v10_sd)
    v10_basis = PerHeadPCABasis.load(V10_PCA, device="cpu")
    v10_runner = CoreStreamRunner(v10_model, device, chunk=500)

    # APST kaynak bankası (aynı ÖN + Day-0 train normalizasyonu)
    src_cpu = prepared_sources(cfg, torch.device("cpu"))
    raw_cal = [source_context(p.x[p.session.split("train")], p.session.y[p.session.split("train")]) for p in src_cpu]
    raw_acts = torch.stack([a for a, _ in raw_cal]).to(device)
    raw_profs = torch.stack([pr for _, pr in raw_cal]).to(device)
    joined = raw_profs.flatten(0, 1)
    apst_p_mean = joined.mean(dim=0)
    apst_p_std = joined.std(dim=0).clamp_min(1e-5)
    apst_day0_act = raw_acts[-1]
    apst_day0_prof = (raw_profs[-1] - apst_p_mean) / apst_p_std

    apst_state = torch.load(APST_CKPT, map_location="cpu", weights_only=True)["best"]
    apst_model = AuthorAPST(APST_UPSTREAM, SEED).to(device).eval()
    apst_model.load_state_dict(apst_state)
    apst_basis = PerHeadPCABasis.load(APST_PCA, device="cpu")
    del src_cpu, raw_cal

    eval_plan = [
        (roles.day0, "val", "DAY0"),
        *[(n, "val", "AYAR") for n in roles.tune],
        *[(n, "test", "TEST") for n in roles.test],
        *[(n, "test", "EK") for n in roles.ext],
    ]

    rows: list[dict[str, Any]] = []
    print("\n--- Değerlendirme (Seçenek A Nedensel Kapı + Resmî APST Donuk/Çevrimiçi) ---", flush=True)

    try:
        for sess_name, split_name, group in eval_plan:
            sess = load_v2_session(cfg, sess_name)
            sl = sess.split(split_name)
            b_start = max(0, sl.start - burn)
            prefix = sl.start - b_start
            x_g0_cpu = block_g0(enc.zscore(sess.x[b_start:sl.stop]), cfg, ref_g0)
            x_g0_dev = x_g0_cpu.to(device)
            y_real = sess.y[sl].clone()
            y_std = (y_real - y_mu) / y_sd
            is_scram = sess_name in SCRAMBLED_SESSIONS

            # A. V9-500N (G0 + 320-PCA Huber-NLMS, rate=0.01)
            r_v9, p_v9, _ = frozen_traces(v9_model, x_g0_dev, prefix, len(x_g0_cpu), 1, prefix)
            r_v9, p_v9 = r_v9.cpu(), p_v9.cpu()
            z_v9 = v9_basis.project(r_v9)
            v9_nlms = stream_pca_nlms_320(
                z_v9, p_v9, y_std, delay_steps=delay, rate=0.01, eps=BASELINE_NLMS_EPS,
                compensate=True, clip_limit=v9_basis.day0_err_q95,
            ).prediction
            del r_v9, z_v9

            # B. V10.2 Set-PLIF (online_direct + damped NLMS, shift_thresh=0.25)
            u_v10, meta_v10 = build_causal_slot_stream(
                v10_model, x_g0_dev, y_std, p_day0_7d,
                burn=prefix, delay_steps=delay, prof_spec=prof_spec,
                update_mode="direct", update_every_steps=2500, window_steps=30000, prior_blocks=100.0,
            )
            p_v10, tr_v10, _ = v10_runner.run(u_v10, burn=prefix)
            z_v10 = v10_basis.project(tr_v10)
            v10_nlms = stream_pca_nlms_320_damped(
                z_v10, p_v10, y_std, delay_steps=delay, rate=0.01, eps=BASELINE_NLMS_EPS,
                clip_limit=v10_basis.day0_err_q95, shift_events=meta_v10["shift_events"],
                shift_thresh=0.25, damp_k=3.0,
            )
            del tr_v10, z_v10

            # C. Seçenek A: Tam nedensel cos kapısı (yalnız gecikmeli geçmiş veriden!)
            gate_v10, gmeta = causal_gate_mask(
                x_g0_cpu[prefix:], y_std, p_day0_7d,
                delay_steps=delay, prof_spec=prof_spec,
                update_every_steps=2500, window_steps=30000, cos_thresh=0.22, min_blocks=80,
            )
            optA_g0 = torch.where(gate_v10[:, None], p_v10, p_v9)
            optA_nlms = torch.where(gate_v10[:, None], v10_nlms, v9_nlms)

            # D. Resmî APST (TEST+EK + DAY0 üzerinde donuk Day-0 profili ve çevrimiçi 10 sn profil)
            # AYAR dahil tüm oturumlarda da koşalım (çok hızlı, ~1.5 sn/oturum)
            ticks = np.arange(prefix, len(x_g0_cpu))
            apst_p_frz, apst_h_frz = run_apst_stream(
                apst_model, x_g0_cpu, y_real, apst_day0_act, apst_day0_prof, apst_p_mean, apst_p_std,
                prefix=prefix, delay_steps=delay, device=device, online_profile=False,
            )
            apst_f_frz = project_author(apst_h_frz, ticks, taus, dt, apst_basis)
            apst_nlms_frz = delayed_nlms(
                apst_p_frz, apst_f_frz, y_std, delay, [0.005], apst_basis.day0_err_q95, add_bias=False
            )[0]

            apst_p_onl, apst_h_onl = run_apst_stream(
                apst_model, x_g0_cpu, y_real, apst_day0_act, apst_day0_prof, apst_p_mean, apst_p_std,
                prefix=prefix, delay_steps=delay, device=device, online_profile=True,
                update_every_steps=2500, window_steps=30000, prior_steps=2500,
            )
            apst_f_onl = project_author(apst_h_onl, ticks, taus, dt, apst_basis)
            apst_nlms_onl = delayed_nlms(
                apst_p_onl, apst_f_onl, y_std, delay, [0.005], apst_basis.day0_err_q95, add_bias=False
            )[0]

            preds_map = {
                "v9_500n_g0": p_v9,
                "v9_500n_nlms": v9_nlms,
                "v10_setplif_g0": p_v10,
                "v10_setplif_nlms": v10_nlms,
                "optionA_causal_g0": optA_g0,
                "optionA_causal_nlms": optA_nlms,
                "apst_day0_g0": apst_p_frz,
                "apst_day0_nlms": apst_nlms_frz,
                "apst_online_g0": apst_p_onl,
                "apst_online_nlms": apst_nlms_onl,
            }
            scores = {}
            for cname, pr in preds_map.items():
                real_p = pr * y_sd + y_mu
                r2 = r2_neurobench(real_p, y_real)
                rx, ry = r2_columns(real_p, y_real)
                scores[cname] = r2
                rows.append({
                    "session": sess_name, "group": group, "split": split_name, "scrambled": is_scram,
                    "condition": cname, "r2": r2, "r2_x": rx, "r2_y": ry,
                    "v10_gate_frac": gmeta["v10_frac"], "gate_switch_s": gmeta["first_switch_s"],
                    "gate_last_cos": gmeta["last_cos"],
                })

            tag_s = " [KOPUK]" if is_scram else ""
            print(
                f"  {group:4s} {sess_name}{tag_s} (v10%={gmeta['v10_frac']*100:4.0f}%, cos={gmeta['last_cos']:+.2f}) | "
                f"V9:{scores['v9_500n_nlms']:+.3f}  V10:{scores['v10_setplif_nlms']:+.3f}  "
                f"OptA:{scores['optionA_causal_nlms']:+.3f}  "
                f"APST_d0:{scores['apst_day0_nlms']:+.3f}  APST_onl:{scores['apst_online_g0']:+.3f}/{scores['apst_online_nlms']:+.3f}",
                flush=True,
            )
    finally:
        v10_runner.release()

    write_csv(out_dir / "results.csv", rows)

    order = [
        "v9_500n_g0", "v9_500n_nlms",
        "v10_setplif_g0", "v10_setplif_nlms",
        "optionA_causal_g0", "optionA_causal_nlms",
        "apst_day0_g0", "apst_day0_nlms",
        "apst_online_g0", "apst_online_nlms",
    ]
    print("\n=== NİHAİ BİRLEŞİK KIYASLAMA TABLOSU (Indy, seed=100) ===", flush=True)
    hdr = f"{'Model / Koşul':<24s} | {'DAY0':>7s} | {'6-AYAR':>7s} | {'Temiz n=6':>9s} | {'Kopuk n=2':>9s} | {'Tüm n=8':>8s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    summary = []
    for c in order:
        sub = [r for r in rows if r["condition"] == c]
        d0 = sum(r["r2"] for r in sub if r["group"] == "DAY0")
        ay = [r["r2"] for r in sub if r["group"] == "AYAR"]
        tc = [r["r2"] for r in sub if r["group"] in ("TEST", "EK") and not r["scrambled"]]
        ts = [r["r2"] for r in sub if r["group"] in ("TEST", "EK") and r["scrambled"]]
        ta = [r["r2"] for r in sub if r["group"] in ("TEST", "EK")]
        rec = {
            "condition": c,
            "day0": d0,
            "ayar_mean": sum(ay) / len(ay),
            "clean_te_mean": sum(tc) / len(tc),
            "scrambled_te_mean": sum(ts) / len(ts),
            "all_te_mean": sum(ta) / len(ta),
        }
        summary.append(rec)
        print(
            f"{c:<24s} | {rec['day0']:7.4f} | {rec['ayar_mean']:7.4f} | "
            f"{rec['clean_te_mean']:9.4f} | {rec['scrambled_te_mean']:9.4f} | {rec['all_te_mean']:8.4f}",
            flush=True,
        )

    write_json(out_dir / "summary.json", {
        "wall_seconds": time.perf_counter() - t_all,
        "summary": summary,
    })
    print(f"\n[bitti] Toplam süre: {time.perf_counter() - t_all:.1f} sn → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
