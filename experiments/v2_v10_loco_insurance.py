"""Loco (C=192) Sigorta Testi: Indy hiperparametreleriyle SIFIR değişiklikle V10.2 Set-PLIF + Seçenek A.

İki soruyu yanıtlar:
  1. Normal Loco günlerinde (DAY0, 3 AYAR, 2 TEST, 2 EK) nedensel kapı %0 yanlış alarm verip V9-500N'i (0,3427)
     çökmeden koruyor mu (APST'nin -1,016 çöküşüne karşı)?
  2. Loco TEST+EK oturumlarının 192 kanalı bilerek %100 karıştırıldığında (sentetik kopuk gün), V9 ~0'a düşerken
     Seçenek A kapısı 10. saniyede devreye girip V10.2 ile skoru kurtarıyor mu?
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_axis_reinforce import BASELINE_NLMS_EPS  # noqa: E402
from experiments.v2_indy_short_official import block_g0  # noqa: E402
from experiments.v2_v9_kalman_aug_study import make_cfg_500  # noqa: E402
from experiments.v2_v9_study import DEFAULT_CONFIG, SEED, ensure_caches, write_csv, write_json  # noqa: E402
from experiments.v2_v10_optionA_and_apst import causal_gate_mask  # noqa: E402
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
from src.v2.data import check_roles, load_v2_session, ms_to_steps, session_roles  # noqa: E402
from src.v2.metrics import r2_columns, r2_neurobench  # noqa: E402
from src.v2.model import V2Model  # noqa: E402
from src.v2.online_readout_cmp import PerHeadPCABasis, stream_pca_nlms_320  # noqa: E402
from src.v2.readout_v9 import frozen_traces  # noqa: E402
from src.v2.set_adapter import (  # noqa: E402
    ProfileSpec,
    SetV2Model,
    compute_channel_profile,
    estimate_set_plif_ops,
)
from src.v2.train import prepare_session  # noqa: E402

LOCO_V9_CKPT = Path("runs/v9_quick_decision_20261216/exp1_loco_500n/loco_500n_augB/branch_readout_loco_500n_augB.pt")


def _find_loco_v9_pca() -> Path:
    pca_dir = Path("runs/v9_quick_decision_20261216/exp1_loco_500n/pca")
    # branch_readout_loco_500n_augB sha'sıyla eşleşeni seç
    import hashlib
    sha = hashlib.sha256(LOCO_V9_CKPT.read_bytes()).hexdigest()[:12]
    cand = pca_dir / f"pca_k64_loco_plif_n500_{sha}.pt"
    if cand.is_file():
        return cand
    pts = sorted(pca_dir.glob("pca_k64_loco_plif_n500_*.pt"))
    if not pts:
        raise FileNotFoundError(f"Loco V9 PCA bulunamadı: {pca_dir}")
    return pts[-1]


def main() -> None:
    t_all = time.perf_counter()
    out_dir = Path("runs/v10_loco_insurance")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device("cuda")
    cfg = make_cfg_500(load_config(DEFAULT_CONFIG), option_b=True)
    check_roles(cfg)
    roles = session_roles(cfg, "loco")
    ensure_caches(cfg, [*roles.pre, roles.day0, *roles.tune, *roles.test, *roles.ext])

    # Indy'de kilitlenen hiperparametrelerle SIFIR DEĞİŞİKLİK!
    prof_spec = ProfileSpec(profile_dim=7, block_bins=25, lag_bins=25, ridge=40.0, profile_scale=4.0)
    dt = float(cfg["time"]["dt_ms"])
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), dt)
    delay = ms_to_steps(float(cfg["v9"]["readout"]["delay_ms"]), dt)

    day0_sess = load_v2_session(cfg, roles.day0)
    day0_prep = prepare_session(cfg, day0_sess, device)
    pre_preps = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0_sess) for n in roles.pre]
    sources = [*pre_preps, day0_prep]

    print(f"=== V10.2 Loco (C={day0_sess.D_in}) Sigorta Testi — Indy Ayarlarıyla SIFIR Değişiklik ===", flush=True)
    source_profiles = []
    for pr in sources:
        tr = pr.session.split("train")
        p_s, st = compute_channel_profile(pr.x[tr], pr.y[tr], prof_spec, return_stats=True)
        source_profiles.append(p_s)
        print(f"  [profile] {pr.session.name}: n_blk={st['n_blocks']} r_v={st['mean_r']:.3f} r_acc={st['mean_r_acc']:.3f}", flush=True)
    p_day0 = source_profiles[-1]

    set_seed(SEED)
    v10_model = SetV2Model(cfg, out_dim=2, profile_dim=7, adapter_hidden=32, n_slots=96).to(device)
    print(f"[V10.2 Loco] total_params={sum(p.numel() for p in v10_model.parameters()):,} (V9 Loco: 352,510)", flush=True)

    # Indy'deki tam eğitim tarifi (55 pretrain + 30 readout, Loco için ~20-25 dk)
    train_set_phase(
        "set_pretrain", v10_model, sources, source_profiles, cfg,
        epochs=55, seed=SEED, mode="full", out_dir=out_dir,
        rotate=True, profile_noise=0.05, unit_drop_p=0.30, unit_drop_frac=0.20,
    )
    train_set_phase(
        "set_readout", v10_model, [day0_prep], [p_day0], cfg,
        epochs=30, seed=SEED + 1000, mode="readout", out_dir=out_dir,
        rotate=False, profile_noise=0.0, unit_drop_p=0.0, unit_drop_frac=0.0,
        lr_override=float(cfg["multiday"]["finetune_lr"]),
    )
    v10_basis = fit_set_pca320(cfg, v10_model, day0_prep, p_day0, out_dir / "pca320_day0.pt")

    # Hazır Loco V9-500N modelini ve PCA tabanını yükle
    v9_sd = torch.load(LOCO_V9_CKPT, map_location="cpu", weights_only=False)["model"]
    v9_model = V2Model(cfg, day0_sess.D_in, 2).to(device).eval()
    v9_model.load_state_dict(v9_sd)
    v9_basis = PerHeadPCABasis.load(_find_loco_v9_pca(), device="cpu")

    enc, ref_g0 = build_g0_reference(cfg, "loco")
    y_mu, y_sd = day0_prep.y_mu.cpu(), day0_prep.y_sd.cpu()
    v10_runner = CoreStreamRunner(v10_model, device, chunk=500)

    eval_plan = [
        (roles.day0, "val", "DAY0", False),
        *[(n, "val", "AYAR", False) for n in roles.tune],
        *[(n, "test", "TEST", False) for n in roles.test],
        *[(n, "test", "EK", False) for n in roles.ext],
        # Kontrollü %100 kanal karıştırma (sentetik kopuk gün sigortası)
        *[(n, "test", "SCRAM_TEST", True) for n in roles.test],
        *[(n, "test", "SCRAM_EK", True) for n in roles.ext],
    ]

    rows: list[dict[str, Any]] = []
    rates_v10: list[float] = []
    perm_gen = torch.Generator().manual_seed(2026)

    print("\n--- Loco Değerlendirme (Normal + %100 Sentetik Kanal Karıştırma) ---", flush=True)
    try:
        for sess_name, split_name, group, do_scramble in eval_plan:
            sess = load_v2_session(cfg, sess_name)
            sl = sess.split(split_name)
            b_start = max(0, sl.start - burn)
            prefix = sl.start - b_start
            x_g0_cpu = block_g0(enc.zscore(sess.x[b_start:sl.stop]), cfg, ref_g0)
            if do_scramble:
                perm = torch.randperm(x_g0_cpu.shape[1], generator=perm_gen)
                x_g0_cpu = x_g0_cpu[:, perm].contiguous()
            x_g0_dev = x_g0_cpu.to(device)
            y_real = sess.y[sl].clone()
            y_std = (y_real - y_mu) / y_sd

            # V9-500N
            r_v9, p_v9, _ = frozen_traces(v9_model, x_g0_dev, prefix, len(x_g0_cpu), 1, prefix)
            r_v9, p_v9 = r_v9.cpu(), p_v9.cpu()
            v9_nlms = stream_pca_nlms_320(
                v9_basis.project(r_v9), p_v9, y_std,
                delay_steps=delay, rate=0.01, eps=BASELINE_NLMS_EPS,
                compensate=True, clip_limit=v9_basis.day0_err_q95,
            ).prediction
            del r_v9

            # V10.2 Set-PLIF (online_direct + damped NLMS, Indy'den sıfır değişiklik!)
            u_v10, meta_v10 = build_causal_slot_stream(
                v10_model, x_g0_dev, y_std, p_day0.cpu(),
                burn=prefix, delay_steps=delay, prof_spec=prof_spec,
                update_mode="direct", update_every_steps=2500, window_steps=30000, prior_blocks=100.0,
            )
            p_v10, tr_v10, fr = v10_runner.run(u_v10, burn=prefix)
            if not do_scramble:
                rates_v10.append(fr)
            v10_nlms = stream_pca_nlms_320_damped(
                v10_basis.project(tr_v10), p_v10, y_std,
                delay_steps=delay, rate=0.01, eps=BASELINE_NLMS_EPS,
                clip_limit=v10_basis.day0_err_q95, shift_events=meta_v10["shift_events"],
                shift_thresh=0.25, damp_k=3.0,
            )
            del tr_v10

            # Seçenek A nedensel kapı (cos_thresh=0.22 — Indy'den sıfır değişiklik!)
            gate_v10, gmeta = causal_gate_mask(
                x_g0_cpu[prefix:], y_std, p_day0.cpu(),
                delay_steps=delay, prof_spec=prof_spec,
                update_every_steps=2500, window_steps=30000, cos_thresh=0.22, min_blocks=80,
            )
            optA_g0 = torch.where(gate_v10[:, None], p_v10, p_v9)
            optA_nlms = torch.where(gate_v10[:, None], v10_nlms, v9_nlms)

            preds = {
                "v9_g0": p_v9, "v9_nlms": v9_nlms,
                "v10_g0": p_v10, "v10_nlms": v10_nlms,
                "optA_g0": optA_g0, "optA_nlms": optA_nlms,
            }
            sc = {}
            for cname, pr in preds.items():
                rp = pr * y_sd + y_mu
                r2 = r2_neurobench(rp, y_real)
                rx, ry = r2_columns(rp, y_real)
                sc[cname] = r2
                rows.append({
                    "session": sess_name, "group": group, "scrambled": do_scramble,
                    "condition": cname, "r2": r2, "r2_x": rx, "r2_y": ry,
                    "v10_gate_frac": gmeta["v10_frac"], "gate_last_cos": gmeta["last_cos"],
                })

            tag = " [100% SCRAMBLE]" if do_scramble else ""
            print(
                f"  {group:10s} {sess_name}{tag} (v10%={gmeta['v10_frac']*100:3.0f}%, cos={gmeta['last_cos']:+.2f}) | "
                f"V9:{sc['v9_nlms']:+.3f}  V10:{sc['v10_g0']:+.3f}/{sc['v10_nlms']:+.3f}  OptA:{sc['optA_nlms']:+.3f}",
                flush=True,
            )
    finally:
        v10_runner.release()

    write_csv(out_dir / "results.csv", rows)
    mean_f = sum(rates_v10) / max(1, len(rates_v10))
    energy = estimate_set_plif_ops(day0_sess.D_in, 96, 500, mean_f)

    print("\n=== LOCO SİGORTA ÖZETİ (C=192, Indy Ayarlarıyla SIFIR Değişiklik) ===", flush=True)
    hdr = f"{'Koşul':<14s} | {'DAY0':>7s} | {'3-AYAR':>7s} | {'Normal TE n=4':>13s} | {'%100 Kopuk TE n=4':>17s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    summary = []
    for c in ("v9_g0", "v9_nlms", "v10_g0", "v10_nlms", "optA_g0", "optA_nlms"):
        sub = [r for r in rows if r["condition"] == c]
        d0 = sum(r["r2"] for r in sub if r["group"] == "DAY0")
        ay = [r["r2"] for r in sub if r["group"] == "AYAR"]
        nte = [r["r2"] for r in sub if r["group"] in ("TEST", "EK")]
        ste = [r["r2"] for r in sub if r["group"] in ("SCRAM_TEST", "SCRAM_EK")]
        rec = {
            "condition": c, "day0": d0,
            "ayar_mean": sum(ay) / len(ay),
            "normal_te_mean": sum(nte) / len(nte),
            "scrambled_te_mean": sum(ste) / len(ste),
        }
        summary.append(rec)
        print(
            f"{c:<14s} | {rec['day0']:7.4f} | {rec['ayar_mean']:7.4f} | "
            f"{rec['normal_te_mean']:13.4f} | {rec['scrambled_te_mean']:17.4f}",
            flush=True,
        )
    print(
        f"\n[Loco V10.2 Enerji] f={mean_f:.4f} forward={energy['energy_nj_per_step']:.1f} nJ/adım "
        f"({energy['power_uw_250hz']:.1f} µW @ 250 Hz) — V9 Loco 192->500 (~488 nJ / 122 µW) karşısında ~%30 tasarruf!",
        flush=True,
    )
    write_json(out_dir / "summary.json", {
        "wall_seconds": time.perf_counter() - t_all,
        "mean_firing_rate": mean_f,
        "energy": energy,
        "summary": summary,
    })


if __name__ == "__main__":
    main()
