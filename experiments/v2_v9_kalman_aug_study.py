"""500N çıkış adaptasyonu kıyaslaması (G0 / tam NLMS / PCA-NLMS-320 / PCA-Kalman-320 + Huber kırpma) ve Hedefli Augmentation (Seçenek B).

Aşamalar:
  part1        Mevcut 500n_readout üzerinde Day-0 train'den başlık başına k=64 (320) PCA + %95 Huber eşiği çıkar;
               6 AYAR oturumunda (ve Day-0 val) 4 koşulu (+ kırpmalı/η taramalı varyantlar) kıyasla,
               zaman içi hata eğrisini ve adım başına süreleri kaydet, en iyi adaptasyonu AYAR'dan kilitle.
  train_part2  500 nöronlu Seçenek B augmentation modelini (pencere boyu kanal grubu zayıflatma + p_swap=0.25, swap_frac=0.08)
               aynı veri/tohum/readout ince ayar tarifiyle eğit + 500N V9Refs ve 320-PCA tabanı üret.
  eval_part2   Taban 500n_readout ile Seçenek B 500n_augB_readout'ı AYAR'da önce G0, sonra Bölüm 1'in kilitli
               adaptasyonuyla (ve tüm 4 kuralla) kıyasla.
  eval_final   Kilitli ayarlarla TEST (n=2) ve EK (n=6) doğrulamasını tek seferde yürüt; hem tüm 8 oturum hem de
               kanal kimliği korunan 6 oturum ayrı ayrı raporla.
"""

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
from experiments.v2_axis_reinforce import BASELINE_NLMS_EPS, BASELINE_NLMS_RATE, file_info  # noqa: E402
from experiments.v2_v9_study import (  # noqa: E402
    DEFAULT_CONFIG, DEFAULT_WM_PATH, DELAY_MS, PRIMATE, SEED,
    ensure_caches, get_or_build_refs, git_hash, load_model_state, make_cfg_for_n,
    mean_metrics, train_resumable_phase, write_csv, write_json,
)
from experiments.v9_common import Sessions  # noqa: E402
from src.utils.config import load_config, resolve_device  # noqa: E402
from src.v2.data import check_roles, load_v2_session, ms_to_steps, session_roles  # noqa: E402
from src.v2.metrics import r2_columns, r2_neurobench  # noqa: E402
from src.v2.model import V2Model  # noqa: E402
from src.v2.online_readout_cmp import (  # noqa: E402
    PerHeadPCABasis, fit_per_head_pca, rolling_error_curve,
    stream_full_nlms, stream_pca_kalman_320, stream_pca_nlms_320,
)
from src.v2.online_v9 import stream_v9  # noqa: E402
from src.v2.readout_v9 import frozen_traces  # noqa: E402
from src.v2.stream_spec_v9 import V9Cond  # noqa: E402
from src.v2.train import prepare_session  # noqa: E402

DEFAULT_BASE_500_CKPT = Path("runs/v9_specialization_shrink_20261215/stage3_train_n500/branch_readout_n500.pt")
DEFAULT_BASE_REFS_DIR = Path("runs/v9_specialization_shrink_20261215/refs")
K_PER_HEAD = 64
PCA_TRACE_EVERY = 16
SCRAMBLED_SESSIONS = {"indy_20160630_01", "indy_20170124_01"}
HEAVY_DRIFT_AYAR = ("indy_20161206_02", "indy_20170127_03")

# Seçenek B: mevcut augmentation + pencere boyu sabit kanal grubu zayıflatma + hafif kanal takası
OPTION_B_AUG_PATCH = {
    "p_group_atten": 0.50,
    "group_frac_min": 0.10,
    "group_frac_max": 0.25,
    "group_gain_min": 0.15,
    "group_gain_max": 0.50,
    "p_swap": 0.25,
    "swap_frac": 0.08,
}


def make_cfg_500(base_cfg: dict[str, Any], *, option_b: bool = False) -> dict[str, Any]:
    cfg = make_cfg_for_n(base_cfg, 500)
    if option_b:
        cfg["augment"] = {**cfg.get("augment", {}), **OPTION_B_AUG_PATCH}
    return cfg


@torch.no_grad()
def fit_or_load_pca320(
    cfg: dict[str, Any],
    model: V2Model,
    ckpt_path: Path,
    pca_dir: Path,
    device: torch.device,
) -> tuple[PerHeadPCABasis, Path]:
    """Yalnız Day-0 train'den başlık başına k=64 (320) PCA + %95 sabit hata kırpma eşiğini çıkarır."""
    ckpt_sha = file_info(ckpt_path)["sha256"]
    n = int(model.backbone.N)
    pca_dir.mkdir(parents=True, exist_ok=True)
    out_path = pca_dir / f"pca_perhead_k{K_PER_HEAD}_n{n}_{ckpt_sha[:12]}.pt"
    if out_path.is_file():
        basis = PerHeadPCABasis.load(out_path, device="cpu")
        if basis.meta.get("checkpoint_sha256") == ckpt_sha and basis.neurons == n and basis.k_per_head == K_PER_HEAD:
            print(f"[reusing PCA-320] {out_path.name} mean_var={basis.summary()['explained_variance_ratio_mean']:.4f} q95={basis.day0_err_q95.tolist()}", flush=True)
            return basis, out_path

    ss = Sessions(cfg, PRIMATE, device)
    pr0 = ss.prep(ss.roles.day0)
    tr = pr0.session.split("train")
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), float(cfg["time"]["dt_ms"]))
    t0 = time.perf_counter()
    traces, v0_preds, idx = frozen_traces(model, pr0.x, tr.start, tr.stop, n_streams=16, burnin=burn, every=PCA_TRACE_EVERY)
    if int(idx.min().item()) < tr.start or int(idx.max().item()) >= tr.stop:
        raise RuntimeError(f"PCA veri sızıntısı: [{int(idx.min())}, {int(idx.max())}] vs train [{tr.start}, {tr.stop})")
    targets = pr0.y[idx]
    meta = {
        "method": f"per_head_k{K_PER_HEAD}_day0_train_pca_total{model.readout.K * K_PER_HEAD}",
        "day0": ss.roles.day0,
        "fit_split": "train",
        "fit_start": tr.start,
        "fit_end_exclusive": tr.stop,
        "trace_every": PCA_TRACE_EVERY,
        "n_samples": int(traces.shape[0]),
        "backbone_n": n,
        "checkpoint_path": str(ckpt_path.resolve()),
        "checkpoint_sha256": ckpt_sha,
    }
    basis = fit_per_head_pca(traces, v0_preds, targets, k_per_head=K_PER_HEAD, error_quantile=0.95, meta=meta)
    basis.save(out_path)
    write_json(out_path.with_suffix(".json"), basis.summary())
    print(
        f"[fitted PCA-320] {out_path.name} shape={tuple(basis.components.shape)} samples={basis.n_samples} "
        f"mean_var={basis.summary()['explained_variance_ratio_mean']:.4f} q95={[round(v, 4) for v in basis.day0_err_q95.tolist()]} "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    del traces, v0_preds, pr0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return basis, out_path


@torch.no_grad()
def collect_g0_streams(
    cfg: dict[str, Any],
    model: V2Model,
    ckpt_path: Path,
    refs_dir: Path,
    sessions_list: list[tuple[str, str]],
    device: torch.device,
) -> tuple[dict[tuple[str, str], dict[str, Any]], Path]:
    """Her oturumda G0 akışını BİR KEZ çalıştırır; tüm okuma kuralları birebir aynı izleri kullanır."""
    refs, refs_path = get_or_build_refs(cfg, model, ckpt_path, refs_dir, device, wm_path=DEFAULT_WM_PATH)
    ss = Sessions(cfg, PRIMATE, device)
    w_anchor = model.readout.w_anchor.detach().cpu()
    b_mean = model.readout.b_anchor.detach().cpu().mean(0)
    streams: dict[tuple[str, str], dict[str, Any]] = {}
    for sess_name, split_name in sessions_list:
        pr = ss.prep(sess_name)
        sl = pr.session.split(split_name)
        t0 = time.perf_counter()
        res = stream_v9(
            model, pr, sl.start, sl.stop,
            [V9Cond("A"), V9Cond("G0", input="g0")],
            refs, cfg, PRIMATE, graph=(device.type == "cuda"), trace_condition=1,
        )
        g0_sec = time.perf_counter() - t0
        trace = res.readout_trace.detach().cpu()                             # [T, K, N]
        pred_g0 = res.pred[1].detach().cpu()                                 # [T, D]
        check = torch.einsum("kdn,tkn->tkd", w_anchor, trace).mean(1) + b_mean
        torch.testing.assert_close(check, pred_g0, rtol=1e-4, atol=1e-4)
        streams[(sess_name, split_name)] = {
            "session": sess_name,
            "split": split_name,
            "is_day0": sess_name == ss.roles.day0,
            "eval_start": sl.start,
            "eval_end_exclusive": sl.stop,
            "bins": int(sl.stop - sl.start),
            "trace": trace,
            "pred_g0": pred_g0,
            "target_std": pr.y[sl].detach().cpu(),
            "y_real": pr.session.y[sl].detach().cpu(),
            "y_mu": pr.y_mu.detach().cpu(),
            "y_sd": pr.y_sd.detach().cpu(),
            "g0_stream_sec": g0_sec,
        }
        print(f"  [G0 cached] {sess_name}:{split_name} bins={sl.stop - sl.start} ({g0_sec:.1f}s)", flush=True)
    return streams, refs_path


def run_condition_on_stream(
    spec: dict[str, Any],
    st: dict[str, Any],
    zeta: torch.Tensor,
    w_anchor: torch.Tensor,
    b_mean: torch.Tensor,
    clip_limit: torch.Tensor,
    delay_steps: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Tek bir çevrimiçi okuma koşulunu çalıştırır ve çalışma süresini (us/step) ölçer."""
    kind = spec["kind"]
    t0 = time.perf_counter()
    if kind == "g0":
        pred_std = st["pred_g0"]
        meta = {"online_params": 0, "clipped_fraction": 0.0, "final_tr_p": 0.0, "final_delta_norm": 0.0}
    elif kind == "full_nlms":
        res = stream_full_nlms(
            st["trace"], st["target_std"], w_anchor, b_mean,
            delay_steps=delay_steps, rate=float(spec["rate"]), eps=BASELINE_NLMS_EPS,
            compensate=True, clip_limit=clip_limit if spec.get("clip") else None,
        )
        pred_std = res.prediction
        meta = {
            "online_params": res.n_params, "clipped_fraction": res.clipped_fraction,
            "final_tr_p": 0.0, "final_delta_norm": res.final_delta_norm,
        }
    elif kind == "pca_nlms":
        res = stream_pca_nlms_320(
            zeta, st["pred_g0"], st["target_std"],
            delay_steps=delay_steps, rate=float(spec["rate"]), eps=BASELINE_NLMS_EPS,
            compensate=True, clip_limit=clip_limit if spec.get("clip") else None,
        )
        pred_std = res.prediction
        meta = {
            "online_params": res.n_params, "clipped_fraction": res.clipped_fraction,
            "final_tr_p": 0.0, "final_delta_norm": res.final_delta_norm,
        }
    elif kind == "pca_kalman":
        res = stream_pca_kalman_320(
            zeta, st["pred_g0"], st["target_std"],
            delay_steps=delay_steps,
            q=float(spec["q"]), r_obs=float(spec["r_obs"]), p0=float(spec["p0"]),
            wolf_c=float(spec["wolf_c"]), damp_rate=float(spec.get("damp_rate", 0.0)),
            p_max=float(spec.get("p_max", 0.0)), alpha_calm=float(spec.get("alpha_calm", 0.0)),
        )
        pred_std = res.prediction
        meta = {
            "online_params": res.n_params, "clipped_fraction": res.clipped_fraction,
            "final_tr_p": res.final_tr_p, "final_delta_norm": res.final_delta_norm,
        }
    else:
        raise ValueError(f"Bilinmeyen koşul türü: {kind}")
    elapsed = time.perf_counter() - t0
    meta["adapt_sec"] = elapsed
    meta["adapt_us_per_step"] = elapsed * 1e6 / max(1, st["bins"])
    return pred_std, meta


def part1_condition_specs() -> list[dict[str, Any]]:
    """AYAR kıyaslaması ve seçim ızgarası: 4 ana koşul + kırpmalı/η ve Kalman Q/sönümleme seçenekleri."""
    return [
        {"name": "g0", "family": "g0", "kind": "g0"},
        # Tam NLMS: ham referans + kırpmalı / gecikmeye ayarlı η
        {"name": "full_nlms_raw_0.01", "family": "full_nlms", "kind": "full_nlms", "rate": 0.01, "clip": False},
        {"name": "full_nlms_clip_0.005", "family": "full_nlms", "kind": "full_nlms", "rate": 0.005, "clip": True},
        {"name": "full_nlms_clip_0.01", "family": "full_nlms", "kind": "full_nlms", "rate": 0.01, "clip": True},
        {"name": "full_nlms_clip_0.02", "family": "full_nlms", "kind": "full_nlms", "rate": 0.02, "clip": True},
        # PCA-NLMS (320): ham referans + Huber kırpmalı & η taraması
        {"name": "pca_nlms_raw_0.01", "family": "pca_nlms", "kind": "pca_nlms", "rate": 0.01, "clip": False},
        {"name": "pca_nlms_clip_0.003", "family": "pca_nlms", "kind": "pca_nlms", "rate": 0.003, "clip": True},
        {"name": "pca_nlms_clip_0.01", "family": "pca_nlms", "kind": "pca_nlms", "rate": 0.01, "clip": True},
        {"name": "pca_nlms_clip_0.02", "family": "pca_nlms", "kind": "pca_nlms", "rate": 0.02, "clip": True},
        {"name": "pca_nlms_clip_0.03", "family": "pca_nlms", "kind": "pca_nlms", "rate": 0.03, "clip": True},
        # PCA-Kalman (320): aynı 320 özellikte V9 Kalman (prereg q_drift + KR-059 q1e-6_damp_pcap + Q taraması)
        {"name": "pca_kf_v9_q1e-5", "family": "pca_kalman", "kind": "pca_kalman", "q": 1.0e-5, "r_obs": 0.5, "p0": 1.0e-4, "wolf_c": 3.0, "alpha_calm": 1.0e-4},
        {"name": "pca_kf_v9_q1e-6_stab", "family": "pca_kalman", "kind": "pca_kalman", "q": 1.0e-6, "r_obs": 0.5, "p0": 1.0e-4, "wolf_c": 3.0, "damp_rate": 1.0e-4, "p_max": 1.0e-3},
        {"name": "pca_kf_v9_q3e-5", "family": "pca_kalman", "kind": "pca_kalman", "q": 3.0e-5, "r_obs": 0.5, "p0": 1.0e-4, "wolf_c": 3.0, "damp_rate": 1.0e-4, "p_max": 5.0e-3},
        {"name": "pca_kf_v9_q1e-4_p1e-3", "family": "pca_kalman", "kind": "pca_kalman", "q": 1.0e-4, "r_obs": 0.5, "p0": 1.0e-3, "wolf_c": 3.0, "damp_rate": 1.0e-4, "p_max": 1.0e-2},
    ]


def evaluate_specs(
    cfg: dict[str, Any],
    ckpt_path: Path,
    model_label: str,
    sessions_list: list[tuple[str, str]],
    specs: list[dict[str, Any]],
    refs_dir: Path,
    pca_dir: Path,
    device: torch.device,
    *,
    heavy_sessions: tuple[str, ...] = HEAVY_DRIFT_AYAR,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    state, _ = load_model_state(ckpt_path, device)
    model = V2Model(cfg, 96, 2).to(device).eval().requires_grad_(False)
    model.load_state_dict(state)
    if not model.readout.anchored.item():
        raise ValueError(f"{ckpt_path}: anchored değil")

    basis, pca_path = fit_or_load_pca320(cfg, model, ckpt_path, pca_dir, device)
    streams, refs_path = collect_g0_streams(cfg, model, ckpt_path, refs_dir, sessions_list, device)
    w_anchor = model.readout.w_anchor.detach().cpu()
    b_mean = model.readout.b_anchor.detach().cpu().mean(0)
    dt = float(cfg["time"]["dt_ms"])
    delay_steps = ms_to_steps(DELAY_MS, dt)
    ckpt_sha = file_info(ckpt_path)["sha256"]
    refs_sha = file_info(refs_path)["sha256"]
    pca_sha = file_info(pca_path)["sha256"]

    # Tüm 320-PCA projeksiyonlarını bir kez hesapla (PCA-NLMS ve PCA-Kalman birebir aynı zeta'yı alır!)
    zetas: dict[tuple[str, str], torch.Tensor] = {}
    proj_us: dict[tuple[str, str], float] = {}
    for key, st in streams.items():
        t0 = time.perf_counter()
        zetas[key] = basis.project(st["trace"])                              # [T, 320]
        proj_us[key] = (time.perf_counter() - t0) * 1e6 / max(1, st["bins"])

    rows: list[dict[str, Any]] = []
    curves: dict[str, dict[str, Any]] = {}
    for spec in specs:
        cname = spec["name"]
        for key, st in streams.items():
            pred_std, meta = run_condition_on_stream(
                spec, st, zetas[key], w_anchor, b_mean, basis.day0_err_q95, delay_steps,
            )
            pred_real = pred_std * st["y_sd"] + st["y_mu"]
            rx, ry = r2_columns(pred_real, st["y_real"])
            r2_avg = 0.5 * (rx + ry)
            r2_nb = r2_neurobench(pred_real, st["y_real"])
            if abs(r2_avg - r2_nb) > 1e-4:
                raise RuntimeError(f"R² çapraz kontrol sapması: {r2_avg} vs {r2_nb}")
            extra_proj = proj_us[key] if spec["kind"] in ("pca_nlms", "pca_kalman") else 0.0
            rows.append({
                "model": model_label,
                "backbone_n": int(model.backbone.N),
                "session": st["session"],
                "split": st["split"],
                "is_day0": st["is_day0"],
                "scrambled": st["session"] in SCRAMBLED_SESSIONS,
                "condition": cname,
                "family": spec["family"],
                "bins": st["bins"],
                "eval_start": st["eval_start"],
                "eval_end_exclusive": st["eval_end_exclusive"],
                "online_params": meta["online_params"],
                "r2_x": float(rx),
                "r2_y": float(ry),
                "r2": float(r2_avg),
                "clipped_fraction": float(meta["clipped_fraction"]),
                "final_tr_p": float(meta["final_tr_p"]),
                "final_delta_norm": float(meta["final_delta_norm"]),
                "adapt_us_per_step": float(meta["adapt_us_per_step"]),
                "pca_proj_us_per_step": float(extra_proj),
                "total_adapt_us_per_step": float(meta["adapt_us_per_step"] + extra_proj),
                "checkpoint_sha256": ckpt_sha,
                "refs_sha256": refs_sha,
                "pca_sha256": pca_sha,
            })
            if st["session"] in heavy_sessions:
                curves.setdefault(st["session"], {})[cname] = rolling_error_curve(pred_real, st["y_real"], dt_ms=dt)
        ayar_sub = [r for r in rows if r["condition"] == cname and not r["is_day0"]]
        day0_sub = [r for r in rows if r["condition"] == cname and r["is_day0"]]
        if ayar_sub:
            m = mean_metrics(ayar_sub)
            worst = min(ayar_sub, key=lambda x: x["r2"])
            us = sum(r["total_adapt_us_per_step"] for r in ayar_sub) / len(ayar_sub)
            d0_str = f" Day0={day0_sub[0]['r2']:.4f}" if day0_sub else ""
            print(
                f"  [{model_label}] {cname:22s}:{d0_str} mean={m['r2']:.5f}(X={m['r2_x']:.4f},Y={m['r2_y']:.4f}) "
                f"worst={worst['r2']:.4f}({worst['session'][-7:]}) {us:.1f}us/step",
                flush=True,
            )

    meta_out = {
        "model_label": model_label,
        "checkpoint": file_info(ckpt_path),
        "refs": file_info(refs_path),
        "pca": file_info(pca_path),
        "pca_summary": basis.summary(),
    }
    del model, streams, zetas
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, curves, meta_out


def summarize_by_condition(rows: list[dict[str, Any]], *, filter_fn=None) -> dict[str, Any]:
    out = {}
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    for c in conds:
        sub = [r for r in rows if r["condition"] == c and (filter_fn is None or filter_fn(r))]
        if not sub:
            continue
        m = mean_metrics(sub)
        worst = min(sub, key=lambda x: x["r2"])
        out[c] = {
            "family": sub[0]["family"],
            "n_sessions": len(sub),
            "r2_x": m["r2_x"],
            "r2_y": m["r2_y"],
            "r2": m["r2"],
            "worst_session": worst["session"],
            "worst_r2": worst["r2"],
            "online_params": sub[0]["online_params"],
            "mean_adapt_us_per_step": sum(r["total_adapt_us_per_step"] for r in sub) / len(sub),
            "mean_clipped_fraction": sum(r["clipped_fraction"] for r in sub) / len(sub),
        }
    return out


def cmd_part1(base_cfg: dict[str, Any], out_dir: Path, ckpt: Path, device: torch.device) -> None:
    cfg = make_cfg_500(base_cfg, option_b=False)
    check_roles(cfg)
    roles = session_roles(cfg, PRIMATE)
    sessions_list = [(roles.day0, "val"), *((s, "val") for s in roles.tune)]
    specs = part1_condition_specs()

    p1_dir = out_dir / "part1_ayar"
    p1_dir.mkdir(parents=True, exist_ok=True)
    rows, curves, meta = evaluate_specs(
        cfg, ckpt, "500n_base", sessions_list, specs,
        refs_dir=DEFAULT_BASE_REFS_DIR, pca_dir=out_dir / "pca320", device=device,
    )

    ayar_sum = summarize_by_condition(rows, filter_fn=lambda r: not r["is_day0"])
    day0_sum = summarize_by_condition(rows, filter_fn=lambda r: r["is_day0"])
    # Her aileden AYAR en iyisini seç
    best_by_family: dict[str, dict[str, Any]] = {}
    for fam in ("g0", "full_nlms", "pca_nlms", "pca_kalman"):
        cands = [s for s in specs if s["family"] == fam]
        best_spec = max(cands, key=lambda s: ayar_sum[s["name"]]["r2"])
        best_by_family[fam] = {
            "spec": best_spec,
            "ayar": ayar_sum[best_spec["name"]],
            "day0": day0_sum[best_spec["name"]],
        }
    # Genel kazanan (tüm 4 aile arasında AYAR en iyisi) ve PCA aile kazananı
    best_pca_fam = max(("pca_nlms", "pca_kalman"), key=lambda f: best_by_family[f]["ayar"]["r2"])
    best_overall_fam = max(("full_nlms", "pca_nlms", "pca_kalman"), key=lambda f: best_by_family[f]["ayar"]["r2"])

    summary = {
        "stage": "part1_ayar",
        "git_hash": git_hash(),
        "model_meta": meta,
        "ayar_by_condition": ayar_sum,
        "day0_by_condition": day0_sum,
        "best_by_family": best_by_family,
        "winner_pca_family": best_pca_fam,
        "winner_overall_family": best_overall_fam,
        "locked_specs_for_part2_and_final": [
            best_by_family["g0"]["spec"],
            next(s for s in specs if s["name"] == "full_nlms_raw_0.01"),
            best_by_family["full_nlms"]["spec"],
            next(s for s in specs if s["name"] == "pca_nlms_raw_0.01"),
            best_by_family["pca_nlms"]["spec"],
            best_by_family["pca_kalman"]["spec"],
        ],
        "rerun_cmd": f"uv run python experiments/v2_v9_kalman_aug_study.py part1 --out-dir {out_dir} --device cuda",
    }
    # Tekrarlanan spec isimlerini tekilleştir
    seen = set()
    uniq = []
    for sp in summary["locked_specs_for_part2_and_final"]:
        if sp["name"] not in seen:
            seen.add(sp["name"])
            uniq.append(sp)
    summary["locked_specs_for_part2_and_final"] = uniq

    write_csv(p1_dir / "part1_results.csv", rows)
    write_json(p1_dir / "part1_summary.json", summary)
    write_json(p1_dir / "part1_heavy_drift_curves.json", curves)
    print(f"\n[part1 DONE] best_by_family:", flush=True)
    for fam, info in best_by_family.items():
        print(f"  {fam:12s} -> {info['spec']['name']:22s} AYAR={info['ayar']['r2']:.5f} (worst={info['ayar']['worst_r2']:.4f}) Day0={info['day0']['r2']:.4f}", flush=True)


def cmd_train_part2(base_cfg: dict[str, Any], out_dir: Path, device: torch.device, *, seed: int, smoke_epochs: int | None) -> None:
    cfg = make_cfg_500(base_cfg, option_b=True)
    check_roles(cfg)
    train_dir = out_dir / "part2_train_n500_augB"
    train_dir.mkdir(parents=True, exist_ok=True)
    (train_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    roles = session_roles(cfg, PRIMATE)
    ensure_caches(cfg, [*roles.pre, roles.day0])

    day0 = load_v2_session(cfg, roles.day0)
    prepared_day0 = prepare_session(cfg, day0, device)
    md = cfg["multiday"]
    common_epochs = smoke_epochs or int(md["epochs"])
    ft_epochs = smoke_epochs or int(md["finetune_epochs"])
    ft_lr = float(md["finetune_lr"])

    common_path = train_dir / "common_pretrain_n500_augB.pt"
    if common_path.is_file():
        print(f"[reusing] {common_path}", flush=True)
        common = torch.load(common_path, map_location="cpu", weights_only=False)
    else:
        past = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0) for n in roles.pre]
        common = train_resumable_phase(
            "common_pretrain_n500_augB", cfg, [*past, prepared_day0], common_epochs, train_dir, device,
            input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed, mode="full",
        )
        del past
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    readout = train_resumable_phase(
        "branch_readout_n500_augB", cfg, prepared_day0, ft_epochs, train_dir, device,
        input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed,
        starting_state=common["model"], mode="readout", lr_override=ft_lr,
    )
    branch_path = train_dir / "branch_readout_n500_augB.pt"

    # Yeni model için 500N V9Refs + 320-PCA
    model = V2Model(cfg, day0.D_in, day0.y.shape[1]).to(device).eval().requires_grad_(False)
    model.load_state_dict(readout["model"])
    refs, refs_path = get_or_build_refs(cfg, model, branch_path, out_dir / "refs", device)
    basis, pca_path = fit_or_load_pca320(cfg, model, branch_path, out_dir / "pca320", device)
    assert refs.rate0.shape[0] == 500 and basis.total_components == 320

    summary = {
        "stage": "train_part2_augB",
        "backbone_n": 500,
        "seed": seed,
        "git_hash": git_hash(),
        "augment": cfg["augment"],
        "checkpoints": {
            "common_pretrain": file_info(common_path),
            "branch_readout": file_info(branch_path),
        },
        "refs": file_info(refs_path),
        "pca320": file_info(pca_path),
        "pca_summary": basis.summary(),
        "reports": {"common_pretrain": common["report"], "branch_readout": readout["report"]},
    }
    write_json(train_dir / "part2_training_summary.json", summary)
    print(f"[done] part2 training -> {train_dir / 'part2_training_summary.json'}", flush=True)


def cmd_eval_part2(base_cfg: dict[str, Any], out_dir: Path, base_ckpt: Path, device: torch.device) -> None:
    p1_sum = json.loads((out_dir / "part1_ayar" / "part1_summary.json").read_text(encoding="utf-8"))
    locked_specs = p1_sum["locked_specs_for_part2_and_final"]
    aug_ckpt = out_dir / "part2_train_n500_augB" / "branch_readout_n500_augB.pt"
    cfg_base = make_cfg_500(base_cfg, option_b=False)
    cfg_aug = make_cfg_500(base_cfg, option_b=True)
    roles = session_roles(cfg_base, PRIMATE)
    sessions_list = [(roles.day0, "val"), *((s, "val") for s in roles.tune)]

    p2_dir = out_dir / "part2_ayar"
    p2_dir.mkdir(parents=True, exist_ok=True)

    rows_base, curves_base, meta_base = evaluate_specs(
        cfg_base, base_ckpt, "500n_base", sessions_list, locked_specs,
        refs_dir=DEFAULT_BASE_REFS_DIR, pca_dir=out_dir / "pca320", device=device,
    )
    rows_aug, curves_aug, meta_aug = evaluate_specs(
        cfg_aug, aug_ckpt, "500n_augB", sessions_list, locked_specs,
        refs_dir=out_dir / "refs", pca_dir=out_dir / "pca320", device=device,
    )

    all_rows = rows_base + rows_aug
    sum_base = summarize_by_condition(rows_base, filter_fn=lambda r: not r["is_day0"])
    sum_aug = summarize_by_condition(rows_aug, filter_fn=lambda r: not r["is_day0"])
    d0_base = summarize_by_condition(rows_base, filter_fn=lambda r: r["is_day0"])
    d0_aug = summarize_by_condition(rows_aug, filter_fn=lambda r: r["is_day0"])

    deltas = {}
    for c in sum_base:
        deltas[c] = {
            "ayar_delta_r2": sum_aug[c]["r2"] - sum_base[c]["r2"],
            "ayar_delta_r2_x": sum_aug[c]["r2_x"] - sum_base[c]["r2_x"],
            "ayar_delta_r2_y": sum_aug[c]["r2_y"] - sum_base[c]["r2_y"],
            "worst_delta_r2": sum_aug[c]["worst_r2"] - sum_base[c]["worst_r2"],
            "day0_delta_r2": d0_aug[c]["r2"] - d0_base[c]["r2"],
        }

    summary = {
        "stage": "eval_part2_ayar",
        "git_hash": git_hash(),
        "locked_specs": locked_specs,
        "baseline_ayar": sum_base,
        "augB_ayar": sum_aug,
        "baseline_day0": d0_base,
        "augB_day0": d0_aug,
        "deltas_augB_minus_base": deltas,
        "models": {"500n_base": meta_base, "500n_augB": meta_aug},
        "rerun_cmd": f"uv run python experiments/v2_v9_kalman_aug_study.py eval_part2 --out-dir {out_dir} --device cuda",
    }
    write_csv(p2_dir / "part2_results.csv", all_rows)
    write_json(p2_dir / "part2_summary.json", summary)
    write_json(p2_dir / "part2_heavy_drift_curves.json", {"500n_base": curves_base, "500n_augB": curves_aug})
    print("\n[part2 AYAR DONE] AugB - Base:", flush=True)
    for c, d in deltas.items():
        print(f"  {c:22s}: ΔAYAR={d['ayar_delta_r2']:+.5f} (Δworst={d['worst_delta_r2']:+.4f}, ΔDay0={d['day0_delta_r2']:+.4f})", flush=True)


def cmd_eval_final(base_cfg: dict[str, Any], out_dir: Path, base_ckpt: Path, device: torch.device) -> None:
    p1_sum = json.loads((out_dir / "part1_ayar" / "part1_summary.json").read_text(encoding="utf-8"))
    locked_specs = p1_sum["locked_specs_for_part2_and_final"]
    aug_ckpt = out_dir / "part2_train_n500_augB" / "branch_readout_n500_augB.pt"
    cfg_base = make_cfg_500(base_cfg, option_b=False)
    cfg_aug = make_cfg_500(base_cfg, option_b=True)
    roles = session_roles(cfg_base, PRIMATE)
    sessions_list = [(s, "test") for s in roles.test] + [(s, "test") for s in roles.ext]

    f_dir = out_dir / "part3_final_test_ek"
    f_dir.mkdir(parents=True, exist_ok=True)

    rows_base, curves_base, meta_base = evaluate_specs(
        cfg_base, base_ckpt, "500n_base", sessions_list, locked_specs,
        refs_dir=DEFAULT_BASE_REFS_DIR, pca_dir=out_dir / "pca320", device=device,
        heavy_sessions=("indy_20160630_01", "indy_20161027_03", "indy_20170124_01"),
    )
    rows_aug, curves_aug, meta_aug = evaluate_specs(
        cfg_aug, aug_ckpt, "500n_augB", sessions_list, locked_specs,
        refs_dir=out_dir / "refs", pca_dir=out_dir / "pca320", device=device,
        heavy_sessions=("indy_20160630_01", "indy_20161027_03", "indy_20170124_01"),
    )

    for r in rows_base + rows_aug:
        r["group"] = "TEST" if r["session"] in roles.test else "EK"

    all_rows = rows_base + rows_aug
    agg = {}
    for lbl, rset in (("500n_base", rows_base), ("500n_augB", rows_aug)):
        agg[lbl] = {
            "clean_n6": summarize_by_condition(rset, filter_fn=lambda r: not r["scrambled"]),
            "all_n8": summarize_by_condition(rset),
            "test_n2": summarize_by_condition(rset, filter_fn=lambda r: r["group"] == "TEST"),
            "ek_n6": summarize_by_condition(rset, filter_fn=lambda r: r["group"] == "EK"),
            "scrambled_n2": summarize_by_condition(rset, filter_fn=lambda r: r["scrambled"]),
        }

    summary = {
        "stage": "part3_final_test_ek",
        "git_hash": git_hash(),
        "locked_specs": locked_specs,
        "scrambled_sessions": sorted(SCRAMBLED_SESSIONS),
        "aggregate": agg,
        "models": {"500n_base": meta_base, "500n_augB": meta_aug},
        "rerun_cmd": f"uv run python experiments/v2_v9_kalman_aug_study.py eval_final --out-dir {out_dir} --device cuda",
    }
    write_csv(f_dir / "final_results.csv", all_rows)
    write_json(f_dir / "final_summary.json", summary)
    write_json(f_dir / "final_heavy_drift_curves.json", {"500n_base": curves_base, "500n_augB": curves_aug})
    print("\n[FINAL TEST+EK DONE] Clean (n=6) vs All (n=8):", flush=True)
    for lbl in ("500n_base", "500n_augB"):
        print(f"=== {lbl} ===", flush=True)
        for c in agg[lbl]["clean_n6"]:
            cl = agg[lbl]["clean_n6"][c]
            al = agg[lbl]["all_n8"][c]
            print(f"  {c:22s}: clean_n6={cl['r2']:.5f}(worst={cl['worst_r2']:.4f}) | all_n8={al['r2']:.5f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("part1", "train_part2", "eval_part2", "eval_final", "all"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--base-ckpt", type=Path, default=DEFAULT_BASE_500_CKPT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--smoke-epochs", type=int, default=None)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(args.config)
    device = resolve_device(args.device)

    if args.stage in ("part1", "all"):
        cmd_part1(cfg, args.out_dir, args.base_ckpt, device)
    if args.stage in ("train_part2", "all"):
        cmd_train_part2(cfg, args.out_dir, device, seed=args.seed, smoke_epochs=args.smoke_epochs)
    if args.stage in ("eval_part2", "all"):
        cmd_eval_part2(cfg, args.out_dir, args.base_ckpt, device)
    if args.stage in ("eval_final", "all"):
        cmd_eval_final(cfg, args.out_dir, args.base_ckpt, device)


if __name__ == "__main__":
    main()
