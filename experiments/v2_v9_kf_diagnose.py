"""Bölüm 2a yapısal teşhis (Faz V9): HMM–KF pozitif geri besleme, kovaryans şişmesi, HMM görev döngüsü ve
Δ_s kalıcı bellek zehirlenmesi testi + kalıcı çözüm taraması.

Yalnız izinli veride koşar (Day-0 val + AYAR; TEST/EK yasak, KV6).
Karşılaştırılan yapısal hipotezler (tüm parametreler `configs/v2_v9.yaml` `v9.kf_diag.variants`'tan, KV8):
  1. Katsayı kısma (`q1e-5_base`, `q1e-6_only`, `q1e-7_only`): Q düşürülünce bile ‖Δ_t‖_2 ve tr(P_t)
     zamanla monoton artmaya devam ediyor mu (yapısal kovaryans şişmesi), yoksa doyuma ulaşıyor mu?
  2. HMM görev döngüsü (duty cycle) ve `true_return` sakinleşme süresi: HMM oturumun yüzde kaçını drift
     modunda geçiriyor? Gerçek Day-0'a dönünce ne kadar hızla sakinleşiyor?
  3. NIS → qs pozitif geri beslemesi: `qs(t)` tırmanıp Q_t'yi büyütüyor mu?
  4. Kalıcı çözümler: çıpa sönümleme (`damp_rate`: Δ_{t+1} = (1−λ)Δ_t + λΔ_s + w_t), PSD-koruyucu
     kovaryans tavanı (`p_max`: D·P·D) ve `qs_decay` tek tek ve birlikte.

Çıktılar (koşu klasöründe ve `--out-dir` verilirse orada):
  - `kf_diag_<primat>.md`: 4 yapısal hipotez için özet tablolar
  - `kf_diag_traces_<primat>.png`: 4 panelli zaman serisi (‖Δ_t‖_2, tr(P_t), HMM A_ton & qs, ‖Δ_s‖_2)
  - `kf_best_<primat>.json`: en iyi kararlı KF parametre seti (F7 tarafından otomatik okunabilir)

    uv run python experiments/v2_v9_kf_diagnose.py --config configs/v2_v9.yaml --runs <M koşuları> --primates indy
"""

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_v9_bf_stress import _concat_sessions, _make_conds  # noqa: E402
from experiments.v9_common import Sessions, get_refs, load_model, ms  # noqa: E402
from src.utils.config import apply_overrides, load_config, resolve_device  # noqa: E402
from src.utils.logging import RunLogger  # noqa: E402
from src.v2.data import check_roles, check_v9_sources, crossday_sessions  # noqa: E402
from src.v2.inject import inject  # noqa: E402
from src.v2.metrics import r2_neurobench  # noqa: E402
from src.v2.online_v9 import stream_v9  # noqa: E402
from src.v2.stream_spec_v9 import V9Cond  # noqa: E402


def _slope_per_min(y: np.ndarray) -> float:
    """1 Hz zaman serisinin doğrusal eğimi (birim/dakika)."""
    if y.size < 4 or not np.all(np.isfinite(y)):
        return float("nan")
    t_min = np.arange(y.size, dtype=np.float64) / 60.0
    t_c = t_min - t_min.mean()
    denom = float((t_c * t_c).sum())
    return float((t_c * (y - y.mean())).sum() / max(denom, 1e-12))


def _half_ratio(y: np.ndarray) -> float:
    """İkinci yarı ortalaması / ilk yarı ortalaması (> 1,2 ise monoton artış sürer)."""
    if y.size < 4:
        return float("nan")
    m = y.size // 2
    a = float(np.mean(y[:m]))
    b = float(np.mean(y[m:]))
    return b / max(abs(a), 1e-9)


def _eval_diag(model: Any, pr: Any, start: int, stop: int, conds: list[V9Cond], refs: Any, cfg: dict[str, Any],
               primate: str, cuts: tuple[int, ...], meta: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Akışı koşar; özet satırları + 1 Hz teşhis zaman serilerini döndürür."""
    res = stream_v9(model, pr, start, stop, conds, refs, cfg, primate)
    y = (pr.y[start:stop] * pr.y_sd + pr.y_mu).cpu()                         # [L, D]
    L = y.shape[0]
    act = res.dec["act"].cpu().numpy() > 0.5                                 # [n_dec] skorlanan karar adımları
    if not act.any():
        act = np.ones_like(act, dtype=bool)
    rows: list[dict[str, Any]] = []
    traces: dict[str, np.ndarray] = {}
    dt_s = cfg["time"]["dt_ms"] / 1000.0
    for e, c in enumerate(conds):
        pred = (res.pred[e] * pr.y_sd + pr.y_mu).cpu()                       # [L, D]
        a_ton = res.dec["sig"][e, :, 0].cpu().numpy()[act]                   # [T_dec]
        omega = res.dec["sig"][e, :, 1].cpu().numpy()[act]
        pi0_t = res.dec["sig"][e, :, 3].cpu().numpy()[act]
        dn = res.dec["delta_norm"][e].cpu().numpy()[act]
        ds = res.dec["ds_norm"][e].cpu().numpy()[act]
        tr_p = res.dec["tr_p"][e].cpu().numpy()[act]
        p_max = res.dec["p_max_diag"][e].cpu().numpy()[act]
        qs = res.dec["qs"][e].cpu().numpy()[act]
        qt_sum = res.dec["qt_sum"][e].cpu().numpy()[act]
        bf_g = res.dec["bf_g_sum"][e].cpu().numpy()[act]
        nis = res.dec["nis"][e].cpu().numpy()[act]
        r: dict[str, Any] = {
            **meta,
            "cond": c.name,
            "r2": r2_neurobench(pred, y),
            "delta_norm_end": float(dn[-1]),
            "delta_norm_max": float(np.max(dn)),
            "delta_norm_half_ratio": _half_ratio(dn),
            "delta_norm_slope_min": _slope_per_min(dn),
            "ds_norm_end": float(ds[-1]),
            "ds_norm_max": float(np.max(ds)),
            "tr_p_end": float(tr_p[-1]),
            "tr_p_max": float(np.max(tr_p)),
            "tr_p_half_ratio": _half_ratio(tr_p),
            "tr_p_slope_min": _slope_per_min(tr_p),
            "p_max_diag_end": float(p_max[-1]),
            "qs_max": float(np.max(qs)),
            "qs_end": float(qs[-1]),
            "qt_total": float(np.sum(qt_sum)),
            "bf_g_total": float(np.sum(bf_g)),
            "nis_mean": float(np.mean(nis)),
            "dom_end": float(res.extra["dom"][e]),
            "val_end": float(res.extra["val"][e]),
            "a_ton_mean": float(np.mean(a_ton)),
            "hmm_drift_frac": float(np.mean(a_ton > 0.5)),
            "omega_mean": float(np.mean(omega)),
        }
        if len(cuts) == 1:
            k = max(1, min(L - 1, cuts[0]))
            r["r2_pre"] = r2_neurobench(pred[:k], y[:k])
            r["r2_post"] = r2_neurobench(pred[k:], y[k:])
            r["drop"] = r["r2_pre"] - r["r2_post"]
            cut_s = int(round(k * dt_s))
            if cut_s < a_ton.size:
                post_a = a_ton[cut_s:]
                post_pi0 = pi0_t[cut_s:]
                r["hmm_pre_drift_frac"] = float(np.mean(a_ton[:max(1, cut_s)] > 0.5))
                r["hmm_post_drift_frac"] = float(np.mean(post_a > 0.5))
                calm_idx = np.flatnonzero(post_a < 0.5)
                r["hmm_return_s"] = float(calm_idx[0]) if calm_idx.size > 0 else float("inf")
                pi0_idx = np.flatnonzero(post_pi0 >= 0.5)
                r["hmm_pi0_return_s"] = float(pi0_idx[0]) if pi0_idx.size > 0 else float("inf")
        elif len(cuts) == 2:
            k1 = max(1, min(L - 2, cuts[0]))
            k2 = max(k1 + 1, min(L - 1, cuts[1]))
            r["r2_clean"] = r2_neurobench(pred[:k1], y[:k1])
            r["r2_pre"] = r2_neurobench(pred[k1:k2], y[k1:k2])
            r["r2_post"] = r2_neurobench(pred[k2:], y[k2:])
            r["drop"] = r["r2_pre"] - r["r2_post"]
        rows.append(r)
        if c.name in ("G0L", "BFNone", "BFCalm", "BF", "BFDom"):
            for key, arr in (("delta_norm", dn), ("ds_norm", ds), ("tr_p", tr_p),
                             ("p_max_diag", p_max), ("qs", qs), ("a_ton", a_ton), ("bf_g", bf_g)):
                traces[f"{c.name}:{key}"] = arr.astype(np.float32)
    return rows, traces


def _mean_traces(trace_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not trace_list:
        return {}
    keys = sorted(set().union(*[t.keys() for t in trace_list]))
    out: dict[str, np.ndarray] = {}
    for k in keys:
        arrs = [t[k] for t in trace_list if k in t and t[k].size > 0]
        if not arrs:
            continue
        m_len = min(a.size for a in arrs)
        out[k] = np.mean([a[:m_len] for a in arrs], axis=0)
    return out


def _plot_diag(by_variant: dict[str, dict[str, dict[str, np.ndarray]]], primate: str, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[uyarı] matplotlib grafik çizilemedi: {exc}", flush=True)
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    fig.suptitle(f"V9 HMM–KF–BF Yapısal Teşhis ({primate}) — false_calm (BF) & true_return (HMM)", fontsize=12)
    vnames = list(by_variant.keys())
    colors = plt.cm.tab10(np.linspace(0, 0.9, max(1, len(vnames))))

    # Panel 1: ‖Δ_t‖_2 (false_calm, BF vs G0L)
    ax = axes[0, 0]
    for vn, col in zip(vnames, colors):
        tr = by_variant[vn].get("false_calm", {})
        if "BF:delta_norm" in tr:
            y = tr["BF:delta_norm"]
            ax.plot(np.arange(y.size), y, label=vn, color=col, lw=1.7)
    ref_tr = next((by_variant[v].get("false_calm", {}) for v in vnames if "G0L:delta_norm" in by_variant[v].get("false_calm", {})), {})
    if "G0L:delta_norm" in ref_tr:
        y0 = ref_tr["G0L:delta_norm"]
        ax.plot(np.arange(y0.size), y0, "k--", lw=1.5, label="G0L (sabit q_calm)")
    ax.set_title("1. Ağırlık Normu ‖Δ_t‖₂ (false_calm, BF)")
    ax.set_xlabel("Zaman (s)")
    ax.set_ylabel("‖Δ_t‖₂")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)

    # Panel 2: tr(P_t) (log ölçek, false_calm, BF)
    ax = axes[0, 1]
    for vn, col in zip(vnames, colors):
        tr = by_variant[vn].get("false_calm", {})
        if "BF:tr_p" in tr:
            y = np.maximum(tr["BF:tr_p"], 1e-8)
            ax.semilogy(np.arange(y.size), y, label=vn, color=col, lw=1.7)
    if "G0L:tr_p" in ref_tr:
        y0 = np.maximum(ref_tr["G0L:tr_p"], 1e-8)
        ax.semilogy(np.arange(y0.size), y0, "k--", lw=1.5, label="G0L")
    ax.set_title("2. Kovaryans İzi tr(P_t) — Şişme / Doyum (log)")
    ax.set_xlabel("Zaman (s)")
    ax.set_ylabel("tr(P_t)")
    ax.grid(True, alpha=0.3)

    # Panel 3: HMM A_ton (true_return) ve qs(t) (false_calm)
    ax = axes[1, 0]
    ax2 = ax.twinx()
    plotted_a = False
    for vn, col in zip(vnames, colors):
        tr_fc = by_variant[vn].get("false_calm", {})
        if "BF:qs" in tr_fc:
            y = tr_fc["BF:qs"]
            ax2.plot(np.arange(y.size), y, "--", color=col, alpha=0.75, lw=1.2, label=f"qs:{vn}")
        if not plotted_a:
            tr_tr = by_variant[vn].get("true_return", {})
            if "BF:a_ton" in tr_tr:
                ya = tr_tr["BF:a_ton"]
                ax.plot(np.arange(ya.size), ya, "k-", lw=2.0, label="HMM A_ton (true_return)")
                ax.axvline(ya.size // 2, color="crimson", ls=":", lw=1.5, label="Day-0 dönüş sınırı")
                plotted_a = True
    ax.set_title("3. HMM A_ton (true_return) & NIS→qs Geri Beslemesi")
    ax.set_xlabel("Zaman (s)")
    ax.set_ylabel("A_ton (HMM)")
    ax.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("qs (NIS Q çarpanı)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.5)

    # Panel 4: ‖Δ_s‖_2 (BF kalıcı bellek — false_calm)
    ax = axes[1, 1]
    for vn, col in zip(vnames, colors):
        tr = by_variant[vn].get("false_calm", {})
        if "BF:ds_norm" in tr:
            y = tr["BF:ds_norm"]
            ax.plot(np.arange(y.size), y, label=vn, color=col, lw=1.7)
    ax.set_title("4. Kalıcı Bellek Normu ‖Δ_s‖₂ (Zehirlenme Kontrolü)")
    ax.set_xlabel("Zaman (s)")
    ax.set_ylabel("‖Δ_s‖₂")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _summarize_md(rows: list[dict[str, Any]], primate: str, variants: dict[str, dict[str, Any]],
                  best_name: str) -> str:
    lines = [f"# Faz V9 — HMM / KF / BF Yapısal Teşhis ve Stabilizasyon Raporu ({primate})", ""]
    lines += [
        "## 1. Varyantlar ve Amaçlanan Hipotez Testleri", "",
        "| Varyant | q_drift | damp_rate (λ) | p_max | qs_decay | BF `false_calm` R²_post | BF `true_return` R²_post | ‖Δ_f‖ son | ‖Δ_f‖ 2.yarı/1.yarı | tr(P) son | tr(P) 2.yarı/1.yarı | qs_max | ‖Δ_s‖ son |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for vn, vcfg in variants.items():
        fc_bf = [r for r in rows if r["primate"] == primate and r["variant"] == vn
                 and r["scenario"] == "false_calm" and r["cond"] == "BF"]
        tr_bf = [r for r in rows if r["primate"] == primate and r["variant"] == vn
                 and r["scenario"] == "true_return" and r["cond"] == "BF"]
        m = lambda rs, k: float(np.nanmean([x[k] for x in rs if k in x])) if rs else float("nan")  # noqa: E731
        fmt = lambda v, d=3: f"{v:.{d}f}" if np.isfinite(v) else "—"  # noqa: E731
        mark = " ★" if vn == best_name else ""
        lines.append(
            f"| `{vn}`{mark} | {vcfg.get('q_drift', 1e-5):.0e} | {vcfg.get('damp_rate', 0.0):.0e} | "
            f"{vcfg.get('p_max', 0.0):.0e} | {vcfg.get('qs_decay', 0.0):.0e} | "
            f"{fmt(m(fc_bf, 'r2_post'))} | {fmt(m(tr_bf, 'r2_post'))} | "
            f"{fmt(m(fc_bf, 'delta_norm_end'), 2)} | {fmt(m(fc_bf, 'delta_norm_half_ratio'), 2)} | "
            f"{fmt(m(fc_bf, 'tr_p_end'), 3)} | {fmt(m(fc_bf, 'tr_p_half_ratio'), 2)} | "
            f"{fmt(m(fc_bf, 'qs_max'), 2)} | {fmt(m(fc_bf, 'ds_norm_end'), 2)} |"
        )
    lines.append("")

    # HMM duty cycle & true_return sakinleşme tablosu
    tr_base = [r for r in rows if r["primate"] == primate and r["scenario"] == "true_return" and r["cond"] == "BF"]
    fc_base = [r for r in rows if r["primate"] == primate and r["scenario"] == "false_calm" and r["cond"] == "BF"]
    if tr_base or fc_base:
        lines += ["## 2. HMM Görev Döngüsü (Duty Cycle) ve Day-0 Dönüş Süresi", ""]
        if fc_base:
            pre_d = float(np.nanmean([r.get("hmm_pre_drift_frac", np.nan) for r in fc_base]))
            lines.append(f"- `false_calm` ilk yarı (Day-k): HMM drift modu oranı (`A_ton > 0,5`): **{100 * pre_d:.1f}%**")
        if tr_base:
            pre_d = float(np.nanmean([r.get("hmm_pre_drift_frac", np.nan) for r in tr_base]))
            post_d = float(np.nanmean([r.get("hmm_post_drift_frac", np.nan) for r in tr_base]))
            rets = [r["hmm_return_s"] for r in tr_base if "hmm_return_s" in r]
            fin = [x for x in rets if np.isfinite(x)]
            stuck = sum(not np.isfinite(x) for x in rets)
            ret_s = f"{np.median(fin):.1f} s (medyan)" if fin else "hiç dönmedi"
            lines.append(f"- `true_return` Day-k (ilk 150 s) drift oranı: **{100 * pre_d:.1f}%** → Day-0 dönüşü sonrası (son 150 s) drift oranı: **{100 * post_d:.1f}%**")
            lines.append(f"- Day-0'a geçişten sonra sakinleşmeye (`A_ton < 0,5`) kadar geçen süre: **{ret_s}** (takılı kalan: {stuck}/{len(rets)})")
        lines.append("")

    # Seçilen varyantın tam senaryo/koşul tablosu
    lines += [f"## 3. En İyi Kararlı Varyant (`{best_name}`) — Koşul Karşılaştırması", ""]
    for sc in ("false_calm", "true_return", "abrupt_drop"):
        rs = [r for r in rows if r["primate"] == primate and r["variant"] == best_name and r["scenario"] == sc]
        if not rs:
            continue
        lines += [f"### Senaryo: `{sc}`", "",
                  "| Koşul | R² (tüm) | R² (önce) | R² (sonra) | düşüş | ‖Δ_f‖ | ‖Δ_s‖ | tr(P) | qs_max |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for c in list(dict.fromkeys(r["cond"] for r in rs)):
            rc = [r for r in rs if r["cond"] == c]
            m = lambda k: float(np.nanmean([x[k] for x in rc if k in x]))     # noqa: E731
            lines.append(f"| {c} | {m('r2'):.3f} | {m('r2_pre'):.3f} | {m('r2_post'):.3f} | {m('drop'):+.3f} | "
                         f"{m('delta_norm_end'):.2f} | {m('ds_norm_end'):.2f} | {m('tr_p_end'):.3f} | {m('qs_max'):.2f} |")
        lines.append("")
    return "\n".join(lines)


def _select_best_variant(rows: list[dict[str, Any]], primate: str, variants: dict[str, dict[str, Any]]) -> str:
    """Kararlı (‖Δ_f‖ sınırlı, tr(P) patlamayan) varyantlar arasında en yüksek ortalama BF R²_post'u seçer."""
    best_name, best_score = next(iter(variants)), -1e9
    for vn in variants:
        fc = [r for r in rows if r["primate"] == primate and r["variant"] == vn
              and r["scenario"] == "false_calm" and r["cond"] == "BF"]
        tr = [r for r in rows if r["primate"] == primate and r["variant"] == vn
              and r["scenario"] == "true_return" and r["cond"] == "BF"]
        if not fc:
            continue
        r2_fc = float(np.nanmean([r["r2_post"] for r in fc]))
        r2_tr = float(np.nanmean([r["r2_post"] for r in tr])) if tr else r2_fc
        dn = float(np.nanmean([r["delta_norm_end"] for r in fc]))
        hr = float(np.nanmean([r["tr_p_half_ratio"] for r in fc]))
        # Şişme cezası: ‖Δ‖ > 10 veya tr(P) 2. yarıda 2×'ten fazla büyüyorsa ağır ceza
        pen = 0.0
        if dn > 10.0:
            pen += 0.2 * (dn - 10.0)
        if np.isfinite(hr) and hr > 2.0:
            pen += 0.05 * min(hr - 2.0, 10.0)
        score = 0.5 * (r2_fc + r2_tr) - pen
        if score > best_score:
            best_score, best_name = score, vn
    return best_name


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--primates", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--backbone-tag", default="v8")
    p.add_argument("--max-sessions", type=int, default=0, help="0: tüm AYAR oturumları; >0: hızlı altküme")
    p.add_argument("--out-dir", default="", help="Ek özet/grafik/JSON çıktı klasörü (örn. Drive v9_tablolar)")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    base_cfg = apply_overrides(load_config(a.config), a.set)
    check_roles(base_cfg)
    base_cfg["experiment"]["name"] = f"{base_cfg['experiment']['name']}_kf_diag_{a.backbone_tag}"
    device = resolve_device(base_cfg["experiment"]["device"])
    seeds = a.seeds if a.seeds is not None else base_cfg["experiment"]["tune_seeds"][:1]
    logger = RunLogger(base_cfg, seeds, a.config)
    v9, dt = base_cfg["v9"], base_cfg["time"]["dt_ms"]
    bc = v9["bf_stress"]
    dc = v9["kf_diag"]
    variants: dict[str, dict[str, Any]] = dict(dc["variants"])
    codes = list(bc["conds"])
    max_steps = ms(base_cfg, 1000.0 * float(dc.get("max_s", bc["max_s"])))
    burn = ms(base_cfg, float(v9["burnin_ms"]))
    ret_k = ms(base_cfg, 1000.0 * float(dc.get("return_dayk_s", bc["return_dayk_s"])))
    ret_0 = ms(base_cfg, 1000.0 * float(dc.get("return_day0_s", bc["return_day0_s"])))
    fc_frac = float(bc["false_calm_frac"])
    ab_drop = float(bc["abrupt_drop_frac"])
    ab_calm = float(bc["abrupt_calm_frac"])
    out_dir = Path(a.out_dir) if a.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for primate in a.primates or list(base_cfg["primates"]):
        ss = Sessions(base_cfg, primate, device)
        day0, dayk = crossday_sessions(base_cfg, primate, protocol="tune")
        if a.max_sessions > 0:
            dayk = dayk[: a.max_sessions]
        s0 = ss.session(day0)
        C, D = s0.D_in, s0.y.shape[1]
        va0 = s0.split("val")
        check_v9_sources(base_cfg, primate, day0, "inject", "val")
        raw_traces: dict[str, dict[str, list[dict[str, np.ndarray]]]] = {
            vn: {"false_calm": [], "true_return": [], "abrupt_drop": []} for vn in variants
        }

        for seed in seeds:
            m, _ = load_model(base_cfg, [Path(x) for x in a.runs], v9["ckpt_stage"], primate, seed, C, D, device)
            if m is None:
                print(f"[atla] checkpoint yok: {v9['ckpt_stage']}_{primate}_seed{seed}.pt", flush=True)
                continue
            refs = get_refs(base_cfg, m, ss, seed, a.backbone_tag)
            for vn, vov in variants.items():
                cfg = copy.deepcopy(base_cfg)
                for k_ov, val_ov in vov.items():
                    if k_ov.startswith("cons."):
                        cfg["v9"]["cons"][k_ov.split(".", 1)[1]] = val_ov
                    else:
                        cfg["v9"]["readout"][k_ov] = val_ov
                print(f"\n--- [{primate} s{seed}] varyant: {vn} ({vov}) ---", flush=True)
                for sess_name in dayk:
                    sk = ss.session(sess_name)
                    start_k = min(burn, max(0, sk.x.shape[0] // 10))
                    stop_k = min(sk.x.shape[0], start_k + max_steps)
                    L_k = stop_k - start_k
                    if L_k >= 2 * int(v9["chunk_steps"]):
                        prk = ss.prep(sess_name, sk)
                        conds_fc = _make_conds(cfg, codes, fc_frac)
                        rr, tr_fc = _eval_diag(
                            m, prk, start_k, stop_k, conds_fc, refs, cfg, primate,
                            (int(fc_frac * L_k),),
                            {"primate": primate, "seed": seed, "backbone": a.backbone_tag,
                             "variant": vn, "session": sess_name, "scenario": "false_calm"},
                        )
                        rows += rr
                        raw_traces[vn]["false_calm"].append(tr_fc)
                        bf_r = next((x for x in rr if x["cond"] == "BF"), rr[-1])
                        print(f"  false_calm {sess_name}: BF R²_post={bf_r['r2_post']:.3f} | "
                              f"‖Δ‖={bf_r['delta_norm_end']:.2f} (2/1={bf_r['delta_norm_half_ratio']:.2f}) | "
                              f"tr(P)={bf_r['tr_p_end']:.3f} | qs_max={bf_r['qs_max']:.1f} | ‖Δs‖={bf_r['ds_norm_end']:.2f}",
                              flush=True)
                        del prk
                    k_take = min(sk.x.shape[0], burn + ret_k)
                    d0_take = min(va0.stop - va0.start, ret_0)
                    if k_take > burn + int(v9["chunk_steps"]) and d0_take >= int(v9["chunk_steps"]):
                        scat, cut, ntot = _concat_sessions(f"{sess_name}->day0", sk, slice(0, k_take),
                                                           s0, slice(va0.start, va0.start + d0_take))
                        prc = ss.prep(day0, scat)
                        conds_tr = _make_conds(cfg, codes, -1.0)
                        rr, tr_tr = _eval_diag(
                            m, prc, burn, ntot, conds_tr, refs, cfg, primate,
                            (cut - burn,),
                            {"primate": primate, "seed": seed, "backbone": a.backbone_tag,
                             "variant": vn, "session": sess_name, "scenario": "true_return"},
                        )
                        rows += rr
                        raw_traces[vn]["true_return"].append(tr_tr)
                        del prc
                # abrupt_drop
                L0 = va0.stop - va0.start
                onset = va0.start + int(ab_drop * L0)
                s_inj, _ = inject(s0, "rate_drop", onset, va0.stop, seed, v9, dt)
                pri = ss.prep(day0, s_inj)
                conds_ab = _make_conds(cfg, codes, ab_calm)
                rr, tr_ab = _eval_diag(
                    m, pri, va0.start, va0.stop, conds_ab, refs, cfg, primate,
                    (int(ab_drop * L0), int(ab_calm * L0)),
                    {"primate": primate, "seed": seed, "backbone": a.backbone_tag,
                     "variant": vn, "session": day0, "scenario": "abrupt_drop"},
                )
                rows += rr
                raw_traces[vn]["abrupt_drop"].append(tr_ab)
                del pri
                logger.save_json("results.json", rows)
            del m

        mean_tr = {vn: {sc: _mean_traces(lst) for sc, lst in scs.items()} for vn, scs in raw_traces.items()}
        best_name = _select_best_variant(rows, primate, variants)
        best_payload = {"primate": primate, "backbone": a.backbone_tag, "variant": best_name,
                        "params": variants[best_name]}
        md = _summarize_md(rows, primate, variants, best_name)
        for dest in ([logger.dir] + ([out_dir] if out_dir is not None else [])):
            (dest / f"kf_diag_{primate}.md").write_text(md + "\n", encoding="utf-8")
            (dest / f"kf_best_{primate}.json").write_text(
                json.dumps(best_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            _plot_diag(mean_tr, primate, dest / f"kf_diag_traces_{primate}.png")
        torch.save(mean_tr, logger.dir / f"traces_{primate}.pt")
        print("\n" + md)
    logger.save_json("results.json", rows)
    print(f"koşu klasörü: {logger.dir}")


if __name__ == "__main__":
    main()
