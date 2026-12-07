"""Bölüm 2b hazırlık / kalibrasyon (Faz V9): Seçenek B (niyetle sürülen gizli durum) sanal beyin
kalibrasyonu, inverse-crime (spike istatistikleri) denetimi, 10 s açık döngü kontrolü ve kapalı döngü
geri bildirim kararlılık testi.

Yalnız Day-0 train (uydurma) ve Day-0 val (denetim) üzerinde koşar; TEST/EK kullanılmaz (KV6).
Tüm aday beyinler `configs/v2_v9.yaml` `v9.sim_calib.variants`'tan okunur (KV8).

Denetlenen dört ilke:
  1. Seçenek B: h_{k+1} = A_h h_k + B_h u_k + w_k, log λ_k = C_p(h_k + μ_h) + d_p — A_h / B_h ayrı L2
     düzenlileştirmesi (`ridge_a`, `ridge_b`), hız vs hız+ivme (`use_accel`) ve motor öncülük (`lead_blocks`).
  2. Inverse-crime koruması: beyin seçimi SNN R²'sini büyütmeye göre DEĞİL, gerçek Day-0 val spike
     istatistiklerini (ortalama ateşleme hızı, 20 ms & 100 ms Fano faktörü, kanal kovaryansı, özilinti)
     en iyi koruyan adaya göre yapılır.
  3. 10 saniyelik açık döngü kontrolü: donuk SNN'in sanal maymundaki R²'si gerçek Day-0 val'e yakın olmalı
     (ne zayıf ne de yapay biçimde ~0,95); ek olarak gecikme taraması (`best_lag_ms`) yapay zaman gecikmesi
     olup olmadığını ölçer.
  4. Kapalı döngü kararlılık kontrolü: kaymasız ortamda donuk A sürücüsüyle `plm`, `lqg`, `refit` kullanıcıları
     salınıma / ıraksamaya girmeden hedeflere ulaşabiliyor mu? Seçilen beyinde ek kazanç (K) taraması yapılır.

    uv run python experiments/v2_v9_sim_calibrate.py --config configs/v2_v9.yaml --runs <M koşuları> --primates indy
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v9_common import Sessions, get_refs, load_model  # noqa: E402
from src.utils.config import apply_overrides, load_config, resolve_device  # noqa: E402
from src.utils.logging import RunLogger  # noqa: E402
from src.v2.metrics import r2_neurobench  # noqa: E402
from src.v2.online_v9 import stream_v9  # noqa: E402
from src.v2.sim import (SimSpec, fit_brain_from_cfg, lag_scan_r2, simulate,  # noqa: E402
                        spike_stats_compare)
from src.v2.stream_spec_v9 import parse_cond  # noqa: E402


def _spike_loss(st: dict[str, float]) -> float:
    """Yalnız spike istatistikleri uyumsuzluğu (SNN R²'si GİRMEZ — inverse crime koruması)."""
    def _log_ratio(a: float, b: float) -> float:
        if not (np.isfinite(a) and np.isfinite(b) and a > 1e-6 and b > 1e-6):
            return 2.0
        return abs(math.log(a / b))

    def _safe(v: float, default: float = 1.0) -> float:
        return float(v) if np.isfinite(v) else default

    return (
        abs(math.log(max(st.get("rate_ratio", 1.0), 1e-6)))
        + _log_ratio(st.get("fano20_sim", 1.0), st.get("fano20_real", 1.0))
        + _log_ratio(st.get("fano100_sim", 1.0), st.get("fano100_real", 1.0))
        + _safe(st.get("cov_frob_rel_err", 1.0), 1.0)
        + (1.0 - _safe(st.get("cov_offdiag_corr", 0.0), 0.0))
        + 2.0 * abs(_safe(st.get("ac1_sim", 0.0), 0.0) - _safe(st.get("ac1_real", 0.0), 0.0))
    )


def _health_tag(r2_sim: float, r2_real: float) -> str:
    if not np.isfinite(r2_sim):
        return "HATA"
    if r2_sim > min(0.92, r2_real + 0.12):
        return "UYARI:yapay_temiz"
    if r2_sim < max(0.35, r2_real - 0.25):
        return "UYARI:sinyal_zayif"
    return "SAGLIKLI"


def _plot_calib(primate: str, best_name: str, n_real: torch.Tensor, n_sim: torch.Tensor,
                y_real: torch.Tensor, pred_real: torch.Tensor, pred_sim: torch.Tensor,
                cursor: torch.Tensor, target: torch.Tensor, dt_ms: float, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[uyarı] matplotlib grafik çizilemedi: {exc}", flush=True)
        return

    from src.v2.wm import block_sum

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    fig.suptitle(f"V9 Sanal Beyin (Seçenek B) Kalibrasyon Denetimi — {primate} ({best_name})", fontsize=12)

    # Panel 1: Gerçek vs Simüle kanal ateşleme hızı (Hz)
    ax = axes[0, 0]
    hz = 1000.0 / dt_ms
    rr = (n_real.double().mean(0) * hz).cpu().numpy()
    rs = (n_sim.double().mean(0) * hz).cpu().numpy()
    lim = max(float(rr.max()), float(rs.max()), 1.0) * 1.05
    ax.scatter(rr, rs, s=18, alpha=0.75, color="#2563eb")
    ax.plot([0, lim], [0, lim], "k--", lw=1.2, label="y = x")
    ax.set_title("1. Kanal Ateşleme Hızları: Gerçek vs Simüle (Hz)")
    ax.set_xlabel("Gerçek Day-0 val (Hz)")
    ax.set_ylabel("Simüle (Hz)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel 2: Kanal kovaryansı özdeğer spektrumu (20 ms blok)
    ax = axes[0, 1]
    br, bs = block_sum(n_real.double().cpu(), 5), block_sum(n_sim.double().cpu(), 5)
    brc, bsc = br - br.mean(0), bs - bs.mean(0)
    er = torch.linalg.eigvalsh((brc.T @ brc) / max(1, brc.shape[0] - 1)).flip(0).numpy()
    es = torch.linalg.eigvalsh((bsc.T @ bsc) / max(1, bsc.shape[0] - 1)).flip(0).numpy()
    k = min(25, er.size)
    ax.semilogy(np.arange(1, k + 1), np.maximum(er[:k], 1e-6), "k-o", ms=4, lw=1.6, label="Gerçek Day-0 val")
    ax.semilogy(np.arange(1, k + 1), np.maximum(es[:k], 1e-6), "-s", ms=4, lw=1.6, color="#ea580c", label=f"Simüle ({best_name})")
    ax.set_title("2. Kanal Kovaryansı Özdeğer Spektrumu (İlk 25)")
    ax.set_xlabel("Bileşen #")
    ax.set_ylabel("Özdeğer (log)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel 3: 10 saniyelik açık döngü hız izi (x bileşeni)
    ax = axes[1, 0]
    n10 = min(int(round(10000.0 / dt_ms)), y_real.shape[0], pred_real.shape[0], pred_sim.shape[0])
    t_s = np.arange(n10) * dt_ms / 1000.0
    ax.plot(t_s, y_real[:n10, 0].cpu().numpy(), "k-", lw=1.5, alpha=0.85, label="Gerçek hız (v_x)")
    ax.plot(t_s, pred_real[:n10, 0].cpu().numpy(), "-", lw=1.1, alpha=0.75, color="#16a34a", label="Donuk SNN (gerçek veri)")
    ax.plot(t_s, pred_sim[:n10, 0].cpu().numpy(), "-", lw=1.1, alpha=0.85, color="#2563eb", label=f"Donuk SNN ({best_name})")
    ax.set_title("3. 10 s Açık Döngü Kontrolü (Donuk SNN, v_x)")
    ax.set_xlabel("Zaman (s)")
    ax.set_ylabel("Standart Hız")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Kapalı döngü imleç yörüngesi (ilk 20 s, PLM + donuk A)
    ax = axes[1, 1]
    n20 = min(int(round(20000.0 / dt_ms)), cursor.shape[0])
    c_np = cursor[:n20].cpu().numpy()
    t_np = target[:n20].cpu().numpy()
    ax.plot(c_np[:, 0], c_np[:, 1], "-", lw=1.0, alpha=0.85, color="#2563eb", label="İmleç yolu")
    # benzersiz hedefler
    chg = np.concatenate([[0], np.flatnonzero(np.linalg.norm(t_np[1:] - t_np[:-1], axis=1) > 1e-3) + 1])
    ax.scatter(t_np[chg, 0], t_np[chg, 1], s=70, facecolors="none", edgecolors="crimson", lw=1.8, label="Hedefler")
    ax.set_title("4. Kapalı Döngü İmleç Yörüngesi (20 s, PLM, Donuk A)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _summarize_md(primate: str, r2_real_10: float, r2_real_full: float, lag_real: float,
                  open_rows: list[dict[str, Any]], closed_rows: list[dict[str, Any]],
                  gain_rows: list[dict[str, Any]], best_name: str) -> str:
    fmt = lambda v, d=3: f"{v:.{d}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"  # noqa: E731
    lines = [
        f"# Faz V9 — Sanal Beyin (Seçenek B) Kalibrasyon ve Kararlılık Raporu ({primate})", "",
        f"- **Gerçek Day-0 val referansı (donuk SNN A):** 10 s R² = **{r2_real_10:.3f}**, "
        f"tam dilim R² = **{r2_real_full:.3f}** (tepe gecikme: {lag_real:+.0f} ms)",
        f"- **Spike istatistiklerine göre seçilen beyin (inverse-crime korumalı):** **`{best_name}`**", "",
        "## 1. Spike İstatistikleri & 10 s Açık Döngü Kontrolü", "",
        "| Aday | Mod | ρ(A) | Öncülük | Hız oranı | Hız r | Fano20 (gerçek→sim) | Fano100 (gerçek→sim) | Kov r | Kov Frob hata | AC1 (g→s) | Spike kaybı | 10 s R² | 60 s R² | En iyi R² @ lag | Durum |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in open_rows:
        mark = " ★" if r["variant"] == best_name else ""
        lines.append(
            f"| `{r['variant']}`{mark} | {r['mode']} | {fmt(r['rho_a'], 2)} | {int(r['lead_blocks'])*20} ms | "
            f"{fmt(r['rate_ratio'], 2)} | {fmt(r['rate_corr'], 3)} | "
            f"{fmt(r['fano20_real'], 2)}→{fmt(r['fano20_sim'], 2)} | "
            f"{fmt(r['fano100_real'], 2)}→{fmt(r['fano100_sim'], 2)} | "
            f"{fmt(r['cov_offdiag_corr'], 3)} | {fmt(r['cov_frob_rel_err'], 2)} | "
            f"{fmt(r['ac1_real'], 2)}→{fmt(r['ac1_sim'], 2)} | {fmt(r['spike_loss'], 2)} | "
            f"{fmt(r['r2_10s'])} | {fmt(r['r2_full'])} | {fmt(r['r2_best'])} @ {r['best_lag_ms']:+.0f} ms | {r['health']} |"
        )
    lines += [
        "", "## 2. Kapalı Döngü Kararlılık Denetimi (Kaymasız, Donuk A Sürüyor)", "",
        "| Aday | Kullanıcı | hedef/dk | edinme s | timeout % | yol verim. | aşım % | salınım Hz | max r (mm) | ort. mesafe (mm) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in closed_rows:
        lines.append(
            f"| `{r['variant']}` | {r['user']} | {fmt(r['hits_per_min'], 2)} | {fmt(r['acq_s'], 2)} | "
            f"{fmt(100.0 * r['timeout_frac'], 1)}% | {fmt(r['path_efficiency'], 2)} | "
            f"{fmt(100.0 * r['overshoot_rate'], 1)}% | {fmt(r['oscillation_hz'], 2)} | "
            f"{fmt(r['cursor_max_r_mm'], 1)} | {fmt(r['mean_dist_mm'], 1)} |"
        )
    if gain_rows:
        lines += [
            "", f"## 3. Seçilen Beyinde (`{best_name}`) Geri Bildirim Kazancı (K) Kararlılık Taraması (PLM & LQG)", "",
            "| Kullanıcı | Kazanç K | hedef/dk | edinme s | timeout % | yol verim. | aşım % | max r (mm) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in gain_rows:
            lines.append(
                f"| {r['user']} | {r['gain']:.2f} | {fmt(r['hits_per_min'], 2)} | {fmt(r['acq_s'], 2)} | "
                f"{fmt(100.0 * r['timeout_frac'], 1)}% | {fmt(r['path_efficiency'], 2)} | "
                f"{fmt(100.0 * r['overshoot_rate'], 1)}% | {fmt(r['cursor_max_r_mm'], 1)} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--primates", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--backbone-tag", default="v8")
    p.add_argument("--out-dir", default="", help="Ek özet/grafik/JSON çıktı klasörü")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = apply_overrides(load_config(a.config), a.set)
    cfg["experiment"]["name"] = f"{cfg['experiment']['name']}_sim_calib_{a.backbone_tag}"
    device = resolve_device(cfg["experiment"]["device"])
    seeds = a.seeds if a.seeds is not None else cfg["experiment"]["tune_seeds"][:1]
    logger = RunLogger(cfg, seeds, a.config)
    v9, dt = cfg["v9"], cfg["time"]["dt_ms"]
    cc = v9["sim_calib"]
    variants: dict[str, dict[str, Any]] = dict(cc["variants"])
    open_s = float(cc["open_seconds"])
    closed_s = float(cc["closed_seconds"])
    closed_users = list(cc["closed_users"])
    gain_sweep = [float(x) for x in cc["gain_sweep"]]
    out_dir = Path(a.out_dir) if a.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, Any] = {}
    for primate in a.primates or list(cfg["primates"]):
        ss = Sessions(cfg, primate, device)
        s0 = ss.session(ss.roles.day0)
        C, D = s0.D_in, s0.y.shape[1]
        seed = int(seeds[0])
        m, _ = load_model(cfg, [Path(x) for x in a.runs], v9["ckpt_stage"], primate, seed, C, D, device)
        if m is None:
            print(f"[atla] checkpoint yok: {v9['ckpt_stage']}_{primate}_seed{seed}.pt", flush=True)
            continue
        refs = get_refs(cfg, m, ss, seed, a.backbone_tag)
        pr0 = ss.prep(ss.roles.day0)
        tr, va = s0.split("train"), s0.split("val")
        ch = int(v9["chunk_steps"])
        n_open = min(va.stop - va.start, int(round(open_s * 1000.0 / dt)))
        n_open = max(ch * 2, (n_open // ch) * ch)
        warm = min(ch, n_open // 4)                                          # 1 s başlangıç ısınması
        n10 = min(int(round(10000.0 / dt)), n_open - warm)

        # 0. Gerçek Day-0 val referansı (donuk SNN A)
        A0 = [parse_cond("A", cfg)]
        res_real = stream_v9(m, pr0, va.start, va.start + n_open, A0, refs, cfg, primate)
        pred_real = res_real.pred[0].cpu()                                   # [n_open, D]
        y_real = pr0.y[va.start: va.start + n_open].cpu()                    # [n_open, D]
        n_real = pr0.counts[va.start: va.start + n_open].cpu()               # [n_open, C]
        r2_real_10 = r2_neurobench(pred_real[warm: warm + n10], y_real[warm: warm + n10])
        r2_real_full = r2_neurobench(pred_real[warm:], y_real[warm:])
        lag_real = lag_scan_r2(pred_real[warm:], y_real[warm:], dt)["best_lag_ms"]
        print(f"\n=== [{primate} s{seed}] Gerçek Day-0 val donuk A: 10s R²={r2_real_10:.3f}, "
              f"tam R²={r2_real_full:.3f}, lag={lag_real:+.0f} ms ===", flush=True)

        open_rows: list[dict[str, Any]] = []
        closed_rows: list[dict[str, Any]] = []
        sim_cache: dict[str, dict[str, Any]] = {}
        brains: dict[str, Any] = {}
        sp_open = SimSpec.make(cfg, seconds=n_open * dt / 1000.0)
        sp_closed = SimSpec.make(cfg, seconds=closed_s)
        sim_seed = int(v9["sim"]["seeds"][0]) + 1000 * seed

        for vn, vov in variants.items():
            brain = fit_brain_from_cfg(refs.wm, pr0.z[tr], pr0.counts[tr], pr0.y[tr], refs.sensor.J, cfg, override=vov)
            brains[vn] = brain
            # 1. Açık döngü (gerçek Day-0 val hızıyla sürülür)
            o = simulate(m, refs, brain, cfg, primate, A0, "plm", sp_open, sim_seed, pr0.y_mu, pr0.y_sd,
                         drive=0, intent_seq=y_real)
            n_sim = o["counts"][:n_open]
            p_sim = o["pred"][:n_open, 0]
            stats = spike_stats_compare(n_real[warm:], n_sim[warm:], dt_ms=dt, block_steps=brain.step, long_steps=25)
            r2_10 = r2_neurobench(p_sim[warm: warm + n10], y_real[warm: warm + n10])
            lscan = lag_scan_r2(p_sim[warm:], y_real[warm:], dt_ms=dt)
            sloss = _spike_loss(stats)
            health = _health_tag(lscan["r2_zero"], r2_real_full)
            orow = {
                "primate": primate, "seed": seed, "variant": vn, "mode": brain.mode,
                "rho_a": brain.rho_a, "lead_blocks": brain.lead_blocks, "params": vov,
                **stats, "spike_loss": sloss,
                "r2_10s": r2_10, "r2_full": lscan["r2_zero"], "r2_best": lscan["r2_best"],
                "best_lag_ms": lscan["best_lag_ms"], "health": health,
            }
            open_rows.append(orow)
            print(f"  [açık] {vn:18s} | rate={stats['rate_ratio']:.2f} r={stats['rate_corr']:.3f} | "
                  f"F20={stats['fano20_sim']:.2f} cov_r={stats['cov_offdiag_corr']:.3f} loss={sloss:.2f} | "
                  f"10s R²={r2_10:.3f} 60s R²={lscan['r2_zero']:.3f} (best {lscan['r2_best']:.3f}@{lscan['best_lag_ms']:+.0f}ms) [{health}]",
                  flush=True)

            # 2. Kapalı döngü kararlılık kontrolü (kaymasız, donuk A sürüyor)
            plm_out = None
            for uk in closed_users:
                oc = simulate(m, refs, brain, cfg, primate, A0, uk, sp_closed, sim_seed, pr0.y_mu, pr0.y_sd, drive=0)
                st_c = oc["stability"]
                crow = {
                    "primate": primate, "seed": seed, "variant": vn, "user": uk,
                    "hits_per_min": oc["hits_per_min"], "acq_s": oc["acq_s"], **st_c,
                }
                closed_rows.append(crow)
                if uk == "plm":
                    plm_out = oc
                print(f"    [kapalı {uk:5s}] hits/dk={oc['hits_per_min']:.1f} acq={oc['acq_s']:.2f}s "
                      f"timeout={100*st_c['timeout_frac']:.0f}% eff={st_c['path_efficiency']:.2f} "
                      f"max_r={st_c['cursor_max_r_mm']:.0f}mm", flush=True)
            sim_cache[vn] = {"n_sim": n_sim, "p_sim": p_sim, "plm": plm_out}

        # Anti-inverse-crime seçim: öncelikle causal_mlp_lds (yoksa latent_driven) adayları içinde,
        # ıraksamayan ve en düşük spike_loss'a sahip olan (SNN R²'si seçime GİRMEZ!)
        plm_rmax = {r["variant"]: r["cursor_max_r_mm"] for r in closed_rows if r["user"] == "plm"}
        pref_mode = "causal_mlp_lds" if any(r["mode"] == "causal_mlp_lds" for r in open_rows) else "latent_driven"
        cands = [r for r in open_rows if r["mode"] == pref_mode and plm_rmax.get(r["variant"], 0.0) < 500.0]
        if not cands:
            cands = [r for r in open_rows if r["mode"] == pref_mode] or open_rows
        best_row = min(cands, key=lambda r: r["spike_loss"])
        best_name = str(best_row["variant"])

        # 3. Seçilen beyinde kazanç K kararlılık taraması (PLM & LQG)
        gain_rows: list[dict[str, Any]] = []
        best_brain = brains[best_name]
        for uk in ("plm", "lqg"):
            for gn in gain_sweep:
                og = simulate(m, refs, best_brain, cfg, primate, A0, uk, sp_closed, sim_seed, pr0.y_mu, pr0.y_sd,
                              drive=0, gain=gn)
                gain_rows.append({
                    "primate": primate, "seed": seed, "variant": best_name, "user": uk, "gain": gn,
                    "hits_per_min": og["hits_per_min"], "acq_s": og["acq_s"], **og["stability"],
                })

        md = _summarize_md(primate, r2_real_10, r2_real_full, lag_real, open_rows, closed_rows, gain_rows, best_name)
        best_payload = {
            "primate": primate, "backbone": a.backbone_tag, "variant": best_name,
            "selection_rule": f"min spike_loss among non-divergent {pref_mode} candidates (no SNN R2 tuning)",
            "r2_real_10s": r2_real_10, "r2_real_full": r2_real_full,
            "r2_sim_10s": best_row["r2_10s"], "r2_sim_full": best_row["r2_full"],
            "best_lag_ms": best_row["best_lag_ms"], "spike_loss": best_row["spike_loss"],
            "brain": variants[best_name],
        }
        for dest in ([logger.dir] + ([out_dir] if out_dir is not None else [])):
            (dest / f"sim_calib_{primate}.md").write_text(md + "\n", encoding="utf-8")
            (dest / f"sim_best_brain_{primate}.json").write_text(
                json.dumps(best_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            bc_ = sim_cache[best_name]
            _plot_calib(
                primate, best_name, n_real[warm:], bc_["n_sim"][warm:],
                y_real[warm:], pred_real[warm:], bc_["p_sim"][warm:],
                bc_["plm"]["cursor"], bc_["plm"]["target"], dt, dest / f"sim_calib_{primate}.png",
            )
        all_results[primate] = {"open": open_rows, "closed": closed_rows, "gain_sweep": gain_rows, "best": best_payload}
        print("\n" + md)
        del m
    logger.save_json("results.json", all_results)
    print(f"koşu klasörü: {logger.dir}")


if __name__ == "__main__":
    main()
