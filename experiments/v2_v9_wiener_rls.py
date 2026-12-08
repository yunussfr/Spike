"""Faz V9 günler arası doğrusal tabanlar: Wiener / Ridge, G0 + Wiener ve 500 ms gecikmeli Wiener + RLS.

F6 ile birebir aynı protokolde (4 ms kutu, 80/10/10 bölme, `align_channels: true`, ÖN + Day-0 eğitimi,
Loco Day-0 = `loco_20170214_02`, aynı `G0` modülü, 500 ms = 125 adım gecikmeli prequential güncelleme,
`r2_neurobench` fiziksel ölçek) doğrusal dekoderlerin sınırını ölçer.

KV6 uyumu:
  - Tüm hiperparametreler (`K`, `ridge λ`, RLS `lam` ve `p0`) YALNIZ `AYAR` oturumlarının `val` diliminde
    seçilir; `TEST` ve `EK` oturumlarının `test` diliminde seçilen ayarlarla tek sefer koşulur.
  - RLS kesin nedensel ve prequential'dir: her adımda önce tahmin (`v̂(t) = φ(t)·W(t)`), sonra 500 ms
    gecikmeli etiket (`t − d`) ile gecikme telafili yenilik (`y(t−d) − φ(t−d)·W(t)`) güncellemesi yapılır.

Kullanım:
    uv run python experiments/v2_v9_wiener_rls.py --config configs/v2_v9.yaml --out runs/colab_v9/v9_tablolar/wiener_rls
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_ceiling import block_features  # noqa: E402
from experiments.v9_common import Sessions, ms  # noqa: E402
from src.utils.config import apply_overrides, load_config, resolve_device  # noqa: E402
from src.utils.logging import RunLogger  # noqa: E402
from src.v2.data import check_time, crossday_sessions  # noqa: E402
from src.v2.input_v9 import G0Ref, g0_apply, g0_block, g0_ref  # noqa: E402
from src.v2.metrics import r2_neurobench  # noqa: E402


def _clip_x(z: torch.Tensor, clip: float) -> torch.Tensor:
    """z: [T, C] → clip * tanh(z / clip) (SNN omurgasının gördüğü x_in ile özdeş)."""
    return clip * torch.tanh(z / clip)


def build_g0_ref(ss: Sessions, cfg: dict[str, Any]) -> G0Ref:
    """Day-0 train + ÖN train dilimlerinden V9 G0Ref üretir (src/v2/refs_v9.py ile aynı)."""
    dt = float(cfg["time"]["dt_ms"])
    v9 = cfg["v9"]
    g0B = ms(cfg, float(v9["g0"]["block_ms"]))
    pr0 = ss.prep(ss.roles.day0)
    tr0 = ss.session(ss.roles.day0).split("train")
    pres = [ss.prep(n).z[ss.session(n).split("train")] for n in ss.roles.pre]
    return g0_ref(pr0.z[tr0].cpu(), [p.cpu() for p in pres], g0B, dt, v9)


@torch.no_grad()
def apply_g0_stream(z: torch.Tensor, ref: G0Ref, sl: slice, cfg: dict[str, Any]) -> torch.Tensor:
    """z: [N, C] üzerinde `burnin_ms` öncesinden `sl.stop`'a kadar nedensel G0 uygular.

    Dönen tensör `[N, C]` şeklindedir; `max(0, sl.start - burnin)` öncesindeki adımlar ham `clip(z)`,
    sonrasındaki tüm adımlar `clip(g0_apply(z))` içerir (online_v9.py ile aynı blok güncellemesi).
    """
    clip = float(cfg["encoder"]["clip"])
    v9 = cfg["v9"]
    g0B = ms(cfg, float(v9["g0"]["block_ms"]))
    burn = ms(cfg, float(cfg["online"]["burnin_ms"]))
    ls_floor = float(v9["g0"]["ls_floor"])
    t0 = max(0, sl.start - burn)
    t1 = sl.stop

    out = _clip_x(z, clip).clone()                                           # [N, C]
    C = z.shape[1]
    z_cpu = z.detach().cpu()
    m = ref.m0.unsqueeze(0).clone()                                          # [1, C]
    l = torch.log(ref.v0.clamp(min=ls_floor)).unsqueeze(0).clone()           # [1, C]
    Pm = ref.P0m.unsqueeze(0).clone()                                        # [1, C]
    Pl = ref.P0l.unsqueeze(0).clone()                                        # [1, C]
    m0 = ref.m0.unsqueeze(0)                                                 # [1, C]
    l0 = torch.log(ref.v0.clamp(min=ls_floor)).unsqueeze(0)                  # [1, C]
    kick = torch.zeros(1, 1)
    one = torch.ones(())

    g0_sum = torch.zeros(1, C)
    g0_sq = torch.zeros(1, C)
    g0_n = 0
    buf = torch.empty(t1 - t0, C)
    for k in range(t1 - t0):
        u = z_cpu[t0 + k : t0 + k + 1]                                       # [1, C]
        u_g0, _, _ = g0_apply(u, m, l, m0, l0)
        buf[k] = _clip_x(u_g0[0], clip)
        g0_sum.add_(u)
        g0_sq.add_((u - m).pow(2))
        g0_n += 1
        if g0_n == g0B:
            m, l, Pm, Pl = g0_block(m, l, Pm, Pl, g0_sum / g0B, g0_sq / g0B, ref, g0B, kick, ls_floor, one)
            g0_sum.zero_()
            g0_sq.zero_()
            g0_n = 0
    out[t0:t1] = buf.to(out.device)
    return out


def _cumsum(x: torch.Tensor) -> torch.Tensor:
    """x: [N, C] → kümülatif toplam cs: [N+1, C] float64 (CPU)."""
    xd = x.detach().cpu().double()
    cs = torch.zeros(len(xd) + 1, xd.shape[1], dtype=torch.float64)
    cs[1:] = torch.cumsum(xd, dim=0)
    return cs


def fit_wiener_gram(
    seqs: list[tuple[torch.Tensor, torch.Tensor, slice]],
    w: int,
    K: int,
    chunk: int,
    device: torch.device | None = None,
    min_sd: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Birden çok oturumun train diliminden standartlaştırılmış Wiener Gram matrisi (G, B) ve (mu, inv_sd) üretir.

    Eğitimde sabit/ölü olan (sd < min_sd) özniteliklerde inv_sd = 0 yapılır (G0/RLS'de 1e8 patlamasını önler).
    seqs: [(x [N, C], y_phys [N, 2], train_slice), ...]
    → (G [F+1, F+1], B [F+1, 2], mu [F], inv_sd [F]) float64 (CPU).
    """
    C = seqs[0][0].shape[1]
    F = K * C
    washout = K * w
    dev = device if device is not None else torch.device("cpu")

    # 1. Geçiş: eğitim istatistikleri (mu, inv_sd)
    S1 = torch.zeros(F, dtype=torch.float64)
    S2 = torch.zeros(F, dtype=torch.float64)
    n_tot = 0
    css = [_cumsum(x) for x, _, _ in seqs]
    for cs, (_, _, tr) in zip(css, seqs):
        trw = slice(tr.start + washout, tr.stop)
        if trw.stop <= trw.start:
            continue
        for i in range(trw.start, trw.stop, chunk):
            p = slice(i, min(i + chunk, trw.stop))
            X = block_features(cs, p, w, K)                                  # [r, F]
            S1 += X.sum(0)
            S2 += (X * X).sum(0)
            n_tot += p.stop - p.start
    mu = S1 / max(1, n_tot)
    sd = (S2 / max(1, n_tot) - mu * mu).clamp(min=0.0).sqrt()
    inv_sd = torch.where(sd >= float(min_sd), 1.0 / sd.clamp(min=float(min_sd)), torch.zeros_like(sd))

    # 2. Geçiş: normal denklemler G = ZᵀZ, B = Zᵀy (GPU varsa orada float64 biriktir)
    G = torch.zeros(F + 1, F + 1, dtype=torch.float64, device=dev)           # [F+1, F+1]
    B = torch.zeros(F + 1, 2, dtype=torch.float64, device=dev)               # [F+1, 2]
    for cs, (_, y_phys, tr) in zip(css, seqs):
        yd = y_phys.detach().cpu().double()
        trw = slice(tr.start + washout, tr.stop)
        if trw.stop <= trw.start:
            continue
        for i in range(trw.start, trw.stop, chunk):
            p = slice(i, min(i + chunk, trw.stop))
            X = block_features(cs, p, w, K)
            Z = torch.cat([(X - mu) * inv_sd, torch.ones(p.stop - p.start, 1, dtype=torch.float64)], dim=1).to(dev)
            yp = yd[p].to(dev)
            G.addmm_(Z.T, Z)
            B.addmm_(Z.T, yp)
    return G.cpu(), B.cpu(), mu, inv_sd


def solve_ridge(G: torch.Tensor, B: torch.Tensor, lam: float) -> torch.Tensor:
    """(G + λI) W = B (bias düzenlenmez) → W [F+1, 2] float64."""
    reg = lam * torch.eye(G.shape[0], dtype=torch.float64)
    reg[-1, -1] = 0.0
    return torch.linalg.solve(G + reg, B)


def slice_design(x: torch.Tensor, sl: slice, w: int, K: int, mu: torch.Tensor, inv_sd: torch.Tensor) -> torch.Tensor:
    """x: [N, C] üzerinde `sl` diliminin standartlaştırılmış tasarım matrisi Z: [T, F+1] float32 (düşük RAM)."""
    cs = _cumsum(x)
    T = sl.stop - sl.start
    F = mu.shape[0]
    out = torch.empty(T, F + 1, dtype=torch.float32)
    out[:, -1] = 1.0
    step = 20000
    for i in range(0, T, step):
        p = slice(sl.start + i, min(sl.start + i + step, sl.stop))
        X = block_features(cs, p, w, K)                                      # [r, F] float64
        out[i : i + (p.stop - p.start), :F] = ((X - mu) * inv_sd).float()
    return out


@torch.no_grad()
def run_delayed_rls(
    Z: torch.Tensor,
    Y: torch.Tensor,
    W0: torch.Tensor,
    delay_steps: int,
    lam: float,
    p0: float,
    device: torch.device,
    sym_every: int = 500,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """500 ms gecikmeli, kesin nedensel ve prequential adım-adım RLS (GPU bellek dostu parçalı akış).

    Z: [T, M] tasarım matrisi (son sütun 1.0 bias), Y: [T, D] gerçek hedef (fiziksel ölçek),
    W0: [M, D] başlangıç ağırlıkları, delay_steps: d (125 adım = 500 ms), lam: unutma faktörü (≤ 1.0),
    p0: başlangıç kovaryansı P_0 = p0·I.
    → pred [T, D] float32 (CPU).
    """
    T, M = Z.shape
    D = Y.shape[1]
    W = W0.to(device=device, dtype=dtype).clone()                            # [M, D]
    P = torch.eye(M, device=device, dtype=dtype) * float(p0)                 # [M, M]
    pred = torch.empty(T, D, dtype=torch.float32)                            # [T, D] CPU
    inv_lam = 1.0 / float(lam)

    # Parçalı GPU aktarımı: büyük Loco oturumlarında VRAM/RAM taşmasını önler
    blk = 4096
    for s0 in range(0, T, blk):
        s1 = min(T, s0 + blk)
        z_cur = Z[s0:s1].to(device=device, dtype=dtype)                      # [b, M]
        o0 = max(0, s0 - delay_steps)
        o1 = max(0, s1 - delay_steps)
        z_old = Z[o0:o1].to(device=device, dtype=dtype) if o1 > o0 else None
        y_old = Y[o0:o1].to(device=device, dtype=dtype) if o1 > o0 else None
        p_blk = torch.empty(s1 - s0, D, device=device, dtype=dtype)
        for j in range(s1 - s0):
            t = s0 + j
            p_blk[j] = torch.mv(W.T, z_cur[j])                               # prequential: güncellemeden önce skor
            if t >= delay_steps:
                oi = (t - delay_steps) - o0
                phi = z_old[oi]                                              # [M]
                e = y_old[oi] - torch.mv(W.T, phi)                           # [D] gecikme telafili yenilik
                p = torch.mv(P, phi)                                         # [M]
                denom = float(lam) + torch.dot(phi, p)
                k = p / denom.clamp(min=1e-12)                               # [M]
                W.addr_(k, e)
                P.addr_(k, p, alpha=-1.0)
                if lam < 1.0:
                    P.mul_(inv_lam)
                if sym_every > 0 and (t + 1) % sym_every == 0:
                    P.copy_(0.5 * (P + P.T))
        pred[s0:s1] = p_blk.float().cpu()
    return pred


def _phys_y(ss: Sessions, name: str) -> torch.Tensor:
    """Oturumun fiziksel ölçekli hız hedefi y: [N, 2] float32 (CPU)."""
    pr = ss.prep(name)
    return (pr.y * pr.y_sd + pr.y_mu).cpu()


def _prep_x_raw_and_g0(
    ss: Sessions, name: str, sl: slice, ref: G0Ref, cfg: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """→ (x_frozen [N, C], x_g0 [N, C], y_sl [T, 2])."""
    pr = ss.prep(name)
    clip = float(cfg["encoder"]["clip"])
    x_fr = _clip_x(pr.z.cpu(), clip)
    x_g0 = apply_g0_stream(pr.z.cpu(), ref, sl, cfg)
    y_sl = (pr.y[sl] * pr.y_sd + pr.y_mu).cpu()
    return x_fr, x_g0, y_sl


def run_primate(
    cfg: dict[str, Any],
    primate: str,
    device: torch.device,
    rls_dtype: torch.dtype | None,
    locked_sel: dict[str, Any] | None = None,
    eval_protos: list[tuple[str, str]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Tek primat için: (1) AYAR val seçimi (KV6; veya kilitli sel), (2) AYAR + TEST + EK değerlendirmesi."""
    dt = check_time(cfg)
    wc = cfg["v9"]["wiener_rls"]
    w = ms(cfg, float(wc["block_ms"]))
    delay_steps = ms(cfg, float(cfg["v9"]["readout"]["delay_ms"]))
    chunk = int(wc["chunk"])
    sym_every = int(wc["sym_every"])
    k_grid = [int(k) for k in wc["n_blocks_grid"]]
    ridge_grid = [float(r) for r in wc["ridge_grid"]]
    lam_grid = [float(l) for l in wc["rls_lam_grid"]]
    p0_grid = [float(p) for p in wc["rls_p0_grid"]]
    clip = float(cfg["encoder"]["clip"])
    min_sd = float(wc.get("min_feat_sd", 1e-4))

    ss = Sessions(cfg, primate, torch.device("cpu"))
    ref = build_g0_ref(ss, cfg)

    day0 = ss.roles.day0
    tr0 = ss.session(day0).split("train")
    seq_d0 = [(_clip_x(ss.prep(day0).z.cpu(), clip), _phys_y(ss, day0), tr0)]
    seq_m = [(_clip_x(ss.prep(n).z.cpu(), clip), _phys_y(ss, n), ss.session(n).split("train")) for n in ss.roles.pre] + seq_d0

    eval_dtype = torch.float64 if rls_dtype is None else rls_dtype
    if locked_sel is not None:
        K_sel = int(locked_sel["K"])
        lam_m_sel = float(locked_sel["ridge_M"])
        lam_d0_sel = float(locked_sel["ridge_D0"])
        Gm, Bm, mu_m_sel, sd_m_sel = fit_wiener_gram(seq_m, w, K_sel, chunk, device=device, min_sd=min_sd)
        Gd0, Bd0, mu_d0_sel, sd_d0_sel = fit_wiener_gram(seq_d0, w, K_sel, chunk, device=device, min_sd=min_sd)
        Wm_sel = solve_ridge(Gm, Bm, lam_m_sel)
        Wd0_sel = solve_ridge(Gd0, Bd0, lam_d0_sel)
        best_rls_g0 = (float(locked_sel["rls_g0"]["ayar_val_r2"]), float(locked_sel["rls_g0"]["lam"]), float(locked_sel["rls_g0"]["p0"]))
        best_rls_raw = (float(locked_sel["rls_raw"]["ayar_val_r2"]), float(locked_sel["rls_raw"]["lam"]), float(locked_sel["rls_raw"]["p0"]))
        selected = locked_sel
        print(f"[{primate}] Kilitli AYAR secimi yuklendi: K={K_sel}, ridge_M={lam_m_sel:g}, RLS=({best_rls_g0[1]}, {best_rls_g0[2]:g})", flush=True)
    else:
        # --- 1. AYAR val üzerinde (K, ridge λ) seçimi (KV6: TEST/EK hiç okunmaz) ---
        _, tune_dayk = crossday_sessions(cfg, primate, protocol="tune")
        tune_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, slice]] = {}
        for n in [day0] + tune_dayk:
            sl = ss.session(n).split("val")
            x_fr, x_g0, y_sl = _prep_x_raw_and_g0(ss, n, sl, ref, cfg)
            tune_cache[n] = (x_fr, x_g0, y_sl, sl)

        best_m: tuple[float, int, float, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        best_d0_by_k: dict[int, tuple[float, float, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for K in k_grid:
            t0 = time.time()
            Gm, Bm, mu_m, sd_m = fit_wiener_gram(seq_m, w, K, chunk, device=device, min_sd=min_sd)
            Gd0, Bd0, mu_d0, sd_d0 = fit_wiener_gram(seq_d0, w, K, chunk, device=device, min_sd=min_sd)
            Zm_val = {n: slice_design(tune_cache[n][0], tune_cache[n][3], w, K, mu_m, sd_m) for n in tune_dayk}
            Zg0_val = {n: slice_design(tune_cache[n][1], tune_cache[n][3], w, K, mu_m, sd_m) for n in tune_dayk}
            Zd0_v0 = slice_design(tune_cache[day0][0], tune_cache[day0][3], w, K, mu_d0, sd_d0)
            for lam_r in ridge_grid:
                Wm = solve_ridge(Gm, Bm, lam_r)
                r2_g0 = float(np.mean([r2_neurobench((Zg0_val[n] @ Wm.float()), tune_cache[n][2]) for n in tune_dayk]))
                if best_m is None or r2_g0 > best_m[0]:
                    best_m = (r2_g0, K, lam_r, Wm, mu_m, sd_m)
                Wd0 = solve_ridge(Gd0, Bd0, lam_r)
                r2_d0 = r2_neurobench((Zd0_v0 @ Wd0.float()), tune_cache[day0][2])
                if K not in best_d0_by_k or r2_d0 > best_d0_by_k[K][0]:
                    best_d0_by_k[K] = (r2_d0, lam_r, Wd0, mu_d0, sd_d0)
            del Zm_val, Zg0_val, Zd0_v0
            print(f"[{primate}] Gram+ridge K={K} ({K*wc['block_ms']:.0f} ms) bitti ({time.time()-t0:.1f} s)", flush=True)

        assert best_m is not None
        _, K_sel, lam_m_sel, Wm_sel, mu_m_sel, sd_m_sel = best_m
        _, lam_d0_sel, Wd0_sel, mu_d0_sel, sd_d0_sel = best_d0_by_k[K_sel]
        print(f"[{primate}] Seçilen Wiener: K={K_sel} ({K_sel*wc['block_ms']:.0f} ms), "
              f"ridge_M={lam_m_sel:g}, ridge_D0={lam_d0_sel:g}", flush=True)

        # --- 2. AYAR val üzerinde gecikmeli RLS (lam, p0) seçimi (KV6) ---
        Zg0_tune = {n: slice_design(tune_cache[n][1], tune_cache[n][3], w, K_sel, mu_m_sel, sd_m_sel) for n in tune_dayk}
        Zm_tune = {n: slice_design(tune_cache[n][0], tune_cache[n][3], w, K_sel, mu_m_sel, sd_m_sel) for n in tune_dayk}
        M_feat = Zm_tune[tune_dayk[0]].shape[1]
        tune_dtype = (torch.float64 if M_feat <= 2000 else torch.float32) if rls_dtype is None else rls_dtype
        best_rls_g0 = None
        best_rls_raw = None
        for lam_f in lam_grid:
            for p0 in p0_grid:
                t0 = time.time()
                s_g0 = [r2_neurobench(run_delayed_rls(Zg0_tune[n], tune_cache[n][2], Wm_sel, delay_steps, lam_f, p0,
                                                      device, sym_every, tune_dtype), tune_cache[n][2]) for n in tune_dayk]
                s_raw = [r2_neurobench(run_delayed_rls(Zm_tune[n], tune_cache[n][2], Wm_sel, delay_steps, lam_f, p0,
                                                       device, sym_every, tune_dtype), tune_cache[n][2]) for n in tune_dayk]
                mg0, mraw = float(np.mean(s_g0)), float(np.mean(s_raw))
                if np.isfinite(mg0) and (best_rls_g0 is None or mg0 > best_rls_g0[0]):
                    best_rls_g0 = (mg0, lam_f, p0)
                if np.isfinite(mraw) and (best_rls_raw is None or mraw > best_rls_raw[0]):
                    best_rls_raw = (mraw, lam_f, p0)
                print(f"[{primate}] RLS tune lam={lam_f} p0={p0:g} → G0+RLS={mg0:.3f}, RLS={mraw:.3f} ({time.time()-t0:.1f} s)",
                      flush=True)
        del Zg0_tune, Zm_tune, tune_cache

        assert best_rls_g0 is not None and best_rls_raw is not None
        selected = {
            "primate": primate,
            "K": K_sel,
            "history_ms": K_sel * float(wc["block_ms"]),
            "ridge_M": lam_m_sel,
            "ridge_D0": lam_d0_sel,
            "rls_g0": {"lam": best_rls_g0[1], "p0": best_rls_g0[2], "ayar_val_r2": best_rls_g0[0]},
            "rls_raw": {"lam": best_rls_raw[1], "p0": best_rls_raw[2], "ayar_val_r2": best_rls_raw[0]},
        }
        print(f"[{primate}] Seçilen RLS: G0+RLS(lam={best_rls_g0[1]}, p0={best_rls_g0[2]:g})={best_rls_g0[0]:.3f} | "
              f"RLS(lam={best_rls_raw[1]}, p0={best_rls_raw[2]:g})={best_rls_raw[0]:.3f}", flush=True)

    # --- 3. Kilitli parametrelerle değerlendirme (düşük RAM + Day-0 önbelleği) ---
    del seq_d0, seq_m
    rows: list[dict[str, Any]] = []
    sess_cache: dict[tuple[str, str], dict[str, float]] = {}
    eval_list = eval_protos if eval_protos is not None else [("tune", "val"), ("test", "test"), ("ext", "test")]
    for proto, split in eval_list:
        d0_name, dayk = crossday_sessions(cfg, primate, protocol=proto)
        for di, n in enumerate([d0_name] + dayk):
            ck = (n, split)
            if ck in sess_cache:
                rec_r2 = sess_cache[ck]
            else:
                sl = ss.session(n).split(split)
                x_fr, x_g0, y_sl = _prep_x_raw_and_g0(ss, n, sl, ref, cfg)
                preds: dict[str, torch.Tensor] = {}

                Z_d0 = slice_design(x_fr, sl, w, K_sel, mu_d0_sel, sd_d0_sel)
                preds["Wiener_D0"] = (Z_d0 @ Wd0_sel.float())
                preds["Wiener_D0_RLS"] = run_delayed_rls(Z_d0, y_sl, Wd0_sel, delay_steps, best_rls_raw[1], best_rls_raw[2],
                                                         device, sym_every, eval_dtype)
                del Z_d0

                Z_m = slice_design(x_fr, sl, w, K_sel, mu_m_sel, sd_m_sel)
                preds["Wiener_M"] = (Z_m @ Wm_sel.float())
                preds["Wiener_M_RLS"] = run_delayed_rls(Z_m, y_sl, Wm_sel, delay_steps, best_rls_raw[1], best_rls_raw[2],
                                                        device, sym_every, eval_dtype)
                del Z_m

                Z_g0 = slice_design(x_g0, sl, w, K_sel, mu_m_sel, sd_m_sel)
                preds["G0_Wiener_M"] = (Z_g0 @ Wm_sel.float())
                preds["G0_Wiener_M_RLS"] = run_delayed_rls(Z_g0, y_sl, Wm_sel, delay_steps, best_rls_g0[1], best_rls_g0[2],
                                                           device, sym_every, eval_dtype)
                del Z_g0, x_fr, x_g0

                rec_r2 = {cond: r2_neurobench(prd, y_sl) for cond, prd in preds.items()}
                sess_cache[ck] = rec_r2
            for cond, r2 in rec_r2.items():
                rows.append({
                    "protocol": proto, "split": split, "primate": primate, "session": n, "day": di,
                    "gap_days": ss.gap(n), "cond": cond, "r2": r2, "K": K_sel,
                })
            print(f"[{primate} {proto}/{split}] day={di} {n}: { {k: round(v, 4) for k, v in rec_r2.items()} }", flush=True)
    return selected, rows


def format_markdown(selected: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    conds = ["Wiener_D0", "Wiener_M", "G0_Wiener_M", "Wiener_D0_RLS", "Wiener_M_RLS", "G0_Wiener_M_RLS"]
    lines = ["# Faz V9 Günler Arası Doğrusal Tabanlar (Wiener/Ridge + G0 + 500 ms Gecikmeli RLS)", ""]
    lines += ["## Seçilen Hiperparametreler (Yalnız AYAR val — KV6)", ""]
    for p, sel in selected.items():
        lines.append(
            f"- **{p}:** `K={sel['K']}` ({sel['history_ms']:.0f} ms), `ridge_M={sel['ridge_M']:g}`, "
            f"`ridge_D0={sel['ridge_D0']:g}`, `RLS(lam={sel['rls_raw']['lam']}, p0={sel['rls_raw']['p0']:g})`, "
            f"`G0+RLS(lam={sel['rls_g0']['lam']}, p0={sel['rls_g0']['p0']:g})`"
        )
    lines.append("")
    for proto, title in (("tune", "AYAR (val)"), ("test", "F6 TEST (test)"), ("ext", "F6 EK (test)")):
        lines += [f"## {title}", "", "| Koşul | Indy Day-0 | Indy Day-k | Loco Day-0 | Loco Day-k | Tümü Day-k |", "|---|---:|---:|---:|---:|---:|"]
        sub = [r for r in rows if r["protocol"] == proto]
        for c in conds:
            def _m(pr: str | None, dk: bool) -> str:
                vs = [r["r2"] for r in sub if r["cond"] == c and (pr is None or r["primate"] == pr)
                      and (r["day"] > 0 if dk else r["day"] == 0)]
                return f"{np.mean(vs):.3f}" if vs else "—"
            lines.append(f"| `{c}` | {_m('indy', False)} | {_m('indy', True)} | {_m('loco', False)} | {_m('loco', True)} | **{_m(None, True)}** |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/v2_v9.yaml")
    p.add_argument("--primates", nargs="*", default=["indy", "loco"])
    p.add_argument("--out", default="runs/colab_v9/v9_tablolar/wiener_rls")
    p.add_argument("--rls-dtype", choices=["auto", "float32", "float64"], default="auto")
    p.add_argument("--eval-protos", nargs="*", choices=["tune", "test", "ext"], default=["tune", "test", "ext"])
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = apply_overrides(load_config(a.config), a.set)
    device = resolve_device(cfg["experiment"]["device"])
    rls_dtype = None if a.rls_dtype == "auto" else (torch.float64 if a.rls_dtype == "float64" else torch.float32)
    proto_map = {"tune": ("tune", "val"), "test": ("test", "test"), "ext": ("ext", "test")}
    eval_protos = [proto_map[k] for k in a.eval_protos]
    logger = RunLogger(cfg, [0], a.config)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    all_sel: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for pr in a.primates:
        p_sel = out / f"sel_{pr}.json"
        p_rows = out / f"rows_{pr}.json"
        if p_sel.exists() and p_rows.exists():
            print(f"[atla] {pr} sonuclari mevcut: {p_rows}", flush=True)
            sel = json.loads(p_sel.read_text(encoding="utf-8"))
            rows = json.loads(p_rows.read_text(encoding="utf-8"))
        else:
            locked = json.loads(p_sel.read_text(encoding="utf-8")) if p_sel.exists() else None
            sel, rows = run_primate(cfg, pr, device, rls_dtype, locked_sel=locked, eval_protos=eval_protos)
            p_sel.write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")
            p_rows.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        all_sel[pr] = sel
        all_rows.extend(rows)

    md = format_markdown(all_sel, all_rows)
    (out / "wiener_rls_table.md").write_text(md, encoding="utf-8")
    (out / "wiener_rls_selected.json").write_text(json.dumps(all_sel, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "rows.json").write_text(json.dumps(all_rows, indent=1, ensure_ascii=False), encoding="utf-8")
    logger.save_json("results.json", all_rows)
    logger.path("wiener_rls_table.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"koşu klasörü: {logger.dir}")


if __name__ == "__main__":
    main()
