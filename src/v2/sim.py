"""V9-sim: kapalı döngü simülatörü (F7; ARCHITECTURE.md §12.28, KR-054).

Kodlayıcı-beyin iki modda uydurulabilir (`v9.sim.brain.mode`):
  - `legacy`:        h_{k+1} = A·h_k + w,                 log λ_k = C_p·h_k + B_v·c_k + d_p + ξ_null
  - `latent_driven`  (Seçenek B — niyetle sürülen gizli durum):
                     h_{k+1} = A_h·h_k + B_h·u_k + w_k,   log λ_k = C_p·(h_k + μ_h) + d_p + ξ_null
    Day-0 train üzerinde yalnız nöral + kinematik veriden uydurulur (SNN'e bakılmaz — inverse crime koruması):
    A_h ve B_h ayrı L2 cezalarıyla (`ridge_a`, `ridge_b`) dengelenir, spektral yarıçap sınırlanır (`max_rho`),
    artık kovaryans Q_h doğrudan veriden alınır ve ortalama ateşleme hızı (d_p) gerçek Day-0 oranlarına eşlenir.
    u_k = hız veya [hız, ivme] (`use_accel`), isteğe bağlı motor öncülük hizalaması (`lead_blocks`: 0 | int | "auto").

Kullanıcılar (görsel gecikme τ_vis, iç model uyumsuzluğu):
    refit  niyet = hız·birim(hedef − gecikmeli imleç)                        (ReFIT varsayımıyla tutarlı)
    plm    parçalı doğrusal: hız = min(v_max, kazanç·mesafe / yakın)·yön; imleç tahmini = gecikmeli imleç + iç modelle
           (1 + uyumsuzluk) ölçekli kendi çıkışının integrali (Willett vd. PLM'i)
    lqg    tek-integratör LQR (Riccati) + aynı iç model kestirimi
İmleç x(t+1) = x(t) + Δt·g·v̂ (g: dekoder kazancı; isteğe bağlı ek yumuşatma). Dekoder V9 akışıdır (`_StreamV9`),
adım adım sürülür (graf yok).
"""

import math
from dataclasses import dataclass
from typing import Any, Callable

import torch

from src.v2.intent import refit_direction
from src.v2.metrics import r2_neurobench
from src.v2.model import V2Model
from src.v2.online_v9 import _StreamV9
from src.v2.stream_spec_v9 import V9Cond, V9Refs
from src.v2.wm import WMParams, WMSpec, bits_per_spike, block_avg, block_sum, filter_seq, finalize, fit_lds, fit_poisson_readout


@dataclass
class Brain:
    A: torch.Tensor                       # [q, q]
    Lq: torch.Tensor                      # [q, q] süreç gürültüsü Cholesky
    Cp: torch.Tensor                      # [C, q]
    Bv: torch.Tensor                      # [C, D] (legacy doğrudan okuma; Seçenek B'de sıfır)
    dp: torch.Tensor                      # [C]
    null: torch.Tensor                    # [C, C] dekoder sıfır uzayı izdüşümü
    step: int                             # WM bloğu (adım)
    Bh: torch.Tensor | None = None        # [q, d_u] Seçenek B: niyet → gizli durum (d_u = D veya 2D)
    h_mu: torch.Tensor | None = None      # [q] gizli durum ortalaması
    acc_sd: torch.Tensor | None = None    # [D] ivme standartlaştırma ölçeği (use_accel=True)
    mode: str = "legacy"                  # legacy | latent_driven
    rho_a: float = 0.0                    # spektral yarıçap ρ(A)
    lead_blocks: int = 0                  # uydurmada kullanılan motor öncülük (blok)


def _estimate_motor_lead(H: torch.Tensor, V: torch.Tensor, max_lag: int = 6) -> int:
    """Day-0 train nöral gizil H [T, q] → hız V [T, D] en iyi ileri gecikme (blok; SNN kullanılmaz)."""
    T, q = H.shape
    I = torch.eye(q, dtype=H.dtype) * 1e-2
    best_lag, best_score = 0, -1e9
    for lag in range(0, min(max_lag + 1, max(1, T // 10))):
        X = H[: T - lag] if lag > 0 else H                                   # [n, q]
        Y = V[lag:] if lag > 0 else V                                        # [n, D]
        Xc, Yc = X - X.mean(0), Y - Y.mean(0)
        W = torch.linalg.solve((Xc.T @ Xc) / Xc.shape[0] + I, (Xc.T @ Yc) / Xc.shape[0])
        pred = Xc @ W
        ss_res = (Yc - pred).pow(2).sum()
        ss_tot = Yc.pow(2).sum().clamp(min=1e-12)
        score = float(1.0 - ss_res / ss_tot)
        if score > best_score:
            best_score, best_lag = score, lag
    return best_lag


def fit_brain(wm: WMParams, z_tr: torch.Tensor, n_tr: torch.Tensor, y_tr: torch.Tensor, J: torch.Tensor, l2: float,
              iters: int, mode: str = "legacy", ridge_a: float = 0.2, ridge_b: float = 1e-3,
              use_accel: bool = False, lead_blocks: int | str = 0, max_rho: float = 0.95,
              q_scale: float = 1.0, match_rate: bool = True) -> Brain:
    """Day-0 train: z [n, C], sayım [n, C], standart hız [n, D]; J [D, C] (sensör referansındaki dekoder türevi).

    mode = "legacy":        mevcut bağımsız h + doğrudan B_v·c_k modeli.
    mode = "latent_driven": Seçenek B (h_{k+1} = A_h h_k + B_h u_k + w_k, log λ_k = C_p(h_k + μ_h) + d_p).
    Tüm uydurma yalnız Day-0 train verisinden yapılır (SNN'e erişim yok).
    """
    p = wm.to(torch.device("cpu"), torch.float64)
    Y = block_avg(z_tr.double().cpu(), p.step)                               # [T, C]
    N = block_sum(n_tr.double().cpu(), p.step)                               # [T, C]
    V = block_avg(y_tr.double().cpu(), p.step)                               # [T, D]
    hp, hf = filter_seq(Y, p.A, p.C, p.d, p.Kf)                              # [T, q]
    q = p.q
    Jd = J.double().cpu()
    null = torch.eye(Jd.shape[1], dtype=torch.float64) - torch.linalg.pinv(Jd) @ Jd
    if mode == "legacy":
        W, d = fit_poisson_readout(torch.cat([hp, V], 1), N, l2, iters)
        Lq = torch.linalg.cholesky(p.Q + 1e-9 * torch.eye(q, dtype=torch.float64))
        rho = float(torch.linalg.eigvals(p.A).abs().max()) if q > 0 else 0.0
        return Brain(p.A.float(), Lq.float(), W[:, :q].float(), W[:, q:].float(), d.float(), null.float(),
                     p.step, mode="legacy", rho_a=rho, lead_blocks=0)
    if mode != "latent_driven":
        raise ValueError(f"bilinmeyen sim beyin modu: {mode!r} (izinli: 'legacy', 'latent_driven')")

    # Seçenek B: log λ_k = C_p h_k + d_p (h_k = sonsal gizil, doğrudan B_v yok)
    H = hf                                                                   # [T, q]
    Cp, dp = fit_poisson_readout(H, N, l2, iters)                            # [C, q], [C]
    h_mu = H.mean(0)                                                         # [q]
    Hc = H - h_mu
    if use_accel:
        acc = torch.zeros_like(V)
        acc[1:] = V[1:] - V[:-1]
        acc_sd = acc.std(0).clamp(min=1e-6)                                  # [D]
        U = torch.cat([V, acc / acc_sd], dim=1)                              # [T, 2D]
    else:
        acc_sd = None
        U = V                                                                # [T, D]
    lead = _estimate_motor_lead(Hc, V) if lead_blocks == "auto" else max(0, int(lead_blocks))
    n_end = max(2, Hc.shape[0] - 1 - lead)
    X0 = Hc[:n_end]                                                          # [n_end, q]
    X1 = Hc[1: n_end + 1]                                                    # [n_end, q]
    U0 = U[lead: lead + n_end]                                               # [n_end, d_u]
    d_u = U0.shape[1]
    Z = torch.cat([X0, U0], dim=1)                                           # [n_end, q + d_u]
    pen = torch.cat([torch.full((q,), float(ridge_a), dtype=torch.float64),
                     torch.full((d_u,), float(ridge_b), dtype=torch.float64)])
    G = torch.linalg.solve((Z.T @ Z) / n_end + torch.diag(pen), (Z.T @ X1) / n_end)  # [q + d_u, q]
    Ah = G[:q].T                                                             # [q, q]
    Bh = G[q:].T                                                             # [q, d_u]
    rho = float(torch.linalg.eigvals(Ah).abs().max()) if q > 0 else 0.0
    if max_rho > 0.0 and rho > max_rho:
        Ah = Ah * (max_rho / rho)
        res_a = X1 - X0 @ Ah.T
        Bh = torch.linalg.solve((U0.T @ U0) / n_end + float(ridge_b) * torch.eye(d_u, dtype=torch.float64),
                                (U0.T @ res_a) / n_end).T
        rho = float(torch.linalg.eigvals(Ah).abs().max())
    W_res = X1 - X0 @ Ah.T - U0 @ Bh.T                                       # [n_end, q]
    Qh = (W_res.T @ W_res) / n_end
    Qh = 0.5 * (Qh + Qh.T) * float(q_scale)
    Lq = torch.linalg.cholesky(Qh + 1e-9 * torch.eye(q, dtype=torch.float64))
    if match_rate:
        # Jensen / ortalama hız eşlemesi (yalnız Day-0 train verisi, SNN yok)
        n_cal = min(n_end, 15000)
        g_cal = torch.Generator().manual_seed(0)
        h_sim = torch.zeros(q, dtype=torch.float64)
        Hs = torch.empty(n_cal, q, dtype=torch.float64)
        for k in range(n_cal):
            h_sim = Ah @ h_sim + Bh @ U0[k] + Lq @ torch.randn(q, generator=g_cal, dtype=torch.float64)
            Hs[k] = h_sim + h_mu
        lam_sim = torch.exp((Hs @ Cp.T + dp).clamp(max=10.0)).mean(0)        # [C]
        rate_real = N[:n_cal].mean(0)                                        # [C]
        dp = dp + torch.log(rate_real.clamp(min=1e-6) / lam_sim.clamp(min=1e-6)).clamp(-1.5, 1.5)
    return Brain(Ah.float(), Lq.float(), Cp.float(), torch.zeros(Cp.shape[0], V.shape[1]), dp.float(), null.float(),
                 p.step, Bh=Bh.float(), h_mu=h_mu.float(),
                 acc_sd=(acc_sd.float() if acc_sd is not None else None),
                 mode="latent_driven", rho_a=rho, lead_blocks=lead)


def fit_brain_from_cfg(wm: WMParams, z_tr: torch.Tensor, n_tr: torch.Tensor, y_tr: torch.Tensor, J: torch.Tensor,
                       cfg: dict[str, Any], override: dict[str, Any] | None = None) -> Brain:
    """YAML (`v9.sim.brain`) + isteğe bağlı üzerine yazımla `fit_brain` çağrısı (KV8)."""
    v9 = cfg["v9"]
    bc = dict(v9["sim"].get("brain", {}))
    if override:
        bc.update(override)
    return fit_brain(
        wm, z_tr, n_tr, y_tr, J,
        float(v9["wm"]["glm_l2"]), int(v9["wm"]["glm_iters"]),
        mode=str(bc.get("mode", "legacy")),
        ridge_a=float(bc.get("ridge_a", 0.2)),
        ridge_b=float(bc.get("ridge_b", 1e-3)),
        use_accel=bool(bc.get("use_accel", False)),
        lead_blocks=bc.get("lead_blocks", 0),
        max_rho=float(bc.get("max_rho", 0.95)),
        q_scale=float(bc.get("q_scale", 1.0)),
        match_rate=bool(bc.get("match_rate", True)),
    )


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    if a.numel() < 2:
        return float("nan")
    ac, bc = a - a.mean(), b - b.mean()
    denom = (ac.norm() * bc.norm()).clamp(min=1e-12)
    return float((ac @ bc) / denom)


def spike_stats_compare(n_real: torch.Tensor, n_sim: torch.Tensor, dt_ms: float = 4.0,
                        block_steps: int = 5, long_steps: int = 25) -> dict[str, float]:
    """Gerçek vs simüle sayım istatistikleri [T, C] (inverse-crime denetimi: oran, Fano, kovaryans, özilinti)."""
    T = min(n_real.shape[0], n_sim.shape[0])
    nr, ns = n_real[:T].double().cpu(), n_sim[:T].double().cpu()             # [T, C]
    hz = 1000.0 / dt_ms
    rm_r, rm_s = nr.mean(0), ns.mean(0)                                      # [C]
    rate_real_hz, rate_sim_hz = float(rm_r.mean() * hz), float(rm_s.mean() * hz)
    rate_ratio = rate_sim_hz / max(rate_real_hz, 1e-9)
    rate_corr = _pearson(rm_r, rm_s)
    rate_rel_err = float((rm_s - rm_r).abs().mean() / rm_r.mean().clamp(min=1e-9))

    def _fano(x: torch.Tensor, k: int) -> torch.Tensor:
        xb = block_sum(x, k)
        mu = xb.mean(0).clamp(min=1e-6)
        return xb.var(0, unbiased=False) / mu

    f20_r, f20_s = _fano(nr, block_steps), _fano(ns, block_steps)
    f100_r, f100_s = _fano(nr, long_steps), _fano(ns, long_steps)
    active = rm_r > 1e-4
    f20_corr = _pearson(f20_r[active], f20_s[active]) if int(active.sum()) >= 2 else float("nan")
    f100_corr = _pearson(f100_r[active], f100_s[active]) if int(active.sum()) >= 2 else float("nan")

    # 20 ms blok kovaryansı ve lag-1 özilinti
    br, bs = block_sum(nr, block_steps), block_sum(ns, block_steps)          # [Tb, C]
    brc, bsc = br - br.mean(0), bs - bs.mean(0)
    Cr = (brc.T @ brc) / max(1, brc.shape[0] - 1)
    Cs = (bsc.T @ bsc) / max(1, bsc.shape[0] - 1)
    C_n = Cr.shape[0]
    mask = ~torch.eye(C_n, dtype=torch.bool)
    cov_offdiag_corr = _pearson(Cr[mask], Cs[mask]) if C_n >= 2 else float("nan")
    cov_frob_rel_err = float((Cs - Cr).norm() / Cr.norm().clamp(min=1e-12))
    er = torch.linalg.eigvalsh(Cr).flip(0)
    es = torch.linalg.eigvalsh(Cs).flip(0)
    k5 = min(5, C_n)
    cov_top5_ratio = float(es[:k5].sum() / er[:k5].sum().clamp(min=1e-12))

    def _ac1(bc: torch.Tensor) -> float:
        num = (bc[1:] * bc[:-1]).sum(0)
        den = bc[:-1].pow(2).sum(0).clamp(min=1e-9)
        return float((num / den)[active].median()) if int(active.sum()) > 0 else float("nan")

    return {
        "rate_real_hz": rate_real_hz, "rate_sim_hz": rate_sim_hz,
        "rate_ratio": rate_ratio, "rate_corr": rate_corr, "rate_rel_err": rate_rel_err,
        "fano20_real": float(f20_r[active].median()) if int(active.sum()) > 0 else float("nan"),
        "fano20_sim": float(f20_s[active].median()) if int(active.sum()) > 0 else float("nan"),
        "fano20_corr": f20_corr,
        "fano100_real": float(f100_r[active].median()) if int(active.sum()) > 0 else float("nan"),
        "fano100_sim": float(f100_s[active].median()) if int(active.sum()) > 0 else float("nan"),
        "fano100_corr": f100_corr,
        "cov_offdiag_corr": cov_offdiag_corr, "cov_frob_rel_err": cov_frob_rel_err,
        "cov_top5_ratio": cov_top5_ratio,
        "ac1_real": _ac1(brc), "ac1_sim": _ac1(bsc),
    }


def lag_scan_r2(pred: torch.Tensor, target: torch.Tensor, dt_ms: float = 4.0,
                max_lag_ms: float = 200.0, step_ms: float = 12.0) -> dict[str, float]:
    """Tahmin ile hedef arasında gecikme taraması: pozitif lag = tahmin hedefin gerisinde (yapay gecikme)."""
    r2_0 = r2_neurobench(pred, target)
    max_k = int(round(max_lag_ms / dt_ms))
    step_k = max(1, int(round(step_ms / dt_ms)))
    best_r2, best_k = r2_0, 0
    n = pred.shape[0]
    for k in range(-max_k, max_k + 1, step_k):
        if k == 0 or abs(k) >= n // 3:
            continue
        p_ = pred[k:] if k > 0 else pred[:k]
        t_ = target[:-k] if k > 0 else target[-k:]
        r2 = r2_neurobench(p_, t_)
        if r2 > best_r2:
            best_r2, best_k = r2, k
    return {"r2_zero": float(r2_0), "r2_best": float(best_r2), "best_lag_ms": float(best_k * dt_ms)}


def trajectory_stability(cursor: torch.Tensor, target: torch.Tensor, dt_ms: float, accept_mm: float,
                         hit_flags: list[bool], trial_slices: list[tuple[int, int]]) -> dict[str, float]:
    """Kapalı döngü imleç kararlılığı: yol verimliliği, hedef aşımı, salınım ve uzaklaşma ölçütleri."""
    dist = (target - cursor).norm(dim=1)                                     # [T]
    r_max = float(cursor.norm(dim=1).max()) if cursor.numel() else 0.0
    mean_dist = float(dist.mean()) if dist.numel() else float("nan")
    n_trials = len(trial_slices)
    n_hits = sum(hit_flags)
    timeout_frac = 1.0 - (n_hits / n_trials) if n_trials > 0 else 1.0
    effs, overshoots, osc_rates = [], [], []
    for (s, e), hit in zip(trial_slices, hit_flags):
        if e - s < 3:
            continue
        seg_c = cursor[s:e]                                                  # [L, 2]
        seg_t = target[s]                                                    # [2]
        seg_d = (seg_t.unsqueeze(0) - seg_c).norm(dim=1)                     # [L]
        step_d = (seg_c[1:] - seg_c[:-1]).norm(dim=1).sum()
        straight = float(seg_d[0])
        if hit and float(step_d) > 1e-6:
            effs.append(min(1.0, straight / float(step_d)))
        # Hedefe yaklaşırken geri dönme / aşım (radyal türev işaret değişimleri)
        dd = seg_d[1:] - seg_d[:-1]                                          # [L - 1]
        # 20 ms yumuşatılmış işaret değişimleri (anlık spike titreşimini ayır)
        k_sm = max(1, int(round(20.0 / dt_ms)))
        if dd.numel() >= 2 * k_sm:
            ddb = dd[: (dd.numel() // k_sm) * k_sm].reshape(-1, k_sm).mean(1)
            flips = int(((ddb[1:] * ddb[:-1]) < 0).sum())
            dur_s = max(1e-6, (e - s) * dt_ms / 1000.0)
            osc_rates.append(flips / dur_s)
            # İlk kez acceptance*1.5'e girdikten sonra tekrar dışına çıkarsa aşım
            near = torch.nonzero(seg_d <= accept_mm * 1.5, as_tuple=False).flatten()
            if near.numel() > 0:
                i0 = int(near[0])
                overshoots.append(float(bool((seg_d[i0:] > accept_mm * 2.0).any())))
            else:
                overshoots.append(0.0)
    return {
        "n_trials": float(n_trials),
        "n_hits": float(n_hits),
        "timeout_frac": float(timeout_frac),
        "path_efficiency": float(torch.tensor(effs).mean()) if effs else float("nan"),
        "overshoot_rate": float(torch.tensor(overshoots).mean()) if overshoots else float("nan"),
        "oscillation_hz": float(torch.tensor(osc_rates).mean()) if osc_rates else float("nan"),
        "cursor_max_r_mm": r_max,
        "mean_dist_mm": mean_dist,
    }


@dataclass
class SimSpec:
    seconds: float
    dt_ms: float
    radius: float
    hold: int
    accept: float
    timeout: int
    vis_delay: int
    plm: dict[str, float]
    lqg: dict[str, float]
    refit_speed: float
    fb_noise: float
    null_noise: float
    tau_v: int

    @staticmethod
    def make(cfg: dict[str, Any], vis_ms: float | None = None, seconds: float | None = None) -> "SimSpec":
        s, dt = cfg["v9"]["sim"], cfg["time"]["dt_ms"]
        st = lambda ms_: int(round(float(ms_) / dt))                         # noqa: E731
        return SimSpec(float(seconds if seconds is not None else s["seconds"]), dt, float(s["target_radius_mm"]),
                       st(s["hold_ms"]), float(s["acceptance_mm"]), st(1000.0 * float(s["trial_timeout_s"])),
                       st(vis_ms if vis_ms is not None else s["visual_delay_ms"][0]), dict(s["plm"]), dict(s["lqg"]),
                       float(s["refit"]["speed_mm_s"]), float(s["feedback_noise"]), float(s["null_noise"]),
                       st(s["tau_v_ms"]))


class User:
    """Sentetik kullanıcı: gecikmeli görsel geri bildirim + iç model; niyet (mm/s) döndürür."""

    def __init__(self, kind: str, sp: SimSpec, g: torch.Generator) -> None:
        self.kind, self.sp, self.g = kind, sp, g
        self.hist: list[torch.Tensor] = []                                   # imleç geçmişi
        self.own: list[torch.Tensor] = []                                    # kendi dekode çıkışı (iç model)
        if kind == "lqg":
            r = float(sp.lqg["r_effort"])
            dt = sp.dt_ms / 1000.0
            P = 1.0
            for _ in range(500):                                             # x' = x + dt u; maliyet x² + r u²
                P = 1.0 + P - (P * dt) ** 2 / (r + dt * dt * P)
            self.K = (P * dt) / (r + dt * dt * P)

    def estimate(self, cursor: torch.Tensor) -> torch.Tensor:
        self.hist.append(cursor.clone())
        d = self.sp.vis_delay
        seen = self.hist[-d - 1] if len(self.hist) > d else self.hist[0]
        if self.kind == "refit":
            return seen
        mis = float(self.sp.plm["mismatch"] if self.kind == "plm" else self.sp.lqg["mismatch"])
        recent = self.own[-d:] if d > 0 else []
        dt = self.sp.dt_ms / 1000.0
        return seen + (1.0 + mis) * dt * (torch.stack(recent).sum(0) if recent else torch.zeros_like(seen))

    def intent(self, cursor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        est = self.estimate(cursor)
        delta = target - est
        dist = float(delta.norm())
        if dist <= self.sp.accept * 0.5:
            c = torch.zeros(2)
        elif self.kind == "refit":
            c = self.sp.refit_speed * delta / max(dist, 1e-9)
        elif self.kind == "plm":
            sp_ = min(float(self.sp.plm["speed_mm_s"]), float(self.sp.plm["gain"]) * float(self.sp.plm["speed_mm_s"])
                      * dist / float(self.sp.plm["near_mm"]))
            c = sp_ * delta / max(dist, 1e-9)
        else:                                                                # LQR: u = K·(hedef − kestirim), hız sınırlı
            c = self.K * delta
            vmax = float(self.sp.plm["speed_mm_s"])
            c = c * min(1.0, vmax / max(float(c.norm()), 1e-9))
        return c + self.sp.fb_noise * c.norm() * torch.randn(2, generator=self.g)

    def record(self, v_mm: torch.Tensor) -> None:
        self.own.append(v_mm.clone())


@torch.no_grad()
def simulate(model: V2Model, refs: V9Refs, brain: Brain, cfg: dict[str, Any], primate: str, conds: list[V9Cond],
             user_kind: str, sp: SimSpec, seed: int, y_mu: torch.Tensor, y_sd: torch.Tensor, drive: int = 0,
             gain: float = 1.0, smooth_ms: float = 0.0, drift: str = "none",
             drift_fn: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
             intent_seq: torch.Tensor | None = None) -> dict[str, Any]:
    """Kapalı döngü: `drive` koşulunun çıktısı imleci sürer, öteki koşullar aynı sayımları gölgede dekode eder.
    intent_seq [n, D] (standart ölçek) verilirse açık döngü: niyet kayıtlı diziden gelir (çevrimdışı R² için)."""
    dev = refs.enc_mu.device
    g = torch.Generator().manual_seed(int(seed))
    n_steps = int(round(sp.seconds * 1000.0 / sp.dt_ms))
    v9 = cfg["v9"]
    ch = int(v9["chunk_steps"])
    n_steps = -(-n_steps // ch) * ch
    sensors = list(dict.fromkeys(["hmm"] + [c.sensor for c in conds]))
    st = _StreamV9(model, conds, refs, cfg, primate, n_steps, n_steps // ch, dev, y_mu, y_sd, sensors)
    user = User(user_kind, sp, g)
    q = brain.A.shape[0]
    h = torch.zeros(q)
    prev_c = torch.zeros(2)
    cursor, target = torch.zeros(2), _new_target(sp, g)
    hold, t_trial, hits, acq_times = 0, 0, 0, []
    trial_start = 0
    hit_flags: list[bool] = []
    trial_slices: list[tuple[int, int]] = []
    smooth = torch.zeros(2)
    a_sm = math.exp(-sp.dt_ms / smooth_ms) if smooth_ms > 0 else 0.0
    preds, intents, curs, tgts, cnts, zs, sigs = [], [], [], [], [], [], []
    loglam_drift = torch.zeros(brain.Cp.shape[0])
    lam_blk = None
    onset = int(float(v9["inject"]["onset_frac"]) * n_steps)
    for c in range(n_steps // ch):
        T = dict(st.S)
        for i in range(ch):
            t = c * ch + i
            if intent_seq is not None:
                c_std = intent_seq[t % intent_seq.shape[0]].to(dev)
            else:
                c_mm = user.intent(cursor, target)
                c_std = (c_mm.to(dev) - y_mu) / y_sd
            if t % brain.step == 0:                                          # gizil ve oran (WM bloğu)
                c_cpu = c_std.cpu()
                xi = brain.null @ torch.randn(brain.Cp.shape[0], generator=g) * sp.null_noise
                if brain.mode == "latent_driven" and brain.Bh is not None:
                    u_blk = torch.cat([c_cpu, (c_cpu - prev_c) / brain.acc_sd]) if brain.acc_sd is not None else c_cpu
                    prev_c = c_cpu.clone()
                    h = brain.A @ h + brain.Bh @ u_blk + brain.Lq @ torch.randn(q, generator=g)
                    h_eff = h + brain.h_mu if brain.h_mu is not None else h
                    lam_blk = brain.Cp @ h_eff + brain.dp + xi
                else:
                    h = brain.A @ h + brain.Lq @ torch.randn(q, generator=g)
                    lam_blk = brain.Cp @ h + brain.Bv @ c_cpu + brain.dp + xi
            if drift_fn is not None and t >= onset:
                loglam_drift = drift_fn(t - onset, loglam_drift)
            lam = torch.exp((lam_blk + loglam_drift).clamp(max=10.0)) / brain.step
            n = torch.poisson(lam, generator=g).to(dev)
            z = (torch.sqrt(n + float(cfg["encoder"]["anscombe_c"])) - refs.enc_mu) / refs.enc_sd
            dd = refit_direction(cursor.view(1, 2), target.view(1, 2), float(cfg["refit"]["damp_radius_mm"]),
                                 float(cfg["refit"]["on_target_mm"]), float(cfg["refit"]["eps"]))[0]
            X = st.X
            X["z"][i], X["n"][i], X["y"][i] = z, n, c_std
            X["m"][i], X["v"][i], X["dd"][i], X["mi"][i] = 1.0, 1.0, dd.to(dev), 1.0
            st.bb.v, st.bb.i_syn, st.bb.s = T["bb_v"], T["bb_i"], T["bb_s"]
            st._step(T, i)
            v_std = st.O["pred"][i]                                          # [E, D]
            v_mm = (v_std[drive] * y_sd + y_mu).cpu()
            smooth = a_sm * smooth + (1.0 - a_sm) * v_mm if a_sm > 0 else v_mm
            vout = gain * smooth
            user.record(vout)
            cursor = cursor + sp.dt_ms / 1000.0 * vout
            preds.append(v_std.cpu().clone())
            cnts.append(n.cpu())
            zs.append(z.cpu())
            intents.append(c_std.cpu().clone())
            curs.append(cursor.clone())
            tgts.append(target.clone())
            t_trial += 1
            hold = hold + 1 if float((target - cursor).norm()) <= sp.accept else 0
            if hold >= sp.hold or t_trial >= sp.timeout:
                is_hit = hold >= sp.hold
                hit_flags.append(is_hit)
                trial_slices.append((trial_start, t + 1))
                trial_start = t + 1
                if is_hit:
                    hits += 1
                    acq_times.append(t_trial * sp.dt_ms / 1000.0)
                target, hold, t_trial = _new_target(sp, g), 0, 0
        for k, v in T.items():
            if v is not st.S[k]:
                st.S[k].copy_(v)
        st.boundary(c)
        sigs.append(st.O["sig"].cpu().clone())
    model.reset_state(1)
    P = torch.stack(preds)                                                   # [n, E, D]
    I = torch.stack(intents)
    C_tr = torch.stack(curs)
    T_tr = torch.stack(tgts)
    minutes = n_steps * sp.dt_ms / 60000.0
    S = st.S
    extra = {
        "delta_norm": S["Delta"].flatten(1).norm(dim=1).detach().cpu(),      # [E]
        "ds_norm": S["Ds"].flatten(1).norm(dim=1).detach().cpu(),            # [E]
        "dom": S["dom"].detach().cpu(),                                      # [E]
        "tr_p": torch.diagonal(S["P"], dim1=-2, dim2=-1).sum(1).detach().cpu(),  # [E]
    }
    stab = trajectory_stability(C_tr, T_tr, sp.dt_ms, sp.accept, hit_flags, trial_slices)
    return {"hits_per_min": hits / minutes, "acq_s": float(torch.tensor(acq_times).mean()) if acq_times else float("nan"),
            "pred": P, "intent": I, "cursor": C_tr, "target": T_tr, "user": user_kind,
            "counts": torch.stack(cnts), "z": torch.stack(zs), "sig": torch.stack(sigs), "extra": extra,
            "stability": stab, "drift": drift, "gain": gain, "smooth_ms": smooth_ms,
            "drive": conds[drive].name, "onset": onset}


def _new_target(sp: SimSpec, g: torch.Generator) -> torch.Tensor:
    ang = float(torch.rand(1, generator=g)) * 2 * math.pi
    rad = sp.radius * float(torch.rand(1, generator=g)) ** 0.5
    return torch.tensor([rad * math.cos(ang), rad * math.sin(ang)])


def gain_walk_fn(C: int, sigma_per_s: float, dt_ms: float, seed: int) -> Callable[[int, torch.Tensor], torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    s = sigma_per_s * math.sqrt(dt_ms / 1000.0)

    def f(_: int, cur: torch.Tensor) -> torch.Tensor:
        return cur + s * torch.randn(C, generator=g)
    return f


def rate_drop_fn(C: int, factor: float) -> Callable[[int, torch.Tensor], torch.Tensor]:
    lf = math.log(factor)
    return lambda _t, cur: torch.full((C,), lf)


def efference_value(counts: torch.Tensor, z: torch.Tensor, cursor: torch.Tensor, target: torch.Tensor,
                    spec: WMSpec, tau_v: int) -> dict[str, float]:
    """Efference copy'nin değeri (ablasyon): gecikmeli imleç + hedef girdili WM ile girdisiz WM'nin ileri tahmin
    fp-bps'i (simüle veride; ilk %70 uydurma, kalan değerlendirme)."""
    n = z.shape[0]
    cut = int(0.7 * n)
    u = torch.cat([torch.roll(cursor, tau_v, 0), target], 1)
    u[:tau_v] = 0.0
    out = {}
    for name, U in (("no_efference", None), ("efference", u)):
        Y = block_avg(z[:cut].double().cpu(), spec.step)
        Ub = block_avg(U[:cut].double().cpu(), spec.step) if U is not None else None
        lds = fit_lds(Y, spec, Ub)
        Nt = block_sum(counts[:cut].double().cpu(), spec.step)
        Yv = block_avg(z[cut:].double().cpu(), spec.step)
        Nv = block_sum(counts[cut:].double().cpu(), spec.step)
        Uv = block_avg(U[cut:].double().cpu(), spec.step) if U is not None else None
        p = finalize(lds, spec, Y, Nt, Yv, Nv, Ub, Uv)
        hp, _ = filter_seq(Yv, p.A, p.C, p.d, p.Kf, Uv, p.Bu)
        lam = torch.exp((hp @ p.Cp.T + p.dp).clamp(max=20.0)).clamp(min=spec.lam_floor)
        out[name] = bits_per_spike(Nv, lam, Nv.mean(0).clamp(min=spec.lam_floor))
    out["gain_bps"] = out["efference"] - out["no_efference"]
    return out
