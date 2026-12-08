"""V9 referanslarının üretimi (yalnız ÖN + Day-0; KV6, KR-056). Çevrimdışıdır (KV2: uydurmalar serbest).

`build_refs(model, cfg, primate, pr0, pres, wm)`:
  WM              verilmezse Day-0 train'de `v9.wm` ile uydurulur (F1 seçimi `v9_refs/wm_<primat>.pt`'den gelir)
  G0 önselleri    z ve x = clip(z) alanında (P0: ÖN günlerinin arası varyansı)
  sensör L0       ham sayımlar, Day-0 train'in ilk `ref_frac`'ı; WM işaretli skoru ve LOO artığı tabanları
  J, J_g          donuk modelin kodlanmış hız ortalamasının kanal ofseti / ln kazancına türevi (autograd)
  S-BOC           ar1 (x_norm) ve wm_z (WM işaretli skoru) skor referansları, τ_T Day-0 ayrılmış diliminde
  okuma           U_h (Day-0 iz PC'leri ∪ ÖN kayma yönleri), r̄0; nöronların Day-0 oranı (H)
  HMM             varsayılan emisyon: Day-0 ayrılmış dilimi (son %20 train) A-yalnız izleme akışının özellikleri
"""

from typing import Any

import torch

from src.v2.changepoint import block_means, calibrate_temper, fit_score_ref
from src.v2.encoder import SpikeEncoderV2
from src.v2.input_v9 import g0_ref
from src.v2.model import V2Model, stream_predict
from src.v2.readout_v9 import fit_subspace, frozen_traces, ridge_readout
from src.v2.sensor_v9 import FEATURES, HMMParams, SensorRef, default_hmm, l0_ref
from src.v2.stream_spec_v9 import G0Refs, V9Cond, V9Refs
from src.v2.train import Prepared
from src.v2.wm import WMParams, WMSpec, block_avg, block_sum, filter_seq, fit_wm


def _steps(ms: float, dt: float) -> int:
    return int(round(ms / dt))


def jacobians(model: V2Model, x_z: torch.Tensor, clip: float, L: int, B: int, burn: int) -> tuple[torch.Tensor, torch.Tensor]:
    """∂v̄/∂δ ve ∂v̄/∂γ (z' = z·e^γ + δ, kanal başına), Day-0 val pencerelerinde. x_z: [n, C] → (J, J_g) [D, C]"""
    n, C = x_z.shape
    starts = torch.linspace(0, max(0, n - L - 1), B).long()
    xw = torch.stack([x_z[s: s + L] for s in starts.tolist()])               # [B, L, C]
    dev = x_z.device
    delta = torch.zeros(C, device=dev, requires_grad=True)
    gam = torch.zeros(C, device=dev, requires_grad=True)
    model.eval()
    with torch.enable_grad():
        model.reset_state(xw.shape[0])
        xin = clip * torch.tanh((xw * torch.exp(gam) + delta) / clip)
        v, _ = model(xin)                                                    # [B, L, D]
        vbar = v[:, burn:].mean((0, 1))                                      # [D]
        J, Jg = [], []
        for d in range(vbar.shape[0]):
            gd, gg = torch.autograd.grad(vbar[d], (delta, gam), retain_graph=d < vbar.shape[0] - 1)
            J.append(gd)
            Jg.append(gg)
    model.reset_state(1)
    return torch.stack(J).detach(), torch.stack(Jg).detach()


def wm_score_blocks(wm: WMParams, z: torch.Tensor, counts: torch.Tensor, sblock: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sensör blokları için WM işaretli skoru Z_c ve ortalama LOO artığı (Day-0, uyarlanmamış z). → ([nb, C], [nb, C])"""
    p = wm.to(torch.device("cpu"), torch.float64)
    Y = block_avg(z.double().cpu(), p.step)
    N = block_sum(counts.double().cpu(), p.step)
    hp, hf = filter_seq(Y, p.A, p.C, p.d, p.Kf)
    lam = torch.exp((hp @ p.Cp.T + p.dp).clamp(max=20.0))
    eps = Y - hf @ p.C.T - p.d
    loo = eps / (1.0 - (p.C @ p.Kf).diagonal()).clamp(min=1e-3)
    k = sblock // p.step
    nb = Y.shape[0] // k
    lam_b = lam[: nb * k].reshape(nb, k, -1).sum(1)
    X = N[: nb * k].reshape(nb, k, -1).sum(1)
    Z = (X - lam_b) / lam_b.clamp(min=1e-6).sqrt()
    R = loo[: nb * k].reshape(nb, k, -1).mean(1)
    return Z.float(), R.float()


@torch.no_grad()
def build_refs(model: V2Model, cfg: dict[str, Any], primate: str, pr0: Prepared, pres: list[Prepared],
               wm: WMParams | None = None, monitor_pass: bool = True) -> V9Refs:
    """pr0: Day-0 (keep_raw), pres: ÖN günleri (Day-0 istatistikleriyle, keep_raw). Test / AYAR verisi kullanılmaz."""
    v9, dt = cfg["v9"], cfg["time"]["dt_ms"]
    dev = pr0.z.device
    s0 = pr0.session
    tr, va = s0.split("train"), s0.split("val")
    clip = float(cfg["encoder"]["clip"])
    z_tr, n_tr = pr0.z[tr], pr0.counts[tr]
    # WM
    if wm is None:
        spec = WMSpec.from_config(cfg)
        wm = fit_wm(z_tr, n_tr, pr0.z[va], pr0.counts[va], spec)
    wm = wm.to(dev)
    # G0 önselleri (z ve x alanı)
    g0B = _steps(float(v9["g0"]["block_ms"]), dt)
    pre_z = [p.z[p.session.split("train")] for p in pres]
    gz = g0_ref(z_tr, pre_z, g0B, dt, v9).to(dev)
    gx = g0_ref(clip * torch.tanh(z_tr / clip), [clip * torch.tanh(u / clip) for u in pre_z], g0B, dt, v9).to(dev)
    # sensör L0 + WM tabanları
    sB = _steps(float(v9["sensor"]["block_ms"]), dt)
    n80 = tr.start + int(round(float(v9["sensor"]["ref_frac"]) * (tr.stop - tr.start)))
    l0 = l0_ref(pr0.counts[tr.start: n80], sB, dt, v9)
    Zb, Rb = wm_score_blocks(wm, pr0.z[tr.start: n80], pr0.counts[tr.start: n80], sB)
    Zh, _ = wm_score_blocks(wm, pr0.z[n80: tr.stop], pr0.counts[n80: tr.stop], sB)
    zb = block_avg(pr0.z[tr.start: n80].double(), sB)
    zm0, zv0 = zb.mean(0).float(), (zb.var(0) * sB).float().clamp(min=1e-6)
    J, Jg = jacobians(model, pr0.z[va], clip, _steps(2000.0, dt), 16, _steps(500.0, dt))
    # okuma: Day-0 izleri, nöron oranları, alt-uzay
    rc = v9["readout"]
    burn = _steps(float(v9["burnin_ms"]), dt)
    pc_steps = min(tr.stop - tr.start, _steps(1000.0 * float(rc["pc_fit_s"]), dt))
    R0, V0, _ = frozen_traces(model, pr0.x, tr.start, tr.start + pc_steps, 8, burn, every=4)
    W0 = model.readout.w_anchor
    Wpre = []
    if int(rc["n_drift"]) > 0:
        for p in pres:
            ptr = p.session.split("train")
            ps = min(ptr.stop - ptr.start, _steps(1000.0 * float(rc["pre_fit_s"]), dt))
            Rp, _, ip = frozen_traces(model, p.x, ptr.start, ptr.start + ps, 8, burn, every=4)
            yp = p.y[ip]
            Wpre.append(ridge_readout(Rp, yp, float(rc["ridge"])).to(dev))
    k_max = max([int(rc["k"])] + [int(k) for k in rc["k_grid"]])           # akış ilk k sütunu kullanır (KF-k taraması)
    U = fit_subspace(R0, W0, Wpre, k_max, int(rc["n_drift"])).to(dev)
    rbar0 = R0.mean(0)
    vk = torch.einsum("kdn,mkn->mkd", W0, R0)
    u0 = vk.var(1, unbiased=False).mean()
    _, rate0 = stream_predict(model, pr0.x, tr.start, tr.start + pc_steps, 8, burn, 0)
    sref = SensorRef(l0["m"].to(dev), l0["sd"].to(dev), l0["kq"].to(dev), l0["sd_lr"].to(dev), l0["phi"].to(dev), l0["lam"].to(dev), l0["kappa"].to(dev),
                     Zb.mean(0).to(dev), Zb.std(0).clamp(min=1e-3).to(dev), Rb.mean(0).to(dev),
                     Rb.std(0).clamp(min=1e-3).to(dev), zm0.to(dev), zv0.to(dev), J, Jg, V0.mean(0), V0.std(0).clamp(min=1e-3),
                     u0.clamp(min=1e-9))
    # S-BOC tabanları
    boc = {}
    xn = clip * torch.tanh(pr0.z / clip)
    o_fit, o_hold = block_means(xn[tr.start: n80], sB), block_means(xn[n80: tr.stop], sB)
    r_ar1 = fit_score_ref(o_fit, "ar1", float(cfg["bocpd"]["score_eps"]), float(cfg["bocpd"]["var_floor"]))
    t_ar1, _ = calibrate_temper(o_hold, r_ar1, cfg, "ar1")
    boc["boc_ar1"] = (r_ar1.to(dev), t_ar1)
    zz_fit = ((Zb - Zb.mean(0)) / Zb.std(0).clamp(min=1e-3))
    zz_hold = ((Zh - Zb.mean(0)) / Zb.std(0).clamp(min=1e-3))
    r_wz = fit_score_ref(zz_fit, "x", float(cfg["bocpd"]["score_eps"]), float(cfg["bocpd"]["var_floor"]))
    t_wz, _ = calibrate_temper(zz_hold, r_wz, cfg, "x")
    boc["boc_wmz"] = (r_wz.to(dev), t_wz)
    # diğer
    k_lr = int(v9["g2"]["lowrank_k"])
    Uc, _, _ = torch.linalg.svd(wm.C.double(), full_matrices=False)
    V_lr = Uc[:, :max(1, k_lr)].float().to(dev)
    cb = block_avg(z_tr.double(), g0B)
    coral_S0 = (torch.cov(cb.T) * g0B).float().to(dev)
    enc = SpikeEncoderV2.from_config(cfg, s0.D_in)
    enc.fit(s0.x[tr])
    p_spike = (s0.x[tr] > 0).float().mean(0).to(dev)
    F = len(FEATURES)
    hmm0 = {"hmm": HMMParams(torch.zeros(F, device=dev), torch.ones(F, device=dev), torch.eye(F, device=dev), 1.0,
                             "placeholder")}
    refs = V9Refs(wm, G0Refs(gz, gx), sref, hmm0, boc, U, rbar0, V_lr, coral_S0, rate0.to(dev), p_spike,
                  (enc.mean).to(dev), (enc.std + enc.eps).to(dev), pr0.zc0, dict(v9["sensor"]["a_star"]),
                  {"primate": primate, "day0": s0.name, "pre": [p.session.name for p in pres], "wm_method": wm.method,
                   "wm_q": wm.q, "wm_step": wm.step, "boc_temper": {"ar1": t_ar1, "wm_z": t_wz}, "n_drift_days": len(Wpre)})
    if monitor_pass:
        from src.v2.online_v9 import stream_v9
        names = list(v9["sensor"]["variants"])
        res = stream_v9(model, pr0, n80, tr.stop, [V9Cond("A")], refs, cfg, primate, burnin=burn, sensors=names)
        act = res.dec["act"] > 0
        fv = res.dec["featv"][act]                                           # [n, V, F]
        if fv.shape[0] >= 3:
            refs.hmm = {n: default_hmm(fv[:, i].cpu(), v9).to(dev) for i, n in enumerate(names)}
        refs.meta["hmm_default_n"] = int(fv.shape[0])
    return refs


def jsonable(refs: V9Refs) -> dict[str, Any]:
    """Kayıt için özet (refs.json)."""
    return {**refs.meta, "a_star": refs.a_star, "hmm_source": refs.hmm["hmm"].source, "hmm_temper": refs.hmm["hmm"].temper,
            "wm_nll0": float(refs.wm.nll0), "kappa_mean": float(refs.sensor.kappa.mean()),
            "P0m_mean": float(refs.g0.z.P0m.mean()), "qm_mean": float(refs.g0.z.qm.mean())}


@torch.no_grad()
def reref_sensor(refs: V9Refs, model: V2Model, cfg: dict[str, Any], pr_day: Prepared) -> V9Refs:
    """Bir-günü-referans eşlemesi (F3, §12.24 kalibrasyon): sensör L0'ı ve WM / çıktı izleyicisi tabanları `pr_day`'in
    train'inin ilk ref_frac'ından; WM, J ve emisyonlar aynı kalır. pr_day yalnız ÖN ya da Day-0 olabilir (KR-056)."""
    import dataclasses
    v9, dt = cfg["v9"], cfg["time"]["dt_ms"]
    dev = pr_day.z.device
    tr = pr_day.session.split("train")
    sB = _steps(float(v9["sensor"]["block_ms"]), dt)
    n80 = tr.start + int(round(float(v9["sensor"]["ref_frac"]) * (tr.stop - tr.start)))
    l0 = l0_ref(pr_day.counts[tr.start: n80], sB, dt, v9)
    Zb, Rb = wm_score_blocks(refs.wm, pr_day.z[tr.start: n80], pr_day.counts[tr.start: n80], sB)
    zb = block_avg(pr_day.z[tr.start: n80].double(), sB)
    burn = _steps(float(v9["burnin_ms"]), dt)
    stop = min(n80, tr.start + _steps(1000.0 * float(v9["readout"]["pc_fit_s"]), dt))
    R, V, _ = frozen_traces(model, pr_day.x, tr.start, stop, 8, burn, every=4)
    vk = torch.einsum("kdn,mkn->mkd", model.readout.w_anchor, R)
    old = refs.sensor
    sref = SensorRef(l0["m"].to(dev), l0["sd"].to(dev), l0["kq"].to(dev), l0["sd_lr"].to(dev), l0["phi"].to(dev),
                     l0["lam"].to(dev), l0["kappa"].to(dev), Zb.mean(0).to(dev), Zb.std(0).clamp(min=1e-3).to(dev),
                     Rb.mean(0).to(dev), Rb.std(0).clamp(min=1e-3).to(dev), zb.mean(0).float().to(dev),
                     (zb.var(0) * sB).float().clamp(min=1e-6).to(dev), old.J, old.Jg, V.mean(0), V.std(0).clamp(min=1e-3),
                     vk.var(1, unbiased=False).mean().clamp(min=1e-9))
    return dataclasses.replace(refs, sensor=sref, meta={**refs.meta, "sensor_ref_day": pr_day.session.name})
