"""V9-sim: kapalı döngü simülatörü (F7; ARCHITECTURE.md §12.28, KR-054).

Kodlayıcı-beyin: Day-0'a uydurulmuş Poisson LDS (donuk WM'nin gizil dinamiği) + niyet ayarı:
    h_{k+1} = A·h_k + w,   log λ_k = c^Pᵀ·h_k + B_v·c_k + d + ξ_null     (WM bloğu; adım başına λ/step)
B_v, Day-0 train'de [ĥ⁻, hız] üzerinde Poisson GLM ile; ξ_null: dekoderin (J) sıfır uzayında geri besleme hatası.
Kullanıcılar (görsel gecikme τ_vis, iç model uyumsuzluğu):
    refit  niyet = hız·birim(hedef − gecikmeli imleç)                        (ReFIT varsayımıyla tutarlı)
    plm    parçalı doğrusal: hız = min(v_max, kazanç·mesafe / yakın)·yön; imleç tahmini = gecikmeli imleç + iç modelle
           (1 + uyumsuzluk) ölçekli kendi çıkışının integrali (Willett vd. PLM'i)
    lqg    tek-integratör LQR (Riccati) + aynı iç model kestirimi
İmleç x(t+1) = x(t) + Δt·g·v̂ (g: dekoder kazancı; isteğe bağlı ek yumuşatma). Dekoder V9 akışıdır (`_StreamV9`),
adım adım sürülür (graf yok). Etiketler: gecikmeli "gerçek" etiket = kullanıcının niyeti (yer gerçeği); ReFIT yönü
imleç ve hedeften. Efference copy'nin değeri ayrı ölçülür: gecikmeli imleç + hedef girdili WM ile girdisiz WM'nin
fp-bps farkı (`efference_value`).
"""

import math
from dataclasses import dataclass
from typing import Any, Callable

import torch

from src.v2.intent import refit_direction
from src.v2.model import V2Model
from src.v2.online_v9 import _StreamV9
from src.v2.stream_spec_v9 import V9Cond, V9Refs
from src.v2.wm import WMParams, WMSpec, bits_per_spike, block_avg, block_sum, filter_seq, finalize, fit_lds, fit_poisson_readout


@dataclass
class Brain:
    A: torch.Tensor                       # [q, q]
    Lq: torch.Tensor                      # [q, q] süreç gürültüsü Cholesky
    Cp: torch.Tensor                      # [C, q]
    Bv: torch.Tensor                      # [C, D]
    dp: torch.Tensor                      # [C]
    null: torch.Tensor                    # [C, C] dekoder sıfır uzayı izdüşümü
    step: int                             # WM bloğu (adım)


def fit_brain(wm: WMParams, z_tr: torch.Tensor, n_tr: torch.Tensor, y_tr: torch.Tensor, J: torch.Tensor, l2: float,
              iters: int) -> Brain:
    """Day-0 train: z [n, C], sayım [n, C], standart hız [n, D]; J [D, C] (sensör referansındaki dekoder türevi)."""
    p = wm.to(torch.device("cpu"), torch.float64)
    Y = block_avg(z_tr.double().cpu(), p.step)
    N = block_sum(n_tr.double().cpu(), p.step)
    V = block_avg(y_tr.double().cpu(), p.step)
    hp, _ = filter_seq(Y, p.A, p.C, p.d, p.Kf)
    W, d = fit_poisson_readout(torch.cat([hp, V], 1), N, l2, iters)
    q = p.q
    Jd = J.double().cpu()
    null = torch.eye(Jd.shape[1], dtype=torch.float64) - torch.linalg.pinv(Jd) @ Jd
    Lq = torch.linalg.cholesky(p.Q + 1e-9 * torch.eye(q, dtype=torch.float64))
    return Brain(p.A.float(), Lq.float(), W[:, :q].float(), W[:, q:].float(), d.float(), null.float(), p.step)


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
    cursor, target = torch.zeros(2), _new_target(sp, g)
    hold, t_trial, hits, acq_times = 0, 0, 0, []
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
                h = brain.A @ h + brain.Lq @ torch.randn(q, generator=g)
                xi = brain.null @ torch.randn(brain.Cp.shape[0], generator=g) * sp.null_noise
                lam_blk = brain.Cp @ h + brain.Bv @ c_std.cpu() + brain.dp + xi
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
                if hold >= sp.hold:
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
    minutes = n_steps * sp.dt_ms / 60000.0
    S = st.S
    extra = {
        "delta_norm": S["Delta"].flatten(1).norm(dim=1).detach().cpu(),      # [E]
        "ds_norm": S["Ds"].flatten(1).norm(dim=1).detach().cpu(),            # [E]
        "dom": S["dom"].detach().cpu(),                                      # [E]
    }
    return {"hits_per_min": hits / minutes, "acq_s": float(torch.tensor(acq_times).mean()) if acq_times else float("nan"),
            "pred": P, "intent": I, "cursor": torch.stack(curs), "target": torch.stack(tgts), "user": user_kind,
            "counts": torch.stack(cnts), "z": torch.stack(zs), "sig": torch.stack(sigs), "extra": extra,
            "drift": drift, "gain": gain, "smooth_ms": smooth_ms, "drive": conds[drive].name, "onset": onset}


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
