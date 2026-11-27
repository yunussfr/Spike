"""V9 sensörü: işaretli kanal CUSUM'ları → L2 toplama → yapışkan HMM → eylem başına Bayes kapıları
(ARCHITECTURE.md §12.24, KR-054).

Tek (paylaşılan) sensör bankası: girdisi ham sayımlar (L1), WM izleme yolu (donuk WM, uyarlanmamış z) ve koşul 0'ın
(donuk A) çıktıları. Ağırlık eğitmez; yalnız regülatörler okur (KV3). Etiket kullanmaz (KV6). Referanslar (L0)
Day-0 train'in ilk `ref_frac`'ından; emisyonlar F3 kalibrasyonundan (yoksa Day-0 ayrılmış diliminin özellik
dağılımından varsayılan). Durum yerinde güncellenir (CUDA Graph uyumlu); blok / karar sınırını akış bilir.

L1 istatistikleri log-olabilirlik oranı (nat) ölçeğinde birleşir: Gauss ortalama CUSUM'u κ ölü bantla 2κ·S,
quasi-Poisson oran-oranı ve kazanç CUSUM'ları doğrudan LLR. L_c = max(etkin istatistikler).
"""

import math
from dataclasses import dataclass, fields
from typing import Any

import torch

STATS = ("mean", "rate", "gain", "wm", "ident")
FEATURES = ("dense", "sparse", "bhat", "z_bias", "latent", "heads", "dead")
N_STATES = 4                              # 0 Day-0 benzeri, 1 kaymış, 2a geçici (0'dan), 2b geçici (1'den)


@dataclass
class SensorRef:
    """L0 (kanal başına; ham sayım blok ortalamaları) + WM izleme yolu ve çıktı izleyicisi referansları."""
    m: torch.Tensor                       # [C] blok ortalaması (sayım / adım)
    sd: torch.Tensor                      # [C] blok ortalamasının sd'si (kazanç CUSUM'u)
    kq: torch.Tensor                      # [C] kazanç quasi-ölçeği max(1, (κ − 1)/2), κ: blok ortalamasının basıklığı
    sd_lr: torch.Tensor                   # [C] uzun dönem sd (ρ düzeltmeli; ortalama CUSUM'u)
    phi: torch.Tensor                     # [C] aşırı yayılım Var(X)/E(X)
    lam: torch.Tensor                     # [C] adım başına oran
    kappa: torch.Tensor                   # [C] ölü bant (u birimi)
    z_mu: torch.Tensor                    # [C] WM işaretli skorunun Day-0 ortalaması
    z_sd: torch.Tensor                    # [C]
    r_mu: torch.Tensor                    # [C] LOO artığının (sensör bloğu ort.) Day-0 ortalaması
    r_sd: torch.Tensor                    # [C]
    zm0: torch.Tensor                     # [C] z'nin Day-0 ortalaması (b̂ için)
    zv0: torch.Tensor                     # [C] z'nin Day-0 varyansı
    J: torch.Tensor                       # [D, C] ∂v̄/∂(kanal ofseti), donuk model (çevrimdışı autograd)
    Jg: torch.Tensor                      # [D, C] ∂v̄/∂(ln kanal kazancı)
    v_mu: torch.Tensor                    # [D] Day-0 kodlanmış hız ortalaması (donuk A)
    v_sd: torch.Tensor                    # [D]
    u0: torch.Tensor                      # [] Day-0 başlık uyuşmazlığı ortalaması

    def to(self, device: torch.device) -> "SensorRef":
        return SensorRef(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


@dataclass
class HMMParams:
    """Emisyonlar (tüm özellikler üzerinde; varyant kendi alt kümesini seçer) ve tavlama."""
    mu0: torch.Tensor                     # [F] durum 0 ortalaması
    mu1: torch.Tensor                     # [F] durum 1 ortalaması
    cov: torch.Tensor                     # [F, F] ortak kovaryans (monoton olabilirlik oranı)
    temper: float
    source: str                           # default | calibrated

    def to(self, device: torch.device) -> "HMMParams":
        return HMMParams(self.mu0.to(device), self.mu1.to(device), self.cov.to(device), self.temper, self.source)


@dataclass
class SensorSpec:
    block: int                            # sensör bloğu (adım)
    wm_per_block: int                     # sensör bloğu başına WM bloğu
    theta_up: float
    gamma_up: float
    h_loc: float
    p0: float
    fdr_q: float
    lam_feat: float                       # özellik EMA'ları (blok başına)
    variants: dict[str, dict[str, list[str]]]
    stay: list[float]
    p_persist: float
    p_transient: float
    p_new: float
    outlier_eps: float
    outlier_scale: float
    omega_k: int
    smooth_lag: int
    lam_floor: float
    boc_sources: list[str]

    @classmethod
    def from_config(cls, cfg: dict[str, Any], primate: str, wm_step: int) -> "SensorSpec":
        s, dt = cfg["v9"]["sensor"], cfg["time"]["dt_ms"]
        block = int(round(float(s["block_ms"]) / dt))
        if block % wm_step:
            raise ValueError("v9.sensor.block_ms WM adımının katı olmalı")
        h = s["hmm"]
        blk_s = block * dt / 1000.0
        return cls(block, block // wm_step, float(s["theta_up"]), float(s["gamma_up"]), float(s["h_loc"]),
                   float(s["p0"][primate]), float(s["fdr_q"]), 1.0 - math.exp(-blk_s / float(s["feat_tau_s"])),
                   {k: {"stats": list(v["stats"]), "features": list(v["features"])} for k, v in s["variants"].items()},
                   [float(x) for x in h["stay"]], float(h["p_persist"]), float(h["p_transient"]), float(h["p_new"]),
                   float(h["outlier_eps"]), float(h["outlier_scale"]), int(h["omega_k"]), int(h["smooth_lag"]),
                   float(cfg["v9"]["wm"]["lam_floor"]), ["boc_" + x for x in s.get("boc_sources", ["ar1", "wm_z"])])


def transition_matrix(sp: SensorSpec) -> torch.Tensor:
    """A [4, 4] (satır: önceki durum). 0 → 2a (geçici) / 1; 1 → 2b / 0; 2a → 1 (kalıcı) / 0; 2b → 0 (kalıcı) / 1."""
    s0, s1, s2a, s2b = sp.stay
    A = torch.zeros(N_STATES, N_STATES, dtype=torch.float64)
    A[0, 0], A[0, 2], A[0, 1] = s0, (1 - s0) * sp.p_transient, (1 - s0) * (1 - sp.p_transient)
    A[1, 1], A[1, 3], A[1, 0] = s1, (1 - s1) * sp.p_transient, (1 - s1) * (1 - sp.p_transient)
    A[2, 2], A[2, 1], A[2, 0] = s2a, (1 - s2a) * sp.p_persist, (1 - s2a) * (1 - sp.p_persist)
    A[3, 3], A[3, 0], A[3, 1] = s2b, (1 - s2b) * sp.p_persist, (1 - s2b) * (1 - sp.p_persist)
    return A


def l0_ref(counts_ref: torch.Tensor, block: int, dt_ms: float, cfg9: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Ham sayımlar [n, C] (referans günün ilk ref_frac'ı) → m, sd_lr, phi, lam, kappa (§12.24 L0)."""
    s = cfg9["sensor"]
    x = counts_ref.double()
    nb = x.shape[0] // block
    X = x[: nb * block].reshape(nb, block, -1).sum(1)                        # [nb, C] blok sayımları
    xm = X / block
    m = xm.mean(0)
    sd = xm.std(0).clamp(min=1e-6)
    xc = xm - m
    kq = ((xc / sd).pow(4).mean(0) - 1.0).div(2.0).clamp(min=1.0)           # u² varyansı (κ − 1); Gauss'ta 2
    rho = ((xc[1:] * xc[:-1]).sum(0) / xc[:-1].pow(2).sum(0).clamp(min=1e-12)).clamp(-0.9, 0.95)
    sd_lr = sd * torch.sqrt((1 + rho) / (1 - rho))
    phi = (X.var(0) / X.mean(0).clamp(min=1e-6)).clamp(min=1.0)
    W = max(2, int(round(float(s["intra_window_s"]) * 1000.0 / (block * dt_ms))))
    nw = nb // W
    if nw >= 2:
        wmn = xm[: nw * W].reshape(nw, W, -1).mean(1)
        dev = (wmn - m).abs()
        q = torch.quantile(dev, float(s["kappa_q"]), dim=0)
    else:
        q = torch.zeros_like(m)
    kappa = torch.maximum(torch.full_like(m, float(s["d_min"]) / 2.0), q / sd_lr)
    return {"m": m.float(), "sd": sd.float(), "kq": kq.float(), "sd_lr": sd_lr.float(), "phi": phi.float(), "lam": m.float().clamp(min=1e-6),
            "kappa": kappa.float()}


def default_hmm(feat: torch.Tensor, cfg9: dict[str, Any]) -> HMMParams:
    """F3 öncesi varsayılan emisyon: durum 0 = Day-0 ayrılmış diliminin özellikleri, durum 1 = +sep·sd."""
    h = cfg9["sensor"]["hmm"]
    mu0 = feat.double().mean(0)
    cov = torch.cov(feat.double().T) if feat.shape[0] > 2 else torch.eye(feat.shape[1], dtype=torch.float64)
    cov = shrink_cov(cov, float(h["shrink"]))
    mu1 = mu0 + float(h["default_sep"]) * cov.diagonal().sqrt()
    return HMMParams(mu0.float(), mu1.float(), cov.float(), float(h["temper"]), "default")


def shrink_cov(cov: torch.Tensor, s: float) -> torch.Tensor:
    d = cov.diagonal().clamp(min=1e-6)
    return (1 - s) * cov + s * torch.diag(d) + 1e-6 * torch.eye(cov.shape[0], dtype=cov.dtype)


def fit_hmm(neg: torch.Tensor, pos: torch.Tensor, cfg9: dict[str, Any], temper: float) -> HMMParams:
    """Kalibrasyon (F3): negatif (durum 0) ve pozitif (durum 1) özellikler → ortak kovaryanslı Gauss emisyonlar."""
    h = cfg9["sensor"]["hmm"]
    mu0 = neg.double().mean(0)
    rc0 = neg.double() - mu0
    cov = shrink_cov(rc0.T @ rc0 / max(1, rc0.shape[0] - 1), float(h["shrink"]))
    sd0 = cov.diagonal().clamp(min=1e-6).sqrt()
    mu1 = torch.maximum(pos.double().mean(0), mu0 + 1.5 * sd0)
    return HMMParams(mu0.float(), mu1.float(), cov.float(), temper, "calibrated")


class SensorBank:
    """Paylaşılan sensör. Varyantlar: S-HMM özellik altkümeleri (`v9.sensor.variants`) + S-BOC tabanları.
    Çıkış (karar başına, varyant başına): A_ton, Ω, π0, π̃0. FDR listesi ana varyanttan ("hmm")."""

    def __init__(self, sp: SensorSpec, ref: SensorRef, hmm: dict[str, HMMParams], boc: dict[str, Any],
                 device: torch.device, names: list[str], q: int) -> None:
        self.sp, self.ref = sp, ref
        C = ref.m.shape[0]
        self.C, self.dev = C, device
        self.names = names                                                   # kullanılan varyantlar (sıra = indeks)
        self.hmm_names = [n for n in names if not n.startswith("boc_")]
        self.boc = {n: boc[n] for n in names if n.startswith("boc_")}       # isim → BOCPD (yerinde)
        Fall = len(FEATURES)
        self.fidx = {n: torch.tensor([FEATURES.index(f) for f in sp.variants[n]["features"]], device=device)
                     for n in self.hmm_names}
        self.smask = {n: torch.tensor([1.0 if s in sp.variants[n]["stats"] else 0.0 for s in STATS], device=device)
                      for n in self.hmm_names}
        self.hmm = {n: (hmm.get(n) or hmm["hmm"]).to(device) for n in self.hmm_names}   # varyant başına emisyon
        self.logA = torch.log(transition_matrix(sp).clamp(min=1e-300)).float().to(device)   # [4, 4]
        self.emis = {}
        for n in self.hmm_names:
            ix, hp = self.fidx[n], self.hmm[n]
            cov = hp.cov[ix][:, ix]
            P = torch.linalg.inv(cov)
            ld = torch.logdet(cov)
            mus = torch.stack([hp.mu0[ix], hp.mu1[ix], hp.mu1[ix], hp.mu0[ix]])   # [4, f]: 2a kaymış, 2b Day-0 gibi
            self.emis[n] = (mus, P, ld, len(ix), hp.temper)
        z = lambda *s: torch.zeros(*s, device=device)                       # noqa: E731
        self.S = z(2, C)                                                     # ortalama CUSUM ±
        self.P = z(2, C)                                                     # oran-oranı ±
        self.V = z(2, C)                                                     # kazanç ±
        self.Zs = z(2, C)                                                    # WM işaretli skor ±
        self.R = z(2, C)                                                     # kimlik (LOO) ±
        self.L = z(C)                                                        # birleşik (ana varyant)
        self.cnt = z(C)                                                      # blok sayımı birikimi
        self.lam_wm = z(C)                                                   # blok boyunca Σ λ̂ (WM)
        self.loo = z(C)                                                      # blok boyunca Σ LOO artığı
        self.nwm = z(())
        self.xn = z(C)                                                       # S-BOC(ar1): x_norm blok toplamı
        self.nst = z(())
        self.dm = z(C)                                                       # EMA z (b̂)
        self.dv = z(C)
        self.vb = z(ref.v_mu.shape[0])                                       # EMA kodlanmış hız (A)
        self.ub = z(())                                                      # EMA başlık uyuşmazlığı
        self.hb = z(q)                                                       # EMA gizil (izleme yolu)
        self._stats = z(len(STATS), C)
        self.fdr = z(C)
        self.feat = z(Fall)
        self.featv = z(len(self.hmm_names), Fall)                            # varyant başına tüm özellikler (kalibrasyon)
        self.dead = z(C)
        nv = len(self.hmm_names)
        self.loga = z(nv, N_STATES)
        self.xi = z(nv, sp.omega_k)
        self.lagL = z(nv, sp.smooth_lag, N_STATES)                           # son L log-olabilirlik
        self.laga = z(nv, sp.smooth_lag + 1, N_STATES)                       # son L + 1 log α
        self.started = z(())
        self.out = z(len(names), 4)                                          # A_ton, Ω, π0, π̃0
        self.reset_state()

    def tensors(self) -> list[torch.Tensor]:
        ts = [self.S, self.P, self.V, self.Zs, self.R, self.L, self.cnt, self.lam_wm, self.loo, self.nwm, self.xn,
              self.nst, self.dm, self.dv, self.vb, self.ub, self.fdr, self.feat, self.featv, self.dead, self.loga, self.xi,
              self.lagL, self.laga, self.started, self.out, self.hb, self._stats]
        for b in self.boc.values():
            ts += [b.log_pd, b.log_pr, b.mu, b.kappa, b.alpha, b.beta, b.bsum, b.bcnt, b.o_prev, b.has_prev, b.y, b.a,
                   b.n_recent]
        return ts

    def reset_state(self) -> None:
        sp = self.sp
        for t in (self.S, self.P, self.V, self.Zs, self.R, self.L, self.cnt, self.lam_wm, self.loo, self.nwm, self.xn,
                  self.nst, self.dv, self.vb, self.ub, self.fdr, self.feat, self.featv, self.dead, self.xi, self.lagL,
                  self.started, self.out, self.hb, self._stats):
            t.zero_()
        self.dm.copy_(self.ref.zm0)
        self.dv.copy_(self.ref.zv0)
        self.vb.copy_(self.ref.v_mu)
        pinit = torch.tensor([1 - sp.p_new, sp.p_new, 1e-12, 1e-12], device=self.dev)
        self.loga.copy_(torch.log(pinit / pinit.sum()).expand_as(self.loga))
        self.laga.copy_(self.loga.unsqueeze(1).expand_as(self.laga))
        self.out[:, 2] = 1.0 - sp.p_new
        self.out[:, 3] = 1.0 - sp.p_new
        for b in self.boc.values():
            b.reset_state()

    # --- adım düzeyi birikimler --------------------------------------------------------------------------------------
    def accumulate(self, counts: torch.Tensor, xnorm: torch.Tensor, act: torch.Tensor) -> None:
        """Her adım: sayım [C], x_norm [C] (S-BOC ar1). act: [] (skorlanan)."""
        self.cnt.add_(counts * act)
        self.xn.add_(xnorm * act)
        self.nst.add_(act)

    def wm_step(self, lam_hat: torch.Tensor, loo: torch.Tensor, h_post: torch.Tensor, act: torch.Tensor) -> None:
        """WM izleme yolu (her WM bloğu): λ̂ [C] blok sayımı, LOO artığı [C], sonsal gizil [q]."""
        self.lam_wm.add_(lam_hat * act)
        self.loo.add_(loo * act)
        self.nwm.add_(act)
        lam = self.sp.lam_feat / self.sp.wm_per_block
        self.hb.copy_(self.hb + lam * act * (h_post - self.hb))

    # --- blok sonu (L1 + L2) -----------------------------------------------------------------------------------------
    def block_end(self, zblk: torch.Tensor, v_mon: torch.Tensor, u_mon: torch.Tensor, dead: torch.Tensor,
                  act: torch.Tensor) -> None:
        """zblk: [C] bloğun z ortalaması (uyarlanmamış), v_mon: [D] donuk A'nın bloğun son çıktısı, u_mon: []
        başlık uyuşmazlığı, dead: [C]. act: [] (blok tamamen skorlanan dilimde)."""
        sp, ref = self.sp, self.ref
        B = sp.block
        full = (self.nst >= B - 0.5).float() * act
        X = self.cnt
        x = X / B
        u = (x - ref.m) / ref.sd_lr
        k = ref.kappa
        f = full > 0
        S1 = torch.stack([(self.S[0] + u - k).clamp(min=0.0), (self.S[1] - u - k).clamp(min=0.0)])
        lt = math.log(sp.theta_up)
        inc_p = (X * lt - B * ref.lam * (sp.theta_up - 1.0)) / ref.phi
        inc_m = (X * (-lt) - B * ref.lam * (1.0 / sp.theta_up - 1.0)) / ref.phi
        P1 = torch.stack([(self.P[0] + inc_p).clamp(min=0.0), (self.P[1] + inc_m).clamp(min=0.0)])
        v = ((x - ref.m) / ref.sd).pow(2)                                   # kazanç: blok sd'siyle (marjinal varyans)
        g = sp.gamma_up
        V1 = torch.stack([(self.V[0] + (-0.5 * math.log(g) + 0.5 * (1 - 1 / g) * v) / ref.kq).clamp(min=0.0),
                          (self.V[1] + (0.5 * math.log(g) + 0.5 * (1 - g) * v) / ref.kq).clamp(min=0.0)])
        lam_b = self.lam_wm.clamp(min=sp.lam_floor)
        Zc = (X - lam_b) / lam_b.sqrt()
        zz = (Zc - ref.z_mu) / ref.z_sd
        Z1 = torch.stack([(self.Zs[0] + zz - k).clamp(min=0.0), (self.Zs[1] - zz - k).clamp(min=0.0)])
        rr = (self.loo / self.nwm.clamp(min=1.0) - ref.r_mu) / ref.r_sd
        R1 = torch.stack([(self.R[0] + rr - k).clamp(min=0.0), (self.R[1] - rr - k).clamp(min=0.0)])
        self.S.copy_(torch.where(f, S1, self.S))
        self.P.copy_(torch.where(f, P1, self.P))
        self.V.copy_(torch.where(f, V1, self.V))
        self.Zs.copy_(torch.where(f, Z1, self.Zs))
        self.R.copy_(torch.where(f, R1, self.R))
        # LLR ölçeği ve birleşik L_c (ana varyant: tüm istatistikler)
        stats = torch.stack([2 * k * self.S.max(0).values, self.P.max(0).values, self.V.max(0).values,
                             2 * k * self.Zs.max(0).values, 2 * k * self.R.max(0).values])   # [5, C]
        self._stats = stats
        L = stats.max(0).values
        self.L.copy_(L)
        # MD-FDR (BH) kanal listesi: p_c ≈ exp(−L_c)
        p = torch.exp(-L).clamp(max=1.0)
        ps, _ = torch.sort(p)
        Cn = p.shape[0]
        thr = sp.fdr_q * torch.arange(1, Cn + 1, device=p.device) / Cn
        ok = ps <= thr
        kmax = (ok.float() * torch.arange(1, Cn + 1, device=p.device)).max()
        cut = torch.where(kmax > 0, ps.gather(0, (kmax - 1).clamp(min=0).long().view(1))[0], torch.zeros((), device=p.device))
        self.fdr.copy_(torch.where(f, ((p <= cut) & (kmax > 0)).float(), self.fdr))
        # özellik EMA'ları
        lf = sp.lam_feat * full
        self.dm.copy_(self.dm + lf * (zblk - self.dm))
        self.dv.copy_(self.dv + lf * ((zblk - self.dm).pow(2) * B - self.dv))
        self.vb.copy_(self.vb + lf * (v_mon - self.vb))
        self.ub.copy_(self.ub + lf * (u_mon - self.ub))
        self.dead.copy_(dead)
        # S-BOC tabanları (blok)
        for name, b in self.boc.items():
            if name == "boc_ar1":
                o = self.xn / self.nst.clamp(min=1.0)
            else:
                o = zz
            b.update_block(o, torch.ones_like(o), full)
        for t in (self.cnt, self.lam_wm, self.loo, self.nwm, self.xn, self.nst):
            t.zero_()

    def features(self) -> torch.Tensor:
        """Tüm özellikler [F] (FEATURES sırası), ana varyantın L'siyle."""
        return self._features(self.L)

    def _features(self, L: torch.Tensor) -> torch.Tensor:
        sp, ref = self.sp, self.ref
        p0 = sp.p0
        G = torch.logaddexp(torch.full_like(L, math.log(1 - p0)), math.log(p0) + L).sum()
        dmz = self.dm - ref.zm0
        dlg = 0.5 * torch.log(self.dv.clamp(min=1e-6) / ref.zv0.clamp(min=1e-6))
        bhat = ref.J @ dmz + ref.Jg @ dlg
        zb = ((self.vb - ref.v_mu) / ref.v_sd).norm()
        lat = self.hb.norm()
        return torch.stack([torch.log1p(G.clamp(min=0.0)), torch.log1p(L.max()), torch.log1p(bhat.norm()), zb,
                            lat, self.ub / ref.u0.clamp(min=1e-6), self.dead.mean()])

    # --- karar (L3) --------------------------------------------------------------------------------------------------
    def _loglik(self, name: str, o: torch.Tensor) -> torch.Tensor:
        mus, P, ld, f, _ = self.emis[name]
        # Monoton olabilirlik oranı: o <= mu0 durum 0'da ceza almaz; o >= mu1 durum 1'de ceza almaz
        d0 = (o - mus[0]).clamp(min=0.0)                                     # [f]
        d1 = (o - mus[1]).clamp(max=0.0)                                     # [f]
        d = torch.stack([d0, d1, d1, d0])                                    # [4, f]
        q = ((d @ P) * d).sum(1)
        c = -0.5 * (ld + f * math.log(2 * math.pi))
        sc = self.sp.outlier_scale
        l_in = c - 0.5 * q
        l_out = c - f * math.log(sc) - 0.5 * q / sc ** 2
        e = self.sp.outlier_eps
        return torch.logaddexp(math.log(1 - e) + l_in, math.log(e) + l_out)  # [4]

    def decide(self, act: torch.Tensor, forced_feat: torch.Tensor | None = None) -> torch.Tensor:
        """Karar adımı: özellikler → her HMM varyantının ileri filtresi; S-BOC çıkışları. act: [] → out [V, 4]"""
        sp = self.sp
        full_feat = self.features() if forced_feat is None else forced_feat
        self.feat.copy_(full_feat)
        a = act > 0
        for vi, name in enumerate(self.hmm_names):
            stats = self._stats * self.smask[name].unsqueeze(1)
            Lv = stats.max(0).values
            fall = self._features(Lv)
            self.featv[vi].copy_(fall)
            fv = fall[self.fidx[name]]
            ll = self.emis[name][4] * self._loglik(name, fv)                 # [4] tavlanmış
            prev = self.loga[vi]
            pred = torch.logsumexp(prev.unsqueeze(1) + self.logA, 0)         # [4]
            new = ll + pred
            Z = torch.logsumexp(new, 0)
            new = new - Z
            # ξ_j = P(s_{j−1} ∈ {0, 2a}, s_j = 1 | o_1:j)
            src = torch.stack([prev[0] + self.logA[0, 1], prev[2] + self.logA[2, 1]])
            xi = torch.exp(torch.logsumexp(src, 0) + ll[1] - Z)
            xi_buf = torch.cat([self.xi[vi, 1:], xi.view(1)])
            omega = 1.0 - torch.prod(1.0 - xi_buf.clamp(0.0, 1.0))
            # sabit gecikmeli düzleştirme: P(s_{j−L} = 0 | o_1:j)
            lagL = torch.cat([self.lagL[vi, 1:], ll.view(1, -1)])            # [L, 4]
            laga = torch.cat([self.laga[vi, 1:], new.view(1, -1)])           # [L + 1, 4]
            lb = torch.zeros(N_STATES, device=new.device)
            for t in range(sp.smooth_lag - 1, -1, -1):
                lb = torch.logsumexp(self.logA + (lagL[t] + lb).unsqueeze(0), 1)
            post = laga[0] + lb
            post = torch.exp(post - torch.logsumexp(post, 0))
            pa = torch.exp(new)
            outv = torch.stack([pa[1] + pa[3], omega, pa[0], post[0]])
            self.loga[vi].copy_(torch.where(a, new, prev))
            self.xi[vi].copy_(torch.where(a, xi_buf, self.xi[vi]))
            self.lagL[vi].copy_(torch.where(a, lagL, self.lagL[vi]))
            self.laga[vi].copy_(torch.where(a, laga, self.laga[vi]))
            oi = self.names.index(name)
            self.out[oi].copy_(torch.where(a, outv, self.out[oi]))
        for name, b in self.boc.items():
            oi = self.names.index(name)
            outv = torch.stack([b.a, b.n_recent.clamp(0.0, 1.0), 1.0 - b.a, 1.0 - b.a])
            self.out[oi].copy_(torch.where(a, outv, self.out[oi]))
        return self.out


def gate(a_ton: torch.Tensor, a_star: float, w: float) -> torch.Tensor:
    """h_m = clamp((A_ton − a*_m)/w_m, 0, 1)"""
    return ((a_ton - a_star) / w).clamp(0.0, 1.0)


def bayes_threshold(gain: float, cost: float) -> float:
    """a*_m = C_m/(G_m + C_m); G ≤ 0 → 1 (eylem asla)."""
    if gain <= 0:
        return 1.0
    return float(min(0.99, max(0.01, max(cost, 0.0) / (gain + max(cost, 0.0)))))


def hmm_replay(feat: torch.Tensor, hp: HMMParams, fidx: list[int], sp: SensorSpec, temper: float | None = None
               ) -> torch.Tensor:
    """Kayıtlı özellik dizisinde (feat [n, F]) ileri filtre → A_ton [n] (F3 kalibrasyonu; decide ile aynı model)."""
    ix = torch.tensor(fidx)
    cov = hp.cov.cpu()[ix][:, ix].double()
    P, ld = torch.linalg.inv(cov), torch.logdet(cov)
    mus = torch.stack([hp.mu0.cpu()[ix], hp.mu1.cpu()[ix], hp.mu1.cpu()[ix], hp.mu0.cpu()[ix]]).double()
    f = len(fidx)
    logA = torch.log(transition_matrix(sp).clamp(min=1e-300))
    t = hp.temper if temper is None else temper
    pinit = torch.tensor([1 - sp.p_new, sp.p_new, 1e-12, 1e-12], dtype=torch.float64)
    loga = torch.log(pinit / pinit.sum())
    out = torch.zeros(feat.shape[0], dtype=torch.float64)
    c = -0.5 * (ld + f * math.log(2 * math.pi))
    sc, e = sp.outlier_scale, sp.outlier_eps
    fd = feat.cpu().double()
    for j in range(fd.shape[0]):
        o = fd[j, ix]
        d0 = (o - mus[0]).clamp(min=0.0)
        d1 = (o - mus[1]).clamp(max=0.0)
        d = torch.stack([d0, d1, d1, d0])
        q = ((d @ P) * d).sum(1)
        ll = torch.logaddexp(math.log(1 - e) + c - 0.5 * q, math.log(e) + c - f * math.log(sc) - 0.5 * q / sc ** 2)
        new = t * ll + torch.logsumexp(loga.unsqueeze(1) + logA, 0)
        loga = new - torch.logsumexp(new, 0)
        pa = torch.exp(loga)
        out[j] = pa[1] + pa[3]
    return out.float()
