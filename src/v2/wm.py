"""Beyincik-WM: donuk gizil dünya modeli (ARCHITECTURE.md §12.23, KR-054).

Day-0 train'de, kırpma öncesi z'nin Δt_wm (16–20 ms) blok ortalamaları ȳ_k [C] üzerinde doğrusal-Gauss LDS:
    h_{k+1} = A·h_k + B_u·u_k + w,   w ~ N(0, Q)            [q]
    ȳ_k     = C·h_k + d + v,         v ~ N(0, diag(r))     [C]
uydurulur: PCA tabanlı alt-uzay başlangıcı + kararlı-hal EM (sabit kovaryanslı Kalman yumuşatıcı). DARE → kararlı K_f, S.
Poisson okuması (kanal başına exp-GLM, blok sayımları): λ̂_i = exp(c^P_iᵀ·ĥ⁻ + d^P_i).
Çevrimiçi filtre (`WMFilter`) donuktur (η_cer yok); yalnız ĥ durumu ilerler:
    ĥ⁻ = A·ĥ (+B_u u);  e = ȳ − C·ĥ⁻ − d (eksik kanalda 0);  ĥ = ĥ⁻ + K_f·e;  ε = ȳ − C·ĥ − d  (= R·S⁻¹·e)
K1 kapısı (`gate_scores`, Day-0 val): SS_100 (gizilde sönümlü persistence'a karşı), fp-bps, co-bps.
FB1 (`method: fa`): statik FA öğretmeni (A = 0, Q = I).
Uydurma çevrimdışıdır (KV2: çevrimdışı uydurmalar serbest); hiçbir sabit kodda değil, `v9.wm.*` YAML'dan (KV8).
"""

import math
from dataclasses import dataclass, fields
from typing import Any

import torch

LOG2 = math.log(2.0)


@dataclass
class WMSpec:
    step: int                             # WM bloğu (4 ms adım sayısı)
    q: int
    method: str                           # em | fa
    em_iters: int
    max_fit_blocks: int
    ridge: float
    r_floor: float
    dare_iters: int
    dare_tol: float
    input: str                            # none | target
    glm_iters: int
    glm_l2: float
    horizons: list[int]                   # ileri tahmin ufukları (blok)
    gate_h: int                           # K1'deki ufuk (blok)
    cosmooth_frac: float
    cosmooth_seed: int
    lam_floor: float

    @classmethod
    def from_config(cls, cfg: dict[str, Any], q: int | None = None, step_ms: float | None = None,
                    method: str | None = None) -> "WMSpec":
        w, dt = cfg["v9"]["wm"], cfg["time"]["dt_ms"]
        sm = float(step_ms if step_ms is not None else w["step_ms"])
        step = int(round(sm / dt))
        if step < 1 or abs(step * dt - sm) > 1e-9:
            raise ValueError(f"v9.wm.step_ms ({sm}) Δt'nin tam katı olmalı")
        blk = lambda ms: max(1, int(round(float(ms) / (step * dt))))   # noqa: E731
        return cls(step, int(q if q is not None else w["q"]), str(method or w["method"]), int(w["em_iters"]),
                   int(w["max_fit_blocks"]), float(w["ridge"]), float(w["r_floor"]), int(w["dare_iters"]),
                   float(w["dare_tol"]), str(w["input"]), int(w["glm_iters"]), float(w["glm_l2"]),
                   [blk(h) for h in w["horizons_ms"]], blk(w["gate_h_ms"]), float(w["cosmooth_frac"]),
                   int(w["cosmooth_seed"]), float(w["lam_floor"]))


@dataclass
class WMParams:
    """Donuk WM parametreleri ve Day-0 hedefleri. Tensörler float32 (cihazda) ya da float64 (uydurmada)."""
    A: torch.Tensor                       # [q, q]
    Bu: torch.Tensor                      # [q, U] (U = 0: girdisiz)
    C: torch.Tensor                       # [C, q]
    d: torch.Tensor                       # [C]
    Q: torch.Tensor                       # [q, q]
    r: torch.Tensor                       # [C] gözlem gürültüsü (köşegen R)
    Kf: torch.Tensor                      # [q, C] kararlı Kalman kazancı
    Pp: torch.Tensor                      # [q, q] kararlı öncül kovaryans
    Sinv: torch.Tensor                    # [C, C] yenilik kovaryansının tersi
    logdetS: torch.Tensor                 # []
    mu0: torch.Tensor                     # [q] Day-0 sonsal gizil ortalaması
    Sig0: torch.Tensor                    # [q, q] Day-0 sonsal gizil kovaryansı
    Cp: torch.Tensor                      # [C, q] Poisson okuması
    dp: torch.Tensor                      # [C]
    eps0: torch.Tensor                    # [C] E_Day0[ε] (Day-0 val)
    c0: torch.Tensor                      # [C] E_Day0[ε·ȳ] (Day-0 val)
    loo_sd: torch.Tensor                  # [C] birini-dışarıda-bırak artığının Day-0 sd'si (sensör R±)
    nll0: torch.Tensor                    # [] Day-0 val yenilik NLL'i / spike (valens ölçeği)
    step: int                             # blok uzunluğu (adım)
    method: str

    def to(self, device: torch.device, dtype: torch.dtype = torch.float32) -> "WMParams":
        kw = {}
        for f in fields(self):
            v = getattr(self, f.name)
            kw[f.name] = v.to(device=device, dtype=dtype) if torch.is_tensor(v) else v
        return WMParams(**kw)

    def state_dict(self) -> dict[str, Any]:
        return {f.name: (getattr(self, f.name).cpu() if torch.is_tensor(getattr(self, f.name)) else getattr(self, f.name))
                for f in fields(self)}

    @classmethod
    def from_state(cls, sd: dict[str, Any]) -> "WMParams":
        return cls(**sd)

    @property
    def q(self) -> int:
        return self.A.shape[0]


# --- yardımcılar ------------------------------------------------------------------------------------------------------
def block_avg(x: torch.Tensor, step: int) -> torch.Tensor:
    """x: [n, C] → [⌊n/step⌋, C] blok ortalamaları."""
    nb = x.shape[0] // step
    return x[: nb * step].reshape(nb, step, x.shape[1]).mean(1)


def block_sum(x: torch.Tensor, step: int) -> torch.Tensor:
    """x: [n, C] → [⌊n/step⌋, C] blok toplamları (sayımlar)."""
    nb = x.shape[0] // step
    return x[: nb * step].reshape(nb, step, x.shape[1]).sum(1)


def _sym(P: torch.Tensor) -> torch.Tensor:
    return 0.5 * (P + P.transpose(-1, -2))


def dare(A: torch.Tensor, C: torch.Tensor, Q: torch.Tensor, r: torch.Tensor, iters: int, tol: float
         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kararlı öncül kovaryans P (DARE), Kalman kazancı K_f = P Cᵀ S⁻¹, S⁻¹ ve ln det S (Woodbury ile, R köşegen).
    → (P [q, q], K_f [q, C], S⁻¹ [C, C], ln det S [])"""
    q = A.shape[0]
    I = torch.eye(q, dtype=A.dtype, device=A.device)
    Rinv = 1.0 / r                                                           # [C]
    CtRC = C.T @ (Rinv[:, None] * C)                                         # [q, q]
    P = Q.clone()
    for _ in range(iters):
        Pf = torch.linalg.inv(torch.linalg.inv(P) + CtRC)                    # sonsal kovaryans
        Pn = _sym(A @ Pf @ A.T + Q)
        if (Pn - P).abs().max() < tol * max(1.0, float(P.abs().max())):
            P = Pn
            break
        P = Pn
    Pf = torch.linalg.inv(torch.linalg.inv(P) + CtRC)
    # S⁻¹ = R⁻¹ − R⁻¹ C Pf Cᵀ R⁻¹ ;  K_f = P Cᵀ S⁻¹ = Pf Cᵀ R⁻¹
    RC = Rinv[:, None] * C                                                   # [C, q]
    Sinv = torch.diag(Rinv) - RC @ Pf @ RC.T
    Kf = Pf @ RC.T                                                           # [q, C]
    logdetS = torch.log(r).sum() + torch.logdet(I + P @ CtRC)
    return P, Kf, _sym(Sinv), logdetS


def filter_seq(Y: torch.Tensor, A: torch.Tensor, C: torch.Tensor, d: torch.Tensor, Kf: torch.Tensor,
               U: torch.Tensor | None = None, Bu: torch.Tensor | None = None, h0: torch.Tensor | None = None
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """Kararlı Kalman filtresi (nedensel). Y: [n, C] → (ĥ⁻ [n, q] öncül, ĥ [n, q] sonsal).
    Kapalı form: ĥ_k = (A − K_f C A)·ĥ_{k−1} + K_f (y_k − d − C B_u u_{k−1}); döngü q boyutlu."""
    n, q = Y.shape[0], A.shape[0]
    hp = torch.zeros(n, q, dtype=Y.dtype, device=Y.device)
    hf = torch.zeros(n, q, dtype=Y.dtype, device=Y.device)
    h = torch.zeros(q, dtype=Y.dtype, device=Y.device) if h0 is None else h0
    KY = (Y - d) @ Kf.T                                                      # [n, q]
    M = torch.eye(q, dtype=Y.dtype, device=Y.device) - Kf @ C               # [q, q]
    bu = (U @ Bu.T) if (U is not None and Bu is not None and Bu.shape[1] > 0) else None
    for k in range(n):
        h_pred = A @ h
        if bu is not None and k > 0:
            h_pred = h_pred + bu[k - 1]
        hp[k] = h_pred
        h = M @ h_pred + KY[k]
        hf[k] = h
    return hp, hf


def _smooth_steady(hp: torch.Tensor, hf: torch.Tensor, A: torch.Tensor, Pp: torch.Tensor, Pf: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kararlı RTS yumuşatıcı. → (m [n, q], Ps [q, q], lag-1 kov. Ps·Jᵀ [q, q])"""
    J = Pf @ A.T @ torch.linalg.inv(Pp)                                      # [q, q]
    n = hp.shape[0]
    m = torch.empty_like(hf)
    m[-1] = hf[-1]
    for k in range(n - 2, -1, -1):
        m[k] = hf[k] + J @ (m[k + 1] - hp[k + 1])
    Ps = Pf.clone()
    for _ in range(200):                                                     # Ps = Pf + J (Ps − Pp) Jᵀ
        Pn = _sym(Pf + J @ (Ps - Pp) @ J.T)
        if (Pn - Ps).abs().max() < 1e-12:
            Ps = Pn
            break
        Ps = Pn
    return m, Ps, Ps @ J.T


def _init_pca(Y: torch.Tensor, q: int, ridge: float, r_floor: float, U: torch.Tensor | None
              ) -> tuple[torch.Tensor, ...]:
    """Alt-uzay başlangıcı: PCA yükleri C, gizil X, en küçük kareler A (+B_u), artık Q ve köşegen R."""
    d = Y.mean(0)
    Yc = Y - d
    _, S, Vh = torch.linalg.svd(Yc, full_matrices=False)
    C = Vh[:q].T * (S[:q] / math.sqrt(Y.shape[0]))                            # [C, q]
    X = Yc @ torch.linalg.pinv(C).T                                          # [n, q]
    Z = X[:-1] if U is None else torch.cat([X[:-1], U[:-1]], 1)
    G = torch.linalg.solve(Z.T @ Z + ridge * torch.eye(Z.shape[1], dtype=Y.dtype), Z.T @ X[1:])   # [q(+U), q]
    A = G[:q].T
    Bu = G[q:].T if U is not None else torch.zeros(q, 0, dtype=Y.dtype)
    W = X[1:] - Z @ G
    Q = _sym(W.T @ W / max(1, W.shape[0]))
    r = (Yc - X @ C.T).pow(2).mean(0).clamp(min=r_floor)
    return A, Bu, C, d, Q, r


def fit_lds(Y: torch.Tensor, spec: WMSpec, U: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Y: [n, C] float64 blok ortalamaları (Day-0 train), U: [n, U] dışsal girdi → LDS parametreleri (EM)."""
    if spec.method == "fa":
        return fit_fa(Y, spec)
    q = spec.q
    A, Bu, C, d, Q, r = _init_pca(Y, q, spec.ridge, spec.r_floor, U)
    I = torch.eye(q, dtype=Y.dtype)
    for _ in range(spec.em_iters):
        Q = _sym(Q) + 1e-9 * I
        Pp, Kf, _, _ = dare(A, C, Q, r, spec.dare_iters, spec.dare_tol)
        Pf = Pp - Kf @ C @ Pp
        hp, hf = filter_seq(Y, A, C, d, Kf, U, Bu)
        m, Ps, Plag = _smooth_steady(hp, hf, A, Pp, _sym(Pf))
        n = Y.shape[0]
        # M adımı
        Exx = m.T @ m + n * Ps                                               # Σ E[x xᵀ]
        X0, X1 = m[:-1], m[1:]
        if U is None:
            S10 = X1.T @ X0 + (n - 1) * Plag                                 # Σ E[x_t x_{t−1}ᵀ]
            S00 = X0.T @ X0 + (n - 1) * Ps
            A = S10 @ torch.linalg.inv(S00 + spec.ridge * I)
            S11 = X1.T @ X1 + (n - 1) * Ps
            Q = _sym((S11 - A @ S10.T) / (n - 1))
        else:
            Z = torch.cat([X0, U[:-1]], 1)
            nz = Z.shape[1]
            SZZ = Z.T @ Z
            SZZ[:q, :q] += (n - 1) * Ps
            S1Z = X1.T @ Z
            S1Z[:, :q] += (n - 1) * Plag
            G = S1Z @ torch.linalg.inv(SZZ + spec.ridge * torch.eye(nz, dtype=Y.dtype))
            A, Bu = G[:, :q], G[:, q:]
            S11 = X1.T @ X1 + (n - 1) * Ps
            Q = _sym((S11 - G @ S1Z.T) / (n - 1))
        Xa = torch.cat([m, torch.ones(n, 1, dtype=Y.dtype)], 1)              # [n, q + 1]
        Saa = Xa.T @ Xa
        Saa[:q, :q] += n * Ps
        G2 = torch.linalg.solve(Saa + spec.ridge * torch.eye(q + 1, dtype=Y.dtype), Xa.T @ Y)   # [q + 1, C]
        C, d = G2[:q].T, G2[q]
        res = Y - m @ C.T - d
        r = (res.pow(2).mean(0) + ((C @ Ps) * C).sum(1)).clamp(min=spec.r_floor)
        # ölçek belirsizliği: gizil kovaryansı birime yakın tut (Q ve C yeniden ölçeklenir)
        s = m.std(0).clamp(min=1e-6)
        Sd = torch.diag(s)
        A = torch.linalg.inv(Sd) @ A @ Sd
        Bu = torch.linalg.inv(Sd) @ Bu
        Q = _sym(torch.linalg.inv(Sd) @ Q @ torch.linalg.inv(Sd))
        C = C @ Sd
    return {"A": A, "Bu": Bu, "C": C, "d": d, "Q": _sym(Q) + 1e-9 * I, "r": r}


def fit_fa(Y: torch.Tensor, spec: WMSpec) -> dict[str, torch.Tensor]:
    """FB1: statik FA öğretmeni (A = 0, Q = I). EM ile Λ, Ψ."""
    q = spec.q
    d = Y.mean(0)
    Yc = Y - d
    n = Y.shape[0]
    Syy = Yc.T @ Yc / n
    _, S, Vh = torch.linalg.svd(Yc, full_matrices=False)
    L = Vh[:q].T * (S[:q] / math.sqrt(n))
    psi = (torch.diag(Syy) - (L * L).sum(1)).clamp(min=spec.r_floor)
    I = torch.eye(q, dtype=Y.dtype)
    for _ in range(spec.em_iters):
        Pinv = L.T / psi                                                     # [q, C]
        G = torch.linalg.inv(I + Pinv @ L)                                   # [q, q]
        B = G @ Pinv                                                         # E[h|y] = B y
        Ehh = G + B @ Syy @ B.T
        L = Syy @ B.T @ torch.linalg.inv(Ehh)
        psi = (torch.diag(Syy) - (L * (Syy @ B.T)).sum(1)).clamp(min=spec.r_floor)
    return {"A": torch.zeros(q, q, dtype=Y.dtype), "Bu": torch.zeros(q, 0, dtype=Y.dtype), "C": L, "d": d,
            "Q": I.clone(), "r": psi}


def fit_poisson_readout(H: torch.Tensor, N: torch.Tensor, l2: float, iters: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Kanal başına Poisson GLM, log λ = H·c + d (IRLS, n ile ölçekli L2'li sönümlü Newton; kanallar vektörlü).
    H: [n, q] gizil (öncül), N: [n, C] blok sayımları → (Cp [C, q], dp [C])."""
    n, q = H.shape
    X = torch.cat([H, torch.ones(n, 1, dtype=H.dtype, device=H.device)], 1)  # [n, q + 1]
    Cn = N.shape[1]
    W = torch.zeros(Cn, q + 1, dtype=H.dtype, device=H.device)
    W[:, q] = torch.log(N.mean(0).clamp(min=1e-6))
    reg = l2 * n * torch.eye(q + 1, dtype=H.dtype, device=H.device)      # örnek başına ridge (n ile ölçekli)
    reg[q, q] = 0.0
    for _ in range(iters):
        eta = (X @ W.T).clamp(max=20.0)                                      # [n, C]
        lam = torch.exp(eta)
        g = (N - lam).T @ X - W @ reg                                        # [C, q + 1]
        Hs = torch.einsum("nc,ni,nj->cij", lam, X, X) + reg                  # [C, q + 1, q + 1]
        step = torch.linalg.solve(Hs, g.unsqueeze(-1)).squeeze(-1)
        step = step * (1.0 / step.abs().max(1, keepdim=True).values.clamp(min=1.0))   # sönümlü Newton (|adım| ≤ 1)
        W = W + step
        if step.abs().max() < 1e-8:
            break
    return W[:, :q].contiguous(), W[:, q].contiguous()


def poisson_ll(N: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Kanal başına Poisson log-olabilirliği toplamı (log N! hariç; bps farkında sadeleşir). → [C]"""
    return (N * torch.log(lam) - lam).sum(0)


def bits_per_spike(N: torch.Tensor, lam: torch.Tensor, lam_null: torch.Tensor) -> float:
    """(LL_model − LL_null) / (spike sayısı · ln 2); N, lam: [n, C], lam_null: [C]."""
    ll = poisson_ll(N, lam).sum() - poisson_ll(N, lam_null.expand_as(N)).sum()
    return float(ll / (N.sum().clamp(min=1.0) * LOG2))


def finalize(lds: dict[str, torch.Tensor], spec: WMSpec, Y_tr: torch.Tensor, N_tr: torch.Tensor,
             Y_val: torch.Tensor, N_val: torch.Tensor, U_tr: torch.Tensor | None = None,
             U_val: torch.Tensor | None = None) -> WMParams:
    """DARE, Day-0 gizil momentleri, Poisson okuması ve Day-0 val hedefleri (ε̄0, ĉ0, LOO sd, NLL/spike)."""
    A, Bu, C, d, Q, r = (lds[k] for k in ("A", "Bu", "C", "d", "Q", "r"))
    Pp, Kf, Sinv, logdetS = dare(A, C, Q, r, spec.dare_iters, spec.dare_tol)
    hp, hf = filter_seq(Y_tr, A, C, d, Kf, U_tr, Bu)
    mu0, Sig0 = hf.mean(0), _sym(torch.cov(hf.T)) if hf.shape[1] > 1 else hf.var(0).view(1, 1)
    Cp, dp = fit_poisson_readout(hp, N_tr, spec.glm_l2, spec.glm_iters)
    hpv, hfv = filter_seq(Y_val, A, C, d, Kf, U_val, Bu)
    eps = Y_val - hfv @ C.T - d                                              # [n, C] sonsal artık
    e = Y_val - hpv @ C.T - d                                                # yenilik
    CK = (C @ Kf).diagonal()                                                 # [C]
    loo = eps / (1.0 - CK).clamp(min=1e-3)
    nll = 0.5 * ((e @ Sinv) * e).sum(1) + 0.5 * (logdetS + Y_val.shape[1] * math.log(2 * math.pi))
    spikes = N_val.sum(1).clamp(min=1.0)
    return WMParams(A, Bu, C, d, Q, r, Kf, Pp, Sinv, logdetS, mu0, Sig0, Cp, dp, eps.mean(0), (eps * Y_val).mean(0),
                    loo.std(0).clamp(min=1e-6), (nll / spikes).mean(), spec.step, spec.method)


def fit_wm(z_tr: torch.Tensor, n_tr: torch.Tensor, z_val: torch.Tensor, n_val: torch.Tensor, spec: WMSpec,
           u_tr: torch.Tensor | None = None, u_val: torch.Tensor | None = None) -> WMParams:
    """Day-0 train z [n, C], sayımlar [n, C] ile uydurma; val dilimi hedefler için. → WMParams (float64, CPU)."""
    Y = block_avg(z_tr.double().cpu(), spec.step)
    N = block_sum(n_tr.double().cpu(), spec.step)
    Yv = block_avg(z_val.double().cpu(), spec.step)
    Nv = block_sum(n_val.double().cpu(), spec.step)
    U = block_avg(u_tr.double().cpu(), spec.step) if (u_tr is not None and spec.input != "none") else None
    Uv = block_avg(u_val.double().cpu(), spec.step) if (u_val is not None and spec.input != "none") else None
    if Y.shape[0] > spec.max_fit_blocks:
        Y, N = Y[: spec.max_fit_blocks], N[: spec.max_fit_blocks]
        U = U[: spec.max_fit_blocks] if U is not None else None
    lds = fit_lds(Y, spec, U)
    return finalize(lds, spec, Y, N, Yv, Nv, U, Uv)


# --- K1 kapısı -------------------------------------------------------------------------------------------------------
def gate_scores(p: WMParams, spec: WMSpec, z_tr: torch.Tensor, n_tr: torch.Tensor, z_val: torch.Tensor,
                n_val: torch.Tensor, u_val: torch.Tensor | None = None) -> dict[str, float]:
    """Day-0 val'de K1 ölçütleri ve tabanlar (hepsi nedensel filtreyle).
    SS_h: gizilde (filtrelenmiş ĥ hedef) A^h·ĥ_k'nin sönümlü persistence ρ^h·ĥ_k'ye göre beceri skoru.
    fp-bps_h: ĥ_{k+h|k} = A^h ĥ_k ile k+h bloğunun sayımları, ortalama oran sıfırına göre.
    co-bps (NLB): kanalların `cosmooth_frac`'ı tutulur; gizil kalanlardan (kendi DARE'leriyle) çıkarılır, tutulan
    kanalların Poisson okuması bu sonsal gizile train'de uydurulur, val'de değerlendirilir."""
    pd = p.to(torch.device("cpu"), torch.float64)
    Y = block_avg(z_val.double().cpu(), spec.step)
    N = block_sum(n_val.double().cpu(), spec.step)
    Ytr = block_avg(z_tr.double().cpu(), spec.step)
    U = block_avg(u_val.double().cpu(), spec.step) if (u_val is not None and pd.Bu.shape[1] > 0) else None
    hp, hf = filter_seq(Y, pd.A, pd.C, pd.d, pd.Kf, U, pd.Bu)
    _, hft = filter_seq(Ytr, pd.A, pd.C, pd.d, pd.Kf)
    # sönümlü persistence: tek ρ (train), boyut başına gizil AR(1): ρ_j (train)
    rho = float((hft[1:] * hft[:-1]).sum() / hft[:-1].pow(2).sum().clamp(min=1e-12))
    rho_j = (hft[1:] * hft[:-1]).sum(0) / hft[:-1].pow(2).sum(0).clamp(min=1e-12)
    lam_null = N.mean(0).clamp(min=spec.lam_floor)                          # val'in ortalama oranı (NLB tanımı)
    out: dict[str, float] = {}
    for h in spec.horizons:
        if hf.shape[0] <= h + 1:
            continue
        Ah = torch.linalg.matrix_power(pd.A, h)
        pred = hf[:-h] @ Ah.T                                                # [n − h, q]
        tgt = hf[h:]
        mse = (tgt - pred).pow(2).mean()
        mse_dp = (tgt - (rho ** h) * hf[:-h]).pow(2).mean()
        mse_ar = (tgt - (rho_j ** h) * hf[:-h]).pow(2).mean()
        mse_pers = (tgt - hf[:-h]).pow(2).mean()
        ms = h * spec.step
        out[f"ss_{ms}"] = float(1.0 - mse / mse_dp.clamp(min=1e-12))
        out[f"ss_ar1_{ms}"] = float(1.0 - mse / mse_ar.clamp(min=1e-12))
        out[f"ss_pers_{ms}"] = float(1.0 - mse / mse_pers.clamp(min=1e-12))
        lam = torch.exp((pred @ pd.Cp.T + pd.dp).clamp(max=20.0)).clamp(min=spec.lam_floor)
        out[f"fp_bps_{ms}"] = bits_per_spike(N[h:], lam, lam_null)
        lam_p = N[:-h].clamp(min=spec.lam_floor)                            # persistence (sayım)
        out[f"fp_bps_pers_{ms}"] = bits_per_spike(N[h:], lam_p, lam_null)
    # co-smoothing: tutulan kanallar
    g = torch.Generator().manual_seed(spec.cosmooth_seed)
    Cn = Y.shape[1]
    held = torch.randperm(Cn, generator=g)[: max(1, int(round(spec.cosmooth_frac * Cn)))]
    keep = torch.ones(Cn, dtype=torch.bool)
    keep[held] = False
    _, Kin, _, _ = dare(pd.A, pd.C[keep], pd.Q, pd.r[keep], spec.dare_iters, spec.dare_tol)
    _, hin = filter_seq(Y[:, keep], pd.A, pd.C[keep], pd.d[keep], Kin)
    _, hin_tr = filter_seq(Ytr[:, keep], pd.A, pd.C[keep], pd.d[keep], Kin)
    Ntr = block_sum(n_tr.double().cpu(), spec.step)[: hin_tr.shape[0]]
    Ch, dh = fit_poisson_readout(hin_tr, Ntr[:, held], spec.glm_l2, spec.glm_iters)
    lam_h = torch.exp((hin @ Ch.T + dh).clamp(max=20.0)).clamp(min=spec.lam_floor)
    out["co_bps"] = bits_per_spike(N[:, held], lam_h, lam_null[held])
    gh = spec.gate_h * spec.step
    out["K1_ss"] = out.get(f"ss_{gh}", float("nan"))
    out["K1_fp_bps"] = out.get(f"fp_bps_{gh}", float("nan"))
    out["K1_pass"] = float(out["K1_ss"] > 0 and out["K1_fp_bps"] > 0 and out["co_bps"] > 0)
    out["rho_damped"] = rho
    return out


# --- çevrimiçi filtre ------------------------------------------------------------------------------------------------
class WMFilter:
    """E koşul için donuk filtre durumu (yerinde değil; `step` yeni tensörler döndürür, akış saklar)."""

    def __init__(self, p: WMParams) -> None:
        self.p = p

    def predict(self, h: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        """h: [E, q] → ĥ⁻ [E, q]"""
        hp = h @ self.p.A.T
        if u is not None and self.p.Bu.shape[1] > 0:
            hp = hp + u @ self.p.Bu.T
        return hp

    def obs(self, hp: torch.Tensor) -> torch.Tensor:
        """ĥ⁻ [E, q] → öngörülen blok ortalaması C ĥ⁻ + d [E, C]"""
        return hp @ self.p.C.T + self.p.d

    def update(self, hp: torch.Tensor, y: torch.Tensor, miss: torch.Tensor | None = None
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """hp: [E, q], y: [E, C] blok ortalaması, miss: [E, C] 1 = eksik (Kalman "eksik veri": yenilik 0).
        → (ĥ [E, q], e [E, C] yenilik, ε [E, C] sonsal artık, NLL [E])"""
        p = self.p
        e = y - hp @ p.C.T - p.d
        if miss is not None:
            e = e * (1.0 - miss)
        h = hp + e @ p.Kf.T
        eps = y - h @ p.C.T - p.d
        if miss is not None:
            eps = eps * (1.0 - miss)
        nll = 0.5 * ((e @ p.Sinv) * e).sum(1) + 0.5 * (p.logdetS + y.shape[1] * math.log(2 * math.pi))
        return h, e, eps, nll

    def poisson_rate(self, hp: torch.Tensor, floor: float) -> torch.Tensor:
        """ĥ⁻ [E, q] → blok başına beklenen sayım λ̂ [E, C]"""
        return torch.exp((hp @ self.p.Cp.T + self.p.dp).clamp(max=20.0)).clamp(min=floor)
