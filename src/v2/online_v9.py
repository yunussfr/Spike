"""Faz V9 akışı (ARCHITECTURE.md §12.22–§12.27, KR-054).

E koşul aynı girdi akışında birlikte yürür (omurga batch'i = E; koşul 0 daima donuk A = sensörün izleme yolu).
Adım sırası (prequential; skorlanan dilim dışında öğrenme / sensör yok, filtreler gerçek geçmişle ilerler):
  sayım n(t), z(t) → ölü testi → [EWMA | G0] → CORAL → G1 (a⊙ũ + b | G1-P) → +U(Vᵀũ) → G2 doldurma → kırpma →
  omurga (koşul başına ϑ) → izler → v̂ = v0 + Δᵀζ (KF/SB) | W·r̃ (NLMS) | v0 (donuk) → SKOR →
  WM adımı (Δt_wm): donuk filtre (uyarlanmış + özdeşlik gölgesi), G1 / G1-P / G2 / LR, pişmanlık, valens →
  sensör bloğu (L1 + L2) → karar (1 s: L3 HMM, regülatörler, Ω tekmesi) →
  gecikmeli etiket y(t − d): KF (gecikme telafili yenilik, WoLF, Joseph) / NLMS / NLMS-dc / SB birikimi, BF, Dom →
  H homeostazı.
Etiket ve e_v yalnız okumaya girer (KV3). Akış sonunda modelin hiçbir parametresi / buffer'ı değişmez (W_in donuk, KV1).
1 s = `v9.chunk_steps` adımlık parça içinde blok sınırları sabittir → parça CUDA Graph olarak yakalanır; durumlar
parça başında statik tensörlerden okunur, sonunda geri kopyalanır (graf = eager, testli). SB çözümü ve CORAL yeniden
uydurması parça sınırında (graf dışında).
"""

import math
from typing import Any

import torch

from src.v2.changepoint import BOCPD, BocpdSpec
from src.v2.dead_channel import silence_threshold
from src.v2.input_v9 import (G1Spec, coral_matrix, ewma_apply, ewma_step, g0_apply, g0_block, g1_update, g1p_apply,
                             g1p_update, g2_flags, kl_grad, lowrank_update)
from src.v2.intent import Intent, refit_label
from src.v2.model import V2Model
from src.v2.readout_v9 import kf_measure, kf_time, lam_of, nlms_update, project, sb_solve
from src.v2.regulators_v9 import RegSpec, regulate
from src.v2.sensor_v9 import FEATURES, SensorBank, SensorSpec
from src.v2.stream_spec_v9 import V9Cond, V9Refs, V9Result
from src.v2.train import Prepared
from src.v2.wm import WMFilter

REG_KEYS = ("A", "omega", "pi0", "Q", "kick_ro", "kick_g0", "a_ou", "h_g1", "h_g2", "h_cons")


class _StreamV9:
    def __init__(self, model: V2Model, conds: list[V9Cond], refs: V9Refs, cfg: dict[str, Any], primate: str,
                 L_steps: int, n_dec: int, device: torch.device, y_mu: torch.Tensor, y_sd: torch.Tensor,
                 sensors: list[str], trace_conditions: tuple[int, ...] = ()) -> None:
        if conds[0].name != "A" or conds[0].input != "none" or conds[0].readout != "frozen":
            raise ValueError("V9 akışında koşul 0 donuk A olmalı (sensörün izleme yolu)")
        v9, dt = cfg["v9"], cfg["time"]["dt_ms"]
        self.cfg, self.v9, self.dt, self.dev = cfg, v9, dt, device
        self.model, self.bb, self.ro = model, model.backbone, model.readout
        self.conds, self.refs = conds, refs
        E = len(conds)
        if any(not 0 <= k < E for k in trace_conditions):
            raise ValueError("A trace index is outside the condition list")
        self.trace_conditions = trace_conditions
        self.E = E
        self.chunk = int(v9["chunk_steps"])
        wm = refs.wm
        self.wm_step = wm.step
        self.g0B = int(round(float(v9["g0"]["block_ms"]) / dt))
        self.sp = SensorSpec.from_config(cfg, primate, self.wm_step)
        self.d = max(1, int(round(float(v9["readout"]["delay_ms"]) / dt)))
        for nm, k in (("WM", self.wm_step), ("G0", self.g0B), ("sensör", self.sp.block), ("gecikme", self.d)):
            if self.chunk % k:
                raise ValueError(f"v9.chunk_steps ({self.chunk}) {nm} bloğunun ({k}) katı olmalı")
        self.y_mu, self.y_sd = y_mu, y_sd
        bb, ro = self.bb, self.ro
        N, K = bb.N, ro.K
        C = refs.enc_mu.shape[0]
        D = ro.w_anchor.shape[1]
        self.N, self.K, self.C, self.D = N, K, C, D
        f = lambda vals: torch.tensor(vals, device=device, dtype=torch.float32)   # noqa: E731
        col = lambda vals: f(vals).view(E, 1)                                     # noqa: E731
        # --- koşul sabitleri --------------------------------------------------------------------------------------
        self.post = col([float(c.placement == "post") for c in conds])
        self.is_ewma = col([float(c.input == "ewma") for c in conds])
        self.is_g0 = col([float(c.input == "g0") for c in conds])
        self.lam_ew = col([lam_of(c.tau_s, dt) for c in conds])
        self.g0_om = col([float(c.g0_omega) for c in conds])
        self.cor_on = col([float(c.coral < 1.0) for c in conds])
        self.cor_s = [c.coral for c in conds]
        self.g1g = col([float(c.g1 == "gauss") for c in conds])
        self.g1p = col([float(c.g1 == "poisson") for c in conds])
        self.g1_gated = col([float(c.g1_gated) for c in conds])
        self.f_logdet = col([float(c.g1_logdet) for c in conds])
        self.f_kl = col([float(c.g1_kl) for c in conds])
        self.f_reset = f([float(c.g1_reset) for c in conds])
        self.f_anchor = col([float(c.g1_anchor) for c in conds])
        self.g2 = col([float(c.g2) for c in conds])
        self.g2lr = f([float(c.g2_lr) for c in conds])
        self.homeo = col([float(c.homeo) for c in conds])
        self.ro_type = torch.tensor([["frozen", "nlms", "nlms_dc", "kf", "sb"].index(c.readout) for c in conds], device=device)
        self.is_nlms = f([float(c.readout in ("nlms", "nlms_dc")) for c in conds])
        self.is_dc = f([float(c.readout == "nlms_dc") for c in conds])
        self.is_kf = f([float(c.readout == "kf") for c in conds])
        self.is_sb = f([float(c.readout == "sb") for c in conds])
        rc = v9["readout"]
        self.eta = f([float(rc["nlms_eta0"]) * c.eta_mult for c in conds])
        self.lab_delay = f([float(c.label == "delay") for c in conds])
        self.lab_refit = f([float(c.label == "refit") for c in conds])
        self.cons_bf = f([float(c.cons == "bf") for c in conds])
        self.cons_calm = f([float(c.cons == "calm") for c in conds])
        self.reg_on = f([float(c.regulators) for c in conds])
        self.dom_on = f([float(c.dom) for c in conds])
        self.fc_step = f([c.false_calm * L_steps if c.false_calm >= 0 else float("inf") for c in conds])
        self.fc_mask = f([1.0, 1.0, 0.0, 0.0])                               # yanlış sakinlik: A_ton ve Ω sıfırlanır
        self.sens_names = sensors
        self.sens_idx = torch.tensor([sensors.index(c.sensor) if c.sensor in sensors else 0 for c in conds], device=device)
        self.has_const = f([float(c.reg_const is not None) for c in conds])
        self.reg_const = torch.stack([c.reg_const.to(device) if c.reg_const is not None else torch.zeros(4, device=device)
                                      for c in conds])
        n_seq = max([1] + [c.reg_seq.shape[0] for c in conds if c.reg_seq is not None])
        self.has_seq = f([float(c.reg_seq is not None) for c in conds])
        seq = torch.zeros(E, n_seq, 4, device=device)
        for e, c in enumerate(conds):
            if c.reg_seq is not None:
                seq[e, : c.reg_seq.shape[0]] = c.reg_seq.to(device)
                seq[e, c.reg_seq.shape[0]:] = c.reg_seq[-1].to(device)
        self.reg_seq, self.n_seq = seq, n_seq
        if any(c.label == "refit" for c in conds):
            self.need_intent = True
        else:
            self.need_intent = False
        # --- referanslar ------------------------------------------------------------------------------------------
        gz, gx = refs.g0.z, refs.g0.x
        sel = lambda a, b: torch.where(self.post > 0, b.view(1, -1), a.view(1, -1))   # noqa: E731
        self.m0e, self.v0e = sel(gz.m0, gx.m0), sel(gz.v0, gx.v0)
        self.l0e = torch.log(self.v0e)
        from src.v2.input_v9 import G0Ref
        self.g0ref = G0Ref(self.m0e, self.v0e, sel(gz.P0m, gx.P0m), sel(gz.P0l, gx.P0l), sel(gz.qm, gx.qm),
                           sel(gz.ql, gx.ql), sel(gz.F, gx.F), sel(gz.kurt, gx.kurt))
        self.filt = WMFilter(wm)
        self.CKd = (wm.C @ wm.Kf).diagonal()
        self.Sig0inv = torch.linalg.inv(wm.Sig0)
        self.d0 = 1.0 / wm.Sig0.diagonal().clamp(min=1e-6)
        self.c0 = wm.c0.clamp(min=1e-3)
        self.g1sp = G1Spec.from_config(cfg, self.wm_step * dt)
        self.lam_wm = lambda tau_s: lam_of(tau_s, self.wm_step * dt)        # noqa: E731
        g2c = v9["g2"]
        self.lam_u = self.lam_wm(float(g2c["tau_s"]))
        self.alpha_lr = self.wm_step * dt / (1000.0 * float(g2c["tau_lr_anc_s"]))
        self.V_lr = refs.V_lr                                                # [C, k]
        self.k_lr = self.V_lr.shape[1]
        self.dead_th = silence_threshold(refs.p_spike, float(cfg["dead"]["alpha"]))
        self.dead_tol = float(cfg["dead"]["tol"])
        self.W0 = ro.w_anchor                                                # [K, D, N]
        self.b0 = ro.b_anchor.mean(0)                                        # [D]
        k_use = min(int(v9["readout"]["k"]), refs.U.shape[2])                # KF-k: alt-uzayın ilk k sütunu
        self.U, self.rbar0 = refs.U[:, :, :k_use].contiguous(), refs.rbar0
        self.kp = self.U.shape[0] * self.U.shape[2]
        self.regsp = RegSpec.from_config(cfg, refs.a_star or None)
        self.rate0 = refs.rate0
        hc = v9["h"]
        self.lam_h, self.eta_h = lam_of(float(hc["tau_s"]), dt), float(hc["eta"])
        self.lam_dom = lam_of(float(v9["dom"]["tau_s"]), dt)
        self.dom_warm = float(v9["dom"]["warm_s"]) * 1000.0 / dt
        vc = v9["valence"]
        self.lam_vf, self.lam_vs = self.lam_wm(float(vc["tau_fast_s"])), self.lam_wm(float(vc["tau_slow_s"]))
        cc = v9["cons"]
        self.cons_g0, self.cons_C, self.cons_eps0 = float(cc["g0"]), float(cc["C"]), float(cc["eps0"])
        self.t_ret = float(cc["t_ret_s"]) * 1000.0 / dt
        self.pi0_on, self.tag_ref, self.nis_band = float(cc["pi0_on"]), float(cc["tag_ref"]), float(cc["nis_band"])
        self.lam_tag = lam_of(float(cc["tag_tau_s"]), dt)
        self.calm_rate = float(cc["calm_rate"])
        self.bf_max_delta = float(cc.get("max_delta_norm", 0.0))
        self.bf_max_tr_p = float(cc.get("max_tr_p", 0.0))
        self.lam_nis = lam_of(float(rc["nis_tau_s"]), dt)
        self.r_true, self.r_refit, self.wolf_c = float(rc["r_true"]), float(rc["r_refit"]), float(rc["wolf_c"])
        self.c_phi, self.p0 = float(rc["c_phi"]), float(rc["p0"])
        self.q_phi_max = float(rc.get("q_phi_max", 1.0e-4))
        self.damp_rate = float(rc.get("damp_rate", 0.0))
        self.p_max = float(rc.get("p_max", 0.0))
        self.qs_decay = float(rc.get("qs_decay", 0.0))
        self.nis_hi, self.adapt, self.scale_max = float(rc["nis_hi"]), float(rc["adapt_rate"]), float(rc["scale_max"])
        self.nlms_anchor, self.nlms_eps = float(rc["nlms_anchor"]), float(rc["nlms_eps"])
        self.lam_sb = 1.0 - math.exp(-math.log(2.0) * dt / (1000.0 * float(rc["sb_halflife_s"])))
        self.sb_every = max(1, int(round(float(rc["sb_batch_s"]) * 1000.0 / (dt * self.chunk))))
        self.sb_ridge = float(rc["sb_ridge"])
        co = v9["coral"]
        self.lam_cor = lam_of(float(co["window_s"]), self.g0B * dt)
        self.cor_every = max(1, int(round(float(co["refit_s"]) * 1000.0 / (dt * self.chunk))))
        self.cor_floor = float(co["eig_floor"])
        self.ew_eps = float(v9["ewma"]["eps"])
        self.ls_floor = float(v9["g0"]["ls_floor"])
        self.u_on, self.w_fill = float(g2c["u_on"]), float(g2c["w_fill"])
        self.eta_lr, self.lr_max = float(g2c["eta_lr"]), float(g2c["lr_max"])
        self.clip = float(cfg["encoder"]["clip"])
        # --- sensör bankası ---------------------------------------------------------------------------------------
        boc = {}
        for name in sensors:
            if name.startswith("boc_"):
                sref, temper = refs.boc[name]
                boc[name] = BOCPD(sref, BocpdSpec.from_config(cfg, temper=temper, source="ar1" if name == "boc_ar1" else "x"))
        self.sensor = SensorBank(self.sp, refs.sensor, refs.hmm, boc, device, sensors, wm.q)
        # --- durum ------------------------------------------------------------------------------------------------
        z = lambda *s: torch.zeros(*s, device=device)                       # noqa: E731
        d, q = self.d, wm.q
        S: dict[str, torch.Tensor] = {
            "bb_v": z(E, N), "bb_i": z(E, N), "bb_s": z(E, N), "theta": bb.theta.unsqueeze(0).repeat(E, 1).clone(),
            "rate_ema": self.rate0.unsqueeze(0).repeat(E, 1).clone(), "traces": z(K, E, N),
            "dz": z(C), "dead": z(C),
            "ew_m": self.m0e.expand(E, C).clone(), "ew_v": self.v0e.expand(E, C).clone(),
            "g0_m": self.m0e.expand(E, C).clone(), "g0_l": self.l0e.expand(E, C).clone(),
            "g0_Pm": self.g0ref.P0m.expand(E, C).clone(), "g0_Pl": self.g0ref.P0l.expand(E, C).clone(),
            "g0_sum": z(E, C), "g0_sq": z(E, C), "g0_n": z(()), "g0_full": z(()),
            "cor_A": torch.eye(C, device=device).repeat(E, 1, 1), "cor_mu": self.m0e.expand(E, C).clone(),
            "cor_m": self.m0e.expand(E, C).clone(), "cor_S": refs.coral_S0.unsqueeze(0).repeat(E, 1, 1).clone(),
            "cor_acc": z(E, C),
            "lna": z(E, C), "b": z(E, C), "lng": z(E, C),
            "kl_mu": wm.mu0.expand(E, q).clone(), "kl_var": wm.Sig0.diagonal().expand(E, q).clone(),
            "rs_ema": z(E), "rs_cnt": z(E), "n_reset": z(E),
            "u_ema": self.c0.expand(E, C).clone(), "U_lr": z(E, C, self.k_lr), "miss": z(E, C), "wfill": z(E, C),
            "h": wm.mu0.expand(E, q).clone(), "hid": wm.mu0.expand(E, q).clone(),
            "fill": (wm.mu0 @ wm.C.T + wm.d).expand(E, C).clone(),
            "wm_acc": z(E, C), "wm_acc_id": z(E, C), "wm_n": z(()), "wm_sn": z(()), "wm_cnt": z(C),
            "vf": wm.nll0.expand(E).clone(), "vs": wm.nll0.expand(E).clone(), "val": z(E),
            "dphi": z(E), "z_acc": z(C),
            "W": self.W0.unsqueeze(0).repeat(E, 1, 1, 1).clone(),
            "Delta": z(E, self.kp, D), "P": self.p0 * torch.eye(self.kp, device=device).repeat(E, 1, 1),
            "Ds": z(E, self.kp, D), "Rzz": z(E, self.kp, self.kp), "Rze": z(E, self.kp, D),
            "qs": torch.ones(E, device=device), "rs": torch.ones(E, device=device), "nis": torch.ones(E, device=device),
            "tag": z(E), "ret": z(E), "dom_ad": z(E), "dom_fr": z(E), "dom_n": z(E), "dom": torch.ones(E, device=device),
            "dom_prev": torch.ones(E, device=device),
            "buf_r": z(d, E, K, N), "buf_zeta": z(d, E, self.kp), "buf_v0": z(d, E, D), "buf_v": z(d, E, D),
            "buf_y": z(d, D), "buf_m": z(d), "buf_dd": z(d, D), "buf_mi": z(d),
            "t_sc": z(()), "n_dec": z(()), "rate_sum": z(E, N), "n_sc": z(()), "kick_g0p": z(E), "kick_rop": z(E),
            "dw": z(E), "dd_sum": z(E), "qt_acc": z(E), "bfg_acc": z(E),
        }
        for k_ in REG_KEYS:
            S["reg_" + k_] = z(E)
        S["reg_Q"].fill_(self.regsp.q_calm)
        S["reg_a_ou"].fill_(1.0)
        S["reg_h_g1"].fill_(1.0)
        S["sig"] = z(E, 4)
        self.S = S
        # parça girdileri / çıktıları (statik)
        ch = self.chunk
        self.X = {"z": z(ch, C), "n": z(ch, C), "y": z(ch, D), "m": z(ch), "v": z(ch), "dd": z(ch, D), "mi": z(ch)}
        self.O = {"pred": z(ch, E, D), "sig": z(E, 4), "feat": z(len(FEATURES)), "sens": z(len(sensors), 4),
                  "featv": z(len(self.sensor.hmm_names), len(FEATURES)),
                  "act": z(()), "g1abs": z(E), "dom": z(E), "val": z(E), "nis": z(E), "fdr": z(()), "dead": z(()),
                  "delta_norm": z(E), "ds_norm": z(E), "tr_p": z(E), "p_max_diag": z(E),
                  "qs": z(E), "qt_sum": z(E), "bf_g_sum": z(E)}
        if trace_conditions:
            self.O["readout_trace"] = z(ch, len(trace_conditions), K, N)

    # ------------------------------------------------------------------------------------------------------------------
    def snapshot(self) -> list[torch.Tensor]:
        return [t.clone() for t in list(self.S.values()) + self.sensor.tensors()]

    def restore(self, snap: list[torch.Tensor]) -> None:
        for t, s in zip(list(self.S.values()) + self.sensor.tensors(), snap):
            t.copy_(s)

    def run_chunk(self) -> None:
        T = dict(self.S)
        bb = self.bb
        for i in range(self.chunk):
            bb.v, bb.i_syn, bb.s = T["bb_v"], T["bb_i"], T["bb_s"]
            self._step(T, i)
        for k, v in T.items():
            if v is not self.S[k]:
                self.S[k].copy_(v)

    # ------------------------------------------------------------------------------------------------------------------
    def _step(self, T: dict[str, torch.Tensor], i: int) -> None:
        X, O, E, C = self.X, self.O, self.E, self.C
        z, n, yt, mt, vt = X["z"][i], X["n"][i], X["y"][i], X["m"][i], X["v"][i]
        bb, wm = self.bb, self.refs.wm
        zc = self.clip * torch.tanh(z / self.clip)
        # 0. ölü kanal (z'de sıfır sayım kodu)
        silent = ((z - self.refs.zc0).abs() <= self.dead_tol).float()
        T["dz"] = T["dz"] * silent + silent * vt
        T["dead"] = (T["dz"] >= self.dead_th).float()
        # 1. giriş zinciri
        u = torch.where(self.post > 0, zc.expand(E, C), z.expand(E, C))
        T["ew_m"], T["ew_v"] = ewma_step(T["ew_m"], T["ew_v"], u, self.lam_ew * self.is_ewma, vt)
        u_ew = ewma_apply(u, T["ew_m"], T["ew_v"], self.m0e, self.v0e, self.ew_eps)
        u_g0, a0, b0 = g0_apply(u, T["g0_m"], T["g0_l"], self.m0e, self.l0e)
        ut = torch.where(self.is_ewma > 0, u_ew, torch.where(self.is_g0 > 0, u_g0, u))
        T["g0_sum"] = T["g0_sum"] + u * vt
        T["g0_sq"] = T["g0_sq"] + (u - T["g0_m"]).pow(2) * vt
        T["g0_n"] = T["g0_n"] + vt
        ut = torch.where(self.cor_on > 0, torch.einsum("eij,ej->ei", T["cor_A"], ut - T["cor_mu"]) + T["cor_mu"], ut)
        T["cor_acc"] = T["cor_acc"] + ut * mt
        a = torch.exp(T["lna"])
        zp = torch.where(self.g1g > 0, a * ut + T["b"],
                         torch.where(self.g1p > 0, g1p_apply(ut, T["lng"], self.refs.enc_mu, self.refs.enc_sd), ut))
        vz = ut @ self.V_lr                                                  # [E, k]
        zp = zp + self.g2lr.view(E, 1) * torch.einsum("eck,ek->ec", T["U_lr"], vz)
        zf = torch.where(self.g2 > 0, (1.0 - T["wfill"]) * zp + T["wfill"] * T["fill"], zp)
        x_in = torch.where(self.post > 0, ut, self.clip * torch.tanh(zf / self.clip))
        if (i + 1) % self.g0B == 0:                                          # G0 bloğu
            full = (T["g0_n"] >= self.g0B - 0.5).float()
            nn_ = T["g0_n"].clamp(min=1.0)
            kick = (T["reg_kick_g0"].view(E, 1) * self.g0_om) * T["kick_g0p"].view(E, 1)
            m1, l1, Pm1, Pl1 = g0_block(T["g0_m"], T["g0_l"], T["g0_Pm"], T["g0_Pl"], T["g0_sum"] / nn_, T["g0_sq"] / nn_,
                                        self.g0ref, self.g0B, kick, self.ls_floor, full)
            T["dphi"] = T["dphi"] + ((m1 - T["g0_m"]).pow(2) + (l1 - T["g0_l"]).pow(2)).mean(1) * self.is_g0.view(E)
            T["g0_m"], T["g0_l"], T["g0_Pm"], T["g0_Pl"] = m1, l1, Pm1, Pl1
            T["kick_g0p"] = T["kick_g0p"] * (1.0 - full)
            bm = T["cor_acc"] / nn_                                          # CORAL: blok ortalamalarının EMA momentleri
            lc = self.lam_cor * full
            dmu = bm - T["cor_m"]
            T["cor_m"] = T["cor_m"] + lc * dmu
            T["cor_S"] = T["cor_S"] + lc * (torch.einsum("ei,ej->eij", dmu, dmu) * self.g0B - T["cor_S"])
            T["g0_sum"], T["g0_sq"], T["g0_n"], T["cor_acc"] = T["g0_sum"] * 0, T["g0_sq"] * 0, T["g0_n"] * 0, T["cor_acc"] * 0
        # 2. omurga + okuma (skor)
        s = bb.step(x_in, theta=T["theta"]) if bb.mode == "plif" else bb.step(x_in)   # [E, N]
        T["bb_v"], T["bb_i"], T["bb_s"] = bb.v, bb.i_syn, bb.s
        tr = self.ro.kappa * T["traces"] + (1.0 - self.ro.kappa) * s.unsqueeze(0)
        T["traces"] = tr
        r = tr.transpose(0, 1)                                               # [E, K, N]
        for column, condition in enumerate(self.trace_conditions):
            O["readout_trace"][i, column].copy_(r[condition])
        vk0 = torch.einsum("kdn,ekn->ekd", self.W0, r)                       # [E, K, D]
        v0 = vk0.mean(1) + self.b0
        vW = torch.einsum("ekdn,ekn->ed", T["W"], r) / self.K + self.b0
        zeta = project(r, self.rbar0, self.U)                                # [E, k']
        vK = v0 + torch.einsum("ej,ejd->ed", zeta, T["Delta"])
        v = torch.where(self.is_nlms.view(E, 1) > 0, vW, torch.where((self.is_kf + self.is_sb).view(E, 1) > 0, vK, v0))
        O["pred"][i].copy_(v)
        u_mon = vk0[0].var(0, unbiased=False).mean()
        # 3. WM adımı
        T["wm_acc"] = T["wm_acc"] + zp * vt
        T["wm_acc_id"] = T["wm_acc_id"] + ut * vt
        T["wm_n"] = T["wm_n"] + vt
        T["wm_sn"] = T["wm_sn"] + mt
        T["wm_cnt"] = T["wm_cnt"] + n * vt
        self.sensor.accumulate(n, zc, mt)
        T["z_acc"] = T["z_acc"] + z * mt
        if (i + 1) % self.wm_step == 0:
            self._wm_block(T)
        if (i + 1) % self.sp.block == 0:
            act_b = (self.sensor.nst >= self.sp.block - 0.5).float()
            self.sensor.block_end(T["z_acc"] / self.sp.block, v[0], u_mon, T["dead"], act_b)
            T["z_acc"] = T["z_acc"] * 0
        if i == self.chunk - 1:
            self._decide(T, mt)
        # 4. gecikmeli etiket
        self._label(T, i % self.d, r, zeta, v0, v, yt, mt, X["dd"][i], X["mi"][i])
        # 5. H homeostazı + oranlar
        T["rate_ema"] = T["rate_ema"] + self.lam_h * mt * (s - T["rate_ema"])
        th = T["theta"] + self.eta_h * mt * self.homeo * (T["rate_ema"] - self.rate0)
        T["theta"] = torch.where(self.homeo > 0, th.clamp(bb.theta_min, bb.theta_max), T["theta"])
        T["rate_sum"] = T["rate_sum"] + mt * s
        T["n_sc"] = T["n_sc"] + mt
        T["t_sc"] = T["t_sc"] + mt

    # ------------------------------------------------------------------------------------------------------------------
    def _wm_block(self, T: dict[str, torch.Tensor]) -> None:
        E, wm, sp = self.E, self.refs.wm, self.g1sp
        nn_ = T["wm_n"].clamp(min=1.0)
        ok = (T["wm_n"] >= self.wm_step - 0.5).float()
        learn = (T["wm_sn"] >= self.wm_step - 0.5).float()
        y, yid, nblk = T["wm_acc"] / nn_, T["wm_acc_id"] / nn_, T["wm_cnt"]
        dead_m = T["dead"].unsqueeze(0)                                      # [1, C]
        miss_m = torch.maximum(T["miss"], dead_m)                            # [E, C] ölü kanal G2 kapalıyken de maskelenir
        hp = self.filt.predict(T["h"])
        h, e, eps, nll = self.filt.update(hp, y, miss_m)
        hpi = self.filt.predict(T["hid"])
        hid, _, _, nll_id = self.filt.update(hpi, yid, miss_m)
        okb = ok > 0
        # izleme yolu (koşul 0) → sensör
        lam_hat = self.filt.poisson_rate(hp[:1], self.sp.lam_floor)[0]
        loo = eps[0] / (1.0 - self.CKd).clamp(min=1e-3)
        self.sensor.wm_step(lam_hat, loo, h[0], learn)
        # G1 (Gauss)
        lk = sp.lam_kl
        kmu = T["kl_mu"] + lk * learn * (h - T["kl_mu"])
        kvar = T["kl_var"] + lk * learn * ((h - kmu).pow(2) - T["kl_var"])
        gkl = kl_grad(h, kmu, kvar, wm.mu0, self.Sig0inv, self.d0, lk) @ wm.Kf   # [E, C]
        eta_a = sp.eta_a * torch.where(self.g1_gated > 0, T["reg_h_g1"].view(E, 1), torch.ones_like(self.g1_gated))
        upd = self.g1g * (1.0 - miss_m)
        lna1, b1 = g1_update(T["lna"], T["b"], eps, y - T["b"], wm.r, wm.eps0, self.c0, gkl, eta_a, sp, self.f_logdet,
                             self.f_kl, self.f_anchor, learn, upd)
        lam_g = torch.exp(T["lng"]) * self.filt.poisson_rate(hp, self.sp.lam_floor)
        lng1 = g1p_update(T["lng"], nblk.expand(E, -1), lam_g, sp, self.f_anchor, learn, self.g1p * (1.0 - miss_m))
        lna1 = lna1 * (1.0 - dead_m)
        b1 = b1 * (1.0 - dead_m)
        lng1 = lng1 * (1.0 - dead_m)
        # pişmanlık ve valens
        T["rs_ema"] = T["rs_ema"] + sp.lam_reset * learn * ((nll - nll_id) - T["rs_ema"])
        spk = nblk.sum().clamp(min=1.0)
        ell = nll / spk
        T["vf"] = T["vf"] + self.lam_vf * learn * (ell - T["vf"])
        T["vs"] = T["vs"] + self.lam_vs * learn * (ell - T["vs"])
        T["val"] = (T["vs"] - T["vf"]) / wm.nll0.clamp(min=1e-6)
        bad = (T["rs_ema"] > 0).float()
        if sp.valence_reset:
            bad = torch.maximum(bad, (T["val"] < 0).float())
        T["rs_cnt"] = (T["rs_cnt"] + learn) * bad
        dom_rst = ((T["dom"] <= 0) & (T["dom_prev"] > 0)).float() * self.dom_on
        do = (((T["rs_cnt"] >= sp.reset_steps).float() + dom_rst).clamp(max=1.0) * self.f_reset
              * (self.g1g + self.g1p).view(E)).view(E, 1)
        lna1, b1, lng1 = lna1 * (1.0 - do), b1 * (1.0 - do), lng1 * (1.0 - do)
        T["rs_cnt"] = T["rs_cnt"] * (1.0 - do.view(E))
        T["n_reset"] = T["n_reset"] + do.view(E)
        T["dom_prev"] = T["dom"]
        T["dphi"] = T["dphi"] + ((lna1 - T["lna"]).pow(2) + (b1 - T["b"]).pow(2) + (lng1 - T["lng"]).pow(2)).mean(1)
        T["lna"], T["b"], T["lng"] = lna1, b1, lng1
        T["kl_mu"], T["kl_var"] = kmu, kvar
        # G2
        T["u_ema"] = T["u_ema"] + self.lam_u * learn * (eps.pow(2) - T["u_ema"])
        miss, wf = g2_flags(T["u_ema"], self.c0, self.sensor.fdr, T["dead"], self.u_on, self.w_fill)
        T["miss"], T["wfill"] = miss * self.g2, wf * self.g2
        vzb = yid @ self.V_lr
        U1 = lowrank_update(T["U_lr"], eps, wm.r, vzb, self.eta_lr, self.alpha_lr, self.lr_max,
                            T["reg_h_g2"] * self.g2lr, learn)
        T["U_lr"] = torch.where(self.g2lr.view(E, 1, 1) > 0, U1, T["U_lr"])
        # filtre durumları ve doldurma tahmini
        T["h"] = torch.where(okb, h, T["h"])
        T["hid"] = torch.where(okb, hid, T["hid"])
        T["fill"] = self.filt.obs(self.filt.predict(T["h"]))
        T["wm_acc"], T["wm_acc_id"], T["wm_n"], T["wm_sn"], T["wm_cnt"] = (
            T["wm_acc"] * 0, T["wm_acc_id"] * 0, T["wm_n"] * 0, T["wm_sn"] * 0, T["wm_cnt"] * 0)

    # ------------------------------------------------------------------------------------------------------------------
    def _decide(self, T: dict[str, torch.Tensor], mt: torch.Tensor) -> None:
        E, O = self.E, self.O
        out = self.sensor.decide(mt)                                         # [V, 4]
        sig = out[self.sens_idx]                                             # [E, 4]
        idx = T["n_dec"].long().clamp(max=self.n_seq - 1)
        seq = self.reg_seq.index_select(1, idx.view(1)).squeeze(1)          # [E, 4] (graf içinde senkronizasyonsuz)
        sig = torch.where(self.has_const.view(E, 1) > 0, self.reg_const, sig)
        sig = torch.where(self.has_seq.view(E, 1) > 0, seq, sig)
        fc = (T["t_sc"] >= self.fc_step).float().view(E, 1)                  # yanlış sakinlik: A_ton = Ω = 0
        sig = sig * (1.0 - fc * self.fc_mask)
        regs = regulate(sig, self.reg_on, self.regsp)
        for k in REG_KEYS:
            T["reg_" + k] = regs[k]
        T["sig"] = sig
        T["kick_g0p"] = torch.ones_like(T["kick_g0p"])
        T["kick_rop"] = torch.ones_like(T["kick_rop"])
        T["n_dec"] = T["n_dec"] + mt
        O["sig"].copy_(sig)
        O["feat"].copy_(self.sensor.feat)
        O["featv"].copy_(self.sensor.featv)
        O["sens"].copy_(out)
        O["act"].copy_(mt)
        O["g1abs"].copy_(T["lna"].abs().mean(1))
        O["dom"].copy_(T["dom"])
        O["val"].copy_(T["val"])
        O["nis"].copy_(T["nis"])
        O["fdr"].copy_(self.sensor.fdr.sum())
        O["dead"].copy_(T["dead"].sum())
        p_diag = torch.diagonal(T["P"], dim1=-2, dim2=-1)                    # [E, k']
        O["delta_norm"].copy_(T["Delta"].flatten(1).norm(dim=1))
        O["ds_norm"].copy_(T["Ds"].flatten(1).norm(dim=1))
        O["tr_p"].copy_(p_diag.sum(1))
        O["p_max_diag"].copy_(p_diag.max(1).values)
        O["qs"].copy_(T["qs"])
        O["qt_sum"].copy_(T["qt_acc"])
        O["bf_g_sum"].copy_(T["bfg_acc"])
        T["qt_acc"] = T["qt_acc"] * 0
        T["bfg_acc"] = T["bfg_acc"] * 0

    # ------------------------------------------------------------------------------------------------------------------
    def _label(self, T: dict[str, torch.Tensor], j: int, r: torch.Tensor, zeta: torch.Tensor, v0: torch.Tensor,
               v: torch.Tensor, yt: torch.Tensor, mt: torch.Tensor, ddt: torch.Tensor, mit: torch.Tensor) -> None:
        E = self.E
        r_o, z_o, v0_o, v_o = T["buf_r"][j], T["buf_zeta"][j], T["buf_v0"][j], T["buf_v"][j]
        y_o, m_o, dd_o, mi_o = T["buf_y"][j], T["buf_m"][j], T["buf_dd"][j], T["buf_mi"][j]
        lab = m_o * (self.lab_delay + self.lab_refit * mi_o)                 # [E]
        y_tgt = torch.where(self.lab_refit.view(E, 1) > 0,
                            refit_label(v_o, dd_o.expand(E, -1), self.y_mu, self.y_sd), y_o.expand(E, -1))
        vW_dc = torch.einsum("ekdn,ekn->ed", T["W"], r_o) / self.K + self.b0
        vK_dc = v0_o + torch.einsum("ej,ejd->ed", z_o, T["Delta"])
        e_K = y_tgt - vK_dc
        e_dc = y_tgt - vW_dc
        e_st = y_tgt - v_o
        uhat = v_o / v_o.norm(dim=1, keepdim=True).clamp(min=1e-6)           # ReFIT-dik: v̂(t−d)'ye dik bileşen
        perp = lambda e: e - (e * uhat).sum(1, keepdim=True) * uhat          # noqa: E731
        rf = self.lab_refit.view(E, 1) > 0
        e_K = torch.where(rf, perp(e_K), e_K)
        e_dc = torch.where(rf, perp(e_dc), e_dc)
        e_st = torch.where(rf, perp(e_st), e_st)
        # baskınlık (gölge donuk okumaya göre)
        e_cur = torch.where(self.is_nlms.view(E, 1) > 0, torch.where(self.is_dc.view(E, 1) > 0, e_dc, e_st), e_K)
        e_fr = y_tgt - v0_o
        ld = self.lam_dom * lab
        T["dom_ad"] = T["dom_ad"] + ld * (e_cur.pow(2).sum(1) - T["dom_ad"])
        T["dom_fr"] = T["dom_fr"] + ld * (e_fr.pow(2).sum(1) - T["dom_fr"])
        T["dom_n"] = T["dom_n"] + lab
        warm = T["dom_n"] >= self.dom_warm
        T["dom"] = torch.where(warm, 1.0 - T["dom_ad"] / T["dom_fr"].clamp(min=1e-9), torch.ones_like(T["dom"]))
        dom_ok = torch.where(self.dom_on > 0, (T["dom"] > 0).float(), torch.ones_like(T["dom"]))
        # KF zaman güncellemesi (her adım; tekme kararda bir kez)
        A = T["reg_A"]
        calm_a = 1.0 - self.calm_rate * (1.0 - A) * self.reg_on
        a_ou = torch.where(self.cons_calm > 0, calm_a, T["reg_a_ou"]) * (1.0 - self.damp_rate)
        a_ou = a_ou * mt + (1.0 - mt)
        Qt = (T["reg_Q"] * T["qs"] + (self.c_phi * T["dphi"]).clamp(max=self.q_phi_max)) * mt
        kick = T["reg_kick_ro"] * T["kick_rop"] * mt
        tgt = torch.where(self.cons_bf.view(E, 1, 1) > 0, T["Ds"], torch.zeros_like(T["Ds"]))
        D1, P1 = kf_time(T["Delta"], T["P"], a_ou, Qt, kick, tgt, p_max=self.p_max)
        T["qt_acc"] = T["qt_acc"] + (Qt + kick) * self.is_kf
        on_kf = lab * self.is_kf * dom_ok
        R = torch.where(self.lab_refit > 0, torch.full_like(A, self.r_refit), torch.full_like(A, self.r_true)) * T["rs"]
        D2, P2, Sinn, _ = kf_measure(D1, P1, z_o, e_K, R, Qt, self.d, self.wolf_c, on_kf)
        nis = e_K.pow(2).sum(1) / (self.D * Sinn.clamp(min=1e-9))
        T["nis"] = T["nis"] + self.lam_nis * on_kf * (nis - T["nis"])
        hi = (T["nis"] > self.nis_hi).float() * on_kf
        to_q = hi * (A > 0.5).float()
        to_r = hi * (A <= 0.5).float()
        qs_up = T["qs"] * (1.0 + self.adapt * to_q)
        rs_up = T["rs"] * (1.0 + self.adapt * to_r)
        if self.qs_decay > 0.0:
            qs_up = 1.0 + (qs_up - 1.0) * (1.0 - self.qs_decay * (1.0 - to_q) * mt)
            rs_up = 1.0 + (rs_up - 1.0) * (1.0 - self.qs_decay * (1.0 - to_r) * mt)
        T["qs"] = qs_up.clamp(1.0, self.scale_max)
        T["rs"] = rs_up.clamp(1.0, self.scale_max)
        # BF konsolidasyonu
        dD = (D2 - D1).flatten(1).norm(dim=1)
        T["tag"] = T["tag"] + self.lam_tag * mt * (dD - T["tag"])
        tag = (T["tag"] / self.tag_ref).clamp(0.0, 1.0)
        ok_bf = (T["val"] >= 0) & (T["dom"] > 0) & (T["nis"] <= self.nis_band)
        if self.bf_max_delta > 0.0:
            ok_bf = ok_bf & (D2.flatten(1).norm(dim=1) <= self.bf_max_delta)
        if self.bf_max_tr_p > 0.0:
            ok_bf = ok_bf & (torch.diagonal(P2, dim1=-2, dim2=-1).sum(1) <= self.bf_max_tr_p)
        success = ok_bf.float()
        g = self.cons_g0 * tag * success * T["reg_h_cons"] * self.cons_bf * mt
        T["bfg_acc"] = T["bfg_acc"] + g
        gv = g.view(E, 1, 1)
        D3 = D2 - gv * (D2 - T["Ds"])
        Ds = T["Ds"] + (gv / self.cons_C) * (D2 - T["Ds"])
        T["ret"] = (T["ret"] + mt) * (T["reg_pi0"] >= self.pi0_on).float()
        Ds = Ds - (self.cons_eps0 * (T["ret"] >= self.t_ret).float() * self.cons_bf * mt).view(E, 1, 1) * Ds
        isk = self.is_kf.view(E, 1, 1) > 0
        T["Delta"] = torch.where(isk, D3, T["Delta"])
        T["P"] = torch.where(isk, P2, T["P"])
        T["Ds"] = Ds
        T["kick_rop"] = T["kick_rop"] * (1.0 - mt)
        # NLMS / NLMS-dc
        err = torch.where(self.is_dc.view(E, 1) > 0, e_dc, e_st)
        T["W"] = nlms_update(T["W"], self.W0.unsqueeze(0), err, r_o, self.eta * dom_ok, self.nlms_anchor * mt,
                             self.nlms_eps, lab * self.is_nlms)
        # SB birikimi (Δ çözümü parça sınırında)
        on_sb = (lab * self.is_sb).view(E, 1, 1)
        lsb = self.lam_sb * on_sb
        T["Rzz"] = T["Rzz"] * (1.0 - lsb) + on_sb * torch.einsum("ei,ej->eij", z_o, z_o)
        T["Rze"] = T["Rze"] * (1.0 - lsb) + on_sb * torch.einsum("ei,ed->eid", z_o, (y_tgt - v0_o))
        T["dphi"] = T["dphi"] * (1.0 - mt)
        # tampon
        T["buf_r"] = _put(T["buf_r"], j, r)
        T["buf_zeta"] = _put(T["buf_zeta"], j, zeta)
        T["buf_v0"] = _put(T["buf_v0"], j, v0)
        T["buf_v"] = _put(T["buf_v"], j, v)
        T["buf_y"] = _put(T["buf_y"], j, yt)
        T["buf_m"] = _put(T["buf_m"], j, mt)
        T["buf_dd"] = _put(T["buf_dd"], j, ddt)
        T["buf_mi"] = _put(T["buf_mi"], j, mit)

    # ------------------------------------------------------------------------------------------------------------------
    def boundary(self, c: int) -> None:
        """Parça sınırı (graf dışında): SB çözümü ve CORAL yeniden uydurması."""
        S = self.S
        if (c + 1) % self.sb_every == 0 and self.is_sb.any():
            idx = torch.nonzero(self.is_sb > 0, as_tuple=False).flatten()
            S["Delta"][idx] = sb_solve(S["Rzz"][idx], S["Rze"][idx], self.sb_ridge)
        if (c + 1) % self.cor_every == 0 and bool(self.cor_on.any()):
            for e, s in enumerate(self.cor_s):
                if s < 1.0:
                    S["cor_A"][e].copy_(coral_matrix(S["cor_S"][e], self.refs.coral_S0, s, self.cor_floor))
                    S["cor_mu"][e].copy_(S["cor_m"][e])


def _put(buf: torch.Tensor, j: int, val: torch.Tensor) -> torch.Tensor:
    """Halka tamponun j. dilimine yerinde yazar (tampon statik tensördür; j. dilim bu adımda önce okunmuştur)."""
    buf[j].copy_(val)
    return buf


@torch.no_grad()
def stream_v9(model: V2Model, pr: Prepared, start: int, stop: int, conds: list[V9Cond], refs: V9Refs,
              cfg: dict[str, Any], primate: str, intent: Intent | None = None, graph: bool | None = None,
              burnin: int | None = None, sensors: list[str] | None = None,
              *, trace_condition: int | tuple[int, ...] | None = None) -> V9Result:
    """[start, stop) dilimini V9 sistemiyle akıtır (tek akış, E koşul). pr: `prepare_session(..., keep_raw=True)`.
    → V9Result (tahminler standart ölçekte, karar başına izler).
    trace_condition tek bir koşul indeksi veya izleri toplanacak koşulların demeti olabilir."""
    if pr.z is None or pr.counts is None:
        raise ValueError("V9 akışı Prepared.z ve Prepared.counts ister (keep_raw=True)")
    v9, dt = cfg["v9"], cfg["time"]["dt_ms"]
    dev = pr.z.device
    burn = int(round(float(v9["burnin_ms"]) / dt)) if burnin is None else burnin
    begin = max(0, start - burn)
    ch = int(v9["chunk_steps"])
    total = stop - begin
    padded = -(-total // ch) * ch
    n_dec = padded // ch
    sensors = list(dict.fromkeys(["hmm"] + (sensors or []) + [c.sensor for c in conds]))
    single_trace = isinstance(trace_condition, int)
    selection = (trace_condition,) if single_trace else trace_condition or ()
    st = _StreamV9(model, conds, refs, cfg, primate, stop - start, n_dec, dev, pr.y_mu, pr.y_sd, sensors,
                   selection)
    if st.need_intent and intent is None:
        raise ValueError("refit etiketi için Intent gerekli")
    C, D = st.C, st.D
    z = torch.zeros(padded, C, device=dev)
    n = torch.zeros(padded, C, device=dev)
    y = torch.zeros(padded, D, device=dev)
    m = torch.zeros(padded, device=dev)
    vv = torch.zeros(padded, device=dev)
    dd = torch.zeros(padded, D, device=dev)
    mi = torch.zeros(padded, device=dev)
    z[:total], n[:total], y[:total] = pr.z[begin:stop], pr.counts[begin:stop], pr.y[begin:stop]
    vv[:total] = 1.0
    m[start - begin: total] = 1.0
    if intent is not None:
        dd[:total], mi[:total] = intent.dd[begin:stop], intent.m[begin:stop]
    model.eval()
    use_graph = (v9.get("graph", True) if graph is None else graph) and dev.type == "cuda"
    preds = torch.zeros(n_dec * ch, st.E, D, device=dev)
    traces = pr.z.new_empty((stop - start, len(selection), st.K, st.N)) if selection else None
    keys = ("sig", "feat", "featv", "sens", "act", "g1abs", "dom", "val", "nis", "fdr", "dead",
            "delta_norm", "ds_norm", "tr_p", "p_max_diag", "qs", "qt_sum", "bf_g_sum")
    dec = {k: [] for k in keys}

    def load_inputs(c: int) -> None:
        sl = slice(c * ch, (c + 1) * ch)
        for k_, src in (("z", z), ("n", n), ("y", y), ("m", m), ("v", vv), ("dd", dd), ("mi", mi)):
            st.X[k_].copy_(src[sl])

    def collect(c: int) -> None:
        preds[c * ch: (c + 1) * ch] = st.O["pred"]
        if traces is not None:
            chunk_start = c * ch
            first = max(chunk_start, start - begin)
            last = min(chunk_start + ch, total)
            if first < last:
                traces[first - (start - begin):last - (start - begin)] = st.O["readout_trace"][
                    first - chunk_start:last - chunk_start
                ]
        for k_ in keys:
            dec[k_].append(st.O[k_].clone())

    if use_graph:
        snap = st.snapshot()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            load_inputs(0)
            st.run_chunk()
        torch.cuda.current_stream().wait_stream(side)
        st.restore(snap)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            st.run_chunk()
        for c in range(n_dec):
            load_inputs(c)
            g.replay()
            collect(c)
            st.boundary(c)
        torch.cuda.synchronize()
        del g
    else:
        for c in range(n_dec):
            load_inputs(c)
            st.run_chunk()
            collect(c)
            st.boundary(c)
    model.reset_state(1)
    pred = preds[start - begin: total].transpose(0, 1).contiguous()          # [E, L, D]
    S = st.S
    rate = S["rate_sum"] / S["n_sc"].clamp(min=1.0)
    decs = {k: torch.stack(v_) for k, v_ in dec.items()}
    decs["sig"] = decs["sig"].transpose(0, 1)                                # [E, n, 4]
    for k in ("g1abs", "dom", "val", "nis", "delta_norm", "ds_norm", "tr_p", "p_max_diag", "qs", "qt_sum", "bf_g_sum"):
        decs[k] = decs[k].transpose(0, 1)                                    # [E, n]
    w0n = st.W0.norm().clamp(min=1e-12)
    p_diag_end = torch.diagonal(S["P"], dim1=-2, dim2=-1)
    extra = {
        "lna_abs": S["lna"].abs().mean(1), "lna_bound": (S["lna"].abs() >= st.g1sp.lna_max - 1e-4).float().mean(1),
        "b_abs": S["b"].abs().mean(1), "lng_abs": S["lng"].abs().mean(1),
        "g0_gain": (0.5 * (st.l0e - S["g0_l"])).abs().mean(1), "g0_off": (S["g0_m"] - st.m0e).abs().mean(1),
        "dw_rel": (S["W"] - st.W0.unsqueeze(0)).flatten(1).norm(dim=1) / w0n,
        "delta_norm": S["Delta"].flatten(1).norm(dim=1), "ds_norm": S["Ds"].flatten(1).norm(dim=1),
        "tr_p": p_diag_end.sum(1), "p_max_diag": p_diag_end.max(1).values,
        "n_reset": S["n_reset"], "dom": S["dom"], "val": S["val"], "nis": S["nis"], "qs": S["qs"], "rs": S["rs"],
        "n_miss": S["miss"].sum(1), "u_lr": S["U_lr"].flatten(1).norm(dim=1),
    }
    if single_trace:
        traces = traces[:, 0]
    return V9Result(pred, rate, decs, {k: v_.detach() for k, v_ in extra.items()}, readout_trace=traces)
