"""Faz V9 (KR-054–KR-056): Beyincik-WM, G0 / G1 / G2, sensör, okuma (NLMS-dc, alt-uzay KF, BF), enjeksiyon, rol
kuralları ve uçtan uca akış (KV1, KV3, KV5, KV6, graf = eager). Sentetik Poisson-LDS oturumlarıyla, CPU'da."""

import copy
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.data.primate import Session
from src.utils.config import load_config
from src.v2.augment import AugSpec, augment_windows
from src.v2.data import check_roles, check_v9_sources, crossday_sessions
from src.v2.inject import inject
from src.v2.input_v9 import G1Spec, g0_apply, g0_block, g0_ref, g1_update
from src.v2.model import V2Model, stream_predict
from src.v2.readout_v9 import kf_measure, kf_time, nlms_update
from src.v2.refs_v9 import build_refs
from src.v2.sensor_v9 import SensorBank, SensorSpec, bayes_threshold, gate, transition_matrix
from src.v2.stream_spec_v9 import V9Cond, apply_fallbacks, matched, parse_cond
from src.v2.train import prepare_session
from src.v2.wm import WMFilter, WMSpec, fit_wm, gate_scores

ROOT = Path(__file__).resolve().parents[2]
CFG9 = load_config(ROOT / "configs" / "v2_v9.yaml")
C, D = 8, 2
DEV = torch.device("cpu")


def small_cfg() -> dict:
    cfg = copy.deepcopy(CFG9)
    cfg["backbone"]["N"] = 20
    cfg["readout"]["taus_ms"] = [16.0, 64.0]
    v = cfg["v9"]
    v["burnin_ms"] = 1000.0
    v["wm"].update(q=3, em_iters=3, max_fit_blocks=4000, glm_iters=8)
    v["readout"].update(k=4, n_drift=2, pc_fit_s=6.0, pre_fit_s=6.0, sb_batch_s=2.0)
    v["sensor"]["intra_window_s"] = 4.0
    v["g0"]["q_window_s"] = 4.0
    v["coral"].update(window_s=4.0, refit_s=2.0)
    v["dom"]["warm_s"] = 1.0
    cfg["bocpd"]["temper_grid"] = [0.1, 1.0]
    return cfg


def lds(n: int, seed: int, gain: float = 1.0, start_gain: int = 0, rate: float = 0.06) -> tuple[torch.Tensor, torch.Tensor]:
    """Sentetik dünya: dönen 2-B gizil + yavaş 1-B, Poisson sayımlar, hız = gizilin ilk iki boyutu."""
    g = torch.Generator().manual_seed(1234)                                  # gözlem modeli günler arası sabit
    Cp = torch.randn(C, 3, generator=g) * 0.6
    gs = torch.Generator().manual_seed(seed)
    th = 2 * math.pi * 1.5 * 0.004
    A = torch.tensor([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 0.999]]) * 0.998
    h = torch.zeros(n, 3)
    x = torch.zeros(3)
    for t in range(n):
        x = A @ x + 0.08 * torch.randn(3, generator=gs)
        h[t] = x
    lam = torch.exp(h @ Cp.T + math.log(rate))
    if gain != 1.0:
        lam[start_gain:] = lam[start_gain:] * gain
    counts = torch.poisson(lam, generator=gs)
    y = h[:, :2] * 2.0 + 0.05 * torch.randn(n, 2, generator=gs)
    return counts, y


def session(name: str, n: int, seed: int, **kw) -> Session:
    x, y = lds(n, seed, **kw)
    return Session(name, x, y, int(0.7 * n), int(0.85 * n))


def make_model(cfg: dict, seed: int = 0) -> V2Model:
    torch.manual_seed(seed)
    m = V2Model(cfg, C, D)
    with torch.no_grad():
        m.readout.weight.normal_(0, 0.3)
        m.backbone.w_in.weight.mul_(3.0)
    m.readout.save_anchor()
    m.eval()
    return m


@pytest.fixture(scope="module")
def world() -> dict:
    cfg = small_cfg()
    s0 = session("indy_20160622_01", 22500, 1)
    pre = session("indy_20160426_01", 12000, 2)
    sk = session("indy_20160624_03", 12000, 3, gain=0.5, start_gain=9000)
    m = make_model(cfg)
    pr0 = prepare_session(cfg, s0, DEV, keep_raw=True)
    prp = prepare_session(cfg, pre, DEV, stats_from=s0, keep_raw=True)
    prk = prepare_session(cfg, sk, DEV, stats_from=s0, keep_raw=True)
    refs = build_refs(m, cfg, "indy", pr0, [prp])
    return {"cfg": cfg, "m": m, "pr0": pr0, "prp": prp, "prk": prk, "refs": refs, "s0": s0}


# --- roller ve kaynaklar (KR-055, KR-056) -----------------------------------------------------------------------------

def test_v9_roles_tune_six_and_sources() -> None:
    check_roles(CFG9)
    _, tune = crossday_sessions(CFG9, "indy", protocol="tune")
    assert len(tune) == 6 and "indy_20161206_02" in tune
    check_v9_sources(CFG9, "indy", "indy_20160622_01", "inject", "val")
    check_v9_sources(CFG9, "indy", "indy_20160407_02", "inject", "train")
    for name, use, part in (("indy_20160622_01", "inject", "train"), ("indy_20160630_01", "ref", None),
                            ("indy_20160624_03", "inject", "val"), ("indy_20160627_01", "tune", None)):
        with pytest.raises(ValueError):
            check_v9_sources(CFG9, "indy", name, use, part)


# --- Beyincik-WM (§12.23) ---------------------------------------------------------------------------------------------

def test_wm_fit_gate_and_kalman_identity(world: dict) -> None:
    cfg = world["cfg"]
    s0 = session("indy_20160622_01", 60000, 1)                              # K1 için yeterince uzun Day-0
    pr0 = prepare_session(cfg, s0, DEV, keep_raw=True)
    tr, va = s0.split("train"), s0.split("val")
    spec = replace(WMSpec.from_config(cfg), em_iters=20)
    p = fit_wm(pr0.z[tr], pr0.counts[tr], pr0.z[va], pr0.counts[va], spec)
    sc = gate_scores(p, spec, pr0.z[tr], pr0.counts[tr], pr0.z[va], pr0.counts[va])
    assert sc["co_bps"] > 0 and sc["K1_fp_bps"] > 0                         # dinamikli dünya: WM bilgi taşır
    f = WMFilter(p.to(DEV))
    y = torch.randn(2, C)
    hp = f.predict(torch.zeros(2, p.q))
    h, e, eps, _ = f.update(hp, y)
    pf = p.to(DEV)
    assert torch.allclose(eps, (e @ pf.Sinv) * pf.r, atol=1e-4)             # ε = R·S⁻¹·e
    fa = fit_wm(pr0.z[tr], pr0.counts[tr], pr0.z[va], pr0.counts[va], replace(spec, method="fa"))
    assert float(fa.A.abs().max()) == 0.0                                    # FB1


# --- G0 / G1 (§12.22) -------------------------------------------------------------------------------------------------

def test_g0_kalman_gain_bounds_and_tracking(world: dict) -> None:
    cfg, pr0, s0 = world["cfg"], world["pr0"], world["s0"]
    ref = g0_ref(pr0.z[s0.split("train")], [], 25, 4.0, cfg["v9"])
    m, l = ref.m0.view(1, -1).clone(), torch.log(ref.v0).view(1, -1).clone()
    Pm, Pl = ref.P0m.view(1, -1).clone(), ref.P0l.view(1, -1).clone()
    one = torch.ones(())
    target = ref.m0 + 1.0                                                    # kalıcı ortalama kayması
    for _ in range(4000):                                                    # 400 s (τ∞ ≤ τ_max = 90 s)
        m, l, Pm, Pl = g0_block(m, l, Pm, Pl, target.view(1, -1), ref.v0.view(1, -1), ref, 25, torch.zeros(1, 1), 1e-3, one)
        K = Pm / (Pm + torch.exp(l) * ref.F / 25)
        assert ((K > 0) & (K < 1)).all()
    assert torch.allclose(m, target.view(1, -1), atol=0.05)
    ut, a, b = g0_apply(target.view(1, -1), m, l, ref.m0, torch.log(ref.v0))
    assert torch.allclose(ut, ref.m0.view(1, -1), atol=0.1)                  # Day-0 ölçeğine döner


def test_g1_logdet_prevents_collapse_and_bounds() -> None:
    sp = G1Spec.from_config(CFG9, 20.0)
    E, Cn = 2, 4
    lna, b = torch.zeros(E, Cn), torch.zeros(E, Cn)
    one = torch.ones(())
    flags = lambda v: torch.tensor([[1.0], [v]])                             # noqa: E731
    for _ in range(3000):                                                    # ε·z′ ≈ 0: yalnız log-det iter
        lna, b = g1_update(lna, b, torch.zeros(E, Cn), torch.ones(E, Cn), torch.ones(Cn), torch.zeros(Cn),
                           torch.ones(Cn), torch.zeros(E, Cn), torch.full((E, 1), 1e-2), sp, flags(0.0), one.view(1, 1),
                           torch.zeros(E, 1), one, torch.ones(E, 1))
    assert float(lna[0].min()) > 0.5 and float(lna[1].abs().max()) == 0.0    # log-det açık: a büyür; kapalı: hareket yok
    assert float(lna.abs().max()) <= sp.lna_max + 1e-6


# --- sensör (§12.24) --------------------------------------------------------------------------------------------------

def test_sensor_cusum_detects_rate_drop_not_stationary(world: dict) -> None:
    cfg, refs = world["cfg"], world["refs"]
    sp = SensorSpec.from_config(cfg, "indy", refs.wm.step)
    lam = refs.sensor.lam
    n = 60 * sp.block

    def run(factor: float) -> float:
        """Aynı dünyadan yeni gün (durağan) ya da oran düşüşü; ham sayım istatistikleri (ortalama, oran, kazanç)."""
        counts, _ = lds(n, 9, gain=factor)
        sb = SensorBank(sp, refs.sensor, refs.hmm, {}, DEV, ["hmm"], refs.wm.q)
        one = torch.ones(())
        for t in range(n):
            sb.accumulate(counts[t], torch.zeros(C), one)
            if (t + 1) % refs.wm.step == 0:
                sb.wm_step(lam * refs.wm.step, refs.sensor.r_mu, torch.zeros(refs.wm.q), one)
            if (t + 1) % sp.block == 0:
                sb.block_end(torch.zeros(C), torch.zeros(D), torch.zeros(()), torch.zeros(C), one)
        return float(sb._stats[:3].max(0).values.mean())

    stat, drop = run(1.0), run(0.4)
    assert stat < sp.h_loc and drop > 3.0 * stat
    A = transition_matrix(sp)
    assert torch.allclose(A.sum(1), torch.ones(4, dtype=A.dtype))
    assert float(gate(torch.tensor(0.05), 0.1, 0.1)) == 0.0 and float(gate(torch.tensor(0.5), 0.1, 0.1)) == 1.0
    assert bayes_threshold(0.21, 0.03) == pytest.approx(0.125) and bayes_threshold(-0.1, 0.03) == 1.0


# --- okuma (§12.25) ---------------------------------------------------------------------------------------------------

def test_delay_compensated_nlms_stable_where_stale_diverges() -> None:
    torch.manual_seed(0)
    n, N, d = 3000, 6, 25
    R = torch.randn(n, 1, N)
    w_true = torch.randn(1, D, N)
    Y = torch.einsum("kdn,tkn->td", w_true, R)
    out = {}
    for name in ("stale", "dc"):
        W = torch.zeros(1, 1, D, N)
        Vbuf = torch.zeros(n, D)
        for t in range(n):
            Vbuf[t] = torch.einsum("kdn,kn->d", W[0], R[t])
            if t >= d:
                j = t - d
                v_old = Vbuf[j] if name == "stale" else torch.einsum("kdn,kn->d", W[0], R[j])
                err = (Y[j] - v_old).view(1, D)
                W = nlms_update(W, torch.zeros_like(W), err, R[j].view(1, 1, N), torch.tensor([1.5]), 0.0, 1e-6,
                                torch.ones(1))
        out[name] = float((W[0] - w_true).norm())
    assert out["dc"] < 1e-2 and (out["stale"] > 1.0 or math.isnan(out["stale"]))


def test_kf_contracts_and_stays_psd() -> None:
    torch.manual_seed(1)
    E, k = 2, 5
    Delta = torch.zeros(E, k, D)
    P = torch.eye(k).repeat(E, 1, 1) * 1e-2
    Dtrue = torch.randn(k, D)
    for _ in range(500):
        Delta, P = kf_time(Delta, P, torch.ones(E), torch.full((E,), 1e-6), torch.zeros(E))
        z = torch.randn(E, k)
        e = (z @ Dtrue) - torch.einsum("ej,ejd->ed", z, Delta)
        Delta, P, S, w = kf_measure(Delta, P, z, e, torch.full((E,), 0.1), torch.full((E,), 1e-6), 25, 3.0, torch.ones(E))
        assert (torch.linalg.eigvalsh(P) > -1e-8).all()
    assert float((Delta[0] - Dtrue).norm()) < 0.2 * float(Dtrue.norm())


# --- enjeksiyon ve augmentation ---------------------------------------------------------------------------------------

def test_inject_deterministic_and_localized(world: dict) -> None:
    s0, cfg = world["s0"], world["cfg"]
    va = s0.split("val")
    for sc in ("gain_walk", "rate_drop", "dead", "swap", "behavior"):
        a, ma = inject(s0, sc, va.start + 100, va.stop, 7, cfg["v9"], 4.0)
        b, _ = inject(s0, sc, va.start + 100, va.stop, 7, cfg["v9"], 4.0)
        assert torch.equal(a.x, b.x) and torch.equal(a.x[: va.start + 100], s0.x[: va.start + 100])
    r, _ = inject(s0, "rate_drop", va.start, va.stop, 0, cfg["v9"], 4.0)
    assert float(r.x[va].sum()) < 0.6 * float(s0.x[va].sum())
    from experiments.v2_v9_inject import inject_sources
    from src.v2.data import session_roles
    roles = session_roles(CFG9, "indy")
    assert inject_sources(roles, 0) == [(roles.day0, None)]
    assert inject_sources(roles, 2) == [(roles.day0, None), (roles.pre[-2], roles.pre[-2]), (roles.pre[-1], roles.pre[-1])]


def test_augment_v9_keys_and_backward_compat() -> None:
    cfg = copy.deepcopy(CFG9)
    cfg["augment"] = {"enabled": True, "p_drop": 0.5, "k_max_frac": 0.2, "p_gain": 0.5, "sigma_gain": 0.2, "sigma_bias": 0.2}
    old = AugSpec.from_config(cfg)
    assert old.sigma_global == 0.0 and old.p_swap == 0.0 and old.p_thin == 0.0
    x = torch.randn(4, 30, C)
    z0 = torch.full((4, C), -0.5)
    a = augment_windows(x, z0, old, torch.Generator().manual_seed(0))
    cfg["augment"].update(sigma_global=0.2, sigma_bias=0.0, sigma_offset=0.0, p_swap=0.0, p_thin=0.5, keep_min=0.45, keep_max=1.0)
    new = AugSpec.from_config(cfg)
    b1 = augment_windows(x, z0, new, torch.Generator().manual_seed(0))
    b2 = augment_windows(x, z0, new, torch.Generator().manual_seed(0))
    assert torch.equal(b1, b2) and not torch.equal(a, b1)
    assert (b1.abs() <= new.clip).all()
    # 1. Tamamen sessiz girdi (x == z0) verildiğinde (ofset 0 iken) çıktı birebir z0 kalmalı
    x_silent = z0.unsqueeze(1).expand(4, 30, C).clone()
    out_silent = augment_windows(x_silent, z0, new, torch.Generator().manual_seed(42))
    assert torch.equal(out_silent, x_silent)
    # 2. Log-normal kazanç daima pozitif (x > z0 iken seyreltilmeyen/düşürülmeyen darbeler > z0 kalır)
    sp_gain_only = AugSpec(True, p_drop=0.0, k_max_frac=0.2, p_gain=1.0, sigma_gain=0.8, sigma_bias=0.0,
                           clip=3.0, sigma_global=0.4, sigma_offset=0.0, p_swap=0.0, p_thin=0.0)
    x_pos = z0.unsqueeze(1) + 0.5
    out_pos = augment_windows(x_pos, z0, sp_gain_only, torch.Generator().manual_seed(7))
    assert (out_pos > z0.unsqueeze(1)).all() and (out_pos.abs() <= 3.0).all()


# --- koşullar ve geri dönüşler ----------------------------------------------------------------------------------------

def test_conditions_parse_and_fallbacks() -> None:
    d9 = parse_cond("D9", CFG9)
    assert d9.g1 == "gauss" and d9.readout == "kf" and d9.label == "none"
    assert parse_cond("D9@boc_ar1", CFG9).sensor == "boc_ar1"
    assert parse_cond("NLMSdc×30", CFG9).eta_mult == 30.0
    fb = apply_fallbacks(parse_cond("D9L", CFG9), {"K2": False, "K3": False, "K4": False})
    assert fb.g1 == "none" and not fb.regulators and fb.readout == "nlms_dc" and fb.cons == "none"
    with pytest.raises(ValueError):
        V9Cond("bad", g1="gauss", placement="post")


# --- uçtan uca akış ---------------------------------------------------------------------------------------------------

CODES = ["A", "R5", "G0", "G0O", "G0C7", "G1", "G1g", "G1P", "G2LR", "H", "D9", "D9L", "NLMSdc×1", "SB", "ConsBF"]


def run(world: dict, prk=None, codes=CODES, graph: bool = False, pr_override=None, trace_condition=None):
    from src.v2.online_v9 import stream_v9
    cfg = world["cfg"]
    pr = pr_override or prk or world["prk"]
    sl = pr.session.split("val")
    conds = [parse_cond(c, cfg) for c in codes]
    return stream_v9(world["m"], pr, sl.start, sl.stop, conds, world["refs"], cfg, "indy", graph=graph,
                     trace_condition=trace_condition), sl


def test_stream_end_to_end_invariants(world: dict) -> None:
    m = world["m"]
    before = {k: v.clone() for k, v in m.state_dict().items()}
    g0 = CODES.index("G0")
    res, sl = run(world, trace_condition=(0, g0))
    after = m.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)             # KV1: model (W_in dahil) değişmez
    assert res.pred.shape == (len(CODES), sl.stop - sl.start, D)
    assert torch.isfinite(res.pred).all()
    from_trace = torch.einsum("kdn,tekn->etkd", m.readout.w_anchor, res.readout_trace).mean(2)
    torch.testing.assert_close(from_trace + m.readout.b_anchor.mean(0), res.pred[[0, g0]])
    # A koşulu donuk modelin akış tahminiyle aynı (aynı burn-in)
    pr = world["prk"]
    burn = int(round(world["cfg"]["v9"]["burnin_ms"] / 4.0))
    ref, _ = stream_predict(m, pr.x, sl.start, sl.stop, 1, burn, 0)
    assert torch.allclose(res.pred[0], ref, atol=1e-4)
    assert res.dec["sig"].shape[0] == len(CODES)
    assert float(res.extra["lna_abs"][CODES.index("G1")]) > 0.0            # G1 öğrendi
    assert float(res.extra["lna_abs"][CODES.index("G0")]) == 0.0


def test_stream_labels_never_reach_label_free_conditions(world: dict) -> None:
    """KV3: etiketsiz koşullar (A, G0, G1, D9 …) y'yi hiç görmez; etiketli koşullar yalnız gecikmeyle (prequential)."""
    pr = world["prk"]
    pr2 = copy.copy(pr)
    pr2.y = pr.y.clone()
    sl = pr.session.split("val")
    t1 = sl.start + 1500
    pr2.y[t1:] = pr2.y[t1:] * 5.0 + 3.0
    codes = ["A", "G1", "D9", "D9L", "NLMSdc×1"]
    a, _ = run(world, codes=codes)
    b, _ = run(world, codes=codes, pr_override=pr2)
    for c in ("A", "G1", "D9"):
        assert torch.equal(a.pred[codes.index(c)], b.pred[codes.index(c)])
    d = int(round(world["cfg"]["v9"]["readout"]["delay_ms"] / 4.0))
    k = t1 - sl.start + d
    for c in ("D9L", "NLMSdc×1"):
        e = codes.index(c)
        assert torch.equal(a.pred[e, :k], b.pred[e, :k])                    # y(t) en erken t + d'de etkiler
        assert not torch.equal(a.pred[e, k:], b.pred[e, k:])


def test_stream_kv5_regulators_off_and_matched(world: dict) -> None:
    from src.v2.online_v9 import stream_v9
    cfg = world["cfg"]
    pr = world["prk"]
    sl = pr.session.split("val")
    d9 = parse_cond("D9", cfg)
    off = replace(d9, name="D9off", regulators=False)
    const = matched(d9, "P9", const=torch.tensor([0.3, 0.0, 0.5, 0.5]))
    res = stream_v9(world["m"], pr, sl.start, sl.stop, [V9Cond("A"), d9, off, const], world["refs"], cfg, "indy",
                    graph=False)
    sig = res.dec["sig"]
    assert float(sig[2].abs().max()) >= 0.0 and torch.allclose(sig[3][-1], torch.tensor([0.3, 0.0, 0.5, 0.5]))
    assert torch.isfinite(res.pred).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph yalnız GPU'da")
def test_stream_graph_matches_eager(world: dict) -> None:
    from src.v2.online_v9 import stream_v9
    cfg = world["cfg"]
    dev = torch.device("cuda")
    m = copy.deepcopy(world["m"]).to(dev)
    s = world["prk"].session
    pr = prepare_session(cfg, s, dev, stats_from=world["s0"], keep_raw=True)
    from src.v2.stream_spec_v9 import V9Refs
    path = Path(__file__).parent / "_tmp_refs_v9.pt"
    world["refs"].save(path)
    refs = V9Refs.load(path, dev)
    path.unlink()
    sl = s.split("val")
    conds = [parse_cond(c, cfg) for c in ["A", "G1", "D9", "D9L", "NLMSdc×1", "G0C7"]]
    a = stream_v9(m, pr, sl.start, sl.stop, conds, refs, cfg, "indy", graph=False)
    b = stream_v9(m, pr, sl.start, sl.stop, conds, refs, cfg, "indy", graph=True)
    assert torch.allclose(a.pred, b.pred, atol=1e-4, rtol=1e-4)
    assert torch.allclose(a.dec["sig"], b.dec["sig"], atol=1e-5)


def test_g0l_c_phi_bounded_and_p9_fallback_consistent(world: dict, tmp_path: Path) -> None:
    """Bug düzeltmesi doğrulaması: G0L büyük kaymada patlamaz; P9/C9 tabanı D9 ile aynı geri dönüşü alır."""
    from src.v2.online_v9 import stream_v9
    from experiments.v9_common import conds_for
    cfg = copy.deepcopy(world["cfg"])
    pr = world["prk"]
    sl = pr.session.split("val")
    conds = [parse_cond(c, cfg) for c in ("A", "R5L", "G0L", "BF", "BFCalm", "SimD9", "SimD9L")]
    res = stream_v9(world["m"], pr, sl.start, sl.stop, conds, world["refs"], cfg, "indy", graph=False)
    assert torch.isfinite(res.pred).all()
    assert float(res.extra["delta_norm"][2]) < 50.0                          # G0L patlamaz (eski c_phi: 40–232)
    # K2/K3 kaldığında conds_for("D9") ile matched tabanı birebir aynı fallback'i almalı
    gd = tmp_path / "gates"
    gd.mkdir()
    for k in ("K2", "K3"):
        (gd / f"{k}_indy.json").write_text('{"pass": false}', encoding="utf-8")
    cfg["v9"]["gates_dir"] = str(gd)
    d9_fb = conds_for(cfg, ["D9"], "indy")[-1]
    assert d9_fb.g1 == "none" and not d9_fb.regulators and d9_fb.cons == "none"
    p9_fb = matched(d9_fb, "P9", const=torch.zeros(4))
    assert p9_fb.g1 == d9_fb.g1 and p9_fb.regulators == d9_fb.regulators


def test_bf_stress_concat_and_sim_extra(world: dict) -> None:
    """Bölüm 2: _concat_sessions, BF stres koşulları ve sim.simulate extra sözlüğü."""
    from experiments.v2_v9_bf_stress import _concat_sessions, _make_conds, summarize_md
    from src.v2.sim import SimSpec, fit_brain, simulate
    s0, sk = world["s0"], world["prk"].session
    cat, cut, ntot = _concat_sessions("k->0", sk, slice(0, 1000), s0, slice(0, 500))
    assert cut == 1000 and ntot == 1500 and cat.x.shape[0] == 1500
    cs = _make_conds(world["cfg"], ["A", "BFNone", "BFCalm", "BF"], 0.5)
    assert cs[0].false_calm < 0 and all(c.false_calm == 0.5 for c in cs[1:])
    cfg = copy.deepcopy(world["cfg"])
    cfg["v9"]["sim"]["seconds"] = 2.0
    pr0 = world["pr0"]
    tr = s0.split("train")
    brain = fit_brain(world["refs"].wm, pr0.z[tr], pr0.counts[tr], pr0.y[tr], world["refs"].sensor.J, 1e-2, 5)
    sim_conds = [parse_cond(c, cfg) for c in ("A", "SimD9", "SimD9L", "SimD9R")]
    out = simulate(world["m"], world["refs"], brain, cfg, "indy", sim_conds, "plm",
                   SimSpec.make(cfg, seconds=2.0), 0, pr0.y_mu, pr0.y_sd, drive=2)
    assert set(out["extra"]) == {"delta_norm", "ds_norm", "dom", "tr_p"}
    assert out["extra"]["delta_norm"].shape == (len(sim_conds),)
    assert "path_efficiency" in out["stability"] and "cursor_max_r_mm" in out["stability"]
    md = summarize_md([{"primate": "indy", "scenario": "false_calm", "cond": "BF", "r2": 0.5,
                        "r2_pre": 0.55, "r2_post": 0.52, "drop": 0.03, "delta_norm": 1.0,
                        "ds_norm": 0.2, "a_ton_mean": 0.8}], "indy")
    assert "BF" in md and "false_calm" in md


def test_kf_damping_and_cov_cap_bound_windup(world: dict) -> None:
    """Yapısal KF stabilizasyonu: D·P·D kovaryans tavanı PSD/simetri korur; damp_rate + p_max tr(P)'yi sınırlar."""
    from src.v2.online_v9 import stream_v9
    from src.v2.readout_v9 import kf_cap_cov
    torch.manual_seed(4)
    A_m = torch.randn(2, 6, 6)
    P0 = A_m @ A_m.transpose(1, 2) + 0.1 * torch.eye(6).unsqueeze(0)
    P_cap = kf_cap_cov(P0, 0.5)
    assert torch.allclose(P_cap, P_cap.transpose(1, 2), atol=1e-6)
    assert (torch.linalg.eigvalsh(P_cap) >= -1e-6).all()
    assert float(torch.diagonal(P_cap, dim1=-2, dim2=-1).max()) <= 0.5 + 1e-6

    cfg_raw = copy.deepcopy(world["cfg"])
    cfg_raw["v9"]["readout"].update(q_drift=1e-4, damp_rate=0.0, p_max=0.0, qs_decay=0.0)
    cfg_stab = copy.deepcopy(world["cfg"])
    cfg_stab["v9"]["readout"].update(q_drift=1e-4, damp_rate=5e-4, p_max=5e-4, qs_decay=5e-3)
    pr = world["prk"]
    sl = pr.session.split("val")
    conds = [parse_cond(c, cfg_raw) for c in ("A", "G0L", "BF")]
    r_raw = stream_v9(world["m"], pr, sl.start, sl.stop, conds, world["refs"], cfg_raw, "indy", graph=False)
    r_stb = stream_v9(world["m"], pr, sl.start, sl.stop, conds, world["refs"], cfg_stab, "indy", graph=False)
    for k in ("delta_norm", "ds_norm", "tr_p", "p_max_diag", "qs", "qt_sum", "bf_g_sum"):
        assert k in r_stb.dec and r_stb.dec[k].shape[0] == len(conds)
    assert float(r_stb.extra["p_max_diag"][2]) <= 5e-4 + 1e-5
    assert float(r_stb.extra["tr_p"][2]) <= float(r_raw.extra["tr_p"][2]) + 1e-5


def test_sim_option_b_brain_and_calibration_metrics(world: dict) -> None:
    """Seçenek B (niyetle sürülen gizli durum) beyin uydurması + spike istatistikleri + gecikme taraması."""
    from src.v2.sim import SimSpec, fit_brain, lag_scan_r2, simulate, spike_stats_compare
    cfg = copy.deepcopy(world["cfg"])
    pr0, s0 = world["pr0"], world["s0"]
    tr, va = s0.split("train"), s0.split("val")
    brain = fit_brain(world["refs"].wm, pr0.z[tr], pr0.counts[tr], pr0.y[tr], world["refs"].sensor.J,
                      1e-2, 5, mode="latent_driven", ridge_a=0.2, ridge_b=1e-3, use_accel=True,
                      lead_blocks="auto", max_rho=0.95, match_rate=True)
    assert brain.mode == "latent_driven" and brain.Bh is not None and brain.acc_sd is not None
    assert brain.Bh.shape == (brain.A.shape[0], 2 * D)
    assert brain.rho_a <= 0.95 + 1e-4
    sp = SimSpec.make(cfg, seconds=2.0)
    A0 = [parse_cond("A", cfg)]
    o = simulate(world["m"], world["refs"], brain, cfg, "indy", A0, "plm", sp, 0, pr0.y_mu, pr0.y_sd,
                 drive=0, intent_seq=pr0.y[va][:500])
    st = spike_stats_compare(pr0.counts[va][:500], o["counts"][:500], dt_ms=4.0, block_steps=brain.step, long_steps=25)
    assert math.isfinite(st["rate_ratio"]) and math.isfinite(st["cov_frob_rel_err"])
    ls = lag_scan_r2(o["pred"][:500, 0], o["intent"][:500], dt_ms=4.0)
    assert math.isfinite(ls["r2_zero"]) and ls["r2_best"] >= ls["r2_zero"] - 1e-6


def test_sim_unit_conversion_mm_per_step(world: dict) -> None:
    """250× birim düzeltmesi: NeuroBench mm/4ms ölçeğinde c_std patlamaz ve imleç doğru mm/s hızıyla ilerler."""
    from src.v2.sim import SimSpec, fit_brain, simulate
    cfg = copy.deepcopy(world["cfg"])
    sp_step = SimSpec.make(cfg, seconds=1.0)
    assert sp_step.y_to_mm_s == pytest.approx(250.0)
    cfg_mms = copy.deepcopy(cfg)
    cfg_mms["v9"]["sim"]["y_unit"] = "mm_per_s"
    assert SimSpec.make(cfg_mms, seconds=1.0).y_to_mm_s == pytest.approx(1.0)

    pr0, s0 = world["pr0"], world["s0"]
    tr = s0.split("train")
    brain = fit_brain(world["refs"].wm, pr0.z[tr], pr0.counts[tr], pr0.y[tr], world["refs"].sensor.J, 1e-2, 5)
    A0 = [parse_cond("A", cfg)]
    y_mu = torch.zeros(D)
    y_sd = torch.full((D,), 0.2)                                             # gerçek Indy/Loco mm/4ms ölçeği
    o = simulate(world["m"], world["refs"], brain, cfg, "indy", A0, "plm", sp_step, 0, y_mu, y_sd, drive=0)
    assert float(o["intent"].abs().max()) < 15.0                             # eski bug: ~1000 σ
    # İmleç adımı Δcursor = dt_s * (v_std * y_sd * 250) = v_std * y_sd (mm/adım)
    dcur = o["cursor"][1:] - o["cursor"][:-1]
    v_step = o["pred"][1:, 0] * y_sd + y_mu
    assert torch.allclose(dcur, v_step, atol=1e-4)


def test_sim_causal_mlp_lds_fit_and_causality(world: dict) -> None:
    """Seçenek C (causal_mlp_lds): Day-0 train uydurma, kapalı/açık döngü sonluluk ve kesin nedensellik değişmezi."""
    from src.v2.sim import SimSpec, fit_brain_from_cfg, lag_scan_r2, simulate, spike_stats_compare
    cfg = copy.deepcopy(world["cfg"])
    pr0, s0 = world["pr0"], world["s0"]
    tr, va = s0.split("train"), s0.split("val")
    ov = {"mode": "causal_mlp_lds", "mlp_hidden": 16, "mlp_epochs": 15, "lead_blocks": 0, "bg_scale": 0.5, "q_bg": 4}
    brain = fit_brain_from_cfg(world["refs"].wm, pr0.z[tr], pr0.counts[tr], pr0.y[tr], world["refs"].sensor.J, cfg,
                               override=ov)
    assert brain.mode == "causal_mlp_lds" and brain.mlp_layers is not None and len(brain.mlp_layers) == 3
    assert brain.rho_a <= 0.96 + 1e-4 and all(lg <= 0 for lg in brain.causal_lags)

    sp = SimSpec.make(cfg, seconds=2.0)
    A0 = [parse_cond("A", cfg)]
    # 1. Açık döngü kesin nedensellik: t >= 250 değişikliği t < 250 sayımlarını etkilemez
    y1 = pr0.y[va][:500].clone()
    y2 = y1.clone()
    y2[250:] = y2[250:] * 3.0 + 2.0
    o1 = simulate(world["m"], world["refs"], brain, cfg, "indy", A0, "plm", sp, 7, pr0.y_mu, pr0.y_sd, intent_seq=y1)
    o2 = simulate(world["m"], world["refs"], brain, cfg, "indy", A0, "plm", sp, 7, pr0.y_mu, pr0.y_sd, intent_seq=y2)
    assert torch.equal(o1["counts"][:250], o2["counts"][:250])
    assert not torch.equal(o1["counts"][250:], o2["counts"][250:])

    # 2. Kapalı döngü + spike istatistikleri sonluluk
    oc = simulate(world["m"], world["refs"], brain, cfg, "indy", A0, "plm", sp, 7, pr0.y_mu, pr0.y_sd, drive=0)
    assert torch.isfinite(oc["pred"]).all() and math.isfinite(oc["stability"]["cursor_max_r_mm"])
    st = spike_stats_compare(pr0.counts[va][:500], o1["counts"][:500], dt_ms=4.0, block_steps=brain.step, long_steps=25)
    ls = lag_scan_r2(o1["pred"][:500, 0], o1["intent"][:500], dt_ms=4.0)
    assert math.isfinite(st["rate_ratio"]) and math.isfinite(ls["r2_zero"])

    # 3. Pozitif gecikmeli causal_lags reddedilir
    with pytest.raises(ValueError):
        fit_brain_from_cfg(world["refs"].wm, pr0.z[tr], pr0.counts[tr], pr0.y[tr], world["refs"].sensor.J, cfg,
                           override={**ov, "causal_lags": [1, 0, -2]})


def test_v9_refs_cache_respects_n_drift(world: dict, tmp_path: Path) -> None:
    """get_refs önbelleği n_drift değişimini (ÖN alt-uzayı vs yalnız Day-0 PCA) algılayıp yeniden kurar."""
    from experiments.v9_common import get_refs

    class _DummySS:
        def __init__(self) -> None:
            self.primate = "indy"
            self.dev = DEV
            self.roles = type("R", (), {"day0": "d0", "pre": ["pre0"]})()

        def prep(self, name: str):
            return world["pr0"] if name == "d0" else world["prk"]

    ss = _DummySS()
    cfg2 = copy.deepcopy(world["cfg"])
    cfg2["v9"]["refs_dir"] = str(tmp_path)
    cfg2["v9"]["readout"]["n_drift"] = 2
    r2 = get_refs(cfg2, world["m"], ss, 100, "v8")
    assert r2.meta["n_drift"] == 2 and r2.meta["ro_sig"][0] == 2

    cfg0 = copy.deepcopy(cfg2)
    cfg0["v9"]["readout"]["n_drift"] = 0
    r0 = get_refs(cfg0, world["m"], ss, 100, "v8")
    assert r0.meta["n_drift"] == 0 and r0.meta["ro_sig"][0] == 0
    # ÖN kayma yönleri çıkarılınca alt-uzay matrisi U gerçekten değişmeli
    assert float((r2.U - r0.U).norm()) > 1e-3


def test_wiener_rls_causality_and_prequential() -> None:
    """500 ms gecikmeli RLS kesin nedenseldir ve doğrusal kaymada donuk Wiener'i geçer."""
    from experiments.v2_v9_wiener_rls import run_delayed_rls
    from src.v2.metrics import r2_neurobench

    torch.manual_seed(11)
    T, M, D, d = 600, 12, 2, 25
    Z = torch.randn(T, M, dtype=torch.float64)
    Z[:, -1] = 1.0
    W_day0 = torch.randn(M, D, dtype=torch.float64) * 0.3
    W_dayk = W_day0 + torch.randn(M, D, dtype=torch.float64) * 0.6
    Y = Z @ W_dayk + 0.05 * torch.randn(T, D, dtype=torch.float64)

    # 1. Kesin nedensellik: t >= 300 etiket değişikliği t < 300 + d tahminlerini değiştirmemeli
    Y2 = Y.clone()
    Y2[300:] = Y2[300:] * -5.0 + 10.0
    p1 = run_delayed_rls(Z, Y, W_day0, d, lam=0.995, p0=1e-2, device=DEV, sym_every=100, dtype=torch.float64)
    p2 = run_delayed_rls(Z, Y2, W_day0, d, lam=0.995, p0=1e-2, device=DEV, sym_every=100, dtype=torch.float64)
    assert torch.allclose(p1[: 300 + d], p2[: 300 + d], atol=1e-6)
    assert not torch.allclose(p1[300 + d :], p2[300 + d :], atol=1e-3)

    # 2. Doğrusal kaymada donuk başlangıç ağırlığını belirgin geçmeli
    r2_fr = r2_neurobench((Z @ W_day0).float(), Y.float())
    r2_rls = r2_neurobench(p1, Y.float())
    assert r2_rls > r2_fr + 0.25
