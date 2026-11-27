"""F0 teşhis (Faz V9, PhasesV2 F0; ARCHITECTURE.md §12.27). Test oturumlarına dokunmaz (AYAR + Day-0 + ÖN).

  (a) Day-0'dan gün aralığı `--gap` (Indy +114) olan AYAR oturumunda kanal başına işaretli u_ck, denge D_k ve
      enerji skoru (BOCPD-ar1'in ln ort z²'si, Day-0 referansıyla). K0: işaretli kayma büyük kanal oranı ≥ k0_frac
      VE |ln ort z²| < k0_energy_tol (enerji körlüğü mekanizması doğrulanır).
  (b) Day-0 okuma izlerinin λ_max / tr(R) oranı → DLMS kuramının öngördüğü ıraksama η ≈ 0,0125·tr(R)/λ_max.
  (c) AYAR oturumunda bayat NLMS ve NLMS-dc η taraması (v9.readout.eta_mults; --models verilirse).
  (d) Day-0 ve ÖN günlerinde ρ_c, φ_c, gün içi kayma, n_eff, basıklık (ham sayım blokları).
  (e) R5'in (τ 5 s) kanal ortalaması yörüngesinin hız yönüyle ilişkisi (davranış sızıntısı), Day-0 val.

    uv run python scripts/v9_f0_diagnose.py --config configs/v2_v9.yaml --runs <M koşuları> --primates indy
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v9_common import Sessions, conds_for, get_refs, load_model, ms, run_pass, write_gate  # noqa: E402
from src.utils.config import apply_overrides, load_config, resolve_device  # noqa: E402
from src.utils.logging import RunLogger  # noqa: E402
from src.v2.changepoint import block_means, block_scores, fit_score_ref  # noqa: E402
from src.v2.readout_v9 import frozen_traces  # noqa: E402
from src.v2.sensor_v9 import l0_ref  # noqa: E402


def day_stats(counts: torch.Tensor, B: int, dt: float, cfg9: dict) -> dict[str, float]:
    x = counts.double()
    nb = x.shape[0] // B
    X = x[: nb * B].reshape(nb, B, -1).sum(1)
    xm = X / B
    xc = xm - xm.mean(0)
    sd = xm.std(0).clamp(min=1e-9)
    rho = ((xc[1:] * xc[:-1]).sum(0) / xc[:-1].pow(2).sum(0).clamp(min=1e-12)).clamp(-0.99, 0.99)
    phi = X.var(0) / X.mean(0).clamp(min=1e-9)
    kurt = (xc / sd).pow(4).mean(0)
    neff = nb * (1 - rho) / (1 + rho)
    ref = l0_ref(counts, B, dt, cfg9)
    med = lambda t: float(t.float().median())                               # noqa: E731
    return {"rho": med(rho), "phi": med(phi), "kurt": med(kurt), "n_eff": med(neff), "kappa": med(ref["kappa"]),
            "rate": float(x.mean()), "n_blocks": nb}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--primates", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--gap", type=int, default=114, help="(a) için hedef gün aralığı (en yakın AYAR oturumu)")
    p.add_argument("--max-s", type=float, default=600.0)
    p.add_argument("--backbone-tag", default="v8")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = apply_overrides(load_config(a.config), a.set)
    cfg["experiment"]["name"] = f"{cfg['experiment']['name']}_f0_{a.backbone_tag}"
    device = resolve_device(cfg["experiment"]["device"])
    seeds = a.seeds if a.seeds is not None else cfg["experiment"]["tune_seeds"]
    logger = RunLogger(cfg, seeds, a.config)
    v9, dt = cfg["v9"], cfg["time"]["dt_ms"]
    g = v9["gates"]
    B = ms(cfg, v9["sensor"]["block_ms"])
    out = {}
    rows = []
    for primate in a.primates or list(cfg["primates"]):
        ss = Sessions(cfg, primate, device)
        r = ss.roles
        res: dict = {}
        # (a) işaretli kanal kayması ve enerji
        tgt = min(r.tune, key=lambda n: abs(ss.gap(n) - a.gap))
        s0, sk = ss.session(r.day0), ss.session(tgt)
        tr = s0.split("train")
        n80 = tr.start + int(round(float(v9["sensor"]["ref_frac"]) * (tr.stop - tr.start)))
        l0 = l0_ref(s0.x[tr.start: n80].float(), B, dt, v9)
        L = min(sk.split("train").stop, ms(cfg, 1000.0 * a.max_s))
        Xk = block_means(sk.x[:L].float(), B)                                # [nb, C] (adım başına sayım)
        u = (Xk - l0["m"]) / l0["sd_lr"]
        mu_u = u.mean(0)
        Sp = (u - l0["kappa"]).clamp(min=0).sum(0)
        Sm = (-u - l0["kappa"]).clamp(min=0).sum(0)
        D_k = float((Sp.sum() - Sm.sum()) / (Sp.sum() + Sm.sum() + 1e-9))
        pr0, prk = ss.prep(r.day0), ss.prep(tgt)
        clip = float(cfg["encoder"]["clip"])
        xn0 = clip * torch.tanh(pr0.z / clip)
        xnk = clip * torch.tanh(prk.z[:L] / clip)
        sref = fit_score_ref(block_means(xn0[tr.start: n80], B), "ar1", float(cfg["bocpd"]["score_eps"]),
                             float(cfg["bocpd"]["var_floor"]))
        yk = block_scores(block_means(xnk, B), sref, float(cfg["bocpd"]["score_eps"]))
        energy = float(torch.log(torch.exp(yk).mean() - float(cfg["bocpd"]["score_eps"])).clamp(min=-50))
        frac = float((mu_u.abs() > float(g["k0_shift_u"])).float().mean())
        k0 = frac >= float(g["k0_frac"]) and abs(energy) < float(g["k0_energy_tol"])
        res["a"] = {"session": tgt, "gap_days": ss.gap(tgt), "frac_shifted": frac, "balance_D": D_k,
                    "ln_mean_z2": energy, "mean_u": mu_u.tolist(), "sign_down_frac": float((mu_u < 0).float().mean())}
        # (d) gün istatistikleri
        res["d"] = {"day0": day_stats(s0.x[tr].float(), B, dt, v9)}
        for n in r.pre:
            sp = ss.session(n)
            res["d"][n] = day_stats(sp.x[sp.split("train")].float(), B, dt, v9)
        # (e) R5 yörüngesi × hız yönü (Day-0 val)
        va = s0.split("val")
        lam = 1.0 - math.exp(-dt / 5000.0)
        z = pr0.z[va].cpu()
        yv = s0.y[va].float()
        ang = torch.atan2(yv[:, 1], yv[:, 0])
        m_ = torch.zeros(z.shape[1])
        cs = torch.zeros(2)
        M, CS = [], []
        for t in range(0, z.shape[0]):
            m_ = m_ + lam * (z[t] - m_)
            cs = cs + lam * (torch.stack([torch.cos(ang[t]), torch.sin(ang[t])]) - cs)
            if t % 25 == 0:
                M.append(m_.clone())
                CS.append(cs.clone())
        M, CS = torch.stack(M).numpy(), torch.stack(CS).numpy()
        cors = []
        for c in range(M.shape[1]):
            if M[:, c].std() < 1e-9:
                continue
            cors.append(max(abs(np.corrcoef(M[:, c], CS[:, 0])[0, 1]), abs(np.corrcoef(M[:, c], CS[:, 1])[0, 1])))
        res["e"] = {"median_abs_corr": float(np.median(cors)) if cors else float("nan"),
                    "p90_abs_corr": float(np.percentile(cors, 90)) if cors else float("nan")}
        # (b) ve (c): model gerekir
        C, D = s0.D_in, s0.y.shape[1]
        for seed in seeds:
            m, ck = load_model(cfg, [Path(x) for x in a.runs], v9["ckpt_stage"], primate, seed, C, D, device)
            if m is None:
                continue
            R0, _, _ = frozen_traces(m, pr0.x, tr.start, min(tr.stop, tr.start + ms(cfg, 60000.0)), 4,
                                     ms(cfg, v9["burnin_ms"]), every=4)
            X = R0.flatten(1).double()
            Rm = (X.T @ X) / X.shape[0]
            ev = torch.linalg.eigvalsh(Rm)
            ratio = float(ev[-1] / ev.sum())
            dd = ms(cfg, v9["readout"]["delay_ms"])
            res.setdefault("b", {})[seed] = {"lambda_max_over_tr": ratio,
                                             "eta_div_pred": 2 * math.sin(math.pi / (2 * (2 * dd + 1))) / max(ratio, 1e-12),
                                             "eta_div_pred_doc": 0.0125 / max(ratio, 1e-12)}
            refs = get_refs(cfg, m, ss, seed, a.backbone_tag)
            mults = cfg["v9"]["readout"]["eta_mults"]
            codes = ["A"] + [f"NLMS×{int(x)}" for x in mults] + [f"NLMSdc×{int(x)}" for x in mults]
            sl = sk.split("val")
            _, rr = run_pass(cfg, m, ss, refs, prk, conds_for(cfg, codes, primate), sl,
                             {"primate": primate, "seed": seed, "session": tgt, "scenario": "crossday", "pass": "f0c"},
                             None)
            rows += rr
            res.setdefault("c", {})[seed] = {x["cond"]: x["r2"] for x in rr}
        out[primate] = res
        write_gate(cfg, "K0" if a.backbone_tag == "v8" else f"K0_{a.backbone_tag}", primate, k0,
                   {"frac_shifted": frac, "ln_mean_z2": energy, "balance_D": D_k,
                    "session": tgt, "behavior_leak_median_corr": res["e"]["median_abs_corr"],
                    "note": None if k0 else "referans istatistikleri gözden geçirilir; F1'e geçilir"})
        logger.save_json("f0.json", out)
    logger.save_json("results.json", rows)
    print(json.dumps({p_: {k: v for k, v in r_.get("a", {}).items() if k != "mean_u"} for p_, r_ in out.items()},
                     ensure_ascii=False, indent=1))
    print(f"koşu klasörü: {logger.dir}")


if __name__ == "__main__":
    main()
