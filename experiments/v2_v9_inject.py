"""F2 (Faz V9, §12.27): sentetik kayma enjeksiyonu ve K2 kapısı. Kaynak yalnız Day-0 val ve ÖN günlerinin val dilimi
(KR-056; `check_v9_sources`). AYAR / TEST / EK'e dokunulmaz.

Her kaynak × senaryo × enjeksiyon seed'i için bozulmamış ve bozulmuş akış `v9.inject.conds` ile koşar:
  Day-0 maliyeti     cost_c = R²_A − R²_c (bozulmamış Day-0 val)
  kurtarma oranı     (R²_c,boz − R²_A,boz) / (R²_A,temiz − R²_A,boz); payda < min_drop ise tanımsız
  kurtarma süresi    bozulmadan sonra kayan R²'nin temiz R²_c − tol'a dönüş anı (v6.recovery)
  çöküş              kodlanmış hız varyansı / donuk A'nınki < collapse_var_ratio ya da ln a sınırda oranı > collapse_bound_frac
  davranış sızıntısı behavior senaryosunda R²_c − R²_A (kayma yok: ≈ 0 beklenir)
K2: cost(G0) ≤ cost(R5) + ε_eq; ort. kurtarma(G1) ≥ kurtarma(G0) − ε_eq; G1'de çöküş yok. Kalırsa geri dönüş: G0'da dur.

    uv run python experiments/v2_v9_inject.py --config configs/v2_v9.yaml --runs <M koşuları> --primates indy
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_v6 import recovery  # noqa: E402
from experiments.v9_common import Sessions, conds_for, get_refs, load_model, ms, run_pass, write_gate  # noqa: E402
from src.utils.config import apply_overrides, load_config, resolve_device  # noqa: E402
from src.utils.logging import RunLogger  # noqa: E402
from src.v2.data import check_v9_sources  # noqa: E402
from src.v2.inject import inject  # noqa: E402

DRIFT = ("gain_walk", "rate_drop", "dead", "swap", "day_boundary")


def inject_sources(roles: Any, pre_days: int) -> list[tuple[str, str | None]]:
    """Enjeksiyon kaynak oturumları: daima Day-0 + pre_days > 0 ise son pre_days ÖN oturumu."""
    n_pre = int(pre_days)
    return [(roles.day0, None)] + ([(n, n) for n in roles.pre[-n_pre:]] if n_pre > 0 else [])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--primates", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--backbone-tag", default="v8")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = apply_overrides(load_config(a.config), a.set)
    cfg["experiment"]["name"] = f"{cfg['experiment']['name']}_f2_{a.backbone_tag}"
    device = resolve_device(cfg["experiment"]["device"])
    seeds = a.seeds if a.seeds is not None else cfg["experiment"]["tune_seeds"]
    logger = RunLogger(cfg, seeds, a.config)
    v9, dt = cfg["v9"], cfg["time"]["dt_ms"]
    ic, g = v9["inject"], v9["gates"]
    rc = cfg["v6"]["recovery"]
    w_rec, s_rec = ms(cfg, 1000.0 * rc["window_s"]), ms(cfg, 1000.0 * rc["step_s"])
    rows: list[dict[str, Any]] = []
    for primate in a.primates or list(cfg["primates"]):
        ss = Sessions(cfg, primate, device)
        r = ss.roles
        sources = inject_sources(r, ic["pre_days"])
        s0 = ss.session(r.day0)
        C, D = s0.D_in, s0.y.shape[1]
        for seed in seeds:
            m, _ = load_model(cfg, [Path(x) for x in a.runs], v9["ckpt_stage"], primate, seed, C, D, device)
            if m is None:
                continue
            refs = get_refs(cfg, m, ss, seed, a.backbone_tag)
            conds = conds_for(cfg, list(ic["conds"]), primate)
            for src, _ in sources:
                check_v9_sources(cfg, primate, src, "inject", "val")
                s = ss.session(src)
                sl = s.split("val")
                onset = sl.start + int(float(ic["onset_frac"]) * (sl.stop - sl.start))
                base = {"primate": primate, "seed": seed, "source": src, "backbone": a.backbone_tag}
                res_c, clean = run_pass(cfg, m, ss, refs, ss.prep(src), conds, sl, {**base, "scenario": "none"})
                clean_r2 = {x["cond"]: x["r2"] for x in clean}
                for x in clean:
                    x["cost"] = clean_r2["A"] - x["r2"]
                rows += clean
                pre_s = ss.session(r.pre[-1]) if r.pre else None
                for sc in ic["scenarios"]:
                    if sc == "day_boundary" and (pre_s is None or src != r.day0):
                        continue
                    for js in ic["seeds"]:
                        s_inj, meta = inject(s, sc, onset, sl.stop, int(js) + 1000 * seed, v9, dt, pre=pre_s)
                        pr = ss.prep(src, s_inj)
                        res, rr = run_pass(cfg, m, ss, refs, pr, conds, sl, {**base, "scenario": sc, "inject_seed": js})
                        yA = {x["cond"]: x["r2"] for x in rr}
                        y = (pr.y[sl] * pr.y_sd + pr.y_mu).cpu()
                        t_on = onset - sl.start
                        vA = float(res.pred[0].var(0).mean())
                        for e, x in enumerate(rr):
                            den = clean_r2["A"] - yA["A"]
                            x["recovery"] = ((x["r2"] - yA["A"]) / den if den >= float(ic["min_drop"])
                                             else float("nan"))
                            x["delta_vs_A"] = x["r2"] - yA["A"]
                            pred = (res.pred[e] * pr.y_sd + pr.y_mu).cpu()
                            rec_s, cens, _, _, _ = recovery(pred, y, t_on, w_rec, s_rec, rc["tol"], dt)
                            vr = float(res.pred[e].var(0).mean()) / max(vA, 1e-12)   # donuk A'ya göre
                            x.update(rec_s=rec_s, rec_censored=cens, var_ratio_A=vr,
                                     collapse=bool(vr < float(ic["collapse_var_ratio"])
                                                   or x["lna_bound"] > float(ic["collapse_bound_frac"])))
                        rows += rr
                        del pr, res
                logger.save_json("results.json", rows)
            del m
        # K2
        pr_rows = [x for x in rows if x["primate"] == primate]
        cost = lambda c: float(np.nanmean([x["cost"] for x in pr_rows if x["scenario"] == "none" and x["cond"] == c  # noqa: E731
                                           and x["source"] == r.day0]))
        recv = lambda c: float(np.nanmean([x["recovery"] for x in pr_rows if x["scenario"] in DRIFT and x["cond"] == c]))  # noqa: E731
        beh = lambda c: float(np.nanmean([x["delta_vs_A"] for x in pr_rows if x["scenario"] == "behavior"  # noqa: E731
                                          and x["cond"] == c]))
        coll = any(x["collapse"] for x in pr_rows if x.get("collapse") and x["cond"].startswith("G1"))
        eps = float(g["eps_eq"])
        det = {"cost": {c: cost(c) for c in ic["conds"]}, "recovery": {c: recv(c) for c in ic["conds"]},
               "behavior_delta": {c: beh(c) for c in ic["conds"]}, "collapse_G1": coll}
        passed = (det["cost"]["G0"] <= det["cost"]["R5"] + eps and det["recovery"]["G1"] >= det["recovery"]["G0"] - eps
                  and not coll)
        det["fallback"] = None if passed else "G0'da dur (G1 / G2 yok)"
        write_gate(cfg, "K2" if a.backbone_tag == "v8" else f"K2_{a.backbone_tag}", primate, bool(passed), det)
    logger.save_json("results.json", rows)
    print(f"koşu klasörü: {logger.dir}")


if __name__ == "__main__":
    main()
