"""F7 (Faz V9, §12.28): kapalı döngü simülatörü V9-sim ve K6 kapısı.

Hayvan × seed: Day-0'a uydurulmuş Poisson-LDS beyin (`fit_brain`), V9 dekoderi (`v9.sim.conds`).
  1. Ana koşular: kullanıcı (refit | plm | lqg) × kayma (none | gain_walk | rate_drop) × imleci süren koşul
     (`v9.sim.drives`): hedef/dk, edinme süresi; gölge koşullarda niyete R²; ReFIT etiket kalitesi (niyete R²);
     sensör ROC (kayma sonrası kararlar pozitif, kaymasız koşu negatif; D9'un A_ton'u).
  2. K6 eğrileri (`curve_user`, kayma yok, donuk A sürer): dekoder kazancı ve ek yumuşatma ile hedef/dk; aynı
     yumuşatmaların açık döngü (kayıtlı Day-0 niyeti) R²'si → çevrimdışı / çevrimiçi sıralama.
  3. Efference copy'nin değeri: gecikmeli imleç + hedef girdili WM ile girdisiz WM'nin fp-bps farkı.
K6: kazanç eğrisinin en iyisi iç noktada VE (yumuşatma eğrisinin en iyisi iç noktada YA DA çevrimdışı ve çevrimiçi en
iyi yumuşatma farklı). Kalırsa yalnız açık döngü raporu.

    uv run python experiments/v2_v9_sim.py --config configs/v2_v9.yaml --runs <M koşuları> --primates indy --seeds 100
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_v9_sensor import auroc  # noqa: E402
from experiments.v9_common import Sessions, conds_for, get_refs, load_model, write_gate  # noqa: E402
from src.utils.config import apply_overrides, load_config, resolve_device  # noqa: E402
from src.utils.logging import RunLogger  # noqa: E402
from src.v2.intent import refit_direction  # noqa: E402
from src.v2.metrics import r2_neurobench  # noqa: E402
from src.v2.sim import SimSpec, efference_value, fit_brain_from_cfg, gain_walk_fn, rate_drop_fn, simulate  # noqa: E402
from src.v2.stream_spec_v9 import parse_cond  # noqa: E402
from src.v2.wm import WMSpec  # noqa: E402


def _sim_conds(cfg: dict[str, Any], codes: list[str], primate: str) -> list[Any]:
    if cfg["v9"]["sim"].get("fallback", "auto") == "none":
        out = [parse_cond(c, cfg) for c in codes]
        return out if out[0].name == "A" else [parse_cond("A", cfg)] + out
    return conds_for(cfg, codes, primate)


def _sim_table_md(rows: list[dict[str, Any]], primate: str) -> str:
    main = [r for r in rows if r.get("primate") == primate and "drive" in r]
    eff = [r for r in rows if r.get("primate") == primate and r.get("kind") == "efference"]
    lines = [f"# Faz V9 F7 Kapalı Döngü Özeti — {primate}", ""]
    if main:
        lines += ["## Kayma × Sürücü (hedef/dk, edinme süresi, yol verimliliği, ReFIT kalitesi, sensör AUROC)", "",
                  "| Kayma | Sürücü | hedef/dk | edinme s | yol verim. | max r (mm) | ReFIT R² | sensör AUROC | ‖Δ_f‖ | ‖Δ_s‖ (BF) | tr(P) | Dom |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        drifts = list(dict.fromkeys(r["drift"] for r in main))
        drives = list(dict.fromkeys(r["drive"] for r in main))
        for dr in drifts:
            for dv in drives:
                rs = [r for r in main if r["drift"] == dr and r["drive"] == dv]
                if not rs:
                    continue
                m = lambda k: float(np.nanmean([x[k] for x in rs if k in x])) if any(k in x for x in rs) else float("nan")  # noqa: E731
                fmt = lambda v, d=2: f"{v:.{d}f}" if np.isfinite(v) else "—"  # noqa: E731
                lines.append(f"| {dr} | {dv} | {fmt(m('hits_per_min'))} | {fmt(m('acq_s'))} | "
                             f"{fmt(m('path_efficiency'))} | {fmt(m('cursor_max_r_mm'), 0)} | "
                             f"{fmt(m('refit_label_r2'), 3)} | {fmt(m('sensor_auroc'), 3)} | "
                             f"{fmt(m('delta_norm'))} | {fmt(m('ds_norm'))} | {fmt(m('tr_p'), 3)} | {fmt(m('dom'), 3)} |")
        lines.append("")
    if eff:
        lines += ["## Efference Copy (WM ileri tahmin fp-bps)", "",
                  f"- girdisiz: {np.mean([e['no_efference'] for e in eff]):.4f} | "
                  f"efference: {np.mean([e['efference'] for e in eff]):.4f} | "
                  f"kazanç: {np.mean([e['gain_bps'] for e in eff]):+.4f} bps", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--primates", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--backbone-tag", default="v8")
    p.add_argument("--brain-calib", default="", help="v2_v9_sim_calibrate.py'nin ürettiği sim_best_brain_<primat>.json")
    p.add_argument("--kf-calib", default="", help="v2_v9_kf_diagnose.py'nin ürettiği kf_best_<primat>.json")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = apply_overrides(load_config(a.config), a.set)
    brain_override: dict[str, Any] | None = None
    if a.brain_calib and Path(a.brain_calib).exists():
        bc_json = json.loads(Path(a.brain_calib).read_text(encoding="utf-8"))
        brain_override = dict(bc_json.get("brain", bc_json))
        print(f"[kalibre beyin] {a.brain_calib} → {brain_override}", flush=True)
    if a.kf_calib and Path(a.kf_calib).exists():
        kf_json = json.loads(Path(a.kf_calib).read_text(encoding="utf-8"))
        for k_ov, v_ov in dict(kf_json.get("params", {})).items():
            if k_ov.startswith("cons."):
                cfg["v9"]["cons"][k_ov.split(".", 1)[1]] = v_ov
            else:
                cfg["v9"]["readout"][k_ov] = v_ov
        print(f"[kalibre KF] {a.kf_calib} → {kf_json.get('variant')}: {kf_json.get('params')}", flush=True)
    cfg["experiment"]["name"] = f"{cfg['experiment']['name']}_f7_{a.backbone_tag}"
    device = resolve_device(cfg["experiment"]["device"])
    seeds = a.seeds if a.seeds is not None else cfg["experiment"]["tune_seeds"][:1]
    logger = RunLogger(cfg, seeds, a.config)
    v9, dt = cfg["v9"], cfg["time"]["dt_ms"]
    sc = v9["sim"]
    rows: list[dict[str, Any]] = []
    for primate in a.primates or list(cfg["primates"]):
        ss = Sessions(cfg, primate, device)
        s0 = ss.session(ss.roles.day0)
        C, D = s0.D_in, s0.y.shape[1]
        k6_runs = []
        for seed in seeds:
            m, _ = load_model(cfg, [Path(x) for x in a.runs], v9["ckpt_stage"], primate, seed, C, D, device)
            if m is None:
                continue
            refs = get_refs(cfg, m, ss, seed, a.backbone_tag)
            pr0 = ss.prep(ss.roles.day0)
            tr, va = s0.split("train"), s0.split("val")
            brain = fit_brain_from_cfg(refs.wm, pr0.z[tr], pr0.counts[tr], pr0.y[tr], refs.sensor.J, cfg,
                                       override=brain_override)
            conds = _sim_conds(cfg, list(sc["conds"]), primate)
            names = [c.name for c in conds]
            mon_name = next((n_ for n_ in ("SimD9", "D9") if n_ in names), names[-1])
            ss_ = int(sc["seeds"][0]) + 1000 * seed
            ic = v9["inject"]
            drifts = {"none": None,
                      "gain_walk": gain_walk_fn(C, float(ic["gain_walk"]["sigma_per_s"]), dt, ss_),
                      "rate_drop": rate_drop_fn(C, float(ic["rate_drop"]["factor"]))}
            # 1. ana koşular
            for vis in sc["visual_delay_ms"]:
                sp = SimSpec.make(cfg, vis_ms=float(vis))
                for user in sc["users"]:
                    neg_a = None
                    for dr in sc["drift"]:
                        for drive in sc["drives"]:
                            if drive not in names:
                                continue
                            di = names.index(drive)
                            out = simulate(m, refs, brain, cfg, primate, conds, user, sp, ss_, pr0.y_mu, pr0.y_sd,
                                           drive=di, drift=dr, drift_fn=drifts[dr])
                            I = out["intent"]
                            ex = out.get("extra", {})
                            stb = out.get("stability", {})
                            row = {"primate": primate, "seed": seed, "user": user, "vis_ms": float(vis), "drift": dr,
                                   "drive": drive, "hits_per_min": out["hits_per_min"], "acq_s": out["acq_s"],
                                   "path_efficiency": float(stb.get("path_efficiency", float("nan"))),
                                   "overshoot_rate": float(stb.get("overshoot_rate", float("nan"))),
                                   "cursor_max_r_mm": float(stb.get("cursor_max_r_mm", float("nan"))),
                                   "delta_norm": float(ex["delta_norm"][di]) if "delta_norm" in ex else 0.0,
                                   "ds_norm": float(ex["ds_norm"][di]) if "ds_norm" in ex else 0.0,
                                   "tr_p": float(ex["tr_p"][di]) if "tr_p" in ex else 0.0,
                                   "dom": float(ex["dom"][di]) if "dom" in ex else 1.0,
                                   **{f"r2_{n}": r2_neurobench(out["pred"][:, e], I) for e, n in enumerate(names)}}
                            spd = out["pred"][:, 0].norm(dim=1, keepdim=True)
                            dd = refit_direction(out["cursor"], out["target"], float(cfg["refit"]["damp_radius_mm"]),
                                                 float(cfg["refit"]["on_target_mm"]), float(cfg["refit"]["eps"]))
                            row["refit_label_r2"] = r2_neurobench(spd * dd, I)
                            if mon_name in names:
                                a_ton = out["sig"][:, names.index(mon_name), 0]
                                if dr == "none":
                                    neg_a = a_ton
                                elif neg_a is not None:
                                    k0 = out["onset"] // v9["chunk_steps"]
                                    sc_ = torch.cat([neg_a, a_ton[k0:]]).numpy()
                                    lab = np.concatenate([np.zeros(len(neg_a)), np.ones(len(a_ton) - k0)])
                                    row["sensor_auroc"] = auroc(sc_, lab)
                            rows.append(row)
                            logger.log(len(rows), **row)
                            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
                            if user == sc["curve_user"] and dr == "none" and drive == sc["drives"][0] \
                                    and vis == sc["visual_delay_ms"][0]:
                                ev = efference_value(out["counts"], out["z"], out["cursor"], out["target"],
                                                     WMSpec.from_config(cfg), sp.tau_v)
                                rows.append({"primate": primate, "seed": seed, "kind": "efference", **ev})
                    logger.save_json("results.json", rows)
            # 2. K6 eğrileri
            sp = SimSpec.make(cfg, seconds=float(sc["curve_seconds"]))
            A0 = conds_for(cfg, ["A"], primate)
            gcurve = [simulate(m, refs, brain, cfg, primate, A0, sc["curve_user"], sp, ss_, pr0.y_mu, pr0.y_sd,
                               gain=float(gn))["hits_per_min"] for gn in sc["gain_curve"]]
            scurve = [simulate(m, refs, brain, cfg, primate, A0, sc["curve_user"], sp, ss_, pr0.y_mu, pr0.y_sd,
                               smooth_ms=float(tm))["hits_per_min"] for tm in sc["smooth_curve_ms"]]
            spo = SimSpec.make(cfg, seconds=float(sc["offline_seconds"]))
            yseq = pr0.y[va][: int(float(sc["offline_seconds"]) * 1000.0 / dt)]
            off = []
            for tm in sc["smooth_curve_ms"]:
                o = simulate(m, refs, brain, cfg, primate, A0, sc["curve_user"], spo, ss_, pr0.y_mu, pr0.y_sd,
                             intent_seq=yseq)
                pr_ = o["pred"][:, 0]
                if float(tm) > 0:
                    al = float(np.exp(-dt / float(tm)))
                    sm = torch.zeros_like(pr_)
                    acc = torch.zeros(pr_.shape[1])
                    for t in range(pr_.shape[0]):
                        acc = al * acc + (1 - al) * pr_[t]
                        sm[t] = acc
                    pr_ = sm
                off.append(r2_neurobench(pr_, o["intent"]))
            k6_runs.append({"gain": gcurve, "smooth": scurve, "offline_smooth_r2": off})
            rows.append({"primate": primate, "seed": seed, "kind": "curves", "gain_curve": gcurve, "smooth_curve": scurve,
                         "offline_smooth_r2": off})
            logger.save_json("results.json", rows)
            del m
        if k6_runs:
            g = np.mean([r["gain"] for r in k6_runs], 0)
            s_ = np.mean([r["smooth"] for r in k6_runs], 0)
            o = np.mean([r["offline_smooth_r2"] for r in k6_runs], 0)
            interior = lambda v: 0 < int(np.argmax(v)) < len(v) - 1           # noqa: E731
            rev = int(np.argmax(o)) != int(np.argmax(s_))
            passed = bool(interior(g) and (interior(s_) or rev))
            write_gate(cfg, "K6" if a.backbone_tag == "v8" else f"K6_{a.backbone_tag}", primate, passed,
                       {"gain_curve": g.tolist(), "smooth_curve": s_.tolist(),
                        "offline_smooth_r2": o.tolist(), "gain_interior": interior(g),
                        "smooth_interior": interior(s_), "offline_online_reversal": rev,
                        "fallback": None if passed else "yalnız açık döngü raporu"})
        md = _sim_table_md(rows, primate)
        (logger.dir / f"sim_table_{primate}.md").write_text(md + "\n", encoding="utf-8")
        print("\n" + md)
    logger.save_json("results.json", rows)
    print(f"koşu klasörü: {logger.dir}")


if __name__ == "__main__":
    main()
