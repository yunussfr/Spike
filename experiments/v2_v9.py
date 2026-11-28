"""Faz V9 ana sürücüsü: F4 (okuma), F5 (entegrasyon, AYAR), F6 (TEST / EK) — ARCHITECTURE.md §12.25, §12.27.

  --phase f4  AYAR, gecikmeli gerçek etiket: A, NLMS×m ve NLMSdc×m (m ∈ v9.readout.eta_mults), SB; ayrıca her
              k ∈ v9.readout.k_grid için ayrı geçişte KF-k. → K4 (gates/K4_<primat>.json)
  --phase f5  AYAR: v9.passes (input, sensor, main, cons) + eşlenmiş ikinci geçiş (P9 / C9 ve P9L / C9L);
              senaryolar crossday (Day-0 val = Day-0 maliyeti, AYAR Day-k) ve electrode. → K5 + ön kayıt dosyası
  --phase f6  TEST (--protocol test) ya da EK (--protocol ext), rapor seed'leri; yalnız ön kayıtlı config
              (configs/v2_v9_prereg.yaml) ile, main + eşlenmiş geçiş. Tek sefer.
P9: D9'un karar başına regülatör dizilerinin (A_ton, Ω, π0, π̃0) seed içinde TÜM Day-k oturumları üzerindeki ortalaması
(günler arası eşleme; oturum başına eşleme günün bilgisini sızdırır, KR-047). C9: aynı oturumun D9 dizisi karıştırılmış.
Kapı geri dönüşleri `v9.fallback: auto` ile koşullara uygulanır (stream_spec_v9.apply_fallbacks).

    uv run python experiments/v2_v9.py --config configs/v2_v9.yaml --runs <M koşuları> --phase f5 --protocol tune
"""

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_v6 import drop_channels, recovery  # noqa: E402
from experiments.v9_common import Sessions, conds_for, get_refs, load_model, ms, run_pass, write_gate  # noqa: E402
from src.utils.config import apply_overrides, load_config, resolve_device  # noqa: E402
from src.utils.logging import RunLogger  # noqa: E402
from src.v2.data import crossday_sessions  # noqa: E402
from src.v2.metrics import r2_neurobench  # noqa: E402
from src.v2.stream_spec_v9 import matched, parse_cond  # noqa: E402


def f4_passes(cfg: dict[str, Any]) -> list[tuple[str, list[str], dict[str, Any]]]:
    rc = cfg["v9"]["readout"]
    mults = [int(m) if float(m).is_integer() else m for m in rc["eta_mults"]]
    base = ["A"] + [f"NLMS×{m}" for m in mults] + [f"NLMSdc×{m}" for m in mults] + ["SB"]
    out = [("readout", base, {})]
    for k in rc["k_grid"]:
        out.append((f"kf{k}", ["A", f"KF-{k}"], {"v9.readout.k": int(k)}))
    return out


def main_passes(cfg: dict[str, Any], names: list[str] | None) -> list[tuple[str, list[str], dict[str, Any]]]:
    ps = cfg["v9"]["passes"]
    if names is not None:
        return [(n, list(ps[n]), {}) for n in names]
    # F5 optimizasyonu: aynı sensör ayarını paylaşan main + input + cons tekrarsız tek GPU geçişinde birleşir
    merged = list(dict.fromkeys(list(ps["main"]) + list(ps["input"]) + list(ps["cons"])))
    out = [("main", merged, {})]
    for n in ps:
        if n not in ("main", "input", "cons"):
            out.append((n, list(ps[n]), {}))
    return out


def day_k_mean(rows: list[dict[str, Any]], cond: str, primate: str) -> float:
    v = [r["r2"] for r in rows if r["cond"] == cond and r["primate"] == primate and r["scenario"] == "crossday"
         and r["day"] > 0]
    return float(np.mean(v)) if v else float("nan")


def session_means(rows: list[dict[str, Any]], cond: str, primate: str) -> dict[str, float]:
    by: dict[str, list[float]] = {}
    for r in rows:
        if r["cond"] == cond and r["primate"] == primate and r["scenario"] == "crossday" and r["day"] > 0:
            by.setdefault(r["session"], []).append(r["r2"])
    return {k: float(np.mean(v)) for k, v in by.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--phase", choices=["f4", "f5", "f6"], required=True)
    p.add_argument("--protocol", choices=["tune", "test", "ext"], default="tune")
    p.add_argument("--split", choices=["val", "test"], default=None)
    p.add_argument("--backbone-tag", default="v8")
    p.add_argument("--ckpt-stage", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--primates", nargs="*", default=None)
    p.add_argument("--passes", nargs="*", default=None, help="f5/f6: v9.passes alt kümesi")
    p.add_argument("--scenarios", nargs="*", default=["crossday", "electrode"])
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = apply_overrides(load_config(a.config), a.set)
    if a.phase == "f6" and a.protocol == "tune":
        raise SystemExit("F6 yalnız --protocol test | ext")
    if a.phase in ("f4", "f5") and a.protocol != "tune":
        raise SystemExit("F4 / F5 yalnız AYAR oturumlarında (--protocol tune); test oturumlarında ayar yok (KV8)")
    if a.phase == "f6" and "prereg" not in Path(a.config).name:
        raise SystemExit("F6 yalnız ön kayıtlı config ile (configs/v2_v9_prereg.yaml)")
    split = a.split or ("val" if a.protocol == "tune" else "test")
    seeds = a.seeds if a.seeds is not None else cfg["experiment"]["tune_seeds" if a.protocol == "tune" else "seeds"]
    stage = a.ckpt_stage or cfg["v9"]["ckpt_stage"]
    cfg["experiment"]["name"] = f"{cfg['experiment']['name']}_{a.phase}_{a.protocol}_{split}_{a.backbone_tag}"
    device = resolve_device(cfg["experiment"]["device"])
    runs = [Path(r) for r in a.runs]
    logger = RunLogger(cfg, seeds, a.config)
    logger.save_json("inputs.json", {"runs": [str(r) for r in runs], "phase": a.phase, "protocol": a.protocol,
                                     "split": split, "backbone_tag": a.backbone_tag, "stage": stage,
                                     "scenarios": a.scenarios})
    v6 = cfg["v6"]
    el, rc = v6["electrode"], v6["recovery"]
    dt = cfg["time"]["dt_ms"]
    w_rec, s_rec = ms(cfg, 1000.0 * rc["window_s"]), ms(cfg, 1000.0 * rc["step_s"])
    passes = f4_passes(cfg) if a.phase == "f4" else main_passes(cfg, a.passes if a.phase == "f5" else (a.passes or ["main"]))
    rows: list[dict[str, Any]] = []
    refs_log = []
    for primate in a.primates or list(cfg["primates"]):
        ss = Sessions(cfg, primate, device)
        day0, dayk = crossday_sessions(cfg, primate, protocol=a.protocol)
        names = [day0] + dayk
        s0 = ss.session(day0)
        C, D = s0.D_in, s0.y.shape[1]
        for seed in seeds:
            m, ck = load_model(cfg, runs, stage, primate, seed, C, D, device)
            if m is None:
                print(f"[atla] checkpoint yok: {stage}_{primate}_seed{seed}.pt", flush=True)
                continue
            refs = get_refs(cfg, m, ss, seed, a.backbone_tag)
            refs_log.append({"primate": primate, "seed": seed, "ckpt": ck, **{k: v for k, v in refs.meta.items()
                                                                              if not isinstance(v, (list, dict))}})
            logger.save_json("refs.json", refs_log)
            d9_sig: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}
            jobs = []                                                        # (pr, sl, meta) — ikinci geçiş için
            for di, n in enumerate(names):
                base = {"phase": a.phase, "protocol": a.protocol, "primate": primate, "seed": seed,
                        "backbone": a.backbone_tag, "session": n, "day": di, "gap_days": ss.gap(n), "split": split}
                scen = []
                if "crossday" in a.scenarios:
                    scen.append(("crossday", None))
                if "electrode" in a.scenarios and di > 0:
                    scen.append(("electrode", None))
                for sc, _ in scen:
                    s = ss.session(n)
                    sl = s.split(split)
                    t_drop, chans = None, None
                    if sc == "electrode":
                        at = sl.start + int(el["at_frac"] * (sl.stop - sl.start))
                        s, chans = drop_channels(s, at, el["n_channels"], 1000 * seed + di)
                        t_drop = at - sl.start
                    pr = ss.prep(n, s)
                    it = ss.intent(pr)
                    for pname, codes, over in passes:
                        if sc == "electrode" and pname != "main":
                            continue                                         # elektrot kaybı yalnız ana geçişte
                        if sc == "electrode" and a.phase == "f5" and a.passes is None:
                            codes = list(cfg["v9"]["passes"]["main"])
                        cfg_p = apply_overrides(copy.deepcopy(cfg), [f"{k}={v}" for k, v in over.items()]) if over else cfg
                        conds = conds_for(cfg_p, codes, primate)
                        meta = {**base, "scenario": sc, "pass": pname}
                        res, rr = run_pass(cfg_p, m, ss, refs, pr, conds, sl, meta, it)
                        if t_drop is not None:
                            y = (pr.y[sl] * pr.y_sd + pr.y_mu).cpu()
                            for e, r in enumerate(rr):
                                pred = (res.pred[e] * pr.y_sd + pr.y_mu).cpu()
                                rec_s, cens, ref_r2, _, _ = recovery(pred, y, t_drop, w_rec, s_rec, rc["tol"], dt)
                                r.update(r2_pre=r2_neurobench(pred[:t_drop], y[:t_drop]),
                                         r2_post=r2_neurobench(pred[t_drop:], y[t_drop:]), rec_s=rec_s,
                                         rec_censored=cens, channels=json.dumps(chans))
                        for e, c in enumerate(conds):
                            if c.name in ("D9", "D9L"):
                                d9_sig[(c.name, f"{sc}:{n}")] = (res.dec["sig"][e].cpu(), res.dec["act"].cpu())
                        rows += rr
                        for r in rr:
                            logger.log(len(rows), **{k: v for k, v in r.items() if not isinstance(v, (list, dict))})
                        del res
                    if a.phase != "f4":
                        jobs.append((n, sc, sl, t_drop, chans, it, base))
                    del pr
                logger.save_json("results.json", rows)
            # ikinci geçiş: P9 (günler arası eşlenmiş sabit) ve C9 (karıştırılmış dizi)
            if a.phase != "f4" and d9_sig:
                g = torch.Generator().manual_seed(int(seed))
                for src, (pn, cn) in (("D9", ("P9", "C9")), ("D9L", ("P9L", "C9L"))):
                    seqs = [(k[1], v) for k, v in d9_sig.items() if k[0] == src and k[1].startswith("crossday:")
                            and not k[1].endswith(day0)]
                    if not seqs:
                        continue
                    allv = torch.cat([sg[act > 0] for _, (sg, act) in seqs])
                    const = allv.mean(0) if allv.numel() else torch.zeros(4)
                    base_c = conds_for(cfg, [src], primate)[-1]
                    for (n, sc, sl, t_drop, chans, it, base) in jobs:
                        key = (src, f"{sc}:{n}")
                        if key not in d9_sig:
                            continue
                        sg, act = d9_sig[key]
                        sc_seq = sg.clone()
                        idx = torch.nonzero(act > 0).flatten()
                        if len(idx) > 1:
                            sc_seq[idx] = sg[idx[torch.randperm(len(idx), generator=g)]]
                        s = ss.session(n)
                        if sc == "electrode":
                            s, _ = drop_channels(s, sl.start + t_drop, el["n_channels"], 1000 * seed + names.index(n))
                        pr = ss.prep(n, s)
                        conds = conds_for(cfg, ["A"], primate) + [matched(base_c, pn, const=const),
                                                                   matched(base_c, cn, seq=sc_seq)]
                        _, rr = run_pass(cfg, m, ss, refs, pr, conds, sl, {**base, "scenario": sc, "pass": "matched"}, it)
                        rows += [r for r in rr if r["cond"] != "A"]
                        del pr
                logger.save_json("results.json", rows)
            del m
            torch.cuda.empty_cache() if device.type == "cuda" else None
        # kapılar
        eps = float(cfg["v9"]["gates"]["eps_eq"])
        if a.phase == "f4":
            km = int(cfg["v9"]["gates"]["k4_eta_mult"])
            mults = [m_ for m_ in cfg["v9"]["readout"]["eta_mults"]]
            dc = {m_: day_k_mean(rows, f"NLMSdc×{int(m_)}", primate) for m_ in mults}
            st = {m_: day_k_mean(rows, f"NLMS×{int(m_)}", primate) for m_ in mults}
            kf = {k: day_k_mean(rows, f"KF-{k}", primate) for k in cfg["v9"]["readout"]["k_grid"]}
            stable = all(np.isfinite(dc[m_]) and dc[m_] > float(cfg["v9"]["gates"]["diverge_r2"]) for m_ in mults if m_ <= km)
            best_dc, best_st = np.nanmax(list(dc.values())), np.nanmax(list(st.values()))
            kf_def = kf.get(int(cfg["v9"]["readout"]["k"]), float("nan"))
            passed = bool(stable and best_dc >= best_st - eps and kf_def >= best_dc - eps)
            write_gate(cfg, "K4" if a.backbone_tag == "v8" else f"K4_{a.backbone_tag}", primate, passed,
                       {"nlms_dc": dc, "nlms_stale": st, "kf": kf, "stable_to": km,
                        "best_dc": best_dc, "best_stale": best_st, "kf_default": kf_def,
                        "fallback": None if passed else "NLMS-dc"})
        elif a.phase == "f5":
            d9, r5, p9, c9 = (day_k_mean(rows, c, primate) for c in ("D9", "R5", "P9", "C9"))
            sd9, sr5 = session_means(rows, "D9", primate), session_means(rows, "R5", primate)
            cons = float(np.mean([sd9[k] > sr5.get(k, np.inf) for k in sd9])) if sd9 else float("nan")
            passed = bool(d9 >= r5 - eps and d9 > c9 and d9 > p9)
            write_gate(cfg, "K5" if a.backbone_tag == "v8" else f"K5_{a.backbone_tag}", primate, passed, {"D9": d9, "R5": r5, "P9": p9, "C9": c9, "D9_gt_R5_frac": cons,
                                                   "G0": day_k_mean(rows, "G0", primate), "G1": day_k_mean(rows, "G1", primate),
                                                   "D9L": day_k_mean(rows, "D9L", primate),
                                                   "G0L": day_k_mean(rows, "G0L", primate),
                                                   "R5L": day_k_mean(rows, "R5L", primate)})
    logger.save_json("results.json", rows)
    if a.phase == "f5":                                                      # ön kayıt: F6 yalnız bu dosyayla
        pre = copy.deepcopy(cfg)
        pre["experiment"]["name"] = "v2_v9_prereg"
        pre["v9"]["prereg"] = {"time": time.strftime("%Y-%m-%d %H:%M"), "from_run": str(logger.dir),
                               "backbone_tag": a.backbone_tag, "fallback": "auto"}
        text = yaml.safe_dump(pre, allow_unicode=True, sort_keys=False)
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        out = Path(cfg["v9"]["gates_dir"]) / ("v2_v9_prereg.yaml" if a.backbone_tag == "v8"
                                                else f"v2_v9_prereg_{a.backbone_tag}.yaml")
        out.write_text(f"# Faz V9 ön kaydı (F5 sonu). sha256 {h}\n" + text, encoding="utf-8")
        logger.save_json("prereg.json", {"path": str(out), "sha256": h})
        print(f"[ön kayıt] {out}  sha256 {h}")
    print(f"koşu klasörü: {logger.dir}")


if __name__ == "__main__":
    main()
