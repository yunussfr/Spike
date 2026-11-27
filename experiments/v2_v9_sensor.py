"""F3 (Faz V9, §12.24): sensör kalibrasyonu (bir-günü-referans eşlemesi), K3 kapısı ve a*_m tahmini.

Test oturumlarına dokunulmaz. Veri kümeleri:
  negatif (durum 0)  Day-0 referansıyla Day-0'ın ayrılmış dilimi (train son %20) ve val; her ÖN günü kendi referansıyla
                     (reref_sensor) kendi son %20'si
  pozitif (durum 1)  günler arası çiftler (referans r, gün d ≠ r; d'nin başından, en çok calib_max_s), en çok max_pairs
                     çift; Day-0 val'e enjeksiyonlar (inject_pos, bozulmadan sonraki kararlar)
  karar ilgisi       AYAR oturumlarında kayan pencere Δ = R²_R5 − R²_A; A_ton (HMM) ve S-BOC(ar1) a'sının AUROC'u
Her S-HMM varyantı için ortak kovaryanslı emisyon uydurulur; τ: yanlış alarm olasılığı (10 dk pencerede ≥ 1 alarm,
blok bootstrap) fa_target'ı geçmeyen en büyük ızgara değeri. a*_m = C_m/(G_m + C_m): g1 (G1 − G0), g2 (G2 − G1) AYAR
Day-k kazancı ve Day-0 val bedeliyle; anchor / cons config'te kalır. Çıktı: v9_refs/sensor_<primat>_<etiket>_seed<s>.pt
ve gates/K3_<primat>.json. K3 kalırsa geri dönüş: kapısız (G0 hep açık, sensör yalnız izler, BF yok).

    uv run python experiments/v2_v9_sensor.py --config configs/v2_v9.yaml --runs <M koşuları> --primates indy
"""

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v9_common import (Sessions, conds_for, get_refs, load_model, ms, refs_dir, rolling_r2,  # noqa: E402
                                   run_pass, write_gate)
from src.utils.config import apply_overrides, load_config, resolve_device  # noqa: E402
from src.utils.logging import RunLogger  # noqa: E402
from src.v2.data import check_v9_sources  # noqa: E402
from src.v2.inject import inject  # noqa: E402
from src.v2.refs_v9 import reref_sensor  # noqa: E402
from src.v2.sensor_v9 import FEATURES, SensorSpec, bayes_threshold, fit_hmm, hmm_replay  # noqa: E402
from src.v2.stats import average_ranks  # noqa: E402


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label > 0], score[label <= 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = average_ranks(allv)                                              # eşitliklerde ortalama sıra
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fa_prob(seqs: list[torch.Tensor], alarm: float, win: int, boot: int, g: np.random.Generator) -> float:
    """Negatif dizilerde `win` kararlık pencerede ≥ 1 alarm olasılığı (pencere başlangıçları bootstrap)."""
    hits = []
    for _ in range(boot):
        s = seqs[g.integers(len(seqs))]
        n = len(s)
        w = min(win, n)
        st = g.integers(0, max(1, n - w + 1))
        hits.append(bool((s[st: st + w] > alarm).any()))
    return float(np.mean(hits)) if hits else float("nan")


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
    cfg["experiment"]["name"] = f"{cfg['experiment']['name']}_f3_{a.backbone_tag}"
    device = resolve_device(cfg["experiment"]["device"])
    seeds = a.seeds if a.seeds is not None else cfg["experiment"]["tune_seeds"]
    logger = RunLogger(cfg, seeds, a.config)
    v9, dt = cfg["v9"], cfg["time"]["dt_ms"]
    sc = v9["sensor"]
    variants = list(sc["variants"])
    dec_s = v9["chunk_steps"] * dt / 1000.0
    alarm = float(sc["alarm"])
    win = int(round(float(sc["fa_window_s"]) / dec_s))
    maxs = ms(cfg, 1000.0 * float(sc["calib_max_s"]))
    rng = np.random.default_rng(0)
    summary: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for primate in a.primates or list(cfg["primates"]):
        ss = Sessions(cfg, primate, device)
        r = ss.roles
        s0 = ss.session(r.day0)
        C, D = s0.D_in, s0.y.shape[1]
        sp = SensorSpec.from_config(cfg, primate, 1)
        for seed in seeds:
            m, _ = load_model(cfg, [Path(x) for x in a.runs], v9["ckpt_stage"], primate, seed, C, D, device)
            if m is None:
                continue
            refs = get_refs(cfg, m, ss, seed, a.backbone_tag)
            A = conds_for(cfg, ["A"], primate)
            days = [r.day0] + list(r.pre)
            for n in days:
                check_v9_sources(cfg, primate, n, "ref")
            prs = {n: ss.prep(n) for n in days}
            refd = {r.day0: refs}
            for n in r.pre:
                refd[n] = reref_sensor(refs, m, cfg, prs[n])

            def feats(rf: Any, pr: Any, start: int, stop: int, onset: int | None = None) -> torch.Tensor:
                res, _ = run_pass(cfg, m, ss, rf, pr, A, slice(start, stop),
                                  {"primate": primate, "seed": seed, "session": pr.session.name, "pass": "f3"},
                                  sensors=variants)
                act = res.dec["act"] > 0
                fv = res.dec["featv"]                                         # [n, V, F]
                if onset is not None:
                    k0 = int(np.ceil((onset - start) * dt / 1000.0 / dec_s))
                    act[:k0] = False
                return fv[act].cpu()

            neg_seqs: list[torch.Tensor] = []
            for n in days:                                                   # gün içi negatifler (kendi referansı)
                s = prs[n].session
                tr = s.split("train")
                n80 = tr.start + int(round(float(sc["ref_frac"]) * (tr.stop - tr.start)))
                neg_seqs.append(feats(refd[n], prs[n], n80, tr.stop))
            va = s0.split("val")
            neg_seqs.append(feats(refs, prs[r.day0], va.start, va.stop))
            pairs = [(r.day0, d) for d in days if d != r.day0] + [
                (ref_d, d) for ref_d, d in itertools.permutations(r.pre, 2) if abs(ss.gap(ref_d) - ss.gap(d)) >= 7
            ]
            pairs = pairs[: int(sc["max_pairs"])]
            pos_seqs: list[torch.Tensor] = []
            for ref_d, d in pairs:                                           # günler arası pozitifler
                tr = prs[d].session.split("train")
                pos_seqs.append(feats(refd[ref_d], prs[d], tr.start, min(tr.stop, tr.start + maxs)))
            onset = va.start + int(float(v9["inject"]["onset_frac"]) * (va.stop - va.start))
            for scn in sc["inject_pos"]:                                     # enjeksiyon pozitifleri (Day-0 val)
                check_v9_sources(cfg, primate, r.day0, "inject", "val")
                s_inj, _ = inject(s0, scn, onset, va.stop, seed, v9, dt)
                pos_seqs.append(feats(refs, ss.prep(r.day0, s_inj), va.start, va.stop, onset))
            hmm, cal = {}, {}
            for vi, vn in enumerate(variants):
                neg = torch.cat([s_[:, vi] for s_ in neg_seqs])
                pos = torch.cat([s_[:, vi] for s_ in pos_seqs])
                fidx = [FEATURES.index(f) for f in sc["variants"][vn]["features"]]
                best_t, rows_t = None, []
                for t in sorted(float(x) for x in sc["hmm"]["temper_grid"]):
                    hp = fit_hmm(neg, pos, v9, t)
                    fa = fa_prob([hmm_replay(s_[:, vi], hp, fidx, sp) for s_ in neg_seqs if len(s_)], alarm, win,
                                 int(sc["boot"]), rng)
                    rows_t.append((t, fa))
                    if fa <= float(sc["fa_target"]):
                        best_t = t
                t_sel = best_t if best_t is not None else min(float(x) for x in sc["hmm"]["temper_grid"])
                hp = fit_hmm(neg, pos, v9, t_sel)
                lat = []
                for s_ in pos_seqs[: len(pairs)]:
                    a_ = hmm_replay(s_[:, vi], hp, fidx, sp)
                    idx = torch.nonzero(a_ > alarm).flatten()
                    lat.append(float(idx[0]) * dec_s if len(idx) else float("inf"))
                hmm[vn] = hp
                cal[vn] = {"temper": t_sel, "fa_grid": rows_t, "fa_ok": best_t is not None,
                           "latency_median_s": float(np.median(lat)) if lat else float("nan"),
                           "latency_p90_s": float(np.percentile(lat, 90)) if lat else float("nan"),
                           "n_neg": int(neg.shape[0]), "n_pos": int(pos.shape[0])}
            refs.hmm = {k: v.to(device) for k, v in hmm.items()}
            # karar ilgisi ve a*_m (AYAR + Day-0 val; pencereler oturumlar boyunca birleştirilir)
            codes = ["A", "R5", "G0", "G1", "G2"]
            conds = conds_for(cfg, codes, primate)
            au_h, au_b, gains, costs = [], [], {"g1": [], "g2": []}, {"g1": [], "g2": []}
            pool_h, pool_b, pool_lab = [], [], []
            for n in [r.day0] + list(r.tune):
                pr = prs[r.day0] if n == r.day0 else ss.prep(n)
                sl = pr.session.split("val")
                res, rr = run_pass(cfg, m, ss, refs, pr, conds, sl, {"primate": primate, "seed": seed, "session": n,
                                                                     "day": 0 if n == r.day0 else 1, "pass": "f3_relevance"},
                                   sensors=["hmm", "boc_ar1"])
                rows += rr
                r2 = {x["cond"]: x["r2"] for x in rr}
                y = (pr.y[sl] * pr.y_sd + pr.y_mu).cpu()
                wv = ms(cfg, 1000.0 * float(sc["roll_window_s"]))
                stp = v9["chunk_steps"]
                pa = (res.pred[0] * pr.y_sd + pr.y_mu).cpu()
                p5 = (res.pred[1] * pr.y_sd + pr.y_mu).cpu()
                pg0 = (res.pred[2] * pr.y_sd + pr.y_mu).cpu()
                st, rA = rolling_r2(pa, y, wv, stp)
                _, r5 = rolling_r2(p5, y, wv, stp)
                _, rg0 = rolling_r2(pg0, y, wv, stp)
                lab = np.zeros_like(rA) if n == r.day0 else (np.maximum(r5, rg0) - rA > 0).astype(float)
                burn_dec = int(round((sl.start - max(0, sl.start - ms(cfg, v9["burnin_ms"]))) / stp))
                sens = res.dec["sens"].cpu()                                 # [n_karar, V, 4]
                idx = np.minimum(burn_dec + (st + wv) // stp, sens.shape[0] - 1)
                sh = sens[idx, 0, 0].numpy()
                sb = sens[idx, 1, 0].numpy()
                pool_h.append(sh)
                pool_b.append(sb)
                pool_lab.append(lab)
                if n == r.day0:
                    costs["g1"].append(r2["G0"] - r2["G1"])
                    costs["g2"].append(r2["G1"] - r2["G2"])
                    continue
                gains["g1"].append(r2["G1"] - r2["G0"])
                gains["g2"].append(r2["G2"] - r2["G1"])
                au_h.append(auroc(sh, lab))
                au_b.append(auroc(sb, lab))
                del pr
            if pool_lab:
                all_lab = np.concatenate(pool_lab)
                if (all_lab > 0).any() and (all_lab <= 0).any():
                    au_h = [auroc(np.concatenate(pool_h), all_lab)]
                    au_b = [auroc(np.concatenate(pool_b), all_lab)]
            a_star = dict(refs.a_star)
            for k in ("g1", "g2"):
                a_star[k] = bayes_threshold(float(np.mean(gains[k])) if gains[k] else 0.0,
                                            float(np.mean(costs[k])) if costs[k] else 0.0)
            refs.a_star = a_star
            main_cal = cal["hmm"]
            det = {"seed": seed, "calibration": cal, "auroc_hmm": float(np.nanmean(au_h)) if au_h else float("nan"),
                   "auroc_energy": float(np.nanmean(au_b)) if au_b else float("nan"), "a_star": a_star,
                   "gains": {k: float(np.mean(v)) if v else None for k, v in gains.items()},
                   "costs": {k: float(np.mean(v)) if v else None for k, v in costs.items()}, "pairs": pairs}
            summary.setdefault(primate, []).append(det)
            torch.save({"hmm": {k: {f: (getattr(v, f).cpu() if torch.is_tensor(getattr(v, f)) else getattr(v, f))
                                    for f in ("mu0", "mu1", "cov", "temper", "source")} for k, v in hmm.items()},
                        "a_star": a_star, "calibration": cal},
                       refs_dir(cfg) / f"sensor_{primate}_{a.backbone_tag}_seed{seed}.pt")
            del m, prs, refd
            logger.save_json("f3.json", summary)
            logger.save_json("results.json", rows)
        dets = summary.get(primate, [])
        if dets:
            mc = [d_["calibration"]["hmm"] for d_ in dets]
            passed = (all(c_["fa_ok"] for c_ in mc)
                      and float(np.median([c_["latency_median_s"] for c_ in mc])) <= float(sc["latency_median_s"])
                      and float(np.median([c_["latency_p90_s"] for c_ in mc])) <= float(sc["latency_p90_s"])
                      and float(np.nanmean([d_["auroc_hmm"] for d_ in dets]))
                      >= float(np.nanmean([d_["auroc_energy"] for d_ in dets])) + float(sc["auroc_margin"])
                      and min(c_["temper"] for c_ in mc) >= float(sc["temper_min"]))
            write_gate(cfg, "K3" if a.backbone_tag == "v8" else f"K3_{a.backbone_tag}", primate, bool(passed), {
                "latency_median_s": float(np.median([c_["latency_median_s"] for c_ in mc])),
                "latency_p90_s": float(np.median([c_["latency_p90_s"] for c_ in mc])),
                "auroc_hmm": float(np.nanmean([d_["auroc_hmm"] for d_ in dets])),
                "auroc_energy": float(np.nanmean([d_["auroc_energy"] for d_ in dets])),
                "temper": [c_["temper"] for c_ in mc], "fa_ok": [c_["fa_ok"] for c_ in mc],
                "fallback": None if passed else "kapısız (G0 hep açık, sensör yalnız izler, BF yok)"})
    print(f"koşu klasörü: {logger.dir}")


if __name__ == "__main__":
    main()
