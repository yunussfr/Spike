"""Bölüm 2a (Faz V9 ek deney): uzun-ufuk / çok-rejimli BF konsolidasyon ve hmm_mean sensör stres testi.

F5'te K3 (43 s gecikme) nedeniyle regülatörler / BF kapalı kalmış ve 60–90 s'lik val dilimleri konsolidasyon için
çok kısa kalmıştı. Bu betik yalnız izinli veride (Day-0 val + AYAR; TEST/EK yasak, KV6) ve `hmm_mean` sensörle
(`fallback: none`, G1'siz temiz G0 + KF çekirdeği) üç uzun-ufuk / çok-rejimli senaryoyu sınar:
  1. false_calm   AYAR Day-k (en çok max_s = 300 s): ilk yarıda normal uyum, ikinci yarıda sensör zorla sakin
                  (A_ton = Ω = 0). Ölçüt: sakinlik sonrası R² tutma (`r2_post`, `drop = r2_pre − r2_post`).
  2. true_return  AYAR Day-k (150 s) → Day-0 val (150 s) tek sürekli akış: gerçek Day-0'a dönüşte R² (`r2_post`) ve
                  konsolide belleğin çözülmesi.
  3. abrupt_drop  Day-0 val üzerinde %25'te ani oran düşüşü (×0,44), %65'te yanlış sakinlik: fazik Ω + BF testi.

    uv run python experiments/v2_v9_bf_stress.py --config configs/v2_v9.yaml --runs <M koşuları> --primates indy
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v9_common import Sessions, get_refs, load_model, ms, write_gate  # noqa: E402
from src.data.primate import Session  # noqa: E402
from src.utils.config import apply_overrides, load_config, resolve_device  # noqa: E402
from src.utils.logging import RunLogger  # noqa: E402
from src.v2.data import check_roles, check_v9_sources, crossday_sessions  # noqa: E402
from src.v2.inject import inject  # noqa: E402
from src.v2.metrics import r2_neurobench  # noqa: E402
from src.v2.online_v9 import stream_v9  # noqa: E402
from src.v2.stream_spec_v9 import V9Cond, parse_cond  # noqa: E402


def _concat_sessions(name: str, s1: Session, sl1: slice, s2: Session, sl2: slice) -> tuple[Session, int, int]:
    """İki oturum dilimini tek sürekli akışta birleştirir. → (Session, geçiş_ofseti, toplam_uzunluk)"""
    x1, y1 = s1.x[sl1], s1.y[sl1]
    x2, y2 = s2.x[sl2], s2.y[sl2]
    x = torch.cat([x1, x2], dim=0)                                           # [L1+L2, C]
    y = torch.cat([y1, y2], dim=0)                                           # [L1+L2, D]
    n = x.shape[0]
    return Session(name, x, y, n, n), int(x1.shape[0]), n


def _make_conds(cfg: dict[str, Any], codes: list[str], false_calm: float) -> list[V9Cond]:
    out = [parse_cond(c, cfg) for c in codes]
    if out[0].name != "A":
        out = [parse_cond("A", cfg)] + out
    res = []
    for c in out:
        if false_calm >= 0.0 and c.regulators:
            c = replace(c, false_calm=false_calm)
        res.append(c)
    return res


def _eval_stream(model: Any, pr: Any, start: int, stop: int, conds: list[V9Cond], refs: Any, cfg: dict[str, Any],
                 primate: str, cuts: tuple[int, ...], meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Akışı koşar ve `cuts` sınırlarına göre (önce / sonra / orta) R² ve BF durumlarını döndürür."""
    res = stream_v9(model, pr, start, stop, conds, refs, cfg, primate)
    y = (pr.y[start:stop] * pr.y_sd + pr.y_mu).cpu()                         # [L, D]
    L = y.shape[0]
    rows = []
    for e, c in enumerate(conds):
        pred = (res.pred[e] * pr.y_sd + pr.y_mu).cpu()                       # [L, D]
        r: dict[str, Any] = {
            **meta,
            "cond": c.name,
            "r2": r2_neurobench(pred, y),
            "delta_norm": float(res.extra["delta_norm"][e]),
            "ds_norm": float(res.extra["ds_norm"][e]),
            "dom": float(res.extra["dom"][e]),
            "val": float(res.extra["val"][e]),
            "nis": float(res.extra["nis"][e]),
            "a_ton_mean": float(res.dec["sig"][e, :, 0].mean()),
            "omega_mean": float(res.dec["sig"][e, :, 1].mean()),
        }
        if len(cuts) == 1:
            k = max(1, min(L - 1, cuts[0]))
            r["r2_pre"] = r2_neurobench(pred[:k], y[:k])
            r["r2_post"] = r2_neurobench(pred[k:], y[k:])
            r["drop"] = r["r2_pre"] - r["r2_post"]
        elif len(cuts) == 2:
            k1 = max(1, min(L - 2, cuts[0]))
            k2 = max(k1 + 1, min(L - 1, cuts[1]))
            r["r2_clean"] = r2_neurobench(pred[:k1], y[:k1])
            r["r2_pre"] = r2_neurobench(pred[k1:k2], y[k1:k2])
            r["r2_post"] = r2_neurobench(pred[k2:], y[k2:])
            r["drop"] = r["r2_pre"] - r["r2_post"]
        rows.append(r)
    return rows


def summarize_md(rows: list[dict[str, Any]], primate: str) -> str:
    lines = [f"# BF Konsolidasyon & hmm_mean Stres Testi — {primate}", ""]
    for sc in ("false_calm", "true_return", "abrupt_drop"):
        rs = [r for r in rows if r["primate"] == primate and r["scenario"] == sc]
        if not rs:
            continue
        lines += [f"## Senaryo: `{sc}`", "",
                  "| Koşul | R² (tüm) | R² (önce) | R² (sonra) | düşüş (önce−sonra) | ‖Δ_f‖ | ‖Δ_s‖ (BF) | A_ton |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in list(dict.fromkeys(r["cond"] for r in rs)):
            rc = [r for r in rs if r["cond"] == c]
            m = lambda k: float(np.nanmean([x[k] for x in rc if k in x]))     # noqa: E731
            lines.append(f"| {c} | {m('r2'):.3f} | {m('r2_pre'):.3f} | {m('r2_post'):.3f} | {m('drop'):+.3f} | "
                         f"{m('delta_norm'):.2f} | {m('ds_norm'):.2f} | {m('a_ton_mean'):.2f} |")
        lines.append("")
    return "\n".join(lines)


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
    check_roles(cfg)
    cfg["experiment"]["name"] = f"{cfg['experiment']['name']}_bf_stress_{a.backbone_tag}"
    device = resolve_device(cfg["experiment"]["device"])
    seeds = a.seeds if a.seeds is not None else cfg["experiment"]["tune_seeds"]
    logger = RunLogger(cfg, seeds, a.config)
    v9, dt = cfg["v9"], cfg["time"]["dt_ms"]
    bc = v9["bf_stress"]
    codes = list(bc["conds"])
    max_steps = ms(cfg, 1000.0 * float(bc["max_s"]))
    burn = ms(cfg, float(v9["burnin_ms"]))
    ret_k = ms(cfg, 1000.0 * float(bc["return_dayk_s"]))
    ret_0 = ms(cfg, 1000.0 * float(bc["return_day0_s"]))
    fc_frac = float(bc["false_calm_frac"])
    ab_drop = float(bc["abrupt_drop_frac"])
    ab_calm = float(bc["abrupt_calm_frac"])
    rows: list[dict[str, Any]] = []
    for primate in a.primates or list(cfg["primates"]):
        ss = Sessions(cfg, primate, device)
        day0, dayk = crossday_sessions(cfg, primate, protocol="tune")
        s0 = ss.session(day0)
        C, D = s0.D_in, s0.y.shape[1]
        va0 = s0.split("val")
        check_v9_sources(cfg, primate, day0, "inject", "val")
        for seed in seeds:
            m, _ = load_model(cfg, [Path(x) for x in a.runs], v9["ckpt_stage"], primate, seed, C, D, device)
            if m is None:
                print(f"[atla] checkpoint yok: {v9['ckpt_stage']}_{primate}_seed{seed}.pt", flush=True)
                continue
            refs = get_refs(cfg, m, ss, seed, a.backbone_tag)
            # 1 & 2. AYAR Day-k oturumları üzerinde false_calm ve true_return
            for sess_name in dayk:
                sk = ss.session(sess_name)
                # AYAR oturumu eğitimde hiç görülmedi → uzun kesit (burn-in + max_s)
                start_k = min(burn, max(0, sk.x.shape[0] // 10))
                stop_k = min(sk.x.shape[0], start_k + max_steps)
                L_k = stop_k - start_k
                if L_k >= 2 * int(v9["chunk_steps"]):
                    prk = ss.prep(sess_name, sk)
                    conds_fc = _make_conds(cfg, codes, fc_frac)
                    rr = _eval_stream(m, prk, start_k, stop_k, conds_fc, refs, cfg, primate,
                                      (int(fc_frac * L_k),),
                                      {"primate": primate, "seed": seed, "backbone": a.backbone_tag,
                                       "session": sess_name, "scenario": "false_calm"})
                    rows += rr
                    print({"primate": primate, "seed": seed, "session": sess_name, "scenario": "false_calm",
                           "r2_post": {r["cond"]: round(r["r2_post"], 3) for r in rr}}, flush=True)
                    del prk
                # true_return: Day-k (burn + ret_k) → Day-0 val (ret_0)
                k_take = min(sk.x.shape[0], burn + ret_k)
                d0_take = min(va0.stop - va0.start, ret_0)
                if k_take > burn + int(v9["chunk_steps"]) and d0_take >= int(v9["chunk_steps"]):
                    scat, cut, ntot = _concat_sessions(f"{sess_name}->day0", sk, slice(0, k_take),
                                                       s0, slice(va0.start, va0.start + d0_take))
                    prc = ss.prep(day0, scat)
                    conds_tr = _make_conds(cfg, codes, -1.0)
                    rr = _eval_stream(m, prc, burn, ntot, conds_tr, refs, cfg, primate,
                                      (cut - burn,),
                                      {"primate": primate, "seed": seed, "backbone": a.backbone_tag,
                                       "session": sess_name, "scenario": "true_return"})
                    rows += rr
                    print({"primate": primate, "seed": seed, "session": sess_name, "scenario": "true_return",
                           "r2_post": {r["cond"]: round(r["r2_post"], 3) for r in rr}}, flush=True)
                    del prc
            # 3. abrupt_drop: Day-0 val üzerinde ani oran düşüşü + yanlış sakinlik
            L0 = va0.stop - va0.start
            onset = va0.start + int(ab_drop * L0)
            s_inj, _ = inject(s0, "rate_drop", onset, va0.stop, seed, v9, dt)
            pri = ss.prep(day0, s_inj)
            conds_ab = _make_conds(cfg, codes, ab_calm)
            rr = _eval_stream(m, pri, va0.start, va0.stop, conds_ab, refs, cfg, primate,
                              (int(ab_drop * L0), int(ab_calm * L0)),
                              {"primate": primate, "seed": seed, "backbone": a.backbone_tag,
                               "session": day0, "scenario": "abrupt_drop"})
            rows += rr
            print({"primate": primate, "seed": seed, "session": day0, "scenario": "abrupt_drop",
                   "r2_post": {r["cond"]: round(r["r2_post"], 3) for r in rr}}, flush=True)
            del pri, m
            logger.save_json("results.json", rows)
        md = summarize_md(rows, primate)
        (logger.dir / f"bf_stress_{primate}.md").write_text(md + "\n", encoding="utf-8")
        print("\n" + md)
        # Özet karar kaydı (gates/BF_stress_<primat>.json)
        fc_bf = [r["r2_post"] for r in rows if r["primate"] == primate and r["scenario"] == "false_calm" and r["cond"] == "BF"]
        fc_cl = [r["r2_post"] for r in rows if r["primate"] == primate and r["scenario"] == "false_calm" and r["cond"] == "BFCalm"]
        fc_no = [r["r2_post"] for r in rows if r["primate"] == primate and r["scenario"] == "false_calm" and r["cond"] == "BFNone"]
        ds_bf = [r["ds_norm"] for r in rows if r["primate"] == primate and r["scenario"] == "false_calm" and r["cond"] == "BF"]
        m_bf, m_cl, m_no = (float(np.mean(x)) if x else float("nan") for x in (fc_bf, fc_cl, fc_no))
        passed = bool(np.isfinite(m_bf) and np.isfinite(m_cl) and m_bf > m_cl + float(v9["gates"]["eps_eq"]))
        tag = "BF_stress" if a.backbone_tag == "v8" else f"BF_stress_{a.backbone_tag}"
        write_gate(cfg, tag, primate, passed, {
            "false_calm_BF_post": m_bf, "false_calm_BFCalm_post": m_cl, "false_calm_BFNone_post": m_no,
            "BF_minus_Calm_post": m_bf - m_cl, "BF_ds_norm": float(np.mean(ds_bf)) if ds_bf else 0.0,
        })
    logger.save_json("results.json", rows)
    print(f"koşu klasörü: {logger.dir}")


if __name__ == "__main__":
    main()
