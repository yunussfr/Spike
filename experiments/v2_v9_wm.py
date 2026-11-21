"""F1 (Faz V9, §12.23): Beyincik-WM uydurma ve K1 kapısı. Yalnız Day-0 (train'de uydurma, val'de seçim ve kapı).

q × Δt_wm ızgarası (`v9.wm.q_grid`, `step_grid_ms`) Day-0 train'de uydurulur; Day-0 val'de SS_100, fp-bps, co-bps ve
tabanlar ölçülür. Üçü de pozitif olanlar arasından co-bps + fp-bps en büyüğü seçilir (K1 geçti). Hiçbiri geçmezse
FB1: statik FA öğretmeni (`method: fa`, varsayılan q) kaydedilir ve K1 kalır. Çıktı: `v9_refs/wm_<primat>.pt`,
`gates/K1_<primat>.json`, koşu klasöründe ızgara tablosu.

    uv run python experiments/v2_v9_wm.py --config configs/v2_v9.yaml --primates indy loco
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v9_common import Sessions, refs_dir, write_gate  # noqa: E402
from src.utils.config import apply_overrides, load_config, resolve_device  # noqa: E402
from src.utils.logging import RunLogger  # noqa: E402
from src.v2.wm import WMSpec, fit_wm, gate_scores  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--primates", nargs="*", default=None)
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = apply_overrides(load_config(a.config), a.set)
    cfg["experiment"]["name"] = f"{cfg['experiment']['name']}_f1_wm"
    device = resolve_device(cfg["experiment"]["device"])
    logger = RunLogger(cfg, 0, a.config)
    w = cfg["v9"]["wm"]
    rows = []
    for primate in a.primates or list(cfg["primates"]):
        ss = Sessions(cfg, primate, device)
        pr0 = ss.prep(ss.roles.day0)
        s0 = pr0.session
        tr, va = s0.split("train"), s0.split("val")
        best, best_key = None, -float("inf")
        grid = []
        for step_ms in w["step_grid_ms"]:
            for q in w["q_grid"]:
                spec = WMSpec.from_config(cfg, q=int(q), step_ms=float(step_ms), method="em")
                wm = fit_wm(pr0.z[tr], pr0.counts[tr], pr0.z[va], pr0.counts[va], spec)
                sc = gate_scores(wm, spec, pr0.z[tr], pr0.counts[tr], pr0.z[va], pr0.counts[va])
                row = {"primate": primate, "method": "em", "q": int(q), "step_ms": float(step_ms), **sc}
                grid.append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()},
                                 ensure_ascii=False), flush=True)
                key = sc["co_bps"] + sc["K1_fp_bps"]
                if sc["K1_pass"] > 0 and key > best_key:
                    best, best_key = (wm, row), key
        passed = best is not None
        if not passed:                                                       # FB1: statik FA öğretmeni
            spec = WMSpec.from_config(cfg, method="fa")
            wm = fit_wm(pr0.z[tr], pr0.counts[tr], pr0.z[va], pr0.counts[va], spec)
            sc = gate_scores(wm, spec, pr0.z[tr], pr0.counts[tr], pr0.z[va], pr0.counts[va])
            best = (wm, {"primate": primate, "method": "fa", "q": spec.q, "step_ms": spec.step * cfg["time"]["dt_ms"], **sc})
            grid.append(best[1])
        wm, chosen = best
        torch.save(wm.state_dict(), refs_dir(cfg) / f"wm_{primate}.pt")
        rows += grid
        write_gate(cfg, "K1", primate, passed, {"chosen": chosen, "fallback": None if passed else "FB1 (fa)",
                                                "day0": s0.name, "grid_n": len(grid)})
        del pr0
    logger.save_json("wm_grid.json", rows)
    lines = ["| hayvan | yöntem | q | adım ms | SS_100 | fp-bps | co-bps | K1 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['primate']} | {r['method']} | {r['q']} | {r['step_ms']:.0f} | {r['K1_ss']:.3f} | "
                     f"{r['K1_fp_bps']:.3f} | {r['co_bps']:.3f} | {'✓' if r['K1_pass'] else '✗'} |")
    logger.path("table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
