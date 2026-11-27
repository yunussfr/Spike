"""Faz V9 tabloları (ARCHITECTURE.md §12.27): oturum birimli kesin Wilcoxon + Holm, küme bootstrap %95 GA.

Birim oturumdur (hayvan × oturum; seed'ler önce ortalanır). Birincil aile `v9.primary`, ikincil `v9.secondary`
(her aile ayrı Holm). Ek tablolar: koşul başına Day-0 (maliyet), Day-k, elektrot sonrası R², toparlanma, KV7 bant
dışılığı (alt-popülasyon oranı [f_min, f_max] dışında olan satır oranı), algılama süresi. Birden çok omurga etiketi
varsa koşul adları `KOD@etiket` olur.

    uv run python scripts/make_tables_v9.py --runs runs/<v2_v9_f5…> --config configs/v2_v9.yaml --out results/v9/tune
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config  # noqa: E402
from src.v2.stats import cluster_bootstrap_ci, holm, min_exact_p, wilcoxon_signed_rank  # noqa: E402


def load(runs: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for r in runs:
        p = r / "results.json" if r.is_dir() else r
        rows += json.loads(p.read_text(encoding="utf-8"))
    return rows


def fam_table(rows: list[dict[str, Any]], pairs: list[list[str]], title: str, n_boot: int) -> list[str]:
    dk = [r for r in rows if r.get("scenario") == "crossday" and r.get("day", 0) > 0]
    by: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in dk:
        by[(r["primate"], r["session"])][r["cond"]].append(r["r2"])
    res = []
    for x, y in pairs:
        units, diffs = [], []
        for key, cs in by.items():
            if x in cs and y in cs:
                seeds = min(len(cs[x]), len(cs[y]))
                for i in range(seeds):
                    units.append((key, cs[x][i] - cs[y][i]))
                diffs.append(float(np.mean(cs[x]) - np.mean(cs[y])))
        _, p, n = wilcoxon_signed_rank(diffs) if diffs else (0.0, 1.0, 0)
        est, lo, hi = cluster_bootstrap_ci(units, n_boot, 0.05, 0) if units else (float("nan"),) * 3
        res.append((f"{x} − {y}", est, lo, hi, p, n, float(np.mean([d > 0 for d in diffs])) if diffs else float("nan")))
    adj = holm([r_[4] for r_ in res])
    lines = [f"### {title}", "", "| Karşılaştırma | fark (oturum ort.) | %95 GA | p | p (Holm) | n oturum | en küçük p | yön + |",
             "|---|---|---|---|---|---|---|---|"]
    for (name, est, lo, hi, p, n, pos), pa in zip(res, adj):
        lines.append(f"| {name} | {est:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p:.4f} | {pa:.4f} | {n} | {min_exact_p(n):.4f} | "
                     f"{pos:.2f} |")
    return lines + [""]


def cond_table(rows: list[dict[str, Any]], f_min: float, f_max: float) -> list[str]:
    conds = list(dict.fromkeys(r["cond"] for r in rows))
    lines = ["### Koşullar", "", "| Koşul | Day-0 R² | Day-0 maliyeti (A − c) | Day-k R² | elektrot sonrası R² | toparlanma s (medyan) "
             "| algılama s (medyan) | KV7 bant dışı |", "|---|---|---|---|---|---|---|---|"]
    for c in conds:
        base_a = f"A@{c.split('@', 1)[1]}" if "@" in c else "A"
        d0A = [r["r2"] for r in rows if r["cond"] == base_a and r.get("scenario") == "crossday" and r.get("day") == 0]
        rs = [r for r in rows if r["cond"] == c]
        d0 = [r["r2"] for r in rs if r.get("scenario") == "crossday" and r.get("day") == 0]
        dk = [r["r2"] for r in rs if r.get("scenario") == "crossday" and r.get("day", 0) > 0]
        el = [r["r2_post"] for r in rs if r.get("scenario") == "electrode" and "r2_post" in r]
        rec = [r["rec_s"] for r in rs if r.get("scenario") == "electrode" and "rec_s" in r]
        det = [r["t_detect_s"] for r in rs if r.get("scenario") == "crossday" and r.get("day", 0) > 0
               and np.isfinite(r.get("t_detect_s", np.nan))]
        oob = [(r["rate_fast"] < f_min or r["rate_fast"] > f_max or r["rate_slow"] < f_min or r["rate_slow"] > f_max)
               for r in rs if "rate_fast" in r]
        f = lambda v: f"{np.mean(v):.3f}" if v else "—"                     # noqa: E731
        cost = f"{np.mean(d0A) - np.mean(d0):+.3f}" if d0 and d0A else "—"
        recs = f"{np.median(rec):.1f}" if rec else "—"
        dets = f"{np.median(det):.1f}" if det else "—"
        oobs = f"{np.mean(oob):.2f}" if oob else "—"
        lines.append(f"| {c} | {f(d0)} | {cost} | {f(dk)} | {f(el)} | {recs} | {dets} | {oobs} |")
    return lines + [""]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--config", default="configs/v2_v9.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="Faz V9")
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(a.config)
    rows = load([Path(r) for r in a.runs])
    tags = sorted({r.get("backbone", "") for r in rows})
    if len(tags) > 1:
        for r in rows:
            r["cond"] = f"{r['cond']}@{r.get('backbone', '')}"
    h = cfg["backbone"]["homeostasis"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# {a.title}", "", f"Satır: {len(rows)}; omurga: {tags}; birim oturum (seed'ler ortalanır).", ""]
    for pr in sorted({r["primate"] for r in rows}) + ["tümü"]:
        rs = rows if pr == "tümü" else [r for r in rows if r["primate"] == pr]
        lines += [f"## {pr}", ""]
        if len(tags) > 1:
            for t in tags:
                fam = [[f"{x}@{t}", f"{y}@{t}"] for x, y in cfg["v9"]["primary"]]
                lines += fam_table(rs, fam, f"Birincil aile ({t})", a.n_boot)
            lines += fam_table(rs, [[f"D9@{tags[-1]}", f"D9@{tags[0]}"], [f"A@{tags[-1]}", f"A@{tags[0]}"]],
                               "Omurga karşılaştırması", a.n_boot)
        else:
            lines += fam_table(rs, [list(pq) for pq in cfg["v9"]["primary"]], "Birincil aile", a.n_boot)
            lines += fam_table(rs, [list(pq) for pq in cfg["v9"]["secondary"]], "İkincil aile", a.n_boot)
        lines += cond_table(rs, float(h["f_min"]), float(h["f_max"]))
    (out / "table_v9.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
