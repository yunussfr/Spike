"""V9 faz betiklerinin ortak yardımcıları (F0–F7; ARCHITECTURE.md §12.22–§12.28).

Referanslar hayvan × seed × omurga etiketi başına `v9.refs_dir`'de önbelleğe alınır:
  wm_<primat>.pt                       F1'in seçtiği Beyincik-WM (yoksa `v9.wm` varsayılanıyla uydurulur)
  refs_<primat>_<etiket>_seed<s>.pt    build_refs çıktısı
  sensor_<primat>_<etiket>_seed<s>.pt  F3 kalibrasyonu (HMM emisyonları, τ, a*_m); varsa refs'e uygulanır
Kapılar `v9.gates_dir/K<n>_<primat>.json` ({"pass": bool, ...}); `v9.fallback: auto` iken koşullara uygulanır.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_online import find_ckpt  # noqa: E402
from src.data.primate import load_task_state  # noqa: E402
from src.v2.data import load_v2_session, session_date, session_roles  # noqa: E402
from src.v2.intent import Intent, make_intent  # noqa: E402
from src.v2.metrics import r2_neurobench  # noqa: E402
from src.v2.model import V2Model  # noqa: E402
from src.v2.refs_v9 import build_refs, jsonable  # noqa: E402
from src.v2.sensor_v9 import HMMParams  # noqa: E402
from src.v2.stream_spec_v9 import V9Cond, V9Refs, apply_fallbacks, parse_cond, read_gates  # noqa: E402
from src.v2.train import Prepared, prepare_session  # noqa: E402
from src.v2.wm import WMParams  # noqa: E402


def ms(cfg: dict[str, Any], v: float) -> int:
    return int(round(float(v) / cfg["time"]["dt_ms"]))


def load_model(cfg: dict[str, Any], runs: list[Path], stage: str, primate: str, seed: int, C: int, D: int,
               device: torch.device) -> tuple[V2Model | None, str | None]:
    ck = find_ckpt(runs, f"{stage}_{primate}_seed{seed}.pt") if runs else None
    if ck is None:
        return None, None
    m = V2Model(cfg, C, D).to(device)
    m.load_state_dict(torch.load(ck, map_location=device))
    m.eval()
    return m, str(ck)


class Sessions:
    """Bir hayvanın oturumları (önbellekli) ve Prepared nesneleri (Day-0 istatistikleriyle, keep_raw)."""

    def __init__(self, cfg: dict[str, Any], primate: str, device: torch.device) -> None:
        self.cfg, self.primate, self.dev = cfg, primate, device
        self.roles = session_roles(cfg, primate)
        self._s: dict[str, Any] = {}

    def session(self, name: str) -> Any:
        if name not in self._s:
            self._s[name] = load_v2_session(self.cfg, name)
        return self._s[name]

    def prep(self, name: str, s: Any | None = None) -> Prepared:
        s = s if s is not None else self.session(name)
        d0 = self.session(self.roles.day0)
        return prepare_session(self.cfg, s, self.dev, stats_from=None if s is d0 else d0, keep_raw=True)

    def gap(self, name: str) -> int:
        return (session_date(name) - session_date(self.roles.day0)).days

    def intent(self, pr: Prepared) -> Intent | None:
        try:
            pos, tgt = load_task_state(self.cfg, pr.session.name.split("+")[0])
        except (FileNotFoundError, KeyError, OSError):
            return None
        if len(pos) != len(pr.x):
            return None
        return make_intent(self.cfg, pos, tgt, pr.y_mu, pr.y_sd, pr.x.device)


def refs_dir(cfg: dict[str, Any]) -> Path:
    p = Path(cfg["v9"]["refs_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_wm(cfg: dict[str, Any], primate: str) -> WMParams | None:
    p = refs_dir(cfg) / f"wm_{primate}.pt"
    return WMParams.from_state(torch.load(p, map_location="cpu", weights_only=False)) if p.exists() else None


def get_refs(cfg: dict[str, Any], model: V2Model, ss: Sessions, seed: int, tag: str, rebuild: bool = False) -> V9Refs:
    """Önbellekli V9Refs (yalnız ÖN + Day-0). F3 kalibrasyonu varsa HMM emisyonları ve a*_m uygulanır."""
    rd = refs_dir(cfg)
    path = rd / f"refs_{ss.primate}_{tag}_seed{seed}.pt"
    wm_file = load_wm(cfg, ss.primate)
    sig = None if wm_file is None else [wm_file.method, wm_file.q, wm_file.step]
    rc = cfg["v9"]["readout"]
    ro_sig = [int(rc["n_drift"]), max(int(rc["k"]), max(int(x) for x in rc["k_grid"])), float(rc["ridge"])]
    refs = V9Refs.load(path, ss.dev) if (path.exists() and not rebuild) else None
    if refs is not None:
        old_ro = refs.meta.get("ro_sig")
        ro_mismatch = (old_ro != ro_sig) if old_ro is not None else (ro_sig != [8, 128, 1.0])
        if refs.meta.get("wm_sig") != sig or ro_mismatch:                    # WM veya alt-uzay (n_drift/k) değişti → yeniden kur
            refs = None
    if refs is None:
        pr0 = ss.prep(ss.roles.day0)
        pres = [ss.prep(n) for n in ss.roles.pre]
        refs = build_refs(model, cfg, ss.primate, pr0, pres, wm_file)
        refs.meta["wm_sig"] = sig
        refs.meta["ro_sig"] = ro_sig
        refs.meta["n_drift"] = int(rc["n_drift"])
        refs.save(path)
        (rd / f"refs_{ss.primate}_{tag}_seed{seed}.json").write_text(json.dumps(jsonable(refs), indent=1, ensure_ascii=False),
                                                                     encoding="utf-8")
        del pr0, pres
    cal = rd / f"sensor_{ss.primate}_{tag}_seed{seed}.pt"
    if cal.exists():
        sd = torch.load(cal, map_location="cpu", weights_only=False)
        refs.hmm = {n: HMMParams(**h).to(ss.dev) for n, h in sd["hmm"].items()}
        refs.a_star = dict(sd["a_star"])
        refs.meta["sensor_calibrated"] = True
    return refs


def conds_for(cfg: dict[str, Any], codes: list[str], primate: str) -> list[V9Cond]:
    out = [parse_cond(c, cfg) for c in codes]
    if cfg["v9"].get("fallback", "auto") == "auto":
        g = read_gates(cfg["v9"]["gates_dir"], primate)
        out = [apply_fallbacks(c, g) for c in out]
    if out[0].name != "A":
        out = [parse_cond("A", cfg)] + out
    return out


def write_gate(cfg: dict[str, Any], gate: str, primate: str, passed: bool, detail: dict[str, Any]) -> Path:
    gd = Path(cfg["v9"]["gates_dir"])
    gd.mkdir(parents=True, exist_ok=True)
    p = gd / f"{gate}_{primate}.json"
    p.write_text(json.dumps({"gate": gate, "primate": primate, "pass": bool(passed), "time": time.strftime("%Y-%m-%d %H:%M"),
                             **detail}, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    md = [f"# {gate} — {primate}: {'GEÇTİ' if passed else 'KALDI'}", ""]
    md += [f"- {k}: {v}" for k, v in detail.items() if not isinstance(v, (list, dict))]
    p.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[{gate}] {primate}: {'GEÇTİ' if passed else 'KALDI'}  →  {p}", flush=True)
    return p


def rolling_r2(pred: torch.Tensor, y: torch.Tensor, w: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    st = np.arange(0, max(1, len(y) - w + 1), step)
    r = np.array([r2_neurobench(pred[s: s + w], y[s: s + w]) for s in st])
    return st, r


def first_time(a: torch.Tensor, th: float, sec_per: float, act: torch.Tensor | None = None) -> float:
    """a: [n] karar dizisi; ilk a > th anı (s), yoksa nan."""
    idx = torch.nonzero(a > th).flatten()
    if act is not None:
        idx = idx[act[idx] > 0]
    return float(idx[0]) * sec_per if len(idx) else float("nan")


def cond_rows(res: Any, conds: list[V9Cond], pr: Prepared, sl: slice, meta: dict[str, Any], dec_s: float,
              alarm: float) -> list[dict[str, Any]]:
    """Koşul başına satırlar: R² (fiziksel ölçek), ateşleme oranları, regülatör özetleri, çöküş belirtileri."""
    y = (pr.y[sl] * pr.y_sd + pr.y_mu).cpu()
    act = res.dec["act"].cpu()
    h = res.rate.shape[1] // 2
    rows = []
    for e, c in enumerate(conds):
        pred = (res.pred[e] * pr.y_sd + pr.y_mu).cpu()
        sig = res.dec["sig"][e].cpu()
        a = sig[:, 0][act > 0] if (act > 0).any() else sig[:, 0]
        row = {**meta, "cond": c.name, "r2": r2_neurobench(pred, y),
               "rate_fast": float(res.rate[e, :h].mean()), "rate_slow": float(res.rate[e, h:].mean()),
               "a_ton_mean": float(a.mean()), "omega_mean": float(sig[:, 1][act > 0].mean()) if (act > 0).any() else 0.0,
               "t_detect_s": first_time(sig[:, 0], alarm, dec_s, act),
               "var_ratio": float(pred.var(0).mean() / y.var(0).mean().clamp(min=1e-9)),
               **{k: float(v[e]) for k, v in res.extra.items()}}
        rows.append(row)
    return rows


def save_rows(logger: Any, rows: list[dict[str, Any]], name: str = "results.json") -> None:
    logger.save_json(name, rows)


def run_pass(cfg: dict[str, Any], model: V2Model, ss: Sessions, refs: V9Refs, pr: Prepared, conds: list[V9Cond],
             sl: slice, meta: dict[str, Any], intent: Intent | None = None, sensors: list[str] | None = None
             ) -> tuple[Any, list[dict[str, Any]]]:
    """Bir V9 akış geçişi (tek akış, E koşul) → (V9Result, satırlar)."""
    from src.v2.online_v9 import stream_v9
    t0 = time.time()
    if any(c.label == "refit" for c in conds) and intent is None:
        conds = [c for c in conds if c.label != "refit"]                     # görev durumu yoksa ReFIT-dik atlanır
    res = stream_v9(model, pr, sl.start, sl.stop, conds, refs, cfg, ss.primate, intent=intent, sensors=sensors)
    dec_s = cfg["v9"]["chunk_steps"] * cfg["time"]["dt_ms"] / 1000.0
    rows = cond_rows(res, conds, pr, sl, meta, dec_s, float(cfg["v9"]["sensor"]["alarm"]))
    for r in rows:
        r["sec"] = time.time() - t0
    print(json.dumps({**{k: v for k, v in meta.items() if k in ("primate", "seed", "session", "scenario", "pass")},
                      "sec": round(time.time() - t0), "r2": {r["cond"]: round(r["r2"], 3) for r in rows}},
                     ensure_ascii=False), flush=True)
    return res, rows
