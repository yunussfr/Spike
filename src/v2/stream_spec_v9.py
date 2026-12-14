"""V9 akışının koşul tanımları, referansları ve sonucu (ARCHITECTURE.md §12.22–§12.27).

Koşul kodları `v9.conditions`'tan (YAML) gelir; `KOD@sensör` sensör varyantını değiştirir (ör. D9@boc_ar1).
Okuma taramaları kodla üretilir: `NLMS×m`, `NLMSdc×m` (η = m·η_0), `KF-k` (alt-uzay boyutu k; ayrı geçiş).
P9 / C9 ikinci geçişte D9'un regülatör dizilerinden (`reg_const` / `reg_seq`). Kapı geri dönüşleri `apply_fallbacks`.
"""

import json
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import torch

from src.v2.input_v9 import G0Ref
from src.v2.sensor_v9 import HMMParams, SensorRef
from src.v2.wm import WMParams

INPUTS = ("none", "ewma", "g0")
G1S = ("none", "gauss", "poisson")
READOUTS = ("frozen", "nlms", "nlms_dc", "kf", "sb")
LABELS = ("none", "delay", "refit")
CONS = ("none", "calm", "bf")


@dataclass
class V9Cond:
    name: str
    input: str = "none"
    tau_s: float = 5.0                    # EWMA
    placement: str = "pre"                # pre (z) | post (x = clip(z))
    g0_omega: bool = False
    coral: float = 1.0                    # s (1 = kapalı)
    g1: str = "none"
    g1_gated: bool = False
    g1_logdet: bool = True
    g1_kl: bool = True
    g1_reset: bool = True
    g1_anchor: bool = True
    g2: bool = False
    g2_lr: bool = False
    homeo: bool = False
    readout: str = "frozen"
    eta_mult: float = 1.0
    label: str = "none"
    cons: str = "none"
    sensor: str = "hmm"
    regulators: bool = False
    dom: bool = False
    false_calm: float = -1.0              # skorlanan dilimin bu oranından sonra A_ton = 0 (yanlış sakinlik); < 0 kapalı
    reg_const: torch.Tensor | None = None  # [4] P9: sabit (A, Ω, π0, π̃0)
    reg_seq: torch.Tensor | None = None    # [n_karar, 4] C9: karıştırılmış dizi

    def __post_init__(self) -> None:
        for v, ok, k in ((self.input, INPUTS, "input"), (self.g1, G1S, "g1"), (self.readout, READOUTS, "readout"),
                         (self.label, LABELS, "label"), (self.cons, CONS, "cons")):
            if v not in ok:
                raise ValueError(f"{self.name}: {k} = {v!r}, izinli {ok}")
        if self.placement not in ("pre", "post"):
            raise ValueError(f"{self.name}: placement pre | post")
        if self.placement == "post" and (self.g1 != "none" or self.g2 or self.coral < 1.0):
            raise ValueError(f"{self.name}: kırpma sonrası yerleşim yalnız EWMA / G0 tabanlarında (WM z alanında)")
        if self.g2_lr and not self.g2:
            raise ValueError(f"{self.name}: g2_lr g2 gerektirir")
        if self.label != "none" and self.readout == "frozen":
            raise ValueError(f"{self.name}: etiketli koşul donuk okumayla olamaz")


def parse_cond(code: str, cfg: dict[str, Any]) -> V9Cond:
    """`KOD`, `KOD@sensör`, `NLMS×m`, `NLMSdc×m`, `KF-k` → V9Cond."""
    table = cfg["v9"]["conditions"]
    base, _, sens = code.partition("@")
    if base.startswith("NLMSdc×") or base.startswith("NLMS×"):
        kind, m = base.split("×")
        c = V9Cond(code, readout="nlms_dc" if kind == "NLMSdc" else "nlms", label="delay", eta_mult=float(m))
    elif base.startswith("KF-") and base[3:].isdigit():
        c = V9Cond(code, readout="kf", label="delay")
    elif base in table:
        c = V9Cond(code, **(table[base] or {}))
    else:
        raise KeyError(f"bilinmeyen V9 koşulu: {code}")
    if sens:
        c = replace(c, sensor=sens)
    return c


def matched(c: V9Cond, name: str, const: torch.Tensor | None = None, seq: torch.Tensor | None = None) -> V9Cond:
    """P9 (sabit) ya da C9 (karıştırılmış dizi) kopyası."""
    return replace(c, name=name, reg_const=const, reg_seq=seq)


def read_gates(gates_dir: str | Path, primate: str) -> dict[str, bool]:
    """gates/K*_<primat>.json → {K1: geçti mi, …}; dosya yoksa kapı geçmiş sayılır (henüz koşulmadı)."""
    out = {}
    for k in ("K0", "K1", "K2", "K3", "K4", "K5"):
        p = Path(gates_dir) / f"{k}_{primate}.json"
        out[k] = bool(json.loads(p.read_text(encoding="utf-8"))["pass"]) if p.exists() else True
    return out


def apply_fallbacks(c: V9Cond, gates: dict[str, bool]) -> V9Cond:
    """Önceden kayıtlı geri dönüşler (§12.27): K2 kaldı → G1 / G2 yok (G0'da dur); K3 kaldı → kapısız (regülatörsüz,
    BF yok; G0 hep açık); K4 kaldı → KF yerine NLMS-dc. K1 → FB1 WM tarafında (refs: method fa)."""
    if not gates.get("K2", True) and c.g1 != "none":
        c = replace(c, g1="none", g1_gated=False, g2=False, g2_lr=False)
    if not gates.get("K3", True) and c.regulators:
        c = replace(c, regulators=False, cons="none" if c.cons == "bf" else c.cons, g1_gated=False, g2_lr=False)
    if not gates.get("K4", True) and c.readout == "kf":
        c = replace(c, readout="nlms_dc")
    return c


@dataclass
class G0Refs:
    z: G0Ref                              # kırpma öncesi alan
    x: G0Ref                              # kırpma sonrası alan (placement post)


@dataclass
class V9Refs:
    """Bir hayvan × seed için tüm çevrimiçi referanslar (yalnız ÖN + Day-0; KR-056)."""
    wm: WMParams
    g0: G0Refs
    sensor: SensorRef
    hmm: dict[str, HMMParams]             # S-HMM varyantı → emisyon (eksik varyant "hmm"ınkini kullanır)
    boc: dict[str, Any]                   # isim → (ScoreRef, τ_T)
    U: torch.Tensor                       # [K, N, k] okuma alt-uzayı
    rbar0: torch.Tensor                   # [K, N] Day-0 iz ortalaması
    V_lr: torch.Tensor                    # [C, k_lr] G2+LR için sabit yön (WM yüklerinin ortonormal tabanı)
    coral_S0: torch.Tensor                # [C, C] Day-0 blok kovaryansı (ũ alanı)
    rate0: torch.Tensor                   # [N] nöronların Day-0 kendi oranı (H)
    p_spike: torch.Tensor                 # [C] ölü kanal (Day-0 train)
    enc_mu: torch.Tensor                  # [C] Anscombe ortalaması (G1-P)
    enc_sd: torch.Tensor                  # [C]
    zc0: torch.Tensor                     # [C] sıfır sayımın z'si
    a_star: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        sd = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "wm":
                sd[f.name] = v.state_dict()
            elif f.name == "g0":
                sd[f.name] = {"z": {k.name: getattr(v.z, k.name).cpu() for k in fields(v.z)},
                              "x": {k.name: getattr(v.x, k.name).cpu() for k in fields(v.x)}}
            elif f.name == "sensor":
                sd[f.name] = {k.name: getattr(v, k.name).cpu() for k in fields(v)}
            elif f.name == "hmm":
                sd[f.name] = {n: {k.name: (getattr(h, k.name).cpu() if torch.is_tensor(getattr(h, k.name))
                                           else getattr(h, k.name)) for k in fields(h)} for n, h in v.items()}
            elif f.name == "boc":
                sd[f.name] = {k: ({kk.name: (getattr(r, kk.name).cpu() if torch.is_tensor(getattr(r, kk.name))
                                             else getattr(r, kk.name)) for kk in fields(r)}, t) for k, (r, t) in v.items()}
            else:
                sd[f.name] = v.cpu() if torch.is_tensor(v) else v
        torch.save(sd, path)

    @classmethod
    def load(cls, path: str | Path, device: torch.device) -> "V9Refs":
        from src.v2.changepoint import ScoreRef
        sd = torch.load(path, map_location="cpu", weights_only=False)
        wm = WMParams.from_state(sd["wm"]).to(device)
        g0 = G0Refs(G0Ref(**sd["g0"]["z"]).to(device), G0Ref(**sd["g0"]["x"]).to(device))
        sensor = SensorRef(**sd["sensor"]).to(device)
        hmm = {n: HMMParams(**h).to(device) for n, h in sd["hmm"].items()}
        boc = {k: (ScoreRef(**r).to(device), t) for k, (r, t) in sd["boc"].items()}
        rest = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in sd.items()
                if k not in ("wm", "g0", "sensor", "hmm", "boc")}
        return cls(wm=wm, g0=g0, sensor=sensor, hmm=hmm, boc=boc, **rest)


@dataclass
class V9Result:
    pred: torch.Tensor                    # [E, L, D] skorlanan dilim, standart ölçek
    rate: torch.Tensor                    # [E, N] nöron başına oran (skorlanan)
    dec: dict[str, torch.Tensor]          # karar başına izler: "sig" [E, n, 4] (kullanılan), "feat" [n, F], …
    extra: dict[str, torch.Tensor]        # koşul başına özetler
    readout_trace: torch.Tensor | None = None  # [L, K, N] for one index, [L, E_selected, K, N] for a tuple
