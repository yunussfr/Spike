"""V9 regülatörleri: sensör çıkışı (A_ton, Ω, π0, π̃0) → sınırlı kontrol sinyalleri (ARCHITECTURE.md KV4 V9, §12.26).

Çıkışlar (hepsi sınırlı): okuma süreç gürültüsü Q_t ∈ [q_calm, q_drift], tekme Q_jump·Ω (okuma ve G0), OU katsayısı
a_t ∈ [1 − α_calm, 1], G1 adım çarpanı h_G1 ∈ [0, 1] (G1g), G2 kapısı h_G2 ∈ [0, 1], konsolidasyon uygunluğu
h_cons ∈ [0, 1]. Regülatörsüz mod (KV5): A_ton = Ω = π̃0 = 0 → Q = q_calm, tekme 0, OU yok, kapılar kapalı
(G1g'de η_a sabit: h_G1 = 1). P9 / C9: sensör çıkışı yerine sabit / karıştırılmış dizi (`stream_spec_v9`).
"""

from dataclasses import dataclass
from typing import Any

import torch

from src.v2.sensor_v9 import gate


@dataclass
class RegSpec:
    q_calm: float
    q_drift: float
    q_jump_ro: float
    q_jump_g0: float
    alpha_calm: float
    a_star: dict[str, float]
    w_gate: float

    @classmethod
    def from_config(cls, cfg: dict[str, Any], a_star: dict[str, float] | None = None) -> "RegSpec":
        v = cfg["v9"]
        r, s = v["readout"], v["sensor"]
        return cls(float(r["q_calm"]), float(r["q_drift"]), float(r["q_jump"]), float(v["g0"]["q_jump"]),
                   float(r["alpha_calm"]), {k: float(x) for k, x in (a_star or s["a_star"]).items()}, float(s["w_gate"]))


def regulate(sig: torch.Tensor, on: torch.Tensor, sp: RegSpec) -> dict[str, torch.Tensor]:
    """sig: [E, 4] (A_ton, Ω, π0, π̃0), on: [E] regülatör açık → kontrol sözlüğü (her biri [E])."""
    A = sig[:, 0] * on
    Om = sig[:, 1] * on
    pi0 = sig[:, 3] * on
    return {
        "A": A, "omega": Om, "pi0": pi0,
        "Q": (1.0 - A) * sp.q_calm + A * sp.q_drift,
        "kick_ro": sp.q_jump_ro * Om,
        "kick_g0": sp.q_jump_g0 * Om,
        "a_ou": 1.0 - pi0 * sp.alpha_calm,
        "h_g1": torch.where(on > 0, gate(A, sp.a_star["g1"], sp.w_gate), torch.ones_like(A)),
        "h_g2": gate(A, sp.a_star["g2"], sp.w_gate) * on,
        "h_cons": gate(A, sp.a_star["cons"], sp.w_gate) * on,
    }
