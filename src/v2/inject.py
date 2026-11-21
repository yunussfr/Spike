"""Sentetik kayma enjeksiyonu (F2; ARCHITECTURE.md §12.27, KR-056).

Ham sayımlar üzerinde, sayım yapısını koruyarak (binom inceltme / Poisson ekleme), skorlanan dilimin `onset` adımından
sonra uygulanır. Yalnız ÖN oturumları ve Day-0'ın val dilimi kaynak olabilir (`check_v9_sources`); AYAR / TEST / EK'e
enjeksiyon yoktur. Rastgelelik seed'den (KV8). Dönen `meta` gerçek bozulmayı taşır (kurtarma doğruluğu için).

Senaryolar: gain_walk (kanal başına ln kazanç ve ofset rastgele yürüyüşü), rate_drop (küresel inceltme), dead (kanal
kaybı), swap (kimlik takası), day_boundary (ÖN gününün eklenmesi), behavior (kayma yok; davranış istatistiği değişir:
yüksek hızlı pencereler yeniden örneklenir; sayım ve hız birlikte taşınır).
"""

from dataclasses import replace
from typing import Any

import torch

from src.data.primate import Session

SCENARIOS = ("none", "gain_walk", "rate_drop", "dead", "swap", "day_boundary", "behavior")


def _thin_or_add(x: torch.Tensor, f: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Sayımları f kat ölçekler: f ≤ 1 binom inceltme, f > 1 Poisson((f − 1)·x) ekleme. x, f: [m, C]"""
    xf = x.float()
    p = f.clamp(max=1.0)
    thin = torch.binomial(xf, p.expand_as(xf).contiguous(), generator=g)
    extra = torch.poisson(((f - 1.0).clamp(min=0.0) * xf), generator=g)
    return torch.where(f <= 1.0, thin, xf + extra)


def inject(s: Session, scenario: str, onset: int, stop: int, seed: int, cfg9: dict[str, Any], dt_ms: float,
           pre: Session | None = None) -> tuple[Session, dict[str, Any]]:
    """s: kaynak oturum (yalnız [onset, stop) değişir). → (bozulmuş kopya, meta)"""
    if scenario not in SCENARIOS:
        raise ValueError(f"bilinmeyen enjeksiyon: {scenario}")
    ic = cfg9["inject"]
    g = torch.Generator().manual_seed(int(seed))
    x, y = s.x.clone(), s.y.clone()
    seg = x[onset:stop]
    m, C = seg.shape
    meta: dict[str, Any] = {"scenario": scenario, "onset": onset, "stop": stop, "seed": seed}
    if scenario == "none" or m <= 0:
        return replace(s, x=x, y=y), meta
    if scenario == "gain_walk":
        p = ic["gain_walk"]
        sd = float(p["sigma_per_s"]) * (dt_ms / 1000.0) ** 0.5
        so = float(p["offset_per_s"]) * (dt_ms / 1000.0) ** 0.5
        lg = torch.cumsum(sd * torch.randn(m, C, generator=g), 0).clamp(-float(p["max_log_gain"]), float(p["max_log_gain"]))
        off = torch.cumsum(so * torch.randn(m, C, generator=g), 0)
        lam0 = s.x[: s.val_start].float().mean(0)
        xs = _thin_or_add(seg, torch.exp(lg), g)
        add = torch.poisson((off.clamp(min=0.0) * lam0), generator=g)
        x[onset:stop] = (xs + add).to(x.dtype)
        meta.update(log_gain_end=lg[-1].tolist(), offset_end=off[-1].tolist())
    elif scenario == "rate_drop":
        f = float(ic["rate_drop"]["factor"])
        x[onset:stop] = _thin_or_add(seg, torch.full((1, C), f), g).to(x.dtype)
        meta.update(factor=f)
    elif scenario == "dead":
        n = max(1, int(round(float(ic["dead"]["frac"]) * C)))
        ch = torch.randperm(C, generator=g)[:n].sort().values
        x[onset:stop, ch] = 0
        meta.update(channels=ch.tolist())
    elif scenario == "swap":
        n = max(2, int(round(float(ic["swap"]["frac"]) * C)))
        ch = torch.randperm(C, generator=g)[:n]
        perm = torch.arange(C)
        perm[ch] = ch[torch.randperm(n, generator=g)]
        x[onset:stop] = seg[:, perm]
        meta.update(perm=perm.tolist())
    elif scenario == "day_boundary":
        if pre is None:
            raise ValueError("day_boundary için ÖN oturumu gerekli")
        if pre.x.shape[1] != C:
            raise ValueError("ÖN oturumunun kanal sayısı farklı (KR-052 hizalaması gerekli)")
        k = min(m, pre.x.shape[0])
        x[onset: onset + k] = pre.x[:k].to(x.dtype)
        y[onset: onset + k] = pre.y[:k]
        meta.update(pre=pre.name, steps=k)
    elif scenario == "behavior":
        w = max(1, int(round(float(ic["behavior"]["window_s"]) * 1000.0 / dt_ms)))
        nw = m // w
        if nw >= 2:
            sp = s.y[onset: onset + nw * w].norm(dim=1).reshape(nw, w).mean(1)
            fast = torch.nonzero(sp >= sp.median()).flatten()
            pick = fast[torch.randint(len(fast), (nw,), generator=g)]
            idx = (pick.view(-1, 1) * w + torch.arange(w).view(1, -1)).flatten() + onset
            x[onset: onset + nw * w] = s.x[idx]
            y[onset: onset + nw * w] = s.y[idx]
            meta.update(windows=nw, speed_ratio=float(sp[pick].mean() / sp.mean().clamp(min=1e-9)))
    return replace(s, x=x, y=y, name=f"{s.name}+{scenario}{seed}"), meta
