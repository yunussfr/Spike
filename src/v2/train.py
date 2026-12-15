"""Çevrimdışı eğitim döngüsü (ARCHITECTURE.md §12.8): train pencereleri, AdamW + cosine, RMSE + λ·L_homeo.

Model seçimi val R² ile (her `eval_every` epoch'ta akış değerlendirmesi, `stream_predict`); test bu modülde hiç görülmez.
"""

import copy
import gc
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from src.data.primate import Session
from src.v2.augment import AugSpec, augment_windows
from src.v2.backbone import homeostatic_loss
from src.v2.data import gather_windows, ms_to_steps, train_window_starts
from src.v2.encoder import SpikeEncoderV2
from src.v2.model import V2Model, stream_predict

Metric = Callable[[torch.Tensor, torch.Tensor], float]                    # (tahmin [n, D], hedef [n, D]) → skor


@dataclass
class Prepared:
    """Bir oturumun cihazdaki kodlanmış girdisi ve standartlaştırılmış hedefi."""
    session: Session
    x: torch.Tensor                       # [n, C] x_norm
    y: torch.Tensor                       # [n, D] standart hedef
    y_mu: torch.Tensor                    # [D]
    y_sd: torch.Tensor                    # [D]
    starts: torch.Tensor                  # [W] train pencere başlangıçları
    z0: torch.Tensor | None = None        # [C] sıfır sayımın x_norm'u (ölü kanal dedektörü, augmentation; KR-049)
    z: torch.Tensor | None = None         # [n, C] kırpma öncesi z-skoru (V9, §12.22; keep_raw)
    counts: torch.Tensor | None = None    # [n, C] ham sayımlar (V9 sensörü, WM Poisson okuması; keep_raw)
    zc0: torch.Tensor | None = None       # [C] sıfır sayımın kırpma öncesi z'si (V9 ölü kanal; keep_raw)


def prepare_session(cfg: dict[str, Any], s: Session, device: torch.device, stats_from: Session | None = None,
                    keep_raw: bool = False) -> Prepared:
    """Kodlayıcı ve hedef istatistikleri `stats_from`'un train diliminden (varsayılan: s'nin kendisi).

    Günler arası değerlendirmede Day-k oturumu Day-0'ın istatistikleriyle kodlanır (Day-k'ye uyum yok).
    keep_raw (V9): kırpma öncesi z [n, C] ve ham sayımlar [n, C] de tutulur (aynı Day-0 istatistikleriyle).
    """
    ref = stats_from or s
    tr = ref.split("train")
    enc = SpikeEncoderV2.from_config(cfg, s.D_in)
    enc.fit(ref.x[tr])                                                       # KV6: yalnızca train
    if cfg["train"]["target_norm"]:
        mu, sd = ref.y[tr].mean(0), ref.y[tr].std(0)
    else:
        mu, sd = torch.zeros(s.y.shape[1]), torch.ones(s.y.shape[1])
    p = Prepared(s, enc.normalize(s.x).to(device), ((s.y - mu) / sd).to(device), mu.to(device), sd.to(device),
                 train_window_starts(s, cfg), enc.normalize(torch.zeros(1, s.D_in))[0].to(device))
    if keep_raw:
        p.z = enc.zscore(s.x).to(device)                                     # [n, C]
        p.counts = s.x.float().to(device)                                    # [n, C]
        p.zc0 = enc.zscore(torch.zeros(1, s.D_in))[0].to(device)             # [C]
    return p


@dataclass
class TrainResult:
    best_val: float
    best_epoch: int
    epochs_run: int
    sec_per_epoch: float
    state: dict[str, torch.Tensor]
    history: list[dict[str, float]] = field(default_factory=list)


def evaluate(model: V2Model, p: Prepared, part: str, cfg: dict[str, Any], metric: Metric) -> dict[str, float]:
    """Dilimin akış tahmini → skor (ham hız ölçeğinde) ve alt-popülasyon ateşleme oranları."""
    t = cfg["train"]
    sl = p.session.split(part)
    burnin = ms_to_steps(t["eval_burnin_ms"], cfg["time"]["dt_ms"])
    pred, rate = stream_predict(model, p.x, sl.start, sl.stop, t["eval_streams"], burnin, t["eval_graph_chunk"])
    y_hat = pred * p.y_sd + p.y_mu
    y = p.y[sl] * p.y_sd + p.y_mu
    h = model.backbone.half
    return {"r2": metric(y_hat.cpu(), y.cpu()), "rate_fast": float(rate[:h].mean()), "rate_slow": float(rate[h:].mean()),
            "rate_min_neuron": float(rate.min()), "rate_max_neuron": float(rate.max())}


class TrainStep:
    """Bir eğitim adımı (ileri + BPTT + kırpma + AdamW). CUDA'da `cuda_graph: true` iken tüm adım bir kez
    CUDA Graph olarak yakalanır ve her batch'te yeniden oynatılır (Windows'ta çekirdek başlatma yükü ~25× azalır).

    Yakalanan grafik sabit batch boyutu ister; bu yüzden epoch'un son eksik batch'i atlanır (`drop_last`).
    Dropout her oynatmada yeni rastgele maske üretir (grafik-güvenli RNG).
    """

    def __init__(self, model: V2Model, cfg: dict[str, Any], epochs: int, B: int, L: int, C: int, D: int,
                 device: torch.device) -> None:
        t, h = cfg["train"], cfg["backbone"]["homeostasis"]
        self.model, self.B, self.clip = model, B, t["grad_clip"]
        self.f_min, self.f_max = h["f_min"], h["f_max"]
        self.lam = h["loss_weight"] if model.backbone.spiking else 0.0      # KV7: tau_gru muaf
        self.graph = bool(t["cuda_graph"]) and device.type == "cuda"
        lr = torch.tensor(t["lr"], device=device) if self.graph else t["lr"]
        params = [p for p in model.parameters() if p.requires_grad]          # V8 `readout` ince ayarı: omurga donuk
        if not params:
            raise ValueError("eğitilecek parametre yok")
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=t["weight_decay"], capturable=self.graph)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=epochs)
        self.sx = torch.zeros(B, L, C, device=device)                       # [B, L, C] sabit girdi tamponu
        self.sy = torch.zeros(B, L, D, device=device)
        self.g: torch.cuda.CUDAGraph | None = None
        self.n_warm = t["graph_warmup"]

    def _eager(self) -> torch.Tensor:
        self.model.reset_state(self.B)                                       # her pencere yeni dizi (KV6)
        pred, rate = self.model(self.sx)
        loss = torch.sqrt(((pred - self.sy) ** 2).mean() + 1e-6)
        if self.lam:
            loss = loss + self.lam * homeostatic_loss(rate, self.f_min, self.f_max)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        return loss.detach()

    def __call__(self, xb: torch.Tensor, yb: torch.Tensor) -> float:
        self.sx.copy_(xb)
        self.sy.copy_(yb)
        if not self.graph:
            self.opt.zero_grad(set_to_none=True)
            return float(self._eager())
        if self.g is None and self.n_warm > 0:                               # ısınma adımları gerçek eğitim adımıdır
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self.opt.zero_grad(set_to_none=True)
                loss = self._eager()
            torch.cuda.current_stream().wait_stream(s)
            self.n_warm -= 1
            return float(loss)
        if self.g is None:
            release_graph_memory()                                           # önceki grafların havuzları boşalsın
            self.opt.zero_grad(set_to_none=True)
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                self.static_loss = self._eager()
        self.g.replay()
        return float(self.static_loss)

    def release(self) -> None:
        """Grafı ve grafın havuzunda duran tensörleri (gradyanlar, kayıp) bırakır. Uzun süreçte birçok graf
        yaratılıp yok edilince Windows'ta replay sırasında erişim ihlali görüldü (KR-040 notu)."""
        if self.g is None:
            return
        torch.cuda.synchronize()
        self.model.zero_grad(set_to_none=True)
        self.g, self.static_loss = None, None
        release_graph_memory()


def set_finetune_mode(model: V2Model, mode: str) -> None:
    """İnce ayar biçimi (§12.8 Aşama 1b, KR-051). full: tüm parametreler eğitilir; readout: omurga donuk
    (`requires_grad=False`), yalnız okuma başlıkları eğitilir. Eğitimden sonra `full` ile geri alınır."""
    if mode not in ("full", "readout"):
        raise ValueError(f"multiday.finetune: full | readout, verilen {mode!r}")
    for prm in model.backbone.parameters():
        prm.requires_grad_(mode == "full")


def release_graph_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()


def pool(ps: list[Prepared]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oturumları uç uca ekler; pencere başlangıçları kaydırılır. Her pencere kendi oturumunun train diliminde
    kaldığı için oturum sınırını aşmaz. → x [Σn, C], y [Σn, D], starts [ΣW]"""
    if len(ps) == 1:
        return ps[0].x, ps[0].y, ps[0].starts
    offs = torch.tensor([0] + [len(p.x) for p in ps[:-1]]).cumsum(0)
    return (torch.cat([p.x for p in ps]), torch.cat([p.y for p in ps]),
            torch.cat([p.starts + int(o) for p, o in zip(ps, offs)]))


def pool_z0(ps: list[Prepared]) -> tuple[torch.Tensor, torch.Tensor]:
    """`pool` ile aynı sırada: oturum sonu indeksleri [S] (birleşik x'te) ve oturumların sıfır kodu z0 [S, C]."""
    ends = torch.tensor([len(p.x) for p in ps]).cumsum(0)
    if any(p.z0 is None for p in ps):
        raise ValueError("augmentation için Prepared.z0 gerekli (prepare_session)")
    return ends, torch.stack([p.z0 for p in ps])


def _save_resume(path: Path, payload: dict[str, Any]) -> None:
    """Epoch sonu devam durumunu atomik olarak yazar (kesinti güvenliği)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _cpu_state(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in sd.items()}


def _move_optimizer_state(opt: torch.optim.Optimizer, sched: torch.optim.lr_scheduler.LRScheduler,
                          device: torch.device, use_graph: bool) -> None:
    """Yüklenen AdamW ve zamanlayıcı durum tensörlerini (capturable step ve GPU lr dahil) hedef cihaza taşır."""
    for state in opt.state.values():
        for k, v in list(state.items()):
            if torch.is_tensor(v):
                state[k] = v.to(device)
    for group in opt.param_groups:
        lr = group["lr"]
        if use_graph:
            group["lr"] = lr.to(device) if torch.is_tensor(lr) else torch.tensor(float(lr), device=device)
        elif torch.is_tensor(lr):
            group["lr"] = float(lr.item())
    if hasattr(sched, "base_lrs"):
        sched.base_lrs = [
            (v.to(device) if torch.is_tensor(v) else torch.tensor(float(v), device=device)) if use_graph
            else (float(v.item()) if torch.is_tensor(v) else float(v))
            for v in sched.base_lrs
        ]
    if hasattr(sched, "_last_lr"):
        sched._last_lr = [
            (v.to(device) if torch.is_tensor(v) else torch.tensor(float(v), device=device)) if use_graph
            else (float(v.item()) if torch.is_tensor(v) else float(v))
            for v in sched._last_lr
        ]


def train_model(model: V2Model, ps: Prepared | list[Prepared], cfg: dict[str, Any], seed: int, metric: Metric,
                epochs: int | None = None, log: Callable[[dict[str, float]], None] | None = None,
                resume_path: Path | None = None) -> TrainResult:
    """Bir ya da birden çok oturumun (aynı kanal sayısı) train pencereleriyle eğitir.

    Val R² her `eval_every` epoch'ta ve son epoch'ta ölçülür (çok oturumda oturumların ortalaması); en iyi
    değerlendirme durumu geri yüklenir. `patience`: en iyi değerlendirmeden bu yana geçen epoch sayısı.
    `resume_path` verilirse her epoch sonunda model, optimizer, zamanlayıcı ve rastgelelik durumu kaydedilir;
    dosya zaten varsa kaldığı epoch'tan devam edilir.
    """
    ps = [ps] if isinstance(ps, Prepared) else ps
    t = cfg["train"]
    epochs = epochs or t["epochs"]
    L = ms_to_steps(cfg["windows"]["length_ms"], cfg["time"]["dt_ms"])
    x, y, starts = pool(ps)
    aug = AugSpec.from_config(cfg)
    if aug.enabled:
        ends, z0s = pool_z0(ps)
    B = min(t["batch"], len(starts))
    trainer = TrainStep(model, cfg, epochs, B, L, x.shape[1], y.shape[1], x.device)
    gen = torch.Generator().manual_seed(seed)

    start_ep = 0
    best, best_ep, best_state, hist, sec = -float("inf"), -1, None, [], []
    stopped = False
    if resume_path is not None and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        trainer.opt.load_state_dict(ckpt["optimizer"])
        trainer.sched.load_state_dict(ckpt["scheduler"])
        _move_optimizer_state(trainer.opt, trainer.sched, x.device, trainer.graph)
        gen.set_state(ckpt["gen_state"])
        torch.set_rng_state(ckpt["torch_rng_state"])
        if x.device.type == "cuda" and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"], x.device)
        start_ep = int(ckpt["epoch"])
        best = float(ckpt["best"])
        best_ep = int(ckpt["best_ep"])
        best_state = ckpt["best_state"]
        hist = list(ckpt["hist"])
        sec = list(ckpt["sec"])
        stopped = bool(ckpt.get("stopped", False))

    for ep in range(start_ep, epochs):
        if stopped:
            break
        t0 = time.time()
        model.train()
        order = starts[torch.randperm(len(starts), generator=gen)]
        tot, nb = 0.0, 0
        for i in range(0, len(order) - B + 1, B):                            # drop_last: sabit batch (TrainStep)
            st = order[i: i + B].to(x.device)
            xb = gather_windows(x, st, L)                                    # [B, L, C]
            if aug.enabled:                                                  # §12.19: yalnızca eğitim penceresi
                sid = torch.searchsorted(ends, order[i: i + B], right=True)  # pencerenin oturumu
                xb = augment_windows(xb, z0s[sid.to(z0s.device)], aug, gen)
            tot += trainer(xb, gather_windows(y, st, L))                     # [B, L, C], [B, L, D]
            nb += 1
        trainer.sched.step()
        train_sec = time.time() - t0
        sec.append(train_sec)
        row: dict[str, float] = {"epoch": ep, "loss": tot / nb, "train_sec": train_sec}
        last = ep == epochs - 1
        if (ep + 1) % t["eval_every"] == 0 or last:
            evs = [evaluate(model, p, "val", cfg, metric) for p in ps]
            r2 = sum(e["r2"] for e in evs) / len(evs)
            row.update(val_r2=r2, eval_sec=time.time() - t0 - train_sec,
                       **{f"val_{k}": sum(e[k] for e in evs) / len(evs) for k in evs[0] if k != "r2"})
            if len(ps) > 1:
                row.update({f"val_r2_{p.session.name}": e["r2"] for p, e in zip(ps, evs)})
            if r2 > best:
                best, best_ep = r2, ep
                best_state = _cpu_state(model.state_dict())
        hist.append(row)
        if log:
            log(row)
        stopped = ep - best_ep >= t["patience"] and "val_r2" in row
        if resume_path is not None:
            _save_resume(resume_path, {
                "epoch": ep + 1,
                "model": _cpu_state(model.state_dict()),
                "optimizer": trainer.opt.state_dict(),
                "scheduler": trainer.sched.state_dict(),
                "gen_state": gen.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(x.device) if x.device.type == "cuda" else None,
                "best": best,
                "best_ep": best_ep,
                "best_state": best_state,
                "hist": hist,
                "sec": sec,
                "stopped": stopped,
            })
        if stopped:
            break
    trainer.release()
    model.load_state_dict(best_state)
    return TrainResult(best, best_ep, len(hist), sum(sec) / max(1, len(sec)), best_state, hist)
