"""V9 duman koşusu: sentetik oturumlarla tüm faz betiklerini uçtan uca, küçük ayarlarla çalıştırır.

Gerçek veri gerektirmez. `--out` altında: Indy rollerinin bir alt kümesi için sentetik önbellek (Poisson-LDS; günler
arası kanal kazancı kayması gün aralığıyla büyür) ve görev durumu, #14 augmentation'lı M ön-eğitimi (1 epoch),
ardından F1 → F0 → F2 → F3 → F4 → F5 → F6 (ön kayıtla) → F7 ve tablolar. Sayılar anlamsızdır; yalnız kodun
çalıştığını gösterir (KV8: duman sonuçları karar için kullanılmaz).

    uv run python scripts/v9_smoke.py --out <geçici klasör>
"""

import argparse
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
C = 16
PRE = ["indy_20160420_01", "indy_20160426_01"]
DAY0 = "indy_20160622_01"
TUNE = ["indy_20160624_03", "indy_20161014_04"]
TEST = ["indy_20160630_01"]


def synth(name: str, n: int, seed: int, gap_days: int) -> tuple[dict, dict]:
    g = torch.Generator().manual_seed(4321)
    Cp = torch.randn(C, 3, generator=g) * 0.6
    drift = torch.randn(C, generator=g) * 0.3                                # günler arası kazanç yönü
    gs = torch.Generator().manual_seed(seed)
    th = 2 * math.pi * 1.5 * 0.004
    A = torch.tensor([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 0.999]]) * 0.998
    h = torch.zeros(n, 3)
    x = torch.zeros(3)
    for t in range(n):
        x = A @ x + 0.08 * torch.randn(3, generator=gs)
        h[t] = x
    lam = torch.exp(h @ Cp.T + math.log(0.06) + drift * min(1.0, abs(gap_days) / 120.0))
    counts = torch.poisson(lam, generator=gs).clamp(max=255).to(torch.uint8)
    vel = h[:, :2] * 40.0                                                    # mm/s
    pos = torch.cumsum(vel * 0.004, 0)
    tgt = pos.clone()
    for s in range(0, n, 500):                                               # hedef: 2 s sonraki konum
        tgt[s: s + 500] = pos[min(n - 1, s + 499)]
    cache = {"x": counts, "y": vel, "val_start": int(0.7 * n), "test_start": int(0.85 * n), "n_raw": n,
             "first_train": 0, "chan_names": [f"M1 {i + 1:03d}" for i in range(C)]}
    return cache, {"pos": pos, "target": tgt}


def run(cmd: list[str], log: Path) -> None:
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                            env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"}).returncode
    print(f"[{'tamam' if rc == 0 else 'HATA'}] {Path(cmd[2]).name} {' '.join(cmd[3:6])}  {time.time() - t0:.0f} s", flush=True)
    if rc != 0:
        print(log.read_text(encoding="utf-8")[-4000:])
        raise SystemExit(rc)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--keep", action="store_true")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(a.out).resolve()
    if out.exists() and not a.keep:
        shutil.rmtree(out)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    from datetime import date
    d0 = date(2016, 6, 22)
    for i, n in enumerate(PRE + [DAY0] + TUNE + TEST):
        dd = date(int(n[5:9]), int(n[9:11]), int(n[11:13]))
        c, t = synth(n, 40000 if n == DAY0 else 25000, 10 + i, (dd - d0).days)
        torch.save(c, cache / f"{n}_b4_s4_r0.8.pt")
        torch.save(t, cache / f"{n}_b4_s4_r0.8_task.pt")
    py = [sys.executable]
    s = ["--set", f"data.cache_dir={cache.as_posix()}", f"experiment.log_dir={(out / 'runs').as_posix()}",
         f"v9.refs_dir={(out / 'refs').as_posix()}", f"v9.gates_dir={(out / 'gates').as_posix()}",
         "primates={indy: [%s, %s]}" % (DAY0, TEST[0]), "tune_primates={indy: [%s]}" % ", ".join(TUNE),
         "pre_primates={indy: [%s]}" % ", ".join(PRE), "ext_primates={indy: []}",
         "backbone.N=40", "readout.taus_ms=[16.0, 64.0]", "v9.burnin_ms=1000.0",
         "v9.wm.q_grid=[3]", "v9.wm.step_grid_ms=[20.0]", "v9.wm.q=3", "v9.wm.em_iters=3", "v9.wm.glm_iters=8",
         "v9.readout.k=4", "v9.readout.k_grid=[4, 8]", "v9.readout.n_drift=2", "v9.readout.pc_fit_s=6.0",
         "v9.readout.pre_fit_s=6.0", "v9.readout.sb_batch_s=4.0", "v9.sensor.calib_max_s=20.0", "v9.sensor.max_pairs=2",
         "v9.sensor.boot=20", "v9.sensor.intra_window_s=4.0", "v9.sensor.fa_window_s=10.0", "v9.g0.q_window_s=4.0",
         "v9.coral.window_s=4.0", "v9.coral.refit_s=2.0", "v9.inject.seeds=[0]", "v9.inject.pre_days=1",
         "v9.sim.seconds=4.0", "v9.sim.curve_seconds=2.0", "v9.sim.offline_seconds=2.0", "v9.sim.users=[plm]",
         "v9.sim.visual_delay_ms=[100.0]", "v9.sim.drift=[none, rate_drop]", "v9.sim.gain_curve=[0.5, 1.0, 2.0]",
         "v9.sim.smooth_curve_ms=[0.0, 50.0, 200.0]", "bocpd.temper_grid=[0.1, 1.0]", "v6.electrode.n_channels=4",
         "v9.dom.warm_s=1.0", "train.eval_burnin_ms=500.0"]
    log = out / "smoke.log"
    cfg9 = "configs/v2_v9.yaml"
    run(py + ["experiments/v2_pretrain.py", "--config", "configs/v2_pretrain_v9.yaml", "--primates", "indy",
              "--seeds", "100", "--stages", "multiday", "--epochs", "1"] + s, log)
    runs = sorted((out / "runs").glob("*_v2_pretrain_v9_*"))
    assert runs and any(runs[-1].glob("multiday_indy_seed100.pt")), "ön-eğitim checkpoint'i yok"
    R = ["--runs", str(runs[-1])]
    run(py + ["experiments/v2_v9_wm.py", "--config", cfg9, "--primates", "indy"] + s, log)
    run(py + ["scripts/v9_f0_diagnose.py", "--config", cfg9, "--primates", "indy", "--seeds", "100", "--max-s", "30"] + R + s, log)
    run(py + ["experiments/v2_v9_inject.py", "--config", cfg9, "--primates", "indy", "--seeds", "100"] + R + s, log)
    run(py + ["experiments/v2_v9_sensor.py", "--config", cfg9, "--primates", "indy", "--seeds", "100"] + R + s, log)
    run(py + ["experiments/v2_v9.py", "--config", cfg9, "--phase", "f4", "--primates", "indy", "--seeds", "100"] + R + s, log)
    run(py + ["experiments/v2_v9.py", "--config", cfg9, "--phase", "f5", "--primates", "indy", "--seeds", "100"] + R + s, log)
    pre = out / "gates" / "v2_v9_prereg.yaml"
    assert pre.exists(), "ön kayıt dosyası yazılmadı"
    shutil.copy(pre, out / "v2_v9_prereg.yaml")
    run(py + ["experiments/v2_v9.py", "--config", str(out / "v2_v9_prereg.yaml"), "--phase", "f6", "--protocol", "test",
              "--primates", "indy", "--seeds", "100"] + R, log)
    run(py + ["experiments/v2_v9_bf_stress.py", "--config", cfg9, "--primates", "indy", "--seeds", "100"] + R + s
        + ["v9.bf_stress.max_s=6.0", "v9.bf_stress.return_dayk_s=3.0", "v9.bf_stress.return_day0_s=3.0"], log)
    run(py + ["experiments/v2_v9_sim.py", "--config", cfg9, "--primates", "indy", "--seeds", "100"] + R + s, log)
    f5 = sorted((out / "runs").glob("*_f5_*"))[-1]
    run(py + ["scripts/make_tables_v9.py", "--runs", str(f5), "--config", cfg9, "--out", str(out / "tables"),
              "--n-boot", "50"], log)
    print("DUMAN TAMAM:", out)


if __name__ == "__main__":
    main()
