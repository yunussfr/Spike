"""Faz V9 Colab defterlerini üretir (notebooks/v9_*.ipynb). Defterler bu betikten yeniden üretilir; elle düzenleme
yerine burayı değiştir.

    uv run python notebooks/make_v9_notebooks.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def nb(cells: list[dict], gpu: bool = True) -> dict:
    meta = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"}}
    if gpu:
        meta.update(accelerator="GPU")
        meta["colab"]["gpuType"] = "L4"
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}


GPU = code('''
!nvidia-smi
import sys, torch
print(sys.version)
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
assert torch.cuda.is_available(), "GPU yok: Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU (L4)"
''')

SETUP = code('''
from google.colab import drive
drive.mount("/content/drive")

import os, json, shutil, zipfile, pathlib, glob, subprocess, time
D = pathlib.Path(DRIVE_KLASOR)
assert (D / "spike_kod.zip").exists(), f"{D / 'spike_kod.zip'} yok: notebooks/README.md (V9) hazırlık adımı"
KOD = pathlib.Path("/content/Spike")
if KOD.exists():
    shutil.rmtree(KOD)
KOD.mkdir()
for f in ["spike_kod.zip", "spike_veri.zip"]:
    if (D / f).exists():
        with zipfile.ZipFile(D / f) as z:
            z.extractall(KOD)
os.chdir(KOD)
CACHE = KOD / "data/primate/cache"
CACHE.mkdir(parents=True, exist_ok=True)
DCACHE = D / "cache"
DCACHE.mkdir(exist_ok=True)
for p in DCACHE.glob("*.pt"):
    yerel = CACHE / p.name                             # Drive önbelleği esastır
    if not yerel.exists() or yerel.stat().st_size != p.stat().st_size:
        shutil.copy(p, yerel)
surum = json.loads((KOD / "KOD_SURUMU.json").read_text(encoding="utf-8"))
print("kod:", surum["commit"], "(kirli)" if surum["dirty"] else "(temiz)", "| paket:", surum["paket_zamani"])
print("önbellek:", len(list(CACHE.glob("*.pt"))), "dosya")
ENV = {**os.environ, "PYTHONFAULTHANDLER": "1", "PYTHONIOENCODING": "utf-8"}
_duman = bool(globals().get("DUMAN"))
KOK_CIKTI = pathlib.Path("/content/duman_v9") if _duman else D
ONLINE = KOK_CIKTI / "runs_v9_online"                  # tüm V9 faz koşuları
REFS, GATES, TABLO = KOK_CIKTI / "v9_refs", KOK_CIKTI / "gates", KOK_CIKTI / "v9_tablolar"
for p in (ONLINE, REFS, GATES, TABLO):
    p.mkdir(parents=True, exist_ok=True)
if _duman:                                             # duman koşusu Drive'ı kirletmez; mevcut referans / kapılar okunur
    for src_d, dst_d in ((D / "v9_refs", REFS), (D / "gates", GATES)):
        if src_d.exists():
            for fp in src_d.iterdir():
                if fp.is_file() and not (dst_d / fp.name).exists():
                    shutil.copy2(fp, dst_d / fp.name)
ISARET = ONLINE / "_bitti"
ISARET.mkdir(exist_ok=True)
ORTAK = [f"experiment.log_dir={ONLINE}", f"v9.refs_dir={REFS}", f"v9.gates_dir={GATES}"]
''')

DEPS = code('''
import torch as _t
_onceki = _t.__version__
!pip -q install pyyaml numpy pytest h5py neurobench==2.3.0
!python -c "import torch; from neurobench.metrics.workload import R2; print('neurobench tamam | torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
print('kurulumdan önceki torch:', _onceki, '(üstteki satırla aynı olmalı; farklıysa Çalışma zamanı → Oturumu yeniden başlat)')
!python -m pytest tests/v2/test_v9.py -q -x
''')

RUNNER = code('''
def egitim_kosulari(hayvan, backbone):
    """Omurga etiketi → checkpoint klasörleri (v8: V8 M kolu; v9aug: #14 augmentation'lı M)."""
    if backbone == "v8":
        k = sorted(glob.glob(str(D / "runs_v8" / f"*_v2_pretrain_v8_{hayvan}_seeds*")))
    elif backbone == "v9aug":
        k = sorted(glob.glob(str(D / "runs_v9" / f"*_v2_pretrain_v9_{hayvan}_seeds*")))
    else:
        raise ValueError(f"bilinmeyen omurga: {backbone!r} (izinli: 'v8', 'v9aug')")
    assert k, f"{backbone}: eğitim koşusu yok ({hayvan}) — önce v9_egitim.ipynb"
    return k


def adim(anahtar, betik, *args, config="configs/v2_v9.yaml", ortak=True, ek_set=(), deneme_sayisi=2):
    """Bir faz betiğini koşar; bitince _bitti/<anahtar> işareti (yeniden 'Tümünü çalıştır' biteni atlar)."""
    isaret = ISARET / anahtar
    if isaret.exists():
        print("[atla]", anahtar)
        kayit = isaret.read_text(encoding="utf-8").strip()
        return kayit if kayit and pathlib.Path(kayit).exists() else None
    for deneme in range(1, deneme_sayisi + 1):
        cmd = ["python", betik, "--config", config, *args]
        tum_set = [*(ORTAK if ortak else []), *ek_set]
        if tum_set:
            cmd += ["--set", *tum_set]
        log = ONLINE / f"log_{anahtar}_{deneme}.txt"
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV).returncode
        metin = log.read_text(encoding="utf-8", errors="replace")
        klas = [s.split("koşu klasörü:")[1].strip() for s in metin.splitlines() if "koşu klasörü:" in s]
        if klas and pathlib.Path(klas[-1]).exists():
            shutil.copy(KOD / "KOD_SURUMU.json", pathlib.Path(klas[-1]) / "KOD_SURUMU.json")   # KV8
        print(f"{anahtar} deneme {deneme}: çıkış {rc}, {(time.time() - t0) / 60:.1f} dk → {klas[-1] if klas else '-'}",
              flush=True)
        if rc == 0:
            isaret.write_text(klas[-1] if klas else "", encoding="utf-8")
            return klas[-1] if klas else None
        print(metin[-3000:])
    raise RuntimeError(f"{anahtar}: {deneme_sayisi} denemede de başarısız; log: {ONLINE}")


def kapi(ad, hayvan, backbone="v8"):
    etiket = ad if backbone == "v8" else f"{ad}_{backbone}"
    p = GATES / f"{etiket}_{hayvan}.md"
    print(p.read_text(encoding="utf-8") if p.exists() else f"{p.name} yok")


def son_klasor(desen):
    k = sorted(glob.glob(str(ONLINE / desen)))
    return k[-1] if k else None
''')


def write(name: str, cells: list[dict], gpu: bool = True) -> None:
    p = HERE / name
    p.write_text(json.dumps(nb(cells, gpu), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("[yazıldı]", p.name)


def veri() -> None:
    src = json.loads((HERE / "v8_veri.ipynb").read_text(encoding="utf-8"))
    cells = src["cells"]
    head = md('''
# Spike V9: veri (KR-055 AYAR oturumları)

**Ne yapar:** `configs/v2_v9.yaml`'ın tüm rol oturumlarının önbelleğini hazırlar (`HAYVANLAR = ["indy", "loco"]`).
Drive'da hazır olanlar atlanır; V8'in üstüne yeni olan yalnız Indy'nin 3 AYAR oturumudur (`indy_20160927_04`,
`indy_20161011_03`, `indy_20161206_02`; toplam ~455 MB). Sonra kanal hizalaması (KR-052) denetlenir.

**Çalışma zamanı:** CPU, yüksek RAM. Önce `notebooks/README.md` (V9) hazırlık adımı.
''')
    out = [head]
    for c in cells[1:]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and s.startswith("DRIVE_KLASOR"):
            s = s.replace('CONFIG = "configs/v2_v8.yaml"', 'CONFIG = "configs/v2_v9.yaml"')
            s = s.replace("DENETIMI_YENILE = False     # False: önbellekler, .mat'lar ve v8_audit.md Drive'da hazırsa hiçbir şey yapılmaz",
                          "DENETIMI_YENILE = False     # V9: denetim raporu yeniden yazılmaz; yalnız eksik önbellekler üretilir")
        if c["cell_type"] == "code" and "HEPSI_HAZIR = (" in s:
            s = s.replace('(not DENETIMI_YENILE and (D / "v8_audit.md").exists()\n               and all(',
                          '(not DENETIMI_YENILE\n               and all(')
        if c["cell_type"] == "code" and "audit_sessions.py" in s:
            continue                                                         # V9'da denetim raporu yok
        if c["cell_type"] == "markdown" and "Denetim" in s and ("audit" in s.lower() or "Adım 0" in s):
            continue
        s = s.replace("/content/v8_log", "/content/v9_log").replace("v8_veri.ipynb", "v9_veri.ipynb")
        s = s.replace("önbelleği, .mat'ı ve v8_audit.md Drive'da hazır", "önbelleği ve .mat'ı Drive'da hazır")
        s = "\n".join(ln for ln in s.splitlines() if "v8_audit" not in ln or "HEPSI_HAZIR" in ln)
        out.append(code(s) if c["cell_type"] == "code" else md(s))
    out.append(md('''
## Bitince

Kanal hizalaması tamam yazısını gördüysen `v9_egitim.ipynb` (`v8` + `v9aug`, iki hayvan) ve `v9_f0_f1.ipynb` ile devam et.
'''))
    write("v9_veri.ipynb", out, gpu=False)


def egitim() -> None:
    cells = [
        md('''
# Spike V9: omurga eğitimi (`v8` M + `v9aug` #14 M; iki hayvan)

**Ne yapar:** Seçilen hayvanlar (`HAYVANLAR`) ve omurgalar (`OMURGALAR`) için çoklu-gün M kolunu (`multiday`,
`finetune: full`) eğitir:
- `v8`: `configs/v2_pretrain_v8.yaml` → `Drive'ım/Spike_colab/runs_v8/` (V8 M omurgası; `_bitti/` işaretleri `v8_egitim.ipynb` ile uyumludur).
- `v9aug`: `configs/v2_pretrain_v9.yaml` → `Drive'ım/Spike_colab/runs_v9/` (#14 genişletilmiş augmentation: σ_g 0,3, küresel kazanç, ortak ofset, kanal takası).

Her `(omurga, hayvan, seed)` ayrı süreçte ve `--resume` ile koşar (KR-043); bağlantı koparsa yeniden **Tümünü çalıştır**
bitenleri `[atla]` ile geçer.

- `KIP = "ayar"`: seed 100–102 (F0–F5, F7 için). `KIP = "rapor"`: seed 0–4 (F6 için). `KIP = "hepsi"`: ikisi birden.
- Çalışma zamanı **GPU (L4)**; `v8` ve `v9aug` aynı GPU türünde eğitilmelidir.
'''),
        md("## 1. Ayarlar"),
        code('''
PLAN = {                           # hayvan → koşulacak omurgalar (tek tıkla hepsi sırayla; paralel kopyada tek anahtar bırak)
    "indy": ["v8", "v9aug"],
    "loco": ["v8"],
}
KIP = "rapor"                      # ayar (seed 100–102) | rapor (seed 0–4) | hepsi (ikisi birden)
DRIVE_KLASOR = "/content/drive/MyDrive/Spike_colab"
DUMAN = False                      # True: 1 epoch + tek seed deneme (çıktı /content/duman, Drive'a yazılmaz)
SEEDLER = ([100, 101, 102] if KIP == "ayar" else [0, 1, 2, 3, 4] if KIP == "rapor"
           else [100, 101, 102, 0, 1, 2, 3, 4])
if DUMAN:
    SEEDLER = SEEDLER[:1]
'''),
        md("## 2. GPU"), GPU, md("## 3. Drive, kod ve önbellek"), SETUP, md("## 4. Bağımlılıklar ve testler"), DEPS,
        md("## 5. Eğitim"),
        code('''
OMURGA_AYAR = {
    "v8":    ("configs/v2_pretrain_v8.yaml", "v2_pretrain_v8", "runs_v8", ["multiday.finetune=full"], "_multiday"),
    "v9aug": ("configs/v2_pretrain_v9.yaml", "v2_pretrain_v9", "runs_v9", [], ""),
}


def klasorler(log_dir, ad, hayvan, seed):
    return sorted(glob.glob(f"{log_dir}/*_{ad}_{hayvan}_seeds{seed}"), reverse=True)


for h, omurgalar in PLAN.items():
    for bb in omurgalar:
        assert bb in OMURGA_AYAR, f"bilinmeyen omurga: {bb!r}"
        cfg_yolu, ad, alt_klasor, ek_set, ek_isaret = OMURGA_AYAR[bb]
        log_dir = f"/content/duman/{alt_klasor}" if DUMAN else str(D / alt_klasor)
        os.makedirs(log_dir, exist_ok=True)
        e_isaret = pathlib.Path(log_dir) / "_bitti"
        e_isaret.mkdir(exist_ok=True)
        for seed in SEEDLER:
            isaret = e_isaret / f"{ad}_{h}_s{seed}{ek_isaret}"
            if isaret.exists():
                print(f"[atla] {bb} {h} seed {seed}")
                continue
            for deneme in (1, 2, 3):
                havuz = klasorler(log_dir, ad, h, seed)
                cmd = ["python", "experiments/v2_pretrain.py", "--config", cfg_yolu, "--primates", h,
                       "--seeds", str(seed), "--stages", "multiday", "--set",
                       f"experiment.log_dir={log_dir}", f"experiment.name={ad}", *ek_set]
                if seed < 100:
                    cmd.append("--report-test")
                if havuz:
                    cmd += ["--resume", *havuz]
                if DUMAN:
                    cmd += ["--epochs", "1"]
                log = pathlib.Path(log_dir) / f"log_{ad}_{h}_s{seed}{ek_isaret}_{deneme}.txt"
                t0 = time.time()
                with open(log, "w", encoding="utf-8") as f:
                    rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV).returncode
                yeni = klasorler(log_dir, ad, h, seed)
                if yeni:
                    shutil.copy(KOD / "KOD_SURUMU.json", pathlib.Path(yeni[0]) / "KOD_SURUMU.json")
                print(f"{bb} {h} seed {seed} deneme {deneme}: çıkış {rc}, {(time.time() - t0) / 60:.1f} dk → "
                      f"{yeni[0] if yeni else '-'}", flush=True)
                if rc == 0:
                    isaret.touch()
                    break
                print(log.read_text(encoding="utf-8")[-3000:])
            else:
                raise RuntimeError(f"{bb} {h} seed {seed}: 3 denemede de başarısız; log: {log_dir}")
print("BİTTİ:", PLAN, KIP, SEEDLER)
'''),
        md('''
## 6. Durma noktası

Day-0 val R²'yi `v8` ve `v9aug` arasında karşılaştır (Indy ≈ 0,77). `#14` (`v9aug`) bunu belirgin düşürdüyse
(ör. Indy < 0,74) sonraki fazlara geçmeden Claude'a getir.
'''),
        code('''
for h, omurgalar in PLAN.items():
    for bb in omurgalar:
        _, ad, alt_klasor, _, _ = OMURGA_AYAR[bb]
        log_dir = f"/content/duman/{alt_klasor}" if DUMAN else str(D / alt_klasor)
        print(f"\\n========== {h} / {bb} ({alt_klasor}) ==========")
        for s in SEEDLER:
            for k in klasorler(log_dir, ad, h, s):
                t = pathlib.Path(k) / "table.md"
                print(pathlib.Path(k).name, sorted(p.name for p in pathlib.Path(k).glob("*.pt")))
                if t.exists():
                    print(t.read_text(encoding="utf-8"))
'''),
    ]
    write("v9_egitim.ipynb", cells)


def phase_nb(name: str, title: str, intro: str, settings: str, body: list[dict], stop: str) -> None:
    cells = [md(f"# {title}\n\n{intro}"), md("## 1. Ayarlar"), code(settings), md("## 2. GPU"), GPU,
             md("## 3. Drive, kod ve önbellek"), SETUP, md("## 4. Bağımlılıklar ve V9 testleri"), DEPS,
             md("## 5. Yardımcılar"), RUNNER] + body + [md(f"## Durma noktası\n\n{stop}")]
    write(name, cells)


SET_TUNE = '''
HAYVANLAR = ["indy", "loco"]       # indy, loco — tek hayvan için ör. ["indy"] veya ["loco"]
OMURGALAR = ["v8", "v9aug"]        # v8 (V8 M) | v9aug (#14 M) — tek omurga için ör. ["v8"]
DRIVE_KLASOR = "/content/drive/MyDrive/Spike_colab"
SEEDLER = [100, 101, 102]          # ayar seed'leri (yalnız AYAR / Day-0 / ÖN; test yok)
DUMAN = False                      # True: tek seed, çıktı /content/duman_v9 (karar için kullanılmaz)
if DUMAN:
    SEEDLER = SEEDLER[:1]
S = [str(s) for s in SEEDLER]
'''


def main() -> None:
    veri()
    egitim()
    phase_nb("v9_f0_f1.ipynb", "Spike V9: F0 teşhis + F1 Beyincik-WM (K0, K1)",
             "**Ne yapar:** F1 Beyincik-WM'yi her hayvan için Day-0'da uydurur ve seçer (omurgadan bağımsız; K1, "
             "kalırsa FB1 statik FA), sonra her omurga × hayvan için F0 teşhisini koşar (işaretli kanal kayması ve "
             "enerji körlüğü, λ_max/tr(R), NLMS / NLMS-dc taraması, gün istatistikleri, davranış sızıntısı; K0). "
             "Test oturumlarına dokunulmaz. Çalışma zamanı **GPU (L4)**.",
             SET_TUNE, [
                 md("## 6. F1 — Beyincik-WM (yalnız Day-0, omurgadan bağımsız)"),
                 code('for h in HAYVANLAR:\n'
                      '    adim(f"f1_wm_{h}", "experiments/v2_v9_wm.py", "--primates", h)\n'
                      '    kapi("K1", h)'),
                 md("## 7. F0 — teşhis"),
                 code('for bb in OMURGALAR:\n'
                      '    for h in HAYVANLAR:\n'
                      '        adim(f"f0_{h}_{bb}", "scripts/v9_f0_diagnose.py", "--primates", h, "--seeds", *S,\n'
                      '             "--backbone-tag", bb, "--runs", *egitim_kosulari(h, bb))\n'
                      '        kapi("K0", h, bb)'),
             ], "K0 ve K1 raporlarını (Drive'ım/Spike_colab/gates/) Claude'a getir. K1 kaldıysa FB1 otomatik "
                "kaydedildi; K0 kaldıysa referans istatistikleri birlikte gözden geçirilir.")
    phase_nb("v9_f2_f3.ipynb", "Spike V9: F2 enjeksiyon + F3 sensör (K2, K3)",
             "**Ne yapar:** Her omurga × hayvan için F2: Day-0 val ve ÖN günlerine bilinen bozulmalar (kazanç / ofset "
             "yürüyüşü, oran düşüşü, ölü kanal, kimlik takası, gün sınırı, davranış sızıntısı); G0 / G1 / G2'nin Day-0 "
             "bedeli, kurtarması, çöküşü (K2). F3: bir-günü-referans eşlemesiyle sensör kalibrasyonu (`v9_refs/sensor_*`), "
             "AYAR'da karar ilgisi (AUROC), a*_m (K3). **Önce:** `v9_f0_f1.ipynb` bitmiş olmalı.",
             SET_TUNE, [
                 md("## 6. F2 — enjeksiyon"),
                 code('for bb in OMURGALAR:\n'
                      '    for h in HAYVANLAR:\n'
                      '        adim(f"f2_{h}_{bb}", "experiments/v2_v9_inject.py", "--primates", h, "--seeds", *S,\n'
                      '             "--backbone-tag", bb, "--runs", *egitim_kosulari(h, bb))\n'
                      '        kapi("K2", h, bb)'),
                 md("## 7. F3 — sensör kalibrasyonu"),
                 code('for bb in OMURGALAR:\n'
                      '    for h in HAYVANLAR:\n'
                      '        adim(f"f3_{h}_{bb}", "experiments/v2_v9_sensor.py", "--primates", h, "--seeds", *S,\n'
                      '             "--backbone-tag", bb, "--runs", *egitim_kosulari(h, bb))\n'
                      '        kapi("K3", h, bb)'),
             ], "K2 ve K3'ü Claude'a getir. Kalan kapının geri dönüşü (K2: G0'da dur, K3: kapısız) sonraki fazlarda "
                "`v9.fallback: auto` ile kendiliğinden uygulanır; yine de KR ile kayda geçirilir.")
    SET_F45 = '''
PLAN = {                           # indy: v8 + v9aug, loco: yalnız v8 — tek tıkla hepsi sırayla koşar
    "indy": ["v8", "v9aug"],
    "loco": ["v8"],
}
DRIVE_KLASOR = "/content/drive/MyDrive/Spike_colab"
SEEDLER = [100, 101, 102]          # ayar seed'leri (yalnız AYAR / Day-0 / ÖN; test yok)
DUMAN = False                      # True: tek seed, çıktı /content/duman_v9 (karar için kullanılmaz)
if DUMAN:
    SEEDLER = SEEDLER[:1]
S = [str(s) for s in SEEDLER]
F5_PASSES = ["main"]               # ["main"]: bug düzeltmesi sonrası hızlı F5 yenileme; None: tüm geçişler
'''
    phase_nb("v9_f4_f5.ipynb", "Spike V9: F4 okuma + F5 entegrasyon (K4, K5, ön kayıt)",
             "**Ne yapar:** `PLAN` içindeki her `(hayvan, omurga)` çifti için otomatik sırayla F4 (daha önce "
             "bittiyse `[atla]`) ve düzeltilmiş F5 (`f5r`: `P9/C9` fallback + `G0L/D9L` `c_phi` düzeltmesi) koşar; "
             "Indy'de `v8` + `v9aug`, Loco'da yalnız `v8` çalışır. Sonda birleşik tablo ve ön kayıt dosyası üretilir. "
             "**Önce:** `v9_f2_f3.ipynb` bitmiş olmalı.",
             SET_F45, [
                 md("## 6. F4 — okuma"),
                 code('for h, omurgalar in PLAN.items():\n'
                      '    for bb in omurgalar:\n'
                      '        adim(f"f4_{h}_{bb}", "experiments/v2_v9.py", "--phase", "f4", "--protocol", "tune",\n'
                      '             "--primates", h, "--seeds", *S, "--backbone-tag", bb, "--runs", *egitim_kosulari(h, bb))\n'
                      '        kapi("K4", h, bb)'),
                 md("## 7. F5 — entegrasyon (düzeltilmiş)"),
                 code('f5_klasorler = []\n'
                      'ek_pass = ["--passes", *F5_PASSES] if F5_PASSES else []\n'
                      'for h, omurgalar in PLAN.items():\n'
                      '    for bb in omurgalar:\n'
                      '        k = adim(f"f5r_{h}_{bb}", "experiments/v2_v9.py", "--phase", "f5", "--protocol", "tune",\n'
                      '                 "--primates", h, "--seeds", *S, "--backbone-tag", bb, *ek_pass,\n'
                      '                 "--runs", *egitim_kosulari(h, bb))\n'
                      '        if k:\n'
                      '            f5_klasorler.append(k)\n'
                      '        kapi("K5", h, bb)'),
                 md("## 8. Tablolar"),
                 code('hedef_n = sum(len(v) for v in PLAN.values())\n'
                      'kl = f5_klasorler or sorted(glob.glob(str(ONLINE / "*_v2_v9_f5_tune_val_*")))[-hedef_n:]\n'
                      'etiket = "-".join(PLAN)\n'
                      'cikis = TABLO / f"f5r_{etiket}"\n'
                      'subprocess.run(["python", "scripts/make_tables_v9.py", "--runs", *kl, "--out", str(cikis),\n'
                      '                "--title", f"Faz V9 F5 (düzeltilmiş) {etiket}"], env=ENV, check=True)\n'
                      'print((cikis / "table_v9.md").read_text(encoding="utf-8")[:12000])\n'
                      'for ad_p in ("v2_v9_prereg.yaml", "v2_v9_prereg_v9aug.yaml"):\n'
                      '    pre = GATES / ad_p\n'
                      '    print("ön kayıt:", pre, "var" if pre.exists() else "YOK")'),
             ], "K4, K5 ve F5r tablosunu Claude'a getir. Ön kayıt dosyasının hash'i doğrulandıktan sonra "
                "`v9_egitim.ipynb` (`KIP = \"rapor\"`) ve `v9_f6_test.ipynb`'ye geç (test tek seferdir).")
    phase_nb("v9_f6_test.ipynb", "Spike V9: F6 TEST / EK (tek sefer, ön kayıtla)",
             "**Ne yapar:** Ön kayıtlı config'le (`gates/v2_v9_prereg.yaml` → `configs/v2_v9_prereg.yaml`) TEST ya da EK "
             "oturumlarında rapor seed'leriyle `PLAN` içindeki tüm `(hayvan, omurga)` çiftlerini sırayla koşar "
             "(Indy `v8` + `v9aug`, Loco yalnız `v8`). **Önce:** F5 kararları KR'ye işlenmiş ve `v9_egitim.ipynb` "
             "`KIP = \"rapor\"` bitmiş olmalı.",
             '''
PLAN = {                           # indy: v8 + v9aug, loco: yalnız v8 — tek tıkla hepsi sırayla koşar
    "indy": ["v8", "v9aug"],
    "loco": ["v8"],
}
PROTOKOL = "test"                  # test | ext (EK ayrı tablo)
DRIVE_KLASOR = "/content/drive/MyDrive/Spike_colab"
SEEDLER = [0, 1, 2, 3, 4]          # rapor seed'leri (v9_egitim KIP = "rapor" gerekli)
S = [str(s) for s in SEEDLER]
''', [
                 md("## 6. Ön kayıt"),
                 code('omurgalar_tumu = {bb for vs in PLAN.values() for bb in vs}\n'
                      'pre = GATES / "v2_v9_prereg.yaml"\n'
                      'if not pre.exists() and len(omurgalar_tumu) == 1 and next(iter(omurgalar_tumu)) != "v8":\n'
                      '    pre = GATES / f"v2_v9_prereg_{next(iter(omurgalar_tumu))}.yaml"\n'
                      'assert pre.exists(), f"ön kayıt yok ({pre}): önce F5"\n'
                      'shutil.copy(pre, KOD / "configs" / "v2_v9_prereg.yaml")\n'
                      'print(pre.name, "|", pre.read_text(encoding="utf-8").splitlines()[0])'),
                 md("## 7. F6"),
                 code('f6_klasorler = []\n'
                      'for h, omurgalar in PLAN.items():\n'
                      '    for bb in omurgalar:\n'
                      '        k = adim(f"f6_{h}_{bb}_{PROTOKOL}", "experiments/v2_v9.py", "--phase", "f6", "--protocol", PROTOKOL,\n'
                      '                 "--primates", h, "--seeds", *S, "--backbone-tag", bb, "--runs", *egitim_kosulari(h, bb),\n'
                      '                 config="configs/v2_v9_prereg.yaml")\n'
                      '        if k:\n'
                      '            f6_klasorler.append(k)'),
                 md("## 8. Tablolar"),
                 code('kl = f6_klasorler or sorted(glob.glob(str(ONLINE / f"*_v2_v9_f6_{PROTOKOL}_test_*")))\n'
                      'etiket = "-".join(PLAN)\n'
                      'cikis = TABLO / f"f6_{etiket}_{PROTOKOL}"\n'
                      'subprocess.run(["python", "scripts/make_tables_v9.py", "--runs", *kl, "--out", str(cikis),\n'
                      '                "--config", "configs/v2_v9_prereg.yaml", "--title", f"Faz V9 F6 {etiket} {PROTOKOL}"],\n'
                      '               env=ENV, check=True)\n'
                      'print((cikis / "table_v9.md").read_text(encoding="utf-8")[:12000])'),
             ], "Tabloyu ve Drive'ım/Spike_colab/runs_v9_online/ klasörünü bilgisayarına indirip Claude'a "
                "\"V9 F6 bitti\" de. Sonuçlar birlikte değerlendirildikten sonra dokümanlara işlenir.")
    SET_F7 = '''
PLAN = {                           # bölüm 2: hızlı ve temiz v8 (istersen indy'ye "v9aug" ekle)
    "indy": ["v8"],
    "loco": ["v8"],
}
BF_STRES = True                    # Bölüm 2a: uzun-ufuk çok-rejimli BF konsolidasyon + hmm_mean stres testi
F7_SIM = True                      # Bölüm 2b: F7 kapalı döngü simülatörü (ReFIT, efference copy, Dom, K6)
DRIVE_KLASOR = "/content/drive/MyDrive/Spike_colab"
SEEDLER_BF = [100, 101, 102]       # BF stres testi (AYAR + Day-0 val; test yok)
SEEDLER_SIM = [100]                # F7 kapalı döngü simülatörü
DUMAN = False                      # True: tek seed, çıktı /content/duman_v9 (karar için kullanılmaz)
if DUMAN:
    SEEDLER_BF = SEEDLER_BF[:1]
    SEEDLER_SIM = SEEDLER_SIM[:1]
S_BF = [str(s) for s in SEEDLER_BF]
S_SIM = [str(s) for s in SEEDLER_SIM]
'''
    phase_nb("v9_f7_sim.ipynb", "Spike V9 — Bölüm 2: BF Konsolidasyon Stres Testi + F7 Kapalı Döngü Simülatörü (K6)",
             "**Ne yapar:** İki tamamlayıcı özgün deneyi (TEST verisine dokunmadan, KV6 uyumlu) `PLAN` içindeki tüm "
             "`(hayvan, omurga)` çiftleri için sırayla koşar:\n"
             "- **Bölüm 2a (`BF_STRES`):** `hmm_mean` sensör + düzeltilmiş `G0 + KF` üstünde uzun-ufuklu (5 dk) çok-rejimli "
             "senaryolar (`false_calm`, `true_return`, `abrupt_drop`) ile `BFNone` vs `BFCalm` vs `BF` vs `BFDom`.\n"
             "- **Bölüm 2b (`F7_SIM`):** Day-0'a uydurulmuş Poisson-LDS beyin, üç sentetik kullanıcı (ReFIT, PLM, LQG), "
             "görsel gecikme ve kayma enjeksiyonuyla kapalı döngü (`A`, `SimD9`, `SimD9L`, `SimD9R`); hedef/dk, "
             "ReFIT kalitesi, sensör AUROC, `Dom`, `BF`, efference copy ve K6 eğrileri.",
             SET_F7, [
                 md("## 6. Bölüm 2a — Uzun-ufuk BF konsolidasyon & `hmm_mean` stres testi"),
                 code('if BF_STRES:\n'
                      '    for h, omurgalar in PLAN.items():\n'
                      '        for bb in omurgalar:\n'
                      '            k = adim(f"bf_stress_{h}_{bb}", "experiments/v2_v9_bf_stress.py", "--primates", h,\n'
                      '                     "--seeds", *S_BF, "--backbone-tag", bb, "--runs", *egitim_kosulari(h, bb))\n'
                      '            kapi("BF_stress", h, bb)\n'
                      '            if k:\n'
                      '                tab = pathlib.Path(k) / f"bf_stress_{h}.md"\n'
                      '                if tab.exists():\n'
                      '                    print(tab.read_text(encoding="utf-8"))'),
                 md("## 7. Bölüm 2b — F7 kapalı döngü simülatörü (K6)"),
                 code('if F7_SIM:\n'
                      '    for h, omurgalar in PLAN.items():\n'
                      '        for bb in omurgalar:\n'
                      '            k = adim(f"f7_{h}_{bb}", "experiments/v2_v9_sim.py", "--primates", h, "--seeds", *S_SIM,\n'
                      '                     "--backbone-tag", bb, "--runs", *egitim_kosulari(h, bb))\n'
                      '            kapi("K6", h, bb)\n'
                      '            if k:\n'
                      '                tab = pathlib.Path(k) / f"sim_table_{h}.md"\n'
                      '                if tab.exists():\n'
                      '                    print(tab.read_text(encoding="utf-8"))'),
             ], "`BF_stress` ve `K6` raporlarını (ve özet tabloları) Claude'a getir. K6 kalırsa yalnız açık döngü raporu verilir.")
    SET_TESHIS = '''
PLAN = {                           # tek tıkla hepsi sırayla; yalnız Indy için "loco" satırını yorum yapabilirsin
    "indy": ["v8"],
    "loco": ["v8"],
}
ASAMA_1_KF_TESHIS = True           # 1. HMM/NIS–KF geri besleme, tr(P) şişmesi, duty cycle, Δ_s zehirlenmesi + çözümler
ASAMA_2_SIM_KALIB = True           # 2. Seçenek B sanal beyin kalibrasyonu, spike istatistikleri, 10 s açık + kapalı döngü
ASAMA_3_F7_TAM    = True           # 3. Aşama 1 + 2 çıktılarıyla otomatik tam F7 kapalı döngü (sıfır elle değişiklik)
DRIVE_KLASOR = "/content/drive/MyDrive/Spike_colab"
SEEDLER_TESHIS = [100]             # hızlı teşhis: [100]; tam 3 seed doğrulama: [100, 101, 102]
SEEDLER_SIM    = [100]
MAX_OTURUM_KF  = 0                 # 0: tüm AYAR oturumları (Indy 6, Loco 3); >0: hızlı altküme
DUMAN = False                      # True: ~2-3 dk uçtan uca duman (çıktı /content/duman_v9, Drive kirlenmez)
if DUMAN:
    SEEDLER_TESHIS = SEEDLER_TESHIS[:1]
    SEEDLER_SIM = SEEDLER_SIM[:1]
    MAX_OTURUM_KF = 1
S_T = [str(s) for s in SEEDLER_TESHIS]
S_S = [str(s) for s in SEEDLER_SIM]
'''
    phase_nb(
        "v9_teshis_ve_bolum2.ipynb",
        "Spike V9 — Tek Defterde Yapısal Teşhis (KF/HMM/BF) + Seçenek B Simülatör Kalibrasyonu + F7",
        "**Ne yapar (elle düzenlemeden tek tıkla — Tümünü çalıştır):**\n"
        "Ayrıntılı hipotez ve deney tasarımı `docs/V9_Bolum2_Teshis_ve_Kalibrasyon.md` dosyasındadır. Üç aşama sırayla "
        "koşar ve önceki aşamaların en iyi kalibre çıktılarını otomatik devralır (TEST verisine dokunulmaz, KV6 uyumlu):\n"
        "1. **Aşama 1 (`v2_v9_kf_diagnose.py`):** 7 varyantta (`q_drift` 1e-5/1e-6/1e-7, çıpa sönümleme `damp_rate`, "
        "PSD-koruyucu `p_max` kovaryans tavanı ve `qs_decay`) `‖Δ_t‖₂`, `tr(P_t)`, `qs(t)`, HMM görev döngüsü, "
        "`true_return` sakinleşme süresi ve `‖Δ_s‖₂` zehirlenme eğrilerini ölçer + `kf_best_<primat>.json` üretir.\n"
        "2. **Aşama 2 (`v2_v9_sim_calibrate.py`):** Eski beyin vs **Seçenek B** (`h_{k+1} = A_h h_k + B_h u_k + w`) "
        "adaylarını gerçek Day-0 val spike istatistiklerine (ortalama hız, Fano 20/100 ms, kanal kovaryansı, özilinti — "
        "*inverse-crime korumalı*) göre kalibre eder; 10 s açık döngü donuk SNN R² + yapay gecikme taraması ve kapalı "
        "döngü kararlılık / kazanç K taraması yapar + `sim_best_brain_<primat>.json` üretir.\n"
        "3. **Aşama 3 (`v2_v9_sim.py`):** Aşama 1 ve 2'nin ürettiği JSON'ları otomatik okuyarak kalibre Seçenek B "
        "beyni ve kararlı KF ile tam F7 kapalı döngü deneyini (`none / gain_walk / rate_drop`, K6, efference copy) koşar.\n\n"
        "Bağlantı koparsa yeniden **Tümünü çalıştır** biten adımları `[atla]` ile geçer.",
        SET_TESHIS,
        [
            md("## 6. Aşama 1 — HMM / KF / BF Yapısal Teşhis ve Stabilizasyon Taraması"),
            code('''
from IPython.display import Image, display

TESHIS_KOK = TABLO / "teshis_bolum2"
TESHIS_KOK.mkdir(parents=True, exist_ok=True)
DUMAN_KF = ["v9.kf_diag.max_s=60.0", "v9.kf_diag.return_dayk_s=30.0", "v9.kf_diag.return_day0_s=30.0"] if DUMAN else []

if ASAMA_1_KF_TESHIS:
    for h, omurgalar in PLAN.items():
        for bb in omurgalar:
            cikis = TESHIS_KOK / bb
            cikis.mkdir(parents=True, exist_ok=True)
            ek = ["--max-sessions", str(MAX_OTURUM_KF)] if MAX_OTURUM_KF > 0 else []
            adim(f"kf_diag_{h}_{bb}", "experiments/v2_v9_kf_diagnose.py",
                 "--primates", h, "--seeds", *S_T, "--backbone-tag", bb,
                 "--out-dir", str(cikis), *ek, "--runs", *egitim_kosulari(h, bb), ek_set=DUMAN_KF)
            md_p = cikis / f"kf_diag_{h}.md"
            png_p = cikis / f"kf_diag_traces_{h}.png"
            if md_p.exists():
                print(md_p.read_text(encoding="utf-8"))
            if png_p.exists():
                display(Image(filename=str(png_p)))
'''),
            md("## 7. Aşama 2 — Sanal Beyin (Seçenek B) Kalibrasyon, 10 s Açık Döngü & Kapalı Döngü Kararlılık"),
            code('''
DUMAN_CALIB = ["v9.sim_calib.open_seconds=15.0", "v9.sim_calib.closed_seconds=10.0"] if DUMAN else []

if ASAMA_2_SIM_KALIB:
    for h, omurgalar in PLAN.items():
        for bb in omurgalar:
            cikis = TESHIS_KOK / bb
            cikis.mkdir(parents=True, exist_ok=True)
            adim(f"sim_calib_{h}_{bb}", "experiments/v2_v9_sim_calibrate.py",
                 "--primates", h, "--seeds", *S_S, "--backbone-tag", bb,
                 "--out-dir", str(cikis), "--runs", *egitim_kosulari(h, bb), ek_set=DUMAN_CALIB)
            md_p = cikis / f"sim_calib_{h}.md"
            png_p = cikis / f"sim_calib_{h}.png"
            if md_p.exists():
                print(md_p.read_text(encoding="utf-8"))
            if png_p.exists():
                display(Image(filename=str(png_p)))
'''),
            md("## 8. Aşama 3 — Kalibre Seçenek B Beyin + Kararlı KF ile Tam F7 Kapalı Döngü (K6)"),
            code('''
DUMAN_SIM = ["v9.sim.seconds=15.0", "v9.sim.curve_seconds=10.0", "v9.sim.offline_seconds=10.0"] if DUMAN else []

if ASAMA_3_F7_TAM:
    for h, omurgalar in PLAN.items():
        for bb in omurgalar:
            cikis = TESHIS_KOK / bb
            ek = []
            brain_j = cikis / f"sim_best_brain_{h}.json"
            kf_j = cikis / f"kf_best_{h}.json"
            if brain_j.exists():
                ek += ["--brain-calib", str(brain_j)]
            if kf_j.exists():
                ek += ["--kf-calib", str(kf_j)]
            k = adim(f"f7_cal_{h}_{bb}", "experiments/v2_v9_sim.py",
                     "--primates", h, "--seeds", *S_S, "--backbone-tag", bb,
                     *ek, "--runs", *egitim_kosulari(h, bb), ek_set=DUMAN_SIM)
            kapi("K6", h, bb)
            if k:
                tab = pathlib.Path(k) / f"sim_table_{h}.md"
                if tab.exists():
                    shutil.copy2(tab, cikis / f"sim_table_{h}.md")
                    print(tab.read_text(encoding="utf-8"))
'''),
            md("## 9. Çıktı Özeti"),
            code('''
print("Tüm rapor, JSON ve grafik çıktıları:", TESHIS_KOK)
for p in sorted(TESHIS_KOK.rglob("*")):
    if p.is_file():
        print(f"  - {p.relative_to(TESHIS_KOK)} ({p.stat().st_size / 1024:.1f} KB)")
'''),
        ],
        "Çıktılar tek klasörde toplandı: `Drive'ım/Spike_colab/v9_tablolar/teshis_bolum2/` "
        "(`kf_diag_*.md`, `kf_diag_traces_*.png`, `sim_calib_*.md`, `sim_calib_*.png`, `sim_table_*.md`, "
        "`kf_best_*.json`, `sim_best_brain_*.json`). Bu klasörü indirip sonuçları birlikte değerlendirelim.",
    )


if __name__ == "__main__":
    main()
