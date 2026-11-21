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
ONLINE = D / "runs_v9_online"                          # tüm V9 faz koşuları
REFS, GATES, TABLO = D / "v9_refs", D / "gates", D / "v9_tablolar"
for p in (ONLINE, REFS, GATES, TABLO):
    p.mkdir(exist_ok=True)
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
def egitim_kosulari(backbone):
    """Omurga etiketi → checkpoint klasörleri (v8: V8 M kolu; v9aug: #14 augmentation'lı M)."""
    if backbone == "v8":
        k = sorted(glob.glob(str(D / "runs_v8" / f"*_v2_pretrain_v8_{HAYVAN}_seeds*")))
    else:
        k = sorted(glob.glob(str(D / "runs_v9" / f"*_v2_pretrain_v9_{HAYVAN}_seeds*")))
    assert k, f"{backbone}: eğitim koşusu yok ({HAYVAN})"
    return k


def adim(anahtar, betik, *args, config="configs/v2_v9.yaml", ortak=True, deneme_sayisi=2):
    """Bir faz betiğini koşar; bitince _bitti/<anahtar> işareti (yeniden 'Tümünü çalıştır' biteni atlar)."""
    isaret = ISARET / anahtar
    if isaret.exists():
        print("[atla]", anahtar)
        return
    for deneme in range(1, deneme_sayisi + 1):
        cmd = ["python", betik, "--config", config, *args]
        if ortak:
            cmd += ["--set", *ORTAK]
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
            isaret.touch()
            return klas[-1] if klas else None
        print(metin[-3000:])
    raise RuntimeError(f"{anahtar}: {deneme_sayisi} denemede de başarısız; log: {ONLINE}")


def kapi(*adlar):
    for a in adlar:
        p = GATES / f"{a}_{HAYVAN}.md"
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

**Ne yapar:** `configs/v2_v9.yaml`'ın tüm rol oturumlarının önbelleğini hazırlar. V8'den Drive'da olanlar atlanır;
yeni olan yalnız Indy'nin 3 AYAR oturumudur (`indy_20160927_04`, `indy_20161011_03`, `indy_20161206_02`; toplam
~455 MB). Sonra kanal hizalaması (KR-052) denetlenir. Denetim raporu (V8) yeniden yazılmaz.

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
        if c["cell_type"] == "markdown" and ("Denetim" in s and "audit" in s.lower()):
            continue
        s = s.replace("/content/v8_log", "/content/v9_log").replace("v8_veri.ipynb", "v9_veri.ipynb")
        s = s.replace("önbelleği, .mat'ı ve v8_audit.md Drive'da hazır", "önbelleği ve .mat'ı Drive'da hazır")
        s = "\n".join(ln for ln in s.splitlines() if "v8_audit" not in ln or "HEPSI_HAZIR" in ln)
        out.append(code(s) if c["cell_type"] == "code" else md(s))
    out.append(md('''
## Bitince

Kanal hizalaması tamam yazısını gördüysen `v9_egitim.ipynb` (#14) ve `v9_f0_f1.ipynb` ile devam et.
'''))
    write("v9_veri.ipynb", out, gpu=False)


def egitim() -> None:
    cells = [
        md('''
# Spike V9: #14 augmentation'lı M omurgası (KR-054)

**Ne yapar:** `configs/v2_pretrain_v9.yaml` ile M kolunu (`multiday`, finetune full) genişletilmiş augmentation'la
(σ_g 0,3, küresel kazanç, ortak ofset, kanal takası) eğitir. V8 M checkpoint'leri değişmez; V9 F0–F4 onlarla koşar,
bu omurga F5 ve F6'da (`BACKBONE = "v9aug"`) ikinci kol olur.

- `KIP = "ayar"`: seed 100–102 (F5 için). `KIP = "rapor"`: seed 0–4 (F6 için).
- Çıktı: Drive'ım/Spike_colab/runs_v9/. Çalışma zamanı **GPU (L4)**; V8 M ile aynı GPU türü.
'''),
        md("## 1. Ayarlar"),
        code('''
HAYVAN = "indy"                    # indy | loco — her hayvan kendi sekmesinde
KIP = "ayar"                       # ayar (seed 100–102) | rapor (seed 0–4)
DRIVE_KLASOR = "/content/drive/MyDrive/Spike_colab"
DUMAN = False                      # True: 1 epoch'luk deneme (çıktı /content/duman)
SEEDLER = [100, 101, 102] if KIP == "ayar" else [0, 1, 2, 3, 4]
AD = "v2_pretrain_v9"
'''),
        md("## 2. GPU"), GPU, md("## 3. Drive, kod ve önbellek"), SETUP, md("## 4. Bağımlılıklar ve testler"), DEPS,
        md("## 5. Eğitim"),
        code('''
LOG_DIR = "/content/duman" if DUMAN else str(D / "runs_v9")
os.makedirs(LOG_DIR, exist_ok=True)
EISARET = pathlib.Path(LOG_DIR) / "_bitti"
EISARET.mkdir(exist_ok=True)


def klasorler(seed):
    return sorted(glob.glob(f"{LOG_DIR}/*_{AD}_{HAYVAN}_seeds{seed}"), reverse=True)


for seed in SEEDLER:
    isaret = EISARET / f"{AD}_{HAYVAN}_s{seed}"
    if isaret.exists():
        print("[atla]", seed)
        continue
    for deneme in (1, 2, 3):
        havuz = klasorler(seed)
        cmd = ["python", "experiments/v2_pretrain.py", "--config", "configs/v2_pretrain_v9.yaml", "--primates", HAYVAN,
               "--seeds", str(seed), "--stages", "multiday", "--set", f"experiment.log_dir={LOG_DIR}",
               f"experiment.name={AD}"]
        if KIP == "rapor":
            cmd.append("--report-test")
        if havuz:
            cmd += ["--resume", *havuz]
        if DUMAN:
            cmd += ["--epochs", "1"]
        log = pathlib.Path(LOG_DIR) / f"log_{AD}_{HAYVAN}_s{seed}_{deneme}.txt"
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV).returncode
        yeni = klasorler(seed)
        if yeni:
            shutil.copy(KOD / "KOD_SURUMU.json", pathlib.Path(yeni[0]) / "KOD_SURUMU.json")
        print(f"{HAYVAN} seed {seed} deneme {deneme}: çıkış {rc}, {(time.time() - t0) / 60:.1f} dk", flush=True)
        if rc == 0:
            isaret.touch()
            break
        print(log.read_text(encoding="utf-8")[-3000:])
    else:
        raise RuntimeError(f"seed {seed}: 3 denemede de başarısız")
print("BİTTİ:", HAYVAN, KIP, SEEDLER)
'''),
        md('''
## 6. Durma noktası

Day-0 val R²'yi V8 M ile karşılaştır (Indy ≈ 0,77). #14 bunu belirgin düşürdüyse (ör. < 0,74) F5'te ikinci kola
geçmeden Claude'a getir.
'''),
        code('''
for s in SEEDLER:
    for k in klasorler(s):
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
HAYVAN = "indy"                    # indy | loco — her hayvan kendi sekmesinde
BACKBONE = "v8"                    # v8 (V8 M) | v9aug (#14) — F0–F4 yalnız v8
DRIVE_KLASOR = "/content/drive/MyDrive/Spike_colab"
SEEDLER = [100, 101, 102]          # ayar seed'leri (yalnız AYAR / Day-0 / ÖN; test yok)
DUMAN = False                      # True: tek seed (hızlı deneme; kapı sonuçları karar için kullanılmaz)
if DUMAN:
    SEEDLER = SEEDLER[:1]
S = [str(s) for s in SEEDLER]
'''


def main() -> None:
    veri()
    egitim()
    phase_nb("v9_f0_f1.ipynb", "Spike V9: F0 teşhis + F1 Beyincik-WM (K0, K1)",
             "**Ne yapar:** F1 Beyincik-WM'yi Day-0'da uydurur ve seçer (K1; kalırsa FB1 statik FA), sonra F0 teşhisini "
             "koşar (işaretli kanal kayması ve enerji körlüğü, λ_max/tr(R), NLMS / NLMS-dc taraması, gün istatistikleri, "
             "davranış sızıntısı; K0). Test oturumlarına dokunulmaz. Çalışma zamanı **GPU (L4)**.",
             SET_TUNE, [
                 md("## 6. F1 — Beyincik-WM (yalnız Day-0)"),
                 code('adim(f"f1_wm_{HAYVAN}", "experiments/v2_v9_wm.py", "--primates", HAYVAN)\nkapi("K1")'),
                 md("## 7. F0 — teşhis"),
                 code('adim(f"f0_{HAYVAN}_{BACKBONE}", "scripts/v9_f0_diagnose.py", "--primates", HAYVAN, "--seeds", *S,\n'
                      '     "--backbone-tag", BACKBONE, "--runs", *egitim_kosulari(BACKBONE))\nkapi("K0")'),
             ], "K0 ve K1 raporlarını (Drive'ım/Spike_colab/gates/) Claude'a getir. K1 kaldıysa FB1 otomatik "
                "kaydedildi; K0 kaldıysa referans istatistikleri birlikte gözden geçirilir.")
    phase_nb("v9_f2_f3.ipynb", "Spike V9: F2 enjeksiyon + F3 sensör (K2, K3)",
             "**Ne yapar:** F2: Day-0 val ve ÖN günlerine bilinen bozulmalar (kazanç / ofset yürüyüşü, oran düşüşü, ölü "
             "kanal, kimlik takası, gün sınırı, davranış sızıntısı); G0 / G1 / G2'nin Day-0 bedeli, kurtarması, çöküşü "
             "(K2). F3: bir-günü-referans eşlemesiyle sensör kalibrasyonu, AYAR'da karar ilgisi (AUROC), a*_m (K3). "
             "**Önce:** `v9_f0_f1.ipynb` bitmiş olmalı.",
             SET_TUNE, [
                 md("## 6. F2 — enjeksiyon"),
                 code('adim(f"f2_{HAYVAN}_{BACKBONE}", "experiments/v2_v9_inject.py", "--primates", HAYVAN, "--seeds", *S,\n'
                      '     "--backbone-tag", BACKBONE, "--runs", *egitim_kosulari(BACKBONE))\nkapi("K2")'),
                 md("## 7. F3 — sensör kalibrasyonu"),
                 code('adim(f"f3_{HAYVAN}_{BACKBONE}", "experiments/v2_v9_sensor.py", "--primates", HAYVAN, "--seeds", *S,\n'
                      '     "--backbone-tag", BACKBONE, "--runs", *egitim_kosulari(BACKBONE))\nkapi("K3")'),
             ], "K2 ve K3'ü Claude'a getir. Kalan kapının geri dönüşü (K2: G0'da dur, K3: kapısız) sonraki fazlarda "
                "`v9.fallback: auto` ile kendiliğinden uygulanır; yine de KR ile kayda geçirilir.")
    phase_nb("v9_f4_f5.ipynb", "Spike V9: F4 okuma + F5 entegrasyon (K4, K5, ön kayıt)",
             "**Ne yapar:** F4 (yalnız `BACKBONE = \"v8\"`): AYAR'da gecikmeli gerçek etiketle bayat NLMS, NLMS-dc "
             "(1–100·η_0), SB ve KF-k taraması (K4). F5: tüm V9 geçişleri (input, sensor, main, cons) + P9 / C9, "
             "crossday + electrode (K5) ve ön kayıt dosyası. İkinci kol için `BACKBONE = \"v9aug\"` ile yalnız F5'i "
             "yeniden koş. **Önce:** `v9_f2_f3.ipynb` (ve v9aug için `v9_egitim.ipynb` ayar) bitmiş olmalı.",
             SET_TUNE, [
                 md("## 6. F4 — okuma (yalnız v8)"),
                 code('if BACKBONE == "v8":\n'
                      '    adim(f"f4_{HAYVAN}_{BACKBONE}", "experiments/v2_v9.py", "--phase", "f4", "--protocol", "tune",\n'
                      '         "--primates", HAYVAN, "--seeds", *S, "--backbone-tag", BACKBONE, "--runs", *egitim_kosulari(BACKBONE))\n'
                      '    kapi("K4")'),
                 md("## 7. F5 — entegrasyon"),
                 code('k = adim(f"f5_{HAYVAN}_{BACKBONE}", "experiments/v2_v9.py", "--phase", "f5", "--protocol", "tune",\n'
                      '         "--primates", HAYVAN, "--seeds", *S, "--backbone-tag", BACKBONE, "--runs", *egitim_kosulari(BACKBONE))\n'
                      'kapi("K5" if BACKBONE == "v8" else f"K5_{BACKBONE}")'),
                 md("## 8. Tablolar"),
                 code('kl = sorted(glob.glob(str(ONLINE / "*_v2_v9_f5_tune_val_*")))\n'
                      'cikis = TABLO / f"f5_{HAYVAN}"\n'
                      'subprocess.run(["python", "scripts/make_tables_v9.py", "--runs", *kl, "--out", str(cikis),\n'
                      '                "--title", f"Faz V9 F5 {HAYVAN}"], env=ENV, check=True)\n'
                      'print((cikis / "table_v9.md").read_text(encoding="utf-8")[:8000])\n'
                      'pre = GATES / "v2_v9_prereg.yaml"\n'
                      'print("ön kayıt:", pre, "var" if pre.exists() else "YOK")'),
             ], "K4, K5 ve F5 tablosunu Claude'a getir. Seçimler birlikte değerlendirilip KR'ye işlenmeden ve ön kayıt "
                "dosyasının hash'i kaydedilmeden `v9_f6_test.ipynb`'ye geçme (test tek seferdir).")
    phase_nb("v9_f6_test.ipynb", "Spike V9: F6 TEST / EK (tek sefer, ön kayıtla)",
             "**Ne yapar:** Ön kayıtlı config'le (`gates/v2_v9_prereg.yaml` → `configs/v2_v9_prereg.yaml`) TEST ya da EK "
             "oturumlarında rapor seed'leriyle main + P9 / C9 geçişlerini koşar; birincil aile D9 − R5, D9 − G0, "
             "D9 − P9, D9 − C9 (Holm). Her iki omurga için ayrı koş. **Önce:** F5 kararları KR'ye işlenmiş olmalı.",
             '''
HAYVAN = "indy"
BACKBONE = "v8"                    # v8 | v9aug
PROTOKOL = "test"                  # test | ext (EK ayrı tablo)
DRIVE_KLASOR = "/content/drive/MyDrive/Spike_colab"
SEEDLER = [0, 1, 2, 3, 4]          # rapor seed'leri (v9aug için v9_egitim KIP = "rapor" gerekli)
S = [str(s) for s in SEEDLER]
''', [
                 md("## 6. Ön kayıt"),
                 code('pre = GATES / "v2_v9_prereg.yaml"\nassert pre.exists(), "ön kayıt yok: önce F5"\n'
                      'shutil.copy(pre, KOD / "configs" / "v2_v9_prereg.yaml")\n'
                      'print(pre.read_text(encoding="utf-8").splitlines()[0])'),
                 md("## 7. F6"),
                 code('adim(f"f6_{HAYVAN}_{BACKBONE}_{PROTOKOL}", "experiments/v2_v9.py", "--phase", "f6", "--protocol", PROTOKOL,\n'
                      '     "--primates", HAYVAN, "--seeds", *S, "--backbone-tag", BACKBONE, "--runs", *egitim_kosulari(BACKBONE),\n'
                      '     config="configs/v2_v9_prereg.yaml")'),
                 md("## 8. Tablolar"),
                 code('kl = sorted(glob.glob(str(ONLINE / f"*_v2_v9_f6_{PROTOKOL}_test_*")))\n'
                      'cikis = TABLO / f"f6_{HAYVAN}_{PROTOKOL}"\n'
                      'subprocess.run(["python", "scripts/make_tables_v9.py", "--runs", *kl, "--out", str(cikis),\n'
                      '                "--config", "configs/v2_v9_prereg.yaml", "--title", f"Faz V9 F6 {HAYVAN} {PROTOKOL}"],\n'
                      '               env=ENV, check=True)\n'
                      'print((cikis / "table_v9.md").read_text(encoding="utf-8")[:8000])'),
             ], "Tabloyu ve Drive'ım/Spike_colab/runs_v9_online/ klasörünü bilgisayarına indirip Claude'a "
                "\"V9 F6 bitti\" de. Sonuçlar birlikte değerlendirildikten sonra dokümanlara işlenir.")
    phase_nb("v9_f7_sim.ipynb", "Spike V9: F7 kapalı döngü simülatörü (K6)",
             "**Ne yapar:** Day-0'a uydurulmuş Poisson-LDS beyin, üç sentetik kullanıcı (ReFIT uyumlu, PLM, LQG), görsel "
             "gecikme ve kayma enjeksiyonuyla V9 dekoderini kapalı döngüde sürer; hedef/dk, etiket kalitesi, sensör "
             "ROC, efference copy'nin değeri ve K6 eğrileri (kazanç, yumuşatma, çevrimdışı / çevrimiçi sıralama).",
             SET_TUNE.replace("SEEDLER = [100, 101, 102]", "SEEDLER = [100]"), [
                 md("## 6. F7"),
                 code('adim(f"f7_{HAYVAN}_{BACKBONE}", "experiments/v2_v9_sim.py", "--primates", HAYVAN, "--seeds", *S,\n'
                      '     "--backbone-tag", BACKBONE, "--runs", *egitim_kosulari(BACKBONE))\nkapi("K6")'),
             ], "K6 raporunu ve `results.json`'u Claude'a getir. K6 kalırsa yalnız açık döngü raporu verilir.")


if __name__ == "__main__":
    main()
