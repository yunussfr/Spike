# Colab defterleri (Faz V7 ve V8)

Bu klasör, uzun GPU eğitimlerini Google Colab'da koşturmak için gereken her şeyi tutar. Kodun asıl hali depodadır;
Colab'a yalnızca bir zip kopyası gider. Sonuçlar Drive üzerinden geri gelir.

| Dosya | Ne işe yarar |
|---|---|
| `paketle.py` | Kodu ve veri önbelleğini `notebooks/paket/` altına iki zip olarak koyar |
| `v7_rapor_egitimi_indy.ipynb` | Indy rapor modelleri (seed 0–4): ön-eğitim + ince ayar + Day-0 |
| `v7_rapor_egitimi_loco.ipynb` | Loco için aynısı |
| `v8_veri.ipynb` | V8: rol oturumlarını indirir, önbellek üretir, denetimi (Adım 0) koşar |
| `v8_egitim.ipynb` | V8: bir hayvan için kol M (`multiday`) ve kol S (`day0`) omurgaları |
| `v8_cevrimici.ipynb` | V8: V7 çevrimiçi sistemi × S / M, M − S tablosu |
| `paket/` | Üretilen zip'ler (git'e girmez) |

İki defter aynı koddur, yalnız `PRIMAT` ayarı farklıdır. İkisi iki ayrı Colab sekmesinde aynı anda koşabilir.

## Neden Colab?

- **Paralellik:** Bilgisayarındaki GPU ayar modellerini (`runs/chain_v7_tune.sh`) eğitirken rapor modelleri Colab'da eğitilir.
- **Kararlılık:** Windows'taki CUDA Graph çöküşü (KR-043) Linux'ta beklenmiyor. Yine de defter her seed'i ayrı süreçte ve
  `--resume` ile koşar.
- **Yöntem aynı:** Config, seed'ler ve kod aynı. Colab'da git olmadığı için kod sürümü `KOD_SURUMU.json` ile her koşu
  klasörüne yazılır: commit, değişen dosyalar ve her dosyanın SHA-256'sı (KV8).

## Adım adım

### 1. Paketi oluştur (bilgisayarında, ~1 dk)

Depo kökünde, PowerShell'de:

```bash
uv run python notebooks/paketle.py
```

Çıktı `notebooks/paket/` altına iki dosya yazar:

- `spike_kod.zip`: ~0,2 MB
- `spike_veri.zip`: ~34 MB, 6 test oturumunun önbelleği

Kod değişirse yalnız kodu yeniden paketle: `uv run python notebooks/paketle.py --yalniz-kod`.

### 2. Drive'da klasörü aç

drive.google.com → Drive'ım → **Yeni → Klasör** → adı tam olarak: `Spike_colab`

### 3. Zip'leri yükle

`notebooks/paket/spike_kod.zip` ve `notebooks/paket/spike_veri.zip` dosyalarını `Drive'ım/Spike_colab/` içine sürükle.
**Zip'leri açma**, defter kendisi açar.

```
Drive'ım/
└── Spike_colab/
    ├── spike_kod.zip
    ├── spike_veri.zip
    └── runs/            ← defter oluşturur; eğitim çıktıları buraya
```

### 4. Defterleri Colab'da aç

colab.research.google.com → **Dosya → Not defteri yükle** → `notebooks/v7_rapor_egitimi_indy.ipynb`.
Loco için yeni bir sekmede aynı adımla `v7_rapor_egitimi_loco.ipynb` dosyasını yükle.

Her defterde: **Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU → L4** → Kaydet.
L4 bu model için yeterli ve compute unit'i A100'den çok daha az harcar.

### 5. Önce duman denemesi (önerilir, ~5 dk)

1. 1. hücrede `DUMAN = True` yap.
2. **Çalışma zamanı → Tümünü çalıştır**. Drive izni sorulursa onayla.
3. Sonunda `BİTTİ` ve bir R² tablosu görmelisin. Duman çıktısı Drive'a yazılmaz.
4. Sonra `DUMAN = False` yap.

### 6. Asıl eğitim

`DUMAN = False` ile **Tümünü çalıştır**. 5. hücre seed seed ilerler ve her adımda şöyle bir satır yazar:

```
indy seed 0 ptft deneme 1: çıkış 0, 38.2 dk → /content/drive/MyDrive/Spike_colab/runs/2026..._v2_pretrain_v7_indy_seeds0
```

- **Sekmeyi açık tut.** Colab Pro'da tarayıcı kapanınca oturum bir süre sonra düşer.
- **Bağlantı koparsa:** defteri yeniden **Tümünü çalıştır**. Biten adımlar `[atla]` ile geçilir, yarım kalan adım
  `--resume` ile kaldığı yerden devam eder. Bir şey silmen gerekmez.
- **Süre:** primat başına birkaç saat. İki defter paralel koşarsa toplam süre en uzun primatınki kadar olur.

### 7. Sonuçları geri getir

Eğitim bitince (`BİTTİ: indy [0, 1, 2, 3, 4]`):

1. Drive'da `Spike_colab/runs` klasörüne sağ tıkla → **İndir** (Drive zip'ler).
2. Zip'i bilgisayarında `Spike/runs/colab_v7/` altına aç:

```
Spike/
└── runs/
    └── colab_v7/
        ├── 2026..._v2_pretrain_v7_indy_seeds0/
        ├── 2026..._v2_pretrain_v7_indy_seeds0/   (day0 ayrı klasörde)
        ├── ...
        ├── _bitti/
        └── log_*.txt
```

3. Claude'a "Colab eğitimi bitti" de. Test koşusu (`experiments/v2_v7.py --protocol test`) bu klasörleri `--runs` ile okur.

## Başlamadan önce bir kontrol

Rapor eğitimine başlamadan önce yerel ayar zincirinin ilk modelinin (Indy seed 100) Day-0 val R²'sine bak:
`runs/v7_tune_day0.log` içinde `"stage": "day0"` satırı, `indy_20160622_01`, `val_r2`. V6'da (augmentation'sız)
seed 100–102: Indy 0,769 / 0,770 / 0,787, Loco 0,706 / 0,719 / 0,713. Augmentation bunu belirgin düşürüyorsa
(ör. Indy < 0,74), Colab saatlerini harcamadan önce birlikte karar verelim.

---

# Faz V8 (KR-051): çoklu-gün omurgası

Kurallar ARCHITECTURE.md §12.21, plan `docs/PlanV8.md`. Drive klasörü aynı: `Drive'ım/Spike_colab/`. V8 çıktıları
V7'ninkilerle karışmasın diye ayrı alt klasörlere yazılır: `mat/`, `cache/`, `runs_v8/`, `runs_v8_online/`, `v8_tablolar/`.

## Sıra

| # | Defter | Ayar | Çıktı | Süre (yaklaşık) |
|---|---|---|---|---|
| 1 | `v8_veri.ipynb` | CPU, yüksek RAM (paralel üretim) | `mat/` (ham .mat, ~25 GB), `cache/` (tüm rol oturumları), `v8_audit.md` | ilk koşu 20–40 dk; sonrakiler Drive'dan, indirme yok |
| 2 | `v8_egitim.ipynb` | `HAYVAN`, `KIP = "ayar"`, `FINETUNE = "full"` | `runs_v8/` (seed 100–102, M ve S) | hayvan başına birkaç saat |
| 2b | `v8_egitim.ipynb` | `FINETUNE = "readout"` | M'nin omurga-donuk varyantı | M kadar |
| 3 | `v8_cevrimici.ipynb` | `PROTOKOL = "tune"` | ayar tablosu; burada `multiday.finetune` ve öteki ayarlar seçilir | hayvan başına birkaç saat |
| 4 | `v8_egitim.ipynb` | `KIP = "rapor"`, seçilen `FINETUNE` | seed 0–4 | hayvan başına birkaç saat |
| 5 | `v8_cevrimici.ipynb` | `PROTOKOL = "test"`, sonra `"ext"` | rapor tabloları | hayvan başına birkaç saat |

Her hayvan (`indy`, `loco`) kendi sekmesinde koşar; iki sekme paralel çalışabilir. S ve M **aynı GPU türünde**
(L4) koşmalı; farklı GPU'da sayılar birebir tutmaz.

## Hazırlık (bilgisayarında)

```bash
uv run python notebooks/paketle.py --config configs/v2_v8.yaml --roller
```

`spike_kod.zip` ve `spike_veri.zip`'i `Drive'ım/Spike_colab/` içine yükle (eskilerinin üzerine). Yerelde olmayan
önbellekleri `v8_veri.ipynb` Colab'da üretir; bilgisayarına 12 GB indirmen gerekmez.

Dryad için: https://doi.org/10.5061/dryad.xd2547dkt sayfasından en az `Chewie_CO_20150630.mat` (167 MB) indir ve
`Drive'ım/Spike_colab/dryad/` içine koy. Dryad yükleyicisi denetim raporu görüldükten sonra yazılacak.

## Durma noktaları (Claude'a getir)

1. **Denetimden sonra** (`v8_audit.md`): ÖN oturumlarında `kanal düzeni FARKLI` varsa eğitime geçme.
2. **Ayar eğitiminden sonra**: Day-0 val R² iki kolda yakın mı (Indy ≈ 0,77)? Augmentation ya da ÖN, Day-0'ı
   belirgin düşürdüyse rapor eğitimine geçmeden karar verelim.
3. **Ayar tablosundan sonra**: `multiday.finetune` seçimi ve KR kaydı; ancak ondan sonra rapor seed'leri.

---

# Faz V9 (KR-054–KR-056): donuk dünya modeli öğretmenli giriş uyumu

Kurallar ARCHITECTURE.md §12.2 (V9 maddeleri) ve §12.22–§12.28, plan `docs/PlanV9.md`, kaynak `docs/spike_v9_mimari.md`.
Drive klasörü aynı (`Drive'ım/Spike_colab/`). V9 çıktıları ayrı alt klasörlerde: `runs_v9/` (#14 eğitimi),
`runs_v9_online/` (tüm faz koşuları), `v9_refs/` (WM, referanslar, sensör kalibrasyonu), `gates/` (K0–K6 ve ön kayıt),
`v9_tablolar/`. V8 checkpoint'leri (`runs_v8/`) ve önbellekler (`cache/`) olduğu gibi kullanılır.

Defterler `notebooks/make_v9_notebooks.py`'den üretilir (elle düzenleme yerine betiği değiştir).

## Hazırlık (bilgisayarında)

```bash
uv run python notebooks/paketle.py --yalniz-kod
```

`spike_kod.zip`'i `Drive'ım/Spike_colab/` içine yükle (eskisinin üzerine). Veri zip'i gerekmez: önbellekler Drive'da.

## Sıra

| # | Defter | Ayar | Çıktı | Durma noktası |
|---|---|---|---|---|
| 1 | `v9_veri.ipynb` | CPU, yüksek RAM (`HAYVANLAR = ["indy", "loco"]`) | eksik oturum önbellekleri (Indy +3 AYAR dahil) | kanal hizalaması |
| 2 | `v9_egitim.ipynb` | GPU, `HAYVANLAR = ["indy", "loco"]`, `OMURGALAR = ["v8", "v9aug"]`, `KIP = "ayar"` | `runs_v8/` (V8 M) ve `runs_v9/` (#14 M), seed 100–102 | Day-0 val R² (Indy ≈ 0,77) |
| 3 | `v9_f0_f1.ipynb` | GPU, `HAYVANLAR = ["indy", "loco"]`, `OMURGALAR = ["v8", "v9aug"]` | F1 WM (hayvan başına), F0 teşhis | K0, K1 |
| 4 | `v9_f2_f3.ipynb` | GPU, `HAYVANLAR = ["indy", "loco"]`, `OMURGALAR = ["v8", "v9aug"]` | enjeksiyon, sensör kalibrasyonu (`v9_refs/sensor_*`) | K2, K3 |
| 5 | `v9_f4_f5.ipynb` | GPU, `HAYVANLAR = ["indy", "loco"]`, `OMURGALAR = ["v8", "v9aug"]` | okuma taraması, entegrasyon, ön kayıt, birleşik tablo | K4, K5, F5 tablosu |
| 6 | `v9_egitim.ipynb` | `KIP = "rapor"` (iki hayvan, iki omurga) | `runs_v8/` ve `runs_v9/` (seed 0–4) | — |
| 7 | `v9_f6_test.ipynb` | `PROTOKOL = "test"`, sonra `"ext"`; iki hayvan × iki omurga | TEST / EK tabloları (`v9aug` − `v8` dahil) | — |
| 8 | `v9_f7_sim.ipynb` | GPU, iki hayvan × iki omurga | kapalı döngü simülatörü | K6 |
| 9 | `v9_teshis_ve_bolum2.ipynb` | GPU, tek tık (`PLAN` döngüsü, sıfır elle düzenleme) | Aşama 1 KF/HMM/BF yapısal teşhis + Aşama 2 Seçenek B simülatör kalibrasyonu + Aşama 3 tam F7 (`v9_tablolar/teshis_bolum2/`) | teşhis raporları ve PNG'ler (`docs/V9_Bolum2_Teshis_ve_Kalibrasyon.md`) |

Tüm defterler varsayılan olarak hem `indy` hem `loco` (`HAYVANLAR = ["indy", "loco"]`) ve hem `v8` hem `v9aug` (`OMURGALAR = ["v8", "v9aug"]`) için sırayla koşar; paralellik için ayrı sekmelerde tek hayvan (`["indy"]` / `["loco"]`) veya tek omurga (`["v8"]` / `["v9aug"]`) seçilebilir. Her adım `_bitti/` ile işaretlenir, kopma sonrası yeniden **Tümünü çalıştır** bitenleri atlar. `DUMAN = True` denemeleri `/content/duman` veya `/content/duman_v9` altına yazar (Drive'ı kirletmez; kapı sonuçları karar için kullanılmaz).

## Kurallar

- F0–F5 yalnız ÖN, Day-0 ve AYAR oturumlarına dokunur; test oturumları yalnız F6'da, ön kayıtlı config'le, bir kez.
- Kapı kalırsa önceden kayıtlı geri dönüş sonraki fazlarda kendiliğinden uygulanır (`v9.fallback: auto`), ama her
  durma noktasında sonuçları Claude'a getir: kararlar KR'ye işlenmeden bir sonraki faza geçilmez.
- Yerel duman: `uv run python scripts/v9_smoke.py --out <klasör>` (sentetik veri; tüm fazlar uçtan uca).
