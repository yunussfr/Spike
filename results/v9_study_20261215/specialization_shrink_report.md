# Spike Day-0 Özelleşme, 32 Bileşenli PCA-NLMS ve 500 Nöron Küçültme Raporu

**Ortam ve Sabitler:** Indy (`seed=100`), yerel NVIDIA GeForce RTX 4060 Laptop GPU (CUDA 12.6 / PyTorch 2.14.1), arşivdeki 4 ms protokolü (`runs/colab_v9/runs_v9/v9_indy/config.yaml`, `dt=4 ms`, `train/val/test = 80/10/10`, `align_channels=true`, `augment.enabled=true`). Çevrimdışı eğitim yalnızca `ÖN (7 oturum) + Day-0 (indy_20160622_01)` üzerinde yapıldı. Çevrimiçi tüm kıyaslar aynı `G0` giriş akışında, 500 ms etiket gecikmesi (`125` adım), `η=0,01`, `ε=1e-6`, gecikme telafili ve prequential (önce tahmin, sonra güncelleme) sırada yürütüldü.

> [!IMPORTANT]
> **Ön Doğrulama ve Kesme/Devam Testleri (5/5 GEÇTİ):**
> - Epoch sonu atomik durum kaydı (`model`, `AdamW`, `CosineAnnealingLR`, `gen_state`, `torch/cuda RNG`) eklendi ([train.py](file:///c:/software_study/projelerim/Spike/src/v2/train.py)) ve hem CPU hem CUDA Graph kesme/devam testlerinde birebir devam doğrulandı ([test_study_pipeline.py](file:///c:/software_study/projelerim/Spike/tests/v2/test_study_pipeline.py)).
> - Donuk omurga bit-bit eşitlik (`9/9` tensör), ince ayarsız kol çapa kaydı, 32 bileşenli ortak PCA (`UᵀU = I₃₂`), 64 çevrimiçi ağırlık (`2×32`), 500 ms gecikmeli etiket sızıntısızlığı, aynı örnek aralığı denetimi ve 500 nöron (`250+250`) kurulumu koşulardan önce doğrulandı.

---

## 0. Arşiv 1.000 Nöronlu V9 Üzerinde 32-PCA Pilotu

Arşiv checkpoint'i (`multiday_indy_seed100.pt`, sha256 `15d012730f41…`) üzerinde Day-0 `train` izlerinden çıkarılan 5 başlık birleşik ortak PCA: boyut `(5000, 32)`, `n=31.232`, açıklanan varyans **%68,33**.

| Oturum (`val`) | Bins | G0 (`X / Y / Ort`) | Tam NLMS 10.000 (`X / Y / Ort`) | PCA-NLMS 64 (`X / Y / Ort`) | Δ(PCA − Tam NLMS) | Kazanç Koruması |
|---|---:|---:|---:|---:|---:|---:|
| Day-0 `indy_20160622_01` | 61.565 | `0,7565 / 0,7301 / 0,7433` | `0,7408 / 0,7265 / 0,7337` | `0,7181 / 0,6911 / 0,7046` | `-0,0291` | — |
| Haziran `indy_20160624_03` | 16.522 | `0,6415 / 0,7554 / 0,6985` | `0,6226 / 0,7779 / 0,7002` | `0,6097 / 0,7525 / 0,6811` | `-0,0191` | (NLMS `+0,0018`) |
| Eylül `indy_20160927_04` | 9.877 | `0,6326 / 0,5071 / 0,5698` | `0,5715 / 0,6730 / 0,6222` | `0,5404 / 0,6704 / 0,6054` | `-0,0168` | **%67,9** (`+0,0356 / +0,0524`) |
| **2-AYAR Ort (eşit ağırlık)** | — | **`0,6370 / 0,6312 / 0,6341`** | **`0,5970 / 0,7254 / 0,6612`** | **`0,5750 / 0,7114 / 0,6432`** | **`-0,0180`** (`X:-0,0220, Y:-0,0140`) | **GEÇTİ (≤ 0,02)** |

Tekrar komutu: `uv run python experiments/v2_v9_study.py pilot_pca --out-dir runs/v9_specialization_shrink_20261215/pilot_archived --device cuda`

---

## 1. Aşama 1 — 1.000 Nöronda Day-0 İnce Ayar Ablasyonu (Tek Değişken: İnce Ayar Biçimi)

Aynı `common_pretrain.pt` (`best_val_r2 = 0,7897 @ ep 35/55`, sha256 `53cdb8fa986c…`) checkpoint'inden üç kol çıkarıldı:
- `branch_none` (`1d304b4dacce…`): İnce ayarsız, ön eğitim başlıkları Day-0 çapa ağırlığı olarak kaydedildi (`9/9` omurga tensörü birebir aynı).
- `branch_readout` (`392b23087329…`): Omurga donuk (`9/9` omurga tensörü bit-bit aynı doğrulandı), yalnız 5 çıkış başlığı Day-0'a uyarlandı (`ep 30/50`).
- `branch_full` (`a37f505a08ab…`): Mevcut yöntemle tüm ağ Day-0'a ince ayarlandı (`ep 10/30`, 5 omurga tensörü değişti).

| Oturum (`val`, `G0`) | Bins | `branch_none` (`X / Y / Ort`) | `branch_readout` (`X / Y / Ort`) | `branch_full` (`X / Y / Ort`) | Δ(`readout − full`) |
|---|---:|---:|---:|---:|---:|
| Day-0 `indy_20160622_01` | 61.565 | `0,7788 / 0,7613 / 0,7700` | `0,7653 / 0,7447 / 0,7550` | `0,7681 / 0,7365 / 0,7523` | **`+0,0028`** (`X:-0,0028, Y:+0,0082`) |
| Haziran `indy_20160624_03` | 16.522 | `0,6381 / 0,7104 / 0,6743` | `0,6362 / 0,7372 / 0,6867` | `0,6048 / 0,7442 / 0,6745` | **`+0,0122`** (`X:+0,0314, Y:-0,0070`) |
| Eylül `indy_20160927_04` | 9.877 | `0,6313 / 0,5314 / 0,5813` | `0,6409 / 0,5398 / 0,5904` | `0,6354 / 0,5707 / 0,6030` | `-0,0127` (`X:+0,0055, Y:-0,0309`) |
| Ekim 11 `indy_20161011_03` | 14.003 | `0,6500 / 0,5686 / 0,6093` | `0,6573 / 0,5895 / 0,6234` | `0,6208 / 0,5630 / 0,5919` | **`+0,0315`** (`X:+0,0365, Y:+0,0265`) |
| Ekim 14 `indy_20161014_04` | 12.222 | `0,6631 / 0,6390 / 0,6511` | `0,6462 / 0,6490 / 0,6476` | `0,6344 / 0,6354 / 0,6349` | **`+0,0127`** (`X:+0,0118, Y:+0,0136`) |
| Aralık `indy_20161206_02` | 13.802 | `0,5551 / 0,4368 / 0,4959` | `0,5603 / 0,4497 / 0,5050` | `0,4899 / 0,3897 / 0,4398` | **`+0,0652`** (`X:+0,0704, Y:+0,0600`) |
| Ocak `indy_20170127_03` | 16.381 | `0,4926 / 0,3886 / 0,4406` | `0,4923 / 0,4088 / 0,4505` | `0,4625 / 0,3968 / 0,4297` | **`+0,0208`** (`X:+0,0298, Y:+0,0120`) |
| **2-AYAR Ort (Haz+Eyl)** | — | `0,6347 / 0,6209 / 0,6278` | `0,6385 / 0,6385 / 0,6385` | `0,6201 / 0,6574 / 0,6388` | `-0,0003` (**eksen örtülmesi:** `X:+0,0184, Y:-0,0189`) |
| **6-AYAR Ort (tümü)** | — | `0,6051 / 0,5458 / 0,5754` | **`0,6055 / 0,5623 / 0,5839`** | `0,5746 / 0,5500 / 0,5623` | **`+0,0216`** (`X:+0,0309, Y:+0,0123`) |

> [!TIP]
> **Aşama 1 Kararı — `branch_readout` KİLİTLENDİ:** İlk 2 AYAR oturumunda `branch_readout` ile `branch_full` berabere kalıp (`0,6385` vs `0,6388`) eksenler zıt yönde birbirini örttüğü için tüm 6 AYAR oturumuna genişletildi. 6 AYAR'da `branch_readout` **5/6 oturumda** ve **her iki eksende birden** `branch_full`'ı açık farkla geçti (`+0,0216`; X `+0,0309`, Y `+0,0123`, Aralık'ta `+0,0652`). Üstelik Day-0 doğrulamasında da `branch_full`'dan yüksektir (`+0,0028`; `branch_none`'a göre Day-0 bedeli `-0,0150`, buna karşılık 6-AYAR kazancı `+0,0085`). Tam ince ayar omurgayı Day-0'a aşırı özelleştirip uzak günleri düşürdüğünden sonraki tüm aşamalar için **`branch_readout` (`mode=readout`)** referans kilitlendi.

Tekrar komutları:
- `uv run python experiments/v2_v9_study.py train_stage1 --out-dir runs/v9_specialization_shrink_20261215 --device cuda --seed 100`
- `uv run python experiments/v2_v9_study.py eval_stage1 --out-dir runs/v9_specialization_shrink_20261215 --device cuda --all-ayar`

---

## 2. Aşama 2 — Kilitli 1.000 Nöronlu `branch_readout` Üzerinde 32 Bileşenli PCA-NLMS

Yalnız `branch_readout`'ın Day-0 `train` (`[0, 499597)`) izlerinden çıkarılan 5 başlık birleşik ortak PCA tabanı (`pca_k32_n1000_392b23087329.pt`, sha256 `caf80813c17a…`): boyut **`(5000, 32)`**, `n=31.232`, açıklanan varyans **%70,64**. Öğrenilen tek çevrimiçi parametre `2×32 = 64` ağırlıktır.

| Oturum (`val`) | G0 (`X / Y / Ort`) | Tam NLMS 10.000 (`X / Y / Ort`) | PCA-NLMS 64 (`X / Y / Ort`) | Δ(PCA − Tam NLMS) | NLMS Kazancı (`vs G0`) | PCA Kazanç Koruması |
|---|---:|---:|---:|---:|---:|---:|
| Day-0 `indy_20160622_01` | `0,7653 / 0,7447 / 0,7550` | `0,7455 / 0,7525 / 0,7490` | `0,7236 / 0,7185 / 0,7211` | `-0,0279` | `-0,0061` | — |
| Haziran `indy_20160624_03` | `0,6362 / 0,7372 / 0,6867` | `0,6395 / 0,7727 / 0,7061` | `0,6177 / 0,7597 / 0,6887` | `-0,0173` | `+0,0194` | %10,4 |
| Eylül `indy_20160927_04` | `0,6409 / 0,5398 / 0,5904` | `0,5955 / 0,6805 / 0,6380` | `0,5698 / 0,6970 / 0,6334` | **`-0,0046`** | `+0,0476` | **%90,4** |
| Ekim 11 `indy_20161011_03` | `0,6573 / 0,5895 / 0,6234` | `0,6353 / 0,6752 / 0,6553` | `0,6197 / 0,6760 / 0,6478` | **`-0,0074`** | `+0,0319` | **%76,7** |
| Ekim 14 `indy_20161014_04` | `0,6462 / 0,6490 / 0,6476` | `0,6220 / 0,7297 / 0,6758` | `0,6060 / 0,7104 / 0,6582` | `-0,0177` | `+0,0282` | %37,4 |
| Aralık `indy_20161206_02` | `0,5603 / 0,4497 / 0,5050` | `0,5704 / 0,5822 / 0,5763` | `0,5215 / 0,5609 / 0,5412` | `-0,0351` | `+0,0713` | %50,8 |
| Ocak `indy_20170127_03` | `0,4923 / 0,4088 / 0,4505` | `0,5937 / 0,5776 / 0,5856` | `0,5632 / 0,5302 / 0,5467` | `-0,0389` | `+0,1351` | **%71,2** |
| **2-AYAR Ort (Haz+Eyl)** | `0,6385 / 0,6385 / 0,6385` | `0,6175 / 0,7266 / 0,6720` | `0,5938 / 0,7284 / 0,6611` | **`-0,0110`** (`X:-0,0237, Y:+0,0018`) | `+0,0335` | **%67,3 (GEÇTİ)** |
| **6-AYAR Ort (tümü)** | `0,6055 / 0,5623 / 0,5839` | `0,6094 / 0,6696 / 0,6395` | `0,5830 / 0,6557 / 0,6194` | **`-0,0202`** (`X:-0,0264, Y:-0,0139`) | `+0,0556` | **%63,7 (SINIRDA KALDI)** |

> [!WARNING]
> **Aşama 2 Kararı:** İlk 2 AYAR oturumunda 32 bileşenli PCA-NLMS 0,02 sınırını rahatça geçti (`Δ = -0,0110`; ancak **eksen uyarısı:** X `-0,0237` kaybederken Y `+0,0018` kazandı). Tüm 6 AYAR oturumunda ise ortalama kayıp **`-0,02016`** ile 0,02 sınırını `0,00016` puan aştı (Haziran–Ekim'de 4/4 sınır içinde, Aralık/Ocak uzak kaymalarda `-0,0351 / -0,0389`). İlk 2 AYAR'da geçtiği ve 6 AYAR'da sınırda olduğu için Aşama 4'te `500 + PCA` da eksiksiz ölçüldü.

Tekrar komutu: `uv run python experiments/v2_v9_study.py eval_stage2 --out-dir runs/v9_specialization_shrink_20261215 --branch branch_readout --device cuda --all-ayar`

---

## 3. Aşama 3 & 4 — 500 Nöron (250 Hızlı + 250 Yavaş) ve Birleşik `500 + PCA` Kıyaslaması

500 nöronlu model aynı kayıtlar, aynı bölmeler, `seed=100` ve Aşama 1 kararı (`mode=readout`) ile eğitildi:
- `common_pretrain_n500.pt` (`1ba7cfc37e33…`): çoklu-gün val `0,8016 @ ep 100/100` (1.000N `0,7897`).
- `branch_readout_n500.pt` (`cd1f82a6ab83…`): Day-0 val `0,7733 @ ep 70/90` (1.000N `0,7572`).
- 500N `V9Refs` (`refs_indy_n500_cd1f82a6ab83.pt`, sha256 `9a1af053dd48…`) ve kendi Day-0 `train` izlerinden 32 bileşenli PCA (`pca_k32_n500_cd1f82a6ab83.pt`, sha256 `39f7891ca09a…`, boyut **`(2500, 32)`**, açıklanan varyans **%75,46**) oluşturuldu.

### 3.1 Doğruluk Kıyaslaması (500N vs 1.000N, Eşit Koşullar)

| Oturum (`val`) | 1000N `G0` | 500N `G0` (`Δ`) | 1000N `full_nlms` | 500N `full_nlms` (`Δ`) | 1000N `pca_nlms` | 500N `pca_nlms` (`Δ vs 500 NLMS`) |
|---|---:|---:|---:|---:|---:|---:|
| Day-0 `20160622_01` | `0,7550` | `0,7586` (`+0,0036`) | `0,7490` | `0,7580` (`+0,0090`) | `0,7211` | `0,7295` (`-0,0285`) |
| Haz `20160624_03` | `0,6867` | `0,6875` (`+0,0008`) | `0,7061` | `0,6868` (`-0,0193`) | `0,6887` | `0,6775` (`-0,0093`) |
| Eyl `20160927_04` | `0,5904` | `0,6045` (`+0,0141`) | `0,6380` | `0,6464` (`+0,0084`) | `0,6334` | `0,6315` (`-0,0148`) |
| Ekm11 `20161011_03` | `0,6234` | `0,6197` (`-0,0037`) | `0,6553` | `0,6528` (`-0,0025`) | `0,6478` | `0,6571` (`+0,0043`) |
| Ekm14 `20161014_04` | `0,6476` | `0,6752` (`+0,0275`) | `0,6758` | `0,6839` (`+0,0081`) | `0,6582` | `0,6725` (`-0,0115`) |
| Ara `20161206_02` | `0,5050` | `0,4225` (`-0,0826`) | `0,5763` | `0,4395` (`-0,1369`) | `0,5412` | `0,3354` (`-0,1041`) |
| Oca `20170127_03` | `0,4505` | `0,4532` (`+0,0027`) | `0,5856` | `0,5474` (`-0,0382`) | `0,5467` | `0,5005` (`-0,0470`) |
| **2-AYAR Ort (Haz+Eyl)** | `0,6385` | **`0,6460` (`+0,0074`, GEÇTİ)** | `0,6720` | **`0,6666` (`-0,0055`, GEÇTİ)** | `0,6611` | **`0,6545` (`-0,0121`, GEÇTİ)** |
| **6-AYAR Ort (tümü)** | `0,5839` | **`0,5771` (`-0,0068`, GEÇTİ)** | `0,6395` | **`0,6095` (`-0,0301`, KALDI)** | `0,6194` | **`0,5791` (`-0,0304`, KALDI)** |

Eksen kırılımı (6-AYAR):
- `500N vs 1000N (G0)`: `ΔX = +0,0035`, `ΔY = -0,0172`, `ΔOrt = -0,0068` → **GEÇTİ** (not: X'teki ufak artış Y'deki `-0,0172` kaybı kısmen dengeliyor).
- `500N vs 1000N (full_nlms)`: `ΔX = -0,0139`, `ΔY = -0,0462`, `ΔOrt = -0,0301` → **KALDI** (Aralık `20161206_02` tek başına 500N'de sert düşüş gösterdi).
- `500N + PCA vs 1000N full_nlms`: `ΔX = -0,0380`, `ΔY = -0,0829`, `ΔOrt = -0,0604` → **KALDI**.

### 3.2 Donanım Maliyeti (Aynı Makine: RTX 4060 CUDA & CPU, Ayrı Tahmin ve Güncelleme Süresi)

| Model & Koşul | Toplam Param | Çevrimiçi Param | Model Bellek | Çevrimiçi Durum | PCA Bazı | CPU Tahmin (µs/adım) | CPU Güncelleme (µs/adım) | CUDA Tahmin (µs/adım) | CUDA Güncelleme (µs/adım) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1000N G0` | 1.109.010 | 0 | 4,49 MB | 0 B | 0 B | 550,7 | 0,0 | 972,8 | 0,0 |
| `1000N full_nlms` | 1.109.010 | **10.000** | 4,49 MB | 40,0 KB | 0 B | 550,7 | 162,0 | 972,8 | 388,6 |
| `1000N pca_nlms` | 1.109.010 | **64** | 4,49 MB | **256 B** | 660 KB | 591,1 | **46,5** | 1.104,3 | **216,4** |
| `500N G0` | **304.510** | 0 | **1,25 MB** | 0 B | 0 B | **378,0** | 0,0 | 988,6 | 0,0 |
| `500N full_nlms` | **304.510** | **5.000** | **1,25 MB** | 20,0 KB | 0 B | **378,0** | 155,3 | 988,6 | 409,6 |
| `500N pca_nlms` | **304.510** | **64** | **1,25 MB** | **256 B** | 330 KB | 414,7 | **46,2** | 1.119,2 | **223,7** |

*(Not: CUDA tek-adım `B=1` gecikmesi çekirdek başlatma yüküyle sınırlıdır; tüm koşullar 4.000 µs gerçek zamanlı adım bütçesinin rahatça altındadır. Peak CUDA tahsisli bellek: 1000N `180,0–180,9 MB`, 500N `193,5 MB` PyTorch önbelleği dahil.)*

Tekrar komutları:
- `uv run python experiments/v2_v9_study.py train_stage3 --out-dir runs/v9_specialization_shrink_20261215 --mode readout --device cuda --seed 100`
- `uv run python experiments/v2_v9_study.py eval_stage4 --out-dir runs/v9_specialization_shrink_20261215 --mode readout --device cuda --all-ayar`

---

## 4. Nihai TEST (`n=2`) ve EK (`n=6`) Doğrulaması (`test` Dilimi)

AYAR kararlarına göre kilitli ana yöntem **`1000n_readout + full_nlms`** (etiketsiz `G0`'da `500n_readout` da 0,02 sınırından geçti). Şeffaflık kuralı gereği sınırı aşan adaylar dahil tüm kombinasyonlar tek seferlik TEST/EK doğrulamasında raporlandı:

| Grup & Oturum (`test`) | Bins | 1000N `G0` (`X / Y / Ort`) | 1000N `full_nlms` (`X / Y / Ort`) | 1000N `pca_nlms` (`Ort`) | 500N `G0` (`X / Y / Ort`) | 500N `full_nlms` (`X / Y / Ort`) | 500N `pca_nlms` (`Ort`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| TEST `20160630_01` | 44.063 | `-0,1049 / -0,1015 / -0,1032` | `-0,0138 / 0,1056 / 0,0459` | `-0,1348` | `-0,0955 / -0,1332 / -0,1144` | `-0,0233 / 0,0176 / -0,0029` | `-0,2121` |
| TEST `20170131_02` | 21.619 | `0,7002 / 0,5532 / 0,6267` | `0,6883 / 0,6427 / 0,6655` | `0,6368` | `0,7024 / 0,5666 / 0,6345` | `0,6878 / 0,6685 / 0,6782` | `0,6467` |
| EK `20160627_01` | 102.684 | `0,7051 / 0,7739 / 0,7395` | `0,7098 / 0,8076 / 0,7587` | `0,7318` | `0,6855 / 0,7752 / 0,7303` | `0,6832 / 0,7915 / 0,7373` | `0,7132` |
| EK `20160916_01` | 10.764 | `0,7361 / 0,6599 / 0,6980` | `0,7535 / 0,7156 / 0,7345` | `0,7309` | `0,7314 / 0,6744 / 0,7029` | `0,7448 / 0,7240 / 0,7344` | `0,7349` |
| EK `20161006_02` | 11.862 | `0,5571 / 0,4925 / 0,5248` | `0,5716 / 0,6033 / 0,5875` | `0,5735` | `0,5231 / 0,5667 / 0,5449` | `0,5106 / 0,6755 / 0,5930` | `0,5865` |
| EK `20161027_03` | 13.397 | `0,4871 / 0,4015 / 0,4443` | `0,5480 / 0,4473 / 0,4977` | `0,4357` | `0,5748 / 0,3530 / 0,4639` | `0,5516 / 0,4108 / 0,4812` | `0,4336` |
| EK `20161207_02` | 10.416 | `0,5746 / 0,5157 / 0,5452` | `0,5785 / 0,6133 / 0,5959` | `0,5575` | `0,5820 / 0,5213 / 0,5516` | `0,5832 / 0,6358 / 0,6095` | `0,5815` |
| EK `20170124_01` | 15.810 | `-0,1182 / -0,0924 / -0,1053` | `0,0775 / 0,1286 / 0,1031` | `-0,1191` | `-0,1128 / -0,0158 / -0,0643` | `0,0805 / 0,0938 / 0,0871` | `-0,0260` |
| **TEST Ort (`n=2`)** | — | `0,2977 / 0,2259 / 0,2618` | **`0,3372 / 0,3742 / 0,3557`** | `0,2510` | `0,3035 / 0,2167 / 0,2601` | `0,3322 / 0,3430 / 0,3376` | `0,2173` |
| **EK Ort (`n=6`)** | — | `0,4903 / 0,4585 / 0,4744` | **`0,5398 / 0,5526 / 0,5462`** | `0,4850` | **`0,4973 / 0,4791 / 0,4882`** | `0,5256 / 0,5552 / 0,5404` | `0,5039` |
| **TEST+EK Ort (`n=8`)** | — | `0,4421 / 0,4003 / 0,4212` | **`0,4892 / 0,5080 / 0,4986`** | `0,4265` | **`0,4489 / 0,4135 / 0,4312`** | **`0,4773 / 0,5022 / 0,4897`** | `0,4323` |

Tekrar komutu: `uv run python experiments/v2_v9_study.py eval_final --out-dir runs/v9_specialization_shrink_20261215 --mode readout --include-500 --include-pca --device cuda`

---

## 5. Temel Bulgular ve Gmail Özet Metni

1. **Day-0 Aşırı Özelleşmesi Kanıtlandı (Aşama 1):** Ortak ön eğitimli 1.000 nöronlu omurgayı dondurup yalnız 5 çıkış başlığını Day-0'a uyarlamak (`branch_readout`), tüm ağı ince ayarlamaya (`branch_full`) kıyasla 6 AYAR oturumunda **`+0,0216` R²** (`X +0,0309`, `Y +0,0123`) kazanç sağladı ve Day-0 val'de bile daha yüksek çıktı (`0,7550 vs 0,7523`).
2. **500 Nöron Küçültmesi Çok Güçlü (Aşama 3 & Final):** `250+250` nöronlu `branch_readout_n500` modeli ağırlıkları **`3,64×`** küçültürken (`4,49 → 1,25 MB`) ve CPU tahminini **`1,46×`** hızlandırırken, 6 AYAR'da `G0` ile sınırı geçti (`-0,0068`), 8 oturumluk kör **TEST+EK** doğrulamasında ise `G0`'da 1.000 nöronu **`+0,0100`** geçti (`0,4312 vs 0,4212`) ve `full_nlms`'te kaybı yalnız **`-0,0088`** (`0,4897 vs 0,4986`, TEST `-0,0180`, EK `-0,0058`) düzeyinde tuttu. (Tek istisna: AYAR'da Aralık `20161206_02` oturumunda 500N `full_nlms` belirgin düştüğü için 6-AYAR ortalaması `-0,0301` ile sınırda kaldı.)
3. **32 Bileşenli Sabit Day-0 PCA-NLMS Sınırı (Aşama 2 & Final):** 64 ağırlıkla (`156×` azalma) orta düzey kaymalarda yüksek kazanç koruyor (Eylül AYAR %90,4, Ekim 11 %76,7, EK `20160916` `0,7309 vs 0,7345`), ancak şiddetli/alt-uzay dışı kaymalarda (AYAR Aralık/Ocak; TEST `20160630_01` ve EK `20170124_01`) Day-0'a sabit 32-PC alt-uzayı tam NLMS'in kurtarma kapasitesine ulaşamıyor (TEST+EK `0,4265 vs 0,4986`). Bu nedenle yüksek doğruluk gereken çevrimiçi uyarlamada **tam gecikme telafili NLMS (`1000n_readout` ana, `500n_readout` hafif aday)** önerilir.
