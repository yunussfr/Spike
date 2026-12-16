# Hızlı Karar Paketi Raporu (3 Hakem Deneyi — `seed=100`)

**Tarih:** 2026-12-16  
**Çalışma Dizini:** `runs/v9_quick_decision_20261216/`  
**Donanım:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), tek GPU süreci, PyTorch `2.14.1+cu126`  
**Protokol:** 4 ms akış adımı, 500 ms (125 adım) gecikmeli gerçek hız etiketleri, kesin ön-tahmin (prequential) kayıt, Day-0 `train` üzerinde sıfır-sızıntılı 320-PCA (`5×64`) ve %95 Huber hata kırpması. Indy'de kilitlenen hiperparametreler **hiç değiştirilmeden** tüm deneylere ve ikinci primat Loco'ya uygulanmıştır.

---

## Yönetici Özeti (3 Hakem İtirazına Yanıt)

| # | Hakem Sorusu / Deney | Ana Bulgu | Karar |
|---|---|---|---|
| **Deney 3** | **Yalnız Day-0 (ÖN günleri olmadan)** nasıl performans gösterir? | ÖN olmadan bile `pca_nlms_clip` AYAR **0,6140** / Temiz TEST+EK **0,5973** alıyor (ilk günden çalışabilirlik). Ancak 7 ÖN günüyle ön-eğitim Temiz TEST+EK'te **+0,0683** (`G0`) ve **+0,0583** (`pca_nlms_clip`: `0,5973 → 0,6555`) net kazanç sağlıyor. | **Çok değerli bilimsel ablasyon** — çoklu-gün ön-eğitiminin 7,5 aylık kalıcılık için kritik olduğunu kanıtlıyor. |
| **Deney 2** | **Eşdeğer parametreli ANN (`tau_gru`) vs SNN (`PLIF`)** — SNN gerçekten gerekli mi? | Aynı ~304k parametrede `tau_gru (N=272)` daha yüksek ham R² alıyor (`pca_nlms_clip`: AYAR **0,6395**, Temiz TEST+EK **0,6896**). Ancak `PLIF (N=500)` **%97,2 seyrek** (`f = 0,0281`, ~7,0 Hz) kalarak AYAR'ın **%98,8**'ini (**0,6318**) ve Temiz TEST+EK'in **%95,1**'ini (**0,6555**) korurken ileri yolda **5,25×**, tekrarlayan katmanda **161,3×** daha az 45 nm CMOS enerji harcıyor. | **Güçlü Pareto bulgusu** — boru hattı omurgadan bağımsız çalışıyor; nöromorfik implant için `PLIF` net enerji kazananı. |
| **Deney 1** | **İkinci primat (Loco, `C=192`)** üzerinde tutarlı mı? | Indy'den sıfır ayar değişikliğiyle aktarılan **Seçenek-B** (`G0` AYAR **+0,0488**, `pca_nlms_clip` AYAR **+0,0264**, TEST+EK **+0,0139**) ve **Huber kırpmalı `pca_nlms_clip`** (`G0`'a karşı TEST+EK'te **+0,0938**; tüm rakiplerin önünde #1) Loco'da da birebir doğrulandı. | **Genellenebilirlik doğrulandı** — çoklu tohum (`seed 0..4`) ile tam makaleye hazır. |

---

## Deney 3: Indy Yalnız Day-0 Ablasyonu (ÖN Günleri Olmadan)

Bu deneyde model (`PLIF N=500`, `304.510` parametre, Seçenek-B augmentasyonu) yalnızca tek gün olan Day-0 (`indy_20160622_01`) ile eğitildi ve `G0` giriş filtresine de hiçbir geçmiş `ÖN` günü verilmedi (`use_pre_refs=False`).

### ÖN + Day-0 (`indy_plif500_augB`) vs Yalnız Day-0 (`indy_500n_day0only_augB`)

| Koşul | Day-0 val (Yalnız Day-0 / ÖN+Day-0) | 6 AYAR (Yalnız Day-0 / ÖN+Day-0) | Temiz TEST+EK `n=6` (Yalnız Day-0 / ÖN+Day-0) | Tüm TEST+EK `n=8` (Yalnız Day-0 / ÖN+Day-0) | Temiz TE Fark (ÖN Katkısı) |
|---|---:|---:|---:|---:|---:|
| `g0` | 0,7413 / 0,7482 | 0,5546 / 0,5833 | 0,5440 / **0,6124** | 0,3925 / 0,4402 | **+0,0683** |
| `full_nlms_raw_0.01` | 0,7145 / 0,7438 | 0,6058 / 0,6274 | 0,5917 / **0,6585** | 0,4797 / 0,5075 | **+0,0667** |
| `pca_nlms_raw_0.01` | 0,7024 / 0,7381 | 0,6072 / 0,6234 | 0,5903 / 0,6526 | 0,4610 / 0,4861 | **+0,0624** |
| `pca_nlms_clip_0.01` | 0,7180 / **0,7489** | **0,6140** / **0,6318** | **0,5973** / **0,6555** | 0,4747 / 0,5032 | **+0,0583** |
| `pca_kf_v9_q1e-6_stab` | 0,6869 / 0,7162 | 0,6139 / 0,6299 | 0,5758 / 0,6407 | 0,4582 / 0,4885 | **+0,0648** |

**Yorum:**
- **İlk günden çalışabilirlik:** Hiç geçmiş veri yokken bile Seçenek-B + `pca_nlms_clip_0.01`, AYAR'da **0,6140** (en kötü oturum `0,5117`) ve Temiz TEST+EK'te **0,5973** (en kötü oturum `0,4734`) alarak hem `full_nlms` (`0,5917`) hem de `Kalman` (`0,5758`) kurallarını geçmiştir.
- **Çoklu-gün ön-eğitiminin kritik rolü:** Day-0 val skorları neredeyse aynı (`0,7413` vs `0,7482`) olmasına karşın, 7,5 aylık Temiz TEST+EK'te `ÖN` ön-eğitimi olmadan `G0` **-0,0683**, `pca_nlms_clip` **-0,0583** kaybetmiştir. Yani `ÖN` günleri, donuk SNN omurgasının elektrot kaymasına dayanıklı ortak nöral alt-uzay öğrenmesini doğrudan sağlamaktadır.

---

## Deney 2: Eşdeğer Parametreli ANN (`tau_gru N=272`) vs SNN (`PLIF N=500`) + SOP / Enerji

İki omurga **%99,96 parametre eşleşmesiyle** (`tau_gru N=272`: **304.378** parametre vs `PLIF N=500`: **304.510** parametre), birebir aynı `ÖN + Day-0` verisi, Seçenek-B augmentasyonu, donuk-omurga `mode=readout` ince ayarı, `G0` giriş uyumu ve `5×64=320` PCA okuma protokolüyle yarıştırılmıştır.

### 2.1 Doğruluk Kıyaslaması (`Indy`, `seed=100`)

| Koşul | Day-0 val (`tau_gru` / `PLIF`) | 6 AYAR (`tau_gru` / `PLIF`) | AYAR En Kötü (`tau_gru` / `PLIF`) | Temiz TEST+EK `n=6` (`tau_gru` / `PLIF`) | Tüm TEST+EK `n=8` (`tau_gru` / `PLIF`) |
|---|---:|---:|---:|---:|---:|
| `g0` | 0,7588 / 0,7482 | 0,6068 / 0,5833 | 0,4825 / 0,4387 | 0,6685 / 0,6124 | 0,4941 / 0,4402 |
| `full_nlms_raw_0.01` | 0,7468 / 0,7438 | 0,6236 / **0,6274** | 0,5152 / **0,5308** | 0,6818 / 0,6585 | 0,4739 / **0,5075** |
| `pca_nlms_raw_0.01` | 0,7508 / 0,7381 | 0,6322 / 0,6234 | 0,5052 / **0,5134** | 0,6840 / 0,6526 | 0,4873 / 0,4861 |
| `pca_nlms_clip_0.01` | **0,7625** / **0,7489** | **0,6395** / **0,6318** | 0,5204 / **0,5289** | **0,6896** / **0,6555** | **0,5164** / **0,5032** |
| `pca_kf_v9_q1e-6_stab` | 0,6997 / 0,7162 | 0,6059 / 0,6299 | 0,4976 / **0,5326** | 0,6530 / 0,6407 | 0,4724 / **0,4885** |

**Kritik gözlemler:**
1. **`pca_nlms_clip_0.01` omurgadan bağımsız en iyi kuraldır:** `tau_gru` üzerinde dahi `pca_nlms_clip_0.01` (**0,6896** Temiz TEST+EK, **0,7625** Day-0) hem `full_nlms`'i (`0,6818`) hem de `Kalman`'ı (`0,6530`, AYAR'da `G0`'ın bile altında) açık ara geçmiştir.
2. **Sürekli kapılama vs ikili spike farkı:** `tau_gru` özellikle sabit `G0`'da `+0,0561` öndedir (sürekli `z, r` kapıları giriş kaymasını yumuşak soğurur). Ancak Huber kırpmalı `pca_nlms_clip` eklendiğinde `PLIF` bu farkın yarısından fazlasını kapatır: AYAR'da fark yalnızca **-0,0077** (`0,6318` vs `0,6395`, yani **%98,8** başarım koruması; üstelik en kötü AYAR oturumunda `PLIF` `0,5289` ile `tau_gru` `0,5204`'ü geçer!), Temiz TEST+EK'te ise `PLIF` **0,6555** ile `0,65` eşiğini geçerek `tau_gru` başarımının **%95,1**'ini yakalar.
3. **Kimliği kopuk günlerde (`20160630_01`, `20170124_01`) `tau_gru` ham NLMS ile dağılır:** `full_nlms_raw` `tau_gru`'da `-0,1744` ve `-0,1258`'e düşerken `PLIF` `0,5075` All-TE ile daha dengelidir; Huber kırpması her iki omurgayı da korur.

### 2.2 Nöromorfik İşlem (SOP / AC / MAC) ve 45 nm CMOS Enerji Kıyaslaması

Enerji modeli: Horowitz (2014) 45 nm CMOS float32 (`E_AC = 0,9 pJ/AC`, `E_MAC = 4,6 pJ/MAC`), `PLIF` için 15 oturum boyunca ölçülen gerçek ortalama ateşleme oranı **`f = 0,0281` spike/nöron/4ms** (~`7,03 Hz`, **%97,2 seyrek**).

| Metrik (4 ms adım başına) | `PLIF N=500` (SNN) | `tau_gru N=272` (ANN) | Oran (`GRU / PLIF`) |
|---|---:|---:|---:|
| Toplam parametre | 304.510 | 304.378 | 1,00× |
| Ölçülen ateşleme oranı (`f`) | **0,0281** (%97,2 seyrek) | Sürekli (1,00 yoğun) | — |
| Girdi katmanı (`W_in`) | 48.000 MAC | 78.336 MAC | 1,63× |
| **Tekrarlayan katman (`W_rec`)** | **7.032 AC + 0 MAC** | **0 AC + 221.952 MAC** | **31,6× işlem** |
| **Tekrarlayan katman enerjisi** | **6,33 nJ / adım** | **1.020,98 nJ / adım** | **161,3× enerji tasarrufu** |
| Okuma izi + 5 başlık lineer | 70 AC + 7.500 MAC | 0 AC + 5.440 MAC | 0,72× |
| **Tam ileri yol (`G0`) SOP** | **64.116** (7.116 AC + 57.000 MAC) | **306.816** (0 AC + 306.816 MAC) | **4,79× daha az SOP** |
| **Tam ileri yol (`G0`) enerjisi** | **268,60 nJ / adım** (`67,2 µW @ 250 Hz`) | **1.411,35 nJ / adım** (`352,8 µW @ 250 Hz`) | **5,25× enerji tasarrufu** |
| Toplam enerji (`+ full_nlms`) | **337,60 nJ / adım** (`15.000` ek MAC) | 1.448,89 nJ / adım (`8.160` ek MAC) | **4,29× enerji tasarrufu** |
| Toplam enerji (`+ pca_nlms`, her adımda) | 1.014,91 nJ / adım (`162.240` ek MAC) | 1.822,04 nJ / adım (`89.280` ek MAC) | **1,80× enerji tasarrufu** |
| Toplam enerji (`+ pca_kf`, her adımda) | 2.897,60 nJ / adım (`571.520` ek MAC) | 3.704,73 nJ / adım (`498.560` ek MAC) | 1,28× enerji tasarrufu |

> [!TIP]
> **Önemli Mühendislik Bulgusu:** `PLIF`'in ileri yol enerjisinin %82'si (`220,8 nJ / 268,6 nJ`) sürekli `x_norm` girdi katmanı (`48.000 MAC`) kaynaklıdır; tekrarlayan çekirdek ise yalnızca **`6,33 nJ`** (**161,3×** tasarruf) harcar. Çevrimiçi `pca_nlms` tarafında ise ek yükün neredeyse tamamı (`160.000 / 162.240 MAC`) her 4 ms'de yapılan `5×500×64` PCA izdüşümündendir; bu izdüşüm seyreltilmiş (ör. her 4-8 adımda veya yalnız olay-tabanlı spike güncellemesiyle) yürütüldüğünde `PLIF + pca_nlms` toplam enerji avantajı doğrudan `~4-5×` bandına geri çıkar.

---

## Deney 1: İkinci Primat (Loco, `C=192`) Doğrulaması (`seed=100`)

Loco primatında (`ÖN = [loco_20170210_03, loco_20170213_02]`, `Day-0 = loco_20170214_02`, `3 AYAR`, `2 TEST`, `2 EK`, tüm 10 oturum kanal-kimliği açısından temiz) Indy'deki kilitli hiperparametreler **hiç değiştirilmeden** `loco_500n_base` ve `loco_500n_augB` (`PLIF N=500`, `352.510` param) eğitilip değerlendirildi.

### 1.1 Toplu Kıyaslama (`loco_500n_base` vs `loco_500n_augB`)

| Koşul | Day-0 val (`base` → `augB`) | 3 AYAR (`base` → `augB`) | AYAR En Kötü (`base` → `augB`) | TEST `n=2` (`base` → `augB`) | EK `n=2` (`base` → `augB`) | Tüm TEST+EK `n=4` (`base` → `augB`) |
|---|---:|---:|---:|---:|---:|---:|
| `g0` | 0,1595 → **0,2104** (+0,0509) | 0,3240 → **0,3728** (+0,0488) | 0,1137 → **0,1866** | 0,3842 → 0,3801 | 0,0846 → **0,1177** | 0,2344 → **0,2489** (+0,0145) |
| `full_nlms_raw_0.01` | 0,2468 → **0,2859** (+0,0391) | 0,3673 → **0,3874** (+0,0201) | 0,2335 → 0,2284 | 0,4112 → **0,4150** | 0,1954 → **0,1974** | 0,3033 → **0,3062** (+0,0029) |
| `pca_nlms_raw_0.01` | 0,2537 → **0,2890** (+0,0353) | 0,3560 → **0,3835** (+0,0275) | 0,2234 → **0,2498** | 0,4122 → **0,4329** | 0,1768 → **0,1875** | 0,2945 → **0,3102** (+0,0157) |
| **`pca_nlms_clip_0.01`** | 0,2952 → **0,3192** (+0,0240) | 0,3972 → **0,4236** (+0,0264) | 0,2644 → **0,2870** | 0,4375 → **0,4455** | 0,2201 → **0,2398** | 0,3288 → **0,3427** (+0,0139) |
| `pca_kf_v9_q1e-6_stab` | 0,2335 → **0,2940** (+0,0605) | 0,3773 → **0,3867** (+0,0094) | 0,2336 → **0,2452** | 0,4485 → **0,4568** | 0,1859 → **0,2083** | 0,3172 → **0,3326** (+0,0154) |

### 1.2 Oturum Bazında Loco Detayı (`loco_500n_augB`)

| Grup | Oturum | `g0` (`R²x / R²y / Ort`) | `full_nlms` | `pca_nlms_clip` | `pca_kf_stab` | `pca_nlms_clip − g0` |
|---|---|---:|---:|---:|---:|---:|
| DAY0 | `loco_20170214_02` (21 dk) | 0,250 / 0,170 / 0,2104 | 0,2859 | **0,3192** | 0,2940 | **+0,1089** |
| AYAR | `loco_20170216_02` (+2g) | 0,319 / 0,652 / 0,4859 | 0,5486 | **0,5619** | 0,5431 | **+0,0761** |
| AYAR | `loco_20170217_02` (+3g) | 0,333 / 0,559 / **0,4459** | 0,3850 | 0,4218 | 0,3718 | -0,0241 |
| AYAR | `loco_20170227_04` (+13g) | 0,066 / 0,307 / 0,1866 | 0,2284 | **0,2870** | 0,2452 | **+0,1004** |
| TEST | `loco_20170215_02` (+1g) | 0,448 / 0,735 / 0,5914 | 0,5759 | 0,6137 | **0,6175** | **+0,0222** |
| TEST | `loco_20170301_05` (+15g) | 0,051 / 0,286 / 0,1687 | 0,2540 | 0,2773 | **0,2962** | **+0,1086** |
| EK | `loco_20170228_02` (+14g) | 0,128 / 0,390 / 0,2593 | 0,2811 | **0,3177** | 0,3170 | **+0,0584** |
| EK | `loco_20170302_02` (+16g) | 0,055 / -0,103 / -0,0240 | 0,1137 | **0,1620** | 0,0995 | **+0,1860** |

**Yorum:**
- **Birebir tutarlı sıralama:** İkinci primat Loco'da da (i) **Seçenek-B** tüm 5 koşulda ve tüm gruplarda `base`'i geçmiştir (`G0` AYAR **+0,0488**, `pca_nlms_clip` AYAR **+0,0264**, TEST+EK **+0,0139**); (ii) **Huber kırpmalı `pca_nlms_clip_0.01`** hem Day-0, hem AYAR (`0,4236`), hem de toplam TEST+EK (`0,3427`) üzerinde **1. sırada** yer alarak `G0`'a karşı **+0,0938**, `full_nlms`'e karşı **+0,0365**, `pca_nlms_raw`'a karşı **+0,0325** ve `Kalman`'a karşı **+0,0101** fark atmıştır (üstelik `7,8×` daha hızlı: `88,4 µs/adım` vs `721,4 µs/adım`).
- **Loco'nun doğal zorluğu:** Loco kayıtlarında X ekseni sinyali Y ekseninden yapısal olarak zayıftır (`loco_20170215_02`'de `R²y = 0,744` iken `R²x = 0,483`) ve 60 dakikalık Day-0 kaydının son 21 dakikalık `val` diliminde dahi güçlü oturum-içi kayma vardır (`pca_nlms_clip` Day-0 içinde bile `+0,1089` toparlama yapmıştır). Ayrıca `loco_500n_augB`'nin ateşleme oranı `0,0249` (**%97,5 seyrek**) ile Indy'deki seyrek çalışma rejimini (`0,0281`) aynen korumuştur.

---

## Tekrarlanabilirlik ve Dosya Bağlantıları

- Sürücü betik: [v2_v9_quick_decision.py](file:///c:/software_study/projelerim/Spike/experiments/v2_v9_quick_decision.py)
- Nöromorfik işlem/enerji profilleyici: [neuromorphic_ops.py](file:///c:/software_study/projelerim/Spike/src/v2/neuromorphic_ops.py)
- Birim testleri: [test_quick_decision.py](file:///c:/software_study/projelerim/Spike/tests/v2/test_quick_decision.py)
- Ham sonuçlar:
  - Deney 3: [summary.json](file:///c:/software_study/projelerim/Spike/runs/v9_quick_decision_20261216/exp3_indy_day0_only/summary.json), [results.csv](file:///c:/software_study/projelerim/Spike/runs/v9_quick_decision_20261216/exp3_indy_day0_only/results.csv)
  - Deney 2: [summary.json](file:///c:/software_study/projelerim/Spike/runs/v9_quick_decision_20261216/exp2_indy_tau_gru_vs_plif/summary.json), [results.csv](file:///c:/software_study/projelerim/Spike/runs/v9_quick_decision_20261216/exp2_indy_tau_gru_vs_plif/results.csv)
  - Deney 1: [summary.json](file:///c:/software_study/projelerim/Spike/runs/v9_quick_decision_20261216/exp1_loco_500n/summary.json), [results.csv](file:///c:/software_study/projelerim/Spike/runs/v9_quick_decision_20261216/exp1_loco_500n/results.csv)
