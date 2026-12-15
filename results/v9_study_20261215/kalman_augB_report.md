# 500N Çıkış Adaptasyonu (320-PCA NLMS vs Kalman + Huber Kırpma) ve Seçenek B Augmentation Raporu

**Kapsam:** Mevcut `500n_readout` (`250+250` nöron, `seed=100`, `mode=readout`, RTX 4060) üzerinde aynı başlık başına `k=64` (toplam `320` bileşen) PCA özellikleriyle `G0`, `tam NLMS`, `PCA-NLMS` (ham + Day-0 %95 Huber kırpmalı) ve `PCA-Kalman` (V9 KF + WoLF) kıyaslandı. Ardından aynı 500N mimarisi **Seçenek B augmentation** (pencere boyu sabit kanal grubu zayıflatma `p=0,50`, oran `%10–25`, kazanç `0,15–0,50×` + hafif kanal takası `p_swap=0,25`, `swap_frac=0,08`) ile yeniden eğitilip AYAR ve tek seferlik TEST/EK üzerinde doğrulandı.

---

## 1. Eğitim Verisi Bütünlüğü (ÖN Denetimi)
- Tüm **7/7 `ÖN`** eğitim oturumu temizdir (`tunX ∈ [+0,447, +0,644]`, `tunY ∈ [+0,454, +0,647]`). Eğitim ve AYAR setinde kanal kimliği kopuk oturum yoktur.
- Kanal kimliği kopuk (`ρ ≈ 0`) iki kayıt yalnız `TEST` (`indy_20160630_01`) ve `EK` (`indy_20170124_01`) içindedir. Nihai TEST/EK sonuçları hem **temiz (`n=6`, kimlik korunan)** hem de **tüm (`n=8`, filtresiz)** olarak ayrı verilmiştir.

---

## 2. Bölüm 1 — Mevcut `500n_readout` Üzerinde 320-PCA NLMS vs Kalman (6 AYAR)

Başlık başına `k=64` PCA (`5×64=320`, açıklanan varyans **%85,87**, Day-0 %95 Huber kırpma eşiği `[0,627, 0,678]`):

| Koşul | Çevrimiçi Param | Day-0 Val | 6-AYAR `R²x / R²y / Ort` | En Kötü AYAR (`1206_02`) | Adaptasyon Süresi (µs/adım) |
|---|---:|---:|---:|---:|---:|
| `g0` | 0 | `0,7586` | `0,6091 / 0,5451 / 0,5771` | `0,4225` | `0,0` |
| `full_nlms_raw_0.01` | 5.000 | `0,7580` | `0,5955 / 0,6234 / 0,6095` | `0,4395` | `212,5` |
| `full_nlms_clip_0.01` | 5.000 | **`0,7643`** | `0,6076 / 0,6079 / 0,6077` | `0,4563` | `382,9` |
| `pca_nlms_raw_0.01` | 640 | `0,7430` | `0,5895 / 0,6190 / 0,6043` | `0,4154` | `52,1` |
| **`pca_nlms_clip_0.01`** | **640** | `0,7549` | `0,6052 / 0,6201 /` **`0,6127`** | **`0,4531`** | **`82,6`** |
| `pca_kf_v9_q1e-5` *(sönümlemesiz)* | 640 | `0,6342` | `0,4436 / 0,5167 / 0,4801` | `0,2944` | `821,2` |
| **`pca_kf_v9_q1e-6_stab`** | **640** | `0,7225` | `0,5934 / 0,6372 /` **`0,6153`** | **`0,4605`** | `631,8` |

---

## 3. Bölüm 2 — Seçenek B Augmentation Kıyaslaması (`500n_base` vs `500n_augB`, 6 AYAR)

`500n_augB` (`branch_readout_n500_augB.pt`, sha256 `378118bad4ca…`, 320-PCA açıklanan varyans **%87,58**, Day-0 %95 kırpma `[0,790, 0,855]`):

| Koşul | `500n_base` 6-AYAR (En Kötü) | `500n_augB` 6-AYAR (En Kötü) | Δ 6-AYAR (`augB − base`) | Δ En Kötü | Δ Day-0 |
|---|---:|---:|---:|---:|---:|
| `g0` | `0,5771` (`0,4225`) | **`0,5833`** (`0,4387`) | **`+0,0062`** | **`+0,0163`** | `-0,0104` |
| `full_nlms_raw_0.01` | `0,6095` (`0,4395`) | **`0,6274`** (`0,5308`) | **`+0,0179`** | **`+0,0914`** | `-0,0142` |
| `pca_nlms_raw_0.01` | `0,6043` (`0,4154`) | **`0,6234`** (`0,5134`) | **`+0,0192`** | **`+0,0980`** | `-0,0049` |
| **`pca_nlms_clip_0.01`** | `0,6127` (`0,4531`) | **`0,6318`** (`0,5289`) | **`+0,0191`** | **`+0,0758`** | `-0,0060` |
| `pca_kf_v9_q1e-6_stab` | `0,6153` (`0,4605`) | **`0,6299`** (`0,5326`) | **`+0,0147`** | **`+0,0720`** | `-0,0063` |

### Ağır Kaymalı AYAR Oturumlarında Zaman İçi Uyum (`Erken → Orta → Geç` R² / MSE)
- **`indy_20161206_02` (`500n_augB`):**
  - `g0`: `+0,489 → +0,456 → +0,462` (`MSE: 0,0597 → 0,0287 → 0,0556`)
  - `pca_kf_v9_q1e-6_stab`: **`+0,561`** (en hızlı erken uyum!) `→ +0,415 → +0,561`
  - `pca_nlms_clip_0.01`: `+0,528 →` **`+0,474`** (en kararlı orta!) `→` **`+0,563`** (en yüksek geç!)
- **`indy_20170127_03` (`500n_augB`):**
  - `g0`: `+0,442 → +0,405 → +0,483`
  - `pca_kf_v9_q1e-6_stab`: **`+0,538 → +0,557`** `→ +0,572`
  - `pca_nlms_clip_0.01`: `+0,502 → +0,527 →` **`+0,580`**

---

## 4. Bölüm 3 — Nihai Tek Seferlik TEST (`n=2`) + EK (`n=6`) Doğrulaması

| Model & Koşul | Temiz TEST+EK (`n=6`, Kimlik Korunan) | En Kötü Temiz (`1027_03`) | Tüm TEST+EK (`n=8`, Kopuk 2 Gün Dahil) | Süre (µs/adım) |
|---|---:|---:|---:|---:|
| `500n_base` `g0` | `0,6047` | `0,4639` | `0,4312` | `0,0` |
| `500n_base` `full_nlms_raw_0.01` | `0,6390` | `0,4812` | `0,4897` | `211,0` |
| `500n_base` `pca_nlms_raw_0.01` | `0,6318` | `0,4633` | `0,4686` | `52,2` |
| `500n_base` `pca_nlms_clip_0.01` | `0,6371` | `0,4873` | `0,4882` | `81,5` |
| `500n_base` `pca_kf_v9_q1e-6_stab` | `0,6230` | `0,4839` | `0,4761` | `629,5` |
| **`500n_augB` `g0`** | **`0,6124`** (`+0,0077`) | **`0,4779`** | **`0,4402`** (`+0,0090`) | `0,0` |
| **`500n_augB` `full_nlms_raw_0.01`** | **`0,6585`** (`+0,0195`) | **`0,5326`** | **`0,5075`** (`+0,0177`) | `213,2` |
| `500n_augB` `pca_nlms_raw_0.01` | `0,6526` (`+0,0208`) | `0,5198` | `0,4861` (`+0,0175`) | `51,8` |
| **`500n_augB` `pca_nlms_clip_0.01`** | **`0,6555`** (`+0,0185`) | **`0,5293`** | **`0,5032`** (`+0,0151`) | **`80,6`** |
| `500n_augB` `pca_kf_v9_q1e-6_stab` | `0,6407` (`+0,0176`) | `0,5033` | `0,4885` (`+0,0125`) | `626,2` |

*(Not: 1.000 nöronlu önceki referans `1000n_readout` aynı temiz `n=6`'da `G0=0,5964` / `full_nlms=0,6400`, tüm `n=8`'de `G0=0,4212` / `full_nlms=0,4986` idi. `500n_augB` artık **3,64× küçük modelle 1.000 nöronu hem G0'da hem etiketli adaptasyonda geçti**!)*

---

## 5. İki Ana Sorunun Net Cevabı

1. **Aynı 320 PCA özellikleriyle Kalman, NLMS'den daha iyi veya daha hızlı uyum sağladı mı?**
   - **Hız (erken uyum):** Evet — oturumun ilk üçte birinde kararlı V9 Kalman (`pca_kf_v9_q1e-6_stab`) 2. derece kovaryans sayesinde daha hızlı toparlandı (ör. `1206_02` erken dilim `+0,561 vs +0,528`, `0127_03` `+0,538 vs +0,502`).
   - **Genel doğruluk ve çalışma süresi:** **Hayır — Day-0 %95 Huber kırpmalı `PCA-NLMS (320)` kazandı.** Hem `500n_augB` AYAR'da (`0,6318 vs 0,6299`), hem de kör TEST+EK'te **açık farkla** Kalman'ı geçti (`temiz n=6: 0,6555 vs 0,6407`, `tüm n=8: 0,5032 vs 0,4885`), Day-0'da sıfır maliyet verdi ve **7,8× daha hızlı** çalıştı (`80,6 vs 626,2 µs/adım`).
2. **Seçenek B (kanal grubu zayıflatma + hafif takas) augmentation'ı, iyi oturumları korurken zor oturumlarda yalnız `G0` skorunu iyileştirdi mi?**
   - **Evet — hem `G0`'da hem çevrimiçi adaptasyonda açıkça işe yaradı.** Zor gün `1206_02`'de `G0` `0,4225 → 0,4703` (`+0,048`) sıçradı, 6-AYAR `G0` ortalaması `+0,0062` arttı, temiz TEST+EK `G0` `0,6047 → 0,6124` (`+0,0077`) yükseldi. Asıl büyük sıçrama adaptasyonla birleşince geldi: en kötü AYAR günü `+7,6` ila `+9,8` puan, temiz TEST+EK ortalaması **`0,6555–0,6585` (%65,6–65,9)** bandına çıktı. (Tek küçük bedel: Day-0 val'de `-0,010`, Haziran yakın AYAR gününde `-0,041` hafif düşüş.)

Tekrar komutları:
- `uv run python experiments/v2_v9_kalman_aug_study.py all --out-dir runs/v9_kalman_augB_20261215 --device cuda`
