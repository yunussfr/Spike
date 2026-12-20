# Öneri Gelişim ve Karşılaştırma Raporu (V9 Readout Önerileri → V10.0 / V10.1 / V10.2 Set-PLIF → V10 Seçenek A Kapılı Mimari)

Bu rapor, kronik BCI dekoderinde test edilen birbirinden farklı mimari ve çevrimiçi uyarlama önerilerinin ham çıktı dosyalarıyla birlikte özet karşılaştırmasını içerir.

---

## 1. V10 Mimari Önerilerinin Gelişimi (Indy `C=96`, Tüm 8 TEST+EK Oturumu, `seed=100`)

| Öneri / Varyant | Mimari Özellikler | Eğitim | Param | İleri Enerji (`250 Hz`) | DAY0 Val | 6-AYAR | Temiz `n=6` (`+NLMS`) | Kopuk `n=2` (`+NLMS`) | **Tüm `n=8`** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **V9-500N (Taban)** | Sabit indeksli `500N` PLIF + `G0` + `320-PCA Huber-NLMS` | `55+40` ep | 304.510 | 268,6 nJ (`67,2 µW`) | `0,7491` | `0,6319` | **`0,6558`** | `+0,0488` | `0,5040` |
| **V10.0 Set-PLIF** *(Pilot 1)* | `4B` profil, `64` slot, `γ+β` FiLM (`online_gated`) | `12+5` ep | ~294k | ~208 nJ | `0,4434` | `0,3967` | `0,4256` | `+0,1544` | `0,3578` |
| **V10.1 Set-PLIF** *(Pilot 2)* | `4B` profil, `64` slot, güncellenmiş profil penceresi (`online_gated`) | `12+5` ep | 294.068 | 208,1 nJ (`52,0 µW`) | `0,5638` | `0,3946` | `0,4551` | `+0,1772` | `0,3856` |
| **V10.2 Set-PLIF** *(Pilot)* | **`7B` fiziksel profil**, **`96` slot**, **yalnız-kazanç FiLM**, sönümlü NLMS (`direct`) | `12+5` ep | 312.205 | 294,8 nJ (`73,7 µW`) | `0,5984` | `0,5125` | `0,5752` | `+0,2565` | `0,4956` |
| **V10.2 Set-PLIF** *(Tam)* | `7B` fiziksel profil, `96` slot, yalnız-kazanç FiLM (`direct_damped` / `raw`) | `55+40` ep | 312.205 | 294,4 nJ (`73,6 µW`) | `0,6071` | `0,5542` | `0,5830` *(raw: `0,5947`)* | `+0,2970` | `0,5115` *(raw: `0,5186`)* |
| **V10 Seçenek A (Nedensel Kapı)** | **Çift yol: `cos(P_day0, P_est) ≥ 0,22` → `V9-500N`, `< 0,22` → `V10.2 Set-PLIF`** | Hazır (`55+40` ep) | 304–312k | **67–74 µW** | **`0,7491`** | **`0,6319`** | **`0,6558`** | **`+0,3059`** | **`0,5683` (#1)** |

### Dört Temel V10.2 İyileştirmesinin Etkisi
1. **7B Fiziksel Kanal Profili (`[a_v, b_v, a_acc, b_acc, s_speed, lag1_ac, act_feat]`):** 4B profilden 7B 2B-döndürme eşdeğerli fiziksel profile geçiş, eşit kısa eğitim bütçesinde (`12+5 ep`) tüm `n=8` ortalamasını **`0,3856 → 0,4956` (+0,1100)** sıçrattı.
2. **96 Slot (Tam Kapasite):** 64 slot darboğazı kaldırılıp `W_in` tam `96 → 500` kapasitede tutuldu; Loco `C=192`'de dahi 192 kanal 96 rafa süzülerek %30 daha az enerjiyle (`85,1 µW` vs `122 µW`) çalıştı.
3. **Yalnız-Kazanç FiLM:** `G0` zaten taban ofsetini dengelediği için `+β` kaydırma terimi kaldırılarak çift dikiş ve profil sürtünmesi azaltıldı.
4. **Nedensel Kosinüs Kapısı (Seçenek A):** Normal günlerde `%0` yanlış alarmla `V9-500N`'in keskinliğini (`0,6558`) koruyup, kimliği kopan günlerde yalnızca 500 ms gecikmeli geçmiş veriden kopuşu yakalayarak (`%84–%94` aktivasyon) `V10.2 Set-PLIF` kurtarma hattını açtı ve tüm 8 oturumda **`0,5683`** ile en yüksek skora ulaştı.

---

## 2. Eşit Kısa Eğitimli Resmî Kıyaslama Özeti (Indy Temiz `n=6`, `10+5` ep, `seed=100`)

Ham çıktılar: [`results/crossday_pilots/indy_short_official_test_ek.csv`](../crossday_pilots/indy_short_official_test_ek.csv) · [`results/crossday_pilots/indy_short_official_r2_by_gap.png`](../crossday_pilots/indy_short_official_r2_by_gap.png)

| Model (`10+5` ep eşit bütçe) | Parametre | Temiz `n=6` (`G0` Donuk) | Temiz `n=6` (`+500 ms Huber-NLMS`) |
|---|---:|---:|---:|
| **Resmî SPINT** | 4.594.888 | `-0,0003` | `-0,0414` |
| **Resmî APST** | 3.550.492 | `0,4282` | `0,5162` |
| **Spike 500N PLIF** | **304.510** | **`0,4834`** | **`0,6047`** |

---

## 3. Arşivlenen Ham Çıktı Dosyaları

- **V10 Kıyaslama ve Öneriler (`results/v10_benchmark/raw/`):**
  - `v10_0_p4_s64_pilot1_results.csv`, `v10_1_p4_s64_pilot2_{results.csv,summary.json}`
  - `v10_2_p7_s96_pilot_{results.csv,summary.json}`, `v10_2_p7_s96_full_{results.csv,summary.json}`
  - `v10_optionA_and_apst_{results.csv,summary.json}`
  - `abacus_tinyrsnn_{results.csv,summary.json}`, `unified_tokenizer_{results.csv,summary.json}`
  - `v10_loco_insurance_{results.csv,summary.json}`
- **Günler-Arası Adaylar & Kısa Resmî Kıyas (`results/crossday_pilots/`):**
  - `indy_short_official_{test_ek.csv,scores.json,locked.json,r2_by_gap.png}`
  - `crossday_candidates_{summary.json,indy_audit.csv,r2_by_day.png}`
- **Önceki Çıkış / RL / Gating Önerileri (`results/v9_readout_proposals/`):**
  - `banditron_pilot_*`, `reinforce_pilot_*`, `axis_reinforce_v9.csv`, `rl_nlms_g0_v9.csv`, `nlms_delay_v9.csv`, `readout_capacity.csv`, `readout_nlms.csv`, `head_gating_readout_study.csv`
