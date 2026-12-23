# Adil Indy (`C=96`, 7,5 Ay) 2026 SOTA Kıyaslama Raporu (`seed=100`, `n=1`)

> [!NOTE]
> **Şeffaflık ve Protokol Notu:** Bu rapordaki tüm modeller aynı kronolojik Indy V9 protokolüyle (**7 ÖN + Day-0** eğitim, `Aug-B`, `readout-only` Day-0 ince ayarı, **6 AYAR val** ile NLMS oran kilidi, **6 Temiz + 2 Kopuk = 8 TEST+EK**, 4 ms akış, 500 ms gecikmeli `320-PCA` %95 Huber-NLMS) ve **yakınsayana kadar tam epoch bütçesiyle (`patience=20`)** eğitilmiştir. Tüm sonuçlar **`seed=100` (`n=1` tohum)** içindir; çoklu-tohum (`seed 0..4`) doğrulaması henüz yapılmamıştır.

---

## 1. Ana Adil Kıyaslama Tablosu (Indy `C=96`, Tüm Modeller Yakınsayana Kadar)

| Model (Aile) | Eğitim (`pre+ro`, `best`) | Aktif / Depolama Param | İleri Güç *(45 nm, `250 Hz`)* | DAY0 Val | 6-AYAR (`+NLMS`) | Temiz `n=6` (`G0` / `+NLMS`) | Kopuk `n=2` (`G0` / `+NLMS`) | **Tüm `n=8` (`+NLMS`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Küçük Boyut (`~11k` param — Eşit Ölçek)** | | | | | | | | |
| `ABACUS / tinyRSNN (N=64)` *(SNN)* | `55+40` (`45+10`) | `10.502` | `7,1 µW` *(işlem, yoğun G0)* | `0,6331` *(G0 `0,7079`)* | `0,5281` | `0,4950` / `0,5493` | `-0,1115` / `-0,0126` | `0,4088` |
| **`Spike-64N-FreeTau`** *(SNN, Olay-G0 + Serbest Log-$\tau$)* | `100+75` (`85+55`) | `11.082` | **`2,0 µW`** *(SRAM dahil **`4,8 µW`**)* | `0,6693` *(G0 `0,7052`)* | **`0,5773`** | `0,4780` / **`0,5574`** | `-0,0585` / `-0,0351` | **`0,4092`** |
| **Tek Omurga (`300k – 4,59M` param)** | | | | | | | | |
| `G0 + Wiener + RLS` *(klasik doğrusal)* | Kapalı form | `~2k` | — | `0,509` | `0,429` | — | — | `0,413` |
| **Resmî SPINT** *(adil: `LR=1e-4` + ısınma)* | `55+30` (`55+10`) | `4.594.888` | Yoğun TF | `0,6631` | `0,4785` | `0,4892` / `0,5226` | `-0,1471` / `-0,0813` | `0,3717` |
| **Resmî APST** *(adil tam, donuk Day-0)* | `55+35` (`55+15`) | `3.550.492` | Yoğun TF | `0,7237` | `0,5228` | `0,5219` / `0,5538` | `-0,1140` / `-0,0396` | `0,4054` |
| **Resmî APST** *(adil tam, düzeltilmiş online profil)* | `55+35` (`55+15`) | `3.550.492` | Yoğun TF | `0,4623` | `0,3949` | `0,4242` / `0,4511` | `+0,1830` / `+0,1981` | `0,3878` |
| `ABACUS / tinyRSNN (N=500)` *(boyut eşleniği)* | `55+25` (`50+5`) | `300.006` | Yoğun girişli SNN | `0,6945` | `0,5673` | `0,5458` / `0,5858` | `-0,1820` / `+0,0158` | `0,4433` |
| **Adil Nedensel UT** *(%100 causal Conv2D+Attn + 8-val)* | `55+25` (`55+5`) | `548.946` *(tr `2,94M`)* | Yoğun Conv2D+GRU | `0,7355` | `0,5911` | `0,5960` / `0,6303` | `-0,1233` / `-0,0941` | `0,4492` |
| **`Spike-500N-FreeTau`** *(Serbest Log-$\tau$ + Olay-G0)* | `100+40` (`85+20`) | `304.510` | **`16,8 µW`** *(SRAM dahil **`45–48 µW`**)* | `0,7483` | `0,6237` | **`0,6139`** / `0,6453` | `-0,1468` / `+0,0179` | `0,4885` |
| **`Spike V9-500N`** *(+ Olay-Tabanlı `G0`)* | `55+40` (`35+20`) | `304.510` | **`16,5 µW`** *(SRAM dahil **`43–45 µW`**)* | `0,7478` | `0,6324` | `0,6127` / `0,6556` | `-0,0769` / `+0,0459` | `0,5032` |
| **`tau_gru (N=272)`** *(yoğun ANN tavanı)* | `100+30` (`85+10`) | `304.378` | `352,8 µW` *(yalnız işlem — **21× fazla**)* | **`0,7625`** | **`0,6395`** | **`0,6685`** / **`0,6896`** | `-0,0292` / `-0,0032` | **`0,5164`** |
| **Çift-Yol Kopuk-Gün Kurtarmalı (`Seçenek A`, Eşit Şartlar)** | | | | | | | | |
| **`Spike V10.2 Set-PLIF`** *(tek başına kurtarma yolu)* | `55+40` (`55+30`) | `312.205` | `73,6 µW` *(işlem, yoğun G0)* | `0,6067` | `0,5537` | `0,5438` / `0,5833` | `+0,2855` / `+0,2964` | `0,5116` |
| **`Spike V10.3 Seçenek A`** *(FreeTau Olay-G0 + Set-PLIF)* | `100+40` / `55+40` | `305–312k` / `617k` | **`16,8 µW`** *(SRAM dahil `45–48 µW`)* | `0,7483` | `0,6238` | `0,6139` / `0,6453` | `+0,2690` / `+0,3021` | **`0,5595`** |
| **`Spike V10 Seçenek A`** *(V9-500N Olay-G0 + Set-PLIF)* | `55+40` / `55+40` | `305–312k` / `617k` | **`16,5 µW`** *(SRAM dahil `43–45 µW`)* | `0,7491` | `0,6319` | `0,6129` / `0,6558` | `+0,2779` / **`+0,3059`** | **`0,5683`** |
| **`tau_gru Seçenek A`** *(ANN + Set-tau_gru, aynı kapı)* | `100+30` / `55+40` | `304–312k` / `616k` | `352,8 µW` *(yalnız işlem — **21× fazla**)* | **`0,7625`** | **`0,6395`** | **`0,6685`** / **`0,6896`** | `+0,2793` / `+0,3003` | **`0,5923`** |

> [!IMPORTANT]
> **Çevrimiçi `+NLMS` Enerji ve Bellek Açıklaması:** Yukarıdaki güç sütunu **ileri yolu (`G0`)** gösterir. Her 4 ms adımda `320-PCA Huber-NLMS` çalıştırıldığında 500N SNN'e ek **`+186,6 µW`** işlem gücü (`162.240 MAC/adım`, `250 Hz`; 64N'de `+26,1 µW`; 272N `tau_gru`'da `+102,7 µW`) eklenir. Yani `+NLMS` aktif toplam işlem gücü: `Spike-500N (Olay-G0) + NLMS ≈ 203 µW` *(yoğun G0 ile `254 µW`)* vs `tau_gru + NLMS ≈ 456 µW`. Seçenek A'da cihaz belleğinde iki omurga (`~617k` param) + iki 320-PCA tabanı (`320k` float) tutulur.

---

## 2. Yanlılık Düzeltmelerinin Etkisi (Önceki vs Adil Koşu)

| Rakip Model | Önceki Hatalı / Kısa Koşu (`Temiz n=6` / `Tüm n=8`) | Adil Düzeltilmiş Koşu (`Temiz n=6` / `Tüm n=8`) | Giderilen Yanlılık |
|---|---|---|---|
| **Resmî SPINT** | `-0,0414` / — | **`0,5226` / `0,3717`** (`+0,564`!) | `lr=1e-4` + 3-ep doğrusal ısınma + `55+30` ep |
| **Resmî APST (donuk)** | `0,5160` / `0,3819` | **`0,5538` / `0,4054`** (`+0,038`) | `10+5` yerine yakınsayana kadar `55+35` ep |
| **Resmî APST (online)** | `0,4294` / `0,3649` | **`0,4511` / `0,3878`** (`+0,022`) | Güncel aktivite pencereleri + eşleşik OLS + ayrı AYAR kilidi |
| **Unified Tokenizer** | `0,5840` / `0,4161` | **`0,6303` / `0,4492`** (`+0,046`) | `%100` nedensel `Conv2d`/`GroupNorm`/`Attn` + 8-oturum val + `55+25` ep |
| **ABACUS / `tinyRSNN`** | Yalnız `N=64` (`10,5k`): `0,5493` / `0,4088` | **`N=500` (`300k`): `0,5858` / `0,4433`** + **`Spike-64N` (`11k`): `0,5574` / `0,4092`** | 2×2 boyut eşitlemesi (`11k` ve `300k`) |
| **`tau_gru` ANN** | Çift-yolsuz: `0,6896` / `0,5164` | **`tau_gru Seçenek A`: `0,6896` / `0,5923`** | Aynı 7B/96-slot Set-adaptör + nedensel kosinüs kapısı |

---

## 3. Olay-Tabanlı `G0` Giriş Dönüşümü (`A_{ji}(k) + B_j`) ve Serbest Log-$\tau$ Bulguları

1. **Olay-Tabanlı `G0` (`src/v2/event_input.py`):** 15 Indy oturumunda adım başına ortalama yalnız **`4,38 / 96`** aktif kanal (`%95,4` sessiz) ölçüldü. Yoğun `W_in(G0(x))` ile matematiksel fark **`max|ΔI| ≤ 1,3×10⁻⁵`**, `R²` birebir aynı (`0,6554 vs 0,6556`). Giriş katmanı enerjisi (ön-hesaplama amortizasyonu + 45 nm SRAM okuma/yazma dahil) **`116,4 µW → 12,8 µW` (`9,1×`, `A(k)+B`, `K=1`)** veya **`10,7 µW` (`10,9×`, `factored_W`, yalnız `2,3–3,5 KB` ek SRAM)** seviyesine; `V9-500N` tam ileri yol toplam gücü **`149,0 µW → 43,3–45,4 µW`** (yalnız işlem **`67,6 → 16,5 µW`**) seviyesine indi.
2. **Serbest Log-Tekdüze $\tau$ (`Spike-500N-FreeTau`):** `50/50` bölmesi kaldırıldığında gradyan kendi kendine **`%61,0` hızlı (`<40 ms`)**, `%22,6` orta (`40–120 ms`), `%16,4` yavaş (`≥120 ms`) dağılımını seçti (`medyan τ_mem = 24,1 ms`, `τ_syn = 18,7 ms`). Etiketsiz `G0`'da eski `V9-500N`'i geçti (`AYAR 0,5887 vs 0,5833`, en kötü AYAR `+0,024`; `Temiz n=6 0,6139 vs 0,6127`), `+NLMS`'te ise eski `V9-500N` hafif önde kaldı (`0,6556 vs 0,6453`).

---

## 4. Ham Çıktı Dosyaları

- Toplu JSON: [`results/v10_fair_indy/fair_indy_combined.json`](fair_indy_combined.json)
- Olay-tabanlı & topoloji ablasyon özeti: [`results/v10_event_topology_study/combined_summary.json`](../v10_event_topology_study/combined_summary.json)
- Deney betikleri: [`experiments/v2_v10_fair_indy_suite.py`](../../experiments/v2_v10_fair_indy_suite.py) · [`experiments/v2_event_and_topology_study.py`](../../experiments/v2_event_and_topology_study.py)
