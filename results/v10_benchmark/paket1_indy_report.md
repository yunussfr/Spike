# Paket 1 — Indy 7,5 Ay Günler-Arası 2026 SOTA Kıyaslama Raporu (`seed=100`, `n=1` — İlk Sürüm)

> [!WARNING]
> **Güncel Adil Rapor:** Bu dosya ilk Paket 1 koşusunun arşividir (`APST 10+5 ep`, `ABACUS` yalnız `N=64`, `UT` non-causal eğitim, `tau_gru` çift-yolsuz). Tüm bu yanlılıkların giderildiği, her modelin yakınsayana kadar eğitildiği ve yeni **Olay-Tabanlı `G0` + Serbest Log-$\tau$** önerisinin eklendiği güncel adil kıyaslama için bkz. [Adil Indy 2026 SOTA Raporu](../v10_fair_indy/fair_indy_report.md).

**Protokol:** 4 ms akış adımı, Zenodo 583331 **Indy** (`C=96`, 7 ÖN + Day-0 train, 6 AYAR val ile NLMS oran kilidi, 6 temiz + 2 kimliği kopuk = 8 TEST+EK oturumu), ortak `G0` giriş uyumu, 500 ms gecikmeli Day-0 `320-PCA` %95 Huber-NLMS, sıfır gelecek sızıntısı (`seed=100`, tek tohum).

---

## 1. Ana Kıyaslama Tablosu (Tüm 8 TEST+EK Oturumu)

| Model (Aile & Yıl) | Aktif Param | İleri Enerji (45 nm) | DAY0 Val | 6-AYAR | Temiz `n=6` (`G0` / `+NLMS`) | Kopuk `n=2` (`G0` / `+NLMS`) | **Tüm `n=8` (Filtresiz)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `G0 + Wiener + RLS` *(en güçlü klasik)* | ~2k | — | — | `0,429` | — | — | `0,413` |
| **Resmî APST** *(Eyl 2026, donuk Day-0, `10+5` ep)* | 3.550.492 | Yoğun TF | `0,7317` | `0,4539` | `0,4277` / `0,5160` | `-0,0387` / `-0,0203` | `0,3819` |
| **Resmî APST** *(Eyl 2026, çevrimiçi 10 sn profil)* | 3.550.492 | Yoğun TF | `0,5658` | `0,3633` | `0,3785` / `0,4294` | `+0,1731` / `+0,1714` | `0,3649` |
| **ABACUS / `tinyRSNN`** *(Ara 2026, Zenke Lab SNN)* | **10.502** | **28,4 nJ** (`7,1 µW`) | `0,7079` | `0,5281` | `0,4950` / `0,5493` | `-0,1115` / `-0,0126` | `0,4088` |
| **Unified Tokenizer (UT)** *(Ara 2026, NeuralVAE+GRU)* | 548.946 *(train 2,94M)* | Yoğun Conv2D+GRU | `0,6667` | `0,5586` | `0,5483` / `0,5840` | `-0,0588` / `-0,0875` | `0,4161` |
| **Spike V9-500N** *(mevcut omurga, `55+40` ep)* | 304.510 | 268,6 nJ (`67,2 µW`) | `0,7491` | `0,6319` | `0,6129` / `0,6558` | `-0,0744` / `+0,0488` | `0,5040` |
| **`tau_gru N=272` ANN** *(eşdeğer param. ANN, 5× enerji)* | 304.378 | 1.411,4 nJ (`352,8 µW`) | **`0,7625`** | **`0,6395`** | `0,6685` / **`0,6896`** | `~0,00` | `0,5164` |
| **Spike V10.2 Set-PLIF** *(7B/96-slot tek başına)* | 312.205 | 294,4 nJ (`73,6 µW`) | `0,6067` | `0,5537` | `0,5438` / `0,5833` | `+0,2855` / `+0,2964` | `0,5116` *(raw: `0,5186`)* |
| **Spike V10 Seçenek A (Nedensel Kapı, `G0`)** | **304–312k** | **67–74 µW** | `0,7487` | `0,5836` | `0,6129` | `+0,2779` | `0,5292` |
| **Spike V10 Seçenek A (Nedensel Kapı, `+NLMS`)** | **304–312k** | **67–74 µW** | **`0,7491`** | **`0,6319`** | **`0,6558`** | **`+0,3059`** | **`0,5683` (#1)** |

---

## 2. Oturum Bazında TEST+EK Sonuçları (`+NLMS`)

| Oturum | Gün Farkı | Rol | APST (Donuk) | APST (Online) | ABACUS / tinyRSNN | Unified Tokenizer | Spike V9-500N | V10.2 Set-PLIF | **Spike V10 Seçenek A** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `indy_20160627_01` | +5g | EK | `0,684` | `0,526` | `0,615` | `0,673` | `0,724` | `0,647` | **`0,724`** |
| `indy_20160630_01` *(KOPUK)* | +8g | TEST | `-0,013` | `0,129` | `0,018` | `-0,063` | `0,019` | `0,166` | **`0,168`** |
| `indy_20160916_01` | +86g | EK | `0,574` | `0,511` | `0,614` | `0,722` | `0,751` | `0,650` | **`0,751`** |
| `indy_20161006_02` | +106g | EK | `0,411` | `0,364` | `0,546` | `0,592` | `0,611` | `0,592` | **`0,611`** |
| `indy_20161027_03` | +127g | EK | `0,424` | `0,349` | `0,480` | `0,455` | `0,531` | **`0,543`** | `0,531` |
| `indy_20161207_02` | +168g | EK | `0,454` | `0,367` | `0,472` | `0,498` | `0,654` | `0,444` | **`0,654`** |
| `indy_20170124_01` *(KOPUK)* | +216g | EK | `-0,028` | `0,213` | `-0,043` | `-0,112` | `0,079` | `0,427` | **`0,444`** |
| `indy_20170131_02` | +223g | TEST | `0,548` | `0,459` | `0,570` | `0,564` | `0,663` | `0,624` | **`0,663`** |

---

## 3. Görsel Özet

![Indy Paket 1 Özet Kıyaslaması](indy_paket1_summary.png)

![Indy Oturum Bazında 7,5 Aylık Performans](indy_paket1_sessions.png)
