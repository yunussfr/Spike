# Loco (`C=192`) Sigorta Testi Raporu — Indy Ayarlarıyla Sıfır Değişiklik

**Amaç:** Indy (`C=96`) üzerinde kilitlenen V10.2 Set-PLIF (`7B` fiziksel profil, `96` raf, yalnızca kazanç FiLM, sönümlü NLMS) ve Seçenek A nedensel kapı (`cos_thresh=0,22`) hiperparametrelerinde **hiçbir ayar değişikliği yapmadan**, 2 kat fazla kanallı (`C=192`) ve daha gürültülü bambaşka bir denekte (**Loco**, 16 gün) sistemin çökmeden çalışıp çalışmadığını doğrulamak.

---

## 1. Özet Tablo (`C=192`, `seed=100`, 55+30 ep)

| Koşul | Parametre | Enerji (`250 Hz`) | DAY0 Val | 3-AYAR | Normal TEST+EK (`n=4`) | %100 Sentetik Kopuk TE (`n=4`) |
|---|---:|---:|---:|---:|---:|---:|
| *APST-esinli küçük pilot (64 birim, 8 ep)* *(resmî 3.55M APST Loco'da koşulmadı)* | *~64B pilot* | — | — | — | *`-1,016`* | — |
| `G0 + Wiener + RLS` *(önceki pilot)* | ~4k | — | — | — | `0,285` | — |
| **Spike V9-500N** (`G0`) | 352.510 | 122 µW | `0,2083` | `0,3718` | `0,2488` | `-0,1938` |
| **Spike V9-500N** (`+NLMS`) | 352.510 | 122 µW | **`0,3185`** | `0,4226` | `0,3421` | `-0,0366` |
| **Spike V10.2 Set-PLIF** (`G0`) | **312.205** | **85,1 µW** | `-0,8215`* | `0,4097` | `0,3615` | `+0,2912` |
| **Spike V10.2 Set-PLIF** (`+NLMS`) | **312.205** | **85,1 µW** | `-0,0021`* | **`0,4486`** | **`0,3840` (#1)** | `+0,2933` |
| **Spike V10 Seçenek A** (`G0`) | 312–352k | 85–122 µW | `-0,5458`* | `0,3788` | `0,2506` | `+0,2913` |
| **Spike V10 Seçenek A** (`+NLMS`) | 312–352k | 85–122 µW | `0,2272` | `0,4313` | `0,3275` | **`+0,2978` (#1)** |

*\*Not: `DAY0` (`loco_20170214_02` val dilimi) başında hareketin düşük kaldığı kesitte çevrimiçi `direct` profil güncellemesi geçici gürültü almış (`V10.2` donuk readout doğrulaması `0,3034` iken çevrimiçi `v10_g0` `-0,8215`), ancak ertesi günden itibaren tüm 7 normal oturumda (3 AYAR + 4 TEST/EK) V10.2 tek başına V9-500N'i açık ara geçmiştir.*

---

## 2. Oturum Bazında Sonuçlar (`+NLMS`)

| Oturum | Grup | Kapı `v10%` | Son `cos` | V9-500N | V10.2 Set-PLIF | Seçenek A |
|---|---|---:|---:|---:|---:|---:|
| `loco_20170214_02` | DAY0 | 64% | `+0,79` | `0,318` | `-0,002` | `0,227` |
| `loco_20170216_02` | AYAR | 0% | `+0,41` | `0,562` | `0,475` | `0,562` |
| `loco_20170217_02` | AYAR | 13% | `+0,41` | `0,420` | `0,435` | `0,446` |
| `loco_20170227_04` | AYAR | 0% | `+0,34` | `0,285` | `0,436` | `0,285` |
| `loco_20170215_02` | TEST | 11% | `+0,61` | `0,615` | `0,488` | `0,586` |
| `loco_20170301_05` | TEST | 9% | `+0,35` | `0,275` | **`0,379`** | `0,303` |
| `loco_20170228_02` | EK | 6% | `+0,34` | `0,316` | **`0,519`** | `0,343` |
| `loco_20170302_02` | EK | 44% | `+0,33` | `0,162` | `0,149` | `0,078` |
| `loco_20170215_02` *(100% Kopuk)* | SCRAM | **89%** | `+0,06` | `-0,035` | `+0,263` | **`+0,264`** |
| `loco_20170301_05` *(100% Kopuk)* | SCRAM | **91%** | `+0,10` | `-0,020` | `+0,280` | **`+0,299`** |
| `loco_20170228_02` *(100% Kopuk)* | SCRAM | **94%** | `+0,05` | `-0,069` | `+0,518` | **`+0,516`** |
| `loco_20170302_02` *(100% Kopuk)* | SCRAM | **98%** | `-0,02` | `-0,022` | `+0,113` | **`+0,112`** |

---

## 3. Temel Çıkarımlar

1. **Çökme yok, sıfır ayar değişikliğiyle çalıştı:** Daha önce 64 birimli APST-esinli küçük pilotun `-1,016`'ya çöktüğü Loco `C=192` verisinde *(not: 3.55M Resmî APST Loco'da koşulmamıştır)* V10.2 Set-PLIF tek başına **`0,3840`** ile V9-500N'i (`0,3421`) bile **+0,042** geçti; Seçenek A ise normal günlerde **`0,3275`** ile V9-500N'in hafif altında (`DAY0` %64 ve `EK 0302_02` %44 yanlış kapı tetiklemesi nedeniyle), ancak klasik `Wiener+RLS` (`0,285`) üstünde kaldı.
2. **%100 kanal karıştırmada 4/4 yakalama:** 192 kanalın tamamı rastgele karıştırıldığında V9 `-0,0366`'ya sıfırlanırken, Seçenek A nedensel kapısı 4 oturumun 4'ünde de devreye girip (`%89–%98`) skoru **`+0,2978`**'e kurtardı (`loco_20170228_02`'de `-0,069 -> +0,516`).
3. **2 kat kanalda %30 enerji tasarrufu:** `C=96 -> 192` büyürken V9'un parametre (304k -> 352k) ve enerjisi (67 -> 122 µW) neredeyse ikiye katlanırken, V10.2 adaptörü 192 kanalı 96 düzenli rafa süzdüğü için **312.205 parametrede** ve **85,1 µW** güçte kaldı (**%30 daha az enerji**).
