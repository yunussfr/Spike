# Faz V8 Adım 0: oturum denetimi

Config: `configs/v2_v8.yaml`. Salt okuma (`scripts/audit_sessions.py`).

## Zenodo 583331: rol oturumları

Oran: kanal başına tüm birimlerin (hash dahil) spike/s'si. `ρ(Day-0)`: kanal oran profilinin Day-0 ile Pearson korelasyonu (kanal kimliği kaymasının kaba göstergesi). `kanal düzeni`: chan_names Day-0 ile birebir aynı mı.

### indy

| Rol | Oturum | C | kanal düzeni | süre dk | Δt ms | birim | ort. oran | sessiz kanal | ρ(Day-0) |
|---|---|---|---|---|---|---|---|---|---|
| ÖN | indy_20160407_02 | 192 | Day-0 ⊂ (192 → 96, ada göre) | 13.6 | 4.000 | 3 | 14.03 | 51 | 0.330 |
| ÖN | indy_20160411_01 | 192 | Day-0 ⊂ (192 → 96, ada göre) | 15.9 | 4.000 | 3 | 19.09 | 45 | 0.298 |
| ÖN | indy_20160411_02 | 192 | Day-0 ⊂ (192 → 96, ada göre) | 14.7 | 4.000 | 3 | 18.37 | 45 | 0.290 |
| ÖN | indy_20160418_01 | 192 | Day-0 ⊂ (192 → 96, ada göre) | 22.6 | 4.000 | 3 | 16.48 | 39 | 0.481 |
| ÖN | indy_20160419_01 | 192 | Day-0 ⊂ (192 → 96, ada göre) | 8.7 | 4.000 | 3 | 19.74 | 17 | 0.508 |
| ÖN | indy_20160420_01 | 192 | Day-0 ⊂ (192 → 96, ada göre) | 25.9 | 4.000 | 3 | 16.31 | 33 | 0.481 |
| ÖN | indy_20160426_01 | 192 | Day-0 ⊂ (192 → 96, ada göre) | 29.4 | 4.000 | 5 | 16.60 | 29 | 0.481 |
| Day-0 | indy_20160622_01 | 96 | aynı | 40.8 | 4.000 | 5 | 20.12 | 2 | 1.000 |
| AYAR | indy_20160624_03 | 96 | aynı | 8.3 | 4.000 | 5 | 15.23 | 4 | 0.728 |
| AYAR | indy_20161014_04 | 96 | aynı | 8.7 | 4.000 | 5 | 10.89 | 6 | 0.582 |
| AYAR | indy_20170127_03 | 96 | aynı | 12.2 | 4.000 | 5 | 9.50 | 1 | 0.330 |
| TEST | indy_20160630_01 | 96 | aynı | 24.4 | 4.000 | 5 | 13.82 | 6 | 0.211 |
| TEST | indy_20170131_02 | 96 | aynı | 13.6 | 4.000 | 5 | 10.43 | 0 | 0.317 |
| EK | indy_20160627_01 | 96 | aynı | 56.0 | 4.000 | 5 | 18.17 | 4 | 0.623 |
| EK | indy_20160916_01 | 96 | aynı | 7.5 | 4.000 | 5 | 11.13 | 8 | 0.590 |
| EK | indy_20161006_02 | 96 | aynı | 8.4 | 4.000 | 5 | 8.61 | 8 | 0.377 |
| EK | indy_20161027_03 | 96 | aynı | 9.6 | 4.000 | 5 | 8.92 | 8 | 0.411 |
| EK | indy_20161207_02 | 96 | aynı | 7.4 | 4.000 | 5 | 9.62 | 6 | 0.274 |
| EK | indy_20170124_01 | 96 | aynı | 9.8 | 4.000 | 5 | 10.47 | 1 | -0.003 |

### loco

| Rol | Oturum | C | kanal düzeni | süre dk | Δt ms | birim | ort. oran | sessiz kanal | ρ(Day-0) |
|---|---|---|---|---|---|---|---|---|---|
| ÖN | loco_20170210_03 | 192 | aynı | 29.5 | 4.000 | 5 | 13.55 | 3 | 0.637 |
| ÖN | loco_20170213_02 | 192 | aynı | 40.3 | 4.000 | 5 | 11.25 | 1 | 0.762 |
| Day-0 | loco_20170214_02 | 192 | aynı | 53.3 | 4.000 | 5 | 10.79 | 2 | 1.000 |
| AYAR | loco_20170216_02 | 192 | aynı | 44.8 | 4.000 | 5 | 10.45 | 2 | 0.600 |
| AYAR | loco_20170217_02 | 192 | aynı | 30.7 | 4.000 | 5 | 13.18 | 2 | 0.625 |
| AYAR | loco_20170227_04 | 192 | aynı | 33.6 | 4.000 | 5 | 14.91 | 7 | 0.599 |
| TEST | loco_20170215_02 | 192 | aynı | 18.7 | 4.000 | 5 | 14.59 | 3 | 0.512 |
| TEST | loco_20170301_05 | 192 | aynı | 19.3 | 4.000 | 5 | 16.29 | 3 | 0.540 |
| EK | loco_20170228_02 | 192 | aynı | 29.7 | 4.000 | 5 | 18.93 | 6 | 0.576 |
| EK | loco_20170302_02 | 192 | aynı | 38.1 | 4.000 | 5 | 18.12 | 6 | 0.540 |

## Dryad xd2547dkt: dosya yapısı

### Chewie_CO_20150630.mat (167 MB)

Biçim: HDF5 (.mat v7.3)
- değişken `trial_data`: struct dizisi, 178 eleman (deneme), 17 alan

| alan | ilk deneme | son deneme | uzunluk (son eksen) min / medyan / max |
|---|---|---|---|
| `M1_lfp` | (864, 149) float64 | (864, 231) float64 | 88 / 140 / 231 (toplam 24723) |
| `M1_lfp_guide` | (3, 864) float64 | (3, 864) float64 |  |
| `M1_spikes` | (44, 149) float64 | (44, 231) float64 | 88 / 140 / 231 (toplam 24723) |
| `M1_unit_guide` | (2, 44) uint16 | (2, 44) uint16 |  |
| ↳ `M1_unit_guide` ilk deneme | 44 birim, 30 elektrot; ilk satırlar [[1, 1], [2, 1], [2, 2], [4, 1]] | | |
| `bin_size` | [0.03] (float64) | [0.03] (float64) |  |
| `date_time` | '2015/6/30 13:21:32.567' | '2015/6/30 13:21:32.567' |  |
| `idx_endTime` | [142.0] (float64) | [150.0] (float64) |  |
| `idx_goCueTime` | [107.0] (float64) | [112.0] (float64) |  |
| `idx_movement_on` | [108.0] (float64) | [126.0] (float64) |  |
| `idx_startTime` | [1.0] (float64) | [1.0] (float64) |  |
| `idx_tgtOnTime` | [73.0] (float64) | [90.0] (float64) |  |
| `idx_trial_end` | [nan] (float64) | [232.0] (float64) |  |
| `idx_trial_start` | [1.0] (float64) | [1.0] (float64) |  |
| `monkey` | 'Chewie' | 'Chewie' |  |
| `result` | 'R' | 'R' |  |
| `tgtDir` | [-2.3542036824553323] (float64) | [1.5707963267948966] (float64) |  |
| `vel` | (2, 149) float64 | (2, 231) float64 | 88 / 140 / 231 (toplam 24723) |

### Han_CO_20171127.mat (166 MB)

Biçim: HDF5 (.mat v7.3)
- değişken `trial_data`: struct dizisi, 251 eleman (deneme), 17 alan

| alan | ilk deneme | son deneme | uzunluk (son eksen) min / medyan / max |
|---|---|---|---|
| `LeftS1Area2_lfp` | (864, 105) float64 | (864, 83) float64 | 60 / 100 / 169 (toplam 25124) |
| `LeftS1Area2_lfp_guide` | (3, 864) float64 | (3, 864) float64 |  |
| `LeftS1Area2_spikes` | (23, 105) float64 | (23, 83) float64 | 60 / 100 / 169 (toplam 25124) |
| `LeftS1Area2_unit_guide` | (2, 23) uint16 | (2, 23) uint16 |  |
| ↳ `LeftS1Area2_unit_guide` ilk deneme | 23 birim, 22 elektrot; ilk satırlar [[3, 1], [6, 1], [8, 1], [10, 1]] | | |
| `bin_size` | [0.03] (float64) | [0.03] (float64) |  |
| `date_time` | '2017/11/27 17:58:45.947' | '2017/11/27 17:58:45.947' |  |
| `idx_endTime` | [90.0] (float64) | [67.0] (float64) |  |
| `idx_goCueTime` | [69.0] (float64) | [44.0] (float64) |  |
| `idx_movement_on` | [79.0] (float64) | [54.0] (float64) |  |
| `idx_startTime` | [1.0] (float64) | [1.0] (float64) |  |
| `idx_tgtOnTime` | [69.0] (float64) | [43.0] (float64) |  |
| `idx_trial_end` | [nan] (float64) | [83.0] (float64) |  |
| `idx_trial_start` | [1.0] (float64) | [1.0] (float64) |  |
| `monkey` | 'Han' | 'Han' |  |
| `result` | 'R' | 'R' |  |
| `tgtDir` | [90.0] (float64) | [270.0] (float64) |  |
| `vel` | (2, 105) float64 | (2, 83) float64 | 60 / 100 / 169 (toplam 25124) |

### Lando_CO_20170731.mat (270 MB)

Biçim: HDF5 (.mat v7.3)
- değişken `trial_data`: struct dizisi, 371 eleman (deneme), 17 alan

| alan | ilk deneme | son deneme | uzunluk (son eksen) min / medyan / max |
|---|---|---|---|
| `LeftS1Area2_lfp` | (864, 110) float64 | (864, 103) float64 | 88 / 106 / 178 (toplam 39876) |
| `LeftS1Area2_lfp_guide` | (3, 864) float64 | (3, 864) float64 |  |
| `LeftS1Area2_spikes` | (46, 110) float64 | (46, 103) float64 | 88 / 106 / 178 (toplam 39876) |
| `LeftS1Area2_unit_guide` | (2, 46) uint16 | (2, 46) uint16 |  |
| ↳ `LeftS1Area2_unit_guide` ilk deneme | 46 birim, 39 elektrot; ilk satırlar [[6, 1], [6, 2], [9, 1], [13, 1]] | | |
| `bin_size` | [0.03] (float64) | [0.03] (float64) |  |
| `date_time` | '2017/7/31 18:48:43.475' | '2017/7/31 18:48:43.475' |  |
| `idx_endTime` | [78.0] (float64) | [71.0] (float64) |  |
| `idx_goCueTime` | [46.0] (float64) | [40.0] (float64) |  |
| `idx_movement_on` | [60.0] (float64) | [55.0] (float64) |  |
| `idx_startTime` | [1.0] (float64) | [1.0] (float64) |  |
| `idx_tgtOnTime` | [46.0] (float64) | [40.0] (float64) |  |
| `idx_trial_end` | [nan] (float64) | [nan] (float64) |  |
| `idx_trial_start` | [1.0] (float64) | [1.0] (float64) |  |
| `monkey` | 'Lando' | 'Lando' |  |
| `result` | 'R' | 'R' |  |
| `tgtDir` | [0.0] (float64) | [0.0] (float64) |  |
| `vel` | (2, 110) float64 | (2, 103) float64 | 88 / 106 / 178 (toplam 39876) |

### Mihili_CO_20140217.mat (463 MB)

Biçim: HDF5 (.mat v7.3)
- değişken `trial_data`: struct dizisi, 208 eleman (deneme), 21 alan

| alan | ilk deneme | son deneme | uzunluk (son eksen) min / medyan / max |
|---|---|---|---|
| `M1_lfp` | (864, 163) float64 | (864, 143) float64 | 105 / 150 / 997 (toplam 34600) |
| `M1_lfp_guide` | (3, 864) float64 | (3, 864) float64 |  |
| `M1_spikes` | (44, 163) float64 | (44, 143) float64 | 105 / 150 / 997 (toplam 34600) |
| `M1_unit_guide` | (2, 44) uint16 | (2, 44) uint16 |  |
| ↳ `M1_unit_guide` ilk deneme | 44 birim, 33 elektrot; ilk satırlar [[5, 1], [7, 1], [11, 1], [11, 2]] | | |
| `PMd_lfp` | (864, 163) float64 | (864, 143) float64 | 105 / 150 / 997 (toplam 34600) |
| `PMd_lfp_guide` | (3, 864) float64 | (3, 864) float64 |  |
| `PMd_spikes` | (104, 163) float64 | (104, 143) float64 | 105 / 150 / 997 (toplam 34600) |
| `PMd_unit_guide` | (2, 104) uint16 | (2, 104) uint16 |  |
| ↳ `PMd_unit_guide` ilk deneme | 104 birim, 62 elektrot; ilk satırlar [[4, 1], [4, 2], [5, 1], [5, 2]] | | |
| `bin_size` | [0.03] (float64) | [0.03] (float64) |  |
| `date_time` | '2014/2/17 15:4:14.50' | '2014/2/17 15:4:14.50' |  |
| `idx_endTime` | [156.0] (float64) | [136.0] (float64) |  |
| `idx_goCueTime` | [116.0] (float64) | [96.0] (float64) |  |
| `idx_movement_on` | [129.0] (float64) | [108.0] (float64) |  |
| `idx_startTime` | [1.0] (float64) | [1.0] (float64) |  |
| `idx_tgtOnTime` | [95.0] (float64) | [56.0] (float64) |  |
| `idx_trial_end` | [164.0] (float64) | [144.0] (float64) |  |
| `idx_trial_start` | [1.0] (float64) | [1.0] (float64) |  |
| `monkey` | 'Mihili' | 'Mihili' |  |
| `result` | 'R' | 'R' |  |
| `tgtDir` | [0.7857963246778857] (float64) | [1.5707963267948966] (float64) |  |
| `vel` | (2, 163) float64 | (2, 143) float64 | 105 / 150 / 997 (toplam 34600) |

