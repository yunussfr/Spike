# Faz V9 F7 Kapalı Döngü Özeti — loco

## Kayma × Sürücü (hedef/dk, edinme süresi, yol verimliliği, ReFIT kalitesi, sensör AUROC)

| Kayma | Sürücü | hedef/dk | edinme s | yol verim. | max r (mm) | ReFIT R² | sensör AUROC | ‖Δ_f‖ | ‖Δ_s‖ (BF) | tr(P) | Dom |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | A | 21.50 | 2.10 | 0.76 | 92 | 0.321 | — | 0.00 | 0.00 | 0.032 | 1.000 |
| none | SimD9L | 18.58 | 2.63 | 0.75 | 95 | 0.379 | — | 0.60 | 0.00 | 0.053 | 0.234 |
| none | SimD9R | 4.42 | 2.25 | 0.93 | 112 | 0.096 | — | 0.05 | 0.00 | 0.053 | 0.713 |
| gain_walk | A | 23.58 | 2.07 | 0.73 | 96 | 0.341 | 0.365 | 0.00 | 0.00 | 0.032 | 1.000 |
| gain_walk | SimD9L | 18.00 | 2.72 | 0.74 | 91 | 0.379 | 0.372 | 0.66 | 0.00 | 0.053 | 0.232 |
| gain_walk | SimD9R | 3.83 | 2.12 | 0.92 | 93 | 0.070 | 0.368 | 0.03 | 0.00 | 0.053 | 0.694 |
| rate_drop | A | 5.50 | 2.04 | 0.79 | 116 | -0.379 | 0.364 | 0.00 | 0.00 | 0.032 | 1.000 |
| rate_drop | SimD9L | 6.83 | 2.83 | 0.77 | 125 | 0.109 | 0.371 | 0.43 | 0.00 | 0.053 | 0.107 |
| rate_drop | SimD9R | 2.00 | 2.42 | 0.94 | 99 | -0.315 | 0.372 | 0.01 | 0.00 | 0.053 | 0.797 |

## Efference Copy (WM ileri tahmin fp-bps)

- girdisiz: 0.0274 | efference: 0.0286 | kazanç: +0.0012 bps

