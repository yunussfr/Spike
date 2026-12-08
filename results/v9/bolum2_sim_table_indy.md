# Faz V9 F7 Kapalı Döngü Özeti — indy

## Kayma × Sürücü (hedef/dk, edinme süresi, yol verimliliği, ReFIT kalitesi, sensör AUROC)

| Kayma | Sürücü | hedef/dk | edinme s | yol verim. | max r (mm) | ReFIT R² | sensör AUROC | ‖Δ_f‖ | ‖Δ_s‖ (BF) | tr(P) | Dom |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | A | 16.17 | 2.01 | 0.79 | 85 | 0.145 | — | 0.00 | 0.00 | 0.032 | 1.000 |
| none | SimD9L | 26.75 | 2.13 | 0.67 | 98 | 0.340 | — | 1.03 | 0.20 | 0.635 | 0.604 |
| none | SimD9R | 2.00 | 2.30 | 0.81 | 133 | -2.029 | — | 0.06 | 0.01 | 0.520 | 0.811 |
| gain_walk | A | 15.50 | 2.05 | 0.79 | 87 | 0.199 | 0.598 | 0.00 | 0.00 | 0.032 | 1.000 |
| gain_walk | SimD9L | 25.50 | 2.15 | 0.67 | 107 | 0.341 | 0.589 | 0.88 | 0.24 | 0.634 | 0.602 |
| gain_walk | SimD9R | 2.92 | 1.93 | 0.89 | 120 | -1.352 | 0.481 | 0.05 | 0.01 | 0.447 | 0.796 |
| rate_drop | A | 4.42 | 2.08 | 0.81 | 223 | -0.860 | 0.549 | 0.00 | 0.00 | 0.032 | 1.000 |
| rate_drop | SimD9L | 15.50 | 2.71 | 0.66 | 132 | 0.107 | 0.311 | 1.39 | 0.02 | 0.356 | 0.401 |
| rate_drop | SimD9R | 1.00 | 2.18 | 0.84 | 179 | -2.892 | 0.569 | 0.04 | 0.00 | 0.640 | 0.889 |

## Efference Copy (WM ileri tahmin fp-bps)

- girdisiz: 0.0729 | efference: 0.0703 | kazanç: -0.0026 bps

