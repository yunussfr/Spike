# Faz V9 Günler Arası Doğrusal Tabanlar (Wiener/Ridge + G0 + 500 ms Gecikmeli RLS)

## Seçilen Hiperparametreler (Yalnız AYAR val — KV6)

- **indy:** `K=20` (400 ms), `ridge_M=100`, `ridge_D0=100000`, `RLS(lam=1.0, p0=0.0001)`, `G0+RLS(lam=1.0, p0=0.0001)`
- **loco:** `K=20` (400 ms), `ridge_M=1e+06`, `ridge_D0=1e+06`, `RLS(lam=1.0, p0=1e-05)`, `G0+RLS(lam=1.0, p0=1e-05)`

## AYAR (val)

| Koşul | Indy Day-0 | Indy Day-k | Loco Day-0 | Loco Day-k | Tümü Day-k |
|---|---:|---:|---:|---:|---:|
| `Wiener_D0` | 0.532 | 0.210 | — | — | **0.210** |
| `Wiener_M` | 0.411 | 0.231 | — | — | **0.231** |
| `G0_Wiener_M` | 0.419 | 0.300 | — | — | **0.300** |
| `Wiener_D0_RLS` | 0.462 | 0.432 | — | — | **0.432** |
| `Wiener_M_RLS` | 0.436 | 0.421 | — | — | **0.421** |
| `G0_Wiener_M_RLS` | 0.444 | 0.429 | — | — | **0.429** |

## F6 TEST (test)

| Koşul | Indy Day-0 | Indy Day-k | Loco Day-0 | Loco Day-k | Tümü Day-k |
|---|---:|---:|---:|---:|---:|
| `Wiener_D0` | 0.599 | -0.226 | 0.272 | 0.147 | **-0.039** |
| `Wiener_M` | 0.491 | -0.304 | 0.319 | 0.092 | **-0.106** |
| `G0_Wiener_M` | 0.493 | 0.040 | 0.319 | 0.215 | **0.127** |
| `Wiener_D0_RLS` | 0.534 | 0.304 | 0.286 | 0.294 | **0.299** |
| `Wiener_M_RLS` | 0.504 | 0.294 | 0.305 | 0.312 | **0.303** |
| `G0_Wiener_M_RLS` | 0.509 | 0.305 | 0.306 | 0.325 | **0.315** |

## F6 EK (test)

| Koşul | Indy Day-0 | Indy Day-k | Loco Day-0 | Loco Day-k | Tümü Day-k |
|---|---:|---:|---:|---:|---:|
| `Wiener_D0` | 0.599 | 0.156 | 0.272 | -0.009 | **0.115** |
| `Wiener_M` | 0.491 | 0.146 | 0.319 | 0.003 | **0.110** |
| `G0_Wiener_M` | 0.493 | 0.256 | 0.319 | 0.081 | **0.212** |
| `Wiener_D0_RLS` | 0.534 | 0.436 | 0.286 | 0.245 | **0.388** |
| `Wiener_M_RLS` | 0.504 | 0.436 | 0.305 | 0.246 | **0.389** |
| `G0_Wiener_M_RLS` | 0.509 | 0.449 | 0.306 | 0.245 | **0.398** |

