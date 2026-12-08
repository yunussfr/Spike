# Spike — Günler Arası Kaymaya Uyum Sağlayan Spike'lı Nöral Dekoder (Spike v2 / Faz V9)

Primat motor korteksinden (M1/S1) kaydedilen spike sayımlarından (4 ms çözünürlük, Zenodo 583331 — NeuroBench Primate Reaching: **Indy**, **Loco**) 2B el hızını çözen, **çevrimdışı çoklu-gün eğitilmiş donuk bir spike'lı sinir ağı (PLIF SNN)** ve üstünde **geri yayılımsız, kesin nedensel, prequential** çevrimiçi uyum katmanları.

Tüm bileşenler önceden kayıtlı kapılarla (**K0–K6**) sınanmış; kapıyı geçemeyen karmaşık parçalar geri dönüş kurallarıyla elenerek yalnız kanıtlı, yalın mimari korunmuştur (**KR-054 – KR-060**).

---

## Nihai Onaylı Mimari (Faz V9 — KR-059 / KR-060)

```mermaid
flowchart LR
    X["Ham Spike Sayımları x(t)<br/>4 ms bin (Indy 96, Loco 192 ch)"]
    ENC["Anscombe + z-skoru + tanh Kırpma<br/>(Day-0 train istatistikleri)"]
    G0["G0: Etiketsiz Kanal-Yerel<br/>Önselli Kalman Moment İzleme<br/>(Day-0 + ÖN önseli, her zaman açık)"]
    SNN["Donuk Çoklu-Gün PLIF SNN Omurgası<br/>500 hızlı (τ 4–40 ms) + 500 yavaş (τ 40–400 ms)<br/>ÖN + Day-0 BPTT (+ #14 aug Indy)"]
    HEAD["5 Zaman-Ölçekli Okuma Başlığı<br/>τ = {16, 32, 64, 100, 160} ms<br/>(Day-0 W_0 çapası)"]
    KF["500 ms Gecikme Telafili Alt-Uzay KF<br/>Yalnız Day-0 PCA (k = 64, n_drift = 0)<br/>Joseph PSD + WoLF · Uzun ufukta: damp + D·P·D + BF"]
    V["2B İmleç Hızı v̂(t)"]

    X --> ENC --> G0 --> SNN --> HEAD --> KF --> V
```

| Katman | Rol ve Kural (ARCHITECTURE.md §12, KV1–KV8) | Durum (KR-057–KR-060) |
|---|---|---|
| **Omurga (`PLIF` SNN)** | `N = 1000` (500 hızlı + 500 yavaş), `ÖN + Day-0` çevrimdışı BPTT (`multiday`, `finetune: full`), çevrimiçi tamamen **donuk** (`W_in`, `W_rec`, `τ` sabit). Indy'de ek `#14` kanal bozulması artırması (`v9aug`). | ✅ Onaylı (Indy `v8 + v9aug`, Loco `v8`) |
| **Giriş Uyumu (`G0`)** | **Etiketsiz**, kanal-yerel önselli Kalman ortalama/varyans izleyici (`src/v2/input_v9.py`). Yeni günün kaymış sinyallerini SNN'in Day-0 ölçeğine geri çevirir. | ✅ Onaylı (`R5`'i geçer, Day-0 maliyetini yarılar) |
| **Okuma Uyumu (`KF`)** | 500 ms (`125` adım) gecikmeli gerçek etiketle kapalı-form, gecikme telafili alt-uzay Kalman filtresi (`k = 64`, Joseph PSD, WoLF; `src/v2/readout_v9.py`). | ✅ Onaylı (**yalnız Day-0 PCA `n_drift = 0` yeterli**, KR-060) |
| **Uzun Ufuk / Kapalı Döngü Eki (`damp + D·P·D + BF`)** | Sürekli kaymada kovaryans şişmesini kesen `q1e-6_damp_pcap` + hızlı–yavaş bellek konsolidasyonu (`BF`, `Δ_s` kalıcı çıpa) + yalın `hmm_mean` izleme. | ✅ Bölüm 2'de doğrulandı (KR-059) |

---

## Ana Sonuçlar (Ön Kayıtlı F6 TEST & EK — 5 Seed, Oturum Birimli)

Ön kayıt: [configs/v2_v9_prereg.yaml](configs/v2_v9_prereg.yaml) (`sha256: ea207bd60431e3c94f98b28029f8c34106bd8c0780e6f80e0e6ec55970fd76d2`).
Protokol: `4 ms` kutu, `80/10/10` bölme, `ÖN < Day-0 < AYAR / TEST / EK` kesin zamansal ayrım, `seed 0–4`, `r2_neurobench`.

### 1) F6 TEST (`n = 4` Day-k) ve F6 EK (`n = 8` Day-k) — Doğrusal Tabanlarla Birebir Karşılaştırma

| Rejim | Koşul | **F6 TEST** (`Indy / Loco → Tümü`) | **F6 EK** (`Indy / Loco → Tümü`) | Day-0 Bedeli (`A − c`, TEST) |
|---|---|---:|---:|---:|
| **Donuk (uyumsuz)** | `Wiener_M` *(doğrusal, 400 ms)* | `−0,304 / +0,092 → −0,106` | `+0,146 / +0,003 → +0,110` | — |
| **Donuk (uyumsuz)** | `A@v8` *(SNN)* | `+0,061 / +0,105 → +0,083` | `+0,229 / −0,566 → +0,031` | `+0,000` |
| **Donuk (`#14`, Indy)** | `A@v9aug` *(SNN, yalnız Indy)* | **`+0,208`** *(+0,146 vs `v8`)* | **`+0,397`** *(+0,167 vs `v8`)* | `+0,000` |
| **Etiketsiz giriş** | `G0_Wiener_M` *(doğrusal + `G0`)* | `+0,040 / +0,215 → +0,127` | `+0,256 / +0,081 → +0,212` | — |
| **Etiketsiz giriş** | `R5@v8` *(sabit EWMA çıtası)* | `+0,232 / +0,354 → +0,293` | `+0,434 / +0,091 → +0,348` | `+0,018` |
| **Etiketsiz giriş** | **`G0 = D9@v8` (SNN + `G0`)** | **`+0,236 / +0,362 → +0,299`** *(3/4 > R5)* | **`+0,443 / +0,101 → +0,357`** *(7/8 > R5, p=0,023)* | **`+0,008`** |
| **500 ms gecikmeli** | `NLMSdc@v8` *(SNN + gecikme tel. NLMS)* | `+0,031 / +0,167 → +0,099` | `+0,222 / −0,217 → +0,112` | `−0,012` |
| **500 ms gecikmeli** | `SB@v8` *(SNN + 80 s SmoothBatch)* | `+0,162 / +0,012 → +0,087` | `+0,229 / −0,216 → +0,117` | `+0,059` |
| **500 ms gecikmeli** | `KF@v8` *(SNN + yalnız alt-uzay KF)* | `+0,208 / +0,281 → +0,245` | `+0,302 / −0,002 → +0,226` | `−0,004` |
| **500 ms gecikmeli** | `G0_Wiener_M_RLS` *(doğrusal + `G0` + RLS)* | `+0,305 / +0,325 → +0,315` | `+0,449 / +0,245 → +0,398` | — |
| **500 ms gecikmeli** | `R5L@v8` *(SNN + `R5` + `KF`)* | `+0,363 / +0,420 → +0,391` | `+0,524 / +0,180 → +0,438` | `+0,007` |
| **500 ms gecikmeli** | **`G0L = D9L@v8` (SNN + `G0` + `KF`)** | **`+0,367 / +0,423 → +0,395`** *(+0,080 > RLS)* | **`+0,534 / +0,191 → +0,448`** *(+0,050 > RLS)* | **`−0,002`** |

- **Etiketsizde SNN üstünlüğü:** `G0@v8`, aynı protokolde doğrusal `G0_Wiener_M`'yi TEST'te **`+0,172` (2,35×)**, EK'de **`+0,145` (+%68)** geçer ([results/v9/wiener_rls_table.md](results/v9/wiener_rls_table.md)).
- **500 ms gecikmeli etiketlide SNN üstünlüğü:** 64 boyutlu alt-uzay `G0L@v8`, tam boyutlu (`1921–3841`) `G0_Wiener_M_RLS`'yi TEST'te her iki hayvanda (`+0,080`), EK'de Indy `6/6` (`+0,085`) geçer; aşırı kaymalı Loco EK'de (`A = −0,566`) doğrusal tam-rank RLS `0,245 > SNN 0,191` ile öne çıkar.
- **Elektrot kaybı (20 kanal ani ölüm, TEST / EK):** `A` `0,079 / 0,009` → `G0` `0,266 / 0,273` → **`G0L` `0,376 / 0,390`** (toparlanma `5,4–6,9 s`).

### 2) Alt-Uzay Ablasyonu: Geçmiş Gün (`n_drift = 8`) vs Yalnız Day-0 PCA (`n_drift = 0`)

10/10 seed'de `‖U_8 − U_0‖_F ≈ 35,78` (alt-uzay örtüşmesi Indy `0,936`, Loco `0,968`) ve `A` bit düzeyinde özdeş (`+0,0000`) doğrulandı ([results/v9/pca_ablation_table.md](results/v9/pca_ablation_table.md)):
- **F6 TEST (`G0L`):** `n_drift = 8` `0,3953` vs **`n_drift = 0` `0,3966`** (`−0,0013`, `%95 GA [−0,0031, −0,0001]`, `4/4` oturumda `n_drift = 0` hafif önde).
- **F6 EK (`G0L`):** `n_drift = 8` `0,4480` vs **`n_drift = 0` `0,4482`** (`−0,0002`, `p = 0,6406`).
- **Sonuç:** Çoklu-gün SNN omurgası + `G0` üstünde okuma alt-uzayı için **yalnız Day-0 PCA (`n_drift = 0`) yeterlidir**.

### 3) Bölüm 2 — 5 dk KF Stabilizasyonu & Kapalı Döngü F7/K6 (`seed = 100`, `v8`, KR-059)

- **5 dk KF/HMM/BF Teşhisi (`results/v9/bolum2_kf_diag_{indy,loco}.md`):** Sürekli kaymada yapısal kovaryans şişmesi `q1e-6_damp_pcap` (`damp_rate = 2e-4`, PSD-koruyucu `D·P·D` tavanı `p_max = 2e-3`, `qs_decay = 5e-3`) ile tamamen kesildi: `tr(P)` Indy `38,1 → 0,079`, Loco `30,2 → 0,070`; `true_return R²_post` Indy `0,590 → 0,736`, Loco `0,206 → 0,411`; Indy `false_calm` `BF 0,594 > BFCalm 0,546`.
- **SNN-Kör Kapalı Döngü Sanal Beyin (`causal_mlp_lds` + `250×` birim düzeltmesi):** Tam kalibrasyonda **7/7 GO** (`c_mlp_h128_bg0.8`, `60 s R²` Indy `0,627` / Loco `0,630`).
- **F7 Kapalı Döngü & K6 (`results/v9/bolum2_sim_table_{indy,loco}.md`):**
  - **Indy — `K6 GEÇTİ (3/3)`:** `SimD9L` (`G0+KF+BF`), donuk `A`'ya göre `none`'da `16,2 → 26,8 hits/dk` (`+%65`), `gain_walk`'ta `15,5 → 25,5` (`+%65`), **`rate_drop`'ta `4,4 → 15,5 hits/dk` (`3,5×`)** verdi.
  - **Loco — `K6 KALDI (1/3)`:** `0 ms` ve `100 ms` `27,0 == 27,0` berabere; `rate_drop`'ta `A 5,5 → SimD9L 6,8`, `none/gain_walk`'ta `SimD9L` `A`'nın gerisinde (`18,6 / 18,0` vs `21,5 / 23,6`).

---

## Elenenler ve Dürüst Negatif Bulgular

| Elenen / Negatif Bulgu | Sonuç ve Neden (KR Kaydı) |
|---|---|
| **Donuk Beyincik-WM öğretmenli `G1 / G2`** | K2 kaldı: Indy'de `G0`'ı geçemedi (`0,436 / 0,456` vs `G0 0,460`), Loco'da `G1` çöktü → `G0`'da duruldu (KR-057). |
| **Açık döngüde sensör kapısı (`D9` vs `P9 / C9 / G0`)** | K3'te HMM Indy AUROC'u `0,358 → 0,940` sıçradı ama gecikme `43–60 s` (ve `true_return`'de takılma) nedeniyle açık döngü kapısız bırakıldı (`D9 = G0 = P9 = C9`; KR-057, KR-059). |
| **Geçmiş gün okuma alt-uzayı (`n_drift = 8`)** | Yalnız Day-0 PCA (`n_drift = 0`) ile farksız (`−0,0013` TEST, `−0,0002` EK) → elendi (KR-060). |
| **`#14` augmentation (`v9aug`) Loco'da** | Indy'de `+0,15..+0,17` sıçrama verirken Loco'da `A` `0,224 → −0,033` zararlı çıktı → yalnız Indy'de kullanıldı (KR-057, KR-058). |
| **`ReFIT-perp` (`D9R / SimD9R`), `efference copy`, `CORAL`, `H`, `SB`** | `ReFIT-perp` açık ve kapalı döngüde zayıf (`1–4 hits/dk`); `efference` nötr (`−0,0026 / +0,0012 bps`); `CORAL / H / SB` katkısız (KR-057–KR-059). |
| **Bilinen sınırlar** | KV7 ateşleme oranı bant dışılığı yüksek (`0,68–1,00`); SOP/enerji ölçülmedi; Dryad dış doğrulaması ertelendi (KR-053); Bölüm 2 tek seed (`seed = 100`). |

---

## Kurulum ve Çalıştırma

```bash
uv sync
uv run pytest                                                                         # tüm tests/v2 birim testleri
uv run python scripts/v9_smoke.py --out runs/v9_smoke_tmp                             # sentetik veride uçtan uca V9 duman testi
uv run python experiments/v2_v9_wiener_rls.py --config configs/v2_v9.yaml             # günler arası Wiener + G0 + 500 ms RLS
```

Windows PowerShell üzerinden tam yerel V9 final hattı / durum denetimi için:

```powershell
.\scripts\run_v9_final.ps1 -Phase status
.\scripts\run_v9_final.ps1 -Phase f7_multi -F7Seeds 100,101,102   # isteğe bağlı: Bölüm 2 F7 3-seed doğrulama
```

---

## Belgeler ve Sonuç Tabloları

| Dosya | İçerik |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Kurallar (v2: §12, KV1–KV8; V9: §12.22–§12.28), denklemler, hiperparametreler |
| [docs/Decision.md](docs/Decision.md) | Tüm karar kayıtları **KR-001 … KR-060** |
| [docs/PhasesV2.md](docs/PhasesV2.md) | Fazlar **V0–V9** kapı ve çıkış özetleri |
| [docs/State.md](docs/State.md) | Proje günlüğü |
| [docs/V9_Bolum2_Teshis_ve_Kalibrasyon.md](docs/V9_Bolum2_Teshis_ve_Kalibrasyon.md) | Bölüm 2 KF/HMM teşhisi, 250× birim düzeltmesi ve Seçenek C sanal beyin raporu |
| [configs/v2_v9_prereg.yaml](configs/v2_v9_prereg.yaml) | Kilitli Faz V9 F6 ön kayıt dosyası (`sha256: ea207bd6…`) |
| [results/v9/](results/v9/) | Kesin V9 sonuç tabloları: `f5r`, `f6_test`, `f6_ext`, `wiener_rls`, `pca_ablation`, `bolum2_*`, `K6_*` |
| [results/v6/table.md](results/v6/table.md) · [results/v8/audit.md](results/v8/audit.md) | Önceki faz kayıtları |
| [LICENSE](LICENSE) | MIT |

*v1 kodu (sabit LIF rezervuarı, Faz 0–6) `v1-final` git tag'indedir.*
