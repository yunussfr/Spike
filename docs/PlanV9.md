# Faz V9 planı (kullanıcı onayı 2026-11-20; KR-054–KR-056)

## Bağlam

V8'de çevrimiçi W_in kuralı çöktü (KR-045), BOCPD Indy'de kör kaldı, gecikmeli NLMS 3·η_0 üstünde ıraksadı, ReFIT
zayıf, Degenhart zararlı çıktı; en iyi tek bileşen etiketsiz R5 oldu (AYAR Day-k Indy 0,543 / Loco 0,261).
Kullanıcı bu tabloya karşı **V9 mimarisini** yazdı: `docs/spike_v9_mimari.md`
(bundan sonra "V9 dokümanı"). **Tek referans bu dokümandır; formüller, fazlar (F0–F7), kapılar (K0–K6), ablasyon
kodları ve KV1–KV8 değişiklikleri birebir uygulanır.** Bu plan dokümanın nasıl koda döküleceğidir.

Kullanıcı kararları (2026-11-20):
- Kapsam: **F0–F7 hepsi şimdi** kodlanır (simülatör dahil); kapılar notebook'larda sırayla otomatik raporlanır,
  kalan kapıda dokümandaki geri dönüş config ile seçilir. Faz kuralı (CLAUDE.md) kod yazımında değil, **koşu
  sırasında** uygulanır: notebook bir kapı kalırsa durur / geri dönüşe geçer.
- Omurga: F0–F4 **mevcut V8 M kolu** (`multiday`, `finetune: full`) checkpoint'leriyle; #14 augmentation'lı yeni M
  paralel eğitilir, F5'te A ve D9 iki omurgada karşılaştırılır.
- V8'de `multiday.finetune = full` seçildi → KR-054'e işlenir (KR-051'in açık maddesi kapanır).
- Indy AYAR **+3 oturum → 6**, yedek 17 oturumdan gün aralığına göre tabakalı, sonuçlardan önce KR-055 ile sabit.
  Loco AYAR 3 kalır (yön / tutarlılık; asıl yük enjeksiyonda).

## Yerleşim kararları (dokümanın açık bıraktığı mühendislik seçimleri)

1. **Kod `src/v2/` altında** (KR-035 yerleşimi), V9 modülleri ayrı dosyalarda; V5 akışına (`online_v5.py`, 722
   satır) dokunulmaz — W8 (eski §12.13) ve V8 karşılaştırmaları oradan koşar. V9 akışı yeni `online_v9.py`.
2. **Kırpma öncesi z'ye erişim:** `prepare_session(..., keep_raw=True)` `Prepared`'a `z` [n, C] (kırpma öncesi
   Day-0 z-skoru) ve `counts` [n, C] (ham sayım) ekler; `SpikeEncoderV2`'ye `zscore()` ve `clip_fn()` ayrılır
   (`normalize` = `clip_fn(zscore(x))`, davranış aynı). V9 akışı z'den başlar, kırpmayı kendi uygular
   (yerleşim ablasyonu: kırpma öncesi / sonrası).
3. **CUDA Graph:** tüm V9 durumları yerinde tensör; graf parçası = **250 adım = 1 s** (WM adımı 5, G0 bloğu 25,
   sensör bloğu 50, HMM kararı 250 adımın ortak katı) — blok işlemleri parça içinde sabit ofsetlerde, Python
   dalı yok. `_MUTABLE` listesi + graf/eager eşitlik testi (KR-038, KR-043 düzeni). Koşullar batch boyutunda (E).
4. **Beyincik-WM omurgadan bağımsız** (girdi z üzerinde): hayvan başına bir kez Day-0 train'de uydurulur,
   checkpoint + hash `v9_refs/`'e. Poisson okuması (kanal başına exp-GLM, gizil → λ̂) fp-bps / co-bps, sensör Z_c ve
   G1-P için aynı uydurmada.
5. **HMM emisyonları eşit kovaryanslı Gauss + aykırı karışımı** → monoton olabilirlik oranı kendiliğinden
   sağlanır (dokümandaki MLR şartı); τ tavlaması K3 kuralıyla (τ < 0,2 ⇒ özellikler gözden geçirilir).
6. **Kaplan "test yok" kuralı:** tüm referans / kalibrasyon / enjeksiyon yalnız ÖN, Day-0 ve AYAR'da;
   `check_roles` + yeni `check_v9_sources` (enjeksiyon yalnız Day-0 val ve ÖN dilimi) hata verir.

## Adımlar

### Adım 0 — Referansı depoya al
- V9 dokümanını `docs/spike_v9_mimari.md` olarak kopyala (spesifikasyon dosyası gibi kaynak; sonraki
  oturumlar buna bağlanır).

### Adım 1 — Dokümanlar (kural önce, kod sonra)
- **ARCHITECTURE.md**
  - "Sürümler" notuna V9 satırı; §12.1'e V9 araştırma sorusu ("belirsizlik kalibreli meta-plastisite": etiketsiz
    giriş plastisitesi + kalibre kapılama; gecikmeli etiket üst sınır).
  - §12.2 KV1–KV8: dokümanın "KV1–KV8" tablosundaki V9 biçimleri her kurala "V9 (KR-054)" maddesi olarak; KV3'e V9
    sinyal tablosu (e_v, e_int, e_wm, moment yeniliği, sensör istatistikleri, oran sapması — "hiçbir sinyal hem
    girişi hem okumayı eğitmez"); KV6'ya dört yeni istisna (KR-056).
  - Yeni bölümler: §12.22 Giriş katmanı (G0, G1, G1-P, G2, G2+LR, H, R-EWMA, CORAL(s), yerleşim; kararlılık ve çöküş
    tabloları), §12.23 Beyincik-WM (uydurma, filtre, dört rol, K1 kapısı, tabanlar), §12.24 Sensör L0–L3 ve eylem
    başına Bayes kapıları (kalibrasyon protokolü, K3 ölçütleri), §12.25 Okuma (NLMS-dc, alt-uzay KF, SB, etiket
    politikası, BF konsolidasyon, baskınlık), §12.26 Duygu sözcüklerinin kesin tanımları (A_ton, Ω, V, Dom, üç güven),
    §12.27 V9 değerlendirme (F0–F7, ablasyon kodları, birincil / ikincil Holm aileleri, enjeksiyon senaryoları,
    augmentation #14 — §12.19 eki), §12.28 V9-sim.
  - §12.13 (W_in kuralı), §12.14 (R5), §12.15 (ReFIT), §12.16 (BOCPD), §12.18 (Degenhart), §12.20 başlıklarına
    "V9'da tarihsel / ablasyon (KR-054)" notu. §11 değişiklik kaydına satır.
- **docs/Decision.md:** KR-054 (V9 mimarisi, kullanıcı onayı 2026-11-20; V8 AYAR çıtaları dokümandan;
  `multiday.finetune = full`), KR-055 (Indy AYAR +3, seçim algoritması ve oturumlar, sonuçlardan önce),
  KR-056 (KV6 istisnaları: ÖN günleri sensör kalibrasyonu ve G0 P0'ı için; hedef konumu/başlangıcı WM girdisi,
  imleç yasak; gecikme telafisi prequential'ı bozmaz; enjeksiyon yalnız Day-0 val / ÖN).
- **docs/PhasesV2.md:** `## Faz V9` (alt fazlar F0–F7, kapılar K0–K6, geri dönüşler, çıkış kriterleri), özet tabloya satır.
- **docs/PlanV9.md:** PlanV8 düzeninde (Bağlam → Strateji → Adımlar → Çıktılar → Doğrulama → Riskler).
- **CLAUDE.md:** "Mevcut durum" ve "Kesin kurallar" listesini V9 KV'lerine göre güncelle. **docs/State.md:** günlük girişi.

### Adım 2 — Veri katmanı
- `src/v2/encoder.py`: `zscore`, `clip_fn` ayrımı. `src/v2/train.py`: `Prepared.z`, `Prepared.counts`, `keep_raw`.
- `scripts/select_tune_v9.py`: Day-0 sonrası rolsüz Indy oturumlarını gün aralığına göre 3 tabakaya böler, her
  tabakanın medyan oturumunu seçer (deterministik); md5'leri Zenodo API'sinden alır, `configs/v2_v9.yaml`
  `tune_files` / `tune_primates`'e yazılacak listeyi basar → KR-055.
- `src/v2/data.py`: `check_v9_sources` (enjeksiyon / kalibrasyon kaynakları rol denetimi).
- `src/v2/augment.py` (#14): σ_g 0,3, pencere başına küresel kazanç, ortalama ofseti, kanal takası
  (`augment.global_gain`, `offset`, `swap_frac`); `configs/v2_pretrain_v9.yaml` (base `v2_v9`, `stages: [multiday]`,
  `finetune: full`).

### Adım 3 — Beyincik-WM (F1), `src/v2/wm.py`
- `fit_wm(z_blocks, q, method)`: 16–20 ms blok ortalamaları üzerinde alt-uzay tanılama (SSID) başlangıcı + EM
  (Kalman yumuşatıcı) → `A, C, d, Q, R=diag(r_i)`; DARE ile kararlı `K_f, S`; Day-0 gizil momentleri `μ0_h, Σ0_h`.
  İsteğe bağlı dışsal girdi `u` = hedef başlangıcı / konumu (`load_task_state`'in hedefi; imleç yok).
- Kanal başına Poisson GLM okuması (gizil → λ̂).
- `WMFilter` (yerinde, [E, C]): ĥ⁻, e, ĥ, ε = R·S⁻¹·e, NLL, tahmin `c_iᵀĥ⁻ + d_i`.
- `wm_gate_scores`: SS_100 (gizil uzayda sönümlü persistence'a karşı), h ∈ {48, 100, 200} ms ileri tahmin,
  fp-bps, co-bps (kanal maskeli), tabanlar (ortalama oran, persistence, kanal AR, gizil AR(1)).
- Geri dönüş FB1: statik FA co-smoothing öğretmeni (`align.fa_fit` yeniden kullanılır, A = 0).
- Day-0 val'de ε̄0_i, ĉ0_i, r_i hedefleri (G1'in Day-0'da beklenen adımı tam sıfır).

### Adım 4 — Giriş katmanı, `src/v2/input_v9.py`
- `G0MomentTracker`: kanal başına skaler Kalman (m_i, ℓ_i = ln v_i), blok B = 25, `P_i ← P_i + q_i + Q_jump·Ω`,
  r_i = v_i·F_i/B, ℓ gözlem gürültüsü (κ_i − 1)·F_i/B; ã, b̃, z̃. Önsel: m0, v0 Day-0 train; P0 ÖN günleri
  arası varyans; q_i Day-0 oturum içi kayma hızı; F_i, κ_i Day-0'da ölçülür; τ tabanı `tau_max_s`.
- `G1GainOffset`: yarı-gradyan kurallar (b ve ln a), log-det terimi, gizil moment KL'si (q boyutlu yayın vektörü
  `K_fᵀ·∂KL/∂ĥ` üzerinden, KV2 "öngörücü kodlama yerelliği"), çapa τ_anc, sınırlar |ln a| ≤ ln 3, |b| ≤ b_max,
  η_a(t) kapısı; gölge filtre (özdeşlik dönüşümü) ile pişmanlık sıfırlaması (ΔNLL > 0 30 s); G1-P (Poisson,
  ln g). Ablasyon bayrakları: `logdet`, `kl`, `reset`, `anchor`.
- `G2Fill`: u_i = EMA(ε²)/ĉ0; FDR listesi ∧ u ≫ 1 ⇒ r_i ← ρ_inf·r_i, WM tahminiyle doldurma (w_i), ölü kanal w = 1;
  kapılı düşük rank `U·(Vᵀz̃)`, k ≤ 4, U0 = 0.
- `EWMARenorm` (R5 / R60 / R120, z'de ya da x'te), `CoralShrink(s)` (dakikalık 50–100 ms blok kovaryansı, Day-0
  hedefli büzülme, özdeğer tabanı), `PostHomeostat` H (ϑ, Day-0 kendi oranı, τ_h 1–5 dk).

### Adım 5 — Sensör, `src/v2/sensor_v9.py`
- L0 `SensorRef` (referans günün ilk %80'i: m, σ, ρ, σ_LR, φ, κ_c ölü bandı), L1 kanal başına S±, P± (quasi-Poisson
  oran-oranı), V± (kazanç), Z_c (WM işaretli skor), R± (co-smoothing kimlik), ölü; FIR başlangıcı h_loc/2.
- L2: yoğun karışım G (p0), seyrek M, MD-FDR (sıralı BH) kanal listesi, b̂ = J·Δm + J_g·Δlog g (J, J_g Day-0'da
  donuk modelden çevrimdışı autograd), denge D, ΔNLL, gizil Mahalanobis, çıktı izleyicisi z_bias.
- L3 yapışkan 4 durumlu HMM {0, 1, 2a, 2b}, 1 s karar, tavlama τ, ε-aykırı karışımı, oturum başı önseli
  → A_ton, Ω, π0, π̃0 (sabit gecikmeli düzleştirme).
- `Gates`: h_m = clamp((A_ton − a*_m)/w_m), a*_m = C_m/(G_m + C_m).
- `changepoint.py`'ye `wm_z` kaynağı (S-BOC(wm_z) asgari değişiklik tabanı); S-BOC(ar1) olduğu gibi.
- Kalibrasyon: `experiments/v2_v9_sensor.py` (bir-günü-referans eşlemesi: gün içi negatifler, günler arası
  pozitifler, AYAR'da Δ(t) = R²_R5 − R²_A ile Spearman / AUROC, enjeksiyon; blok bootstrap yanlış alarm; K3).

### Adım 6 — Okuma, regülatörler, konsolidasyon, `src/v2/readout_v9.py`, `src/v2/regulators_v9.py`
- `NLMSdc`: e_c = y(t−d) − W(t)ᵀr̃(t−d) (güncel ağırlık × depolanmış iz), η taraması 1/3/10/30/100·η_0.
- `SubspaceKF`: U_h (Day-0 iz PC'leri ∪ ÖN günlerinde ridge ile uydurulan {W*_gün − W0} açıklığı; k ∈ {16, 32, 64,
  128}), yığılmış k' = 5k, halka tampon D = 125 (z, v0, kaynak), Q_t (q_calm/q_drift karışımı + c_φ‖Δφ‖²), Ω
  tekmesi, kaynak başına R_s, WoLF IMQ ağırlığı, Joseph biçimi, NIS öz-denetimi, OU çapası yalnız π̃0 ile.
- `SmoothBatch` (SB), `Dominance` (gölge donuk okuma; Dom ≤ 0 ⇒ okuma donar, G1 sıfırlanır, konsolidasyon engellenir),
  valens V (WM NLL/spike yavaş − hızlı EMA), etiket kaynakları: yok / gecikmeli gerçek / ReFIT-dik (`intent.py`).
- `BFConsolidation`: Δ_f ↔ Δ_s bağlaşımı, g_t = g0·tag·success, W0'a dönüş yalnız π̃0 ≥ 0,9 T_ret boyunca;
  yeniden referans (L0'ın konsolide güne taşınması).
- `regulators_v9.py`: A_ton, Ω, π0, V, Dom → Q_t, Q_jump·Ω, R_s, a_t, g_t, η_a(t), h_G2; KV5 kapalı modu
  (A_ton = Ω = 0, sabit q / η_a / Q); P9 (eşlenmiş sabitler) ve C9 (karıştırılmış diziler) için dizi kaydı.

### Adım 7 — Enjeksiyon, `src/v2/inject.py`
- Ham sayımlar üzerinde (binom inceltme / Poisson ekleme ile sayım yapısı korunur): kanal başına kazanç / ofset
  rastgele yürüyüşü, küresel oran düşüşü (0,084 → 0,037 benzeri), ölü kanal, %10–30 kimlik takası, gün sınırı (ÖN
  günü eklemesi), davranış sızıntısı (kayma yok, davranış istatistiği değişir), yanlış sakinlik (A_ton = 0 zorla).
  Yalnız Day-0 val ve ÖN dilimleri; seed'ler kaydedilir.

### Adım 8 — Akış, `src/v2/online_v9.py` (+ `stream_spec_v9.py`)
- `V9Condition` (ablasyon tablosunun her kodu = bayrak seti), `_StreamV9` adım sırası (prequential):
  sayım + z → ölü testi → G0 → G1 → G2 → yerleşim + kırpma → omurga (koşul başına ϑ) → izler → v̂ = v0 + Δᵀz (KF)
  ya da W r̃ (NLMS / NLMS-dc) → **skor** → WM adımı (5 adımda bir) → G1 / G2 güncellemesi → sensör L1 (50 adım),
  HMM (250 adım) → regülatörler → gecikmeli etiketle okuma güncellemesi + BF + Dom → homeostaz.
- Akış sonunda model parametre / buffer'ları değişmez; W_in matrisi tamamen donuk (KV1 V9).

### Adım 9 — Deney sürücüleri ve tablolar
- `scripts/v9_f0_diagnose.py` (F0 a–e: +114 gün oturumunda u_ck ve D_k; λ_max/tr(R); NLMS-dc η taraması; ρ, φ,
  gün içi kayma, n_eff, basıklık; R5 (a, b) yörüngesi × hız yönü) → `K0.json/md`.
- `experiments/v2_v9_wm.py` (F1 → K1), `experiments/v2_v9_inject.py` (F2 → K2), `experiments/v2_v9_sensor.py`
  (F3 → K3, a*_m), `experiments/v2_v9.py` (F4 okuma geçişleri → K4; F5 AYAR entegrasyonu: A, R5/R60/R120, G0, G0+Ω,
  G0+CORAL(s), G1, G1g, G1 ablasyonları, G1-P, G2, G2+LR, H, yerleşim, S-BOC(ar1/wm_z), S-HMM özellik altkümeleri,
  NLMS / NLMS-dc / KF-k / SB, etiket politikaları, Kons yok / KR-047 / BF + yanlış sakinlik, D9, P9, C9, W8 → K5;
  F6 `--protocol test | ext`). `--ckpt-stage multiday`, `--backbone-tag v8|v9aug`.
- Her kapı betiği `gates/K*.json` yazar; sonraki faz okur, kalan kapıda dokümandaki geri dönüşü uygular
  (`v9.fallback: auto`), F5 sonunda seçimler `configs/v2_v9_prereg.yaml` olarak dondurulur (hash KR'ye).
- `scripts/make_tables_v9.py`: oturum birimli Wilcoxon + Holm; birincil aile D9 − R5, D9 − G0, D9 − P9, D9 − C9;
  ikincil aile G1 − G0, G0 − R5, KF − NLMS-dc, BF − yok (yanlış sakinlik), S-HMM − S-BOC(wm_z); Day-0 maliyeti
  her giriş kuralı için; KV7 bant dışılık.

### Adım 10 — Kapalı döngü simülatörü (F7), `src/v2/sim.py`, `experiments/v2_v9_sim.py`
- Sentetik kullanıcılar (ReFIT uyumlu, uydurulmuş PLM, LQG; görsel gecikme 100–133 ms, iç model uyumsuzluğu;
  uyumlu / uyumsuz), kodlayıcı-beyin (Day-0'a uydurulmuş Poisson LDS + çıktı-null geri besleme hatası, doğrusal
  olmayan), kayma enjeksiyonu (`inject.py`), imleç x(t+1) = x(t) + Δt·v̂, efference copy (imleç + hedef, τ_v) ile
  WM (Smith tahmincisi biçimi). Değerlendirme: etiket kalitesi, sensör ROC, ReFIT kalitesi gerçek tanıya
  (R² 0,44–0,75) kalibre. K6: kutu genişliği / geçmiş uzunluğu tersine dönüşü, kazanç ve yumuşatma U-eğrileri.

### Adım 11 — Testler (`tests/v2/test_v9_*.py`, her modül bağlanmadan önce)
- WM: sentetik LDS'i geri kazanır; kararlı Kalman; ε = R·S⁻¹·e özdeşliği; nedensellik.
- Giriş: G0 erken sözde-sayım davranışı, K ∈ (0, 1); G1 Day-0 istatistiğinde beklenen adım ≈ 0; sabit girdide
  log-det ile a ↛ 0; sınırlar; çapa 0'a çeker; pişmanlık sıfırlaması; G2 doldurma ve ölü kanal.
- Sensör: durağan Poisson'da yanlış alarm ≤ α; oran düşüşünde tespit; FIR; HMM yapışkanlığı ve MLR; FDR listesi.
- Okuma: D = 125'te bayat NLMS ıraksar, NLMS-dc η < 2'de kararlı; KF büzülmesi, Joseph PSD, WoLF; BF yanlış
  sakinlikte tutar; Dom ≤ 0 dondurur.
- Akış: sızıntı yok / prequential; KV5 kapalı mod; graf = eager; akış sonrası model değişmez; W_in sabit; e_v
  G0/G1/G2'ye ulaşmaz (KV3); KV7 oran loglanır.
- Enjeksiyon deterministik ve yalnız izinli dilimlerde; roller (AYAR 6); augmentation #14; simülatör duman testi.

### Adım 12 — Colab defterleri (`notebooks/`, V8 düzeni: zip paketi, Drive, `_bitti/`, `--resume`, `DUMAN`, `KOD_SURUMU.json`)

| # | Defter | İçerik | Durma noktası |
|---|---|---|---|
| 1 | `v9_veri.ipynb` | 3 yeni Indy AYAR oturumu: indirme, önbellek, `_task.pt`, kanal denetimi | kanal düzeni farklıysa dur |
| 2 | `v9_egitim.ipynb` | #14 augmentation'lı M (seed 100–102, sonra 0–4); V8 M ile paralel | Day-0 val R² düşüşü |
| 3 | `v9_f0_f1.ipynb` | F0 teşhis + F1 WM uydurma, `v9_refs/` | K0, K1 |
| 4 | `v9_f2_f3.ipynb` | F2 enjeksiyon + F3 sensör kalibrasyonu, a*_m | K2, K3 |
| 5 | `v9_f4_f5.ipynb` | F4 okuma + F5 AYAR entegrasyonu (iki omurga), ön kayıt dondurma | K4, K5 |
| 6 | `v9_f6_test.ipynb` | TEST tek sefer + EK, tablolar | — |
| 7 | `v9_f7_sim.ipynb` | kapalı döngü simülatörü | K6 |

- `notebooks/README.md`'ye V9 bölümü (sıra, ayarlar, Drive klasörleri `runs_v9/`, `v9_refs/`, `gates/`,
  `v9_tablolar/`, durma noktaları); `paketle.py --config configs/v2_v9.yaml --roller` V9 için çalışır.
- Config'ler: `configs/v2_v9.yaml` (base `v2_v8`; `v9.input / wm / sensor / readout / cons / regulators / inject /
  sim / gates / runs` — dokümandaki tüm sayılar YAML'da, KV8), `configs/v2_pretrain_v9.yaml`.

## Göreceğin çıktılar
- Güncel ARCHITECTURE.md (§12.22–§12.28, KV V9 maddeleri), KR-054–056, Faz V9, PlanV9.md.
- `src/v2/` altında yeni modüller (`wm`, `input_v9`, `sensor_v9`, `readout_v9`, `regulators_v9`, `inject`,
  `online_v9`, `stream_spec_v9`, `sim`), deney / kapı betikleri, 7 Colab defteri ve README.

## Doğrulama
- `uv run pytest` — tüm `tests/v2/` (eski 171 + yeni V9 testleri) geçmeli.
- Yerel duman (GPU, yerelde önbelleği olan Indy Day-0 + 1 AYAR oturumu, kısa dilim): `v9_f0_diagnose`,
  `v2_v9_wm`, `v2_v9_inject`, `v2_v9_sensor`, `v2_v9 --protocol tune` ve `v2_v9_sim` uçtan uca çalışır; graf ve
  eager aynı sonucu verir; kapı JSON'ları yazılır.
- `paketle.py --config configs/v2_v9.yaml --roller` ve defterlerin `DUMAN = True` yolu (Colab'da kullanıcı).
- Commit yalnız kullanıcı isteyince (Türkçe mesaj).

## Riskler
- Gizilin kazancı yutması (doküman "en tehlikelisi"): gizil KL, G0 moment eşleme, sensörde Mahalanobis; F2'de ölçülür.
- WM Loco'da yanlış belirlenebilir (Day-0 val 0,41–0,48): K1 kalırsa FB1 (statik FA) ya da Loco'da G1'siz rapor.
- Hesap yükü (WM + HMM + KF × E koşul): graf parçası 1 s; gerekirse koşul geçişleri bölünür, k ve q küçültülür.
- Kapsam çok büyük: adımlar sırayla, her modül testiyle bağlanır; F7 en sona.
