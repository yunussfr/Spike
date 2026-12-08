# Karar Kaydı

Projede alınan her mimari ya da deneysel karar burada tutulur. Kural değişikliği gerektiren kararlar ayrıca `ARCHITECTURE.md` §11'e işlenir.
Numara biçimi `KR-xxx` (Karar). `K1–K8` ise ARCHITECTURE.md'deki değişmez kurallardır; karıştırmamak için farklı önek kullanılır.

Her kayıt:
- **Bağlam:** Kararı ne gerektirdi?
- **Karar:** Ne yaptık?
- **Alternatifler:** Başka ne düşünüldü, neden seçilmedi?
- **Sonuç / Durum:** Ölçülen etki, hâlâ açık mı?

---

## Faz 1 — Projeksiyon bloğu (2026-10-24)

İlk bellek testi başarısız oldu. Aşağıdaki sekiz karar, teşhis tablolarıyla tek tek alındı.

### KR-001 — Girdi akımındaki `(1−α)` çarpanı kaldırıldı
- **Bağlam:** `V = α·V + (1−α)·I` ile τ büyüdükçe girdi gücü küçülüyordu; τ=100 ms'de ateşleme oranı %0,08'e düştü.
- **Karar:** `V_i = α_i·V_i + c_i·I_i`. τ artık girdiyi zayıflatmıyor, yalnızca birikimin ne kadar kalacağını belirliyor.
- **Sonuç:** Uzun τ'da nöronlar ateşleyebiliyor. Bunun yan etkisi KR-005'i gerektirdi.

### KR-002 — k-WTA: "tam k" yerine "eşiği geçenlerden en fazla k"
- **Bağlam:** "Her adımda tam k nöron" kuralı, "girdi yokken aktivite sönsün" kararlılık testiyle çelişiyordu.
- **Karar:** Yalnızca `V > θ` olan adaylar arasından en güçlü en fazla `k` nöron ateşler.

### KR-003 — Okuma vektörü `r = [f, v]`
- **Bağlam:** Uzun τ'da bellek spike'larda değil zar potansiyelinde duruyor; yalnızca `f` okuyan bir okuma onu göremiyordu (τ=2000, d=100: R² 0,07 vs 0,80).
- **Karar:** Tüm okuma blokları `[f, v]` (`[B, 2N]`) okur.

### KR-004 — τ aralığı 5–100 ms → 20–2000 ms
- **Bağlam:** Bir ortam adımı 20 ms. Eski aralıkta bellek en fazla 1–2 adım olabilirdi.

### KR-005 — Sabit eşik yerine θ(τ) tablosu (geçici)
- **Bağlam:** KR-001'den sonra büyük τ'da potansiyel çok birikiyor, ateşleme oranı τ ile değişiyordu (K7 ihlali).
- **Karar:** θ her τ için bir kez kalibre edilir ve sabit tablo olarak saklanır.
- **Durum:** Hâlâ "geçici" (ARCHITECTURE.md §3.2). Faz 3'te bu kalibrasyonun gerçek veriyle ilişkisi tekrar sorgulandı, bkz. KR-014.

### KR-006 — Nöron başına zaman sabiti `τ_i = τ·m_i` ve denge katsayısı `c_i`
- **Bağlam:** Tüm nöronlar aynı τ'yu kullanınca bellek her τ'da ~2 adımda bitiyordu; aynı filtreyi paylaşan nöronlardan gecikmeler ayrıştırılamıyor.
- **Karar:** `m_i` log-düzgün, `S = 10`; `c_i` sabit girdide tüm nöronların aynı seviyeye çıkmasını sağlar.

### KR-007 — Yumuşak sıfırlama `V ← V − θ`
- **Bağlam:** `V ← 0`, aktif nöronların belleğini her ~1,4 ortam adımında siliyordu.

### KR-008 — Rekürrent kazanç `γ_rec`
- **Bağlam:** Seyrek ikili spike'larla `W_rec` katkısı eşiğe göre çok küçüktü.
- **Durum:** Ayar seed'inde 1/3/10 arasında fark gürültü düzeyinde; config'te 1,0.

### KR-009 — Kodlayıcıya seviye (termometre) kanalları eklendi
- **Bağlam:** Delta kodlama yalnızca değişim yönünü taşıyor; ideal bir hafızayla bile pencere ortalaması geri çıkarılamıyordu (R² ≈ 0).
- **Karar:** `SpikeEncoder` = delta (2·D_in) + seviye (L·D_in) kanalları.

---

## Faz 2 — Beyincik (2026-10-28)

### KR-010 — Beyincik varsayılan kuralı: normalize çevrimiçi LMS
- **Bağlam:** §3.3'teki ham delta kuralı `ΔW = η·e·φᵀ`, `‖φ‖² ~ 1e6` olduğu için 5 seed'in hepsinde ıraksadı (NaN). Sorun veri setinde değil, `[f, v]` vektörünün ölçeğinde.
- **Karar:** Girdi her öznitelik için geçmişin üstel ortalaması/varyansıyla standartlaştırılır (nedensel), sabit bias `b = √F` eklenir, adım `‖φ̃‖²`'ye bölünür.
- **Alternatifler:** Çok küçük η (≈1e-7) — öğrenme fiilen durur. Global sabit ölçekleme — τ ve veri değişince bozulur.
- **Sonuç:** Mackey-Glass MSE = "tekrarla" tabanının %17,9'u, ridge'e göre fark %6,8. ARCHITECTURE.md §3.3'e işlendi.

---

## Faz 3 — Karar bloğu, primat motor görevi (2026-10-29)

### KR-011 — Karar bloğu da normalize LMS kullanır; ortak yardımcı
- **Bağlam:** `ΔW_a = η·δ·rᵀ` aynı ölçek sorunuyla karşılaşır.
- **Karar:** `src/utils/online_norm.py` (`OnlineStandardizer`, `nlms_step`); beyincik ve karar bloğu aynı kodu kullanır. Beyincik davranışı birebir korundu (testler yeşil).
- **Durum:** ARCHITECTURE.md §3.6'ya işlenecek (plan onayıyla).

### KR-012 — Veri: 20 ms örtüşmesiz kutular, NeuroBench bölmesi
- **Bağlam:** NeuroBench varsayılanı 28 ms pencere, 4 ms adım. Bizim bir ortam adımımız `T·dt = 20 ms`.
- **Karar:** `bin_width = stride = 0.02 s`. Her ortam adımı 20 ms'lik sayım vektörü (değerler 0–5). Bölme NeuroBench'inkiyle aynı (segmentlerin %80 train, %10 val, %10 test, zaman sırasıyla).
- **Alternatifler:** NeuroBench'in 4 ms adımı → rezervuar her 4 ms'de 20 iç adım koşardı, zaman ölçeği (K4, K6) bozulurdu.
- **Sonuç:** R², NeuroBench'in `R2` sınıfıyla bizim 20 ms ızgaramızda hesaplanır. NeuroBench taban çizgileri 4 ms ızgarada raporlanır; bu fark tabloda not edilir.

### KR-013 — Kanal başına seviye ölçeği (`range: train_per_channel`)
- **Bağlam:** Sinir kanallarının ateşleme oranları çok farklı. Tek global aralıkta sakin kanalların seviye bitleri hiç yanmaz, yoğun kanallar erken doyar.
- **Karar:** Her kanal, train bölmesindeki sayımlarının 99. yüzdeliğine bölünür; kodlayıcı aralığı `[0, 1]`. Ölçek yalnızca train'den.
- **Durum:** ARCHITECTURE.md §3.1'e işlenecek (plan onayıyla).

### KR-014 — θ(τ) kalibrasyon girdisi ve K7 (karar: kural aynı kalır)
- **Bağlam:** θ(τ), düzgün rastgele girdiyle `U(0, 1)` kalibre ediliyor. Gerçek sinir verisi çok daha seyrek (ortalama ölçekli değer ~0,1–0,2), bu yüzden `indy_20170131_02`'de ateşleme oranı %1,0–1,1 çıktı: K7 alt sınırı (ρ/2 = %2,5) ihlal.
- **Teşhis** (`indy_20170131_02`, ayar seed'i 100, ridge val R²):

  | Varyant | Val R² | Oran | K7 |
  |---|---|---|---|
  | Ham sayım x(t) | 0,111 | — | — |
  | Son 10 adım sayımı | 0,510 | — | — |
  | Düzgün kalibrasyon (§3.2) | 0,516 | %1,03 | ✗ |
  | Train ile kalibrasyon | 0,526 | %3,31 | ✓ |
  | + `c_in=10` / `30` | 0,518 / 0,530 | %3,3 | ✓ |
  | + `L=4` / `L=2` | 0,510 / 0,505 | %3,2 | ✓ |
  | + gecikme 2 adım | 0,544 | %3,3 | ✓ |
- **Karar (kullanıcı, 2026-10-29):** Kural aynı kalır — θ(τ) düzgün rastgele girdiyle kalibre edilir (§3.2 değişmez). K7 ihlali her sonuç tablosunda açıkça not edilir. `reservoir.calibration.source: train` seçeneği kodda duruyor ama kullanılmıyor.
- **Ek sonuç:** `c_in` ve `L` değişince fark gürültü düzeyinde → varsayılanlar (3, 8) korunur. Kanal sayısının (960–1920) rezervuarı zorladığı endişesi doğrulanmadı.

### KR-015 — Adım adım akış CPU'da, paralel süreçlerle
- **Bağlam:** B = 1, adım başına 20 iç adım. GPU'da çekirdek başlatma yükü baskın: 9,6 ms/adım; CPU tek iş parçacığı 4,1 ms/adım. Çok iş parçacığı yardımcı olmuyor (4,6–4,9 ms).
- **Karar:** `device: cpu`, her (oturum, seed) işi ayrı bir süreçte, 1 iş parçacığıyla (`--workers`).

### KR-016 — r(t) bir kez üretilir, A ve B aynı akışı okur
- **Bağlam:** Regülatörler kapalıyken (K5) g ve τ sabit, rezervuar sabit (K1): r(t) yalnızca x'e bağlı, öğrenmeye bağlı değil.
- **Karar:** Her (oturum, seed) için r bir kez hesaplanır; A ve B ajanları aynı r'yi okur. Bu, Faz 5'te regülatörler açılınca geçerliliğini yitirir (τ ve g öğrenmeye bağlı hale gelir).

### KR-018 — NeuroBench ile bölme farkı
- **Bağlam:** NeuroBench makalesi "ilk %75 train+val, son %25 test" diyor; NeuroBench kodunun `PrimateReaching` varsayılanı ise `train_ratio = 0.8` (segmentlerin %80 train, kalanın yarısı val, yarısı test).
- **Karar:** Kodun varsayılanı kullanılır (val bölmesi ayar için gerekli). Taban çizgisi karşılaştırması bu fark not edilerek yapılır; sayılar birebir aynı protokolde değildir.

### KR-020 — Faz 3 okuma ayarı (yalnızca val, ayar seed'i 100)
- **Bağlam:** İlk koşuda yerel kuralın test R²'si 0,334, ridge 0,493 idi. Ayar `indy_20170131_02` + `loco_20170215_02` val bölmelerinin ortalamasıyla yapıldı (`experiments/tune_nhp.py`).
- **Sonuç tablosu** (ortalama val R²):

  | Ayar | Val R² |
  |---|---|
  | 1 tur, `norm_rate` 0,01 (başlangıç) | 0,267 |
  | 3 tur, `norm_rate` 0,001 | 0,342 |
  | 12 tur, `norm_rate` 0,0003 | 0,381 |
  | 24 tur, `norm_rate` 0,0003 | 0,384 |
  | 48 tur, `norm_rate` 0,0003 | 0,378 |
  | η = 0,03 (en iyi ayar, 3 tur) | 0,355 |
  | η = 0,03 (24 tur) | 0,357 |
  | biyolojik gecikme 2 / 4 adım | +0,002 / −0,004 |
- **Karar:** `nhp.epochs: 12`, `decision.norm_rate: 0.0003`. η, K4 varsayılanı 0,01'de kalır (çok turda zaten en iyisi). Gecikme 0.
- **Not:** Ridge ile arada hâlâ ~0,14 fark var. NLMS, ilişkili özniteliklerde yavaş yakınsıyor; tur sayısı bunu kısmen kapatıyor.

### KR-017 — Değerlendirmede normalizasyon istatistikleri de donar
- **Bağlam:** Faz 2'de test sırasında ağırlıklar donuk ama standartlaştırma istatistikleri güncellenmeye devam ediyordu (etiketsiz uyum).
- **Karar:** `agent.freeze_norm_eval: true` — val/test'te hem ağırlıklar hem istatistikler donuk. Böylece "donuk okuma" tam anlamıyla donuktur. Çevrimiçi uyum Faz 6'da ayrıca açılır.

---

## Faz 4 — Duygu uzayı (2026-10-29)

### KR-019 — Duygu uzayının uygulama ayrıntıları (ARCHITECTURE.md §3.4)
- **Bağlam:** §3.4 yalnızca `z = tanh(W_z·r)`, üç baş ve "delta kuralı" diyor. q = −‖δ‖², u = ‖e‖² ve s'nin ölçekleri birbirinden çok farklı (u yüzlerce, s ±birkaç). Ham r ile delta kuralı Faz 2'deki gibi ıraksar.
- **Karar:**
  - r, karar ve beyincikle aynı nedensel standartlaştırmadan geçer.
  - Her hedef çevrimiçi standartlaştırılır; başlar standart hedefi tahmin eder.
  - Başlar ve W_z normalize LMS ile güncellenir. W_z'ye hata yalnızca W_h üzerinden gelir: `((W_hᵀ ε_h) ⊙ (1−z²))`.
  - `lr_z` ve `lr_head` config'ten gelir; η regülatörüne bağlı değildir (K4).
  - W_z kendi seed'li üreteciyle başlatılır. Böylece duygu uzayını açmak diğer blokların sonuçlarını bit düzeyinde değiştirmez (sızıntı testi).
- **Ek (isteğe bağlı, varsayılan kapalı):** `preact_l2` (z ön-aktivasyonuna L2 cezası) ve `head_weights` (başların W_z'ye dönen hatadaki ağırlığı). Sebep: ayar koşusunda z'nin %36–68'i ±1'e doymuştu (1 − z² ≈ 0 → W_z öğrenemiyor) ve Loco'da u başı öğrenmiyordu.
- **Sonuç:** Seçim KR-021'de.

### KR-021 — Duygu uzayı ayarı: `lr_z = 0,03` + ön-aktivasyon L2 `λ = 0,03`
- **Bağlam:** İlk ayarda (`lr_head` 0,1, 12 tur) `lr_z = 0,01` üç başı da öğretiyor ama AUC düşük (0,72 / 0,80); `lr_z = 0,1` Loco'da u başını bozuyor. Her ayarda z'nin %36–68'i doymuş (`1 − z² ≈ 0` → W_z'ye gradyan gitmiyor). Kullanıcı L2 cezası ve u ağırlığıyla bir doğrulama koşusu istedi; başarısız olursa `lr_z = 0,01`'e dönülecekti.
- **Doğrulama** (`scripts/tune_affect.py`, yalnızca val, seed 100, `indy_20170131_02` / `loco_20170215_02`):

  | `lr_z` | λ | u ağırlığı | AUC (Indy / Loco) | Doygun | Üç baş düşüyor |
  |---|---|---|---|---|---|
  | 0,01 | 0 | 1 | 0,72 / 0,80 | %53 / %58 | ✓ / ✓ |
  | 0,03 | 0 | 1 | 0,825 / 0,832 | %60 / %68 | ✓ / ✗ (u) |
  | 0,03 | 0 | 3 | 0,814 / 0,825 | %54 / %64 | ✓ / ✓ |
  | **0,03** | **0,03** | **1** | **0,807 / 0,814** | **%3 / %1** | **✓ / ✓** |
  | 0,03 | 0,03 | 3 | 0,799 / 0,799 | %1 / %2 | ✓ / ✓ |
  | 0,03 | 0,3 | 1 | 0,749 / 0,747 | %0 / %0 | ✓ / ✓ |
  | 0,1 | 0 | 1 | 0,833 / 0,819 | %36 / %62 | ✓ / ✗ (u) |
  | 0,1 | 0,03 | 1 | 0,739 / 0,747 | %2 / %1 | ✓ / ✓ |
  | 0,1 | 0,3 | 1 | 0,686 / 0,526 | %0 / %0 | ✓ / ✓ |
- **Karar:** `affect.lr_z: 0.03`, `affect.preact_l2: 0.03`, `head_weights: [1, 1, 1]`. Üç baş iki oturumda da öğreniyor, doygunluk ~%2, AUC 0,81 (`lr_z = 0,01` yedeğine göre +0,05). ARCHITECTURE.md §3.4 ve §11 güncellendi.
- **Açık:** Loco'da u başı zayıf kalıyor (MSE 0,81 → 0,80; ortalama tahmini ≈ 1). u hedefi, beyincik öğrendikçe kayıyor olabilir. u ağırlığı 3 bunu belirgin düzeltmedi. Faz 5'te belirsizlik regülatörü için not.

---

## Faz 5 — Regülatörler (2026-10-31)

### KR-023 — Regülatörlerin uygulama ayrıntıları (ARCHITECTURE.md §3.5)
- **Bağlam:** §3.5 formülü ve perturbasyonun üç adımını veriyor. Ama başlangıç değerleri, "öncekiyle karşılaştır"ın neyle yapılacağı ve batch'te η/β'nın nasıl kullanılacağı açık değil.
- **Karar** (`src/affect.py` `Regulators`, `src/agent.py` adım 2 ve 10):
  - `W_r = 0`, `b_r = logit(varsayılanın konumu)` → başlangıçta çıktı tam olarak varsayılanlar.
  - Perturbasyon dönüşümlü pencerelerle yapılır: M adım referans (mevcut W_r) → `W_r + N(0, σ²)` ile M adım deneme → deneme penceresinin ortalama q'su referanstan büyükse tutulur, değilse geri alınır. Referans her denemeden hemen önce yeniden ölçülür. Sebep: veri kayarken eski bir referansla karşılaştırmak, zorlaşan veride her denemeyi reddeder, kolaylaşan veride her denemeyi kabul eder.
  - Yalnızca `W_r` perturbe edilir (§3.5'teki gibi), `b_r` edilmez. Gürültü kendi seed'li üretecinden gelir (`perturbation.seed_offset`).
  - g ve τ örnek başınadır (`[B]`). η ve β batch ortalamasıdır, çünkü güncellemeler zaten batch üzerinden ortalanıyor.
  - Konfigürasyon C = B + duygu uzayı + regülatörler. `regulators.enabled: false` iken C, B+Z ile birebir aynıdır (K5, test edildi).
  - Değerlendirmeye geçerken (`set_eval`) yarım kalan deneme geri alınır, regülatörler donar. Ancak z'yi okumaya devam ederler.
  - Elle eşleme (`mode: hand`, PHASES.md ara adımı): η satırı `+c·w_u`, τ satırı `−c·w_u`. Burada `w_u`, duygu uzayının u başının z ağırlıklarıdır. Yani "belirsizlik yüksekse η artar, τ kısalır". g ve β varsayılanda kalır.
  - `BatchedAgent` regülatörleri desteklemez. C'de r öğrenmeye bağlıdır, önceden üretilemez; her ajan kendi rezervuar kopyasıyla adım adım akar.
- **Durum:** Uygulandı. Testler: `tests/test_regulators.py` (12), `tests/test_agent.py` (Faz 5 bölümü), `tests/test_invariants.py` (K4, K5). ARCHITECTURE.md §3.5'e işlenmesi kullanıcı onayı bekliyor.

### KR-024 — İlk deneme koşusu: mekanizma çalışıyor, iki sorun var (açık)
- **Koşu:** `experiments/regulator_trial.py`, `indy_20170131_02` (20 000 adıma kısaltılmış), ayar seed'i 100, 1 tur, yalnızca val. Log: `runs/20261031-200842_nhp_motor_regtrial_seed100`.

  | Konfigürasyon | R² (val) | τ aralığı (ms) | η aralığı | g aralığı | Sınırda | Deneme / kabul |
  |---|---|---|---|---|---|---|
  | B+Z | 0,214 | 100 (sabit) | 0,01 (sabit) | 1 (sabit) | — | — |
  | C:hand (c = 1) | 0,166 | 35–452 | 0,0028–0,031 | 1 (sabit) | %0 | — |
  | C:perturb (σ = 0,01, M = 500) | 0,216 | 92–108 | 0,0095–0,0106 | 0,97–1,04 | %0 | 15 / 9 |
- **Sorun 1 — perturbasyon çok küçük adım atıyor:** Varsayılan σ = 0,01 ile değerler varsayılanın ±%5'inde kalıyor. Kabul oranı %60, yani rastgeleye yakın. 500 adımlık q ortalamasındaki veri gürültüsü, perturbasyonun etkisinden büyük olabilir. Çıkış kriteri 1 ("anlamlı biçimde değişiyor") bu ayarla sağlanmıyor.
- **Sorun 2 — değerler adım adım titriyor:** Hem elle eşlemede hem perturbasyonda g/τ/η her adımda büyük sıçrıyor, çünkü z(t) anlık bir durumdur. Elle eşlemede τ'nun hızlı değişmesi okumanın gördüğü r dağılımını sürekli kaydırıyor. R²'deki düşüş (0,214 → 0,166) muhtemelen bundan.
- **Sonraki adım (karar bekliyor):** (a) val/ayar seed'inde σ ∈ {0,01; 0,1; 0,3} × M ∈ {500; 2000} ızgarası; (b) regülatör girdisinin yavaşlatılması (ör. z'nin EMA'sı). (b) §3.5'i değiştirir, önce teşhis tablosu ve kullanıcı onayı gerekir.

### KR-025 — Perturbasyon ızgarası (σ × M): öneri σ = 0,1, M = 500 (onay bekliyor)
- **Koşu:** `experiments/regulator_trial.py`, `indy_20170131_02` (20 000 adım), ayar seed'i 100, **3 tur**, yalnızca val. 7 paralel süreç, her biri ~17–18 dk. Loglar: `runs/20261031-203910_grid_*`.

  | σ | M | R² (val) | g aralığı | τ aralığı (ms) | η aralığı | Sınırda (en kötü) | Deneme / kabul |
  |---|---|---|---|---|---|---|---|
  | — (B+Z) | — | 0,322 | 1 | 100 | 0,01 | — | — |
  | 0,01 | 500 | 0,325 | 0,93–1,07 | 90–115 | 0,0086–0,011 | %0 | 47 / 28 |
  | 0,01 | 2000 | 0,321 | 0,98–1,02 | 93–107 | 0,0094–0,011 | %0 | 11 / 5 |
  | **0,1** | **500** | **0,330** | **0,62–1,65** | **39–412** | **0,0016–0,038** | **%0** | **47 / 26** |
  | 0,1 | 2000 | 0,305 | 0,87–1,21 | 54–209 | 0,0051–0,018 | %0 | 11 / 5 |
  | 0,3 | 500 | 0,212 | 0,50–2,00 | 21–1753 | 0,0001–0,099 | %7 (g, η) | 47 / 29 |
  | 0,3 | 2000 | 0,273 | 0,68–1,60 | 28–764 | 0,0014–0,046 | %0 | 11 / 5 |
- **Okuma:**
  - σ = 0,01 her M'de değerleri varsayılanın ±%15'inde tutuyor → çıkış kriteri 1 sağlanmıyor.
  - σ = 0,3 aşırı: M = 500'de g ve η zamanın ~%7'sinde sınırda, R² 0,11 düşüyor.
  - σ = 0,1, M = 500 iki kriteri de karşılıyor: değerler geniş aralıkta oynuyor, sınıra yapışmıyor, R² B+Z'den kötü değil (+0,008).
  - **Dikkat:** Tek seed ve tek kısaltılmış oturum; ±0,01'lik R² farkları büyük olasılıkla gürültü düzeyinde. Kabul oranı her ayarda %45–60, yani perturbasyonun q üzerindeki etkisi pencere gürültüsünden pek ayrışmıyor. "Regülatörler iyileştiriyor" iddiası buradan çıkmaz. Yalnızca "zarar vermeden anlamlı değişiyor" denebilir.
  - M = 2000'de 3 turda yalnızca 11 deneme var; bu kısa oturumda adil bir karşılaştırma değil.
- **Öneri:** `regulators.perturbation.noise_std: 0.1`, `M: 500`. Doğrulama için ikinci bir oturumda (ör. `loco_20170215_02`, KR-021'deki gibi) aynı karşılaştırma.
- **Durum:** Config henüz değişmedi, kullanıcı onayı bekliyor. Adım adım titreme sorunu (KR-024, sorun 2) açık.

### KR-026 — E/M/R duygu dinamiği; regülatörler z yerine E'yi okur (ARCHITECTURE.md §3.5)
- **Bağlam:** KR-024'teki titreme sorunu: regülatörler anlık z'yi okuyor, g/τ/η her 20 ms'de sıçrıyor. Kullanıcı seyrek güncelleme, basit EMA ve hız sınırı yerine literatüre dayanan bir dinamik istedi: DynAffect (homeostatik geri çekilme), WASABI (duygu–duygudurum çift zaman ölçeği), CoMERG/Gross (karşıt süreç). Formüller ve varsayılan değerler kullanıcıdan geldi.
- **Karar:**
  - `src/affect.py` `AffectDynamics`: E (fazik duygu), M (tonik duygudurum), R (karşıt süreç). Formüller §3.5'te. Config `affect.dynamics` altında.
  - Ajan adım 9'dan sonra `E = dynamics(z)` hesaplar; regülatörler E_{t−1}'i okur. `dynamics.enabled: false` iken z okunur (eski davranış).
  - **Girdi merkezleme (kullanıcı onayıyla eklendi):** `z_in = z − μ_z`, `center_rate = 0,001` (~20 s).
  - İsim ayrımı: kullanıcının beta/theta/M adları projede başka anlamlarda kullanıldığından config'te `mood_rate`, `threshold` adları kullanıldı. Perturbasyon penceresi M, W_r'nin öğrenme protokolü olarak kalıyor; regülatör çıktıları her adım güncelleniyor.
- **Çevrimdışı tekrar** (`experiments/affect_dynamics_replay.py`): Faz 4 tam koşusunun 30 z izi (son train turu, döngü açık). Log: `runs/20261101-161333_affect_dynamics_replay_seeds0-1-2-3-4`.

  | Oturum | \|ΔE\|/\|Δz\| | Doygun (merkezsiz) | Doygun (merkezli) | En kötü boyut (merkezli) | R aktif |
  |---|---|---|---|---|---|
  | indy_20170131_02 | 0,21 | %73 | %9 | %23 | %81 |
  | indy_20160630_01 | 0,24 | %51 | %11 | %28 | %83 |
  | indy_20160622_01 | 0,25 | %68 | %4 | %12 | %87 |
  | loco_20170301_05 | 0,20 | %71 | %5 | %10 | %93 |
  | loco_20170215_02 | 0,20 | %69 | %2 | %4 | %95 |
  | loco_20170210_03 | 0,22 | %80 | %6 | %14 | %87 |

- **Okuma:**
  - Titreme her oturumda ~4–5 kat azalıyor.
  - Merkezleme şart: merkezlemesiz E zamanın %51–80'inde doygun.
  - Merkezlemeyle de ortalaması çok kayık boyutta (ör. Indy'de ortalama −0,76) E zamanın ~%23'ünde −1 civarında. Sebep `(1−|E|)` çarpanının asimetrisi: z çoğunlukla hafif negatif, arada büyük pozitif sıçramalar var; sıçramalar geldiğinde E zaten −1'e yakın ve etkisi kısılıyor.
  - **R zamanın %81–95'inde devrede.** θ_R = 0,15, E'nin yayılımına (std ~0,4) göre küçük. "Olay güdümlü" olması beklenen regülatör neredeyse sürekli çalışıyor. θ_R ayarı açık soru.
- **Durum:** Uygulandı, testler geçiyor (`tests/test_affect_dynamics.py`, ajan testleri). Kapalı döngü sonucu KR-027'de.

### KR-027 — Kapalı döngü E/M/R denemesi: C her iki sürümde de bir oturumda kötüleşiyor (açık)
- **Koşu:** `experiments/regulator_trial.py`, iki oturum (20 000 adım), ayar seed'i 100, 3 tur, yalnızca val, σ = 0,1, M = 500. 6 paralel süreç, ~16 dk. Loglar: `runs/20261101-161716_emr_*`.

  | Oturum | B+Z | C:perturb (z) | C:perturb+EMR (E) | E doygun | \|ΔE\| |
  |---|---|---|---|---|---|
  | indy_20170131_02 | 0,322 | **0,330** | 0,219 | %2,2 | 0,065 |
  | loco_20170215_02 | 0,139 | 0,035 | **0,123** | %4,3 | 0,060 |

  Regülatör aralıkları (EMR): g 0,62–1,57, τ 46–257 ms, η 0,0024–0,033. Sınırda %0.
- **Okuma:**
  - KR-025'teki σ = 0,1 seçimi ikinci oturumda **doğrulanmadı**: Loco'da C:perturb, B+Z'den 0,10 kötü.
  - E/M/R, Loco'daki kaybı büyük ölçüde kapatıyor (−0,016), ama Indy'de 0,10 kaybettiriyor. İki sürüm de çıkış kriteri 2'yi ("C, A ve B'den kötü değil") en az bir oturumda sağlamıyor.
  - Kabul oranı her yerde %53–62, yani rastgeleye yakın. Perturbasyon, W_r'yi yönlü öğrenmekten çok rastgele yürütüyor. Sonuç, yürüyüşün nereye vardığına bağlı. Tek seed'le bu, gürültüden ayırt edilemez.
  - Grafikte E'yi okuyan regülatörler ham z'ye göre daha sakin, ama hâlâ onlarca adımlık salınımlar var (E'nin kendi salınımı, KR-026 grafiği).
- **Sonuç:** Faz 5 tam koşusu (plan basamak 6) bu haliyle başlatılmamalı. Önce farkların seed gürültüsü mü yoksa sistematik mi olduğu ölçülmeli.
- **Seçenekler (karar bekliyor):**
  - (a) Aynı denemeyi 3 seed'le tekrarlamak (~25–30 dk, 16 çekirdek): farklar gürültü mü?
  - (b) Perturbasyon sinyalinin gürültüsünü azaltmak: deneme penceresinin q'su, aynı veriyi gören regülatörsüz bir gölge ajanın q'suna göre karşılaştırılır (eşli karşılaştırma). §3.5 değişikliği, onay gerekir.
  - (c) E/M/R ayarları (θ_R, α_up): R zamanın %81–95'inde devrede (KR-026).

### KR-028 — 3 ayar seed'i: z okuyan C Loco'da sistematik kötü, E/M/R zararı azaltıyor ama iyileştirmiyor
- **Koşu:** KR-027 ile aynı protokol, ayar seed'leri 100, 101, 102 (rapor seed'leri 0–4 değil). 12 ek süreç, ~25 dk. Loglar: `runs/20261101-*_emr_*_s101|s102_regtrial_seed10x`.

  R² (val), seed 100 / 101 / 102:

  | Oturum | B+Z | C:perturb (z) | C:perturb+EMR (E) |
  |---|---|---|---|
  | indy_20170131_02 | 0,322 / 0,305 / 0,277 | 0,330 / 0,309 / 0,266 | 0,219 / 0,294 / 0,294 |
  | loco_20170215_02 | 0,139 / −0,028 / 0,101 | 0,035 / −0,085 / 0,029 | 0,123 / −0,088 / 0,104 |

  Eşli fark, C − B+Z (aynı seed), ortalama ± std:

  | Oturum | C:perturb (z) | C:perturb+EMR (E) |
  |---|---|---|
  | indy_20170131_02 | +0,000 ± 0,008 (2 +, 1 −) | −0,032 ± 0,052 (1 +, 2 −; seed 100 −0,10) |
  | loco_20170215_02 | **−0,078 ± 0,020 (3/3 −)** | −0,024 ± 0,026 (1 +, 2 −) |

- **Okuma:**
  - z okuyan C, Loco'da üç seed'in üçünde B+Z'den 0,06–0,10 kötü. Bu gürültü değil, sistematik.
  - E/M/R bu zararı ~üçte birine indiriyor, ama hiçbir oturumda iyileştirme yok. Indy'deki ortalama tek bir kötü seed'den geliyor.
  - Muhtemel mekanizma: kabul oranı ~%50, yani perturbasyon W_r'yi rastgele yürütüyor. Okuma blokları (`norm_rate`, epochs) varsayılan τ = 100 ms, g = 1'de ayarlandı. Rastgele yürüyüş sistemi bu ayarlanmış çalışma noktasından uzaklaştırıyor ve ortalamada bedel ödetiyor. Loco'nun daha hassas olması bununla uyumlu.
  - Kısaltılmış Loco val'i çok gürültülü (B+Z seed'ler arası −0,03 ile 0,14). Mutlak sayılar değil, yalnızca eşli farklar anlamlı.
  - E doygunluğu bazı seed'lerde %17–18'e çıkıyor (seed 100'de %2–4).
- **Sonuç:** Faz 5 çıkış kriteri 2 ("C, A ve B'den kötü değil") hiçbir sürümde güvenle sağlanmıyor. Tam koşu bekletiliyor. Sorun dinamikten çok W_r'nin öğrenme sinyalinde: perturbasyon kararları gürültüye dayanıyor.
- **Önerilen sonraki adım:** Eşli perturbasyon karşılaştırması. Deneme ve referans pencerelerinin q'su, aynı veriyi aynı anda gören regülatörsüz bir gölge ajanın (B+Z) q'suyla farklanır: `Δq = q_C − q_gölge`. Böylece "bu pencere zaten zordu" etkisi çıkarılır. §3.5 değişikliği, kullanıcı onayı gerekir. Maliyet: C başına bir ek okuma akışı (~%40–60 daha yavaş).

### KR-029 — Eşli perturbasyon zararı azaltmadı; asıl sorun train → val rejim kayması (→ KR-030)
- **Koşu:** KR-028 ile aynı protokol, `perturbation.paired: true` (gölge A ajanı, ARCHITECTURE.md §3.5). Ayar seed'leri 100–102, 12 süreç. Loglar: `runs/20261101-18*_paired_*`. B+Z sonuçları KR-028'den (gölge yalnızca C'de var).

  C − B+Z eşli fark (seed 100 / 101 / 102):

  | Oturum | C:perturb (z), eşli | C:perturb+EMR (E), eşli | Kabul oranı |
  |---|---|---|---|
  | indy_20170131_02 | +0,009 / −0,021 / −0,069 | −0,041 / +0,005 / −0,063 | %36–49 |
  | loco_20170215_02 | −0,38 / **−4,68** / −0,13 | **−0,90** / +0,15 / −0,00 | %36–64 |

- **Okuma:**
  - Eşli karşılaştırma kabul oranını Indy'de %50'nin altına (%36–49) indirdi, yani kararlar artık tamamen rastgele değil. Ama sonuçlar iyileşmedi, Loco'da felaket koşular var.
  - **Mekanizma (izlerden doğrulandı):** Kötü koşularda regülatörler val'de train'de nadiren görülen bir rejime geçiyor:

    | Koşu | τ medyanı (train → val) | ΔR² |
    |---|---|---|
    | Loco perturb s101 | 74 → 314 ms | −4,68 |
    | Loco perturb s100 | 121 → 291 ms | −0,38 |
    | Loco EMR s100 | 130 → 347 ms | −0,90 |
    | Loco perturb s102 | 150 → 134 ms | −0,13 |
    | Loco EMR s101 | 152 → 63 ms | +0,15 |

  - Val'de karar bloğu ve normalizasyonu donuk (KR-017). Yeni veri z'yi kaydırıyor, z τ'yu kaydırıyor, τ da rezervuar çıktısını donuk okumanın hiç görmediği bir dağılıma taşıyor. **Regülatörler verideki kaymayı temsil kaymasına çevirip büyütüyor.** Araştırma sorusunun tersi yönde, önemli bir bulgu.
  - Uzun τ'ya kayma özellikle yıkıcı. Kısa τ'ya kayma bir koşuda zararsız, hatta yararlıydı.
- **Sonuç:** Faz 5 çıkış kriteri 2 sağlanmıyor. Sorun perturbasyon sinyalinin gürültüsünden çok, kapalı döngünün donuk okumayla birleşince ürettiği rejim kayması.
- **Seçenekler (karar bekliyor):**
  - (a) Val'de normalizasyonu donmuş tutmamak (`agent.freeze_norm_eval: false`): etiketsiz, nedensel istatistik takibi, ağırlıklar yine donuk. Rejim kaymasını doğrudan hedefler. KR-017 kararını C için gözden geçirir; adil olması için B+Z de aynı ayarla yeniden koşulur.
  - (b) Regülatör duyarlılığını sınırlamak: W_r'ye L2 / norm sınırı. Kaymayı büyütme kapasitesini azaltır ama regülatörü de zayıflatır.
  - (c) Faz 5'in "donuk değerlendirme" protokolünü bırakıp Faz 6'daki gibi val'de de öğrenmeyi açık tutmak. Regülatörün amacına (çevrimiçi uyum) en uygunu, ama Faz 5 çıkış kriterinin anlamını değiştirir.

### KR-030 — Nedensel intrinsik homeostatik ölçekleme + asimetrik τ: felaket kaymalar kalktı, C hâlâ B+Z'den iyi değil
- **Bağlam:** KR-029'daki temsil kayması. Kullanıcı seçimi: (a) uygulanacak, ama Faz 5'in donuk ağırlık protokolü korunacak. (b) gibi W_r köreltilmeyecek, (c)'ye (Faz 6) de geçilmeyecek. Ek olarak uzun τ asimetrik sınırlanacak ve τ'ya bağlı ölçek kayması dengelenecek.
- **Teşhis ölçümü:** Ayar seed'i 100, train'in ilk 3000 adımı, sabit τ. Değerler τ = 100'ün istatistikleriyle standartlaştırıldı.

  | τ (ms) | θ(τ) | \|V\| ort. | V std | v ortalama kayması (σ) | f'nin standart sapması (σ birimi) |
  |---|---|---|---|---|---|
  | 30 | 14,6 | 6,6 | 7,1 | 0,84 | 6,4 |
  | 100 | 18,2 | 17,5 | 14,3 | 0 | 0,7 |
  | 300 | 18,9 | 44,9 | 26,0 | 1,96 | 71 |
  | 500 | 19,0 | 71,1 | 34,4 | 3,80 | 87 |

  - Tablo Indy'ye ait. Loco'da tablo aynı, f sapması τ = 500'de 165σ.
  - θ(τ) neredeyse sabit, bu yüzden V/θ ölçeği düzeltmez.
  - Asıl yıkım f'de. τ = 100'de hiç ateşlemeyen nöronların varyansı ≈ 0. Uzun τ'da ateşlemeye başlayınca donuk normda onlarca σ'lık değerler üretiyorlar. KR-029'daki −4,68'in mekanizması bu.
- **Karar (ARCHITECTURE.md §3.2, §3.5, §8, §11):**
  1. **Sinaptik ağırlıklardan bağımsız nedensel intrinsik homeostatik ölçekleme** (`agent.freeze_norm_eval: false`, artık varsayılan):
     - Değerlendirmede tüm ağırlıklar donuk kalır: karar `W_a`, beyincik `W_c`, duygu `W_z`/`W_h` ve `W_r`. Hedef istatistikleri (q, u, s) de donuktur.
     - Yalnızca okuma bloklarının girdi standartlaştırıcıları güncellenir: karar, beyincik ve duygu uzayının r normu.
     - Güncelleme etiketsiz ve nedenseldir. μ_t ve σ²_t her adımda yalnızca r_1..r_t ile hesaplanır (üstel ortalama, ρ_n = 0,01). Batch istatistiği ve gelecek bilgisi kullanılmaz.
     - Literatür çerçevesi: Turrigiano (2008) homeostatik sinaptik ölçekleme (nöron, girdi dağılımını hedef aktivite aralığına çarpımsal olarak ölçekler) ve Carandini & Heeger (2012) kanonik bölücü normalizasyon. İkisi de öğrenilmiş ağırlık yapısını değiştirmeden girdi ölçeğini yeniden ayarlar.
     - Göz bebeği refleksi gibi etiketsiz duyusal adaptasyona benzer: ne söylendiğini değil, sinyalin ölçeğini ayarlar ve görev etiketine erişmez. Bu yüzden Faz 5'in "donuk ağırlık, etiketsiz değerlendirme" protokolüyle uyumludur. Regülatörün τ modülasyonu karar katmanını doygunluğa sokmaz.
     - Nedensellik `test_eval_norm_is_causal` ile doğrulandı: gelecekteki x değişse de geçmişteki ŷ'ler birebir aynı kalıyor. Ağırlıkların dondurulduğu `test_eval_norm_weights_frozen` ile doğrulandı.
  2. **Asimetrik τ eşlemesi** (`regulators.tau_ceiling: 1.2`):
     - a = (W_r·E)_τ.
     - Aşağı yön: log τ = log τ_0 + log(τ_0/τ_alt)·tanh(a). τ, 20 ms'lik alt sınıra kadar inebilir.
     - Yukarı yön: log τ = log τ_0 + log 1,2·tanh(a). Tavan 120 ms.
     - W_r'ye ceza ya da norm sınırı eklenmedi. g, η, β eşlemesi değişmedi. K4 aralığının içinde kalır.
     - Yu & Dayan (2005) esinli yorum: beklenmeyen belirsizlikte (dağılım kayması) eski bilgiyi hızlı unutmak (kısa τ) doğru yöndür, belleği uzatmak yanlış yöndür. KR-029'da da uzun τ'ya kayma yıkıcıydı (−4,68), kısa τ'ya kayma zararsızdı (+0,15).
     - Yukarıdaki tablodaki τ ↔ ölçek bağı da uzun τ'nun temsil ölçeğini şişirdiğini gösteriyor.
  3. **Varyans koruyucu kazanç** (`reservoir.v_gain_exp: 0.5`):
     - Okuma vektöründe v = (τ_ref/τ)^0,5 · V.
     - Yalnızca okumaya uygulanır: dinamik, spike'lar, θ(τ) ve K7 değişmez. Girdi terimini ölçeklemek V'yi ve kalibre θ'yı birlikte ölçeklerdi, spike'lar yine aynı kalırdı. Okuma açısından iki yol eşdeğerdir.
     - τ = 100'de κ = 1. Sabit τ'lu A/B/B+Z'nin r'si birebir aynı kalır.
     - p, ayar seed'inin train verisinde seçildi. p = 0,5 iken V std oranı τ ∈ [30, 500] aralığında 0,86–1,06'da kalıyor. p = 1 (tam (1−ᾱ) telafisi) ortalamayı korur ama varyansı 0,38'e indirir.
- **Testler:** 7 yeni test eklendi (asimetrik τ ×3, κ(τ) ×1, nedensel norm ×3). Toplam 121/121 geçiyor.
- **Koşu:** KR-029 ile aynı protokol: Indy + Loco, ayar seed'leri 100–102, 20 bin adım, 3 tur, σ = 0,1, M = 500, eşli perturbasyon, val'de donuk ağırlık. **B+Z de aynı nedensel normla yeniden koşuldu.** Loglar: `runs/20261102-0*_nhp_motor_regtrial_seed10*`.

  R² (val):

  | Oturum | Seed | B+Z | C:perturb (z) | C:perturb+EMR (E) |
  |---|---|---|---|---|
  | indy_20170131_02 | 100 | 0,325 | 0,325 | 0,334 |
  | | 101 | 0,306 | 0,314 | 0,322 |
  | | 102 | 0,281 | 0,272 | 0,266 |
  | loco_20170215_02 | 100 | 0,191 | 0,135 | 0,154 |
  | | 101 | 0,141 | 0,128 | 0,152 |
  | | 102 | 0,177 | 0,099 | 0,166 |

  C − B+Z eşli fark. KR-029 satırında seed başına değerler (donuk norm, simetrik τ), KR-030 satırında ortalama ± std (3 seed):

  | | Indy, z | Indy, E | Loco, z | Loco, E |
  |---|---|---|---|---|
  | KR-029 | +0,009 / −0,021 / −0,069 | −0,041 / +0,005 / −0,063 | −0,38 / −4,68 / −0,13 | −0,90 / +0,15 / −0,00 |
  | **KR-030** | −0,001 ± 0,007 | **+0,004 ± 0,013** | −0,049 ± 0,027 (3/3 kötü) | **−0,012 ± 0,020** |

  - τ medyanı (train → val): en kötü durum 74 → 314 ms idi. Şimdi val'de τ en çok 118 ms.
  - Val medyanları 47–107 ms arasında; sistem kısa τ tarafını kullanıyor (ör. Loco E s100: 100 → 60 ms).
  - Kabul oranı %34–53.
- **Okuma:**
  - Felaket koşular kalktı: en kötü fark −4,68'den −0,078'e indi. Temsil kayması kapandı.
  - Nedensel norm B+Z'yi de iyileştirdi (seed 100: Loco 0,139 → 0,191, Indy 0,322 → 0,325). Yani karşılaştırma çıtası da yükseldi.
  - E okuyan C (E/M/R), iki oturumda da B+Z'den ayırt edilemiyor: Indy +0,004 ± 0,013, Loco −0,012 ± 0,020.
  - z okuyan C, Loco'da hâlâ 3 seed'in 3'ünde kötü (−0,049). Bu kurulumda E/M/R yumuşatması gerekli görünüyor.
  - Faz 5 çıkış kriteri 2 ("C, A ve B'den kötü değil") val'de E sürümü için sağlanıyor görünüyor, z sürümü için sağlanmıyor. Hiçbir sürümde üstünlük yok.
- **Uyarılar:**
  - Üç değişiklik birlikte uygulandı ve katkıları ayrıştırılmadı. Gerekirse tek tek kapatarak ablation yapılabilir: `tau_ceiling: null`, `v_gain_exp: 0`.
  - Tavan (1,2) ve p (0,5), KR-029'daki val bulgusuna bakılarak seçildi. Test bölmesine bakılmadı. Rapor seed'lerinde (0–4) ve test bölmesinde doğrulanmadan sonuç iddia edilmez.
  - K7: tüm konfigürasyonlarda ateşleme oranı 0,011–0,020, yani ρ/2 = 0,025'in altında. Bu KR-014'teki bilinen ihlal; B+Z'de de aynı.
  - 4 EMR koşusu gece uykusu yüzünden duvar saatinde ~9 saat sürdü. Sonuçlar bundan etkilenmedi.
- **Faz 5 kapanışı (2026-11-02, kullanıcı kararı):**
  - **Çözülen:** τ modülasyonunun yarattığı temsil patlaması kapandı. Mekanizma: nedensel normalizasyon (Turrigiano 2008, Carandini & Heeger 2012) ve κ(τ) = (100/τ)^0,5 varyans dengelemesi. En kötü C − B+Z farkı −4,68'den −0,078'e indi. 3 ayar seed'inde E okuyan C − B+Z: Indy +0,004 ± 0,013, Loco −0,012 ± 0,020. z okuyan C: Indy −0,001 ± 0,007, Loco −0,049 ± 0,027.
  - **Çözülmeyen:** C, B+Z'den iyi değil. Protokol, val'de tüm okuma ağırlıklarını (W_a) donuk tutuyor.
  - **Hipotez (test edilmedi):** τ değişimi rezervuarın zamansal temsilini kaydırıyor (gecikme/faz dönmesi). Donuk okuma hiperdüzlemi bu kaymayı izleyemiyor. Bu durumda τ regülasyonu ancak okuma da çevrimiçi uyum sağlarsa avantaja dönüşebilir.
  - Bu hipotez Faz 5 verisiyle kanıtlanmış değil, yalnızca sonucun olası açıklaması. Faz 6'da (KR-031) donuk / sabit η / η_t okuma karşılaştırmasıyla sınanacak.
  - **Açık:** `experiments/faz5_full.py` (rapor seed'leri 0–4, test bölmesi) yazıldı ve smoke koşusu geçti, ama tam koşu yapılmadı. Faz 5 sonuçları ayar seed'leri ve val ile sınırlı.

---

## Faz 6 — Çevrimiçi okuma adaptasyonu (2026-11-02)

### KR-031 — Hızlı-yavaş okuma + prequential NLMS + η_t kapısı: uyum her konfigürasyona yardım ediyor; eşlenmiş η'da η_t ve C'nin katkısı yok
- **Bağlam:** KR-030 sonrası hipotez: donuk okuma, τ modülasyonunun yarattığı temsil kaymasını izleyemiyor. Kullanıcı spesifikasyonu (ADIM 1–4) uygulandı (ARCHITECTURE.md §3.2, §3.6, §8, §11):
  - W = W_base + ΔW: W_base train sonunda donar, ΔW_0 = 0.
  - Prequential akış: ŷ_t skorlanır, sonra e_t ile ΔW güncellenir.
  - Güncelleme: elastik çapalı NLMS. ΔW ← (1 − λ_pull)·ΔW + η_t·e·φ̃ᵀ/(‖φ̃‖² + ε).
  - Norm sınırı: ‖ΔW‖_F ≤ ρ‖W_base‖_F.
  - Üç faktörlü kapı: η_t = η_base + η_mod·min(1, |log(τ_t/τ_0)|/log 2).
  - Opsiyonel çapa alt-popülasyonu: %20 nöron τ = 100'de sabit.
- **Değerler** (önceden seçildi, val'de ayarlanmadı): η_base = 1e-3 (train η'sının 1/10'u), η_mod = 9e-3, λ_pull = 1e-3 (yarı ömür ~700 adım), ρ = 0,25, d = 1.
- **Testler** (`tests/test_faz6.py`, 14 test; toplam 139/139):
  - Sızıntı yok: y_t değişince ŷ_t ve ŷ_{t+d−1} birebir aynı, ilk değişen ŷ_{t+d} (d = 1, 2).
  - Aşırı girdi (1e6) ve hata (1e8) altında ‖ΔW‖ hiçbir adımda sınırı aşmıyor. Girdi kesilince ΔW → 0 ve W_base hiç değişmiyor.
  - η = 0 (fixed ve modulated): B+Z ve C'de tahminler, τ izi ve spike sayıları Faz 5 ile bit düzeyinde aynı.
  - Ek testler: ΔW'nin τ izini değiştirmediği, kapı değerleri ve çapa maskesinin K1 dizilimini bozmadığı.
- **Koşu:** `experiments/faz6_trial.py`, `runs/20261102-112732_nhp_motor_faz6_seeds100-101-102`.
  - KR-029/030 protokolü: 20 bin adım, 3 tur train, val. Test bölmesine bakılmadı.
  - Her (oturum, seed) için B+Z, C ve C+çapa bir kez eğitildi. Val başında varyantlara kopyalandı. Bu geçerli, çünkü val'de ΔW τ izini değiştirmiyor (testli).
  - Kontrol: donuk varyantlar KR-030 değerlerini tekrar üretiyor (B+Z 0,325 / 0,306 / 0,281; C Loco 0,154 / 0,152 / 0,166).

  R² (val), ortalama ± std (3 seed):

  | Oturum | B+Z F5 donuk | B+Z F6 sabit η | C F5 donuk | C F6 sabit η | C F6 η_t | C+çapa F6 η_t |
  |---|---|---|---|---|---|---|
  | indy_20170131_02 | 0,304 ± 0,018 | 0,308 ± 0,015 | 0,307 ± 0,030 | 0,313 ± 0,026 | 0,317 ± 0,026 | 0,318 ± 0,024 |
  | loco_20170215_02 | 0,169 ± 0,021 | 0,192 ± 0,014 | 0,157 ± 0,006 | 0,172 ± 0,010 | 0,189 ± 0,013 | 0,206 ± 0,007 |

  Eşli farklar (kötü seed / 3):

  | Karşılaştırma | Indy | Loco |
  |---|---|---|
  | B+Z: sabit η − donuk | +0,004 ± 0,003 (0) | +0,023 ± 0,007 (0) |
  | C: sabit η − donuk | +0,005 ± 0,004 (0) | +0,015 ± 0,004 (0) |
  | C η_t − C sabit η | +0,005 ± 0,001 (0) | +0,017 ± 0,005 (0) |
  | C+çapa η_t − C η_t | +0,001 ± 0,004 (1) | +0,016 ± 0,013 (0) |
  | **C η_t − B+Z F5 donuk** (istenen ana karşılaştırma) | +0,014 ± 0,009 (0) | +0,020 ± 0,016 (1) |
  | **C sabit η − B+Z sabit η** (aynı η) | +0,005 ± 0,013 (1) | −0,020 ± 0,014 (3) |
  | **C η_t − B+Z sabit η** | +0,010 ± 0,012 (1) | −0,003 ± 0,012 (1) |
  | **C+çapa η_t − B+Z sabit η** | +0,011 ± 0,010 (1) | +0,013 ± 0,019 (1) |

- **Adaptasyon istatistikleri:**
  - η̄: sabit 1e-3; η_t 3,5e-3 (Indy) ve 4,0e-3 (Loco).
  - ‖ΔW‖/‖W_base‖ son değeri 0,004–0,022. ρ = 0,25 sınırına hiç dayanmadı (%0); fiilen λ_pull sınırlıyor.
  - Val τ: C'de medyan 85–90 ms, aralık 41–112. Çapa ile Indy'de aralık daralıyor (61–109).
  - K7: oran 0,009–0,020, tümü ✗ (KR-014'teki bilinen ihlal, değişmedi).
- **Okuma:**
  1. **Okuma uyumu her konfigürasyonda yardım ediyor:** 12/12 eşli karşılaştırmada pozitif. ΔW, W_base'in yalnızca %0,4–2'si kadar.
  2. **KR-030 hipotezi, "C özellikle okuma uyumuna muhtaç", desteklenmiyor:** Aynı sabit η'da uyum B+Z'ye C'den fazla yardım ediyor (Loco +0,023 vs +0,015). C sabit η, Loco'da B+Z sabit η'dan 3/3 seed kötü (−0,020).
  3. **η_t, sabit η'dan 6/6 seed iyi.** Ancak η_t'nin ortalaması sabit η'nın ~3,5–4 katı. Kazanç kapının zamanlamasından değil, yalnızca daha büyük η'dan geliyor olabilir. Eşlenmiş η kontrolü (sabit η ≈ 4e-3) yapılmadı. Bu yapılmadan "nöromodüle plastisite" etkisi iddia edilemez.
  4. **İstenen ana karşılaştırma pozitif ama adil değil:** C η_t, donuk B+Z'den Indy +0,014, Loco +0,020. Ancak uyum B+Z'ye de açıldığında fark Indy +0,010 ± 0,012, Loco −0,003 ± 0,012 oluyor. n = 3'te gürültüden ayırt edilemez.
  5. **Çapa umut verici:** Loco'da 3/3 seed iyileştirdi (+0,016), B+Z sabit η'ya karşı +0,013 ± 0,019. Tek oturum, n = 3; ön bulgu.
- **Uyarılar:**
  - Yalnızca ayar seed'leri (100–102), val ve iki kısaltılmış oturum var. Rapor seed'leri ve test bölmesi yok.
  - PHASES.md'deki asıl Faz 6 sorusu (oturumlar arası kayma, Wilcoxon) henüz koşulmadı. Bu adım 6a (oturum içi).
  - Koşu duvar saatinde ~9 saat sürdü, beklenen ~1 saatti (büyük olasılıkla uyku/pil). Sonuçlar etkilenmez.
- **Sıradaki öneri:** Eşlenmiş η kontrolü: B+Z ve C için sabit η = 4e-3. Ayrıca B+Z için de η_t'ye eşdeğer bir zaman profili denenebilir.
- **Ek — eşlenmiş η kontrolü (2026-11-03):** `runs/20261103-104631_nhp_motor_etamatch_faz6_seeds100-101-102`.
  - B+Z ve C için sabit η = 4e-3 (C η_t'nin η̄'sı: Indy 3,5e-3, Loco 4,0e-3). Eski varyantlar önceki koşuyu birebir tekrar etti.
  - R² (val), ortalama ± std:

    | | B+Z donuk | B+Z sabit 1e-3 | B+Z eşlenmiş 4e-3 | C sabit 1e-3 | C eşlenmiş 4e-3 | C η_t |
    |---|---|---|---|---|---|---|
    | Indy | 0,304 ± 0,018 | 0,308 ± 0,015 | 0,313 ± 0,013 | 0,313 ± 0,026 | 0,320 ± 0,023 | 0,317 ± 0,026 |
    | Loco | 0,169 ± 0,021 | 0,192 ± 0,014 | 0,216 ± 0,008 | 0,172 ± 0,010 | 0,190 ± 0,013 | 0,189 ± 0,013 |
  - Eşli farklar:
    - C η_t − C eşlenmiş: Indy −0,002, Loco −0,001. **η_t'nin kazancı tamamen daha büyük ortalama η'dan geliyor; τ kapısının zamanlaması bir şey katmıyor.** (Loco'da η̄ birebir eşleşik; Indy'de eşlenmiş η biraz yüksek.)
    - C eşlenmiş − B+Z eşlenmiş: Indy +0,006 ± 0,012 (1/3 kötü), Loco −0,025 ± 0,013 (3/3 kötü). Aynı η'da C, B+Z'yi geçmiyor; Loco'da tutarlı biçimde geride.
    - B+Z eşlenmiş − B+Z donuk: Indy +0,010 (3/3), Loco +0,046 (3/3). Şimdiye kadarki en iyi Loco sonucu (C+çapa η_t 0,206'yı da geçiyor).
  - Ek gözlemler:
    - ‖ΔW‖/‖W_base‖ ≤ 0,022, sınıra hiç dayanmıyor; η ayarlanmamış ve daha büyük η hâlâ yardım ediyor olabilir (yalnızca ayar seed'leri/val'de denenecek).
    - Loco'da R² val'in ilk yarısından ikinci yarısına düşüyor (B+Z donuk 0,207 → 0,136); Indy'de artıyor (0,220 → 0,372). Loco val'inde gerçek bir oturum içi kayma var; uyumun Loco'da daha çok işe yaraması bununla tutarlı.
  - **Sonuç:** Faz 6a'da "nöromodüle plastisite" (τ kapılı η_t) ve regülatör (C) hipotezleri desteklenmedi. Yardım eden şey sınırlı çevrimiçi okuma uyumunun kendisi; B+Z ile en iyi çalışıyor.
  - Çapa varyantı bu kontrolde koşulmadı; çapanın Loco kazancının da η'dan bağımsız olup olmadığı açık.


### KR-032 — Sürpriz / duygu kapılı η (rezervuar sabit τ): eşlenmiş η'ya göre katkı yok; asıl kaldıraç η'nın kendisi
- **Bağlam:** KR-031 ekinden sonra kullanıcının önerisi: rezervuar B+Z'deki gibi sabit kalsın (τ = 100), z yalnızca okumanın öğrenme hızına bağlansın; hata beklenmedik biçimde artınca hızlı, her şey yolundaysa yavaş öğren.
- **Uygulama (deneysel, ARCHITECTURE.md değişmedi — onay bekliyor):** `decision.fast.eta_mode` iki yeni değer aldı, varsayılan kapalı:
  - `surprise`: ‖δ‖²'nin kısa (0,1) / uzun (0,002) EMA oranı ρ_t; kapı = clip((ρ_t − 1)/(3 − 1), 0, 1).
  - `affect`: duygu uzayının standart ölçekli `s` başı (kötüleşme eğilimi); kapı = clip(ŝ/2, 0, 1).
  - η_t = η_base + η_mod·kapı = 1e-3 + 1,5e-2·kapı (K4 sınırında). Kapı ŷ_t skorlandıktan sonra hesaplanır.
  - Testler: sıfır sızıntı, kapı [0, 1], hata adımında açılıp kapanma, η = 0 → Faz 5 bit eşitliği.
- **Koşu:** `runs/20261103-121154_nhp_motor_surprise_faz6_seeds100-101-102` (B+Z eğitimi, Indy + Loco, seed 100–102, val). Sabit η eğrisi 2e-3 … 1,6e-2.
  - R² (val), ortalama ± std:

    | | donuk | η 2e-3 | η 4e-3 | η 8e-3 | η 1,6e-2 | sürpriz η | affect η |
    |---|---|---|---|---|---|---|---|
    | Indy | 0,304 ± 0,018 | 0,310 ± 0,014 | 0,313 ± 0,013 | 0,320 ± 0,012 | 0,335 ± 0,011 | 0,309 ± 0,011 | 0,312 ± 0,015 |
    | Loco | 0,169 ± 0,021 | 0,203 ± 0,011 | 0,216 ± 0,008 | 0,232 ± 0,007 | 0,260 ± 0,006 | 0,209 ± 0,008 | 0,209 ± 0,009 |
  - Eşlenmiş η karşılaştırması (seed başına, sabit η eğrisinin log η'da kapının η̄'sına enterpolasyonu; η̄ ≈ 2,8–4,1e-3):
    - sürpriz η − eşlenmiş: Indy −0,005 ± 0,002 (3/3 kötü), Loco −0,002 ± 0,002 (2/3 kötü).
    - affect η − eşlenmiş: Indy −0,001 ± 0,003 (1/3 kötü), Loco −0,002 ± 0,003 (2/3 kötü).
  - Kapı istatistikleri: sürpriz kapısı adımların ~%25–30'unda açık, ~%10'unda tam açık; affect kapısı %40–80 açık, hiç tam açılmıyor.
- **Sonuç:**
  - Hipotez desteklenmedi: η'yı zamana göre dağıtmak (sürpriz ya da z ile) aynı ortalama η'lı sabit kuraldan iyi değil; sürpriz kapısı Indy'de 3/3 hafif kötü.
  - Asıl bulgu: R², sabit η ile tekdüze artıyor ve 1,6e-2'de hâlâ tepe yapmadı (Loco donuğa göre +0,091, Indy +0,031; 3/3). ‖ΔW‖/‖W_base‖ ≤ 0,06, ρ = 0,25 sınırından uzak. Okuma uyumu ciddi biçimde az ayarlı; önce η (ve λ_pull) taranmalı, kapılar bundan sonra yeniden değerlendirilmeli (daha yüksek η'da "yavaş öğren, eskiyi koru" tarafının değeri artabilir).
  - Loco'da η 1,6e-2 ile bile R² val'in ilk yarısından ikinciye düşüyor (0,325 → 0,208); kayma tam izlenemiyor.
- **Uyarılar:** 3 ayar seed'i, yalnızca val, oturum içi. η taraması da val'de bir ayar; sonuçlar rapor seed'leri ve test bölmesinde bir kez doğrulanmalı.

### KR-033 — K2 kaldırıldı; tavan ve kayıp ölçümü: kayıp okumada değil, doğrusal temsilde
- **Bağlam:** Kullanıcı K2'yi (global geri yayılım yok) CLAUDE.md'den çıkardı; ARCHITECTURE.md'de hâlâ yazılıydı. Ayrıca "iyileştirmeler körlemesine olmasın" diye önce kaybın yerinin ölçülmesini istedi.
- **Karar (K2):** ARCHITECTURE.md'de K2 "kaldırıldı" olarak işaretlendi, numara boş bırakıldı (K3–K8 adları değişmez). Okuma blokları yerel kurallarla öğrenmeye devam eder (tasarım seçimi, değişmez değil). Tavan modelleri otomatik türev kullanabilir. `test_k2_no_autograd_in_src` kaldırıldı; §3.3, §10, §11, Explain.md ve yorumlardaki K2 atıfları temizlendi.
- **Ölçüm:** `experiments/ceiling.py`, `configs/ceiling.yaml`. Koşu `runs/20261103-151255_ceiling_seeds0-1-2-3-4`. Aynı 20 ms ızgara, 80/10/10 bölme, test R²; tüm seçimler val'de.
  - (a) Wiener: son H kutunun ham sayımları üzerinde ridge, H ∈ {1, 5, 10, 20}.
  - (b) GRU: 1 katman, gizli 128/256 (val'de), TBPTT (16 akış × 50 adım), AdamW, val'de erken durdurma; değerlendirmede tüm dosya tek nedensel akış. 5 seed.
  - (c) ridge-r ve NLMS (A, 12 tur): Faz 3 tam koşusundan (`runs/20261030-101907_nhp_motor_full_seeds0-1-2-3-4`).

  | Oturum | (a) Wiener H=10 | Wiener H=20 | (b) GRU | (c) ridge-r | NLMS |
  |---|---|---|---|---|---|
  | indy_20170131_02 | 0,508 | 0,585 | 0,779 ± 0,014 | 0,500 ± 0,014 | 0,446 ± 0,018 |
  | indy_20160630_01 | 0,351 | 0,352 | 0,623 ± 0,007 | 0,368 ± 0,007 | 0,352 ± 0,009 |
  | indy_20160622_01 | 0,510 | 0,601 | 0,806 ± 0,008 | 0,553 ± 0,013 | 0,529 ± 0,010 |
  | loco_20170301_05 | 0,393 | 0,457 | 0,689 ± 0,021 | 0,355 ± 0,011 | 0,399 ± 0,014 |
  | loco_20170215_02 | 0,391 | 0,403 | 0,662 ± 0,020 | 0,378 ± 0,023 | 0,344 ± 0,009 |
  | loco_20170210_03 | 0,336 | 0,386 | 0,705 ± 0,021 | 0,319 ± 0,007 | 0,352 ± 0,007 |
  | **Indy ort.** | 0,457 | 0,513 | 0,736 | 0,474 | 0,442 |
  | **Loco ort.** | 0,373 | 0,415 | 0,685 | 0,351 | 0,365 |
- **Okuma:**
  1. **(c) − NLMS küçük:** Indy +0,032, Loco −0,014 (iki Loco oturumunda NLMS ridge'den iyi). Okuma kuralı darboğaz değil.
  2. **(a) ≈ (c), ama (a) H = 20 > (c):** Rezervuar ~200 ms doğrusal geçmiş kadar bilgi taşıyor; 400 ms geçmişin doğrusal okumasına göre Indy −0,04, Loco −0,06 kaybediyor. Rezervuar bellek ufku kısa ya da bilgiyi doğrusal okunur biçimde tutmuyor.
  3. **(b) ≫ hepsi:** GRU her oturumda +0,25–0,35 önde. GRU NeuroBench taban çizgilerini de geçiyor (0,736 / 0,685 vs SNN 0,593 / 0,568) ve AEGRU makalesindeki vanilla GRU ile tutarlı (6 oturum ort. 0,67, 4 ms adım, 50/25/25). Asıl kayıp doğrusal okunan temsilin kendisinde: hiçbir doğrusal okuma (ham geçmiş dahil) ~0,5'i geçmiyor.
- **Sonuç:** Okuma kuralını (η, kapılar) iyileştirmek en fazla ~0,03 kazandırabilir. Büyük fark (~0,3) doğrusal olmayan zamansal bütünleştirmede; mimari kararı gerekiyor (ör. rezervuarın bellek ufku/doğrusal olmayanlığı, okumada doğrusal olmayan katman ya da eğitilebilir rekürrent blok).
- **Uyarılar:** Wiener'de Loco λ ızgara kenarında (1e5) ve H = 20 en uzun denenen; daha uzun H / büyük λ Wiener'i biraz daha yükseltebilir. GRU gizli boyutu da çoğunlukla ızgaranın üst ucunda (256): GRU sayısı tavanın alt sınırı. Protokol NeuroBench ile birebir değil (20 ms adım, 80/10/10, KR-018).

---

## Spike v2 (2026-11-03)

### KR-034 — Spike v2 hattına geçiş: eğitilebilir omurga + nöromodüle çevrimiçi yerel uyum
- **Bağlam:** KR-033: kayıp okuma kuralında değil, doğrusal okunan temsilde (GRU tavanı v1'den +0,25–0,35 R²). Kullanıcı `docs/spike_v2_mimari_spesifikasyon.md`'yi yükledi ve bu doğrultuda yeni özellik eklemek istedi.
- **Karar:**
  - ARCHITECTURE.md'ye §12 (Spike v2) ve v2 kuralları **KV1–KV8** eklendi. v1 kuralları (§2–§10) v1 koduna uygulanmaya devam ediyor; v2 kodu yalnızca §12'ye bağlı.
  - Temel değişiklikler (v1 → v2):
    - Omurga çevrimdışı eğitilir, çevrimiçi donuktur (K1 → KV1).
    - τ çevrimiçi modüle edilmez; regülatörler yalnızca g_fast/g_slow ve η üretir (K4 → KV4).
    - k-WTA yerine homeostatik kayıp + eşik adaptasyonu (K7 → KV7).
    - Kodlayıcı Anscombe + kanal z-skoru + yumuşak kırpma.
    - Δt = 4 ms, iç adım yok.
  - Fazlar: `docs/PhasesV2.md` (V0–V6). v1 Faz 6 kayma deneyi askıya alındı.
  - Değerlendirme koşulları `v2-A` … `v2-E` (v1 A/B/C ile karışmasın diye).
- **Alternatifler:**
  - v1'i yerinde değiştirmek: v1 sonuçlarının tekrarlanabilirliği ve 139 test bozulurdu. Seçilmedi; v2 ayrı modüllerde (öneri `src/v2/`, V0'da onaylanacak).
  - v1 rezervuarını büyütmek / doğrusal olmayan okuma eklemek: KR-033'te seçenek olarak duruyordu; kullanıcı spesifikasyonu eğitilebilir omurgayı seçti.
- **Spesifikasyon notları:**
  - Spesifikasyonun v1 teşhisinin bir kısmı depodaki v1 ile uyuşmuyor: kodlayıcı Min-Max + Poisson değil, delta + termometre; τ tekil değil, τ·m_i yayılımlı; efference copy ve elastik çapalı NLMS v1'de zaten var. Ateşleme oranı teşhisi (%1–2) doğru. Bunlar v2 kararlarını değiştirmez.
  - Açık noktalar ARCHITECTURE.md §12.10'da: bölme protokolü, kod yerleşimi, plif sıfırlama gecikmesi, beyincik girdisi döngüsü, bias güncellemesi, hesap bütçesi, primat başına ön-eğitim.
- **Risk:** v1'de sürpriz/duygu kapılı η eşlenmiş sabit η'yı geçmedi (KR-031, KR-032). v2-D > v2-B iddiası bu yüzden önceden kanıtlı sayılmaz; v2-B (eşlenmiş η̄) ve v2-C (karıştırılmış η) kontrolleri zorunlu.
- **Durum:** Yalnızca dokümanlar güncellendi; kod yok. Sıradaki: Faz V0.

### KR-035 — v2 bölme protokolü, kod yerleşimi ve günler arası protokol (Faz V0)
- **Bağlam:** ARCHITECTURE.md §12.10 açık noktaları 1, 2 ve 7. Bölme seçimi tüm v2 fazlarında sabit kalmalı; sonradan değişirse tavan ve sonuçlar karşılaştırılamaz, test seti kayabilir.
- **Karar:**
  - **Bölme:** NeuroBench segment bölmesi, v1 ile aynı: hedef segmentlerinin ilk %80'i train, kalan yarı yarıya val / test (80/10/10). `data.train_ratio: 0.8`. Tüm v2 fazlarında sabit.
  - **Kod yerleşimi:** v2 modülleri `src/v2/`, testleri `tests/v2/`, config'leri `configs/v2_*.yaml`, betikleri `experiments/v2_*.py`. v1 dosyaları değişmez; v2 yalnızca altyapıyı (`src/data/primate.py`, `src/utils/`, `experiments/common.py`, `experiments/ceiling.py`) import eder.
  - **Δt ızgarası:** `time.dt_ms = data.bin_width = data.stride` (4 ms); uyuşmazlık hata verir (`check_time`).
  - **Günler arası protokol:** primat başına oturumlar tarih sırasıyla, ilki Day-0 (Indy: 20160622 → 20160630 → 20170131; Loco: 20170210 → 20170215 → 20170301). Kanal sayıları farklı olduğundan (Indy 96, Loco 192) ön-eğitim primat başınadır; kanal eşleme gerekmez.
  - **Pencereler:** 2000 ms uzunluk, 1000 ms kayma, yalnızca train diliminden.
- **Alternatifler:**
  - Spesifikasyonun 65/10/25'i: test daha büyük, ama v1 sonuçları ve KR-033 tavanı ile doğrudan karşılaştırma kaybolur. Seçilmedi.
- **Not:** Bölme v1 ile aynı olduğu için v1 sonuçları (KR-033, Faz 6a) v2 ile aynı val/test diliminde karşılaştırılabilir. 80/10/10, NeuroBench resmî yükleyicisinin varsayılanıdır (`train_ratio=0.8`, segment sırasıyla).
- **Literatür karşılaştırması (2026-11-04 taraması; kullanıcı 80/10/10'da kalmayı seçti):**
  - v2 spesifikasyonu Zenke Lab RSNN protokolüyle (arXiv 2409.01762) neredeyse aynıdır: 4 ms, 2 s pencere, maymun başına ön-eğitim + oturum başına ince ayar, RMSE, 5 seed. Fark: onlar 65/10/25 kullanır. "R² ≥ 0,65–0,70" hedefi oradaki tinyRSNN (0,660) / bigRSNN (0,698) ortalamalarıdır.
  - bigRSNN oturum başına: I1 0,770, I2 0,585, I3 0,772, L1 0,698, L2 0,629, L3 0,734. NeuroBench SNN tabanı ort. 0,581, SNN_Flat 0,633.
  - Bölmeler farklı olduğundan bu sayılarla kıyas **yaklaşıktır** (dış referans). Ana referans 4 ms iç tavanıdır. Birebir kıyas gerekirse sonuç fazında 65/10/25 ile ayrı bir değerlendirme koşusu yapılır; ana bölme değişmez.
  - Günler arası etiketsiz SNN uyumu için en yakın iş: Membrane Potential Alignment (arXiv 2606.14866; Indy, 50/25/25, 10 hedef gün, uyumsuz 0,09 → uyumlu 0,33; LoRA + KL, gradyanlı). V6'da bağlam olarak raporlanır.
- **Durum:** Kodda uygulandı (`src/v2/data.py`, `configs/v2_base.yaml`), testler `tests/v2/test_v0_data.py`.

### KR-036 — Hesap bütçesi ölçümü Faz V2'ye ertelendi
- **Bağlam:** V0 çıkış kriterlerinden biri epoch süresi ölçümüydü (`experiments/v2_bench.py`, §12.10 nokta 6). Omurga henüz yazılmadığından betik gerçek `TemporalBackbone`'u değil, prototip `plif` / `gru_loop` adımlarını ölçüyor.
- **Karar (kullanıcı, 2026-11-04):** Bütçe ölçümü Faz V2'ye taşındı; gerçek omurga yazıldığında aynı betikle (prototip yerine `src/v2` omurgası) ölçülür ve epoch sayıları gerekiyorsa o zaman KR ile güncellenir. V0 çıkış kriterinden çıkarıldı.
- **Etkisi:** V3 ön-eğitimi başlamadan önce ölçüm yine yapılmış olur; prototip sayısına dayanarak erken karar verilmez.
- **Durum:** `experiments/v2_bench.py` ve `bench` config bloğu depoda kalır; V2'de güncellenecek.

### KR-037 — 4 ms tavanı: GRU Indy 0,708 / Loco 0,616; 20 ms tavanının altında (Faz V0 kapanışı)
- **Koşu:** `experiments/v2_ceiling.py`, `configs/v2_ceiling.yaml`, `runs/20261103-214626_v2_ceiling_seeds0-1-2-3-4`.
  - Δt = 4 ms, 80/10/10 (KR-035), tahmin ve skor her 4 ms adımında, test R².
  - Wiener: 20 ms'lik nedensel kutu toplamları, 100/200/400 ms geçmiş; λ ve geçmiş val'de.
  - GRU: KR-033 ile aynı model ve eğitim (gizli 128/256 val'de, TBPTT 16 akış × 1 s, erken durdurma). 5 seed.
  - Koşu v2 dosyaları commit edilmeden başladı (`meta.json`: 33d5036, dirty); kod sonra değişmeden `a0ad343`'te commit edildi.

  | Oturum | Wiener 200 ms | Wiener 400 ms (val'de seçilen) | GRU 4 ms | GRU 20 ms (KR-033) | Fark |
  |---|---|---|---|---|---|
  | indy_20170131_02 | 0,513 | 0,580 | 0,752 ± 0,019 | 0,779 | −0,027 |
  | indy_20160630_01 | 0,356 | 0,359 | 0,597 ± 0,014 | 0,623 | −0,026 |
  | indy_20160622_01 | 0,508 | 0,599 | 0,775 ± 0,013 | 0,806 | −0,031 |
  | loco_20170301_05 | 0,472 | 0,518 | 0,632 ± 0,008 | 0,689 | −0,057 |
  | loco_20170215_02 | 0,396 | 0,430 | 0,616 ± 0,020 | 0,662 | −0,046 |
  | loco_20170210_03 | 0,294 | 0,348 | 0,600 ± 0,029 | 0,705 | −0,105 |
  | **Indy ort.** | 0,459 | 0,513 | **0,708** | 0,736 | −0,028 |
  | **Loco ort.** | 0,387 | 0,432 | **0,616** | 0,685 | −0,069 |
- **Okuma:**
  1. Wiener 4 ms'de 20 ms ile aynı düzeyde (KR-033 H = 20: Indy 0,513, Loco 0,415). Ön işleme doğru: 4 ms ızgara bilgi kaybettirmiyor.
  2. GRU 4 ms'de her oturumda 20 ms'den düşük; Loco'da belirgin (−0,07). Sebep büyük olasılıkla eğitim: hiperparametreler 20 ms için seçildi. Loco'da en iyi epoch çoğunlukla 3–6 (erken tepe, sonra val düşüyor). Gizli boyut çoğunlukla ızgaranın üst ucunda (256).
  3. Bu yüzden 4 ms GRU sayısı gerçek tavan değil, **alt sınırdır**. Dış referans bigRSNN (KR-035, farklı bölme) Loco'da 0,629–0,734; bizim 4 ms GRU'muz bunun altında.
  4. `indy_20160630_01`'de 4 ms GRU 0,597; v2'nin ≥ 0,65 hedefi bu oturumda tavana göre değerlendirilmeli (bigRSNN de 0,585).
  5. `loco_20170210_03`'te Wiener λ ızgaranın üst kenarında (1e6); Wiener değeri hafif eksik olabilir.
- **Sonuç:** V0 çıkış kriterleri sağlandı (KR-036 ile bütçe V2'ye taşındı). v2 için iç referans: 4 ms GRU (Indy 0,708 / Loco 0,616), 20 ms GRU (0,736 / 0,685) ve bigRSNN birlikte raporlanır.
- **Açık:** Daha sıkı bir 4 ms tavanı istenirse GRU yalnızca val'de yeniden ayarlanabilir (lr, gizli 512, BPTT uzunluğu). V2'deki `tau_gru` karşılaştırması bu sayıya dayanacağı için karar V2 öncesinde verilmeli.
  - **Karar (kullanıcı, 2026-11-04):** GRU yeniden ayarlanmadı; mevcut 4 ms GRU ve bigRSNN referans olarak kullanılır. V1 ve V2 birlikte yapılır.

### KR-038 — Faz V1 + V2 uygulama kararları: kodlayıcı, omurga, eğitim döngüsü, CUDA Graph
- **Kodlayıcı (V1):** `src/v2/encoder.py`, testler `tests/v2/test_encoder.py`. Spesifikasyondaki sabitler config'te (`encoder.*`).
  - **Bulgu:** 4 ms'de sayımlar ikili (6 oturumda en fazla 1 spike/kutu). Bu yüzden Anscombe + z-skoru + tanh kırpma, kanal başına iki değerli, yani **afin** bir dönüşüm. Standartlaştırılmış ridge afin dönüşüme duyarsız olduğundan kodlanmış ve ham girdinin Wiener R²'si birebir aynı (ölçülen 5 oturumda val ve test aynı basamakta; altıncı oturum aynı nedenle durduruldu, `experiments/v2_encoder_check.py`).
  - **Sonuç:** V1 çıkış kriteri ("bilgi kaybı yok") tanım gereği sağlanıyor. Anscombe ve kırpmanın gerçek etkisi yalnızca kutuda birden çok spike olan Δt'lerde (≥ 8 ms) görülür. 4 ms'de kodlayıcının işi fiilen kanal başına standartlaştırma.
- **Omurga (V2):** `src/v2/backbone.py`, `decision.py`, `model.py`, testler `tests/v2/test_backbone.py` (22 test).
  - §12.10 nokta 3 (sıfırlama gecikmesi) kapandı: V(t) = β·V + (1−β)·I − ϑ·s(t−1), snnTorch `Leaky` ile aynı standart biçim; değiştirilmedi.
  - `spiking_gru` ϑ başlangıcı 0,5 (`theta_init_spiking_gru`). Spesifikasyondaki ϑ = 1 ile GRU durumu (−1, 1) aralığında kaldığı için hiç spike oluşmadı (duman koşusu: oran 0, val R² 0,000).
  - V2'de okuma tek başlık, τ_read = 64 ms (`readout.taus_ms`); 5 başlık V3'te.
- **Eğitim döngüsü:** `src/v2/train.py`, testler `tests/v2/test_train.py`.
  - Spesifikasyona eklenenler: gradyan kırpma 1,0 (`train.grad_clip`), hedef standartlaştırma (train μ/σ; R² ham ölçekte), erken durdurma (`patience` 20, val R²).
  - Val/test değerlendirmesi: dilim 16 ardışık akışa bölünür, her akış kendi parçasından 10 s önce sıfır durumla başlar (τ_mem üst sınırı 400 ms'nin 25 katı). Bu, tüm dosyayı tek akışla yürütmeye yakın; test `test_stream_predict_matches_direct`.
  - Test dilimi eğitime ve seçime girmiyor (`test_train_never_reads_test_split`: test NaN iken eğitim sonlu).
- **CUDA Graph (hız):** Windows'ta adım adım döngü çekirdek başlatma yüküyle sınırlıydı (GPU kullanımı %15, batch başına 2,4 s). Tüm eğitim adımı (ileri + BPTT + kırpma + AdamW) bir kez yakalanıp oynatılıyor: batch başına 0,094 s (~25×).
  - Bedeli: sabit batch boyutu, yani her epoch'ta son eksik batch atlanıyor (karıştırma her epoch değiştiği için her pencere yine görülüyor).
  - Eager ile aynı sonucu verdiği (dropout 0) ve dropout'un her oynatmada yeniden örneklendiği test edildi. `train.cuda_graph: false` → eski yol.
- **Hesap bütçesi (KR-036 kapandı):** `experiments/v2_bench.py` gerçek omurgayla, `runs/20261104-232917_v2_bench_seed0`. Val değerlendirmesi hariç, seed başına tam protokol (100 ön-eğitim + 3 × 150 ince ayar epoch'u):

  | Δt | plif | spiking_gru | tau_gru |
  |---|---|---|---|
  | 4 ms, Indy | 0,83 sa | 1,30 sa | 1,14 sa |
  | 4 ms, Loco | 0,59 sa | 1,17 sa | 1,04 sa |
  | 8 ms, Indy | 0,40 sa | 0,69 sa | 0,63 sa |
  - 4 ms uygulanabilir; Δt varsayılanı değişmiyor. Val değerlendirmesi epoch başına ~6–10 s ekliyor ve eğitimden pahalı; V3'te gerekirse seyrek değerlendirme.

### KR-039 — Omurga modu karşılaştırması: eğitilen plif tek oturumda 4 ms GRU tavanını geçiyor (Faz V2)
- **Koşu:** `experiments/v2_backbone.py`, `configs/v2_backbone.yaml`, `runs/20261104-233122_v2_backbone_seeds100-101-102`.
  - Ayar seed'leri 100–102, yalnızca val; test bölmesine bakılmadı.
  - Tek oturum, tek başlık (τ_read 64 ms), ön-eğitim yok. En fazla 150 epoch, erken durdurma 20.
  - GRU tavanı: KR-037 koşusundaki aynı oturumun val R²'si (5 rapor seed'i).

  | Oturum | Mod | val R² | en iyi epoch | oran hızlı / yavaş | GRU tavanı (val) |
  |---|---|---|---|---|---|
  | indy_20170131_02 | **plif** | **0,769 ± 0,007** | 58, 45, 19 | 0,035 / 0,021 ✔ | 0,714 |
  | indy_20170131_02 | spiking_gru | 0,688 ± 0,007 | 42, 77, 59 | 0,037 / 0,035 ✔ | 0,714 |
  | indy_20170131_02 | tau_gru | 0,770 ± 0,001 | 18, 37, 20 | — | 0,714 |
  | loco_20170215_02 | **plif** | **0,658 ± 0,021** | 9, 4, 18 | 0,023 / 0,014 ✗ | 0,571 |
  | loco_20170215_02 | spiking_gru | 0,535 ± 0,011 | 34, 24, 9 | 0,017 / 0,017 ✗ | 0,571 |
  | loco_20170215_02 | tau_gru | 0,666 ± 0,003 | 19, 8, 17 | — | 0,571 |
- **Okuma:**
  1. **Büyük sıçrama:** plif, v1 rezervuarının aynı oturumlardaki val R²'sini (Faz 6a donuk B+Z: Indy 0,304, Loco 0,169; farklı Δt ve tur sayısı) yaklaşık 2,5–4 katına çıkarıyor.
  2. **tau_gru (sürekli, üst sınır)** 4 ms GRU tavanını Indy +0,056, Loco +0,095 geçiyor. V2 çıkış kriteri ("tavana ≤ 0,03 yakın") fazlasıyla sağlandı. Tavanın alt sınır olduğu (KR-037) burada da görülüyor.
  3. **plif ≈ tau_gru** (fark Indy −0,001, Loco −0,008): ikili spike'a geçmek bu oturumlarda neredeyse hiç kaybettirmiyor.
  4. **spiking_gru belirgin geride** (Indy −0,08, Loco −0,12). Epoch başına daha pahalı. Ana hat için uygun değil.
  5. **Loco'da erken tepe:** en iyi epoch 4–18; küçük oturumda hızla aşırı uyuyor. V3'teki çoklu oturum ön-eğitimi bunu hafifletmeli. plif Loco seed varyansı yüksek (± 0,021).
  6. **KV7:** plif Indy bandın içinde. Loco'da yavaş alt-popülasyonun ortalama oranı 0,014 < f_min = 0,02 (✗). Her iki oturumda da hiç ateşlemeyen nöronlar var (en düşük nöron oranı 0).
- **Karar (kullanıcı, 2026-11-07):** ana omurga modu **plif**. Sebep: SNN olarak tau_gru ile aynı R², spiking_gru'dan çok iyi, en ucuz mod. tau_gru üst sınır kontrolü olarak kalır, spiking_gru bırakılır.
- **KV7 (kullanıcı, 2026-11-07):** Loco'daki ihlal (yavaş alt-popülasyon 0,014 < 0,02) düzeltilmeden **raporlanır** (KR-014 gibi). Homeostaz ayarlanmadı; kural değişmedi. Tablolarda alt-popülasyon oranları ve ✗ işareti her fazda gösterilir; V3'te ön-eğitimle oran yeniden ölçülür.

### KR-040 — Faz V3 + V4 uygulama kararları (kullanıcı: V3 ve V4 birlikte, 5 epoch'ta bir değerlendirme, GPU)
- **Değerlendirme sıklığı:** `train.eval_every: 5` (+ son epoch). `patience` en iyi değerlendirmeden bu yana geçen epoch sayısıdır (20).
- **Hız:**
  - 5 başlık ayrı `nn.Linear` yerine tek tensörde (`einsum`). Eğitim adımı 1 başlıkla 0,096 s, 5 başlıkla 0,103 s.
  - Değerlendirme akışı da CUDA Graph parçalarıyla (`eval_graph_chunk: 500`). Indy'nin 3 oturumunun val'i 35 s'den 2,6 s'ye indi.
  - Ön-eğitim epoch'u ~13 s (Indy).
- **Ön-eğitim:** primat başına, 3 oturumun train pencereleri havuzlanır. Her oturum kendi train istatistikleriyle kodlanır. Val R² 3 oturumun ortalamasıdır.
- **İnce ayar:** ön-eğitim ağırlıklarından başlar, lr ön-eğitimle aynı (1e-3; spesifikasyonda ayrı değer yok), 150 epoch, val'de en iyi epoch, ardından W_0 çapası.
- **Günler arası model (Day-0):** ön-eğitim Day-k oturumlarının train dilimlerini de gördüğü için günler arası senaryoda kullanılamaz (Day-k dağılımı sızar). Bu yüzden ayrı bir model yalnızca Day-0 oturumunda sıfırdan eğitilir. Day-k oturumları Day-0'ın kodlayıcı ve hedef istatistikleriyle kodlanır; Day-k'ye uyum yalnızca çevrimiçi.
- **Çevrimiçi okuma (V4):** omurga ve sızıntılı izler koşullar arasında ortaktır; η ızgarası tek akışta birlikte koşar. Bias b^(k) donuk kalır (§12.10 nokta 5 kapandı: spesifikasyondaki gibi). α_anchor = 1e-4.
- **Ayar / rapor ayrımı:** η yalnızca ayar seed'lerinin (100–102) val'inde seçilir. Ayar koşusunda ince ayar ve scratch yalnızca primat başına en kısa oturumda yapılır. Rapor koşusu (seed 0–4, test) pretrain + 3 oturumda finetune + day0 aşamalarını içerir.

### KR-041 — Çevrimiçi uyumda etiket 500 ms gecikmeli gelir (anında etiket dejenere)
- **Bağlam:** V4 duman koşusunda anında etiketle (prequential, d = 0) R² η ile sınırsız arttı (oturum içi 0,59 → 0,84). 4 ms'de hız çok yavaş değişiyor: v̂_t = y_{t−1} (son etiketi tekrarla) val'de R² 0,999 veriyor. Büyük η'da NLMS okuması bu kopyaya yaklaşıyor; kazanç kayma takibinden değil, etiket sızıntısına yakın bir etkiden geliyor.

  | gecikme d | 4 ms | 20 ms | 100 ms | 200 ms | 500 ms | 1000 ms |
  |---|---|---|---|---|---|---|
  | y_{t−d} kopyası R², loco_20170215_02 val | 0,999 | 0,970 | 0,484 | −0,152 | −0,924 | −1,193 |
  | y_{t−d} kopyası R², indy_20170131_02 val | 0,999 | 0,965 | 0,348 | −0,464 | −1,016 | −1,481 |
- **Karar (kullanıcı, 2026-11-07):** etiket y_t, t + 500 ms'de gelir (`online.label_delay_ms: 500`, d = 125 adım). Güncelleme e = y_{t−d} − v̂_{t−d} ve r_{t−d} ile yapılır (gecikmeli NLMS, halka tampon). Tablolarda gecikmeli kopyalama tabanı (v̂_t = y_{t−d}) her oturum için verilir.
- **Testler:** y_t değişince v̂_{t+d}'ye kadar hiçbir tahmin değişmiyor, ilk değişen v̂_{t+d+1} (d = 0, 1, 7). Burn-in etiketleri hiç kullanılmıyor. CUDA Graph yolu adım adım yolla aynı (d = 0, 16).
- **Duman koşusunun sonucu** (1 epoch'luk Loco modeli, seed 100, val):
  - Oturum içi: η = 0: 0,590; en iyi η = 3e-3: 0,598.
  - Günler arası: η = 0 ortalaması 0,210; uyumla anlamlı kazanç yok.
  - η = 3e-2'de ıraksıyor (gecikmeli LMS kararlılık sınırı).
- **v1 için not:** Faz 6a'daki (KR-031, KR-032) prequential uyum d = 1 ortam adımıyla (20 ms) çalıştı. 20 ms kopyası R² ≈ 0,97 olduğundan, oradaki "η arttıkça R² artıyor" bulgusunun bir kısmı büyük olasılıkla bu etkidir. v1 sonuçları bu notla okunmalı.

### KR-042 — Faz V3 + V4 sonuçları: oturum içi hedef tuttu, günler arası model çöküyor, okuma NLMS'i kurtarmıyor
- **Koşular:** V3 rapor `runs/v3_report_{indy,loco}_table.md` (seed 0–4, test; seed/aşama başına ayrı süreç klasörleri, `experiments/v2_collect.py` ile birleştirildi, KR-043). V3 ayar `runs/20261107-165844_v2_pretrain_indy_seeds100-101-102`, `runs/20261107-161250_v2_pretrain_loco_seeds100-101-102`. V4 val `runs/v4_val_{indy,loco}.log`, V4 test `runs/20261108-045545_v2_online_test_seeds0-1-2-3-4` (Loco), `runs/20261108-050007_v2_online_test_seeds0-1-2-3-4` (Indy).
- **V3, test R² (5 seed, ortalama ± std):**

  | Oturum | Ön-eğitim | Ön-eğitim + ince ayar | Day-0 modeli (donuk, v2-A günler arası) | oran hızlı / yavaş (ön-eğitim, val) |
  |---|---|---|---|---|
  | indy_20160622_01 (Day-0) | 0,794 ± 0,005 | 0,793 ± 0,012 | 0,799 ± 0,009 | 0,029 / 0,028 |
  | indy_20160630_01 | 0,652 ± 0,015 | 0,648 ± 0,013 | −0,017 ± 0,008 | 0,026 / 0,018 ✗ |
  | indy_20170131_02 | 0,816 ± 0,008 | 0,813 ± 0,010 | 0,108 ± 0,039 | 0,026 / 0,019 ✗ |
  | loco_20170210_03 (Day-0) | 0,742 ± 0,007 | 0,742 ± 0,013 | 0,733 ± 0,012 | 0,013 / 0,017 ✗ |
  | loco_20170215_02 | 0,669 ± 0,010 | 0,665 ± 0,011 | 0,010 ± 0,036 | 0,015 / 0,018 ✗ |
  | loco_20170301_05 | 0,702 ± 0,015 | 0,698 ± 0,008 | −0,366 ± 0,281 | 0,010 / 0,023 ✗ |
- **V3 çıkış kriteri:** oturum içi test R² ≥ 0,65 her oturumda (ön-eğitim; ortalama Indy 0,754, Loco 0,704). Tek sınır altı: Indy 0630 ince ayar 0,648.
- **Ayar seed'leri (val, en kısa oturum):**

  | | ön-eğitim | ince ayar | sıfırdan (5 başlık) | V2 tek başlık (KR-039) |
  |---|---|---|---|---|
  | indy_20170131_02 | 0,763 | 0,778 | 0,763 | 0,769 |
  | loco_20170215_02 | 0,648 | 0,628 | 0,659 | 0,658 |

  1 / 5 başlık farkı ve ön-eğitimin katkısı ±0,02 içinde. İnce ayar (lr 1e-3) Loco'da zarar, Indy'de küçük kazanç; testte ön-eğitimle aynı.
- **V4, test R² (5 seed), η val'den seçildi (ayar seed'leri):**

  | | η = 0 (v2-A) | seçilen η, homeostaz kapalı (v2-B) | η = 3e-3, homeostaz açık | 500 ms kopya tabanı |
  |---|---|---|---|---|
  | Indy oturum içi (3 oturum ort., η 3e-4) | 0,752 | 0,753 | 0,622 | −0,88 … −1,02 |
  | Loco oturum içi (η 3e-3) | 0,701 | 0,707 | 0,610 | −0,85 … −1,03 |
  | Indy Day-k 0630 / 0131 (η 3e-4) | −0,017 / 0,108 | −0,021 / 0,128 | −0,027 / **0,485** | |
  | Loco Day-k 0215 / 0301 (η 1e-3) | 0,010 / −0,358 | 0,030 / −0,162 | 0,005 / −0,201 | |
- **Okuma:**
  1. Okuma NLMS'i oturum içinde +0,001–0,006, günler arası en çok +0,2 kazandırıyor; Day-k'de R² 0 civarında kalıyor. Kayma girişte (elektrot / kanal ölçeği) ve donuk W_in üzerinden temsili bozuyor; çıktı katmanı bunu telafi edemiyor.
  2. Çevrimiçi homeostaz (ρ = 0,05 sabit hedef) oturum içinde zarar veriyor (Indy Day-0 0,80 → 0,63): eğitilmiş modelin doğal oranı (Loco hızlı yarı ~0,01) sabit hedeften uzak. Ama Indy 0131'de günler arası R²'yi 0,11 → 0,49'a çıkarıyor: kaymanın bir kısmı ölçek kayması.
  3. η = 3e-2 ıraksıyor; güvenli aralık 3e-4–3e-3.
- **Sonraki adım (kullanıcı, 2026-11-08):** duygu-kapılı W_in plastisitesi + beyincik + duygu uzayı, önce etiketsiz kontroller (KR-044).

### KR-043 — Uzun süreçte CUDA Graph replay çöküşü: seed / aşama başına ayrı süreç ve `--resume`
- **Belirti:** V3 rapor koşusunda tekrarlanan `Windows fatal exception: access violation` (exit 139) ve bir kez `CUDA error: unspecified launch failure`; çöküş eğitim grafının `replay()` çağrısında. Aynı noktada (Loco seed 1 day0, epoch 10) 6 kez yeniden üretildi.
- **Ayıklama:** aynı aşama tek başına (tam takvim dahil), değerlendirme grafı kapalıyken, `--report-test` ile ve önceki modeller skorlandıktan sonra (14 epoch) çökmedi. Graf ve havuz belleğini açıkça bırakmak (`TrainStep.release`, `release_graph_memory`, değerlendirme grafının `del`'i) çöküşü önlemedi; kod yine de içeride. İki sürecin GPU'yu paylaşması olasılığı artırıyor gibi, ama tek süreçte de iki kez görüldü. Kök neden bulunamadı (sürücü / PyTorch tarafı olası).
- **Karar:** uzun koşular seed ve aşama başına ayrı süreçte (`runs/report_split_*.sh`: önce pretrain + finetune, sonra day0), çöken süreç en son klasörden `--resume` ile yeniden denenir. `--resume` birden çok klasör alır; ön-eğitim, ince ayar ve day0 checkpoint'leri yeniden eğitilmeden yüklenip skorlanır (hash'leriyle yeni klasöre kopyalanır). Sonuçlar `experiments/v2_collect.py` ile birleştirilir ((primat, seed, aşama, oturum) başına en son satır). GPU'da aynı anda tek eğitim süreci.

### KR-044 — V5 genişletildi: duygu-kapılı W_in plastisitesi, W_rec donuk; etiketsiz kontroller önce (kullanıcı önerisi)
- **Bağlam:** KR-042: Day-0 modeli sonraki günlerde R² ≈ 0, okuma NLMS'i en çok +0,2 kazandırıyor. Kayma girişte (elektrot / kanal ölçeği) ve donuk W_in üzerinden temsili bozuyor. Sabit hedefli homeostaz Indy 0131'de 0,11 → 0,49: kaymanın bir kısmı ölçek.
- **Öneri (kullanıcı, 2026-11-08):** W_rec ve τ donuk kalsın (hareket dinamiği günler arası kararlı varsayılır). W_in çevrimiçi değişebilsin, ama yalnızca sürpriz yükseldiğinde ve öğrenilene sadık kalarak. Beyincik beklenen ile gelen arasındaki tuhaflığı duygu uzayına aktarsın; duygu uzayı W_in'in ve okumanın ne kadar değişeceğini belirlesin.
- **Karar (onaylı plan, teşhis tablosuyla):**

  | Kural | Önce | Sonra |
  |---|---|---|
  | KV1 | Omurga çevrimiçi tamamen donuk (yalnız ϑ) | W_rec, τ donuk; W_in (plif) çapalı, norm topu sınırlı yerel kuralla değişebilir |
  | KV2 | Beyincik NLMS, okuma NLMS, homeostaz | + W_in üç faktörlü kural (ön-sinaptik iz × surrogate ψ × yayınlanan gecikmeli hata) |
  | KV3 | e_v yalnız okumayı eğitir | e_v okumayı ve W_in'i (geri besleme = okuma ağırlıkları) eğitir; e_cer yalnız W_cer |
  | KV4 | g_fast, g_slow, η | + η_in(t) = η_in,0·max(0, a(t)) |
  | KV6, KV7 | — | Yalnız kontrol: akan kanal z-skoru (v2-L), homeostaz hedefi `day0` |

  Denklemler ARCHITECTURE.md §12.13. Yeni koşullar: v2-W (W_in kuralı, sabit eşlenmiş η_in, duygusuz) ve v2-L (etiketsiz kontrol). Ana iddia: v2-D > v2-B, v2-W, v2-C.
- **Riskler ve önlemler:** geri besleme döngüsü (W_in → temsil → sürpriz → W_in) → beyincik W_in'den hızlı uyum sağlar, çapa + δ_max norm topu + η_in üst sınırı. 500 ms gecikmeli hatayla öğrenme sinyali zayıf olabilir.
- **Sıra ve karar kapıları:** (1) etiketsiz kontroller (v2-L) val'de; (2) v2-W val — B'yi geçmiyorsa duygu kapısı anlamsız, kullanıcıya dönülür; (3) beyincik + duygu (v2-D, v2-C) val; (4) rapor seed'leri test, Wilcoxon.
- **Kullanılmayanlar:** evrimsel eğitim (duygu hiperparametreleri için CMA-ES ileride düşünülebilir); W_rec çevrimiçi plastisitesi (kararlılık ve unutma riski).

### KR-045 — Karar kapıları 1–2: etiketsiz yeniden ölçekleme işe yarıyor, W_in kuralı yaramıyor → duygu-kapılı yeniden ölçekleme (kullanıcı seçimi)
- **Kapı 1, etiketsiz kontroller** (`runs/20261108-101801_v2_online_val_seeds100-101-102`, ayar seed'leri, val, okuma η = 1e-3): günler arası 4 Day-k oturumunun ortalaması A 0,02 → kanal yeniden ölçekleme R5 (τ 5 s) **0,19**, R30 0,16; Day-0 hedefli homeostaz 0,10; sabit hedefli homeostaz −0,08. Bedel: Day-0 / oturum içinde R5 −0,03…−0,05, R30 −0,01…−0,05. Day-0 hedefli homeostaz sabit hedefin oturum içi zararını gideriyor. Indy 0630 hiçbir varyantta düzelmiyor (kanal kimliği kaymış olmalı).
- **Beyincik kaymayı görüyor** (seed 100, Day-0 train'de ridge, val'de e_cer²): Loco Day-0 ×1,5, Day-k ×6,9 / ×5,0; Indy Day-0 ×1,9, 0630 ×3,0, 0131 ×1,85 (ayırt edilemiyor; x̄ varyansı 3 kat düşük).
- **Duygu sabitleri:** spesifikasyondaki a_s = 0,001 4 ms'de τ ≈ 4 s: Day-k artışı saniyeler içinde taban oluyordu. Zaman sabitleri ms ile: τ_fast 1 s, τ_slow 300 s; E_slow başlangıcı Day-0 train'in ayrılmış son 20 s'sindeki hata. Loco seed 100: a⁺ Day-0 0,05, Day-k 0,16–0,20 (ilk çeyrek 0,31–0,42).
- **Kapı 2, W_in kuralı** (seed 100, val, Day-k ortalaması): Loco B 0,044; W η_in 0,1 / 1 / 10: 0,048 / −0,22 / −0,93; Indy 0131 B 0,07, W 0,1 0,15, W 1 −0,12. 500 ms gecikmeli, okuma ağırlıklarıyla yayınlanan hata girişi yeniden eşlemek için fazla gürültülü. Duygu kapısı korumada işe yarıyor (η_in 10, Day-0: W 0,39, D 0,65) ama Day-k'de kazanç yok.
- **Karar (kullanıcı, 2026-11-08):** duygunun açtığı giriş uyumu etiketsiz kanal yeniden ölçeklemesinin hızı olur (§12.14): λ_norm(t) = λ_calm + (λ_surp − λ_calm)·max(0, a). KV4'e λ_norm regülatörü, KV6'ya istisna eklendi. W_in kuralı varsayılan kapalı. Yeni kontrol v2-R (eşlenmiş sabit hızlı yeniden ölçekleme); v2-C λ_norm dizisini de karıştırır.

### KR-046 — Karar kapısı 3: kapalı döngü söner → kalıcı sürpriz sensörü (kullanıcı önerisi)
- **Kapı 3** (`runs/20261108-111118_v2_v5_val_seeds100-101-102`, ayar seed'leri, val, η_0 = 5e-4): duygu-kapılı kapalı döngü (beyincik hedefi yeniden ölçeklenmiş x̄, uyarlanan E_slow) eşlenmiş sabiti ve karıştırılmışı geçmedi. Day-k: G60/10 0,107, Rm60/10 0,116, Cg60/10 0,111; R5 0,180. Sebep: ölçek düzeldikçe beyincik hatası ve sürpriz söner, yeniden ölçekleme yavaşlar (kendini kapatan döngü); uyarlanan E_slow yeni günü kısa sürede "normal" sayar.
- **Öneri (kullanıcı, 2026-11-08):** beyincik hedefi ham (Day-0 z-skorlu) girdi ve W_cer çevrimiçi donuk; E_slow tabanı Day-0'da sabit ve sürprize kanal ortalama / varyans sapması eklensin; ölçekleme hızı arousal ile kapılansın (düşükken donuk, yüksekken R5).
- **Uygulama (§12.14, `persist` config):** sensör = A'nın yolundan (izleme yolu) ham hedefli, donuk Day-0 beyinciği + girdi sapması δ(t) (kanal EMA ortalaması / varyansı, τ_d 10 s, Day-0 train'e Gauss KL). Birleşim ε² = max(s_cer, δ/δ_0); E_fast τ 5 s, taban 1 sabit. Kapı h = clamp((a − 0,3)/0,3, 0, 1); λ_norm τ = ∞ (sakin) → 5 s (h = 1). Sakinken (1 − h) oranında τ 30 s ile Day-0 referansına dönüş.
- **Teşhisler:** δ_0 = Day-0 train'in son 120 s ortalamasıyken Day-0 val tabanın 1,7–2,7 katıydı (kapı ilk günde %26–64 açık) → δ_0 = Day-0 train boyunca en büyük δ (tolerans zarfı): Day-0 val zarfın 0,12–0,43 katı, Day-k 1,5–16 katı. Dönüş olmadan ilk gündeki kısa açılmalar kaymayı kalıcı yapıyordu (Indy Day-0 0,754; dönüşle 0,775).
- **Sonuç** (`runs/20261108-144719_v2_v5_val_seeds100-101-102`, η_0 = 1,5e-3, ayar seed'leri, val, iki primat):

  | Koşul | Day-k | Day-0 | Tüm günler | Oturum içi |
  |---|---|---|---|---|
  | B | 0,020 | 0,743 | 0,261 | 0,708 |
  | R5 | 0,201 | 0,707 | 0,370 | 0,685 |
  | R30 | 0,165 | 0,719 | 0,350 | 0,709 |
  | Pm (sensör) | 0,167 | 0,744 | 0,359 | 0,713 |
  | Pf (Pm + g, η(t)) | 0,191 | 0,744 | 0,375 | 0,716 |
  | O (gün bilgisiyle üst sınır) | 0,201 | 0,744 | 0,382 | 0,707 |

- **Kapı davranışı:** Day-0'da %1–3 açık (≈ 130. s, tüm seed'lerde aynı an); Loco Day-k 1. s'de, tüm gün; Indy 0630 5. s (%97); 0131 31. s (%62). Yalnız beyincik 0131'i hiç yakalamıyor (s_cer 0,96 ≈ Day-0 0,94): hatası hızlı dalgalanmalarca baskın, ılımlı ölçek kaymasını görmüyor.
- **Ayrıştırma** (`runs/20261108-140542_…`, `runs/20261108-143041_…`, η_0 = 5e-4): Pm − yalnız sapma +0,002; izleme yolu − kendi yolu +0,001 (geri besleme döngüsü yok). Pf − Pm +0,023 (12/12), ama duygusuz sabit 3·η_0 − Pm +0,019 (12/12) ve Pf − sabit 3·η_0 +0,004 → Pf'nin kazancı η'nın zamanlamasından değil düzeyinden.
- **Geç pencere** (`runs/20261108-150112_…`, her dilimin ilk 35 s'si atılmış): tüm günler Pm 0,385, R5 0,377, O 0,389; 0131 Pm 0,498, R5 0,526. Kayıp tespit gecikmesinden: 0131 val dilimi 83 s, gecikme 31 s.
- **Karar:** duygu "bugün Day-0 değil" algılayıcısı olarak çalışıyor: ilk günü koruyor (Pm − R5 Day-0 +0,037, 6/6), Day-k'nin çoğunda üst sınıra eşit; kısa dilim protokolünde tüm günlerde R5'in −0,011 gerisinde (10/18). Pm, V5 kapanışı ve V6'da yeniden ölçekleme sensörü olarak kalır. Okuma tarafındaki duygu etkisi (Pf ≈ sabit yüksek η) KR-047'de yeniden tasarlandı.

### KR-047 — Dinamik duygu: gaz, fren, çapa gevşetme ve konsolidasyon (kullanıcı önerisi)
- **Bağlam:** kalıcı sürpriz yalnız açılıyor, hiç kapanmıyor; η'yı modüle eden Pf sabit 3·η_0 ile aynı (KR-046). Kullanıcı önerisi (2026-11-08): (1) arousal iç (yeniden ölçeklenmiş) beyincik hatası ve 5 başlığın uyuşmazlığından; (2) valens hatanın türevi: hata düşüyorsa η yavaşça kısılsın, ΔW ile hata artıyorsa fren (η → 0, çapa sıkılaşsın); (3) arousal yüksek ve dominans düşükken çapa gevşesin, rahatlamada çapa yeni ağırlıklara taşınsın (konsolidasyon).
- **Tasarım (onaylı plan, teşhis tablosuyla; ARCHITECTURE.md §12.6, §12.7):**
  - Valens ve dominans 500 ms gecikmeli okuma hatası e_v'den (kullanıcı seçimi); arousal etiketsiz.
  - Yazıldığı gibi valens = −arousal oluyordu (aynı E_fast / E_slow): arousal düzey (sabit Day-0 tabanı), valens eğilim (iki uyarlanan EMA'nın farkı), dominans e_v düzeyi yapıldı.
  - "Hata artıyor → fren" yeni günün başında da tetiklenirdi: fren ve konsolidasyon son konsolidasyondan beri öğrenmeyle (m = ‖W − W_anc‖ / (δ_m‖W_0‖)) çarpılır; W ≈ W_anc iken çalışmaz.
  - η = η_0(1 + α_η·a⁺)(1 − ρ_v·v⁺)(1 − b), α = α_0(1 − a⁺·d⁻) + α_b·b, W_anc ← W_anc + λ_c·v⁺·m·(W − W_anc).
- **Teşhis 1b: sabit η taraması** (`runs/20261108-165735_v2_v5_val_seeds100-101-102`, Pm, η_0 = 1,5e-3, ayar seed'leri, val): 1× / 3× / 10× η_0 → Day-k 0,167 / 0,180 / −0,346, Day-0 0,744 / 0,735 / 0,662, oturum içi 0,713 / 0,709 / 0,632; 30× ıraksıyor (NaN). Gecikmeli NLMS 3×'in üstünde kararsız; 3× sonraki günlerde kazandırıp ilk günde kaybettiriyor → η'yı yalnız gerektiğinde açmak için alan var.
- **Teşhis 1a: arousal kaynakları** (seed 100, val, donuk okuma): başlık uyuşmazlığı u (Day-0 tabanına göre) ilk günde ort. 0,49–0,56 (medyan 0,01–0,02), sonraki günlerde 0,01–0,22; el hızıyla r = 0,76–0,81. Yeni günde model hızı çözemiyor ve başlıklar aynı sabite yakın çıktı veriyor: u kaymada **düşüyor**, hareketi gösteriyor. İç beyincik hatası her yerde Day-0'ın 0,83–1,07 katı (yeniden ölçekleme girdiyi normal gösteriyor). Okuma hatası q ise sonraki günlerde ilk günün 3–9 katı.
- **Taban düzeltmesi:** q_0 Day-0 train sonundan alınınca ilk gün val hatası tabanın ~5 katıydı (model train'e fazla uyuyor) ve dominans her yerde doyuyordu → u_0, q_0 Day-0 val diliminden (oturum içinde kendi val'i; donuk model; `v6.baseline_split: val`). Test koşularında test diliminden ayrı; val ayarında değerlendirilen dilimle aynı (yalnız iki skaler).
- **Arousal kaynağı (ayar):** teşhis 1a'ya göre kullanıcının tanımı (internal) günü ayırmıyor; kalıcı sensör (sensor) ve ikisinin maksimumu val'de karşılaştırıldı (`DynSpec.a_mode`). Ayrıca "gaz yalnız dominans düşükken" seçeneği (`gas_dom`: gaz a⁺·d⁻).
- **Ayar 1** (`runs/20261108-173151_v2_v6_val_seeds100-101-102`, ayar seed'leri, val; tüm günler / Day-k / Day-0): kullanıcının tanımı D 0,346 / 0,147 / 0,742 (a⁺ Day-0 0,18, Day-k 0,00: ters); sensör arousal'ı Ds 0,370 / 0,182 / 0,746 (a⁺ 0,05 / 0,85; dominans +0,14 / −0,66); maks. Dx = Ds; gas_dom fark yok; valenssiz Ds_nv **0,397 / 0,224 / 0,744**. Valens τ 2 s / 20 s ile uzanma hareketlerinin gürültüsünü izliyor (±0,75 salınım; q çarpık olduğu için ilk günde bile ort. +0,2); fren yeni günde öğrenmeyi eski çapaya geri çekiyor (Indy 0630: Ds 0,025, Ds_nv 0,144).
- **Ayar 2** (`runs/20261108-181814_v2_v6_val_seeds100-101-102`; taban Dn = sensör arousal'ı, gaz α_η = 2, çapa gevşetme, g, valens kontrolü yok; tüm günler):

  | Varyant | Tüm günler | Day-k | Dn − varyant (Wilcoxon, n = 18) |
  |---|---|---|---|
  | **Dn** | **0,397** | **0,224** | — |
  | gevşetmesiz | 0,375 | 0,191 | +0,022 (15/18, p = 0,001) |
  | gazsız | 0,383 | 0,203 | +0,014 (10/18, p = 0,14) |
  | g kapısız | 0,395 | 0,221 | +0,002 (13/18, p = 0,06) |
  | + yumuşak fren (τ 20 s) | 0,382 | 0,201 | +0,015 (12/18, p = 0,03) |
  | + konsolidasyon | 0,398 | 0,225 | −0,001 (5/18, p = 0,25) |
  | + rahatlamada η kısma | 0,396 | 0,222 | +0,001 |
  | gaz 10·η_0, frensiz | 0,278 | 0,046 | +0,119 (18/18) |
  | gaz 10·η_0, valens freniyle | 0,365 | 0,174 | +0,033 (13/18) |

  Kontroller (Dn − X, tüm günler): C_Dn (karıştırılmış) +0,003 (11/18, p = 0,09), P_Dn (oturum başına eşlenmiş sabit + aynı sensör) +0,006 (13/18, p = 0,016), Pg (tüm akışlarda eşlenmiş sabit η = 2,88e-3, α = 6,8e-5 + sensör) +0,024 (16/18, p < 0,001), Pm3 +0,033 (18/18), R5 +0,027 (14/18, p = 0,07), O +0,015 (12/18, p = 0,25). Day-0'da Dn = Pm (0,744); R5'ten +0,037 (6/6).
- **Yorum:**
  - Kazanç günü algılamaktan geliyor: sensör "bugün Day-0 değil" dediğinde okuma gazı (≤ 3·η_0) ve çapa gevşetme birlikte açılıyor (gevşetme +0,022, gaz +0,014). Gün içi zamanlamanın payı küçük (C'ye +0,003, P'ye +0,006).
  - Oturum başına eşleme (v2-B, v2-P) günün bilgisini kontrole sızdırıyor; günler arası eşlenmiş sabit (Pg) bunu ayırıyor.
  - Valensin freni gerçek bir koruma yapıyor ama yalnız aşırı gazda: 10·η_0'da frensiz ıraksama 0,278 → frenle 0,365. Ölçülü gazda öğrenmeyi yavaşlatıyor. Konsolidasyon nötr.
  - g kapısı (alt-popülasyon kapılaması) nötr; elektrot kaybında zararlı (kayıp sonrası R² −0,013, 5/6; sensör açılınca g okumanın girdisini ölçekliyor).
- **Karar (V5 kapanışı):** v2-D = Dn (önceden belirlenen ölçüt: tüm günler + oturum içi val R²; eşitlikte basit olan → konsolidasyonsuz). `configs/v2_v6.yaml`: arousal = sensör, gaz α_η = 2, gevşetme, g, fren / konsolidasyon / kısma kapalı. Kullanıcının üç kuralı yazıldığı gibi (D_user), valensli sürüm (D_val), g'siz (D_ng) ve fren karşılaştırması (D_g9, D_g9v) V6 testinde ayrıca raporlanır. V6 kontrolleri: v2-B, v2-P, v2-C (oturum başına eşlenmiş) ve Bg, Pg (günler arası eşlenmiş).
- **İzler:** `docs/figures/v5_traces_indy_seed100.png`, `v5_traces_loco_seed100.png` (Dn ve kullanıcının tanımı D; sensör, λ_norm, arousal, valens / dominans, η, α, c / b), `v5_brake_g9_seed100.png` (10·η_0'da fren).

### KR-048 — Faz V6 sonuçları: D > B ve D > P destekleniyor, D > C desteklenmiyor; elektrot kaybında sürekli yeniden ölçekleme daha iyi
- **Koşu:** rapor seed'leri 0–4, test, Indy + Loco, `configs/v2_v6.yaml`, `runs/chain_v6.sh` (her primat × seed ayrı süreç, hiçbiri çökmedi); V4 testiyle aynı checkpoint'ler. Birleşik tablo `runs/v6_summary/table_v6.md` (kopyası `docs/v6_results.md`), koşu klasörleri `runs/20261108-190451_…` … `runs/20261108-204343_…`. Birim (oturum, seed): Day-k n = 20, tüm günler n = 30, oturum içi ve elektrot n = 30.
- **Özet (ort.):**

  | Koşul | Day-k | Tüm günler | Day-0 | Oturum içi | Elektrot: kayıp sonrası | Toparlanma s |
  |---|---|---|---|---|---|---|
  | A | −0,066 | 0,211 | 0,766 | 0,726 | 0,493 | 27,2 |
  | v2-B (Bm_D) | 0,039 | 0,284 | 0,773 | 0,731 | 0,545 | 22,6 |
  | R5 | 0,251 | 0,413 | 0,738 | 0,704 | **0,652** | **11,2** |
  | Pm | 0,211 | 0,398 | 0,773 | 0,730 | 0,606 | 17,6 |
  | Pm3 | 0,232 | 0,411 | 0,771 | 0,724 | 0,608 | 17,2 |
  | O | 0,251 | 0,425 | 0,773 | 0,731 | 0,532 | 25,8 |
  | Pg | 0,240 | 0,418 | 0,775 | 0,729 | 0,612 | 17,7 |
  | v2-P (P_D) | 0,272 | 0,439 | 0,773 | 0,729 | 0,610 | 17,6 |
  | v2-C (C_D) | 0,277 | 0,443 | 0,775 | 0,730 | 0,608 | 16,6 |
  | **v2-D** | **0,279** | **0,444** | 0,775 | 0,730 | 0,604 | 17,5 |
  | D_ng (g'siz) | 0,275 | 0,441 | 0,774 | 0,729 | 0,605 | 17,9 |
  | D_user (kullanıcının üç kuralı) | 0,187 | 0,384 | 0,779 | 0,731 | 0,604 | 17,7 |
  | D_val (sensör + valens) | 0,229 | 0,411 | 0,774 | 0,729 | 0,604 | 18,2 |
  | D_g9 / D_g9v (10·η_0, frensiz / frenli) | 0,120 / 0,201 | 0,339 / 0,392 | 0,775 / 0,774 | 0,727 / 0,728 | 0,547 / 0,586 | 21,1 / 18,3 |

- **Ana iddia (kesin Wilcoxon, Holm üç karşılaştırma üzerinde):**
  - D > v2-B: Day-k +0,240 (20/20, p_Holm < 0,001), tüm günler +0,161 (30/30). **Destekleniyor.**
  - D > v2-P: Day-k +0,007 (16/20, p_Holm = 0,0008), tüm günler +0,005 (26/30, p_Holm < 0,001). **Destekleniyor ama etki küçük.**
  - D > v2-C: Day-k +0,002 (12/20, p = 0,097), tüm günler +0,001 (19/30, p = 0,064). **Desteklenmiyor**: gün içi zamanlama kazancın kaynağı değil.
  - Elektrot kaybında yön ters: D − C −0,004 (5/30), D − P −0,007 (7/30); toparlanmada fark yok.
  - Oturum içinde fark yok (|fark| ≤ 0,001).
- **Ek karşılaştırmalar (D − X):** Pg (günler arası eşlenmiş sabit) Day-k +0,039 (20/20); Pm3 +0,047 (20/20); R5 Day-k +0,028 (15/20, p = 0,25), tüm günler +0,031 (25/30, p = 0,023), Day-0 +0,037 (10/10); O tüm günler +0,019 (25/30, p = 0,023); kullanıcının üç kuralı D_user Day-k +0,092 (20/20); valensli D_val +0,050 (20/20). Fren aşırı gazda koruyor: D_g9v − D_g9 Day-k +0,081.
- **Oturumlar:** Indy 0630'da yalnız D toparlıyor (0,136; diğerleri ≤ 0,044; gaz + gevşetmeyle okuma kanal kimliği kaymasını kısmen öğreniyor). Indy 0131'de R5 / O 0,599, D 0,472: sensör tespit gecikmesi (KR-046) testte de bedel. Loco 0301 D 0,184, R5 0,114.
- **Oturum içi** (primat ortalaması): Indy D 0,750 (A 0,752), Loco D 0,710 (A 0,701); NeuroBench SNN 0,593 / 0,568. **KV7:** Indy bantta; Loco hızlı / yavaş 0,016 / 0,017 (bant altı, V3'ten beri raporlanıyor).
- **Elektrot kaybı:** sürekli yeniden ölçekleme (R5) en iyi (0,652, 11 s): ölü kanalın varyansı 0'a gidince x' kanalın Day-0 ortalamasına iner ve kanal nötr olur. Sensörlü koşullar (Pm, P, D) sapmayı fark edene kadar gecikiyor (≈ 17–18 s, 0,60–0,61). Sensörsüz okuma uyumu (B) zayıf (0,532). 5 s'lik kayan pencere R²'si durgun anlarda çok negatif olabildiği için toparlanma süresi gürültülü (std ≈ 15 s).
- **Sonuç:** duygu sistemi "ne zaman uyum sağla" anahtarı olarak günler arası kaymada sabit kurallardan (B, P, Pg, Pm3, R5) iyi ve ilk günü koruyor. "Her an ne kadar öğren" ayarlayıcısı olarak (C ile aynı) katkısı yok. Kullanıcının iç arousal / valens kuralları sensörlü D'nin altında kalıyor; valensin freni yalnız aşırı öğrenme hızında koruyucu. Elektrot kaybında sensörlü kapı, sürekli açık ölçeklemenin gerisinde.
- **Grafikler:** `docs/figures/v6_traces_indy_test_seed0.png` (D ve C izleri), `v6_recovery_indy_seed0.png`, `v6_recovery_loco_seed0.png` (kayan R², kayıp anı kesikli çizgi).
- **Yeniden değerlendirme (KR-049, oturum birimli):** `results/v6/table.md`. Day-k'de 4 oturumla kesin Wilcoxon'un ulaşabileceği en küçük p 0,125; D − Bm_D 4/4 oturum (+0,240, %95 GA [+0,154; +0,330]), D − P_D 4/4 (+0,007, [+0,003; +0,010]), D − C_D 2/4 (+0,002, [−0,001; +0,006]), D − R5 3/4 (+0,028, [−0,077; +0,114]); Holm sonrası hiçbiri anlamlı değil. Yukarıdaki "destekleniyor" ifadeleri (oturum, seed) birimine dayanır ve sahte tekrar içerir; geçerli okuma: **D > B'nin etki büyüklüğü büyük ve tutarlı, D > P küçük ama tutarlı, D > C ve D > R5 belirsiz.** Toparlanma (Kaplan–Meier medyanı): R5 8,1 s, D 9,6 s, P_D 8,8 s, A 13,5 s (4/30 sansürlü).

### KR-049 — Hakem raporu ve V7: BOCPD sensörü, ölü kanal, Degenhart, sönümlü ReFIT, augmentation; oturum birimli istatistik, test dışı ayar, v1 kaldırıldı
- **Bağlam (2026-11-09):** Dış değerlendirme: (1) Wilcoxon birimi (oturum, seed) sahte tekrar; (2) ayar oturumları (indy_20170131_02, loco_20170215_02) Day-k test oturumları; (3) D ≈ C, D − R5 belirsiz, elektrot kaybında R5 üstün, "duygu / beyincik" metafor düzeyinde; (4) literatür karşılaştırması yaklaşık (bölme, model boyutu, verimlilik metrikleri yok; BioCAS 2024'te R² ≈ 0,70); (5) kayma literatürü tabanları eksik (Wiener/Kalman yeniden kalibrasyonu, ReFIT, Degenhart, NoMAD, ADAN); (6) Loco KV7, sansürlü toparlanma, Holm yalnız 3 karşılaştırmada. Yazılım: LICENSE yok, v1 ve v2 aynı ağaçta, `online_v5.py` tek blok, `Desicion.md` yazım hatası, sonuçlar yalnız yerel `runs/`'ta.
- **Karar (kullanıcı, 2026-11-09):** yeni iterasyon V7 = sönümlü ReFIT (hedefe yaklaştıkça sönüm), BOCPD (duygu arousal'ına aktarılan değişim olasılığı), önce Degenhart hizalaması (yetmezse NoMAD), ön-eğitimde kanal düşürme augmentation'ı ve ölü kanal dedektörü; hakemin yazılım maddeleri uygulanır. Ek seçimler: ayar için test dışı ek oturumlar; MIT lisansı; v1 `v1-final` tag'ine taşınıp master'dan kaldırılır.
- **Kurallar:** ARCHITECTURE.md §12.1, KV3, KV4, KV6, §12.8, §12.9, §12.11; yeni §12.15–§12.19 (değişiklik kaydı 2026-11-09).
- **Gerekçeler:**
  - ReFIT: gecikmeli LMS'te kararlı adım gecikmeyle küçülür (Long, Ling, Proakis 1989); gerçek BCI'da hız etiketi yok, niyet etiketi standart (Gilja vd. 2012; Jarosiewicz vd. 2015, 42 gün açık kalibrasyonsuz). Gecikme 0 olunca η gazının etkisi ölçülebilir. Tanı (yalnız etiket, test oturumlarının val diliminde, ayar için kullanılmadı): gerçek hız büyüklüğüyle kurulan niyet etiketinin hıza R²'si Indy 0131 0,71, Loco 0215 0,67 (r_d 20 mm).
  - BOCPD: EMA'lar kanıtı unutuyor, δ_0 keyfî zarf; Bayesçi koşu uzunluğu kanıtı biriktirir ve a = 1 − P(Day-0 rejimi) doğrudan yorumlanabilir bir olasılık (hakemin 3. maddesi: iddia istatistiksel nicelik üzerine).
  - Ölü kanal: KR-048'de R5'in elektrot kaybındaki üstünlüğü ölü kanalın nötrleşmesinden; sensörlü kapı bunu gecikmeyle yapıyordu. Poisson sessizlik testi kanal başına, etiketsiz.
  - Degenhart: Indy 0630'da (kanal kimliği kayması) tüm yöntemler ≤ 0,14; ölçekleme kimlik değişimini düzeltemez. Kanal uzayına geri yansıtıldı (omurga x_norm görür); risk: yeniden kurulan kanallar özel varyans taşımaz.
  - Augmentation: Sussillo vd. 2016 (geçmiş veri + sentetik bozulma ile dayanıklı dekoder).
  - İstatistik: birim oturum; (oturum, seed) yalnız ek bilgi. Holm birincil ve tüm ailede. Toparlanma Kaplan–Meier.
- **Ayar oturumları** (Zenodo 583331, NeuroBench'te yok; md5 Zenodo API'sinden): Indy 20160624_03, 20161014_04, 20170127_03 (Day-0'dan +2, +114, +219 gün; test +8, +223); Loco 20170213_02, 20170217_02, 20170227_04 (+3, +7, +17; test +5, +19). Day-0 modeli ayar ve testte aynı.
- **Kod:** `src/v2/{intent,changepoint,dead_channel,align,augment,drift,stream_spec,metrics}.py`, `src/data/primate.py::load_task_state`, `experiments/v2_v7.py`, `experiments/v2_baselines.py` (GRU tabanı v1 `ceiling.py`'den), `configs/v2_v7.yaml`, `configs/v2_pretrain_v7.yaml`, `scripts/download_primate.py --only tune`, `scripts/make_tables_v2.py` (oturum birimli, `--export`), `results/v6/`. Testler: `tests/v2/test_v7.py`, augmentation ve ayar / test ayrımı testleri.
- **Duman koşusu** (`runs/20261109-233437_v2_v7_test_val_seeds100`; V6 Indy Day-0 checkpoint'i, seed 100; yalnız kodun çalıştığını görmek için, sayıları ayar ya da karar için kullanılmaz): betik uçtan uca çalışıyor. **Sorun (yalnız Day-0 train'den):** BOCPD tavlama kalibrasyonu başarısız. Day-0 train'in ayrılmış son %20'sinde yanlış alarm oranı en küçük τ_T = 0,01'de bile %93. Sabit Gauss "Day-0 rejimi" aynı oturumun sonraki dilimini açıklayamıyor (oturum içi yavaş kayma). Sonuç: arousal her oturumda ≈ 1 (Day-0 dahil), sensör günü ayırmıyor. Tasarım değişikliği gerekiyor (§12.16, kullanıcı onayıyla).
- **Açık:** V7 koşuları (ayar oturumlarının indirilmesi, augmentation'lı ön-eğitim, ayar, test). Wiener / Kalman yeniden kalibrasyon tabanı ve NeuroBench verimlilik metrikleri (işlem sayısı, bellek) bu fazda yok; ayrı iş. Test oturumu sayısı NeuroBench'le sınırlı (Day-k = 4); genişletilmiş test kümesi önceden tanımlanırsa ayrı KR.

### KR-050 — BOCPD tek boyutlu skor ve Day-0'a dönüş (CR); tonik / fazik iş bölümü, fazik kol kopya oranıyla
- **Bağlam (2026-11-10):** KR-049 duman koşusunda BOCPD Day-0 ayrılmış diliminde en küçük tavlamada bile %93 yanlış alarm verdi. Kullanıcı beyinciğin katkısını BOCPD ile birlikte ölçmek istedi (önceki oturumdaki "seri bağlama" önerisi: BOCPD donuk beyincik artığını izlesin). Teşhis yalnız Day-0 train/val ve ayar oturumlarında (test yok), V6 Day-0 checkpoint'leriyle.
- **Teşhis 1 — beyincik ne öğreniyor** (`scripts/diagnose_cer_bocpd.py`, seed 100, `runs/20261110-113442_*`, `runs/20261110-114115_*`): efference copy katkısı Indy −%0,7, Loco %0,0 (beyincik bir girdi öngörücüsü); 4 ms ufukta bugünkü beyincik "x̄(t) kopyası"ndan 9,2× / 5,2× kötü. Indy'de Day-k'de beyincik hatası *azalıyor* (0,46–0,70×), çünkü ateşleme düşüyor (ort. sayım 0,084 → 0,054 → 0,042 → 0,037) ve Day-0 ölçeğiyle kodlanan girdinin varyansı yarıya iniyor. Elektrot kaybını beyincik görmüyor (AUC ≈ 0,5). Day-k'yi en iyi ayıran komut → sinyal modeli (M3).
- **Teşhis 2 — BOCPD** (`scripts/diagnose_bocpd_models.py`, `runs/20261110-124414_diag_cer_bocpd_seeds100`): kaynak (ham x, beyincik artıkları, AR(1), FA gizil) değiştirmek kalibrasyonu düzeltmedi (ayrılmış dilim YA %43–98). Sebepler: (i) dönüşsüz Day-0 rejimi — a = 1 − π_D yalnız artabiliyor, hazard tek başına 600 s'de a ≈ 0,63; (ii) 96–192 kanalın bağımsız çarpımı. Unutmalı simetrik Day-0 (A) tek başına yetmedi; tek boyutlu skor (C) Indy'de yetmedi; **tek boyut + Day-0'a dönüş (CR)** her kaynakta kalibre oldu. Üretim koduyla (`scripts/diagnose_bocpd_cr.py`) seed 100–102'de 12/12 kalibre; Day-0 val YA (p_0 0,5): x %2,0 / %2,7, ar1 %0 / %0,5, cer_mon %1,9–9,7 / %3,8–5,4 (Indy / Loco). Loco Day-k tespiti 0,86–0,99 (ilk tespit ar1 8–11 s, cer_mon 4–6 s); Indy'nin +2 ve +114 gün oturumları hiçbir kaynakta yakalanmıyor, +219 gün 0,64–0,90. p_0 0,9 tespiti ~2× hızlandırıyor ama Indy Day-0 val YA'yı artırıyor (x %14,6) → varsayılan 0,5, ayarda karşılaştırılabilir.
- **Teşhis 3 — fazik kol** (`scripts/diagnose_phasic.py`, `runs/20261110-164836_diag_phasic_seeds100*`): ‖e‖²/ε²_0 Indy Day-k'de a⁺ 0,00 (KR-047'deki ters davranışın sebebi). Kopya oranı (EMA ‖e‖² / EMA ‖Δx̄‖²) / r_0: donuk beyincikle Day-0 val a⁺ 0,02 / 0,03, Indy Day-k başı 0,24 / 0,25 / 0,59; plastik η_cer 1e-3 ile Day-0 ≈ 0, Loco Day-k başı 0,34–0,39 → sonu 0,06–0,13 (söner), Indy'de ilk 30 s içinde uyum (η_cer ızgarası ayarda). Yerel enerji (N2) ve kanal varyansı (N3) normalizasyonları Day-0'da yanlış sürpriz verdi. Seed 101–102'de (`runs/*_diag_phasic_seeds101-102*`) aynı örüntü; η_cer 3e-4 (başlangıç değeri): Day-0 val a⁺ 0,008 / 0,010, Day-k başı Indy 0,12–0,24 → sonu 0,00–0,14, Loco 0,53–0,67 → 0,11–0,25 (sönme 19–25 s).
- **Karar (kullanıcı onayı, 2026-11-10):** §12.16 CR (tek boyutlu skor y = ln(ort z² + ε), Day-0'a dönüş p_0); kaynak config'ten (ar1 ana, cer_mon karşılaştırma; seçim kuralı ayar oturumlarında D7 Day-k R², fark < 0,005 ise Day-0 val YA). Yeni §12.20: tonik arousal (BOCPD) → α (gevşetme), λ_norm kapısı; fazik arousal (plastik beyincik, kopya oranı) → η gazı, g. Ana D7 değişmedi (a_mode = sensör); beyincik ailesi D7_split, D7_ph0 (fazik kapalı), D7_N0 (eski normalizasyon) ve geçiş 5 (BOCPD öteki kaynakla) ikincil, keşifsel aile.
- **Kurallar:** ARCHITECTURE.md §11 (2026-11-10), KV4 notu, §12.9, §12.11, §12.16, yeni §12.20.
- **Kod:** `src/v2/changepoint.py` (ScoreRef, fit_score_ref, block_scores, dönüşlü 1-B BOCPD, kaynaklar), `src/v2/affect.py` (set_internal, update_arousal(d1), routed_controls), `src/v2/stream_spec.py` (DynSpec.a_mode 3, ph_norm, ph_on; DynBase.r0, d0; V7Inputs.w_b), `src/v2/online_v5.py` (BOCPD kaynağı, izleme yolu W_b, kopya oranı, iş bölümü, e2 / d1 çıktıları, collect_streams, monitor_residual_blocks; dyn_baseline_stream r_0, d_0), `experiments/v2_v6.py` (dyn_cond over), `experiments/v2_v7.py` (kaynak başına referans, beyincik ailesi, geçiş 5), `configs/v2_v7.yaml` (bocpd.source / reentry_p0 / score_eps / mon_*, v7.alt_sources / phasic / cer_family). İlk kanal başına BOCPD teşhis için `scripts/_bocpd_channel.py`'de. Testler `tests/v2/test_v7.py` (+9; CPU'da 137 geçti, GPU graf testleri zincir bitince).
- **Açık:** GPU graf / eager eşitlik testleri ve tek oturumluk V7 dumanı (GPU ayar zinciri bitince); η_cer ve p_0 ayar koşusunda.

### KR-051 — Faz V8: çoklu-gün omurgası, hayvan başına oturum rolleri, ikinci veri seti (Dryad)
- **Bağlam (2026-11-11):** Dış öneri: Day-0'da eğitilip dondurulan omurga Day-k'de çöküyor (A = −0,066), çünkü tek günün kanal profilini ezberliyor; birden çok günle eğitilirse sonraki günlerde daha az afallar. Kullanıcı bunu augmentation'dan bağımsız, gerçek günlerle ve sızıntısız bir bölmeyle test etmek; Indy ve Loco'yu ayrı tutmak; ikinci bir veri setiyle doğrulamak istedi. Not: A'nın −0,066'sı uyumsuz durum; aynı omurgada D 0,279'a çıkıyor, yani omurga "anlamsız" temsil üretmiyor. Bu bir hipotez testidir.
- **Veri (doğrulandı):** Zenodo 583331 (CC-BY-4.0) Indy 37 oturum (Day-0'dan önce 7), Loco 10 (eski Day-0 ilk kayıt). Dryad xd2547dkt (CC0): Chewie 10, Mihili 6, Han 5, Lando 3 oturum; yalnız el konumu, sıralanmış birimler; iç yapı denetlenecek.
- **Karar (kullanıcı onayı, 2026-11-11):** (1) Hayvan başına kapalı kutu. (2) Roller ÖN < Day-0 < AYAR / TEST / EK, kodda zorunlu (`check_roles`). (3) ÖN, Day-0 istatistikleriyle kodlanır. (4) İki kol S / M, aynı augmentation ve donanım; V7 ailesinin tamamı. (5) Loco V8 Day-0 = 2017-02-14 (kullanıcı seçimi; V6/V7 Loco ile doğrudan karşılaştırılmaz). (6) Indy TEST: 2 NeuroBench + 6 EK (0627, 0916, 1006, 1027, 1207, 20170124; sonuçlardan önce sabit). (7) Dryad'dan dört maymun (kullanıcı seçimi), ayarsız; Han / Lando ayrı satır. (8) Dryad hızı konumun parça içi merkezî farkı.
- **Kurallar:** ARCHITECTURE.md §11 (2026-11-12), KV6, §12.8 (Aşama 1b), §12.9 (S / M), yeni §12.21.
- **Kod:** `src/v2/data.py` (`session_roles`, `check_roles`, protokol `ext`), `src/data/trialdata.py` (hız türevi; Dryad yükleyicisi denetimden sonra), `experiments/v2_pretrain.py` (`multiday`), `src/v2/train.py` (optimizer yalnız eğitilebilir parametreler), `experiments/v2_v7.py` (`--ckpt-stage`, `--protocol ext`, `backbone`), `scripts/make_tables_v2.py` (`--backbones`), `scripts/audit_sessions.py`, `scripts/download_primate.py` (`--only pre | ext`), `configs/v2_v8.yaml`, `configs/v2_pretrain_v8.yaml`, `notebooks/v8_*`.
- **Açık:** ~~denetim sonucu~~ (ÖN kanal uyumu KR-052 ile kapandı; Dryad yapısı KR-053, ertelendi); `multiday.finetune` seçimi (AYAR); Dryad rol tablosu (KR-053).

### KR-052 — Indy ÖN: Day-0'ın 96 M1 kanalı ada göre seçilir
- **Bağlam (2026-11-13, V8 Adım 0 denetimi):** Indy'nin 7 ÖN oturumu (2016-04-07 … 04-26) 192 kanal, Day-0 (2016-06-22) ve sonrası 96 kanal; kanal sayısı farklı olduğu için `multiday` eğitimi koşamaz. Loco'nun 10 oturumunun kanal düzeni Day-0 ile aynı.
- **Teşhis (Colab, `chan_names` + kanal oranı):** ÖN adları `M1 001 … M1 096`, ardından `S1 001 … S1 096`; Day-0'ın 96 adı ÖN'lerin ilk 96 kanalıyla birebir ve aynı sırada (7/7). M1 bloğunda sessiz kanal 4–7 (Day-0 ve sonrası 0–8), S1 bloğunda 13–45. ρ(Day-0) M1 bloğunda 0,29–0,51 (taban: +2 gün 0,73; +86 gün 0,59; +219 gün 0,33). 04-11 oturumlarında S1 bloğunun ρ'su (0,37) M1'inkinden (0,29) yüksek: oran profili korelasyonu kanal kimliği için kaba; karar kanal adına dayanır.
- **Karar (kullanıcı onayı, 2026-11-13):** Seçenek a — her oturumdan hayvanın Day-0'ının kanal adları, Day-0 sırasıyla alınır (Indy ÖN: S1 atılır). Ad eksik ya da tekrarlıysa hata (sessiz indeks dilimlemesi yok). Seçenek b (Indy ÖN'lerini çıkarmak, Indy'de kol M yok) reddedildi.
- **Kod:** `configs/v2_v8.yaml` `data.align_channels: true`; `src/v2/data.py` `align_channels` (`load_v2_session` içinde); `src/data/primate.py` önbelleğe `chan_names` yazar, `add_channel_names` eski önbelleklere ekler (`scripts/add_channel_names.py`); `scripts/audit_sessions.py` ρ'yu ada göre eşlenen kanallarda hesaplar, Dryad struct'larını çözer; `notebooks/v8_veri.ipynb` adım 4b. Testler `tests/v2/test_v0_data.py`.
- **Yan bulgu:** Indy TEST `indy_20160630_01` (+8 gün) ρ = 0,21, komşuları 0,62–0,73; o oturumda kanal tarafında değişiklik olabilir, sonuç yorumunda not edilir.
- **Doğrulama (2026-11-14, Colab denetimi yeni kodla):** Indy ÖN 7/7 `Day-0 ⊂ (192 → 96, ada göre)`, ρ(Day-0) 0,29–0,51; Loco 10/10 aynı düzen, ρ 0,51–0,76. EK `indy_20170124_01` ρ ≈ 0,00 (yan bulguya eklenir). Zenodo kapısı geçti.

### KR-053 — Dryad dış doğrulaması ertelendi: Adım 0 bulguları teknik borç
- **Bağlam (2026-11-14, V8 Adım 0 denetimi, `results/v8/audit.md`):** Maymun başına ilk Dryad dosyası çözüldü (Chewie 20150630, Mihili 20140217, Han 20171127, Lando 20170731; 24 dosyanın 4'ü). Planın (KR-051 madde 8, PlanV8 Strateji 5) dört varsayımı tutmadı: (D1) `bin_size` 30 ms, veri deneme kesitli, oturum ~12–20 dk; `tau_mem_fast` 4–40 ms ve okuma τ'larının bir kısmı adımın altında kalır. (D2) Yalnız sıralanmış birimler (Chewie 44 birim / 30 elektrot, Mihili M1 44 / 33 + PMd 104 / 62, Han 23 / 22, Lando 46 / 39); elektrot kümesi günler arası sabit değil. (D3) Han ve Lando `LeftS1Area2` (somatosensoriyel). (D4) `pos` yok, `vel` hazır; hedef yalnız `tgtDir` (Chewie / Mihili radyan, Han / Lando derece), `vel` birimi bilinmiyor; §12.15 ReFIT'in istediği imleç ve hedef konumu yok.
- **Karar (kullanıcı, 2026-11-14):** Dryad kararları sonraya bırakıldı; bulgular teknik borç olarak kaydedildi (PlanV8 "Teknik borç: Dryad"). Indy / Loco V8 koşuları Dryad'ı beklemeden sürer. Dryad yükleyicisi, Dryad rol tablosu ve ARCHITECTURE.md §12.15 / §12.21 ekleri karar verilene kadar yazılmaz; KR-051 madde 8 (hız konum türevinden) Dryad için geçersiz.
- **Öneriler (onaylanmadı):** D1 30 ms'de koş, sapmayı raporla (ya da Dryad'ı V8'den çıkar); D2 sabit elektrot ızgarası, birimsiz elektrot 0; D3 Han / Lando ayrı satır; D4 konum = deneme içi `vel` integrali, hedef = R̂·yön(tgtDir), R̂ Day-0 train uç nokta medyanı.
- **Önce yapılacak:** kalan 20 dosyayla denetimin tekrarı (elektrot kümesi değişimi, Chewie 2015 / 2016 implantı); denetime `vel` büyüklüğü ve deneme sonu yer değiştirmesi (birim: cm mi mm mi).

## Faz V9 — donuk dünya modeli öğretmenli giriş uyumu

### KR-054 — Faz V9 mimarisi: G0 / G1 / G2 + Beyincik-WM, CUSUM → HMM sensör, gecikme telafili alt-uzay Kalman okuma, BF, V9-sim
- **Bağlam (2026-11-20):** V8 AYAR (seed 100–102, M kolu, Day-k R², Indy / Loco; kullanıcının V8 özeti, `docs/spike_v9_mimari.md` tablosu): R5 0,543 / 0,261 · D7 + gecikmeli gerçek etiket 0,503 / 0,264 · D7 0,444 / 0,220 · A 0,406 / 0,224 · B7 0,394 / 0,226 · G7 0,321 / 0,202. En güçlü bileşen etiketsiz ve kanal-yerel R5; etiketle küresel dağıtılan W_in kuralı çöktü (KR-045), BOCPD Indy'de 3 AYAR oturumunun 2'sinde kör (a ≈ 0,03), gecikmeli NLMS 3·η_0 üstünde ıraksadı (KR-047), ReFIT etiketi zayıf (gerçek hıza R² 0,44–0,75), Degenhart zararlı (G7 < A), konsolidasyon kapalı, sensör yanlışlıkla sakinleşince uyum ~40 s'de siliniyor. Kullanıcı bu tabloya karşı V9 mimari dokümanını yazdı (`docs/spike_v9_mimari.md`, ilk referans).
- **Karar (kullanıcı onayı, 2026-11-20):** dokümandaki mimari birebir uygulanır: (1) W_in matrisi donuk; giriş uyumu yalnız G0 (Day-0 / ÖN önselli Kalman moment izleme, R5'in yerine, her zaman açık), G1 (donuk Beyincik-WM'nin kanal artığıyla öğrenen 2C kanal kazancı / ofseti; log-det, gizil KL, çapa, pişmanlık sıfırlaması), G2 (FDR listesindeki / ölü kanalların WM tahminiyle doldurulması, kapılı düşük rank), H yalnız ablasyon. (2) Beyincik-WM: Day-0 train'de uydurulan q ≈ 8–20 boyutlu LDS + Poisson okuması, 16–20 ms adım, çevrimiçi donuk; v̂ efference copy'si açık döngüde çıkarılır. (3) Sensör: işaretli kanal CUSUM'ları (ortalama, quasi-Poisson oran, kazanç, WM skoru, kimlik, ölü) → yoğun / seyrek toplama, MD-FDR, projeksiyonlu dekoder sapması → yapışkan 4 durumlu HMM → eylem başına Bayes kapıları a*_m = C_m/(G_m + C_m). (4) Okuma: önce gecikme telafili NLMS, sonra alt-uzay Kalman (k ≈ 64 / başlık; rejime bağlı Q, Ω tekmesi, kaynak başına R, WoLF, OU çapası yalnız Day-0'ın pozitif kanıtıyla); η gazı kalkar. (5) Konsolidasyon BF (hızlı–yavaş bağlaşım; W0'a dönüş yalnız pozitif kanıtla), K3 geçildikten sonra. (6) Duygu sözcükleri dört istatistiğin adı (A_ton, Ω, V, Dom) + üç güven. (7) Degenhart çıkarıldı; ReFIT yalnız yön bileşeni / simülatör; g_fast / g_slow yalnız ablasyon. (8) Augmentation #14 (σ_g 0,3, küresel kazanç, ofset, kanal takası) M kolunda; V8 M ile paralel eğitilir, F5'te iki omurga karşılaştırılır. (9) Fazlar F0–F7, kapılar K0–K6, önceden kayıtlı geri dönüşler; kodun tamamı (F7 simülatör dahil) şimdi yazılır, faz kuralı koşu sırasında uygulanır (notebook kapıda durur / geri dönüşe geçer). (10) Birincil aile D9 − R5, D9 − G0, D9 − P9, D9 − C9; ikincil G1 − G0, G0 − R5, KF − NLMS-dc, BF − yok, S-HMM − S-BOC(wm_z). (11) V8 M kolunun ince ayar biçimi `multiday.finetune = full` (V8 AYAR seçimi; KR-051'in açık maddesi kapandı); V9 F0–F4 V8 M checkpoint'leriyle koşar.
- **Kurallar:** ARCHITECTURE.md Sürümler notu, §11 (2026-11-20), §12.1 (V9 araştırma sorusu), §12.2 KV1–KV8 V9 maddeleri, §12.13–§12.20 tarihsel notları, yeni §12.22–§12.28. Fazlar `docs/PhasesV2.md` Faz V9; plan `docs/PlanV9.md`.
- **Kod:** `src/v2/wm.py`, `input_v9.py`, `sensor_v9.py`, `readout_v9.py`, `regulators_v9.py`, `inject.py`, `online_v9.py`, `stream_spec_v9.py`, `sim.py`; `src/v2/encoder.py` (`zscore`, `clip_fn`), `src/v2/train.py` (`Prepared.z`, `counts`), `src/v2/augment.py` (#14); `src/v2/refs_v9.py`; `experiments/v2_v9*.py`, `experiments/v9_common.py`, `scripts/v9_f0_diagnose.py`, `scripts/make_tables_v9.py`, `scripts/select_tune_v9.py`, `scripts/v9_smoke.py`; `configs/v2_v9.yaml`, `configs/v2_pretrain_v9.yaml`; `notebooks/v9_*.ipynb` (`notebooks/make_v9_notebooks.py`); testler `tests/v2/test_v9.py`.
- **Uygulama notları (2026-11-21; sentetik veride bulunan ölçüm düzeltmeleri, kuralı değiştirmez):** (a) WM Poisson okuması örnek sayısıyla ölçekli L2 ve sınırlı Newton adımıyla (sönümsüz IRLS nadir kanallarda ıraksıyordu); (b) co-bps NLB tanımıyla: tutulan kanalların okuması kalan kanallardan çıkarılan sonsal gizile train'de uydurulur; (c) kazanç CUSUM'u (V±) blok sd'siyle ve Day-0 basıklığından quasi-ölçekle (u² varyansı κ − 1); ağır kuyruklu kanallarda Gauss varsayımı yanlış alarm biriktiriyordu; (d) G2 "eksik veri" kararlı-hal kazancıyla yenilik maskelemesidir (r_i ← ρ_inf·r_i'nin yaklaşığı); (e) G1-P sayım ölçeği Anscombe alanında g^(−½) ile uygulanır; (f) S-HMM'de 2a durumu kaymış, 2b Day-0 benzeri görünür; (g) F2 çöküş ölçütü donuk A'ya göre varyans oranı, kurtarma oranı yalnız R²_A düşüşü ≥ `inject.min_drop` iken tanımlı; (h) okuma alt-uzayı en büyük k ile bir kez kurulur, akış ilk `v9.readout.k` sütunu kullanır (KF-k taraması); (i) F5 ana geçişinde NLMSdc (η çarpanı F4 / K4 sonrası KR ile sabitlenir).
- **Açık:** tüm V9 koşuları (F0 → F7, Colab); a*_m'nin G_m / C_m ölçümü (F3, AYAR); ön kayıt dosyası `configs/v2_v9_prereg.yaml` (F5 sonunda, hash ayrı KR'de).

### KR-055 — Indy AYAR kümesi 6 oturuma çıkarıldı (sonuçlardan önce, gün aralığına göre tabakalı)
- **Bağlam (2026-11-20):** n = 3 AYAR oturumunda kesin iki yönlü Wilcoxon'un ulaşabileceği en küçük p 0,25'tir; n = 6'da 0,031. Zenodo 583331'de (API listesi, 2026-11-20) Indy 37 oturum; rollerde 19 (ÖN 7, Day-0, AYAR 3, TEST 2, EK 6), yedek **18** (PlanV8'deki "17" bir eksik sayılmış). Loco'da yedek yok.
- **Kural (V9 koşularından önce sabitlendi, hiçbir V9 sonucu görülmeden):** yedekler Day-0'dan (2016-06-22) gün aralığına göre sıralanır, sayıca üç eşit tabakaya bölünür, her tabakanın alt medyanı seçilir (eşitlikte ad sırası). `scripts/select_tune_v9.py` kuralı Zenodo listesinden ve config rollerinden yeniden üretir.
- **Karar (kullanıcı onayı, 2026-11-20):** Indy AYAR += `indy_20160927_04` (+97 gün, 120 MB), `indy_20161011_03` (+111 gün, 158 MB), `indy_20161206_02` (+167 gün, 177 MB) → AYAR +2, +97, +111, +114, +167, +219 gün. Loco AYAR 3 oturum kalır (yön ve tutarlılık; doğrulama yükü sentetik enjeksiyonda). Kalan 15 Indy yedeğine dokunulmaz.
- **Kod:** `configs/v2_v9.yaml` (`data.tune_files`, `tune_primates`, `data.md5`), `scripts/select_tune_v9.py`, `notebooks/v9_veri.ipynb`.

### KR-056 — KV6'ya V9 istisnaları
- **Bağlam (2026-11-20):** §12.21 çevrimiçi referansları Day-0'a ayırıyordu; V9 dokümanı dört yeni kullanım öneriyor ve açık karar istiyor.
- **Karar (kullanıcı onayı, 2026-11-20):** (1) ÖN günleri (tarih < Day-0) sensör kalibrasyonu, G0 önseli P0 ve okuma kayma alt-uzayı U_h için kullanılabilir. (2) Beyincik-WM'nin dışsal girdisi olarak hedef konumu / başlangıcı izinli; imleç konumu açık döngüde yasak (imleç = el, sızıntı). (3) Gecikme telafili güncelleme prequential sırayı bozmaz (v̂(t) güncellemeden önce skorlanır). (4) Sentetik enjeksiyon yalnız Day-0 val ve ÖN dilimlerinde; AYAR / TEST / EK'e enjeksiyon yok. AYAR oturumları yalnız hiperparametre seçimi ve a*_m'nin G_m / C_m tahmini içindir; TEST / EK hiçbir referansa girmez.
- **Kurallar:** ARCHITECTURE.md KV6 V9 maddesi, §12.24, §12.27.
- **Kod:** `src/v2/data.py` `check_v9_sources`; `src/v2/inject.py` dilim denetimi.

### KR-057 — Faz V9 F0–F5 kapı sonuçları (K0–K4 + ilk F5) ve bilimsel çıkarımlar
- **Bağlam (2026-11-25 – 2026-11-28):** V9 F0–F5 AYAR koşuları (seed 100–102, val; Indy n = 6, Loco n = 3; omurgalar V8 M ve `#14` `v9aug`) Colab'da tamamlandı (`gates/K0..K5*.json`, `v9_tablolar/f5_indy-loco/table_v9.md`).
- **Kapı sonuçları (K0–K4):**
  - **K0 (Teşhis):** **Indy GEÇTİ** (`indy_20161014_04`, +114 gün: `frac_shifted = 0,271`, `balance_D = −0,567` — kanalların %86,5'inde oran düşüşü, `ln_mean_z2 = −0,278` ≈ 1; V8 BOCPD enerji körlüğünün mekanizması doğrulandı; davranış sızıntısı medyan korelasyonu `0,239`). **Loco KALDI** (`loco_20170227_04`, +13 gün: `frac_shifted = 0,521`, `balance_D = +0,643`, `ln_mean_z2 = +1,434`, sızıntı `0,336`; Loco'da enerji artışı zaten büyük olduğundan eski enerji sensörü çalışıyordu). F0c: bayat NLMS 10×–30×'te ıraksadı (`−inf`/`NaN`), `NLMS-dc` 100×'e kadar kararlı kaldı.
  - **K1 (Beyincik-WM):** **Indy GEÇTİ** (8/8 ızgara geçti; seçilen `em`, `q = 20`, 20 ms: `SS_100 = +0,280`, `fp-bps = +0,144`, `co-bps = +0,204` — V8'deki 4 ms beyincik başarısızlığı Indy'de çözüldü). **Loco KALDI** (en iyi `em` `q = 20`, 20 ms: `SS_100 = +0,114`, `co-bps = +0,251`, fakat `fp-bps = −0,034 < 0`) → otomatik geri dönüş **`FB1 (fa)`** (`q = 12`, `co-bps = 0,152`).
  - **K2 (Sentetik enjeksiyon):** **Indy KALDI** — **`G0` belirgin biçimde üstün:** Day-0 maliyeti `−0,001` (`R5`'in `+0,007` maliyetini sildi), kurtarma **`0,460`** (`R5` `0,335`), davranış sızıntısı `−0,001` (`R5` `−0,007`). Buna karşılık `G1` (`0,436`), `G1g` (`0,440`) ve `G2` (`0,456`) çökmedi (`collapse_G1: false`) ama `G0`'ı geçemedi. **Loco KALDI** (`collapse_G1: true`; yüksek Day-0 maliyeti `R5 +0,132 / G0 +0,136 / G1 +0,148`, negatif kurtarma `−1,671 / −1,561 / −2,069`). Her iki hayvanda geri dönüş: **`G0`'da dur (G1 / G2 kapalı)**.
  - **K3 (CUSUM → HMM sensör):** **Indy KALDI** — karar ilgisi **AUROC `0,358` (enerji) → `0,940` (HMM)** sıçradı (V8 körlüğü çözüldü), fakat tespit gecikmesi (`medyan 43,0 s`, `p90 60,0 s` vs hedef `≤ 5 / ≤ 15 s`) ve seed 101 kalibrasyonu (`temper = 0,1 < 0,2`, `fa_ok = False`; seed 100/102 `0,2 / True`) geçemedi. Alt bulgu (`f3_indy.json`): sensör kanal bileşenleri arttıkça yavaşladı — **`hmm_mean` tek başına `temper = 0,7–1,0`, `fa_ok = True` (3/3), `lat_med = 17,5–20,0 s`, `p90 = 25,5–26,5 s`**; `+rate` → 31–34 s; `+gain` → 50,5–55 s; `+ident/WM` → `inf`. **Loco KALDI** — `lat_med = 0,0 s`, `p90 = 0,0 s`, `temper = 1,0`, `fa_ok = True` (3/3), `AUROC HMM = 0,855`, yalnızca enerji AUROC'u zaten `0,938` olduğundan (`+0,05` şartı). Her iki hayvanda geri dönüş: **kapısız (`G0` hep açık, sensör yalnız izler, BF yok)**.
  - **K4 (Okuma — NLMS-dc & alt-uzay KF):** **4/4 GEÇTİ** (Indy/Loco × `v8`/`v9aug`). Bayat NLMS 10×'te çöktü, 30×/100×'te patladı (`−inf`/`NaN`); `NLMS-dc` 30×'e kadar kararlı. **Alt-uzay `KF` her 4 koşulda `NLMS-dc`'yi geçti ve `k = 16 → 32 → 64 → 128` ile monoton arttı:** Indy@v8 `A 0,344` · `NLMS-dc(3×) 0,419` · `KF-64 0,445` · `KF-128 0,454`; Indy@v9aug `A 0,493` · `NLMS-dc(3×) 0,554` · `KF-64 0,572` · `KF-128 0,577`; Loco@v8 `A 0,224` · `NLMS-dc(3×) 0,262` · `KF-64 0,317` · `KF-128 0,330`; Loco@v9aug `A −0,033` · `NLMS-dc(3×) 0,068` · `KF-64 0,177` · `KF-128 0,196`.
- **İlk F5 ana bulguları (hata düzeltmesi öncesi, `v9_tablolar/f5_indy-loco/table_v9.md`):**
  - K2 ve K3 geri dönüşleri devrede olduğundan `G1 / G2 / regülatörler / BF` kapandı: `G0 = G1 = G1* = G2 = D9` (`Indy@v8 0,490`, `Indy@v9aug 0,560`, `Loco@v8 0,305`, `Loco@v9aug 0,310`) ve `ConsNone = ConsCalm = ConsBF` (BF açık döngü F5'te fiilen hiç test edilmedi).
  - **Etiketsiz `G0 > R5`:** `v8` omurgasında `G0`, `R5`'i **9/9 oturumda** geçti (`Indy 6/6: 0,490 vs 0,479`; `Loco 3/3: 0,305 vs 0,293`; ortalama `+0,0172`, kesin Wilcoxon `p = 0,0039`, **Holm `p = 0,0156`**), üstelik Indy Day-0 maliyetini (`R5 +0,007` → `G0 −0,001`) sıfırladı.
  - **Etiketli üst sınır (`R5L = R5 + KF`):** Proje rekoru — `Indy@v8 0,586` (elektrot `0,530`), `Indy@v9aug 0,616` (elektrot `0,551`), `Loco@v8 0,393` (elektrot `0,414`), `Loco@v9aug 0,389` (elektrot `0,403`).
  - **#14 Augmentation (`v9aug` vs `v8`) hayvan asimetrisi:** Indy'de çok güçlü kazanç (`A: 0,344 → 0,493`, `G0: 0,490 → 0,560`, `KF: 0,445 → 0,572`, `R5L: 0,586 → 0,616`; `A`'da KV7 bant dışılığı `0,90 → 0,20`; Day-0 maliyeti `−0,032`), **Loco'da zararlı** (`A: 0,224 → −0,033`, `KF: 0,317 → 0,177`). Sebep: Loco'da 192 kanal ve kısa gün aralığı (+3/+7/+17 gün) üstüne sentetik kanal takası/kazanç gürültüsü temsili bozuyor.
  - **Katkısız / zararlı ablasyonlar:** `CORAL` (`G0C9/7/5`: Indy `0,491`, Loco Day-0'ı bozuyor), `R60/R120` (Day-k'de `G0`/`R5` gerisinde), `H` (Day-k katkısız, Loco Day-0 `0,415 → 0,031`), `SB` (`sb_batch_s = 80 s` çoğu Indy val diliminden uzun olduğu için hiç tetiklenmedi, `A = 0,344`), açık döngü `D9R` (ReFIT-perp çöktü: Indy Day-0 `0,178 / −0,046`, Loco Day-k `−24,8 / −302,0`).
- **Bilimsel ve biyolojik çıkarımlar (literatürle uyum):**
  1. Günler arası kaymanın ana bileşeni nöral kod değişimi değil, **ölçüm/elektrot kayması** (Gallego vd. 2020 kararlı M1 manifoldu); `G0` (önselli hızlı moment normalizasyonu) biyolojik hızlı duyusal uyum / bölmeli normalizasyonla (Brenner vd. 2000; Wark vd. 2009) örtüşür ve tek başına `R5`'i geçer.
  2. **Zaman ölçeği uyuşmazlığı:** 60–90 s'lik tek rejimli `val` dilimleri çok parametreli yavaş uyumu (`G1`), `SB`'yi (`80 s` yığın) veya konsolidasyonu (`valens` içindeki `vs` 120 s EMA, 80 s dilimde `vf` 10 s'ye yetişemediğinden `val < 0` ve `BF` `success = 0` kalıyor) taşıyamaz.
  3. **Açık döngü vs kapalı döngü ayrımı:** Tek rejimli açık döngü dilimlerde LC/NE benzeri rejim anahtarlaması (`Dom`, `HMM` kapılaması) ve `BF` konsolidasyonu ödüllendirilmez; bu mekanizmalar çok rejimli, yanlış sakinlikli veya kapalı döngülü ortamlarda sınanmalıdır.
  4. **Literatür örtüşmesi:** Karmaşık çevrimiçi uyum kurallarının çöküp basit normalizasyon/sıfırlamanın kazanması (Press vd. 2023, *RDumb*; Wimpff vd. 2024 AdaBN > Öklid hizalaması), ortalama/moment yeniden kalibrasyonu + okuma uyumunun en büyük sıçramayı vermesi (Wilson vd. 2023/2024 *Nature BME*), çoklu-gün + kazanç/düşüş augmentation'ının uzun aralıkta kazancı (Sussillo vd. 2016) ve M1 ulaşma görevinde manifold hizalama marjının sınırlılığı (Karpowicz vd. 2024/2025 FALCON / NoMAD; Ma vd. 2023 geri yansıtma başarısızlığı) sonuçlarımızla tutarlıdır.

### KR-058 — F5 hata düzeltmeleri (`P9/C9`, `c_phi`), F6 omurga planı ve Bölüm 2 (BF stres testi + F7) kararı
- **Bağlam (2026-11-28/29):** İlk F5 sonuçlarının ayrıntılı incelemesinde iki kod hatası, bir açık döngü ablasyon çöküşü ve iki aşamalı araştırma stratejisi gereksinimi tespit edildi.
- **Bulunan hatalar ve düzeltmeler (commit `5627ec8`):**
  1. **`P9 / C9` geri dönüş uyumsuzluğu (`experiments/v2_v9.py`):** K2/K3 kaldığı için `D9` yalın `G0` koşarken `P9` ve `C9` satırları `parse_cond(src, cfg)` üzerinden tam `G1 + G2 + regülatör` koşmuş; bu da `K5_indy`'nin yanlışlıkla `KALDI` (`G1` tek oturumda `indy_20161206_02` `+0,094` sıçradı) ve `K5_loco`'nun yapay `GEÇTİ` (`G1` Loco'da `P9/C9`'u bozdu) üretmesine yol açmıştı. **Düzeltme:** `conds_for(cfg, [src], primate)[-1]` ile `P9/C9` aynı geri dönüş zincirine bağlandı; `K5` JSON çıktısına `G0L` ve `R5L` eklendi.
  2. **`G0L / D9L` `c_phi` kovaryans patlaması (`src/v2/online_v9.py`, `configs/v2_v9.yaml`):** İlk F5'te `R5L` rekor kırarken (`Indy 0,586`, `Loco 0,393`, `delta_norm 1,4 / 2,5`) `G0L / D9L` çökmüştü (`Indy 0,140`, `delta_norm 40,6`; `Loco −1,246`, `delta_norm 232,2`). Kök neden: `G0`'ın `dphi` değişimi `96/192` kanal üzerinden `.sum(1)` ile toplanıp `c_phi = 1e-3` ile çarpılarak (`q_calm = 1e-7`'nin ~10.000×'i) okuma Kalman kovaryansı `P`'yi patlatıyordu. **Düzeltme:** `.sum(1)` → `.mean(1)`, `c_phi: 1e-3 → 1e-5` ve `q_phi_max: 1e-4` üst sınırı eklendi.
  3. **Açık döngü `D9R` çıkarıldı (`configs/v2_v9.yaml`):** ReFIT-perp açık döngüde sistemik olarak çöktüğünden `passes.main`'den kaldırıldı; kapalı döngüde `SimD9R` olarak tutuldu.
- **Doğrulama (`f5r_indy_v8` tamamlandı, 2026-11-28):**
  - `gates/K5_indy.json` (yeni): **`G0L = D9L = 0,598` > `R5L = 0,586`** (`0,140`'tan sıçradı — yeni en yüksek Indy@v8 skoru!), **`D9 = G0 = P9 = C9 = 0,490`** (`D9 > R5 = 0,479`, 6/6 oturum). Ön kayıt dosyası üretildi (`gates/v2_v9_prereg.yaml`, `sha256: 72ef6212737a1a488dc2b7192898550910da82c37d8d651f9de01418b95760af`; kalan `f5r` koşularından sonra kesinleştirilecek).
  - Kısmi `f5r_loco_v8` (seed 100 logu): `loco_20170216_02` `G0L 0,484` (eskisi `−0,738`) > `R5L 0,472`; `loco_20170217_02` `G0L 0,394` (eskisi `−3,081`) > `R5L 0,379`; `loco_20170227_04` `G0L 0,271` (eskisi `0,081`) ≈ `R5L 0,277`. İki hata düzeltmesinin de çalıştığı doğrulandı.
- **Karar — iki bölümlü deney planı ve omurga seçimi (kullanıcı onayı, 2026-11-28/29):**
  - **Bölüm 1 (Açık döngü ana bulgular — F5r → Rapor eğitimi → F6 TEST + EK):** K2/K3 geri dönüşlerine ve `#14` asimetrisine sadık kalarak omurga planı hayvan başına ayrıldı (commit `92bf533`, `notebooks/make_v9_notebooks.py` içinde `PLAN` döngüsü): **Indy için `v8` + `v9aug`, Loco için yalnız `v8`**. F6'da test edilecek çekirdek bulgular: etiketsiz `G0 > R5`, etiketli üst sınır `G0L > R5L > KF > NLMS-dc`, Indy'de `#14` kazancı ve dürüst K1–K3 negatif/geri dönüş sonuçları.
  - **Bölüm 2 (Özgün çok rejimli ve kapalı döngü doğrulama — TEST sızıntısı yok):**
    - *Bölüm 2a — Uzun ufuklu BF + `hmm_mean` stres testi (`experiments/v2_v9_bf_stress.py`):* Yalnız Day-0 val + AYAR dilimlerinde (KV6 uyumlu), 5 dk çok rejimli senaryolar (`false_calm`, `true_return`, `abrupt_drop`) altında `G0` üstünde `BFNone / BFCalm / BF / BFDom` karşılaştırması (`bf_stress_<primat>.md`, `gates/BF_stress_<primat>.json`).
    - *Bölüm 2b — F7 kapalı döngü simülatörü (`experiments/v2_v9_sim.py`, `src/v2/sim.py`):* Açık döngü K2/K3 geri dönüşlerinin `BF/Dom`'u sessizce kapatmaması için `v9.sim.fallback: none`; temiz `G0` tabanlı `SimD9 / SimD9L / SimD9R` koşulları (`drives: [A, SimD9L, SimD9R]`), `delta_norm / ds_norm / dom` izleme, `SimD9` `sensor_auroc` ve `sim_table_<primat>.md`.
- **Kod ve altyapı (commit `5627ec8`, `92bf533`):** `src/v2/online_v9.py`, `src/v2/sim.py`, `configs/v2_v9.yaml`, `experiments/v2_v9.py`, `experiments/v2_v9_bf_stress.py`, `experiments/v2_v9_sim.py`, `tests/v2/test_v9.py`, `scripts/v9_smoke.py`, `notebooks/make_v9_notebooks.py` ve `notebooks/v9_{egitim,f4_f5,f6_test,f7_sim}.ipynb` (`PLAN` döngüsü). Colab notu: aynı Drive `.ipynb` dosyasını iki sekmede açmak çekirdek çakışması ve kayıt hatası üretiyor; paralel koşular `Save a copy in Drive` ile ayrı kopyada yürütülmeli.
- **Açık:** Kalan `f5r` koşuları (`f5r_indy_v9aug` Drive FUSE kopmasıyla, `f5r_loco_v8` seed 100'de kesildi) → Rapor eğitimi (seed 0–4; `v8` Indy seed 0 epoch 29'da kesildi) → kesin `v2_v9_prereg.yaml` hash kaydı → F6 TEST + EK → Bölüm 2 (`v9_f7_sim.ipynb`).

### KR-059 — Bölüm 2 yapısal teşhis (KF/HMM/BF), 250× birim düzeltmesi, Seçenek C (`causal_mlp_lds`) ve F7/K6 sonuçları
- **Bağlam (2026-12-04 – 2026-12-08):** Bölüm 2 (Aşama 1: 5 dk çok rejimli KF/HMM/BF teşhisi; Aşama 2: F7 sanal beyin kalibrasyonu; Aşama 3: F7 kapalı döngü + K6 kapısı) yerel RTX 4060 GPU + CPU'da `seed = 100`, `backbone = v8`, Indy + Loco üzerinde uçtan uca tamamlandı. İlk Aşama 2 koşusunda eski Seçenek B (`latent_driven`) sanal beyinler SNN omurgasıyla kopuk kaldı (`60 s R² ≈ 0,00–0,03`, kapalı döngü `0–2 hits/dk`); T1–T5 nedensel kesitleriyle kök nedenler ayrıştırıldı ve onaylı planla düzeltildi (`docs/V9_Bolum2_Teshis_ve_Kalibrasyon.md` §4).
- **Aşama 1 — KF / HMM / BF Yapısal Teşhis (`experiments/v2_v9_kf_diagnose.py`, 7 varyant, 5 dk):**
  - **H1 (Yapısal kovaryans şişmesi) DOĞRULANDI:** `q_drift = 1e-7` dahi edilse `‖Δ_f‖` (2.yarı/1.yarı) Indy `2,50` / Loco `3,14`, `tr(P)` (2.yarı/1.yarı) Indy `2,37` / Loco `2,05` ile monoton şişti.
  - **H2 (NIS→`qs` pozitif geri besleme) ÇÜRÜTÜLDÜ:** Tüm varyantlarda iki hayvanda da `qs_max = 1,00`.
  - **H3 (HMM takılması / `true_return`) DOĞRULANDI:** Day-0'a gerçek dönüş sonrası drift oranı Indy `%100,0` (`42/42` takılı, hiç sakinleşmedi), Loco `%66,7` (`14/21` takılı).
  - **Kalıcı çözüm (`q1e-6_damp_pcap`: `q_drift = 1e-6`, `damp_rate = 2e-4`, `p_max = 2e-3`, `qs_decay = 5e-3`):** Kovaryans şişmesini her iki hayvanda tamamen kesti ve `true_return` / `false_calm` performansını sıçrattı:
    - Indy (`kf_best_indy.json`): `tr(P) = 0,079` (`2/1 = 0,21`), `‖Δ_f‖ = 0,36`, `true_return R²_post = 0,736` (baz `0,590`), `false_calm R²_post = 0,594` (`BF 0,594 > BFCalm 0,546`).
    - Loco: `tr(P) = 0,070` (`2/1 = 0,47`), `‖Δ_f‖ = 0,40`, `true_return R²_post = 0,411` (baz `0,206`), `false_calm = 0,359` (not: otomatik seçici `false_calm` tabanlı sıralamada `q1e-7_only`'yi yazdı, ancak F7 koşusunda kovaryans şişmesini tamamen kesen `q1e-6_damp_pcap` kullanıcı onayıyla iki hayvanda da uygulandı).
- **Aşama 2 — Sanal Beyin Uyuşmazlığı Teşhisi (T1–T5), 250× Birim Hatası ve Seçenek C (`causal_mlp_lds`):**
  - **T1–T5 kök nedenleri:** (H1) ARX yutması (`state SNR = 0,043` Indy, `0,0009` Loco); (H2) Loco gözetimsiz `fa q = 12` darboğazı (`0,672 → 0,264`; motor alt-uzayıyla `0,597`); (H3a) doğrusal olmayan `‖v‖`/kuadratik/çok-gecikmeli M1 kodlaması (`0,272 → 0,767` Indy, `0,304 → 0,660` Loco); (H3b) artık korelasyonlu arkaplan LDS (`q_bg = 12`) + Day-0 train Jensen oran eşlemesi; (H4b) `intent_smooth_ms = 60,0` efektör yumuşatması; **(H5) `src/v2/sim.py`'de 250× fiziksel birim hatası** (`(dpos/dt [mm/s]) / s0.y = 250,03×` Indy `r = 0,9999`, `250,08×` Loco `r = 0,9997` — `s0.y` `mm/4 ms` iken `mm/s` sanılıyordu).
  - **Karar & Uygulama:** `src/v2/sim.py` içine **Seçenek C (`mode = "causal_mlp_lds"`)** (SNN'den tamamen kör, kesin nedensel gecikmelerde `[0, -2, -4, -6, -8, -10, -12, -15]` 2 katmanlı SiLU Poisson MLP + korelasyonlu artık arkaplan LDS + Jensen oran eşlemesi), `SimSpec.y_to_mm_s` (`y_unit: mm_per_step`) 250× birim dönüşümü ve `SimSpec.intent_smooth_ms = 60,0` eklendi; YAML'a işlendi (`configs/v2_v9.yaml`, KV8); 20/20 birim testi geçti (`tests/v2/test_v9.py`).
  - **Tam Aşama 2 kalibrasyonu (`60 s` açık / `30 s` kapalı, SNN'siz `min spike_loss` seçimi) — 7/7 GO:** Her iki primatta 5/5 Seçenek C adayı `[SAGLIKLI]`; seçilen **`c_mlp_h128_bg0.8`**:
    - **Indy:** `spike_loss = 1,41` (`legacy 1,43`'ten iyi), `60 s R² = 0,627` (gerçek `0,795`, lag `+16 ms`), `rate = 0,97`, `F20 = 1,17`, `F100 = 1,49`, `cov_r = 0,629`; kapalı döngü `plm 20,0` (`eff 0,92`), `lqg 18,0`, `refit 14,0 hits/dk`; `plm` kazanç tepesi `K = 1,50 → 42,0 hits/dk` (`K = 2,0 → 34,0`).
    - **Loco:** `spike_loss = 1,59` (`legacy 1,94`'ten iyi), `60 s R² = 0,630` (gerçek `0,718`, lag `+28 ms`), `rate = 0,99`, `r = 0,984`, `F20 = 1,04`, `F100 = 1,11`, `cov_r = 0,430`, `AC1 = 0,02`; kapalı döngü `plm 30,0` (`TO %0`, `eff 0,81`), `lqg 20,0`, `refit 14,0 hits/dk`; `plm` tepesi `K = 0,75/1,50 → 36,0` (`K = 2,0 → 20,0`), `lqg` tepesi `K = 1,50 → 30,0` (`K = 2,0 → 14,0`).
- **Aşama 3 — F7 Kapalı Döngü & K6 Kapısı (`experiments/v2_v9_sim.py`, `seed = 100`, `c_mlp_h128_bg0.8` + `q1e-6_damp_pcap`):**
  - **Indy — `K6 GEÇTİ`** (`gain_interior = True`, `smooth_interior = True`, `offline_online_reversal = True`; `gain [12, 10, 19, 35, 35, 27]`, `smooth [19, 20, 13, 20, 11, 9]`, `offline [0,631 … 0,235]`):
    - `none`: `A 16,17` → **`SimD9L 26,75 hits/dk`** (`+%65`), `SimD9R 2,00`.
    - `gain_walk`: `A 15,50` → **`SimD9L 25,50 hits/dk`** (`+%65`), `SimD9R 2,92`.
    - `rate_drop`: `A 4,42` (`max_r 223 mm`) → **`SimD9L 15,50 hits/dk` (`3,5×`)** (`max_r 132 mm`), `SimD9R 1,00`.
    - `tr(P) = 0,356–0,635` (şişme yok); `efference` nötr (`−0,0026 bps`).
  - **Loco — `K6 KALDI`** (`gain_interior = True`, `smooth_interior = False`, `offline_online_reversal = False` — `0 ms` ve `100 ms` tam `27,0 == 27,0` berabere; `gain [15, 29, 27, 29, 23, 4]`, `smooth [27, 26, 26, 27, 23, 21]`):
    - `none`: `A 21,50`, `SimD9L 18,58`, `SimD9R 4,42`; `gain_walk`: `A 23,58`, `SimD9L 18,00`, `SimD9R 3,83`; `rate_drop`: `A 5,50` → **`SimD9L 6,83 hits/dk`**, `SimD9R 2,00`.
    - `tr(P) = 0,053` (şişme yok), `sensor_auroc = 0,36–0,37` (zayıf), `Dom = 0,11–0,23`, `efference` nötr (`+0,0012 bps`).
  - **Dürüst sentez:** Kapalı döngü simülatör kalibrasyonu ve KF kovaryans stabilizasyonu çözüldü; `SimD9L` (etiketli `G0 + KF + BF`) Indy'de tüm kayma senaryolarında (özellikle `rate_drop`'ta `3,5×`) güçlü kazanç gösterdi. Buna karşılık kapalı döngü `SimD9R` (ReFIT-perp) her iki hayvanda `A`'nın altında kaldı, `efference` katkısı nötr çıktı ve Loco'da `K6` sınırda beraberlik (`27 == 27`) nedeniyle kaldı.
- **Kod ve çıktılar:** `src/v2/sim.py`, `configs/v2_v9.yaml`, `experiments/v2_v9_sim_calibrate.py`, `tests/v2/test_v9.py`, `docs/V9_Bolum2_Teshis_ve_Kalibrasyon.md`; çıktılar `runs/colab_v9/v9_tablolar/teshis_bolum2/v8/` (`kf_diag_*.md`, `sim_calib_*.md`, `sim_table_*.md`) ve `runs/colab_v9/gates/K6_{indy,loco}.{json,md}`.
- **Açık:** Google Drive (`Spike_colab`) taramasında Bölüm 1 final hattının (`f5r`, `seed 0–4` rapor eğitimi, `F6 TEST + EK`, kesin ön kayıt `ea207bd6…`) Colab'da önceden tamamlandığı tespit edildi; kullanıcı incelemesiyle `KR-060` + `results/v9/` resmi aktarımı (veya yerel yeniden koşu `scripts/run_v9_final.ps1`) yapılacak.

### KR-060 — Faz V9 final kapanışı: F6 TEST & EK (5 seed), günler arası Wiener/RLS kıyaslaması ve `n_drift = 8 vs 0` PCA ablasyonu
- **Bağlam (2026-12-08/09):** Faz V9'un kesin ön kayıtlı (`configs/v2_v9_prereg.yaml`, `sha256: ea207bd60431e3c94f98b28029f8c34106bd8c0780e6f80e0e6ec55970fd76d2`) F5r + 5-seed rapor eğitimi (`seed 0–4`, Indy `v8 + v9aug`, Loco `v8`) + **F6 TEST** (`n = 4` Day-k oturumu) + **F6 EK** (`n = 8` Day-k oturumu) sonuçları `results/v9/` altına aktarıldı. Ek olarak bağımsız hakemin önerdiği iki kritik kontrol deneyi (`experiments/v2_v9_wiener_rls.py` ve `n_drift = 8 vs 0` alt-uzay ablasyonu) F6 ile birebir aynı 4 ms protokolünde tamamlandı.
- **1. F6 TEST & F6 EK Ana Sonuçları (`seed 0–4`, oturum birimli, `results/v9/f6_{test,ext}_table.md`):**
  - **F6 TEST (`n = 4`: Indy 2 + Loco 2, Day-k R²):**
    - `A@v8` (donuk) `0,083` (`Indy 0,061`, `Loco 0,105`) · `NLMSdc@v8` `0,099` · `SB@v8` `0,087` · `KF@v8` `0,245`
    - `R5@v8` `0,293` (Day-0 bedeli `+0,018`) vs **`G0 = D9@v8` `0,299`** (Day-0 bedeli **`+0,008`**, `Indy 0,236`, `Loco 0,362`; `D9 − R5 = +0,0060`, `%95 GA [+0,0004, +0,0115]`, `3/4` oturum, `p = 0,2500`)
    - `R5L@v8` `0,391` vs **`G0L = D9L@v8` `0,395`** (`Indy 0,367`, `Loco 0,423`, Day-0 bedeli `−0,002`, elektrot sonrası `0,376`, toparlanma `5,4 s`)
    - Indy `#14` (`v9aug`): `A 0,061 → 0,208` (`+0,146`, `2/2`), `D9 0,236 → 0,260`, `G0L 0,368`.
  - **F6 EK (`n = 8`: Indy 6 + Loco 2, Day-k R²):**
    - `A@v8` `0,031` (`Indy 0,229`, `Loco −0,566`) · `NLMSdc@v8` `0,112` · `SB@v8` `0,117` · `KF@v8` `0,226`
    - `R5@v8` `0,348` vs **`G0 = D9@v8` `0,357`** (`Indy 0,443`, `Loco 0,101`; `D9 − R5 = +0,0089`, `%95 GA [+0,0038, +0,0142]`, **`7/8`** oturum, `p = 0,0234`, Holm `p = 0,0938`; Indy tek başına **`6/6`**, `+0,0085`, `p = 0,0312`)
    - `R5L@v8` `0,438` vs **`G0L = D9L@v8` `0,448`** (`Indy 0,534`, `Loco 0,191`, Day-0 bedeli `−0,001`, elektrot sonrası `0,390`)
    - Indy `#14` (`v9aug`): `A 0,229 → 0,397` (`+0,167`), `D9 0,443 → 0,462`, `G0L 0,518` (`v8` `0,534`'ün hafifçe altında).
  - *Açık döngü kapı özeti:* K2/K3 geri dönüşleri nedeniyle açık döngüde `D9 = G0 = P9 = C9` (sensör kapısı açık döngüde ayrışmadı); kazanç çekirdeği **etiketsiz `G0`** + **500 ms gecikme telafili alt-uzay `KF`** + (Indy'de) **`#14`**. KV7 bant dışılığı yüksek (`0,68–1,00`) ve raporlanıyor.
- **2. Günler Arası Doğrusal Tabanlar: Wiener / `G0+Wiener` / 500 ms Gecikmeli `Wiener+RLS` (`experiments/v2_v9_wiener_rls.py`, `results/v9/wiener_rls_table.md`):**
  - Birebir F6 protokolü (`4 ms`, `ÖN + Day-0`, `loco_20170214_02` Day-0, aynı `G0`, 500 ms gecikmeli prequential RLS; tüm ayarlar yalnız `AYAR val`'de seçildi: Indy `K=20, ridge_M=100, lam=1,0, p0=1e-4`; Loco `K=20, ridge_M=1e6, lam=1,0, p0=1e-5`; eğitimde ölü kanallar için `min_feat_sd = 1e-4` koruması eklendi):
    - **F6 TEST (`n = 4`):** Donuk `Wiener_M −0,106` vs SNN `A@v8 +0,083` (`+0,189`) · Etiketsiz `G0_Wiener_M +0,127` vs **SNN `G0@v8 +0,299` (`+0,172`, 2,35×)** · 500 ms gecikmeli `G0_Wiener_M_RLS +0,315` (`Indy 0,305`, `Loco 0,325`) vs **SNN `G0L@v8 +0,395` (`+0,080`: Indy `+0,062`, Loco `+0,098`)**.
    - **F6 EK (`n = 8`):** Donuk `Wiener_M +0,110` vs SNN `A@v8 +0,031` · Etiketsiz `G0_Wiener_M +0,212` vs **SNN `G0@v8 +0,357` (`+0,145`, +%68)** · 500 ms gecikmeli `G0_Wiener_M_RLS +0,398` (`Indy 0,449`, `Loco 0,245`) vs **SNN `G0L@v8 +0,448` (`+0,050`: Indy `+0,085` 6/6, ama Loco EK'de tam-rank `Wiener+RLS` `0,245 > SNN 0,191`)**.
  - **Çıkarım:** Donuk çoklu-gün SNN omurgası, aynı `G0` ve 500 ms gecikmeli etiket protokolünde düz doğrusal Wiener / `Wiener+RLS` karşısında hem etiketsizde (`+0,145..+0,172`) hem etiketlide (`+0,050..+0,080`) belirgin üstünlük sağlıyor; yalnız aşırı kaymalı Loco EK'de (`A = −0,566`) 3841 parametreli tam doğrusal RLS 64 boyutlu donuk SNN alt-uzayını geçebiliyor.
- **3. Alt-Uzay Ablasyonu: Geçmiş Gün (`n_drift = 8`) vs Yalnız Day-0 PCA (`n_drift = 0`) (`results/v9/pca_ablation_table.md`):**
  - Önbellek tuzağı giderildi (`experiments/v9_common.py::get_refs` `ro_sig` imzası; `src/v2/refs_v9.py` `n_drift == 0` hızlandırması). İki ayrı `refs` klasöründe (`v9_refs_nd8`, `v9_refs_pca0`) 10/10 seed'de **`‖U_8 − U_0‖_F ≈ 35,78`** (alt-uzay örtüşmesi Indy `0,936`, Loco `0,968`) ve `A` bit düzeyinde eşit (`+0,0000`) doğrulandı.
  - **F6 TEST (`n = 4`):** `KF`: `n_drift = 8` `0,2449` vs `n_drift = 0` **`0,2459`** (`−0,0010`, `p = 0,6250`) · `G0L`: `n_drift = 8` `0,3953` vs `n_drift = 0` **`0,3966`** (`−0,0013`, `%95 GA [−0,0031, −0,0001]`, `4/4` oturumda `0` hafif önde).
  - **F6 EK (`n = 8`):** `KF`: `0,2259` vs `0,2263` (`−0,0004`, `p = 0,9453`) · `G0L`: `0,4480` vs **`0,4482`** (`−0,0002`, `%95 GA [−0,0016, +0,0012]`, `p = 0,6406`).
  - **Karar (onaylı nihai mimari sadeleştirmesi):** Çoklu-gün (`multiday`) SNN omurgası + `G0` üzerinde geçmiş günlerden `n_drift = 8` SVD kayma yönü eklemek sıfır kazanç veriyor; okuma alt-uzayı için **yalnız Day-0 PCA (`n_drift = 0`, `k = 64`) yeterlidir** (okuma tarafı geçmiş gün etiketinden tamamen bağımsızlaşır).
- **Nihai onaylı Spike v2 (Faz V9) mimarisi:** Çoklu-gün (`ÖN + Day-0`, Indy'de ek `#14`) çevrimdışı eğitilmiş donuk `PLIF` SNN omurgası (`500` hızlı + `500` yavaş) + etiketsiz kanal-yerel önselli Kalman giriş uyumu (`G0`) + 500 ms gecikme telafili Day-0 PCA (`k = 64`, `n_drift = 0`) alt-uzay Kalman okuması (`KF`); uzun ufuklu / kapalı döngü rejimlerde ek olarak `q1e-6_damp_pcap` kovaryans stabilizasyonu ve `BF` hızlı–yavaş konsolidasyon (`KR-059`).
- **Kod ve çıktılar:** `configs/v2_v9_prereg.yaml`, `experiments/v2_v9_wiener_rls.py`, `experiments/v9_common.py`, `src/v2/refs_v9.py`, `configs/v2_v9.yaml`, `tests/v2/test_v9.py`, `results/v9/*`, `README.md`.

---

## Altyapı

### KR-022 — Batch'li okuma blokları; tam koşu iki aşamalı, oturum başına CPU süreci
- **Bağlam:** Tam koşu (6 oturum × 5 seed × {A, B, B+Z}, 12 tur) tekil ajanlarla CPU'da ~6–9 saat sürecekti. Asıl yük rezervuar değil, okuma bloklarıydı: tekil B+Z ajanında adım başına ~4,6 ms, çoğu Python/çekirdek çağrısı maliyeti. Kullanıcı "önce GPU batch" seçeneğini seçti.
- **Karar:**
  - `src/batched.py` (`BatchedAgent`): M bağımsız ajanın (5 seed) okuma blokları tek tensörde `[M, …]` yürütülür. Matematik tekil `Agent` ile aynıdır; tekil ajanlardan kurulur, böylece başlangıç ağırlıkları birebir kopyalanır. `tests/test_batched.py` A, B, B+Z için eşdeğerliği doğrular.
  - `experiments/nhp_full.py` iki aşamalıdır:
    - Aşama 1 (CPU, paralel): r üretilir ve diske yazılır (float32 `.npy`, ~17 GB); oran ve ridge hesaplanır.
    - Aşama 2: oturum başına bir süreç, r bellek eşlemesiyle parça parça okunur.
- **Ölçüm** (5 ajan birlikte, adım başına):

  | | CPU 1 iş parçacığı | GPU (RTX 4060 Laptop) |
  |---|---|---|
  | A | 0,21 ms | 0,60 ms |
  | B+Z | 3,71 ms | 2,91 ms |
  | B+Z, 15 ajan | 11,6 ms | 3,05 ms |
- **Sonuç:** Batch'leme ajan başına maliyeti ~6× düşürdü (4,6 → 0,74 ms). GPU, Windows'ta çekirdek başlatma yükü yüzünden adım başına ~3 ms'nin altına inmiyor; tüm işi tek GPU sürecine yığmak ~6–7 saat sürerdi. Oturum başına paralel CPU süreçleri en hızlısı (`nhp.stage2_device: cpu`, değiştirilebilir). GPU'nun kazanması için M'nin çok büyük olması gerekir (ör. Faz 6'da çok sayıda ablation/seed tek batch'te) ya da CUDA Graphs.
- **Doğrulama:** Duman koşusu (`indy_20170131_02`, 2 seed, 1 tur): `leak_free = True`, `K3 (A = B) = True`; aşama 2 1,3 dakika.
- **Gerçekleşen (2026-10-31):** Tam koşu sorunsuz bitti (30/30). Ama duvar saati beklenenden uzun sürdü: aşama 2 ~19–20 saat. Sebepler: ~7,5 saat gece uykusu, pilde çalışırken yavaşlama, 6 süreç × 2 iş parçacığının çekirdekleri paylaşması. Ders: uzun koşularda fişe takılı + uyku kapalı. Faz 5–6 öncesi 30 ajanı tek GPU batch'inde (veya Linux/Colab'da) koşmak ölçülmeli.
