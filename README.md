# Spike V9-500N — Kronik Beyin-Bilgisayar Arayüzleri için Seyrek, Uyarlanabilir Nöromorfik Dekoder

<p align="center">
  <img src="docs/assets/pipeline_overview.jpg" alt="Spike V9-500N: Kronik BCI Nöromorfik Dekoder Boru Hattı" width="100%" />
</p>

**Spike V9-500N**, kortikal spike sayımlarından (Zenodo 583331 — **Indy** `96` kanal ve **Loco** `192` kanal primat kayıtları) 4 ms akış adımlarında iki boyutlu el hızını $(v_x, v_y)$ çözen, elektrot kaymasına aylarca dayanıklı ve düşük güç tüketimli nöromorfik bir dekoderdir.

> **Özet Başarım (Tek Bakışta Elde Edilenler — `seed=100`, 500 ms gecikmeli gerçek hız etiketleri):**
> - **Indy (7,5 ay günler-arası, kimliği korunan temiz TEST+EK `n=6`):** Sabit `G0` **0,6124**, 640 ağırlıklı `320-PCA Huber-NLMS` **0,6555** (`full_nlms`: **0,6585**) — 7,5 ay sonra bile NeuroBench aynı-gün tabanını (`0,593`) ve `0,65` hedefini aşar. *(Kopuk 2 kayıt dahil filtresiz `n=8`: **0,5032**; 6-AYAR: **0,6318**; Day-0 val: **0,7489**.)*
> - **Loco (ikinci primat, `C=192`, Indy ayarlarıyla sıfır değişiklik):** 3-AYAR **0,4236** (`G0`: `0,3728`), 4-TEST+EK **0,3427** (`G0`: `0,2489`, **+0,0938** çevrimiçi kazanç) — klasik `G0 + Wiener + RLS` (`0,285`) ve eski 1.000 nöronlu V9 Kalman (`0,307`) tabanlarının üzerinde.
> - **Aşırı Hafif ve Hızlı:** Yalnız **304.510 parametre (`1,25 MB`)** — eski 1.000 nöronlu modele göre **3,64× daha küçük**, **15,6× daha az çevrimiçi ağırlık (`640` vs `10.000`)**, adım başına **~81 µs** adaptasyon süresi (`4.000 µs` gerçek zamanlı bütçenin %2'si; V9 Kalman'dan **7,8× daha hızlı**).
> - **Nöromorfik Enerji Verimliliği (45 nm CMOS):** Ölçülen gerçek **%97,2 seyrek** ateşleme (`f = 0,0281` spike/nöron/4ms, ~7,0 Hz) ile eşdeğer parametreli sürekli ANN (`tau_gru N=272`) karşısında tam ileri yolda **5,25×** (`268,6` vs `1.411,4 nJ/adım`, `67,2 µW @ 250 Hz`), tekrarlayan katmanda **161,3×** (`6,3` vs `1.021,0 nJ/adım`) daha az enerji harcar.

---

## Bu Mimariyi Farklı Kılan Nedir?

Klasik BCI dekoderleri ya yeni günlerde yeniden eğitim (yeniden kalibrasyon) gerektirir, ya da tüm ağı çevrimiçi güncelleyip gürültü ve gecikmeli geri bildirim altında hızla savrulur. **Spike V9-500N** beş somut tasarım kararıyla bu açmazı çözer:

1. **Omurgayı Dondur, Yalnız Okumayı Özelleştir (`Readout-Only` Day-0):** Çoklu-gün ön-eğitiminden sonra Day-0'da tüm ağı ince ayarlamak yerine 500 nöronlu SNN omurgası **tamamen dondurulur** ve yalnız 5 zaman ölçekli okuma başlığı Day-0'a çapalanır (`branch_readout`, `branch_full`'a karşı 6-AYAR'da **+0,0216**, zor Aralık oturumunda **+0,0652**).
2. **Kaymaya Aşılı Eğitim (`ÖN` + Seçenek-B Pertürbasyonu):** SNN omurgası geçmiş günler (`ÖN`) ile birlikte pencere boyunca sabit kalan kanal-grubu zayıflatması ve hafif kanal takası (**Seçenek-B**) altında eğitilir; böylece **3,64× daha küçük 500 nöronlu model, 1.000 nöronlu modeli bile geride bırakır** (`0,6555` vs `0,6400`).
3. **İki Katmanlı Ayrık Adaptasyon (Etiketsiz Giriş + Gecikmeli Çıkış):** Girişteki sinyal kayması hareket etiketi gerektirmeden **`G0` Bayesyen filtresiyle** düzeltilir; gerçek hız geri bildirimi **500 ms gecikmeyle** geldiğinde ise yalnızca Day-0'ın `320` boyutlu PCA alt-uzayındaki **`640` hafif ağırlık** güncellenir.
4. **Day-0 %95 Huber Hata Kırpması:** Gecikmeli etiketlerdeki ani hedef geçişi uç hataları Day-0 dağılımının %95 sınırında kırpılır; böylece hem Day-0 performansı sıfır kayıpla korunur (`0,7482 → 0,7489`), hem de ağır kaymalı günlerde karmaşık 2. derece Kalman filtresinden **daha yüksek doğruluk** ve **7,8× daha yüksek hız** elde edilir.
5. **İmplant Düzeyinde Seyrek SNN Verimliliği:** Hızlı/yavaş ikili zaman sabitli (`250 + 250`) PLIF nöronları %97,2 seyrek ateşleyerek eşdeğer parametreli bir GRU'nun AYAR başarımının **%98,8**'ini (**0,6318** vs **0,6395**) ve temiz TEST+EK başarımının **%95,1**'ini (**0,6555** vs **0,6896**) **5,25× daha düşük ileri-yol enerjisiyle** yakalar.

---

## Mimari Parçaları (Görsel Modül Rehberi)

Boru hattındaki beş renk kodlu bileşenin her biri tek bir sorumluluğu üstlenir:

### 1. G0 Bayesyen Giriş Uyumu *(Turkuaz)*
<p align="center">
  <img src="docs/assets/part1_g0_input.jpg" alt="Modül 1: G0 Bayesyen Giriş Uyumu" width="76%" />
</p>

Ham kortikal spike sayımlarındaki günler-arası taban/ölçek kaymalarını ve sessiz (ölü) kanalları hareket etiketine ihtiyaç duymadan Bayesyen önsel ile Day-0 istatistiksel ölçeğine hizalar.

---

### 2. Çoklu-Gün Ön-Eğitimi & Seçenek-B Pertürbasyonu *(Kehribar / Altın — Çevrimdışı)*
<p align="center">
  <img src="docs/assets/part2_augB_multiday.jpg" alt="Modül 2: Çoklu-Gün Ön-Eğitimi ve Seçenek-B Pertürbasyonu" width="76%" />
</p>

Geçmiş kayıt günlerini pencere boyu sabit kanal-grubu zayıflatması ve hafif kanal takasıyla birleştirerek omurgayı gerçek kronik elektrot kaymasına karşı çevrimdışı aşılama ile eğitir.

---

### 3. Donuk 500N Hızlı/Yavaş PLIF SNN Omurgası *(İndigo / Mor)*
<p align="center">
  <img src="docs/assets/part3_plif_backbone.jpg" alt="Modül 3: Donuk 500 Nöronlu Hızlı/Yavaş PLIF SNN Omurgası" width="76%" />
</p>

250 hızlı ve 250 yavaş öğrenilebilir zar zaman sabitli (`τ_mem`) PLIF nöronuyla ağırlıkları sabitlenmiş halde %97,2 seyrek ikili spike üreterek düşük enerjili zamansal nöral temsiller çıkarır.

---

### 4. 5 Zaman Ölçekli Çapalı Okuma Başlıkları *(Zümrüt Yeşili)*
<p align="center">
  <img src="docs/assets/part4_multiscale_readout.jpg" alt="Modül 4: 5 Zaman Ölçekli Çapalı Okuma Başlıkları" width="76%" />
</p>

Donuk omurganın seyrek spike çıkışlarını beş farklı üstel sönümleme penceresinde (`κ₁…κ₅`) biriktirip Day-0 çapa ağırlıklarıyla (`W₀`) etiketsiz temel 2B hız tahminine (`v₀`) dönüştürür.

---

### 5. 500 ms Gecikme Telafili 320-PCA Huber-NLMS Adaptasyonu *(Kızıl / Mercan)*
<p align="center">
  <img src="docs/assets/part5_pca_huber_nlms.jpg" alt="Modül 5: 320-PCA Huber-Kırpmalı Gecikmeli NLMS Adaptasyonu" width="76%" />
</p>

500 ms (125 adım) gecikmeli gelen gerçek hız etiketini halka tampondaki eski `5×64=320` PCA özellikleriyle eşleyip Day-0 %95 Huber kırpmasıyla yalnızca `640` hafif düzeltme ağırlığını (`ΔW`) güncelleyerek nihai tahmini (`v̂ = v₀ + ΔW`) üretir.

---

## Soyut Mantık: Parçalar Birlikte Nasıl Çalışır?

Bu mimariyi karmaşık denklemler olmadan tek bir zihinsel modelle özetlemek mümkündür: **ses stüdyosu + sabit kulak + uyarlanabilir tercüman**.

- **Modül 1 (`G0`) bir ses mikseri gibidir:** Ertesi gün bazı mikrofonların sesi kısılmış, bazılarının dip gürültüsü artmış veya bir mikrofon tamamen susmuş olabilir. `G0`, konuşmanın ne anlama geldiğine (etikete) hiç bakmadan her mikrofonun ses seviyesini ilk günkü dengesine geri çeker.
- **Modül 2 (`ÖN + Seçenek-B`) zorlu koşul provasıdır:** Omurga yalnızca tek bir kusursuz günün kaydıyla değil, geçmiş haftaların doğal değişimleri ve eğitim sırasında kasıtlı olarak kısılıp yer değiştiren mikrofon gruplarıyla çalıştırılır; böylece tek bir kanala ezberlemek yerine topluluk dinamiğine güvenmeyi öğrenir.
- **Modül 3 (`Donuk 500N PLIF SNN`) sabit, enerji tasarruflu kulaktır:** Yeni günde kulağın iç yapısına dokunulmaz (ağırlıklar donuktur). Hızlı nöronlar ani yön değişimlerini, yavaş nöronlar ise kol hareketinin sürekliliğini izler; nöronların %97'den fazlası her adımda sessiz kalarak pil/ısı bütçesini korur.
- **Modül 4 (`5 Ölçekli Çapalı Okuma`) anlık temel çeviridir:** Kulağın duyduğu seyrek darbeleri 5 farklı hafıza uzunluğunda özetleyip ilk günün kurallarıyla (`W₀`) hemen bir hız tahmini (`v₀`) üretir; geri bildirimin hiç olmadığı oturumlarda bile sistem bu yoldan tek başına çalışır.
- **Modül 5 (`320-PCA Huber-NLMS`) sakin ve tutumlu bir tercümandır:** Yarım saniye gecikmeyle "aslında el biraz daha sağa gitti" geri bildirimi geldiğinde, tüm beyni yeniden eğitmek yerine yalnız Day-0'da en çok bilgi taşıyan 320 eksendeki `640` küçük düzeltme düğmesini çevirir. **Huber kırpması** ise ani hedef geçişlerindeki büyük ama geçici hatalarda tercümanın panikleyip ayarları bozmasını engeller.

---

## Şu Ana Kadar Yapılan Tüm Karşılaştırmalar ve Ablasyonlar

Aşağıdaki tüm deneyler aynı 4 ms akış protokolü, aynı 500 ms (125 adım) gecikmeli kesin ön-tahmin (*prequential*) sırası ve Day-0 `train` üzerinde sıfır-sızıntılı PCA/Huber eşikleriyle gerçekleştirilmiştir.

### 1. Indy Primatı (`C=96`, 7,5 Ay Günler-Arası) — Tüm Rakip Modellerle Karşılaştırma

| Model / Rakip | Tür & Boyut | AYAR (`n=6`) | TEST (`n=2`) | EK (`n=6`) | Tüm TEST+EK (`n=8`) | Temiz TEST+EK (`n=6`) | İleri Enerji (45 nm) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Wiener_D0` (sabit doğrusal) | Doğrusal | 0,210 | -0,226 | 0,156 | 0,061 | — | — |
| `G0 + Wiener_M` (uyumlu doğrusal) | Doğrusal | 0,300 | 0,040 | 0,256 | 0,202 | — | — |
| `G0 + Wiener_M + RLS` *(en güçlü klasik)* | Doğrusal + RLS | 0,429 | 0,305 | 0,449 | 0,413 | — | — |
| `V8 1000N PLIF` (sabit `A`, eski) | SNN · 1,11M | — | 0,061 | 0,229 | 0,187 | — | ~1.000+ nJ |
| `V9 1000N PLIF + G0` (`v9aug`, 5-seed) | SNN · 1,11M | — | 0,260 | 0,462 | 0,412 | — | ~1.000+ nJ |
| `V9 1000N PLIF + G0 + Kalman` (`D9L`, 5-seed) | SNN · 1,11M | — | 0,368 | 0,518 | 0,481 | — | ~1.000+ nJ |
| `1000N PLIF (readout) + Tam NLMS` (10k ağ.) | SNN · 1,11M | 0,6395 | — | — | 0,4986 | 0,6400 | ~1.000+ nJ |
| `500N PLIF (base)` + `320-PCA Huber-NLMS` | SNN · 304,5k | 0,6127 | — | — | 0,4882 | 0,6371 | 268,6 nJ |
| `500N PLIF (Yalnız Day-0)` + `320-PCA Huber-NLMS` | SNN · 304,5k | 0,6140 | 0,3606 | 0,5127 | 0,4747 | 0,5973 | 268,5 nJ |
| `500N PLIF (Aug-B)` + `PCA-Kalman` (stabil) | SNN · 304,5k | 0,6299 | 0,3119 | 0,5474 | 0,4885 | 0,6407 | 268,6 nJ *(+2.629 nJ KF)* |
| **`500N PLIF (Aug-B) + 320-PCA Huber-NLMS`** *(Önerilen)* | **SNN · 304,5k** | **0,6318** | **0,3395** | **0,5578** | **0,5032** | **0,6555** | **268,6 nJ** (`67,2 µW`) |
| `272N tau_gru (Aug-B) + 320-PCA Huber-NLMS` | **ANN · 304,4k** | **0,6395** | 0,3357 | **0,5767** | **0,5164** | **0,6896** | **1.411,4 nJ** (**5,25× pahalı**) |

*(Aynı gün oturum-içi referans: NeuroBench SNN = `0,593`, NeuroBench ANN = `0,593`; `Spike V9-500N` Day-0 val = **`0,7489`**.)*

### 2. Loco Primatı (`C=192`, 16 Gün Günler-Arası, 4/4 Temiz) — Genellenebilirlik Kıyaslaması

| Model / Rakip | Tür & Boyut | AYAR (`n=3`) | TEST (`n=2`) | EK (`n=2`) | Tüm TEST+EK (`n=4`) |
|---|---|---:|---:|---:|---:|
| `Wiener_D0` (sabit doğrusal) | Doğrusal | — | 0,147 | -0,009 | 0,069 |
| `G0 + Wiener_M` (uyumlu doğrusal) | Doğrusal | — | 0,215 | 0,081 | 0,148 |
| `G0 + Wiener_M + RLS` *(en güçlü klasik)* | Doğrusal + RLS | — | 0,325 | 0,245 | 0,285 |
| `V8 1000N PLIF` (sabit `A`, eski) | SNN · 1,11M | — | 0,105 | -0,566 | -0,231 |
| `V8 1000N PLIF + G0` (5-seed) | SNN · 1,11M | — | 0,362 | 0,101 | 0,232 |
| `V8 1000N PLIF + G0 + Kalman` (`D9L`, 5-seed) | SNN · 1,11M | — | 0,423 | 0,191 | 0,307 |
| `500N PLIF (base)` + `320-PCA Huber-NLMS` | SNN · 304,5k | 0,3972 | 0,4375 | 0,2201 | 0,3288 |
| `500N PLIF (Aug-B)` + `PCA-Kalman` (stabil) | SNN · 304,5k | 0,3867 | **0,4568** | 0,2083 | 0,3326 |
| **`500N PLIF (Aug-B) + 320-PCA Huber-NLMS`** *(Önerilen)* | **SNN · 304,5k** | **0,4236** | 0,4455 | **0,2398** | **0,3427** |

### 3. Altı Temel Ablasyonun Özeti

1. **Day-0 İnce Ayar Ablasyonu (`1000N`):** `branch_readout` (`0,5839`) > `branch_none` (`0,5754`) > `branch_full` (`0,5623`). Omurgayı dondurmak uzak kaymada **+0,0652** koruma sağladı.
2. **Küçültme (`1000N → 500N`) + Seçenek-B:** Yalnız küçültme Aralık gününde kırılganlık yarattı (`500n_base`), ancak Seçenek-B eklendiğinde `500n_augB` **3,64× küçük modelle** `1000n_readout`'ı temiz TEST+EK'te geçti (`0,6555` vs `0,6400`).
3. **Çevrimiçi Kural Ablasyonu (`32-PCA` vs `320-PCA` vs `Kalman` vs `Huber`):** 32 bileşen uzak günlerde dar kaldı (`-0,020`), sönümlemesiz Kalman savruldu (`0,4801`), **Day-0 %95 Huber kırpmalı 320-PCA NLMS** ise test edilen 4 modelin tamamında (Indy PLIF, Indy `tau_gru`, Indy Day-0-only, Loco PLIF) 1. oldu ve stabilize Kalman'dan **7,8× daha hızlı** çalıştı (`~81–88 µs` vs `~626–721 µs`).
4. **Çoklu-Gün Ön-Eğitimi (`ÖN + Day-0` vs `Yalnız Day-0`):** Tek günle bile ilk günden çalışıyor (`0,5973` temiz TEST+EK), fakat 7 geçmiş `ÖN` günü 7,5 aylık kalıcılığa **+0,0583 (`pca_nlms_clip`) / +0,0683 (`G0`)** net katkı koyuyor.
5. **SNN (`PLIF N=500`) vs Eşdeğer Parametreli ANN (`tau_gru N=272`) Pareto Sınırı:** Sürekli `tau_gru` ham R²'de üst sınırı belirliyor (`0,6896` temiz TEST+EK), `PLIF` ise AYAR'ın **%98,8**'ini / temiz TEST+EK'in **%95,1**'ini **5,25× daha düşük ileri-yol enerjisi** ve **161,3× daha düşük tekrarlayan katman enerjisiyle** yakalıyor.
6. **Kanal Kimliği Kopan 2 Kayıt (`ρ ≈ 0` Yapısal Sınırı):** `indy_20160630_01` ve `indy_20170124_01` oturumlarında 96 kanalın yön seçiciliği Day-0 ve komşu günlerle sıfır korelasyonludur; bu iki kayıtta hem `PLIF` hem `tau_gru` düştüğünden (`G0 ≈ -0,05..-0,10`) bu sınır SNN'e değil kanal-indeksine sabitlenmiş giriş katmanına aittir ve tüm Indy raporlarında hem temiz (`n=6`) hem filtresiz (`n=8`) olarak şeffaf biçimde sunulmuştur.

---

## Kurulum ve Yeniden Üretim

```bash
uv sync
uv run pytest tests/v2/
```

Ana deney sürücüleri:

```bash
# 1. Day-0 ince ayar, 32-PCA ve 500N küçültme çalışması
uv run python experiments/v2_v9_study.py all --out-dir runs/v9_specialization_shrink --device cuda --seed 100

# 2. 320-PCA NLMS vs Kalman + Huber kırpma + Seçenek-B çalışması
uv run python experiments/v2_v9_kalman_aug_study.py all --out-dir runs/v9_kalman_augB --device cuda --seed 100

# 3. Hakem ablasyon paketi (Yalnız Day-0, tau_gru vs PLIF + SOP/enerji, Loco 500N)
uv run python experiments/v2_v9_quick_decision.py all --out-dir runs/v9_quick_decision --device cuda --seed 100

# 4. Doğrusal Wiener/RLS tabanları
uv run python experiments/v2_v9_wiener_rls.py --config configs/v2_v9.yaml
```

---

## Teknik Belgeler ve Detaylı Raporlar

- **Mimari ve Denklemler:** [ARCHITECTURE.md](ARCHITECTURE.md) · [Karar Kayıtları](docs/Decision.md) · [Fazlar](docs/PhasesV2.md)
- **Güncel Çalışma Raporları:**
  - [Day-0 Özelleşme, 32-PCA ve 500N Küçültme Raporu](results/v9_study_20261215/specialization_shrink_report.md)
  - [320-PCA NLMS vs Kalman + Huber Kırpma + Seçenek-B Raporu](results/v9_study_20261215/kalman_augB_report.md)
  - [Hızlı Karar Paketi (Yalnız Day-0, PLIF vs tau_gru + Enerji, Loco)](results/v9_study_20261215/quick_decision_report.md)
- **V9 Taban Sonuçları:** [Wiener/RLS](results/v9/wiener_rls_table.md) · [F6 TEST](results/v9/f6_test_table.md) · [F6 EK](results/v9/f6_ext_table.md) · [Stabilizasyon & Simülasyon](docs/V9_Bolum2_Teshis_ve_Kalibrasyon.md)
- **Lisans:** [MIT](LICENSE)
