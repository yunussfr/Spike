# Spike — Kronik Beyin-Bilgisayar Arayüzleri için Seyrek, Nedensel Kapılı Nöromorfik Dekoder

<p align="center">
  <img src="docs/assets/pipeline_overview.jpg" alt="Spike: Kronik BCI Nöromorfik Dekoder Boru Hattı" width="100%" />
</p>

**Spike**, kortikal spike akışından gerçek zamanlı olarak iki boyutlu el hızını $(v_x, v_y)$ çözen, elektrot kaymasına ve kanal kimliği kopuşlarına karşı dayanıklı, düşük güç tüketimli nöromorfik bir dekoderdir. Mimari, temel **V9-500N** omurgasını son **Nedensel Kapılı Set-PLIF (V10 Seçenek A)** kurtarma hattıyla birleştirir.

---

## Bu Mimariyi Farklı Kılan Nedir?

1. **Omurgayı Dondur, Yalnız Okumayı Özelleştir (`Readout-Only` Day-0):** Çoklu-gün ön-eğitiminden sonra Day-0'da tüm ağı ince ayarlamak yerine PLIF SNN omurgası tamamen dondurulur ve yalnız çoklu zaman ölçekli okuma başlıkları Day-0'a çapalanır.
2. **Kaymaya Aşılı Eğitim (`ÖN` + Seçenek-B Pertürbasyonu):** Omurga geçmiş günlerle birlikte kanal-grubu zayıflatması ve hafif kanal takası altında eğitilerek gerçek kronik elektrot kaymasına karşı önceden direnç kazanır.
3. **Ayrık Çift Katmanlı Adaptasyon (Etiketsiz Giriş + Gecikmeli Çıkış):** Girişteki taban/ölçek kayması hareket etiketi gerektirmeden **`G0` Bayesyen filtresiyle** düzeltilir; gecikmeli hız geri bildirimi geldiğinde ise yalnızca düşük boyutlu PCA alt-uzayındaki hafif düzeltme ağırlıkları güncellenir.
4. **Huber Hata Kırpması:** Gecikmeli geri bildirimdeki ani hedef geçişi uç hataları Day-0 dağılım sınırında kırpılarak hem Day-0 kararlılığı korunur hem de karmaşık ikinci derece filtrelere gerek kalmaz.
5. **İmplant Düzeyinde Seyrek SNN Verimliliği:** Hızlı ve yavaş öğrenilebilir zar zaman sabitli PLIF nöronları yüksek seyrek ateşleme ile sürekli ANN rakiplerine göre çok daha düşük enerji bütçesinde çalışır.
6. **Nedensel Kapılı Çift Yol (`V9-500N` + `Set-PLIF`):** Kanal kimliğinin korunduğu normal günlerde doğrudan keskin ana hat (`V9-500N`) çalışır; elektrot düzeninin tamamen koptuğu günlerde ise nedensel kosinüs kapısı otomatik olarak kanal sırasından bağımsız **`Set-PLIF`** kurtarma hattını devreye alır.

---

## Mimari Parçaları (Görsel Modül Rehberi)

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

Geçmiş kayıt günlerini pencere boyu sabit kanal-grubu zayıflatması ve hafif kanal takasıyla birleştirerek omurgayı kronik elektrot kaymasına karşı çevrimdışı aşılama ile eğitir.

---

### 3. Donuk Hızlı/Yavaş PLIF SNN Omurgası *(İndigo / Mor)*
<p align="center">
  <img src="docs/assets/part3_plif_backbone.jpg" alt="Modül 3: Donuk Hızlı/Yavaş PLIF SNN Omurgası" width="76%" />
</p>

Hızlı ve yavaş öğrenilebilir zar zaman sabitli ($\tau_{\text{mem}}$) PLIF nöronlarıyla ağırlıkları sabitlenmiş halde seyrek ikili spike üreterek düşük enerjili zamansal nöral temsiller çıkarır.

---

### 4. Çoklu Zaman Ölçekli Çapalı Okuma Başlıkları *(Zümrüt Yeşili)*
<p align="center">
  <img src="docs/assets/part4_multiscale_readout.jpg" alt="Modül 4: Çoklu Zaman Ölçekli Çapalı Okuma Başlıkları" width="76%" />
</p>

Donuk omurganın seyrek spike çıkışlarını farklı üstel sönümleme pencerelerinde ($\kappa_i$) biriktirip Day-0 çapa ağırlıklarıyla ($W_0$) etiketsiz temel el hızı tahminine ($v_0$) dönüştürür.

---

### 5. Gecikme Telafili PCA Huber-NLMS Adaptasyonu *(Kızıl / Mercan)*
<p align="center">
  <img src="docs/assets/part5_pca_huber_nlms.jpg" alt="Modül 5: PCA Huber-Kırpmalı Gecikmeli NLMS Adaptasyonu" width="76%" />
</p>

Gecikmeli gelen gerçek hız etiketini halka tampondaki ilgili geçmiş PCA özellikleriyle eşleyip Huber kırpmasıyla yalnızca hafif düzeltme ağırlıklarını ($\Delta W$) güncelleyerek nihai tahmini ($\hat{v} = v_0 + \Delta W$) üretir.

---

### 6. Nedensel Kosinüs Kapısı & Set-PLIF Kurtarma Yolu *(Safir Mavisi)*
<p align="center">
  <img src="docs/assets/part6_causal_gate_set_plif.jpg" alt="Modül 6: Nedensel Kosinüs Kapısı ve Set-PLIF Kurtarma Yolu" width="76%" />
</p>

Yalnız geçmiş gecikmeli geri bildirimden hesaplanan fiziksel kanal profiliyle Day-0 hizasını sürekli denetler; normal günlerde ana **`V9-500N`** hattını korurken, kanal kimliği koptuğunda yalnızca kazançlı FiLM ve sıra-bağımsız slot eşleyiciyle **`Set-PLIF`** kurtarma hattını ve sönümlü NLMS'i devreye alır.

---

## Soyut Mantık: Parçalar Birlikte Nasıl Çalışır?

Bu mimariyi karmaşık denklemler olmadan tek bir zihinsel modelle özetlemek mümkündür: **ses stüdyosu + sabit kulak + uyarlanabilir tercüman + akıllı sigorta şalteri**.

- **Modül 1 (`G0`) bir ses mikseri gibidir:** Ertesi gün bazı mikrofonların sesi kısılmış, dip gürültüsü artmış veya bir mikrofon tamamen susmuş olabilir. `G0`, konuşmanın ne anlama geldiğine (etikete) hiç bakmadan her mikrofonun ses seviyesini ilk günkü dengesine geri çeker.
- **Modül 2 (`ÖN + Seçenek-B`) zorlu koşul provasıdır:** Omurga yalnızca tek bir kusursuz günün kaydıyla değil, geçmiş günlerin doğal değişimleri ve eğitim sırasında kasıtlı olarak kısılıp yer değiştiren mikrofon gruplarıyla çalıştırılır; böylece tek bir kanala ezberlemek yerine topluluk dinamiğine güvenmeyi öğrenir.
- **Modül 3 (`Donuk PLIF SNN`) sabit, enerji tasarruflu kulaktır:** Yeni günde kulağın iç yapısına dokunulmaz (ağırlıklar donuktur). Hızlı nöronlar ani yön değişimlerini, yavaş nöronlar ise kol hareketinin sürekliliğini izler; nöronların büyük çoğunluğu her adımda sessiz kalarak güç bütçesini korur.
- **Modül 4 (`Çapalı Okuma`) anlık temel çeviridir:** Kulağın duyduğu seyrek darbeleri farklı hafıza uzunluklarında özetleyip ilk günün kurallarıyla hemen bir hız tahmini üretir; geri bildirimin hiç olmadığı oturumlarda bile sistem bu yoldan tek başına çalışır.
- **Modül 5 (`PCA Huber-NLMS`) sakin ve tutumlu bir tercümandır:** Gecikmeyle "aslında el biraz daha sağa gitti" geri bildirimi geldiğinde, tüm beyni yeniden eğitmek yerine yalnız en çok bilgi taşıyan ana eksenlerdeki küçük düzeltme düğmelerini çevirir; Huber kırpması ise ani hedef geçişlerindeki geçici hatalarda paniklemesini önler.
- **Modül 6 (`Nedensel Kapı + Set-PLIF`) akıllı sigorta şalteri ve kimliksiz yedek stüdyodur:** Normal günlerde şalter en keskin ana hattan şaşmaz; fakat bir sabah mikrofon kabloları tamamen yer değiştirmişse, kapı yalnızca geçmiş geri bildirimden haritanın koptuğunu fark edip şalteri otomatik olarak `Set-PLIF` yedek hattına geçirir. Yedek hat kablo numarasına değil her nöronun kendi hareket karakterine (hız, ivme, sürat, ritim) bakarak kanalları düzenli raflara yerleştirir ve çözümü sıfırdan kurtarır.

---

## Karşılaştırma Tabloları

Tüm deneyler Zenodo 583331 (**Indy** `C=96`, **Loco** `C=192`) üzerinde 4 ms nedensel akış, ortak `G0` giriş uyumu ve 500 ms gecikmeli Day-0 `320-PCA` %95 Huber-NLMS protokolüyle (`seed=100`, sıfır gelecek sızıntısı) yürütülmüştür.

### 1. Indy (`C=96`, 7,5 Ay Günler-Arası) — 2026 SOTA Rakipleri ve Spike Ailesi

| Model (Aile & Yıl) | Aktif Param | İleri Enerji (45 nm) | DAY0 Val | 6-AYAR | Temiz `n=6` (`G0` / `+NLMS`) | Kopuk `n=2` (`G0` / `+NLMS`) | **Tüm `n=8` (Filtresiz)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `G0 + Wiener + RLS` *(en güçlü klasik)* | ~2k | — | — | `0,429` | — | — | `0,413` |
| **Resmî APST** *(Eyl 2026, donuk Day-0, `10+5` ep)* | 3.550.492 | Yoğun TF | `0,7317` | `0,4539` | `0,4277` / `0,5160` | `-0,0387` / `-0,0203` | `0,3819` |
| **Resmî APST** *(Eyl 2026, çevrimiçi 10 sn profil)* | 3.550.492 | Yoğun TF | `0,5658` | `0,3633` | `0,3785` / `0,4294` | `+0,1731` / `+0,1714` | `0,3649` |
| **ABACUS / `tinyRSNN`** *(Ara 2026, Zenke Lab SNN)* | **10.502** | **28,4 nJ** (`7,1 µW`) | `0,7079` | `0,5281` | `0,4950` / `0,5493` | `-0,1115` / `-0,0126` | `0,4088` |
| **Unified Tokenizer (UT)** *(Ara 2026, NeuralVAE+GRU)* | 548.946 | Yoğun Conv2D+GRU | `0,6667` | `0,5586` | `0,5483` / `0,5840` | `-0,0588` / `-0,0875` | `0,4161` |
| `V9 1000N PLIF + G0 + Kalman` *(eski taban)* | 1.110.000 | ~1.000+ nJ | — | — | — | — | `0,4810` |
| **Spike V9-500N** *(`55+40` ep)* | 304.510 | 268,6 nJ (`67,2 µW`) | `0,7491` | `0,6319` | `0,6129` / `0,6558` | `-0,0744` / `+0,0488` | `0,5040` |
| `tau_gru N=272` ANN *(eşdeğer param., 5,25× enerji)* | 304.378 | 1.411,4 nJ (`352,8 µW`) | **`0,7625`** | **`0,6395`** | `0,6685` / **`0,6896`** | `~0,00` | `0,5164` |
| **Spike V10.2 Set-PLIF** *(7B/96-slot tek başına)* | 312.205 | 294,4 nJ (`73,6 µW`) | `0,6067` | `0,5537` | `0,5438` / `0,5833` | `+0,2855` / `+0,2964` | `0,5116` *(raw: `0,5186`)* |
| **Spike V10 Seçenek A (Nedensel Kapı, `G0`)** | 304–312k | **67–74 µW** | `0,7487` | `0,5836` | `0,6129` | `+0,2779` | `0,5292` |
| **Spike V10 Seçenek A (Nedensel Kapı, `+NLMS`)** | 304–312k | **67–74 µW** | **`0,7491`** | **`0,6319`** | **`0,6558`** | **`+0,3059`** | **`0,5683` (#1)** |

*(Aynı gün NeuroBench referansı: SNN `0,593`, ANN `0,593`. Eşit kısa eğitim `10+5` ep temiz `n=6` `+NLMS`: Resmî SPINT `-0,0414`, Resmî APST `0,5162`, Spike `0,6047`.)*

### 2. Loco (`C=192`, 16 Gün, Sıfır Ayar Değişikliği) — Sigorta Testi

| Model / Koşul | Parametre | Enerji (`250 Hz`) | DAY0 Val | 3-AYAR | Normal TEST+EK (`n=4`) | %100 Sentetik Kopuk TE (`n=4`) |
|---|---:|---:|---:|---:|---:|---:|
| **Resmî APST** *(önceki pilot)* | 3.550.492 | Yoğun TF | — | — | `-1,016` | — |
| `G0 + Wiener + RLS` | ~4k | — | — | — | `0,285` | — |
| **Spike V9-500N** (`G0` / `+NLMS`) | 352.510 | 122 µW | `0,2083` / **`0,3185`** | `0,3718` / `0,4226` | `0,2488` / `0,3421` | `-0,1938` / `-0,0366` |
| **Spike V10.2 Set-PLIF** (`G0` / `+NLMS`) | **312.205** | **85,1 µW** | `-0,8215` / `-0,0021` | `0,4097` / **`0,4486`** | `0,3615` / **`0,3840` (#1)** | `+0,2912` / `+0,2933` |
| **Spike V10 Seçenek A** (`G0` / `+NLMS`) | 312–352k | 85–122 µW | `-0,5458` / `0,2272` | `0,3788` / `0,4313` | `0,2506` / `0,3275` | `+0,2913` / **`+0,2978` (#1)** |

### 3. Mimari Önerilerin Gelişimi (Indy `C=96`, `+NLMS`)

| Öneri / Varyant | Yapısal Fark | Eğitim | Param | Temiz `n=6` | Kopuk `n=2` | **Tüm `n=8`** |
|---|---|---|---:|---:|---:|---:|
| **V10.0 Set-PLIF** *(Pilot 1)* | `4B` profil, `64` slot, `γ+β` FiLM | `12+5` ep | ~294k | `0,4256` | `+0,1544` | `0,3578` |
| **V10.1 Set-PLIF** *(Pilot 2)* | `4B` profil, `64` slot, güncellenmiş profil penceresi | `12+5` ep | 294.068 | `0,4551` | `+0,1772` | `0,3856` |
| **V10.2 Set-PLIF** *(Pilot)* | `7B` fiziksel profil, `96` slot, yalnız-kazanç FiLM, sönümlü NLMS | `12+5` ep | 312.205 | `0,5752` | `+0,2565` | `0,4956` |
| **V10.2 Set-PLIF** *(Tam)* | Aynı mimari tam eğitim (`damped` / `raw`) | `55+40` ep | 312.205 | `0,5830` | `+0,2970` | `0,5115` *(raw: `0,5186`)* |
| **V10 Seçenek A (Kapılı)** | Nedensel kosinüs kapılı çift yol (`V9-500N` + `V10.2`) | Hazır | 304–312k | **`0,6558`** | **`+0,3059`** | **`0,5683`** |

---

## Kurulum ve Yeniden Üretim

```bash
uv sync
uv run pytest tests/v2/
```

```bash
# V9-500N (Aug-B + 320-PCA Huber-NLMS)
uv run python experiments/v2_v9_kalman_aug_study.py all --out-dir runs/v9_kalman_augB --device cuda --seed 100

# V10.2 Set-PLIF (7B fiziksel profil, 96 slot)
uv run python experiments/v2_v10_set_plif.py --out-dir runs/v10_set_plif_p7_s96_full_indy --profile-dim 7 --n-slots 96

# V10 Seçenek A (Nedensel Kapı) + 2026 SOTA Rakipleri + Loco Sigorta Testi
uv run python experiments/v2_v10_optionA_and_apst.py
uv run python experiments/v2_v10_paket1_rivals.py
uv run python experiments/v2_v10_loco_insurance.py
```

---

## Teknik Belgeler ve Detaylı Raporlar

- **V10 Kıyaslama ve Öneriler:** [Indy 2026 SOTA Kıyaslama Raporu](results/v10_benchmark/paket1_indy_report.md) · [Loco Sigorta Raporu](results/v10_benchmark/loco_insurance_report.md) · [V10 Öneri Gelişim Raporu](results/v10_benchmark/v10_proposals_report.md) · [Özet Grafiği](results/v10_benchmark/indy_paket1_summary.png) · [Oturum Grafiği](results/v10_benchmark/indy_paket1_sessions.png)
- **Günler-Arası Pilotlar:** [Aday Kıyaslaması (TCN/ABACUS/APST/SPINT)](docs/Crossday_Candidates.md) · [Kısa Resmî Kıyas (`10+5` ep)](docs/Indy_Short_Comparison.md) · [Ham Çıktılar](results/crossday_pilots/)
- **V9 Çalışma Raporları:** [Day-0 Özelleşme & 500N](results/v9_study_20261215/specialization_shrink_report.md) · [320-PCA NLMS vs Kalman & Aug-B](results/v9_study_20261215/kalman_augB_report.md) · [Hızlı Karar (PLIF vs `tau_gru`, Loco)](results/v9_study_20261215/quick_decision_report.md) · [Önceki Çıkış/RL Önerileri](results/v9_readout_proposals/)
- **Mimari ve Karar Kayıtları:** [ARCHITECTURE.md](ARCHITECTURE.md) · [Karar Kayıtları](docs/Decision.md) · [Fazlar](docs/PhasesV2.md) · [Lisans (MIT)](LICENSE)
