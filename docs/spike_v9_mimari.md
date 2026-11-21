# Donuk dünya modeli V9 girişini etiketsiz öğretir

V8'de çevrimiçi W_in plastisitesini çökerten beş sorunun ortak bir kökü var: kanal düzeyinde ve etiketsiz çözülebilen bir problemde, iki boyutlu, 500 ms gecikmeli ve gürültülü bir hız hatası 96–192 bin sinapsa okuma ağırlıkları üzerinden dağıtıldı. V9'un merkezindeki öneri bu öğrenme sinyalini değiştirmek. Day-0'da uydurulup çevrimiçi dondurulan, düşük boyutlu (q ≈ 8–20) gizil bir dünya modeli (yeni "beyincik", Beyincik-WM) her blokta **C tane gecikmesiz kanal artığı** üretir. Bu artıklar W_in'in kendisini değil, yalnızca **2C kanal kazancını ve ofsetini** (W_in'in sütun kazançları) öğretir. Kural log-det terimi, gizil moment KL'si, çapa ve "pişmanlık" sıfırlamasıyla çöküşe karşı korunur. Bu yapının dört dayanağı var: NoMAD'ın donuk dinamik modeli ile etiketsiz giriş hizalaması ([Karpowicz vd. 2025](https://pubmed.ncbi.nlm.nih.gov/40389429/)), Kao'nun "dinamiği hatırla, gözlem modelini uyarla" yaklaşımı ([Kao vd. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5547077)), yalnız ilk katmanı uyarlayan SNN TTA ([Tang 2026](https://arxiv.org/pdf/2606.14866)) ve yerel kazanç kurallarının istatistik eşlemeyi gerçekleştirebilmesi ([Duong vd. 2023](https://arxiv.org/pdf/2301.11955)). Mimarinin geri kalanı aynı mantığı izler:

| Bileşen | V9 biçimi |
|---|---|
| Giriş normalizasyonu | R5'in yerine Day-0/ÖN önselli, her zaman açık kanal başına Kalman moment izleyici |
| Sensör | BOCPD enerji skorunun yerine ham sayımlar üzerinde işaretli kanal CUSUM'ları → yapışkan HMM |
| Okuma | Gecikmeyi döngüden çıkaran (Smith tahmincisi benzeri), düşük boyutlu, rejime bağlı Kalman okuma |
| Konsolidasyon | "Sakinlik = geri dön" kuralı yerine Benna–Fusi tipi hızlı–yavaş bağlaşım |

"Duygu" sözcükleri dört kesin istatistiğin adı olur: tonik arousal = P(kaymış rejim), fazik arousal = değişim noktası olasılığı, valens = etiketsiz uyumsuzluk eğilimi, baskınlık = kontrol edilebilirlik. Güven üç ayrı bileşene ayrılır. Hiçbir V9 mekanizması henüz Spike verisinde test edilmedi. Çıta R5'tir (V8 AYAR Day-k R² Indy 0,543 / Loco 0,261). n = 3 AYAR oturumuyla kesin Wilcoxon'un ulaşabileceği en küçük p 0,25 olduğundan kararlar sentetik kayma enjeksiyonu, genişletilmiş AYAR kümesi ve önceden kayıtlı karar kapılarıyla verilmelidir.

**Kanıt etiketleri (raporun tamamında):**

| Etiket | Anlamı |
|---|---|
| **[Y]** | Yayımlanmış bulgu; kaynağı bağlantılı ve araştırma notlarında açılarak doğrulanmış |
| **[Y†]** | Yayımlanmış standart kaynak; notlarda oturum içinde yeniden açılmadı (araştırmacının bilgisi, DOI ile). Ayrıntılı sayılar yayın öncesi kontrol edilmeli |
| **[P]** | Spike proje ölçümü (Decision.md, ARCHITECTURE.md, V8 sonuç özeti). Hakemli değil. AYAR'da n = 3 oturum × 3 seed |
| **[T]** | Notlardaki türetme, hesap ya da oyuncak simülasyon. Yayımlanmamış ama denetlenebilir |
| **[H]** | Hipotez ya da tasarım önerisi. Test edilmedi |

---

## Göz önünde tutulacak tablo: veri, çözülen problem ve on iki açık sorun

**Veri ve problem**

| Başlık | İçerik |
|---|---|
| Veri | NeuroBench Primate Reaching = Zenodo 583331 (O'Doherty). Indy 96 kanal (M1), Loco 192 kanal. 4 ms spike sayımları. Hedef 2-B el hızı, ölçüt R². İmleç parmak ucunun afin dönüşümüdür. Uzanmalar kendi hızında yapılır, denemelere bölünmemiştir ([Zenodo 583331](https://zenodo.org/record/583331)) [Y] |
| Oturum rolleri | Hayvan başına ÖN (Day-0 öncesi gerçek günler: Indy 7, Loco 2), Day-0, AYAR (3), TEST (Indy Day-k +8 / +223 gün, ayrıca 6 EK), ayarsız EK ([KR-049, KR-051](/home/claude/repo/Spike/docs/Decision.md)) [P] |
| Model | M kolu: ÖN + Day-0 ile çevrimdışı eğitilmiş 500 hızlı + 500 yavaş LIF omurga, çevrimiçi **DONUK**. 5 başlıklı doğrusal okuma (τ_read 16–160 ms) ([ARCHITECTURE.md §12.4, §12.21](/home/claude/repo/Spike/ARCHITECTURE.md)) [P] |
| Çözülen problem | Günler arası kayma ve elektrot kaybı altında R²'yi korumak. Çevrimiçi , açık formüllü kurallar kullanılabilir |
| Kısıtlar | Omurga çevrimiçi değişmez. Test bölmesinde ayar yapılmaz. İstatistik birimi oturumdur (seed'ler önce ortalanır), kesin Wilcoxon + Holm. n = 3 AYAR oturumunda en küçük p = 0,25 |
| Çıta (V8, AYAR, Day-k R², Indy / Loco) [P] | R5 0,543 / 0,261 · D7 + gecikmeli gerçek etiket 0,503 / 0,264 · D7 0,444 / 0,220 · A (donuk) 0,406 / 0,224 · B7 0,394 / 0,226 · G7 (Degenhart) 0,321 / 0,202 ([V8 özeti](/mnt/user-data/uploads/db5d7da4-attachment.txt)) |

**Açık sorunlar**

| # | Sorun | Gözlem [P] | Kısa kök neden |
|---|---|---|---|
| S1 | Çevrimiçi W_in kuralı çöküyor | KR-045, Day-k: Loco B 0,044; W, η_in 0,1 / 1 / 10'da 0,048 / −0,22 / −0,93. Indy 0131: B 0,07; W 0,1 → 0,15, W 1 → −0,12 | Beş alt neden (i)–(v), aşağıda |
| S2 | Efference copy yeni bilgi taşımıyor | Katkı Indy −%0,7, Loco %0,0 (KR-050) | v̂, beyinciğin zaten gördüğü izlerin doğrusal fonksiyonu |
| S3 | 4 ms'de "son değeri tekrarla" beyinciği yeniyor | Beyincik kopyadan 9,2× (Indy) / 5,2× (Loco) kötü (KR-050) | 4 ms ufku gürültü sınırlı; kanal uzayında kayıplı yeniden kurma |
| S4 | BOCPD sensörü Indy'de kör | 3 AYAR oturumunun 2'sinde a ≈ 0,03. +114 gün oturumunda R5 +0,21 kazanıyor | Enerji skoru, AR(1) yeniliğinin (1−ρ) bastırması, kanal ortalaması, τ_T'nin 0,02'ye ezilmesi |
| S5 | ReFIT niyet etiketi zayıf | Gerçek hıza R² 0,44–0,75. Gecikmeli gerçek etiket 6 oturumun 5'inde daha iyi. Bir Loco oturumunda D7 0,264 < A 0,360 | Açık döngüde imleç = el; düz çizgi varsayımı yanlış |
| S6 | Degenhart hizalaması zarar veriyor | G7 < A. Loco'da çıkarılınca D7 +0,03 | Gizilden kanal uzayına geri yansıtma |
| S7 | Gecikmeli NLMS kararlılık sınırı | Day-k: 1× / 3× / 10× η_0 → 0,167 / 0,180 / −0,346; 30× NaN (KR-047) | Gecikmeli LMS sınırı ≈ 1/D ile küçülüyor |
| S8 | Konsolidasyon kapalı | Sensör yanlışlıkla sakinleşirse öğrenilen uyum ~40 s'de siliniyor | "Alarm yok" ile "Day-0'a dönüldü" aynı sayılıyor |
| S9 | Hızlı popülasyon bandın altında | Ateşleme 0,006–0,013 (bant 0,02–0,08) | Girdi sürüşü düşüyor (hipotez) |
| S10 | Loco Day-0 zayıf | Day-0 val R² 0,41–0,48 | Loco'nun tavanı bu oturumla sınırlı |
| S11 | R5'in Day-0 bedeli | Day-0'da −0,03…−0,05 (KR-045). V6'da R5 0,738, D 0,775 (KR-048) | Kısa τ davranışa bağlı oran modülasyonunu izliyor |
| S12 | İstatistiksel güç | n = 3 → p ≥ 0,25 | AYAR kümesi küçük |

---

## V9'un özü: iki denklemlik etiket yerine her blokta C denklemlik öğretmen

Diyagramda düz oklar veri yolunu, kesikli oklar öğrenme sinyallerini, kalın oklar kontrol sinyallerini (regülatörler) gösterir. Hiçbir öğrenme sinyali hem girişi hem okumayı eğitmez (KV3, aşağıda).

```mermaid
flowchart TB
  subgraph GIRIS["Giriş katmanı · 4 ms · C = 96 / 192 kanal"]
    RAW["Ham sayım n(t)"] --> ENC["Kodlayıcı: Anscombe + Day-0 z-skoru → z(t)"]
    ENC --> DEAD["Ölü kanal testi<br/>Poisson sessizlik"]
    DEAD --> G0["G0 · kanal başına Kalman moment izleme<br/>Day-0 / ÖN önselli · her zaman açık"]
    G0 --> G1["G1 · kanal kazancı ve ofseti<br/>z′ = a⊙z̃ + b · 2C parametre"]
    G1 --> G2["G2 · güvenilmez kanal → WM tahminiyle doldurma"]
    G2 --> CLIP["Yumuşak kırpma 3·tanh(z′/3) → x′(t)"]
  end
  CLIP --> BB["Donuk LIF omurga · M kolu<br/>W_in, W_rec, τ donuk · ϑ homeostazı"]
  BB --> TR["Okuma izleri r^(k), 5 başlık"]
  TR --> RO["Okuma: v̂ = W0·r + Δᵀz<br/>alt-uzay Kalman, k ≈ 64 / başlık"]
  RO --> OUT["v̂(t) → prequential R²"]

  G1 -.->|"z̄′ · 16–20 ms blok"| WM["Beyincik-WM · donuk Day-0 gizil LDS<br/>q ≈ 8–20 · ufuk 48–200 ms"]
  WM -.->|"kanal artığı ε_i / r_i"| G1
  WM -.->|"tahmin c_iᵀĥ + d_i"| G2

  RAW --> SEN["Sensör · L1 kanal CUSUM'ları → L2 toplama → L3 yapışkan HMM"]
  WM -.->|"ölçekten bağımsız skorlar"| SEN
  OUT -.->|"hız sapması, projeksiyonlu sapma"| SEN
  SEN ==>|"A_ton, Ω, π0, FDR listesi"| GATE["Kapılar h_m · Bayes eşikleri a*_m"]
  GATE ==>|"Q_jump·Ω"| G0
  GATE ==>|"η_a(t)"| G1
  GATE ==>|"h_G2"| G2
  GATE ==>|"Q_t, OU çapa, BF bağlaşımı g"| RO

  LAB["Etiket: 500 ms gecikmeli gerçek hız = üst sınır<br/>ReFIT yalnız yön bileşeni, kendi R'si"] -.->|"halka tampon D = 125"| RO
```

| Bileşen | Öğrenen parametre sayısı | Öğrenme sinyali | Etiket? | Zaman ölçeği |
|---|---|---|---|---|
| G0 moment izleyici | 2C durum (m_i, ln v_i) + belirsizlik P_i | Kanalın kendi blok momentleri | Hayır | Erken: sözde-sayım önseli; kararlı: τ∞ = BΔt·√(r/q), taban 60–120 s [T] |
| G1 kanal kazancı / ofseti | 2C = 192 (Indy) / 384 (Loco) | Donuk WM'nin kanal artığı ε_i / r_i | Hayır | 30–120 s; çapa 10–30 dk [T] |
| G2 doldurma / düşük rank | 0 (+2Ck kapılı) | WM tahmini + sensörün FDR listesi | Hayır | Dakikalar; kapılı [H] |
| Beyincik-WM | 0 (çevrimiçi donuk) | — (Day-0'da EM / alt-uzay tanılama) | — | Adım 16–20 ms |
| Sensör | 0 (sabit, kalibre) | Ham sayımlar, WM skorları, çıktı izleyicileri | Hayır | Blok 200 ms, karar 1 s |
| Okuma Kalman | 2k' ≈ 640 (+bias) | Gecikme telafili etiket yeniliği | Evet (yalnız burada) | Etkin bellek √(R/Q) örnek |
| Omurga (W_in, W_rec, τ) | 0 | — | — | Donuk; yalnız ϑ homeostazı |

---

## Beş W_in sorunu beş lehte mekanizmaya dönüşüyor

Her satır aynı üç adımı izler: tez (V8'de ne yapıldı), antitez (kanıt ve başarısızlığın nedeni), sentez (V9 mekanizması). Son sütun, sorunun neden artık sistemin *lehine* çalıştığını söyler.

| Sorun | Tez (V8, §12.13) | Antitez: kanıt ve neden | Sentez: V9 mekanizması | Neden artık lehte |
|---|---|---|---|---|
| **(i) Az bilgi, çok parametre** | 2-B, 500 ms gecikmeli, gürültülü e_v ile 96k–192k W_in ağırlığı güncellenir | LMS'te uyumsuzluk M = n/(4·τ_mse): sabit fazla hatada uyum süresi parametre sayısıyla doğrusal büyür ([Widrow vd. 1976](https://people.ece.cornell.edu/johnson/pubLinxEE/IEEE-Proc-8-1976)) [Y]. %10 uyumsuzluk için W_in ≈ 8–16 dk *bağımsız* örnek ister. 4 ms etiket özilintisiyle bu ~50–100 kat büyür [T]. Indy 0131'in val dilimi 83 s [P] | Öğrenen parametre sayısı 2C'ye iner (W_in'in sütun kazançları). Öğretmen her blokta C boyutlu, gecikmesiz kanal artığıdır. Etiket yalnız okumanın k ≈ 64 boyutlu alt-uzayındaki ~10² parametreyi öğretir | Sinyal yoğun: her blokta C denklem, etikette 2. Bir kanalın istatistiği *hangi* kanalın kaydığını da söyler [T] |
| **(ii) Yanlış kredi ataması** | L = W̄ᵀe_v; ΔW_in ∝ (L ⊙ ψ̄)·x̃ᵀ. Kredi okuma ağırlıklarıyla dağıtılır | Güncellemenin nöron tarafındaki yönü diag(ψ̄)·span(W̄) içinde, adım başına en çok 2 boyutlu. c kanalının kazanç kayması W_in[:,c] yönünde ve bu yön R^1000'de geneldir; yalnız 2-B izdüşümü öğrenilebilir [T]. Dar katman darboğazı DFA'da hizalanmayı engelliyor ([Launay vd. 2019](https://arxiv.org/abs/1906.04554v1)) [Y]. Sözde türev eşikten uzakta sıfıra iniyor ([Bellec vd. 2020](https://link.springer.com/article/10.1038/s41467-020-17236-y)) [Y]. Surrogate öğrenme türevin ölçeğine duyarlı ([Zenke & Vogels 2021](https://zenkelab.org/2020/06/robustness-of-surrogate-gradient-learning/)) [Y]. Yeni günde ateşleme 0,006–0,013 [P] | Kanal-yerel kredi: kanal i'nin artığı yalnız a_i ve b_i'yi günceller. ψ öğrenme yolundan çıkar. Kalman önseli bilgi taşımayan sessiz kanalda adımı kendiliğinden küçültür | Düşük ateşleme artık bir *kanıttır*: oran-oranı CUSUM'u ve işaretli skor oran düşüşünü doğrudan görür. Indy'deki 0,084 → 0,037 düşüşü 200 ms blok başına kanal başına ≈ 0,83 nat bilgi taşır [T] |
| **(iii) İki öğrenici birbirini kovalıyor** | Okuma ve W_in aynı e_v'den öğrenir. W_in'in geri beslemesi hareketli okumanın kendisidir | Borkar'ın koşulları ihlal ediliyor: hızlı öğrenicinin dengesi λ(y) yerine anlık durumu kullanılıyor ve b/a → 0 sağlanmıyor ([Borkar](https://arxiv.org/html/2412.19872v1)) [Y]. Eş-uyarlanan öğreniciler tatlı noktanın dışında kolayca takılıyor ya da senkron dışına çıkıyor ([Müller vd. 2017](https://scienceportal.tecnalia.com/en/publications/a-mathematical-model-for-the-two-learners-problem/)) [Y]. KR-046'da bağlaşık kapalı döngü kendini söndürdü, bağlaşımsız sensör çalıştı [P] | Kaskad yapı: giriş etiketsiz WM olabilirliğinden ve sabit Day-0 matrislerinden öğrenir, okuma etiketten öğrenir. Okuma, girişteki uyumu süreç gürültüsü olarak görür (c_φ‖Δφ‖² terimi Q'ya eklenir) | Jakobyen blok alt-üçgen olur, dolayısıyla çiftin kararlılığı = her bloğun kendi kararlılığı [T]. Giriş uyumu okumaya "şimdi daha hızlı öğren" bilgisini taşır |
| **(iv) Gecikmeli LMS kararlılık sınırı** | Hata e = y_{t−d} − v̂_{t−d} bayat ağırlıkla hesaplanır, güncel ağırlığa uygulanır | Ortalama kararlılık: μλ_i < 2·sin(π/(2(2D+1))) ([Levin–May, Kipnis & Komissarova](https://emis.univie.ac.at/journals/HOA/ADE/Volume2006/031409.pdf)) [Y]. D = 125'te ≈ 0,0125, yani gecikmesiz duruma göre ~160 kat dar [T]. Ortalama-kare sınırı 2/((N+2+2D)σ²) ([Khan & Gustafsson](https://arxiv.org/pdf/2306.00147)) [Y]. Bu sınırlar gözlenen kararlı 4,5·10⁻³ ile ıraksayan 1,5·10⁻² arasına düşüyor [T/P]. Bayat gradyanla doğrusal gecikme cezası kaçınılmaz ([Arjevani vd. 2020](https://proceedings.mlr.press/v117/arjevani20a.html)) [Y] | Girişte gecikme yok: WM artığı anında gelir. Okumada gecikme telafili yenilik kullanılır: güncel ağırlık × depolanmış regresör (DLMS → LMS dönüşümü, [Poltmann 1995](https://dblp.org/rec/journals/spl/Poltmann95), yalnız başlık doğrulandı) | Gecikme döngüden çıkar, NLMS 0 < η < 2'de kararlı olur [T]. 500 ms'lik tampon artık bir *geriye bakış penceresi*: blok ortalaması, tampon üzerinde doğrulama, geriye dönük etiket |
| **(v) Etiketsiz çözülebilir probleme etiketli araç** | Kaymayı etiket hatasıyla düzeltme denemesi | Etiketsiz R5 en iyi tek bileşen. Indy'de gecikmeli gerçek etiketli D7'yi bile geçiyor (0,543 > 0,503) [P]. Yalnız ortalama yeniden kalibrasyonu, denetimli yeniden kalibrasyonun medyan 0,78'ini geri kazanıyor ([Wilson vd. 2023](https://www.biorxiv.org/content/10.1101/2023.02.03.527022.full.pdf)) [Y] | Önce etiketsiz katmanlar (G0, G1, G2) ölçek, ofset ve güvenilmezlik kaymasını düzeltir. Etiket yalnız okumadaki *artığı* öğretir: volatilite Q'ya, etiket kalitesi R'ye girer | Etiketler sürücü değil *izleyici* olur: NIS, baskınlık (kontrol edilebilirlik) ve üst sınır koşulu |

### Giriş plastisitesi iskeleti: 96 bin sinaps yerine 2C kanal kazancı

Önerilen kural, NoMAD'ın "donuk dinamik modeli + etiketsiz olabilirlik + gizil moment eşleme" fikrinin ([Karpowicz vd. 2025](https://pubmed.ncbi.nlm.nih.gov/40389429/)) [Y] çevrimiçi, yerel ve gradyansız bir köşegen karşılığıdır. NoMAD'ın kendisi ise hizalama ağını yeni günün verisinde BPTT ile eğitir. Kural üç katmanlıdır (G0, G1, G2) ve isteğe bağlı bir post-sinaptik homeostat (H) ekler. Formüller notlardaki türetmelerdir [T]. Dönüşüm kırpmadan **önce** z alanında uygulanır, böylece kırpma anlamını korur. V8'deki R5 x_norm üzerinde (kırpmadan sonra) çalışıyordu; yerleşim bir ablasyondur.

**G0: Day-0/ÖN önselli Kalman moment izleme.** R5'in yerini alır, her zaman açıktır. Kaynak notlar: sözde-sayım önseli için Schneider vd. ([arXiv 2006.16971](https://arxiv.org/abs/2006.16971)) [Y†]; akışta kaynak önselinin ve EMA'nın işe yaraması için Wimpff vd. ([arXiv 2311.18520](https://arxiv.org/pdf/2311.18520)) [Y].

```
Her blokta (B = 25 adım = 100 ms), kanal i:
  ȳ_i = blok_ort(z_i);   s_i = blok_ort((z_i − m_i)²)
  P_i ← P_i + q_i + Q_jump·Ω(t)                     # Ω: fazik arousal (değişim noktası olasılığı)
  K_i = P_i / (P_i + r_i),   r_i ≈ v_i·F_i / B       # F_i: özilinti şişme çarpanı (Day-0'da ölçülür)
  m_i ← m_i + K_i·(ȳ_i − m_i);   P_i ← (1 − K_i)·P_i
  ℓ_i = ln v_i için aynı skaler filtre: gözlem ln s_i, gözlem gürültüsü ≈ (κ_i − 1)·F_i / B
  ã_i = exp(½·(ln v0_i − ℓ_i));   b̃_i = m0_i − ã_i·m_i;   z̃_i = ã_i·z_i + b̃_i
Başlangıç (her akışta, Day-0 akışı dahil): m_i = m0_i, ℓ_i = ln v0_i, P_i = P0_i
  P0_i: ÖN günlerinden ölçülen, kanal istatistiğinin günler arası varyansı
Erken davranış:  m_i ≈ (N0·m0_i + n·ȳ_i)/(N0 + n),  N0 = r_i / P0_i    (Schneider tipi sözde-sayım önseli)
Kararlı hal:     K∞ ≈ √(q_i / r_i)  ⇒  τ∞ ≈ B·Δt·√(r_i / q_i);  taban τ_max ≈ 60–120 s
  q_i: Day-0'ın oturum içi kayma hızı
```

**G1: WM öğretmenli kanal kazancı ve ofseti.** Yeni giriş plastisitesi budur.

```
Donuk Beyincik-WM (Day-0 train'de uydurulur; q ≈ 8–20 gizil; adım 16–20 ms):
  A, C, d, Q, R = diag(r_i), kararlı Kalman kazancı K_f, yenilik kovaryansı S
Filtre (G1 çıktısının blok ortalaması z̄′ üzerinde):
  ĥ⁻ = A·ĥ;   e = z̄′ − C·ĥ⁻ − d;   ĥ = ĥ⁻ + K_f·e
  ε_i = z̄′_i − (c_iᵀ·ĥ + d_i)          # sonsal artık;  Kalman özdeşliği: ε = R·S⁻¹·e  ⇒  (S⁻¹e)_i = ε_i / r_i
Amaç = HAM verinin olabilirliği:
  ℓ = ½·eᵀS⁻¹e − Σ_i ln a_i  [ + β·KL( N(μ̂_h, Σ̂_h) ‖ N(μ0_h, Σ0_h) ) ]
Yerel güncellemeler (yarı-gradyan: ĥ⁻ sabit tutulur; a için göreli gradyan):
  b_i    ← b_i    − η_b·(ε_i − ε̄0_i) / r_i
  ln a_i ← ln a_i − η_a(t)·[ ε_i·(z′_i − b_i) / ĉ0_i − 1 ]
  ε̄0_i = E_Day0[ε_i],   ĉ0_i = E_Day0[ε_i·z′_i]
    → Day-0 val'de ölçülen ampirik hedefler; Day-0'da beklenen adım tam sıfır (model yanlış belirlenmiş olsa bile)
Çapa:     (ln a_i, b_i) ← (1 − α_in)·(ln a_i, b_i),   α_in = Δt / τ_anc,   τ_anc ≈ 10–30 dk
          (sıfır = G0 çözümü; G1 yalnız G0'ın üzerindeki artığı öğrenir)
Sınırlar: |ln a_i| ≤ ln 3,  |b_i| ≤ b_max
Çıktı:    z′ = a ⊙ z̃ + b      # W_in·diag(a)·z̃ + W_in·b: W_in'in sütun (pre-sinaptik) kazançları
Poisson varyantı (G1-P):  λ̂_i = g_i·exp(c_iᵀĥ⁻ + d_i)·Δt;   ln g_i ← ln g_i + η_g·(n_i − λ̂_i)
```

Neden yalnız bu artık? Bir kanalın kazanç kayması, ancak çapraz kanal fazlalığı sayesinde tanımlanabilir: kanal, ortak gizilin öngördüğüyle çelişir. Doğrusal-Gauss bir modelde üç klasik öz-denetimli amaç aynı kanal-yerel sinyali verir: sonraki adım tahmini, sonsal yeniden kurma ve maskeli kanal (co-smoothing) yeniden kurma. Bu sinyal (S⁻¹e)_i = ε_i / r_i'dir [T]. Kural, kanal i için yalnız kendi girdisini, kendi artığını ve k boyutlu yukarıdan tahmini kullanır (öngörücü kodlama yerelliği).

**G2: güvenilmez kanal ve kimlik değişimi.** Ölü kanal dedektörünün genellemesidir [H].

```
u_i = EMA(ε_i²) / ĉ0_i
i sensörün FDR listesindeyse ve u_i ≫ 1 sürüyorsa:
  r_i ← ρ_inf·r_i                                  # Kalman "eksik veri": kanal gözlemden düşer
  z′_i ← (1 − w_i)·z′_i + w_i·(c_iᵀ·ĥ⁻ + d_i)      # WM tahminiyle doldurma
Ölü kanal: w_i = 1 (V8'deki sabit m0_i yerine WM tahmini)
İsteğe bağlı düşük rank (yalnız h_G2(A_ton) > 0 iken, dakikalar ölçeğinde):
  z′ = a⊙z̃ + b + U·(Vᵀ·z̃),   U, V ∈ R^{C×k},  k ≤ 4,  U0 = 0   (LoRA tipi özdeşlik başlangıcı)
```

**H: post-sinaptik homeostat** (isteğe bağlı, ablasyon) [H]. ϑ_j ← clip(ϑ_j + η_h·(r̄_j − r0_j), ϑ_min, ϑ_max). Burada r0_j nöronun *kendi* Day-0 oranıdır (mevcut `homeo_target: day0` seçeneği) ve τ_h ≈ 1–5 dk'dır. Sabit hedefli homeostaz oturum içinde zarar vermişti (KR-042). Day-0 hedefli homeostaz günler arası 0,10'da kaldı, R5 ise 0,19 verdi (KR-045) [P]. Bu yüzden H çekirdek değil, "girdi sürüşü düşüşü mü, temsil değişimi mi?" sorusunu ayıran bir tanı ablasyonudur.

```mermaid
flowchart LR
  Z["z(t) kodlanmış girdi"] --> G0["G0 · m_i, ln v_i, P_i<br/>Kalman moment izleme"]
  G0 -->|"z̃ = ã⊙z + b̃"| G1["G1 · z′ = a⊙z̃ + b"]
  G1 --> BLK["Blok ortalaması z̄′ · 16–20 ms"]
  BLK --> F["Donuk WM filtresi<br/>ĥ⁻ = Aĥ · e = z̄′ − Cĥ⁻ − d"]
  F --> RES["Kanal artığı ε_i = z̄′_i − c_iᵀĥ − d_i<br/>öğretmen sinyali ε_i / r_i"]
  RES -->|"b_i ← b_i − η_b(ε_i − ε̄0_i)/r_i"| G1
  RES -->|"ln a_i ← ln a_i − η_a[ε_i(z′_i − b_i)/ĉ0_i − 1]"| G1
  LD["Log-det: −Σ ln a_i"] --> G1
  KL["Gizil KL: N(μ̂_h, Σ̂_h) ∥ N(μ0, Σ0)"] --> G1
  ANC["Çapa τ 10–30 dk · sınır abs(ln a) ≤ ln 3"] --> G1
  SH["Gölge filtre: özdeşlik dönüşümlü girdi"] --> REG{"Adapte NLL, özdeşlik NLL'den<br/>30 s boyunca büyük mü?"}
  F --> REG
  REG -->|"evet: (a, b) → G0 çözümüne sıfırla"| G1
  SEN["Sensör"] -->|"Ω → P_i + Q_jump·Ω"| G0
  SEN -->|"A_ton → η_a(t) kapısı"| G1
  G1 --> BB["Donuk omurga · yalnız ileri yön"]
  NOTE["KV3: e_v ve e_int G0 / G1 / G2'ye ULAŞMAZ"] -.- G1
```

### Kararlılık, çöküş önlemleri ve zaman ölçekleri

**Kararlılık koşulları**

| Bileşen | Koşul | Açıklama | Dayanak |
|---|---|---|---|
| G0 | K_i ∈ (0, 1) her zaman | Aşma yok, adım boyu sınırı yok. Tek risk q'nun yanlış seçilmesi (çok yavaş ya da hızlı) | [T] |
| G1, deterministik | η_a < 1 | Doğrusallaştırılmış eğrilik h_i ≈ 1 + (1 − (C·K_f)_ii)·E[z′²]/r_i ≈ 2 | [T] |
| G1, gürültü tabanı (bağlayıcı kısıt) | Var(ln a_i) ≈ η_a·(κ − 1)·F / 4 | κ ≈ 19 (seyrek sayımların basıklığı), F ≈ 5 ile η_a ≈ 10⁻⁴ / 4 ms adım ≈ %5 kazanç titremesi, τ ≈ 40 s | [T] |
| İstatistikle sürülen döngüler | Kararlı ⟺ 0 < κ = η_a·λ_max(GᵀHG) < 1. Salınımsız ⟺ κ ≤ λ_s/4 | Parametreler kendi istatistiklerinden en az ~4 kat yavaş olmalı | [T] (Jury koşulları) |
| Alt-uzay varyantı | GᵀHG_true'nun özdeğerleri pozitif gerçel kısımlı | Day-0 Jakobyeni Day-k tepkisiyle "hizalı" kalmalı (geri besleme hizalamasının 90° koşulunun karşılığı). ÖN günlerinde denetlenmeli | [T] |
| Kaskad | Jakobyen [[J_GG, 0], [J_RG, J_RR]] | Çiftin kararlılığı = her bloğun kendi kararlılığı, hız sıralamasından bağımsız | [T] |
| Okuma Kalman | e⁺ = e·R̃/(zᵀPz + R̃) ∈ (0, 1) | Her güncelleme büzer. Sakin rejimde P ≤ Q/(1 − a²), birikme (windup) yok | [T] |

**Çöküş modları ve önlemler**

| Çöküş modu | Mekanizma | V9 önlemi | Literatür karşılığı |
|---|---|---|---|
| Kazancın sıfıra gitmesi (a → 0) | Sabit girdi mükemmel tahmin edilir | −Σ ln a_i (ham verinin olabilirliği) ve kazanç sınırları | ML-ICA'daki log-det terimi ([Bell & Sejnowski 1995](https://doi.org/10.1162/neco.1995.7.6.1129)) [Y†] |
| Gizilin ortalamaya çökmesi | Düşük varyanslı gizil | Gizil moment KL'si (Day-0'a) | NoMAD'ın KL terimi [Y] |
| Gizilin kazancı yutması | Kalman filtresi tekdüze bir oran düşüşünü gizil kaymaya çevirebilir | Gizil KL; G0'ın moment eşlemesi; sensörde gizil Mahalanobis özelliği | [T] |
| Davranış değişimini kayma sanmak | Moment eşleme, davranışla açıklanan oran değişimini düzeltir | WM davranışı "açıklar" [H]; G0'ın yavaş τ tabanı; davranış-dengeli istatistik | NOTE, RoTTA [Y†]; Jarosiewicz uyarısı [Y] |
| Uzun ufukta birikimli kayma | Kaynağa dönüş yolu yok | Çapa; gölge filtre pişmanlık sıfırlaması; sensörün Day-0'a dönüşünde sıfırlama | RDumb: sürekli TTA'da biri dışında tüm yöntemler uyarlamasız modelin altına düşüyor ([Press vd. 2023](https://arxiv.org/abs/2306.05401v3)) [Y]; RDumb++ ([arXiv 2601.15544](https://arxiv.org/html/2601.15544)) [Y] |
| Kanal kimliği değişimi | Afin dönüşüm kaybolan birimi geri getiremez | G2 doldurma + FDR listesi. Kimlik çıkarımı kapsam dışı | SPINT ([Le vd. 2025](https://arxiv.org/html/2507.08402v1)) [Y] |
| Sessiz performans çöküşü | Ağırlık patlaması ancak performans çöktükten *sonra* gelir | Ağırlık normu değil performans vekili izlenir: kodlanmış hız ortalaması ve kovaryansı Day-0'dan sapıyorsa kapan tetiklenir | RDumb [Y] |

**Zaman ölçekleri ayrımı**

| Katman | Zaman ölçeği | Gerekçe |
|---|---|---|
| Kodlayıcı, omurga, okuma çıktısı | 4 ms | Veri ızgarası |
| WM filtre belleği | ≤ 1 s (adım 16–20 ms) | G1 bundan çok yavaş olmalı (zaman ölçeği ayrımı) |
| Sensör | Blok 200 ms, HMM kararı 1 s | Ardışık HMM gözlemleri yaklaşık koşullu bağımsız |
| G0 | Erken: sözde-sayım; kararlı: 60–120 s taban; Ω ile kısa süre hızlanır | 5 s'lik R5'in Day-0 bedeli: davranış izleme + gürültü [T]. τ = 5 s'de kazanç titremesi ≈ %10, 60 s'de ≈ %3 [T] |
| G1 | 30–120 s; çapa 10–30 dk | ≥ 4 × istatistik penceresi, ≫ WM belleği |
| Okuma Kalman | √(R/Q) örnek; 500 ms *veri* gecikmesi (döngüde değil) | Gecikme telafisi |
| Konsolidasyon | Dakikalar (bağlaşım g); W0'a dönüş yalnız T_ret boyunca pozitif kanıtla | Biyolojide konsolide edilmemiş değişiklik saatler içinde söner, saniyeler içinde değil [Y†] |
| H homeostat | 1–5 dk | Biyolojik ölçek saatler–günler; buradaki değer mühendislik seçimi |

Kaskad yapıda hız sıralaması kararlılık için zorunlu değildir. Paylaşılan hatalı bir giriş öğrenicisi ileride yeniden eklenirse, Borkar'ın sıralaması gerekir: giriş okumadan 10–100 kat yavaş olmalıdır [T].

---

## Beyincik 4 ms kopyasını değil 100 ms'lik gizil geleceği tahmin etmeli

### İki "kopya" sorununun diyalektiği

| Sorun | Tez (V8 CerebellumV2) | Antitez: kanıt ve neden | Sentez (Beyincik-WM) |
|---|---|---|---|
| **Efference copy bilgisizliği** | φ = [r̄(t), v̂(t−1)] → x̄(t+1) | Biçimsel ölçüt: u'nun y'yi tahmine katkısı ancak I(y_{t+h}; u_{≤t} \| φ_{≤t}) > 0 ise vardır [T]. v̂, r̄ ile aynı spike geçmişinden doğrusal hesaplanır, yani yeni yön eklemez. Açık döngüde v̂ nöral veriyi hiç etkilemez (nedensellik yok). Ölçülen katkı ≈ %0 [P]. Elektrik balığında negatif imgeler yalnız komuta zaman-kilitli uyaranlar için oluşur ([Enikolopov vd. 2018](https://par.nsf.gov/servlets/purl/10083287)) [Y] | Açık döngüde v̂ φ'den **çıkarılır**. Tek meşru dışsal girdi görev durumudur (hedef başlangıcı / konumu; etiket sızıntısı yok). İmleç konumu kullanılmaz: açık döngüde imleç = el. Gerçek efference copy (τ_v gecikmeli imleç + hedef) yalnız kapalı döngü simülatöründe nedenseldir |
| **"Son değeri tekrarla" 5–9 kat üstün** | 4 ms ufukta kanal uzayında x̄(t+1) tahmini | x̄(t+1) − x̄(t) = (1 − α)·(x_norm(t+1) − x̄(t)) ve 1 − α = 0,08. Sonraki adımın geri kalanı Poisson gürültüsü. Kanal başına SNR ≈ 0,02'de bir kâhin bile persistence'ı ~%4–8 yener [T]. Modül x̄(t)'ye doğrudan erişemez, 96/192 kanalı 1000 izden yeniden kurar (kayıplı oto-kodlayıcı) [T]. Aynı tuzak etiketlerde de görüldü: kopya R² 4 ms'de 0,999, 200 ms'de negatif (KR-041) [P] | Ufuk 48–200 ms. Gizil uzay (q ≈ 8–20). Persistence üzerine artık olarak parametreleme. Değerlendirme sönümlü persistence'a karşı. Birincil öz-denetimli amaç co-smoothing (uzamsal fazlalık her an vardır) |

### Açık döngü kayıtlı veride ne, hangi ufukta, hangi uzayda?

| Soru | V9 cevabı | Dayanak |
|---|---|---|
| Ne tahmin etmeli? | (1) **Co-smoothing:** kanal c, diğer kanallardan çıkarılan gizilden tahmin edilir. (2) **İleri tahmin:** ŝ(t+h) ve sayım pencerelerinin Poisson olabilirliği, persistence üzerine artık olarak | NLB, co-bps ve fp-bps tanımları ([Pei vd. 2021](https://arxiv.org/pdf/2109.04463)) [Y]; [T] |
| Hangi girdiyle? | Kendi gizil geçmişi (özerk dinamik) + hedef başlangıcı / konumu. v̂ ve imleç yok | [T]; [Zenodo](https://zenodo.org/record/583331) [Y] |
| Hangi ufukta? | h ∈ {48, 100, 200} ms. WM adımı 16–20 ms; dekoder 4 ms'de kalır | Kao: 15 ms, NoMAD: 20 ms [Y]; oyuncak model [T] |
| Hangi uzayda? | Day-0 train'de EM ya da alt-uzay tanılamayla uydurulan q ≈ 8–20 boyutlu LDS / PLDS. Kanal düzeyinde Poisson bits/spike ile değerlendirilir | 20 boyutlu doğrusal gizil dinamik "oldukça durağan" ([Kao vd. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5547077)) [Y] |
| Hangi tabanlara karşı? | Ortalama oran sıfırı, persistence, sönümlü persistence / kanal AR, boyut başına gizil AR(1) | Uzun ufukta persistence'a karşı kazanç ortalamaya dönüşle şişer [T] |
| Kabul kapısı (Day-0 val, ön kayıtlı) | SS_100ms > 0 (gizil uzayda sönümlü persistence'a karşı), fp-bps > 0, co-bps > 0 | [T] |
| Çevrimiçi durum | **Donuk** (η_cer yok). Yalnız filtre durumu ilerler | KV4 ile uyumlu |
| Dikkat | Hedef başlangıçlarında görev kaynaklı "sürpriz" beklenir. Kayma istatistikleri uzun pencereyle ya da göreve koşullanarak hesaplanmalı | NLB uyarısı: ileri tahmin özerk dinamik varsayar [Y] |

NLB MC_Maze'de AutoLFADS co-bps 0,346 / fp-bps 0,239 verirken SLDS fp-bps −1,020 ile ortalama oran sıfırından kötüdür ([NLB](https://arxiv.org/pdf/2109.04463)) [Y]. İleri tahmin model sınıfına duyarlıdır. Bu yüzden kabul kapısı zorunludur.

### Dört rolde beyincik

| Rol | Ne verir | Kime | Notlar |
|---|---|---|---|
| **Öğretmen** | ε_i / r_i (kanal artığı) | G1 | Balıktaki negatif imge çıkarımı yalnız *algılama* yolunda yararlıdır. M1 dekodlamasında tahmin edilebilir bileşen sinyalin kendisidir, bu yüzden çıkarım asla dekoder girdisine uygulanmaz [T] |
| **Sensör kaynağı** | Ölçekten bağımsız istatistikler: işaretli skor Z_c = Σ_W(n_c − λ̂_c)/√(Σ_W λ̂_c); χ² toplamı; gizil moment Mahalanobis'i; co-smoothing kimlik artığı; plastik kopya ile donuk model arasındaki spike başına LLR D(t) | Sensör L1 / L2 | Ham kare hata ve hatta Poisson sapması oran düşünce *azalır*. Uyumsuzluk yalnız olabilirlik oranında görünür [T]. Projede: Indy'de beyincik hatası Day-k'de 0,46–0,70× (KR-050) [P] |
| **Doldurma** | c_iᵀĥ⁻ + d_i | G2 | Elektrot kaybında gözlem modelinden kanalı çıkarıp gizil üzerinden tahmin: Kao'nun HNDF'si 110 / 60 elektrot kaybında 19,4 / 13,9 hedef/dk, yeniden öğrenilen dinamikte 6,0 / 8,0 ([Kao vd. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5547077)) [Y] |
| **Kapalı döngüde ileri model** | İmleç + hedef (τ_v ≈ 100–133 ms gecikmeli) efference copy'siyle nöral gelecek tahmini; Smith tahmincisi biçimi ŷ(t) = P̂[u](t) + (y(t−τ) − P̂[u](t−τ)) | V9-sim | BCI kullanıcıları imlecin iç modelini çalıştırır. Bu modeller imleç hatalarının ~%65'ini açıklar ([Golub vd. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4874779)) [Y]. Smith tahmincisi olarak beyincik: [Miall vd. 1993](https://research.birmingham.ac.uk/en/publications/is-the-cerebellum-a-smith-predictor/) [Y†]. Efference copy'nin değeri ablasyonla ölçülür |

---

## Sensör enerjiyi değil işaretli kanal kanıtını biriktirmeli

### Sensör kararının diyalektiği

| Adım | İçerik |
|---|---|
| **Tez (V7/V8)** | 96–192 kanalın AR(1) yeniliklerinin enerjisi 200 ms bloklarda tek skora iner: y_k = ln(ort z² + ε). Day-0'a dönüşlü 1-B BOCPD; tavlama, Day-0 train'in son %20'sinde yanlış alarm ≤ %1 kuralıyla seçilir (§12.16) [P] |
| **Antitez** | Indy'de 3 AYAR oturumunun 2'sinde a ≈ 0,03 [P]. Mekanizma [T]: (1) Kalıcı δ kayması AR(1) yeniliğinde (1−ρ)δ'ya iner. Karesi alınınca ikinci mertebe bir etkiye dönüşür. (2) Kanal ortalaması işareti ve kimliği siler. (3) Oran düşüşü varyansı da küçültür ve z²'yi *aşağı* iter. Kalibrasyon Day-0'ın kendi oturum içi kaymasını "yanlış alarm" saydığı için τ_T 0,02'ye eziliyor; bu, 50 kat daha fazla nat kanıt istemek demek [T]. Bilgi eksik değil: Indy'deki oran düşüşü 200 ms blok başına kanal başına ≈ 0,83 nat taşır [T]. Standart BOCPD aykırı değerlere kırılgan; yanlış keşif oranı > %90, Student-t bunu çözmüyor ([Knoblauch vd. 2018](https://arxiv.org/pdf/1806.02261)) [Y] |
| **Sentez (V9)** | Ham blok sayımları üzerinde işaretli, iki yönlü, kanal başına CUSUM'lar + WM'nin ölçekten bağımsız skorları → yoğun / seyrek toplama + projeksiyonlu dekoder sapması + çıktı izleyicileri → yapışkan 4 durumlu HMM. Kalibrasyon "bir günü referans al" eşlemesiyle yapılır. Kapılar eylem başına Bayes eşikleriyle belirlenir |

CUSUM birinci mertebe asimptotik en iyidir. Eşik b = |log α| ile yanlış alarm oranı ≤ α olur, gecikme ≈ |log α| / KL'dir ([Xie vd. 2021](https://arxiv.org/pdf/2104.04186)) [Y]. Özilintili süreçlerde ham verinin parti ortalamalarını izlemek, artıkları izlemeye etkili bir alternatiftir ([Runger & Willemain 1995](https://informahealthcare.com/doi/full/10.1080/00224065.1995.11979608)) [Y]. Yoğun değişimler için karışım toplaması yakın-en iyidir; maksimum kuralı yalnız tek akış etkilendiğinde kazanır ([Xie & Siegmund 2013](https://arxiv.org/abs/1207.2386); [Chan 2017](https://arxiv.org/pdf/1506.08504)) [Y]. Oturum başında %50 "hızlı ilk tepki" başlangıcı iyi çalışır ([Lucas & Saccucci 1990](https://www.stat.cmu.edu/technometrics/90-00/vol-32-01/v3201001.pdf)) [Y]. Akışlar arası FDR için sıralı Benjamini–Hochberg karşılığının gecikmesi akış sayısıyla büyümez ([Chen, Zhang & Poor 2020](https://par.nsf.gov/servlets/purl/10194694)) [Y]. Dekoder üzerinden öngörülen sapma yönü gözlenen sapmayla cc = 0,86 ilişkilidir; oran değişiminin büyüklüğü tek başına zayıf bir öngörücüdür ([Perge vd. 2013](https://www.mit.edu/~wqm/Papers/Malik_BMIinstability.pdf)) [Y].

### Sensör iskeleti (L0–L3)

```
L0  referans (dağıtımda Day-0 train'in ilk %80'i; kalibrasyonda her ÖN günü sırayla):
    m_c, σ_c, ρ_c (blok gecikme-1 özilintisi),  σ_LR,c = σ_c·√((1+ρ_c)/(1−ρ_c)),
    φ_c = Var(B·x_c)/E(B·x_c) (aşırı yayılım),
    κ_c = max(d_min/2, q90(|Δ_gün içi,c|)/σ_LR,c)        # ölü bant ≥ gün içi tipik kayma
L1  kanal c, blok k (B = 50 adım = 200 ms), HAM blok ortalaması (AR(1) yeniliği değil):
    u_ck = (x_ck − m_c)/σ_LR,c
    S⁺ = max(0, S⁺ + u − κ_c),   S⁻ = max(0, S⁻ − u − κ_c)                      # işaretli ortalama
    P^± = max(0, P^± + [X·ln θ^± − B·λ_c·(θ^± − 1)]/φ_c),   θ⁺ = 1,5, θ⁻ = 1/1,5  # quasi-Poisson oran-oranı
    V^± = max(0, V^± − ½·ln γ^± + ½·(1 − 1/γ^±)·v_ck),       γ⁺ = 2,  γ⁻ = ½      # kazanç
    Z_c: WM'nin öngördüğü oranlara göre işaretli skor (ölçekten bağımsız)
    R^±: co-smoothing / FA birini-dışarıda-bırak artığı üzerinde iki yönlü CUSUM   # kimlik değişimi
    ölü_c: mevcut Poisson sessizlik testi
    oturum başı: tüm CUSUM'lar h_loc/2 ile başlar (FIR)
L2  toplama:
    G_k = Σ_c w_c·log(1 − p0 + p0·exp(L_ck)),   p0 ≈ 0,25 (Indy), 0,2 (Loco)        # yoğun, işaret iptali yok
    M_k = max_c L_ck (seyrek);   MD-FDR kanal listesi → G2 ve kanal başına eylemler
    b̂_k = J·Δ̂m_k + J_g·Δ̂log g_k     # projeksiyonlu dekoder sapması (J: Day-0'da çevrimdışı Jakobyen)
    D_k = (ΣS⁺ − ΣS⁻)/(ΣS⁺ + ΣS⁻ + ε)   # denge: ≈ −1 küresel düşüş, ≈ 0 karışık / kimlik benzeri
    ΔNLL_k (WM: adapte − özdeşlik),  gizil Mahalanobis
L3  yapışkan HMM, karar adımı 1 s, durumlar {0 Day-0 benzeri, 1 kaymış, 2a / 2b geçici}:
    o_j = [ΔG_j, log(1 + ‖b̂_j‖), z_bias,j, gizil kayma, baş uyuşmazlığı, n_ölü]
    α_j(s) ∝ L_s(o_j)^τ · Σ_s' α_{j−1}(s')·A_s's,   L_s = (1 − ε)·f_s + ε·g_aykırı   (monoton olabilirlik oranı)
    oturum başı önseli: π_init = [1 − p_new, p_new, 0, 0]
    A_ton = α_j(1) + α_j(2b);   Ω_j = P(son k adımda 0/2a → 1 geçişi);   π0_j = α_j(0)
KAPI (eylem m):  h_m = clamp((A_ton − a*_m)/w_m, 0, 1),   a*_m = C_m/(G_m + C_m)
    G_m: kayma varken eylemin kazancı;  C_m: Day-0 benzeri oturumda bedeli (AYAR'da ölçülür)
```

Neden 2a / 2b? Birinci mertebe HMM nereden geldiğini unutur. Geçici durumu ikiye bölmek, geçiciden önceki rejimi bellekte tutar [T]. Neden monoton olabilirlik oranı? ÖN günleri günler–haftalar arası boşlukları kapsar, test ise +223 güne uzanır. Eşit olmayan varyanslı Gauss emisyonlar çok aşırı gözlemlerde durum 0'a daha yüksek olabilirlik verebilir [T]. Yapışkanlık için öz-geçiş kütlesi kullanılır ([Fox vd. 2011](https://arxiv.org/html/0905.2592)) [Y].

**Kalibrasyon protokolü** [T]. Test oturumlarına dokunulmaz.

| Veri kümesi | Kurulum | Ne ölçülür |
|---|---|---|
| Gün içi negatifler (durum 0) | ÖN + Day-0'daki her gün için: referans ilk %80, akış son %20 | Yanlış alarm. Ayrıca κ_c için gün içi kayma büyüklüğü. Tek Day-0 dilimi yerine n + 1 negatif örnek elde edilir |
| Günler arası pozitifler (durum 1) | Her sıralı (referans r, gün d ≠ r) çifti, akış t = 0'dan | Gün aralığına göre tespit gecikmesi |
| Dekoder ilgisi | AYAR oturumlarında kayan pencere kazancı Δ(t) = R²_R5(t) − R²_A(t) | A_ton ve ‖b̂‖ ile Spearman ilişkisi; AUROC |
| Enjeksiyon | Gün içi negatiflere bilinen bozulmalar: ×0,5 / ×1,5 oran, karışık işaretli kazanç, %10–30 kanal permütasyonu, ölü kanal | Değişim türüne göre duyarlılık |

**Önceden kayıtlı kabul ölçütleri** (notlardaki geçici hedefler):

| Ölçüt | Hedef |
|---|---|
| Yanlış alarm | 10 dakikalık Day-0 benzeri oturumda ≥ 1 yanlış alarm olasılığı ≤ %5–10 (blok bootstrap). Zamanın alarmda geçen oranı da raporlanır |
| Gecikme | Gün aralığı ≥ 1 için medyan ≤ 5 s, 90. yüzdelik ≤ 15 s |
| Karar ilgisi | AUROC, aynı pencerelerde enerji skorununkinden belirgin yüksek |
| Tavlama | τ < 0,2 gerekiyorsa emisyon modeli kötü belirlenmiştir: τ'yu küçültmek yerine özellikler gözden geçirilir |

Notlardaki kaba G/C tahminiyle (G ≈ 0,21, C ≈ 0,01–0,05) giriş ölçeklemenin Bayes eşiği a* ≈ 0,05–0,19'dur [T]. Bu, V8'deki 0,3–0,6 kapı bandının çok altındadır. Ucuz ve geri alınabilir uyum neredeyse her zaman açık kalmalıdır.

```mermaid
flowchart LR
  subgraph L1["L1 · kanal başına · 200 ms · ham sayım"]
    A1["İşaretli ortalama CUSUM S±"]
    A2["Quasi-Poisson oran CUSUM P±"]
    A3["Kazanç CUSUM V±"]
    A4["WM işaretli skor Z_c"]
    A5["Co-smoothing kimlik CUSUM R±"]
    A6["Ölü kanal testi"]
  end
  subgraph L2["L2 · toplama"]
    B1["Yoğun karışım G · p0 ≈ 0,2–0,25"]
    B2["Seyrek maksimum M"]
    B3["MD-FDR kanal listesi"]
    B4["Projeksiyonlu sapma b̂ = J·Δm"]
    B5["Denge D · gizil KL · ΔNLL"]
  end
  L1 --> L2
  OM["Çıktı izleyicileri<br/>kodlanmış hız sapması z_bias"] --> L3
  L2 --> L3["L3 · yapışkan 4 durumlu HMM · 1 s<br/>0 Day-0 benzeri · 1 kaymış · 2a / 2b geçici"]
  L3 --> AT["A_ton = P(kaymış)"]
  L3 --> OMG["Ω = değişim noktası olasılığı"]
  L3 --> PI0["π0 = Day-0 benzeri için pozitif kanıt"]
  B3 --> G2C["G2 · kanal doldurma"]
  AT --> GT["Kapı h_m = clamp((A_ton − a*_m)/w_m)"]
  GT --> QQ["Kalman Q_t: q_calm → q_drift"]
  GT --> CONS["BF bağlaşımı g = g0 · etiket · başarı"]
  GT --> ETA["G1 adımı η_a(t), G2 kapısı"]
  OMG --> KICK["P ← P + Q_jump·Ω · öğrenme penceresi"]
  PI0 --> ANC["OU çapa ve Δ_s → W0 dönüşü"]
  QQ --> KF["Alt-uzay Kalman okuma"]
  KICK --> KF
  ANC --> KF
  CONS --> KF
  LBL["Gecikmeli etiket y(t − d)"] --> KF
  KF --> NIS["NIS · baskınlık Dom"]
  NIS --> GT
```

---

## Gecikme döngüden çıkınca okumanın adım sınırı ~160 kat genişler

### Okuma kararının diyalektiği

| Adım | İçerik |
|---|---|
| **Tez (V8)** | 5 başlıklı, tam boyutlu (~10⁴ ağırlık), çapalı NLMS. 500 ms gecikmeli ya da ReFIT etiketi. Arousal'a bağlı η gazı: η_0·(1 + 2a) |
| **Antitez** | DLMS sınırı 3·η_0'ın üstünde ıraksama getiriyor [P/T]. Pf'nin kazancı η'nın zamanlamasından değil *düzeyinden* geliyor (KR-046) [P]. Tam boyutlu okuma bu sürelerde sınırda: %10 uyumsuzluk için ≈ 100 s bağımsız örnek gerekir [T]. Tonik a yüksek kaldıkça η yüksek kalıyor ve yanlı etiketle yanlış yöne kalıcı öğrenme oluyor: bir Loco oturumunda 0,264 < 0,360 [P]. Normatif öğrenme hızı *fazik*tir: α_t = Ω_t + τ_t·(1 − Ω_t), değişim anında tepe yapar ve kanıt biriktikçe söner ([McGuire vd. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4437663)) [Y] |
| **Sentez (V9)** | (1) Önce gecikme telafili NLMS (ucuz test). (2) Sonra k ≈ 64 / başlık alt-uzayında yığılmış Kalman (k' = 320): rejime bağlı Q, değişim noktasında kovaryans tekmesi, kaynak başına R, ReFIT'te yalnız yön bileşeni, WoLF sağlam ağırlıkları, OU çapası yalnız Day-0 rejiminde. Kalman öğrenme hızı volatiliteyle (Q) artar, gözlem gürültüsüyle (R) azalır; ikisi birlikte tahmin edilmezse biri diğerine yanlış atfedilir ([Piray & Daw 2021](https://www.nature.com/articles/s41467-021-26731-9)) [Y] |

**Birinci adım, gecikme telafili NLMS** [T]. Kod tarafı hazır: `src/v2/online_v5.py` satır 342 bugün bayat tahmini kullanıyor (`err = (self.buf_y[j] - self.buf_v[j]) * m_old`); depolanmış izler `buf_r`'de duruyor.

```
e_c(t) = y(t−d) − W(t)ᵀ·r̃(t−d)          # güncel ağırlık × depolanmış iz (başlıklar ileri geçişteki gibi birleşir)
W ← W − α·(W − W_anc) + η·e_c·r̃(t−d)ᵀ / ‖r̃(t−d)‖²
⇒ gecikmiş veri akışı üzerinde sıradan NLMS: a-posteriori hata (1 − η)·e_c, kararlı 0 < η < 2
Ek maliyet: başlık başına adım başına bir 1000×2 matris-vektör çarpımı
```

**İkinci adım, alt-uzay Kalman okuma** [T]. Alt-uzay yaklaşımlarının dayanakları: [Duran-Martin vd. 2022](https://proceedings.mlr.press/v151/duran-martin22a.html) [Y], WoLF ([Duran-Martin vd. 2024](https://arxiv.org/html/2405.05646v2)) [Y], regresyon özelliklerinin düşük boyutluluğu ([Adachi vd. 2025](https://arxiv.org/html/2410.03263v2)) [Y].

```
Durum θ = vec(Δ) ∈ R^{2k'},  k' = 5k (+2 bias);   v̂(t) = v0(t) + Δᵀ·z(t),
  v0 = Σ_h W_h0ᵀ·r_h,   z = [U_hᵀ·(r_h − r̄_h0)]_h,   P = P_z ⊗ I_2
U_h: Day-0 iz PC'leri ∪ ÖN günlerinde uydurulmuş {W*_gün − W0} açıklığı ("kayma alt-uzayı"); k ∈ {16, 32, 64, 128} taranır
Halka tampon (D = 125): z(t), v0(t), kaynak kimliği
Zaman güncellemesi:
  a_t = 1 − π̃0(t)·α_calm                       # OU çapası yalnız Day-0 benzeri rejimin POZİTİF kanıtıyla
  Q_t = [(1 − A_ton)·q_calm + A_ton·q_drift + c_φ·‖Δφ_t‖²]·I     # c_φ: girişteki uyumun hareketi
  Δ̂ ← a_t·Δ̂;   P_z ← a_t²·P_z + Q_t + Q_jump·Ω(t)
Etiket y_s(t − d) gelince:
  e  = y_s(t−d) − v0(t−d) − Δ̂(t)ᵀ·z(t−d)                 # gecikme telafili yenilik
  ReFIT: yalnız v̂(t−d)'ye dik bileşen; kendi R_ReFIT'i (hız büyüklüğü dekoderin kendisinden gelir)
  S0 = zᵀP_z z + R_s;   w = (1 + ‖e‖²/(2·S0·c²))^(−1/2)   # WoLF IMQ ağırlığı
  R̃ = (R_s + D·zᵀQ_t z)/w²;   S = zᵀP_z z + R̃;   K = P_z z / S
  Δ̂ ← Δ̂ + K·eᵀ;   P_z ← P_z − K·zᵀP_z   (Joseph biçimi)
Öz-denetim: NIS ← EMA(‖e‖²/(2S)). NIS ≫ 1 ve yenilik yanlıysa ya da sensör onaylıyorsa q ↑, aksi halde R_s ↑
Maliyet: k' = 320'de ~1,6·10⁸ MAC/s (önemsiz); tam 10⁴ ağırlıklı Kalman ~10¹⁰ MAC/s (CPU'da pratik değil)
```

Alternatif: SmoothBatch tipi kapalı form toplu güncelleme (parti ≈ 60–100 s, yarı ömür ≈ 90–210 s). Bu yöntem gecikmeli LMS sınırına hiç girmez ([Dangi 2015](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2015/EECS-2015-75.pdf)) [Y]. Sonlu bellekli Kalman/RLS'e denktir.

### Etiket politikası ve ReFIT'in rolü

| Etiket | Açık döngü (kayıtlı veri) | Kapalı döngü simülatörü |
|---|---|---|
| Etiketsiz (yalnız G0 / G1 / G2 + sensör) | **Ana iddia** | Ana iddia |
| 500 ms gecikmeli gerçek hız | Üst sınır / ayrı koşul; KF'de R_true | Yer gerçeği |
| ReFIT (sönümlü) | Başlık sonuçlarında **yok**. Ablasyonda yalnız yön bileşeni, büyük R. Gerekçe: açık döngüde imleç parmak ucunun afin dönüşümü olduğundan etiketin yönü gerçek elden gelir (sızıntı) ve düz çizgi varsayımı kendi hızındaki eğri uzanmalarda yanlıştır ([Zenodo](https://zenodo.org/record/583331)) [Y] + [T] | Geçerli. ReFIT'te niyet tahmini yalnız eğitim verisine uygulanmıştı ([Gilja vd. 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3638087/)) [Y]. Dairesellik denetimi gerekir |
| RTI / PRI-T | Yok | Geçerli. PRI-T 80 s veriyle denetimli yeniden kalibrasyonla eşleşti ([Wilson vd. 2023](https://www.biorxiv.org/content/10.1101/2023.02.03.527022.full.pdf)) [Y] |

### Konsolidasyon: "sessizlik = Day-0" yerine hızlı–yavaş bağlaşım

| Adım | İçerik |
|---|---|
| **Tez (KR-047)** | Rahatlamada çapa öğrenilen ağırlığa taşınır. Sakin arousal çapayı sıkılaştırır ve W0'a çeker |
| **Antitez** | Sensör yanlışlıkla sakinleşirse öğrenilen uyum ~40 s'de silinir [P]. Biyolojide arousal ve yenilik konsolidasyonu *destekler* ([McGaugh 2004](https://doi.org/10.1146/annurev.neuro.27.070203.144157); [Takeuchi vd. 2016](https://doi.org/10.1038/nature19325)) [Y†]. Konsolide edilmemiş erken LTP saatler içinde söner ([Redondo & Morris 2011](https://doi.org/10.1038/nrn2963)) [Y†]. "Sakin ⇒ eskiye dön" kuralının biyolojik karşılığı yok. "Değişim kanıtı yok" ile "değişmediğinin kanıtı" aynı şey değil |
| **Sentez (V9, BF)** | Benna–Fusi tipi çift yönlü hızlı–yavaş bağlaşım ([Benna & Fusi 2016](https://doi.org/10.1038/nn.4401)) [Y†]. Yanlış sakinlik hızlı değişkeni ancak yavaş değişkene doğru gevşetebilir; uyum zaten oradadır [H] |

```
Δ_f: Kalman ortalaması (hızlı);  Δ_s: yavaş değişken;  W0: Day-0 çapası
Δ_f ← Δ_f − g_t·(Δ_f − Δ_s)                     # OU çekimi W0'a değil Δ_s'ye
Δ_s ← Δ_s + (g_t / C)·(Δ_f − Δ_s),   C ≫ 1
Δ_s ← Δ_s − ε0·1[π̃0 ≥ 0,9, T_ret boyunca]·Δ_s    # W0'a dönüş YALNIZ Day-0'ın pozitif kanıtıyla
g_t = g0 · tag_t · success_t
  tag_t     = clamp(EMA_τtag(‖ΔΔ_f‖) / ref)        # kalıcılık (sinaptik etiket)
  success_t = 1[V ≥ 0  ∧  Dom > 0  ∧  q̄ ≤ q0 bandı]  # başarı (tetikleyici)
π̃0: sabit gecikmeli düzleştirilmiş P(durum 0)
Yeniden referans: konsolidasyondan sonra L0 istatistikleri de yeni güne taşınır
  ("Day-0 benzeri" = "konsolide referans benzeri")
```

---

## Önceki öneriler V9'da yeniden yerleşiyor

| Önceki öneri | Tez | Antitez | Sentez: V9'daki yeri |
|---|---|---|---|
| Her zaman açık yavaş EWMA + büzülmeli CORAL | R5'in Day-0 bedeli yavaş τ ile düşer; CORAL tam kovaryansı eşler | Kısa τ niyet modülasyonunu bastırır ve sapma yaratır. Jarosiewicz bu yüzden blok içi ortalama izlemeden kaçındı ([Jarosiewicz vd. 2015](https://escholarship.org/content/qt78s2b6kh/qt78s2b6kh.pdf)) [Y]. EEG'de Öklid hizalaması seanslar arası zarar verdi, hedef istatistikli BN en güçlü tek bileşendi ([Wimpff vd.](https://arxiv.org/pdf/2311.18520)) [Y]. Saniyelik pencerelerde örnek kovaryans gürültüyü büyütür: C = 96, n = 500'de özdeğerler [0,32; 2,07] aralığına yayılır (Marchenko–Pastur) [T] | **G0** = Kalman moment izleme. Sabit yavaş EWMA yerine Day-0/ÖN önseli ve Ω ile fazik hızlanma. **CORAL** yalnız dakikalarca 50–100 ms blok toplamı üzerinde: büzülme hedefi Day-0 kovaryansı, s ∈ {1; 0,9; 0,7; 0,5} taranır, özdeğer tabanı, s = 1 kontrol. Tam boyutlu kalır (geri yansıtma yok) [H] |
| Degenhart'ın çıkarılması | Hizalama kanal kimliği kaymasını düzeltir (KR-049) | G7 < A. Loco'da çıkarılınca +0,03 [P]. "PAF tam boyutlu dekoderle başarısız"; geri yansıtma tamamen başarısız ([Ma vd. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10446822)) [Y]. Uzanmada hizalanmış FA'nın yarı ömrü ~1 gün, NoMAD 0,77'ye karşı 0,17 ([NoMAD ön baskı](https://www.biorxiv.org/content/10.1101/2022.04.06.487388.full.pdf)) [Y] | **Çıkarıldı.** Yerini dar kapsamlı **G2** alır: yalnız FDR'de işaretli ya da ölü kanallar, dinamik önselli WM tahminiyle doldurulur. V8'de kanalların ~%40'ı yeniden kuruluyordu |
| Ham girdiden kanal başına CUSUM + çıktı izleyici → HMM sensör | Enerji skorunun körlüğünü giderir | Teori bağımsız akışlar varsayar. Ortak etkenler (davranış, eşzamanlı genlik değişimi) eşikleri bozar: Perge'de oturumların %39'unda eşzamanlı değişim var ([Perge vd.](https://www.mit.edu/~wqm/Papers/Malik_BMIinstability.pdf)) [Y] | **Benimsendi**, eklerle: WM skorları, projeksiyonlu sapma, FIR, ortak blok bootstrap kalibrasyonu, monoton olabilirlik oranlı emisyonlar, eylem başına Bayes kapıları. Asgari değişiklik tabanı olarak BOCPD(wm_z) korunur |
| Düşük boyutlu anahtarlamalı Kalman okuma | Adım sınırı yok; volatilite / gürültü ayrımı | Yanlı etiketle filtre "kesin ama yanlış" olabilir ([Pouget vd. 2016](https://doi.org/10.1038/nn.4240)) [Y†] | **Benimsendi:** alt-uzay KF, gecikme telafisi, HMM'ye bağlı Q (IMM isteğe bağlı), kaynak başına R, WoLF, baskınlık koruması |
| Konsolidasyonun sensöre bağlanması | "Rejim T s sürdü ve hata Day-0 düzeyinde" ise çapayı taşı | Kör sensörle tetikleyici güvenilmez [P] | **BF** biçiminde; kalıcılık × başarı tetikleyicisi; **K3 kapısı geçildikten sonra** devreye girer |
| ReFIT'in rolü | Gerçek BCI'da hız etiketi yok; niyet etiketi standart | Açık döngüde kısmen kâhin, kısmen yanlış [Y + T] | Açık döngüde yalnız yön bileşeni olarak ablasyonda. Asıl yeri **V9-sim** |
| Kapalı döngü simülatörü | Efference copy ve niyet etiketleri ancak kapalı döngüde anlamlı | Döngüsellik ve model sınıfı tuzakları; çevrimdışı doğruluk dekoderleri yanlış sıralar ([Cunningham vd. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3075301); [Willett vd. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6586941)) [Y] | **F7 fazı** (aşağıda) |

### Ek sonuçtaki açık karar sorularına yanıtlar

| Soru | Yanıt | Dayanak |
|---|---|---|
| 1. Sensör parametre ayarıyla mı kurtarılmalı, yeniden mi tanımlanmalı? | **Yeniden tanımlanmalı.** Planlanan ayarlar (τ ızgarası, hazard 600 → 120 s, kaynak değişimi, eşik 0,5 → 0,3) yapısal olarak duyarsız bir istatistiğin eşiğini oynatıyor. Önce ucuz teşhis: +114 gün oturumunda kanal başına işaretli u ve denge D_k çizilir. Çok kanalda büyük işaretli kayma varken ortalama z² ≈ 1 ise mekanizma doğrulanır | [T] |
| 2. Gecikmeli gerçek etiket araştırma sorusunu zayıflatır mı? | Araştırma sorusu yeniden çerçevelenirse hayır: ana iddia etiketsiz giriş plastisitesi + kalibre kapılama olur; gecikmeli etiket üst sınır koşulu olarak ayrı raporlanır. Gecikme telafisiyle bu kol daha yüksek kazançta kararlı hale gelir | [T]; KR-049 [P] |
| 3. D7 R5'i geçmezse? NoMAD'a mı geçilmeli? | V9'daki G1, NoMAD'ın köşegen önyüzle sınırlı, çevrimiçi, yerel, gradyansız karşılığı olarak konumlanır. NoMAD çevrimdışı karşılaştırıcı olarak kalır, çevrimiçi sistemin parçası olmaz. Çıta R5 / G0'dır, B7 değil. Indy'de MPA protokolü dış ölçüt olarak eklenir (Day-k ort. 0,09 → 0,33, [Tang 2026](https://arxiv.org/pdf/2606.14866), protokol farklı) [Y]. Loco günler arası sonuçları yeni katkıdır | [T] |
| 4. Akıllı konsolidasyon şimdi mi, sensör düzeldikten sonra mı? | **Sensör K3'ü geçtikten sonra**, BF biçiminde. Önce yanlış sakinlik enjeksiyonu testi yapılır | [T]; [H] |

---

## Duygu sözcükleri dört istatistiğin kısaltması olur

### "Duygu benzeri" kontrol sinyallerinin kesin tanımları

| Sinyal | Kesin istatistiksel tanım | Yönettiği düğme | Yönetmediği düğme | Biyolojik karşılık |
|---|---|---|---|---|
| **Tonik arousal A_ton** | P(s_t ∈ {1, 2b} \| o_1:t), HMM ileri filtresi | Riskli eylem kapıları h_m: OU çapa gevşetme, G1 adımı η_a(t), G2 düşük-rank karıştırma, konsolidasyon uygunluğu; Q_t'de q_calm ile q_drift arasındaki karışım | Doğrudan η çarpanı (V8'deki η_0·(1 + 2a) kalkar) | Tonik LC/NE; "bağlam değişti" = beklenmedik belirsizlik ([Yu & Dayan 2005](https://doi.org/10.1016/j.neuron.2005.04.026)) [Y†] |
| **Fazik arousal Ω** | P(son k karar adımında 0 ya da 2a'dan 1'e geçiş \| o_1:t). Oturum başında giriş yeniliğiyle ölçeklenmiş Ω_0 | Kovaryans tekmesi P ← P + Q_jump·Ω (G0 ve okuma): öğrenme penceresi açılır, P küçüldükçe kendiliğinden kapanır | Kalıcı kararlar (çapa, konsolidasyon) | Fazik LC "ağ sıfırlama" ([Sara 2009](https://doi.org/10.1038/nrn2573)) [Y†]; CPP: α = Ω + τ(1 − Ω) ([McGuire vd. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4437663)) [Y]; LC görsel-motor tahmin hatalarını yayınlar ([Jordan & Keller 2023](https://doi.org/10.7554/eLife.85111)) [Y†] |
| **Valens V** | [EMA_yavaş(ℓ) − EMA_hızlı(ℓ)] / ℓ_0, ℓ = WM yenilik NLL'i / spike (etiketsiz). Etiketli q = ort(e_v²)/q_0 varyantı yalnız izleme amaçlı | Konsolidasyonun "başarı" koşulu; G1 pişmanlık sıfırlaması (G1 güncellemelerinden sonra süregelen V < 0) | η. KR-047'de valens uzanma gürültüsünü izledi (±0,75 salınım) ve freni zararlıydı [P] | −dF/dt ([Joffily & Coricelli 2013](https://doi.org/10.1371/journal.pcbi.1003094)) [Y†]; ruh hali momentumu ([Eldar vd. 2016](https://doi.org/10.1016/j.tics.2015.07.010)) [Y†] |
| **Baskınlık Dom** (kontrol edilebilirlik) | Okuma: 1 − EMA(e_adapt²)/EMA(e_frozen²); gölge donuk okuma aynı akışta, gecikmeli etiketle. Giriş: 1 − NLL_adapte / NLL_özdeşlik (gölge filtre) | Dom ≤ 0 ise okuma öğrenmesi dondurulur (Q → q_calm, R ↑), G1 sıfırlanır, konsolidasyon engellenir | Kazanç artışı | Kontrol edilebilirlik çıkarımı ([Huys & Dayan 2009](https://doi.org/10.1016/j.cognition.2009.01.008)) [Y†] |
| **Güven (a): etiket güveni** | 1/R̂_s; R̂ = E[eeᵀ] − zᵀPz (yenilik eşleme), kaynak başına | Kalman kazancı | Sensör | ACh = beklenen belirsizlik. İşaret uyarısı: öngörücü kodlamada ACh hassasiyeti *artırır*; ad istatistikle konmalı [Y†] |
| **Güven (b): kesinlik** | −log det P (sonsal hassasiyet) | Ağırlık başına konsolidasyon *durumu*; öğrenme hızı | Tek başına konsolidasyon tetikleyicisi olamaz: yanlı etiketle "kesin ama yanlış" olabilir | Bayesçi sinapslar ([Aitchison vd. 2021](https://www.physiologie.unibe.ch/PublicationPDF/Aitchison2021Synapticpl.pdf)) [Y] |
| **Güven (c): başarı güveni** | Öngörülen dekod kalitesi, ör. NIS tabanlı yenilik R̂² | Konsolidasyon tetikleyicisi + raporlama | η | Güven ≠ kesinlik ([Pouget vd. 2016](https://doi.org/10.1038/nn.4240)) [Y†] |

Kalman cebirinde arousal (Q) ve etiket güvensizliği (R) aynı öğrenme hızına zıt yönlerde etki eder: kararlı halde K∞ ≈ √(Q/R) [T]. Bu yüzden iki çarpan olarak değil, tek ölçekte parametrelenmelidir. Pupil hem adrenerjik hem kolinerjik etkinliği izler ([Reimer vd. 2016](https://doi.org/10.1038/ncomms13289)) [Y†]. Nöromodülatörlerle bire bir eşleme bir metafordur; iddia istatistik üzerine kurulmalıdır.

### Bileşen başına biyolojik karşılık

| V9 bileşeni | Biyolojik ilke (zaman ölçeği) | Hüküm | Analojinin kırıldığı yer |
|---|---|---|---|
| G0 kanal moment izleme | Duyusal uyum ve bölücü normalizasyon (0,1–10 s): girdi-çıktı fonksiyonu uyaran SD'siyle yeniden ölçeklenir ([Brenner vd. 2000](https://doi.org/10.1016/S0896-6273(00)81205-2)) [Y†]; uyum hızı en iyi çıkarımla eşleşir ([Wark vd. 2009](https://doi.org/10.1016/j.neuron.2009.01.019)) [Y†] | Uyum olarak çerçevelenirse destekleniyor. Sinaptik ölçekleme saatler–günler sürer ([Turrigiano vd. 1998](https://doi.org/10.1038/36103)) [Y†] | Kazanç / ofset / kimlik değişimi ölçüm artefaktıdır; biyoloji ölü bir girdiyi büyütürdü (Houweling 2005) [Y†] |
| G1 WM öğretmenli kazanç | Kazanç modülasyonuyla yerel beyazlatma, g ← g + η(z̄² − 1) ([Duong vd. 2023](https://arxiv.org/pdf/2301.11955)) [Y]; normalizasyon ≈ homeostatik plastisite ([Shen, Wang & Navlakha](https://www.biorxiv.org/content/10.1101/2020.07.17.197640.full.pdf)) [Y] | Kısmen destekleniyor. a_i *pre-sinaptik*, girdiye özgü bir kazançtır; sinaptik ölçekleme *post-sinaptik*tir | Biyolojik "öğretmen" (yukarıdan tahmin) M1 için doğrulanmamış |
| Beyincik-WM | İleri model ve negatif imge ([Enikolopov vd. 2018](https://par.nsf.gov/servlets/purl/10083287)) [Y]; nükleuslar durum tahmini yapar ([Tanaka vd. 2020](https://www.frontiersin.org/journals/systems-neuroscience/articles/10.3389/fnsys.2020.00019/full)) [Y] | Öğretmen ve izleme yolu olarak destekleniyor. Açık döngüde sensör olarak zayıf | Beyinciğin M1 *popülasyon* durumunu tahmin ettiğine dair kanıt yok; mühendislik ödünçlemesi |
| Gecikme telafili okuma | Tırmanıcı lif zamanlama kuralı geri besleme gecikmesine eşlenir: plastisite hata *üretildiğinde* aktif olan sinapslarda olur ([Raymond & Medina 2018](https://princetonuniversity.github.io/NEU-PSY-502/_static/pdf/Class%2020/Raymond2018.pdf)) [Y] | Destekleniyor | Tırmanıcı lifler ~1 Hz seyrek olaylardır, 4 ms vektörler değildir |
| Sensör HMM + Ω / A_ton | NE beklenmedik belirsizlik; CPP; tonik / fazik LC | Fazik biçim destekleniyor; tonik η biçimi itiraz alıyor | LC modülerdir, pupil NE'ye özgü değildir, deneme tabanlı görevlerden 4 ms'ye dönüşüm belirsiz |
| Asimetrik alarm / sakinlik | En iyi varyans tahmincisi artışları azalışlardan hızlı yakalar ([DeWeese & Zador 1998](https://doi.org/10.1162/089976698300017403)) [Y†] | Destekleniyor: alarm hızlı, sakinlik yavaş ve pozitif kanıtla | — |
| BF konsolidasyon | Sinaptik etiketleme ve yakalama; DA/NE tetikleyici ([Frey & Morris 1997](https://doi.org/10.1038/385533a0)) [Y†]; düşük ACh konsolidasyon modu (Hasselmo) [Y†] | Bu biçimde destekleniyor | Saatlik ölçekten dakikalık ölçeğe benzetmeyle dönüşüm |
| H homeostat | Nöronlar *kendi* set noktalarına döner ([Hengen vd. 2016](https://doi.org/10.1016/j.cell.2016.01.046)) [Y†]; hızlı telafi gerekliliği ([Zenke vd. 2013](https://doi.org/10.1371/journal.pcbi.1003330)) [Y†] | İlkede destekleniyor, test edilmeli | Donuk temsili değiştirir |
| Okuma izleme (ikincil) | Kendini iyileştiren kodlar yavaş kayma ve fazlalık varsayar ([Rule & O'Leary 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8851551)) [Y] | Yalnız artık yavaş kayma için | Günler arası kayıt sıçramaları ani ve permütasyonlu olabilir |
| Genel çerçeve | M1'de gizil dinamik yıllarca kararlı ([Gallego vd. 2020](https://doi.org/10.1038/s41593-019-0555-4)) [Y†]; kronik dizilerde kayıt kararsızlığı ([Perge vd. 2013](https://www.mit.edu/~wqm/Papers/Malik_BMIinstability.pdf)) [Y] | "Kararlı kod, kararsız ölçüm" girdi tarafı düzeltmeyi destekliyor | Açık döngüde beyin dekodere eş-uyum sağlayamaz |

---

## V8'den V9'a: on beş değişiklik, yön ve karar ölçütü

Beklenen etkiler yalnız **yön** olarak verilir. Karar ölçütleri AYAR'da (ve enjeksiyonda) uygulanacak önceden kayıtlı kurallardır. ε_eq, eşitlik payıdır (KR-050'deki 0,005 gibi).

| # | Değişiklik (V8 → V9) | Beklenen yön | Karar ölçütü | Dayanak |
|---|---|---|---|---|
| 1 | §12.13 W_in üç faktörlü kural → **G1** (2C kazanç / ofset, WM öğretmeni) | Day-k ≥ G0; Day-0 maliyeti ≈ 0; ıraksama yok | Enjeksiyonda kazanç tahmini hatası < G0 ve AYAR'da G1 − G0 ≥ −ε_eq her hayvanda oturumların çoğunda | T / H |
| 2 | R5 (τ 5 s) → **G0** (Kalman, Day-0/ÖN önseli) | Day-0 bedeli ↓, Day-k ≈ R5 | Day-0 val R² ≥ A − ε_eq ve Day-k ≥ R5 − ε_eq | Y (Jarosiewicz mekanizması) + T |
| 3 | CerebellumV2 → **Beyincik-WM** (donuk, gizil, 48–200 ms) | Öğretmen ve sensör kaynağı olarak kullanılabilir | K1: SS_100 > 0, fp-bps > 0, co-bps > 0 | T |
| 4 | v̂ efference copy → açık döngüde çıkarılır | Nötr (katkı zaten ≈ 0) | — | P + T |
| 5 | BOCPD-ar1 → **CUSUM → HMM** | Indy'deki kör oturumlarda tespit ↑, yanlış alarm denetimli | K3 ölçütleri; Indy +2 ve +114 gün oturumlarında A_ton yükselmeli | Y (teori) + T |
| 6 | Kapı 0,3–0,6 → **eylem başına a*_m** | Ucuz uyum neredeyse hep açık, riskli uyum seçici | a*_m AYAR'da ölçülen G_m, C_m ile | T |
| 7 | Bayat hatalı NLMS → **gecikme telafili** | 3·η_0'ın üstünde kararlılık; daha yüksek etkin kazanç | 30–100·η_0'a kadar ıraksama yok; en iyi η'da Day-k ≥ NLMS'in en iyisi | Y (Levin–May) + T |
| 8 | Tam boyutlu NLMS → **alt-uzay KF** | ≥ NLMS; adım ayarı gerekmez | KF − NLMS-dc ≥ −ε_eq; k ↑ iken fark kapanmalı | T |
| 9 | η_0·(1 + 2a) gazı → **Ω tekmesi + tonik kapılar** | Kalıcı yanlış yönlü öğrenme ortadan kalkar | Hiçbir AYAR oturumunda D9 < A olmamalı (V8'de bir Loco oturumunda 0,264 < 0,360) | Y (McGuire) + T |
| 10 | Konsolidasyon kapalı → **BF** | Yanlış sakinlik enjeksiyonunda tutma ↑ | a = 0 zorlandıktan sonra R² düşüşü, sert çapalı sürümden küçük | Y† (Benna–Fusi) + H |
| 11 | Degenhart → **çıkarıldı**, yerine G2 | ≥ D7 | — | P + Y (Ma 2023) |
| 12 | ReFIT varsayılan → yalnız yön bileşeni / simülatör | Zararlı öğrenme ↓ | Ablasyonda ReFIT-dik ≥ etiketsiz − ε_eq olmalı; değilse çıkarılır | Y (Zenodo) + T |
| 13 | g_fast / g_slow → yalnız ablasyon | Nötr; elektrot kaybındaki zarar kalkar | — | P (KR-047) |
| 14 | Augmentation: σ_g 0,2 → 0,3, pencere başına küresel kazanç, ortalama ofseti, kanal takası (çevrimdışı, M kolu) | Donuk A'nın sağlamlığı ↑ | AYAR Day-k'de A ↑ | Y (Sussillo; CORP) + H |
| 15 | Yeni: baskınlık koruması ve gölge filtreler | Yanlı etiketten zararlı öğrenme ↓ | Dom ≤ 0 pencerelerinde okuma dondurulunca R² kaybı ↓ | Y† + H |

Sussillo'nun MRNN'i elektrot başına σ = 0,3 kazanç titremesiyle 154–250 gün veride eğitildi ve aylarca bayat eğitim verisiyle güvenilir kalan tek dekoderdi ([Sussillo vd. 2016](https://arxiv.org/pdf/1610.05872v1.pdf)) [Y]. CORP ablasyonunda yalnız afin giriş katmanını eğitmek (CER %7,00) tam yöntemin (%4,80) farkının çoğunu kapattı ([Fan vd. 2023](https://arxiv.org/pdf/2311.03611)) [Y]. Bu, girdi odaklı uyumu destekler; ancak CORP'un güncellemesi SGD'dir.

---

## KV1–KV8: yerellik yeniden tanımlanıyor, öğrenme sinyalleri ayrışıyor

| Kural | V8 (§12.2) | V9 önerisi | Gerekçe |
|---|---|---|---|
| **KV1** Omurga | W_rec, τ donuk; W_in istisnası (§12.13 kuralı) | W_in **matrisi tamamen donuk**. Çevrimiçi değişebilenler: G0 durumu; G1 (a, b) = W_in'in sütun kazancı / ofseti; kapılı U Vᵀ (k ≤ 4, U0 = 0); ϑ homeostazı (Day-0'daki kendi oran hedefiyle). Yeni donuk modül: Beyincik-WM (Day-0'da uydurulur) | 2C ≪ 96k–192k parametre [T]; KR-045 [P] |
| **KV2** Yerellik | "Aşama 3'te gradyan / BPTT / optimizer yok; açık formüllü kurallar" | Ek tanım, **öngörücü kodlama yerelliği**: bir parametre güncellemesi yalnız kendi kanalının girdisini ve artığını, donuk bir modelden yayınlanan k ≤ 20 boyutlu tahmini ve skaler regülatörleri kullanabilir. Okumada k' ≤ ~320 boyutlu kapalı form Kalman / RLS / parti en küçük kareleri izinli (otomatik türev ve optimizer yok). Çevrimdışı uydurmalar serbest (KR-033): WM, G / J Jakobyenleri, U alt-uzayı | Notlardaki türetmeler [T] |
| **KV3** Öğrenme sinyalleri | e_v okumayı ve W_in'i eğitir; e_cer yalnız W_cer | Aşağıdaki sinyal tablosu. **Hiçbir sinyal hem girişi hem okumayı eğitmez.** e_v asla W_in'e ulaşmaz. Okuma, girişteki uyumu süreç gürültüsü olarak görür | Kaskad kararlılığı [T]; KR-046 [P] |
| **KV4** Regülatörler | g, η, η_in, λ_norm, α_anchor, c | Çıktılar: Q_t ve Q_jump·Ω (okuma ve G0), kaynak başına R_s, OU çapa a_t, BF bağlaşımı g_t, G1 adımı η_a(t), G2 kapısı h_G2. Kaldırılan / ablasyona alınan: η çarpanı, g_fast / g_slow, λ_norm (G0'ın Q'suyla değişti). Hepsi sınırlı aralıkta | §12.20'deki tonik / fazik ayrımın normatif biçimi |
| **KV5** Regülatörsüz mod | g = 1, η sabit | A_ton = Ω = 0 sabit; G0 sabit q; G1 sabit η_a; KF sabit Q. P9 ve C9 kontrolleri bundan türer | Ablasyon zorunluluğu |
| **KV6** Zaman ve sızıntı | Referanslar yalnız Day-0 train; ReFIT için imleç ve hedef | Yeni istisnalar (KR gerekir): (1) ÖN günleri sensör kalibrasyonu ve G0 önseli P0 için kullanılabilir (tarih < Day-0, test sızıntısı yok). (2) WM'nin dışsal girdisi olarak hedef konumu / başlangıcı izinli; **imleç konumu açık döngüde izinli değil** (el sızıntısı). (3) Gecikme telafili güncelleme prequential sırayı bozmaz. (4) Sentetik enjeksiyon yalnız Day-0 val ve ÖN dilimlerinde | §12.21 çevrimiçi referansları Day-0'a ayırıyor; değişiklik açık karar ister |
| **KV7** Ateşleme rejimi | Alt-popülasyon oranları raporlanır | Aynen sürer. H (Day-0 kendi oranı hedefi) yalnız ablasyon. Bant dışılık her koşulda gösterilir | KR-039, KR-042 [P] |
| **KV8** Tekrarlanabilirlik | YAML, ≥ 5 seed, hash | Ön kayda ek: sensör parametreleri (B, κ politikası, h_loc, p0, τ, a*_m, kalış önselleri, özellik listesi), WM checkpoint hash'i, enjeksiyon seed'leri. Her giriş kuralı için Day-0 maliyeti raporlanır. Birim oturumdur | [T] |

**KV3, V9 sinyal tablosu**

| Sinyal | Tanım | Eğittiği | Eğitemediği |
|---|---|---|---|
| e_v | y(t−d) − v0(t−d) − Δ̂(t)ᵀz(t−d) (gecikme telafili) | Yalnız okuma Kalman durumu Δ | G0, G1, G2, W_in, WM |
| e_int | ReFIT'in v̂'ye dik bileşeni | Okuma (yalnız ablasyon ve simülatör) | Giriş |
| e_wm | z̄′ − Cĥ⁻ − d; ε_i | G1 (a, b); G2 güvenilirlik ölçüsü; sensör özellikleri | Okuma; WM'nin kendisi (donuk) |
| Moment yeniliği | ȳ_i − m_i | G0 | — |
| Sensör istatistikleri | L1–L3 | Hiçbir ağırlık; yalnız regülatörler okur | Tümü |
| Oran sapması | r̄_j − r0_j | ϑ (H) | — |

---

## Faz planı: enjeksiyonla doğrula, AYAR'ı büyüt, sonra kapalı döngü

```mermaid
flowchart TD
  F0["F0 · Teşhis · AYAR + Day-0 + ÖN · test yok"] --> K0{"K0 · işaretli kanal kayması büyük<br/>ama ortalama z² ≈ 1 mi?"}
  K0 -->|"evet"| F1["F1 · Beyincik-WM uydurma · Day-0 train"]
  K0 -->|"hayır"| R0["Referans istatistiklerini gözden geçir"]
  R0 --> F1
  F1 --> K1{"K1 · SS_100, fp-bps, co-bps<br/>üçü de pozitif mi? · Day-0 val"}
  K1 -->|"geçti"| F2["F2 · Sentetik kayma enjeksiyonu"]
  K1 -->|"kaldı"| FB1["Geri dönüş: statik FA co-smoothing öğretmeni ya da G1 yok"]
  FB1 --> F2
  F2 --> K2{"K2 · G0 Day-0 bedeli ≤ R5,<br/>G1 kurtarma ≥ G0, çöküş yok"}
  K2 -->|"geçti"| F3["F3 · Sensör kalibrasyonu · bir-günü-referans eşleme"]
  K2 -->|"kaldı"| FB2["G0'da dur"]
  FB2 --> F3
  F3 --> K3{"K3 · yanlış alarm ve gecikme hedefte,<br/>AUROC enerji skorundan yüksek mi?"}
  K3 -->|"geçti"| F4["F4 · Gecikme telafili Kalman okuma + BF"]
  K3 -->|"kaldı"| FB3["Kapısız: G0 hep açık, sensör yalnız izler, BF yok"]
  FB3 --> F4
  F4 --> K4{"K4 · 3·η0 üstünde kararlı, KF ≥ NLMS-dc"}
  K4 --> F5["F5 · Entegrasyon · genişletilmiş AYAR · ön kayıt"]
  F5 --> K5{"K5 · D9 ≥ R5 ve D9, C9 ile P9'dan iyi mi?<br/>yön tutarlılığı"}
  K5 --> F6["F6 · TEST · tek sefer"]
  F6 --> F7["F7 · Kapalı döngü simülatörü V9-sim"]
```

| Faz | İçerik | Çıktı / kapı | Geri dönüş |
|---|---|---|---|
| **F0 Teşhis** | (a) +114 gün Indy oturumunda kanal başına işaretli u_ck ve denge D_k. (b) Ham izlerin λ_max/tr(R) oranı (DLMS sınırı eşleşmesini sınar: kuram ıraksamayı η ≈ 0,0125·tr(R)/λ_max dolayında öngörür). (c) Gecikme telafili NLMS ile 1 / 3 / 10 / 30 / 100·η_0 taraması. (d) Day-0 ve ÖN'de ρ_c, φ_c, gün içi kayma, n_eff, basıklık. (e) R5'in (a_i, b_i) yörüngelerinin aynı pencerelerdeki hız yönüyle ilişkisi (davranış sızıntısı testi) | K0 | Mekanizma doğrulanmazsa referans istatistikleri gözden geçirilir |
| **F1 WM** | Day-0 train'de q ve adım taraması; ε̄0, ĉ0, r_i Day-0 val'de | K1 (hayvan başına) | Statik FA co-smoothing öğretmeni ya da G1 yok |
| **F2 Enjeksiyon** | Day-0 val ve ÖN gün içi dilimlerine bilinen bozulmalar: kanal başına kazanç / ofset rastgele yürüyüşü, küresel oran düşüşü (Indy benzeri 0,084 → 0,037), ölü kanal, %10–30 kimlik takası, gün sınırı. Ayrıca *davranış sızıntısı* senaryosu (kayma yok, davranış istatistiği değişir) | K2: kurtarma doğruluğu ve süresi, Day-0 maliyeti, çöküş belirtisi yok | G0'da durulur |
| **F3 Sensör** | Bir-günü-referans eşleme; enjeksiyon; AYAR'da karar ilgisi; a*_m tahmini | K3 | Kapısız G0; sensör yalnız izler |
| **F4 Okuma** | NLMS-dc → KF (k taraması); Q / R ayrımı; yanlış sakinlik enjeksiyonuyla BF testi | K4 | NLMS-dc ile devam |
| **F5 Entegrasyon** | Genişletilmiş AYAR kümesi (aşağıda); tüm seçimler ön kayıtla dondurulur | K5 | Hangi bileşen kapıyı geçtiyse o raporlanır |
| **F6 TEST** | Tek koşu; oturum birimi; Holm | Rapor | — |
| **F7 V9-sim** | Kapalı döngü (aşağıda) | K6: bilinen kapalı döngü olgularını yeniden üretme | Yalnız açık döngü raporu |

**AYAR kümesinin büyütülmesi.** Kesin iki yönlü Wilcoxon'da ulaşılabilir en küçük p, n oturum için 2/2ⁿ'dir: n = 3'te 0,25, n = 4'te 0,125, n = 5'te 0,0625, **n = 6'da 0,031** [T]. Indy'de Day-0 sonrası 29 oturumdan 11'i rollüdür (3 AYAR, 2 TEST, 6 EK; KR-049, KR-051) [P]. Kalan oturumların bir kısmı, **sonuçlar görülmeden** ve bir KR ile, en az 6 oturuma çıkacak biçimde AYAR'a atanabilir. Bu, gün aralığına göre tabakalanarak yapılmalıdır. Loco'da (10 oturum) serbest oturum hemen hiç yoktur. Loco'da yön ve tutarlılık okunur; asıl doğrulama yükü sentetik enjeksiyondadır.

**Ablasyon koşulları** (V7 koşullarıyla karışmasın diye "9" ekiyle)

| Kod | İçerik | Ölçtüğü |
|---|---|---|
| A | Donuk | Taban |
| R5, R60, R120 | Sabit τ'lu EWMA (5 / 60 / 120 s) | Her zaman açık yöntemin tabanı ve τ ödünleşimi |
| G0 | Kalman moment izleme, sensörsüz (Ω = 0) | Önselli izlemenin kendisi |
| G0+Ω | G0 + fazik tekme | Fazik arousal'ın girişe katkısı |
| G0+CORAL(s) | Büzülmeli CORAL, s ∈ {0,9; 0,7; 0,5} | Köşegen dışı bilgi |
| G1, G1g | G0 + WM öğretmenli kazanç; her zaman açık / A_ton kapılı | Giriş plastisitesinin katkısı ve kapının katkısı |
| G1−logdet, G1−KL, G1−reset, G1−anc | Çöküş önlemlerinden biri çıkarılmış | Her önlemin gerekliliği |
| G1-P | Poisson varyantı | Gözlem modeli seçimi |
| G2, G2+LR | Doldurma; + düşük-rank karıştırma | Kimlik değişimi ve elektrot kaybı |
| H | + post-sinaptik homeostat | Girdi sürüşü düşüşü mü, temsil değişimi mi? |
| Yerleşim | Kırpma öncesi / sonrası | Uygulama yeri |
| S-BOC(ar1), S-BOC(wm_z), S-HMM | Sensör varyantları | Yeniden tanımlama mı, kaynak değişimi mi? |
| S-HMM özellikleri | Yalnız ortalama / + oran / + kazanç / + kimlik; yalnız yoğun / + b̂ | Sensör bileşenleri |
| NLMS, NLMS-dc, KF-k, SB | Okuma varyantları | Gecikme telafisi, alt-uzay, toplu güncelleme |
| Etiket: yok / gecikmeli gerçek / ReFIT-dik | — | Etiket politikası |
| Kons: yok / KR-047 / BF | + yanlış sakinlik enjeksiyonu | Konsolidasyon |
| **D9** | Tam sistem | Önerilen yöntem |
| **P9** | D9 + günler arası eşlenmiş sabit regülatörler (Pg tipi) | Regülatör içeriği (oturum başına eşleme günün bilgisini sızdırır, KR-047) |
| **C9** | D9 + regülatör dizileri oturum içinde karıştırılmış | Zamanlama mı, düzey mi? |
| W8 | Eski §12.13 kuralı (tarihsel, tek koşu) | Karşılaştırma |

**Önceden kayıtlı birincil aile** (Holm): D9 − R5, D9 − G0, D9 − P9, D9 − C9. **İkincil aile:** G1 − G0, G0 − R5, KF − NLMS-dc, BF − yok (yanlış sakinlik), S-HMM − S-BOC(wm_z).

**Kapalı döngü simülatörü (F7).** Willett'in PLM kullanıcı modeli 3 dakikalık veriyi 30 s'den kısa sürede uydurur ve 100 s hareketi ~3 ms'de simüle eder ([Willett vd. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6586941)) [Y]. OPS'de çevrimdışı çözümlenmiş uzanmalar hiçbir denemeyi tamamlamadı ([Cunningham vd. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3075301)) [Y]. Simülatör mimarisi notlardaki öneridir [H].

```mermaid
flowchart LR
  TGT["Görev · rastgele hedefler"] --> USER["Sentetik kullanıcı · PLM ya da LQG<br/>görsel gecikme 100–133 ms · iç model uyumsuzluğu"]
  USER -->|"niyet c_t"| ENCS["Kodlayıcı-beyin · Day-0'a uydurulmuş Poisson LDS<br/>+ çıktı-null yönde geri besleme hatası"]
  DRIFT["Kayma enjeksiyonu · kazanç ve ofset, küresel oran düşüşü,<br/>ölü kanal, kimlik takası, gün sınırı"] --> ENCS
  ENCS -->|"sayımlar"| DEC["V9 dekoder"]
  DEC -->|"v̂"| CUR["İmleç x(t+1) = x(t) + Δt·v̂"]
  CUR -->|"gecikmeli görsel geri bildirim"| USER
  CUR -->|"efference copy · imleç + hedef, τ_v gecikmeli"| WMC["Beyincik-WM · gerçek ileri model"]
  WMC --> DEC
  USER -.->|"yer gerçeği niyet"| EVAL["Değerlendirme · etiket kalitesi, sensör ROC"]
```

| Simülatör tuzağı | Önlem |
|---|---|
| Politika döngüselliği: kullanıcı ReFIT'in varsaydığı gibi nişan alırsa ReFIT etiketi tanım gereği mükemmel olur | Birden çok kullanıcı modeli (ReFIT uyumlu, uydurulmuş PLM, LQG). Simüle ReFIT kalitesi gerçek tanıya (R² 0,44–0,75) kalibre edilir |
| Kodlayıcı ve dekoder aynı model sınıfından | Gizil dinamikli, Poisson ve doğrusal olmayan kodlayıcı; Day-0 val'de co-bps ve PSTH ile doğrulanır |
| Sentetik kullanıcının kısayolları | Yapay olgu denetimi (OPS'deki konum ayarı dersi) |
| Kullanıcı uyum varsayımı | Uyumlu ve uyumsuz kullanıcılar ayrı raporlanır |
| Maymun kullanıcı parametresi yok | BrainGate / maymun BMI parametreleri ödünç alınır; bu bir aktarım varsayımıdır |
| Doğrulama | Bilinen olgular yeniden üretilmeli: kutu genişliği ve geçmiş uzunluğunda çevrimdışı/çevrimiçi tersine dönüş, kazanç ve yumuşatma U-eğrileri |

---

## Riskler: en tehlikelisi gizilin kazancı yutması

| Risk / başarısızlık modu | Nasıl görünür | Erken uyarı | Önlem / geri dönüş |
|---|---|---|---|
| Gizil–kazanç ödünleşimi | Tekdüze oran düşüşünü Kalman filtresi gizil kaymaya çevirir; G1 hiçbir şey öğrenmez | Gizil moment KL büyür, kanal artıkları küçük kalır | Gizil KL terimi; G0'ın moment eşlemesi; sensörde gizil Mahalanobis |
| WM yanlış belirlenmiş (özellikle Loco; Day-0 val 0,41–0,48 [P]) | K1 geçmez ya da G1 Day-k'de zarar verir | co-bps / fp-bps ≤ 0 | Statik FA öğretmeni; Loco'da G1'siz rapor |
| Davranış değişimi kayma sanılır | Day-0'da G0 / G1 R²'yi düşürür | Enjeksiyonun davranış sızıntısı senaryosu | Yavaş τ tabanı; davranış-dengeli istatistik |
| Log-det / KL olmadan çöküş | a → 0, girdi sabitlenir | Kodlanmış hız varyansı çöker | Log-det, sınırlar, pişmanlık sıfırlaması |
| İşaret uyumsuzluğu (alt-uzay varyantı) | Sabit Jakobyen Day-k'de yanlış yönü gösterir | ÖN günlerinde GᵀHG özdeğer denetimi | Yalnız köşegen G1 |
| Sensör emisyonları +223 güne genellenmez | Uzak günlerde A_ton düşük kalır | Gün aralığına göre gecikme eğrisi | Monoton olabilirlik oranlı emisyonlar; kapısız G0 geri dönüşü |
| Yanlış sakinlik | Uyum silinir (V8: ~40 s) | Enjeksiyon testi | BF; W0'a dönüş yalnız pozitif kanıtla; asimetrik kalış önselleri |
| Yanlı etiketle "kesin ama yanlış" Kalman | Kesinlik yüksek, R² düşük | Baskınlık ≤ 0 | Okuma dondurulur; ReFIT yalnız yön |
| Gecikme telafisinin çapa / valens / BF ile etkileşimi | Beklenmedik salınım | NIS ve izler | Kodda ayrıca denetlenmeli (not boşluğu) |
| Kimlik değişimi düzeltilemez (Indy 0630 ρ = 0,21; EK 20170124 ρ ≈ 0 [P]) | G1 / G2'nin kazancı sınırlı | co-smoothing kimlik CUSUM'u | Kapsam dışı olarak raporlanır; SPINT tipi kimlik çıkarımı sonraki mimari |
| CORAL gürültü büyütmesi | Day-0'da R² ↓ | s taraması | s = 1 (G0) |
| G2 doldurmasının özel varyansı yok | Doldurulan kanallar omurgaya alışılmadık görünür (Ma 2023 dersi) | Yalnız az sayıda kanal işaretlenir | w_i < 1; yalnız FDR listesi |
| H temsili bozar | Oranlar banda döner ama R² düşer | Tanı ablasyonu | Çekirdekten çıkarılır |
| Hesap yükü | WM filtresi + HMM + KF | Gerçek zamanlı bütçe ölçümü | k, q küçültülür |
| İstatistiksel güç | AYAR'da hiçbir şey anlamlı olamaz | — | AYAR ≥ 6; enjeksiyon; yön tutarlılığı |
| Araştırma sorusunun kayması | "Duygu" iddiası zayıflar | — | İddia istatistik üzerine kurulur: "belirsizlik kalibreli meta-plastisite"; R5 / G0'a karşı aynı istatistiklerle karşılaştırma |

---

## Kanıt haritası ve notlardaki boşluklar

### Yayımlanmış bulgu ile türetme ayrımı

| İddia | Düzey | Kaynak |
|---|---|---|
| Uzun akışta öz-referanslı TTA çöker; sıfırlama ya da çapa gerekir | Y | [RDumb](https://arxiv.org/abs/2306.05401v3); [Lim vd. 2026](https://arxiv.org/html/2603.03796v1) |
| Donuk dinamik modeli + etiketsiz giriş hizalaması günler arası R²'yi korur (kuvvet görevi, gün 95: 0,59 → 0,88) | Y | [NoMAD](https://pubmed.ncbi.nlm.nih.gov/40389429/) |
| FALCON M1'de bu kazanç mütevazı: NoMAD düşüşü 0,21, Wiener 0,28 | Y | [FALCON](https://www.biorxiv.org/content/10.1101/2024.09.15.613126.full.pdf) |
| Yalnız ilk SNN katmanını uyarlamak Indy Day-k'yi 0,09'dan 0,33'e çıkarır | Y (ön baskı) | [Tang 2026](https://arxiv.org/pdf/2606.14866) |
| Gizilden kanal uzayına geri yansıtma tam boyutlu dekoderde başarısız | Y | [Ma vd. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10446822) |
| Yalnız ortalama yeniden kalibrasyonu denetimlinin ~0,78'ini geri kazanır | Y | [Wilson vd. 2023](https://www.biorxiv.org/content/10.1101/2023.02.03.527022.full.pdf) |
| Gecikmeli LMS'in kararlı adımı ~1/D ile küçülür | Y (teorem) | [Khan & Gustafsson](https://arxiv.org/pdf/2306.00147); [Levin–May](https://emis.univie.ac.at/journals/HOA/ADE/Volume2006/031409.pdf) |
| DLMS sınırının Spike'ın 3× / 10× sınırıyla eşleşmesi | T | λ_max/tr(R) ölçülmeden yalnız tutarlılık |
| Gecikme telafisi 0 < η < 2 kararlılığını geri getirir | T | Standart uyarlamalı süzgeç argümanı; Poltmann'ın tam formülü okunmadı |
| Kalman kanal artığı = sonraki adım / sonsal / maskeli amaçların ortak sinyali | T | Notlardaki türetme |
| G1'in R5 / G0'ı geçmesi | H | Test edilmedi |
| BOCPD körlüğünün mekanizması (kare alma, ortalama, varyans küçülmesi) | T | F0'da doğrulanmalı |
| CUSUM / karışım / FDR'nin en iyiliği | Y (bağımsız akış varsayımıyla) | [Xie vd.](https://arxiv.org/pdf/2104.04186); [Chan](https://arxiv.org/pdf/1506.08504) |
| CUSUM → HMM → eylem başına Bayes kapısı boru hattı | H | Literatürde hazır örneği bulunamadı |
| 4 ms'de persistence neredeyse en iyi | T (oyuncak simülasyon) | Gerçek rotasyonel dinamikte ölçülmeli |
| Normatif öğrenme hızı fazik: α = Ω + τ(1 − Ω) | Y | [McGuire vd. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4437663) |
| Arousal konsolidasyonu destekler; "sakin ⇒ geri dön" kuralının karşılığı yok | Y† | Standart kaynaklar, notlarda yeniden açılmadı |
| "Duygu" kapılamasının açık Bayesçi denetleyiciyi geçtiği | — | Hiçbir kaynakta gösterilmemiş ([Moerland vd. 2018](https://doi.org/10.1007/s10994-017-5666-0) yararların sınırlı değerlendirildiğini belirtir) [Y†] |

### Notlardaki boşluklar

Görevde de belirtildiği gibi, beyincik ve biyoloji notlarının araştırmacıları son düzeltmelerini yapamadan durdu. Bu iki dosyada görülen olası küçük eksikler şunlar:

| Not | Boşluk |
|---|---|
| Beyincik notu | Suvrathan 2016'nın zamanlama değerleri (~120 ms) bellekten; PMC sayfası açılamadı |
| Beyincik notu | Dean 2010, Wolpert 1998, Kawato 1999 ve Miall 1993 yeniden okunmadı |
| Beyincik notu | MC_RTT'nin fp-bps değerleri ve O'Doherty Indy'den gelip gelmediği doğrulanmadı |
| Beyincik notu | Oyuncak simülasyon birinci mertebe (OU); gerçek rotasyonel dinamiğin kazancı ölçülmedi |
| Beyincik notu | Maymun için kapalı döngü kullanıcı parametresi yok |
| Beyincik notu | 2025–2026 literatürü (NDT3 / POYO TTA, BRAND, Neural Data Simulator) taranmadı |
| Beyincik notu | Stavisky 2017 ve Kalidindi 2021 yalnız başlık düzeyinde |
| Beyincik notu | "Yeniden hesaplanan hata" türetmesinin çapa α(t), valens ve W_in yollarıyla etkileşimi kodda denetlenmedi. Bu rapor kodda bayat hatanın kullanıldığını doğruladı: `online_v5.py` satır 342 |
| Beyincik notu | Görev metnindeki Willett 2017 / 2019 sırasının ters olduğu düzeltmesi (2017 J Neural Eng, 2019 Sci Rep) |
| Beyincik notu | NoMAD sayıları 2022 ön baskısından; 2025 dergi sürümü farklı olabilir |
| Biyoloji notu | Kaynakların çoğu oturumda açılmadı ("checked" işaretliler: McGuire 2014, Zenke & Gerstner 2017 başlığı, Rule & O'Leary 2022 başlığı, Piray & Daw bağlantısı) |
| Biyoloji notu | "~" işaretli sayılar kontrol edilmeli: Ibata ~4 saat, etiket ömrü ~1–2 saat, Suvrathan ~120 ms |
| Biyoloji notu | Yagishita penceresinde küçük tutarsızlık: biyoloji notu "~0,3–2 s", kredi notu (Gerstner 2018 üzerinden) "1 s'de var, 4 s'de yok". Birincil kaynakla doğrulanmalı |
| Biyoloji notu | Nassar 2012'nin pupil ayrıntısı bellekten |
| Biyoloji notu | Motor kortekste saniye ölçeğinde girdiye özgü kazanç normalizasyonuna doğrudan kanıt yok |
| Biyoloji notu | Baskınlığın standart bir işlemsel tanımı yok; buradaki tanım bir öneri |
| Biyoloji notu | Notun bileşen tablosu, KR-047'deki "arousal → çapa" bağlantısını biyolojiyle *ters* yönlü bulur. Bu bulgu V9'da BF ile ele alındı |
| Genel | Hiçbir V9 mekanizması Spike verisinde koşulmadı |
| Genel | TTA notundaki birçok kaynak [K] düzeyinde (TENT, EATA, CoTTA, Schneider, Ledoit–Wolf); sayıları bilerek alıntılanmadı |
| Genel | Kredi notunda Widrow 1976'nın yazar sırası kontrol edilmeli |

---

## Sonuç

V8'in en öğretici sonucu bir başarısızlık değil, bir asimetri. En güçlü bileşen, etiket kullanmayan ve tek tek kanalları düzelten R5 oldu. Etiketle çalışan ve küresel olarak dağıtılan W_in kuralı ise çöktü. V9 bu asimetriyi bir tasarım ilkesine çevirir: kayma nerede ve hangi boyutta ortaya çıkıyorsa öğrenme orada ve o boyutta yapılır. Kanal kaymasını kanalın kendi istatistiği ve donuk bir dünya modelinin o kanal için öngördüğü değer öğretir. Etiket yalnız okumadaki küçük artık alt-uzayda kullanılır. Bu yapı, Spike'ı NoMAD'ın gradyansız, yerel ve çevrimiçi bir köşegen karşılığı olarak konumlandırır. Böyle bir sistemin yayımlanmış bir örneği notlarda bulunamadı. Bunun karşılığında V9, kanal kimliği değişimini açıkça kapsam dışı bırakır.

İkinci kazanım kavramsal: "duygu" sinyalleri anlamlarını, *hangi kararı* yönettikleri kesinleştiğinde kazanır. V6–V8 verisi gün içi zamanlamanın kazanca katkısının küçük olduğunu gösterdi (D ≈ C). Bu nedenle V9'da arousal öğrenme hızını sürekli yüksek tutan bir gaz pedalı olmaktan çıkar ve iki iş yapar. Fazik bileşen kendiliğinden kapanan bir öğrenme penceresi açar. Tonik bileşen pahalı ve kalıcı kararları kalibre edilmiş Bayes eşikleriyle kapılar. Valens ve baskınlık ise öğrenmeyi hızlandırmak yerine onu korur: konsolidasyonu tetikler ve yanlı etiketten öğrenmeyi durdurur. V9'un başarısı şu sorunun yanıtına bağlı: donuk dünya modeli, davranıştan kaynaklanan oran değişimini kanal kaymasından ayırabiliyor mu? Bu soru, F2'deki davranış sızıntısı enjeksiyonunda ve R5'in Day-0 bedelinde (−0,03…−0,05) test edilecek.
