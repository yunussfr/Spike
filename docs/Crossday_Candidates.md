# Indy ve Loco için günler arası dekoder karşılaştırması

Bu deney, ortak TEST+EK veri bölmelerinde dört pilot uygulamayı ölçer. Spike arşivindeki 500N PLIF koşusu ayrı bir eğitim ve çevrimiçi uyarlama tarifi kullanır.

## Adaylar

| Model | 4 ms deneyindeki uygulama |
| --- | --- |
| Nedensel TCN | Sabit kanal sırasıyla 20, 80 ve 200 ms geriye dönük atım hızları ve altı dilatasyonlu evrişim katmanı. |
| ABACUS esinli SNN | İleri beslemeli 64 eşikli birim, nedensel üstel filtreler ve iki farklı kanal pertürbasyonu üzerinde CorInfoMax. Etiketsiz koşul giriş ölçeğini geçmiş atımlarla günceller. Makaledeki ABACUS, akım tabanlı reküran tinyRSNN kullanır. [Meyer ve Zamani, Aralık 2026](https://doi.org/10.1088/2634-4386/aec589) |
| APST esinli Transformer | Hızla ilişkili dört kanal özelliği, sekiz set-attention slotu ve iki yerel nedensel dikkat katmanı. Kalibrasyon nedensel kayan pencere kullanır. Oturum profili 500 ms gecikmeli hız etiketleriyle saniyede bir güncellenir. [Zhang vd., Eylül 2026, ön baskı](https://arxiv.org/abs/2609.39080) |
| SPINT esinli Transformer | Aynı set-temporal omurga, kanal profili için yalnız atım hızı, değişkenlik, otokorelasyon ve popülasyonla ortak etkinlik kullanır. Makaledeki SPINT, bir öğrenilmiş deneme kodlayıcısıyla bağlam oluşturur. [Le vd., NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/24c8d2fe8520746f0084174b75b93ebe-Abstract-Conference.html) |

## Protokol

- Aynı V9 oturum rolleri, kanal adı hizalaması, 80/10/10 zaman sıralı bölme ve 4 ms çözünürlük kullanıldı. Indy'de kanal seçiciliği kopuk `indy_20160630_01` ve `indy_20170124_01` ölçüme girmedi.
- Eğitim yalnız ÖN ve Day‑0 train dilimlerinden, iki saniyelik pencerelerle yapıldı. Aday başına 64 birim ve 8 epoch kullanıldı. Her epoch 96 adet 16 pencereli minibatch içerdi. Eğitim pencerelerinin yaklaşık yarısı Day‑0'dan örneklendi. Checkpoint Day‑0 val ile seçildi. NLMS öğrenme oranı yalnız AYAR val'den seçildi.
- TEST ve EK yalnız test diliminde skorlandı. Her oturumda durum sıfırlandı ve skordan önceki 10 saniye yalnız giriş geçmişi için kullanıldı. Etiketli koşullarda ilk güncelleme 500 ms sonra, tahmin kaydedildikten sonra yapıldı. NLMS kırpma eşiği Day‑0 train hatasının eksen başına %95 yüzdeliğinden hesaplandı.
- Donuk koşul Day‑0 giriş ölçeğini ve Day‑0 kanal profillerini kullanır. Etiketsiz koşullarda istatistikler skorlanan bölümün yalnız geçmiş 60 saniyesinden gelir ve ilk saniyelerde Day‑0 değerlerine ağırlık verilir. Tüm adayların ortak etiketli koşulu gecikme telafili Huber-NLMS'dir.
- Oturum ve seed ağırlıkları eşittir. R² her oturumda iki hız ekseni üzerinde NeuroBench ile hesaplanır. Bu deney 4 ms aralığında nedensel tahmin üretir.

## Temiz TEST+EK sonuçları

Indy'de altı oturum Day‑0'dan 5–223 gün sonra, Loco'da dört oturum 1–16 gün sonra kaydedildi. Değerler beş seed'in oturum ortalamaları ve bu ortalamaların örnek standart sapmalarıdır.

| Aday ve uyarlama | Indy R² | Loco R² |
| --- | ---: | ---: |
| TCN, donuk | 0,2500 ± 0,0430 | −0,7361 ± 0,4200 |
| TCN + gecikmeli NLMS | 0,3482 ± 0,0641 | **0,1126 ± 0,0386** |
| ABACUS esinli SNN, donuk | 0,2195 ± 0,0258 | −0,1305 ± 0,1176 |
| ABACUS esinli SNN + gecikmeli NLMS | 0,3046 ± 0,0330 | 0,1070 ± 0,0253 |
| ABACUS esinli SNN + etiketsiz normalizasyon | **0,3774 ± 0,0146** | 0,1085 ± 0,0292 |
| APST esinli Transformer, donuk | 0,1782 ± 0,0244 | −0,2509 ± 0,1259 |
| APST esinli Transformer + gecikmeli NLMS | 0,1839 ± 0,0339 | 0,0152 ± 0,0377 |
| APST esinli Transformer + gecikmeli kanal profili | 0,2142 ± 0,0301 | −1,0159 ± 0,3447 |
| SPINT esinli Transformer, donuk | 0,0018 ± 0,0017 | −0,0164 ± 0,0150 |
| SPINT esinli Transformer + gecikmeli NLMS | −0,0479 ± 0,0018 | −0,0535 ± 0,0023 |
| SPINT esinli Transformer + etiketsiz bağlam | 0,0029 ± 0,0014 | −0,0152 ± 0,0234 |

- Indy'nin 223. gününde etiketsiz normalizasyonlu SNN **0,3559**, TCN + NLMS **0,2889** verdi. Beşinci günde TCN + NLMS **0,6564** ile SNN'nin **0,4777** skorunun üzerindeydi. SNN 106, 127, 168 ve 223. günlerde daha yüksek skor verdi.
- Loco'da TCN + NLMS ile etiketsiz normalizasyonlu SNN'nin toplam ortalamaları arasında **0,0041** R² fark var. SNN iki TEST oturumunda **0,2221**, iki EK oturumunda **−0,0052** verdi. TCN aynı gruplarda **0,1932** ve **0,0319** aldı.
- Gecikmeli kanal profili APST uyarlamasının Indy ortalamasına **0,0360** R² ekledi. Loco'da donuk skor **−0,2509** iken profil güncellemesiyle **−1,0159** oldu. SPINT uyarlamasında seçilen dört atım istatistiğiyle skor iki primatta da sıfır civarında kaldı.

## Indy protokol denetimi

Arşivdeki Spike 500N Aug‑B koşusunun CSV satırları ve checkpoint SHA‑256 değeri doğrulandı. İki koşunun ortak altı oturumunda `test` dilimleri, TEST/EK rolleri ve oturum başına puanlanan 4 ms örnek sayıları eşleşti. İki düşük benzerlikli oturum temiz ortalamaya girmedi. Beş SNN checkpoint'i yeniden açılıp altı oturumda toplam 30 skor tekrar hesaplandı. Her skor kayıtlı değeri birebir verdi. Ham eşleştirme `runs/v9_crossday_candidates/indy_protocol_audit.csv` dosyasındadır.

| Day‑0'dan sonra | Rol | İki koşuda da puanlanan örnek | Spike R² | Etiketsiz SNN R² |
| ---: | --- | ---: | ---: | ---: |
| 5 gün | EK | 102.684 | 0,7244 | 0,4777 |
| 86 gün | EK | 10.764 | 0,7502 | 0,4306 |
| 106 gün | EK | 11.862 | 0,6130 | 0,3435 |
| 127 gün | EK | 13.397 | 0,5293 | 0,3588 |
| 168 gün | EK | 10.416 | 0,6540 | 0,2983 |
| 223 gün | TEST | 21.619 | 0,6621 | 0,3559 |
| **Oturum ortalaması** | | **170.742 toplam örnek** | **0,6555** | **0,3774** |

| Kontrol | Spike 500N Aug‑B | Aday koşusu |
| --- | --- | --- |
| Eğitim kaynakları | ÖN ve Day‑0 train, 2 sn pencere | Aynı oturumlar ve train dilimleri, 2 sn pencere |
| Eğitim | Seçenek‑B ile ortak tam ağ ön eğitimi ve Day‑0'da yalnız çıkış katmanı ince ayarı. Kaydedilen koşu seed 100'de 55 ve 40 epoch sürdü. | 16 pencereli 96 minibatch ile 8 epoch tek aşama. Pencerelerin yaklaşık yarısı Day‑0'dan rastgele örneklendi. Seed 0–4 kullanıldı. |
| Karşılaştırılan çevrimiçi koşul | G0 giriş uyarlaması ve 500 ms gecikmeli 320‑PCA Huber‑NLMS | Etiketsiz, geçmiş atımlara dayalı kanal normalizasyonu |

Fiili eğitim döngüleri [Spike Aug‑B eğitiminde](../experiments/v2_v9_kalman_aug_study.py#L455) ve [aday eğitiminde](../experiments/v2_crossday_candidates.py#L132) görülebilir. Aday manifesti miras alınan V9 epoch alanlarını da içerir. Adayların fiili epoch sayısını `candidates.epochs` belirler.

18 Aralık 2026 kaynak kontrolünde ABACUS, aynı Indy/Loco verisini ve aylar arası aktarımı inceleyen doğrudan ilgili çalışma olarak doğrulandı. Bu deneyde çalıştırılan SNN ileri beslemeli uyarlamadır. Orijinal ABACUS akım tabanlı reküran tinyRSNN kullanır ve makale kodun yazarlardan istenebildiğini belirtir. APST ve SPINT için yazarların yayımladığı uygulamalar erişilebilir. Bu pilotta onların kompakt yerel uyarlamaları ölçüldü. [ABACUS makalesi](https://doi.org/10.1088/2634-4386/aec589) · [APST resmî kodu](https://github.com/HsinyuanZhang/APST) · [SPINT resmî kodu](https://github.com/shlizee/SPINT)

8 Aralık 2026 tarihli Unified Tokenizer ön baskısı da oturumlar arası sinir kod çözümünü ele alıyor. Çalışma 20 ms kutularla başka bir primat veri kümesinde değerlendirildi ve yazar kodu erişilebilir. Bu sürümün Spike TEST+EK skoru henüz ölçülmedi. [Ön baskı](https://arxiv.org/abs/2612.12440) · [Yazar kodu](https://github.com/NinglingGe/Unified-Neural-Population-Tokenization-for-Generalizable-Decoding-Across-Recording-Conditions)

## Tekrar çalıştırma

```powershell
.venv/Scripts/python.exe -m experiments.v2_crossday_candidates --out-dir runs/v9_crossday_candidates
```

Aynı çıktı diziniyle yeniden başlatıldığında tamamlanan ölçümler atlanır ve yarım kalan eğitimler son kaydedilen epoch'tan devam eder. `scores.csv` oturum ve seed skorlarını, `summary.json` grup ortalamalarını, `config.yaml` çözümlenmiş ayarları içerir. `r2_by_day.png` seçili koşulların gün farkına göre değişimini gösterir.
