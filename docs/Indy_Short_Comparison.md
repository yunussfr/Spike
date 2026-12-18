# Kısa eğitimle Indy günler arası kıyası

Spike 500N, APST ve SPINT için seed 100, 10 epoch ÖN + Day‑0 tam ağ eğitimi ve 5 epoch Day‑0 çıkış ince ayarı kullanıldı. 2 saniyelik pencereler 1 saniye aralıkla çıkarıldı. Üç model aynı pencere permütasyonunu ve aynı Seçenek‑B pertürbasyonlarını kullandı. Her model için planlanan toplam 2.730 güncelleme, pretrain için 2.420 ve çıkış için 310 adımdır. Spike'ın PLIF eğitiminde kendi ateşleme düzenleme terimi de çalışır.

APST, yazarların RIFT M2 dekoderini ve DANDI profil kodlayıcısını kullanır. SPINT, yazarların M2 model genişliğini ve dikkat başlıklarını korur. İki modelin kısa eğitim döngüsü V9 kaynak kayıtları ve Aug‑B ile çalışır. APST'nin yön profili ve SPINT'in atım bağlamı yalnız kaynak train dilimlerinden çıkarılır. Day‑k akışlarında Day‑0 bağlamı kullanılır. [APST kaynak commit’i](https://github.com/HsinyuanZhang/APST/tree/d096fb8b61cf285839474457ff464a77dbc014a1) · [SPINT kaynak commit’i](https://github.com/shlizee/SPINT/tree/c1784d0f770e6df672af3cfa7391423b5e5884be)

Üç modelin değerlendirmesinde G0 ortak giriş dönüşümüdür. APST ve SPINT, 4 ms spike girdilerini geriye dönük 20 ms kutularda işler. Yeni iç tahmin gelene kadar son değer 4 ms puanlama çizelgesinde korunur. Spike 4 ms'de kendi omurgasını çalıştırır. Çevrimiçi koşulda üçü de Day‑0 train üzerinde uydurulmuş beş zaman sabitli, 320 özellikli PCA ve eksen bazlı Huber kırpması kullanır. NLMS oranı her model için aynı dört değer arasından yalnız AYAR val ile seçilir. Tüm seçimler kilitlendikten sonra TEST ve EK test dilimleri açılır. Tahmin kaydedildikten sonra, 500 ms önceki hız etiketi çıkış düzeltmesini günceller.

Ana çıktı, Day‑0'dan 5, 86, 106, 127, 168 ve 223 gün sonraki altı temiz oturumun R² eğrisidir. Kanal kimliği düşük benzerlikli `indy_20160630_01` ve `indy_20170124_01` dışarıda kalır. Noktalar farklı oturumlara aittir ve gecikmenin etkisi oturum farklarıyla birlikte gözlenir.

## Tekrar çalıştırma

Yazar kaynaklarını çalışma dizininde `runs/indy_short_official/sources/apst` ve `runs/indy_short_official/sources/spint` konumlarına, yukarıdaki commit'lerde yerleştir. Aynı dosyaların seçili kopyaları `upstream` dizininden de yüklenebilir.

```powershell
.venv/Scripts/python.exe -m experiments.v2_indy_short_official train --model spike
.venv/Scripts/python.exe -m experiments.v2_indy_short_official train --model apst --microbatch 32
.venv/Scripts/python.exe -m experiments.v2_indy_short_official train --model spint --microbatch 8
.venv/Scripts/python.exe -m experiments.v2_indy_short_official evaluate
```

Eğitim her epoch sonunda checkpoint kaydeder. Aynı çıktı dizinindeki tamamlanmış aşamalar tekrar eğitilmez. GPU belleğine göre küçük minibatch biriktirme boyutu düşürülebilir. Etkili batch boyutu 32 penceredir.
