# Spike | Yerel S0–S3 pilotu

Bu deney, bir Indy Day-0 checkpoint’i üzerinde G0 ve Banditron’un katkısını ölçer. Mevcut V9 koşuları kendi yapılandırmalarıyla devam eder.

## Windows PowerShell ile çalıştırma

Komutları Spike dizininden çalıştır. Örnekler kurulu proje ortamını doğrudan kullanır ve ağ erişimi gerektirmez. Pilot, Day-0 ile iki AYAR oturumunun yerel 4 ms önbelleklerini kullanır. Bir dosya eksikse deneme açıklayıcı hata verir.

```powershell
$Python = '.\.venv\Scripts\python.exe'
$Pilot = 'experiments/v2_banditron_pilot.py'
$Run = 'runs/banditron_pilot_indy'

& $Python $Pilot check
& $Python $Pilot train --run-dir $Run --epochs 3
& $Python $Pilot evaluate --run-dir $Run
```

`check`, eğitim yapmadan her eksenin ve ikisinin ortalamasının R² tavanını gösterir. Bu tavan, Day-0 eğitiminden öğrenilen dört orta noktadan her örneğe en yakın olanını seçerek hesaplanır. Düşük bir tavan, aynı dört çıktı değeriyle daha uzun eğitimin erişebileceği doğruluğu sınırlar.

Eğitim otomatik olarak PyTorch CUDA erişimini kontrol eder. CPU’yu seçmek için `--device cpu` kullan. Değerlendirme CPU’da çalışır. Her tamamlanan epoch sonrasında `last.pt` atomik olarak güncellenir. Aşağıdaki komutta `--epochs 50` toplam hedefi belirtir.

```powershell
& $Python $Pilot train --run-dir $Run --config (Join-Path $Run 'config.yaml') --epochs 50 --resume
& $Python $Pilot evaluate --run-dir $Run --config (Join-Path $Run 'config.yaml')
```

Eğitim verisi, tohum, cihaz türü, model ve eğitim ayarları devam ederken aynı kalır. Farklı bir tohumla tekrar için yeni bir `--run-dir` seç ve eğitimde `--seed` ver. Kısa doğrulama için ayrı bir dizinde `train --epochs 1 --train-bins 4096` ve `evaluate --eval-bins 512` kullanılabilir. Sınırlı bir eğitime devam ederken aynı `--train-bins` değerini ver.

## Koşullar ve rapor

| Koşul | G0 | Banditron |
|---|---|---|
| S0 | Kapalı | Kapalı |
| S1 | Açık | Kapalı |
| S2 | Kapalı | Açık |
| S3 | Açık | Açık |

Her koşul aynı checkpoint’ten ve sıfırlanmış SNN durumundan başlar. Day-0 eğitiminde 32 adımlık ardışık pencereler kullanılır ve eksik son pencere eğitimden çıkarılır. AYAR oturumunun yalnızca doğrulama dilimi, durum pencereler arasında sıfırlanmadan işlenir. G0, ikili spike girdilerine önceki bloklardan elde ettiği ölçek ve kaydırmayı uygular. Sonraki blok için istatistikler 100 ms’de bir güncellenir. Banditron her eksen için örneklediği eyleme karşılık bir doğruluk biti alır ve yalnızca çıkış ağırlıklarını günceller.

`scores.csv` her oturum ve koşul için X/Y R²’yi, ortalamasını, orta noktalarla erişilebilen R² tavanını ve eşleştirilmiş farkları tutar. `r2` akışta seçilen eylemi, `greedy_r2` aynı anda en yüksek skorlu sınıfı puanlar. Ana kıyas, S3 satırındaki `matched_delta` ile verilen `S3−S1` farkıdır. S2’de bu sütun `S2−S0`, S1’de `S1−S0` farkını verir. S3’te `g0_delta_with_banditron` ayrıca `S3−S2` farkını gösterir. `evaluation.json` değerlendirmenin checkpoint epoch’unu ve parametrelerini kaydeder.

## Sürekli hız ve REINFORCE pilotu

Bu pilotta SNN’nin iki doğrusal çıkışı işaretli yatay ve dikey hızı verir. Çıkış ölçeği Day-0 eğitim hızlarından öğrenilir. Model bu ölçekte ortalama karesel hatayla eğitilir. Yerel komutlar iki Indy AYAR oturumunu kullanır.

```powershell
$Python = '.\.venv\Scripts\python.exe'
$Pilot = 'experiments/v2_banditron_pilot.py'
$Config = 'configs/v2_reinforce_pilot.yaml'
$Run = 'runs/reinforce_pilot_indy'

& $Python $Pilot check --config $Config
& $Python $Pilot train --config $Config --run-dir $Run
& $Python $Pilot evaluate --config $Config --run-dir $Run
```

Eğitim varsayılan olarak 10 epoch sürer ve her epoch sonunda `last.pt` güncellenir. Devam etmek için aynı eğitim komutuna `--resume` ekle. Toplam epoch hedefini değiştirmek için `--epochs` kullan.

S0’da giriş uyumu kapalıdır ve çıkış ağırlıkları sabittir. S1 yalnız G0’ı, S2 yalnız REINFORCE’u, S3 ikisini birlikte kullanır. S2 ve S3 aynı Gauss sapmalarını kullanır. Değerlendirici her uygulanan hız için standartlaştırılmış X/Y karesel hatalarının ortalamasını tek bir maliyet olarak döndürür. REINFORCE bu maliyeti ve sapmayı kullanarak çıkış ağırlıklarını günceller. Çıkış bias’ı ve gizli katmanlar sabittir.

CSV’de `r2` uygulanan hızın, `proposed_r2` sapma eklenmeden önceki hız önerisinin R²’sidir. S3 satırında `matched_delta` ve `proposed_matched_delta`, bunların S1’e göre farkını gösterir.
