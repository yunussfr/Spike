# Spike — Günler arası kaymaya uyum sağlayan nöral dekoder

Spike, Indy ve Loco primat kayıtlarındaki sinirsel spike sayımlarından iki boyutlu el hızını tahmin eder. Elektrot sinyalleri günler arasında değiştiğinde, V9 aynı sinir ağıyla çalışmaya devam eder ve uyumu girişte ve hareketi tahmin eden okuma katmanında yapar.

**Özgün katkı:** Spike, ölçüm kaymasına hareket etiketine ihtiyaç duymadan girişte uyum sağlar. Hareket geri bildirimi gecikmeli geldiğinde güncellemeyi referans günün nöral aktivitesinden çıkarılan küçük bir alt-uzayla sınırlar. Böylece aynı sinir ağı, geri bildirimin olduğu ve olmadığı oturumlarda yeniden eğitilmeden kullanılabilir.

## V9 mimarisi nasıl çalışır?

![Spike V9 mimarisi. Spike girişi G0, donuk PLIF ağı ve çok ölçekli okumadan geçerek el hızı tahminine dönüşür. Gecikmeli hareket etiketi, Day-0 PCA alt-uzayındaki Kalman filtresiyle sonraki tahminleri düzeltir.](docs/figures/architecture_v9.svg)

1. **Omurgayı çevrimdışı hazırla.** Hızlı ve yavaş nöron gruplarına sahip PLIF spike ağı, referans oturumu (`Day-0`) ve ondan önceki oturumlarla (`ÖN`) eğitilir. Yeni günlerde ağın ağırlıkları sabit kalır. Kanal bozulması artırması (`#14`) Indy'de özellikle donuk omurgayı güçlendirdiği için Indy'ye özgü bir seçenek olarak tutuldu. Loco için standart çoklu-gün omurgası seçildi. [F5r karşılaştırması](results/v9/f5r_table.md) · [F6 EK](results/v9/f6_ext_table.md)

2. **Yeni günün girişine etiketsiz uyum sağla.** Spike sayımları Anscombe dönüşümü ve Day-0 istatistikleriyle ölçeklenir. `G0`, her kanalın ortalama ve varyansını geçmiş ölçümlerden izleyerek sinyali referans ölçeğine yaklaştırır. Ardından yumuşak kırpma uygulanır. Açık döngüde sürekli çalışan `G0`, F6 TEST'te sabit EWMA tabanına göre yeni günlerde daha iyi sonuç verirken referans gündeki performansı daha iyi korudu. [F6 TEST](results/v9/f6_test_table.md)

3. **Anlık hızı çok ölçekli aktiviteden tahmin et.** Donuk ağın spike'ları farklı zaman ölçeklerinde biriktirilir. Day-0 okuma başlığı bu izleri iki boyutlu hız tahminine çevirir. Hareket geri bildirimi olmadan çalışan `G0` yolunda hız bu başlıktan gelir.

4. **Geri bildirim geldiğinde okumayı güncelle.** `G0L` yolunda Kalman filtresi (`KF`), 500 ms gecikmeli hareket etiketini ait olduğu anda kaydedilen aktiviteyle eşler. Önce anlık tahmin üretilir, ardından gelen geri bildirim sonraki tahminleri düzeltmek için kullanılır. Düzeltme Day-0 aktivite izlerinin PCA ile çıkarılan 64 boyutlu alt-uzayında yapılır. Geçmiş günlerin okuma ağırlıklarından yön eklemek ölçülebilir bir kazanç sağlamadığı için `n_drift = 0` seçildi. Bu alt-uzayı kurmak için geçmiş günlerin hareket etiketleri gerekmiyor. [PCA ablasyonu](results/v9/pca_ablation_table.md)

### Uzun oturumlar ve kapalı döngü

Uzun süreli kaymada `q1e-6_damp_pcap` ayarı, Kalman düzeltmesini sönümleyip belirsizliğin aşırı büyümesini önler. `BF`, güvenilir hızlı düzeltmeleri daha yavaş değişen bir referansta biriktirir. Kapalı döngüde kayma `hmm_mean` sensörüyle izlenir. Bu eklerin sınandığı tek seed'li simülasyonda (`F7`) Indy, özellikle ateşleme oranının düştüğü senaryoda daha fazla hedefe ulaştı ve `K6` ölçütlerini karşıladı. Loco'da iyileşme senaryoya bağlı kaldı ve `K6` karşılanmadı. [Stabilizasyon ve simülasyon raporu](docs/V9_Bolum2_Teshis_ve_Kalibrasyon.md) · [Indy K6](results/v9/K6_indy.md) · [Loco K6](results/v9/K6_loco.md)

## Deneyler ne kazandırdı?

- **Etiketsiz uyumda SNN'in avantajı belirgindi.** Aynı `G0` modülü ve değerlendirme protokolü kullanıldığında SNN, F6 TEST ve EK ortalamalarında doğrusal Wiener modelinden daha iyi hız tahmini yaptı. [Wiener/RLS karşılaştırması](results/v9/wiener_rls_table.md) · [F6 TEST](results/v9/f6_test_table.md) · [F6 EK](results/v9/f6_ext_table.md)
- **Gecikmeli geri bildirimle de ortalama üstünlük korundu.** Düşük boyutlu `G0L`, aynı gecikmeyle çalışan tam boyutlu Wiener + RLS tabanını TEST ve EK ortalamalarında geçti. Loco'nun aşırı kaymalı EK oturumlarında ise tam boyutlu doğrusal model öne çıktı. [Wiener/RLS karşılaştırması](results/v9/wiener_rls_table.md)
- **Kanal kaybından sonra tahmin daha iyi korundu.** Yapay elektrot kaybı deneylerinde `G0`, donuk dekodere göre daha iyi hız tahmini yaptı. Gecikmeli okuma uyumu eklendiğinde kayıp sonrası performans daha da arttı. [F6 TEST](results/v9/f6_test_table.md) · [F6 EK](results/v9/f6_ext_table.md)

## Kurulum ve çalıştırma

```bash
uv sync
uv run pytest tests/v2/
uv run python scripts/v9_smoke.py --out runs/v9_smoke_tmp
uv run python experiments/v2_v9_wiener_rls.py --config configs/v2_v9.yaml
```

Windows PowerShell'de deney hattının durumunu görmek için:

```powershell
.\scripts\run_v9_final.ps1 -Phase status
```

F6'yı yeniden üretirken kilitli ön kayıt ayarları kullanılır. Bu dosya ana deneydeki `n_drift = 8` koşulunu içerir. KR-060'da seçilen yalnız Day-0 PCA varyantı için `experiments/v2_v9.py` çağrısına `--set v9.readout.n_drift=0` eklenir. [F6 ön kaydı](configs/v2_v9_prereg.yaml) · [PCA ablasyonu](results/v9/pca_ablation_table.md)

## Teknik belgeler

- Denklemler, hiperparametreler ve mimari kurallar. [ARCHITECTURE.md](ARCHITECTURE.md)
- Deneylerin mimariyi nasıl şekillendirdiği. [Karar kayıtları](docs/Decision.md) · [Fazlar](docs/PhasesV2.md)
- Tam deney tabloları ve ölçüm ayrıntıları. [V9 sonuçları](results/v9/)
- Lisans. [MIT](LICENSE)
