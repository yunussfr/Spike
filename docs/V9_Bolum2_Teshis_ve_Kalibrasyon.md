# Faz V9 — Bölüm 2 Yapısal Teşhis ve Simülatör Kalibrasyon Planı

Bu belge, Bölüm 2 (uzun-ufuk BF stres testi ve F7 kapalı döngü simülatörü) üzerinde **hangi bulguları doğrulamak / çürütmek için hangi kod değişiklikleri ve ölçümler üzerinde çalışıldığını** kayıt altına alır.

> **Kural uyumu (KV1–KV8):**
> - Bu çalışmadaki tüm yeni stabilizasyon düğmeleri (`damp_rate`, `p_max`, `qs_decay`, `max_delta_norm`, `max_tr_p`) `configs/v2_v9.yaml` içinde **varsayılan olarak kapalıdır (`0.0`)**; dolayısıyla F5/F6 ön kayıt davranışı bit düzeyinde korunur.
> - Hiçbir deney TEST veya EK oturumlarına dokunmaz (yalnız Day-0 train/val + AYAR; KV6).
> - `ARCHITECTURE.md` bu aşamada değiştirilmez; Colab teşhis tabloları ve grafikleri alındıktan sonra kalıcı mimari karar KR olarak işlenir.

---

## 1. İnceleme Alanı A — HMM / KF / BF Ağırlık Şişmesi: Parametre Hatası mı, 4 Yapısal Dinamik mi?

### Problem
Bölüm 2a (`BFNone / BFCalm / BF / BFDom`) koşularında sabit `G0L` ($Q = 10^{-7}$) kararlı kalırken, `hmm_mean` regülatörlerinin $Q_{\text{drift}} = 10^{-5}$ açmasıyla okuma ağırlıklarının ($\|\Delta_t\|_2$) şiştiği gözlenmiştir. Yalnızca $Q_{\text{drift}}$'i $10^{-7}$'ye çekmek belirtiyi geçici olarak bastırabilir; ancak altta **dört yapısal dinamik** aynı anda çalışıyor olabilir:

1. **HMM / NIS ile KF arasında pozitif geri besleme:** `A_ton > 0,5` iken $Q_t$ 100× açılır; üstelik `online_v9.py` içindeki NIS öz-denetimi (`T["qs"]`), `NIS > 3,0` ve `A_ton > 0,5` olduğunda `qs`'yi `scale_max = 100` sınırına kadar çarpımsal olarak büyütüp **hiç geri düşürmemektedir**. $Q_t = q_{\text{drift}} \cdot q_s$ $10^{-3}$'e kadar tırmanıp ağırlıkların gürültü kovalamasına ve hatanın daha da büyümesine yol açabilir.
2. **320 boyutlu alt-uzayda ($K \cdot k = 5 \times 64$) kovaryans şişmesi (covariance windup):** 2 boyutlu hız ölçümünden 320 boyutlu $\Delta$ güncellenirken, drift modunda $\tilde{\pi}_0 \approx 0 \Rightarrow a_{\text{ou}} = 1$ olduğundan durum denklemi saf rastgele yürüyüştür ($\Delta_{t+1} = \Delta_t + w_t$). Gözlemlenemeyen yönlerde $P_t$ hiç küçülmez, her 4 ms adımda $Q_t I$ birikir; gözlemlenemeyen bir yöne rastgele bir aktivite düştüğünde şişmiş $P_t$ ağırlıkları bir anda fırlatır.
3. **HMM görev döngüsü (duty cycle) ve sakinleşememe:** Yüksek $Q$'yu şişiren şey tek başına $10^{-5}$ katsayısı değil, toplam enjekte edilen varyanstır ($\sum_t Q_t = Q_{\text{drift}} \times \text{kalış süresi}$). `true_return` (Day-k → Day-0) senaryosunda HMM gerçek kayma bittikten sonra hızla sakin moda dönemiyorsa, daha küçük $Q$ ile bile uzun oturumlarda aynı şişme geri döner.
4. **Kalıcı bellek ($\Delta_s$) zehirlenmesi:** $P_t$ şiştiğinde yenilik varyansı $S = \zeta^\top P \zeta + R$ yapay olarak büyür; bu da $\text{NIS} = \|e\|^2 / (2S)$ değerini yapay biçimde küçülterek `nis <= nis_band` şartını yanıltabilir. Şişmiş ve gürültülü bir $\Delta_f$, kısa bir pencerede düşük hata verirse BF kalıcı belleğine ($\Delta_s$) kilitlenip bozuk bir çıpa oluşturabilir.

### Hangi Bulgu İçin Hangi Değişiklik Yapıldı?

| Aranan Bulgu / Hipotez | Yapılan Kod Değişikliği | Dosya(lar) | Ölçülen Metrik & Grafik | Nasıl Yorumlanır? |
|---|---|---|---|---|
| **H1 (Kovaryans şişmesi yapısal mı?)** | 1 Hz telemetri eklendi: `delta_norm`, `tr_p`, `p_max_diag` (CUDA Graph uyumlu statik çıktı) | `src/v2/online_v9.py` | `‖Δ_t‖₂` ve `tr(P_t)` eğrisi + 2.yarı / 1.yarı oranı ve eğimi (`q1e-5`, `q1e-6`, `q1e-7`) | `q1e-7_only`'de bile `tr(P_t)` ve `‖Δ_t‖₂` monoton artıyorsa (oran > 1,2) sorun yapısal kovaryans şişmesidir. |
| **H2 (NIS→qs pozitif geri beslemesi)** | `qs`, `qt_sum` 1 Hz telemetrisi + isteğe bağlı gevşeme `qs_decay` (`v9.readout.qs_decay`) | `src/v2/online_v9.py`, `configs/v2_v9.yaml` | `qs(t)` zaman serisi, `qs_max`, toplam enjekte varyans `qt_total` | `q1e-5_base`'de `qs` 1'den hızla 10–100'e tırmanıyorsa pozitif geri besleme doğrulanır. |
| **H3 (HMM duty cycle & dönüş hızı)** | `false_calm` ve `true_return` için drift modu yüzdesi ve Day-0 sonrası sakinleşme süresi hesabı | `experiments/v2_v9_kf_diagnose.py` | `hmm_drift_frac`, `hmm_post_drift_frac`, `hmm_return_s`, `A_ton(t)` grafiği | `true_return`'de Day-0'a geçince `A_ton < 0,5` hızlı dönmüyorsa HMM takılı kalıyordur. |
| **H4 ($\Delta_s$ kalıcı bellek zehirlenmesi)** | `ds_norm`, `bf_g_sum` 1 Hz telemetrisi + isteğe bağlı BF koruması (`max_delta_norm`, `max_tr_p`) | `src/v2/online_v9.py`, `configs/v2_v9.yaml` | `‖Δ_s‖₂` eğrisi, `false_calm` `R²_post` (`BF` vs `BFCalm` vs `G0L`) | Yüksek `‖Δ_f‖` ile birlikte `‖Δ_s‖` de fırlayıp `R²_post`'u düşürüyorsa zehirlenme vardır. |
| **Kalıcı Çözüm A — Çıpa sönümleme** | $\Delta_{t+1} = (1-\lambda)\Delta_t + \lambda \Delta_s + w_t$ (`v9.readout.damp_rate`) | `src/v2/online_v9.py`, `configs/v2_v9.yaml` | `q1e-5_damp` vs `q1e-5_base` (`tr(P)` doyum ve `R²_post`) | Gözlemlenemeyen yönlerde $P_{ii} \to Q/(2\lambda)$ doyumuna ulaşmalı. |
| **Kalıcı Çözüm B — PSD kovaryans tavanı** | `kf_cap_cov`: $D P D$ konjüge ölçekleme ($P_{ii} \le p_{\max}$, simetri/PSD/korelasyon korur; `v9.readout.p_max`) | `src/v2/readout_v9.py`, `src/v2/online_v9.py`, `configs/v2_v9.yaml` | `q1e-5_pcap`, `q1e-6_damp_pcap`, `q1e-5_damp_pcap` | `tr(P_t)` sert tavanla sabitlenip gözlemlenen yönleri bozmadan patlamayı kesmeli. |

---

## 2. İnceleme Alanı B — F7 Sanal Beyin Kalibrasyonu (Seçenek B) ve Inverse-Crime Koruması

### Problem
Mevcut `src/v2/sim.py` (`legacy`) gizli durumu niyetten bağımsız yürütüyor ($h_{k+1} = A h_k + w$), niyeti yalnız Poisson okuma terimine ($B_v c_k$) koyuyordu. `fit_brain` sırasında `hp` zaten gerçek motor hızıyla yüksek korelasyonlu olduğundan `C_p` sinyalin çoğunu yutup `B_v`'yi zayıf bırakıyor; kapalı döngüde donuk SNN sanal maymundan anlamlı hız okuyamıyordu.

### Seçenek B ve Dört Kalibrasyon İlkesi
1. **Niyetle sürülen gizli durum (`mode: latent_driven`):**
   $$h_{k+1} = A_h h_k + B_h u_k + w_k, \qquad \log \lambda_k = C_p (h_k + \mu_h) + d_p + \xi_{\text{null}}$$
   Uydurma sırasında gerçek niyet gözlenmediği için kinematik vekil olarak hız ($v_k$) veya hız+ivme ($[v_k, \Delta v_k / \sigma_{\Delta v}]$) kullanılır (`use_accel`). $A_h$ ve $B_h$ arasında ayrı L2 düzenlileştirmesi (`ridge_a`, `ridge_b`) ve spektral yarıçap sınırı (`max_rho`) ile hem $A_h$'nin $B_h$'yi yutması (zayıf sinyal) hem de $\rho(A_h) \approx 1$ nedeniyle yapay zaman gecikmesi önlenir. İsteğe bağlı motor öncülük (`lead_blocks: auto`) yalnız Day-0 train nöral→hız çapraz korelasyonundan hesaplanır.
2. **Inverse-crime koruması (SNN'e göre uydurma YASAK):**
   `fit_brain` ve en iyi aday seçimi SNN ağırlıklarına veya SNN $R^2$'sine **hiç bakmaz**. Seçim ölçütü yalnızca Day-0 val gerçek vs simüle spike istatistikleridir: ortalama ateşleme hızı, kanal hız korelasyonu, 20 ms & 100 ms Fano faktörü, kanal kovaryans matrisi (köşegen dışı korelasyon + Frobenius hatası + ilk 25 özdeğer spektrumu) ve lag-1 özilinti.
3. **Sağlıklı $R^2$ hedefi ("olabildiğince yüksek" değil, gerçeğe yakın):**
   Donuk SNN'in kaymasız sanal maymundaki 10 s ve 60 s açık döngü $R^2$'si gerçek Day-0 val değerine (~0,70–0,80) yakın olmalıdır. $R^2 > 0,92$ simülatörün yapay biçimde temiz olduğunu (`UYARI:yapay_temiz`), $R^2 < 0,55$ sinyalin zayıf kaldığını (`UYARI:sinyal_zayif`) işaretler. Ek olarak gecikme taraması (`lag_scan_r2`) yapay zaman gecikmesi (`best_lag_ms`) olup olmadığını ölçer.
4. **Kapalı döngü geri bildirim kararlılığı:**
   10 s açık döngü kontrolünden sonra, kaymasız kapalı döngüde (`plm`, `lqg`, `refit`) kullanıcının geri bildirim kuralının salınıma veya ıraksamaya girmeden hedeflere ulaşabildiği `path_efficiency`, `overshoot_rate`, `oscillation_hz`, `cursor_max_r_mm` ve kazanç ($K$) taramasıyla doğrulanır.

### Hangi Bulgu İçin Hangi Değişiklik Yapıldı?

| Aranan Bulgu / Hipotez | Yapılan Kod Değişikliği | Dosya(lar) | Ölçülen Metrik & Grafik | Nasıl Yorumlanır? |
|---|---|---|---|---|
| **Seçenek B niyet aktarım gücü ve $A_h / B_h$ düzenlileştirmesi** | `fit_brain(..., mode="latent_driven", ridge_a, ridge_b, use_accel, lead_blocks, max_rho, match_rate)` | `src/v2/sim.py`, `configs/v2_v9.yaml` | 7 aday beyin (`legacy` + 6 Seçenek B varyantı) tablosu | `legacy` zayıf kalırken Seçenek B'de 10 s açık döngü $R^2$'si gerçek Day-0 val'e yaklaşmalı; `best_lag_ms` küçük kalmalı. |
| **Inverse-crime koruması (gerçek spike istatistikleri)** | `spike_stats_compare` + Day-0 train hız eşlemesi (`match_rate`) + SNN'siz seçim kaybı (`_spike_loss`) | `src/v2/sim.py`, `experiments/v2_v9_sim_calibrate.py` | Hız scatter, kovaryans özdeğer spektrumu, Fano 20/100 ms, `cov_offdiag_corr`, `ac1` | Seçilen beyin gerçek Indy spike istatistiklerini korumalı ve SNN $R^2$'si 0,95 gibi yapay bir tavan vermemeli. |
| **Kapalı döngü kararlılık / salınım kontrolü** | `trajectory_stability` + kazanç ($K$) taraması + 2B imleç yörüngesi grafiği | `src/v2/sim.py`, `experiments/v2_v9_sim_calibrate.py` | `hits_per_min`, `timeout_frac`, `path_efficiency`, `overshoot_rate`, `cursor_max_r_mm` | İmleç ıraksamadan (`max_r < 500 mm`) ve aşırı salınmadan hedeflere ulaşmalı; kazanç eğrisi iç noktada tepe vermeli. |
| **Uçtan uca F7 entegrasyonu (sıfır elle değişiklik)** | `v2_v9_sim.py`'ye `--brain-calib` ve `--kf-calib` otomatik yükleme eklendi | `experiments/v2_v9_sim.py` | `sim_table_<primat>.md` ve `K6` kapısı | Aşama 1 + 2'nin ürettiği JSON'lar Aşama 3'e elle dokunmadan aktarılır. |

---

## 3. Tek Defterde Yürütme (Colab)

Tüm bu ölçümler için kullanıcıya **tek bir defter** verilmiştir: **`notebooks/v9_teshis_ve_bolum2.ipynb`** (`notebooks/make_v9_notebooks.py` tarafından üretilir).

1. `notebooks/paket/spike_kod.zip` dosyasını `Drive'ım/Spike_colab/` içine yükle.
2. `notebooks/v9_teshis_ve_bolum2.ipynb` defterini Colab'da (GPU: L4) açıp hiçbir hücreyi düzenlemeden **Çalışma zamanı → Tümünü çalıştır** de.
   *(İsteğe bağlı ilk doğrulama için yalnız 1. hücrede `DUMAN = True` yapıp ~2–3 dk'da uçtan uca akışı test edebilirsin.)*
3. Defter üç aşamayı sırayla koşar (`_bitti/` ile kaldığı yerden devam eder), tüm tabloları ve PNG grafikleri hem defter içinde gösterir hem de tek bir klasöre kaydeder:
   `Drive'ım/Spike_colab/v9_tablolar/teshis_bolum2/<omurga>/`
   - `kf_diag_<primat>.md`, `kf_diag_traces_<primat>.png`, `kf_best_<primat>.json`
   - `sim_calib_<primat>.md`, `sim_calib_<primat>.png`, `sim_best_brain_<primat>.json`
   - `sim_table_<primat>.md`

---

## 4. Güncelleme — Aşama 2 Bulguları, 250× Birim Düzeltmesi ve Seçenek C (`causal_mlp_lds`)

İlk Aşama 2 koşuları ve kontrollü T1–T5 kesit testleri (Indy & Loco, `seed=100`) Seçenek B'nin (`latent_driven`) neden `R² ≈ 0,01` ve kapalı döngü `hits/dk ≈ 0` verdiğini beş kök nedenle kanıtlamıştır:
1. **Tek-adım ARX yutması:** Otokorelasyonlu $A_h$ motor girişini $B_h u_k$ ezmekteydi (`state SNR = 0,043` Indy, `0,0009` Loco).
2. **Gözetimsiz WM darboğazı:** Loco'da `wm_loco (fa, q=12)` motor alt-uzayını kaçırıyordu (`0,672 → 0,264`; motor alt-uzayıyla `0,597`).
3. **Doğrusal olmayan M1 kodlaması & öncülük:** Hız büyüklüğü (`‖v‖`), kuadratik yön terimleri, ivme ve fizyolojik motor öncülüğüne (`+100 ms`) hizalı %100 nedensel 2 katmanlı Poisson MLP (SNN'e erişmeden!) açık döngüyü `0,767` (Indy) / `0,660` (Loco) bandına çıkardı; artık korelasyonlu düşük-rank arkaplan LDS'i + Jensen oran eşlemesi eklendiğinde hem spike istatistikleri gerçeğe oturdu hem de SNN `R²` sağlıklı bantta (`0,705` / `0,611`) kaldı.
4. **250× birim hatası (`src/v2/sim.py`):** NeuroBench `s0.y` etiketi `mm / 4 ms adım` birimindeyken (`dpos/dt ÷ s0.y = 250,0×`), `simulate()` bunu `mm / s` varsayıp girişi 250× büyütüyor ve imleci 250× yavaş sürüyordu. `v9.sim.y_unit: mm_per_step` ile düzeltildi.
5. **Kapalı döngü niyet yumuşatması (`v9.sim.intent_smooth_ms: 60.0`):** `User.intent`'in 4 ms beyaz gürültü türevini yumuşatarak kapalı döngü hedef edinimini kararlı hâle getirdi (`18–32 hits/dk`, `eff 0,80–0,86`, K6 iç tepe).
