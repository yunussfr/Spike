# CLAUDE.md

Bu dosya, Claude Code'un bu depoda nasıl çalışacağını tanımlar. Proje dili Türkçedir; yorumlar, dokümanlar ve commit mesajları Türkçe yazılır (kod tanımlayıcıları İngilizce).

## Proje özeti

Depoda iki mimari hattı var (ARCHITECTURE.md başındaki "Sürümler" notu):

- **Spike v2 (aktif):** Çevrimdışı (surrogate gradyan / BPTT) eğitilen, 500 hızlı + 500 yavaş nöronlu zamansal omurga (`plif` | `spiking_gru` | `tau_gru`). Üstünde yalnızca **yerel kurallarla** çevrimiçi uyum sağlayan bloklar: **beyincik** (yumuşatılmış sonraki girdiyi efference copy ile tahmin eder), **duygu uzayı** (beklenmedik sürpriz a(t) → g_fast, g_slow, η), **5 başlıklı çapalı okuma** (görev çıktısı).
  Hedef: NeuroBench Primate Reaching test R² ≥ 0,65–0,70. Araştırma sorusu: sürpriz modülasyonlu η ve alt-popülasyon kapılaması, günler arası kaymada ve elektrot kaybında, eşlenmiş sabit η'dan (v2-B) ve karıştırılmış η'dan (v2-C) iyi mi? (v2-A … v2-E)
- **Spike v1 (kayıt):** Sabit LIF rezervuarı + yerel okumalar + z → g, τ, η, β regülatörleri; A / B / C ablation'ı. Faz 0–6a tamam/askıda; sonuçlar KR-001–KR-033. **Kod master'da yok; `v1-final` git tag'inde (KR-049).**

## Kaynak dokümanlar (önce bunları oku)

- [ARCHITECTURE.md](ARCHITECTURE.md) — **v2 kuralları §12 (KV1–KV8)**, v1 kuralları §2 (K1–K8), denklemler, arayüzler, hiperparametreler. Kural değişecekse önce bu dosya güncellenir, sonra kod.
- [docs/PhasesV2.md](docs/PhasesV2.md) — **v2 fazları V0–V9 (aktif)**. Bir fazın çıkış kriteri sağlanmadan sonraki faza geçilmez.
- [docs/spike_v2_mimari_spesifikasyon.md](docs/spike_v2_mimari_spesifikasyon.md) — kullanıcının v2 spesifikasyonu ve referans PyTorch kodu. Kodu birebir kopyalamadan önce ARCHITECTURE.md §12.10'daki açık noktalara bak.
- [docs/PHASES.md](docs/PHASES.md) — v1 fazları (Faz 0–6), kayıt.
- `docs/Decision.md` (KR kayıtları), `docs/State.md` (günlük), `docs/Explain.md` (açıklamalar).

## Mevcut durum

- **Faz V9 (KR-054–KR-060, 2026-12-09): TAMAMLANDI (`results/v9/`).** Nihai onaylı mimari: çoklu-gün (`ÖN + Day-0`, Indy'de ek `#14`) çevrimdışı eğitilmiş donuk `PLIF` SNN omurgası + etiketsiz kanal-yerel `G0` + 500 ms gecikme telafili Day-0 PCA (`k = 64`, `n_drift = 0`) alt-uzay `KF` (uzun ufuk / kapalı döngüde + `q1e-6_damp_pcap` + `BF`). Kapı geri dönüşleri: K2 (`G0`'da dur, `G1/G2` kapalı), K3 (açık döngüde kapısız, sensör yalnız izler), K4 (4/4 GEÇTİ). **F6 TEST (`n=4`, `seed 0–4`, `configs/v2_v9_prereg.yaml sha256: ea207bd6…`):** `A@v8 0,083` → `R5@v8 0,293` → **`G0=D9@v8 0,299`** (Day-0 bedeli `+0,008` vs `R5 +0,018`) → `KF@v8 0,245` (`NLMSdc 0,099`, `SB 0,087`) → **`G0L=D9L@v8 0,395`** (`R5L 0,391`). **F6 EK (`n=8`):** `A 0,031` → `R5 0,348` → **`G0=D9 0,357`** (`7/8`, `p = 0,0234`, Indy `6/6` `p = 0,0312`) → **`G0L=D9L 0,448`** (`R5L 0,438`). Indy `#14`: `A 0,061→0,208` (TEST), `0,229→0,397` (EK). **Hakem kontrolleri (KR-060):** (1) Günler arası doğrusal tabanlar (`experiments/v2_v9_wiener_rls.py`): SNN `G0` vs `G0+Wiener` (`0,299 vs 0,127` TEST; `0,357 vs 0,212` EK); SNN `G0L` vs 500 ms gecikmeli `G0+Wiener+RLS` (`0,395 vs 0,315` TEST; `0,448 vs 0,398` EK, Indy `+0,085` 6/6, Loco EK doğrusal `0,245 > SNN 0,191`). (2) `n_drift = 8` vs `n_drift = 0` PCA ablasyonu (`‖U_8 − U_0‖_F ≈ 35,78`): `G0L` TEST `0,3953 vs 0,3966`, EK `0,4480 vs 0,4482` → **yalnız Day-0 PCA (`n_drift = 0`) yeterli**. **Bölüm 2 (KR-059, `seed = 100`):** `q1e-6_damp_pcap` kovaryans şişmesini kesti (`tr(P)` `0,079 / 0,070`), `250×` birim hatası düzeltildi + Seçenek C (`causal_mlp_lds`) 7/7 GO, F7'de Indy `K6 GEÇTİ` (`SimD9L` `rate_drop`'ta `3,5×`), Loco `K6 KALDI` (`27 == 27`), `SimD9R` zayıf, `efference` nötr.
- **Faz V8 (KR-051, 2026-11-12): kod hazır, Zenodo denetimi geçti (KR-052, Indy ÖN Day-0'ın 96 M1 kanalına ada göre eşlenir), Indy / Loco koşuları Colab'da.** Dryad ertelendi: 30 ms, deneme kesitli, sıralanmış birimler, Han / Lando S1, konum yok → teknik borç (KR-053, `docs/PlanV8.md` "Teknik borç: Dryad"); karar verilene kadar Dryad yükleyicisi yazılmaz (plan `docs/PlanV8.md`, kurallar §12.21). Çoklu-gün omurgası (M: ÖN + Day-0) ile tek-gün omurgası (S) V7 sisteminin tamamıyla karşılaştırılır. Hayvan başına oturum rolleri ÖN < Day-0 < AYAR / TEST / EK, kodda zorunlu (`check_roles`); ÖN Day-0 istatistikleriyle kodlanır. Loco V8 Day-0 = 2017-02-14. İkinci veri seti Dryad xd2547dkt, ayarsız. Config `configs/v2_v8.yaml`, `configs/v2_pretrain_v8.yaml`. V8, V7'nin ayar sonuçlarını kullanır.
- **Faz V7 (KR-049, 2026-11-09): kod hazır, koşular bekliyor.** Hakem raporuna cevap: BOCPD sensörü (arousal = P(rejim ≠ Day-0), §12.16), ölü kanal dedektörü (§12.17), Degenhart hizalaması (§12.18; yetmezse NoMAD), sönümlü ReFIT niyet etiketi (gecikmesiz, §12.15), ön-eğitimde kanal bozulması augmentation'ı (§12.19). İstatistik birimi **oturum** (seed'ler ortalanır; Holm birincil + tüm aile; toparlanma Kaplan–Meier). **Ayar yalnızca test dışı ayar oturumlarında** (`tune_primates`, `--protocol tune`); test oturumlarında ayar yok. Deney `experiments/v2_v7.py` (`configs/v2_v7.yaml`), ön-eğitim `configs/v2_pretrain_v7.yaml`, özet sonuçlar `results/` (git'te).
- V0–V6 tamamlandı (2026-11-08, KR-048). v2-D = kalıcı sürpriz sensörü (yeniden ölçekleme kapısı, KR-046) + sensör arousal'ıyla okuma gazı ve çapa gevşetme (KR-047). Test Day-k R²: D 0,279, C 0,277, P 0,272, R5 0,251, B 0,039, A −0,066; D > B ve D > P destekleniyor, D > C desteklenmiyor; elektrot kaybında R5 en iyi. Ana mod plif; Loco KV7 ihlali raporlanıyor. Eğitim adımı CUDA Graph ile (KR-038); uzun koşular seed / aşama başına ayrı süreçte, GPU'da tek süreç (KR-043). Deneyler `experiments/v2_v6.py` (`configs/v2_v6.yaml`), tablolar `scripts/make_tables_v2.py`. (Faz bitince bu satırı güncelle.)
- v1 son durumu: Faz 3–4 test R² Indy 0,442 / Loco 0,365. Faz 6a: kapılı η eşlenmiş η'yı geçmedi (KR-031, KR-032). KR-033: GRU tavanı Indy 0,736 / Loco 0,685 → kayıp doğrusal okunan temsilde; v2'ye geçişin gerekçesi bu. v1 Faz 6 kayma deneyi askıda.
- Açık v2 kararları (ARCHITECTURE.md §12.10): beyincik girdisinin kapılanıp kapılanmaması (V5). Kapananlar: bölme 80/10/10 ve `src/v2/` yerleşimi (KR-035), sıfırlama gecikmesi ve epoch bütçesi (KR-038), bias donuk (KR-040).
- **Çevrimiçi etiket 500 ms gecikmeli (KR-041):** anında etiket 4 ms'de dejenere (y_{t−1} kopyası R² 0,999). Uyum tablolarında gecikmeli kopyalama tabanı verilir. V3 ve V4 birlikte koşuyor (`runs/chain_<primat>.sh`: ayar → V4 val → V3 rapor).
- ARCHITECTURE.md kural değişikliği gerekiyorsa önce kullanıcıya teşhis tablosu getir; dosyayı kullanıcı onayı olmadan değiştirme.
- Faz sonuçları birlikte değerlendirildikten sonra dokümanlara işlenir: PhasesV2.md (`> Sonuç:`), Decision.md (KR), State.md (günlük), gerekirse ARCHITECTURE.md §12 ve §11.
- Depo kökü (`Spike/`) ARCHITECTURE.md §4'teki `snn_affect/` klasörüne karşılık gelir; ayrıca bir `snn_affect/` alt klasörü açılmaz.

## Kesin kurallar — v2 kodu (ARCHITECTURE.md §12.2)

1. **KV1:** Omurga (ağırlıklar, τ_mem, τ_syn) yalnızca çevrimdışı aşamalarda gradyanla eğitilir. Çevrimiçi akışta `requires_grad=False`; W_rec, τ, bias değişmez. Çevrimiçi değişebilenler: homeostatik eşik ϑ ve (plif, `plasticity.enabled`) W_in — yalnız §12.13'teki duygu-kapılı, çapalı, norm topu sınırlı yerel kuralla; akış sonunda W_in,0 geri yüklenir (KR-044).
2. **KV2:** Çevrimiçi öğrenme yereldir: gradyan / optimizer yok; yalnızca beyincik NLMS'i, çapalı okuma NLMS'i, homeostaz ve W_in üç faktörlü kuralı.
3. **KV3:** e_v (hız hatası) çevrimiçi okuma başlıklarını ve W_in'i (okuma ağırlıklarıyla geri besleme), e_cer (tahmin hatası) yalnızca W_cer'i eğitir. Beyincik kaybı omurgaya gradyan vermez. Duygu uzayı yalnızca okur (e_cer, girdi sapması, başlık uyuşmazlığı, gecikmeli e_v; KR-047). V7'de `label_source: refit` iken okuma e_int ile (sönümlü ReFIT, gecikmesiz, y kullanılmaz; §12.15) eğitilir.
4. **KV4:** Regülatörler yalnızca g_fast, g_slow ∈ [1−α_gate, 1+α_gate], η(t) ∈ [η_0, η_0(1+α_η)] (dinamik duyguda [0, η_0(1+α_η)]), η_in(t) ∈ [0, η_in,0], λ_norm(t) ∈ [λ_calm, λ_surp] (KR-045, KR-046), α_anchor(t) ∈ [0, α_0+α_b] ve konsolidasyon adımı c(t) ∈ [0, 1] (KR-047) üretir. τ ve W_rec'e dokunmaz.
5. **KV5:** `regulators.enabled: false` her zaman çalışmalı (g = 1, η ve η_in sabit).
6. **KV6:** Akışta durum sıfırlanmaz; beyincik x(t+1)/x̄(t+1)'i göremez; prequential (önce skorla, sonra güncelle); kodlayıcı istatistikleri yalnızca train'den — istisnalar etiketsiz ve nedenseldir: §12.14 kanal yeniden ölçeklemesi (KR-045), V7'de BOCPD sensörü, ölü kanal dedektörü ve Degenhart hizalaması (§12.16–§12.18; referanslar Day-0 train'den, KR-049).
7. **KV7:** k-WTA yok; hedef oran ρ = 0,05, homeostatik bant [0,02; 0,08]. Oran alt-popülasyon başına loglanır, bant dışı hata. `tau_gru` muaf.
8. **KV8:** Kodda sabit hiperparametre yok (spesifikasyon kodundaki sabitler dahil) — her şey YAML'dan. Config + seed + git hash + metrik + checkpoint hash'leri kaydedilir. Sonuçlar ≥5 seed, ortalama ± std.
9. **V9 (KR-054, KR-056):** W_in matrisi tamamen donuk; çevrimiçi değişenler yalnız G0 durumu, G1 (a, b), kapılı U Vᵀ ve ϑ. Bir giriş güncellemesi yalnız kendi kanalının girdisini / artığını, donuk modelden yayınlanan ≤ 20 boyutlu tahmini ve skaler regülatörleri kullanır; okumada ≤ ~320 boyutlu kapalı form Kalman / RLS izinli. Hiçbir sinyal hem girişi hem okumayı eğitmez (e_v → yalnız okuma; e_wm → yalnız G1 / G2). Regülatörler: Q_t, Q_jump·Ω, R_s, OU a_t, BF g_t, η_a(t), h_G2 (η gazı, g_fast / g_slow, λ_norm yalnız ablasyon). ÖN günleri sensör kalibrasyonu, G0 önseli ve U_h için kullanılabilir; WM girdisi olarak hedef izinli, imleç yasak; enjeksiyon yalnız Day-0 val ve ÖN (`check_v9_sources`).
10. Test seti üzerinde hiperparametre/regülatör ayarı yapılmaz. Ayar: seed 100–102 ve val; V7'den itibaren yalnız test dışı ayar oturumlarında (`tune_primates`; çakışma `check_tune_disjoint` ile hata, KR-049). İstatistik birimi oturumdur (seed'ler ortalanır).

## v1 kodu

v1 kodu ve testleri `v1-final` tag'indedir (`git checkout v1-final`); master'da v1 dosyası yoktur. ARCHITECTURE.md §1–§10 (K1–K8) kayıt olarak durur ve yalnızca o tag'deki kodu bağlar.

## Kodlama kuralları

- Python 3.11+, PyTorch. snnTorch yalnızca yardımcı fonksiyonlar için; omurga/rezervuar kendi kodumuz.
- Tüm fonksiyonlarda tip ipuçları ve tensör şekli yorumları zorunlu: `r = ...  # [B, N]`.
- Her modül `forward(...)`, `update(...)`, `reset_state()` sağlar (v2 omurgasında çevrimiçi `update` yoktur).
- Yeni modül ancak testi yazıldıktan sonra akışa (`src/v2/online_v5.py`) ya da modele (`src/v2/model.py`) bağlanır.
- `tests/v2/` testlerinin hepsi her commit öncesi geçmeli.
- Fazın gerektirmediği modülü önceden yazma; PhasesV2.md'ye sadık kal.

## Ortam ve komutlar

- Windows 11, PowerShell. `python` komutu PATH'te değil → `uv` (veya `py -3.11`) kullan.
- GPU: RTX 4060 Laptop (CUDA). Kod `device` seçimini config'ten almalı, CPU'da da çalışmalı. v2 çevrimdışı eğitimi GPU'da koşar; uzun koşularda fişe takılı + uyku kapalı (KR-022).
- Paket/ortam yönetimi: **uv** + `pyproject.toml`, sanal ortam `.venv/`.
- **Kurulum işlemlerini (ortam oluşturma, paket ekleme/kaldırma, `uv sync`) kullanıcı yönetir.** Claude bu komutları kendiliğinden çalıştırmaz; gerekirse komutu önerir.

```bash
uv run pytest                                                                     # testler (tests/v2)
uv run python scripts/download_primate.py --config configs/v2_base.yaml --only tune   # V7 ayar oturumları
uv run python experiments/v2_v7.py --config configs/v2_v7.yaml --runs <koşular> --protocol tune --split val
uv run python scripts/v9_smoke.py --out <geçici klasör>                                # V9: tüm fazlar, sentetik veri
uv run python experiments/v2_v9.py --config configs/v2_v9.yaml --runs <M koşuları> --phase f5 --protocol tune
```

## Çıktılar

- Koşu logları: `runs/<tarih-saat>_<config-adı>_seed<seed>/` altında `config.yaml`, `meta.json` (seed, git hash, zaman), `metrics.jsonl`. `runs/` git'e eklenmez.
- v2 checkpoint'leri (ön-eğitim, Day-0, W_0) koşu klasöründe; yolları ve hash'leri `meta.json`'a yazılır.
