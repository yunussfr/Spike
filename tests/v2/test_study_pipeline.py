"""Deney öncesi küçük doğrulama testleri: kesme/devam, veri sızıntısı, donuk omurga, 32 PCA / 64 ağırlık, gecikmeli etiket."""

import copy
from pathlib import Path

import pytest
import torch

from experiments.v2_v9_study import add_paired_diffs, make_cfg_for_n, save_anchored_branch
from src.data.primate import Session
from src.utils.config import load_config
from src.utils.seeding import set_seed
from src.v2.data import check_roles
from src.v2.metrics import r2_columns
from src.v2.model import V2Model
from src.v2.pca_nlms import PCABasis, fit_joint_pca, stream_pca_nlms
from src.v2.train import prepare_session, set_finetune_mode, train_model


def _tiny_cfg(n_neurons: int = 16, *, cuda_graph: bool = False) -> dict:
    cfg = load_config("configs/v2_base.yaml")
    cfg["backbone"]["N"] = n_neurons
    cfg["backbone"]["dropout"] = 0.0  # deterministik kesme/devam kontrolü
    cfg["windows"]["length_ms"] = 40.0
    cfg["windows"]["stride_ms"] = 20.0
    cfg["train"]["batch"] = 4
    cfg["train"]["epochs"] = 4
    cfg["train"]["eval_every"] = 2
    cfg["train"]["patience"] = 10
    cfg["train"]["cuda_graph"] = cuda_graph
    cfg["train"]["graph_warmup"] = 1
    cfg["train"]["eval_streams"] = 2
    cfg["train"]["eval_burnin_ms"] = 8.0
    cfg["train"]["eval_graph_chunk"] = 0
    cfg["augment"] = {"enabled": False}
    return cfg


def _synthetic_session(name: str = "synth_20160622_01", n_steps: int = 240, c: int = 8) -> Session:
    g = torch.Generator().manual_seed(42)
    x = torch.poisson(torch.full((n_steps, c), 0.3), generator=g)
    y = torch.randn(n_steps, 2, generator=g)
    return Session(name, x, y, val_start=160, test_start=200)


def _metric(pred: torch.Tensor, y: torch.Tensor) -> float:
    rx, ry = r2_columns(pred, y)
    return 0.5 * (rx + ry)


def test_train_interrupt_and_resume_cpu(tmp_path: Path) -> None:
    """Kesme ve devam testi (CPU): 2. epoch'ta kesilip devam eden eğitim kesintisiz 4 epoch ile birebir eşleşir."""
    cfg = _tiny_cfg(n_neurons=16, cuda_graph=False)
    dev = torch.device("cpu")
    sess = _synthetic_session()
    prep = prepare_session(cfg, sess, dev)

    # 1) Kesintisiz 4 epoch
    set_seed(100)
    m_full = V2Model(cfg, sess.D_in, 2).to(dev)
    res_full = train_model(m_full, prep, cfg, seed=100, metric=_metric, epochs=4)

    # 2) 2. epoch sonunda kesinti simülasyonu
    resume_file = tmp_path / "phase_resume.pt"
    set_seed(100)
    m_part = V2Model(cfg, sess.D_in, 2).to(dev)
    cfg_stop = copy.deepcopy(cfg)
    cfg_stop["train"]["epochs"] = 4  # aynı cosine T_max=4

    # 2. epoch sonunda log kancası ile kes
    class _Interrupt(Exception):
        pass

    seen = []

    def stop_at_2(row: dict) -> None:
        seen.append(int(row["epoch"]))

    # İlk 2 epoch'u çalıştırıp resume dosyasının oluştuğunu ve 2. epoch sonunda durdurup devam ettirmeyi test et
    # Bunun için geçici olarak epoch=2'de _save_resume sonrası durduralım:
    orig_save = __import__("src.v2.train", fromlist=["_save_resume"])._save_resume
    import src.v2.train as tr_mod

    def interrupting_save(path: Path, payload: dict) -> None:
        orig_save(path, payload)
        if payload["epoch"] == 2:
            raise _Interrupt()

    tr_mod._save_resume = interrupting_save
    try:
        with pytest.raises(_Interrupt):
            train_model(m_part, prep, cfg_stop, seed=100, metric=_metric, epochs=4, log=stop_at_2, resume_path=resume_file)
    finally:
        tr_mod._save_resume = orig_save

    assert seen == [0, 1]
    assert resume_file.is_file()
    saved = torch.load(resume_file, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 2
    assert "optimizer" in saved and "scheduler" in saved and "gen_state" in saved

    # 3) Kaldığı yerden (epoch 2 -> 4) devam et
    set_seed(999)  # farklı başlangıç tohumu: resume dosyasının tüm durumu geri yüklediğini kanıtlar
    m_resumed = V2Model(cfg, sess.D_in, 2).to(dev)
    res_resumed = train_model(m_resumed, prep, cfg_stop, seed=100, metric=_metric, epochs=4, resume_path=resume_file)

    assert res_resumed.epochs_run == res_full.epochs_run == 4
    assert res_resumed.best_epoch == res_full.best_epoch
    assert abs(res_resumed.best_val - res_full.best_val) < 1e-6
    for h1, h2 in zip(res_full.history, res_resumed.history):
        assert abs(h1["loss"] - h2["loss"]) < 1e-6
    for k, v in res_full.state.items():
        torch.testing.assert_close(res_resumed.state[k], v, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA yok")
def test_train_interrupt_and_resume_cuda(tmp_path: Path) -> None:
    """Kesme ve devam testi (CUDA + CUDA Graph): capturable AdamW ve CUDA RNG geri yüklenir."""
    cfg = _tiny_cfg(n_neurons=16, cuda_graph=True)
    dev = torch.device("cuda")
    sess = _synthetic_session()
    prep = prepare_session(cfg, sess, dev)

    set_seed(100)
    m_full = V2Model(cfg, sess.D_in, 2).to(dev)
    res_full = train_model(m_full, prep, cfg, seed=100, metric=_metric, epochs=4)

    resume_file = tmp_path / "cuda_resume.pt"
    import src.v2.train as tr_mod
    orig_save = tr_mod._save_resume

    class _Interrupt(Exception):
        pass

    def interrupting_save(path: Path, payload: dict) -> None:
        orig_save(path, payload)
        if payload["epoch"] == 2:
            raise _Interrupt()

    set_seed(100)
    m_part = V2Model(cfg, sess.D_in, 2).to(dev)
    tr_mod._save_resume = interrupting_save
    try:
        with pytest.raises(_Interrupt):
            train_model(m_part, prep, cfg, seed=100, metric=_metric, epochs=4, resume_path=resume_file)
    finally:
        tr_mod._save_resume = orig_save

    set_seed(777)
    m_res = V2Model(cfg, sess.D_in, 2).to(dev)
    res_res = train_model(m_res, prep, cfg, seed=100, metric=_metric, epochs=4, resume_path=resume_file)

    assert res_res.epochs_run == 4
    for h1, h2 in zip(res_full.history, res_res.history):
        assert abs(h1["loss"] - h2["loss"]) < 1e-4
    for k, v in res_full.state.items():
        torch.testing.assert_close(res_res.state[k].cpu(), v.cpu(), rtol=1e-4, atol=1e-4)


def test_frozen_backbone_and_unfinetuned_anchor(tmp_path: Path) -> None:
    """Readout ince ayarında omurga tensörleri birebir sabit kalır; ince ayarsız kol çapa kaydeder."""
    cfg = _tiny_cfg(n_neurons=16, cuda_graph=False)
    dev = torch.device("cpu")
    sess = _synthetic_session()
    prep = prepare_session(cfg, sess, dev)

    set_seed(100)
    base = V2Model(cfg, sess.D_in, 2).to(dev)
    base_state = {k: v.clone() for k, v in base.state_dict().items()}

    # İnce ayarsız kol: çapa kaydedilmeli ve ağırlıklar birebir aynı kalmalı
    none_path = tmp_path / "branch_none.pt"
    none_payload = save_anchored_branch(none_path, cfg, base_state, {"mode": "none"}, sess.D_in, 2)
    assert bool(none_payload["model"]["readout.anchored"].item())
    torch.testing.assert_close(none_payload["model"]["readout.w_anchor"], base_state["readout.weight"])
    torch.testing.assert_close(none_payload["model"]["readout.b_anchor"], base_state["readout.bias"])

    # Yalnız başlık ince ayarı: tüm backbone.* tensörleri bit-bit aynı kalmalı
    ro = V2Model(cfg, sess.D_in, 2).to(dev)
    ro.load_state_dict(base_state)
    set_finetune_mode(ro, "readout")
    train_model(ro, prep, cfg, seed=100, metric=_metric, epochs=2)
    ro.readout.save_anchor()
    for k, v in ro.state_dict().items():
        if k.startswith("backbone."):
            assert torch.equal(v, base_state[k]), f"Donuk omurga değişti: {k}"
    assert not torch.equal(ro.state_dict()["readout.weight"], base_state["readout.weight"])


def test_pca_32_components_and_64_online_weights_delayed_prequential(tmp_path: Path) -> None:
    """32 bileşenli ortak PCA, 2×32=64 çevrimiçi ağırlık, sıfır başlangıç ve 500 ms gecikmeli prequential sıra."""
    torch.manual_seed(100)
    m, K, N = 400, 5, 20  # 5*20 = 100 özellik → 32 bileşen
    traces_tr = torch.randn(m, K, N)
    basis = fit_joint_pca(traces_tr, n_components=32, meta={"fit_split": "train"})

    assert basis.components.shape == (K * N, 32)
    assert basis.n_components == 32
    assert 0.0 < basis.cumulative_explained_variance_ratio <= 1.0001
    gram = basis.components.T @ basis.components
    torch.testing.assert_close(gram, torch.eye(32), rtol=1e-4, atol=1e-4)

    # Kayıt/yükleme döngüsü
    p = tmp_path / "pca.pt"
    basis.save(p)
    reloaded = PCABasis.load(p)
    torch.testing.assert_close(reloaded.components, basis.components)
    torch.testing.assert_close(reloaded.mean, basis.mean)

    # Gecikmeli etiket (125 adım = 500 ms) ve prequential sızıntısızlık testi
    T, D, delay = 200, 2, 125
    trace_eval = torch.randn(T, K, N)
    fixed = torch.randn(T, D)
    target = torch.randn(T, D)
    res = stream_pca_nlms(trace_eval, fixed, target, basis, delay_steps=delay, rate=0.01, eps=1e-6, compensate=True)
    assert res.weight.shape == (2, 32)
    assert res.n_params == 64
    assert res.updates == T - delay
    # İlk delay+1 adımda (t=0..125) güncelleme tahminden SONRA geldiği için tahmin sabit V9 ile birebir aynı!
    torch.testing.assert_close(res.prediction[:delay + 1], fixed[:delay + 1], rtol=0.0, atol=0.0)

    # Etiket sızıntısı testi: t_mut = 10 etiketini değiştir → yalnız t >= 10 + 125 + 1 = 136 tahminleri değişebilir!
    target_mut = target.clone()
    target_mut[10] += 50.0
    res_mut = stream_pca_nlms(trace_eval, fixed, target_mut, basis, delay_steps=delay, rate=0.01, eps=1e-6, compensate=True)
    torch.testing.assert_close(res_mut.prediction[:10 + delay + 1], res.prediction[:10 + delay + 1], rtol=0.0, atol=0.0)
    assert not torch.allclose(res_mut.prediction[10 + delay + 1:], res.prediction[10 + delay + 1:])


def test_paired_samples_and_roles_and_500n() -> None:
    """Aynı örnek aralığı denetimi, rol ayrıklığı (sızıntı yok) ve 500 nöron (250+250) kurulumu."""
    cfg = load_config("runs/colab_v9/runs_v9/v9_indy/config.yaml")
    check_roles(cfg)

    cfg_500 = make_cfg_for_n(cfg, 500)
    m500 = V2Model(cfg_500, 96, 2)
    assert m500.backbone.N == 500 and m500.backbone.half == 250
    assert m500.readout.weight.shape == (5, 2, 500)

    ref = {("s1", "val"): {"session": "s1", "split": "val", "eval_start": 100, "eval_end_exclusive": 200, "r2_x": 0.5, "r2_y": 0.6, "r2": 0.55}}
    bad = [{"session": "s1", "split": "val", "eval_start": 101, "eval_end_exclusive": 200, "r2_x": 0.5, "r2_y": 0.6, "r2": 0.55}]
    with pytest.raises(ValueError):
        add_paired_diffs(bad, ref, "ref")
