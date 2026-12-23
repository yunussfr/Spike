"""Olay-tabanlı G0 giriş dönüşümü (A_{ji}(k) + B_j) ve yeni SNN topolojileri (L=1 Low-Rank, L=2 Hiyerarşik) birim testleri."""

from __future__ import annotations

import copy

import pytest
import torch

from experiments.v2_indy_short_official import block_g0
from src.utils.config import load_config
from src.v2.backbone import TemporalBackbone
from src.v2.data import ms_to_steps
from src.v2.encoder import SpikeEncoderV2
from src.v2.event_input import estimate_input_energy_45nm, stream_event_g0_drive
from src.v2.input_v9 import g0_ref
from src.v2.model import V2Model, stream_predict
from src.v2.neuromorphic_ops import estimate_step_ops
from src.v2.readout_v9 import frozen_traces


def _tiny_cfg(topology: str = "dense") -> dict:
    cfg = copy.deepcopy(load_config("configs/v2_v9.yaml"))
    cfg["train"]["cuda_graph"] = False
    cfg["train"]["eval_graph_chunk"] = 0
    cfg["train"]["eval_streams"] = 2
    cfg["train"]["eval_burnin_ms"] = 20.0
    cfg["v9"]["burnin_ms"] = 20.0
    cfg["backbone"]["mode"] = "plif"
    if topology == "dense":
        cfg["backbone"]["N"] = 32
        cfg["backbone"]["topology"] = "dense"
    elif topology == "single_lowrank":
        cfg["backbone"]["N"] = 48
        cfg["backbone"]["topology"] = "single_lowrank"
        cfg["backbone"]["rec_rank"] = 8
        cfg["backbone"]["free_tau_band"] = True
        cfg["backbone"]["tau_mem_free_ms"] = [4.0, 300.0]
        cfg["backbone"]["tau_syn_ms"] = [4.0, 60.0]
        cfg["backbone"]["tau_init_mode"] = "log_uniform"
    elif topology == "hier_2layer":
        cfg["backbone"]["topology"] = "hier_2layer"
        cfg["backbone"]["n_fast"] = 32
        cfg["backbone"]["n_slow"] = 16
        cfg["backbone"]["N"] = 48
        cfg["backbone"]["rec_rank"] = 8
        cfg["backbone"]["tau_mem_fast_ms"] = [4.0, 35.0]
        cfg["backbone"]["tau_syn_fast_ms"] = [4.0, 20.0]
        cfg["backbone"]["tau_mem_slow_ms"] = [30.0, 300.0]
        cfg["backbone"]["tau_syn_slow_ms"] = [10.0, 60.0]
        cfg["backbone"]["tau_init_mode"] = "log_uniform"
    return cfg


@pytest.mark.parametrize("precompute_A", [True, False])
@pytest.mark.parametrize("k_max", [1, 3])
def test_event_g0_drive_exact_equivalence_multispike(precompute_A: bool, k_max: int) -> None:
    """Ham çok-spikelı (k=0,1,2,3,5 dahil taşma) akışta I_event == W_in(block_g0(z)) matematiksel eşdeğerliği."""
    torch.manual_seed(42)
    cfg = _tiny_cfg("dense")
    C, N, T = 24, 32, 180                                                    # 7+ G0 bloğu (block=25)
    # Seyrek çok-spikelı veri: çoğunlukla 0, bazıları 1, 2, 3 ve k_max üstü 5
    raw_train = torch.poisson(torch.full((400, C), 0.12))
    raw_test = torch.poisson(torch.full((T, C), 0.15))
    raw_test[17, 3] = 5.0                                                    # k > k_max taşma zorla
    raw_test[77, 11] = 4.0

    enc = SpikeEncoderV2.from_config(cfg, C)
    enc.fit(raw_train)
    blk = ms_to_steps(cfg["v9"]["g0"]["block_ms"], cfg["time"]["dt_ms"])
    ref = g0_ref(enc.zscore(raw_train), [], blk, cfg["time"]["dt_ms"], cfg["v9"])

    w_in = torch.nn.Linear(C, N)
    # Yoğun referans
    x_g0_dense = block_g0(enc.zscore(raw_test), cfg, ref)
    drive_dense = w_in(x_g0_dense)

    # Olay-tabanlı hesap (G0 bloklarında B_j ve A_{ji}(k) yeniden güncellenir)
    drive_event, stats = stream_event_g0_drive(
        raw_test, enc, ref, cfg, w_in.weight, w_in.bias, k_max=k_max, precompute_A=precompute_A,
    )
    max_err = float((drive_event - drive_dense).abs().max().item())
    assert max_err < 1e-5, f"Matematiksel eşdeğerlik hatası: {max_err}"
    assert stats.n_rebuilds == (T + blk - 1) // blk
    assert stats.max_observed_k >= 5
    if k_max < 5:
        assert stats.total_overflow_events >= 1


@pytest.mark.parametrize("topology", ["dense", "single_lowrank", "hier_2layer"])
def test_end_to_end_snn_equivalence_dense_vs_event(topology: str) -> None:
    """Tüm üç topolojide yoğun G0 akışı ile olay-tabanlı drive akışı birebir aynı SNN çıktısı verir."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(topology)
    C, T = 16, 120
    raw_tr = (torch.rand(300, C) < 0.08).float()
    raw_ev = (torch.rand(T, C) < 0.08).float()
    raw_ev[30, 5] = 2.0

    enc = SpikeEncoderV2.from_config(cfg, C)
    enc.fit(raw_tr)
    blk = ms_to_steps(cfg["v9"]["g0"]["block_ms"], cfg["time"]["dt_ms"])
    ref = g0_ref(enc.zscore(raw_tr), [], blk, cfg["time"]["dt_ms"], cfg["v9"])

    model = V2Model(cfg, C, 2).eval()
    x_g0 = block_g0(enc.zscore(raw_ev), cfg, ref)

    # 1. Yoğun akış
    model.reset_state(1)
    y_dense = []
    for t in range(T):
        s = model.backbone.step(x_g0[t: t + 1])
        v, _ = model.readout.step(s)
        y_dense.append(v[0])
    y_dense_t = torch.stack(y_dense)

    # 2. Olay-tabanlı akış (A_{ji}(k) + B_j)
    drive_ev, _ = stream_event_g0_drive(
        raw_ev, enc, ref, cfg, model.backbone.w_in.weight, model.backbone.w_in.bias, k_max=2, precompute_A=True,
    )
    model.reset_state(1)
    y_event = []
    for t in range(T):
        s = model.backbone.step_from_drive(drive_ev[t: t + 1])
        v, _ = model.readout.step(s)
        y_event.append(v[0])
    y_event_t = torch.stack(y_event)

    max_diff = float((y_dense_t - y_event_t).abs().max().item())
    assert max_diff < 1e-5, f"{topology}: yoğun vs olay-tabanlı SNN farkı {max_diff}"


@pytest.mark.parametrize("topology", ["single_lowrank", "hier_2layer"])
def test_new_topologies_train_stream_and_ops(topology: str) -> None:
    """Yeni topolojilerin ileri/geri gradyan, log-tekdüze tau, stream_predict, frozen_traces ve enerji hesabı."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(topology)
    C, B, L = 16, 4, 40
    model = V2Model(cfg, C, 2)

    # Log-tekdüze tau kontrolü: medyan lineer ortanın belirgin altında olmalı
    tm = model.backbone.tau_mem().detach()
    ts = model.backbone.tau_syn().detach()
    assert (tm >= model.backbone.tau_min - 1e-4).all() and (tm <= model.backbone.tau_max + 1e-4).all()
    if topology == "single_lowrank":
        # [4..300] lineer orta 152 ms, log-tekdüze medyan ~35 ms
        assert float(tm.median()) < 90.0
    else:
        assert model.backbone.N == 48 and model.backbone.half == 32
        assert float(ts[:32].max()) <= 20.1
        assert float(ts[32:].min()) >= 9.9

    # İleri + geri BPTT
    x = torch.randn(B, L, C)
    y = torch.randn(B, L, 2)
    model.reset_state(B)
    pred, rate = model(x)
    assert pred.shape == (B, L, 2)
    assert rate.shape == (model.backbone.N,)
    loss = (pred - y).square().mean()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Gradyan yok: {name}"

    # stream_predict ve frozen_traces uyumluluğu
    x_seq = torch.randn(100, C)
    p_str, r_str = stream_predict(model, x_seq, 20, 90, n_streams=2, burnin=10, chunk=0)
    assert p_str.shape == (70, 2) and r_str.shape == (model.backbone.N,)
    tr, v0, idx = frozen_traces(model, x_seq, 20, 90, n_streams=2, burnin=10, every=5)
    assert tr.shape[1:] == (5, model.backbone.N) and v0.shape[0] == len(idx)

    # Enerji hesapları
    ops = estimate_step_ops(model, 0.03, adapt_condition="g0")
    assert ops.forward_energy_nj > 0.0
    ev_e = estimate_input_energy_45nm(C, model.backbone.w_in.out_features, p_active=0.06, block_steps=25, k_max=1)
    assert ev_e["event_precomputed_A"]["total_nj"] < ev_e["dense"]["total_nj"]
    assert ev_e["event_factored_W"]["total_nj"] < ev_e["dense"]["total_nj"]
