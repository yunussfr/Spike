"""Hızlı Karar Paketi (3 hakem deneyi, seed=100, RTX 4060):

  exp3_day0_only  Indy Yalnız Day-0 (ÖN günleri olmadan) 500N Seçenek-B ablasyonu
  exp2_tau_gru    Indy eşdeğer parametreli (~304k) ANN tau_gru (N=272) vs PLIF SNN (N=500) + SOP/enerji
  exp1_loco       Loco primatı (C=192) 500N base vs Seçenek-B doğrulaması (AYAR + TEST + EK)
  all             Üç deneyi sırayla çalıştırır ve toplu özet yazar
"""

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_axis_reinforce import file_info  # noqa: E402
from experiments.v2_v9_kalman_aug_study import (  # noqa: E402
    DEFAULT_BASE_500_CKPT, K_PER_HEAD, OPTION_B_AUG_PATCH, PCA_TRACE_EVERY, SCRAMBLED_SESSIONS,
    run_condition_on_stream, summarize_by_condition,
)
from experiments.v2_v9_study import (  # noqa: E402
    DEFAULT_CONFIG, DELAY_MS, SEED, ensure_caches, git_hash, load_model_state, make_cfg_for_n,
    mean_metrics, train_resumable_phase, write_csv, write_json,
)
from experiments.v9_common import Sessions  # noqa: E402
from src.utils.config import load_config, resolve_device  # noqa: E402
from src.v2.data import check_roles, load_v2_session, ms_to_steps, session_roles  # noqa: E402
from src.v2.metrics import r2_columns, r2_neurobench  # noqa: E402
from src.v2.model import V2Model  # noqa: E402
from src.v2.neuromorphic_ops import estimate_step_ops  # noqa: E402
from src.v2.online_readout_cmp import PerHeadPCABasis, fit_per_head_pca  # noqa: E402
from src.v2.online_v9 import stream_v9  # noqa: E402
from src.v2.readout_v9 import frozen_traces  # noqa: E402
from src.v2.refs_v9 import build_refs, jsonable  # noqa: E402
from src.v2.stream_spec_v9 import V9Cond, V9Refs  # noqa: E402
from src.v2.train import prepare_session  # noqa: E402
from src.v2.wm import WMParams  # noqa: E402

INDY_AUGB_CKPT = Path("runs/v9_kalman_augB_20261215/part2_train_n500_augB/branch_readout_n500_augB.pt")
INDY_AUGB_REFS_DIR = Path("runs/v9_kalman_augB_20261215/refs")
WM_DIR = Path("runs/colab_v9/v9_refs")
TAU_GRU_MATCHED_N = 272  # 304,378 params vs PLIF N=500 304,510 params (%99.96 eşleşme)

LOCKED_SPECS = [
    {"name": "g0", "family": "g0", "kind": "g0"},
    {"name": "full_nlms_raw_0.01", "family": "full_nlms", "kind": "full_nlms", "rate": 0.01, "clip": False},
    {"name": "pca_nlms_raw_0.01", "family": "pca_nlms", "kind": "pca_nlms", "rate": 0.01, "clip": False},
    {"name": "pca_nlms_clip_0.01", "family": "pca_nlms", "kind": "pca_nlms", "rate": 0.01, "clip": True},
    {"name": "pca_kf_v9_q1e-6_stab", "family": "pca_kalman", "kind": "pca_kalman",
     "q": 1.0e-6, "r_obs": 0.5, "p0": 1.0e-4, "wolf_c": 3.0, "damp_rate": 1.0e-4, "p_max": 1.0e-3},
]


def make_cfg(base_cfg: dict[str, Any], *, n: int, mode: str = "plif", option_b: bool = True) -> dict[str, Any]:
    cfg = make_cfg_for_n(base_cfg, n)
    cfg["backbone"]["mode"] = mode
    if option_b:
        cfg["augment"] = {**cfg.get("augment", {}), **OPTION_B_AUG_PATCH}
    return cfg


@torch.no_grad()
def get_or_build_refs_primate(
    cfg: dict[str, Any],
    model: V2Model,
    ckpt_path: Path,
    refs_dir: Path,
    primate: str,
    device: torch.device,
    *,
    use_pre: bool = True,
) -> tuple[V9Refs, Path]:
    ckpt_sha = file_info(ckpt_path)["sha256"]
    n = int(model.backbone.N)
    tag = f"{primate}_{model.backbone.mode}_n{n}_{'pre' if use_pre else 'day0only'}_{ckpt_sha[:12]}"
    refs_dir.mkdir(parents=True, exist_ok=True)
    out_path = refs_dir / f"refs_{tag}.pt"
    if out_path.is_file():
        refs = V9Refs.load(out_path, device)
        if refs.meta.get("checkpoint_sha256") == ckpt_sha and refs.rate0.shape[0] == n:
            return refs, out_path

    print(f"[build_refs] {tag} ...", flush=True)
    refs_cfg = copy.deepcopy(cfg)
    refs_cfg["v9"]["readout"]["n_drift"] = 0
    ss = Sessions(refs_cfg, primate, device)
    pr0 = ss.prep(ss.roles.day0)
    pres = [ss.prep(name) for name in ss.roles.pre] if use_pre else []
    wm_path = WM_DIR / f"wm_{primate}.pt"
    wm = WMParams.from_state(torch.load(wm_path, map_location="cpu", weights_only=False)) if wm_path.is_file() else None
    refs = build_refs(model, refs_cfg, primate, pr0, pres, wm=wm, monitor_pass=False)
    refs.meta["checkpoint_path"] = str(ckpt_path.resolve())
    refs.meta["checkpoint_sha256"] = ckpt_sha
    refs.meta["backbone_n"] = n
    refs.meta["backbone_mode"] = model.backbone.mode
    refs.meta["use_pre"] = use_pre
    refs.save(out_path)
    write_json(out_path.with_suffix(".json"), jsonable(refs))
    del pr0, pres
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return refs, out_path


@torch.no_grad()
def fit_or_load_pca320_primate(
    cfg: dict[str, Any],
    model: V2Model,
    ckpt_path: Path,
    pca_dir: Path,
    primate: str,
    device: torch.device,
) -> tuple[PerHeadPCABasis, Path]:
    ckpt_sha = file_info(ckpt_path)["sha256"]
    n = int(model.backbone.N)
    pca_dir.mkdir(parents=True, exist_ok=True)
    out_path = pca_dir / f"pca_k{K_PER_HEAD}_{primate}_{model.backbone.mode}_n{n}_{ckpt_sha[:12]}.pt"
    if out_path.is_file():
        basis = PerHeadPCABasis.load(out_path, device="cpu")
        if basis.meta.get("checkpoint_sha256") == ckpt_sha and basis.neurons == n:
            return basis, out_path

    ss = Sessions(cfg, primate, device)
    pr0 = ss.prep(ss.roles.day0)
    tr = pr0.session.split("train")
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), float(cfg["time"]["dt_ms"]))
    t0 = time.perf_counter()
    traces, v0_preds, idx = frozen_traces(model, pr0.x, tr.start, tr.stop, n_streams=16, burnin=burn, every=PCA_TRACE_EVERY)
    if int(idx.min().item()) < tr.start or int(idx.max().item()) >= tr.stop:
        raise RuntimeError("PCA veri sızıntısı")
    meta = {
        "primate": primate, "day0": ss.roles.day0, "fit_split": "train",
        "fit_start": tr.start, "fit_end_exclusive": tr.stop, "trace_every": PCA_TRACE_EVERY,
        "backbone_n": n, "backbone_mode": model.backbone.mode,
        "checkpoint_sha256": ckpt_sha,
    }
    basis = fit_per_head_pca(traces, v0_preds, pr0.y[idx], k_per_head=K_PER_HEAD, error_quantile=0.95, meta=meta)
    basis.save(out_path)
    write_json(out_path.with_suffix(".json"), basis.summary())
    print(f"[fitted PCA-320] {out_path.name} var={basis.summary()['explained_variance_ratio_mean']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    del traces, v0_preds, pr0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return basis, out_path


@torch.no_grad()
def evaluate_primate_model(
    cfg: dict[str, Any],
    ckpt_path: Path,
    model_label: str,
    primate: str,
    refs_dir: Path,
    pca_dir: Path,
    device: torch.device,
    *,
    use_pre_refs: bool = True,
    specs: list[dict[str, Any]] = LOCKED_SPECS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Day-0 val + tüm AYAR val + tüm TEST test + tüm EK test üzerinde değerlendirir ve ortalama ateşleme oranını ölçer."""
    roles = session_roles(cfg, primate)
    ss = Sessions(cfg, primate, device)
    d0 = ss.session(roles.day0)
    state, _ = load_model_state(ckpt_path, device)
    model = V2Model(cfg, d0.D_in, d0.y.shape[1]).to(device).eval().requires_grad_(False)
    model.load_state_dict(state)
    if not model.readout.anchored.item():
        raise ValueError(f"{ckpt_path}: anchored değil")

    refs, refs_path = get_or_build_refs_primate(cfg, model, ckpt_path, refs_dir, primate, device, use_pre=use_pre_refs)
    basis, pca_path = fit_or_load_pca320_primate(cfg, model, ckpt_path, pca_dir, primate, device)
    w_anchor = model.readout.w_anchor.detach().cpu()
    b_mean = model.readout.b_anchor.detach().cpu().mean(0)
    dt = float(cfg["time"]["dt_ms"])
    delay_steps = ms_to_steps(DELAY_MS, dt)

    sess_plan = (
        [(roles.day0, "val", "DAY0")]
        + [(s, "val", "AYAR") for s in roles.tune]
        + [(s, "test", "TEST") for s in roles.test]
        + [(s, "test", "EK") for s in roles.ext]
    )

    streams = {}
    rates_g0 = []
    for sname, sp, grp in sess_plan:
        pr = ss.prep(sname)
        sl = pr.session.split(sp)
        t0 = time.perf_counter()
        res = stream_v9(
            model, pr, sl.start, sl.stop,
            [V9Cond("A"), V9Cond("G0", input="g0")],
            refs, cfg, primate, graph=(device.type == "cuda"), trace_condition=1,
        )
        g0_sec = time.perf_counter() - t0
        trace = res.readout_trace.detach().cpu()
        pred_g0 = res.pred[1].detach().cpu()
        check = torch.einsum("kdn,tkn->tkd", w_anchor, trace).mean(1) + b_mean
        torch.testing.assert_close(check, pred_g0, rtol=1e-4, atol=1e-4)
        mean_rate = float(res.rate[1].mean().item())
        rates_g0.append(mean_rate)
        streams[(sname, sp, grp)] = {
            "session": sname, "split": sp, "group": grp,
            "is_day0": grp == "DAY0",
            "eval_start": sl.start, "eval_end_exclusive": sl.stop, "bins": int(sl.stop - sl.start),
            "trace": trace, "pred_g0": pred_g0,
            "target_std": pr.y[sl].detach().cpu(), "y_real": pr.session.y[sl].detach().cpu(),
            "y_mu": pr.y_mu.detach().cpu(), "y_sd": pr.y_sd.detach().cpu(),
            "firing_rate": mean_rate, "g0_sec": g0_sec,
        }
        print(f"  [{model_label}] G0 {grp:4s} {sname}:{sp} bins={sl.stop-sl.start} rate={mean_rate:.4f} ({g0_sec:.1f}s)", flush=True)

    zetas = {}
    proj_us = {}
    for k, st in streams.items():
        t0 = time.perf_counter()
        zetas[k] = basis.project(st["trace"])
        proj_us[k] = (time.perf_counter() - t0) * 1e6 / max(1, st["bins"])

    rows = []
    ckpt_sha = file_info(ckpt_path)["sha256"]
    for spec in specs:
        cname = spec["name"]
        for k, st in streams.items():
            pred_std, meta = run_condition_on_stream(
                spec, st, zetas[k], w_anchor, b_mean, basis.day0_err_q95, delay_steps,
            )
            pred_real = pred_std * st["y_sd"] + st["y_mu"]
            rx, ry = r2_columns(pred_real, st["y_real"])
            r2_avg = 0.5 * (rx + ry)
            r2_nb = r2_neurobench(pred_real, st["y_real"])
            if abs(r2_avg - r2_nb) > 1e-4:
                raise RuntimeError(f"R2 uyuşmazlığı: {r2_avg} vs {r2_nb}")
            extra_p = proj_us[k] if spec["kind"] in ("pca_nlms", "pca_kalman") else 0.0
            rows.append({
                "model": model_label, "primate": primate, "mode": model.backbone.mode,
                "backbone_n": int(model.backbone.N), "group": st["group"],
                "session": st["session"], "split": st["split"], "is_day0": st["is_day0"],
                "scrambled": st["session"] in SCRAMBLED_SESSIONS,
                "condition": cname, "family": spec["family"], "bins": st["bins"],
                "online_params": meta["online_params"],
                "r2_x": float(rx), "r2_y": float(ry), "r2": float(r2_avg),
                "firing_rate": st["firing_rate"],
                "total_adapt_us_per_step": float(meta["adapt_us_per_step"] + extra_p),
                "clipped_fraction": float(meta["clipped_fraction"]),
                "checkpoint_sha256": ckpt_sha,
            })

    mean_firing_rate = sum(rates_g0) / max(1, len(rates_g0))
    ops = {
        c: estimate_step_ops(model, mean_firing_rate, adapt_condition=c, pca_k_per_head=K_PER_HEAD).to_dict()
        for c in ("g0", "full_nlms", "pca_nlms", "pca_kf")
    }
    agg = {
        "DAY0": summarize_by_condition(rows, filter_fn=lambda r: r["group"] == "DAY0"),
        "AYAR": summarize_by_condition(rows, filter_fn=lambda r: r["group"] == "AYAR"),
        "TEST": summarize_by_condition(rows, filter_fn=lambda r: r["group"] == "TEST"),
        "EK": summarize_by_condition(rows, filter_fn=lambda r: r["group"] == "EK"),
        "TEST_EK_ALL": summarize_by_condition(rows, filter_fn=lambda r: r["group"] in ("TEST", "EK")),
        "TEST_EK_CLEAN": summarize_by_condition(rows, filter_fn=lambda r: r["group"] in ("TEST", "EK") and not r["scrambled"]),
    }
    summary = {
        "model_label": model_label, "primate": primate, "backbone_mode": model.backbone.mode,
        "backbone_n": int(model.backbone.N), "total_params": int(sum(p.numel() for p in model.parameters())),
        "mean_firing_rate": mean_firing_rate, "use_pre_refs": use_pre_refs,
        "checkpoint": file_info(ckpt_path), "refs": file_info(refs_path), "pca": file_info(pca_path),
        "pca_summary": basis.summary(), "ops_energy": ops, "aggregate": agg,
    }
    print(f"=== [{model_label}] Summary (firing_rate={mean_firing_rate:.4f}) ===", flush=True)
    for cname in [s["name"] for s in specs]:
        d0v = agg["DAY0"][cname]["r2"]
        ayv = agg["AYAR"][cname]["r2"]
        clv = agg["TEST_EK_CLEAN"][cname]["r2"]
        alv = agg["TEST_EK_ALL"][cname]["r2"]
        print(f"  {cname:22s}: Day0={d0v:.4f} AYAR={ayv:.4f} CleanTE={clv:.4f} AllTE={alv:.4f}", flush=True)
    del model, streams, zetas
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, summary


def cmd_exp3_day0_only(base_cfg: dict[str, Any], out_dir: Path, device: torch.device, *, seed: int) -> None:
    """Deney 3: Indy Yalnız Day-0 (ÖN günleri olmadan) 500N Seçenek-B ablasyonu."""
    cfg = make_cfg(base_cfg, n=500, mode="plif", option_b=True)
    check_roles(cfg)
    exp_dir = out_dir / "exp3_indy_day0_only"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    roles = session_roles(cfg, "indy")
    ensure_caches(cfg, [roles.day0])
    day0 = load_v2_session(cfg, roles.day0)
    prep_d0 = prepare_session(cfg, day0, device)

    # Yalnız Day-0 üzerinde tek aşamalı eğitim (150 epoch, patience 20) + çapa kaydı
    final_path = exp_dir / "day0_only_n500_augB.pt"
    if not final_path.is_file():
        res = train_resumable_phase(
            "day0_only_raw", cfg, prep_d0, int(cfg["train"]["epochs"]), exp_dir, device,
            input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed, mode="full",
        )
        m = V2Model(cfg, day0.D_in, day0.y.shape[1])
        m.load_state_dict(res["model"])
        m.readout.save_anchor()
        anchored = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        tmp = final_path.with_suffix(".tmp")
        torch.save({"model": anchored, "report": {**res["report"], "phase": "day0_only_n500_augB"}}, tmp)
        tmp.replace(final_path)
        print(f"[saved anchored] {final_path}", flush=True)

    rows, summ = evaluate_primate_model(
        cfg, final_path, "indy_500n_day0only_augB", "indy",
        exp_dir / "refs", exp_dir / "pca", device, use_pre_refs=False,
    )
    write_csv(exp_dir / "results.csv", rows)
    write_json(exp_dir / "summary.json", summ)


def cmd_exp2_tau_gru(base_cfg: dict[str, Any], out_dir: Path, device: torch.device, *, seed: int) -> None:
    """Deney 2: Indy eşdeğer parametreli (~304k) ANN tau_gru (N=272) vs PLIF SNN (N=500) + SOP/Enerji."""
    cfg_gru = make_cfg(base_cfg, n=TAU_GRU_MATCHED_N, mode="tau_gru", option_b=True)
    check_roles(cfg_gru)
    exp_dir = out_dir / "exp2_indy_tau_gru_vs_plif"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config_tau_gru.yaml").write_text(yaml.safe_dump(cfg_gru, sort_keys=False), encoding="utf-8")

    roles = session_roles(cfg_gru, "indy")
    ensure_caches(cfg_gru, [*roles.pre, roles.day0])
    day0 = load_v2_session(cfg_gru, roles.day0)
    prep_d0 = prepare_session(cfg_gru, day0, device)
    md = cfg_gru["multiday"]

    common_path = exp_dir / "common_pretrain_taugru272_augB.pt"
    if common_path.is_file():
        common = torch.load(common_path, map_location="cpu", weights_only=False)
    else:
        past = [prepare_session(cfg_gru, load_v2_session(cfg_gru, n), device, stats_from=day0) for n in roles.pre]
        common = train_resumable_phase(
            "common_pretrain_taugru272_augB", cfg_gru, [*past, prep_d0], int(md["epochs"]), exp_dir, device,
            input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed, mode="full",
        )
        del past
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    train_resumable_phase(
        "branch_readout_taugru272_augB", cfg_gru, prep_d0, int(md["finetune_epochs"]), exp_dir, device,
        input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed,
        starting_state=common["model"], mode="readout", lr_override=float(md["finetune_lr"]),
    )
    gru_ckpt = exp_dir / "branch_readout_taugru272_augB.pt"
    rows_gru, sum_gru = evaluate_primate_model(
        cfg_gru, gru_ckpt, "indy_taugru272_augB", "indy",
        exp_dir / "refs", exp_dir / "pca", device, use_pre_refs=True,
    )

    # PLIF 500N AugB için gerçek ateşleme oranı + SOP/Enerji ölçümü (mevcut checkpoint)
    cfg_plif = make_cfg(base_cfg, n=500, mode="plif", option_b=True)
    rows_plif, sum_plif = evaluate_primate_model(
        cfg_plif, INDY_AUGB_CKPT, "indy_plif500_augB", "indy",
        INDY_AUGB_REFS_DIR, Path("runs/v9_kalman_augB_20261215/pca320"), device, use_pre_refs=True,
    )

    energy_cmp = {}
    for c in ("g0", "full_nlms", "pca_nlms", "pca_kf"):
        ep, eg = sum_plif["ops_energy"][c], sum_gru["ops_energy"][c]
        energy_cmp[c] = {
            "plif_forward_energy_nj": ep["forward_energy_nj"],
            "tau_gru_forward_energy_nj": eg["forward_energy_nj"],
            "forward_energy_ratio_gru_over_plif": eg["forward_energy_nj"] / max(1e-12, ep["forward_energy_nj"]),
            "plif_recurrent_energy_nj": ep["recurrent_energy_nj"],
            "tau_gru_recurrent_energy_nj": eg["recurrent_energy_nj"],
            "recurrent_energy_ratio_gru_over_plif": eg["recurrent_energy_nj"] / max(1e-12, ep["recurrent_energy_nj"]),
            "plif_total_energy_nj": ep["total_energy_nj"],
            "tau_gru_total_energy_nj": eg["total_energy_nj"],
            "total_energy_ratio_gru_over_plif": eg["total_energy_nj"] / max(1e-12, ep["total_energy_nj"]),
        }

    write_csv(exp_dir / "results.csv", rows_gru + rows_plif)
    write_json(exp_dir / "summary.json", {
        "git_hash": git_hash(), "tau_gru": sum_gru, "plif": sum_plif, "energy_comparison": energy_cmp,
    })
    print(f"[exp2 DONE] Forward energy ratio (GRU / PLIF) = {energy_cmp['g0']['forward_energy_ratio_gru_over_plif']:.2f}x, "
          f"Recurrent energy ratio = {energy_cmp['g0']['recurrent_energy_ratio_gru_over_plif']:.1f}x", flush=True)


def cmd_exp1_loco(base_cfg: dict[str, Any], out_dir: Path, device: torch.device, *, seed: int) -> None:
    """Deney 1 (İlk Teyit): Loco (C=192) 500N base vs Seçenek-B doğrulaması (seed=100)."""
    exp_dir = out_dir / "exp1_loco_500n"
    exp_dir.mkdir(parents=True, exist_ok=True)
    roles = session_roles(base_cfg, "loco")
    ensure_caches(base_cfg, [*roles.pre, roles.day0, *roles.tune, *roles.test, *roles.ext])

    all_rows = []
    summaries = {}
    for arm, opt_b in (("loco_500n_base", False), ("loco_500n_augB", True)):
        cfg = make_cfg(base_cfg, n=500, mode="plif", option_b=opt_b)
        arm_dir = exp_dir / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        day0 = load_v2_session(cfg, roles.day0)
        prep_d0 = prepare_session(cfg, day0, device)
        md = cfg["multiday"]

        common_path = arm_dir / f"common_pretrain_{arm}.pt"
        if common_path.is_file():
            common = torch.load(common_path, map_location="cpu", weights_only=False)
        else:
            past = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0) for n in roles.pre]
            common = train_resumable_phase(
                f"common_pretrain_{arm}", cfg, [*past, prep_d0], int(md["epochs"]), arm_dir, device,
                input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed, mode="full",
            )
            del past
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        train_resumable_phase(
            f"branch_readout_{arm}", cfg, prep_d0, int(md["finetune_epochs"]), arm_dir, device,
            input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed,
            starting_state=common["model"], mode="readout", lr_override=float(md["finetune_lr"]),
        )
        ckpt = arm_dir / f"branch_readout_{arm}.pt"
        rows, summ = evaluate_primate_model(
            cfg, ckpt, arm, "loco", exp_dir / "refs", exp_dir / "pca", device, use_pre_refs=True,
        )
        all_rows.extend(rows)
        summaries[arm] = summ

    write_csv(exp_dir / "results.csv", all_rows)
    write_json(exp_dir / "summary.json", {"git_hash": git_hash(), "arms": summaries})
    print("[exp1_loco DONE]", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("exp3_day0_only", "exp2_tau_gru", "exp1_loco", "all"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(args.config)
    device = resolve_device(args.device)

    if args.stage in ("exp3_day0_only", "all"):
        cmd_exp3_day0_only(cfg, args.out_dir, device, seed=args.seed)
    if args.stage in ("exp2_tau_gru", "all"):
        cmd_exp2_tau_gru(cfg, args.out_dir, device, seed=args.seed)
    if args.stage in ("exp1_loco", "all"):
        cmd_exp1_loco(cfg, args.out_dir, device, seed=args.seed)


if __name__ == "__main__":
    main()
