"""Spike Day-0 ince ayar, 32 bileşenli PCA-NLMS ve 500 nöron küçültme deney hattı.

Tüm aşamalar mevcut V2Model / train_model / stream_v9 / v9_nlms akışını yeniden kullanır:
  pilot_pca     Arşivdeki 1.000 nöronlu V9 checkpoint'inde 32 bileşenli PCA-NLMS pilotu
  train_stage1  1.000 nöronda ortak ÖN + Day-0 ön eğitim ve 3 ince ayar kolu (none / readout / full)
  eval_stage1   Aşama 1 kollarını Day-0 val + AYAR oturumlarında G0 ile kıyasla
  eval_stage2   Seçilen 1.000 nöronlu kolda Day-0 PCA (32) + G0 / tam NLMS / PCA-NLMS kıyasla
  train_stage3  500 nöronlu (250 hızlı + 250 yavaş) modeli Aşama 1 kararıyla eğit + V9Refs üret
  eval_stage3   500 vs 1.000 nöron kıyaslaması (G0 ve tam NLMS) + donanım/bellek/süre ölçümü
  eval_stage4   500 + PCA (kendi Day-0 izlerinden) ve isteğe bağlı genişletilmiş AYAR kontrolü
  eval_final    Kilitli nihai yöntemle TEST ve EK doğrulaması (yalnız en sonda)
"""

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_axis_reinforce import BASELINE_NLMS_EPS, BASELINE_NLMS_RATE, file_info, v9_nlms  # noqa: E402
from experiments.v9_common import Sessions  # noqa: E402
from src.data.primate import _cache_path  # noqa: E402
from src.utils.config import load_config, resolve_device  # noqa: E402
from src.utils.seeding import set_seed  # noqa: E402
from src.v2.data import check_roles, load_v2_session, ms_to_steps, session_roles  # noqa: E402
from src.v2.metrics import r2_columns, r2_neurobench  # noqa: E402
from src.v2.model import V2Model  # noqa: E402
from src.v2.online_v9 import stream_v9  # noqa: E402
from src.v2.pca_nlms import PCABasis, fit_joint_pca, stream_pca_nlms  # noqa: E402
from src.v2.readout_v9 import frozen_traces, nlms_update  # noqa: E402
from src.v2.refs_v9 import build_refs, jsonable  # noqa: E402
from src.v2.stream_spec_v9 import V9Cond, V9Refs  # noqa: E402
from src.v2.train import prepare_session, set_finetune_mode, train_model  # noqa: E402
from src.v2.wm import WMParams  # noqa: E402

SEED = 100
PRIMATE = "indy"
DEFAULT_CONFIG = Path("runs/colab_v9/runs_v9/v9_indy/config.yaml")
DEFAULT_ARCHIVED_CKPT = Path("runs/colab_v9/runs_v9/v9_indy/multiday_indy_seed100.pt")
DEFAULT_ARCHIVED_REFS = Path("runs/colab_v9/v9_refs/refs_indy_v9aug_seed100.pt")
DEFAULT_WM_PATH = Path("runs/colab_v9/v9_refs/wm_indy.pt")
CORE_AYAR_SESSIONS = ("indy_20160624_03", "indy_20160927_04")
DELAY_MS = 500
PCA_COMPONENTS = 32
PCA_TRACE_EVERY = 16
LOSS_TOL = 0.02


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    for row in rows[1:]:
        for k in row:
            if k not in fieldnames:
                fieldnames.append(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def load_model_state(path: Path, device: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    raw = torch.load(path, map_location=device, weights_only=False)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        return raw["model"], dict(raw.get("report", {}))
    return raw, {}


def make_cfg_for_n(base_cfg: dict[str, Any], n_neurons: int) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg["backbone"]["N"] = int(n_neurons)
    return cfg


def ensure_caches(cfg: dict[str, Any], names: list[str]) -> None:
    missing = [str(p) for n in names if not (p := _cache_path(cfg["data"], n)).is_file()]
    if missing:
        raise FileNotFoundError("Eksik yerel önbellekler: " + ", ".join(missing))


def save_anchored_branch(
    out_path: Path,
    cfg: dict[str, Any],
    state: dict[str, torch.Tensor],
    report: dict[str, Any],
    input_dim: int = 96,
    out_dim: int = 2,
) -> dict[str, Any]:
    """İnce ayarsız kol dahil tüm kollarda Day-0 başlangıç okuma ağırlıklarını çapa olarak kaydeder."""
    model = V2Model(cfg, input_dim, out_dim)
    model.load_state_dict(state)
    model.readout.save_anchor()
    anchored_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {"model": anchored_state, "report": report}
    tmp = out_path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return payload


def train_resumable_phase(
    name: str,
    cfg: dict[str, Any],
    prepared: Any,
    epochs: int,
    out_dir: Path,
    device: torch.device,
    *,
    input_dim: int,
    out_dim: int,
    seed: int = SEED,
    starting_state: dict[str, torch.Tensor] | None = None,
    mode: str = "full",
    lr_override: float | None = None,
) -> dict[str, Any]:
    final_path = out_dir / f"{name}.pt"
    if final_path.is_file():
        print(f"[reusing] {final_path}", flush=True)
        return torch.load(final_path, map_location="cpu", weights_only=False)

    resume_path = out_dir / f"{name}_resume.pt"
    set_seed(seed)
    model = V2Model(cfg, input_dim, out_dim).to(device)
    if starting_state is not None:
        model.load_state_dict(starting_state)
        set_finetune_mode(model, mode)

    phase_cfg = copy.deepcopy(cfg)
    phase_cfg["train"]["epochs"] = int(epochs)
    if lr_override is not None:
        phase_cfg["train"]["lr"] = float(lr_override)

    resuming = resume_path.is_file()
    print(f"[{'resume' if resuming else 'start'}] {name} N={cfg['backbone']['N']} mode={mode} epochs={epochs} device={device}", flush=True)

    log_path = out_dir / "training.jsonl"

    def log(row: dict[str, float]) -> None:
        rec = {"phase": name, "backbone_n": int(cfg["backbone"]["N"]), **row}
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if "val_r2" in row:
            print(f"  {name} ep={int(row['epoch']) + 1}/{epochs} loss={row['loss']:.5f} val_r2={row['val_r2']:.6f} ({row['train_sec']:.1f}s)", flush=True)
        elif (int(row["epoch"]) + 1) % 5 == 0 or int(row["epoch"]) == 0:
            print(f"  {name} ep={int(row['epoch']) + 1}/{epochs} loss={row['loss']:.5f} ({row['train_sec']:.1f}s)", flush=True)

    started = time.perf_counter()
    res = train_model(model, prepared, phase_cfg, seed, r2_neurobench, log=log, resume_path=resume_path)
    if starting_state is not None:
        model.readout.save_anchor()
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if starting_state is not None and mode == "readout":
        changed = [k for k, v in state.items() if k.startswith("backbone.") and not torch.equal(v, starting_state[k].cpu())]
        if changed:
            raise RuntimeError(f"Donuk omurga tensörleri değişti: {changed}")
        if torch.equal(state["readout.weight"], starting_state["readout.weight"].cpu()):
            raise RuntimeError("Readout ince ayarında okuma ağırlıkları değişmedi")
    if starting_state is not None and mode == "full":
        changed = [k for k, v in state.items() if k.startswith("backbone.") and not torch.equal(v, starting_state[k].cpu())]
        if not changed:
            raise RuntimeError("Tam ince ayarda omurga tensörleri hiç değişmedi")

    report = {
        "phase": name,
        "backbone_n": int(cfg["backbone"]["N"]),
        "n_fast": int(cfg["backbone"]["N"]) // 2,
        "n_slow": int(cfg["backbone"]["N"]) // 2,
        "mode": mode,
        "seed": seed,
        "best_epoch": int(res.best_epoch + 1),
        "epochs_run": int(res.epochs_run),
        "best_val_r2": float(res.best_val),
        "sec_per_epoch": float(res.sec_per_epoch),
        "wall_seconds": float(time.perf_counter() - started),
        "git_hash": git_hash(),
    }
    tmp = final_path.with_suffix(".tmp")
    torch.save({"model": state, "report": report}, tmp)
    tmp.replace(final_path)
    print(f"[saved] {final_path} best_val_r2={report['best_val_r2']:.6f} @ ep {report['best_epoch']}/{report['epochs_run']}", flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"model": state, "report": report}


def cmd_train_stage1(cfg: dict[str, Any], out_dir: Path, device: torch.device, *, seed: int, smoke_epochs: int | None) -> None:
    """Aşama 1: 1.000 nöron ortak ön eğitim + 3 ayrı ince ayar kolu (none / readout / full)."""
    check_roles(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    roles = session_roles(cfg, PRIMATE)
    ensure_caches(cfg, [*roles.pre, roles.day0])

    day0 = load_v2_session(cfg, roles.day0)
    prepared_day0 = prepare_session(cfg, day0, device)
    md = cfg["multiday"]

    common_epochs = smoke_epochs or int(md["epochs"])
    ft_epochs = smoke_epochs or int(md["finetune_epochs"])
    ft_lr = float(md["finetune_lr"])

    common_path = out_dir / "common_pretrain.pt"
    if common_path.is_file():
        print(f"[reusing] {common_path}", flush=True)
        common = torch.load(common_path, map_location="cpu", weights_only=False)
    else:
        past = [prepare_session(cfg, load_v2_session(cfg, n), device, stats_from=day0) for n in roles.pre]
        common = train_resumable_phase(
            "common_pretrain", cfg, [*past, prepared_day0], common_epochs, out_dir, device,
            input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed, mode="full",
        )
        del past
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Kol 1: İnce ayarsız (ortak ön eğitim başlıkları Day-0 başlangıç ağırlığı / çapa olarak kaydedilir)
    none_path = out_dir / "branch_none.pt"
    if not none_path.is_file():
        none_report = {**common["report"], "phase": "branch_none", "mode": "none", "finetune_epochs": 0}
        none_payload = save_anchored_branch(none_path, cfg, common["model"], none_report, day0.D_in, day0.y.shape[1])
        # Doğrulama: omurga ve okuma ağırlıkları common_pretrain ile birebir aynı
        for k, v in common["model"].items():
            if k.startswith("backbone.") or k in ("readout.weight", "readout.bias"):
                assert torch.equal(none_payload["model"][k], v), f"branch_none tensörü sapmış: {k}"
        assert bool(none_payload["model"]["readout.anchored"].item())
        print(f"[saved] {none_path} (anchored unfinetuned copy verified)", flush=True)
    else:
        none_payload = torch.load(none_path, map_location="cpu", weights_only=False)

    # Kol 2: Omurga donuk, 5 çıkış başlığı Day-0'a uyarlanır
    readout_payload = train_resumable_phase(
        "branch_readout", cfg, prepared_day0, ft_epochs, out_dir, device,
        input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed,
        starting_state=common["model"], mode="readout", lr_override=ft_lr,
    )

    # Kol 3: Mevcut yöntemle tüm ağ Day-0'a ince ayarlanır
    full_payload = train_resumable_phase(
        "branch_full", cfg, prepared_day0, ft_epochs, out_dir, device,
        input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed,
        starting_state=common["model"], mode="full", lr_override=ft_lr,
    )

    # Omurga özdeşlik denetimi
    bb_keys = [k for k in common["model"] if k.startswith("backbone.")]
    none_same = sum(torch.equal(common["model"][k], none_payload["model"][k]) for k in bb_keys)
    ro_same = sum(torch.equal(common["model"][k], readout_payload["model"][k]) for k in bb_keys)
    full_changed = sum(not torch.equal(common["model"][k], full_payload["model"][k]) for k in bb_keys)
    assert none_same == len(bb_keys) and ro_same == len(bb_keys) and full_changed > 0

    summary = {
        "stage": "train_stage1",
        "backbone_n": int(cfg["backbone"]["N"]),
        "seed": seed,
        "git_hash": git_hash(),
        "day0": roles.day0,
        "pre_sessions": list(roles.pre),
        "smoke_epochs": smoke_epochs,
        "backbone_tensor_count": len(bb_keys),
        "branch_none_backbone_exact_match": none_same,
        "branch_readout_backbone_exact_match": ro_same,
        "branch_full_backbone_tensors_changed": full_changed,
        "checkpoints": {
            "common_pretrain": file_info(common_path),
            "branch_none": file_info(none_path),
            "branch_readout": file_info(out_dir / "branch_readout.pt"),
            "branch_full": file_info(out_dir / "branch_full.pt"),
        },
        "reports": {
            "common_pretrain": common["report"],
            "branch_none": none_payload["report"],
            "branch_readout": readout_payload["report"],
            "branch_full": full_payload["report"],
        },
    }
    write_json(out_dir / "stage1_training_summary.json", summary)
    print(f"[done] stage1 training summary -> {out_dir / 'stage1_training_summary.json'}", flush=True)


@torch.no_grad()
def get_or_build_refs(
    cfg: dict[str, Any],
    model: V2Model,
    ckpt_path: Path,
    refs_dir: Path,
    device: torch.device,
    *,
    wm_path: Path = DEFAULT_WM_PATH,
    archived_refs: Path | None = None,
) -> tuple[V9Refs, Path]:
    """Checkpoint kimliği ve omurga boyutuyla eşleştirilmiş V9Refs üretir veya yükler."""
    if archived_refs is not None and archived_refs.is_file():
        refs = V9Refs.load(archived_refs, device)
        if refs.rate0.shape[0] == model.backbone.N:
            return refs, archived_refs

    ckpt_sha = file_info(ckpt_path)["sha256"]
    n = int(model.backbone.N)
    refs_dir.mkdir(parents=True, exist_ok=True)
    out_path = refs_dir / f"refs_{PRIMATE}_n{n}_{ckpt_sha[:12]}.pt"
    if out_path.is_file():
        refs = V9Refs.load(out_path, device)
        if refs.meta.get("checkpoint_sha256") == ckpt_sha and refs.rate0.shape[0] == n:
            return refs, out_path

    print(f"[build_refs] N={n} ckpt={ckpt_path.name} ({ckpt_sha[:12]}) ...", flush=True)
    refs_cfg = copy.deepcopy(cfg)
    refs_cfg["v9"]["readout"]["n_drift"] = 0
    ss = Sessions(refs_cfg, PRIMATE, device)
    pr0 = ss.prep(ss.roles.day0)
    pres = [ss.prep(name) for name in ss.roles.pre]
    wm = WMParams.from_state(torch.load(wm_path, map_location="cpu", weights_only=False)) if wm_path.is_file() else None
    refs = build_refs(model, refs_cfg, PRIMATE, pr0, pres, wm=wm, monitor_pass=False)
    refs.meta["checkpoint_path"] = str(ckpt_path.resolve())
    refs.meta["checkpoint_sha256"] = ckpt_sha
    refs.meta["backbone_n"] = n
    refs.save(out_path)
    write_json(out_path.with_suffix(".json"), jsonable(refs))
    del pr0, pres
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return refs, out_path


@torch.no_grad()
def fit_or_load_day0_pca(
    cfg: dict[str, Any],
    model: V2Model,
    ckpt_path: Path,
    pca_dir: Path,
    device: torch.device,
    *,
    n_components: int = PCA_COMPONENTS,
    every: int = PCA_TRACE_EVERY,
) -> tuple[PCABasis, Path]:
    """Yalnız Day-0 eğitim diliminden (KV6) 5 başlık birleşik ortak PCA tabanı çıkarır."""
    ckpt_sha = file_info(ckpt_path)["sha256"]
    n = int(model.backbone.N)
    pca_dir.mkdir(parents=True, exist_ok=True)
    out_path = pca_dir / f"pca_k{n_components}_n{n}_{ckpt_sha[:12]}.pt"
    if out_path.is_file():
        basis = PCABasis.load(out_path, device="cpu")
        if (basis.meta.get("checkpoint_sha256") == ckpt_sha
                and basis.neurons == n and basis.n_components == n_components):
            print(f"[reusing PCA] {out_path} var_exp={basis.cumulative_explained_variance_ratio:.4f}", flush=True)
            return basis, out_path

    ss = Sessions(cfg, PRIMATE, device)
    pr0 = ss.prep(ss.roles.day0)
    tr = pr0.session.split("train")
    burn = ms_to_steps(float(cfg["v9"]["burnin_ms"]), float(cfg["time"]["dt_ms"]))
    t0 = time.perf_counter()
    traces, _, idx = frozen_traces(model, pr0.x, tr.start, tr.stop, n_streams=16, burnin=burn, every=every)
    # Sızıntı kontrolü: tüm indeksler kesinlikle Day-0 train dilimi içinde
    if int(idx.min().item()) < tr.start or int(idx.max().item()) >= tr.stop:
        raise RuntimeError(f"PCA veri sızıntısı: indeks [{int(idx.min())}, {int(idx.max())}], train [{tr.start}, {tr.stop})")
    meta = {
        "method": f"joint_{model.readout.K}head_day0_train_pca_k{n_components}",
        "day0": ss.roles.day0,
        "fit_split": "train",
        "fit_start": tr.start,
        "fit_end_exclusive": tr.stop,
        "trace_every": every,
        "n_samples": int(traces.shape[0]),
        "backbone_n": n,
        "checkpoint_path": str(ckpt_path.resolve()),
        "checkpoint_sha256": ckpt_sha,
    }
    basis = fit_joint_pca(traces, n_components=n_components, meta=meta)
    basis.save(out_path)
    write_json(out_path.with_suffix(".json"), basis.summary())
    elapsed = time.perf_counter() - t0
    print(
        f"[fitted PCA] {out_path.name} shape={tuple(basis.components.shape)} samples={basis.n_samples} "
        f"explained_var={basis.cumulative_explained_variance_ratio:.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    del traces, pr0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return basis, out_path


@torch.no_grad()
def evaluate_checkpoint(
    cfg: dict[str, Any],
    ckpt_path: Path,
    refs_path: Path | None,
    sessions_list: list[tuple[str, str]],  # [(session_name, split_name)]
    conditions: tuple[str, ...],
    device: torch.device,
    *,
    label: str,
    finetune_mode: str,
    refs_dir: Path,
    pca_basis: PCABasis | None = None,
    pca_path: Path | None = None,
    wm_path: Path = DEFAULT_WM_PATH,
    delay_ms: int = DELAY_MS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verilen checkpoint için aynı G0 giriş akışı ve aynı örneklerde tüm koşulları puanlar."""
    state, _ = load_model_state(ckpt_path, device)
    model = V2Model(cfg, 96, 2).to(device).eval().requires_grad_(False)
    model.load_state_dict(state)
    if not model.readout.anchored.item():
        raise ValueError(f"{ckpt_path}: okuma çapası (anchored) kaydedilmemiş")

    refs, used_refs_path = get_or_build_refs(
        cfg, model, ckpt_path, refs_dir, device, wm_path=wm_path, archived_refs=refs_path,
    )
    ss = Sessions(cfg, PRIMATE, device)
    if refs.meta.get("day0") != ss.roles.day0:
        raise ValueError(f"Refs Day-0 uyuşmazlığı: {refs.meta.get('day0')} != {ss.roles.day0}")

    dt = float(cfg["time"]["dt_ms"])
    delay_steps = ms_to_steps(delay_ms, dt)
    w_anchor = model.readout.w_anchor.detach().cpu()                         # [K, D, N]
    b_anchor = model.readout.b_anchor.detach().cpu()                         # [K, D]
    b_mean = b_anchor.mean(0)                                                # [D]

    ckpt_info = file_info(ckpt_path)
    refs_info = file_info(used_refs_path)
    pca_info = file_info(pca_path) if pca_path is not None and pca_path.is_file() else None

    rows: list[dict[str, Any]] = []
    session_meta: dict[str, Any] = {}
    for sess_name, split_name in sessions_list:
        pr = ss.prep(sess_name)
        sl = pr.session.split(split_name)
        res = stream_v9(
            model, pr, sl.start, sl.stop,
            [V9Cond("A"), V9Cond("G0", input="g0")],
            refs, cfg, PRIMATE, graph=(device.type == "cuda"), trace_condition=1,
        )
        trace = res.readout_trace.detach().cpu()                             # [T, K, N]
        pred_a = res.pred[0].detach().cpu()                                  # [T, D]
        pred_g0 = res.pred[1].detach().cpu()                                 # [T, D]
        # Sabit G0 tahmininin okuma çapasıyla birebir eşleştiğini doğrula
        check_pred = torch.einsum("kdn,tkn->tkd", w_anchor, trace).mean(1) + b_mean
        torch.testing.assert_close(check_pred, pred_g0, rtol=1e-4, atol=1e-4)

        target_std = pr.y[sl].detach().cpu()                                 # [T, D]
        y_real = pr.session.y[sl].detach().cpu()                             # [T, D]
        y_mu = pr.y_mu.detach().cpu()
        y_sd = pr.y_sd.detach().cpu()

        cond_preds: dict[str, tuple[torch.Tensor, int]] = {}
        if "a" in conditions:
            cond_preds["a"] = (pred_a, 0)
        if "g0" in conditions:
            cond_preds["g0"] = (pred_g0, 0)
        if "full_nlms" in conditions:
            pred_nlms = v9_nlms(trace, target_std, w_anchor, b_mean, delay_steps=delay_steps, compensate=True)
            cond_preds["full_nlms"] = (pred_nlms, int(w_anchor.numel()))
        if "pca_nlms" in conditions:
            if pca_basis is None:
                raise ValueError("pca_nlms için PCABasis gerekli")
            pca_res = stream_pca_nlms(
                trace, pred_g0, target_std, pca_basis,
                delay_steps=delay_steps, rate=BASELINE_NLMS_RATE, eps=BASELINE_NLMS_EPS, compensate=True,
            )
            assert pca_res.n_params == 2 * pca_basis.n_components
            cond_preds["pca_nlms"] = (pca_res.prediction, pca_res.n_params)

        session_meta[f"{sess_name}:{split_name}"] = {
            "session": sess_name, "split": split_name,
            "eval_start": sl.start, "eval_end_exclusive": sl.stop, "bins": len(y_real),
            "g0_rate_fast": float(res.rate[1, :model.backbone.half].mean().item()),
            "g0_rate_slow": float(res.rate[1, model.backbone.half:].mean().item()),
        }

        for cond_name in conditions:
            pred_std, n_online = cond_preds[cond_name]
            pred_real = pred_std * y_sd + y_mu
            rx, ry = r2_columns(pred_real, y_real)
            r2_avg = 0.5 * (rx + ry)
            r2_nb = r2_neurobench(pred_real, y_real)
            if abs(r2_avg - r2_nb) > 1e-4:
                raise RuntimeError(f"R² çapraz kontrol uyuşmazlığı: {r2_avg} vs {r2_nb}")
            rows.append({
                "model": label,
                "backbone_n": int(model.backbone.N),
                "finetune_mode": finetune_mode,
                "session": sess_name,
                "split": split_name,
                "is_day0": sess_name == ss.roles.day0,
                "condition": cond_name,
                "bins": int(len(y_real)),
                "eval_start": int(sl.start),
                "eval_end_exclusive": int(sl.stop),
                "delay_ms": int(delay_ms),
                "delay_steps": int(delay_steps),
                "online_params": int(n_online),
                "r2_x": float(rx),
                "r2_y": float(ry),
                "r2": float(r2_avg),
                "checkpoint_sha256": ckpt_info["sha256"],
                "refs_sha256": refs_info["sha256"],
                "pca_sha256": pca_info["sha256"] if pca_info else "",
            })
        line = " ".join(f"{r['condition']}={r['r2']:.5f}(x={r['r2_x']:.4f},y={r['r2_y']:.4f})" for r in rows[-len(conditions):])
        print(f"  [{label} N={model.backbone.N}] {sess_name}:{split_name} -> {line}", flush=True)

    detail = {
        "label": label,
        "backbone_n": int(model.backbone.N),
        "n_fast": int(model.backbone.half),
        "n_slow": int(model.backbone.N - model.backbone.half),
        "finetune_mode": finetune_mode,
        "seed": SEED,
        "delay_ms": delay_ms,
        "delay_steps": delay_steps,
        "nlms_rate": BASELINE_NLMS_RATE,
        "nlms_eps": BASELINE_NLMS_EPS,
        "checkpoint": ckpt_info,
        "refs": refs_info,
        "pca": pca_info,
        "pca_summary": pca_basis.summary() if pca_basis is not None else None,
        "sessions": session_meta,
    }
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, detail


def mean_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    if n == 0:
        return {"r2_x": float("nan"), "r2_y": float("nan"), "r2": float("nan")}
    return {
        "r2_x": sum(r["r2_x"] for r in rows) / n,
        "r2_y": sum(r["r2_y"] for r in rows) / n,
        "r2": sum(r["r2"] for r in rows) / n,
    }


def axis_masking_note(dx: float, dy: float, davg: float) -> str:
    if (dx < -0.01 and dy > 0.01) or (dy < -0.01 and dx > 0.01):
        return f"DİKKAT: Eksenler zıt yönlü (ΔX={dx:+.4f}, ΔY={dy:+.4f}, ort={davg:+.4f}); bir eksendeki kayıp diğerindeki kazançla kısmen örtülüyor."
    return f"Eksenler uyumlu (ΔX={dx:+.4f}, ΔY={dy:+.4f}, ort={davg:+.4f})."


@torch.no_grad()
def benchmark_models(
    cfg_1000: dict[str, Any],
    ckpt_1000: Path,
    cfg_500: dict[str, Any],
    ckpt_500: Path,
    pca_1000: PCABasis | None,
    pca_500: PCABasis | None,
    device: torch.device,
    *,
    steps: int = 2000,
    warmup: int = 200,
) -> list[dict[str, Any]]:
    """Aynı donanımda tahmin süresi, güncelleme süresi, bellek ve güncellenen parametre sayısını ayrı ölçer."""
    results: list[dict[str, Any]] = []
    C, D = 96, 2
    delay_steps = ms_to_steps(DELAY_MS, float(cfg_1000["time"]["dt_ms"]))

    for tag, cfg, ckpt_path, pca_basis in (
        ("1000N", cfg_1000, ckpt_1000, pca_1000),
        ("500N", cfg_500, ckpt_500, pca_500),
    ):
        state, _ = load_model_state(ckpt_path, device)
        model = V2Model(cfg, C, D).to(device).eval().requires_grad_(False)
        model.load_state_dict(state)
        total_params = sum(p.numel() for p in model.parameters())
        model_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        model_buf_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
        K, N = model.readout.K, model.backbone.N
        w_anchor = model.readout.w_anchor.clone()                            # [K, D, N]
        b_mean = model.readout.b_anchor.mean(0).clone()                      # [D]

        torch.manual_seed(0)
        x_seq = torch.randn(warmup + steps, 1, C, device=device)
        y_seq = torch.randn(warmup + steps, D, device=device)

        def sync() -> None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        # 1) Sabit G0 (yalnız tahmin: omurga + okuma)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.reset_state(1)
        for t in range(warmup):
            s = model.backbone.step(x_seq[t])
            model.readout.step(s)
        sync()
        t0 = time.perf_counter()
        traces_buf = torch.empty((steps, K, N), device=device)
        preds_buf = torch.empty((steps, D), device=device)
        for t in range(steps):
            s = model.backbone.step(x_seq[warmup + t])
            v, _ = model.readout.step(s)
            traces_buf[t] = model.readout.traces[:, 0]
            preds_buf[t] = v[0]
        sync()
        pred_sec = time.perf_counter() - t0
        peak_vram_pred = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        pred_us = pred_sec * 1e6 / steps

        results.append({
            "model": tag, "backbone_n": N, "condition": "g0", "device": str(device),
            "total_model_params": total_params,
            "online_updated_params": 0,
            "model_bytes": model_param_bytes + model_buf_bytes,
            "online_state_bytes": 0,
            "pca_basis_bytes": 0,
            "peak_cuda_bytes": peak_vram_pred,
            "predict_us_per_step": pred_us,
            "update_us_per_step": 0.0,
            "total_us_per_step": pred_us,
            "steps_benchmarked": steps,
        })

        # 2) Tam NLMS güncelleme süresi (tahminden ayrı!)
        W = w_anchor[None].clone()                                           # [1, K, D, N]
        W0 = w_anchor[None]
        rate_t = torch.full((1,), BASELINE_NLMS_RATE, device=device)
        on_t = torch.ones(1, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        # Isınma
        for t in range(min(warmup, steps)):
            r_old = traces_buf[t]
            ref = torch.einsum("kdn,kn->kd", W[0], r_old).mean(0) + b_mean
            W = nlms_update(W, W0, (y_seq[t] - ref)[None], r_old[None], rate_t, 0.0, BASELINE_NLMS_EPS, on_t)
        sync()
        W = w_anchor[None].clone()
        t0 = time.perf_counter()
        n_upd = steps - delay_steps
        for t in range(delay_steps, steps):
            old = t - delay_steps
            r_old = traces_buf[old]
            ref = torch.einsum("kdn,kn->kd", W[0], r_old).mean(0) + b_mean
            W = nlms_update(W, W0, (y_seq[old] - ref)[None], r_old[None], rate_t, 0.0, BASELINE_NLMS_EPS, on_t)
        sync()
        nlms_upd_us = (time.perf_counter() - t0) * 1e6 / n_upd
        peak_vram_nlms = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        results.append({
            "model": tag, "backbone_n": N, "condition": "full_nlms", "device": str(device),
            "total_model_params": total_params,
            "online_updated_params": int(w_anchor.numel()),
            "model_bytes": model_param_bytes + model_buf_bytes,
            "online_state_bytes": int(W.numel() * W.element_size()),
            "pca_basis_bytes": 0,
            "peak_cuda_bytes": max(peak_vram_pred, peak_vram_nlms),
            "predict_us_per_step": pred_us,
            "update_us_per_step": nlms_upd_us,
            "total_us_per_step": pred_us + nlms_upd_us,
            "steps_benchmarked": n_upd,
        })

        # 3) PCA-NLMS (ek izdüşüm + 2×32 tahmin eki ve ayrı 2×32 güncelleme süresi)
        if pca_basis is not None:
            b_dev = pca_basis.to(device)
            Wp = torch.zeros((D, b_dev.n_components), device=device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            # Ek tahmin maliyeti: anlık izdüşüm + Wp @ z
            for t in range(min(warmup, steps)):
                zt = (traces_buf[t].reshape(-1) - b_dev.mean) @ b_dev.components
                _ = preds_buf[t] + Wp @ zt
            sync()
            t0 = time.perf_counter()
            z_buf = torch.empty((steps, b_dev.n_components), device=device)
            for t in range(steps):
                zt = (traces_buf[t].reshape(-1) - b_dev.mean) @ b_dev.components
                z_buf[t] = zt
                _ = preds_buf[t] + Wp @ zt
            sync()
            pca_proj_us = (time.perf_counter() - t0) * 1e6 / steps

            # Ayrı güncelleme maliyeti: 2×32 gecikme telafili NLMS
            for t in range(min(warmup, steps)):
                z_old = z_buf[t]
                ref = preds_buf[t] + Wp @ z_old
                err = y_seq[t] - ref
                Wp = Wp + (BASELINE_NLMS_RATE / (torch.dot(z_old, z_old) + BASELINE_NLMS_EPS)) * torch.outer(err, z_old)
            sync()
            Wp.zero_()
            t0 = time.perf_counter()
            for t in range(delay_steps, steps):
                old = t - delay_steps
                z_old = z_buf[old]
                ref = preds_buf[old] + Wp @ z_old
                err = y_seq[old] - ref
                Wp = Wp + (BASELINE_NLMS_RATE / (torch.dot(z_old, z_old) + BASELINE_NLMS_EPS)) * torch.outer(err, z_old)
            sync()
            pca_upd_us = (time.perf_counter() - t0) * 1e6 / n_upd
            peak_vram_pca = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
            basis_bytes = int(b_dev.mean.numel() * b_dev.mean.element_size() + b_dev.components.numel() * b_dev.components.element_size())
            results.append({
                "model": tag, "backbone_n": N, "condition": "pca_nlms", "device": str(device),
                "total_model_params": total_params,
                "online_updated_params": int(Wp.numel()),
                "model_bytes": model_param_bytes + model_buf_bytes,
                "online_state_bytes": int(Wp.numel() * Wp.element_size()),
                "pca_basis_bytes": basis_bytes,
                "peak_cuda_bytes": max(peak_vram_pred, peak_vram_pca),
                "predict_us_per_step": pred_us + pca_proj_us,
                "update_us_per_step": pca_upd_us,
                "total_us_per_step": pred_us + pca_proj_us + pca_upd_us,
                "steps_benchmarked": n_upd,
            })

        del model, traces_buf, preds_buf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def add_paired_diffs(
    rows: list[dict[str, Any]],
    ref_lookup: dict[tuple[str, str], dict[str, Any]],
    ref_name: str,
) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        key = (r["session"], r["split"])
        ref = ref_lookup[key]
        if r["eval_start"] != ref["eval_start"] or r["eval_end_exclusive"] != ref["eval_end_exclusive"]:
            raise ValueError(f"Eşleştirilmiş örnek aralığı uyuşmuyor: {r['session']}")
        out.append({
            **r,
            "ref_name": ref_name,
            "delta_r2_x": r["r2_x"] - ref["r2_x"],
            "delta_r2_y": r["r2_y"] - ref["r2_y"],
            "delta_r2": r["r2"] - ref["r2"],
        })
    return out


def cmd_pilot_pca(cfg: dict[str, Any], out_dir: Path, device: torch.device, ckpt: Path, refs: Path) -> None:
    """Arşivdeki 1.000 nöronlu V9 checkpoint'inde 32 bileşenli PCA-NLMS pilotu."""
    out_dir.mkdir(parents=True, exist_ok=True)
    roles = session_roles(cfg, PRIMATE)
    sessions_list = [(roles.day0, "val"), *((s, "val") for s in CORE_AYAR_SESSIONS)]

    state, _ = load_model_state(ckpt, device)
    model = V2Model(cfg, 96, 2).to(device).eval().requires_grad_(False)
    model.load_state_dict(state)
    basis, pca_path = fit_or_load_day0_pca(cfg, model, ckpt, out_dir / "pca", device)
    del model

    rows, detail = evaluate_checkpoint(
        cfg, ckpt, refs, sessions_list, ("g0", "full_nlms", "pca_nlms"), device,
        label="archived_1000n", finetune_mode="archived_full",
        refs_dir=out_dir / "refs", pca_basis=basis, pca_path=pca_path,
    )

    by_cond = {c: [r for r in rows if r["condition"] == c] for c in ("g0", "full_nlms", "pca_nlms")}
    nlms_ref = {(r["session"], r["split"]): r for r in by_cond["full_nlms"]}
    g0_ref = {(r["session"], r["split"]): r for r in by_cond["g0"]}
    enriched = []
    for r in rows:
        k = (r["session"], r["split"])
        enriched.append({
            **r,
            "delta_vs_g0_x": r["r2_x"] - g0_ref[k]["r2_x"],
            "delta_vs_g0_y": r["r2_y"] - g0_ref[k]["r2_y"],
            "delta_vs_g0": r["r2"] - g0_ref[k]["r2"],
            "delta_vs_full_nlms_x": r["r2_x"] - nlms_ref[k]["r2_x"],
            "delta_vs_full_nlms_y": r["r2_y"] - nlms_ref[k]["r2_y"],
            "delta_vs_full_nlms": r["r2"] - nlms_ref[k]["r2"],
        })

    ayar_g0 = mean_metrics([r for r in by_cond["g0"] if not r["is_day0"]])
    ayar_nlms = mean_metrics([r for r in by_cond["full_nlms"] if not r["is_day0"]])
    ayar_pca = mean_metrics([r for r in by_cond["pca_nlms"] if not r["is_day0"]])

    retentions = {}
    for s in CORE_AYAR_SESSIONS:
        k = (s, "val")
        gain_nlms = nlms_ref[k]["r2"] - g0_ref[k]["r2"]
        pca_row = next(r for r in by_cond["pca_nlms"] if (r["session"], r["split"]) == k)
        gain_pca = pca_row["r2"] - g0_ref[k]["r2"]
        retentions[s] = {
            "nlms_gain_vs_g0": gain_nlms,
            "pca_gain_vs_g0": gain_pca,
            "pca_vs_nlms": pca_row["r2"] - nlms_ref[k]["r2"],
            "gain_retention": (gain_pca / gain_nlms) if gain_nlms > 0.005 else None,
        }

    diff_ayar = ayar_pca["r2"] - ayar_nlms["r2"]
    summary = {
        "stage": "pilot_pca_archived",
        "git_hash": git_hash(),
        "pca_basis": basis.summary(),
        "ayar_mean": {"g0": ayar_g0, "full_nlms": ayar_nlms, "pca_nlms": ayar_pca},
        "pca_minus_full_nlms_ayar": {
            "r2_x": ayar_pca["r2_x"] - ayar_nlms["r2_x"],
            "r2_y": ayar_pca["r2_y"] - ayar_nlms["r2_y"],
            "r2": diff_ayar,
        },
        "axis_check": axis_masking_note(
            ayar_pca["r2_x"] - ayar_nlms["r2_x"],
            ayar_pca["r2_y"] - ayar_nlms["r2_y"],
            diff_ayar,
        ),
        "per_session_retention": retentions,
        "passes_0p02_criterion": diff_ayar >= -LOSS_TOL,
        "detail": detail,
        "rerun_cmd": f"uv run python experiments/v2_v9_study.py pilot_pca --out-dir {out_dir}",
    }
    write_csv(out_dir / "pilot_pca_results.csv", enriched)
    write_json(out_dir / "pilot_pca_summary.json", summary)
    print(f"[pilot_pca] AYAR mean: G0={ayar_g0['r2']:.5f}, full_nlms={ayar_nlms['r2']:.5f}, pca_nlms={ayar_pca['r2']:.5f} (Δ={diff_ayar:+.5f}, pass={summary['passes_0p02_criterion']})", flush=True)


def cmd_eval_stage1(cfg: dict[str, Any], study_dir: Path, device: torch.device, *, all_ayar: bool) -> None:
    """Aşama 1 değerlendirmesi: 3 ince ayar kolunu Day-0 val + AYAR oturumlarında G0 ile kıyasla."""
    train_dir = study_dir / "stage1_train"
    eval_dir = study_dir / "stage1_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    roles = session_roles(cfg, PRIMATE)
    ayar_list = list(roles.tune) if all_ayar else list(CORE_AYAR_SESSIONS)
    sessions_list = [(roles.day0, "val"), *((s, "val") for s in ayar_list)]

    branches = [
        ("branch_none", "none", train_dir / "branch_none.pt"),
        ("branch_readout", "readout", train_dir / "branch_readout.pt"),
        ("branch_full", "full", train_dir / "branch_full.pt"),
    ]
    all_rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for label, mode, ckpt in branches:
        rows, det = evaluate_checkpoint(
            cfg, ckpt, DEFAULT_ARCHIVED_REFS, sessions_list, ("a", "g0"), device,
            label=label, finetune_mode=mode, refs_dir=study_dir / "refs",
        )
        all_rows.extend(rows)
        details[label] = det

    # Eşleştirilmiş farklar (referans: mevcut yöntem branch_full, G0)
    full_g0 = {(r["session"], r["split"]): r for r in all_rows if r["model"] == "branch_full" and r["condition"] == "g0"}
    g0_rows = [r for r in all_rows if r["condition"] == "g0"]
    enriched_g0 = add_paired_diffs(g0_rows, full_g0, "branch_full_g0")

    branch_summary: dict[str, Any] = {}
    for label, mode, _ in branches:
        sub_g0 = [r for r in g0_rows if r["model"] == label]
        day0_r = next(r for r in sub_g0 if r["is_day0"])
        ayar_r = [r for r in sub_g0 if not r["is_day0"]]
        ayar_m = mean_metrics(ayar_r)
        branch_summary[label] = {
            "mode": mode,
            "day0_val_g0": {"r2_x": day0_r["r2_x"], "r2_y": day0_r["r2_y"], "r2": day0_r["r2"]},
            "ayar_mean_g0": ayar_m,
            "ayar_sessions": {r["session"]: {"r2_x": r["r2_x"], "r2_y": r["r2_y"], "r2": r["r2"]} for r in ayar_r},
        }

    # Birincil seçim ölçütü: günler arası AYAR G0 ortalaması (eşit ağırlıklı)
    best_branch = max(branch_summary, key=lambda b: branch_summary[b]["ayar_mean_g0"]["r2"])
    full_m = branch_summary["branch_full"]["ayar_mean_g0"]
    full_d0 = branch_summary["branch_full"]["day0_val_g0"]
    comparisons = {}
    for label in ("branch_none", "branch_readout"):
        bm = branch_summary[label]["ayar_mean_g0"]
        bd0 = branch_summary[label]["day0_val_g0"]
        dx, dy, davg = bm["r2_x"] - full_m["r2_x"], bm["r2_y"] - full_m["r2_y"], bm["r2"] - full_m["r2"]
        comparisons[f"{label}_minus_branch_full"] = {
            "ayar_delta": {"r2_x": dx, "r2_y": dy, "r2": davg},
            "day0_cost_delta": {
                "r2_x": bd0["r2_x"] - full_d0["r2_x"],
                "r2_y": bd0["r2_y"] - full_d0["r2_y"],
                "r2": bd0["r2"] - full_d0["r2"],
            },
            "axis_check": axis_masking_note(dx, dy, davg),
        }

    summary = {
        "stage": "eval_stage1",
        "git_hash": git_hash(),
        "ayar_sessions": ayar_list,
        "selected_branch": best_branch,
        "selected_mode": branch_summary[best_branch]["mode"],
        "branches": branch_summary,
        "comparisons_vs_full": comparisons,
        "details": details,
        "rerun_cmd": f"uv run python experiments/v2_v9_study.py eval_stage1 --out-dir {study_dir}" + (" --all-ayar" if all_ayar else ""),
    }
    write_csv(eval_dir / "stage1_all_results.csv", all_rows)
    write_csv(eval_dir / "stage1_g0_paired.csv", enriched_g0)
    write_json(eval_dir / "stage1_summary.json", summary)
    print(f"[stage1] selected={best_branch} ({summary['selected_mode']})", flush=True)
    for b, info in branch_summary.items():
        print(f"  {b:15s}: Day0={info['day0_val_g0']['r2']:.5f} AYAR_mean={info['ayar_mean_g0']['r2']:.5f} (X={info['ayar_mean_g0']['r2_x']:.4f}, Y={info['ayar_mean_g0']['r2_y']:.4f})", flush=True)


def cmd_eval_stage2(cfg: dict[str, Any], study_dir: Path, device: torch.device, *, branch: str, all_ayar: bool) -> None:
    """Aşama 2: Seçilen 1.000 nöronlu kolda Day-0 PCA (32) + G0 / tam NLMS / PCA-NLMS."""
    train_dir = study_dir / "stage1_train"
    eval_dir = study_dir / "stage2_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ckpt = train_dir / f"{branch}.pt"
    mode = branch.replace("branch_", "")
    roles = session_roles(cfg, PRIMATE)
    ayar_list = list(roles.tune) if all_ayar else list(CORE_AYAR_SESSIONS)
    sessions_list = [(roles.day0, "val"), *((s, "val") for s in ayar_list)]

    state, _ = load_model_state(ckpt, device)
    model = V2Model(cfg, 96, 2).to(device).eval().requires_grad_(False)
    model.load_state_dict(state)
    basis, pca_path = fit_or_load_day0_pca(cfg, model, ckpt, study_dir / "pca", device)
    del model

    rows, detail = evaluate_checkpoint(
        cfg, ckpt, None, sessions_list, ("g0", "full_nlms", "pca_nlms"), device,
        label=f"1000n_{mode}", finetune_mode=mode,
        refs_dir=study_dir / "refs", pca_basis=basis, pca_path=pca_path,
    )

    by_cond = {c: [r for r in rows if r["condition"] == c] for c in ("g0", "full_nlms", "pca_nlms")}
    nlms_ref = {(r["session"], r["split"]): r for r in by_cond["full_nlms"]}
    g0_ref = {(r["session"], r["split"]): r for r in by_cond["g0"]}
    enriched = []
    for r in rows:
        k = (r["session"], r["split"])
        enriched.append({
            **r,
            "delta_vs_g0_x": r["r2_x"] - g0_ref[k]["r2_x"],
            "delta_vs_g0_y": r["r2_y"] - g0_ref[k]["r2_y"],
            "delta_vs_g0": r["r2"] - g0_ref[k]["r2"],
            "delta_vs_full_nlms_x": r["r2_x"] - nlms_ref[k]["r2_x"],
            "delta_vs_full_nlms_y": r["r2_y"] - nlms_ref[k]["r2_y"],
            "delta_vs_full_nlms": r["r2"] - nlms_ref[k]["r2"],
        })

    ayar_g0 = mean_metrics([r for r in by_cond["g0"] if not r["is_day0"]])
    ayar_nlms = mean_metrics([r for r in by_cond["full_nlms"] if not r["is_day0"]])
    ayar_pca = mean_metrics([r for r in by_cond["pca_nlms"] if not r["is_day0"]])
    day0_g0 = next(r for r in by_cond["g0"] if r["is_day0"])
    day0_nlms = next(r for r in by_cond["full_nlms"] if r["is_day0"])
    day0_pca = next(r for r in by_cond["pca_nlms"] if r["is_day0"])

    retentions = {}
    for s in ayar_list:
        k = (s, "val")
        gain_nlms = nlms_ref[k]["r2"] - g0_ref[k]["r2"]
        pca_row = next(r for r in by_cond["pca_nlms"] if (r["session"], r["split"]) == k)
        gain_pca = pca_row["r2"] - g0_ref[k]["r2"]
        retentions[s] = {
            "g0": {"r2_x": g0_ref[k]["r2_x"], "r2_y": g0_ref[k]["r2_y"], "r2": g0_ref[k]["r2"]},
            "full_nlms": {"r2_x": nlms_ref[k]["r2_x"], "r2_y": nlms_ref[k]["r2_y"], "r2": nlms_ref[k]["r2"]},
            "pca_nlms": {"r2_x": pca_row["r2_x"], "r2_y": pca_row["r2_y"], "r2": pca_row["r2"]},
            "nlms_gain_vs_g0": gain_nlms,
            "pca_gain_vs_g0": gain_pca,
            "pca_minus_full_nlms": pca_row["r2"] - nlms_ref[k]["r2"],
            "gain_retention": (gain_pca / gain_nlms) if gain_nlms > 0.005 else None,
        }

    dx = ayar_pca["r2_x"] - ayar_nlms["r2_x"]
    dy = ayar_pca["r2_y"] - ayar_nlms["r2_y"]
    davg = ayar_pca["r2"] - ayar_nlms["r2"]
    summary = {
        "stage": "eval_stage2",
        "git_hash": git_hash(),
        "branch": branch,
        "mode": mode,
        "ayar_sessions": ayar_list,
        "pca_basis": basis.summary(),
        "day0_val": {
            "g0": {"r2_x": day0_g0["r2_x"], "r2_y": day0_g0["r2_y"], "r2": day0_g0["r2"]},
            "full_nlms": {"r2_x": day0_nlms["r2_x"], "r2_y": day0_nlms["r2_y"], "r2": day0_nlms["r2"]},
            "pca_nlms": {"r2_x": day0_pca["r2_x"], "r2_y": day0_pca["r2_y"], "r2": day0_pca["r2"]},
        },
        "ayar_mean": {"g0": ayar_g0, "full_nlms": ayar_nlms, "pca_nlms": ayar_pca},
        "pca_minus_full_nlms_ayar": {"r2_x": dx, "r2_y": dy, "r2": davg},
        "ayar_mean_nlms_gain_vs_g0": ayar_nlms["r2"] - ayar_g0["r2"],
        "ayar_mean_pca_gain_vs_g0": ayar_pca["r2"] - ayar_g0["r2"],
        "ayar_mean_gain_retention": ((ayar_pca["r2"] - ayar_g0["r2"]) / (ayar_nlms["r2"] - ayar_g0["r2"])) if (ayar_nlms["r2"] - ayar_g0["r2"]) > 0.005 else None,
        "axis_check": axis_masking_note(dx, dy, davg),
        "passes_0p02_criterion": davg >= -LOSS_TOL,
        "per_session": retentions,
        "detail": detail,
        "rerun_cmd": f"uv run python experiments/v2_v9_study.py eval_stage2 --out-dir {study_dir} --branch {branch}" + (" --all-ayar" if all_ayar else ""),
    }
    write_csv(eval_dir / "stage2_results.csv", enriched)
    write_json(eval_dir / "stage2_summary.json", summary)
    print(f"[stage2] {branch} AYAR mean: G0={ayar_g0['r2']:.5f}, full_nlms={ayar_nlms['r2']:.5f}, pca_nlms={ayar_pca['r2']:.5f} (Δ={davg:+.5f}, pass={summary['passes_0p02_criterion']})", flush=True)


def cmd_train_stage3(
    base_cfg: dict[str, Any], study_dir: Path, device: torch.device, *,
    mode: str, seed: int, smoke_epochs: int | None,
) -> None:
    """Aşama 3: 500 nöronlu (250 hızlı + 250 yavaş) modeli Aşama 1 kararıyla eğit."""
    cfg_500 = make_cfg_for_n(base_cfg, 500)
    check_roles(cfg_500)
    out_dir = study_dir / "stage3_train_n500"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg_500, sort_keys=False), encoding="utf-8")
    roles = session_roles(cfg_500, PRIMATE)
    ensure_caches(cfg_500, [*roles.pre, roles.day0])

    day0 = load_v2_session(cfg_500, roles.day0)
    prepared_day0 = prepare_session(cfg_500, day0, device)
    md = cfg_500["multiday"]
    common_epochs = smoke_epochs or int(md["epochs"])
    ft_epochs = smoke_epochs or int(md["finetune_epochs"])
    ft_lr = float(md["finetune_lr"])

    common_path = out_dir / "common_pretrain_n500.pt"
    if common_path.is_file():
        print(f"[reusing] {common_path}", flush=True)
        common = torch.load(common_path, map_location="cpu", weights_only=False)
    else:
        past = [prepare_session(cfg_500, load_v2_session(cfg_500, n), device, stats_from=day0) for n in roles.pre]
        common = train_resumable_phase(
            "common_pretrain_n500", cfg_500, [*past, prepared_day0], common_epochs, out_dir, device,
            input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed, mode="full",
        )
        del past
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    branch_name = f"branch_{mode}_n500"
    branch_path = out_dir / f"{branch_name}.pt"
    if mode == "none":
        if not branch_path.is_file():
            rep = {**common["report"], "phase": branch_name, "mode": "none", "finetune_epochs": 0}
            branch_payload = save_anchored_branch(branch_path, cfg_500, common["model"], rep, day0.D_in, day0.y.shape[1])
        else:
            branch_payload = torch.load(branch_path, map_location="cpu", weights_only=False)
    else:
        branch_payload = train_resumable_phase(
            branch_name, cfg_500, prepared_day0, ft_epochs, out_dir, device,
            input_dim=day0.D_in, out_dim=day0.y.shape[1], seed=seed,
            starting_state=common["model"], mode=mode, lr_override=ft_lr,
        )

    # 500 nöron için uygun boyutta V9Refs oluştur
    model_500 = V2Model(cfg_500, day0.D_in, day0.y.shape[1]).to(device).eval().requires_grad_(False)
    model_500.load_state_dict(branch_payload["model"])
    refs_500, refs_path = get_or_build_refs(cfg_500, model_500, branch_path, study_dir / "refs", device)
    assert refs_500.rate0.shape[0] == 500 and refs_500.U.shape[1] == 500

    summary = {
        "stage": "train_stage3",
        "backbone_n": 500,
        "n_fast": 250,
        "n_slow": 250,
        "selected_mode": mode,
        "seed": seed,
        "git_hash": git_hash(),
        "checkpoints": {
            "common_pretrain_n500": file_info(common_path),
            branch_name: file_info(branch_path),
        },
        "refs_n500": file_info(refs_path),
        "reports": {
            "common_pretrain_n500": common["report"],
            branch_name: branch_payload["report"],
        },
    }
    write_json(out_dir / "stage3_training_summary.json", summary)
    print(f"[done] stage3 training + 500N refs -> {out_dir / 'stage3_training_summary.json'}", flush=True)


def cmd_eval_stage3(
    base_cfg: dict[str, Any], study_dir: Path, device: torch.device, *,
    mode: str, all_ayar: bool, include_pca500: bool,
) -> None:
    """Aşama 3 (+ isteğe bağlı Aşama 4 500+PCA): 500 vs 1.000 nöron kıyaslaması ve donanım benchmark'ı."""
    cfg_1000 = make_cfg_for_n(base_cfg, 1000)
    cfg_500 = make_cfg_for_n(base_cfg, 500)
    ckpt_1000 = study_dir / "stage1_train" / f"branch_{mode}.pt"
    ckpt_500 = study_dir / "stage3_train_n500" / f"branch_{mode}_n500.pt"
    eval_dir = study_dir / ("stage4_eval" if include_pca500 else "stage3_eval")
    eval_dir.mkdir(parents=True, exist_ok=True)

    roles = session_roles(base_cfg, PRIMATE)
    ayar_list = list(roles.tune) if all_ayar else list(CORE_AYAR_SESSIONS)
    sessions_list = [(roles.day0, "val"), *((s, "val") for s in ayar_list)]

    # 1.000 ve 500 nöron PCA tabanları (gerekliyse kendi Day-0 izlerinden)
    pca_1000, pca_1000_path = None, None
    pca_500, pca_500_path = None, None
    conds_1000 = ("g0", "full_nlms", "pca_nlms") if include_pca500 else ("g0", "full_nlms")
    conds_500 = ("g0", "full_nlms", "pca_nlms") if include_pca500 else ("g0", "full_nlms")

    if include_pca500:
        for cfg_m, ckpt_m, is_500 in ((cfg_1000, ckpt_1000, False), (cfg_500, ckpt_500, True)):
            st, _ = load_model_state(ckpt_m, device)
            mdl = V2Model(cfg_m, 96, 2).to(device).eval().requires_grad_(False)
            mdl.load_state_dict(st)
            basis, ppath = fit_or_load_day0_pca(cfg_m, mdl, ckpt_m, study_dir / "pca", device)
            del mdl
            if is_500:
                pca_500, pca_500_path = basis, ppath
            else:
                pca_1000, pca_1000_path = basis, ppath

    rows_1000, det_1000 = evaluate_checkpoint(
        cfg_1000, ckpt_1000, None, sessions_list, conds_1000, device,
        label=f"1000n_{mode}", finetune_mode=mode, refs_dir=study_dir / "refs",
        pca_basis=pca_1000, pca_path=pca_1000_path,
    )
    rows_500, det_500 = evaluate_checkpoint(
        cfg_500, ckpt_500, None, sessions_list, conds_500, device,
        label=f"500n_{mode}", finetune_mode=mode, refs_dir=study_dir / "refs",
        pca_basis=pca_500, pca_path=pca_500_path,
    )

    all_rows = rows_1000 + rows_500
    paired: list[dict[str, Any]] = []
    comparisons: dict[str, Any] = {}
    for cond in conds_500:
        r1000 = {(r["session"], r["split"]): r for r in rows_1000 if r["condition"] == cond}
        r500_list = [r for r in rows_500 if r["condition"] == cond]
        paired.extend(add_paired_diffs(r500_list, r1000, f"1000n_{mode}_{cond}"))

        m1000 = mean_metrics([r for r in rows_1000 if r["condition"] == cond and not r["is_day0"]])
        m500 = mean_metrics([r for r in rows_500 if r["condition"] == cond and not r["is_day0"]])
        dx, dy, davg = m500["r2_x"] - m1000["r2_x"], m500["r2_y"] - m1000["r2_y"], m500["r2"] - m1000["r2"]
        comparisons[f"500n_vs_1000n_{cond}"] = {
            "1000n_ayar_mean": m1000,
            "500n_ayar_mean": m500,
            "delta_500_minus_1000": {"r2_x": dx, "r2_y": dy, "r2": davg},
            "axis_check": axis_masking_note(dx, dy, davg),
            "passes_0p02_criterion": davg >= -LOSS_TOL,
        }

    if include_pca500:
        m500_nlms = mean_metrics([r for r in rows_500 if r["condition"] == "full_nlms" and not r["is_day0"]])
        m500_pca = mean_metrics([r for r in rows_500 if r["condition"] == "pca_nlms" and not r["is_day0"]])
        m1000_nlms = mean_metrics([r for r in rows_1000 if r["condition"] == "full_nlms" and not r["is_day0"]])
        dx1, dy1, da1 = m500_pca["r2_x"] - m500_nlms["r2_x"], m500_pca["r2_y"] - m500_nlms["r2_y"], m500_pca["r2"] - m500_nlms["r2"]
        dx2, dy2, da2 = m500_pca["r2_x"] - m1000_nlms["r2_x"], m500_pca["r2_y"] - m1000_nlms["r2_y"], m500_pca["r2"] - m1000_nlms["r2"]
        comparisons["500n_pca_vs_500n_full_nlms"] = {
            "ref_ayar_mean": m500_nlms, "cand_ayar_mean": m500_pca,
            "delta": {"r2_x": dx1, "r2_y": dy1, "r2": da1},
            "axis_check": axis_masking_note(dx1, dy1, da1),
            "passes_0p02_criterion": da1 >= -LOSS_TOL,
        }
        comparisons["500n_pca_vs_1000n_full_nlms"] = {
            "ref_ayar_mean": m1000_nlms, "cand_ayar_mean": m500_pca,
            "delta": {"r2_x": dx2, "r2_y": dy2, "r2": da2},
            "axis_check": axis_masking_note(dx2, dy2, da2),
            "passes_0p02_criterion": da2 >= -LOSS_TOL,
        }

    # Donanım benchmark (GPU + CPU tek adım gecikmesi)
    bench_rows = benchmark_models(cfg_1000, ckpt_1000, cfg_500, ckpt_500, pca_1000, pca_500, device)
    if device.type == "cuda":
        bench_rows.extend(benchmark_models(cfg_1000, ckpt_1000, cfg_500, ckpt_500, pca_1000, pca_500, torch.device("cpu"), steps=500, warmup=50))

    summary = {
        "stage": "eval_stage4" if include_pca500 else "eval_stage3",
        "git_hash": git_hash(),
        "mode": mode,
        "ayar_sessions": ayar_list,
        "comparisons": comparisons,
        "benchmark": bench_rows,
        "details": {"1000n": det_1000, "500n": det_500},
        "rerun_cmd": f"uv run python experiments/v2_v9_study.py {'eval_stage4' if include_pca500 else 'eval_stage3'} --out-dir {study_dir} --mode {mode}" + (" --all-ayar" if all_ayar else ""),
    }
    write_csv(eval_dir / "results.csv", all_rows)
    write_csv(eval_dir / "paired_500_vs_1000.csv", paired)
    write_csv(eval_dir / "benchmark.csv", bench_rows)
    write_json(eval_dir / "summary.json", summary)
    for k, v in comparisons.items():
        d = v.get("delta_500_minus_1000", v.get("delta"))
        print(f"  [{k}] Δr2={d['r2']:+.5f} (Δx={d['r2_x']:+.4f}, Δy={d['r2_y']:+.4f}) pass={v['passes_0p02_criterion']}", flush=True)


def cmd_eval_final(
    base_cfg: dict[str, Any], study_dir: Path, device: torch.device, *,
    mode: str, include_500: bool, include_pca: bool,
) -> None:
    """En son kilitli yöntem ve referans için TEST ve EK doğrulaması (tek seferlik final)."""
    eval_dir = study_dir / "final_test_ek"
    eval_dir.mkdir(parents=True, exist_ok=True)
    roles = session_roles(base_cfg, PRIMATE)
    test_sessions = [(s, "test") for s in roles.test]
    ext_sessions = [(s, "test") for s in roles.ext]
    all_sessions = test_sessions + ext_sessions

    cfg_1000 = make_cfg_for_n(base_cfg, 1000)
    ckpt_1000 = study_dir / "stage1_train" / f"branch_{mode}.pt"
    conds = ("g0", "full_nlms", "pca_nlms") if include_pca else ("g0", "full_nlms")

    models_spec = [("1000n", cfg_1000, ckpt_1000)]
    if include_500:
        cfg_500 = make_cfg_for_n(base_cfg, 500)
        ckpt_500 = study_dir / "stage3_train_n500" / f"branch_{mode}_n500.pt"
        models_spec.append(("500n", cfg_500, ckpt_500))

    all_rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for tag, cfg_m, ckpt_m in models_spec:
        basis, ppath = None, None
        if include_pca:
            st, _ = load_model_state(ckpt_m, device)
            mdl = V2Model(cfg_m, 96, 2).to(device).eval().requires_grad_(False)
            mdl.load_state_dict(st)
            basis, ppath = fit_or_load_day0_pca(cfg_m, mdl, ckpt_m, study_dir / "pca", device)
            del mdl
        rows, det = evaluate_checkpoint(
            cfg_m, ckpt_m, None, all_sessions, conds, device,
            label=f"{tag}_{mode}", finetune_mode=mode, refs_dir=study_dir / "refs",
            pca_basis=basis, pca_path=ppath,
        )
        for r in rows:
            r["group"] = "TEST" if r["session"] in roles.test else "EK"
        all_rows.extend(rows)
        details[tag] = det

    agg: dict[str, Any] = {}
    for grp in ("TEST", "EK", "TEST_EK"):
        agg[grp] = {}
        for tag, _, _ in models_spec:
            lbl = f"{tag}_{mode}"
            agg[grp][lbl] = {}
            for c in conds:
                sub = [r for r in all_rows if r["model"] == lbl and r["condition"] == c and (grp == "TEST_EK" or r["group"] == grp)]
                agg[grp][lbl][c] = mean_metrics(sub)

    summary = {
        "stage": "final_test_ek",
        "git_hash": git_hash(),
        "mode": mode,
        "test_sessions": list(roles.test),
        "ext_sessions": list(roles.ext),
        "aggregate": agg,
        "details": details,
        "rerun_cmd": f"uv run python experiments/v2_v9_study.py eval_final --out-dir {study_dir} --mode {mode}"
                     + (" --include-500" if include_500 else "") + (" --include-pca" if include_pca else ""),
    }
    write_csv(eval_dir / "final_test_ek_results.csv", all_rows)
    write_json(eval_dir / "final_test_ek_summary.json", summary)
    print(json.dumps(agg, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(
        "pilot_pca", "train_stage1", "eval_stage1", "eval_stage2",
        "train_stage3", "eval_stage3", "eval_stage4", "eval_final",
    ))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--smoke-epochs", type=int, default=None)
    parser.add_argument("--branch", default="branch_full", choices=("branch_none", "branch_readout", "branch_full"))
    parser.add_argument("--mode", default="full", choices=("none", "readout", "full"))
    parser.add_argument("--all-ayar", action="store_true")
    parser.add_argument("--include-500", action="store_true")
    parser.add_argument("--include-pca", action="store_true")
    parser.add_argument("--archived-ckpt", type=Path, default=DEFAULT_ARCHIVED_CKPT)
    parser.add_argument("--archived-refs", type=Path, default=DEFAULT_ARCHIVED_REFS)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(args.config)
    device = resolve_device(args.device)

    if args.stage == "pilot_pca":
        cmd_pilot_pca(cfg, args.out_dir, device, args.archived_ckpt, args.archived_refs)
    elif args.stage == "train_stage1":
        cmd_train_stage1(cfg, args.out_dir / "stage1_train", device, seed=args.seed, smoke_epochs=args.smoke_epochs)
    elif args.stage == "eval_stage1":
        cmd_eval_stage1(cfg, args.out_dir, device, all_ayar=args.all_ayar)
    elif args.stage == "eval_stage2":
        cmd_eval_stage2(cfg, args.out_dir, device, branch=args.branch, all_ayar=args.all_ayar)
    elif args.stage == "train_stage3":
        cmd_train_stage3(cfg, args.out_dir, device, mode=args.mode, seed=args.seed, smoke_epochs=args.smoke_epochs)
    elif args.stage == "eval_stage3":
        cmd_eval_stage3(cfg, args.out_dir, device, mode=args.mode, all_ayar=args.all_ayar, include_pca500=False)
    elif args.stage == "eval_stage4":
        cmd_eval_stage3(cfg, args.out_dir, device, mode=args.mode, all_ayar=args.all_ayar, include_pca500=True)
    elif args.stage == "eval_final":
        cmd_eval_final(cfg, args.out_dir, device, mode=args.mode, include_500=args.include_500, include_pca=args.include_pca)


if __name__ == "__main__":
    main()
