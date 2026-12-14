"""Train a common V9 backbone and compare Day-0 fine-tuning and delayed readout adaptation."""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.v2_axis_reinforce import BASELINE_NLMS_EPS, BASELINE_NLMS_RATE, file_info, v9_nlms  # noqa: E402
from experiments.v2_banditron_pilot import write_csv  # noqa: E402
from experiments.v9_common import Sessions  # noqa: E402
from src.data.primate import _cache_path  # noqa: E402
from src.utils.config import load_config, resolve_device  # noqa: E402
from src.utils.seeding import set_seed  # noqa: E402
from src.v2.data import load_v2_session, ms_to_steps, session_roles  # noqa: E402
from src.v2.head_gating import stream_head_gating  # noqa: E402
from src.v2.metrics import r2_columns, r2_neurobench  # noqa: E402
from src.v2.model import V2Model  # noqa: E402
from src.v2.online_v9 import stream_v9  # noqa: E402
from src.v2.stream_spec_v9 import V9Cond, V9Refs  # noqa: E402
from src.v2.train import prepare_session, set_finetune_mode, train_model  # noqa: E402

SEED = 100
DEFAULT_V9 = Path("runs/colab_v9/runs_v9/v9_indy")
DEFAULT_REFS = Path("runs/colab_v9/v9_refs/refs_indy_v9aug_seed100.pt")
AYAR_SESSIONS = ("indy_20160624_03", "indy_20160927_04")
DELAY_MS = 500


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def train_study(cfg: dict, out: Path, device: torch.device, *, smoke_epochs: int | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    resolved = out / "config.yaml"
    signature = {"seed": SEED, "smoke_epochs": smoke_epochs}
    signature_path = out / "training_settings.json"
    if resolved.exists() and load_config(resolved) != cfg:
        raise ValueError("Existing study output has a different resolved configuration")
    if signature_path.exists() and json.loads(signature_path.read_text(encoding="utf-8")) != signature:
        raise ValueError("Existing study output has different training settings")
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    write_json(signature_path, signature)

    roles = session_roles(cfg, "indy")
    names = [*roles.pre, roles.day0]
    missing = [str(path) for name in names if not (path := _cache_path(cfg["data"], name)).is_file()]
    if missing:
        raise FileNotFoundError("Missing local training caches: " + ", ".join(missing))
    day0 = load_v2_session(cfg, roles.day0)
    prepared_day0 = prepare_session(cfg, day0, device)
    settings = cfg["multiday"]

    def phase(name, prepared, epochs, *, starting_state=None, mode="full"):
        path = out / f"{name}.pt"
        if path.is_file():
            print(f"Reusing completed checkpoint {path}", flush=True)
            return torch.load(path, map_location="cpu", weights_only=True)
        set_seed(SEED)
        model = V2Model(cfg, day0.D_in, day0.y.shape[1]).to(device)
        if starting_state is not None:
            model.load_state_dict(starting_state)
            set_finetune_mode(model, mode)
        phase_cfg = {**cfg, "train": {**cfg["train"], "epochs": epochs}}
        if starting_state is not None:
            phase_cfg["train"]["lr"] = settings["finetune_lr"]
        print(f"Starting {name} on {device}, max_epochs={epochs}", flush=True)

        def log(row):
            record = {"phase": name, **row}
            with (out / "training.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
            if "val_r2" in row:
                print(f"{name} epoch={row['epoch'] + 1}/{epochs} val_r2={row['val_r2']:.6f}", flush=True)

        started = time.perf_counter()
        result = train_model(model, prepared, phase_cfg, SEED, r2_neurobench, log=log)
        if starting_state is not None:
            model.readout.save_anchor()
        state = {key: value.cpu() for key, value in model.state_dict().items()}
        if mode == "readout":
            changed = [key for key, value in state.items()
                       if key.startswith("backbone.") and not torch.equal(value, starting_state[key])]
            if changed:
                raise RuntimeError(f"Frozen backbone changed: {changed}")
        report = {
            "phase": name, "best_epoch": result.best_epoch + 1, "epochs_run": result.epochs_run,
            "best_val_r2": result.best_val, "seconds": time.perf_counter() - started,
        }
        temporary = path.with_suffix(".tmp")
        torch.save({"model": state, "report": report}, temporary)
        temporary.replace(path)
        print(f"Saved {path}", flush=True)
        return {"model": state, "report": report}

    common_path = out / "common_pretrain.pt"
    if common_path.is_file():
        common = torch.load(common_path, map_location="cpu", weights_only=True)
    else:
        past = [prepare_session(cfg, load_v2_session(cfg, name), device, stats_from=day0) for name in roles.pre]
        common = phase("common_pretrain", [*past, prepared_day0], smoke_epochs or int(settings["epochs"]))
        del past
    epochs = smoke_epochs or int(settings["finetune_epochs"])
    full = phase("finetune_full", prepared_day0, epochs, starting_state=common["model"], mode="full")
    readout = phase("finetune_readout", prepared_day0, epochs, starting_state=common["model"], mode="readout")
    write_json(out / "training_summary.json", {
        "seed": SEED, "day0": roles.day0, "past_sessions": roles.pre, "smoke_epochs": smoke_epochs,
        "common": common["report"], "full": full["report"], "readout": readout["report"],
    })


@torch.no_grad()
def evaluate_readout(cfg: dict, out: Path, variant: str, checkpoint: Path, refs_path: Path) -> None:
    device = torch.device("cpu")
    sessions = Sessions(cfg, "indy", device)
    for name in (sessions.roles.day0, *AYAR_SESSIONS):
        if not _cache_path(cfg["data"], name).is_file():
            raise FileNotFoundError(f"Missing local evaluation cache for {name}")
    if not set(AYAR_SESSIONS).issubset(sessions.roles.tune):
        raise ValueError("Selected sessions must both belong to AYAR")
    refs = V9Refs.load(refs_path, device)
    if refs.meta.get("day0") != sessions.roles.day0:
        raise ValueError("G0 references use a different Day-0 session")
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if variant != "archived":
        state = state["model"]
    model = V2Model(cfg, 96, 2).eval().requires_grad_(False)
    model.load_state_dict(state)
    if not model.readout.anchored.item():
        raise ValueError("The readout checkpoint needs Day-0 anchor weights")
    dt = cfg["time"]["dt_ms"]
    delay_steps = ms_to_steps(DELAY_MS, dt)
    weight, head_bias = model.readout.w_anchor, model.readout.b_anchor
    detail = {
        "variant": variant, "checkpoint": file_info(checkpoint), "refs": file_info(refs_path),
        "seed": SEED, "delay_ms": DELAY_MS, "delay_steps": delay_steps,
        "rate": BASELINE_NLMS_RATE, "eps": BASELINE_NLMS_EPS, "heads": weight.shape[0],
        "gating": "nonnegative weights sum to one per axis",
        "sessions": {},
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"readout_{variant}.csv"
    rows = []
    for name in AYAR_SESSIONS:
        print(f"{variant} {name} starting G0 replay", flush=True)
        pr = sessions.prep(name)
        val = pr.session.split("val")
        result = stream_v9(
            model, pr, val.start, val.stop, [V9Cond("A"), V9Cond("G0", input="g0")],
            refs, cfg, "indy", graph=False, trace_condition=1,
        )
        trace = result.readout_trace
        head_outputs = torch.einsum("kdn,tkn->tkd", weight, trace) + head_bias
        torch.testing.assert_close(head_outputs.mean(1), result.pred[1], rtol=1e-5, atol=1e-5)
        target, real_y = pr.y[val], pr.session.y[val]
        raw_nlms = v9_nlms(trace, target, weight, head_bias.mean(0), delay_steps=delay_steps, compensate=True)
        conditions = {"g0": result.pred[1], "full_nlms": raw_nlms}
        session_info = {"eval_start": val.start, "eval_end_exclusive": val.stop, "gating_final": {}}
        for condition, update_gate, update_bias in (
            ("bias_only", False, True), ("gating", True, False), ("gating_bias", True, True),
        ):
            gated = stream_head_gating(
                head_outputs, target, delay_steps=delay_steps, rate=BASELINE_NLMS_RATE,
                adapt_weights=update_gate, adapt_bias=update_bias, eps=BASELINE_NLMS_EPS,
            )
            conditions[condition] = gated.prediction
            session_info["gating_final"][condition] = {
                "head_weights": gated.head_weights.tolist(), "bias": gated.bias.tolist(),
            }
        detail["sessions"][name] = session_info
        for condition, pred in conditions.items():
            rx, ry = r2_columns(pred * pr.y_sd + pr.y_mu, real_y)
            rows.append({"variant": variant, "session": name, "condition": condition, "delay_ms": DELAY_MS,
                         "bins": len(real_y), "r2_x": rx, "r2_y": ry, "r2": (rx + ry) / 2})
        write_csv(path, rows)
        write_json(out / f"readout_{variant}_details.json", detail)
        print(" ".join(f"{row['condition']}={row['r2']:.5f}" for row in rows[-len(conditions):]), flush=True)


def summarize_study(root: Path) -> None:
    training, evaluation = root / "training", root / "evaluation"
    train_report = json.loads((training / "training_summary.json").read_text(encoding="utf-8"))
    models = {
        name: torch.load(training / f"{name}.pt", map_location="cpu", weights_only=True)["model"]
        for name in ("common_pretrain", "finetune_full", "finetune_readout")
    }
    backbone = {name: tensor for name, tensor in models["common_pretrain"].items() if name.startswith("backbone.")}
    kept = sum(torch.equal(tensor, models["finetune_readout"][name]) for name, tensor in backbone.items())
    changed = sum(not torch.equal(tensor, models["finetune_full"][name]) for name, tensor in backbone.items())
    if kept != len(backbone) or not changed:
        raise ValueError("The fine-tuning branches did not exhibit the expected frozen/full backbone behavior")

    conditions = {"g0", "full_nlms", "bias_only", "gating", "gating_bias"}
    keys = {(session, method) for session in AYAR_SESSIONS for method in conditions}
    scored_indices, reference = None, None
    combined, results = [], {}
    for variant in ("archived", "full", "readout"):
        prefix = evaluation / f"readout_{variant}"
        detail = json.loads(prefix.with_name(prefix.name + "_details.json").read_text(encoding="utf-8"))
        bounds = {
            name: (record["eval_start"], record["eval_end_exclusive"])
            for name, record in detail["sessions"].items()
        }
        settings = (detail["refs"]["sha256"], detail["delay_ms"], detail["rate"], detail["eps"])
        if scored_indices is None:
            scored_indices, reference = bounds, settings
        if bounds != scored_indices or settings != reference:
            raise ValueError("Scored data or online settings differ between study variants")
        with prefix.with_suffix(".csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if len(rows) != len(keys) or {(r["session"], r["condition"]) for r in rows} != keys:
            raise ValueError(f"Incomplete score set for {variant}")
        results[variant] = {session: {} for session in AYAR_SESSIONS}
        for row in rows:
            start, end = bounds[row["session"]]
            metrics = {metric: float(row[metric]) for metric in ("r2_x", "r2_y", "r2")}
            if int(row["bins"]) != end - start or not all(math.isfinite(v) for v in metrics.values()):
                raise ValueError(f"Invalid score for {variant}: {row}")
            results[variant][row["session"]][row["condition"]] = metrics
        combined.extend(rows)
    write_csv(root / "readout_results.csv", combined)
    write_json(root / "study_summary.json", {
        "training": train_report, "delay_ms": DELAY_MS, "scored_indices": scored_indices,
        "frozen_backbone_tensors_verified": kept, "full_backbone_tensors_changed": changed, "results": results,
    })
    print(f"Verified {len(combined)} matched results. Summary: {root / 'study_summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate", "summarize", "all"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_V9 / "config.yaml")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--smoke-epochs", type=int)
    parser.add_argument("--variant", choices=("archived", "full", "readout"), default="archived")
    parser.add_argument("--refs", type=Path, default=DEFAULT_REFS)
    parser.add_argument("--training-dir", type=Path)
    args = parser.parse_args()
    if args.smoke_epochs is not None and args.smoke_epochs < 1:
        parser.error("--smoke-epochs must be positive")
    if args.stage == "summarize":
        summarize_study(args.out_dir)
    elif args.stage in ("train", "all"):
        cfg = load_config(args.config)
        training = args.out_dir / "training" if args.stage == "all" else args.out_dir
        train_study(cfg, training, resolve_device(args.device), smoke_epochs=args.smoke_epochs)
        if args.stage == "all":
            evaluation = args.out_dir / "evaluation"
            checkpoints = {
                "archived": args.config.parent / f"multiday_indy_seed{SEED}.pt",
                "full": training / "finetune_full.pt",
                "readout": training / "finetune_readout.pt",
            }
            for name, checkpoint in checkpoints.items():
                evaluate_readout(cfg, evaluation, name, checkpoint, args.refs)
            summarize_study(args.out_dir)
    else:
        if args.variant == "archived":
            cfg = load_config(args.config)
            checkpoint = args.config.parent / f"multiday_indy_seed{SEED}.pt"
        else:
            if args.training_dir is None:
                parser.error("--training-dir is required for the full and readout variants")
            cfg = load_config(args.training_dir / "config.yaml")
            checkpoint = args.training_dir / f"finetune_{args.variant}.pt"
        evaluate_readout(cfg, args.out_dir, args.variant, checkpoint, args.refs)


if __name__ == "__main__":
    main()
