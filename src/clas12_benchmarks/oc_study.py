"""Fit A/B on the pinned release, calibrate on validation, or score a locked checkpoint."""

import argparse
import json
import math
import platform
import resource
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .condensation import Cuts, GravNetOC, batch_loss, reconstruct
from .data import file_sha256
from .graph_noise import Split, normalized, train_batches
from .hdf5_cohort import write_json
from .oc_data import check_release
from .oc_evaluation import EVALUATOR, calibrate, plot, score


def load_role(root, receipt, role):
    if receipt["schema"] != "cvt_oc_min4_v1":
        raise ValueError("Expected frozen primary-min4 OC cohort")
    check_release(receipt["splits"][role]["contract"])
    if receipt["splits"][role]["contract"]["split"] != role:
        raise ValueError("Split identity mismatch")
    return Split(root, receipt, role)


@torch.no_grad()
def infer(model, data, features, indices, batch, device):
    model.eval()
    events = []
    start = perf_counter()
    for offset in range(0, len(indices), batch):
        members = indices[offset : offset + batch]
        points, mask, _ = data.batch(members, features, device, False)
        output = model(points, mask)
        d = model.dimensions
        output[..., d:] = output[..., d:].sigmoid()
        output = output.cpu().numpy()
        for values, i in zip(output, members, strict=True):
            a, b = data.offsets[i : i + 2]
            values = values[: b - a]
            events.append(
                {
                    "x": values[:, :d],
                    "beta": values[:, d],
                    "signal": values[:, -1] if model.auxiliary else None,
                    "truth": data.rows["labels"][a:b],
                    "provenance": data.rows["provenance"][a:b],
                    "reco": data.rows["reco"][a:b],
                    "source_id": int(data.rows["source_id"][i]),
                    "original_ordinal": int(data.rows["original_ordinal"][i]),
                }
            )
    return events, perf_counter() - start


def report(events, seconds, cuts, calibration, folder, device, model):
    result, assignments, seeds = score(events, cuts, groups=True)
    baseline = score(events, groups=True)[0]
    # Inputs already reside in RAM. Forward timing includes batching and device transfer.
    clusters = sum(len(e["truth"]) for e in events)
    run = {
        "forward_seconds": seconds,
        "events": len(events),
        "clusters": clusters,
        "inference_clusters_per_second": clusters / (seconds + result["decoder_seconds"]),
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else None,
    }
    diagnostics = {}
    for name, condition in (("eligible", lambda y: y >= 0), ("nontarget", lambda y: y < 0)):
        b = np.concatenate([e["beta"][condition(e["truth"])] for e in events])
        diagnostics[name + "_beta_q10_q50_q90"] = np.quantile(b, [0.1, 0.5, 0.9]).tolist() if len(b) else []
    cp_beta = [
        float(e["beta"][e["truth"] == tid].max())
        for e in events
        for tid in np.unique(e["truth"][e["truth"] >= 0])
    ]
    diagnostics["true_object_max_beta_q10_q50_q90"] = (
        np.quantile(cp_beta, [0.1, 0.5, 0.9]).tolist() if cp_beta else []
    )
    diagnostics["coordinate_std"] = np.concatenate([e["x"] for e in events]).std(axis=0).tolist()
    write_json(
        folder / "metrics.json",
        {
            "gravnet_oc": result,
            "coatjava": baseline,
            "resources": run,
            "diagnostics": diagnostics,
            "evaluation": EVALUATOR.metadata(),
        },
    )
    columns = {
        k: np.concatenate([e[k] for e in events]) for k in ("x", "beta", "truth", "provenance", "reco")
    }
    if model.auxiliary:
        columns["signal"] = np.concatenate([e["signal"] for e in events])
    np.savez_compressed(
        folder / "predictions.npz",
        **columns,
        prediction=np.concatenate(assignments),
        offsets=np.r_[0, np.cumsum([len(r) for r in assignments])],
        source_id=[e["source_id"] for e in events],
        original_ordinal=[e["original_ordinal"] for e in events],
    )
    plot(events, assignments, seeds, calibration, folder / "condensation.png")
    return result


def train(args, cfg, receipt, device):
    phase = cfg[args.phase]
    train = load_role(args.cache, receipt, "train")
    n, steps, batch = (phase[k] for k in ("events", "steps", "batch"))
    if not 0 < n <= len(train.sizes):
        raise ValueError("Insufficient training events")
    raw = train.features(n)
    scales = {"eta": max(1e-6, float(abs(raw[:, 0]).max())), "radius": float(raw[:, 3].max())}
    features = normalized(raw, scales)
    torch.manual_seed(cfg["seed"])
    model = GravNetOC(phase["graph"], cfg["dimensions"], args.auxiliary).to(device)
    parent = None
    if args.parent:
        receipt_path = args.parent / "training.json"
        parent = json.loads(receipt_path.read_text())
        weights_path = args.parent / "model.pt"
        if (
            parent["checkpoint_sha256"] != file_sha256(weights_path)
            or parent["phase"] != "main"
            or parent["auxiliary"] != args.auxiliary
            or parent["cohort_sha256"] != file_sha256(args.cache / "cohort.json")
            or parent["graph"] != phase["graph"]
            or parent["scales"] != scales
            or parent["train_events"] != n
            or parent["config"]["q_min"] != cfg["q_min"]
            or parent["config"]["dimensions"] != cfg["dimensions"]
        ):
            raise ValueError("Refinement must continue the matching main fit on the same training roster")
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True)["weights"])
    weights = next(model.parameters()).new_tensor(
        [1.0, 1.0, 1.0, cfg["background_weight"], cfg["auxiliary_weight"]]
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=phase["lr"], weight_decay=cfg["weight_decay"])
    history, totals, draws = [], np.zeros(5), 0
    batches = train_batches(train, n, batch, cfg["seed"] + int(parent is not None))
    start = perf_counter()
    for step in range(1, steps + 1):
        warm = min(100, max(1, steps // 10))
        factor = (
            step / warm
            if step <= warm
            else 0.05 + 0.95 * (1 + math.cos(math.pi * (step - warm) / (steps - warm))) / 2
        )
        for group in optimizer.param_groups:
            group["lr"] = phase["lr"] * factor
        members = next(batches)
        points, mask, labels = train.batch(members, features, device, False)
        out = model(points, mask)
        terms = batch_loss(out, mask, labels, cfg["dimensions"], cfg["q_min"])
        loss = terms @ weights
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        totals += terms.detach().cpu().numpy()
        draws += len(members)
        if step % 100 == 0 or step == steps:
            last = history[-1]["step"] if history else 0
            history.append(
                {
                    "step": step,
                    "mean_terms": (totals / (step - last)).tolist(),
                    "seconds": perf_counter() - start,
                }
            )
            totals[:] = 0
            print(step, history[-1]["mean_terms"], flush=True)
    record = {
        "phase": args.phase,
        "graph": phase["graph"],
        "auxiliary": args.auxiliary,
        "scales": scales,
        "config": cfg,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "training_draws": draws,
        "train_events": n,
        "steps": steps,
        "training_seconds": perf_counter() - start,
        "history": history,
        "training_peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else None,
        "cohort_sha256": file_sha256(args.cache / "cohort.json"),
        "torch_version": str(torch.__version__),
        "python": platform.python_version(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        "loss_term_order": ["attraction", "repulsion", "seed", "background", "auxiliary"],
    }
    record["parent_checkpoint_sha256"] = parent["checkpoint_sha256"] if parent else None
    record["cumulative_steps"] = steps + (parent["steps"] if parent else 0)
    record["cumulative_draws"] = draws + (parent["training_draws"] if parent else 0)
    record["cumulative_training_seconds"] = record["training_seconds"] + (
        parent["training_seconds"] if parent else 0
    )
    torch.save({"weights": model.state_dict(), "record": record}, args.output / "model.pt")
    record["checkpoint_sha256"] = file_sha256(args.output / "model.pt")
    write_json(args.output / "training.json", record)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if args.phase == "overfit":
        events, seconds = infer(model, train, features, np.arange(n), batch, device)
        result = score(events, Cuts())[0]
        write_json(args.output / "overfit.json", {"cuts": asdict(Cuts()), "metrics": result})
        print("training Dice at prespecified cuts", result["mc_track_dice_mean"], flush=True)
        return
    val = load_role(args.cache, receipt, "validation")
    events, seconds = infer(
        model, val, normalized(val.features(None), scales), np.arange(len(val.sizes)), batch, device
    )
    k = cfg["calibration_events"]
    if not 0 < k < len(events):
        raise ValueError("Need distinct calibration and validation reporting events")
    calibration_cfg = dict(cfg)
    if args.phase in ("main", "refine"):
        for key in ("beta_grid", "radius_grid", "signal_grid"):
            calibration_cfg[key] = cfg.get("main_" + key, cfg[key])
    selection = calibrate(events[:k], calibration_cfg, args.auxiliary, "validation")
    selection.update(
        checkpoint_sha256=record["checkpoint_sha256"],
        cohort_sha256=record["cohort_sha256"],
        calibration_events=k,
        report_role="validation",
        report_start=k,
    )
    write_json(args.output / "selection.json", selection)
    # Time the reporting population directly after the calibration pass warms the model.
    sample, seconds = infer(
        model, val, normalized(val.features(None), scales), np.arange(k, len(events)), batch, device
    )
    metrics = report(sample, seconds, Cuts(**selection["cuts"]), selection, args.output, device, model)
    print("validation Dice", metrics["mc_track_dice_mean"], flush=True)


def load_finder(lock, device="cpu"):
    """Load a validation-locked finder for unlabeled cluster centers."""
    lock = Path(lock)
    selection = json.loads((lock / "selection.json").read_text())
    checkpoint = lock / "model.pt"
    if file_sha256(checkpoint) != selection["checkpoint_sha256"]:
        raise ValueError("Validation lock does not match checkpoint")
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    r = saved["record"]
    if r["cohort_sha256"] != selection["cohort_sha256"]:
        raise ValueError("Checkpoint was fitted on a different cohort")
    model = GravNetOC(r["graph"], r["config"]["dimensions"], r["auxiliary"]).to(device)
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, r, selection


@torch.inference_mode()
def predict_clusters(model, xyz, scales, cuts):
    """Return exclusive track labels and seed rows from measured xyz in cm."""
    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite xyz cluster centers with shape (N, 3)")
    x, y, z = xyz.T
    radius = np.hypot(x, y)
    if np.any(radius <= 0):
        raise ValueError("Cluster center must have positive transverse radius")
    raw = np.column_stack((np.arcsinh(z / radius), x / radius, y / radius, radius))
    device = next(model.parameters()).device
    features = torch.from_numpy(normalized(raw, scales)).to(device)[None]
    mask = torch.ones(features.shape[:2], dtype=torch.bool, device=device)
    output = model(features, mask)[0]
    d = model.dimensions
    coordinates = output[:, :d].cpu().numpy()
    scores = output[:, d:].sigmoid().cpu().numpy()
    return reconstruct(coordinates, scores[:, 0], cuts, scores[:, 1] if model.auxiliary else None)


def locked_test(args, receipt, device):
    model, r, selection = load_finder(args.lock, device)
    if file_sha256(args.cache / "cohort.json") != selection["cohort_sha256"]:
        raise ValueError("Test population differs from the validation lock")
    data = load_role(args.cache, receipt, "test")
    features = normalized(data.features(None), r["scales"])
    batch = r["config"][r["phase"]]["batch"]
    infer(model, data, features, np.arange(min(batch, len(data.sizes))), batch, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    events, seconds = infer(model, data, features, np.arange(len(data.sizes)), batch, device)
    report(events, seconds, Cuts(**selection["cuts"]), selection, args.output, device, model)
    write_json(
        args.output / "test_lock.json",
        {
            "selection_sha256": file_sha256(args.lock / "selection.json"),
            "checkpoint_sha256": selection["checkpoint_sha256"],
            "cohort_sha256": selection["cohort_sha256"],
            "role": "test",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("overfit", "pilot", "main", "refine", "test"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/gravnet_oc_cluster_v2.json"))
    p.add_argument("--auxiliary", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--lock", type=Path)
    p.add_argument("--parent", type=Path)
    args = p.parse_args()
    if (args.phase == "refine") != (args.parent is not None):
        p.error("--parent is required exactly for refine")
    if (args.phase == "test") != (args.lock is not None):
        p.error("--lock is required exactly for test")
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = json.loads((args.cache / "cohort.json").read_text())
    if args.phase == "test":
        locked_test(args, receipt, torch.device(args.device))
    else:
        train(args, json.loads(args.config.read_text()), receipt, torch.device(args.device))
