"""Replay locked predictions, loss components and validation-constrained operating points."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import logit

from clas12_benchmarks.condensation import Cuts, event_loss, reconstruct
from clas12_benchmarks.data import file_sha256
from clas12_benchmarks.fm_reference.track_finding_metrics import event_mc_reconstruction_metrics
from clas12_benchmarks.hdf5_cohort import write_json
from clas12_benchmarks.oc_evaluation import METRICS, summarize


def replay(folder, lock):
    selection = json.loads((lock / "selection.json").read_text())
    cfg = json.loads((lock / "training.json").read_text())["config"]
    primary = Cuts(**selection["cuts"])
    best_f1 = max(
        selection["calibration_grid"],
        key=lambda point: (point["matched_track_f1"], point["mc_track_dice_mean"]),
    )
    operating_points = {"dice": primary, "maximum_validation_matched_f1": Cuts(**best_f1["cuts"])}
    for name, point in selection["constrained"].items():
        if point:
            operating_points[name] = Cuts(**point["cuts"])
    if any(r["cuts"]["signal"] > 0 for r in selection["calibration_grid"]):
        ungated = max(
            (r for r in selection["calibration_grid"] if r["cuts"]["signal"] == 0),
            key=lambda r: (r["mc_track_dice_mean"], r["matched_track_f1"]),
        )
        operating_points["ungated_validation_dice"] = Cuts(**ungated["cuts"])
    exact = json.loads((folder / "metrics.json").read_text())["gravnet_oc"]
    packets, loss_rows, support = [], [], []
    with np.load(folder / "predictions.npz") as raw:
        arrays = dict(raw)
    ids = np.column_stack([arrays["source_id"], arrays["original_ordinal"]])
    if len(np.unique(ids, axis=0)) != len(ids):
        raise ValueError("Duplicate evaluation event")
    for a, b in zip(arrays["offsets"][:-1], arrays["offsets"][1:], strict=True):
        truth, x, beta = (arrays[k][a:b] for k in ("truth", "x", "beta"))
        signal = arrays["signal"][a:b] if "signal" in arrays else None
        assigned, _ = reconstruct(x, beta, primary, signal)
        np.testing.assert_array_equal(assigned, arrays["prediction"][a:b])
        # Recompute event components from saved probabilities. Clipping protects rounded endpoints.
        logits = logit(np.clip(beta.astype(np.float64), 1e-12, 1 - 1e-12))
        output = torch.from_numpy(np.column_stack((x, logits)))
        components = event_loss(output, torch.from_numpy(truth), x.shape[1], cfg["q_min"])[:4].tolist()
        loss_rows.append([int((truth < 0).sum()), *components])
        for tid in np.unique(truth[truth >= 0]):
            members = truth == tid
            support.append(
                [int(members.sum()), float(beta[members].max()), float(np.mean(assigned[members] >= 0))]
            )
        packets.append((truth, x, beta, signal, arrays["provenance"][a:b]))
    measured = {}
    by_cut = {}
    overlay_bins = {}
    for cuts in dict.fromkeys(operating_points.values()):
        rows = []
        for truth, x, beta, signal, provenance in packets:
            assignment = reconstruct(x, beta, cuts, signal)[0]
            rows.append(event_mc_reconstruction_metrics(truth, assignment, provenance=provenance))
        summary = summarize(rows)
        by_cut[cuts] = {k: summary[k] for k in METRICS}
        if cuts == primary:
            for lo, hi in ((0, 100), (100, 150), (150, 200), (200, np.inf)):
                sample = [row for row in rows if lo <= row["n_overlay_only_points"] < hi]
                if sample:
                    sub = summarize(sample)
                    overlay_bins[str(lo)] = {"events": len(sample), **{k: sub[k] for k in METRICS}}
            for key in METRICS:
                if exact[key] is None:
                    assert summary[key] is None
                else:
                    np.testing.assert_allclose(summary[key], exact[key], rtol=0, atol=1e-12)
            counts = np.array(
                [
                    [r["mc_track_dice_sum"], r["n_true_tracks"], r["n_pred_tracks"], r["n_matched_tracks"]]
                    for r in rows
                ]
            )
    for name, cuts in operating_points.items():
        measured[name] = {"cuts": vars(cuts), "metrics": by_cut[cuts]}
    losses = np.asarray(loss_rows)
    loss_by_occupancy = {}
    for lo, hi in ((0, 100), (100, 150), (150, 200), (200, np.inf)):
        group = losses[(losses[:, 0] >= lo) & (losses[:, 0] < hi)]
        if len(group):
            loss_by_occupancy[str(lo)] = {
                "events": len(group),
                "mean_terms": group[:, 1:].mean(axis=0).tolist(),
            }
    sizes = np.asarray(support).reshape(-1, 3)
    seed_coverage = {}
    for lo, hi in ((4, 7), (7, 11), (11, np.inf)):
        sub = sizes[(sizes[:, 0] >= lo) & (sizes[:, 0] < hi)]
        if len(sub):
            seed_coverage[str(lo)] = {
                "tracks": len(sub),
                "above_beta": float((sub[:, 1] >= primary.beta).mean()),
                "mean_fraction_assigned": float(sub[:, 2].mean()),
            }
    return (
        {
            "operating_points": measured,
            "metrics_by_verified_overlay_count_lower_edge": overlay_bins,
            "unattained_on_validation": [k for k, v in selection["constrained"].items() if v is None],
            "terms": ["attraction", "repulsion", "seed", "background"],
            "loss_by_nontarget_occupancy": loss_by_occupancy,
            "eligible_track_seed_coverage_by_size": seed_coverage,
            "prediction_sha256": file_sha256(folder / "predictions.npz"),
        },
        ids,
        counts,
    )


def audit(root, locks, output):
    results, ids, counts = {}, {}, {}
    for name in ("native", "auxiliary"):
        results[name], ids[name], counts[name] = replay(root / name, locks / name)
    np.testing.assert_array_equal(ids["native"], ids["auxiliary"])
    np.testing.assert_array_equal(counts["native"][:, 1], counts["auxiliary"][:, 1])
    # Cluster paired resampling by clean simulated source. Overlay-level intervals
    # for the separate continuity roster use its full source lineage.
    groups, index = np.unique(ids["native"][:, 0], return_inverse=True)
    rng = np.random.default_rng(7127)
    draws = rng.integers(len(groups), size=(4000, len(groups)))

    def pooled(values):
        return np.bincount(index, weights=values, minlength=len(groups))[draws].sum(axis=1)

    numerator = pooled(counts["auxiliary"][:, 0] - counts["native"][:, 0])
    interval = np.quantile(numerator / pooled(counts["native"][:, 1]), [0.025, 0.975]).tolist()
    write_json(
        output,
        {
            "arms": results,
            "events": len(index),
            "signal_sources": len(groups),
            "resamples": len(draws),
            "paired_source_dice_difference_aux_minus_native_95": interval,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "locks", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--single", action="store_true", help="Replay one prediction directory and one lock")
    args = p.parse_args()
    if args.single:
        result, _, _ = replay(args.root, args.locks)
        write_json(args.output, result)
    else:
        audit(args.root, args.locks, args.output)
