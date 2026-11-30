"""Validation calibration and locked scoring for condensation tracking."""

from dataclasses import asdict
from itertools import product
from time import perf_counter

import numpy as np

from .condensation import Cuts, reconstruct
from .finding_evaluation import FindingEvaluation, contract
from .fm_reference.track_finding_metrics import event_mc_reconstruction_metrics

EVALUATOR = FindingEvaluation(settings=contract(new_run=True))
METRICS = (
    "mc_track_dice_mean",
    "mc_hit_purity_global",
    "mc_hit_completeness_global",
    "mc_hit_f1_global",
    "track_efficiency_global",
    "track_purity_global",
    "matched_track_f1",
    "unmatched_predicted_fraction_global",
    "split_rate_global",
    "merge_rate_global",
    "matched_iou_mean_global",
    "mc_bg_contamination_global",
)


def summarize(rows):
    summary = EVALUATOR.summarize(rows)
    denominator = summary["n_true_tracks"] + summary["n_pred_tracks"]
    summary["matched_track_f1"] = 2 * summary["n_matched_tracks"] / denominator if denominator else None
    return summary


def score(events, cuts=None, groups=False):
    rows, assignments, seeds = [], [], []
    decode_time = 0.0
    for event in events:
        if cuts is None:
            pred, selected = event["reco"], []
        else:
            start = perf_counter()
            pred, selected = reconstruct(event["x"], event["beta"], cuts, event.get("signal"))
            decode_time += perf_counter() - start
        rows.append(event_mc_reconstruction_metrics(event["truth"], pred, provenance=event["provenance"]))
        assignments.append(pred)
        seeds.append(selected)
    result = summarize(rows)
    if groups:
        result["decoder_seconds"] = decode_time
        result["groups"] = {}
        for start, stop in ((0, 100), (100, 150), (150, 200), (200, 1000000)):
            sample = [r for r in rows if start <= r["n_background_points"] < stop]
            if sample:
                result["groups"][f"nontarget_clusters_{start}_{stop}"] = summarize(sample)
        for n in sorted({r["n_true_tracks"] for r in rows}):
            result["groups"][f"eligible_tracks_{n}"] = summarize([r for r in rows if r["n_true_tracks"] == n])
    return result, assignments, seeds


def calibrate(events, cfg, auxiliary, role):
    if role != "validation":
        raise ValueError("Threshold calibration requires validation")
    grid = []
    for beta, radius, signal in product(
        cfg["beta_grid"], cfg["radius_grid"], cfg["signal_grid"] if auxiliary else [0.0]
    ):
        cuts = Cuts(beta, radius, signal, cfg["min_size"])
        metrics = score(events, cuts)[0]
        grid.append(dict(cuts=asdict(cuts), **{k: metrics[k] for k in METRICS}))

    def rank(row):
        return tuple(row[k] if row[k] is not None else -1 for k in ("mc_track_dice_mean", "matched_track_f1"))

    best = max(grid, key=rank)
    fixed = {}
    for metric, maximize in (
        ("mc_hit_purity_global", "mc_hit_completeness_global"),
        ("mc_hit_completeness_global", "mc_hit_purity_global"),
        ("track_purity_global", "track_efficiency_global"),
        ("track_efficiency_global", "track_purity_global"),
    ):
        for target in (0.8, 0.9):
            passing = [
                r for r in grid if r[metric] is not None and r[metric] >= target and r[maximize] is not None
            ]
            fixed[f"{metric}_at_least_{target}"] = (
                max(passing, key=lambda r: r[maximize]) if passing else None
            )
    return {"cuts": best["cuts"], "calibration_grid": grid, "constrained": fixed}


def plot(events, assignments, seeds, calibration, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    # Fixed roster rows avoid selecting attractive examples by model performance.
    for i, event in enumerate(events[:2]):
        xy = event["x"][:, :2]
        for column, labels in enumerate((event["truth"], assignments[i])):
            ax = axes[i, column]
            ax.scatter(*xy[labels < 0].T, s=9, color="0.78")
            for label in np.unique(labels[labels >= 0]):
                ax.scatter(*xy[labels == label].T, s=20)
            if seeds[i]:
                ax.scatter(*xy[seeds[i]].T, marker="*", s=85, facecolors="none", edgecolors="black")
            ax.set(
                xlabel="OC coordinate 1",
                ylabel="OC coordinate 2",
                aspect="equal",
                title=f"Event {i + 1} · " + ("eligible truth" if column == 0 else "reconstructed tracks"),
            )
    grid = calibration["calibration_grid"]
    for cuts_signal in sorted({r["cuts"]["signal"] for r in grid}):
        for radius in sorted({r["cuts"]["radius"] for r in grid}):
            rows = sorted(
                (r for r in grid if r["cuts"]["signal"] == cuts_signal and r["cuts"]["radius"] == radius),
                key=lambda r: r["cuts"]["beta"],
            )
            for ax, x, y in (
                (axes[0, 2], "track_efficiency_global", "track_purity_global"),
                (axes[1, 2], "mc_hit_completeness_global", "mc_hit_purity_global"),
            ):
                ax.plot(
                    [r[x] for r in rows], [r[y] for r in rows], ".-", label=f"r={radius}, s={cuts_signal}"
                )
    axes[0, 2].set(
        xlabel="Matched-track recall", ylabel="Matched-track precision", title="Calibration operating points"
    )
    axes[1, 2].set(xlabel="Pooled hit completeness", ylabel="Pooled hit purity")
    axes[1, 2].legend(fontsize=7, loc="best")
    fig.savefig(path, dpi=160)
    plt.close(fig)
