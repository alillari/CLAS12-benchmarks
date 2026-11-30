"""Show fixed quantiles of event tracking quality in detector and condensation space."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import itertools
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import linear_sum_assignment

from clas12_benchmarks.condensation import Cuts, reconstruct
from clas12_benchmarks.fm_reference.track_finding_metrics import event_mc_reconstruction_metrics


def aligned_colors(truth, pred):
    truth_ids = np.unique(truth[truth >= 0])
    pred_ids = np.unique(pred[pred >= 0])
    overlap = np.array([[(truth[pred == p] == t).sum() for t in truth_ids] for p in pred_ids])
    colors = {t: plt.get_cmap("tab10")(i % 10) for i, t in enumerate(truth_ids)}
    matched = {}
    if len(pred_ids) and len(truth_ids):
        sizes = np.array([(pred == p).sum() for p in pred_ids])[:, None]
        sizes = sizes + np.array([(truth == t).sum() for t in truth_ids])
        ii, jj = linear_sum_assignment(2 * overlap / sizes, maximize=True)
        matched = {pred_ids[i]: colors[truth_ids[j]] for i, j in zip(ii, jj, strict=True) if overlap[i, j]}
    return colors, matched


def draw(ax, xy, labels, colors):
    neg = labels < 0
    ax.scatter(*xy[neg].T, s=9, c="#b8bfc5", alpha=0.65, linewidths=0)
    for label in np.unique(labels[~neg]):
        ax.scatter(*xy[labels == label].T, s=22, color=colors.get(label, "#5c3a63"), linewidths=0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def plot(cache, predictions, lock, output):
    cuts = Cuts(**json.loads(lock.read_text())["cuts"])
    with np.load(cache) as src, np.load(predictions) as pred:
        for key in ("source_id", "original_ordinal", "offsets"):
            np.testing.assert_array_equal(src[key], pred[key])
        np.testing.assert_array_equal(src["labels"], pred["truth"])
        scores, indices = [], []
        offsets = pred["offsets"]
        truth, predicted, x, beta, xyz = (
            pred["truth"],
            pred["prediction"],
            pred["x"],
            pred["beta"],
            src["xyz"],
        )
        signal = pred.get("signal", None)
        for i, (a, b) in enumerate(itertools.pairwise(offsets)):
            m = event_mc_reconstruction_metrics(truth[a:b], predicted[a:b])
            if m["n_true_tracks"]:
                scores.append(m["mc_track_dice_sum"] / m["n_true_tracks"])
                indices.append(i)
        order = np.argsort(scores, kind="stable")
        fig, axes = plt.subplots(3, 3, figsize=(10.8, 9.2), layout="constrained")
        for row, fraction in enumerate((0.1, 0.5, 0.9)):
            j = order[round((len(order) - 1) * fraction)]
            i = indices[j]
            a, b = offsets[i : i + 2]
            y, p = truth[a:b], predicted[a:b]
            truth_colors, pred_colors = aligned_colors(y, p)
            assignment, seeds = reconstruct(
                x[a:b], beta[a:b], cuts, signal[a:b] if signal is not None else None
            )
            np.testing.assert_array_equal(assignment, p)
            draw(axes[row, 0], xyz[a:b, :2], y, truth_colors)
            for col, labels, colors in ((1, y, truth_colors), (2, p, pred_colors)):
                ax = axes[row, col]
                draw(ax, x[a:b, :2], labels, colors)
                if seeds:
                    ax.scatter(
                        *x[a:b][seeds, :2].T,
                        s=100,
                        marker="*",
                        facecolors="none",
                        edgecolors="#222",
                        linewidths=1,
                    )
            axes[row, 0].set_ylabel(
                f"{int(100 * fraction)}th percentile\nEvent Dice {scores[j]:.2f}\nDetector y (cm)"
            )
            axes[row, 1].set_ylabel("OC 2")
            if row == 2:
                for ax, label in zip(axes[row], ("Detector x (cm)", "OC 1", "OC 1"), strict=True):
                    ax.set_xlabel(label)
        for ax, title in zip(
            axes[0],
            ("Measured cluster centers", "OC space · eligible truth", "OC space · decoded tracks"),
            strict=True,
        ):
            ax.set_title(title, fontsize=12)
        fig.suptitle("Held-out CVT events in detector and condensation space", fontsize=16)
        handles = [
            Line2D([], [], marker=".", linestyle="", color="#b8bfc5", label="Non-target or unassigned"),
            Line2D([], [], marker="o", linestyle="", color="#5c3a63", label="Unmatched candidate"),
            Line2D(
                [], [], marker="*", linestyle="", markerfacecolor="none", color="#222", label="Selected seed"
            ),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
        fig.savefig(output, dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "predictions", "lock", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    plot(args.cache, args.predictions, args.lock, args.output)
