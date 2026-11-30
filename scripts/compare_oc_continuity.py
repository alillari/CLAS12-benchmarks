"""Deploy validation-locked OC on the November audit's exact v2 continuity events."""

import argparse
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from clas12_benchmarks.condensation import Cuts, reconstruct
from clas12_benchmarks.data import file_sha256
from clas12_benchmarks.fm_reference.track_finding_metrics import (
    cluster_provenance_from_hdf5,
    event_mc_reconstruction_metrics,
)
from clas12_benchmarks.graph_noise import Split, normalized
from clas12_benchmarks.hdf5_cohort import write_json
from clas12_benchmarks.oc_data import MANIFEST, PLAN
from clas12_benchmarks.oc_evaluation import summarize
from clas12_benchmarks.oc_study import infer, load_finder


def join(geometry, archive):
    """Restore native row order and verify every event, label and previous assignment."""
    if (
        geometry.attrs["dataset_plan_id"],
        geometry.attrs["source_manifest_sha256"],
        archive.attrs["plan"],
        archive.attrs["source_manifest_sha256"],
        archive.attrs["split"],
    ) != (PLAN, MANIFEST, PLAN, MANIFEST, "test"):
        raise ValueError("The archived populations must be test events from the pinned release")
    events = geometry["events"]
    clusters = geometry["clusters"]
    rows = np.flatnonzero(events["split"].asstr()[:] == "test")
    if not np.all(events["data_split"].asstr()[:][rows] == "test"):
        raise ValueError("Geometry roster uses a different native split")
    identity = {key: archive[key][:] for key in ("source_id", "original_ordinal", "source_event_index")}
    for key, values in identity.items():
        np.testing.assert_array_equal(events[key][:][rows], values)
    np.testing.assert_array_equal(
        events["signal_sha256"].asstr()[:][rows], archive["signal_sha256"].asstr()[:]
    )
    np.testing.assert_array_equal(
        events["background_sha256"].asstr()[:][rows], archive["background_sha256"].asstr()[:]
    )
    np.testing.assert_array_equal(events["background_frames"][:][rows], archive["background_frames"][:])
    xyz, labels, provenance, reco, reorder = [], [], [], [], []
    offsets = archive["offsets"][:]
    geo_offsets = events["offsets"][:]
    for i, pos in enumerate(rows):
        a, b = offsets[i : i + 2]
        start, end = geo_offsets[pos : pos + 2]
        order = archive["row"][a:b]
        np.testing.assert_array_equal(order, clusters["row"][start:end])
        np.testing.assert_array_equal(np.sort(order), np.arange(end - start))
        np.testing.assert_array_equal(clusters["track"][start:end], archive["track"][a:b])
        np.testing.assert_array_equal(
            clusters["reco_segment"][start:end], archive["coatjava_assignment"][a:b]
        )
        inv = np.argsort(order)
        xyz.append(clusters["xyz"][start:end][inv])
        labels.append(archive["track"][a:b][inv])
        reco.append(archive["coatjava_assignment"][a:b][inv])
        provenance.append(
            cluster_provenance_from_hdf5(
                background_only=clusters["background_only"][start:end][inv],
                ownership=clusters["ownership"][start:end][inv],
                origin_noise=clusters["origin_noise"][start:end][inv],
            )
        )
        reorder.append(inv + a)
    arrays = dict(
        xyz=np.concatenate(xyz),
        labels=np.concatenate(labels),
        reco=np.concatenate(reco),
        provenance=np.concatenate(provenance),
        offsets=offsets,
        **identity,
    )
    indices = np.concatenate(reorder)
    previous = {key: group["dice_assignment"][:][indices] for key, group in archive["fits"].items()}
    previous["COATJAVA"] = arrays["reco"]
    return arrays, previous


def compare(geometry, continuity, locks, cohort, output):
    output.mkdir(parents=True, exist_ok=False)
    with h5py.File(geometry) as geo, h5py.File(continuity) as archive:
        data, predictions = join(geo, archive)
        overlay = archive["background_sha256"].asstr()[:]
    summaries = {}
    counts = {}
    weights = {}
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        np.savez(cache / "test.npz", **data)
        split = Split(cache, {"splits": {"test": {"sha256": file_sha256(cache / "test.npz")}}}, "test")
        for lock in locks:
            model, r, sel = load_finder(lock)
            if sel["cohort_sha256"] != file_sha256(cohort):
                raise ValueError("Finder was fitted on a different event roster")
            features = normalized(split.features(None), r["scales"])
            events, _ = infer(model, split, features, np.arange(len(split.sizes)), 12, torch.device("cpu"))
            cuts = Cuts(**sel["cuts"])
            name = "OC_auxiliary" if model.auxiliary else "OC_native"
            if r["phase"] == "refine":
                name += "_refined"
            if name in predictions:
                raise ValueError(f"Duplicate OC fit name {name}")
            predictions[name] = np.concatenate(
                [reconstruct(e["x"], e["beta"], cuts, e["signal"])[0] for e in events]
            )
            weights[name] = {
                "checkpoint_sha256": sel["checkpoint_sha256"],
                "cuts": sel["cuts"],
                "validation_lock_sha256": file_sha256(lock / "selection.json"),
            }
    for key, prediction in predictions.items():
        event_rows = [
            event_mc_reconstruction_metrics(
                data["labels"][a:b], prediction[a:b], provenance=data["provenance"][a:b]
            )
            for a, b in zip(data["offsets"][:-1], data["offsets"][1:], strict=True)
        ]
        summaries[key] = summarize(event_rows)
        counts[key] = np.array([row["mc_track_dice_sum"] for row in event_rows])
    # Preserve acquired-background correlations by resampling entire overlay files.
    groups = np.unique(overlay)
    rng = np.random.default_rng(7127)
    draws = rng.integers(len(groups), size=(4000, len(groups)))
    true_counts = np.array([row["n_true_tracks"] for row in event_rows])

    def pooled(values):
        sums = np.array([values[overlay == group].sum() for group in groups])
        return sums[draws].sum(axis=1)

    denominator = pooled(true_counts)
    contrasts = {}
    for oc in weights:
        for k in ("A_10000", "B_10000", "D_10000", "D_100000", "COATJAVA"):
            values = pooled(counts[oc] - counts[k]) / denominator
            contrasts[f"{oc}_minus_{k}"] = np.quantile(values, [0.025, 0.975]).tolist()
    np.savez_compressed(
        output / "assignments.npz",
        **predictions,
        truth=data["labels"],
        offsets=data["offsets"],
        source_id=data["source_id"],
        original_ordinal=data["original_ordinal"],
    )
    write_json(
        output / "comparison.json",
        {
            "summaries": summaries,
            "weights": weights,
            "cohort_sha256": file_sha256(cohort),
            "geometry_sha256": file_sha256(geometry),
            "continuity_sha256": file_sha256(continuity),
            "overlay_files": len(groups),
            "paired_overlay_dice_intervals": contrasts,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("geometry", "continuity", "cohort", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--lock", type=Path, action="append", required=True)
    a = parser.parse_args()
    compare(a.geometry, a.continuity, a.lock, a.cohort, a.output)
