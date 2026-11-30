"""Freeze complete tracking events from the qualified new CVT cluster publication."""

import argparse
from pathlib import Path

import numpy as np

from .data import file_sha256
from .fm_reference.track_eligibility import eligible_primary_labels
from .fm_reference.track_finding_metrics import cluster_provenance_from_hdf5
from .hdf5 import FORMAT_V2, ClusterSource
from .hdf5_cohort import publication, write_json

PLAN = "b5723c6fab827df42db48a2a6d9c165bb2f59ae4c587807dc8d16704b33ea579"
MANIFEST = "6dfc1d17ca15f67e7a9569952a589452961cd85eb0af0f1d7ce0de47fe25b1c3"
FIELDS = ("xyz", "primary_segment", "reco_segment", "background_only", "ownership", "origin_noise", "purity")


def check_release(contract):
    if (contract["format"], contract["plan_id"], contract["fingerprints"]["manifest.json"]) != (
        FORMAT_V2,
        PLAN,
        MANIFEST,
    ):
        raise ValueError("This study requires the qualified November 18 simulation cluster release")


def freeze(root, output, counts, seed, excluded=None):
    seen = set()
    splits = {}
    with publication(output) as stage:
        for role, count in counts.items():
            with ClusterSource(root, role) as source:
                check_release(source.contract)
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, ("train", "validation", "test").index(role)])
                )
                reserved = np.asarray((excluded or {}).get(role, ()), dtype=np.int64)
                if reserved.size:
                    pool = np.setdiff1d(np.arange(len(source)), reserved)
                    indices = rng.choice(pool, count, replace=False)
                else:
                    indices = rng.choice(len(source), count, replace=False)
                identities = source.identities(indices)
                rows = [None] * count
                audit = {
                    "short_primary": 0,
                    "pure_overlay": 0,
                    "contested": 0,
                    "eligible": 0,
                    "other_unowned": 0,
                    "other_unowned_with_mc_origin": 0,
                }
                for i in np.argsort(indices):
                    index = indices[i]
                    key = source.overlap_key(identities[index])
                    if key in seen:
                        raise ValueError(f"Duplicate physical event {key}")
                    seen.add(key)
                    data = source.read(index, ["clusters." + k for k in FIELDS])
                    xyz, raw, reco, bg, owner, origin_noise, purity = (data["clusters." + k] for k in FIELDS)
                    if not np.isfinite(xyz).all() or np.any(np.hypot(*xyz[:, :2].T) <= 0):
                        raise ValueError(f"Invalid cluster position at {role}:{index}")
                    truth = eligible_primary_labels(raw)
                    provenance = cluster_provenance_from_hdf5(
                        background_only=bg, ownership=owner, origin_noise=origin_noise, purity=purity
                    )
                    other = (raw < 0) & ~bg.astype(bool) & (owner != 2)
                    audit["short_primary"] += int(((raw >= 0) & (truth < 0)).sum())
                    audit["pure_overlay"] += int(bg.sum())
                    audit["contested"] += int((owner == 2).sum())
                    audit["eligible"] += int((truth >= 0).sum())
                    audit["other_unowned"] += int(other.sum())
                    audit["other_unowned_with_mc_origin"] += int((other & ~origin_noise.astype(bool)).sum())
                    rows[i] = xyz, truth.astype(np.int32), reco, provenance
                sizes = np.array([len(row[0]) for row in rows])
                path = stage / f"{role}.npz"
                columns = {
                    k: np.concatenate(v)
                    for k, v in zip(
                        ("xyz", "labels", "reco", "provenance"), zip(*rows, strict=True), strict=True
                    )
                }
                np.savez_compressed(
                    path,
                    **columns,
                    offsets=np.r_[0, sizes.cumsum()],
                    source_event_index=indices,
                    source_id=[identities[j]["source_id"] for j in indices],
                    original_ordinal=[identities[j]["original_ordinal"] for j in indices],
                )
                splits[role] = {
                    "contract": source.contract,
                    "events": count,
                    "excluded_indices": len(reserved),
                    "clusters": int(sizes.sum()),
                    "audit": audit,
                    "sha256": file_sha256(path),
                }
                print(role, count, int(sizes.sum()), flush=True)
        write_json(stage / "cohort.json", {"schema": "cvt_oc_min4_v1", "seed": seed, "splits": splits})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=7127)
    parser.add_argument("--exclude", type=Path, help="NPZ of reserved source indices keyed by split")
    for role, size in (("train", 12000), ("validation", 512), ("test", 768)):
        parser.add_argument("--" + role, type=int, default=size)
    args = parser.parse_args()
    excluded = {}
    if args.exclude:
        with np.load(args.exclude, allow_pickle=False) as prior:
            excluded = dict(prior)
    freeze(args.root, args.output, {k: getattr(args, k) for k in ("train", "validation", "test")}, args.seed, excluded)
