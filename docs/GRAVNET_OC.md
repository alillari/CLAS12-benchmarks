# GravNet Object Condensation for CVT tracking

This benchmark assigns complete first-pass BST/BMT clusters to eligible injected trajectories. A measurement can remain unassigned. The model consumes cluster centers, and the decoder uses only learned coordinates, condensation confidence and an optional signal probability.

## Reproduce the study

Install the tracking, HDF5 and plotting extras in a PyTorch environment. Set the paths below to the qualified dataset and a new run directory. The environment variable `PYTHONPATH=src` works from the repository root.

```bash
export PYTHONPATH=src
DATA=/path/to/cvt_alex_new_simulation_20261118_001/cluster
RUN=/absolute/path/to/new/experiment
python -m clas12_benchmarks.oc_data "$DATA" "$RUN/cohort"
python -m unittest discover -s tests -p 'test_condensation*.py'
python -m clas12_benchmarks.oc_study overfit --cache "$RUN/cohort" --output "$RUN/overfit"
for phase in pilot main; do
    python -m clas12_benchmarks.oc_study "$phase" --cache "$RUN/cohort" --device cuda --output "$RUN/$phase/native"
    python -m clas12_benchmarks.oc_study "$phase" --cache "$RUN/cohort" --device cuda --auxiliary --output "$RUN/$phase/auxiliary"
done
```

The freezer checks the format, plan and manifest SHA-256, ensures physical signal-file/ordinal uniqueness, and records the native source and event ordinal for every row. It draws independently without replacement from each published split. The training, validation and test rosters have 12,000, 512 and 768 events. Fit jobs on a518 received only the training and validation arrays. All input rows retain their native order. The test entry point verifies the validation lock's checkpoint and cohort digests.

```bash
for arm in native auxiliary; do
    python -m clas12_benchmarks.oc_study test --cache "$RUN/cohort" --device cuda \
        --lock "$RUN/main/$arm" --output "$RUN/test/$arm"
done
python scripts/audit_oc_predictions.py --root "$RUN/test" --locks "$RUN/main" --output "$RUN/test-audit.json"
```

The optional reference test imports `object-condensation==1.1.0`. The benchmark can train using stock PyTorch. `configs/gravnet_oc_cluster_v2.json` sets model dimensions, decoder grids and training budgets. Each fit writes a checkpoint, resolved configuration, loss history, data hash and resource measurements. Evaluation saves the selected cuts, complete scan, operating points at fixed validation purity/completeness, predictions with event identities, metrics and a diagnostic plot. `scripts/compare_oc_continuity.py` applies locks to the published 256-event v2 roster from the separate FM finder study.

## Loss and reconstruction

For an event with $N$ clusters, the highest-logit member of each eligible track $k$ is its condensation point $a_k$. Its charge is $q=\operatorname{atanh}(\beta)^2+q_{\min}$. The attraction sums $q_i q_{a_k}d_{ik}^2$ over members and repulsion sums $q_i q_{a_k}\max(0,1-d_{ik})$ over all other clusters, including background. Each potential sum is divided by $N$. The remaining native terms are mean $1-\beta_{a_k}$ over tracks and mean $\beta$ over non-target clusters. Each event has equal batch weight. Empty sums contribute zero. A background-only event trains background suppression. A longer track contributes more attractive pairs than a shorter one. Every eligible track has equal weight in the positive seed term.

For logits $l$, the implementation evaluates $\operatorname{atanh}(\sigma(l))=\tfrac12\operatorname{softplus}(l+\log 2)$ to retain finite charges and derivatives when sigmoid rounds to one. Seed ranking uses detached logits. All selected coordinates and charges participate in backpropagation. Condensation uses $K N$ distances per event plus coordinate differences. GravNet builds exact event-local neighborhoods in query chunks and has quadratic distance arithmetic in event occupancy.

A single learned three-dimensional space serves both attraction and repulsion. Both arms use the same graph encoder. The auxiliary arm adds one output and a per-event mean binary cross-entropy for eligible membership, weighted by 0.5. Both still train the native background confidence and repulsive terms. Seeds are visited in descending confidence with ties resolved by native row order. A seed claims available measurements within the configured Euclidean radius and optional signal cut. An undersized candidate releases all its measurements. Accepted candidates have at least four clusters and exclusive membership. A seed threshold applies only to candidate centers. The procedure requires no event multiplicity or truth.

## Operating points and denominators

The first 128 validation events calibrate inference. Each arm maximizes pooled mean track Dice, breaking ties by matched-track F1 and then grid order. The remaining 384 validation events assess that decision. A curve connects beta thresholds at *fixed* radius and signal cut. The full discrete set is a family of operating curves. Pooled hit purity/completeness measure association quality on the evaluator's one-to-one maximum-Dice matching. Unrecovered truth tracks contribute zero Dice. Accepted track precision, efficiency and F1 use separate one-to-one matching with minimum IoU, purity and efficiency all 0.5. Every unmatched candidate contributes to the unmatched fraction. A coherent overlay trajectory can therefore count as unmatched under this injected-primary benchmark.

The headless evaluation reuses the vendored FM metric implementation. Native cluster provenance constrains overlay-only contamination independently of eligible membership. `scripts/audit_oc_predictions.py` reconstructs every assignment from the saved coordinates and confidences, checks the reported score, applies the separately locked constrained cuts, and tabulates seed survival by track size and objective components by non-target occupancy. The latter recovers logits from saved probabilities with clipping at rounded endpoints. Training histories use the original logits.

The longer validation-selected auxiliary fit can be reproduced with the following commands. It continues its own supervised main checkpoint, resets AdamW and uses a lower peak learning rate. A final forward pass on the continuity archive verifies the plan, event IDs, original cluster rows, truth labels and native assignments before comparing stored FM outputs to freshly decoded OC predictions.

```bash
python -m clas12_benchmarks.oc_study refine --auxiliary --cache "$RUN/cohort" --device cuda \
    --parent "$RUN/main/auxiliary" --output "$RUN/refine/auxiliary"
python -m clas12_benchmarks.oc_study test --cache "$RUN/cohort" --device cuda \
    --lock "$RUN/refine/auxiliary" --output "$RUN/test/refined"
python scripts/plot_oc_events.py --cache "$RUN/cohort/test.npz" \
    --predictions "$RUN/test/refined/predictions.npz" --lock "$RUN/refine/auxiliary/selection.json" \
    --output "$RUN/test/events.png"
```

For an event with measured cluster centers in native order, the standalone inference API accepts an array with shape `(n_clusters, 3)` in cm. It returns one integer label per input cluster and the native rows of the accepted seeds. Unassigned clusters have label −1.

```python
from clas12_benchmarks.condensation import Cuts
from clas12_benchmarks.oc_study import load_finder, predict_clusters

model, fit, lock = load_finder("path/to/refine/auxiliary", device="cpu")
labels, seed_rows = predict_clusters(model, xyz_cm, fit["scales"], Cuts(**lock["cuts"]))
```
