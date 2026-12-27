# Orange 3 demo — King County EV charging

These files are produced by `python -m uv run python scripts/run_pipeline.py --stage orange`.
Do not edit them by hand. Every file has 494 rows, one per census tract; tract 9901 is water only and is dropped.

| File | Use | Values | Class | Meta |
|---|---|---|---|---|
| `classification_all.tab` | Test & Score | 14 demand features, after log1p, **not scaled** | `has_public_charger` (yes 217 / no 277) | GEOID, tract_name |
| `classification_selected.tab` | Test & Score | 5 RFE-selected demand features | same | same |
| `clustering_all.tab` | k-Means / Hierarchical / DBSCAN | 20 features as **z-scores**, the same input as Python | — | GEOID, tract_name, python_kmeans_cluster, python_profile |
| `clustering_selected.tab` | same | 15 features after the variance and correlation filters | — | same |

The 5 selected classification features are renter_share, multiunit_share, poi_parking_density, poi_office_density and pop_density.

Classification uses **demand features only**. The supply columns (stations, ports, distances) define the target, so they are left out to avoid leakage.

## 1. Classification workflow

```
File (classification_selected.tab) ─┬─> Rank (Information Gain, gain ratio)   [optional: compare with Python MI ranking]
                                    └─> Test & Score ──> Confusion Matrix
Preprocess (Normalize features: standardize) ──> Test & Score  [Preprocessor input]
Tree / Random Forest / kNN / Naive Bayes ──> Test & Score  [Learner inputs]
```

**Test & Score** settings:
- Cross validation, 10 folds, **Stratified** ticked.
- Target class: average over classes, or "yes".

**Preprocess** settings:
- Use only *Normalize Features → Standardize to μ=0, σ²=1*.
- Connect it to Test & Score's *Preprocessor* input, not between File and Test & Score. That way scaling is fit inside each fold, as it is in Python.

**Learner settings.** These are the hyperparameters chosen most often in the Python nested CV (`outputs/tables/classification_best_params.csv`):

| Learner | Orange widget setting | Python best params (most frequent outer folds) |
|---|---|---|
| Tree | Limit maximal tree depth = 5 (all: 3); Min. number of instances in leaves = 10 | DT selected: max_depth 5, min_samples_leaf 10 (4/10); DT all: max_depth 3, leaf 10 (4/10) |
| Random Forest | Number of trees = 300; Limit depth of individual trees = 8 (all: unlimited); Do not split subsets smaller than = 3 (all: 1) | RF selected: max_depth 8, leaf 3 (6/10); RF all: unlimited, leaf 1 (4/10) |
| kNN | Number of neighbors = 31, Weight = Uniform (all: 15, Distance); Metric = Euclidean | kNN selected: k 31 uniform (4/10); kNN all: k 15 distance (4/10) |
| Naive Bayes | default | var_smoothing 1e-9 (10/10) |

Python results to compare with (nested stratified 10-fold, mean over outer folds):

| Model | Accuracy (all) | AUC (all) | Accuracy (selected) | AUC (selected) |
|---|---|---|---|---|
| Decision Tree | 0.698 | 0.730 | 0.749 | 0.779 |
| Random Forest | 0.745 | 0.826 | **0.761** | 0.814 |
| kNN | 0.755 | 0.820 | 0.723 | 0.787 |
| Naive Bayes | 0.725 | 0.785 | 0.723 | 0.787 |

Expect Orange to land **roughly** in the same range, within a few points.
- Orange's folds differ, and its plain Test & Score does not tune hyperparameters per fold.
- Orange's Tree and Random Forest do not use class weights; Python uses `class_weight="balanced"`.
- Orange's Naive Bayes discretizes continuous features, while Python uses Gaussian Naive Bayes.

The ranking of models, and the small gap between all and selected features, should hold. Record the Orange numbers in the report's demo note if they differ.

## 2. Clustering workflow

```
File (clustering_all.tab) ─┬─> k-Means (k = 4, Initialization k-means++, re-runs 20, Normalize OFF) ──> Silhouette Plot
                           ├─> Distances (Euclidean, Normalize OFF) ──> Hierarchical Clustering (Ward, top 4 clusters) ──> Silhouette Plot
                           └─> DBSCAN (Core point neighbors 5, Neighborhood distance ≈ 3.55, Euclidean, Normalize OFF)
```

- **Normalize OFF.** The data are already z-scores; normalizing again would change the scale.
- **k-Means:** in "From 2 to 10" mode Orange shows the silhouette for each k. Python's best silhouette was k = 2 (0.24); the team fixed k = 4 (0.20) for interpretability.
- **Check against Python:** open *Data Table* or *Box Plot* split by `python_kmeans_cluster`. Orange's cluster numbers are arbitrary, but the groups should match Python's closely. Python's cluster sizes are 204, 141, 111 and 38. The "high demand / low supply" profile is cluster C0.
- **DBSCAN** gives one large cluster plus a tiny one; this is the "unsuitable" result discussed in the report.

Python internal metrics (all features, k = 4):

| Algorithm | Silhouette | Davies–Bouldin |
|---|---|---|
| K-Means | 0.201 | 1.413 |
| Ward | 0.135 | 1.642 |
| DBSCAN (eps 3.55, min 5) | 0.248 | 1.621 (2 clusters, 4.5 % noise) |

## 3. Saving the demo

Save the workflow as `orange/demo_workflow.ows`. During the live demo, open it, press *Reload* on File and walk through Test & Score.
