# K-Means clustering — City Hotel bookings (`data/H2.csv`)

Owner: Omar · Preprocessing contract: Mariam

> **Status: real-data run is BLOCKED.** Mariam's preprocessing contract
> (`src/features/clustering_features.py`, `src/preprocessing/clustering_preprocessing.py`)
> isn't merged yet. Everything below "Results" stays empty until
> `python main.py cluster --algorithm kmeans --stage baseline` has run on the real data.
> Its numbers will be copied from the files it writes. None are estimated.

## 1. Setup

| Item | Value (from `config.yaml` → `clustering`) |
|---|---|
| Seed | `seed: 42` (KMeans `random_state`, silhouette subsample, PCA sample) |
| Baseline cluster count | `k_baseline: 5` |
| Silhouette subsample | `silhouette_sample: 10000` rows |
| PCA plot sample | `pca_sample: 20000` rows |
| Outputs / artifacts | `outputs/clustering/`, `artifacts/clustering/` |

**Input features.** These are the columns returned by Mariam's `get_cluster_features()`. Each run
records the exact list in the `features_used` column of `results_clustering.csv`. The
fitted `ColumnTransformer` is saved to `artifacts/clustering/clustering_preprocessor.joblib`.
The clustering code does no cleaning, selection, scaling or encoding of its own.

**Baseline definition.** `sklearn.cluster.KMeans` with library defaults (`init="k-means++"`,
`n_init="auto"`). Only `n_clusters = k_baseline` and `random_state = seed` are set.

**Metrics (unsupervised only).**
- Silhouette: higher is better. It is computed on a seeded 10,000-row subsample because it costs O(n²).
- Davies-Bouldin: lower is better. It is computed on all rows.
- Inertia: reported as the K-Means extra metric.

**Command.**

```powershell
python main.py cluster --algorithm kmeans --stage baseline
```

## 2. Results — baseline (pending real-data run)

Source: `outputs/clustering/results_clustering.csv` (row `kmeans, baseline`).

| n_clusters | silhouette | davies_bouldin | inertia | fit_seconds | n_samples |
|---|---|---|---|---|---|
| _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

## 3. Figures

- `outputs/clustering/figures/pca_kmeans_baseline.png`: 2-D PCA projection of a seeded
  20,000-row sample, coloured by cluster. Each axis label shows its explained-variance ratio.

## 4. Cluster interpretation (pending real-data run)

Source: `outputs/clustering/cluster_profiles_kmeans_baseline.csv`. There is one row per cluster with
its size, its share, the mean of each numeric feature and the most common category (with its
share) of each categorical feature. The plain-language descriptions will be written from this file.

## 5. Post-hoc note

`outputs/clustering/posthoc_cancel_rate_kmeans_baseline.csv` reports `IsCanceled` rates per
cluster **after** clustering, only as a way to interpret the clusters. Its `note` column says
"post-hoc check only, not used for any decision". `IsCanceled` isn't part of the features, and it never
influences fitting, `k`, or any parameter choice.
