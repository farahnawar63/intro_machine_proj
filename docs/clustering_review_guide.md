# Clustering review guide (Omar)

This is a one-page map of everything I added for clustering: what each file does, how to
run it, what each setting means, and how the three models work. It is meant for reviewing
the code, not for results; results go in `clustering_kmeans.md`,
`clustering_gmm_agglomerative.md` and `clustering_comparison.md`.

## 1. Status at a glance

| Phase | Content | Status |
|---|---|---|
| A (due 2 Nov) | K-Means baseline, shared metrics, search, plots, `cluster` CLI, tests | Code done, 11/11 tests pass, committed on `clustering/models` |
| B (due 20 Nov) | GMM and Agglomerative baselines | **Completed**: baselines implemented, 18/18 tests pass, real-data runs executed |
| C (due 27 Nov) | Optimized runs, dendrogram, comparison | Not started |
| Real-data run | Needs Mariam's preprocessing contract | **Completed** successfully on real data (commit `3c2be99`) |

## 2. Files I changed

| File | New / modified | Purpose |
|---|---|---|
| [config.yaml](../config.yaml) | modified (was empty) | `clustering:` block with every setting and search space |
| [main.py](../main.py) | modified (was empty) | `python main.py cluster ...` command with dispatch table |
| [requirements.txt](../requirements.txt) | modified (was empty) | Pinned packages that the code imports |
| [src/evaluation/clustering_metrics.py](../src/evaluation/clustering_metrics.py) | new | Scores and the shared results table |
| [src/tuning/clustering_search.py](../src/tuning/clustering_search.py) | new | Grid search ranked by unsupervised scores |
| [src/clustering/kmeans_model.py](../src/clustering/kmeans_model.py) | new | K-Means, plus cluster profiles and the post-hoc file (used by all models) |
| [src/clustering/gmm_model.py](../src/clustering/gmm_model.py) | new | GMM baseline and fitting helpers |
| [src/clustering/agglomerative_model.py](../src/clustering/agglomerative_model.py) | new | Agglomerative clustering with sampling and centroid assignment |
| [src/clustering/plots.py](../src/clustering/plots.py) | new | 2-D PCA scatter plot |
| [tests/test_clustering_infra.py](../tests/test_clustering_infra.py) | new | Tests for metrics, search and the CLI |
| [tests/test_kmeans_model.py](../tests/test_kmeans_model.py) | new | Tests for K-Means, profiles, post-hoc file and plot |
| [tests/test_gmm_model.py](../tests/test_gmm_model.py) | new | Tests for GMM baseline, BIC metric and profiles |
| [tests/test_agglomerative_model.py](../tests/test_agglomerative_model.py) | new | Tests for Agglomerative sampling, scoring and assignment |
| [docs/clustering_kmeans.md](clustering_kmeans.md) | new | K-Means report with real data baseline results |
| [docs/clustering_gmm_agglomerative.md](clustering_gmm_agglomerative.md) | new | GMM & Agglomerative report with real data baseline results |

I made no changes to `src/features`, `src/preprocessing`, `src/data`, `src/regression`,
`src/classification`, `src/inference`, `src/app` or `app.py`.

## 3. How the pieces fit together

```mermaid
flowchart LR
    CFG["config.yaml (clustering block)"] --> MAIN["main.py cluster"]
    subgraph Mariam["Mariam's contract"]
        F["get_cluster_features()"]
        L["load_clustering_frame() -> df, info"]
        P["build_clustering_preprocessor()"]
    end
    F --> MAIN
    L --> MAIN
    P --> MAIN
    MAIN -->|"X = fit_transform(df)"| RUN["run_kmeans_baseline (Phase B/C: gmm, agglomerative, optimized)"]
    RUN --> MET["internal_scores -> results_row"]
    MET --> CSV["results_clustering.csv"]
    RUN --> PROF["profile_clusters (uses df)"]
    RUN --> POST["save_posthoc_cancel_rate (uses info.posthoc)"]
    RUN --> PCA["plot_pca_2d (uses X)"]
```

The rows of `df` (original columns), `X` (transformed matrix) and `info["posthoc"]`
(`IsCanceled`) line up one to one. The model sees only `X`. The profiles read `df` so they
can describe clusters in original units. `IsCanceled` is read only after the clusters exist.

## 4. How to run

All commands are run from the repo root.

```powershell
# one-time setup (the venv sits outside the repo so no folder is added to it)
python -m venv C:\Users\aa\Desktop\ML\.venv-cse382
C:\Users\aa\Desktop\ML\.venv-cse382\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# tests (synthetic make_blobs data only, so they never need H2.csv)
python -m pytest tests/test_clustering_infra.py tests/test_kmeans_model.py -v

# real-data run (works once Mariam's contract is merged)
python main.py cluster --algorithm kmeans --stage baseline
```

| Flag | Values | Meaning |
|---|---|---|
| `--algorithm` | `kmeans` now; `gmm`, `agglomerative` in Phase B; `all` | Model(s) to run. `all` runs every registered model and fits the preprocessor only once |
| `--stage` | `baseline` (default), `optimized` (Phase C), `both` | Untuned run, tuned run, or both |
| `--config` | path, default `config.yaml` | Must come before `cluster`, e.g. `python main.py --config other.yaml cluster ...` |

**Exit codes.**
- `0`: success.
- `2`: either `BLOCKED: preprocessing contract not available`, or `Not implemented yet: <algo>/<stage>`.

**What one run does, in order:**
1. Reads the config.
2. Loads Mariam's frame.
3. Fits her preprocessor.
4. Saves the fitted preprocessor to `artifacts/clustering/clustering_preprocessor.joblib`.
5. Runs each requested model and stage.
6. Writes the results, profiles, post-hoc file and PCA figure.
7. Prints a summary table.

## 5. Config parameters (`config.yaml` → `clustering`)

| Key | Value | What it controls |
|---|---|---|
| `seed` | 42 | Every random step: model init, silhouette subsample, PCA sample, agglomerative sample |
| `k_baseline` | 5 | Fixed cluster count for every BASELINE run, so the three models are compared fairly |
| `silhouette_sample` | 10000 | Rows used for silhouette. Its cost grows with n², so 79k rows would be far too slow |
| `pca_sample` | 20000 | Rows drawn for the PCA scatter, to keep the plot readable |
| `output_dir` | outputs/clustering | CSV, JSON and PNG outputs (committed) |
| `artifact_dir` | artifacts/clustering | Fitted preprocessor and models (not committed) |
| `selection.primary` | silhouette | First rule for choosing the OPTIMIZED config (higher is better) |
| `selection.secondary` | davies_bouldin | Tie-breaker (lower is better). After that, fewer clusters wins |
| `kmeans.k` | 2–10 | Cluster counts tried by the K-Means search |
| `kmeans.n_init` | 10, 20 | K-Means restarts per fit; the restart with the lowest inertia is kept |
| `gmm.n_components` | 2–10 | Number of Gaussian components tried |
| `gmm.covariance_type` | full, tied, diag, spherical | Allowed shape of each Gaussian (see §6.2) |
| `agglomerative.n_clusters` | 2–8 | Where the hierarchy is cut |
| `agglomerative.linkage` | ward, average, complete | How the distance between two clusters is measured (see §6.3) |
| `agglomerative.sample_size` | 8000 | Rows the agglomerative model is fitted on (see §6.3) |
| `agglomerative.dendrogram_sample` | 2000 | Rows used to draw the dendrogram |

All search spaces are read from here. None is hard-coded in Python. That means
K-Means has 9 × 2 = 18 trials, GMM has 9 × 4 = 36 and Agglomerative has 7 × 3 = 21.

## 6. The three models

**Common definitions:**
- **BASELINE:** library defaults with `n_clusters = k_baseline`. Only `random_state = seed` is set.
- **OPTIMIZED:** the best grid config, ranked by silhouette, then Davies-Bouldin, then fewer clusters.
- **No supervised label anywhere:** `IsCanceled` never chooses parameters.

### 6.1 K-Means (Phase A, done)
- **Idea:** it places `k` centres and assigns each booking to the nearest one. It then moves each
  centre to the mean of its members and repeats. The goal is the smallest *inertia*, which is the
  sum of squared distances from each point to its centre.
- **Assumptions:** clusters are compact, roughly round and similar in size, and features are
  on comparable scales (Mariam's scaling handles the scales).
- **Baseline:** `KMeans(n_clusters=5, random_state=42)`, defaults `init="k-means++"`, `n_init="auto"`.
- **Search (Phase C):** `k` × `n_init`. `n_init` is the number of random restarts; more
  restarts lower the risk of a poor local optimum.
- **Extra metric:** inertia. It always falls as `k` grows, so it is reported for the elbow
  plot and never used to choose `k`.

### 6.2 Gaussian Mixture Model (GMM, Phase B/C, planned)
- **Idea:** the data is treated as a mix of `n_components` Gaussian "blobs", fitted by
  Expectation-Maximization. Each booking gets a *probability* of belonging to each blob (a soft
  assignment); its label is the most probable one.
- **Difference from K-Means:** blobs can be elongated or tilted and differ in size and spread.
- **`covariance_type`** (shape freedom, from most to least flexible):
  - `full`: each component has its own full covariance, so any ellipse shape and orientation.
  - `tied`: all components share one full covariance, so the same ellipse shape everywhere.
  - `diag`: each component has its own diagonal covariance, so ellipses aligned with the axes.
  - `spherical`: each component has one variance, so circles of different sizes.
- **Baseline:** `GaussianMixture(n_components=5, random_state=42)` (default `full`).
- **Extra metrics:** BIC and AIC. These are penalized likelihood scores (lower is better) that
  punish extra parameters. They are reported and plotted only; silhouette still chooses.
- **Planned extra output:** `gmm_confidence.csv`, the mean highest probability per cluster.
  It shows how confident the soft assignments are.

### 6.3 Agglomerative Clustering (Phase B/C, planned)
- **Idea:** it builds clusters bottom-up. Every booking starts as its own cluster, and the
  two closest clusters are merged repeatedly. This builds a tree (the dendrogram), which is cut
  at `n_clusters`.
- **`linkage`** decides what "closest" means:
  - `ward`: merge the pair that adds the least within-cluster variance. Gives compact clusters,
    similar to K-Means.
  - `average`: the mean distance over all pairs of points across the two clusters.
  - `complete`: the largest distance over all such pairs. Gives tight clusters with similar diameters.
- **Why a sample:** the merge procedure needs all pairwise distances. For 79,330 rows that is
  about 3.1 billion distances (about 25 GB as float64). For 8,000 rows it is about 32 million
  (about 0.26 GB).
  - The sample is drawn with `random_state=42`, and its row indices are saved to
    `agglomerative_sample_idx.csv` so it can be reproduced.
- **All rows still get a label:** each row outside the sample goes to the nearest centroid
  of the sample's clusters. This is a documented approximation, so profiles and plots still
  cover every row.
  - Scores are computed on the sample only, and the run's `params` field says so.
- **Baseline:** `AgglomerativeClustering(n_clusters=5, linkage="ward")` on the sample.
- **Dendrogram:** scipy Ward linkage on 2,000 rows, showing only the last 30 merges
  (`truncate_mode="lastp", p=30`).

## 7. Hyperparameter reference & tuning guide (to visit in Phase C)

This section serves as a comprehensive reference of all hyperparameters across the 3 models, what they do, their trade-offs, and which ones are tuned in our `config.yaml` grid search.

### 7.1 K-Means Hyperparameters (`sklearn.cluster.KMeans`)

| Hyperparameter | Config Grid (Phase C) | Library Default | Definition & Tuning Impact |
|---|---|---|---|
| **`k` (`n_clusters`)** | `[2, 3, 4, 5, 6, 7, 8, 9, 10]` | `8` (we use `k_baseline: 5`) | **The number of centroids / clusters to generate.** The single most critical hyperparameter. Too small blends distinct customer segments together; too large fragments meaningful groups and overfits noise. Evaluated in Phase C via Silhouette score and the Elbow method on Inertia. |
| **`n_init`** | `[10, 20]` | `"auto"` (typically 10) | **Number of independent initial centroid seedings.** K-Means is sensitive to initial centroid placement and can converge to local minima. Setting higher `n_init` (e.g., 20) runs the entire algorithm 20 times with different starting seeds and retains the run with the lowest within-cluster sum of squares (inertia), providing more stable results at the cost of linear compute time. |
| **`init`** | `"k-means++"` | `"k-means++"` | **Centroid initialization method.** `"k-means++"` selects initial seeds with probability proportional to the squared distance to existing seeds, drastically speeding up convergence and avoiding bad local traps compared to `"random"`. |
| **`max_iter`** | `300` | `300` | **Maximum iterations per single run.** K-Means stops either when cluster assignments stop changing (tolerance reached) or when `max_iter` is hit. 300 is standard and sufficient for convergence on normalized tabular data. |
| **`tol`** | `1e-4` | `1e-4` | **Convergence tolerance.** Relative change in the Frobenius norm of cluster centers to declare convergence before reaching `max_iter`. |
| **`algorithm`** | `"lloyd"` | `"lloyd"` | **Optimization engine.** `"lloyd"` is standard EM K-Means. `"elkan"` uses the triangle inequality for accelerated distances on dense, well-separated data with moderate dimensions. |

---

### 7.2 Gaussian Mixture Model (GMM) Hyperparameters (`sklearn.mixture.GaussianMixture`)

| Hyperparameter | Config Grid (Phase C) | Library Default | Definition & Tuning Impact |
|---|---|---|---|
| **`n_components`** | `[2, 3, 4, 5, 6, 7, 8, 9, 10]` | `1` (we use `k_baseline: 5`) | **Number of mixture Gaussian components (clusters).** Analogous to `k` in K-Means, but represents overlapping probability distributions. Chosen using Silhouette score, accompanied by Bayesian Information Criterion (BIC) and Akaike Information Criterion (AIC) to penalize over-parameterization. |
| **`covariance_type`** | `["full", "tied", "diag", "spherical"]` | `"full"` | **Geometric shape & orientation constraints on Gaussian ellipsoids:**<br>• `"full"`: Each component has an independent general covariance matrix. Maximum flexibility (can model any elongated/tilted cluster shape and cross-feature correlations), but has $O(k \cdot d^2)$ parameters and highest overfitting/singularity risk.<br>• `"tied"`: All $k$ components share the identical covariance matrix (same shape and orientation across space, different centers). Useful when clusters share physical variance patterns.<br>• `"diag"`: Each component has its own diagonal covariance matrix. Ellipses are axis-aligned, assuming conditional independence among features given the cluster ($O(k \cdot d)$ parameters). Fast and robust against high dimensionality.<br>• `"spherical"`: Each component is spherical with its own single variance scalar ($O(k)$ parameters). Behaves closest to soft-assignment K-Means. |
| **`init_params`** | `"kmeans"` | `"kmeans"` | **Method used to initialize component weights, means, and precisions.** `"kmeans"` clusters first to find good seed centers, allowing EM to converge much faster and reach superior log-likelihood than `"random"`. |
| **`max_iter`** | `100` | `100` | **Maximum iterations for Expectation-Maximization (EM).** The E-step estimates posterior probabilities; the M-step updates component parameters until log-likelihood improvement drops below `tol`. |
| **`tol`** | `1e-3` | `1e-3` | **EM convergence threshold.** Iterations stop when lower bound average log-likelihood gain falls below `tol`. |
| **`reg_covar`** | `1e-6` | `1e-6` | **Regularization added to covariance diagonals.** Prevents numerical collapse (covariance matrix becoming singular or non-positive definite) when a component collapses onto few identical data points. |

---

### 7.3 Agglomerative Clustering Hyperparameters (`sklearn.cluster.AgglomerativeClustering`)

| Hyperparameter | Config Grid (Phase C) | Library Default | Definition & Tuning Impact |
|---|---|---|---|
| **`n_clusters`** | `[2, 3, 4, 5, 6, 7, 8]` | `2` (we use `k_baseline: 5`) | **Target number of clusters where the hierarchical dendrogram tree is truncated.** |
| **`linkage`** | `["ward", "average", "complete"]` | `"ward"` | **Inter-cluster distance criterion that dictates how clusters merge:**<br>• `"ward"`: Minimizes the total within-cluster variance increase at each merge step. Tends to produce compact, balanced, spherical clusters (mathematically aligned with the K-Means objective). Requires Euclidean distance.<br>• `"average"`: Measures the average pairwise distance between all observations across the two clusters. Robust to outliers and handles varying cluster shapes and sizes.<br>• `"complete"` (maximum linkage): Measures the maximum pairwise distance between all observations in the two clusters. Produces compact clusters with bounded diameters, but sensitive to extreme outliers.<br>• `"single"` (minimum linkage, not in grid): Measures the minimum pairwise distance. Prone to the "chaining phenomenon" (forming thin strings of merged points). |
| **`metric`** | `"euclidean"` | `"euclidean"` | **Distance metric between observations.** For `"ward"`, only `"euclidean"` is mathematically valid. For `"average"` or `"complete"`, alternative metrics like `"manhattan"` ($L_1$) or `"cosine"` can be used. |
| **`sample_size`** | `8000` | None (all rows) | **Subsample size for hierarchical fitting.** Because Agglomerative clustering requires pairwise distance matrices ($O(n^2)$ memory and $O(n^3)$ compute), running on all 78k rows would demand ~25 GB RAM. Fitting on a seeded representative sample of 8,000 rows requires ~0.26 GB and allows fast, reproducible evaluation, with remaining rows mapped to nearest centroids. |

---

## 8. Metrics and the selection rule

| Metric | Range | Better | Notes |
|---|---|---|---|
| Silhouette | −1 … 1 | higher | Per point: how much closer it is to its own cluster than to the nearest other cluster. Seeded 10k subsample |
| Davies-Bouldin | ≥ 0 | lower | Average over clusters of how similar each cluster is to its most similar neighbour (spread relative to separation). All rows |
| Inertia (K-Means) | ≥ 0 | lower | Reported only |
| BIC / AIC (GMM) | any | lower | Reported only |

Both silhouette and Davies-Bouldin are `NaN` when a labelling has fewer than 2 clusters.
NaN trials are ranked last.

## 9. Function walk-through

### [clustering_metrics.py](../src/evaluation/clustering_metrics.py)
- **`internal_scores(X, labels, seed, sample_size)`:** returns `{silhouette, davies_bouldin}`.
- **`results_row(...)`:** builds one row with exactly these columns:
  `algorithm, stage, n_clusters, params, silhouette, davies_bouldin, extra_metric_name,
  extra_metric_value, fit_seconds, n_samples, features_used`.
  - `params` is stored as JSON text with sorted keys.
  - `features_used` lists the feature names separated by `;`.
- **`append_results(rows, path)`:** merges the rows into `results_clustering.csv`. A row with the
  same `(algorithm, stage, n_clusters, params)` replaces the old one (latest wins), so
  re-runs never duplicate.
- **Helpers:**
  - `resolve_path`: relative paths are taken from the repo root.
  - `as_dense`: converts sparse output to a dense array; values are unchanged.
  - `params_to_str`: canonical JSON text for a params dict.

### [clustering_search.py](../src/tuning/clustering_search.py)
- **`grid_search(fit_fn, grid, X, seed, sample_size, selection, algorithm, *, extra_fn=None, output_dir=...)`:**
  1. Tries every combination of `grid` (`itertools.product`).
  2. Calls `fit_fn(params) -> (model, labels)` and times it.
  3. Scores the labels.
  4. Ranks the trials.
  5. Writes `tuning_<algorithm>.csv` and `best_config_<algorithm>.json`.
  - `extra_fn(model, X)` adds report-only columns (inertia, BIC, AIC).
  - `output_dir` lets the tests write to a temp folder.
- **`rank_trials(trials, selection)`:** sorts by primary, then secondary, then fewer clusters,
  then search order, and adds a `rank` column.

### [kmeans_model.py](../src/clustering/kmeans_model.py)
- **`run_kmeans_baseline(X, cfg, features_used=None)`:** returns
  `{model, labels, scores, row, params}`. `row` is the results row (stage `baseline`, inertia as extra).
- **`fit_final(X, params, seed)`:** fits KMeans from grid-style params
  (`{"k": 5, "n_init": 10}`, where `k` becomes `n_clusters`). Phase C reuses it for the search and the final refit.
- **`profile_clusters(df, labels, algorithm, numeric, categorical, output_dir)`:** one row per
  cluster with `cluster, size, share`.
  - Each numeric column keeps its original name and holds the cluster mean.
  - Each categorical column holds the most common category, and `<col>_share` holds that category's share within the cluster.
  - Saved to `cluster_profiles_<tag>.csv`.
- **`save_posthoc_cancel_rate(labels, posthoc, algorithm, output_dir)`:** per cluster,
  `n_bookings, cancel_rate, overall_cancel_rate`, plus a `note` column reading
  "post-hoc check only, not used for any decision".
- **`clustering_cfg(cfg)`:** accepts the full config or just the `clustering` block.

### [plots.py](../src/clustering/plots.py)
- **`plot_pca_2d(X, labels, path, sample, seed, title)`:**
  - Draws `sample` rows with the seed and fits `PCA(n_components=2, random_state=seed)` on them.
  - Plots them coloured by cluster; each axis label shows its explained-variance share.
  - Uses the `Agg` backend, so the figure is saved and never shown.

### [main.py](../main.py)
- **`CLUSTER_DISPATCH`:** maps algorithm → stage → `"module:function"`, imported only when used.
  Adding GMM, Agglomerative or the optimized stage only means adding entries here.
- **`run_cluster(args)`:** the flow described in §4. It imports Mariam's modules lazily: a missing
  contract prints BLOCKED, while any other import error is raised normally.
- **`build_parser()` / `main(argv)`:** argparse setup. Other teammates add their own sibling
  subcommands here.

## 10. Output files

Each output name contains a tag, `<algorithm>_<stage>` (e.g. `kmeans_baseline`).

| File | Written by | Contents |
|---|---|---|
| `outputs/clustering/results_clustering.csv` | every run | One row per (algorithm, stage, n_clusters, params) |
| `outputs/clustering/cluster_profiles_<tag>.csv` | every run | Cluster sizes and typical feature values |
| `outputs/clustering/posthoc_cancel_rate_<tag>.csv` | every run | `IsCanceled` rate per cluster (interpretation only) |
| `outputs/clustering/figures/pca_<tag>.png` | every run | 2-D PCA scatter |
| `outputs/clustering/tuning_<algorithm>.csv` | Phase C | One row per grid trial, ranked |
| `outputs/clustering/best_config_<algorithm>.json` | Phase C | Best params, scores, rule, search space |
| `artifacts/clustering/clustering_preprocessor.joblib` | every run | Fitted preprocessor (not committed) |

## 11. Tests (synthetic data only)

| Test | Checks |
|---|---|
| `test_results_row_has_exact_schema` | Exactly the 11 columns in the right order |
| `test_append_results_does_not_duplicate` | Re-run replaces the row, no duplicates |
| `test_internal_scores_nan_for_single_cluster` | NaN when there is 1 cluster |
| `test_grid_search_one_trial_per_combination_and_best_by_rule` | 10 trials for a 5×2 grid; best = top silhouette; finds the 4 true blobs |
| `test_grid_search_secondary_breaks_primary_tie` | Equal silhouette → lower Davies-Bouldin wins |
| `test_cluster_command_end_to_end_with_stub_contract` | Full `main.py cluster` with a test-only fake contract; all files written; no duplicates on re-run |
| `test_baseline_returns_finite_scores` | Finite silhouette, Davies-Bouldin and inertia; correct row fields |
| `test_baseline_is_reproducible` | Same seed → same labels |
| `test_profile_clusters_one_row_per_cluster` | One row per cluster; sizes sum to n; shares sum to 1 |
| `test_posthoc_file_has_note` | Note column present; rates between 0 and 1 |
| `test_plot_pca_2d_writes_png` | PNG file created |

## 12. Leakage safeguards
- **Features:** the clustering features are exactly Mariam's `get_cluster_features()`, and the
  list is recorded in every results row.
- **No labels in model code:** no supervised label is passed to any metric, search or model
  function. `IsCanceled` exists only in `info["posthoc"]` and is used only by
  `save_posthoc_cancel_rate`, after clustering.
- **Parameter choice:** parameters are chosen by silhouette and Davies-Bouldin only.

## 13. Decisions to review
1. **Extra arguments beyond the spec:**
   - `grid_search` takes `extra_fn` and `output_dir`, both keyword-only.
   - `run_kmeans_baseline` takes an optional `features_used`.
   - `profile_clusters` takes optional `numeric` and `categorical` lists.
2. **Output file names** use `<algorithm>_<stage>`, so `--stage both` doesn't overwrite files.
3. **`--stage` defaults to `baseline`**, and `--algorithm all` already exists.
4. **`docs/` is a new top-level folder**, created because the doc files were assigned to me.
5. **There is no `.gitignore`.** `__pycache__/` and `artifacts/clustering/` are kept out of git
   with the local-only `.git/info/exclude`. `data/H2.csv` was already committed on `main` by a
   teammate.
