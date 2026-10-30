# K-Means clustering — City Hotel bookings (`data/H2.csv`)

Owner: Omar · Preprocessing contract: Mariam

> **Status: Phase A Real-Data Run COMPLETED.** Preprocessing contract merged from `origin/main` (commit `3c2be99`).
> Execution command `python main.py cluster --algorithm kmeans --stage baseline` completed successfully on real data (78,092 rows).
> All figures and metrics below are derived directly from the generated files.

## 1. Setup

| Item | Value (from `config.yaml` → `clustering`) |
|---|---|
| Seed | `seed: 42` (KMeans `random_state`, silhouette subsample, PCA sample) |
| Baseline cluster count | `k_baseline: 5` |
| Silhouette subsample | `silhouette_sample: 10000` rows |
| PCA plot sample | `pca_sample: 20000` rows |
| Outputs / artifacts | `outputs/clustering/`, `artifacts/clustering/` |

**Input features.** Columns provided by Mariam's `get_cluster_features()`:
- Numeric (6): `LeadTime`, `TotalNights`, `TotalGuests`, `ADR`, `PreviousCancellations`, `IsRepeatedGuest`
- Categorical (6): `MarketSegment`, `DistributionChannel`, `DepositType`, `CustomerType`, `Meal`, `ReservedRoomType`

Rows before cleaning: 79,330; rows after cleaning: 78,092 (1,238 rows removed: non-positive ADR or zero guests). The fitted `ColumnTransformer` (33 transformed columns after one-hot encoding) is saved to `artifacts/clustering/clustering_preprocessor.joblib`. The clustering code performs no cleaning, selection, scaling or encoding.

**Baseline definition.** `sklearn.cluster.KMeans` with library defaults (`init="k-means++"`, `n_init="auto"`), `n_clusters = 5`, and `random_state = 42`.

**Metrics (unsupervised only).**
- Silhouette: higher is better. Computed on a seeded 10,000-row sample (O(n²)).
- Davies-Bouldin: lower is better. Computed across all 78,092 rows.
- Inertia: reported as the K-Means extra metric (unsupervised objective).

**Execution command.**
```powershell
python main.py cluster --algorithm kmeans --stage baseline
```

## 2. Results — Baseline

Source: `outputs/clustering/results_clustering.csv` (row `kmeans, baseline`).

| Algorithm | Stage | n_clusters | Silhouette | Davies-Bouldin | Inertia (extra metric) | Fit Time (s) | Evaluation Sample (Silhouette / Davies-Bouldin) |
|---|---|---|---|---|---|---|---|
| `kmeans` | `baseline` | 5 | **0.1564** | **1.6480** | **385,973.74** | 0.16s | 10,000 sample / 78,092 full |

Parameters used: `{"init": "k-means++", "k": 5, "n_init": "auto", "random_state": 42}`.

> [!NOTE]
> Silhouette score is evaluated on a seeded 10,000-row sample to avoid quadratic memory overhead; Davies-Bouldin is computed on the full 78,092 rows.

## 3. Figures

- `outputs/clustering/figures/pca_kmeans_baseline.png`: 2-D PCA projection of a seeded 20,000-row sample, coloured by cluster. Each axis label displays its explained-variance ratio (PC1 and PC2). Visual inspection reveals interpretable segments with overlapping boundaries, consistent with silhouette scores of ~0.16.

## 4. Cluster Interpretation

Source: `outputs/clustering/cluster_profiles_kmeans_baseline.csv`.

> [!NOTE]
> Cluster names below are qualitative analyst interpretations based on centroid and median profiles, not ground truth labels.

| Cluster | Size | Share | Mean LeadTime | Mean TotalNights | Mean TotalGuests | Mean ADR | Dominant MarketSegment | Dominant Distribution | Dominant Room | Qualitative Segment Interpretation |
|---|---|---|---|---|---|---|---|---|---|---|
| **0** | 23,766 | 30.4% | 195.4 days | 2.47 | 1.79 | $86.02 | Groups (50.6%) | TA/TO (96.3%) | A (98.2%) | **[Interpretation: Long-Lead Group Bookings]**: Booked far in advance, lower ADR, tour/group travel via agencies. |
| **1** | 15,801 | 20.2% | 18.9 days | 1.67 | 1.64 | $108.61 | Online TA (56.1%) | TA/TO (70.3%) | A (85.2%) | **[Interpretation: Last-Minute Short Stays]**: Urgent booking (<3 weeks), quick 1–2 nights, online transient. Lowest cancellation rate (22.74%). |
| **2** | 8,877 | 11.4% | 88.8 days | 3.35 | 3.20 | $160.06 | Online TA (83.3%) | TA/TO (89.4%) | D (42.6%) | **[Interpretation: Families & Multi-Guest High Spenders]**: Highest party size (3.2 guests), highest daily rate ($160 ADR), larger rooms. |
| **3** | 1,631 | 2.1% | 43.7 days | 1.94 | 1.36 | $79.95 | Corporate (55.2%) | Corporate (57.8%) | A (88.2%) | **[Interpretation: Corporate & Repeat Loyal Guests]**: 100% repeated guests (`IsRepeatedGuest = 1.0`), solo/business stays, corporate channel. |
| **4** | 28,017 | 35.9% | 100.4 days | 4.14 | 1.92 | $107.61 | Online TA (76.0%) | TA/TO (92.5%) | A (75.2%) | **[Interpretation: Standard Leisure Vacationers]**: Largest cluster; couples booking ~3 months ahead for ~4-night holiday stays. |

## 5. Post-Hoc Analysis

Source: `outputs/clustering/posthoc_cancel_rate_kmeans_baseline.csv`.

> [!NOTE]
> `IsCanceled` was NOT included in feature selection, preprocessing, or model fitting. This check is strictly post-hoc for business insight and was not used for any model decision.

| Cluster | n_bookings | Cluster Cancel Rate | Overall Dataset Cancel Rate | Delta vs Baseline | Primary Characteristics |
|---|---|---|---|---|---|
| **0** | 23,766 | **63.26%** | 42.22% | +21.04% | High-risk group bookings with long lead times |
| **1** | 15,801 | **22.74%** | 42.22% | -19.48% | Lowest cancellation rate; urgent last-minute bookings |
| **2** | 8,877 | **37.92%** | 42.22% | -4.30% | Moderate cancellation; family vacationers |
| **3** | 1,631 | **25.63%** | 42.22% | -16.59% | Low cancellation; loyal repeat corporate travellers |
| **4** | 28,017 | **37.70%** | 42.22% | -4.52% | Typical online leisure bookings |

**Key Business Insight:** Cluster 0 captures bookings with extreme advance notice (>6 months) and group bookings, which suffer from a cancellation rate of 63.3%. Conversely, Cluster 1 (last-minute short stays) has the lowest cancellation rate (22.74% vs. 42.22% overall), followed by Cluster 3 (repeat corporate guests at 25.63%).
