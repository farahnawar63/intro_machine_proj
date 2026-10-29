# Comprehensive Daily Progress Report: Clustering & Preprocessing (CSE382)

**Project:** City Hotel Booking Segmentation (`data/H2.csv`)  
**Contributors:** Omar (Clustering Lead) & Mariam (Preprocessing Lead)  
**Date:** October 29, 2026  
**Branch:** `clustering/models`  

---

## 1. Executive Summary & Team Division

Today, our team successfully built, integrated, tested, and validated the complete foundational machine learning pipeline for **Task C (Customer Segmentation & Clustering)**. The work was strictly partitioned according to team contracts:

- **Mariam (Preprocessing Lead)**:
  - Designed the **Leakage Audit** ensuring all features reflect only information known at booking creation.
  - Engineered critical domain features (`TotalNights`, `TotalGuests`).
  - Implemented the data loading, row cleaning, outlier clipping, and scikit-learn `ColumnTransformer` preprocessing pipeline.
  - Exposed the public contract in `src/features/` and `src/preprocessing/`.
- **Omar (Clustering Lead)**:
  - Built the shared **unsupervised evaluation and metric logging infrastructure** (`src/evaluation/clustering_metrics.py`).
  - Built the **systematic hyperparameter search engine** (`src/tuning/clustering_search.py`).
  - Implemented all **three clustering baselines** (K-Means, Gaussian Mixture Models, Agglomerative Hierarchical Clustering) in `src/clustering/`.
  - Built **18 automated unit tests** in `tests/` using synthetic data (`make_blobs`).
  - Extended the central CLI dispatcher (`main.py cluster`) to run all models modularly.
  - Executed all three baselines on the real cleaned dataset (78,092 rows) and generated cluster profiles, post-hoc risk analyses, and PCA projections.

---

## 2. Mariam's Work: Feature Engineering & Preprocessing

### 2.1 Feature Selection & Leakage Audit
- **Analysis Point**: The exact moment a booking is made. No outcome, post-booking modification, or future information may influence cluster formation.
- **Features Retained (12 features)**:
  - **Numeric (6)**:
    - `LeadTime`: Days between booking date and arrival date.
    - `TotalNights` *(Engineered)*: `StaysInWeekendNights + StaysInWeekNights`.
    - `TotalGuests` *(Engineered)*: `Adults + Children + Babies`.
    - `ADR`: Average Daily Rate agreed at booking.
    - `PreviousCancellations`: Past cancellation track record.
    - `IsRepeatedGuest`: Binary flag (0/1) for returning customers.
  - **Categorical (6)**:
    - `MarketSegment`, `DistributionChannel`, `DepositType`, `CustomerType`, `Meal`, `ReservedRoomType`.
- **Features Excluded (16 columns)**:
  - *Outcome / Future Data*: `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`.
  - *Post-Booking Events*: `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`.
  - *High-Cardinality IDs*: `Country`, `Agent`, `Company`.
  - *Redundant / Excluded*: `PreviousBookingsNotCanceled` (redundant with `IsRepeatedGuest`), arrival date components.

### 2.2 Data Cleaning & Transformation Pipeline
- **Row-Level Cleaning**:
  - Missing text padded spaces stripped, `"NULL"` mapped to `NaN`.
  - Missing `Children` imputed to 0 (4 rows).
  - Rows with `ADR <= 0` or `TotalGuests == 0` dropped (1,238 invalid rows removed: **79,330 raw rows $\to$ 78,092 cleaned rows**).
  - 99th-percentile right-tail clipping: `ADR <= 228.35`, `LeadTime <= 461.0`.
- **`ColumnTransformer` Architecture**:
  1. *Log-Scaled Numeric Pipeline* (`LeadTime`, `ADR`, `TotalNights`, `PreviousCancellations`):
     `SimpleImputer(median) -> FunctionTransformer(np.log1p) -> StandardScaler()`
  2. *Standard Numeric Pipeline* (`TotalGuests`, `IsRepeatedGuest`):
     `SimpleImputer(median) -> StandardScaler()`
  3. *Categorical Pipeline* (6 columns):
     `SimpleImputer("missing") -> OneHotEncoder(min_frequency=0.01, sparse_output=False)`
- **Output Matrix**: $X$ has **78,092 rows $\times$ 33 dense numerical columns** (6 scaled numeric + 27 one-hot categories). Fitted preprocessor persisted to `artifacts/clustering/clustering_preprocessor.joblib`.

---

## 3. Raw Data vs. Preprocessed Data Analysis

### 3.1 Why Raw Data Cannot Be Clustered Directly
1. **Severe Dimensional & Scale Imbalance**: In raw data, `LeadTime` ranges from 0 to 737 days and `ADR` reaches up to \$5,400, while `IsRepeatedGuest` is binary (0 or 1). In Euclidean space ($d(x,y) = \sqrt{\sum (x_i - y_i)^2}$), the cluster centroids would be 99.9% driven by `LeadTime` and `ADR`, completely ignoring guest types, room selections, and deposit policies.
2. **Heavy Right Skewness**: Variables like `LeadTime`, `PreviousCancellations`, and `ADR` exhibit extreme exponential right tails. Standard K-Means assumes roughly spherical, isotropic Gaussian clusters; un-transformed skewed data causes outlier points to pull cluster centers away from real density mass.
3. **Categorical Presence**: 13 columns in raw data are strings (`TA/TO`, `Online TA`, `Bed & Breakfast`, etc.). Distance algorithms require dense, numerical coordinates.
4. **Target Leakage Prevention**: Raw data contains `IsCanceled` (42.2% cancellation rate overall). Including it directly or indirectly would corrupt the unsupervised integrity of the model.

### 3.2 Visual Comparison: Raw vs. Preprocessed
A dedicated high-resolution comparison figure was generated at:  
`outputs/clustering/figures/raw_vs_preprocessed_comparison.png`

![Raw vs Preprocessed Data Comparison](../outputs/clustering/figures/raw_vs_preprocessed_comparison.png)

#### Detailed Visual Insights from the Plot:
- **Top Row (LeadTime)**: Raw `LeadTime` is severely right-skewed with extreme values out to 737 days. After 99th-percentile clipping at 461 days, $\log(1+x)$ transformation, and standard scaling, the distribution is smooth, normalized, and well-behaved around zero.
- **Middle Row (ADR)**: Raw ADR contained negative/zero values (\$0 and -\$6.88) and extreme spikes up to \$5,400. Filtering non-positive values, clipping at \$228.35 (99th percentile), and applying log-scaling transformed it into a balanced, symmetric distribution suitable for distance metrics.
- **Bottom Row (2D PCA Geometry)**: 
  - *Raw Numerics PCA (left)*: Dominated almost entirely by the raw scale of `LeadTime` ($90.2\%$ variance on PC1), flattening all other features into an uninformative line.
  - *Preprocessed Space PCA (right)*: Displays a balanced, multidimensional geometry with distinct clusters and density structures spread across both principal components ($17.9\%$ PC1, $14.1\%$ PC2).

---

## 4. Omar's Work: Clustering Infrastructure & Baselines

### 4.1 Infrastructure Architecture
- **Metrics (`src/evaluation/clustering_metrics.py`)**:
  - Unsupervised internal validation scores: **Silhouette Score** (evaluated on a seeded 10,000-row sample to prevent $O(n^2)$ memory bottlenecks) and **Davies-Bouldin Index** (computed on full dataset).
  - Exact 11-column standardized results schema:
    `algorithm, stage, n_clusters, params, silhouette, davies_bouldin, extra_metric_name, extra_metric_value, fit_seconds, n_samples, features_used`.
  - Non-duplicating results CSV updater (`append_results`), keyed on `(algorithm, stage, n_clusters, params)`.
- **Tuning Search Engine (`src/tuning/clustering_search.py`)**:
  - Implements `grid_search` executing Cartesian parameter grids read from `config.yaml`.
  - Unsupervised multi-criteria ranking: primary Silhouette (higher is better) $\to$ secondary Davies-Bouldin (lower is better) $\to$ fewer clusters tie-break.
  - Supports reporting-only extra functions (Inertia, BIC, AIC) that never contaminate parameter selection.
- **Plotting Suite (`src/clustering/plots.py`)**:
  - Headless matplotlib (`Agg` backend) generating publication-ready 2D PCA cluster visualizations with component variance ratios.
- **CLI (`main.py cluster`)**:
  - Clean modular CLI supporting `--algorithm {kmeans, gmm, agglomerative, all}` and `--stage {baseline, optimized, both}`.

### 4.2 Test Suite
18 comprehensive unit tests using synthetic `make_blobs` data across 4 test suites:
- `tests/test_clustering_infra.py` (6 tests): schema verification, deduplication, tie-breaking logic, CLI end-to-end execution.
- `tests/test_kmeans_model.py` (5 tests): baseline scores, reproducibility, profiling, post-hoc file formatting, PCA generation.
- `tests/test_gmm_model.py` (3 tests): baseline scores, BIC metric extraction, reproducibility.
- `tests/test_agglomerative_model.py` (4 tests): sample index persistence, `assign_all_rows` centroid projection, scoring integrity.
- **Result**: `18 passed in 4.86s` (100% passing).

---

## 5. Real-Data Baseline Experimental Results

All three algorithms were executed on the real preprocessed dataset ($N = 78,092$).

### 5.1 Comparative Performance Summary
*Source: `outputs/clustering/results_clustering.csv`*

| Algorithm | Stage | $k$ | Silhouette Score (↑) | Davies-Bouldin Index (↓) | Extra Metric Name | Extra Metric Value | Fit Time | Evaluation Sample |
|---|---|---|---|---|---|---|---|---|
| **K-Means** | baseline | 5 | **0.1564** | **1.6480** | `inertia` | 385,973.74 | **0.16s** | 78,092 (full) |
| **Agglomerative** | baseline | 5 | **0.1487** | **1.6714** | `sample_size` | 8,000.0 | **2.33s** | 8,000 sample |
| **GMM** | baseline | 5 | **0.1239** | **1.9392** | `bic` | -16,994,321.23 | **3.36s** | 78,092 (full) |

**Observations**:
- **K-Means** achieved the highest Silhouette score (0.1564) and best Davies-Bouldin index (1.6480), executing in just 0.16 seconds.
- **Agglomerative Clustering** achieved a competitive Silhouette (0.1487) and Davies-Bouldin (1.6714) on the 8,000-row representative sample.
- **GMM** with full covariance matrices had a lower Silhouette (0.1239) and higher Davies-Bouldin (1.9392), as soft probabilistic Gaussian boundaries naturally overlap more than hard Euclidean partitions.

---

## 6. Discovered Customer Segments & Profiles

### 6.1 K-Means Baseline Segments ($k=5$)
*PCA Figure: `outputs/clustering/figures/pca_kmeans_baseline.png`*
1. **Cluster 0 (30.4%, $n=23,766$) — Long-Lead Group & Tour Bookers**: Booked ~195 days in advance through travel agencies, lower ADR (\$86.02), standard Room A.
2. **Cluster 1 (20.2%, $n=15,801$) — Last-Minute Short Stays**: Urgent booking (~19 days lead time), 1.67 nights stay, ADR \$108.61, transient online channels.
3. **Cluster 2 (11.4%, $n=8,877$) — High-Spending Family / Group Stays**: Largest party size (3.20 guests), highest ADR (\$160.06), larger Room Type D.
4. **Cluster 3 (2.1%, $n=1,631$) — Repeat Corporate Loyalists**: 100% repeated guests (`IsRepeatedGuest = 1.0`), solo business stays (1.36 guests), corporate booking channel.
5. **Cluster 4 (35.9%, $n=28,017$) — Extended Leisure Vacationers**: Longest stay duration (4.14 nights), couples (1.92 guests), booked ~100 days in advance.

### 6.2 GMM Baseline Segments ($k=5$)
*PCA Figure: `outputs/clustering/figures/pca_gmm_baseline.png`*
- **Cluster 0 (24.1%, $n=18,856$)**: Non-refundable group travel (70.6% Groups, 65.4% Non-Refundable deposit), ~190 days lead time.
- **Cluster 2 (4.6%, $n=3,569$)**: Premium luxury family suites (highest ADR at \$180.86, 48.6% Room Type F).
- **Cluster 3 (2.1%, $n=1,631$)**: Exact isolation of repeat corporate guests ($100\%$ repeated).
- **Cluster 4 (65.1%, $n=50,830$)**: Mainstream online couple vacationers with standard no-deposit terms.

### 6.3 Agglomerative Baseline Segments ($k=5$)
*PCA Figure: `outputs/clustering/figures/pca_agglomerative_baseline.png`*
- **Cluster 0 (51.2%, $n=39,985$)**: Standard online transient bookings (~67 days lead time, ADR \$108.42).
- **Cluster 1 (28.7%, $n=22,410$)**: Offline tour operator packages (~178 days lead time, group transient).
- **Cluster 2 (5.9%, $n=4,615$)**: Extreme advance group bookings (221 days lead time, non-refundable deposits, prior cancellation history).
- **Cluster 3 (12.1%, $n=9,449$)**: High-value multi-guest family stays (3.19 guests, \$157.16 ADR).
- **Cluster 4 (2.1%, $n=1,633$)**: Corporate and repeat travellers ($99.9\%$ repeated guests).

---

## 7. Post-Hoc Cancellation Risk Insights

> [!IMPORTANT]
> The target variable `IsCanceled` was **strictly excluded** from all feature selection, scaling, and clustering models. These cancellation rates were computed **after clustering** to evaluate the managerial and operational value of the clusters.

| Segment Description | Model & Cluster | Segment Size ($n$) | Cancellation Rate | Overall Baseline (42.2%) | Operational Risk Level |
|---|---|---|---|---|---|
| **Pathological Extreme Group Bookings** | Agglomerative #2 | 4,615 | **99.98%** | +57.76% | **Extreme Risk**: 4,614 out of 4,615 bookings were cancelled. Agglomerative clustering uniquely grouped these extreme-advance, non-refundable group packages. |
| **Non-Refundable Advance Groups** | GMM #0 | 18,856 | **77.67%** | +35.45% | **Critical Risk**: Groups booked >6 months ahead cancel over 3 out of 4 times. |
| **Long-Lead Travel Agency Groups** | K-Means #0 | 23,766 | **63.26%** | +21.04% | **High Risk**: Advance group tour blocks require proactive overbooking buffers and re-confirmation. |
| **Offline Tour Packages** | Agglomerative #1 | 22,410 | **52.66%** | +10.44% | **Elevated Risk**: Traditional offline package channels show higher attrition than online bookings. |
| **Mainstream Online Leisure Couples** | K-Means #4 / GMM #4 | ~28k–50k | **30.6% – 37.7%** | -4.5% to -11.6% | **Low-Moderate Risk**: Standard vacationers with stable booking fidelity. |
| **Corporate Loyal Repeat Guests** | All Models #3 / #4 | ~1,631 | **25.6% – 25.7%** | -16.6% | **Low Risk**: Repeat corporate guests consistently show superior reliability. |
| **Last-Minute Short Stays** | K-Means #1 | 15,801 | **22.74%** | -19.48% | **Lowest Risk**: Travellers booking <3 weeks out almost never cancel. |

---

## 8. Summary of Generated Project Files

### Core Modules & Tests:
- [src/features/clustering_features.py](file:///c:/Users/aa/Desktop/ML/ML%20project/src/features/clustering_features.py) *(Mariam)*
- [src/preprocessing/clustering_preprocessing.py](file:///c:/Users/aa/Desktop/ML/ML%20project/src/preprocessing/clustering_preprocessing.py) *(Mariam)*
- [src/evaluation/clustering_metrics.py](file:///c:/Users/aa/Desktop/ML/ML%20project/src/evaluation/clustering_metrics.py) *(Omar)*
- [src/tuning/clustering_search.py](file:///c:/Users/aa/Desktop/ML/ML%20project/src/tuning/clustering_search.py) *(Omar)*
- [src/clustering/kmeans_model.py](file:///c:/Users/aa/Desktop/ML/ML%20project/src/clustering/kmeans_model.py) *(Omar)*
- [src/clustering/gmm_model.py](file:///c:/Users/aa/Desktop/ML/ML%20project/src/clustering/gmm_model.py) *(Omar)*
- [src/clustering/agglomerative_model.py](file:///c:/Users/aa/Desktop/ML/ML%20project/src/clustering/agglomerative_model.py) *(Omar)*
- [src/clustering/plots.py](file:///c:/Users/aa/Desktop/ML/ML%20project/src/clustering/plots.py) *(Omar)*
- [main.py](file:///c:/Users/aa/Desktop/ML/ML%20project/main.py) *(Shared Entry Point)*
- [tests/](file:///c:/Users/aa/Desktop/ML/ML%20project/tests) (18 unit tests across 4 test suites, all passing)

### Generated Results & Figures:
- [outputs/clustering/results_clustering.csv](file:///c:/Users/aa/Desktop/ML/ML%20project/outputs/clustering/results_clustering.csv): Master results ledger.
- [outputs/clustering/agglomerative_sample_idx.csv](file:///c:/Users/aa/Desktop/ML/ML%20project/outputs/clustering/agglomerative_sample_idx.csv): Reproducible 8,000-row sample indices.
- [outputs/clustering/figures/raw_vs_preprocessed_comparison.png](file:///c:/Users/aa/Desktop/ML/ML%20project/outputs/clustering/figures/raw_vs_preprocessed_comparison.png): Visual distributions before and after preprocessing.
- [outputs/clustering/figures/pca_kmeans_baseline.png](file:///c:/Users/aa/Desktop/ML/ML%20project/outputs/clustering/figures/pca_kmeans_baseline.png): K-Means 2D PCA projection.
- [outputs/clustering/figures/pca_gmm_baseline.png](file:///c:/Users/aa/Desktop/ML/ML%20project/outputs/clustering/figures/pca_gmm_baseline.png): GMM 2D PCA projection.
- [outputs/clustering/figures/pca_agglomerative_baseline.png](file:///c:/Users/aa/Desktop/ML/ML%20project/outputs/clustering/figures/pca_agglomerative_baseline.png): Agglomerative 2D PCA projection.
- [artifacts/clustering/clustering_preprocessor.joblib](file:///c:/Users/aa/Desktop/ML/ML%20project/artifacts/clustering/clustering_preprocessor.joblib): Fitted ColumnTransformer.

---

## 9. Next Steps: Phase C (Optimization & Comparison)
1. **Hyperparameter Grid Search**:
   - K-Means: $k \in [2..10] \times n\_init \in [10, 20]$ (18 trials), generating the Elbow & Silhouette curve plot (`plot_k_selection`).
   - GMM: $n\_components \in [2..10] \times covariance\_type \in [full, tied, diag, spherical]$ (36 trials), BIC/AIC curve plot, and soft posterior confidence report (`gmm_confidence.csv`).
   - Agglomerative: $n\_clusters \in [2..8] \times linkage \in [ward, average, complete]$ (21 trials) on the 8,000-row sample, plus hierarchical dendrogram plot (`plot_dendrogram`).
2. **Model Comparison & Ranking (`src/clustering/compare.py`)**:
   - Automated side-by-side table comparing baseline vs. optimized for all 3 algorithms.
   - Grouped bar chart comparison.
   - Final algorithm ranking based on the project rule (primary Silhouette, secondary Davies-Bouldin, tie-break fewer clusters).
