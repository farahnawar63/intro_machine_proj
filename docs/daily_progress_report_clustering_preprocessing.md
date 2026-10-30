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

#### Critical Feature Discussion: `DepositType` & Outcome-Encoding Sensitivity Check
In our temporal leakage audit, `DepositType` is retained because deposit policies are contracted at the exact moment of booking (satisfying the point-of-booking rule). However, our post-hoc evaluation revealed that Agglomerative Cluster #2 (4,615 bookings) exhibited a 99.98% cancellation rate, driven almost entirely by the interaction of non-refundable deposits (`DepositType = "Non Refund"`) and prior cancellations.

While not strict target leakage by timing definition, this raises the valid question of whether `DepositType` effectively "encodes a final outcome" (as non-refundable terms in this dataset were overwhelmingly assigned to group tour blocks that subsequently cancelled). We retained `DepositType` in the Phase A/B baselines to document its behavioral segmentation impact, but to rigorously test whether customer segmentation remains meaningful without this outcome-correlated proxy, we will evaluate clustering without `DepositType` in Milestone 2 as a sensitivity check.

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
  - *Preprocessed Space PCA (right)*: Displays a normalized multidimensional geometry with interpretable customer segments and overlapping boundaries spread across both principal components ($17.9\%$ PC1, $14.1\%$ PC2). The silhouette scores (0.12–0.16) indicate that clusters naturally overlap rather than forming isolated, strictly separated islands.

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

| Algorithm | Stage | $k$ | Silhouette Score (↑) | Davies-Bouldin Index (↓) | Extra Metric Name | Extra Metric Value | Fit Time | Evaluation Sample (Silhouette / Davies-Bouldin) |
|---|---|---|---|---|---|---|---|---|
| **K-Means** | baseline | 5 | **0.1564** | **1.6480** | `inertia` | 385,973.74 | **0.16s** | 10,000 sample / 78,092 full |
| **Agglomerative** | baseline | 5 | **0.1487** | **1.6714** | `sample_size` | 8,000.0 | **2.33s** | 8,000 sample / 8,000 sample |
| **GMM** | baseline | 5 | **0.1239** | **1.9392** | `bic` | -16,994,321.23 | **3.36s** | 10,000 sample / 78,092 full |

> [!NOTE]
> **Evaluation Sampling Note**: For K-Means and GMM, the Silhouette score is evaluated on a seeded 10,000-row subsample to prevent quadratic $O(n^2)$ memory bottlenecks, while the Davies-Bouldin index is computed on the full 78,092 rows. For Agglomerative Clustering, both metrics are computed strictly on the 8,000-row fitted sample (with the remaining 70,092 rows assigned to nearest centroids for profiling). Direct cross-algorithm score comparisons are approximate for this reason.

**Observations**:
- **K-Means** achieved the highest Silhouette score (0.1564) and best Davies-Bouldin index (1.6480), executing in just 0.16 seconds.
- **Agglomerative Clustering** achieved a competitive Silhouette (0.1487) and Davies-Bouldin (1.6714) on the 8,000-row representative sample.
- **GMM** with full covariance matrices had a lower Silhouette (0.1239) and higher Davies-Bouldin (1.9392), as soft probabilistic Gaussian boundaries naturally overlap more than hard Euclidean partitions.

---

## 6. Discovered Customer Segments & Profiles

### 6.1 K-Means Baseline Segments ($k=5$)
*PCA Figure: `outputs/clustering/figures/pca_kmeans_baseline.png`*

> [!NOTE]
> All cluster names below and throughout this section are qualitative analyst interpretations based on centroid and median profiles, not ground truth classes.

1. **Cluster 0 (30.4%, $n=23,766$) — [Interpretation: Long-Lead Group & Tour Bookers]**: Booked ~195 days in advance through travel agencies, lower ADR (\$86.02), standard Room A.
2. **Cluster 1 (20.2%, $n=15,801$) — [Interpretation: Last-Minute Short Stays]**: Urgent booking (~19 days lead time), 1.67 nights stay, ADR \$108.61, transient online channels. Represents the segment with the lowest cancellation rate (22.74% vs. 42.22% overall baseline).
3. **Cluster 2 (11.4%, $n=8,877$) — [Interpretation: High-Spending Family / Group Stays]**: Largest party size (3.20 guests), highest ADR (\$160.06), larger Room Type D.
4. **Cluster 3 (2.1%, $n=1,631$) — [Interpretation: Repeat Corporate Loyalists]**: 100% repeated guests (`IsRepeatedGuest = 1.0`), solo business stays (1.36 guests), corporate booking channel.
5. **Cluster 4 (35.9%, $n=28,017$) — [Interpretation: Extended Leisure Vacationers]**: Longest stay duration (4.14 nights), couples (1.92 guests), booked ~100 days in advance.

### 6.2 GMM Baseline Segments ($k=5$)
*PCA Figure: `outputs/clustering/figures/pca_gmm_baseline.png`*
- **Cluster 0 (24.1%, $n=18,856$) — [Interpretation: Non-Refundable Group Travel]**: Non-refundable group travel (70.6% Groups, 65.4% Non-Refundable deposit), ~190 days lead time.
- **Cluster 2 (4.6%, $n=3,569$) — [Interpretation: Premium Luxury Family Suites]**: Highest ADR segment (\$180.86), 48.6% Room Type F.
- **Cluster 3 (2.1%, $n=1,631$) — [Interpretation: Repeat Corporate Guests]**: 100% repeated guests (`IsRepeatedGuest = 1.0`).
- **Cluster 4 (65.1%, $n=50,830$) — [Interpretation: Mainstream Online Couple Vacationers]**: Mainstream online couple vacationers with standard no-deposit terms.

### 6.3 Agglomerative Baseline Segments ($k=5$)
*PCA Figure: `outputs/clustering/figures/pca_agglomerative_baseline.png`*
- **Cluster 0 (51.2%, $n=39,985$) — [Interpretation: Standard Online Transient Bookings]**: Standard online transient bookings (~67 days lead time, ADR \$108.42).
- **Cluster 1 (28.7%, $n=22,410$) — [Interpretation: Traditional Offline Tour Operator Packages]**: Offline tour operator packages (~178 days lead time, group transient).
- **Cluster 2 (5.9%, $n=4,615$) — [Interpretation: Extreme Advance Non-Refundable Groups]**: Extreme advance group bookings (221 days lead time, non-refundable deposits, prior cancellation history).
- **Cluster 3 (12.1%, $n=9,449$) — [Interpretation: High-Value Family / Multi-Guest Stays]**: High-value multi-guest family stays (3.19 guests, \$157.16 ADR).
- **Cluster 4 (2.1%, $n=1,633$) — [Interpretation: Corporate and Repeat Travellers]**: Corporate and repeat travellers ($99.9\%$ repeated guests).

---

## 7. Post-Hoc Cancellation Risk Insights

> [!IMPORTANT]
> The target variable `IsCanceled` was **strictly excluded** from all feature selection, scaling, and clustering models. These cancellation rates were computed **after clustering** to evaluate the managerial and operational value of the clusters.
>
> **DepositType Sensitivity Note**: Agglomerative Cluster #2 is characterized by non-refundable deposits and prior cancellations, resulting in a 99.98% cancellation rate. While known at booking time, this strong association prompts the question of whether `DepositType` encodes an outcome. A sensitivity check excluding `DepositType` will be conducted in Milestone 2.

| Hypothesized Segment Interpretation | Model & Cluster | Segment Size ($n$) | Cancellation Rate | Overall Baseline (42.2%) | Operational Risk Level |
|---|---|---|---|---|---|
| **[Interpretation: Pathological Extreme Group Bookings]** | Agglomerative #2 | 4,615 | **99.98%** | +57.76% | **Extreme Risk**: 4,614 out of 4,615 bookings were cancelled. Agglomerative clustering uniquely isolated this pathological cluster characterized by extreme lead times and prior cancellations. |
| **[Interpretation: Non-Refundable Advance Groups]** | GMM #0 | 18,856 | **77.67%** | +35.45% | **Critical Risk**: Groups booked >6 months ahead cancel over 3 out of 4 times. |
| **[Interpretation: Long-Lead Travel Agency Groups]** | K-Means #0 | 23,766 | **63.26%** | +21.04% | **High Risk**: Advance group tour blocks require proactive overbooking buffers and re-confirmation. |
| **[Interpretation: Offline Tour Packages]** | Agglomerative #1 | 22,410 | **52.66%** | +10.44% | **Elevated Risk**: Traditional offline package channels show higher attrition than online bookings. |
| **[Interpretation: Mainstream Online Leisure Couples]** | K-Means #4 / GMM #4 | ~28k–50k | **30.6% – 37.7%** | -4.5% to -11.6% | **Low-Moderate Risk**: Standard vacationers with stable booking fidelity. |
| **[Interpretation: Corporate Loyal Repeat Guests]** | All Models #3 / #4 | ~1,631 | **25.6% – 25.7%** | -16.6% | **Low Risk**: Repeat corporate guests consistently show superior reliability. |
| **[Interpretation: Last-Minute Short Stays]** | K-Means #1 | 15,801 | **22.74%** | -19.48% | **Lowest Risk**: Travellers booking <3 weeks out have the lowest cancellation rate (22.74% vs. 42.22% overall). |

---

## 8. Summary of Generated Project Files

### Core Modules & Tests:
- [src/features/clustering_features.py](../src/features/clustering_features.py) *(Mariam)*
- [src/preprocessing/clustering_preprocessing.py](../src/preprocessing/clustering_preprocessing.py) *(Mariam)*
- [src/evaluation/clustering_metrics.py](../src/evaluation/clustering_metrics.py) *(Omar)*
- [src/tuning/clustering_search.py](../src/tuning/clustering_search.py) *(Omar)*
- [src/clustering/kmeans_model.py](../src/clustering/kmeans_model.py) *(Omar)*
- [src/clustering/gmm_model.py](../src/clustering/gmm_model.py) *(Omar)*
- [src/clustering/agglomerative_model.py](../src/clustering/agglomerative_model.py) *(Omar)*
- [src/clustering/plots.py](../src/clustering/plots.py) *(Omar)*
- [main.py](../main.py) *(Shared Entry Point)*
- [tests/](../tests) (18 unit tests across 4 test suites, all passing)

### Generated Results & Figures:
- [outputs/clustering/results_clustering.csv](../outputs/clustering/results_clustering.csv): Master results ledger.
- [outputs/clustering/agglomerative_sample_idx.csv](../outputs/clustering/agglomerative_sample_idx.csv): Reproducible 8,000-row sample indices.
- [outputs/clustering/figures/raw_vs_preprocessed_comparison.png](../outputs/clustering/figures/raw_vs_preprocessed_comparison.png): Visual distributions before and after preprocessing.
- [outputs/clustering/figures/pca_kmeans_baseline.png](../outputs/clustering/figures/pca_kmeans_baseline.png): K-Means 2D PCA projection.
- [outputs/clustering/figures/pca_gmm_baseline.png](../outputs/clustering/figures/pca_gmm_baseline.png): GMM 2D PCA projection.
- [outputs/clustering/figures/pca_agglomerative_baseline.png](../outputs/clustering/figures/pca_agglomerative_baseline.png): Agglomerative 2D PCA projection.
- [artifacts/clustering/clustering_preprocessor.joblib](../artifacts/clustering/clustering_preprocessor.joblib): Fitted ColumnTransformer.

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
