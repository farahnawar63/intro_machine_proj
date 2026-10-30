# GMM & Agglomerative Clustering — Baselines

Owner: Omar · Preprocessing contract: Mariam

> **Status: Phase B Baselines COMPLETED.** Both Gaussian Mixture Model (GMM) and Agglomerative (Hierarchical) clustering baselines have been implemented, tested on synthetic data, and executed on the real City Hotel dataset (78,092 cleaned rows).
> All numbers, cluster profiles, post-hoc rates, and figures below are derived strictly from the generated output files.

---

## 1. Experimental Setup & Methodology

| Item | GMM Baseline | Agglomerative Baseline |
|---|---|---|
| **Cluster count ($k$)** | `k_baseline: 5` (`n_components=5`) | `k_baseline: 5` (`n_clusters=5`) |
| **Model class** | `sklearn.mixture.GaussianMixture` | `sklearn.cluster.AgglomerativeClustering` |
| **Defaults / Covariance / Linkage** | `covariance_type="full"`, `init_params="kmeans"` | `linkage="ward"` (Euclidean variance minimization) |
| **Random State / Seed** | `seed: 42` | `seed: 42` |
| **Data Scope & Scaling Strategy** | All 78,092 rows | Seeded 8,000-row sample for fitting (see justification below) |
| **Validation Scoring** | 10,000-row seeded silhouette; all-row Davies-Bouldin | 8,000-row sample silhouette & Davies-Bouldin |
| **Extra Metric** | Bayesian Information Criterion (BIC) | Sample size (`sample_size: 8000`) |

### Subsampling Justification for Agglomerative Clustering
Hierarchical clustering requires computing and storing a full pairwise distance matrix ($O(n^2)$ memory and $O(n^3)$ merge operations). For $n = 78,092$ rows, a pairwise distance matrix would require $\approx 3.05 \times 10^9$ float64 entries, consuming over **24.4 GB of RAM**, resulting in out-of-memory errors on standard systems.
- **Solution:** In accordance with the methodology, an unbiased random sample of `sample_size = 8000` rows is drawn with `seed: 42`. The row indices are saved to `outputs/clustering/agglomerative_sample_idx.csv` for exact reproducibility.
- **Full Dataset Inference (`assign_all_rows`):** Cluster centroids are computed from the 8,000 sample assignments. The remaining 70,092 rows are assigned to their nearest sample-cluster centroid via Euclidean distance. This documented approximation ensures that cluster profiles and 2D PCA plots reflect the complete booking population.
- **Scoring Integrity:** Silhouette and Davies-Bouldin scores are evaluated strictly on the 8,000 sample rows, and the result row's `params` explicitly records `"scored_on": "sample"`.

---

## 2. Baseline Results Summary

Source: `outputs/clustering/results_clustering.csv` (rows `gmm, baseline` and `agglomerative, baseline`).

| Algorithm | Stage | $k$ | Silhouette (↑) | Davies-Bouldin (↓) | Extra Metric Name | Extra Metric Value | Fit Seconds | Evaluation Sample (Silhouette / Davies-Bouldin) |
|---|---|---|---|---|---|---|---|---|
| **`gmm`** | `baseline` | 5 | **0.1239** | **1.9392** | `bic` | **-16,994,321.23** | 3.36s | 10,000 sample / 78,092 full |
| **`agglomerative`** | `baseline` | 5 | **0.1487** | **1.6714** | `sample_size` | **8,000.0** | 2.33s | 8,000 sample / 8,000 sample |
| *`kmeans` (reference)* | `baseline` | 5 | *0.1564* | *1.6480* | `inertia` | *385,973.74* | *0.16s* | *10,000 sample / 78,092 full* |

> [!NOTE]
> **Evaluation Sample Breakdown & Cross-Algorithm Comparison Note:**
> - For **GMM** and **K-Means**, Silhouette is evaluated on a seeded 10,000-row sample to prevent quadratic memory limits, while Davies-Bouldin is computed on the full 78,092 rows.
> - For **Agglomerative Clustering**, both Silhouette and Davies-Bouldin are computed strictly on the 8,000-row fitted sample (with the remaining 70,092 rows assigned via nearest centroids for profiling).
> - Direct score comparisons across algorithms are therefore **approximate** due to differing sample scopes.

---

## 3. Visualizations

- **GMM Baseline PCA:** `outputs/clustering/figures/pca_gmm_baseline.png` — 2-D PCA projection displaying ellipsoidal soft-density clustering with overlapping boundaries.
- **Agglomerative Baseline PCA:** `outputs/clustering/figures/pca_agglomerative_baseline.png` — 2-D PCA projection displaying Ward hierarchical clusters mapped across the full dataset. Visual inspection reveals interpretable customer segments with overlapping boundaries, matching internal silhouette scores of 0.12–0.15.

---

## 4. GMM Cluster Profiles & Interpretation

Source: `outputs/clustering/cluster_profiles_gmm_baseline.csv`.

> [!NOTE]
> Cluster labels are qualitative analyst interpretations based on centroid and median profiles, not ground truth classes.

| Cluster | Size | Share | Mean LeadTime | Mean TotalNights | Mean TotalGuests | Mean ADR | Dominant MarketSegment | Dominant DepositType | Room | Plain-Language Interpretation |
|---|---|---|---|---|---|---|---|---|---|---|
| **0** | 18,856 | 24.1% | 189.9 days | 2.60 | 1.79 | $89.86 | Groups (70.6%) | Non Refund (65.4%) | A (100.0%) | **[Interpretation: Non-Refundable Group Travel]**: Heavy advance booking through travel agencies with mandatory non-refundable deposits. |
| **1** | 3,206 | 4.1% | 39.3 days | 2.30 | 1.41 | $91.96 | Corporate (63.9%) | No Deposit (85.0%) | A (78.6%) | **[Interpretation: Corporate Business Travel]**: Solo/pair corporate travellers with moderate lead times and business rates. |
| **2** | 3,569 | 4.6% | 70.8 days | 3.48 | 3.19 | $180.86 | Online TA (72.0%) | No Deposit (99.4%) | F (48.6%) | **[Interpretation: Premium Family Suites]**: Highest spending segment ($180.86 ADR) booking suites and family rooms (Room Type F). |
| **3** | 1,631 | 2.1% | 43.7 days | 1.94 | 1.36 | $79.95 | Corporate (55.2%) | No Deposit (96.2%) | A (88.2%) | **[Interpretation: Loyal Repeat Guests]**: 100% repeated guests (`IsRepeatedGuest = 1.0`), short business stays, frequent prior bookings. |
| **4** | 50,830 | 65.1% | 90.2 days | 3.19 | 1.99 | $109.42 | Online TA (69.3%) | No Deposit (100.0%) | A (76.4%) | **[Interpretation: Mainstream Couple Vacationers]**: The large core of the hotel's business; couples booking online with standard deposits. |

---

## 5. Agglomerative Cluster Profiles & Interpretation

Source: `outputs/clustering/cluster_profiles_agglomerative_baseline.csv`.

> [!NOTE]
> Cluster labels are qualitative analyst interpretations based on centroid and median profiles, not ground truth classes.

| Cluster | Size | Share | Mean LeadTime | Mean TotalNights | Mean TotalGuests | Mean ADR | Dominant MarketSegment | Dominant DepositType | Room | Plain-Language Interpretation |
|---|---|---|---|---|---|---|---|---|---|---|
| **0** | 39,985 | 51.2% | 67.2 days | 3.16 | 1.80 | $108.42 | Online TA (73.9%) | No Deposit (98.6%) | A (77.7%) | **[Interpretation: Standard Online Leisure Bookings]**: Short-to-moderate lead time, couples, standard room A, no deposit. |
| **1** | 22,410 | 28.7% | 177.8 days | 2.68 | 1.78 | $89.55 | Offline TA/TO (49.0%) | No Deposit (59.7%) | A (97.4%) | **[Interpretation: Traditional Travel Agency / Tour Groups]**: Long advance notice through tour operators; party/group transient bookings. |
| **2** | 4,615 | 5.9% | 220.9 days | 2.54 | 1.84 | $79.99 | Groups (58.4%) | Non Refund (69.3%) | A (96.9%) | **[Interpretation: Extreme Advance Group Packages]**: Highest lead time (>7 months), non-refundable deposits, prior cancellation history (mean 1.02). |
| **3** | 9,449 | 12.1% | 90.0 days | 3.46 | 3.19 | $157.16 | Online TA (81.8%) | No Deposit (99.7%) | D (40.6%) | **[Interpretation: High-Value Family / Multi-Guest Stays]**: Over 3 guests per room, higher room tier (Room D), elevated ADR ($157.16). |
| **4** | 1,633 | 2.1% | 43.9 days | 1.94 | 1.36 | $79.94 | Corporate (55.1%) | No Deposit (96.2%) | A (88.2%) | **[Interpretation: Corporate & Repeat Travellers]**: 99.9% repeated guests, solo business travellers booking via corporate channels. |

---

## 6. Post-Hoc Cancellation Analysis

Sources: `outputs/clustering/posthoc_cancel_rate_gmm_baseline.csv` and `outputs/clustering/posthoc_cancel_rate_agglomerative_baseline.csv`.

> [!NOTE]
> `IsCanceled` was completely excluded from feature selection, scaling, and clustering fitting. This post-hoc evaluation is strictly for risk assessment and operational insights.
>
> **Critical Feature Discussion: `DepositType` Outcome-Proxy Sensitivity:**
> Agglomerative Cluster #2 exhibits a 99.98% cancellation rate (4,614 out of 4,615 bookings cancelled). This cluster is driven by the interaction of non-refundable deposits (`DepositType = 'Non Refund'`) and prior cancellations. While both attributes are known at booking time and therefore pass the temporal leakage rule, non-refundable terms in this dataset heavily correlate with group blocks that subsequently cancel, prompting the question of whether `DepositType` encodes an outcome. We retained the feature in baselines to capture real booking conditions, and will test clustering without `DepositType` in Milestone 2 as a sensitivity check.

### GMM Baseline Post-Hoc Cancellation Rates
| Cluster | Bookings ($n$) | Cluster Cancel Rate | Dataset Cancel Rate | Variance vs Overall | Operational Risk Assessment |
|---|---|---|---|---|---|
| **0** | 18,856 | **77.67%** | 42.22% | +35.45% | **Critical Risk**: Non-refundable advance groups show an overwhelming 77.7% cancellation rate. |
| **1** | 3,206 | **31.63%** | 42.22% | -10.59% | **Low-Moderate Risk**: Corporate business bookings. |
| **2** | 3,569 | **37.80%** | 42.22% | -4.42% | **Moderate Risk**: Family suite vacationers. |
| **3** | 1,631 | **25.63%** | 42.22% | -16.59% | **Low Risk**: Repeat guests demonstrate strong booking fidelity. |
| **4** | 50,830 | **30.58%** | 42.22% | -11.64% | **Low Risk**: Mainstream online bookings maintain below-average cancellation. |

### Agglomerative Baseline Post-Hoc Cancellation Rates
| Cluster | Bookings ($n$) | Cluster Cancel Rate | Dataset Cancel Rate | Variance vs Overall | Operational Risk Assessment |
|---|---|---|---|---|---|
| **0** | 39,985 | **31.49%** | 42.22% | -10.73% | **Low Risk**: Online transient bookings. |
| **1** | 22,410 | **52.66%** | 42.22% | +10.44% | **High Risk**: Offline tour operator packages have elevated cancellation rates. |
| **2** | 4,615 | **99.98%** | 42.22% | +57.76% | **Extreme Risk (Near 100%)**: Almost every booking in this cluster was cancelled (4,614 out of 4,615). Agglomerative clustering uniquely isolated this pathological cluster driven by non-refundable deposits and prior cancellations. |
| **3** | 9,449 | **37.52%** | 42.22% | -4.70% | **Moderate Risk**: Multi-guest family vacationers. |
| **4** | 1,633 | **25.72%** | 42.22% | -16.50% | **Low Risk**: Corporate and repeat guests. |
