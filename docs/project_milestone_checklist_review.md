# CSE382 Machine Learning Project — Master Milestone & Pair Tracking Checklist

**Project:** City Hotel Booking Analysis & Prediction (`data/H2.csv`)  
**Repository:** [`https://github.com/farahnawar63/intro_machine_proj`](https://github.com/farahnawar63/intro_machine_proj)  
**Branch:** `main` (Latest synchronized commit: `63fa011`)  
**Assessment Breakdown:** Individual Discussion (40%), Technical Implementation (40%), Written Report (20%)  
**Last Updated:** November 5, 2026 (Milestone 1 Deadline Day)  

---

## 1. Executive Summary & Current Team Health

| Pair | Task Domain | Members | Git Contribution Status | Milestone 1 Readiness | Key Current Gap |
|:---|:---|:---|:---:|:---:|:---|
| **Pair 1** | **Regression (ADR)** | Farida ElGanzoury & Sarah Ayman | **Active & Pushed** (`clean.py`, `regression_pipeline.py`, `cleaning_log.md`, `regression_features.md`, `ml_pre.ipynb`) | **~75% Ready** | Baseline model needs script in `src/regression/` & metrics in `outputs/results_regression.csv` |
| **Pair 2** | **Classification (IsCanceled)** | Farah Nawar (& Partner) | **Active & Pushed** (`src/preprocessing/Classification_v2.ipynb`) | **~60% Ready** | Pipeline and baseline model need to be exported from notebook into modular `.py` scripts in `src/` |
| **Pair 3** | **Clustering + App & Assembly** | Omar Magdy & Mariam Ghazal | **Active & Fully Integrated** (Full clustering package, 3 baselines, tests, outputs, docs) | **100% Ready (Ahead of Schedule)** | Assembling consolidated Milestone 1 report & submission ZIP draft |

---

## 2. Deep-Dive Status by Pair

### Pair 1: Farida ElGanzoury & Sarah Ayman — Regression (`ADR`)
- **Key Deliverables Pushed**:
  - `src/preprocessing/clean.py`: Central data cleaning module. Standardizes text, strips whitespace, handles missing values (imputes `Children` with 0, maps `NULL` text in `Agent`/`Company` to `'Unknown'`), and drops exact duplicate rows (25,902 rows removed, reducing dataset from 79,330 to 53,428). Also filters non-positive ADR (`ADR <= 0`) and extreme outlier `ADR > 1000`.
  - `outputs/cleaning_log.md`: Detailed changelog recording issue, rows affected, decisions, and row counts before and after.
  - `outputs/regression_features.md`: Full 31-column decision matrix with strict booking-time leakage justifications (dropping `IsCanceled`, `AssignedRoomType`, `ReservationStatus`, `ReservationStatusDate`) and application form specifications.
  - `src/preprocessing/regression_pipeline.py`: Production-ready `scikit-learn` Pipeline featuring custom `FeatureAdder` (`TotalNights`, `TotalGuests`, `ZeroNights`, `HasCompany`) and `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`.
  - `src/preprocessing/reg data load&split & eda.py` & `notebooks/ml_pre.ipynb`: EDA, distributions, correlations, and initial splitting.
- **Immediate Gaps for Milestone 1**:
  - [ ] Implement baseline model script in `src/regression/` (e.g. `linear_model.py` or `baseline_regression.py`) executing Ridge/LinearRegression with 5-fold CV.
  - [ ] Log baseline metrics (MAE, RMSE, $R^2$) to `outputs/results_regression.csv`.

---

### Pair 2: Farah Nawar (& Partner) — Classification (`IsCanceled`)
- **Key Deliverables Pushed**:
  - `src/preprocessing/Classification_v2.ipynb`: Comprehensive Jupyter notebook containing:
    - Data cleaning, string normalization, dropping outcome features (`ReservationStatus`, `ReservationStatusDate`).
    - Categorical encoding explorations: `df 2.0` (label encoding / categorical codes) and `df 3.0` (one-hot encoding).
    - Detailed EDA visual suite: summary statistics, box plots, histograms, cancellation rate group-bys, heat maps, pie charts.
    - Normalization experiments and train/test splits.
- **Immediate Gaps for Milestone 1**:
  - [ ] Export preprocessing logic into a clean, reusable python module: `src/preprocessing/classification_pipeline.py`.
  - [ ] Write markdown feature table with booking-time leakage decisions: `outputs/classification_features.md`.
  - [ ] Implement baseline classifier script in `src/classification/` (e.g. `logistic_model.py`) with 5-fold CV.
  - [ ] Log baseline metrics (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix) to `outputs/results_classification.csv`.

---

### Pair 3: Omar Magdy & Mariam Ghazal — Clustering & Customer Segmentation
- **Key Deliverables Pushed**:
  - `src/features/clustering_features.py` & `docs/clustering_features_doc.md`: 12-feature subset at booking time with leakage audit.
  - `src/preprocessing/clustering_preprocessing.py`: Standalone preprocessing pipeline (cleaning, 99th percentile clipping, log1p scaling, OneHotEncoder) generating `artifacts/clustering/clustering_preprocessor.joblib`.
  - `src/evaluation/clustering_metrics.py`: Standardized 11-column evaluation ledger schema and non-duplicating CSV logger.
  - `src/tuning/clustering_search.py`: Cartesian grid search engine with multi-criteria unsupervised ranking (Silhouette $\to$ Davies-Bouldin $\to$ fewer clusters).
  - `src/clustering/kmeans_model.py`: K-Means baseline ($k=5$), cluster profiler, and post-hoc cancellation rate evaluator.
  - `src/clustering/gmm_model.py`: Gaussian Mixture Model baseline ($k=5$), full covariance, BIC logging.
  - `src/clustering/agglomerative_model.py`: Agglomerative baseline ($k=5$), reproducible 8,000-row sampling (`agglomerative_sample_idx.csv`), and nearest-centroid projection `assign_all_rows` across all 78,092 rows.
  - `src/clustering/plots.py`: Publication-grade headless 2D PCA visualization suite.
  - `main.py` CLI Dispatcher: `python main.py cluster --algorithm {kmeans, gmm, agglomerative, all} --stage {baseline, optimized, both}`.
  - `tests/`: 18 passing unit tests (`pytest tests/`).
  - `outputs/clustering/`: Complete results ledger (`results_clustering.csv`), cluster profiles, post-hoc risk analyses, and 4 high-res PCA / distribution figures.
  - `docs/`: Comprehensive reports (`daily_progress_report_clustering_preprocessing.md`, `clustering_kmeans.md`, `clustering_gmm_agglomerative.md`, `clustering_review_guide.md`).
- **Immediate Responsibilities for Milestone 1 (Assembly Lead)**:
  - [ ] Consolidate Pair 1, Pair 2, and Pair 3 sections into the Milestone 1 Progress Report draft.
  - [ ] Prepare clean-clone verification and verify `README.md` with commit SHA and run commands.

---

## 3. Master Milestone Checklist

```
Legend:
  [x] Completed & verified in Git main branch
  [/] Partially completed (in progress / notebook form)
  [ ] Pending implementation
```

### Milestone 1 — Foundations, Preprocessing, EDA & Baselines
**Due Date:** Thursday, November 5, 2026, 23:59 Cairo Time

#### Shared & Data Infrastructure
- [x] Shared data cleaning logic established (`src/preprocessing/clean.py`)
- [x] Exact duplicate rows audit and decision documented (25,902 dropped before split)
- [x] Handling of missing values defined (Children $\to$ 0, Agent/Company NULL $\to$ `'Unknown'`)
- [x] Removal of zero-guest bookings (`Adults + Children + Babies == 0`)
- [x] Deterministic 80/20 train/test split with `seed: 42`
- [x] Central configuration established (`config.yaml`)

#### Pair 1: Regression (ADR)
- [x] Feature selection decision matrix across all 31 columns (`outputs/regression_features.md`)
- [x] Strict booking-time leakage audit (drop `IsCanceled`, `AssignedRoomType`, `ReservationStatus*`)
- [x] Filtering of non-positive ADR (`ADR <= 0`) and extreme outlier (`ADR > 1000`)
- [x] Sklearn preprocessing pipeline with `FeatureAdder` and target `log1p(ADR)` transform (`regression_pipeline.py`)
- [x] EDA distributions and correlations completed (`notebooks/ml_pre.ipynb`, `outputs/cleaning_log.md`)
- [ ] Implement baseline regression model script in `src/regression/` (Linear Regression / Ridge)
- [ ] Evaluate baseline with 5-fold CV on train fold (record MAE, RMSE, $R^2$)
- [ ] Log baseline results to `outputs/results_regression.csv`
- [ ] Integrate into CLI: `python main.py train --task regression --stage baseline`

#### Pair 2: Classification (IsCanceled)
- [/] Feature exploration and target leakage audit conducted (`src/preprocessing/Classification_v2.ipynb`)
- [/] Data cleaning, string standardization, and encoding explored (`df 2.0` / `df 3.0`)
- [x] Comprehensive EDA visual suite (histograms, boxplots, heat maps, cancellation rates by group)
- [ ] Export preprocessing logic into modular script `src/preprocessing/classification_pipeline.py`
- [ ] Document feature selection and leakage table in markdown `outputs/classification_features.md`
- [ ] Implement baseline classifier script in `src/classification/` (Logistic Regression)
- [ ] Evaluate baseline with 5-fold CV on train fold (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix)
- [ ] Log baseline results to `outputs/results_classification.csv`
- [ ] Integrate into CLI: `python main.py train --task classification --stage baseline`

#### Pair 3: Clustering (Customer Segmentation)
- [x] Booking-time feature selection and leakage documentation (`src/features/clustering_features.py`, `docs/clustering_features_doc.md`)
- [x] Dedicated preprocessing pipeline with clipping and scaling (`src/preprocessing/clustering_preprocessing.py`)
- [x] K-Means baseline model implemented and evaluated ($k=5$, Silhouette: 0.1564, DB: 1.6480)
- [x] Gaussian Mixture Model baseline implemented and evaluated ($k=5$, BIC: -16.99M)
- [x] Agglomerative baseline implemented with 8k subsample and centroid projection
- [x] 18 automated unit tests built and passing (`pytest tests/`)
- [x] Modular CLI dispatcher completed (`python main.py cluster`)
- [x] Cluster profiles, post-hoc cancellation rates, and 4 PCA figures generated
- [x] DepositType sensitivity check noted for Milestone 2

#### Milestone 1 Submission Package (Pair 3 Lead)
- [/] Assemble unified Milestone 1 Progress Report combining all 3 pairs' contributions
- [ ] Update `README.md` with GitHub repository URL, exact commit SHA, environment setup, and CLI instructions
- [ ] Perform clean-clone verification (clone to separate directory, install dependencies, run tests)
- [ ] Create submission ZIP archive (excluding large data/artifacts, virtual environment, and git metadata)

---

### Midterm Exam Window (November 6 – 12, 2026)
- [ ] Exam break — no formal project deliverables due
- [ ] Team members review feedback on Milestone 1 submission

---

### Milestone 2 — Phase 1: Full Baselines & Application Shell
**Target Date:** Friday, November 20, 2026

#### Pair 1 (Regression)
- [ ] 3 regression models evaluated as baselines with 5-fold CV (Linear/Ridge, Random Forest, XGBoost)
- [ ] Push `src/app/page_dataset.py` (dataset overview)
- [ ] Push `src/app/page_regression.py` (initial placeholder layout and results table)

#### Pair 2 (Classification)
- [ ] 3 classifiers evaluated as baselines with 5-fold CV (Logistic Regression, Random Forest, XGBoost/MLP)
- [ ] Push `src/app/page_classification.py` (initial placeholder layout and results table)

#### Pair 3 (Clustering & App)
- [x] GMM and Agglomerative baselines completed *(Done early in Milestone 1!)*
- [ ] Create Streamlit app shell `app.py` in root with sidebar multi-page navigation
- [ ] Create `src/app/page_clustering.py` rendering baseline clustering results and PCA figures
- [ ] Wire CLI command: `python main.py app` to launch Streamlit application

---

### Milestone 2 — Phase 2: Hyperparameter Optimization & Dimensionality Reduction
**Target Date:** Friday, November 27 – Monday, November 30, 2026

#### Pair 1 (Regression)
- [ ] Systematic hyperparameter tuning completed (Ridge $\alpha$; RF `n_estimators`, `max_depth`, `min_samples_leaf`; XGBoost `learning_rate`, `subsample`)
- [ ] Save tuning search spaces, parameter grids, and `outputs/results_regression.csv` (baseline vs. tuned)

#### Pair 2 (Classification & PCA/LDA)
- [ ] Systematic hyperparameter tuning completed (LR `C`, penalty; RF/XGBoost tree depth & estimators)
- [ ] Save tuning search spaces and updated `outputs/results_classification.csv`
- [ ] **PCA Requirement:** Generate explained-variance curve, justify component count, compare $\ge 2$ models with vs. without PCA
- [ ] **LDA Requirement:** Compare original features vs. PCA vs. LDA on $\ge 1$ classifier

#### Pair 3 (Clustering Optimization)
- [ ] Grid search optimization across all 3 clustering algorithms:
  - K-Means: $k \in [2..10] \times n\_init \in [10, 20]$, generate Elbow & Silhouette plot (`plot_k_selection`)
  - GMM: $n\_components \in [2..10] \times covariance\_type$, generate BIC/AIC curve and confidence report
  - Agglomerative: $n\_clusters \in [2..8] \times linkage$, generate hierarchical dendrogram (`plot_dendrogram`)
- [ ] `DepositType` sensitivity check: run clustering without `DepositType` to evaluate segment stability

---

### Milestone 2 — Phase 3: Model Selection, Inference & App Integration
**Target Date:** Wednesday, December 2 – Friday, December 4, 2026

#### Pair 1 (Regression)
- [ ] Formally select best regression model based on CV RMSE criterion
- [ ] Touch held-out test set **EXACTLY ONCE** for final evaluation
- [ ] Fit final pipeline on all training data and save to `artifacts/regression_best.joblib`
- [ ] Implement `src/inference/predict_adr.py`: `predict_adr(booking_dict) -> float`
- [ ] Complete `page_regression.py` with comparison tables, tuning curves, and interactive ADR prediction form

#### Pair 2 (Classification)
- [ ] Formally select best classifier based on CV F1 / ROC-AUC criterion
- [ ] Touch held-out test set **EXACTLY ONCE** for final evaluation
- [ ] Fit final pipeline on all training data and save to `artifacts/classification_best.joblib`
- [ ] Implement `src/inference/predict_cancel.py`: `predict_cancel(booking_dict) -> tuple[int, float]`
- [ ] Complete `page_classification.py` with comparison tables, PCA/LDA visualizations, and cancellation probability form

#### Pair 3 (Clustering & App Integration)
- [ ] Build automated comparison engine `src/clustering/compare.py`
- [ ] Complete `page_clustering.py` with cluster profile interpretations, 2D PCA visualizers, and dendrogram
- [ ] Wire Streamlit app to load both saved model artifacts through `src/inference/` (zero retraining on startup)
- [ ] Run full end-to-end integration test (`python main.py app`)

---

### Milestone 2 — Final Delivery & Freeze
**Due Date:** Friday, December 11, 2026, 23:59 Cairo Time

- [ ] **Code Freeze (December 8):** All feature changes halted; run clean-clone testing across different environments
- [ ] **Unified Final Report (December 10):**
  - Section 1: Introduction & Problem Formulation
  - Section 2: Data Understanding, Cleaning & Shared Preprocessing (Pair 1 Lead)
  - Section 3: Regression Modeling, HPO & Results (Pair 1)
  - Section 4: Classification Modeling, HPO & Dimensionality Reduction (Pair 2)
  - Section 5: Clustering, Profiling & Post-Hoc Analysis (Pair 3)
  - Section 6: Streamlit Application Architecture & Deployment (Pair 3)
  - Section 7: Consolidated Temporal & Outcome Leakage Audit (All Pairs)
- [ ] Final submission ZIP archive generated (code, configs, documentation, figures, results CSVs; excluding `artifacts/*.joblib` and `data/H2.csv`)
- [ ] Final commit pushed to GitHub

---

### Discussion & Defense Preparation (December 12 – 18, 2026)
*Live Individual Discussion accounts for 40% of the total grade.*

- [ ] Conduct cross-pair mock interviews (every member must be able to defend decisions in all 3 tasks)
- [ ] Verify ability to explain:
  - Exact temporal leakage audit decisions (e.g. why `DepositType` was audited, why `AssignedRoomType` was dropped)
  - Preprocessing pipeline designs and why data transforms live inside CV folds
  - Why evaluation sample sizes differ (Silhouette 10k sample vs. Davies-Bouldin full)
  - Why specific hyperparameter grids and metrics were chosen (RMSE for regression, F1/ROC-AUC for classification, Silhouette for clustering)
  - How PCA and LDA behave on hotel booking feature distributions
  - How the Streamlit app loads serialized joblib artifacts for real-time inference

---

## 4. Key Architectural Contracts Between Pairs

### Contract 1: Booking-Time Inference Input Schema
For real-time prediction in Streamlit (`page_regression.py`, `page_classification.py`), the input dictionary supplied by the reception form must strictly follow:

```python
booking_input = {
    # Temporal & Stay Details
    "LeadTime": int,
    "ArrivalDateYear": int,
    "ArrivalDateMonth": str,
    "ArrivalDateWeekNumber": int,
    "ArrivalDateDayOfMonth": int,
    "StaysInWeekendNights": int,
    "StaysInWeekNights": int,
    # Guest Composition
    "Adults": int,
    "Children": int,
    "Babies": int,
    "Country": str,
    "IsRepeatedGuest": int,
    # Booking Channel & Preferences
    "ReservedRoomType": str,
    "Meal": str,
    "MarketSegment": str,
    "DistributionChannel": str,
    "CustomerType": str,
    "DepositType": str,
    "Agent": str,
    "Company": str,
    # History & Requests
    "PreviousCancellations": int,
    "PreviousBookingsNotCanceled": int,
    "BookingChanges": int,
    "DaysInWaitingList": int,
    "RequiredCarParkingSpaces": int,
    "TotalOfSpecialRequests": int,
}
```

### Contract 2: Inference Signatures
```python
# src/inference/predict_adr.py (Pair 1)
def predict_adr(booking: dict | pd.DataFrame) -> float:
    """Loads artifacts/regression_best.joblib and returns predicted ADR in dollars ($)."""

# src/inference/predict_cancel.py (Pair 2)
def predict_cancel(booking: dict | pd.DataFrame) -> tuple[int, float]:
    """Loads artifacts/classification_best.joblib and returns (predicted_class [0 or 1], cancellation_probability [0.0 - 1.0])."""
```

### Contract 3: Standard Results Ledger (`outputs/results_<task>.csv`)
Every model run must append to its task's standardized CSV ledger:
- Regression: `outputs/results_regression.csv` (`model, stage, params, cv_rmse, cv_mae, cv_r2, test_rmse, test_mae, test_r2, fit_seconds`)
- Classification: `outputs/results_classification.csv` (`model, stage, params, cv_f1, cv_roc_auc, cv_accuracy, test_f1, test_roc_auc, fit_seconds`)
- Clustering: `outputs/clustering/results_clustering.csv` (`algorithm, stage, n_clusters, params, silhouette, davies_bouldin, extra_metric_name, extra_metric_value, fit_seconds, n_samples, features_used`)
