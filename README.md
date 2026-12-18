# CSE382 — End-to-End Machine Learning Project: City Hotel Booking Demand (`H2.csv`)

**Repository URL:** [`https://github.com/farahnawar63/intro_machine_proj`](https://github.com/farahnawar63/intro_machine_proj)  
**Branch:** `main`  
**Dataset:** City Hotel Booking Demand (`data/H2.csv` — 79,330 bookings, 31 source variables)  

---

## 1. Team Members, IDs & Task Ownership

| Pair | Task | Student ID | Full Name | GitHub Account | Primary Contributions |
|:---|:---|:---|:---|:---|:---|
| **Pair 1** | **Task A — Regression (`ADR`)** | `24P0426` | Farida Khaled Mohamed Mohamed ElGanzoury | [`@Farida-ElGanzoury`](https://github.com/Farida-ElGanzoury) | Shared deterministic cleaning (`src/preprocessing/clean.py`), cleaning log, ADR leakage audit (`outputs/regression_features.md`), sklearn pipeline (`src/preprocessing/regression_pipeline.py`), Streamlit dataset & regression pages |
| **Pair 1** | **Task A — Regression (`ADR`)** | `2401393` | Sarah Ayman Anwar Khaled | [`@sarahayman744-bit`](https://github.com/sarahayman744-bit) | Data loading, 80/20 split, EDA plots (`outputs/eda/`), Ridge / Random Forest / XGBoost baselines & tuning, `predict_adr` inference & tests |
| **Pair 2** | **Task B — Classification (`IsCanceled`)** | `24P0377` | Farah Mohamed Elsayed Mohamed Nawar | [`@farahnawar63`](https://github.com/farahnawar63) | Repository setup, classification cleaning, encoding & EDA (`src/preprocessing/Classification_v2.ipynb`), preprocessed datasets (`outputs/classifcation/`) |
| **Pair 2** | **Task B — Classification (`IsCanceled`)** | `24P0420` | Habiba Hassan Mostafa Mohamed Dewan | [`@habiba-hassan08`](https://github.com/habiba-hassan08) | Logistic Regression, Random Forest & XGBoost baselines, Optuna tuning, PCA explained-variance & comparison (`src/classification/`), CLI commands (`train`/`tune`/`evaluate`) |
| **Pair 3** | **Task C — Clustering (Segmentation)** | `2401701` | Mariam Tarek Mohamed Ali Ghazal | [`@Mariam`](https://github.com/farahnawar63/intro_machine_proj/commits?author=mariamtghazal@gmail.com) | Booking-time feature selection (`src/features/clustering_features.py` — 12→9 features), `PercentileClipper` & preprocessor (`src/preprocessing/clustering_preprocessing.py`), HDBSCAN model (`src/clustering/hdbscan_model.py`), preprocessing tests |
| **Pair 3** | **Task C — Clustering & App Assembly** | `25P0171` | Omar Magdy Abdelmonem Mohamed Mahgoub | [`@omarmagdy000`](https://github.com/omarmagdy000) | Unsupervised metrics & search (`clustering_metrics.py`, `clustering_search.py`), K-Means / GMM / Agglomerative models & optimization, comparison engine, plots, unified Streamlit app (`app.py`, `page_clustering.py`, `page_classification.py`), CLI (`main.py`), unit tests |

---

## 2. Repository Structure

```text
project/
├── README.md
├── requirements.txt
├── config.yaml
├── main.py                              # Unified CLI: cluster | train | tune | evaluate | predict | app
├── app.py                               # Unified Streamlit application shell
├── data/
│   ├── H2.csv
│   └── sample_booking.json              # Single-booking JSON for CLI inference testing
├── notebooks/
│   └── ml_pre.ipynb
├── src/
│   ├── preprocessing/
│   │   ├── clean.py
│   │   ├── regression_pipeline.py
│   │   ├── clustering_preprocessing.py
│   │   ├── classification_preprocessing.py   # Classification cleaning + df / df2 pipelines
│   │   └── Classification_v4.4.ipynb
│   ├── features/
│   │   └── clustering_features.py
│   ├── regression/
│   │   ├── regression_models.py, ridge_model.py, random_forest_model.py, xgboost_model.py
│   │   ├── ridge_tuning.py, random_forest_tuning.py, xgboost_tuning.py
│   │   └── train_final.py, training_times.py, leakage_check.py
│   ├── classification/
│   │   ├── classification_rf_xgb.ipynb, classification_lr.ipynb
│   │   ├── experiment.py, random_forest.py, xgb_classifier.py, pca.py, select_and_save.py
│   │   └── logistic_regression.py, lda.py
│   ├── clustering/
│   │   ├── kmeans_model.py, gmm_model.py, agglomerative_model.py, hdbscan_model.py
│   │   └── plots.py, compare.py
│   ├── tuning/
│   │   ├── search.py                    # Supervised Optuna / random / baseline helper
│   │   └── clustering_search.py         # Unsupervised grid search (min_cluster_share >= 0.02)
│   ├── evaluation/
│   │   └── clustering_metrics.py
│   ├── inference/
│   │   ├── predict.py                   # predict_adr(booking)
│   │   └── predict_classification.py    # predict_cancel(booking)
│   └── app/
│       ├── page_dataset.py
│       ├── page_regression.py
│       ├── page_classification.py
│       └── page_clustering.py
├── artifacts/                           # .joblib models (classification_best.joblib is committed for the app)
├── outputs/
│   ├── eda/
│   ├── regression/
│   ├── classification/
│   ├── results_classification.csv
│   └── clustering/
│       ├── results_clustering.csv
│       ├── comparison_clustering.csv
│       ├── kmeans/, gmm/, agglomerative/, hdbscan/
│       └── figures/
└── tests/                               # 49 automated pytest unit tests
```

---

## 3. Environment Setup

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install required dependencies
python -m pip install -r requirements.txt
```

---

## 4. Exact Execution Commands

```powershell
# 1. Launch the Unified Streamlit Application (all 3 tasks + live single-booking forms)
python main.py app

# 2. Rebuild local .joblib artifacts before running the app on a fresh clone
python main.py train --task regression
python main.py cluster --algorithm all --stage both

# 3. Single-booking CLI inference (Regression)
python main.py predict --task regression --booking data/sample_booking.json

# 4. Run Automated Unit Test Suite (49 tests)
python -m pytest tests/ -v
```
