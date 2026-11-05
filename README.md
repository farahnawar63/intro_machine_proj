# CSE382 — End-to-End Machine Learning Project: City Hotel Booking Demand (`H2.csv`)

**Repository URL:** [`https://github.com/farahnawar63/intro_machine_proj`](https://github.com/farahnawar63/intro_machine_proj)  
**Branch:** `main`  
**Milestone 1 Commit SHA:** `9f245fd416db302d2b88ce0128aea9403bd45e9b`  
**Dataset:** City Hotel Booking Demand (`data/H2.csv` — 79,330 bookings, 31 source variables)  

---

## 1. Team Members, IDs & Task Ownership

| Pair | Task | Student ID | Full Name | GitHub Account | Primary Contributions (Milestone 1) |
|:---|:---|:---|:---|:---|:---|
| **Pair 1** | **Task A — Regression (`ADR`)** | `24P0426` | Farida Khaled Mohamed Mohamed ElGanzoury | [`@Farida-ElGanzoury`](https://github.com/Farida-ElGanzoury) | Shared deterministic cleaning (`src/preprocessing/clean.py`), cleaning log (`outputs/cleaning_log.md`), ADR leakage audit (`outputs/regression_features.md`), sklearn pipeline (`src/preprocessing/regression_pipeline.py`) |
| **Pair 1** | **Task A — Regression (`ADR`)** | `2401393` | Sarah Ayman Anwar Khaled | [`@sarahayman744-bit`](https://github.com/sarahayman744-bit) | Data loading, 80/20 split, exploratory data analysis (`notebooks/ml_pre.ipynb`, `src/preprocessing/reg data load&split & eda.py`), Ridge baseline (`src/regression/ridgeregressionmodle .py`) |
| **Pair 2** | **Task B — Classification (`IsCanceled`)** | `24P0377` | Farah Mohamed Elsayed Mohamed Nawar | [`@farahnawar63`](https://github.com/farahnawar63) | Repository structure setup, classification cleaning, encoding & EDA (`src/preprocessing/Classification_v2.ipynb`), preprocessed datasets (`outputs/classifcation/`) |
| **Pair 2** | **Task B — Classification (`IsCanceled`)** | `24P0420` | Habiba Hassan Mostafa Mohamed Dewan | [`@habiba-hassan08`](https://github.com/habiba-hassan08) | Classification preprocessing pipeline, 5-fold Stratified CV setup, and Logistic Regression baseline (`src/classification/Logistic_Regression.ipynb`) |
| **Pair 3** | **Task C — Clustering (Segmentation)** | `2401701` | Mariam Tarek Mohamed Ali Ghazal | [`@Mariam`](https://github.com/farahnawar63/intro_machine_proj/commits?author=mariamtghazal@gmail.com) | Booking-time clustering feature selection (`src/features/clustering_features.py`), clustering preprocessor (`src/preprocessing/clustering_preprocessing.py`) |
| **Pair 3** | **Task C — Clustering & Assembly** | `25P0171` | Omar Magdy Abdelmonem Mohamed Mahgoub | [`@omarmagdy000`](https://github.com/omarmagdy000) | Unsupervised metrics (`src/evaluation/clustering_metrics.py`), grid search (`src/tuning/clustering_search.py`), K-Means/GMM/Agglomerative models (`src/clustering/`), CLI (`main.py`), unit tests (`tests/`), figures & report assembly |

---

## 2. Repository Structure

```text
project/
├── README.md
├── requirements.txt
├── config.yaml
├── main.py
├── app.py
├── data/
│   └── H2.csv
├── notebooks/
│   └── ml_pre.ipynb
├── src/
│   ├── data/
│   ├── preprocessing/
│   │   ├── clean.py
│   │   ├── regression_pipeline.py
│   │   ├── clustering_preprocessing.py
│   │   ├── reg data load&split & eda.py
│   │   └── Classification_v2.ipynb
│   ├── features/
│   │   └── clustering_features.py
│   ├── regression/
│   │   └── ridgeregressionmodle .py
│   ├── classification/
│   │   └── Logistic_Regression.ipynb
│   ├── clustering/
│   │   ├── kmeans_model.py
│   │   ├── gmm_model.py
│   │   ├── agglomerative_model.py
│   │   └── plots.py
│   ├── tuning/
│   │   └── clustering_search.py
│   ├── evaluation/
│   │   └── clustering_metrics.py
│   ├── inference/
│   └── app/
├── artifacts/
│   └── clustering/
├── outputs/
│   ├── cleaning_log.md
│   ├── regression_features.md
│   ├── results_regression.csv
│   ├── results_classification.csv
│   ├── classifcation/
│   └── clustering/
│       ├── results_clustering.csv
│       ├── cluster_profiles_*_baseline.csv
│       ├── posthoc_cancel_rate_*_baseline.csv
│       └── figures/
└── tests/
    ├── test_clustering_infra.py
    ├── test_kmeans_model.py
    ├── test_gmm_model.py
    └── test_agglomerative_model.py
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
# Run shared deterministic data cleaning and write outputs/cleaning_log.md
python -m src.preprocessing.clean --input data/H2.csv

# Run Task A (Regression — Ridge Baseline with 5-Fold CV on 80% train split)
python "src/regression/ridgeregressionmodle .py"

# Run Task B (Classification — Logistic Regression Baseline notebook)
# Open and execute all cells in: src/classification/Logistic_Regression.ipynb

# Run Task C (Clustering — K-Means, GMM, and Agglomerative Baselines)
python main.py cluster --algorithm kmeans --stage baseline
python main.py cluster --algorithm gmm --stage baseline
python main.py cluster --algorithm agglomerative --stage baseline

# Run Automated Unit Test Suite
python -m pytest tests/ -v
```
