"""Classification page: model results, tuning, PCA/LDA and a cancellation form.

app.py imports render() and calls it when the user picks "Classification".
The page only reads saved results from outputs/ and the saved model from
artifacts/, so nothing is trained when the app opens.

Run it on its own (from the repo root):
    python -m streamlit run src/app/page_classification.py
"""
from __future__ import annotations

import calendar
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

# Helps run the code from anywhere in the repo, not just the root.
ROOT = Path(__file__).resolve().parents[2]

# Lets "src..." imports work when this file is run on its own
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_PATH = ROOT / "data" / "H2.csv"
RESULTS_CSV = ROOT / "outputs" / "results_classification.csv"
CLS_DIR = ROOT / "outputs" / "classification"
ARTIFACT_PATH = ROOT / "artifacts" / "classification_best.joblib"

# Columns shown in the results tables (the CSV has extra timing columns)
METRIC_COLS = ["cv_accuracy", "cv_precision", "cv_recall", "cv_f1",
               "cv_f1_not_canceled", "cv_roc_auc"]
SHOW_COLS = ["model", "stage"] + METRIC_COLS

# One tuning file + trials file per model
TUNING_FILES = {
    "Logistic Regression": (None, None),   # read from the results CSV instead
    "Random Forest": ("random_forest_tuning.json",
                      "random_forest_optuna_trials.csv"),
    "XGBoost": ("xgboost_tuning.json", "xgboost_optuna_trials.csv"),
}

# Text columns the form needs a dropdown for
CHOICE_COLS = ["Meal", "Country", "MarketSegment", "DistributionChannel",
               "ReservedRoomType", "DepositType", "Agent", "Company",
               "CustomerType"]


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _table(df: pd.DataFrame) -> None:
    """Show a table that fills the page width (works on old and new Streamlit)."""
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True)


def _image(path: Path, caption: str, box=st) -> None:
    """Show an image if the file exists."""
    if not path.exists():
        box.info(f"{path.name} not found.")
        return
    try:
        box.image(str(path), caption=caption, width="stretch")
    except TypeError:
        box.image(str(path), caption=caption, use_container_width=True)


def _image_pair(left: Path, right: Path, left_caption: str, right_caption: str) -> None:
    """Show two images side by side at the SAME height.

    The columns are sized by each image's aspect ratio, so a wide plot and a
    square plot end up equally tall.
    """
    if not (left.exists() and right.exists()):
        a, b = st.columns(2)
        _image(left, left_caption, a)
        _image(right, right_caption, b)
        return
    from PIL import Image
    with Image.open(left) as im:
        r1 = im.width / im.height
    with Image.open(right) as im:
        r2 = im.width / im.height
    a, b = st.columns([r1, r2])
    _image(left, left_caption, a)
    _image(right, right_caption, b)


@st.cache_data
def _read_csv(path: Path) -> pd.DataFrame | None:
    """Read a CSV once and cache it (Streamlit reruns the script on every click)."""
    return pd.read_csv(path) if path.exists() else None


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_choices(path: Path) -> dict:
    """Dropdown options taken from the dataset, so the form sends values the model knows."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    choices = {}
    for col in CHOICE_COLS:
        values = raw[col].str.strip()
        values = values[~values.isin(["", "NULL", "Undefined"])].unique()
        if col in ("Agent", "Company"):
            # numeric IDs sorted as numbers; missing ID is "Unknown"
            values = sorted(values, key=lambda v: int(v) if v.isdigit() else 0)
            values = ["Unknown"] + [v for v in values if v != "Unknown"]
        else:
            values = sorted(values)
        choices[col] = list(values)
    return choices


def weekend_night_range(total_nights: int) -> tuple[int, int]:
    """Fewest and most weekend (Sat/Sun) nights a stay of this length can contain.

    Every full week has exactly 2 weekend nights. The leftover nights add at
    least (leftover - 5) and at most min(leftover, 2) more.
    """
    weeks, extra = divmod(total_nights, 7)
    return 2 * weeks + max(0, extra - 5), 2 * weeks + min(extra, 2)


def check_booking(lead_time, waiting, week_nights, weekend_nights) -> list[str]:
    """Return a message for every rule the entered booking breaks."""
    problems = []
    total = week_nights + weekend_nights

    # A stay needs at least one night (same rule as the cleaning step)
    if total == 0:
        problems.append("The stay must be at least one night.")
    else:
        low, high = weekend_night_range(total)
        if not low <= weekend_nights <= high:
            problems.append(
                f"A stay of {total} nights must include {low} to {high} weekend "
                f"nights, but you entered {weekend_nights} weekend and "
                f"{week_nights} week nights.")

    # A booking cannot wait longer than the time between booking and arrival
    if waiting > lead_time:
        problems.append(
            f"Days in waiting list ({waiting}) cannot be more than the lead "
            f"time ({lead_time}).")
    return problems


def pick(box, label, options, default):
    """Selectbox that starts on a common value if it exists."""
    index = options.index(default) if default in options else 0
    return box.selectbox(label, options, index=index)


# --------------------------------------------------------------------------- #
# Tab 1: model comparison
# --------------------------------------------------------------------------- #
def _tab_comparison() -> None:
    st.subheader("Model Comparison")
    df = _read_csv(RESULTS_CSV)
    if df is None:
        st.warning("`outputs/results_classification.csv` not found. Run "
                   "`python main.py train --task classification` first.")
        return

    # Main table: the deployable models (df2 feature set); df runs have their own section
    full = df
    df = df[~df["model"].str.endswith("_df")]

    # Let the user filter by stage (baseline / tuned), all shown by default
    stages = sorted(df["stage"].dropna().unique())
    picked = st.multiselect("Stage", stages, default=stages)
    view = df[df["stage"].isin(picked)][SHOW_COLS]
    view = view.round({c: 3 for c in METRIC_COLS})
    _table(view.rename(columns={"cv_f1_not_canceled": "cv_f1_neg"}))
    st.caption("Higher is better for every metric. F1 balances catching "
               "cancellations (recall) against false alarms (precision). "
               "`cv_f1_neg` is the F1 of the negative class (not canceled).")

    # Baseline vs tuned F1 for the deployable models
    pivot = df.pivot_table(index="model", columns="stage", values="cv_f1")
    if {"baseline", "tuned"}.issubset(pivot.columns):
        st.markdown("**Baseline vs Tuned (CV F1)**")
        st.bar_chart(pivot[["baseline", "tuned"]], stack=False)

    _df_section(full)
    _selected_model()


def _df_section(full: pd.DataFrame) -> None:
    """df (all features) vs df2 (reduced feature set), side by side per model."""
    st.subheader("Feature Sets: df vs df2")
    st.caption("`df` uses all the columns; `df2` is the reduced feature set the "
               "deployed model uses. Only models that were run on both are shown.")

    table = full.copy()
    table["features"] = table["model"].map(
        lambda m: "df" if m.endswith("_df") else "df2")
    table["model"] = table["model"].str.replace(r"_df2?$", "", regex=True)

    # keep only models that have both a df and a df2 run
    both = table.groupby("model")["features"].nunique()
    table = table[table["model"].isin(both[both == 2].index)]
    if table.empty:
        st.info("No model was run on both feature sets.")
        return

    cols = ["model", "features", "stage"] + METRIC_COLS
    table = table.sort_values(["model", "stage", "features"])[cols]
    table = table.round({c: 3 for c in METRIC_COLS})
    _table(table.rename(columns={"cv_f1_not_canceled": "cv_f1_neg"}))

    # tuned F1 and ROC-AUC, df vs df2
    tuned = table[table["stage"] == "tuned"]
    if not tuned.empty:
        st.markdown("**Tuned CV F1: df vs df2**")
        st.bar_chart(tuned.pivot(index="model", columns="features", values="cv_f1"),
                     stack=False)


def _selected_model() -> None:
    """Selected model, its CV scores and the single final test evaluation."""
    info = _read_json(CLS_DIR / "final_model.json")
    if info is None:
        st.info("`outputs/classification/final_model.json` not found. Run "
                "`python main.py evaluate --task classification`.")
        return

    st.subheader("Selected Model")
    st.markdown(f"**{info['model']} (tuned)** was selected using CV only. "
                f"Rule: {info.get('rule', '')}.")
    cv = info.get("cv", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("CV F1", f"{cv.get('cv_f1', 0):.3f}")
    c2.metric("CV F1 (neg)", f"{cv.get('cv_f1_not_canceled', 0):.3f}")
    c3.metric("CV ROC-AUC", f"{cv.get('cv_roc_auc', 0):.3f}")
    c4.metric("CV Recall", f"{cv.get('cv_recall', 0):.3f}")
    c5.metric("CV Precision", f"{cv.get('cv_precision', 0):.3f}")

    test = info.get("test", {})
    if test:
        st.markdown("**Final test result (used once)**")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Test F1", f"{test.get('f1', 0):.3f}")
        c2.metric("Test F1 (neg)", f"{test.get('f1_not_canceled', 0):.3f}")
        c3.metric("Test ROC-AUC", f"{test.get('roc_auc', 0):.3f}")
        c4.metric("Test Recall", f"{test.get('recall', 0):.3f}")
        c5.metric("Test Accuracy", f"{test.get('accuracy', 0):.3f}")

        cm = test.get("confusion_matrix")
        _image_pair(CLS_DIR / "final_confusion_matrix.png",
                    CLS_DIR / "final_roc_pr_curves.png",
                    "Confusion matrix (test)", "ROC and precision-recall (test)")
        if cm:
            st.caption(f"Test confusion matrix: TN={cm['TN']}, FP={cm['FP']}, "
                       f"FN={cm['FN']}, TP={cm['TP']}.")


# --------------------------------------------------------------------------- #
# Tab 2: Optuna tuning
# --------------------------------------------------------------------------- #
def _logistic_info() -> dict | None:
    """Logistic Regression has no tuning JSON, so rebuild it from the code and results CSV."""
    df = _read_csv(RESULTS_CSV)
    if df is None:
        return None
    row = df[(df["model"] == "logistic_regression_df2") & (df["stage"] == "tuned")]
    if row.empty:
        return None
    row = row.iloc[0]
    try:
        from src.classification.logistic_regression import SEARCH_SPACE_DESC
    except Exception:
        SEARCH_SPACE_DESC = {}
    return {
        "optimizer": "Optuna",
        "metric": "CV F1",
        "n_trials": 30,
        "best_cv_score": round(float(row["cv_f1"]), 4),
        "search_space": SEARCH_SPACE_DESC,
        "best_params": json.loads(row["params"]),
    }


def _tab_tuning() -> None:
    st.subheader("Hyperparameter Tuning (Optuna)")
    tabs = st.tabs(list(TUNING_FILES))
    for tab, (name, (json_file, trials_file)) in zip(tabs, TUNING_FILES.items()):
        with tab:
            if json_file is None:
                info = _logistic_info()
            else:
                info = _read_json(CLS_DIR / json_file)
            if info is None:
                st.info(f"No tuning results found for {name}.")
                continue

            st.markdown(f"**Optimizer:** {info.get('optimizer', '-')}  \n"
                        f"**Metric:** CV F1  \n"
                        f"**Trials:** {info.get('n_trials', '-')}  \n"
                        f"**Best CV score:** {info.get('best_cv_score', '-')}")

            left, right = st.columns(2)
            left.markdown("**Search space**")
            left.dataframe(pd.DataFrame(
                {"Parameter": list(info["search_space"]),
                 "Range": [str(v) for v in info["search_space"].values()]}),
                hide_index=True)
            right.markdown("**Best parameters**")
            right.dataframe(pd.DataFrame(
                {"Parameter": list(info["best_params"]),
                 "Value": [str(v) for v in info["best_params"].values()]}),
                hide_index=True)

            # Optuna history: score of each trial and the best so far
            trials = _read_csv(CLS_DIR / trials_file) if trials_file else None
            if trials is None and name == "Logistic Regression":
                st.caption("The trial history of Logistic Regression was not saved.")
            if trials is not None and "value" in trials.columns:
                trials = trials.copy()
                trials["Trial F1"] = trials["value"]
                trials["Best so far"] = trials["value"].cummax()
                st.markdown(f"**{name} Optuna trials (CV F1)**")
                st.line_chart(trials.set_index("number")[["Trial F1", "Best so far"]])


# --------------------------------------------------------------------------- #
# Tab 3: PCA and LDA
# --------------------------------------------------------------------------- #
def _tab_pca_lda() -> None:
    st.subheader("PCA & LDA (Dimensionality Reduction)")

    pca_info = _read_json(CLS_DIR / "pca_components.json")
    if pca_info:
        c1, c2, c3 = st.columns(3)
        c1.metric("Features before PCA", pca_info["n_features_after_preprocessing"])
        c2.metric("Components kept", pca_info["n_components"])
        c3.metric("Variance kept", f"{pca_info['variance_kept']:.1%}")

    table = _read_csv(CLS_DIR / "pca_comparison.csv")
    if table is not None:
        st.markdown("**Original features vs PCA vs LDA (CV scores)**")
        _table(table.round({c: 3 for c in METRIC_COLS}))
        st.caption("`original` = all features, `pca_19` = 19 principal "
                   "components, `lda_1` = one discriminant axis. PCA did not "
                   "beat the original features for the tree models.")

    _image_pair(CLS_DIR / "pca_explained_variance.png", CLS_DIR / "pca_comparison.png",
                "Cumulative explained variance", "Original vs PCA")
    _image_pair(CLS_DIR / "lda_projection.png", CLS_DIR / "lda_comparison.png",
                "LDA projection", "Original vs LDA")


# --------------------------------------------------------------------------- #
# Tab 4: prediction form
# --------------------------------------------------------------------------- #
def _tab_predict() -> None:
    st.subheader("Predict Cancellation for a New Booking")
    st.caption("Enter one booking and press the button. The saved pipeline "
               "returns whether it will be canceled and how likely that is. "
               "ADR is sent to the pipeline, but the clean feature set drops "
               "it, so it does not change the result.")

    try:
        from src.inference.predict_classification import predict_cancel
    except ModuleNotFoundError:
        st.warning("`src/inference/predict_classification.py` was not found.")
        return

    if not ARTIFACT_PATH.exists():
        st.warning("Saved model not found at `artifacts/classification_best.joblib`. "
                   "Create it with:\n\n`python main.py evaluate --task classification`")
        return
    if not DATA_PATH.exists():
        st.warning("data/H2.csv not found, so the form can't load its options.")
        return
    choices = load_choices(DATA_PATH)

    with st.form("cancel_form"):
        st.markdown("**Arrival and stay**")
        c1, c2, c3 = st.columns(3)
        arrival = c1.date_input("Arrival date", value=date(2016, 7, 15),
                                min_value=date(2015, 7, 1),
                                max_value=date(2020, 12, 31))
        lead_time = c1.number_input("Lead time (days)", 0, 800, 30)
        week_nights = c2.number_input("Week nights", 0, 50, 2)
        weekend_nights = c3.number_input("Weekend nights", 0, 20, 1)

        st.markdown("**Guests**")
        c1, c2, c3 = st.columns(3)
        adults = c1.number_input("Adults", 1, 10, 2)
        children = c2.number_input("Children", 0, 10, 0)
        babies = c3.number_input("Babies", 0, 10, 0)
        country = pick(c1, "Country", choices["Country"], "PRT")
        repeated = c2.checkbox("Repeated guest")

        st.markdown("**Booking details**")
        c1, c2, c3 = st.columns(3)
        room = pick(c1, "Reserved room type", choices["ReservedRoomType"], "A")
        meal = pick(c2, "Meal", choices["Meal"], "BB")
        customer = pick(c3, "Customer type", choices["CustomerType"], "Transient")
        segment = pick(c1, "Market segment", choices["MarketSegment"], "Online TA")
        channel = pick(c2, "Distribution channel",
                       choices["DistributionChannel"], "TA/TO")
        deposit = pick(c3, "Deposit type", choices["DepositType"], "No Deposit")
        agent = pick(c1, "Agent ID", choices["Agent"], "Unknown")
        company = pick(c2, "Company ID", choices["Company"], "Unknown")
        adr = c3.number_input("ADR (€ per night)", 0.0, 1000.0, 100.0, step=5.0)

        st.markdown("**History and requests**")
        c1, c2, c3 = st.columns(3)
        prev_cancel = c1.number_input("Previous cancellations", 0, 30, 0)
        prev_ok = c2.number_input("Previous bookings not canceled", 0, 80, 0)
        changes = c3.number_input("Booking changes", 0, 20, 0)
        waiting = c1.number_input("Days in waiting list", 0, 400, 0)
        parking = c2.number_input("Car parking spaces", 0, 3, 0)
        requests = c3.number_input("Special requests", 0, 5, 0)

        submitted = st.form_submit_button("Predict Cancellation")

    if not submitted:
        return

    # Consistency rules (all of them hold for 100% of the rows in H2.csv)
    problems = check_booking(lead_time, waiting, week_nights, weekend_nights)
    if problems:
        for message in problems:
            st.error(message)
        return

    # Exact raw column names the saved pipeline expects
    booking = {
        "LeadTime": lead_time,
        "ArrivalDateYear": arrival.year,
        "ArrivalDateMonth": calendar.month_name[arrival.month],
        "ArrivalDateWeekNumber": arrival.isocalendar()[1],
        "ArrivalDateDayOfMonth": arrival.day,
        "StaysInWeekendNights": weekend_nights,
        "StaysInWeekNights": week_nights,
        "Adults": adults,
        "Children": children,
        "Babies": babies,
        "Meal": meal,
        "Country": country,
        "MarketSegment": segment,
        "DistributionChannel": channel,
        "IsRepeatedGuest": int(repeated),
        "PreviousCancellations": prev_cancel,
        "PreviousBookingsNotCanceled": prev_ok,
        "ReservedRoomType": room,
        "AssignedRoomType": room,   # not known at booking time; dropped by the pipeline
        "BookingChanges": changes,
        "DepositType": deposit,
        "Agent": agent,
        "Company": company,
        "DaysInWaitingList": waiting,
        "CustomerType": customer,
        "ADR": adr,
        "RequiredCarParkingSpaces": parking,
        "TotalOfSpecialRequests": requests,
    }

    try:
        label, prob = predict_cancel(booking)
    except FileNotFoundError:
        st.error("Saved model not found at artifacts/classification_best.joblib.")
        return

    if int(label) == 1:
        st.error(f"Prediction: **likely to cancel** (IsCanceled = 1) — "
                 f"cancellation probability **{prob:.1%}**")
    else:
        st.success(f"Prediction: **likely to keep the booking** (IsCanceled = 0) — "
                   f"cancellation probability **{prob:.1%}**")

    info = _read_json(CLS_DIR / "final_model.json")
    if info and "test" in info:
        st.caption(f"Model: {info['model']}. On the held-out test set it reached "
                   f"F1 {info['test']['f1']:.2f} and accuracy "
                   f"{info['test']['accuracy']:.0%}, so a prediction can be wrong.")


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def render() -> None:
    """Draw the classification page."""
    st.header("Classification: Predicting Cancellation (IsCanceled)")
    st.caption("City Hotel (H2.csv) · booking-time features only.")

    t1, t2, t3, t4 = st.tabs(["Model Comparison", "Optuna Tuning",
                              "PCA & LDA", "Predict Cancellation"])
    with t1:
        _tab_comparison()
    with t2:
        _tab_tuning()
    with t3:
        _tab_pca_lda()
    with t4:
        _tab_predict()


# Lets this page run alone with `streamlit run`
if __name__ == "__main__":
    render()
