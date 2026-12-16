"""Regression page: model results, tuning, selected model and an ADR form.

app.py imports render() and calls it when the user picks "Regression".
The page only reads saved results from outputs/ and the saved model from
artifacts/, so nothing is trained when the app opens.

Run it on its own (from the repo root):
    python -m streamlit run src/app/page_regression.py
"""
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
    sys.path.append(str(ROOT))

from src.inference.predict import predict_adr
from src.preprocessing.clean import clean_data

DATA_PATH = ROOT / "data" / "H2.csv"
REG_DIR = ROOT / "outputs" / "regression"
RESULTS_PATH = REG_DIR / "results_regression.csv"
TRIALS_PATH = REG_DIR / "xgboost_optuna_trials.csv"
SELECTION_PATH = REG_DIR / "model_selection.txt"

# Lower is better for errors, higher is better for R²
METRIC_COLS = ["MAE", "MSE", "RMSE", "R2"]

# One tuning file per model (search space + best params)
TUNING_FILES = {
    "Ridge": "ridge_tuning.json",
    "Random Forest": "random_forest_tuning.json",
    "XGBoost": "xgboost_tuning.json",
}

# Text columns the form needs a dropdown for
CHOICE_COLS = ["Meal", "Country", "MarketSegment", "DistributionChannel",
               "ReservedRoomType", "DepositType", "Agent", "Company",
               "CustomerType"]


@st.cache_data
def load_results(path: Path) -> pd.DataFrame:
    """Read the results CSV once and cache it.

    Streamlit reruns the whole script on every click, so caching stops
    the file from being re-read each time.
    """
    return pd.read_csv(path)


@st.cache_data
def load_choices(path: Path) -> dict:
    """Get the dropdown options from the cleaned data.

    Using the cleaned data means the form sends the same values the
    model saw during training.
    """
    df, _ = clean_data(pd.read_csv(path))
    choices = {}
    for col in CHOICE_COLS:
        values = df[col].dropna().astype(str).str.strip().unique()
        choices[col] = sorted(values)

    # Missing agent / company is treated as "Unknown" by the pipeline
    for col in ["Agent", "Company"]:
        others = [v for v in choices[col] if v != "Unknown"]
        choices[col] = ["Unknown"] + others
    return choices


def pick(box, label, options, default):
    """Selectbox that starts on a common value if it exists."""
    index = options.index(default) if default in options else 0
    return box.selectbox(label, options, index=index)


def show_results(df):
    """Sections 1-4: the full results table with a stage filter."""
    # Let the user filter by stage (Baseline / Tuned), all shown by default
    stages = sorted(df["Stage"].dropna().unique())
    picked = st.multiselect("Stage", stages, default=stages)
    view = df[df["Stage"].isin(picked)]

    # Round so it's readable (the raw CSV has 10+ decimals per value)
    st.dataframe(view.round({c: 3 for c in METRIC_COLS}),
                 hide_index=True, use_container_width=True)

    st.markdown("**Lower MAE / RMSE = better. Higher R² = better** "
                "(R² = share of ADR variation the model explains).")


def show_comparison(df):
    """Section 5: baseline vs tuned RMSE for each model."""
    st.subheader("Baseline vs Tuned (CV RMSE)")
    rmse = df.pivot(index="Model", columns="Stage", values="RMSE")
    rmse["Improvement"] = rmse["Baseline"] - rmse["Tuned"]
    st.dataframe(rmse[["Baseline", "Tuned", "Improvement"]].round(3),
                 use_container_width=True)
    st.bar_chart(rmse[["Baseline", "Tuned"]], stack=False)


def show_tuning():
    """Section 6: search space and best params for each model."""
    st.subheader("Hyperparameter Tuning")
    tabs = st.tabs(list(TUNING_FILES))
    for tab, (name, file) in zip(tabs, TUNING_FILES.items()):
        path = REG_DIR / file
        with tab:
            if not path.exists():
                st.info(f"{file} not found.")
                continue
            info = json.loads(path.read_text())
            st.markdown(f"**Method:** {info['method']}")
            col1, col2 = st.columns(2)
            col1.markdown("**Search space**")
            col1.json(info["space"])
            col2.markdown("**Best parameters**")
            col2.json(info["best_params"])

    # XGBoost Optuna history: RMSE of each trial and the best so far
    if TRIALS_PATH.exists():
        trials = pd.read_csv(TRIALS_PATH)
        trials["Trial RMSE"] = trials["value"]
        trials["Best so far"] = trials["value"].cummin()
        st.markdown("**XGBoost Optuna trials (CV RMSE)**")
        st.line_chart(trials.set_index("number")[["Trial RMSE", "Best so far"]])


def show_selected(df):
    """Section 7: the chosen model and why. Returns its row."""
    st.subheader("Selected Model")
    tuned = df[df["Stage"] == "Tuned"]
    best = tuned.loc[tuned["RMSE"].idxmin()]

    st.markdown(f"**{best['Model']} (tuned)** was selected because it has "
                "the lowest 5-fold CV RMSE of the tuned models.")
    c1, c2, c3 = st.columns(3)
    c1.metric("CV RMSE", f"{best['RMSE']:.2f}")
    c2.metric("CV MAE", f"{best['MAE']:.2f}")
    c3.metric("CV R²", f"{best['R2']:.3f}")

    # The test set is used once, after selection
    test = df[df["Stage"] == "Test"]
    if test.empty:
        st.info("The final test score will show here once it is added "
                "to the results CSV.")
    else:
        st.markdown("**Final test result (used once)**")
        st.dataframe(test.round({c: 3 for c in METRIC_COLS}),
                     hide_index=True, use_container_width=True)

    if SELECTION_PATH.exists():
        with st.expander("Model selection note"):
            st.markdown(SELECTION_PATH.read_text())
    return best


def show_form(best):
    """Section 8: booking form that calls predict_adr."""
    st.subheader("Predict ADR for a New Booking")
    st.caption("For a new booking, leave 'Booking changes' and 'Days in "
               "waiting list' at 0. They are only known later.")

    if not DATA_PATH.exists():
        st.warning("data/H2.csv not found, so the form can't load its options.")
        return
    choices = load_choices(DATA_PATH)

    with st.form("adr_form"):
        st.markdown("**Arrival and stay**")
        c1, c2, c3 = st.columns(3)
        arrival = c1.date_input("Arrival date", value=date(2016, 7, 15),
                                min_value=date(2015, 7, 1),
                                max_value=date(2017, 8, 31))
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

        st.markdown("**History and requests**")
        c1, c2, c3 = st.columns(3)
        prev_cancel = c1.number_input("Previous cancellations", 0, 30, 0)
        prev_ok = c2.number_input("Previous bookings not canceled", 0, 80, 0)
        changes = c3.number_input("Booking changes", 0, 20, 0)
        waiting = c1.number_input("Days in waiting list", 0, 400, 0)
        parking = c2.number_input("Car parking spaces", 0, 3, 0)
        requests = c3.number_input("Special requests", 0, 5, 0)

        submitted = st.form_submit_button("Predict ADR")

    if not submitted:
        return

    # Same rules as cleaning: a stay needs at least one night
    if week_nights + weekend_nights == 0:
        st.error("The stay must be at least one night.")
        return

    # Build the booking with the exact raw column names the pipeline expects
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
        "BookingChanges": changes,
        "DepositType": deposit,
        "Agent": agent,
        "Company": company,
        "DaysInWaitingList": waiting,
        "CustomerType": customer,
        "RequiredCarParkingSpaces": parking,
        "TotalOfSpecialRequests": requests,
    }

    try:
        adr = predict_adr(booking)
    except FileNotFoundError:
        st.error("Saved model not found. It should be at "
                 "artifacts/xgboost_tuned.joblib.")
        return

    st.success(f"Predicted ADR: **€{adr:.2f}** per night")
    st.caption(f"Typical error is about ±€{best['MAE']:.0f} "
               f"(CV MAE of the selected model).")


def render():
    """Draw the regression page."""
    st.header("Regression: Predicting ADR (Average Daily Rate)")
    st.caption("5-fold cross-validation on the training set. "
               "Target trained as log1p(ADR); errors shown in normal ADR units.")

    # If the models haven't been run yet, show a hint instead of crashing
    if not RESULTS_PATH.exists():
        st.warning("No results yet. Run the regression scripts first, e.g.\n\n"
                   "`python -m src.regression.regression_models`")
        return

    df = load_results(RESULTS_PATH)

    show_results(df)
    show_comparison(df)
    show_tuning()
    best = show_selected(df)
    show_form(best)


# Lets this page run alone with `streamlit run` before app.py is ready
if __name__ == "__main__":
    render()