"""B1 - Shared, non-learning cleaning for H2.csv (City Hotel).

Rules
-----
* Everything here is deterministic and learns NOTHING from the data, so it is
  safe to run ONCE on the full dataset BEFORE the train/test split.
* Anything that learns from data (encoders, rare-level grouping, scaling,
  imputation by mean/median, ADR capping percentiles) belongs in the pipeline
  (B3) and is fitted on the training set only.
* Every step records: issue, rows affected, decision, rows before/after.
  `write_cleaning_log()` turns that record into outputs/cleaning_log.md.

Usage
-----
    from src.preprocessing.clean import clean_data, regression_rows, write_cleaning_log
    clean_df, log = clean_data(raw_df)                 # shared by all pairs
    reg_df, log = regression_rows(clean_df, log)       # regression only
    write_cleaning_log(log)

CLI:  python -m src.preprocessing.clean --input data/H2.csv
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Config (move to config.yaml -> cleaning: once A1 has pushed it)
# --------------------------------------------------------------------------- #
DROP_DUPLICATES = True      # TEAM-WIDE decision, see cleaning_log.md
ADR_MAX_REGRESSION = 1000   # one row has ADR = 5400; 99.9th percentile is ~297
NULL_TOKENS = {"NULL", "", "NAN", "NA"}

ID_COLS = ["Agent", "Company"]
LOW_CARD_CATS = [
    "ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "AssignedRoomType", "DepositType", "CustomerType",
    "ReservationStatus",
]


# --------------------------------------------------------------------------- #
# Log helper
# --------------------------------------------------------------------------- #
@dataclass
class CleaningLog:
    steps: list[dict] = field(default_factory=list)

    def add(self, issue: str, affected: int, decision: str, before: int, after: int) -> None:
        self.steps.append(dict(issue=issue, affected=int(affected), decision=decision,
                               rows_before=int(before), rows_after=int(after)))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)


# --------------------------------------------------------------------------- #
# Shared cleaning (all tasks)
# --------------------------------------------------------------------------- #
def clean_data(df: pd.DataFrame, drop_duplicates: bool = DROP_DUPLICATES
               ) -> tuple[pd.DataFrame, CleaningLog]:
    """Return (cleaned_df, log). Input is not modified."""
    log = CleaningLog()
    df = df.copy()
    n0 = len(df)

    # 1. Whitespace padding: H2.csv stores 'NULL       ' / 'HB       ', so pandas
    #    does not see them as missing and categories would be split by spaces.
    obj_cols = df.select_dtypes(exclude="number").columns
    padded = pd.DataFrame({c: df[c].astype("string") != df[c].astype("string").str.strip()
                           for c in obj_cols}).fillna(False).astype(bool)
    padded_cols = padded.columns[padded.any()].tolist()
    for c in obj_cols:
        df[c] = df[c].astype("string").str.strip()
    log.add(f"Whitespace-padded text in {', '.join(padded_cols)}", padded.any(axis=1).sum(),
            "Stripped leading/trailing spaces in all text columns", n0, n0)

    # 2. "NULL" text in Agent / Company -> explicit 'Unknown' category.
    #    Constant fill (not learned), IDs treated as categorical text, not numbers.
    for c in ID_COLS:
        is_null = df[c].isna() | df[c].str.upper().isin(NULL_TOKENS)
        df[c] = df[c].mask(is_null, "Unknown")
        pct = 100 * is_null.mean()
        extra = " (95% missing: B2/B3 should use a has_company flag, not the raw ID)" if c == "Company" else ""
        log.add(f"{c} = 'NULL' text", is_null.sum(),
                f"Replaced by category 'Unknown' ({pct:.1f}% of rows){extra}", len(df), len(df))

    # 3. Country missing -> 'Unknown'
    m = df["Country"].isna()
    df["Country"] = df["Country"].fillna("Unknown")
    log.add("Country missing", m.sum(), "Filled with category 'Unknown'", len(df), len(df))

    # 4. Children missing -> 0 (4 rows; Adults/Babies present, 0 is the modal value)
    m = df["Children"].isna()
    df["Children"] = df["Children"].fillna(0).astype("int8")
    log.add("Children missing", m.sum(), "Filled with 0 (constant, not learned)", len(df), len(df))

    # Counts before de-duplication, so the log reconciles with the raw-data facts
    raw_zero_guests = int(((df["Adults"] + df["Children"] + df["Babies"]) == 0).sum())
    raw_zero_nights = int(((df["StaysInWeekendNights"] + df["StaysInWeekNights"]) == 0).sum())
    raw_adr_le0 = int((df["ADR"] <= 0).sum())

    # 5. Exact duplicates (team-wide decision)
    dup = int(df.duplicated().sum())
    before = len(df)
    cancel_before = df["IsCanceled"].mean()
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    log.add("Exact duplicate rows", dup,
            "Dropped, keep first, BEFORE the split so copies cannot land in both train and test "
            "(on a random split of the raw data, 38.3% of test rows have an exact copy in train). "
            "No booking ID exists, so some copies may be real group bookings. In a 3-fold XGBoost check "
            "on the same held-out bookings, keeping them gave no real gain (ADR RMSE 15.00 vs 14.98, "
            f"cancellation AUC 0.888 vs 0.889). IsCanceled rate falls from {cancel_before:.1%} to "
            f"{df['IsCanceled'].mean():.1%}, which Pair 2 should note. Confirmed by the team."
            if drop_duplicates else "Kept (flag disabled)", before, len(df))

    # 6. Zero guests -> invalid booking, drop (needs Adults+Children+Babies >= 1)
    zero_guests = (df["Adults"] + df["Children"] + df["Babies"]) == 0
    before = len(df)
    df = df.loc[~zero_guests].reset_index(drop=True)
    log.add("Zero guests (Adults+Children+Babies = 0)", zero_guests.sum(),
            f"Dropped: not a valid stay ({raw_zero_guests:,} rows before de-duplication)", before, len(df))

    # 7. Zero nights -> keep but flag (mostly day-use / checkout same day)
    zero_nights = (df["StaysInWeekendNights"] + df["StaysInWeekNights"]) == 0
    df["ZeroNights"] = zero_nights.astype("int8")
    log.add("Zero nights (weekend+week nights = 0)", zero_nights.sum(),
            f"Kept with flag column ZeroNights ({raw_zero_nights:,} rows before de-duplication). "
            "All have ADR = 0, so regression_rows() removes them",
            len(df), len(df))

    # 7b. Unusual but possible: no adult on the booking. Not provably wrong, so keep.
    no_adult = (df["Adults"] == 0) & ((df["Children"] + df["Babies"]) > 0)
    log.add("Adults = 0 with children or babies", no_adult.sum(),
            "Kept: unusual but not provably invalid; no row action", len(df), len(df))

    # 8. Types
    df["ReservationStatusDate"] = pd.to_datetime(df["ReservationStatusDate"], errors="coerce")
    for c in LOW_CARD_CATS + ID_COLS + ["Country"]:
        df[c] = df[c].astype("category")
    int_cols = df.select_dtypes("integer").columns
    df[int_cols] = df[int_cols].apply(pd.to_numeric, downcast="integer")
    df["ADR"] = df["ADR"].astype("float32")
    log.add("Dtypes / memory", 0,
            "Text -> category, ints downcast, ReservationStatusDate -> datetime", len(df), len(df))

    # 9. Informational only (no row action in shared cleaning)
    log.add("ADR <= 0", int((df["ADR"] <= 0).sum()),
            f"Kept here ({raw_adr_le0:,} rows before de-duplication); removed only for regression "
            "in regression_rows()", len(df), len(df))
    log.add(f"ADR > {ADR_MAX_REGRESSION}", int((df["ADR"] > ADR_MAX_REGRESSION).sum()),
            "Kept here; removed only for regression in regression_rows()", len(df), len(df))
    return df, log


# --------------------------------------------------------------------------- #
# Regression-specific row filter (ADR target)
# --------------------------------------------------------------------------- #
def regression_rows(df: pd.DataFrame, log: CleaningLog | None = None,
                    adr_max: float = ADR_MAX_REGRESSION) -> tuple[pd.DataFrame, CleaningLog]:
    """Drop rows whose ADR is not a real nightly price. Fixed thresholds, nothing learned."""
    log = log or CleaningLog()
    before = len(df)
    bad_low = df["ADR"] <= 0
    df = df.loc[~bad_low].reset_index(drop=True)
    log.add("ADR <= 0 (regression only)", bad_low.sum(),
            "Dropped: about half are Complementary and all carry no price, so there is no rate to predict "
            "(also avoids log1p(0) mass)",
            before, len(df))
    before = len(df)
    bad_hi = df["ADR"] > adr_max
    df = df.loc[~bad_hi].reset_index(drop=True)
    log.add(f"ADR > {adr_max} (regression only)", bad_hi.sum(),
            "Dropped: clear data error (max 5400 vs 99.9th pct ~297)", before, len(df))
    return df, log


# --------------------------------------------------------------------------- #
# Cleaning log -> markdown
# --------------------------------------------------------------------------- #
def write_cleaning_log(log: CleaningLog, path: str | Path = "outputs/cleaning_log.md") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Cleaning log (H2.csv)", "",
             "Generated by `src/preprocessing/clean.py`. Deterministic cleaning only; "
             "learned transforms live in the pipeline (fit on train).", "",
             "| # | Issue | Rows affected | Decision | Rows before | Rows after |",
             "|---|---|---:|---|---:|---:|"]
    for i, s in enumerate(log.steps, 1):
        lines.append(f"| {i} | {s['issue']} | {s['affected']:,} | {s['decision']} | "
                     f"{s['rows_before']:,} | {s['rows_after']:,} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Clean H2.csv and write outputs/cleaning_log.md")
    ap.add_argument("--input", default="data/H2.csv")
    ap.add_argument("--keep-duplicates", action="store_true")
    ap.add_argument("--save", default="data/H2_clean.parquet",
                    help="optional cache of the cleaned data ('' to skip)")
    args = ap.parse_args()

    raw = pd.read_csv(args.input)
    clean, log = clean_data(raw, drop_duplicates=not args.keep_duplicates)
    reg, log = regression_rows(clean, log)
    print(log.to_frame().to_string(index=False))
    print(f"\nShared clean: {len(clean):,} rows | Regression: {len(reg):,} rows")
    print("Wrote", write_cleaning_log(log))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        clean.to_parquet(args.save, index=False)  # needs pyarrow
        print("Cached", args.save)


if __name__ == "__main__":
    main()
