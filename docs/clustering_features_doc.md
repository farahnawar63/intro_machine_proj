# Clustering: Features, Leakage Audit and Preprocessing

CSE382, City Hotel (H2) project, Task C (Clustering).
Code: `src/features/clustering_features.py`, `src/preprocessing/clustering_preprocessing.py`.

## 1. Analysis point

Bookings are analysed **at the moment the booking is made**. A column is used only if its value is known at that moment, and no outcome column may influence the clusters. Clustering is unsupervised, so there is no train/test split.

## 2. Feature table

**Kept (12 features).** `TotalNights` = `StaysInWeekendNights` + `StaysInWeekNights`. `TotalGuests` = `Adults` + `Children` + `Babies`.

| Feature | Type | Why it is valid at booking time |
|---|---|---|
| `LeadTime` | numeric | Fixed when the booking is made |
| `TotalNights` | numeric (engineered) | Stay length is part of the booking |
| `TotalGuests` | numeric (engineered) | Party size is part of the booking |
| `ADR` | numeric | Price agreed at booking (discussion point, section 3) |
| `PreviousCancellations` | numeric | Customer history, known beforehand (discussion point) |
| `IsRepeatedGuest` | binary | Customer history, known beforehand |
| `MarketSegment`, `DistributionChannel`, `CustomerType`, `Meal`, `ReservedRoomType` | categorical | Chosen by or for the customer when booking |
| `DepositType` | categorical | Chosen at booking (discussion point) |

**Excluded (16 columns).**

| Column(s) | Reason |
|---|---|
| `IsCanceled`, `ReservationStatus`, `ReservationStatusDate` | Outcome / future information |
| `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList` | Set after booking time |
| `Country`, `Agent`, `Company` | High-cardinality identifiers |
| `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth` | Kept out of the baseline; possible seasonality extension |
| `RequiredCarParkingSpaces`, `TotalOfSpecialRequests` | May only be known after booking |
| `PreviousBookingsNotCanceled` | Redundant with `IsRepeatedGuest` |

All 31 source columns are accounted for exactly once: 10 selected features plus 5 source columns used to build `TotalNights` and `TotalGuests` (15 used), and 16 excluded.

## 3. Leakage audit (clustering)

- **Outcome columns.** `IsCanceled`, `ReservationStatus` and `ReservationStatusDate` describe how the booking ended. They are excluded from the features and from the preprocessor. `IsCanceled` is kept only in `info["posthoc"]` (same index as the feature table) to display results after clustering. It never enters `df` or `X`.
- **Post-booking fields.** `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `RequiredCarParkingSpaces` and `TotalOfSpecialRequests` are not known, or can still change, after the booking is made, so they are excluded. In the data, canceled bookings never request parking spaces, which is a clear example of indirect leakage.
- **`DepositType` (discussion point).** Valid by timing, but `Non Refund` bookings are canceled 99.8% of the time, so a cluster dominated by non-refundable bookings can look like a "cancelers" cluster. It is kept as a booking-time attribute and the risk is stated here. An extra run without `DepositType` can show its effect.
- **`PreviousCancellations` (discussion point).** Valid by timing (customer history), but bookings with a value above 0 are canceled 93.1% of the time, against 41.7% overall. Same reasoning as `DepositType`.
- **`ADR` (discussion point).** A price agreed at booking, so valid, but it can reflect deposit terms and market segment.
- **Identifier columns.** `Country`, `Agent` and `Company` are high-cardinality IDs and are excluded.
- **How preprocessing avoids outcome influence.** No outcome or label is used to choose rows, clip values, scale, encode or select features. The cancellation rates above were used only to judge the features, never to select them algorithmically. The 99th-percentile clipping thresholds are computed from the cleaned feature data only. Because clustering is unsupervised, the preprocessor is fitted on the same data that is clustered, and no test set exists.

## 4. Preprocessing steps

`load_clustering_frame()` returns `(df, info)`:

| Step | Action | Result |
|---|---|---|
| 1 | Strip spaces from text columns, convert `"NULL"` to missing | Text values in the CSV are padded; stripping must come first |
| 2 | Count exact duplicate rows (counted, not dropped) | 25,902 over all 31 columns; 33,402 over the 12 selected features |
| 3 | `Children` missing set to 0 | 4 rows |
| 4 | Create `TotalNights` and `TotalGuests` | |
| 5 | Remove rows with `ADR` ≤ 0 or zero total guests | 1,208 and 167 rows (137 in both), 1,238 removed |
| 6 | Reset index | 79,330 rows before, 78,092 after |
| 7 | Clip `ADR` and `LeadTime` at the 99th percentile | `ADR` ≤ 228.35, `LeadTime` ≤ 461 |
| 8 | Keep only the selected columns; store `IsCanceled` in `info["posthoc"]` | 12 feature columns |

`build_clustering_preprocessor()` returns an **unfitted** `ColumnTransformer`:

| Group | Columns | Steps | Justification |
|---|---|---|---|
| Log-scaled numeric | `LeadTime`, `ADR`, `TotalNights`, `PreviousCancellations` | median imputer → `log1p` → `StandardScaler` | Right-skewed; about 93% of `PreviousCancellations` is 0 and the maximum is 21 |
| Other numeric | `TotalGuests`, `IsRepeatedGuest` | median imputer → `StandardScaler` | Distance-based algorithms need comparable scales |
| Categorical | `MarketSegment`, `DistributionChannel`, `DepositType`, `CustomerType`, `Meal`, `ReservedRoomType` | constant imputer ("missing") → `OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False)` | Algorithms need numbers; categories under 1% of rows are grouped as `infrequent` |

Output: `X` has 78,092 rows × 33 columns (6 numeric + 27 one-hot), no NaN, same row order as `df`. Two runs give identical output, and a saved and reloaded preprocessor gives identical output (`save_preprocessor`, joblib; `artifacts/` is git-ignored).

Notes: checks ran on pandas 3.0.2 and scikit-learn 1.8.0; the code needs scikit-learn 1.2 or newer.
