# Task B2: ADR Regression Feature Selection, Leakage Audit, and Input Specification

## 1. Feature Decision Table (All 31 Source Columns)

Below is the evaluation of all 31 original source columns from `H2.csv` for predicting Average Daily Rate (**ADR**) at the assumed prediction point: the **time of booking**.

| Column Name | Data Type | Action | Justification / Reason |
| :--- | :--- | :--- | :--- |
| `IsCanceled` | Binary | **Drop** | **Future information**: we only know if a booking is canceled after it is made, so it is not available at the prediction point. |
| `LeadTime` | Integer | **Keep** | Strong temporal feature. Advance booking behavior directly influences dynamic pricing rules and early-bird discounts. |
| `ArrivalDateYear` | Integer | **Keep** | Captures year-over-year inflation, economic baseline changes, and room rate adjustments across 2015–2017. |
| `ArrivalDateMonth` | Categorical | **Keep** | Captures seasonal demand variation (summer peak vs. winter off-peak) which directly governs pricing. |
| `ArrivalDateWeekNumber` | Integer | **Keep** | High-resolution seasonal feature capturing holidays and high-demand events. |
| `ArrivalDateDayOfMonth` | Integer | **Keep** | Identifies month-end or early-month price variations. |
| `StaysInWeekendNights` | Integer | **Keep** | Core length-of-stay attribute; pricing models differentiate weekend rates from weekday rates. |
| `StaysInWeekNights` | Integer | **Keep** | Core length-of-stay attribute; used together with weekend nights to measure overall stay duration. |
| `Adults` | Integer | **Keep** | Directly impacts room pricing (additional guest surcharges or larger room size requirements). |
| `Children` | Integer | **Keep** | Directly affects occupancy limits and rate structures (family rates/extra bed fees). |
| `Babies` | Integer | **Keep** | Affects room type requirements and pricing tiers. |
| `Meal` | Categorical | **Keep** | Meal package (BB, HB, FB, SC) is directly bundled into the total rate, influencing ADR. |
| `Country` | Categorical | **Keep** | Origin country correlates with customer segment purchasing power and channel rates. Needs grouping for rare levels in pipeline B3. |
| `MarketSegment` | Categorical | **Keep** | Key rate determinant (e.g., Corporate vs. Direct vs. TA/TO vs. Groups vs. Complementary). |
| `DistributionChannel` | Categorical | **Keep** | Channel commissions and distribution agreements directly modify the net/gross ADR. |
| `IsRepeatedGuest` | Binary | **Keep** | Repeated guests often receive loyalty discounts or negotiated corporate rates. |
| `PreviousCancellations` | Integer | **Keep** | Guest historical profile; helps capture guest segment behavior without target leakage. |
| `PreviousBookingsNotCanceled` | Integer | **Keep** | Guest loyalty indicator, often correlated with discounted negotiated rates. |
| `ReservedRoomType` | Categorical | **Keep** | Primary pricing driver; room categories (Suite, Deluxe, Standard) establish base rate tiers. |
| `AssignedRoomType` | Categorical | **Drop** | **Leakage Risk / Post-Booking Event**: Room assignment occurs at check-in. If room upgrades are assigned upon arrival due to availability, this variable reflects post-booking state rather than the rate agreed upon at booking time. |
| `BookingChanges` | Integer | **Keep** | **Timing risk, kept as a limitation**: changes are counted until check-in or cancellation, so the final value is not known at booking time. For a new booking it is 0. See section 2, point 4. |
| `DepositType` | Categorical | **Keep** | Non-refundable or advance deposit policies impact the agreed daily rate. |
| `Agent` | Categorical / ID | **Keep** | Travel agency ID; agents negotiate specific discounted bulk rates. Nulls handled as `'Unknown'` or `'None'`. |
| `Company` | Categorical / ID | **Keep** | Corporate entity ID; companies have specific negotiated contract rates. High missingness (95%) handled as a distinct category. |
| `DaysInWaitingList` | Integer | **Keep** | **Timing risk, kept as a limitation**: the wait is only known once the booking is confirmed. For a new booking it is 0. See section 2, point 4. |
| `CustomerType` | Categorical | **Keep** | Booking category (Transient, Contract, Group, Transient-Party) directly sets base pricing schedules. |
| `ADR` | Numeric | **Target Variable** | Target variable to be predicted ($y$). |
| `RequiredCarParkingSpaces` | Integer | **Keep** | Usually requested when booking, but it can still be added later. Small timing risk, see section 2, point 4. |
| `TotalOfSpecialRequests` | Integer | **Keep** | Usually requested when booking, but more can be added before arrival. Small timing risk, see section 2, point 4. |
| `ReservationStatus` | Categorical | **Drop** | **Future information**: Encodes `Check-Out`, `Canceled`, or `No-Show`. Only known after the booking lifecycle finishes. |
| `ReservationStatusDate` | Date | **Drop** | **Future information**: The date when the status was last updated. Unknown at initial booking/prediction time. |

---

## 2. ADR Target Leakage Audit

To ensure model integrity and prevent data leakage, we assume the prediction is made at the **time of booking**, and check each column against that point:

1. **Columns set after the stay or cancellation**:
   * `ReservationStatus` and `ReservationStatusDate` are generated at check-out or upon cancellation. They provide hindsight on post-stay status and must be dropped.
2. **Columns set at check-in**:
   * `AssignedRoomType`: At booking time, guests reserve a `ReservedRoomType`. The front desk may assign a different room (`AssignedRoomType`) upon arrival due to operational overbooking or upgrades. Using `AssignedRoomType` introduces future information not available when pricing the initial reservation.
3. **Outlier and Non-Positive ADR Handling**:
   * Rows with `ADR <= 0` (e.g., complimentary/free staff stays or data errors, ~1,208 rows) will be filtered out during training in Task B3, and $\log(1 + \text{ADR})$ transformation will be used to stabilize skewness.
   * The same fixed limits are applied to the test rows, so the scores only describe bookings with a normal price.
4. **Columns that can change after booking (known limitation)**:
   * `BookingChanges` and `DaysInWaitingList` are not final at booking time. `RequiredCarParkingSpaces` and `TotalOfSpecialRequests` can also be updated later. The dataset only stores the last value, so we cannot get the value at booking time.
   * We tested how much the final model depends on them, using 5-fold CV on the training set only (`python -m src.regression.leakage_check`):

| Features used | CV MAE | CV RMSE | CV R² |
| :--- | ---: | ---: | ---: |
| All columns (final model) | 8.138 | 14.368 | 0.867 |
| Without `BookingChanges` and `DaysInWaitingList` | 8.115 | 14.423 | 0.866 |
| Also without `RequiredCarParkingSpaces` and `TotalOfSpecialRequests` | 8.173 | 14.485 | 0.865 |

   * RMSE only rises by 0.055 (0.4%) without the first two, and by 0.117 (0.8%) without all four. So the good score does not come from these columns.
   * We kept them and report this as a limitation. This check was done after the final test, so we did not change the features and did not use the test set again.
   * In the form, `BookingChanges` and `DaysInWaitingList` should stay at 0 for a new booking.
5. **Keeping training and test data apart**:
   * Cleaning uses fixed rules and runs before the split. Exact duplicates are removed first, so the same row cannot be in both sets.
   * Imputing, rare-level grouping, encoding and scaling are inside the pipeline, so they are fitted again on the training part of every CV fold.
   * Tuning and model selection use CV on the training set, not the test set. The test set was used to score each tuned model: Ridge and Random Forest first, then XGBoost after it was added. These scores were not used to choose the model.

---

## 3. Booking-Time Form Field List (For Application / UI Inference)

For the final Streamlit deployment (`page_regression.py` & `predict_adr()`), the user/receptionist will input the following booking details:

1. **Arrival & Duration**:
   * `ArrivalDateYear` (Selectbox: 2015, 2016, 2017)
   * `ArrivalDateMonth` (Selectbox: January–December)
   * `ArrivalDateWeekNumber` (Slider/NumberInput: 1–53)
   * `ArrivalDateDayOfMonth` (Slider/NumberInput: 1–31)
   * `StaysInWeekNights` (NumberInput: $\ge 0$)
   * `StaysInWeekendNights` (NumberInput: $\ge 0$)
   * `LeadTime` (NumberInput: Days between booking and arrival)
2. **Guest Composition**:
   * `Adults` (NumberInput: $\ge 1$)
   * `Children` (NumberInput: $\ge 0$)
   * `Babies` (NumberInput: $\ge 0$)
   * `Country` (Selectbox/Text: Guest origin country)
   * `IsRepeatedGuest` (Checkbox/Binary: Yes/No)
3. **Booking Tiers & Channels**:
   * `ReservedRoomType` (Selectbox: Room code, e.g., A, B, C, D...)
   * `Meal` (Selectbox: BB, HB, FB, SC, Undefined)
   * `MarketSegment` (Selectbox: Direct, Corporate, Online TA, Offline TA/TO, etc.)
   * `DistributionChannel` (Selectbox: Direct, Corporate, TA/TO, GDS)
   * `CustomerType` (Selectbox: Transient, Contract, Group, Transient-Party)
   * `DepositType` (Selectbox: No Deposit, Non Refund, Refundable)
   * `Agent` (Text/Selectbox: Travel Agent ID or 'None')
   * `Company` (Text/Selectbox: Company ID or 'None')
4. **History & Special Requests**:
   * `PreviousCancellations` (NumberInput: $\ge 0$)
   * `PreviousBookingsNotCanceled` (NumberInput: $\ge 0$)
   * `BookingChanges` (NumberInput: $\ge 0$, 0 for a new booking)
   * `DaysInWaitingList` (NumberInput: $\ge 0$, 0 for a new booking)
   * `RequiredCarParkingSpaces` (NumberInput: $\ge 0$)
   * `TotalOfSpecialRequests` (NumberInput: $\ge 0$)