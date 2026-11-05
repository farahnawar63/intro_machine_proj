# Task B2: ADR Regression Feature Selection, Leakage Audit, and Input Specification

## 1. Feature Decision Table (All 31 Source Columns)

Below is the evaluation of all 31 original source columns from `H2.csv` for predicting Average Daily Rate (**ADR**) at the assumed **time of booking / check-in reservation point**.

| Column Name | Data Type | Action | Justification / Reason |
| :--- | :--- | :--- | :--- |
| `IsCanceled` | Binary | **Drop** | Information regarding whether a booking was canceled does not drive pricing logic set at booking time; can introduce noise or mild target leakage if correlated with specific non-refundable deposit types. |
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
| `BookingChanges` | Integer | **Keep** | Amendments made to the reservation before check-in that might modify rate categories. |
| `DepositType` | Categorical | **Keep** | Non-refundable or advance deposit policies impact the agreed daily rate. |
| `Agent` | Categorical / ID | **Keep** | Travel agency ID; agents negotiate specific discounted bulk rates. Nulls handled as `'Unknown'` or `'None'`. |
| `Company` | Categorical / ID | **Keep** | Corporate entity ID; companies have specific negotiated contract rates. High missingness (95%) handled as a distinct category. |
| `DaysInWaitingList` | Integer | **Keep** | Indicates high-demand periods or group allocation delays affecting pricing. |
| `CustomerType` | Categorical | **Keep** | Booking category (Transient, Contract, Group, Transient-Party) directly sets base pricing schedules. |
| `ADR` | Numeric | **Target Variable** | Target variable to be predicted ($y$). |
| `RequiredCarParkingSpaces` | Integer | **Keep** | Customer demand feature known at booking time. |
| `TotalOfSpecialRequests` | Integer | **Keep** | Customer preferences recorded prior to arrival. |
| `ReservationStatus` | Categorical | **Drop** | **Direct Target Leakage / Post-Arrival State**: Encodes `Check-Out`, `Canceled`, or `No-Show`. Only known after the booking lifecycle finishes. |
| `ReservationStatusDate` | Date | **Drop** | **Direct Target Leakage**: The date when the status was last updated. Unknown at initial booking/prediction time. |

---

## 2. ADR Target Leakage Audit

To ensure model integrity and prevent data leakage, the feature selection enforces a strict **Booking-Time / Pre-Check-in Prediction Point** assumption:

1. **Direct Leakage Removal**:
   * `ReservationStatus` and `ReservationStatusDate` are generated at check-out or upon cancellation. They provide hindsight on post-stay status and must be dropped.
2. **Indirect / Operational Leakage Removal**:
   * `AssignedRoomType`: At booking time, guests reserve a `ReservedRoomType`. The front desk may assign a different room (`AssignedRoomType`) upon arrival due to operational overbooking or upgrades. Using `AssignedRoomType` introduces future information not available when pricing the initial reservation.
3. **Outlier and Non-Positive ADR Handling**:
   * Rows with `ADR <= 0` (e.g., complimentary/free staff stays or data errors, ~1,208 rows) will be filtered out during training in Task B3, and $\log(1 + \text{ADR})$ transformation will be used to stabilize skewness.

---

## 3. Booking-Time Form Field List (For Application / UI Inference)

For the final Streamlit deployment (`page_regression.py` & `predict_adr()`), the user/receptionist will input the following guest parameters available at booking time:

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
   * `BookingChanges` (NumberInput: $\ge 0$)
   * `DaysInWaitingList` (NumberInput: $\ge 0$)
   * `RequiredCarParkingSpaces` (NumberInput: $\ge 0$)
   * `TotalOfSpecialRequests` (NumberInput: $\ge 0$)