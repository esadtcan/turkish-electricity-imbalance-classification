import pandas as pd
from datetime import datetime
from classify_helper import get_imbalance_data

###
### MODEL: Seasonal Naive (Same-Hour-Last-Week)
### For each of the 24 hours we predict, look up the label from the
### same clock-hour exactly one week (168 hours) ago.
###

# ---------------------------------------------------------------------------
# 1. DATE SETUP
# ---------------------------------------------------------------------------

date_to_be_classified = str(datetime.now() + pd.DateOffset(1))[:10]
# date_to_be_classified = "2026-05-05"  # uncomment to back-test a past day

last_datetime_to_be_classified = (
    pd.to_datetime(date_to_be_classified) + pd.DateOffset(days=1, hours=-1)
)

print("Current date       :", datetime.now())
print("Last hour to predict:", last_datetime_to_be_classified)


# ---------------------------------------------------------------------------
# 2. LOAD TARGET VARIABLE
# ---------------------------------------------------------------------------

### Returns hourly rows: dt, net (MW), system_direction (Positive/Negative/Neutral).
### Recent rows may be NaN due to EPIAS publish delays.

imbalance_data = get_imbalance_data()


# ---------------------------------------------------------------------------
# 3. BUILD A CONTINUOUS HOURLY GRID
# ---------------------------------------------------------------------------

### shift(N) works by row count, not timestamp. A gapless grid ensures
### row i-168 is always exactly 7 days earlier.

start_date = "2024-01-01"

df_dates = pd.date_range(start=start_date, end=last_datetime_to_be_classified, freq="1h")
df_dates = df_dates.tz_localize("Europe/Istanbul")

df = pd.DataFrame({"dt": df_dates})


# ---------------------------------------------------------------------------
# 4. JOIN IMBALANCE DATA
# ---------------------------------------------------------------------------

imbalance_subset = imbalance_data[["dt", "net", "system_direction"]].copy()
df = df.merge(imbalance_subset, on="dt", how="left")


# ---------------------------------------------------------------------------
# 5. LAG FEATURE: 168 HOURS = 7 DAYS
# ---------------------------------------------------------------------------

df["direction_lag_168"] = df["system_direction"].shift(168)  # 168 = 7 days * 24 hours


# ---------------------------------------------------------------------------
# 6. EXTRACT NEXT-DAY PREDICTIONS
# ---------------------------------------------------------------------------

next_day = df.iloc[-24:]
predictions = next_day["direction_lag_168"].tolist()

# If lag is NaN (insufficient history), fall back to "Neutral"
valid_labels = {"Positive", "Negative", "Neutral"}
predictions = [p if p in valid_labels else "Neutral" for p in predictions]

print("Predictions:", predictions)


# ---------------------------------------------------------------------------
# 7. OUTPUT — must be the very last line
# ---------------------------------------------------------------------------

print(predictions)
