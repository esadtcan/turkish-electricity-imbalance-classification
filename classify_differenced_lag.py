import pandas as pd
import numpy as np
from datetime import datetime
from classify_helper import get_imbalance_data

###
### MODEL: Differenced Lag (Trend-Adjusted Seasonal Naive)
###
### predicted_net = net_lag_168 + (net_lag_168 - net_lag_336)
###   lag_168 = same hour 1 week ago   (168 = 7 * 24)
###   lag_336 = same hour 2 weeks ago  (336 = 14 * 24)
### When lag_336 is unavailable, fall back to plain lag_168.
### Convert numeric prediction → label using project thresholds (±50 MW).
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

imbalance_data = get_imbalance_data()


# ---------------------------------------------------------------------------
# 3. BUILD A CONTINUOUS HOURLY GRID
# ---------------------------------------------------------------------------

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
# 5. LAG FEATURES
# ---------------------------------------------------------------------------

df["net_lag_168"] = df["net"].shift(168)   # 168 = 7 days * 24 hours
df["net_lag_336"] = df["net"].shift(336)   # 336 = 14 days * 24 hours


# ---------------------------------------------------------------------------
# 6. DIFFERENCED-LAG FORECAST
# ---------------------------------------------------------------------------

### Add week-over-week trend to the 1-week lag; fall back when 2-week lag is NaN.
trend = df["net_lag_168"] - df["net_lag_336"]

df["predicted_net"] = np.where(
    df["net_lag_336"].notna(),
    df["net_lag_168"] + trend,  # trend-adjusted
    df["net_lag_168"],          # fallback: plain seasonal naive
)


# ---------------------------------------------------------------------------
# 7. CONVERT TO LABELS
# ---------------------------------------------------------------------------

### Project thresholds: net >= +50 → Positive, net <= -50 → Negative, else Neutral.
net_vals = df["predicted_net"].to_numpy(dtype=float)
df["predicted_label"] = np.select(
    [net_vals >= 50, net_vals <= -50],   # ±50 MW thresholds
    ["Positive",     "Negative"],
    default="Neutral"
)


# ---------------------------------------------------------------------------
# 8. EXTRACT NEXT-DAY PREDICTIONS
# ---------------------------------------------------------------------------

next_day = df.iloc[-24:]
predictions = next_day["predicted_label"].tolist()

print("Predicted net (rounded):", next_day["predicted_net"].round(1).tolist())
print("Predictions:", predictions)


# ---------------------------------------------------------------------------
# 9. OUTPUT — must be the very last line
# ---------------------------------------------------------------------------

print(predictions)
