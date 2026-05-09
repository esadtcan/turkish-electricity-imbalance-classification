import pandas as pd
import numpy as np
from datetime import datetime
from classify_helper import get_imbalance_data, get_historical_weather, get_weather_forecast
from sklearn.linear_model import LinearRegression

###
### MODEL: Weather Linear Regression
###
### Features: temperature at Istanbul & Ankara, hour, day_of_week, net_lag_48.
### Predict numeric net imbalance → convert to label with ±50 MW thresholds.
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
# 3. FETCH WEATHER DATA
# ---------------------------------------------------------------------------

city_coordinates = [
    [41.0082, 28.9784],  # Istanbul
    [39.9334, 32.8597],  # Ankara
]
weather_variables = ["temperature_2m"]
weather_forecast_models = ["ecmwf_ifs025"]
start_date = "2024-01-01"

print("Fetching historical weather …")
meteo_data_historical = get_historical_weather(
    start_date=start_date,
    variables=weather_variables,
    coordinates=city_coordinates,
    get_forecast_data=True,  # use forecast-model archive for consistency
)

print("Fetching weather forecast …")
meteo_data_future = get_weather_forecast(
    forecast_days=5,
    past_days=30,
    variables=weather_variables,
    coordinates=city_coordinates,
    models=weather_forecast_models,
)


# ---------------------------------------------------------------------------
# 4. CLEAN AND MERGE WEATHER
# ---------------------------------------------------------------------------

meteo_data_historical = meteo_data_historical.dropna()
meteo_data_future = meteo_data_future.dropna()

### Combine; prefer historical over forecast when timestamps overlap.
meteo_data_historical.insert(0, "type", "historical")
meteo_data_future.insert(0, "type", "future")

meteo_data_all = pd.concat([meteo_data_historical, meteo_data_future], axis=0)
meteo_data_all["priority"] = meteo_data_all.groupby("dt")["type"].rank(ascending=False)
meteo_data_all = meteo_data_all[meteo_data_all["priority"] == 1]
meteo_data_all = meteo_data_all.sort_values("dt")
meteo_data_all = meteo_data_all.drop(["type", "priority"], axis=1)


# ---------------------------------------------------------------------------
# 5. BUILD A CONTINUOUS HOURLY GRID
# ---------------------------------------------------------------------------

df_dates = pd.date_range(start=start_date, end=last_datetime_to_be_classified, freq="1h")
df_dates = df_dates.tz_localize("Europe/Istanbul")

df = pd.DataFrame({"dt": df_dates})


# ---------------------------------------------------------------------------
# 6. JOIN IMBALANCE AND WEATHER DATA
# ---------------------------------------------------------------------------

imbalance_subset = imbalance_data[["dt", "net", "system_direction"]].copy()
df = df.merge(imbalance_subset, on="dt", how="left")
df = df.merge(meteo_data_all, on="dt", how="left")


# ---------------------------------------------------------------------------
# 7. FEATURE ENGINEERING
# ---------------------------------------------------------------------------

df["net_lag_48"] = df["net"].shift(48).ffill()  # 48 = 2 days * 24 hrs; ffill fills gaps near prediction boundary
df["hour"] = df["dt"].dt.hour
df["day_of_week"] = df["dt"].dt.dayofweek  # 0=Monday … 6=Sunday

weather_cols = [c for c in df.columns if c.startswith("location_")]
feature_cols = ["net_lag_48", "hour", "day_of_week"] + weather_cols


# ---------------------------------------------------------------------------
# 8. TRAIN
# ---------------------------------------------------------------------------

train_mask = df["system_direction"].notna() & df[feature_cols].notna().all(axis=1)
train_X = df.loc[train_mask, feature_cols]
train_y = df.loc[train_mask, "net"]  # predict numeric net, convert to label below

print(f"Features     : {feature_cols}")
print(f"Training rows: {len(train_X)}")

model = LinearRegression()
model.fit(train_X, train_y)


# ---------------------------------------------------------------------------
# 9. PREDICT NEXT DAY
# ---------------------------------------------------------------------------

next_day_X = df.iloc[-24:][feature_cols]
predicted_net = model.predict(next_day_X)


# ---------------------------------------------------------------------------
# 10. CONVERT TO LABELS
# ---------------------------------------------------------------------------

### np.select keeps the script flat (no def blocks).
### Project thresholds: net >= +50 → Positive, net <= -50 → Negative, else Neutral.
predictions = np.select(
    [predicted_net >= 50, predicted_net <= -50],   # ±50 MW thresholds
    ["Positive",          "Negative"],
    default="Neutral"
).tolist()

print("Predicted net (rounded):", [round(v, 1) for v in predicted_net])
print("Predictions:", predictions)


# ---------------------------------------------------------------------------
# 11. OUTPUT — must be the very last line
# ---------------------------------------------------------------------------

print(predictions)
