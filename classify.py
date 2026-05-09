import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline


HELPER_DIR = os.path.join(os.path.dirname(__file__), "project_repo", "Example Codes")
if HELPER_DIR not in sys.path:
    sys.path.insert(0, HELPER_DIR)

try:
    from classify_helper import get_historical_weather, get_imbalance_data, get_weather_forecast
except ModuleNotFoundError:
    get_historical_weather = None
    get_weather_forecast = None

    def get_imbalance_data():
        imbalance_url = (
            "https://docs.google.com/spreadsheets/d/"
            "1ow3xkQS56qnUY78dxxoPdRJ4lXSCJtLrcV-Gwepovu0/"
            "export?format=csv&gid=206544102"
        )
        imbalance_data = pd.read_csv(imbalance_url)
        imbalance_data["dt"] = pd.to_datetime(
            imbalance_data["date"].astype(str)
            + " "
            + imbalance_data["hour"].astype(str).str.zfill(2)
            + ":00:00"
        )
        return imbalance_data


VALID_LABELS = ["Positive", "Negative", "Neutral"]
VALID_LABEL_SET = set(VALID_LABELS)
START_DATE = "2024-01-01"
RUN_LOCAL_VALIDATION = False
USE_WEATHER = True

WEATHER_COORDINATES = [
    [41.0082, 28.9784],
    [39.9334, 32.8597],
    [38.4237, 27.1428],
]
WEATHER_VARIABLES = [
    "temperature_2m",
    "wind_speed_10m",
    "cloud_cover",
    "shortwave_radiation",
    "precipitation",
]

DOMAIN_COLUMNS = [
    "upRegulationZeroCoded",
    "upRegulationOneCoded",
    "upRegulationTwoCoded",
    "downRegulationZeroCoded",
    "downRegulationOneCoded",
    "downRegulationTwoCoded",
    "upRegulationDelivered",
    "downRegulationDelivered",
]


def make_target(df):
    df = df.copy()
    if "net" not in df.columns:
        if {"downRegulation", "upRegulation"}.issubset(df.columns):
            df["net"] = df["downRegulation"] - df["upRegulation"]
        else:
            df["net"] = np.nan

    net_values = pd.to_numeric(df["net"], errors="coerce")
    df["net"] = net_values
    df["system_direction"] = np.select(
        [net_values >= 50, net_values <= -50],
        ["Positive", "Negative"],
        default="Neutral",
    )
    df.loc[net_values.isna(), "system_direction"] = np.nan
    return df


def load_data():
    data = get_imbalance_data()
    data = data.copy()
    if "dt" not in data.columns:
        data["dt"] = pd.to_datetime(
            data["date"].astype(str)
            + " "
            + data["hour"].astype(str).str.zfill(2)
            + ":00:00"
        )

    data["dt"] = pd.to_datetime(data["dt"], errors="coerce")
    if getattr(data["dt"].dt, "tz", None) is None:
        data["dt"] = data["dt"].dt.tz_localize("Europe/Istanbul")
    else:
        data["dt"] = data["dt"].dt.tz_convert("Europe/Istanbul")

    data = make_target(data)
    for col in DOMAIN_COLUMNS:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    keep_cols = ["dt", "net", "system_direction"] + [c for c in DOMAIN_COLUMNS if c in data.columns]
    data = data[keep_cols].dropna(subset=["dt"]).sort_values("dt")
    data = data.drop_duplicates("dt", keep="last")
    return data


def load_weather_data():
    if not USE_WEATHER or get_historical_weather is None or get_weather_forecast is None:
        return None

    try:
        historical = get_historical_weather(
            start_date=START_DATE,
            variables=WEATHER_VARIABLES,
            coordinates=WEATHER_COORDINATES,
            get_forecast_data=True,
        )
        future = get_weather_forecast(
            forecast_days=5,
            past_days=30,
            variables=WEATHER_VARIABLES,
            coordinates=WEATHER_COORDINATES,
            models=["ecmwf_ifs025"],
        )
    except Exception:
        return None

    if historical is None or future is None or len(historical) == 0 or len(future) == 0:
        return None

    historical = historical.dropna(how="all").copy()
    future = future.dropna(how="all").copy()
    historical.insert(0, "weather_source", "historical")
    future.insert(0, "weather_source", "future")
    weather = pd.concat([historical, future], axis=0, ignore_index=True)
    if "dt" not in weather.columns:
        return None

    weather["dt"] = pd.to_datetime(weather["dt"], errors="coerce")
    if getattr(weather["dt"].dt, "tz", None) is None:
        weather["dt"] = weather["dt"].dt.tz_localize("Europe/Istanbul")
    else:
        weather["dt"] = weather["dt"].dt.tz_convert("Europe/Istanbul")

    weather["weather_priority"] = weather["weather_source"].map({"historical": 2, "future": 1})
    weather = weather.sort_values(["dt", "weather_priority"])
    weather = weather.drop_duplicates("dt", keep="last")
    weather = weather.drop(columns=["weather_source", "weather_priority"], errors="ignore")
    weather = weather.sort_values("dt")
    return weather


def add_weather_features(df):
    df = df.copy()
    weather_cols = [c for c in df.columns if c.startswith("location_")]
    if not weather_cols:
        return df

    for col in weather_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for variable in WEATHER_VARIABLES:
        cols = [c for c in weather_cols if c.endswith(" " + variable)]
        if not cols:
            continue
        df[f"weather_{variable}_mean"] = df[cols].mean(axis=1)
        df[f"weather_{variable}_min"] = df[cols].min(axis=1)
        df[f"weather_{variable}_max"] = df[cols].max(axis=1)

    temp_col = "weather_temperature_2m_mean"
    if temp_col in df.columns:
        df["heating_degree"] = np.maximum(0, 15 - df[temp_col])
        df["cooling_degree"] = np.maximum(0, df[temp_col] - 22)
    return df


def add_calendar_features(df):
    df = df.copy()
    dt = df["dt"]
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = dt.dt.month
    df["day_of_year"] = dt.dt.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["day_of_year_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 366.0)
    df["day_of_year_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 366.0)
    return df


def _label_code(series):
    mapping = {"Negative": -1.0, "Neutral": 0.0, "Positive": 1.0}
    return series.map(mapping)


def add_lag_features(df):
    df = df.copy()
    for lag in [24, 48, 72, 168, 336]:
        df[f"net_lag_{lag}"] = df["net"].shift(lag)
    df["class_lag_24"] = _label_code(df["system_direction"].shift(24))
    df["class_lag_168"] = _label_code(df["system_direction"].shift(168))
    df["class_lag_336"] = _label_code(df["system_direction"].shift(336))
    return df


def _slope(values):
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(values)
    if mask.sum() < max(6, len(values) // 4):
        return np.nan
    y = values[mask]
    x = np.arange(len(values), dtype=float)[mask]
    x = x - x.mean()
    denom = np.dot(x, x)
    if denom == 0:
        return 0.0
    return float(np.dot(x, y - y.mean()) / denom)


def add_rolling_features(df):
    df = df.copy()
    net_history = df["net"].shift(24)
    class_history = df["system_direction"].shift(24)
    known_class = class_history.notna()
    class_pos = pd.Series(np.where(known_class, class_history == "Positive", np.nan), index=df.index)
    class_neg = pd.Series(np.where(known_class, class_history == "Negative", np.nan), index=df.index)
    class_neu = pd.Series(np.where(known_class, class_history == "Neutral", np.nan), index=df.index)

    for window in [24, 48, 168]:
        roll = net_history.rolling(window=window, min_periods=max(6, window // 4))
        df[f"net_roll_mean_{window}"] = roll.mean()
        df[f"net_roll_std_{window}"] = roll.std()
        df[f"net_roll_min_{window}"] = roll.min()
        df[f"net_roll_max_{window}"] = roll.max()
        df[f"net_roll_median_{window}"] = roll.median()
        df[f"net_roll_q25_{window}"] = roll.quantile(0.25)
        df[f"net_roll_q75_{window}"] = roll.quantile(0.75)
        df[f"net_roll_range_{window}"] = df[f"net_roll_max_{window}"] - df[f"net_roll_min_{window}"]
        df[f"net_roll_iqr_{window}"] = df[f"net_roll_q75_{window}"] - df[f"net_roll_q25_{window}"]
        df[f"net_roll_slope_{window}"] = roll.apply(_slope, raw=True)

    for window in [24, 168]:
        min_periods = max(6, window // 4)
        df[f"positive_ratio_{window}"] = class_pos.rolling(window, min_periods=min_periods).mean()
        df[f"negative_ratio_{window}"] = class_neg.rolling(window, min_periods=min_periods).mean()
        df[f"neutral_ratio_{window}"] = class_neu.rolling(window, min_periods=min_periods).mean()

    df["net_diff_24_168"] = df["net_lag_24"] - df["net_lag_168"]
    df["net_diff_48_168"] = df["net_lag_48"] - df["net_lag_168"]
    df["net_diff_168_336"] = df["net_lag_168"] - df["net_lag_336"]
    return df


def add_same_hour_features(df):
    df = df.copy()
    same_hour_net = pd.concat(
        [df["net"].shift(24 * day).rename(f"same_hour_net_d{day}") for day in range(1, 15)],
        axis=1,
    )
    same_hour_class = pd.concat(
        [_label_code(df["system_direction"].shift(24 * day)).rename(f"same_hour_class_d{day}") for day in range(1, 15)],
        axis=1,
    )

    recent_net = same_hour_net.iloc[:, :7]
    df["same_hour_mean_7d"] = recent_net.mean(axis=1, skipna=True)
    df["same_hour_std_7d"] = recent_net.std(axis=1, skipna=True)
    df["same_hour_min_7d"] = recent_net.min(axis=1, skipna=True)
    df["same_hour_max_7d"] = recent_net.max(axis=1, skipna=True)
    df["same_hour_median_7d"] = recent_net.median(axis=1, skipna=True)
    df["same_hour_mean_14d"] = same_hour_net.mean(axis=1, skipna=True)
    df["same_hour_std_14d"] = same_hour_net.std(axis=1, skipna=True)
    df["same_hour_last_vs_7d_mean"] = df["net_lag_24"] - df["same_hour_mean_7d"]
    df["same_hour_week_vs_14d_mean"] = df["net_lag_168"] - df["same_hour_mean_14d"]

    recent_class = same_hour_class.iloc[:, :7]
    df["same_hour_positive_ratio_7d"] = recent_class.eq(1.0).where(recent_class.notna()).mean(axis=1)
    df["same_hour_negative_ratio_7d"] = recent_class.eq(-1.0).where(recent_class.notna()).mean(axis=1)
    df["same_hour_neutral_ratio_7d"] = recent_class.eq(0.0).where(recent_class.notna()).mean(axis=1)
    df["same_hour_positive_ratio_14d"] = same_hour_class.eq(1.0).where(same_hour_class.notna()).mean(axis=1)
    df["same_hour_negative_ratio_14d"] = same_hour_class.eq(-1.0).where(same_hour_class.notna()).mean(axis=1)
    df["same_hour_neutral_ratio_14d"] = same_hour_class.eq(0.0).where(same_hour_class.notna()).mean(axis=1)
    return df


def add_domain_features(df):
    df = df.copy()
    available = [c for c in DOMAIN_COLUMNS if c in df.columns]
    if not available:
        return df

    for col in available:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        for lag in [24, 48, 168]:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)

    if {"upRegulationDelivered", "downRegulationDelivered"}.issubset(df.columns):
        up = df["upRegulationDelivered"]
        down = df["downRegulationDelivered"]
        total = up + down
        spread = down - up
        balance_ratio = spread / total.replace(0, np.nan)

        df["reg_total_lag_24"] = total.shift(24)
        df["reg_total_lag_48"] = total.shift(48)
        df["reg_total_lag_168"] = total.shift(168)
        df["reg_balance_ratio_lag_24"] = balance_ratio.shift(24)
        df["reg_balance_ratio_lag_48"] = balance_ratio.shift(48)
        df["reg_balance_ratio_lag_168"] = balance_ratio.shift(168)
        df["reg_total_diff_24_168"] = df["reg_total_lag_24"] - df["reg_total_lag_168"]

        total_history = total.shift(24)
        ratio_history = balance_ratio.shift(24)
        for window in [24, 168]:
            min_periods = max(6, window // 4)
            total_roll = total_history.rolling(window=window, min_periods=min_periods)
            ratio_roll = ratio_history.rolling(window=window, min_periods=min_periods)
            df[f"reg_total_roll_mean_{window}"] = total_roll.mean()
            df[f"reg_total_roll_std_{window}"] = total_roll.std()
            df[f"reg_total_roll_max_{window}"] = total_roll.max()
            df[f"reg_balance_ratio_roll_mean_{window}"] = ratio_roll.mean()
            df[f"reg_balance_ratio_roll_std_{window}"] = ratio_roll.std()

    if {"upRegulationOneCoded", "downRegulationOneCoded"}.issubset(df.columns):
        instruction_total = df["upRegulationOneCoded"] + df["downRegulationOneCoded"]
        instruction_spread = df["downRegulationOneCoded"] - df["upRegulationOneCoded"]
        instruction_ratio = instruction_spread / instruction_total.replace(0, np.nan)
        df["instruction_total_lag_24"] = instruction_total.shift(24)
        df["instruction_total_lag_168"] = instruction_total.shift(168)
        df["instruction_balance_ratio_lag_24"] = instruction_ratio.shift(24)
        df["instruction_balance_ratio_lag_168"] = instruction_ratio.shift(168)
    return df


def _paa_segment_mean(series, base_lag, segment_index, segment_size):
    return series.shift(base_lag + segment_index * segment_size).rolling(
        window=segment_size,
        min_periods=max(2, segment_size // 2),
    ).mean()


def _sax_ratio(values, lower, upper):
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(values)
    if mask.sum() < max(6, len(values) // 4):
        return np.nan
    x = values[mask]
    std = x.std()
    if std == 0:
        z = x * 0.0
    else:
        z = (x - x.mean()) / std
    return float(((z > lower) & (z <= upper)).mean())


def _spectral_stat(values, stat_name):
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(values)
    if mask.sum() < max(12, len(values) // 2):
        return np.nan
    x = values[mask]
    x = x - x.mean()
    if len(x) < 12:
        return np.nan

    spectrum = np.fft.rfft(x)
    power = np.abs(spectrum) ** 2
    if len(power) <= 1:
        return np.nan
    power = power[1:]
    total_power = power.sum()
    if total_power <= 0:
        return 0.0

    if stat_name == "total_power":
        return float(total_power / len(x))
    if stat_name == "dominant_concentration":
        return float(power.max() / total_power)
    if stat_name == "low_frequency_share":
        return float(power[: min(3, len(power))].sum() / total_power)
    if stat_name == "spectral_entropy":
        weights = power / total_power
        entropy = -np.sum(weights * np.log(weights + 1e-12))
        return float(entropy / np.log(len(weights)))
    if stat_name == "daily_cycle_share":
        cycle_index = int(round(len(x) / 24.0)) - 1
        if 0 <= cycle_index < len(power):
            return float(power[cycle_index] / total_power)
        return np.nan
    if stat_name.startswith("dft_mag_"):
        idx = int(stat_name.rsplit("_", 1)[-1]) - 1
        if 0 <= idx < len(power):
            return float(np.sqrt(power[idx]) / (np.sqrt(total_power) + 1e-12))
    return np.nan


def add_representation_features(df):
    df = df.copy()
    net_history = df["net"].shift(24)

    for i in range(4):
        df[f"paa_24_seg_{i + 1}"] = _paa_segment_mean(df["net"], 24, i, 6)
    for i in range(7):
        df[f"paa_168_day_{i + 1}"] = _paa_segment_mean(df["net"], 24, i, 24)

    sax_bins = [
        ("very_low", -np.inf, -1.0),
        ("low", -1.0, 0.0),
        ("high", 0.0, 1.0),
        ("very_high", 1.0, np.inf),
    ]
    for window in [24, 168]:
        roll = net_history.rolling(window=window, min_periods=max(12, window // 2))
        for name, lower, upper in sax_bins:
            df[f"sax_{window}_{name}_ratio"] = roll.apply(
                lambda values, lo=lower, hi=upper: _sax_ratio(values, lo, hi),
                raw=True,
            )

    spectral_stats = [
        "total_power",
        "dominant_concentration",
        "low_frequency_share",
        "daily_cycle_share",
        "spectral_entropy",
        "dft_mag_1",
        "dft_mag_2",
        "dft_mag_3",
    ]
    for window in [24, 168]:
        roll = net_history.rolling(window=window, min_periods=max(12, window // 2))
        for stat in spectral_stats:
            df[f"spectral_{window}_{stat}"] = roll.apply(
                lambda values, stat_name=stat: _spectral_stat(values, stat_name),
                raw=True,
            )
    return df


def _interval_window_stat(series, base_lag, offset, window, stat_name):
    shifted = series.shift(base_lag + offset)
    roll = shifted.rolling(window=window, min_periods=max(6, window // 2))
    if stat_name == "mean":
        return roll.mean()
    if stat_name == "std":
        return roll.std()
    if stat_name == "min":
        return roll.min()
    if stat_name == "max":
        return roll.max()
    if stat_name == "slope":
        return roll.apply(_slope, raw=True)
    return pd.Series(np.nan, index=series.index)


def _interval_class_ratio(class_series, base_lag, offset, window, target_label):
    shifted = class_series.shift(base_lag + offset)
    known = shifted.notna()
    indicator = pd.Series(np.where(known, shifted == target_label, np.nan), index=class_series.index)
    return indicator.rolling(window=window, min_periods=max(6, window // 2)).mean()


def add_interval_features(df):
    df = df.copy()
    interval_stats = ["mean", "std", "min", "max", "slope"]

    for day_index in range(7):
        offset = day_index * 24
        prefix = f"tsbf_168_day_{day_index + 1}"
        for stat in interval_stats:
            df[f"{prefix}_{stat}"] = _interval_window_stat(df["net"], 24, offset, 24, stat)
        df[f"{prefix}_positive_ratio"] = _interval_class_ratio(
            df["system_direction"], 24, offset, 24, "Positive"
        )
        df[f"{prefix}_negative_ratio"] = _interval_class_ratio(
            df["system_direction"], 24, offset, 24, "Negative"
        )
        df[f"{prefix}_neutral_ratio"] = _interval_class_ratio(
            df["system_direction"], 24, offset, 24, "Neutral"
        )

    for block_index in range(4):
        offset = block_index * 6
        prefix = f"tsbf_24_block_{block_index + 1}"
        for stat in interval_stats:
            df[f"{prefix}_{stat}"] = _interval_window_stat(df["net"], 24, offset, 6, stat)
    return df


def _autocorr(values, lag):
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(values)
    if mask.sum() < max(12, len(values) // 2) or len(values) <= lag:
        return np.nan
    x = values[mask]
    if len(x) <= lag:
        return np.nan
    a = x[:-lag]
    b = x[lag:]
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _mean_abs_change(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan
    return float(np.mean(np.abs(np.diff(values))))


def _threshold_crossing_count(values, threshold):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan
    centered = values - threshold
    return float(np.sum(centered[1:] * centered[:-1] < 0))


def _mad(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    med = np.median(values)
    return float(np.median(np.abs(values - med)))


def _haar_coeff(values, level, position):
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(values)
    if mask.sum() < max(12, len(values) // 2):
        return np.nan
    x = values.copy()
    if not np.isfinite(x).all():
        fill = np.nanmedian(x)
        if not np.isfinite(fill):
            return np.nan
        x = np.where(np.isfinite(x), x, fill)

    n_segments = 2 ** level
    segment_length = len(x) // n_segments
    if segment_length < 2 or position >= n_segments:
        return np.nan
    start = position * segment_length
    mid = start + segment_length // 2
    end = start + segment_length
    left = x[start:mid]
    right = x[mid:end]
    if len(left) == 0 or len(right) == 0:
        return np.nan
    return float(left.mean() - right.mean())


def add_acf_distribution_wavelet_features(df):
    df = df.copy()
    net_history = df["net"].shift(24)

    for window in [48, 168]:
        roll = net_history.rolling(window=window, min_periods=max(24, window // 2))
        for lag in [1, 2, 6, 12, 24]:
            if lag < window:
                df[f"acf_{window}_lag_{lag}"] = roll.apply(
                    lambda values, lag_value=lag: _autocorr(values, lag_value),
                    raw=True,
                )
        df[f"dist_skew_{window}"] = roll.skew()
        df[f"dist_kurt_{window}"] = roll.kurt()
        df[f"dist_mad_{window}"] = roll.apply(_mad, raw=True)
        df[f"dist_mean_abs_change_{window}"] = roll.apply(_mean_abs_change, raw=True)
        df[f"dist_zero_crossings_{window}"] = roll.apply(
            lambda values: _threshold_crossing_count(values, 0.0),
            raw=True,
        )
        df[f"dist_pos50_crossings_{window}"] = roll.apply(
            lambda values: _threshold_crossing_count(values, 50.0),
            raw=True,
        )
        df[f"dist_neg50_crossings_{window}"] = roll.apply(
            lambda values: _threshold_crossing_count(values, -50.0),
            raw=True,
        )

    for level in [1, 2, 3]:
        for position in range(2 ** level):
            df[f"haar_168_l{level}_p{position + 1}"] = net_history.rolling(
                window=168,
                min_periods=84,
            ).apply(
                lambda values, level_value=level, position_value=position: _haar_coeff(
                    values,
                    level_value,
                    position_value,
                ),
                raw=True,
            )
    return df


def feature_columns(df):
    excluded = {"dt", "net", "system_direction", *DOMAIN_COLUMNS}
    return [c for c in df.columns if c not in excluded]


def clean_feature_frame(features):
    features = features.copy()
    for col in features.columns:
        features[col] = pd.to_numeric(features[col], errors="coerce")
    features = features.mask(np.isinf(features), np.nan)
    return features


def build_base_table(imbalance_data, last_datetime, weather_data=None):
    first_dt = pd.to_datetime(START_DATE).tz_localize("Europe/Istanbul")
    last_dt = pd.to_datetime(last_datetime)
    if last_dt.tzinfo is None:
        last_dt = last_dt.tz_localize("Europe/Istanbul")
    else:
        last_dt = last_dt.tz_convert("Europe/Istanbul")

    dates = pd.date_range(start=first_dt, end=last_dt, freq="1h")
    df = pd.DataFrame({"dt": dates})
    df = df.merge(imbalance_data, on="dt", how="left")
    if weather_data is not None and len(weather_data) > 0:
        df = df.merge(weather_data, on="dt", how="left")
    return df


def build_training_data(df):
    df = add_weather_features(df)
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_same_hour_features(df)
    df = add_domain_features(df)
    df = add_representation_features(df)
    df = add_interval_features(df)
    df = add_acf_distribution_wavelet_features(df)
    cols = feature_columns(df)
    train_mask = df["system_direction"].isin(VALID_LABEL_SET)
    train_X = clean_feature_frame(df.loc[train_mask, cols])
    train_y = df.loc[train_mask, "system_direction"]
    return df, train_X, train_y, cols


def build_next_day_features(df, feature_cols):
    next_day_X = clean_feature_frame(df.iloc[-24:][feature_cols])
    return next_day_X


def train_model(train_X, train_y):
    if len(train_X) < 200 or train_y.nunique() < 2:
        return None

    class_counts = train_y.value_counts()
    min_count = int(class_counts.min()) if len(class_counts) else 0
    classifier = ExtraTreesClassifier(
        n_estimators=200,
        criterion="entropy",
        max_depth=26,
        min_samples_split=24,
        min_samples_leaf=1,
        max_features=0.70,
        bootstrap=True,
        max_samples=0.50,
        class_weight="balanced" if min_count >= 10 else None,
        random_state=11,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", classifier),
        ]
    ).fit(train_X, train_y)


def seasonal_fallback(df):
    predictions = []
    hist = df[["dt", "net", "system_direction"]].copy()
    for _, row in df.iloc[-24:].iterrows():
        label = None
        for lag_hours in [168, 336, 24, 48, 72]:
            lag_dt = row["dt"] - pd.Timedelta(hours=lag_hours)
            match = hist.loc[hist["dt"] == lag_dt, "system_direction"]
            if len(match) and match.iloc[-1] in VALID_LABEL_SET:
                label = match.iloc[-1]
                break
        if label is None:
            same_hour = hist[
                (hist["dt"] < row["dt"])
                & (hist["dt"].dt.hour == row["dt"].hour)
                & hist["system_direction"].isin(VALID_LABEL_SET)
            ]
            if len(same_hour):
                label = same_hour.tail(8)["system_direction"].mode().iloc[0]
            else:
                label = "Neutral"
        predictions.append(label)
    return predictions


def predict_next_day(model, df, feature_cols):
    if model is None:
        return seasonal_fallback(df)

    next_day_X = build_next_day_features(df, feature_cols)
    try:
        pred = model.predict(next_day_X).tolist()
    except Exception:
        return seasonal_fallback(df)

    pred = [p if p in VALID_LABEL_SET else "Neutral" for p in pred]
    if len(pred) != 24:
        pred = seasonal_fallback(df)
    return pred[:24]


def run_local_validation(df, feature_cols):
    trainable = df[df["system_direction"].isin(VALID_LABEL_SET)].copy()
    if len(trainable) < 24 * 45:
        return None

    cutoff = trainable["dt"].max() - pd.Timedelta(days=14)
    mask_train = df["system_direction"].isin(VALID_LABEL_SET) & (df["dt"] < cutoff)
    mask_valid = df["system_direction"].isin(VALID_LABEL_SET) & (df["dt"] >= cutoff)
    X_train = clean_feature_frame(df.loc[mask_train, feature_cols])
    y_train = df.loc[mask_train, "system_direction"]
    X_valid = clean_feature_frame(df.loc[mask_valid, feature_cols])
    y_valid = df.loc[mask_valid, "system_direction"]
    if len(X_train) < 200 or len(X_valid) == 0 or y_train.nunique() < 2:
        return None

    model = train_model(X_train, y_train)
    if model is None:
        return None
    return accuracy_score(y_valid, model.predict(X_valid))


def run_temporal_validations(df, feature_cols, validation_days=(7, 14, 21)):
    scores = {}
    trainable = df[df["system_direction"].isin(VALID_LABEL_SET)].copy()
    if len(trainable) < 24 * 60:
        return scores

    last_target_dt = trainable["dt"].max()
    for days in validation_days:
        cutoff = last_target_dt - pd.Timedelta(days=days)
        mask_train = df["system_direction"].isin(VALID_LABEL_SET) & (df["dt"] < cutoff)
        mask_valid = df["system_direction"].isin(VALID_LABEL_SET) & (df["dt"] >= cutoff)
        X_train = clean_feature_frame(df.loc[mask_train, feature_cols])
        y_train = df.loc[mask_train, "system_direction"]
        X_valid = clean_feature_frame(df.loc[mask_valid, feature_cols])
        y_valid = df.loc[mask_valid, "system_direction"]
        if len(X_train) < 200 or len(X_valid) == 0 or y_train.nunique() < 2:
            continue
        model = train_model(X_train, y_train)
        if model is not None:
            scores[days] = accuracy_score(y_valid, model.predict(X_valid))
    return scores


def main():
    date_to_be_classified = str(datetime.now() + pd.DateOffset(1))[:10]
    last_datetime = pd.to_datetime(date_to_be_classified) + pd.DateOffset(days=1, hours=-1)

    try:
        imbalance_data = load_data()
        weather_data = load_weather_data()
        base_df = build_base_table(imbalance_data, last_datetime, weather_data)
        df, train_X, train_y, cols = build_training_data(base_df)
        if RUN_LOCAL_VALIDATION:
            score = run_local_validation(df, cols)
            if score is not None:
                print("Validation accuracy:", round(float(score), 4))
        model = train_model(train_X, train_y)
        predictions = predict_next_day(model, df, cols)
    except Exception:
        predictions = ["Neutral"] * 24

    predictions = [p if p in VALID_LABEL_SET else "Neutral" for p in predictions]
    if len(predictions) != 24:
        predictions = (predictions + ["Neutral"] * 24)[:24]
    print(predictions)


if __name__ == "__main__":
    main()
