import argparse
import os
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

import classify


VALIDATION_DAYS = (7, 14, 21)
WINDOW_LENGTH = 168
WINDOW_BASE_LAG = 24
DEFAULT_CODEBOOK_SIZE = 128
DEFAULT_SYMBOL_TREES = 40
DEFAULT_MAX_SYMBOL_TRAIN_SAMPLES = 6000
LEAF_OFFSET = 1_000_000


def build_v7_data():
    date_to_be_classified = str(pd.Timestamp.now() + pd.DateOffset(1))[:10]
    last_datetime = pd.to_datetime(date_to_be_classified) + pd.DateOffset(days=1, hours=-1)
    imbalance_data = classify.load_data()
    weather_data = classify.load_weather_data()
    base_df = classify.build_base_table(imbalance_data, last_datetime, weather_data)
    df, _, _, feature_cols = classify.build_training_data(base_df)
    return df, feature_cols


def temporal_split_masks(df, days):
    target_mask = df["system_direction"].isin(classify.VALID_LABEL_SET)
    trainable = df[target_mask]
    cutoff = trainable["dt"].max() - pd.Timedelta(days=days)
    train_mask = target_mask & (df["dt"] < cutoff)
    valid_mask = target_mask & (df["dt"] >= cutoff)
    return train_mask, valid_mask


def smts_source_columns(df):
    candidates = [
        "net",
        "upRegulationDelivered",
        "downRegulationDelivered",
        "upRegulationOneCoded",
        "downRegulationOneCoded",
        "weather_temperature_2m_mean",
        "weather_wind_speed_10m_mean",
        "weather_cloud_cover_mean",
        "weather_shortwave_radiation_mean",
        "weather_precipitation_mean",
    ]
    return [col for col in candidates if col in df.columns]


def valid_window_mask(df):
    positions = np.arange(len(df))
    return positions >= (WINDOW_BASE_LAG + WINDOW_LENGTH - 1)


def make_observation_windows(df, row_positions, source_cols):
    raw = df[source_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    n_samples = len(row_positions)
    n_sources = len(source_cols)
    n_features = 1 + (2 * n_sources)
    windows = np.empty((n_samples, WINDOW_LENGTH, n_features), dtype=np.float32)
    time_index = np.linspace(0.0, 1.0, WINDOW_LENGTH, dtype=np.float32)

    for sample_idx, row_pos in enumerate(row_positions):
        end = row_pos - WINDOW_BASE_LAG + 1
        start = end - WINDOW_LENGTH
        values = raw[start:end]
        diffs = np.empty_like(values)
        diffs[0] = 0.0
        diffs[1:] = values[1:] - values[:-1]
        windows[sample_idx, :, 0] = time_index
        windows[sample_idx, :, 1 : 1 + n_sources] = values
        windows[sample_idx, :, 1 + n_sources :] = diffs

    return windows


def make_symbol_model():
    return ExtraTreesClassifier(
        n_estimators=DEFAULT_SYMBOL_TREES,
        max_depth=8,
        min_samples_leaf=20,
        max_features="sqrt",
        class_weight="balanced",
        random_state=48,
        n_jobs=-1,
    )


def select_symbol_training_positions(train_positions, max_samples):
    if len(train_positions) <= max_samples:
        return train_positions
    return train_positions[-max_samples:]


def fit_codebook(df, train_positions, source_cols, codebook_size, max_symbol_train_samples):
    symbol_positions = select_symbol_training_positions(train_positions, max_symbol_train_samples)
    windows = make_observation_windows(df, symbol_positions, source_cols)
    flat_X = windows.reshape(-1, windows.shape[-1])
    labels = df.iloc[symbol_positions]["system_direction"].to_numpy()
    flat_y = np.repeat(labels, WINDOW_LENGTH)

    imputer = SimpleImputer(strategy="median")
    flat_X = imputer.fit_transform(flat_X)

    symbol_model = make_symbol_model()
    symbol_model.fit(flat_X, flat_y)

    leaves = symbol_model.apply(flat_X)
    tree_offsets = np.arange(leaves.shape[1], dtype=np.int64) * LEAF_OFFSET
    symbols = (leaves.astype(np.int64) + tree_offsets).ravel()
    unique_symbols, counts = np.unique(symbols, return_counts=True)
    order = np.argsort(counts)[::-1]
    codebook = unique_symbols[order[:codebook_size]]
    symbol_to_col = {int(symbol): idx for idx, symbol in enumerate(codebook)}
    return imputer, symbol_model, symbol_to_col


def transform_codebook_features(df, row_positions, source_cols, imputer, symbol_model, symbol_to_col):
    n_samples = len(row_positions)
    n_symbols = len(symbol_to_col)
    features = np.zeros((n_samples, n_symbols), dtype=np.float32)
    if n_samples == 0 or n_symbols == 0:
        return features

    tree_offsets = np.arange(len(symbol_model.estimators_), dtype=np.int64) * LEAF_OFFSET
    chunk_size = 256
    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        windows = make_observation_windows(df, row_positions[start:stop], source_cols)
        flat_X = windows.reshape(-1, windows.shape[-1])
        flat_X = imputer.transform(flat_X)
        leaves = symbol_model.apply(flat_X)
        leaf_symbols = leaves.astype(np.int64) + tree_offsets
        leaf_symbols = leaf_symbols.reshape(stop - start, -1)

        for local_idx, sample_symbols in enumerate(leaf_symbols):
            unique_sample_symbols, counts = np.unique(sample_symbols, return_counts=True)
            for symbol, count in zip(unique_sample_symbols, counts):
                col = symbol_to_col.get(int(symbol))
                if col is not None:
                    features[start + local_idx, col] = count / sample_symbols.size

    return features


def make_smts_frame(index, values):
    columns = [f"smts_code_{i + 1}" for i in range(values.shape[1])]
    return pd.DataFrame(values, index=index, columns=columns)


def evaluate_holdout(df, feature_cols, days, codebook_size, max_symbol_train_samples):
    train_mask, valid_mask = temporal_split_masks(df, days)
    window_mask = valid_window_mask(df)
    train_mask = train_mask & window_mask
    valid_mask = valid_mask & window_mask

    train_positions = np.flatnonzero(train_mask.to_numpy())
    valid_positions = np.flatnonzero(valid_mask.to_numpy())
    source_cols = smts_source_columns(df)

    baseline_train_X = classify.clean_feature_frame(df.loc[train_mask, feature_cols])
    baseline_y = df.loc[train_mask, "system_direction"]
    baseline_valid_X = classify.clean_feature_frame(df.loc[valid_mask, feature_cols])
    valid_y = df.loc[valid_mask, "system_direction"]

    baseline_model = classify.train_model(baseline_train_X, baseline_y)
    baseline_score = accuracy_score(valid_y, baseline_model.predict(baseline_valid_X))

    started = time.time()
    imputer, symbol_model, symbol_to_col = fit_codebook(
        df,
        train_positions,
        source_cols,
        codebook_size,
        max_symbol_train_samples,
    )
    train_smts = transform_codebook_features(
        df,
        train_positions,
        source_cols,
        imputer,
        symbol_model,
        symbol_to_col,
    )
    valid_smts = transform_codebook_features(
        df,
        valid_positions,
        source_cols,
        imputer,
        symbol_model,
        symbol_to_col,
    )

    train_X = pd.concat(
        [
            baseline_train_X,
            make_smts_frame(baseline_train_X.index, train_smts),
        ],
        axis=1,
    )
    valid_X = pd.concat(
        [
            baseline_valid_X,
            make_smts_frame(baseline_valid_X.index, valid_smts),
        ],
        axis=1,
    )

    smts_model = classify.train_model(train_X, baseline_y)
    smts_score = accuracy_score(valid_y, smts_model.predict(valid_X))

    return {
        "holdout_days": days,
        "baseline_accuracy": baseline_score,
        "smts_accuracy": smts_score,
        "delta": smts_score - baseline_score,
        "source_cols": len(source_cols),
        "codebook_size": len(symbol_to_col),
        "train_rows": len(train_positions),
        "valid_rows": len(valid_positions),
        "seconds": time.time() - started,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, nargs="+", default=list(VALIDATION_DAYS))
    parser.add_argument("--codebook-size", type=int, default=DEFAULT_CODEBOOK_SIZE)
    parser.add_argument(
        "--max-symbol-train-samples",
        type=int,
        default=DEFAULT_MAX_SYMBOL_TRAIN_SAMPLES,
    )
    return parser.parse_args()


def main():
    args = parse_args()
    df, feature_cols = build_v7_data()
    print(
        {
            "rows": len(df),
            "v7_features": len(feature_cols),
            "smts_source_columns": smts_source_columns(df),
        },
        flush=True,
    )

    rows = []
    for days in args.days:
        row = evaluate_holdout(
            df,
            feature_cols,
            days,
            args.codebook_size,
            args.max_symbol_train_samples,
        )
        rows.append(row)
        print(row, flush=True)

    results = pd.DataFrame(rows)
    print("\nSMTS-like feature experiment:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
