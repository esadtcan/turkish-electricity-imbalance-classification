import argparse
import os
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

import classify


VALIDATION_DAYS = (7, 14, 21)
TOP_N_FEATURES = (50, 80, 120, 160, 220)


FEATURE_GROUPS = {
    "calendar": (
        "hour",
        "day_of_week",
        "is_weekend",
        "month",
        "day_of_year",
        "hour_sin",
        "hour_cos",
        "day_of_year_sin",
        "day_of_year_cos",
    ),
    "lag": ("net_lag_", "class_lag_", "net_diff_"),
    "rolling": ("net_roll_", "positive_ratio_", "negative_ratio_", "neutral_ratio_"),
    "same_hour": ("same_hour_",),
    "domain": (
        "upRegulation",
        "downRegulation",
        "reg_",
        "instruction_",
    ),
    "weather": ("weather_", "heating_degree", "cooling_degree"),
    "paa": ("paa_",),
    "sax": ("sax_",),
    "spectral": ("spectral_",),
    "interval": ("tsbf_",),
    "acf": ("acf_",),
    "distribution": ("dist_",),
    "haar": ("haar_",),
}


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


def group_columns(feature_cols, group_name):
    prefixes = FEATURE_GROUPS[group_name]
    return [
        col
        for col in feature_cols
        if any(col == prefix or col.startswith(prefix) for prefix in prefixes)
    ]


def score_feature_subset(df, feature_cols, train_mask, valid_mask):
    X_train = classify.clean_feature_frame(df.loc[train_mask, feature_cols])
    y_train = df.loc[train_mask, "system_direction"]
    X_valid = classify.clean_feature_frame(df.loc[valid_mask, feature_cols])
    y_valid = df.loc[valid_mask, "system_direction"]
    model = classify.train_model(X_train, y_train)
    if model is None:
        return np.nan, None
    predictions = model.predict(X_valid)
    return accuracy_score(y_valid, predictions), model


def feature_importance_columns(model, feature_cols, top_n):
    importances = model.named_steps["classifier"].feature_importances_
    order = np.argsort(importances)[::-1]
    selected = [feature_cols[i] for i in order[: min(top_n, len(feature_cols))]]
    return selected


def evaluate_day(df, feature_cols, days, run_topn):
    started = time.time()
    train_mask, valid_mask = temporal_split_masks(df, days)
    baseline_score, baseline_model = score_feature_subset(df, feature_cols, train_mask, valid_mask)
    rows = [
        {
            "experiment": "baseline_all_features",
            "holdout_days": days,
            "accuracy": baseline_score,
            "delta": 0.0,
            "n_features": len(feature_cols),
            "seconds": time.time() - started,
        }
    ]

    for group_name in FEATURE_GROUPS:
        removed = set(group_columns(feature_cols, group_name))
        if not removed:
            continue
        kept_cols = [col for col in feature_cols if col not in removed]
        score, _ = score_feature_subset(df, kept_cols, train_mask, valid_mask)
        rows.append(
            {
                "experiment": f"remove_{group_name}",
                "holdout_days": days,
                "accuracy": score,
                "delta": score - baseline_score,
                "n_features": len(kept_cols),
                "seconds": time.time() - started,
            }
        )

    if run_topn and baseline_model is not None:
        for top_n in TOP_N_FEATURES:
            selected_cols = feature_importance_columns(baseline_model, feature_cols, top_n)
            score, _ = score_feature_subset(df, selected_cols, train_mask, valid_mask)
            rows.append(
                {
                    "experiment": f"top_{top_n}_importance",
                    "holdout_days": days,
                    "accuracy": score,
                    "delta": score - baseline_score,
                    "n_features": len(selected_cols),
                    "seconds": time.time() - started,
                }
            )

    return rows


def summarize_groups(feature_cols):
    return {
        group_name: len(group_columns(feature_cols, group_name))
        for group_name in FEATURE_GROUPS
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, nargs="+", default=list(VALIDATION_DAYS))
    parser.add_argument("--skip-topn", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    df, feature_cols = build_v7_data()
    print(
        {
            "rows": len(df),
            "features": len(feature_cols),
            "feature_groups": summarize_groups(feature_cols),
        },
        flush=True,
    )

    rows = []
    for days in args.days:
        day_rows = evaluate_day(df, feature_cols, days, run_topn=not args.skip_topn)
        rows.extend(day_rows)
        print(pd.DataFrame(day_rows).to_string(index=False), flush=True)

    results = pd.DataFrame(rows)
    print("\nFeature ablation and selection results:")
    print(results.to_string(index=False))

    pivot = results.pivot(index="experiment", columns="holdout_days", values="accuracy")
    print("\nAccuracy pivot:")
    print(pivot.to_string())

    delta_pivot = results.pivot(index="experiment", columns="holdout_days", values="delta")
    print("\nDelta vs baseline pivot:")
    print(delta_pivot.to_string())


if __name__ == "__main__":
    main()
