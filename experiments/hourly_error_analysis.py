import argparse
import os
import sys

import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import classify


VALIDATION_DAYS = (7, 14, 21)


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


def validation_predictions(df, feature_cols, days):
    train_mask, valid_mask = temporal_split_masks(df, days)
    X_train = classify.clean_feature_frame(df.loc[train_mask, feature_cols])
    y_train = df.loc[train_mask, "system_direction"]
    X_valid = classify.clean_feature_frame(df.loc[valid_mask, feature_cols])
    y_valid = df.loc[valid_mask, "system_direction"]

    model = classify.train_model(X_train, y_train)
    pred = model.predict(X_valid)
    out = df.loc[valid_mask, ["dt", "system_direction"]].copy()
    out["prediction"] = pred
    out["correct"] = out["system_direction"] == out["prediction"]
    out["hour"] = out["dt"].dt.hour
    out["holdout_days"] = days
    return out


def hourly_summary(predictions):
    rows = []
    for (days, hour), group in predictions.groupby(["holdout_days", "hour"]):
        actual_counts = group["system_direction"].value_counts()
        pred_counts = group["prediction"].value_counts()
        mistakes = group.loc[~group["correct"]].copy()
        if len(mistakes):
            pairs = (
                mistakes.groupby(["system_direction", "prediction"])
                .size()
                .sort_values(ascending=False)
            )
            top_error = f"{pairs.index[0][0]}->{pairs.index[0][1]} ({int(pairs.iloc[0])})"
        else:
            top_error = "-"

        rows.append(
            {
                "holdout_days": days,
                "hour": hour,
                "n": len(group),
                "accuracy": group["correct"].mean(),
                "errors": int((~group["correct"]).sum()),
                "actual_positive": int(actual_counts.get("Positive", 0)),
                "actual_negative": int(actual_counts.get("Negative", 0)),
                "actual_neutral": int(actual_counts.get("Neutral", 0)),
                "pred_positive": int(pred_counts.get("Positive", 0)),
                "pred_negative": int(pred_counts.get("Negative", 0)),
                "pred_neutral": int(pred_counts.get("Neutral", 0)),
                "top_error": top_error,
            }
        )
    return pd.DataFrame(rows).sort_values(["holdout_days", "accuracy", "errors"])


def confusion_summary(predictions):
    labels = classify.VALID_LABELS
    rows = []
    for days, group in predictions.groupby("holdout_days"):
        cm = confusion_matrix(group["system_direction"], group["prediction"], labels=labels)
        for actual_idx, actual in enumerate(labels):
            for pred_idx, predicted in enumerate(labels):
                rows.append(
                    {
                        "holdout_days": days,
                        "actual": actual,
                        "predicted": predicted,
                        "count": int(cm[actual_idx, pred_idx]),
                    }
                )
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, nargs="+", default=list(VALIDATION_DAYS))
    parser.add_argument("--worst-hours", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    df, feature_cols = build_v7_data()
    print({"rows": len(df), "features": len(feature_cols), "days": args.days}, flush=True)

    all_predictions = pd.concat(
        [validation_predictions(df, feature_cols, days) for days in args.days],
        axis=0,
        ignore_index=True,
    )
    summary = hourly_summary(all_predictions)
    confusions = confusion_summary(all_predictions)

    print("\nOverall holdout accuracy:")
    print(
        all_predictions.groupby("holdout_days")["correct"]
        .mean()
        .rename("accuracy")
        .reset_index()
        .to_string(index=False)
    )

    print("\nWorst hours by holdout:")
    for days, group in summary.groupby("holdout_days"):
        print(f"\nHoldout {days} days")
        print(group.head(args.worst_hours).to_string(index=False))

    print("\nHourly accuracy pivot:")
    pivot = summary.pivot(index="hour", columns="holdout_days", values="accuracy")
    print(pivot.to_string())

    print("\nConfusion counts:")
    print(confusions[confusions["count"] > 0].to_string(index=False))


if __name__ == "__main__":
    main()
