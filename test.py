import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

import classify as clf


EVAL_DATES = [
    "2026-05-14",
    "2026-05-15",
    "2026-05-16"
]


def to_istanbul_timestamp(date_str):
    ts = pd.Timestamp(date_str)
    if ts.tzinfo is None:
        ts = ts.tz_localize("Europe/Istanbul")
    else:
        ts = ts.tz_convert("Europe/Istanbul")
    return ts


def evaluate_one_day(target_date_str, use_weather=True):
    target_start = to_istanbul_timestamp(target_date_str)
    target_end = target_start + pd.Timedelta(hours=23)

    # Full data is needed only to get the actual labels for the target day.
    full_imbalance = clf.load_data()

    actual_day = full_imbalance[
        (full_imbalance["dt"] >= target_start)
        & (full_imbalance["dt"] <= target_end)
    ].copy()

    if len(actual_day) != 24:
        return {
            "date": target_date_str,
            "status": "missing_actuals",
            "n_actual": len(actual_day),
            "accuracy": np.nan,
        }

    # For model training, remove the target day and future data.
    # This avoids using the actual labels of the day being evaluated.
    historical_imbalance = full_imbalance[full_imbalance["dt"] < target_start].copy()

    # Build feature table up to the end of target day.
    # The last 24 rows correspond to the day we want to predict.
    weather_data = None
    if use_weather:
        try:
            weather_data = clf.load_weather_data()
        except Exception:
            weather_data = None

    base_df = clf.build_base_table(
        imbalance_data=historical_imbalance,
        last_datetime=target_end,
        weather_data=weather_data,
    )

    df, train_X, train_y, feature_cols = clf.build_training_data(base_df)

    model = clf.train_model(train_X, train_y)
    y_pred = clf.predict_next_day(model, df, feature_cols)

    if len(y_pred) != 24:
        return {
            "date": target_date_str,
            "status": "invalid_prediction_count",
            "n_pred": len(y_pred),
            "accuracy": np.nan,
        }

    # Align actuals by hour 0-23.
    actual_day = actual_day.sort_values("dt")
    y_true = actual_day["system_direction"].tolist()

    acc = accuracy_score(y_true, y_pred)

    return {
        "date": target_date_str,
        "status": "ok",
        "accuracy": acc,
        "correct": int(np.sum(np.array(y_true) == np.array(y_pred))),
        "total": 24,
        "actual_counts": dict(pd.Series(y_true).value_counts()),
        "pred_counts": dict(pd.Series(y_pred).value_counts()),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def main():
    results = []

    for date_str in EVAL_DATES:
        print(f"\nEvaluating {date_str}...")
        result = evaluate_one_day(date_str, use_weather=True)
        results.append(result)

        if result["status"] == "ok":
            print(
                f"{date_str} accuracy: "
                f"{result['accuracy']:.4f} "
                f"({result['correct']}/{result['total']})"
            )
            print("Actual counts:", result["actual_counts"])
            print("Pred counts:  ", result["pred_counts"])
        else:
            print(f"{date_str} failed:", result)

    summary_rows = []
    for r in results:
        summary_rows.append(
            {
                "date": r["date"],
                "status": r["status"],
                "accuracy": r.get("accuracy", np.nan),
                "correct": r.get("correct", np.nan),
                "total": r.get("total", np.nan),
            }
        )

    summary = pd.DataFrame(summary_rows)

    print("\nDaily accuracy summary:")
    print(summary.to_string(index=False))

    valid_scores = summary.loc[summary["status"] == "ok", "accuracy"]
    if len(valid_scores) > 0:
        print(f"\nMean daily accuracy: {valid_scores.mean():.4f}")


if __name__ == "__main__":
    main()