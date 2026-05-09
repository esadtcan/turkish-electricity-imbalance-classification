import argparse
import json
import os
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

import classify


DEFAULT_INPUT = "experiments/optuna_extra_trees_trials.jsonl"
DEFAULT_OUTPUT = "experiments/optuna_extra_trees_top20_validation.csv"
DEFAULT_TOP_N = 20
VALIDATION_DAYS = (7, 14, 21, 30)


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


def make_model(params):
    classifier = ExtraTreesClassifier(
        n_estimators=params["n_estimators"],
        criterion=params["criterion"],
        max_depth=params["max_depth"],
        min_samples_split=params["min_samples_split"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        bootstrap=params["bootstrap"],
        max_samples=params["max_samples"],
        class_weight=params["class_weight"],
        random_state=params["random_state"],
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", classifier),
        ]
    )


def score_params(df, feature_cols, params, days):
    train_mask, valid_mask = temporal_split_masks(df, days)
    X_train = classify.clean_feature_frame(df.loc[train_mask, feature_cols])
    y_train = df.loc[train_mask, "system_direction"]
    X_valid = classify.clean_feature_frame(df.loc[valid_mask, feature_cols])
    y_valid = df.loc[valid_mask, "system_direction"]

    model = make_model(params)
    model.fit(X_train, y_train)
    return accuracy_score(y_valid, model.predict(X_valid))


def load_top_trials(path, top_n):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return sorted(rows, key=lambda row: row["holdout_14"], reverse=True)[:top_n]


def flatten_result(row, scores, seconds):
    flat = {
        "trial": row["trial"],
        "search_holdout_14": row["holdout_14"],
        "validation_seconds": seconds,
    }
    for days, score in scores.items():
        flat[f"holdout_{days}"] = score
    flat.update(row["params"])
    return flat


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument("--days", type=int, nargs="+", default=list(VALIDATION_DAYS))
    return parser.parse_args()


def main():
    args = parse_args()
    df, feature_cols = build_v7_data()
    top_trials = load_top_trials(args.input, args.top_n)
    print(
        {
            "rows": len(df),
            "features": len(feature_cols),
            "input": args.input,
            "top_n": len(top_trials),
            "validation_days": args.days,
        },
        flush=True,
    )

    results = []
    for row in top_trials:
        started = time.time()
        scores = {}
        for days in args.days:
            scores[days] = score_params(df, feature_cols, row["params"], days)
        result = flatten_result(row, scores, time.time() - started)
        results.append(result)
        print(result, flush=True)

    result_df = pd.DataFrame(results)
    result_df = result_df.sort_values(
        ["holdout_14", "holdout_21", "holdout_7", "holdout_30"],
        ascending=False,
    )
    result_df.to_csv(args.output, index=False)
    print("\nTop Optuna candidates validated on requested holdouts:")
    print(result_df.to_string(index=False))
    print(f"\nSaved validation table to {args.output}")


if __name__ == "__main__":
    main()
