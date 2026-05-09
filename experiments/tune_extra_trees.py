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
from sklearn.pipeline import Pipeline

import classify


VALIDATION_DAYS = (7, 14, 21)


PARAMETER_CANDIDATES = [
    {
        "name": "current_v7",
        "n_estimators": 300,
        "max_depth": 14,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "deeper_leaf4",
        "n_estimators": 300,
        "max_depth": 18,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "deeper_leaf2",
        "n_estimators": 300,
        "max_depth": 18,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "depth_none_leaf4",
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "depth_none_leaf2",
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "depth14_leaf2",
        "n_estimators": 300,
        "max_depth": 14,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "depth14_leaf8",
        "n_estimators": 300,
        "max_depth": 14,
        "min_samples_leaf": 8,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "depth14_mf025",
        "n_estimators": 300,
        "max_depth": 14,
        "min_samples_leaf": 4,
        "max_features": 0.25,
        "class_weight": "balanced",
    },
    {
        "name": "depth14_mf050",
        "n_estimators": 300,
        "max_depth": 14,
        "min_samples_leaf": 4,
        "max_features": 0.50,
        "class_weight": "balanced",
    },
    {
        "name": "depth18_mf025",
        "n_estimators": 300,
        "max_depth": 18,
        "min_samples_leaf": 4,
        "max_features": 0.25,
        "class_weight": "balanced",
    },
    {
        "name": "depth18_mf050",
        "n_estimators": 300,
        "max_depth": 18,
        "min_samples_leaf": 4,
        "max_features": 0.50,
        "class_weight": "balanced",
    },
    {
        "name": "more_trees_current",
        "n_estimators": 500,
        "max_depth": 14,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "no_class_weight",
        "n_estimators": 300,
        "max_depth": 14,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "class_weight": None,
    },
]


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
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        class_weight=params["class_weight"],
        random_state=48,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", classifier),
        ]
    )


def evaluate_candidate(df, feature_cols, params):
    started = time.time()
    scores = {}
    for days in VALIDATION_DAYS:
        train_mask, valid_mask = temporal_split_masks(df, days)
        X_train = classify.clean_feature_frame(df.loc[train_mask, feature_cols])
        y_train = df.loc[train_mask, "system_direction"]
        X_valid = classify.clean_feature_frame(df.loc[valid_mask, feature_cols])
        y_valid = df.loc[valid_mask, "system_direction"]
        model = make_model(params)
        model.fit(X_train, y_train)
        scores[days] = accuracy_score(y_valid, model.predict(X_valid))

    result = {
        "name": params["name"],
        "holdout_7": scores.get(7, np.nan),
        "holdout_14": scores.get(14, np.nan),
        "holdout_21": scores.get(21, np.nan),
        "seconds": time.time() - started,
        "n_estimators": params["n_estimators"],
        "max_depth": params["max_depth"],
        "min_samples_leaf": params["min_samples_leaf"],
        "max_features": params["max_features"],
        "class_weight": params["class_weight"],
    }
    print(result, flush=True)
    return result


def main():
    df, feature_cols = build_v7_data()
    print({"rows": len(df), "features": len(feature_cols)}, flush=True)
    rows = [evaluate_candidate(df, feature_cols, params) for params in PARAMETER_CANDIDATES]
    results = pd.DataFrame(rows)
    print("\nExtraTrees tuning results:")
    print(results.sort_values(["holdout_14", "holdout_21", "holdout_7"], ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
