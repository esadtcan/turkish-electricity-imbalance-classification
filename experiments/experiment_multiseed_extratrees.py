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
from sklearn.pipeline import Pipeline

import classify


VALIDATION_DAYS = (7, 14, 21)
SEEDS = (11, 29, 48, 73, 97, 131, 173)
ENSEMBLE_SIZES = (1, 3, 5, 7)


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


def make_model(seed):
    classifier = ExtraTreesClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=4,
        max_features="sqrt",
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", classifier),
        ]
    )


def average_predict(models, X_valid):
    class_labels = list(classify.VALID_LABELS)
    label_index = {label: idx for idx, label in enumerate(class_labels)}
    probabilities = np.zeros((len(X_valid), len(class_labels)), dtype=float)

    for model in models:
        model_proba = model.predict_proba(X_valid)
        model_classes = model.named_steps["classifier"].classes_
        for source_idx, label in enumerate(model_classes):
            target_idx = label_index[label]
            probabilities[:, target_idx] += model_proba[:, source_idx]

    probabilities /= len(models)
    return np.array(class_labels, dtype=object)[np.argmax(probabilities, axis=1)]


def evaluate_day(df, feature_cols, days, seeds):
    started = time.time()
    train_mask, valid_mask = temporal_split_masks(df, days)
    X_train = classify.clean_feature_frame(df.loc[train_mask, feature_cols])
    y_train = df.loc[train_mask, "system_direction"]
    X_valid = classify.clean_feature_frame(df.loc[valid_mask, feature_cols])
    y_valid = df.loc[valid_mask, "system_direction"]

    models = []
    rows = []
    for seed in seeds:
        model = make_model(seed)
        model.fit(X_train, y_train)
        models.append(model)
        pred = model.predict(X_valid)
        rows.append(
            {
                "experiment": f"single_seed_{seed}",
                "holdout_days": days,
                "accuracy": accuracy_score(y_valid, pred),
                "n_models": 1,
                "seeds": str(seed),
                "seconds": time.time() - started,
            }
        )

    for size in ENSEMBLE_SIZES:
        selected_models = models[:size]
        selected_seeds = seeds[:size]
        pred = average_predict(selected_models, X_valid)
        rows.append(
            {
                "experiment": f"ensemble_{size}_seeds",
                "holdout_days": days,
                "accuracy": accuracy_score(y_valid, pred),
                "n_models": size,
                "seeds": ",".join(str(seed) for seed in selected_seeds),
                "seconds": time.time() - started,
            }
        )
    return rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, nargs="+", default=list(VALIDATION_DAYS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    return parser.parse_args()


def main():
    args = parse_args()
    df, feature_cols = build_v7_data()
    print(
        {
            "rows": len(df),
            "features": len(feature_cols),
            "seeds": args.seeds,
        },
        flush=True,
    )

    rows = []
    for days in args.days:
        day_rows = evaluate_day(df, feature_cols, days, args.seeds)
        rows.extend(day_rows)
        print(pd.DataFrame(day_rows).to_string(index=False), flush=True)

    results = pd.DataFrame(rows)
    print("\nMulti-seed ExtraTrees results:")
    print(results.to_string(index=False))

    pivot = results.pivot(index="experiment", columns="holdout_days", values="accuracy")
    print("\nAccuracy pivot:")
    print(pivot.to_string())


if __name__ == "__main__":
    main()
