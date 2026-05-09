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


try:
    import optuna
except ImportError:  # pragma: no cover - local experiment dependency only
    optuna = None


PRIMARY_HOLDOUT_DAYS = 14
SECONDARY_HOLDOUT_DAYS = (7, 21)
DEFAULT_TRIALS = 60
DEFAULT_TOP_N = 5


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
        random_state=48,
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


def suggest_params(trial):
    bootstrap = trial.suggest_categorical("bootstrap", [False, True])
    max_samples = None
    if bootstrap:
        max_samples = trial.suggest_categorical("max_samples", [0.6, 0.75, 0.9, None])

    return {
        "n_estimators": trial.suggest_categorical(
            "n_estimators", [150, 250, 300, 400, 500, 650, 800]
        ),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
        "max_depth": trial.suggest_categorical(
            "max_depth", [8, 10, 12, 14, 16, 18, 22, 26, None]
        ),
        "min_samples_split": trial.suggest_categorical(
            "min_samples_split", [2, 4, 6, 10, 16]
        ),
        "min_samples_leaf": trial.suggest_categorical(
            "min_samples_leaf", [1, 2, 3, 4, 6, 8, 12]
        ),
        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2", 0.20, 0.30, 0.40, 0.50, 0.70, None]
        ),
        "bootstrap": bootstrap,
        "max_samples": max_samples,
        "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
    }


def trial_to_row(trial):
    row = {
        "trial": trial.number,
        "holdout_14": trial.value,
    }
    row.update(trial.user_attrs["params"])
    row["seconds"] = trial.user_attrs["seconds"]
    return row


def run_search(df, feature_cols, n_trials):
    def objective(trial):
        params = suggest_params(trial)
        started = time.time()
        score = score_params(df, feature_cols, params, PRIMARY_HOLDOUT_DAYS)
        trial.set_user_attr("params", params)
        trial.set_user_attr("seconds", time.time() - started)
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=48, multivariate=True, group=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    return study


def evaluate_top_trials(df, feature_cols, study, top_n):
    complete_trials = [t for t in study.trials if t.value is not None]
    best_trials = sorted(complete_trials, key=lambda trial: trial.value, reverse=True)[:top_n]
    rows = []
    for trial in best_trials:
        row = trial_to_row(trial)
        params = trial.user_attrs["params"]
        for days in SECONDARY_HOLDOUT_DAYS:
            row[f"holdout_{days}"] = score_params(df, feature_cols, params, days)
        rows.append(row)
        print(row, flush=True)
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    return parser.parse_args()


def main():
    if optuna is None:
        raise RuntimeError("Optuna is not available in this local environment.")

    args = parse_args()
    df, feature_cols = build_v7_data()
    print({"rows": len(df), "features": len(feature_cols), "trials": args.trials}, flush=True)

    study = run_search(df, feature_cols, args.trials)
    top_results = evaluate_top_trials(df, feature_cols, study, args.top_n)

    columns = [
        "trial",
        "holdout_7",
        "holdout_14",
        "holdout_21",
        "seconds",
        "n_estimators",
        "criterion",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
        "bootstrap",
        "max_samples",
        "class_weight",
    ]
    print("\nTop ExtraTrees parameter sets by 14-day holdout:")
    print(top_results[columns].to_string(index=False))


if __name__ == "__main__":
    main()
