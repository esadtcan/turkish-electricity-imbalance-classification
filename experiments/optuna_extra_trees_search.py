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


try:
    import optuna
except ImportError:  # pragma: no cover - local experiment dependency only
    optuna = None


PRIMARY_HOLDOUT_DAYS = 14
DEFAULT_TRIALS = 500
DEFAULT_OUTPUT = "experiments/optuna_extra_trees_trials.jsonl"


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


def suggest_params(trial):
    bootstrap = trial.suggest_categorical("bootstrap", [False, True])
    max_samples = None
    if bootstrap:
        max_samples = trial.suggest_categorical("max_samples", [0.50, 0.60, 0.75, 0.90, None])

    return {
        "n_estimators": trial.suggest_categorical(
            "n_estimators", [200, 300, 400, 500, 650, 800, 1000]
        ),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
        "max_depth": trial.suggest_categorical(
            "max_depth", [8, 10, 12, 14, 16, 18, 22, 26, 32, None]
        ),
        "min_samples_split": trial.suggest_categorical(
            "min_samples_split", [2, 4, 6, 10, 16, 24]
        ),
        "min_samples_leaf": trial.suggest_categorical(
            "min_samples_leaf", [1, 2, 3, 4, 6, 8, 12, 16]
        ),
        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2", 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, None]
        ),
        "bootstrap": bootstrap,
        "max_samples": max_samples,
        "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
        "random_state": trial.suggest_categorical("random_state", [11, 29, 48, 73, 97, 131, 173]),
    }


def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def run_search(df, feature_cols, n_trials, output_path):
    if os.path.exists(output_path):
        os.remove(output_path)

    def objective(trial):
        params = suggest_params(trial)
        started = time.time()
        score = score_params(df, feature_cols, params, PRIMARY_HOLDOUT_DAYS)
        seconds = time.time() - started
        row = {
            "trial": trial.number,
            "holdout_14": score,
            "seconds": seconds,
            "params": params,
        }
        append_jsonl(output_path, row)
        trial.set_user_attr("params", params)
        trial.set_user_attr("seconds", seconds)
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=48, multivariate=True, group=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    return study


def print_top_trials(path, top_n):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    rows = sorted(rows, key=lambda row: row["holdout_14"], reverse=True)[:top_n]
    flat_rows = []
    for row in rows:
        flat = {
            "trial": row["trial"],
            "holdout_14": row["holdout_14"],
            "seconds": row["seconds"],
        }
        flat.update(row["params"])
        flat_rows.append(flat)
    print(pd.DataFrame(flat_rows).to_string(index=False))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--print-top", type=int, default=20)
    return parser.parse_args()


def main():
    if optuna is None:
        raise RuntimeError("Optuna is not available in this local environment.")

    args = parse_args()
    df, feature_cols = build_v7_data()
    print(
        {
            "rows": len(df),
            "features": len(feature_cols),
            "primary_holdout_days": PRIMARY_HOLDOUT_DAYS,
            "trials": args.trials,
            "output": args.output,
        },
        flush=True,
    )
    run_search(df, feature_cols, args.trials, args.output)
    print("\nTop trials by 14-day holdout:")
    print_top_trials(args.output, args.print_top)


if __name__ == "__main__":
    main()
