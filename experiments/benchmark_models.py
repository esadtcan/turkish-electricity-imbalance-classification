import argparse
import os
import sys
import time
import warnings

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import StandardScaler

import classify


warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

VALIDATION_DAYS = (7, 14, 21)
WINDOW_LENGTH = 168
WINDOW_BASE_LAG = 24
RUN_DTW_EXPERIMENTS = False


def build_v7_data():
    date_to_be_classified = str(pd.Timestamp.now() + pd.DateOffset(1))[:10]
    last_datetime = pd.to_datetime(date_to_be_classified) + pd.DateOffset(days=1, hours=-1)
    imbalance_data = classify.load_data()
    weather_data = classify.load_weather_data()
    base_df = classify.build_base_table(imbalance_data, last_datetime, weather_data)
    df, train_X, train_y, feature_cols = classify.build_training_data(base_df)
    return df, train_X, train_y, feature_cols


def temporal_split_masks(df, days):
    target_mask = df["system_direction"].isin(classify.VALID_LABEL_SET)
    trainable = df[target_mask]
    cutoff = trainable["dt"].max() - pd.Timedelta(days=days)
    train_mask = target_mask & (df["dt"] < cutoff)
    valid_mask = target_mask & (df["dt"] >= cutoff)
    return train_mask, valid_mask


def make_feature_models():
    numeric_clip = FunctionTransformer(lambda X: np.clip(X, -1e6, 1e6))
    extra_trees = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                ExtraTreesClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_leaf=4,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=48,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    random_forest = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=14,
                    min_samples_leaf=4,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=48,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    hist_gradient_boosting = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    l2_regularization=0.1,
                    random_state=48,
                ),
            ),
        ]
    )
    logistic = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clip", numeric_clip),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=48,
                ),
            ),
        ]
    )
    voting = VotingClassifier(
        estimators=[
            ("extra_trees", extra_trees),
            ("random_forest", random_forest),
            ("hist_gradient_boosting", hist_gradient_boosting),
            ("logistic", logistic),
        ],
        voting="soft",
        n_jobs=-1,
    )

    models = {
        "ExtraTrees": extra_trees,
        "RandomForest": random_forest,
        "HistGradientBoosting": hist_gradient_boosting,
        "LogisticRegression": logistic,
        "VotingSoft": voting,
    }

    for n_neighbors in [1, 3, 5, 15]:
        for weights in ["uniform", "distance"]:
            models[f"KNN_k{n_neighbors}_{weights}"] = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("clip", numeric_clip),
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        KNeighborsClassifier(
                            n_neighbors=n_neighbors,
                            weights=weights,
                            metric="minkowski",
                            p=2,
                        ),
                    ),
                ]
            )
    return models


def evaluate_feature_models(df, feature_cols):
    models = make_feature_models()
    rows = []
    for name, model in models.items():
        started = time.time()
        scores = {}
        for days in VALIDATION_DAYS:
            train_mask, valid_mask = temporal_split_masks(df, days)
            X_train = classify.clean_feature_frame(df.loc[train_mask, feature_cols])
            y_train = df.loc[train_mask, "system_direction"]
            X_valid = classify.clean_feature_frame(df.loc[valid_mask, feature_cols])
            y_valid = df.loc[valid_mask, "system_direction"]
            model.fit(X_train, y_train)
            scores[days] = accuracy_score(y_valid, model.predict(X_valid))
        rows.append(
            {
                "model": name,
                "holdout_7": scores.get(7, np.nan),
                "holdout_14": scores.get(14, np.nan),
                "holdout_21": scores.get(21, np.nan),
                "seconds": time.time() - started,
            }
        )
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def z_normalize_windows(windows):
    normalized = np.full_like(windows, np.nan, dtype=float)
    complete = np.isfinite(windows).all(axis=1)
    if not complete.any():
        return normalized
    complete_windows = windows[complete]
    means = complete_windows.mean(axis=1, keepdims=True)
    stds = complete_windows.std(axis=1, keepdims=True)
    stds = np.where(stds == 0, 1.0, stds)
    normalized[complete] = (complete_windows - means) / stds
    return normalized


def build_raw_windows(df):
    net = pd.to_numeric(df["net"], errors="coerce").to_numpy(dtype=float)
    windows = np.full((len(df), WINDOW_LENGTH), np.nan, dtype=float)
    for row_idx in range(len(df)):
        end = row_idx - WINDOW_BASE_LAG + 1
        start = end - WINDOW_LENGTH
        if start >= 0 and end <= len(net):
            values = net[start:end]
            if np.isfinite(values).all():
                windows[row_idx] = values
    return z_normalize_windows(windows)


def predict_euclidean_1nn(train_X, train_y, valid_X, train_chunk=1024, valid_chunk=32):
    predictions = []
    train_y = np.asarray(train_y)
    for v_start in range(0, len(valid_X), valid_chunk):
        v_batch = valid_X[v_start : v_start + valid_chunk]
        best_dist = np.full(len(v_batch), np.inf)
        best_idx = np.full(len(v_batch), -1, dtype=int)
        for t_start in range(0, len(train_X), train_chunk):
            t_batch = train_X[t_start : t_start + train_chunk]
            diff = v_batch[:, None, :] - t_batch[None, :, :]
            dist = np.sum(diff * diff, axis=2)
            local_idx = np.argmin(dist, axis=1)
            local_dist = dist[np.arange(len(v_batch)), local_idx]
            update = local_dist < best_dist
            best_dist[update] = local_dist[update]
            best_idx[update] = t_start + local_idx[update]
        predictions.extend(train_y[best_idx].tolist())
    return np.asarray(predictions)


def evaluate_raw_euclidean_1nn(df):
    windows = build_raw_windows(df)
    rows = []
    started = time.time()
    for days in VALIDATION_DAYS:
        train_mask, valid_mask = temporal_split_masks(df, days)
        complete = np.isfinite(windows).all(axis=1)
        train_idx = np.where(train_mask.to_numpy() & complete)[0]
        valid_idx = np.where(valid_mask.to_numpy() & complete)[0]
        y_train = df.iloc[train_idx]["system_direction"].to_numpy()
        y_valid = df.iloc[valid_idx]["system_direction"].to_numpy()
        pred = predict_euclidean_1nn(windows[train_idx], y_train, windows[valid_idx])
        rows.append(
            {
                "model": "RawWindow_Euclidean_1NN",
                "holdout_days": days,
                "accuracy": accuracy_score(y_valid, pred),
            }
        )
    print({"model": "RawWindow_Euclidean_1NN", "seconds": time.time() - started, "rows": rows}, flush=True)
    return rows


def dtw_distance(query, candidate, band, best_so_far=np.inf):
    n = len(query)
    inf = np.inf
    prev = np.full(n + 1, inf)
    curr = np.full(n + 1, inf)
    prev[0] = 0.0
    for i in range(1, n + 1):
        curr.fill(inf)
        j_start = max(1, i - band)
        j_end = min(n, i + band)
        row_best = inf
        qi = query[i - 1]
        for j in range(j_start, j_end + 1):
            cost = (qi - candidate[j - 1]) ** 2
            curr[j] = cost + min(prev[j], curr[j - 1], prev[j - 1])
            if curr[j] < row_best:
                row_best = curr[j]
        if row_best > best_so_far:
            return inf
        prev, curr = curr, prev
    return prev[n]


def predict_dtw_1nn(train_X, train_y, valid_X, band, max_candidates=24 * 60):
    predictions = []
    train_y = np.asarray(train_y)
    for query in valid_X:
        best_dist = np.inf
        best_label = train_y[-1]
        start = max(0, len(train_X) - max_candidates)
        for idx in range(start, len(train_X)):
            dist = dtw_distance(query, train_X[idx], band=band, best_so_far=best_dist)
            if dist < best_dist:
                best_dist = dist
                best_label = train_y[idx]
        predictions.append(best_label)
    return np.asarray(predictions)


def evaluate_raw_dtw_1nn(df):
    windows = build_raw_windows(df)
    rows = []
    for band in [6, 12, 24]:
        started = time.time()
        for days in VALIDATION_DAYS:
            train_mask, valid_mask = temporal_split_masks(df, days)
            complete = np.isfinite(windows).all(axis=1)
            train_idx = np.where(train_mask.to_numpy() & complete)[0]
            valid_idx = np.where(valid_mask.to_numpy() & complete)[0]
            y_train = df.iloc[train_idx]["system_direction"].to_numpy()
            y_valid = df.iloc[valid_idx]["system_direction"].to_numpy()
            pred = predict_dtw_1nn(windows[train_idx], y_train, windows[valid_idx], band=band)
            rows.append(
                {
                    "model": f"RawWindow_DTW_1NN_band{band}",
                    "holdout_days": days,
                    "accuracy": accuracy_score(y_valid, pred),
                }
            )
        print({"model": f"RawWindow_DTW_1NN_band{band}", "seconds": time.time() - started}, flush=True)
    return rows


def pivot_raw_rows(rows):
    records = {}
    for row in rows:
        model = row["model"]
        records.setdefault(model, {"model": model})
        records[model][f"holdout_{row['holdout_days']}"] = row["accuracy"]
    return pd.DataFrame(records.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtw", action="store_true", help="Run slow raw-window DTW experiments")
    args = parser.parse_args()

    df, _, _, feature_cols = build_v7_data()
    print({"rows": len(df), "features": len(feature_cols)}, flush=True)

    feature_results = evaluate_feature_models(df, feature_cols)
    raw_rows = evaluate_raw_euclidean_1nn(df)
    if args.dtw or RUN_DTW_EXPERIMENTS:
        raw_rows.extend(evaluate_raw_dtw_1nn(df))

    raw_results = pivot_raw_rows(raw_rows)
    results = pd.concat([feature_results, raw_results], ignore_index=True, sort=False)
    print("\nModel benchmark results:")
    print(results.sort_values(["holdout_14", "holdout_21", "holdout_7"], ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
