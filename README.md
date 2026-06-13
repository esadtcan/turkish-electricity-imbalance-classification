# Turkish Electricity Market System Imbalance Classification

System imbalance classification for Turkish electricity markets.

This public repository is a portfolio copy of the IE48B Spring 2026 project. It preserves the project development history while excluding instructor-provided helper files and course documents.

The submission file is `classify.py`. It trains a multiclass classifier and prints a Python list with exactly 24 labels for the next day.

Valid labels:

- `Positive`
- `Negative`
- `Neutral`

## Current Approach

The current submission is V7, which combines calendar, lag, rolling, weather, regulation-volume, representation, interval, ACF, distribution, and Haar-like features. The model is trained inside `classify.py` and produces the required 24-label prediction list for the next day.

`ExtraTreesClassifier` was selected because it handles nonlinear interactions, works naturally with mixed feature scales, is relatively robust to redundant engineered features, and remains efficient under the submission runtime limit. The final configuration uses 200 trees, entropy splits, maximum depth 26, 70% feature sampling, bootstrap sampling, and balanced class weights when enough class samples are available.

## How to Run

From the repository root, run:

```bash
python classify.py
```

The final printed line should be a Python list of exactly 24 labels, for example:

```python
['Positive', 'Positive', 'Neutral', '...', 'Negative']
```

## Submission Compatibility

The submitted code is compatible with the project submission rules:

- uses root-level `classify.py`
- prints exactly 24 labels
- uses valid labels exactly as `Positive`, `Negative`, and `Neutral`
- trains and predicts inside the script
- avoids heavy backtesting by default
- keeps local validation disabled by default for runtime
- uses only libraries allowed by the project submission system

The submitted code uses only libraries allowed by the project submission system. No external libraries such as LightGBM, XGBoost, sktime, tsfresh, or PyWavelets are required. It also does not require MiniROCKET or ROCKET libraries.

## V1 Approach

V1 is a simple and robust tabular model. It avoids heavy backtesting and external model dependencies so that the submitted code stays within the runtime and memory limits.

Model:

- `ExtraTreesClassifier`
- median imputation for missing feature values
- seasonal fallback if data loading or prediction fails

Target definition:

- `Positive` if `net >= 50`
- `Negative` if `net <= -50`
- `Neutral` otherwise

## V1 Features

Calendar features:

- hour
- day of week
- weekend flag
- month
- day of year
- hour sine and cosine
- day-of-year sine and cosine

Lag features:

- `net_lag_24`
- `net_lag_48`
- `net_lag_72`
- `net_lag_168`
- `class_lag_24`
- `class_lag_168`

Rolling features:

- rolling mean, standard deviation, minimum, maximum, and median over 24, 48, and 168 hours
- positive, negative, and neutral class ratios over 24 and 168 hours
- simple lag-difference features against the weekly lag

## V2 Additions

V2 keeps the same robust `ExtraTreesClassifier` setup and expands the time-domain feature set without adding external data dependencies.

Additional lag features:

- `net_lag_336`
- `class_lag_336`
- `net_diff_168_336`

Additional rolling features:

- 25th and 75th percentiles over 24, 48, and 168 hours
- rolling range and interquartile range over 24, 48, and 168 hours
- rolling slope over 24, 48, and 168 hours

Same-hour historical features:

- same-hour mean, standard deviation, minimum, maximum, and median over the last 7 days
- same-hour mean and standard deviation over the last 14 days
- same-hour positive, negative, and neutral class ratios over 7 and 14 days
- differences between recent same-hour lags and same-hour averages

## V3 Additions

V3 adds optional weather features through the instructor-provided Open-Meteo helper functions. Weather is used when the helper dependencies and API calls are available. If weather loading fails, the code continues with the V2 feature set and still prints a valid 24-label prediction list.

Although weather features alone did not improve the 14-day holdout compared with V2, they improved the 7-day holdout and may provide useful information under changing demand conditions. Weather loading remains optional, and the code falls back safely if weather retrieval fails.

Weather locations:

- Istanbul
- Ankara
- Izmir

Weather variables:

- temperature
- wind speed
- cloud cover
- shortwave radiation
- precipitation

Derived weather features:

- per-variable mean, minimum, and maximum across locations
- heating degree from mean temperature
- cooling degree from mean temperature

## V4 Additions

V4 adds domain features from the imbalance sheet itself. The instructor helper does not provide direct demand, renewable generation forecast, PTF/MCP, or SMP loaders, so V4 avoids fragile extra EPIAS API calls. Instead, it uses the regulation-volume components already available in `get_imbalance_data()`.

This choice prioritizes submission reliability: the submitted code avoids extra API calls that could fail during the daily grading run.

Important leakage rule:

- raw same-hour regulation values are not used as model features
- only lagged and rolling versions are used

Domain source columns:

- up-regulation coded volumes
- down-regulation coded volumes
- up-regulation delivered volume
- down-regulation delivered volume

Domain features:

- 24, 48, and 168 hour lags of available regulation columns
- lagged total delivered regulation volume
- lagged delivered regulation balance ratio
- rolling delivered regulation total mean, standard deviation, and maximum over 24 and 168 hours
- rolling delivered regulation balance-ratio mean and standard deviation over 24 and 168 hours
- lagged coded instruction total and balance-ratio features

## V5 Additions

V5 adds classical time-series representation features using only `numpy` and `pandas`. These features summarize recent net-imbalance windows without using future information.

PAA features:

- 4 segment means from the recent 24-hour history window
- 7 daily segment means from the recent 168-hour history window

SAX-like features:

- standardized recent-window symbol ratios over 24 and 168 hours
- four bins: very low, low, high, very high

Spectral features:

- normalized low-order DFT magnitudes
- total spectral power
- dominant spectral concentration
- low-frequency power share
- 24-hour cycle power share
- spectral entropy

Spectral density versus spectral concentration:

- spectral density describes how signal power is distributed across frequencies
- spectral concentration is a compact summary of how much of that power is concentrated in selected or dominant frequencies
- V5 uses concentration/power summaries, not a full spectral density estimate

## V6 Additions

V6 adds manually implemented TSBF-like interval features. These split recent history into intervals and summarize each interval without using future information.

168-hour interval features:

- seven 24-hour intervals from the recent weekly history
- interval mean, standard deviation, minimum, maximum, and slope
- interval Positive, Negative, and Neutral class ratios

24-hour interval features:

- four 6-hour blocks from the recent daily history
- interval mean, standard deviation, minimum, maximum, and slope

## V7 Additions

V7 adds additional features inspired by the time-domain, similarity, and representation lecture slides.

ACF features:

- rolling autocorrelation over 48 and 168 hour windows
- lags 1, 2, 6, 12, and 24

Distribution and change features:

- rolling skewness and kurtosis
- median absolute deviation
- mean absolute change
- zero crossing count
- threshold crossing counts around `+50` and `-50`

Manual Haar/DWT-like features:

- 168-hour history window
- Haar-style coarse-to-fine mean differences
- levels 1, 2, and 3

These are not full DWT coefficients from an external wavelet library. They are manually implemented Haar-style local contrast features using only `numpy`, which keeps the submission compatible with the allowed library list.

## Validation

Local validation is available in `classify.py` through `RUN_LOCAL_VALIDATION`, but it is disabled by default for submission runtime.

| Version | 7-day holdout | 14-day holdout | 21-day holdout |
|---|---:|---:|---:|
| V1 | - | 0.6884 | - |
| V2 | 0.6391 | 0.7181 | 0.6713 |
| V3 | 0.6864 | 0.7122 | 0.6673 |
| V4 | 0.6923 | 0.7359 | 0.7050 |
| V5 | 0.6923 | 0.7359 | 0.7069 |
| V6 | 0.7160 | 0.7478 | 0.6970 |
| V7 | 0.7219 | 0.7804 | 0.7050 |

The 14-day holdout was used as the main comparison point. The selected V7 setting improves the 14-day holdout substantially while keeping the 7-day and 21-day holdouts close to the earlier tuned ExtraTrees result.

V7 was selected as the current submission because it achieved the strongest 14-day validation performance among the submission-compatible feature/model versions tested, improved the 30-day holdout compared with the previous tuned setting, and remained compatible with the submission system's runtime and library constraints.

## ExtraTrees Parameter Tuning

ExtraTrees parameters are evaluated locally in `experiments/tune_extra_trees.py` and `experiments/optuna_extra_trees_search.py`. The selected setting is `n_estimators=200`, `criterion="entropy"`, `max_depth=26`, `min_samples_split=24`, `min_samples_leaf=1`, `max_features=0.70`, `bootstrap=True`, `max_samples=0.50`, `class_weight="balanced"`, and `random_state=11`.

## Parameter Optimization

The final Optuna search optimized the 14-day holdout first, then the best candidates were checked on 7, 21, and 30 day holdouts.

| Model / candidate | 7-day holdout | 14-day holdout | 21-day holdout | 30-day holdout |
|---|---:|---:|---:|---:|
| Previous tuned ExtraTrees | 0.7278 | 0.7507 | 0.7109 | 0.6186 |
| Trial 370 family | 0.7219 | 0.7804 | 0.7050 | 0.6269 |
| Trial 95 | 0.7101 | 0.7715 | 0.7149 | 0.6227 |
| Trial 240 family | 0.6923 | 0.7715 | 0.6970 | 0.6366 |

Trial 370 was selected because it produced the strongest 14-day holdout and improved the 30-day holdout compared with the previous tuned model, while the 7-day and 21-day reductions were relatively small.

## Hourly Error Analysis

Hourly validation diagnostics are available in `experiments/hourly_error_analysis.py`. After selecting the optimized ExtraTrees parameters, the weakest hours are concentrated around the day boundary and evening transition periods.

| Hour | 7-day holdout | 14-day holdout | 21-day holdout | Note |
|---:|---:|---:|---:|---|
| 0 | 0.7143 | 0.5714 | 0.4286 | weak on longer holdouts |
| 1 | 0.8571 | 0.7143 | 0.5714 | night-start transition |
| 2 | 0.7143 | 0.6429 | 0.5714 | night-start transition |
| 19 | 0.5714 | 0.6429 | 0.5238 | evening transition |
| 20 | 0.4286 | 0.7143 | 0.7619 | weak in the 7-day window |
| 22 | 0.7143 | 0.7143 | 0.5714 | late evening transition |
| 23 | 0.6250 | 0.6000 | 0.5000 | day-end transition |

The strongest hours are generally morning and midday periods, especially hours 7, 9, 11, 13, and 15. Most errors are Positive/Negative confusions; Neutral is rarely predicted because it is rare in the recent validation data.

## Alternative Model Experiments

Alternative models are evaluated in `experiments/benchmark_models.py` so that the successful `classify.py` submission path remains unchanged. These experiments use the same V7 engineered feature matrix and the same 7, 14, and 21 day temporal holdouts.

| Model | 7-day holdout | 14-day holdout | 21-day holdout |
|---|---:|---:|---:|
| ExtraTrees | 0.7219 | 0.7804 | 0.7050 |
| Soft voting | 0.7101 | 0.7270 | 0.7030 |
| RandomForest | 0.6805 | 0.7122 | 0.6495 |
| LogisticRegression | 0.6746 | 0.7062 | 0.6277 |
| HistGradientBoosting | 0.6391 | 0.6588 | 0.5802 |
| Best engineered-feature KNN | 0.6450 | 0.6617 | 0.5921 |
| Raw-window Euclidean 1-NN | 0.4083 | 0.4807 | 0.4713 |

ExtraTrees remained the best and most robust model across the validation windows, so the default submission model was not changed. KNN and raw-window Euclidean 1-NN were substantially weaker than the engineered-feature tree model. Constrained DTW 1-NN is implemented as an optional course-context experiment in `experiments/benchmark_models.py`, but it is disabled by default because it is computationally expensive and should not be part of the daily submission path.

## Experiments Not Selected

Several local experiments were tested without changing the submitted `classify.py` path.

| Experiment | Outcome |
|---|---|
| Multi-seed ExtraTrees averaging | Probability averaging across 3, 5, and 7 seeds did not improve the validation windows consistently. Some individual seeds improved one holdout but degraded another. |
| SMTS-like codebook features | A 64-symbol codebook improved the 14-day and 21-day holdouts, but it reduced the 7-day holdout substantially, so it was not added to the submission model. |
| Feature block ablation | Removing weather or SAX improved the 14-day holdout but hurt other windows. Removing domain features improved the 21-day holdout but reduced the 14-day score. |
| Importance-based top-N feature selection | Selecting the top 50 to 220 ExtraTrees-importance features performed worse than keeping all engineered features. |

These results support keeping the full V7 feature set with the tuned single ExtraTrees model as the current submission.

## Files

- `classify.py`: final V7 classification script
- `experiments/`: local validation, benchmarking, tuning, ablation, and diagnostic scripts
- `report/IE48B_Spring26_Report.pdf`: final project report
- `report/IE48B_Spring26_Report.tex`: LaTeX report source
- `report/IE48B_Spring26_Report.docx`: Word version generated from the LaTeX source

Instructor-provided helper files and course documents are intentionally not included in this public copy.
