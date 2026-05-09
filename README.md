# IE48B Spring 2026 Project

System imbalance classification for Turkish electricity markets.

The submission file is `classify.py`. It trains a multiclass classifier and prints a Python list with exactly 24 labels for the next day.

Valid labels:

- `Positive`
- `Negative`
- `Neutral`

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

## Validation

Local validation is available in `classify.py` through `RUN_LOCAL_VALIDATION`, but it is disabled by default for submission runtime. The first V1 temporal holdout check used the last 14 days as validation and achieved `0.6884272997032641` accuracy on the available data snapshot.

## Files

- `classify.py`: final V1 submission script
- `classify_helper.py`: instructor-provided helper file
- `classify_seasonal_naive.py`: instructor example
- `classify_differenced_lag.py`: instructor example
- `classify_weather_regression.py`: instructor example
- `IE48B_Spring26_Project.pdf`: project description
- `IE48B_Spring26_CodeSubmissionSystem.pdf`: code submission instructions
