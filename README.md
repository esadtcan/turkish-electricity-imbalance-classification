# IE48B Spring 2026 Project

System imbalance classification for Turkish electricity markets.

The submission file is `classify.py`. It trains a multiclass classifier and prints a Python list with exactly 24 labels for the next day.

Valid labels:

- `Positive`
- `Negative`
- `Neutral`

## Current Approach

The current submission is V7.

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

## Validation

Local validation is available in `classify.py` through `RUN_LOCAL_VALIDATION`, but it is disabled by default for submission runtime. The first V1 temporal holdout check used the last 14 days as validation and achieved `0.6884272997032641` accuracy on the available data snapshot.

V2 temporal validation on the same data snapshot:

- last 7 days: `0.6390532544378699`
- last 14 days: `0.7181008902077152`
- last 21 days: `0.6712871287128713`

The main comparison point is the 14-day holdout, where V2 improved from `0.6884272997032641` to `0.7181008902077152`.

V3 temporal validation with live Open-Meteo weather features:

- last 7 days: `0.6863905325443787`
- last 14 days: `0.712166172106825`
- last 21 days: `0.6673267326732674`

The 7-day score improved with weather, while the 14-day holdout was slightly lower than V2. Weather loading remains optional in the submitted code; if the API or helper dependencies fail, the model falls back to the V2 feature set.

V4 temporal validation with weather and domain lag/rolling features:

- last 7 days: `0.6923076923076923`
- last 14 days: `0.7359050445103857`
- last 21 days: `0.7049504950495049`

V4 improved the 14-day holdout from V2's `0.7181008902077152` and V3's `0.712166172106825` to `0.7359050445103857`.

V5 temporal validation:

- last 7 days: `0.6923076923076923`
- last 14 days: `0.7359050445103857`
- last 21 days: `0.7069306930693069`

V5 kept the 14-day holdout equal to V4 and slightly improved the 21-day holdout.

V6 temporal validation:

- last 7 days: `0.7159763313609467`
- last 14 days: `0.7477744807121661`
- last 21 days: `0.697029702970297`

V6 improved the 7-day and 14-day holdouts, but the 21-day holdout was slightly lower than V5.

V7 temporal validation:

- last 7 days: `0.7337278106508875`
- last 14 days: `0.7477744807121661`
- last 21 days: `0.7089108910891089`

V7 kept the 14-day holdout equal to V6 while improving the 7-day and 21-day holdouts.

## Files

- `classify.py`: final V7 submission script
- `classify_helper.py`: instructor-provided helper file
- `classify_seasonal_naive.py`: instructor example
- `classify_differenced_lag.py`: instructor example
- `classify_weather_regression.py`: instructor example
- `IE48B_Spring26_Project.pdf`: project description
- `IE48B_Spring26_CodeSubmissionSystem.pdf`: code submission instructions
