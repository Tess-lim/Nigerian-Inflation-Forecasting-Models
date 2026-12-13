# Small-Sample Forecasting of Nigerian Inflation

**A Comparative Analysis of Classical Time Series and Machine Learning Models under Different Training-Window Lengths**

Final-year project, Department of Statistics, University of Ibadan — successfully defended, November 2026.
Author: Teslim Makinde

## The question

Forecasting inflation matters for monetary policy and economic planning in Nigeria, but analysts often have only short or structurally unstable data. This project asks whether machine-learning models actually beat classical time-series models in that setting — and how the answer changes as the training window grows.

**Headline finding: the relevance of the training data mattered more than its length.** Longer windows made the classical models significantly *worse*, because older data led their automatic selection procedures to choose mean-reverting or non-trending models that lagged behind rising inflation. The machine-learning models were robust to window length, and regularised tree-based models forecast well even with small samples.

![Out-of-sample MSE by training-window size](outputs/figures/mse_by_training_window.svg)

## Design

| Element | Specification |
|---|---|
| Target | Monthly year-on-year inflation rate, Nigeria (%) |
| Data | Central Bank of Nigeria, Annual Statistical Bulletin (financial statistics section); January 2000 – November 2024, 299 monthly observations, no missing values or duplicated dates |
| Evaluation period | January 2020 – November 2024 — the same 59 target months for every model and window |
| Forecast horizon | One month ahead (h = 1) |
| Training windows | Fixed-length rolling windows of 60, 120, 180, and 240 months |
| Model fits | 6 methods × 4 windows × 59 origins = 1,416 |
| Accuracy measures | Mean squared error (MSE, primary), empirical mean forecast error, variance of forecast errors, MSE relative to the naive benchmark |
| Comparison test | Diebold–Mariano test with Harvey–Leybourne–Newbold correction (Newey–West variant also reported) |

At each forecast origin, every model was estimated using only the observations in its training window — including ARIMA/ETS order selection and MLP scaling — so no information from the evaluation period leaked into estimation.

## Models

- **Naive benchmark** — next month equals the latest observed value.
- **ARIMA** — non-seasonal; order re-selected in every window with `forecast::auto.arima` (differencing by KPSS, p/q ≤ 5 by AICc, exact likelihood).
- **ETS** — additive-only candidates ETS(A,N,N), ETS(A,A,N), ETS(A,Ad,N), selected by AICc in every window (`forecast::ets`).
- **Random Forest** — 500 trees, 4 candidate predictors per split, minimum node size 5 (`randomForest`).
- **XGBoost** — deliberately conservative for small samples: depth 2, learning rate 0.03, 300 rounds, row/column subsampling 0.8, λ = 1 (`xgboost`).
- **MLP** — 12–5–1 network, logistic hidden units, weight decay 0.01, training-window standardisation, forecasts averaged over 10 random starts (`nnet`).

The three machine-learning models were specified, before out-of-sample results were examined, to forecast the **monthly change** in inflation from its **12 lagged changes**, rather than forecasting the level. Twelve lags capture the year-on-year base effect visible in the pre-evaluation PACF, and forecasting changes avoids the tree models' inability to predict levels outside their training range — a real issue here, since inflation exceeded the preceding 60-month maximum in 25 of the 59 evaluation months. Machine-learning hyperparameters were fixed in advance, not tuned on the evaluation data.

Note the inherent asymmetry: lag construction leaves the machine-learning models n − 13 training rows (47 rows in the 60-month window), while ARIMA/ETS use all n observations.

## Results

Out-of-sample MSE (percentage points squared), January 2020 – November 2024:

| Model | 60 months | 120 months | 180 months | 240 months |
|---|---:|---:|---:|---:|
| Naive | 0.4862 | 0.4862 | 0.4862 | 0.4862 |
| ARIMA | **0.1920** | 0.2354 | 0.3569 | 0.4766 |
| ETS | 0.2124 | 0.2468 | 0.3635 | 0.4474 |
| Random Forest | 0.2335 | 0.1987 | **0.2109** | **0.2120** |
| XGBoost | 0.2209 | **0.1786** | 0.2300 | 0.2606 |
| MLP | 0.2902 | 0.3206 | 0.2305 | 0.2408 |

Bold = lowest MSE at that window length. The lowest MSE overall was XGBoost with a 120-month window (0.1786), a 63% reduction on the naive benchmark. No best model was significantly more accurate than the second-best at any window (all Diebold–Mariano p > .17), so rankings are best read as "lowest MSE" rather than clear superiority.

### Key findings

1. **Every model beat the naive forecast at every window length**, reducing its MSE by 34–63% at 60- and 120-month windows. The machine-learning models remained significantly better than naive at all four windows; ARIMA and ETS lost that advantage at 240 months, where they were statistically indistinguishable from simply repeating last month's value.
2. **More data hurt the classical models.** ARIMA's MSE rose from 0.192 (60 months) to 0.477 (240 months) and ETS's from 0.212 to 0.447 — increases of over 100%, and statistically significant. Including older-regime data changed which models the automatic procedures selected, favouring mean-reverting or non-trending forms.
3. **Machine-learning models were robust to window length.** Random Forest varied only between 0.199 and 0.234 and was the most stable model overall; XGBoost ranged 0.179–0.261. The MLP, the most flexible model, was least accurate at short windows — consistent with flexible models being less stable when data are scarce.
4. **All models under-predicted on average** during the rising-inflation evaluation period. For the classical models, under-prediction and error variance both grew with window length: squared mean error rose to 42.5% of ARIMA's MSE at 240 months, while staying below 10% for Random Forest at every window.
5. **The machine-learning advantage at long windows was driven mainly by classical deterioration**, not machine-learning improvement: the best-ML/best-classical MSE ratio fell from 1.15 at 60 months to 0.47 at 240 months, with machine-learning models significantly more accurate at 180 and 240 months.

### Implications

- Choose training windows by out-of-sample performance, not by length alone — over 2020–2024, 60–120 months worked best for ARIMA/ETS, and the choice should be reviewed as new data arrive.
- Inspect and report the specifications automatic selection procedures choose; their choices can change sharply with the training sample.
- Include regularised tree-based models, specified to forecast changes, in the inflation-forecasting toolkit alongside classical models.
- Always report a naive benchmark and formal comparison tests; MSE rankings alone can reflect chance.

## Limitations

- A single univariate series and one 59-month evaluation period dominated by rising inflation; rankings may not hold in stable or falling-inflation periods, and the final 23 months carry disproportionate weight in the MSE.
- Training-window length is not a pure measure of sample size: longer windows also include earlier regimes with different levels and much higher volatility.
- The 59 forecast errors are consecutive and serially correlated, so the independent evidence is effectively smaller than 59; ninety Diebold–Mariano tests were run, so conclusions rest on consistent patterns rather than individual tests.
- Machine-learning hyperparameters were fixed in advance rather than tuned; different settings could change performance.
- Mean forecast error and error variance are empirical summaries of realised errors, not estimates of theoretical bias and variance.
- The CBN series spans several CPI base periods and possible compilation changes, with no adjustment made; this may affect comparability across the sample.

## Repository contents

```
├── README.md
├── data/
│   └── nigeria_yoy_inflation_2000_2024.csv  # Date, YoY_Inflation (%); 299 monthly rows
├── R/
│   ├── 00_setup.R                    # packages, settings, data loading and checks
│   ├── 01_preliminary_analysis.R     # audit, descriptives, stationarity, breaks
│   ├── 02_forecasting_experiment.R   # rolling-window experiment (1,416 fits)
│   └── 03_evaluation.R               # MSE, mean error, Diebold–Mariano tests, figures
├── outputs/
│   ├── figures/   # MSE by training window; inflation series
│   └── tables/    # headline results tables (CSV)
└── report/
    └── abstract.md  # project abstract
```

## Reproducing the results

Run the scripts in order from the repository root in R / RStudio:

```r
source("R/01_preliminary_analysis.R")
source("R/02_forecasting_experiment.R")
source("R/03_evaluation.R")
```

`R/00_setup.R` installs any missing packages and holds every study setting (window sizes, evaluation period, hyperparameters, master seed 2026). The experiment script includes integrity checks that every model-window combination forecasts the same 59 target dates and that training always ends the month before the target. Outputs are written to `outputs/figures/` and `outputs/tables/`.

Analysis was carried out in R (RStudio), principally with the `forecast`, `urca`, `tseries`, `strucchange`, `randomForest`, `xgboost`, and `nnet` packages, plus `dplyr`, `tidyr`, `readr`, and `ggplot2`.

## Skills demonstrated

Time-series modelling · machine learning in R · rolling-window out-of-sample experimental design · leakage-safe model selection · forecast evaluation and Diebold–Mariano testing · structural-break and stationarity diagnostics · economic data analysis · transparent reporting of limitations
