# 01_preliminary_analysis.R
# Data audit, descriptive statistics, plots, stationarity tests (ADF, KPSS),
# seasonality checks and exploratory structural-break analysis.

source(file.path("R", "00_setup.R"))

dat <- load_inflation_data()
y   <- dat$YoY_Inflation

# Sub-samples. Design decisions (lags, seasonality, ETS/ARIMA choices) should rely on
# PRE-2020 information only, because 2020-2024 is the test period.
pre  <- dplyr::filter(dat, Date <  EVAL_START)
eval_df <- dplyr::filter(dat, Date >= EVAL_START, Date <= EVAL_END)

# ---- 1. Data audit 
audit <- tibble::tibble(
  item  = c("Observations", "First month", "Last month", "Missing values",
            "Duplicate dates", "Consecutive monthly dates",
            "Pre-2020 observations", "Evaluation observations",
            "Negative YoY values", "Months with negative YoY"),
  value = c(nrow(dat), format(min(dat$Date)), format(max(dat$Date)),
            sum(is.na(y)), sum(duplicated(dat$Date)), "Yes (checked on load)",
            nrow(pre), nrow(eval_df), sum(y < 0),
            paste(format(dat$Date[y < 0], "%b %Y"), collapse = ", "))
)
print(audit, n = Inf)
save_table(audit, "01_data_audit.csv")

if (nrow(eval_df) != N_EVAL) warning("Evaluation period has ", nrow(eval_df),
                                  " months, expected ", N_EVAL, ".")

# ---- 2. Descriptive statistics 
describe <- function(x, label) {
  tibble::tibble(
    sample = label, n = length(x),
    mean = mean(x), sd = sd(x), min = min(x),
    q1 = unname(quantile(x, 0.25)), median = median(x),
    q3 = unname(quantile(x, 0.75)), max = max(x),
    skewness = skewness_s(x), excess_kurtosis = kurtosis_x(x)
  )
}
desc <- dplyr::bind_rows(
  describe(y,                   "Full sample (Jan 2000 - Nov 2024)"),
  describe(pre$YoY_Inflation,   "Pre-evaluation period (Jan 2000 - Dec 2019)"),
  describe(eval_df$YoY_Inflation, "Evaluation period (Jan 2020 - Nov 2024)")
)
desc_print <- desc
num_cols <- vapply(desc, is.numeric, logical(1))
desc_print[num_cols] <- lapply(desc[num_cols], round, 4)
print(desc_print, width = Inf)
save_table(desc_print, "02_descriptive_statistics.csv")

jb <- tseries::jarque.bera.test(y)
cat("\nJarque-Bera normality test (full sample): X-squared =",
    round(jb$statistic, 3), ", p-value =", format.pval(jb$p.value, digits = 4), "\n")

# ---- 3. Plots
p_time <- ggplot(dat, aes(Date, YoY_Inflation)) +
  annotate("rect", xmin = EVAL_START, xmax = EVAL_END,
           ymin = -Inf, ymax = Inf, alpha = 0.12) +
  geom_line(linewidth = 0.5) +
  geom_hline(yintercept = 0, linetype = "dotted") +
  labs(title = "Nigerian year-on-year inflation, Jan 2000 - Nov 2024",
       subtitle = "Shaded area: out-of-sample evaluation period (Jan 2020 - Nov 2024)",
       x = NULL, y = "YoY inflation (%)")
print(p_time); save_plot(p_time, "01_time_plot.png")

dat_diff <- tibble::tibble(Date = dat$Date[-1], dY = diff(y))
p_diff <- ggplot(dat_diff, aes(Date, dY)) +
  geom_line(linewidth = 0.4) + geom_hline(yintercept = 0, linetype = "dotted") +
  labs(title = "First difference of YoY inflation",
       x = NULL, y = "Change (percentage points)")
print(p_diff); save_plot(p_diff, "02_first_difference_plot.png")

p_hist <- ggplot(dat, aes(YoY_Inflation)) +
  geom_histogram(aes(y = after_stat(density)), bins = 30, alpha = 0.6) +
  geom_density(linewidth = 0.6) +
  labs(title = "Distribution of YoY inflation, Jan 2000 - Nov 2024",
       x = "YoY inflation (%)", y = "Density")
print(p_hist); save_plot(p_hist, "03_histogram.png")

y_ts    <- ts(y, start = c(2000, 1), frequency = 12)
pre_ts  <- ts(pre$YoY_Inflation, start = c(2000, 1), frequency = 12)

acf_plots <- list(
  "04_acf_level.png"       = forecast::ggAcf(y_ts, lag.max = 36) +
                               ggtitle("ACF: YoY inflation (level), full sample"),
  "05_pacf_level.png"      = forecast::ggPacf(y_ts, lag.max = 36) +
                               ggtitle("PACF: YoY inflation (level), full sample"),
  "06_acf_difference.png"  = forecast::ggAcf(diff(y_ts), lag.max = 36) +
                               ggtitle("ACF: first difference, full sample"),
  "07_pacf_difference.png" = forecast::ggPacf(diff(y_ts), lag.max = 36) +
                               ggtitle("PACF: first difference, full sample"),
  "08_pacf_difference_pre2020.png" = forecast::ggPacf(diff(pre_ts), lag.max = 36) +
                               ggtitle("PACF: first difference, pre-2020 only (for lag choice)")
)
for (f in names(acf_plots)) { print(acf_plots[[f]]); save_plot(acf_plots[[f]], f) }

p_season <- forecast::ggsubseriesplot(diff(pre_ts)) +
  labs(title = "Month-by-month pattern in the first difference (pre-2020)",
       y = "Change (percentage points)")
print(p_season); save_plot(p_season, "09_seasonal_subseries_pre2020.png")

# ---- 4. Seasonality checks (pre-2020 data only) 
acf_d_pre <- acf(diff(pre$YoY_Inflation), lag.max = 24, plot = FALSE)
season_tbl <- tibble::tibble(
  check = c("nsdiffs() suggested seasonal differences (pre-2020 level)",
            "ACF of first difference at lag 12 (pre-2020)",
            "Approx. 95% band for an ACF value (+/-)"),
  value = c(forecast::nsdiffs(pre_ts),
            round(acf_d_pre$acf[13], 4),   
            round(1.96 / sqrt(length(diff(pre$YoY_Inflation))), 4))
)
print(season_tbl)
save_table(season_tbl, "03_seasonality_checks.csv")

# ---- 5. Stationarity tests 
# ADF  (urca::ur.df): H0 = unit root.      Reject if statistic < 5% critical value.
# KPSS (urca::ur.kpss): H0 = stationarity. Reject if statistic > 5% critical value.
# Max ADF lag (Schwert rule): floor(12 * (T/100)^(1/4)); lag chosen by AIC.

schwert_lags <- function(n) floor(12 * (n / 100)^(1 / 4))

run_adf <- function(x, type, label) {
  adf_obj <- urca::ur.df(x, type = type, lags = schwert_lags(length(x)), selectlags = "AIC")
  stat_name <- if (type == "drift") "tau2" else "tau3"
  stat  <- adf_obj@teststat[1, stat_name]
  cv    <- unname(adf_obj@cval[stat_name, c("1pct", "5pct", "10pct")])
  n_lag <- length(grep("z.diff.lag", rownames(coef(adf_obj@testreg))))
  tibble::tibble(
    series = label, test = "ADF",
    specification = if (type == "drift") "Intercept (drift)" else "Intercept + trend",
    lags_used = n_lag, statistic = round(unname(stat), 4),
    cv_1pct = cv[1], cv_5pct = cv[2], cv_10pct = cv[3],
    decision_5pct = ifelse(stat < cv[2],
                           "Reject H0: no unit root", "Fail to reject H0: unit root")
  )
}

run_kpss <- function(x, type, label) {
  kpss_obj <- urca::ur.kpss(x, type = type, lags = "long")
  stat  <- kpss_obj@teststat
  cv    <- unname(kpss_obj@cval[1, c("1pct", "5pct", "10pct")])
  n_lag <- kpss_obj@lag
  tibble::tibble(
    series = label, test = "KPSS",
    specification = if (type == "mu") "Level stationarity" else "Trend stationarity",
    lags_used = n_lag, statistic = round(unname(stat), 4),
    cv_1pct = cv[1], cv_5pct = cv[2], cv_10pct = cv[3],
    decision_5pct = ifelse(stat > cv[2],
                           "Reject H0: not stationary", "Fail to reject H0: stationary")
  )
}

series_list <- list(
  "Level, full sample"          = y,
  "Difference, full sample"     = diff(y),
  "Level, pre-2020"             = pre$YoY_Inflation,
  "Difference, pre-2020"        = diff(pre$YoY_Inflation)
)

stationarity <- dplyr::bind_rows(lapply(names(series_list), function(nm) {
  x <- series_list[[nm]]
  dplyr::bind_rows(run_adf(x, "drift", nm), run_adf(x, "trend", nm),
                   run_kpss(x, "mu", nm),   run_kpss(x, "tau", nm))
}))
print(stationarity, n = Inf, width = Inf)
save_table(stationarity, "04_stationarity_tests.csv")

# ---- 6. Exploratory structural-break analysis 
# Bai-Perron style breakpoints in (a) the mean and (b) an AR(1) relationship.
# Minimum segment = 15% of the sample. Break dates are statistical estimates only

# Minimum segment length as a share of the sample. 0.15 = main analysis.
# With 0.15 no break can be placed after Mar 2021
BREAK_H <- 0.15
break_tag <- paste0("h", sub("0.", "", format(BREAK_H, nsmall = 2), fixed = TRUE))

bp_df <- data.frame(y = y[-1], y_lag1 = y[-length(y)])
bp_dates <- dat$Date[-1]

describe_breaks <- function(bp_obj, label) {
  k <- length(stats::na.omit(strucchange::breakpoints(bp_obj)$breakpoints))
  rss_bic <- summary(bp_obj)$RSS
  cat("\n====", label, "====\n")
  print(round(rss_bic, 3))
  cat("Number of breaks selected by BIC:", k, "\n")
  if (k == 0) {
    return(tibble::tibble(model = label, break_no = NA_integer_, estimated_date = NA_character_,
                          ci_lower_95 = NA_character_, ci_upper_95 = NA_character_))
  }
  ci <- confint(bp_obj, breaks = k)$confint
  tibble::tibble(
    model          = label,
    break_no       = seq_len(k),
    estimated_date = format(bp_dates[ci[, 2]], "%b %Y"),
    ci_lower_95    = format(bp_dates[pmax(ci[, 1], 1)], "%b %Y"),
    ci_upper_95    = format(bp_dates[pmin(ci[, 3], length(bp_dates))], "%b %Y")
  )
}

bp_mean <- strucchange::breakpoints(y ~ 1,          data = bp_df, h = BREAK_H)
bp_ar1  <- strucchange::breakpoints(y ~ y_lag1,     data = bp_df, h = BREAK_H)

breaks_tbl <- dplyr::bind_rows(
  describe_breaks(bp_mean, "Mean-shift model (y ~ 1)"),
  describe_breaks(bp_ar1,  "AR(1) model (y ~ y_lag1)")
)
print(breaks_tbl, n = Inf)
save_table(breaks_tbl, paste0("05_structural_breaks_", break_tag, ".csv"))

# sup-F test for at least one break in the mean (Andrews 1993)
supF <- strucchange::sctest(strucchange::Fstats(y ~ 1, data = bp_df, from = BREAK_H),
                            type = "supF")
cat("\nsup-F test for a break in the mean: statistic =", round(supF$statistic, 3),
    ", p-value =", format.pval(supF$p.value, digits = 4), "\n")



k_mean <- length(stats::na.omit(strucchange::breakpoints(bp_mean)$breakpoints))
if (k_mean > 0) {
  seg_means <- fitted(bp_mean, breaks = k_mean)
  p_breaks <- ggplot(tibble::tibble(Date = bp_dates, y = bp_df$y, fit = as.numeric(seg_means)),
                     aes(Date)) +
    geom_line(aes(y = y), linewidth = 0.4, colour = "grey40") +
    geom_line(aes(y = fit), linewidth = 0.9) +
    labs(title = "Estimated mean-shift breaks in YoY inflation (BIC-selected)",
         x = NULL, y = "YoY inflation (%)")
  print(p_breaks); save_plot(p_breaks, paste0("10_structural_breaks_", break_tag, ".png"))
}

# ---- 7. Session information (for reproducibility appendix) 
writeLines(capture.output(sessionInfo()), file.path(OUT_DIR, "session_info.txt"))

cat("\nPreliminary analysis finished. Tables are in", file.path(OUT_DIR, "tables"),
    "and figures in", file.path(OUT_DIR, "figures"), "\n")
