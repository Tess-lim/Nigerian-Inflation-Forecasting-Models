# 03_evaluation.R
# Forecast evaluation: MSE (primary), empirical mean forecast error, variance of
# forecast errors, relative MSE vs the naive benchmark, Diebold-Mariano tests
# (Harvey-Leybourne-Newbold small-sample version), diagnostics and figures.


source(file.path("R", "00_setup.R"))

rds_file <- file.path(OUT_DIR, paste0("forecasts_raw_", RUN_TAG, ".rds"))
if (!file.exists(rds_file)) stop("Cannot find ", rds_file, ". Run 02_forecasting_experiment.R first.")
fc <- readRDS(rds_file)
model_levels <- levels(fc$model)

# ---- 1. Common set of forecast dates 
date_ok <- fc |>
  dplyr::group_by(target_date) |>
  dplyr::summarise(all_ok = all(!is.na(forecast)), .groups = "drop")
common_dates <- date_ok$target_date[date_ok$all_ok]
message("Months used in the comparison: ", length(common_dates), " of ", N_EVAL)
if (length(common_dates) < N_EVAL) {
  warning("Some fits failed: metrics use the ", length(common_dates),
          " months where every model and window produced a forecast. Report this.")
}
fc_c <- dplyr::filter(fc, target_date %in% common_dates)

# ---- 2. Main summary table 
summary_tbl <- fc_c |>
  dplyr::group_by(model, family, window) |>
  dplyr::summarise(
    n_forecasts    = dplyr::n(),
    MSE            = mean(forecast_error^2),
    mean_error     = mean(forecast_error),
    error_variance = stats::var(forecast_error),
    .groups = "drop"
  ) |>
  dplyr::mutate(identity_check = mean_error^2 + (n_forecasts - 1) / n_forecasts * error_variance)

stopifnot(isTRUE(all.equal(summary_tbl$MSE, summary_tbl$identity_check)))

if ("Naive" %in% model_levels) {
  naive_mse <- summary_tbl |>
    dplyr::filter(model == "Naive") |>
    dplyr::select(window, naive_MSE = MSE)
  summary_tbl <- summary_tbl |>
    dplyr::left_join(naive_mse, by = "window") |>
    dplyr::mutate(relative_MSE_vs_naive = MSE / naive_MSE) |>
    dplyr::select(-naive_MSE)
}

summary_tbl <- summary_tbl |>
  dplyr::group_by(window) |>
  dplyr::mutate(rank_in_window = rank(MSE, ties.method = "min")) |>
  dplyr::ungroup() |>
  dplyr::select(-identity_check) |>
  dplyr::arrange(window, rank_in_window)

summary_print <- summary_tbl
num_cols <- vapply(summary_print, is.double, logical(1))
summary_print[num_cols] <- lapply(summary_print[num_cols], round, 4)
print(summary_print, n = Inf, width = Inf)
save_table(summary_print, paste0("10_summary_by_model_window_", RUN_TAG, ".csv"))


wide <- function(var) {
  summary_tbl |>
    dplyr::select(model, window, value = dplyr::all_of(var)) |>
    dplyr::mutate(value = round(value, 4)) |>
    tidyr::pivot_wider(names_from = window, values_from = value, names_prefix = "n = ") |>
    dplyr::arrange(factor(model, levels = model_levels))
}
for (v in c("MSE", "mean_error", "error_variance",
            if ("Naive" %in% model_levels) "relative_MSE_vs_naive")) {
  cat("\n====", v, "(rows = model, columns = training-window size) ====\n")
  tab <- wide(v); print(tab, width = Inf)
  save_table(tab, paste0("11_wide_", v, "_", RUN_TAG, ".csv"))
}

# ---- 3. Research-question summaries
# RQ3: lowest-MSE model at each window size
best_by_window <- summary_tbl |>
  dplyr::filter(rank_in_window == 1) |>
  dplyr::select(window, best_model = model, family, MSE)
cat("\n==== Lowest-MSE model at each window size ====\n"); print(best_by_window)
save_table(best_by_window, paste0("12_best_model_by_window_", RUN_TAG, ".csv"))

# RQ5: best machine-learning vs best classical model at each window size
family_tbl <- summary_tbl |>
  dplyr::filter(family %in% c("Classical", "Machine learning")) |>
  dplyr::group_by(window, family) |>
  dplyr::summarise(best_model = model[which.min(MSE)], best_MSE = min(MSE),
                   mean_MSE_in_family = mean(MSE), .groups = "drop") |>
  tidyr::pivot_wider(names_from = family,
                     values_from = c(best_model, best_MSE, mean_MSE_in_family)) |>
  dplyr::mutate(ratio_bestML_to_bestClassical =
                  `best_MSE_Machine learning` / best_MSE_Classical)
cat("\n==== Best ML vs best classical (ratio < 1 means ML better) ====\n")
print(family_tbl, width = Inf)
save_table(family_tbl, paste0("13_ml_vs_classical_by_window_", RUN_TAG, ".csv"))

# ---- 4. Diebold-Mariano test, Harvey-Leybourne-Newbold (1997) version 
# Loss differential d_t = e1_t^2 - e2_t^2 (squared-error loss, matching MSE).
# H0: equal expected loss. Negative statistic: model 1 has the smaller MSE.
# Standard version: variance uses the h - 1 = 0 autocovariances for h = 1.
# Robust version: Newey-West (Bartlett) long-run variance
dm_hln <- function(e1, e2, h = 1, nw_lags = h - 1) {
  d <- e1^2 - e2^2
  n <- length(d); dbar <- mean(d)
  gamma_k <- function(k) sum((d[(k + 1):n] - dbar) * (d[1:(n - k)] - dbar)) / n
  lrv <- gamma_k(0)
  if (nw_lags > 0) for (k in seq_len(nw_lags)) lrv <- lrv + 2 * (1 - k / (nw_lags + 1)) * gamma_k(k)
  if (lrv <= 0) return(c(statistic = NA_real_, p_value = NA_real_))
  dm  <- dbar / sqrt(lrv / n)
  hln <- dm * sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
  c(statistic = hln, p_value = 2 * stats::pt(-abs(hln), df = n - 1))
}
NW_LAGS <- floor(4 * (length(common_dates) / 100)^(2 / 9))

get_errors <- function(m, n) {
  fc_c |>
    dplyr::filter(model == m, window == n) |>
    dplyr::arrange(target_date) |>
    dplyr::pull(forecast_error)
}

run_dm_pair <- function(m1, n1, m2, n2) {
  e1 <- get_errors(m1, n1); e2 <- get_errors(m2, n2)
  s  <- dm_hln(e1, e2, h = H)
  r  <- dm_hln(e1, e2, h = H, nw_lags = NW_LAGS)
  tibble::tibble(model_1 = m1, window_1 = n1, model_2 = m2, window_2 = n2,
                 MSE_1 = mean(e1^2), MSE_2 = mean(e2^2),
                 DM_HLN = s["statistic"], p_value = s["p_value"],
                 DM_HLN_NW = r["statistic"], p_value_NW = r["p_value"])
}

# (a) Models compared with each other at the same window size
pairs_models <- utils::combn(model_levels, 2, simplify = FALSE)
dm_models <- dplyr::bind_rows(lapply(WINDOW_SIZES, function(n)
  dplyr::bind_rows(lapply(pairs_models, function(p) run_dm_pair(p[1], n, p[2], n)))))

# (b) Same model compared across window sizes (sample-size effect, RQ2)
pairs_windows <- utils::combn(WINDOW_SIZES, 2, simplify = FALSE)
dm_windows <- dplyr::bind_rows(lapply(setdiff(model_levels, "Naive"), function(m)
  dplyr::bind_rows(lapply(pairs_windows, function(p) run_dm_pair(m, p[1], m, p[2])))))

round_df <- function(df) { nc <- vapply(df, is.double, logical(1)); df[nc] <- lapply(df[nc], round, 4); df }
cat("\n==== DM tests: models at the same window size ====\n"); print(round_df(dm_models), n = 20, width = Inf)
cat("\n==== DM tests: same model, different window sizes ====\n"); print(round_df(dm_windows), n = 20, width = Inf)
save_table(round_df(dm_models),  paste0("14_dm_tests_between_models_", RUN_TAG, ".csv"))
save_table(round_df(dm_windows), paste0("15_dm_tests_between_windows_", RUN_TAG, ".csv"))
# Many tests are run, so some "significant" results can arise by chance.
# Report them cautiously and focus on the pre-planned comparisons.

# ---- 5. Diagnostics 
# (a) How often the actual value was above everything in the training window
extrap <- fc_c |>
  dplyr::group_by(model, window, actual_above_train_max) |>
  dplyr::summarise(months = dplyr::n(), MSE = mean(forecast_error^2),
                   mean_error = mean(forecast_error), .groups = "drop")
save_table(round_df(extrap), paste0("16_extrapolation_diagnostic_", RUN_TAG, ".csv"))
cat("\n==== Months where actual inflation exceeded the training-window maximum ====\n")
print(fc_c |> dplyr::filter(model == model_levels[1]) |>
        dplyr::group_by(window) |>
        dplyr::summarise(months_above_train_max = sum(actual_above_train_max)))

# (b) Supplementary: MSE by sub-period (same metric, split in time)
subperiod <- fc_c |>
  dplyr::mutate(period = ifelse(target_date < as.Date("2023-01-01"),
                                "2020-2022", "2023-Nov 2024")) |>
  dplyr::group_by(model, window, period) |>
  dplyr::summarise(months = dplyr::n(), MSE = mean(forecast_error^2), .groups = "drop") |>
  tidyr::pivot_wider(names_from = period, values_from = c(months, MSE))
save_table(round_df(subperiod), paste0("17_mse_by_subperiod_", RUN_TAG, ".csv"))

# ---- 6. Figures 
okabe_ito <- c("#000000", "#E69F00", "#56B4E9", "#009E73", "#D55E00", "#CC79A7", "#0072B2")
model_cols <- stats::setNames(okabe_ito[seq_along(model_levels)], model_levels)
plot_tbl <- dplyr::filter(summary_tbl, model != "Naive")

metric_plot <- function(var, ylab, title, file) {
  p <- ggplot(plot_tbl, aes(window, .data[[var]], colour = model, group = model)) +
    geom_line(linewidth = 0.7) + geom_point(size = 2) +
    scale_x_continuous(breaks = WINDOW_SIZES) +
    scale_colour_manual(values = model_cols) +
    labs(title = title, x = "Training-window size (months)", y = ylab, colour = "Model")
  if (var == "MSE" && "Naive" %in% model_levels) {
    p <- p + geom_hline(yintercept = summary_tbl$MSE[summary_tbl$model == "Naive"][1],
                        linetype = "dashed") +
      labs(subtitle = "Dashed line: naive benchmark (does not depend on window size)")
  }
  if (var == "mean_error") p <- p + geom_hline(yintercept = 0, linetype = "dotted")
  print(p); save_plot(p, file)
}
metric_plot("MSE", "MSE (percentage points squared)",
            "Out-of-sample MSE by training-window size", paste0("20_mse_by_window_", RUN_TAG, ".png"))
metric_plot("mean_error", "Mean forecast error (pp)",
            "Empirical mean forecast error (forecast - actual)", paste0("21_mean_error_by_window_", RUN_TAG, ".png"))
metric_plot("error_variance", "Variance of forecast errors",
            "Variance of forecast errors by training-window size", paste0("22_error_variance_by_window_", RUN_TAG, ".png"))

actuals <- fc_c |> dplyr::distinct(target_date, actual)
p_fc <- ggplot(dplyr::filter(fc_c, model != "Naive"),
               aes(target_date, forecast, colour = model)) +
  geom_line(data = actuals, aes(target_date, actual), inherit.aes = FALSE,
            linewidth = 0.9, colour = "grey30") +
  geom_line(linewidth = 0.5, alpha = 0.9) +
  facet_wrap(~ window, labeller = label_both) +
  scale_colour_manual(values = model_cols) +
  labs(title = "One-month-ahead forecasts vs actual YoY inflation (grey)",
       x = NULL, y = "YoY inflation (%)", colour = "Model")
print(p_fc); save_plot(p_fc, paste0("23_forecasts_vs_actual_", RUN_TAG, ".png"), width = 10, height = 6.5)

p_err <- ggplot(fc_c, aes(factor(window), forecast_error, fill = model)) +
  geom_hline(yintercept = 0, linetype = "dotted") +
  geom_boxplot(outlier.size = 0.8) +
  scale_fill_manual(values = model_cols) +
  labs(title = "Distribution of forecast errors (forecast - actual)",
       x = "Training-window size (months)", y = "Forecast error (pp)", fill = "Model")
print(p_err); save_plot(p_err, paste0("24_error_boxplots_", RUN_TAG, ".png"), width = 10, height = 5)

p_err_time <- ggplot(dplyr::filter(fc_c, model != "Naive"),
                     aes(target_date, forecast_error, colour = factor(window))) +
  geom_hline(yintercept = 0, linetype = "dotted") +
  geom_line(linewidth = 0.5) +
  facet_wrap(~ model, ncol = 2) +
  scale_colour_manual(values = c("#E69F00", "#56B4E9", "#009E73", "#CC79A7")) +
  labs(title = "Forecast errors over time by model",
       x = NULL, y = "Forecast error (pp)", colour = "Window (months)")
print(p_err_time); save_plot(p_err_time, paste0("25_errors_over_time_", RUN_TAG, ".png"), width = 10, height = 6.5)

cat("\nEvaluation finished. Tables in", file.path(OUT_DIR, "tables"),
    "| Figures in", file.path(OUT_DIR, "figures"), "\n")
