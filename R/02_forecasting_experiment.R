# 02_forecasting_experiment.R
# Fixed rolling-window, one-month-ahead out-of-sample forecasting experiment.
#   Models:   Naive benchmark (optional), ARIMA, ETS, Random Forest, XGBoost, MLP
#   Windows:  60, 120, 180, 240 months
#   Targets:  59 months, Jan 2020 - Nov 2024 (identical for every model and window)

source(file.path("R", "00_setup.R"))

dat <- load_inflation_data()
y_all <- dat$YoY_Inflation

eval_idx <- which(dat$Date >= EVAL_START & dat$Date <= EVAL_END)
if (length(eval_idx) != N_EVAL) stop("Expected ", N_EVAL, " evaluation months, found ", length(eval_idx))
if (min(eval_idx) - max(WINDOW_SIZES) < 1) stop("The largest window does not fit before the first forecast origin.")

# ---- 1. Feature construction for the ML models 
# For a series x and p lags, each training row is (x_t ; x_{t-1}, ..., x_{t-p}).
# The new input row for forecasting x_{T+1} is (x_T, x_{T-1}, ..., x_{T-p+1}).
make_lag_matrix <- function(x, p) {
  if (length(x) <= p + 1) stop("Not enough observations to build ", p, " lags.")
  E <- stats::embed(x, p + 1)
  lag_names <- paste0("lag", seq_len(p))
  X <- E[, -1, drop = FALSE]
  colnames(X) <- lag_names
  x_new <- matrix(rev(utils::tail(x, p)), nrow = 1, dimnames = list(NULL, lag_names))
  list(X = X, y = E[, 1], x_new = x_new)
}

# Applies the chosen ML target ("difference" or "level") around any fit-and-predict function.
ml_forecast <- function(y_train, fit_predict) {
  if (ML_TARGET == "difference") {
    z  <- diff(y_train)                          # n - 1 monthly changes
    d  <- make_lag_matrix(z, N_LAGS)             # n - 1 - N_LAGS training rows
    fc <- utils::tail(y_train, 1) + fit_predict(d$X, d$y, d$x_new)
  } else if (ML_TARGET == "level") {
    d  <- make_lag_matrix(y_train, N_LAGS)       # n - N_LAGS training rows
    fc <- fit_predict(d$X, d$y, d$x_new)
  } else {
    stop("ML_TARGET must be 'difference' or 'level'.")
  }
  list(forecast = as.numeric(fc), ml_rows = nrow(d$X))
}

# ---- 2. Fit-and-predict functions for the ML models 
rf_fit_predict <- function(X, y, x_new) {
  fit <- randomForest::randomForest(x = X, y = y, ntree = RF_NTREE)
  as.numeric(predict(fit, newdata = x_new))
}

xgb_fit_predict <- function(X, y, x_new) {
  dtrain <- xgboost::xgb.DMatrix(data = X, label = y)
  fit <- xgboost::xgb.train(params = XGB_PARAMS, data = dtrain,
                            nrounds = XGB_NROUNDS, verbose = 0)
  as.numeric(predict(fit, xgboost::xgb.DMatrix(data = x_new)))
}

# Inputs and target are standardised with TRAINING-WINDOW means and SDs only.
# The forecast is the average over MLP_RESTARTS random weight initialisations.
mlp_fit_predict <- function(X, y, x_new) {
  mu_x <- colMeans(X)
  sd_x <- apply(X, 2, stats::sd); sd_x[is.na(sd_x) | sd_x == 0] <- 1
  mu_y <- mean(y)
  sd_y <- stats::sd(y); if (is.na(sd_y) || sd_y == 0) sd_y <- 1

  Xs     <- scale(X,     center = mu_x, scale = sd_x)
  xs_new <- scale(x_new, center = mu_x, scale = sd_x)
  ys     <- (y - mu_y) / sd_y

  preds <- vapply(seq_len(MLP_RESTARTS), function(r) {
    fit <- nnet::nnet(x = Xs, y = ys, size = MLP_SIZE, decay = MLP_DECAY,
                      linout = TRUE, maxit = MLP_MAXIT, trace = FALSE)
    as.numeric(predict(fit, xs_new))
  }, numeric(1))
  mean(preds) * sd_y + mu_y
}

# ---- 3. Model functions: each takes the training window, returns a forecast 
fit_naive <- function(y_train) {
  list(forecast = utils::tail(y_train, 1), spec = "Naive (last observed value)")
}

fit_arima <- function(y_train) {
  fit <- forecast::auto.arima(stats::ts(y_train, frequency = 12),
                              seasonal = ARIMA_SEASONAL,
                              stepwise = TRUE, approximation = FALSE)
  ord   <- forecast::arimaorder(fit)
  drift <- "drift" %in% names(stats::coef(fit))
  seas  <- if (length(ord) > 3) paste0("(", paste(ord[4:6], collapse = ","), ")[12]") else ""
  list(forecast = as.numeric(forecast::forecast(fit, h = H)$mean[H]),
       spec = paste0("ARIMA(", paste(ord[1:3], collapse = ","), ")", seas,
                     if (drift) " with drift" else ""))
}

fit_ets <- function(y_train) {
  fit <- forecast::ets(stats::ts(y_train, frequency = 12),
                       model = ETS_MODEL, additive.only = ETS_ADDITIVE_ONLY)
  list(forecast = as.numeric(forecast::forecast(fit, h = H)$mean[H]),
       spec = fit$method)
}

fit_rf <- function(y_train) {
  r <- ml_forecast(y_train, rf_fit_predict)
  c(r, spec = paste0("RF: ntree=", RF_NTREE, ", ", N_LAGS, " lags, target=", ML_TARGET))
}

fit_xgb <- function(y_train) {
  r <- ml_forecast(y_train, xgb_fit_predict)
  c(r, spec = paste0("XGB: depth=", XGB_PARAMS$max_depth, ", eta=", XGB_PARAMS$eta,
                     ", rounds=", XGB_NROUNDS, ", ", N_LAGS, " lags, target=", ML_TARGET))
}

fit_mlp <- function(y_train) {
  r <- ml_forecast(y_train, mlp_fit_predict)
  c(r, spec = paste0("MLP: ", N_LAGS, "-", MLP_SIZE, "-1, decay=", MLP_DECAY,
                     ", restarts=", MLP_RESTARTS, ", target=", ML_TARGET))
}

models <- list(ARIMA = fit_arima, ETS = fit_ets,
               RandomForest = fit_rf, XGBoost = fit_xgb, MLP = fit_mlp)
if (INCLUDE_NAIVE) models <- c(list(Naive = fit_naive), models)

model_family <- c(Naive = "Benchmark", ARIMA = "Classical", ETS = "Classical",
                  RandomForest = "Machine learning", XGBoost = "Machine learning",
                  MLP = "Machine learning")

# ---- 4. Safe runner: records errors and warnings instead of stopping
run_model <- function(model_fun, y_train, seed) {
  warns <- character(0)
  set.seed(seed)
  t0 <- Sys.time()
  res <- withCallingHandlers(
    tryCatch(model_fun(y_train),
             error = function(e) list(forecast = NA_real_, spec = NA_character_,
                                      error = conditionMessage(e))),
    warning = function(w) {
      warns <<- c(warns, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  list(
    forecast = if (is.null(res$forecast)) NA_real_ else as.numeric(res$forecast)[1],
    spec     = if (is.null(res$spec)) NA_character_ else as.character(res$spec)[1],
    ml_rows  = if (is.null(res$ml_rows)) NA_integer_ else as.integer(res$ml_rows),
    error    = if (is.null(res$error)) NA_character_ else res$error,
    warnings = if (length(warns) == 0) NA_character_ else
                 substr(paste(unique(warns), collapse = " | "), 1, 500),
    seconds  = as.numeric(difftime(Sys.time(), t0, units = "secs"))
  )
}

# ---- 5. Rolling-window loop 
n_total <- length(models) * length(WINDOW_SIZES) * length(eval_idx)
message("Running ", n_total, " model fits (", length(models), " models x ",
        length(WINDOW_SIZES), " windows x ", length(eval_idx), " origins)...")

results <- vector("list", n_total)
k <- 0
for (w in seq_along(WINDOW_SIZES)) {
  n <- WINDOW_SIZES[w]
  message("\nWindow size ", n, " months")
  for (i in seq_along(eval_idx)) {
    t         <- eval_idx[i]
    train_idx <- (t - n):(t - 1)
    y_train   <- y_all[train_idx]

    for (m in seq_along(models)) {
      model_name <- names(models)[m]
      seed <- MASTER_SEED + 100000 * w + 1000 * m + i
      out  <- run_model(models[[m]], y_train, seed)
      k <- k + 1
      results[[k]] <- tibble::tibble(
        model = model_name, family = unname(model_family[model_name]),
        window = n, origin_no = i,
        target_date = dat$Date[t],
        train_start = dat$Date[min(train_idx)], train_end = dat$Date[max(train_idx)],
        train_n = length(train_idx), ml_rows = out$ml_rows,
        train_min = min(y_train), train_max = max(y_train),
        actual = y_all[t], forecast = out$forecast,
        spec = out$spec, error_message = out$error, warnings = out$warnings,
        seconds = out$seconds, seed = seed
      )
    }
    if (i %% 10 == 0 || i == length(eval_idx)) message("  origin ", i, " of ", length(eval_idx))
  }
}

fc <- dplyr::bind_rows(results)
fc <- dplyr::mutate(fc,
  forecast_error         = forecast - actual,            
  actual_above_train_max = actual > train_max,
  model  = factor(model,  levels = names(models)),
  window = as.integer(window)
)

# ---- 6. Integrity checks 
# (a) every model-window combination forecasts exactly the same 59 target dates
date_sets <- fc |>
  dplyr::group_by(model, window) |>
  dplyr::summarise(n_dates = dplyr::n_distinct(target_date),
                   first = min(target_date), last = max(target_date), .groups = "drop")
stopifnot(all(date_sets$n_dates == N_EVAL),
          all(date_sets$first == EVAL_START), all(date_sets$last == EVAL_END))

# (b) no look-ahead: training always ends in the month before the target
months_between <- function(a, b) {
  (as.integer(format(b, "%Y")) - as.integer(format(a, "%Y"))) * 12 +
    (as.integer(format(b, "%m")) - as.integer(format(a, "%m")))
}
stopifnot(all(months_between(fc$train_end, fc$target_date) == 1),
          all(fc$train_n == fc$window))

# (c) failures
failures <- dplyr::filter(fc, is.na(forecast))
message("\nFailed fits: ", nrow(failures), " of ", nrow(fc))
if (nrow(failures) > 0) {
  print(dplyr::count(failures, model, window))
  warning("Some fits failed. Do NOT compare models on unequal numbers of forecasts. ",
          "Inspect forecast_failures_", RUN_TAG, ".csv")
}

# ---- 7. Save 
raw_file  <- file.path(OUT_DIR, paste0("forecasts_raw_", RUN_TAG, ".csv"))
fail_file <- file.path(OUT_DIR, paste0("forecast_failures_", RUN_TAG, ".csv"))
readr::write_csv(fc, raw_file)
readr::write_csv(failures, fail_file)
saveRDS(fc, file.path(OUT_DIR, paste0("forecasts_raw_", RUN_TAG, ".rds")))

# Which ARIMA and ETS models were selected across windows 
spec_freq <- fc |>
  dplyr::filter(model %in% c("ARIMA", "ETS")) |>
  dplyr::count(model, window, spec, name = "times_selected") |>
  dplyr::arrange(model, window, dplyr::desc(times_selected))
save_table(spec_freq, paste0("06_selected_classical_specs_", RUN_TAG, ".csv"))
print(spec_freq, n = 40)

# Warnings summary (e.g. nnet/xgboost/ARIMA convergence messages)
warn_summary <- fc |>
  dplyr::filter(!is.na(warnings)) |>
  dplyr::count(model, window, name = "fits_with_warnings")
save_table(warn_summary, paste0("07_warnings_summary_", RUN_TAG, ".csv"))

writeLines(capture.output(sessionInfo()),
           file.path(OUT_DIR, paste0("session_info_experiment_", RUN_TAG, ".txt")))

message("\nDone. Raw forecasts saved to ", raw_file,
        "\nNext: run 03_evaluation.R")
