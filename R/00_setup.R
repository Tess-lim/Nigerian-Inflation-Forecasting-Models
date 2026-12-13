# 00_setup.R
# Comparative Analysis of Classical Time Series and Machine Learning Models
# for Forecasting Nigerian Inflation: Evidence from Small Samples


# ---- 1. Packages
required_pkgs <- c(
  "readr", "dplyr", "tidyr", "ggplot2", "forecast", "urca", "tseries",
  "strucchange", "randomForest", "xgboost", "nnet", "tibble", "scales"
)
missing_pkgs <- required_pkgs[!required_pkgs %in% rownames(installed.packages())]
if (length(missing_pkgs) > 0) {
  message("Installing missing packages: ", paste(missing_pkgs, collapse = ", "))
  install.packages(missing_pkgs)
}
suppressPackageStartupMessages(
  invisible(lapply(required_pkgs, library, character.only = TRUE))
)

# ---- 2. Study settings 
DATA_FILE    <- file.path("data", "nigeria_yoy_inflation_2000_2024.csv")  
OUT_DIR      <- "outputs"

WINDOW_SIZES <- c(60, 120, 180, 240)        
EVAL_START   <- as.Date("2020-01-01")       
EVAL_END     <- as.Date("2024-11-01")       
N_EVAL       <- 59                         
H            <- 1                           

N_LAGS       <- 12
ML_TARGET    <- "difference"  # ML models forecast the monthly change in inflation        


INCLUDE_NAIVE <- TRUE     

# ARIMA / ETS specification (non-seasonal: YoY rates largely remove seasonality
# by construction
ARIMA_SEASONAL   <- FALSE
ETS_MODEL        <- "ZZN"  
ETS_ADDITIVE_ONLY <- TRUE  

# Machine-learning hyperparameters (provisional, fixed in advance, NOT tuned on test data)
RF_NTREE       <- 500
XGB_PARAMS     <- list(objective = "reg:squarederror", max_depth = 2, eta = 0.03,
                       subsample = 0.8, colsample_bytree = 0.8, nthread = 1)
XGB_NROUNDS    <- 300
MLP_SIZE       <- 5       # hidden units (one hidden layer)
MLP_DECAY      <- 0.01    # weight decay (L2 penalty)
MLP_MAXIT      <- 1000
MLP_RESTARTS   <- 10      

MASTER_SEED    <- 2026

# Tag added to output file names so that sensitivity runs
RUN_TAG <- paste0("lags", N_LAGS, "_", ML_TARGET, if (ARIMA_SEASONAL) "_sarima" else "")

# ---- 3. Output folders
for (d in c(OUT_DIR, file.path(OUT_DIR, "figures"), file.path(OUT_DIR, "tables"))) {
  dir.create(d, showWarnings = FALSE, recursive = TRUE)
}

# ---- 4. Helper functions 
load_inflation_data <- function(path = DATA_FILE) {
  if (!file.exists(path)) {
    stop("Cannot find '", path, "' in the working directory: ", getwd(),
         "\nRun the scripts from the repository root, or edit DATA_FILE in R/00_setup.R.")
  }
  dat <- readr::read_csv(
    path,
    col_types = readr::cols(
      Date          = readr::col_date(format = "%Y-%m-%d"),
      YoY_Inflation = readr::col_double()
    )
  )
  dat <- dplyr::arrange(dat, Date)

  if (anyNA(dat$Date))          stop("Some dates could not be read.")
  if (anyNA(dat$YoY_Inflation)) stop("YoY_Inflation contains missing values.")
  if (any(duplicated(dat$Date))) stop("Duplicate dates found.")

  expected <- seq(min(dat$Date), max(dat$Date), by = "month")
  if (length(expected) != nrow(dat) || any(expected != dat$Date)) {
    stop("Dates are not consecutive monthly observations.")
  }
  dat
}

# Save a ggplot to outputs/figures at dissertation-friendly size.
save_plot <- function(plot, filename, width = 8, height = 4.5) {
  ggplot2::ggsave(file.path(OUT_DIR, "figures", filename), plot,
                  width = width, height = height, dpi = 300)
  invisible(plot)
}

# Save a table to outputs/tables.
save_table <- function(df, filename) {
  readr::write_csv(df, file.path(OUT_DIR, "tables", filename))
  invisible(df)
}

# Simple sample skewness and excess kurtosis (no extra package needed).
skewness_s <- function(x) { m <- mean(x); s <- sqrt(mean((x - m)^2)); mean((x - m)^3) / s^3 }
kurtosis_x <- function(x) { m <- mean(x); s <- sqrt(mean((x - m)^2)); mean((x - m)^4) / s^4 - 3 }

theme_set(theme_minimal(base_size = 11))

message("Setup complete. Working directory: ", getwd(),
        " | Run tag: ", RUN_TAG)
