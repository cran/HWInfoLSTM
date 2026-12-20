# Shared helpers for the HWInfoLSTM tests (sourced automatically by testthat).

# Skip a test unless the libtorch backend is actually available.
skip_if_no_torch <- function() {
  testthat::skip_if_not_installed("torch")
  testthat::skip_if_not(
    torch::torch_is_installed(),
    "libtorch backend is not installed"
  )
}

# A short, reproducible random-walk-like series.
toy_series <- function(n = 40) {
  set.seed(1)
  cumsum(rnorm(n, mean = 0.5, sd = 1))
}

# A minimal object shaped like a fitted "HWiL" model. It carries no torch
# model, so it can only be used to test argument handling, S3 dispatch and
# printing.
make_stub_fit <- function() {
  one <- function(lam) {
    list(lambda = lam, tr_rmse = 1 + lam, tr_mae = 0.8 + lam,
         tr_smape = 5 + lam, tr_mape = 6 + lam)
  }
  structure(
    list(
      metrics        = c(RMSE = 1.5, MAE = 1.3, MAPE = 6.5, SMAPE = 5.5),
      lambda_results = list(standard = one(0), lambda_0.5 = one(0.5)),
      best_lambda    = 0.5,
      hw_info        = list(model_type = "ETS(A,N,N)", aic = 100.1234,
                            alpha = 0.3, beta = NA_real_, gamma = NA_real_,
                            frequency = 1L),
      best_hp        = list(hidden = 4L, layers = 1L, lr = 0.01, dropout = 0),
      train_time     = "1.0 seconds",
      meta           = list(mode = "manual", lag = 3L, N = 30L,
                            all_lams = c(0, 0.5),
                            lam_names = c("standard", "lambda_0.5"),
                            best_lam_nm = "lambda_0.5")
    ),
    class = "HWiL"
  )
}

# A hand-built forecast object, as returned by predictHWiL().
make_forecast <- function() {
  structure(
    list(forecast = c(1.5, 2.5, 3.5), time_idx = 31:33, h = 3L,
         lambda = 0.5, hw_model = "ETS(A,N,N)"),
    class = "HWiL_forecast"
  )
}
