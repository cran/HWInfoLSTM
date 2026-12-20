# Tests that need the libtorch backend. Each one is skipped automatically when
# torch is not fully installed; the ones that actually train a network are also
# skipped on CRAN to keep check times short.

# ---- Loss, model and preprocessing building blocks -------------------------

test_that(".hwil_loss blends the two MSE terms with weight lambda", {
  skip_if_no_torch()

  y_pred <- torch::torch_tensor(matrix(c(1, 2, 3), ncol = 1))
  y_true <- torch::torch_tensor(matrix(c(1, 2, 5), ncol = 1))
  y_hw   <- torch::torch_tensor(matrix(c(2, 2, 3), ncol = 1))

  mse_true <- 4 / 3   # mean(c(0, 0, 4))
  mse_hw   <- 1 / 3   # mean(c(1, 0, 0))

  out <- .hwil_loss(y_pred, y_true, y_hw, lambda = 0.25)
  expect_equal(out$lstm$item(), mse_true, tolerance = 1e-5)
  expect_equal(out$hw$item(),   mse_hw,   tolerance = 1e-5)
  expect_equal(out$total$item(),
               0.75 * mse_true + 0.25 * mse_hw, tolerance = 1e-5)

  # lambda = 0 is the plain LSTM loss, lambda = 1 is fully HW-guided
  expect_equal(.hwil_loss(y_pred, y_true, y_hw, 0)$total$item(),
               mse_true, tolerance = 1e-5)
  expect_equal(.hwil_loss(y_pred, y_true, y_hw, 1)$total$item(),
               mse_hw, tolerance = 1e-5)
})

test_that(".hwil_lstm_model returns one prediction per input sequence", {
  skip_if_no_torch()

  x <- torch::torch_randn(5, 3, 1)         # (batch, sequence, features)
  for (nl in 1:2) {
    model <- .hwil_lstm_model(hidden_size = 4L, num_layers = nl, dropout = 0.1)
    expect_equal(as.integer(model(x)$shape), c(5L, 1L))
  }
})

test_that(".hwil_preprocess_full aligns sequences and the validation split", {
  skip_if_no_torch()

  set.seed(3)
  y  <- cumsum(rnorm(30, mean = 0.5))
  hw <- y + rnorm(30, sd = 0.1)
  pp <- .hwil_preprocess_full(y, hw, lag = 3, batch_size = 8)

  expect_equal(pp$n_seq, 27)               # 30 observations - lag of 3
  expect_equal(pp$n_tr, 21)                # first 80% of the sequences
  expect_equal(pp$n_val, 6)
  expect_equal(nrow(pp$X_tr), 21)
  expect_equal(nrow(pp$X_val), 6)
  expect_equal(ncol(pp$X_tr), 3)
  expect_equal(pp$BATCH, 8)

  expect_equal(pp$scaler$unscale(pp$y_all), y[-(1:3)])
  expect_equal(pp$guide, pp$scaler$scale(hw[4:30]))
})

# ---- End-to-end training on tiny problems ----------------------------------

fit_small <- function(y = toy_series(), seed = NULL, ...) {
  HWiL(y, mode = "manual", lag = 3, hidden_size = 4, num_layers = 1,
       lr = 0.01, epochs = 5, patience = 3, lambda_list = 0.5,
       verbose = FALSE, seed = seed, ...)
}

test_that("HWiL() trains in manual mode and returns a well-formed fit", {
  skip_if_no_torch()
  skip_on_cran()

  y <- toy_series()
  expect_output(fit <- fit_small(y), NA)     # verbose = FALSE prints nothing

  expect_s3_class(fit, "HWiL")
  expect_named(fit$lambda_results, c("standard", "lambda_0.5"))
  expect_match(fit$hw_info$model_type, "^ETS\\(")
  expect_equal(fit$meta$N, length(y))
  expect_equal(fit$meta$lag, 3)
  expect_null(fit$tuning_log)

  # the best lambda is the one with the lowest training RMSE
  tr_rmse <- vapply(fit$lambda_results, function(r) r$tr_rmse, numeric(1))
  expect_equal(fit$meta$best_lam_nm, names(which.min(tr_rmse)))

  expect_equal(nrow(fit$predictions), length(y) - 3)
  expect_named(fit$metrics, c("RMSE", "MAE", "MAPE", "SMAPE"))
  expect_true(all(is.finite(fit$metrics)))
  expect_named(fit$loss_history,
               c("Epoch", "Total_Loss", "LSTM_Loss", "HW_Guided_Loss"))
})

test_that("HWiL() manual mode honours user-supplied smoothing parameters", {
  skip_if_no_torch()
  skip_on_cran()

  fit <- fit_small(hw_alpha = 0.3, hw_beta = 0.1, hw_seasonal = "none")
  expect_equal(fit$hw_info$alpha, 0.3, tolerance = 1e-6)
  expect_equal(fit$hw_info$beta,  0.1, tolerance = 1e-6)
})

test_that("HWiL() with the same seed gives the same result", {
  skip_if_no_torch()
  skip_on_cran()

  f1 <- fit_small(seed = 123)
  f2 <- fit_small(seed = 123)
  expect_equal(f1$metrics, f2$metrics)
})

test_that("HWiL() grid search records its tuning log", {
  skip_if_no_torch()
  skip_on_cran()

  fit <- HWiL(toy_series(), mode = "auto", lag = 3,
              hidden_grid = 4, layers_grid = 1L, lr_grid = 0.01,
              dropout_grid = 0, tune_epochs = 2,
              epochs = 5, patience = 3, lambda_list = 0.5, verbose = FALSE)

  expect_s3_class(fit, "HWiL")
  expect_equal(nrow(fit$tuning_log), 1)
  expect_true(all(c("hidden", "layers", "lr", "dropout", "val_rmse")
                  %in% names(fit$tuning_log)))
  expect_equal(fit$best_hp$hidden, 4)
})

test_that("predictHWiL() returns a forecast of the requested length", {
  skip_if_no_torch()
  skip_on_cran()

  y   <- toy_series()
  fit <- fit_small(y)

  fc <- predictHWiL(fit, h = 4)
  expect_s3_class(fc, "HWiL_forecast")
  expect_named(fc, c("forecast", "time_idx", "h", "lambda", "hw_model"))
  expect_length(fc$forecast, 4)
  expect_equal(fc$time_idx, length(y) + 1:4)
  expect_true(all(is.finite(fc$forecast)))
  expect_equal(fc$lambda, fit$best_lambda)

  # choosing a specific lambda
  expect_equal(predictHWiL(fit, h = 2, lambda = 0)$lambda, 0)
  expect_equal(predictHWiL(fit, h = 2, lambda = 0.5)$lambda, 0.5)
  expect_error(predictHWiL(fit, h = 2, lambda = 0.3), "lambda not found")

  # new observations shift the time index of the forecast
  fc_new <- predictHWiL(fit, h = 2, newdata = tail(y, 2) + 1)
  expect_equal(fc_new$time_idx, length(y) + 2 + 1:2)

  # predict() is a thin wrapper around predictHWiL()
  expect_length(predict(fit, h = 3)$forecast, 3)
})

test_that("AccuracyHWiL() can be silenced with verbose = FALSE", {
  skip_if_no_torch()
  skip_on_cran()

  y      <- toy_series()
  fit    <- fit_small(y)
  actual <- tail(y, 1) + cumsum(rep(0.5, 4))

  expect_output(acc <- AccuracyHWiL(fit, actual = actual), "AccuracyHWiL")
  expect_output(quiet <- AccuracyHWiL(fit, actual = actual, verbose = FALSE), NA)

  expect_s3_class(quiet, "data.frame")
  expect_named(quiet, c("Lambda", "h", "RMSE", "MAE", "SMAPE", "MAPE"))
  expect_equal(quiet$h, 4)
  expect_equal(quiet$RMSE, acc$RMSE)         # same numbers either way
  expect_equal(nrow(attr(quiet, "comparison")), 4)
})

test_that("print(), summary() and the plots work on a fitted model", {
  skip_if_no_torch()
  skip_on_cran()

  y   <- toy_series()
  fit <- fit_small(y)

  expect_output(print(fit), "Holt-Winters Informed LSTM")
  expect_output(summary(fit), "HWiL Summary")

  expect_s3_class(plotHWiL(fit, h = 4), "ggplot")
  expect_s3_class(plotHWiL(fit, h = 4, actual = tail(y, 1) + 1:4, n_hist = 10),
                  "ggplot")
  expect_s3_class(plotlambda_hwil(fit), "ggplot")
  expect_s3_class(plot(fit), "ggplot")
})
