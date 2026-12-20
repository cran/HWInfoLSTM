# Package-level checks: exports, S3 registration, input validation and the
# printing behaviour. None of these train a network, so they need no torch.

test_that("the package loads and exports the public API", {
  expect_true("HWInfoLSTM" %in% loadedNamespaces())

  exports <- getNamespaceExports("HWInfoLSTM")
  expect_true(all(
    c("HWiL", "predictHWiL", "AccuracyHWiL", "plotHWiL", "plotlambda_hwil")
    %in% exports
  ))
  # internal helpers stay private
  expect_false(any(c(".fmt_time_hwil", "hwil_theme", "theme_hwil") %in% exports))
})

test_that("S3 methods are registered", {
  methods <- list(
    c("print",   "HWiL"),
    c("summary", "HWiL"),
    c("plot",    "HWiL"),
    c("predict", "HWiL"),
    c("print",   "HWiL_forecast")
  )
  for (m in methods) {
    expect_false(
      is.null(getS3method(m[1], m[2], optional = TRUE)),
      info = paste(m, collapse = ".")
    )
  }
})

# ---- Input validation (all of this fails before any torch code runs) -------

test_that("HWiL() rejects series that are too short", {
  expect_error(HWiL(rnorm(10), lag = 3, verbose = FALSE), "Data too short")
})

test_that("HWiL() requires a positive lag", {
  expect_error(HWiL(rnorm(30), lag = 0,  verbose = FALSE), "positive integer")
  expect_error(HWiL(rnorm(30), lag = -2, verbose = FALSE), "positive integer")
})

test_that("HWiL() insists that lag is supplied", {
  expect_error(HWiL(rnorm(30), verbose = FALSE), "lag")
})

test_that("HWiL() rejects an unknown mode", {
  expect_error(
    HWiL(rnorm(30), mode = "bogus", lag = 3, verbose = FALSE),
    "should be one of"
  )
})

test_that("HWiL() validates lambda_list", {
  expect_error(HWiL(rnorm(30), lag = 3, lambda_list = c(0.5, 1.5),
                    verbose = FALSE), "lambda_list")
  expect_error(HWiL(rnorm(30), lag = 3, lambda_list = 0,
                    verbose = FALSE), "lambda_list")
})

test_that("HWiL() validates the Holt-Winters settings", {
  expect_error(
    HWiL(rnorm(30), lag = 3, mode = "manual", hw_seasonal = "additive",
         hw_frequency = 1, verbose = FALSE),
    "hw_frequency"
  )
  expect_error(HWiL(rnorm(30), lag = 3, mode = "manual", hw_alpha = 2,
                    verbose = FALSE), "hw_alpha")
  expect_error(HWiL(rnorm(30), lag = 3, mode = "manual", hw_beta = 0,
                    verbose = FALSE), "hw_beta")
})

# ---- Forecast helpers on a stub fit ---------------------------------------

test_that("predictHWiL() and friends reject an unknown lambda", {
  fit <- make_stub_fit()

  expect_error(predictHWiL(fit, h = 3, lambda = 0.77),
               "lambda not found. Available: 0, 0.5")
  expect_error(AccuracyHWiL(fit, actual = c(1, 2, 3), lambda = 0.77),
               "lambda not found")
  expect_error(plotHWiL(fit, lambda = 0.77), "lambda not found")
})

test_that("predict() dispatches to predictHWiL() for HWiL objects", {
  fit <- make_stub_fit()
  expect_error(predict(fit, h = 2, lambda = 0.77), "lambda not found")
})

test_that("the forecast and accuracy functions check their input", {
  expect_error(predictHWiL(1:3), "class 'HWiL'")
  expect_error(AccuracyHWiL(1:3, actual = 1), "class 'HWiL'")
  expect_error(AccuracyHWiL(make_stub_fit()), "actual")
})

# ---- Output control --------------------------------------------------------

test_that("AccuracyHWiL() has a verbose switch that defaults to TRUE", {
  expect_true("verbose" %in% names(formals(AccuracyHWiL)))
  expect_true(formals(AccuracyHWiL)$verbose)
})

test_that("print() for a forecast shows the header and returns the object", {
  fc <- make_forecast()

  expect_output(res <- print(fc), "HWiL Forecast")
  expect_output(print(fc), "lambda = 0.5")
  expect_output(print(fc), "h = 3")
  expect_identical(res, fc)
})

test_that("print() and summary() of a fit report the key results", {
  fit <- make_stub_fit()

  expect_output(res <- print(fit), "Holt-Winters Informed LSTM")
  expect_identical(res, fit)
  expect_output(print(fit), "ETS\\(A,N,N\\)")

  expect_output(summary(fit), "HWiL Summary")
  expect_output(summary(fit), "<-- Best")
})
