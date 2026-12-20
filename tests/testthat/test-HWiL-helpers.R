# Tests for the building blocks that do not need torch.

# ---- Missing-value interpolation ------------------------------------------

test_that(".hwil_interp fills interior and edge gaps", {
  expect_equal(.hwil_interp(c(1, NA, 3, NA, 5)), c(1, 2, 3, 4, 5))
  expect_equal(.hwil_interp(c(NA, 2, 3)), c(2, 2, 3))
  expect_equal(.hwil_interp(c(1, 2, NA)), c(1, 2, 2))
})

test_that(".hwil_interp leaves complete data untouched", {
  expect_equal(.hwil_interp(c(4, 5, 6)), c(4, 5, 6))
})

# ---- Min-max scaler --------------------------------------------------------

test_that(".hwil_make_scaler maps data to [0, 1] and back", {
  x  <- c(10, 20, 30, 40)
  sc <- .hwil_make_scaler(x)

  expect_equal(sc$min, 10)
  expect_equal(sc$max, 40)
  expect_equal(sc$range, 30)
  expect_equal(sc$scale(x), c(0, 1 / 3, 2 / 3, 1))
  expect_equal(sc$unscale(sc$scale(x)), x)
  expect_equal(sc$unscale(0.5), 25)
})

test_that(".hwil_make_scaler copes with a constant series", {
  sc <- .hwil_make_scaler(rep(7, 5))

  expect_gt(sc$range, 0)                         # avoids division by zero
  expect_equal(sc$scale(7), 0)
  expect_equal(sc$unscale(sc$scale(7)), 7)
})

# ---- Supervised sequences --------------------------------------------------

test_that(".hwil_make_sequences builds look-back windows and targets", {
  out <- .hwil_make_sequences(as.numeric(1:6), 3)

  expect_equal(
    out$X,
    matrix(c(1, 2, 3,
             2, 3, 4,
             3, 4, 5), nrow = 3, byrow = TRUE)
  )
  expect_equal(out$y, c(4, 5, 6))
})

# ---- Time formatting -------------------------------------------------------

test_that(".fmt_time_hwil picks a sensible unit", {
  expect_equal(.fmt_time_hwil(30),   "30.0 seconds")
  expect_equal(.fmt_time_hwil(120),  "2.0 minutes")
  expect_equal(.fmt_time_hwil(7200), "2.00 hours")
})

# ---- Seed handling ---------------------------------------------------------

test_that(".hwil_set_seed(NULL) leaves the random number stream alone", {
  set.seed(1)
  expected <- runif(1)

  set.seed(1)
  .hwil_set_seed(NULL)
  expect_equal(runif(1), expected)
})

test_that(".hwil_set_seed(seed) seeds the R generator", {
  skip_if_no_torch()

  .hwil_set_seed(5)
  a <- runif(1)
  .hwil_set_seed(5)
  expect_equal(runif(1), a)
})

test_that("HWiL() does not seed the generators by default", {
  expect_true("seed" %in% names(formals(HWiL)))
  expect_null(formals(HWiL)$seed)
})

# ---- Smoothing-parameter checks -------------------------------------------

test_that(".hwil_check_unit accepts NULL and values in (0, 1]", {
  expect_silent(.hwil_check_unit(NULL, "hw_alpha"))
  expect_silent(.hwil_check_unit(0.5, "hw_alpha"))
  expect_silent(.hwil_check_unit(1, "hw_alpha"))
})

test_that(".hwil_check_unit rejects everything else", {
  expect_error(.hwil_check_unit(0, "hw_alpha"),         "hw_alpha")
  expect_error(.hwil_check_unit(1.5, "hw_beta"),        "hw_beta")
  expect_error(.hwil_check_unit(c(0.1, 0.2), "hw_gamma"), "hw_gamma")
  expect_error(.hwil_check_unit("a", "hw_alpha"),       "hw_alpha")
  expect_error(.hwil_check_unit(NA_real_, "hw_alpha"),  "hw_alpha")
})

# ---- Holt-Winters (ETS) fitting -------------------------------------------

hw_series <- function(n = 60) {
  set.seed(11)
  50 + cumsum(rnorm(n, mean = 0.2))
}

test_that(".fit_hw_full selects an ETS model automatically by AIC", {
  skip_if_not_installed("forecast")
  y   <- hw_series()
  res <- .fit_hw_full(y, hw_frequency = 1, mode = "auto",
                      hw_alpha = NULL, hw_beta = NULL, hw_gamma = NULL,
                      hw_seasonal = "none", verbose = FALSE)

  expect_match(res$model_type, "^ETS\\(")
  expect_true(is.finite(res$aic))
  expect_length(res$fitted_vals, length(y))
  expect_false(anyNA(res$fitted_vals))
})

test_that(".fit_hw_full uses the smoothing parameters given by the user", {
  skip_if_not_installed("forecast")
  y   <- hw_series()
  res <- .fit_hw_full(y, hw_frequency = 1, mode = "manual",
                      hw_alpha = 0.3, hw_beta = 0.1, hw_gamma = NULL,
                      hw_seasonal = "none", verbose = FALSE)

  expect_match(res$model_type, ",A,N\\)$")        # additive trend, no season
  expect_equal(res$alpha, 0.3, tolerance = 1e-6)
  expect_equal(res$beta,  0.1, tolerance = 1e-6)
  expect_length(res$fitted_vals, length(y))
})

test_that(".fit_hw_full can fit an additive seasonal model", {
  skip_if_not_installed("forecast")
  set.seed(12)
  y <- 50 + rep(c(2, -1, -2, 1), 20) + cumsum(rnorm(80, 0.1, 0.3))
  res <- .fit_hw_full(y, hw_frequency = 4, mode = "manual",
                      hw_alpha = NULL, hw_beta = NULL, hw_gamma = NULL,
                      hw_seasonal = "additive", verbose = FALSE)

  expect_match(res$model_type, ",A\\)$")          # additive seasonal component
  expect_length(res$fitted_vals, length(y))
})
