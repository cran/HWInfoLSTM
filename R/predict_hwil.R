# ============================================================
# HWInfoLSTM -- Out-of-Sample Forecasting and Accuracy
# ============================================================

#' @importFrom utils tail
NULL

# Resolve a lambda value to the name used in fit$lambda_results
.hwil_lambda_name <- function(object, lambda) {
  if (is.null(lambda)) return(object$meta$best_lam_nm)
  idx <- which(abs(object$meta$all_lams - lambda) < 1e-8)
  if (length(idx) == 0L)
    stop("lambda not found. Available: ",
         paste(object$meta$all_lams, collapse = ", "))
  object$meta$lam_names[idx[1L]]
}


#' Forecast future values using a fitted HWiL model
#'
#' Generates \code{h}-step-ahead point forecasts by recursive one-step
#' prediction, feeding each forecast back as the next input. No confidence
#' intervals are produced.
#'
#' @details
#' \code{predict(object, h, ...)} is equivalent to
#' \code{predictHWiL(object, h, ...)}. Printing the returned
#' \code{HWiL_forecast} object shows a table of the forecasts.
#'
#' @param object  A fitted \code{HWiL} object.
#' @param h       Number of steps ahead to forecast. Default \code{1}.
#' @param lambda  Lambda value to use. \code{NULL} (default) uses the best
#'                lambda (lowest training RMSE).
#' @param newdata Optional numeric vector of observations that arrived AFTER
#'                training. The starting sequence is updated with these
#'                values before forecasting.
#' @param ...     Ignored.
#'
#' @return An object of class \code{HWiL_forecast}: a list with
#'   \code{forecast}, \code{time_idx}, \code{h}, \code{lambda} and
#'   \code{hw_model}.
#'
#' @examples
#' # Runs only when the libtorch backend is installed (torch::install_torch())
#' if (torch::torch_is_installed()) {
#'   set.seed(1)
#'   y <- cumsum(rnorm(40, 0.5, 1))
#'   fit <- HWiL(y, lag = 3, mode = "manual", hidden_size = 4,
#'               lr = 0.01, epochs = 5, patience = 5, lambda_list = 0.5,
#'               verbose = FALSE, seed = 1)
#'   predictHWiL(fit, h = 6)
#' }
#'
#' @export
predictHWiL <- function(object, h = 1, lambda = NULL, newdata = NULL, ...) {
  if (!inherits(object, "HWiL")) stop("'object' must be of class 'HWiL'.")
  h   <- as.integer(h)
  lag <- object$meta$lag

  nm   <- .hwil_lambda_name(object, lambda)
  mod  <- object$lambda_results[[nm]]$model
  lam  <- object$lambda_results[[nm]]$lambda
  scaler <- object$scaler

  series <- object$data_info$data
  if (!is.null(newdata)) series <- c(series, as.numeric(newdata))
  last_seq <- utils::tail(scaler$scale(series), lag)
  preds_sc <- numeric(h)

  mod$eval()
  for (i in seq_len(h)) {
    inp_t <- torch::torch_tensor(array(last_seq, dim = c(1L, lag, 1L)),
                                 dtype = torch::torch_float())
    p_sc <- torch::with_no_grad({
      as.numeric(mod(inp_t)$detach()$reshape(list(1L)))
    })
    preds_sc[i] <- p_sc
    last_seq    <- c(last_seq[-1L], p_sc)
  }

  structure(
    list(
      forecast = scaler$unscale(preds_sc),
      time_idx = length(series) + seq_len(h),
      h        = h,
      lambda   = lam,
      hw_model = object$hw_info$model_type
    ),
    class = "HWiL_forecast"
  )
}


# print() method for a forecast (documented under ?predictHWiL)
#' @noRd
#' @export
print.HWiL_forecast <- function(x, ...) {
  cat(sprintf("\nHWiL Forecast  (h = %d | lambda = %s | ETS: %s)\n\n",
              x$h, format(x$lambda), x$hw_model))
  df <- data.frame(
    Step     = seq_len(x$h),
    Time     = x$time_idx,
    Forecast = round(x$forecast, 4),
    stringsAsFactors = FALSE
  )
  print(df, row.names = FALSE)
  invisible(x)
}


#' Out-of-sample accuracy of HWiL forecasts against actual values
#'
#' Forecasts \code{length(actual)} steps ahead from the end of the training
#' data and compares the forecasts with the values that actually arrived.
#'
#' @param fit    A fitted \code{HWiL} object.
#' @param actual Numeric vector of actual observations AFTER the training
#'               data (the horizon is \code{length(actual)}).
#' @param lambda Lambda value to use. \code{NULL} (default) = best lambda.
#' @param verbose Logical. If \code{TRUE} (default), a formatted accuracy
#'               report is printed to the console. Set to \code{FALSE} to
#'               suppress all console output and only receive the returned
#'               data frame.
#'
#' @return Invisibly, a data frame with \code{Lambda}, \code{h}, \code{RMSE},
#'   \code{MAE}, \code{SMAPE}, \code{MAPE}. A step-by-step table
#'   (Actual, Forecast, Error, Abs_Error) is attached as attribute
#'   \code{"comparison"}. If \code{verbose = TRUE}, a formatted summary is
#'   also printed.
#'
#' @examples
#' # Runs only when the libtorch backend is installed (torch::install_torch())
#' if (torch::torch_is_installed()) {
#'   set.seed(1)
#'   y <- cumsum(rnorm(40, 0.5, 1))
#'   fit <- HWiL(y, lag = 3, mode = "manual", hidden_size = 4,
#'               lr = 0.01, epochs = 5, patience = 5, lambda_list = 0.5,
#'               verbose = FALSE, seed = 1)
#'   future <- tail(y, 1) + cumsum(rnorm(6, 0.5, 1))
#'   acc <- AccuracyHWiL(fit, actual = future)
#'   attr(acc, "comparison")
#'
#'   # no console report, only the returned data frame
#'   AccuracyHWiL(fit, actual = future, verbose = FALSE)
#' }
#'
#' @export
AccuracyHWiL <- function(fit, actual, lambda = NULL, verbose = TRUE) {
  if (!inherits(fit, "HWiL")) stop("'fit' must be of class 'HWiL'.")
  if (missing(actual)) stop("'actual' (observed future values) is required.")
  actual <- as.numeric(actual)
  h      <- length(actual)

  fc   <- predictHWiL(fit, h = h, lambda = lambda)
  pred <- fc$forecast

  err   <- actual - pred
  rmse  <- sqrt(mean(err^2))
  mae   <- mean(abs(err))
  denom <- abs(actual) + abs(pred)
  mask  <- denom != 0
  smape <- if (any(mask)) mean(2 * abs(err[mask]) / denom[mask]) * 100 else 0
  nz    <- actual != 0
  mape  <- if (any(nz)) mean(abs(err[nz] / actual[nz])) * 100 else NA_real_

  if (verbose) {
    cat("\n=== AccuracyHWiL -- Out-of-Sample Accuracy ===\n")
    cat(sprintf("  Lambda   : %s\n", format(fc$lambda)))
    cat(sprintf("  Horizon  : %d steps\n", h))
    cat(sprintf("  RMSE     : %.6f\n", rmse))
    cat(sprintf("  MAE      : %.6f\n", mae))
    cat(sprintf("  SMAPE    : %.4f%%\n", smape))
    if (!is.na(mape)) cat(sprintf("  MAPE     : %.4f%%\n", mape))
    cat("==============================================\n\n")
  }

  df <- data.frame(
    Lambda = fc$lambda, h = h,
    RMSE   = round(rmse, 6), MAE = round(mae, 6),
    SMAPE  = round(smape, 4),
    MAPE   = if (!is.na(mape)) round(mape, 4) else NA_real_
  )
  attr(df, "comparison") <- data.frame(
    Step      = seq_len(h),
    Actual    = round(actual, 4),
    Forecast  = round(pred, 4),
    Error     = round(err, 4),
    Abs_Error = round(abs(err), 4)
  )
  invisible(df)
}
