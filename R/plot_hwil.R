# ============================================================
# HWInfoLSTM -- Plotting Functions
# ============================================================

#' @importFrom utils tail
#' @importFrom stats median
NULL

utils::globalVariables(c("time_idx", "value", "Series",
                          "forecast", "Lambda", "RMSE", "Best"))

`%||%` <- function(a, b) if (!is.null(a)) a else b


#' Plot actual, fitted and forecast values for a fitted HWiL model
#'
#' Shows the full actual series (dark), the in-sample fitted values (blue)
#' and the \code{h}-step-ahead forecast (red). If \code{actual} (the values
#' observed after training) is supplied, it is overlaid in green so the
#' forecast can be judged visually.
#'
#' @details
#' \code{plot(x, ...)} on a fitted \code{HWiL} object is equivalent to
#' \code{plotHWiL(x, ...)}.
#'
#' @param x       A fitted \code{HWiL} object.
#' @param h       Forecast horizon. Default \code{12}. If \code{actual} is
#'                supplied and \code{h} is smaller, \code{h} is extended to
#'                \code{length(actual)}.
#' @param lambda  Lambda value to use. \code{NULL} = best lambda.
#' @param actual  Optional numeric vector of observations after the training
#'                data, drawn as the green "Actual (Future)" line.
#' @param newdata Optional new observations to append before forecasting.
#' @param title   Optional plot title.
#' @param n_hist  Show only the last \code{n_hist} in-sample points.
#' @param date    Optional Date/POSIXct vector for the training data (same
#'                length as the data). Defaults to the date stored in the
#'                object; if not a date, a numeric time index is used.
#' @param ...     Ignored.
#'
#' @return A \code{ggplot2} object (printed, and returned invisibly).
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
#'   plotHWiL(fit, h = 6, actual = future)
#' }
#'
#' @export
plotHWiL <- function(x, h = 12, lambda = NULL, actual = NULL,
                     newdata = NULL, title = NULL, n_hist = NULL,
                     date = NULL, ...) {
  if (!inherits(x, "HWiL")) stop("'x' must be of class 'HWiL'.")

  if (!is.null(actual)) h <- max(as.integer(h), length(actual))
  nm  <- .hwil_lambda_name(x, lambda)
  rd  <- x$lambda_results[[nm]]
  lam_label <- format(rd$lambda)

  tr_act  <- rd$tr_actuals
  tr_pred <- rd$tr_preds
  n_tr    <- length(tr_act)
  lag     <- x$meta$lag
  N       <- x$meta$N + length(newdata)
  start_i <- lag + 1L
  end_i   <- start_i + n_tr - 1L

  if (!is.null(n_hist) && n_hist < n_tr) {
    keep    <- (n_tr - n_hist + 1L):n_tr
    tr_act  <- tr_act[keep]
    tr_pred <- tr_pred[keep]
    start_i <- end_i - n_hist + 1L
  }
  t_idx <- start_i:end_i

  fc <- predictHWiL(x, h = h, lambda = lambda, newdata = newdata)

  # ---- x-axis: dates if available, otherwise numeric index ----
  dts <- date %||% x$data_info$date
  use_time <- !is.null(dts) && inherits(dts, c("Date", "POSIXct")) &&
              length(dts) == x$meta$N
  if (use_time) {
    dts <- as.Date(dts)
    gap <- as.numeric(stats::median(diff(as.numeric(dts))))
    ext <- dts[length(dts)] + round(seq_len(N - x$meta$N + h) * gap)
    all_dates <- c(dts, ext)
    xs_hist <- all_dates[t_idx]
    xs_fc   <- all_dates[N + seq_len(h)]
    xs_act  <- if (!is.null(actual)) all_dates[N + seq_along(actual)]
    vline_x <- as.numeric(all_dates[N])
    vline_a <- all_dates[N]
  } else {
    xs_hist <- t_idx
    xs_fc   <- fc$time_idx
    xs_act  <- if (!is.null(actual)) N + seq_along(actual)
    vline_x <- N
    vline_a <- N
  }

  df_actual <- data.frame(time_idx = xs_hist, value = tr_act,
                          Series = "Actual (Full Data)")
  df_pred   <- data.frame(time_idx = xs_hist, value = tr_pred,
                          Series = "Predicted (In-sample)")
  fc_df     <- data.frame(time_idx = xs_fc, forecast = fc$forecast)

  cols <- c("Actual (Full Data)"    = "#1B2A38",
            "Predicted (In-sample)" = "#2E86DE",
            "Forecast"              = "#E63946",
            "Actual (Future)"       = "#1DB954")

  p <- ggplot2::ggplot() +
    ggplot2::geom_line(data = df_actual,
      ggplot2::aes(x = time_idx, y = value, colour = Series),
      linewidth = 0.9, lineend = "round") +
    ggplot2::geom_line(data = df_pred,
      ggplot2::aes(x = time_idx, y = value, colour = Series),
      linewidth = 0.9, lineend = "round") +
    ggplot2::geom_line(data = fc_df,
      ggplot2::aes(x = time_idx, y = forecast, colour = "Forecast"),
      linewidth = 1.2, lineend = "round") +
    ggplot2::geom_vline(xintercept = vline_x, linetype = "dashed",
                        colour = "grey50", linewidth = 0.6) +
    ggplot2::annotate("text", x = vline_a, y = Inf, label = " Forecast",
                      hjust = 0, vjust = 1.5, size = 3, colour = "grey40") +
    ggplot2::scale_colour_manual(values = cols, name = "Series") +
    ggplot2::labs(
      title = title %||% sprintf(
        "HWiL - Actual vs Predicted + %d-Step Forecast  [ETS: %s | lambda=%s]",
        h, x$hw_info$model_type, lam_label),
      x = if (use_time) "Date" else "Time Index",
      y = "Value",
      caption = if (!is.null(actual))
        "Dark=Actual  Blue=Predicted  Red=Forecast  Green=Actual (future)"
      else
        "Dark=Actual (full data)  Blue=Predicted (in-sample)  Red=Forecast"
    ) +
    hwil_theme()

  if (!is.null(actual)) {
    act_df <- data.frame(time_idx = xs_act, value = as.numeric(actual),
                         Series = "Actual (Future)")
    p <- p +
      ggplot2::geom_line(data = act_df,
        ggplot2::aes(x = time_idx, y = value, colour = Series),
        linewidth = 0.95, lineend = "round") +
      ggplot2::geom_point(data = act_df,
        ggplot2::aes(x = time_idx, y = value),
        colour = "#1DB954", size = 2)
  }

  print(p)
  invisible(p)
}


#' Plot training RMSE by lambda (bar chart)
#'
#' Bar chart of training RMSE for the standard LSTM (lambda = 0) and every
#' lambda in the grid. The best lambda (lowest training RMSE) is the gold bar.
#'
#' @param x     A fitted \code{HWiL} object.
#' @param title Optional plot title.
#'
#' @return A \code{ggplot2} object (printed, and returned invisibly).
#'
#' @examples
#' # Runs only when the libtorch backend is installed (torch::install_torch())
#' if (torch::torch_is_installed()) {
#'   set.seed(1)
#'   y <- cumsum(rnorm(40, 0.5, 1))
#'   fit <- HWiL(y, lag = 3, mode = "manual", hidden_size = 4,
#'               lr = 0.01, epochs = 5, patience = 5, lambda_list = 0.5,
#'               verbose = FALSE, seed = 1)
#'   plotlambda_hwil(fit)
#' }
#'
#' @export
plotlambda_hwil <- function(x, title = NULL) {
  if (!inherits(x, "HWiL")) stop("'x' must be of class 'HWiL'.")

  all_lams  <- x$meta$all_lams
  lam_names <- names(x$lambda_results)
  rmse_vals <- sapply(lam_names, function(nm) x$lambda_results[[nm]]$tr_rmse)
  lam_lab   <- ifelse(all_lams == 0, "Std\n(0)", as.character(all_lams))

  df <- data.frame(
    Lambda = factor(lam_lab, levels = lam_lab),
    RMSE   = as.numeric(rmse_vals),
    Best   = lam_names == x$meta$best_lam_nm,
    stringsAsFactors = FALSE
  )
  best_rmse <- min(df$RMSE)

  p <- ggplot2::ggplot(df, ggplot2::aes(x = Lambda, y = RMSE, fill = Best)) +
    ggplot2::geom_col(alpha = 0.9, width = 0.35,
                      colour = "white", linewidth = 0.3) +
    ggplot2::scale_fill_manual(
      values = c("FALSE" = "#2E86DE", "TRUE" = "#F4B400"), guide = "none") +
    ggplot2::geom_hline(yintercept = best_rmse, linetype = "dashed",
                        colour = "#E74C3C", linewidth = 0.7) +
    ggplot2::geom_text(
      ggplot2::aes(label = format(round(RMSE, 4), scientific = FALSE)),
      vjust = -0.4, size = 2.8, colour = "grey30") +
    ggplot2::coord_cartesian(
      ylim = c(min(df$RMSE) * 0.985, max(df$RMSE) * 1.03)) +
    ggplot2::labs(
      title   = title %||% "HWiL - Training RMSE by Lambda",
      x       = "Lambda",
      y       = "Training RMSE",
      caption = "Red dashed = minimum RMSE  |  Gold bar = best lambda"
    ) +
    hwil_theme() +
    ggplot2::theme(panel.grid.major.x = ggplot2::element_blank())

  print(p)
  invisible(p)
}


# Minimal ggplot2 theme used by the HWiL plots (internal)
hwil_theme <- function() {
  ggplot2::theme_minimal(base_size = 12) +
    ggplot2::theme(
      plot.title       = ggplot2::element_text(face = "bold", size = 13),
      panel.grid.minor = ggplot2::element_blank(),
      legend.position  = "bottom"
    )
}
