# ============================================================
# HWInfoLSTM -- Holt-Winters (ETS) Fitting
# ============================================================

#' @importFrom forecast ets
#' @importFrom stats fitted ts
NULL

# ------------------------------------------------------------------
# Auto mode: select best ETS model by AIC using forecast::ets()
# Manual mode: user supplies alpha, beta, gamma, seasonal type
# ------------------------------------------------------------------
.fit_hw_full <- function(data, hw_frequency, mode,
                          hw_alpha, hw_beta, hw_gamma, hw_seasonal,
                          verbose) {

  y_ts <- stats::ts(data, frequency = hw_frequency)

  if (mode == "auto") {
    if (verbose) cli::cli_alert_info("[HW] Auto-selecting ETS model by AIC ...")
    fit        <- forecast::ets(y_ts, model = "ZZZ")
    model_type <- fit$method
    aic_val    <- fit$aic
    if (verbose)
      cli::cli_alert_success("[HW] Selected: {model_type}  AIC={round(aic_val, 4)}")

  } else {
    # Build the ETS model string (error, trend, season). A supplied beta
    # fixes an additive trend; otherwise the trend is chosen by AIC ("Z").
    season_chr <- switch(
      hw_seasonal,
      "additive"       = "A",
      "multiplicative" = "M",
      "N"
    )
    trend_chr <- if (!is.null(hw_beta)) "A" else "Z"
    model_str <- paste0("Z", trend_chr, season_chr)
    fit_args <- list(y = y_ts, model = model_str)
    if (!is.null(hw_alpha)) fit_args$alpha <- hw_alpha
    if (!is.null(hw_beta)) {
      fit_args$beta   <- hw_beta
      fit_args$damped <- FALSE   # keep a plain (undamped) additive trend
    }
    if (!is.null(hw_gamma) && hw_seasonal != "none") fit_args$gamma <- hw_gamma
    fit        <- do.call(forecast::ets, fit_args)
    model_type <- fit$method
    aic_val    <- fit$aic
    if (verbose)
      cli::cli_alert_success("[HW] Manual model: {model_type}  AIC={round(aic_val, 4)}")
  }

  # In-sample fitted values (guidance signal)
  fitted_vals <- as.numeric(stats::fitted(fit))

  # Fill any NAs at initialisation with the series mean
  if (any(is.na(fitted_vals))) {
    fill <- mean(fitted_vals, na.rm = TRUE)
    if (is.nan(fill) || is.na(fill)) fill <- mean(data, na.rm = TRUE)
    fitted_vals[is.na(fitted_vals)] <- fill
  }

  # Extract smoothing parameters
  par_names  <- names(fit$par)
  get_par    <- function(nm, fixed = NULL) {
    if (nm %in% par_names) {
      unname(fit$par[nm])
    } else if (mode == "manual" && !is.null(fixed)) {
      fixed                      # user-fixed value, not re-estimated
    } else {
      NA_real_
    }
  }

  list(
    fit         = fit,
    fitted_vals = fitted_vals,
    model_type  = model_type,
    aic         = aic_val,
    alpha       = get_par("alpha", hw_alpha),
    beta        = get_par("beta",  hw_beta),
    gamma       = get_par("gamma", if (hw_seasonal != "none") hw_gamma)
  )
}
