# ============================================================
# HWInfoLSTM -- Main Entry Point
# ============================================================

.fmt_time_hwil <- function(secs) {
  if (secs < 60) {
    sprintf("%.1f seconds", secs)
  } else if (secs < 3600) {
    sprintf("%.1f minutes", secs / 60)
  } else {
    sprintf("%.2f hours", secs / 3600)
  }
}


# Seed the R and torch generators only when the user asks for it.
.hwil_set_seed <- function(seed) {
  if (!is.null(seed)) {
    set.seed(seed)
    torch::torch_manual_seed(seed)
  }
  invisible(NULL)
}

# A smoothing parameter must be NULL or a single number in (0, 1].
.hwil_check_unit <- function(x, name) {
  if (!is.null(x) &&
      (!is.numeric(x) || length(x) != 1L || is.na(x) || x <= 0 || x > 1))
    stop(sprintf("'%s' must be NULL or a single number in (0, 1].", name))
  invisible(NULL)
}


#' Holt-Winters Informed LSTM (HWiL)
#'
#' Trains a Long Short-Term Memory (LSTM) network on a time series using a
#' composite loss function that blends the standard mean squared error (MSE)
#' with a loss guided by a Holt-Winters (ETS, error-trend-seasonal) model.
#'
#' @details
#' The composite loss is
#'
#' \preformatted{
#'   Loss = (1 - lambda) * MSE(y_hat, y) + lambda * MSE(y_hat, y_HW)
#' }
#'
#' The Holt-Winters (ETS) model is either selected automatically by the
#' Akaike information criterion (AIC) (\code{mode = "auto"}) or specified
#' manually (\code{mode = "manual"}). All training uses the full data set; an
#' internal 80/20 split provides a validation set for early stopping only.
#' The best lambda is chosen by training RMSE.
#'
#' The returned object has methods for the usual generics:
#' \code{print(fit)} gives a short report; \code{summary(fit)} gives a
#' detailed report (selected Holt-Winters model and smoothing parameters,
#' LSTM hyperparameters and the results for every lambda);
#' \code{plot(fit)} and \code{predict(fit)} are equivalent to
#' \code{\link{plotHWiL}} and \code{\link{predictHWiL}}.
#'
#' @param data         Numeric vector of the time series.
#' @param date         Optional date/POSIXct vector for axis labels.
#' @param lag          Look-back window (sequence length). \strong{Required -- no default.}
#' @param mode         \code{"auto"}: AIC-based ETS model selection (default).
#'                     \code{"manual"}: user supplies smoothing parameters.
#'
#' @param hw_frequency Seasonal period for ETS (12 = monthly, 4 = quarterly,
#'                     1 = non-seasonal). Default \code{1}. A seasonal model
#'                     needs a value of at least 2.
#' @param hw_alpha     Level smoothing (0, 1]. Used in \code{"manual"} mode.
#'                     \code{NULL} means ETS estimates it.
#' @param hw_beta      Trend smoothing (0, 1]. Used in \code{"manual"} mode.
#'                     If supplied, an additive trend is fitted with this
#'                     smoothing value; \code{NULL} lets ETS choose and
#'                     estimate the trend by AIC.
#' @param hw_gamma     Seasonal smoothing (0, 1]. Used in \code{"manual"} mode
#'                     when \code{hw_seasonal != "none"}. \code{NULL} = estimated.
#' @param hw_seasonal  Seasonal component type for manual mode:
#'                     \code{"none"} (default), \code{"additive"}, or
#'                     \code{"multiplicative"}.
#'
#' @param hidden_size  LSTM hidden units (manual LSTM mode). Default 32.
#' @param num_layers   Stacked LSTM layers (manual LSTM mode). Default 1.
#' @param lr           Learning rate (manual LSTM mode). Default 0.001.
#' @param dropout      Dropout rate (manual LSTM mode). Default 0.0.
#'
#' @param epochs       Maximum training epochs. Default 500.
#' @param patience     Early-stopping patience (validation loss). Default 30.
#' @param tune_epochs  Epochs per grid-search combination. Default 50.
#' @param batch_size   Mini-batch size. Default 16.
#'
#' @param lambda_list  Lambda values in (0, 1] to evaluate. Default
#'                     \code{seq(0.1, 0.9, 0.1)}. A standard LSTM (lambda = 0,
#'                     no HW guidance) is always trained as well.
#'
#' @param hidden_grid   Hidden-unit candidates (auto LSTM tuning).
#'                      Default \code{c(8, 16, 32, 64)}.
#' @param layers_grid   Layer-count candidates (auto LSTM tuning).
#'                      Default \code{c(1, 2)}.
#' @param lr_grid       Learning-rate candidates (auto LSTM tuning).
#'                      Default \code{c(0.001, 0.003, 0.01)}.
#' @param dropout_grid  Dropout candidates (auto LSTM tuning).
#'                      Default \code{c(0.0, 0.1, 0.2)}.
#'
#' @param verbose      Print progress messages. Default \code{TRUE}.
#' @param seed         Optional integer seed. If supplied, both the R and the
#'                     torch random number generators are seeded at the start
#'                     (and before each model is trained) so that results are
#'                     reproducible. The default \code{NULL} leaves the random
#'                     number generators untouched; call \code{set.seed()} and
#'                     \code{torch::torch_manual_seed()} yourself if you need
#'                     reproducibility. Note that a supplied seed changes the
#'                     state of R's global random number generator.
#'
#' @return An S3 object of class \code{"HWiL"} with components:
#' \describe{
#'   \item{predictions}{Data frame: \code{Actual}, \code{Predicted} for best lambda.}
#'   \item{metrics}{Named vector: RMSE, MAE, MAPE (\%), SMAPE (\%) for best lambda.}
#'   \item{loss_history}{Data frame: Epoch, Total_Loss, LSTM_Loss, HW_Guided_Loss.}
#'   \item{lambda_results}{Named list of per-lambda training results.}
#'   \item{best_lambda}{Lambda value selected by minimum training RMSE.}
#'   \item{hw_info}{List: model_type, AIC, alpha, beta, gamma, frequency, fitted values.}
#'   \item{scaler}{Min-max scaler (scale / unscale functions).}
#'   \item{best_hp}{Best LSTM hyperparameters.}
#'   \item{tuning_log}{Grid-search results (auto mode only).}
#'   \item{train_time}{Formatted total training time string.}
#'   \item{meta}{Settings used during training.}
#'   \item{data_info}{Original data, lag, date, N.}
#' }
#'
#' @examples
#' # Small toy example (about a second)
#' # Runs only when the libtorch backend is installed (torch::install_torch())
#' if (torch::torch_is_installed()) {
#'   set.seed(1)
#'   y <- cumsum(rnorm(40, 0.5, 1))
#'   fit <- HWiL(y, lag = 3, mode = "manual", hidden_size = 4,
#'               lr = 0.01, epochs = 5, patience = 5, lambda_list = 0.5,
#'               verbose = FALSE, seed = 1)
#'   print(fit)
#'   summary(fit)
#'   predictHWiL(fit, h = 6)
#'   fit$hw_info$model_type   # Holt-Winters (ETS) model that guided the LSTM
#' }
#'
#' \donttest{
#' if (torch::torch_is_installed()) {
#'   set.seed(42)
#'   y <- cumsum(rnorm(60, mean = 0.5))
#'
#'   # Auto mode -- ETS selected by AIC, small LSTM grid search
#'   fit_auto <- HWiL(data = y, lag = 3, mode = "auto",
#'                    hidden_grid = c(4, 8), layers_grid = 1L,
#'                    lr_grid = 0.01, dropout_grid = 0,
#'                    tune_epochs = 2, epochs = 5, patience = 3,
#'                    lambda_list = c(0.3, 0.7), verbose = FALSE, seed = 1)
#'   summary(fit_auto)
#'
#'   # Manual mode -- user specifies the smoothing parameters
#'   fit2 <- HWiL(data = y, lag = 3, mode = "manual",
#'                hw_alpha = 0.3, hw_beta = 0.1, hw_seasonal = "none",
#'                hidden_size = 4, num_layers = 1, lr = 0.01,
#'                epochs = 5, patience = 3,
#'                lambda_list = c(0.3, 0.7), verbose = FALSE, seed = 1)
#'   summary(fit2)
#' }
#' }
#'
#' @export
HWiL <- function(
  data,
  date          = NULL,
  lag,

  mode          = c("auto", "manual"),

  # Holt-Winters (ETS) parameters
  hw_frequency  = 1L,
  hw_alpha      = NULL,
  hw_beta       = NULL,
  hw_gamma      = NULL,
  hw_seasonal   = c("none", "additive", "multiplicative"),

  # LSTM manual hyperparameters
  hidden_size   = 32L,
  num_layers    = 1L,
  lr            = 0.001,
  dropout       = 0.0,

  # Training control
  epochs        = 500L,
  patience      = 30L,
  tune_epochs   = 50L,
  batch_size    = 16L,

  # Lambda grid
  lambda_list   = seq(0.1, 0.9, 0.1),

  # Auto LSTM tuning grids
  hidden_grid   = c(8L, 16L, 32L, 64L),
  layers_grid   = c(1L, 2L),
  lr_grid       = c(0.001, 0.003, 0.01),
  dropout_grid  = c(0.0, 0.1, 0.2),

  verbose       = TRUE,
  seed          = NULL
) {

  mode        <- match.arg(mode)
  hw_seasonal <- match.arg(hw_seasonal)

  # Validate inputs
  data <- as.numeric(data)
  if (missing(lag)) stop("'lag' is required (look-back window length).")
  lag <- as.integer(lag)
  if (lag < 1L) stop("'lag' must be a positive integer.")

  if (any(is.na(data))) {
    if (verbose) cli::cli_alert_info("Missing values detected -- interpolating.")
    data <- .hwil_interp(data)
  }
  N <- length(data)
  if (N < lag + 10L)
    stop(sprintf("Data too short: need at least %d observations.", lag + 10L))

  if (!is.numeric(lambda_list) || length(lambda_list) < 1L ||
      anyNA(lambda_list) || any(lambda_list <= 0) || any(lambda_list > 1))
    stop("'lambda_list' must contain values in (0, 1].")
  hw_frequency <- as.integer(hw_frequency)
  if (is.na(hw_frequency) || hw_frequency < 1L)
    stop("'hw_frequency' must be a positive integer.")
  if (mode == "manual" && hw_seasonal != "none" && hw_frequency < 2L)
    stop("A seasonal Holt-Winters model needs 'hw_frequency' >= 2.")
  .hwil_check_unit(hw_alpha, "hw_alpha")
  .hwil_check_unit(hw_beta,  "hw_beta")
  .hwil_check_unit(hw_gamma, "hw_gamma")

  .hwil_set_seed(seed)

  if (verbose) {
    cli::cli_h1("HWiL -- Holt-Winters Informed LSTM")
    cli::cli_alert_info("Mode       : {toupper(mode)}")
    cli::cli_alert_info("N          : {N}  |  lag = {lag}")
    cli::cli_alert_info("Lambda     : [{paste(lambda_list, collapse = ', ')}]")
  }

  # ---- Step 1: Fit Holt-Winters (ETS) -------------------------
  if (verbose) cli::cli_h2("Step 1: Holt-Winters (ETS) Fitting")
  hw_res    <- .fit_hw_full(
    data         = data,
    hw_frequency = hw_frequency,
    mode         = mode,
    hw_alpha     = hw_alpha,
    hw_beta      = hw_beta,
    hw_gamma     = hw_gamma,
    hw_seasonal  = hw_seasonal,
    verbose      = verbose
  )
  hw_fitted <- hw_res$fitted_vals   # length N

  # ---- Step 2: Preprocess -------------------------------------
  if (verbose) cli::cli_h2("Step 2: Preprocessing")
  pp <- .hwil_preprocess_full(
    data       = data,
    hw_fitted  = hw_fitted,
    lag        = lag,
    batch_size = batch_size
  )
  if (verbose)
    cli::cli_alert_info(
      "Sequences: {pp$n_seq}  |  Train: {pp$n_tr}  |  Val: {pp$n_val}"
    )

  # ---- Step 3: LSTM Hyperparameter Tuning / Selection --------
  if (mode == "auto") {
    if (verbose) cli::cli_h2("Step 3: Grid Search -- LSTM Hyperparameters")
    tune_out <- .hwil_tune_lstm(
      pp           = pp,
      hidden_grid  = hidden_grid,
      layers_grid  = layers_grid,
      lr_grid      = lr_grid,
      dropout_grid = dropout_grid,
      tune_epochs  = tune_epochs,
      batch_size   = batch_size,
      seed         = seed,
      verbose      = verbose
    )
    best_hp    <- tune_out$best
    tuning_log <- tune_out$log
  } else {
    best_hp    <- list(hidden  = hidden_size, layers = num_layers,
                       lr      = lr,          dropout = dropout)
    tuning_log <- NULL
    if (verbose) {
      cli::cli_h2("Step 3: Manual LSTM Hyperparameters")
      cli::cli_alert_info(
        "hidden={best_hp$hidden}  layers={best_hp$layers}  lr={best_hp$lr}  dropout={best_hp$dropout}"
      )
    }
  }

  # ---- Step 4: Train across lambda values --------------------
  if (verbose)
    cli::cli_h2("Step 4: Training -- Standard LSTM + {length(lambda_list)} lambda values")

  all_lams  <- c(0.0, lambda_list)
  lam_names <- ifelse(all_lams == 0.0, "standard",
                       paste0("lambda_", all_lams))
  lambda_results <- vector("list", length(all_lams))
  names(lambda_results) <- lam_names
  total_time <- 0.0

  for (i in seq_along(all_lams)) {
    lam   <- all_lams[i]
    label <- if (lam == 0.0) "Standard LSTM (lambda=0.0)" else
               sprintf("HWiL (lambda=%.1f)", lam)
    if (verbose) cli::cli_alert_info("[LSTM] {label}")

    .hwil_set_seed(seed)
    res <- .hwil_train_lstm_full(
      pp         = pp,
      best_hp    = best_hp,
      lam        = lam,
      epochs     = epochs,
      patience   = patience,
      batch_size = batch_size,
      seed       = seed,
      verbose    = verbose
    )
    lambda_results[[i]] <- res
    total_time          <- total_time + res$time

    if (verbose)
      cli::cli_alert_success(
        "  RMSE={round(res$tr_rmse, 4)}  MAE={round(res$tr_mae, 4)}  SMAPE={round(res$tr_smape, 2)}%"
      )
  }

  # ---- Best lambda by Training RMSE --------------------------
  tr_rmse_vec <- sapply(lambda_results, function(r) r$tr_rmse)
  best_idx    <- which.min(tr_rmse_vec)
  best_lam_nm <- lam_names[best_idx]
  best_lam    <- all_lams[best_idx]
  best_res    <- lambda_results[[best_idx]]

  if (verbose)
    cli::cli_alert_success(
      "Best lambda: {best_lam}  (Training RMSE = {round(best_res$tr_rmse, 4)})"
    )

  # ---- Build output ------------------------------------------
  out <- structure(
    list(
      predictions    = data.frame(
        Actual    = best_res$tr_actuals,
        Predicted = best_res$tr_preds,
        stringsAsFactors = FALSE
      ),
      metrics        = c(
        RMSE  = round(best_res$tr_rmse,  4),
        MAE   = round(best_res$tr_mae,   4),
        MAPE  = round(best_res$tr_mape,  2),
        SMAPE = round(best_res$tr_smape, 2)
      ),
      loss_history   = best_res$loss_history,
      lambda_results = lambda_results,
      best_lambda    = best_lam,
      hw_info        = list(
        model_type = hw_res$model_type,
        aic        = hw_res$aic,
        alpha      = hw_res$alpha,
        beta       = hw_res$beta,
        gamma      = hw_res$gamma,
        frequency  = hw_frequency,
        fitted     = hw_fitted,
        fit_obj    = hw_res$fit
      ),
      scaler         = pp$scaler,
      best_hp        = best_hp,
      tuning_log     = tuning_log,
      train_time     = .fmt_time_hwil(total_time),
      meta           = list(
        mode        = mode,
        lag         = lag,
        lambda_list = lambda_list,
        all_lams    = all_lams,
        lam_names   = lam_names,
        best_lam_nm = best_lam_nm,
        epochs      = epochs,
        patience    = patience,
        batch_size  = batch_size,
        seed        = seed,
        N           = N
      ),
      data_info      = list(
        data = data,
        date = date,
        lag  = lag,
        N    = N
      )
    ),
    class = "HWiL"
  )

  if (verbose) cli::cli_alert_success("HWiL complete. Best lambda: {best_lam}")
  out
}
