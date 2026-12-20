# ============================================================
# HWInfoLSTM -- S3 Methods: print, summary, plot, predict
# ============================================================

utils::globalVariables(c("Epoch", "Loss", "Type", "Lambda", "self"))

# print() method for a fitted HWiL object (documented under ?HWiL)
#' @noRd
#' @export
print.HWiL <- function(x, ...) {
  cat("\n=== HWiL: Holt-Winters Informed LSTM ===\n")
  cat(sprintf("Mode        : %s\n",    toupper(x$meta$mode)))
  cat(sprintf("ETS Model   : %s  (AIC = %.4f)\n",
              x$hw_info$model_type, x$hw_info$aic))
  cat(sprintf("Lag         : %d\n",    x$meta$lag))
  cat(sprintf("Best Lambda : %.1f\n",  x$best_lambda))
  cat(sprintf("RMSE        : %.4f\n",  x$metrics["RMSE"]))
  cat(sprintf("MAE         : %.4f\n",  x$metrics["MAE"]))
  cat(sprintf("SMAPE       : %.2f%%\n",x$metrics["SMAPE"]))
  cat(sprintf("Train Time  : %s\n",    x$train_time))
  invisible(x)
}


# summary() method for a fitted HWiL object (documented under ?HWiL)
#' @noRd
#' @export
summary.HWiL <- function(object, ...) {
  x <- object
  cat("\n=== HWiL Summary ===\n\n")

  cat("-- Holt-Winters (ETS) Model --\n")
  cat(sprintf("  Model     : %s\n", x$hw_info$model_type))
  cat(sprintf("  AIC       : %.4f\n", x$hw_info$aic))
  alpha_v <- x$hw_info$alpha
  beta_v  <- x$hw_info$beta
  gamma_v <- x$hw_info$gamma
  cat(sprintf("  alpha     : %s\n",
              if (!is.na(alpha_v)) round(alpha_v, 4) else "N/A"))
  cat(sprintf("  beta      : %s\n",
              if (!is.na(beta_v))  round(beta_v,  4) else "N/A"))
  cat(sprintf("  gamma     : %s\n",
              if (!is.na(gamma_v)) round(gamma_v, 4) else "N/A"))
  cat(sprintf("  Frequency : %d\n", x$hw_info$frequency))
  cat("\n")

  cat("-- LSTM Hyperparameters (Best) --\n")
  cat(sprintf("  hidden    : %d\n",    x$best_hp$hidden))
  cat(sprintf("  layers    : %d\n",    x$best_hp$layers))
  cat(sprintf("  lr        : %.5f\n",  x$best_hp$lr))
  cat(sprintf("  dropout   : %.2f\n",  x$best_hp$dropout))
  cat("\n")

  cat("-- Training Results by Lambda --\n")
  lam_df <- do.call(rbind, lapply(seq_along(x$meta$all_lams), function(i) {
    r <- x$lambda_results[[i]]
    data.frame(
      Lambda = x$meta$all_lams[i],
      RMSE   = round(r$tr_rmse,  4),
      MAE    = round(r$tr_mae,   4),
      SMAPE  = round(r$tr_smape, 2),
      stringsAsFactors = FALSE
    )
  }))
  lam_df$Best <- ifelse(lam_df$Lambda == x$best_lambda, "<-- Best", "")
  print(lam_df, row.names = FALSE)
  cat("\n")

  cat("-- Best Model --\n")
  cat(sprintf("  Lambda      : %.1f\n",  x$best_lambda))
  cat(sprintf("  RMSE        : %.4f\n",  x$metrics["RMSE"]))
  cat(sprintf("  MAE         : %.4f\n",  x$metrics["MAE"]))
  cat(sprintf("  MAPE        : %.2f%%\n",x$metrics["MAPE"]))
  cat(sprintf("  SMAPE       : %.2f%%\n",x$metrics["SMAPE"]))
  cat(sprintf("  Train Time  : %s\n",    x$train_time))
  cat(sprintf("  N           : %d\n",    x$meta$N))
  cat(sprintf("  Lag         : %d\n",    x$meta$lag))
  invisible(x)
}


# plot() method: calls plotHWiL() (documented under ?plotHWiL)
#' @noRd
#' @export
plot.HWiL <- function(x, ...) {
  plotHWiL(x, ...)
}


# predict() method: calls predictHWiL() (documented under ?predictHWiL)
#' @noRd
#' @export
predict.HWiL <- function(object, h = 1, ...) {
  predictHWiL(object, h = h, ...)
}


# Training accuracy metrics for a HWiL model (internal helper)
accuracy.HWiL <- function(x, ...) {
  data.frame(
    Metric = c("RMSE", "MAE", "MAPE (%)", "SMAPE (%)"),
    Value  = unname(x$metrics[c("RMSE", "MAE", "MAPE", "SMAPE")]),
    stringsAsFactors = FALSE
  )
}
