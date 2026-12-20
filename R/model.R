# ============================================================
# HWInfoLSTM -- LSTM Architecture and Composite Loss
# ============================================================

# Top-level class generator -- MUST be at top level so torch 0.12.x
# registers the initialize/forward methods correctly (same pattern as GINN).
.HWiLLSTM <- torch::nn_module(
  "HWiLLSTM",
  initialize = function(hidden_size = 32L, num_layers = 1L, dropout = 0.0) {
    self$lstm <- torch::nn_lstm(
      input_size  = 1L,
      hidden_size = hidden_size,
      num_layers  = num_layers,
      batch_first = TRUE,
      dropout     = if (num_layers > 1L) dropout else 0.0
    )
    self$fc <- torch::nn_linear(hidden_size, 1L)
  },
  forward = function(x) {
    out_list <- self$lstm(x)
    out      <- out_list[[1L]]
    last     <- out$select(2L, out$shape[2] - 1L)   # last timestep: (batch, hidden)
    self$fc(last)
  }
)

# Convenience factory -- calls the top-level generator with coerced args.
.hwil_lstm_model <- function(hidden_size = 32L, num_layers = 1L, dropout = 0.0) {
  .HWiLLSTM(
    hidden_size = as.integer(hidden_size),
    num_layers  = as.integer(num_layers),
    dropout     = as.double(dropout)
  )
}


# Composite Holt-Winters Informed Loss
#   Loss = (1 - lambda) * MSE(y_hat, y) + lambda * MSE(y_hat, y_HW)
#   lambda = 0  =>  standard LSTM (no HW guidance)
#   lambda = 1  =>  pure HW guidance (no ground-truth MSE term)
.hwil_loss <- function(y_pred, y_true, y_hw, lambda) {
  mse_fn    <- torch::nn_mse_loss()
  loss_lstm <- mse_fn(y_pred, y_true)
  loss_hw   <- mse_fn(y_pred, y_hw)
  total     <- (1 - lambda) * loss_lstm + lambda * loss_hw
  list(total = total, lstm = loss_lstm, hw = loss_hw)
}
