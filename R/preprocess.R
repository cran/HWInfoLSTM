# ============================================================
# HWInfoLSTM -- Preprocessing Utilities
# ============================================================

#' @importFrom stats approx
#' @importFrom utils tail head
NULL

# Linear interpolation for missing values
.hwil_interp <- function(x) {
  n <- length(x)
  if (is.na(x[1L])) x[1L] <- x[which(!is.na(x))[1L]]
  if (is.na(x[n]))  x[n]  <- x[utils::tail(which(!is.na(x)), 1L)]
  idx <- seq_len(n)
  stats::approx(idx[!is.na(x)], x[!is.na(x)], xout = idx)$y
}

# Min-Max scaler (fitted on data, applied to both data and hw_fitted)
.hwil_make_scaler <- function(x) {
  mn  <- min(x, na.rm = TRUE)
  mx  <- max(x, na.rm = TRUE)
  rng <- max(mx - mn, 1e-12)
  list(
    scale   = function(v) (v - mn) / rng,
    unscale = function(v) v * rng + mn,
    min = mn, max = mx, range = rng
  )
}

# Build (X, y) supervised sequences of length lag
.hwil_make_sequences <- function(x, lag) {
  n <- length(x)
  X <- matrix(NA_real_, nrow = n - lag, ncol = lag)
  y <- numeric(n - lag)
  for (i in seq_len(n - lag)) {
    X[i, ] <- x[i:(i + lag - 1L)]
    y[i]   <- x[i + lag]
  }
  list(X = X, y = y)
}

# Full preprocessing: scale, sequences, tensors, 80/20 internal split
.hwil_preprocess_full <- function(data, hw_fitted, lag, batch_size) {
  N <- length(data)

  # Scale both series by data range so guidance is on same scale
  scaler  <- .hwil_make_scaler(data)
  sc_data <- scaler$scale(data)
  sc_hw   <- scaler$scale(hw_fitted)

  # Supervised sequences from scaled data
  seqs  <- .hwil_make_sequences(sc_data, lag)
  X_all <- seqs$X
  y_all <- seqs$y
  n_seq <- nrow(X_all)

  # Guidance: y_HW[i] aligns with y[i], i.e. hw_fitted[lag + i]
  guide <- sc_hw[(lag + 1L):N]      # length n_seq

  # 80% train / 20% val (internal, for early stopping)
  n_tr  <- floor(n_seq * 0.8)
  n_val <- n_seq - n_tr

  X_tr      <- X_all[seq_len(n_tr), , drop = FALSE]
  y_tr      <- y_all[seq_len(n_tr)]
  guide_tr  <- guide[seq_len(n_tr)]

  X_val <- X_all[(n_tr + 1L):n_seq, , drop = FALSE]
  y_val <- y_all[(n_tr + 1L):n_seq]

  BATCH <- min(batch_size, n_tr)

  # Helper: 3-D tensor (batch, seq, 1)
  to3d <- function(m) {
    arr <- array(m, dim = c(nrow(m), ncol(m), 1L))
    torch::torch_tensor(arr, dtype = torch::torch_float())
  }
  tocol <- function(v) {
    torch::torch_tensor(matrix(v, ncol = 1L), dtype = torch::torch_float())
  }

  list(
    scaler   = scaler,
    BATCH    = BATCH,
    n_tr     = n_tr,
    n_val    = n_val,
    n_seq    = n_seq,
    X_tr     = X_tr,   y_tr     = y_tr,  guide_tr  = guide_tr,
    X_val    = X_val,  y_val    = y_val,
    X_all    = X_all,  y_all    = y_all,
    guide    = guide,
    Xtr_t    = to3d(X_tr),   ytr_t    = tocol(y_tr),
    guide_t  = tocol(guide_tr),
    Xval_t   = to3d(X_val),  yval_t   = tocol(y_val),
    Xfull_t  = to3d(X_all),  yfull_t  = tocol(y_all)
  )
}
