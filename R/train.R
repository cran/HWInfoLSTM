# ============================================================
# HWInfoLSTM -- Hyperparameter Tuning and Training Loop
# ============================================================

# ---- Evaluation (unscaled, RMSE/MAE/MAPE/SMAPE) ------------
.hwil_evaluate_model <- function(model, X_t, y_t, scaler) {
  model$eval()
  preds_sc <- torch::with_no_grad({
    as.numeric(model(X_t)$detach()$reshape(list(-1L)))
  })
  actuals_sc <- as.numeric(y_t$detach()$reshape(list(-1L)))
  preds   <- scaler$unscale(preds_sc)
  actuals <- scaler$unscale(actuals_sc)
  err     <- actuals - preds
  rmse    <- sqrt(mean(err^2))
  mae     <- mean(abs(err))
  smape   <- 100 * mean(2 * abs(err) / (abs(actuals) + abs(preds) + 1e-10))
  mape    <- 100 * mean(abs(err) / (abs(actuals) + 1e-10))
  list(preds = preds, actuals = actuals,
       rmse = rmse, mae = mae, smape = smape, mape = mape)
}


# ---- Grid Search over LSTM hyperparameters -----------------
.hwil_tune_lstm <- function(pp, hidden_grid, layers_grid, lr_grid,
                             dropout_grid, tune_epochs, batch_size,
                             seed, verbose) {

  grid   <- expand.grid(hidden  = hidden_grid,
                         layers  = layers_grid,
                         lr      = lr_grid,
                         dropout = dropout_grid,
                         stringsAsFactors = FALSE)
  n_comb <- nrow(grid)
  if (verbose) cli::cli_alert_info("Grid search: {n_comb} combinations")

  ds <- torch::tensor_dataset(pp$Xtr_t, pp$ytr_t)
  dl <- torch::dataloader(ds, batch_size = pp$BATCH,
                          shuffle = TRUE, drop_last = TRUE)
  log <- vector("list", n_comb)

  for (i in seq_len(n_comb)) {
    h <- grid$hidden[i]; l <- grid$layers[i]
    r <- grid$lr[i];     d <- grid$dropout[i]

    .hwil_set_seed(seed)
    m   <- .hwil_lstm_model(hidden_size = h, num_layers = l, dropout = d)
    opt <- torch::optim_adam(m$parameters, lr = r)
    m$train()

    for (ep in seq_len(tune_epochs)) {
      coro::loop(for (batch in dl) {
        bX <- batch[[1]]; by <- batch[[2]]
        opt$zero_grad()
        # Tune using standard MSE only (lambda=0)
        out <- .hwil_loss(m(bX), by, by, lambda = 0.0)
        out$total$backward()
        opt$step()
      })
    }

    ev       <- .hwil_evaluate_model(m, pp$Xval_t, pp$yval_t, pp$scaler)
    log[[i]] <- list(hidden = h, layers = l, lr = r, dropout = d,
                     val_rmse = ev$rmse)
    if (verbose)
      cli::cli_alert_info(
        "  [{i}/{n_comb}] h={h} l={l} lr={r} d={d}  Val RMSE={round(ev$rmse, 4)}"
      )
  }

  log_df <- do.call(rbind, lapply(log, as.data.frame))
  bi     <- which.min(log_df$val_rmse)
  best   <- as.list(log_df[bi, ])
  if (verbose)
    cli::cli_alert_success(
      "Best HP: h={best$hidden} l={best$layers} lr={best$lr} d={best$dropout}  Val RMSE={round(best$val_rmse, 4)}"
    )
  list(best = best, log = log_df)
}


# ---- Train one model for a given lambda --------------------
.hwil_train_lstm_full <- function(pp, best_hp, lam, epochs, patience,
                                   batch_size, seed, verbose) {

  .hwil_set_seed(seed)
  model   <- .hwil_lstm_model(hidden_size = best_hp$hidden,
                               num_layers  = best_hp$layers,
                               dropout     = best_hp$dropout)
  opt     <- torch::optim_adam(model$parameters, lr = best_hp$lr)
  mse_fn  <- torch::nn_mse_loss()
  best_v  <- Inf; patience_cnt <- 0L
  best_wt <- model$state_dict()
  t0      <- proc.time()["elapsed"]

  # DataLoaders
  if (lam == 0.0) {
    ds <- torch::tensor_dataset(pp$Xtr_t, pp$ytr_t)
    dl <- torch::dataloader(ds, batch_size = pp$BATCH,
                            shuffle = TRUE, drop_last = TRUE)
  } else {
    ds <- torch::tensor_dataset(pp$Xtr_t, pp$ytr_t, pp$guide_t)
    dl <- torch::dataloader(ds, batch_size = pp$BATCH,
                            shuffle = FALSE, drop_last = TRUE)
  }

  hist_total <- numeric(); hist_lstm <- numeric()
  hist_hw    <- numeric(); hist_val  <- numeric()

  for (epoch in seq_len(epochs)) {
    model$train()
    ep_total <- 0.0; ep_lstm <- 0.0; ep_hw <- 0.0; n_b <- 0L

    if (lam == 0.0) {
      coro::loop(for (batch in dl) {
        bX <- batch[[1]]; by <- batch[[2]]
        opt$zero_grad()
        out <- .hwil_loss(model(bX), by, by, lambda = 0.0)
        out$total$backward()
        torch::nn_utils_clip_grad_norm_(model$parameters, 1.0)
        opt$step()
        ep_total <- ep_total + out$total$item()
        ep_lstm  <- ep_lstm  + out$lstm$item()
        n_b      <- n_b + 1L
      })
    } else {
      coro::loop(for (batch in dl) {
        bX <- batch[[1]]; by <- batch[[2]]; bg <- batch[[3]]
        opt$zero_grad()
        out <- .hwil_loss(model(bX), by, bg, lambda = lam)
        out$total$backward()
        torch::nn_utils_clip_grad_norm_(model$parameters, 1.0)
        opt$step()
        ep_total <- ep_total + out$total$item()
        ep_lstm  <- ep_lstm  + out$lstm$item()
        ep_hw    <- ep_hw    + out$hw$item()
        n_b      <- n_b + 1L
      })
    }

    nb <- max(n_b, 1L)
    hist_total <- c(hist_total, ep_total / nb)
    hist_lstm  <- c(hist_lstm,  ep_lstm  / nb)
    hist_hw    <- c(hist_hw,    ep_hw    / nb)

    vl <- torch::with_no_grad({
      mse_fn(model(pp$Xval_t), pp$yval_t)$item()
    })
    hist_val <- c(hist_val, vl)

    if (vl < best_v) {
      best_v <- vl; patience_cnt <- 0L
      best_wt <- model$state_dict()
    } else {
      patience_cnt <- patience_cnt + 1L
    }
    if (patience_cnt >= patience) {
      if (verbose) cli::cli_alert_info("  Early stop @ epoch {epoch}")
      break
    }
  }

  model$load_state_dict(best_wt)
  elapsed <- proc.time()["elapsed"] - t0

  # Evaluate on FULL training sequences (used for best-lambda selection)
  ev_tr <- .hwil_evaluate_model(model, pp$Xfull_t, pp$yfull_t, pp$scaler)

  list(
    model      = model,
    tr_rmse    = ev_tr$rmse,
    tr_mae     = ev_tr$mae,
    tr_smape   = ev_tr$smape,
    tr_mape    = ev_tr$mape,
    tr_preds   = ev_tr$preds,
    tr_actuals = ev_tr$actuals,
    loss_history = data.frame(
      Epoch          = seq_along(hist_total),
      Total_Loss     = hist_total,
      LSTM_Loss      = hist_lstm,
      HW_Guided_Loss = hist_hw,
      stringsAsFactors = FALSE
    ),
    time   = elapsed,
    lambda = lam
  )
}
