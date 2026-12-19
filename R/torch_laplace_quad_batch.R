# 雙層 Laplace-Quadrature（|> laplace() 疊在 |> integrate() 之上，backend = "torch_laplace_quad"）
# 的跨鏈批次張量求值器（供 jaba_fit(method = "mala" / grid = "mala") 使用）。
#
# 原理（全在 MADL 範圍內）：
#   1. 在 MAP 收斂點凍結每單位自適應 Gauss-Hermite 節點 u_all [Q, N, d_u] 與權重 log_w_mat [N, Q]（與 ELGM 完全一致）。
#   2. 編譯期探測觀測線性預測式對外層展開參數 v(φ)、Laplace 變數 τ [K] 與求積潛變項 u [N, d_u] 的仿射分解，
#      將靜態結構矩陣常駐於目標裝置（優先 CUDA float64，否則多緒 CPU）。
#   3. 對 C 條平行 MALA 鏈同時執行無圖閉式 Louis-Newton 找眾數 τ̂(φ_c)，再以 1 步可微 Newton
#      τ_1(φ) = τ̂ - H^{-1} g(φ, τ̂) 經單次反向傳播同時取得全部 C 條鏈的完整三階隱函數定理（IFT）梯度。
#   4. 編譯期自動在兩個測試點與原 obj$fn / obj$gr 對帳（相對誤差 < 1e-7），若不符樣板或對帳未過則靜默回傳 NULL 退回通用路徑。

lq_batch_build <- function(obj, par_hat, tr_u = NULL, has_id_bounds = FALSE, is_tr = NULL, device = NULL) {
  if (!identical(obj$env$backend %||% "", "torch_laplace_quad")) return(NULL)
  q_inner <- obj$env$q_inner
  li <- obj$laplace_inner
  prog <- obj$env$program
  if (is.null(q_inner) || is.null(q_inner$quad_state) || is.null(li) || is.null(prog)) return(NULL)

  qs <- q_inner$quad_state
  ir <- prog$meta$ir
  rnd_vars <- ir$layer$vars$random
  sr_vars <- qs$sr_vars
  sr_v <- qs$sr_v
  K <- li$K
  Q <- qs$Q
  n_unit <- qs$n_unit
  d_u <- qs$d_u

  # 處理單一完整分組 sr 變數、無離散混合（交叉雙層上限 K <= 128；三層巢狀塊對角快路徑支援至 K <= 2000）
  if (length(sr_vars) != 1L || !isTRUE(qs$sr_specs[[sr_v]]$full) || !isTRUE(qs$sr_unit_first)) return(NULL)
  if (!is.null(ir$layer$mz) || K < 1L || K > 2000L) return(NULL)
  nc_active <- isTRUE(qs$nc_prior_active) && is.function(qs$eval_nc_prior) && d_u == 1L

  # 決定運算裝置：預設走純 CPU（使用者顯式傳入 device = "cuda" 時才切上 GPU）
  dev <- if (!is.null(device)) {
    lumos::lumos_device(device)
  } else {
    lumos::lumos_device("cpu")
  }
  f64 <- torch::torch_float64()
  i64 <- torch::torch_long()
  own_t <- function(x, dtype = f64, device = dev, requires_grad = FALSE) {
    t_out <- torch::torch_tensor(x, dtype = dtype, device = device)$clone()
    if (isTRUE(requires_grad)) t_out$requires_grad_(TRUE) else t_out
  }

  # 確保凍結的自適應求積中心已就緒，並重建與 integrate_class 完全一致的 u_all [Q, n_unit, d_u] 與 log_w_mat [n_unit, Q]
  if (isTRUE(qs$adaptive) && is.null(qs$mode_cache$frozen)) {
    invisible(obj$fn(par_hat))
  }
  frozen_q <- torch::with_no_grad({
    if (isTRUE(qs$adaptive)) {
      md <- qs$mode_cache$frozen
      if (is.null(md)) return(NULL)
      u_hat_q <- md$u_hat
      if (d_u == 1L) {
        u_all <- (u_hat_q$unsqueeze(1L) + md$sd_hat$unsqueeze(1L) * qs$Z_t[, 1L]$unsqueeze(2L))$unsqueeze(3L)
      } else {
        zt_rhs <- qs$Z_t$t()$unsqueeze(1L)$expand(c(n_unit, d_u, Q))
        delta <- torch::linalg_solve_triangular(md$L_H$transpose(2L, 3L), zt_rhs, upper = TRUE)
        u_all <- u_hat_q$unsqueeze(1L) + delta$permute(c(3L, 1L, 2L))$contiguous()
      }
      lw_mat <- qs$log_w_t$unsqueeze(1L) + md$log_scale$unsqueeze(2L)
    } else {
      u_all <- qs$Z_t$unsqueeze(2L)$expand(c(Q, n_unit, d_u))$contiguous()
      lw_mat <- qs$log_w_t$unsqueeze(1L)$expand(c(n_unit, Q))
    }
    list(u_all = u_all, lw_mat = lw_mat)
  })
  if (is.null(frozen_q)) return(NULL)

  # ---- 1. 拆解 outer_steps：分離非 random 步驟與 random (tau) 的常態先驗 ----
  static_parent <- prog$meta$static_parent
  dists <- prog$meta$dists
  outer_non_rnd <- list()
  outer_rnd_priors <- list()
  for (sp in qs$outer_steps) {
    if (identical(sp$type, "censor")) return(NULL)
    if (identical(sp$type, "determ")) {
      if (sp$target %in% rnd_vars || any(all.vars(sp$rhs) %in% rnd_vars)) return(NULL)
      outer_non_rnd[[length(outer_non_rnd) + 1L]] <- sp
    } else {
      lhs_vars <- all.vars(sp$lhs)
      arg_vars <- unique(unlist(lapply(sp$args, all.vars), use.names = FALSE))
      if (any(lhs_vars %in% rnd_vars)) {
        if (!is.null(sp$trunc) || !identical(sp$dist, "dnorm") || any(arg_vars %in% rnd_vars)) return(NULL)
        outer_rnd_priors[[length(outer_rnd_priors) + 1L]] <- sp
      } else {
        if (any(arg_vars %in% rnd_vars)) return(NULL)
        outer_non_rnd[[length(outer_non_rnd) + 1L]] <- sp
      }
    }
  }
  if (length(outer_rnd_priors) == 0L) return(NULL)

  # 映射每個 outer_rnd_priors 步驟對應到 u_flat (1..K) 的哪些索引
  u_idx_probe <- li$split(tt(as.numeric(seq_len(K))))
  probe_env_k <- new.env(parent = static_parent)
  for (v in names(u_idx_probe)) {
    dims_v <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
    probe_env_k[[v]] <- jtp_arr(u_idx_probe[[v]], dims_v)
  }
  rnd_prior_map <- vector("list", length(outer_rnd_priors))
  covered_k <- integer(0)
  for ( idx_p in seq_along(outer_rnd_priors)) {
    sp_p <- outer_rnd_priors[[idx_p]]
    k_pos <- as.integer(round(as.numeric(as_jtp_t(eval(sp_p$lhs, probe_env_k))$to(device = "cpu"))))
    if (any(is.na(k_pos) | k_pos < 1L | k_pos > K) || any(k_pos %in% covered_k)) return(NULL)
    covered_k <- c(covered_k, k_pos)
    rnd_prior_map[[idx_p]] <- list(sp = sp_p, k_pos = k_pos, n_k = length(k_pos))
  }
  if (!identical(sort(covered_k), seq_len(K))) return(NULL)

  # 檢查外層環境產生的所有非資料變數名稱與固定順序（構成 v_vec(p)）
  eval_outer_one <- function(p_t) {
    up <- prog$unpack(p_t)
    ve <- new.env(parent = static_parent)
    for (v in names(up$ph)) {
      dims_v <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
      ve[[v]] <- jtp_arr(up$ph[[v]], dims_v)
    }
    ll_out <- tt(0)
    for (sp in outer_non_rnd) {
      lp <- torch_prog_eval_step(sp, ve, dists, ir)
      if (!is.null(lp)) {
        ll_out <- ll_out + torch::torch_sum(lp)
        if (sp$trunc_add != 0) ll_out <- ll_out + sp$trunc_add
      }
    }
    if (!is.null(up$jac_t)) ll_out <- ll_out + up$jac_t

    mu_k_parts <- vector("list", K)
    sd_k_parts <- vector("list", K)
    for (pm in rnd_prior_map) {
      m_t <- as_jtp_t(eval(pm$sp$args$mean, ve))$reshape(c(-1L))
      s_t <- as_jtp_t(eval(pm$sp$args$sd, ve))$reshape(c(-1L))
      if (m_t$numel() == 1L && pm$n_k > 1L) m_t <- m_t$expand(pm$n_k)
      if (s_t$numel() == 1L && pm$n_k > 1L) s_t <- s_t$expand(pm$n_k)
      for (ii in seq_len(pm$n_k)) {
        mu_k_parts[[pm$k_pos[ii]]] <- m_t[ii]
        sd_k_parts[[pm$k_pos[ii]]] <- s_t[ii]
      }
    }
    mu_tau_t <- torch::torch_stack(mu_k_parts)
    sd_tau_t <- torch::torch_stack(sd_k_parts)
    list(ve = ve, ll_out = ll_out, mu_tau = mu_tau_t, sd_tau = sd_tau_t)
  }

  eo0 <- torch::with_no_grad(eval_outer_one(tt(unname(as.numeric(par_hat)))))
  v_names <- sort(ls(eo0$ve, all.names = TRUE))
  v_dims_list <- lapply(v_names, \(nm) eo0$ve[[nm]]$dims)
  names(v_dims_list) <- v_names
  v_lens <- vapply(v_names, \(nm) as.integer(eo0$ve[[nm]]$t$numel()), integer(1))
  v_offs <- c(0L, cumsum(v_lens))
  M_v <- sum(v_lens)

  pack_v <- function(ve) {
    if (M_v == 0L) return(tt(numeric(0)))
    torch::torch_cat(lapply(v_names, \(nm) ve[[nm]]$t$reshape(c(-1L))), dim = 1L)
  }
  v0_num <- as.numeric(pack_v(eo0$ve)$to(device = "cpu"))

  # ---- 2. 拆解 block_steps：1 個 sr 先驗（dnorm 或 dmnorm）+ 觀測概似步驟 ----
  block_dets <- list()
  sr_prior_sp <- NULL
  sr_has_tau <- FALSE
  obs_steps <- list()
  supported_obs <- c("dbern_logit", "dbin_logit", "dpois_log", "dnorm")

  for (sp in qs$block_steps) {
    if (identical(sp$type, "censor") || !is.null(sp$trunc)) return(NULL)
    if (identical(sp$type, "determ")) {
      if (isTRUE(sp$recursive)) return(NULL)
      # 為保持簡潔與精確，只允許在觀測之前的決定性步驟（探測時自動內聯求值）
      if (length(obs_steps) > 0L) return(NULL)
      block_dets[[length(block_dets) + 1L]] <- sp
    } else if (identical(sp$target, sr_v)) {
      if (!is.null(sr_prior_sp)) return(NULL)
      if (!sp$dist %in% c("dnorm", "dmnorm", "dmnorm_rows")) return(NULL)
      arg_vars <- unique(unlist(lapply(sp$args, all.vars), use.names = FALSE))
      if (sr_v %in% arg_vars) return(NULL)
      if (any(arg_vars %in% rnd_vars)) {
        # 支援三層巢狀階層模式（例如 theta ~ normal(mu + u[school], sw)）：僅 dnorm 的 mean 可仿射依賴 random (tau)
        if (!identical(sp$dist, "dnorm")) return(NULL)
        sd_vars <- all.vars(sp$args$sd)
        if (any(sd_vars %in% rnd_vars)) return(NULL)
        if (!nc_active) sr_has_tau <- TRUE
      }
      sr_prior_sp <- sp
    } else {
      if (!isTRUE(ir$vars[[sp$target]]$data)) return(NULL)
      if (!sp$dist %in% supported_obs) return(NULL)
      obs_steps[[length(obs_steps) + 1L]] <- sp
    }
  }
  if (is.null(sr_prior_sp) || length(obs_steps) == 0L) return(NULL)

  # 預先配置佔位 jtp_arr，避免在每輪 VJP 中重複呼叫 torch_zeros
  sr_dims_0 <- ir$vars[[sr_v]]$dims %||% (n_unit * d_u)
  sr_dummy_arr <- jtp_arr(torch::torch_zeros(n_unit * d_u, dtype = dt64()), sr_dims_0)
  rnd_dummy_arrs <- lapply(rnd_vars, \(u_nm) {
    d_nm <- ir$vars[[u_nm]]$dims %||% length(ir$values[[u_nm]])
    jtp_arr(torch::torch_zeros(prod(d_nm), dtype = dt64()), d_nm)
  })
  names(rnd_dummy_arrs) <- rnd_vars

  # 檢查 sr 先驗形狀（dmnorm: mu [d_u], cov [d_u, d_u]；dnorm: mean/sd 標量或長度 n_unit*d_u；若 sr_has_tau 則併入偽觀測步驟）
  sr_kind <- if (nc_active) "nc_std" else if (sr_has_tau) "norm_tau" else if (sr_prior_sp$dist %in% c("dmnorm", "dmnorm_rows")) "mvn" else "norm"
  sr_zero_t <- tt(0)
  sr_one_t <- tt(1)
  eval_sr_params_one <- function(ve) {
    if (nc_active || sr_has_tau) {
      return(list(mean = sr_zero_t, sd = sr_one_t))
    }
    if (length(block_dets) == 0L) {
      be <- ve
    } else {
      be <- new.env(parent = ve)
      be[[sr_v]] <- sr_dummy_arr
      for (u_nm in rnd_vars) be[[u_nm]] <- rnd_dummy_arrs[[u_nm]]
      for (sp_d in block_dets) {
        if (!(sr_v %in% all.vars(sp_d$rhs)) && !any(all.vars(sp_d$rhs) %in% rnd_vars)) {
          torch_prog_eval_step(sp_d, be, dists, ir)
        }
      }
    }
    if (sr_kind == "mvn") {
      mu_t <- as_jtp_t(eval(sr_prior_sp$args[[1L]], be))
      cov_t <- as_jtp_t(eval(sr_prior_sp$args[[2L]], be))
      if (mu_t$ndim == 1L && mu_t$numel() == d_u) {
        mu_t <- mu_t$view(c(1L, d_u))
      } else if (!(mu_t$ndim == 2L && identical(as.integer(mu_t$shape), c(n_unit, d_u)))) {
        return(NULL)
      }
      if (!(cov_t$ndim == 2L && identical(as.integer(cov_t$shape), c(d_u, d_u)))) return(NULL)
      list(mu = mu_t, cov = cov_t)
    } else {
      m_t <- as_jtp_t(eval(sr_prior_sp$args$mean, be))$reshape(c(-1L))
      s_t <- as_jtp_t(eval(sr_prior_sp$args$sd, be))$reshape(c(-1L))
      if (!m_t$numel() %in% c(1L, n_unit * d_u) || !s_t$numel() %in% c(1L, n_unit * d_u)) return(NULL)
      list(mean = m_t, sd = s_t)
    }
  }
  sr_test0 <- torch::with_no_grad(eval_sr_params_one(eo0$ve))
  if (is.null(sr_test0)) return(NULL)

  # ---- 3. 對每個觀測步驟做編譯期仿射探測與隨機點對帳 ----
  sr_dims <- ir$vars[[sr_v]]$dims %||% (n_unit * d_u)
  make_probe_env <- function(v_num, tau_num, u_mat_num) {
    pe <- new.env(parent = static_parent)
    for (idx_v in seq_along(v_names)) {
      nm <- v_names[idx_v]
      rng <- (v_offs[idx_v] + 1L):v_offs[idx_v + 1L]
      pe[[nm]] <- jtp_arr(tt(v_num[rng]), v_dims_list[[nm]])
    }
    u_sp <- li$split(tt(tau_num))
    for (nm in names(u_sp)) {
      pe[[nm]] <- jtp_arr(u_sp[[nm]], ir$vars[[nm]]$dims %||% length(ir$values[[nm]]))
    }
    u_flat_sr <- if (d_u == 1L) as.numeric(u_mat_num) else as.numeric(u_mat_num) # column-major (n_unit, d_u)!
    if (nc_active) {
      nc_pe <- qs$eval_nc_prior(pe)
      pe[[sr_v]] <- jtp_arr(nc_pe$mu + nc_pe$sd * tt(u_flat_sr), sr_dims)
    } else {
      pe[[sr_v]] <- jtp_arr(tt(u_flat_sr), sr_dims)
    }
    for (sp_d in block_dets) torch_prog_eval_step(sp_d, pe, dists, ir)
    pe
  }

  probe_affine_v <- function(f_of_v, n_r) {
    f0 <- f_of_v(v0_num)
    if (length(f0) == 1L && n_r > 1L) f0 <- rep(f0, n_r)
    if (length(f0) != n_r || any(!is.finite(f0))) return(NULL)
    offset <- f0
    X_full <- matrix(0.0, nrow = M_v, ncol = n_r)
    has_x <- FALSE
    for (m in seq_len(M_v)) {
      step_m <- if (abs(v0_num[m]) > 0.1) 0.25 * abs(v0_num[m]) else 0.25
      vm <- v0_num; vm[m] <- v0_num[m] + step_m
      fm <- f_of_v(vm)
      if (length(fm) == 1L && n_r > 1L) fm <- rep(fm, n_r)
      dm <- (fm - f0) / step_m
      if (any(!is.finite(dm))) return(NULL)
      if (max(abs(dm)) > 1e-13) {
        X_full[m, ] <- dm
        has_x <- TRUE
        offset <- offset - dm * v0_num[m]
      }
    }
    list(
      offset_r = offset,
      X_full_r = if (has_x) X_full else NULL,
      eval_r = function(v_num) {
        if (!has_x) offset else as.numeric(offset + crossprod(X_full, v_num))
      }
    )
  }

  pad_affine_v <- function(aff, src_idx, mask_vec = NULL) {
    off_p <- as.numeric(aff$offset_r[src_idx])
    Xf_p <- if (!is.null(aff$X_full_r)) aff$X_full_r[, src_idx, drop = FALSE] else NULL
    if (!is.null(mask_vec)) {
      off_p <- off_p * mask_vec
      if (!is.null(Xf_p)) Xf_p <- sweep(Xf_p, 2L, mask_vec, "*")
    }
    list(
      offset_t = own_t(matrix(off_p, nrow = 1L)), # [1, n_pad]
      X_t = if (!is.null(Xf_p)) own_t(Xf_p) else NULL # [M_v, n_pad]
    )
  }

  eval_aff_batch <- function(aff, v_mat_dev) {
    # v_mat_dev: [C, M_v] -> returns [C, n_pad]（純 GEMM，零 index_select）
    if (is.null(aff$X_t)) {
      aff$offset_t$expand(c(v_mat_dev$shape[1L], aff$offset_t$shape[2L]))
    } else {
      aff$offset_t + torch::torch_matmul(v_mat_dev$contiguous(), aff$X_t)
    }
  }

  zero_K <- numeric(K)
  zero_sr <- matrix(0, nrow = n_unit, ncol = d_u)

  # 若 sr_has_tau（如三層巢狀 theta ~ normal(mu + u[school], sw)），把 sr 的 dnorm 先驗包裝為第 1 個高斯偽觀測步驟：
  # 在凍結求積節點 u_all [Q, n_unit, d_u] 下，log dnorm(theta_q | mean(v, tau), sd(v)) 對 tau 的一二階導數與 Louis 共變異完全同構！
  all_obs_steps <- obs_steps
  if (sr_has_tau) {
    pe_sr_idx <- make_probe_env(v0_num, zero_K, matrix(as.numeric(seq_len(n_unit * d_u)), nrow = n_unit, ncol = d_u))
    sr_lhs_pos <- torch::with_no_grad(
      as.integer(round(as.numeric(as_jtp_t(eval(sr_prior_sp$lhs, pe_sr_idx))$reshape(c(-1L))$to(device = "cpu"))))
    )
    if (length(sr_lhs_pos) != n_unit * d_u || any(is.na(sr_lhs_pos) | sr_lhs_pos < 1L | sr_lhs_pos > n_unit * d_u)) {
      return(NULL)
    }
    if (anyDuplicated(sr_lhs_pos) > 0L) return(NULL)
    sr_pseudo_sp <- list(
      dist = "dnorm",
      is_sr_pseudo = TRUE,
      n_active = as.integer(n_unit * d_u),
      u_map_r = ((sr_lhs_pos - 1L) %% n_unit) + 1L,
      j_map_r = ((sr_lhs_pos - 1L) %/% n_unit) + 1L,
      args = sr_prior_sp$args
    )
    all_obs_steps <- c(list(sr_pseudo_sp), obs_steps)
  }
  compiled_obs <- vector("list", length(all_obs_steps))

  old_seed <- if (exists(".Random.seed", globalenv(), inherits = FALSE)) get(".Random.seed", globalenv(), inherits = FALSE) else NULL
  on.exit({
    if (is.null(old_seed)) {
      if (exists(".Random.seed", globalenv(), inherits = FALSE)) rm(".Random.seed", envir = globalenv())
    } else {
      assign(".Random.seed", old_seed, envir = globalenv())
    }
  }, add = TRUE)
  set.seed(20261218L)

  u_all_cpu <- as.array(frozen_q$u_all$to(device = "cpu")) # [Q, n_unit, d_u]

  for (oi in seq_along(all_obs_steps)) {
    sp <- all_obs_steps[[oi]]
    is_sr_p <- isTRUE(sp$is_sr_pseudo)
    n_r <- sp$n_active
    u_map <- if (is_sr_p) sp$u_map_r else as.integer(sp$u_idx_t$to(device = "cpu"))
    if (length(u_map) != n_r || any(u_map < 1L | u_map > n_unit)) return(NULL)

    eta_expr <- switch(sp$dist,
      dbern_logit = sp$args$eta,
      dbin_logit  = sp$args$eta,
      dpois_log   = sp$args$log_lambda,
      dnorm       = sp$args$mean
    )
    if (is.null(eta_expr)) return(NULL)

    eta_fn <- function(v_n, tau_n, u_m) {
      torch::with_no_grad({
        pe <- make_probe_env(v_n, tau_n, u_m)
        ev_r <- as.numeric(as_jtp_t(eval(eta_expr, pe))$reshape(c(-1L))$to(device = "cpu"))
        if (length(ev_r) == 1L && n_r > 1L) rep(ev_r, n_r) else ev_r
      })
    }

    # 觀測值 y（及 dbin_logit 的 size）必須為靜態資料（偽觀測則在後面填入 u_all_cpu [1, Q, n_pad]）
    pe0 <- make_probe_env(v0_num, zero_K, zero_sr)
    y_num <- NULL
    if (!is_sr_p) {
      y_num <- torch::with_no_grad(as.numeric(as_jtp_t(eval(sp$lhs, pe0))$reshape(c(-1L))$to(device = "cpu")))
      if (length(y_num) == 1L && n_r > 1L) y_num <- rep(y_num, n_r)
      if (length(y_num) != n_r || any(!is.finite(y_num))) return(NULL)
    }
    size_num <- NULL
    const_num <- NULL
    if (identical(sp$dist, "dbin_logit")) {
      if (any(all.vars(sp$args$size) %in% c(v_names, rnd_vars, sr_v))) return(NULL)
      size_num <- torch::with_no_grad(as.numeric(as_jtp_t(eval(sp$args$size, pe0))$reshape(c(-1L))$to(device = "cpu")))
      if (length(size_num) == 1L && n_r > 1L) size_num <- rep(size_num, n_r)
      if (length(size_num) != n_r) return(NULL)
      const_num <- lchoose(size_num, y_num)
    } else if (identical(sp$dist, "dpois_log")) {
      const_num <- -lgamma(y_num + 1)
    }

    # 3a. a_r(v) = eta(v, 0, 0)
    a_aff <- probe_affine_v(\(vn) eta_fn(vn, zero_K, zero_sr), n_r)
    if (is.null(a_aff)) return(NULL)
    a_base <- eta_fn(v0_num, zero_K, zero_sr)

    # 3b. B_{r, j}(v) 對 u_sr 各維度 j = 1..d_u
    B_affs <- vector("list", d_u)
    u_qr_raw <- vector("list", d_u)
    for (j in seq_len(d_u)) {
      uj <- zero_sr; uj[, j] <- 1.0
      ba_j <- probe_affine_v(\(vn) eta_fn(vn, zero_K, uj) - eta_fn(vn, zero_K, zero_sr), n_r)
      if (is.null(ba_j)) return(NULL)
      B_affs[[j]] <- ba_j
      u_qr_raw[[j]] <- matrix(u_all_cpu[, u_map, j], nrow = Q, ncol = n_r)
    }

    # 3c. τ 的槽位探測：支援每列觸碰 M_tau >= 0 個 τ_k（多數模型 M_tau = 1）
    slot_k <- list()
    slot_w0 <- list()
    for (k in seq_len(K)) {
      ek <- zero_K; ek[k] <- 1.0
      dk <- eta_fn(v0_num, ek, zero_sr) - a_base
      nz <- which(abs(dk) > 1e-13)
      if (length(nz) == 0L) next
      placed <- FALSE
      for (sl in seq_along(slot_k)) {
        if (all(slot_k[[sl]][nz] == 0L)) {
          slot_k[[sl]][nz] <- k
          slot_w0[[sl]][nz] <- dk[nz]
          placed <- TRUE
          break
        }
      }
      if (!placed) {
        new_k <- integer(n_r); new_w <- numeric(n_r)
        new_k[nz] <- k; new_w[nz] <- dk[nz]
        slot_k[[length(slot_k) + 1L]] <- new_k
        slot_w0[[length(slot_w0) + 1L]] <- new_w
      }
    }
    M_tau <- length(slot_k)
    if (M_tau > 4L) return(NULL)

    # 檢查 τ 的權重是否隨 v 改變（絕大多數模型為常數 +-1；若隨 v 變則對每個槽位探測 w_aff）
    v_chk <- v0_num * exp(stats::runif(M_v, -0.15, 0.15)) + stats::runif(M_v, -0.1, 0.1)
    tau_chk <- stats::runif(K, -0.7, 0.7)
    tau_diff_v0 <- eta_fn(v0_num, tau_chk, zero_sr) - a_base
    tau_diff_vc <- eta_fn(v_chk, tau_chk, zero_sr) - eta_fn(v_chk, zero_K, zero_sr)
    w_varies <- max(abs(tau_diff_vc - tau_diff_v0)) > 1e-11
    raw_slots <- vector("list", M_tau)
    for (sl in seq_len(M_tau)) {
      sk <- slot_k[[sl]]
      has_m <- sk > 0L
      k_safe <- ifelse(has_m, sk, 1L)
      w_aff <- if (!w_varies) {
        list(
          offset_r = slot_w0[[sl]],
          X_full_r = NULL,
          eval_r = function(vn) slot_w0[[sl]]
        )
      } else {
        uk_set <- sort(unique(sk[has_m]))
        f_sl <- function(vn) {
          out_w <- numeric(n_r)
          base_vn <- eta_fn(vn, zero_K, zero_sr)
          for (kk in uk_set) {
            ekk <- zero_K; ekk[kk] <- 1.0
            rows_kk <- which(sk == kk)
            out_w[rows_kk] <- (eta_fn(vn, ekk, zero_sr) - base_vn)[rows_kk]
          }
          out_w
        }
        probe_affine_v(f_sl, n_r)
      }
      if (is.null(w_aff)) return(NULL)
      raw_slots[[sl]] <- list(sk = sk, k_safe_r = k_safe, mask_r = as.numeric(has_m), w_aff = w_aff)
    }

    sd_aff_raw <- NULL
    if (identical(sp$dist, "dnorm")) {
      sd_fn <- function(vn) {
        torch::with_no_grad({
          pe <- make_probe_env(vn, zero_K, zero_sr)
          v_sd <- as.numeric(as_jtp_t(eval(sp$args$sd, pe))$reshape(c(-1L))$to(device = "cpu"))
          if (length(v_sd) == 1L && n_r > 1L) rep(v_sd, n_r) else v_sd
        })
      }
      if (any(all.vars(sp$args$sd) %in% c(rnd_vars, sr_v))) return(NULL)
      sd_aff_raw <- probe_affine_v(sd_fn, n_r)
      if (is.null(sd_aff_raw)) return(NULL)
    }

    # 3d. 雙隨機點嚴格驗證仿射重建誤差 < 1e-11
    for (chk_it in 1:2) {
      vt <- v0_num * exp(stats::runif(M_v, -0.15, 0.15)) + stats::runif(M_v, -0.08, 0.08)
      tt_r <- stats::runif(K, -0.8, 0.8)
      ut_r <- matrix(stats::runif(n_unit * d_u, -1.2, 1.2), nrow = n_unit, ncol = d_u)
      eta_exact <- eta_fn(vt, tt_r, ut_r)
      eta_rec <- a_aff$eval_r(vt)
      for (j in seq_len(d_u)) eta_rec <- eta_rec + B_affs[[j]]$eval_r(vt) * ut_r[u_map, j]
      for (sl in seq_len(M_tau)) {
        tsl <- raw_slots[[sl]]
        eta_rec <- eta_rec + (tsl$w_aff$eval_r(vt) * tsl$mask_r) * tt_r[tsl$k_safe_r]
      }
      if (any(!is.finite(eta_rec)) || max(abs(eta_exact - eta_rec) / (1 + abs(eta_exact))) > 1e-11) {
        return(NULL)
      }
    }

    # 3e. 依單位分組對齊為 (n_unit, L_u) 矩形佈局（徹底消除 CUDA float64 index_add_ / index_select 原子鎖爭用！）
    cnt_u <- tabulate(u_map, nbins = n_unit)
    L_u <- max(cnt_u)
    n_pad <- as.integer(n_unit * L_u)
    if (L_u < 1L || n_pad > 4L * n_r) return(NULL)
    src_idx <- rep(1L, n_pad)
    obs_mask <- numeric(n_pad)
    for (uu in seq_len(n_unit)) {
      r_uu <- which(u_map == uu)
      m_uu <- length(r_uu)
      if (m_uu > 0L) {
        pos_uu <- (uu - 1L) * L_u + seq_len(m_uu)
        src_idx[pos_uu] <- r_uu
        obs_mask[pos_uu] <- 1.0
      }
    }
    all_valid <- all(obs_mask == 1.0)
    obs_mask_t <- if (all_valid) NULL else own_t(obs_mask)$view(c(1L, 1L, n_pad))

    U_qr_pad <- lapply(seq_len(d_u), \(j) {
      own_t(u_qr_raw[[j]][, src_idx, drop = FALSE])$unsqueeze(1L)
    })

    # 先保存各槽位的 sk_pad 與仿射係數，待全部觀測組裝完畢判定是否為塊對角（is_diag_tau）再決定配置 O(N) 索引或稠密矩陣
    tau_slots <- vector("list", M_tau)
    for (sl in seq_len(M_tau)) {
      rs <- raw_slots[[sl]]
      sk_pad <- rs$sk[src_idx] * as.integer(obs_mask)
      has_pad <- sk_pad > 0L
      tau_slots[[sl]] <- list(
        w_aff = pad_affine_v(rs$w_aff, src_idx, mask_vec = as.numeric(has_pad)),
        sk_pad = sk_pad,
        has_pad = has_pad
      )
    }

    y_obs_t <- if (is_sr_p) {
      y_qp_mat <- matrix(0.0, nrow = Q, ncol = n_pad)
      for (pp in seq_len(n_pad)) {
        r_pp <- src_idx[pp]
        y_qp_mat[, pp] <- u_all_cpu[, sp$u_map_r[r_pp], sp$j_map_r[r_pp]]
      }
      own_t(y_qp_mat)$unsqueeze(1L) # [1, Q, n_pad]
    } else {
      own_t(y_num[src_idx])$view(c(1L, 1L, n_pad))
    }

    compiled_obs[[oi]] <- list(
      dist = sp$dist,
      is_sr_pseudo = is_sr_p,
      n_r = n_pad,
      L_u = L_u,
      all_valid = all_valid,
      obs_mask_t = obs_mask_t,
      y_t = y_obs_t,
      ym1_or_size_t = if (identical(sp$dist, "dbin_logit")) {
        own_t(size_num[src_idx])$view(c(1L, 1L, n_pad))
      } else NULL,
      const_obs_t = if (!is.null(const_num)) {
        own_t(const_num[src_idx])$view(c(1L, 1L, n_pad))
      } else NULL,
      a_aff = pad_affine_v(a_aff, src_idx),
      B_affs = lapply(B_affs, pad_affine_v, src_idx = src_idx),
      U_qr_list = U_qr_pad,
      M_tau = M_tau,
      tau_slots = tau_slots,
      kk_pairs = list(),
      sd_aff = if (!is.null(sd_aff_raw)) pad_affine_v(sd_aff_raw, src_idx) else NULL
    )
  }

  # 3f. 判定每一個 sr 單位是否至多只觸及單一 tau[k]（如所有三層巢狀學校模型）：
  #     若是，Louis Hessian 嚴格對角（is_diag_tau = TRUE），全程免配置 O(N*K^2) 與 [C, Q, N, K] 張量，記憶體與速度降至 O(C*Q*N)！
  unit_k <- integer(n_unit)
  is_diag_tau <- TRUE
  for (oi in seq_along(compiled_obs)) {
    co <- compiled_obs[[oi]]
    if (co$M_tau == 0L) next
    u_of_pos <- rep(seq_len(n_unit), each = co$L_u)
    for (sl in seq_len(co$M_tau)) {
      sk_p <- co$tau_slots[[sl]]$sk_pad
      act <- which(sk_p > 0L)
      if (length(act) == 0L) next
      us <- u_of_pos[act]
      ks <- sk_p[act]
      for (ii in seq_along(act)) {
        uu <- us[ii]; kk <- ks[ii]
        if (unit_k[uu] == 0L) {
          unit_k[uu] <- kk
        } else if (unit_k[uu] != kk) {
          is_diag_tau <- FALSE
          break
        }
      }
      if (!is_diag_tau) break
    }
    if (!is_diag_tau) break
  }

  same_cpu_flag <- identical(dev$type, "cpu")
  if (is_diag_tau) {
    if ((as.numeric(Q) * as.numeric(n_unit)) > 2e6) return(NULL)
    for (oi in seq_along(compiled_obs)) {
      co <- compiled_obs[[oi]]
      if (co$M_tau == 0L) next
      for (sl in seq_len(co$M_tau)) {
        sk_p <- co$tau_slots[[sl]]$sk_pad
        co$tau_slots[[sl]]$k_idx_t <- own_t(pmax(1L, sk_p), dtype = i64)
      }
      compiled_obs[[oi]] <- co
    }
    act_units <- which(unit_k > 0L)
    act_u_idx_t <- if (length(act_units) > 0L) own_t(act_units, dtype = i64) else NULL
    act_k_idx_t <- if (length(act_units) > 0L) own_t(unit_k[act_units], dtype = i64) else NULL
    E_uk_dev <- if (!same_cpu_flag && length(act_units) > 0L) {
      E_uk <- matrix(0.0, nrow = n_unit, ncol = K)
      E_uk[cbind(act_units, unit_k[act_units])] <- 1.0
      own_t(E_uk)
    } else NULL
    scatter_unit_to_k <- function(x_cn) {
      C_x <- x_cn$shape[1L]
      out <- torch::torch_zeros(c(C_x, K), dtype = f64, device = dev)
      if (length(act_units) == 0L) return(out)
      if (same_cpu_flag) {
        src <- if (length(act_units) == n_unit) x_cn else x_cn$index_select(2L, act_u_idx_t)
        out$index_add(2L, act_k_idx_t, src)
      } else {
        torch::torch_matmul(x_cn, E_uk_dev)
      }
    }
  } else {
    if (K > 128L || (as.numeric(Q) * as.numeric(n_unit) * as.numeric(K)) > 3.5e6) return(NULL)
    for (oi in seq_along(compiled_obs)) {
      co <- compiled_obs[[oi]]
      if (co$M_tau == 0L) next
      n_pad <- co$n_r
      L_u <- co$L_u
      for (sl in seq_len(co$M_tau)) {
        sk_pad <- co$tau_slots[[sl]]$sk_pad
        act_p <- which(sk_pad > 0L)
        E_k <- matrix(0.0, nrow = K, ncol = n_pad)
        if (length(act_p) > 0L) E_k[cbind(sk_pad[act_p], act_p)] <- 1.0
        M_uk <- array(0.0, dim = c(n_unit, L_u, K))
        for (pp in act_p) {
          uu_p <- ((pp - 1L) %/% L_u) + 1L
          ll_p <- ((pp - 1L) %% L_u) + 1L
          M_uk[uu_p, ll_p, sk_pad[pp]] <- 1.0
        }
        co$tau_slots[[sl]]$E_k_t <- own_t(E_k)
        co$tau_slots[[sl]]$M_uk_t <- own_t(M_uk)
      }
      kk_pairs <- list()
      for (s1 in seq_len(co$M_tau)) {
        for (s2 in seq_len(co$M_tau)) {
          sk1 <- co$tau_slots[[s1]]$sk_pad
          sk2 <- co$tau_slots[[s2]]$sk_pad
          both_p <- which(sk1 > 0L & sk2 > 0L)
          M_kk <- matrix(0.0, nrow = n_pad, ncol = K * K)
          if (length(both_p) > 0L) {
            kk_col <- (sk1[both_p] - 1L) * K + sk2[both_p]
            M_kk[cbind(both_p, kk_col)] <- 1.0
          }
          kk_pairs[[length(kk_pairs) + 1L]] <- list(s1 = s1, s2 = s2, M_kk_t = own_t(M_kk))
        }
      }
      co$kk_pairs <- kk_pairs
      compiled_obs[[oi]] <- co
    }
  }

  # ---- 4. 跨鏈 [C, ...] 裝置端核心求值器 ----
  u_all_dev <- frozen_q$u_all$to(dtype = f64, device = dev)$clone() # [Q, n_unit, d_u]
  lw_qn_dev <- frozen_q$lw_mat$t()$contiguous()$to(dtype = f64, device = dev)$clone()$unsqueeze(1L) # [1, Q, n_unit]
  eye_K_dev <- if (is_diag_tau) NULL else torch::torch_eye(K, dtype = f64, device = dev)$unsqueeze(1L)$clone()
  log2pi <- log(2 * pi)
  # 預先以 float64 標量張量常駐（避免 R torch 0.17 左側 R 標量減張量時轉成 float32 造成 1.56e-8 截斷誤差！）
  neg_half_log2pi_t <- torch::torch_scalar_tensor(-0.5 * log2pi, dtype = f64, device = dev)
  neg_half_du_log2pi_t <- torch::torch_scalar_tensor(-0.5 * d_u * log2pi, dtype = f64, device = dev)
  half_K_log2pi_t <- torch::torch_scalar_tensor(0.5 * K * log2pi, dtype = f64, device = dev)

  # 從無界 MALA 座標 u_cpu [C, d]（CPU leaf）取出外層張量（純 CPU 圖，僅數百個標量，< 1 ms）
  unpack_chains_cpu <- function(u_cpu) {
    C_b <- u_cpu$shape[1L]
    v_rows <- vector("list", C_b)
    ll_rows <- vector("list", C_b)
    mu_tau_rows <- vector("list", C_b)
    sd_tau_rows <- vector("list", C_b)
    sr_p1 <- vector("list", C_b)
    sr_p2 <- vector("list", C_b)

    for (cc in seq_len(C_b)) {
      uc <- u_cpu[cc, ]
      eo <- eval_outer_one(uc)
      sr_p <- eval_sr_params_one(eo$ve)
      v_rows[[cc]] <- pack_v(eo$ve)
      ll_rows[[cc]] <- eo$ll_out
      mu_tau_rows[[cc]] <- eo$mu_tau
      sd_tau_rows[[cc]] <- eo$sd_tau
      if (sr_kind == "mvn") {
        sr_p1[[cc]] <- sr_p$mu
        sr_p2[[cc]] <- sr_p$cov
      } else {
        sr_p1[[cc]] <- sr_p$mean
        sr_p2[[cc]] <- sr_p$sd
      }
    }

    list(
      v_mat = torch::torch_stack(v_rows, dim = 1L),
      ll_out = torch::torch_stack(ll_rows, dim = 1L)$reshape(c(C_b)),
      mu_tau = torch::torch_stack(mu_tau_rows, dim = 1L),
      sd_tau = torch::torch_stack(sd_tau_rows, dim = 1L),
      sr1 = torch::torch_stack(sr_p1, dim = 1L),
      sr2 = torch::torch_stack(sr_p2, dim = 1L)
    )
  }

  detach_parts <- function(pt) {
    list(
      v_mat = pt$v_mat$detach(),
      ll_out = pt$ll_out$detach(),
      mu_tau = pt$mu_tau$detach(),
      sd_tau = pt$sd_tau$detach(),
      sr1 = pt$sr1$detach(),
      sr2 = pt$sr2$detach()
    )
  }

  # 純張量可微 Cholesky 半對數行列式與逆矩陣（完全不呼叫 CUDA cuSOLVER，徹底避開 Windows cuSOLVER 小批次同步死鎖！）
  pure_hld_and_inv <- function(A, need_inv = FALSE) {
    C_a <- A$shape[1L]
    m <- A$shape[2L]
    if (m == 1L) {
      a11 <- torch::torch_clamp(A[, 1L, 1L], min = 1e-30)
      hld <- 0.5 * torch::torch_log(a11)
      inv <- if (need_inv) (1.0 / a11)$view(c(C_a, 1L, 1L)) else NULL
      return(list(hld = hld, inv = inv))
    }
    if (m == 2L) {
      a11 <- A[, 1L, 1L]; a12 <- A[, 1L, 2L]; a21 <- A[, 2L, 1L]; a22 <- A[, 2L, 2L]
      det2 <- torch::torch_clamp(a11 * a22 - a12 * a21, min = 1e-30)
      hld <- 0.5 * torch::torch_log(det2)
      inv <- if (need_inv) {
        r1 <- torch::torch_stack(list(a22 / det2, -a12 / det2), dim = 2L)
        r2 <- torch::torch_stack(list(-a21 / det2, a11 / det2), dim = 2L)
        torch::torch_stack(list(r1, r2), dim = 2L)
      } else NULL
      return(list(hld = hld, inv = inv))
    }
    cols <- vector("list", m)
    diag_l <- vector("list", m)
    for (j in seq_len(m)) {
      aj <- A[, , j]
      if (j > 1L) {
        L_prev <- torch::torch_stack(cols[seq_len(j - 1L)], dim = 3L)
        r_prev <- L_prev[, j, , drop = FALSE]$transpose(2L, 3L)
        aj <- aj - torch::torch_matmul(L_prev, r_prev)$squeeze(3L)
      }
      ljj <- torch::torch_sqrt(torch::torch_clamp(aj[, j], min = 1e-30))
      diag_l[[j]] <- ljj
      cols[[j]] <- aj / ljj$unsqueeze(2L)
    }
    hld <- torch::torch_sum(torch::torch_log(torch::torch_stack(diag_l, dim = 2L)), dim = 2L)
    if (!need_inv) return(list(hld = hld, inv = NULL))
    L_full <- torch::torch_stack(cols, dim = 3L) # [C, m, m] lower triangular (zero above diag? mask below!)
    # Forward substitution L * Y = I_m column by column
    eye_m <- torch::torch_eye(m, dtype = f64, device = dev)
    y_rows <- vector("list", m)
    for (i in seq_len(m)) {
      rhs_i <- eye_m[i, ]$unsqueeze(1L)$expand(c(C_a, m))
      if (i > 1L) {
        Y_prev <- torch::torch_stack(y_rows[seq_len(i - 1L)], dim = 2L) # [C, i-1, m]
        l_row <- L_full[, i, seq_len(i - 1L), drop = FALSE] # [C, 1, i-1]
        rhs_i <- rhs_i - torch::torch_matmul(l_row, Y_prev)$squeeze(2L)
      }
      y_rows[[i]] <- rhs_i / diag_l[[i]]$unsqueeze(2L)
    }
    Linv <- torch::torch_stack(y_rows, dim = 2L) # [C, m, m]
    list(hld = hld, inv = torch::torch_matmul(Linv$transpose(2L, 3L), Linv))
  }

  # 無圖端小矩陣 [C, m, m] 全部在純 R/CPU 線性代數檢查 PD 與求逆，零 cuSOLVER 呼叫！
  cpu_pd_check_and_inv <- function(H_dev, want_inv = FALSE) {
    H_arr <- as.array(H_dev$detach()$to(device = "cpu")) # [C, m, m]
    C_a <- dim(H_arr)[1L]; m <- dim(H_arr)[2L]
    ok_v <- logical(C_a)
    inv_arr <- if (want_inv) array(0.0, dim = c(C_a, m, m)) else NULL
    if (want_inv) for (j in seq_len(m)) inv_arr[, j, j] <- 1.0
    for (cc in seq_len(C_a)) {
      Hc <- matrix(H_arr[cc, , ], m, m)
      if (all(is.finite(Hc))) {
        R_ch <- tryCatch(chol(0.5 * (Hc + t(Hc))), error = function(e) NULL)
        if (!is.null(R_ch)) {
          ok_v[cc] <- TRUE
          if (want_inv) inv_arr[cc, , ] <- chol2inv(R_ch)
        }
      }
    }
    list(ok = ok_v, inv_dev = if (want_inv) own_t(inv_arr) else NULL)
  }

  eval_sr_prior_cqn <- function(pt) {
    C_b <- pt$v_mat$shape[1L]
    if (sr_kind == "nc_std") {
      return((neg_half_log2pi_t - 0.5 * u_all_dev[, , 1L]^2)$unsqueeze(1L)$expand(c(C_b, Q, n_unit)))
    }
    if (sr_kind == "norm_tau") {
      return(torch::torch_zeros(c(C_b, Q, n_unit), dtype = f64, device = dev))
    }
    if (sr_kind == "mvn") {
      # pt$sr1: [C, 1 or n_unit, d_u], pt$sr2: [C, d_u, d_u]
      chk_s <- cpu_pd_check_and_inv(pt$sr2, want_inv = FALSE)
      bad_s <- own_t(!chk_s$ok, dtype = torch::torch_bool())$view(c(C_b, 1L, 1L))
      eye_du <- torch::torch_eye(d_u, dtype = f64, device = dev)$unsqueeze(1L)$expand(c(C_b, d_u, d_u))
      cov_safe <- torch::torch_where(bad_s, eye_du, pt$sr2)
      hi_s <- pure_hld_and_inv(cov_safe, need_inv = TRUE)
      hld_s <- hi_s$hld
      cov_inv <- hi_s$inv
      diff_u <- (u_all_dev$unsqueeze(1L) - pt$sr1$unsqueeze(2L))$reshape(c(C_b, Q * n_unit, d_u)) # [C, Q*n_unit, d_u]
      qf <- torch::torch_sum(torch::torch_matmul(diff_u, cov_inv) * diff_u, dim = 3L)$view(c(C_b, Q, n_unit))
      lp <- neg_half_du_log2pi_t - hld_s$view(c(C_b, 1L, 1L)) - 0.5 * qf
      torch::torch_where(bad_s, torch::torch_full_like(lp, -Inf), lp)
    } else {
      # dnorm prior on sr_v: column-major flatten of (n_unit, d_u) matches sr_specs
      u_cm <- u_all_dev$transpose(2L, 3L)$contiguous()$reshape(c(1L, Q, n_unit * d_u))
      m_t <- pt$sr1$unsqueeze(2L)
      s_t <- pt$sr2$unsqueeze(2L)
      lp_elem <- neg_half_log2pi_t - torch::torch_log(s_t) - 0.5 * ((u_cm - m_t) / s_t)^2 # [C, Q, d_u * n_unit]
      torch::torch_sum(lp_elem$view(c(C_b, Q, d_u, n_unit)), dim = 3L) # [C, Q, n_unit]
    }
  }

  eval_obs_lp_only <- function(co, eta, sd_v) {
    lp_r <- if (identical(co$dist, "dbern_logit")) {
      co$y_t * eta - torch::nnf_softplus(eta)
    } else if (identical(co$dist, "dbin_logit")) {
      co$const_obs_t + co$y_t * eta - co$ym1_or_size_t * torch::nnf_softplus(eta)
    } else if (identical(co$dist, "dpois_log")) {
      mu_p <- torch::torch_exp(torch::torch_clamp(eta, max = 50))
      co$const_obs_t + co$y_t * eta - mu_p
    } else {
      inv_s2 <- 1 / (sd_v * sd_v)
      resid <- co$y_t - eta
      neg_half_log2pi_t - torch::torch_log(sd_v) - 0.5 * resid * resid * inv_s2
    }
    if (!co$all_valid) lp_r <- lp_r * co$obs_mask_t
    lp_r
  }

  # 預先展開觀測中不隨 τ 改變的線性部分 eta_no_tau [C, Q, n_r] 與槽位權重 w_list[[sl]] [C, n_r]，
  # 若該觀測區塊完全不含 τ（M_tau == 0，如三層巢狀模型的題目作答層），直接折入 lp_sr，整個內層 Newton 迴圈零重複計算！
  prep_obs_for_phi <- function(pt) {
    C_b <- pt$v_mat$shape[1L]
    lp_sr <- eval_sr_prior_cqn(pt) + lw_qn_dev # [C, Q, n_unit]
    obs_cache <- vector("list", length(compiled_obs))
    for (oi in seq_along(compiled_obs)) {
      co <- compiled_obs[[oi]]
      eta0 <- eval_aff_batch(co$a_aff, pt$v_mat)$unsqueeze(2L) # [C, 1, n_r]
      if (!isTRUE(co$is_sr_pseudo)) {
        for (j in seq_len(d_u)) {
          Bj <- eval_aff_batch(co$B_affs[[j]], pt$v_mat)$unsqueeze(2L) # [C, 1, n_r]
          eta0 <- eta0 + Bj * co$U_qr_list[[j]] # [C, Q, n_r]
        }
      }
      if (eta0$shape[2L] == 1L && Q > 1L) eta0 <- eta0$expand(c(C_b, Q, co$n_r))
      sd_v <- if (!is.null(co$sd_aff)) eval_aff_batch(co$sd_aff, pt$v_mat)$unsqueeze(2L) else NULL
      if (co$M_tau == 0L) {
        lp_r0 <- eval_obs_lp_only(co, eta0, sd_v)
        lp_sr <- lp_sr + lp_r0$view(c(C_b, Q, n_unit, co$L_u))$sum(dim = 4L)
        obs_cache[[oi]] <- list(skip = TRUE)
      } else {
        w_sl <- vector("list", co$M_tau)
        for (sl in seq_len(co$M_tau)) {
          tsl <- co$tau_slots[[sl]]
          w_sl[[sl]] <- eval_aff_batch(tsl$w_aff, pt$v_mat) # [C, n_pad]（已含補齊遮罩）
        }
        obs_cache[[oi]] <- list(skip = FALSE, eta_no_tau = eta0, w_sl = w_sl, sd_v = sd_v)
      }
    }
    list(lp_sr_lw = lp_sr, obs_cache = obs_cache)
  }

  # 核心閉式 (neg_f, g_tau, H_louis) 求值：
  #   mode = "f"   : 僅算 neg_f（線搜尋用）
  #   mode = "fg"  : 僅算 neg_f 與 g_neg（IFT 第一步 d(g)/d(phi) 用，省去 d_cqnk / C_mat / negB 圖記憶體！）
  #   mode = "fgh" : 完整算 neg_f, g_neg, H_neg
  inner_fgh <- function(pt, pre, tau_ck, mode = c("fgh", "fg", "f")) {
    mode <- match.arg(mode)
    need_g <- mode != "f"
    need_h <- mode == "fgh"
    C_b <- tau_ck$shape[1L]
    ll_cqn <- pre$lp_sr_lw$clone() # [C, Q, n_unit]
    obs_derivs <- if (need_g) vector("list", length(compiled_obs)) else NULL

    for (oi in seq_along(compiled_obs)) {
      co <- compiled_obs[[oi]]
      if (co$M_tau == 0L) next
      oc <- pre$obs_cache[[oi]]
      eta <- oc$eta_no_tau
      for (sl in seq_len(co$M_tau)) {
        tsl <- co$tau_slots[[sl]]
        tau_r <- if (is_diag_tau) {
          tau_ck$index_select(2L, tsl$k_idx_t)
        } else {
          torch::torch_matmul(tau_ck, tsl$E_k_t)
        } # [C, n_pad]
        eta <- eta + (oc$w_sl[[sl]] * tau_r)$unsqueeze(2L)
      }

      if (identical(co$dist, "dbern_logit")) {
        lp_r <- co$y_t * eta - torch::nnf_softplus(eta)
        if (need_g) {
          p_hat <- torch::torch_sigmoid(eta)
          ell1 <- co$y_t - p_hat
          neg_ell2 <- if (need_h) p_hat * (1 - p_hat) else NULL
        }
      } else if (identical(co$dist, "dbin_logit")) {
        lp_r <- co$const_obs_t + co$y_t * eta - co$ym1_or_size_t * torch::nnf_softplus(eta)
        if (need_g) {
          p_hat <- torch::torch_sigmoid(eta)
          ell1 <- co$y_t - co$ym1_or_size_t * p_hat
          neg_ell2 <- if (need_h) co$ym1_or_size_t * p_hat * (1 - p_hat) else NULL
        }
      } else if (identical(co$dist, "dpois_log")) {
        mu_p <- torch::torch_exp(torch::torch_clamp(eta, max = 50))
        lp_r <- co$const_obs_t + co$y_t * eta - mu_p
        if (need_g) {
          ell1 <- co$y_t - mu_p
          neg_ell2 <- if (need_h) mu_p else NULL
        }
      } else {
        inv_s2 <- 1 / (oc$sd_v * oc$sd_v)
        resid <- co$y_t - eta
        lp_r <- neg_half_log2pi_t - torch::torch_log(oc$sd_v) - 0.5 * resid * resid * inv_s2
        if (need_g) {
          ell1 <- resid * inv_s2
          neg_ell2 <- if (need_h) inv_s2$expand(c(C_b, Q, co$n_r)) else NULL
        }
      }

      if (!co$all_valid) {
        lp_r <- lp_r * co$obs_mask_t
        if (need_g) {
          ell1 <- ell1 * co$obs_mask_t
          if (need_h) neg_ell2 <- neg_ell2 * co$obs_mask_t
        }
      }
      ll_cqn <- ll_cqn + lp_r$view(c(C_b, Q, n_unit, co$L_u))$sum(dim = 4L)
      if (need_g) obs_derivs[[oi]] <- list(ell1 = ell1, neg_ell2 = neg_ell2)
    }

    ll_cn <- torch::torch_logsumexp(ll_cqn, dim = 2L) # [C, n_unit]
    inv_tau_s2 <- 1 / (pt$sd_tau * pt$sd_tau) # [C, K]
    diff_tau <- tau_ck - pt$mu_tau
    lp_tau_prior <- torch::torch_sum(neg_half_log2pi_t - torch::torch_log(pt$sd_tau) - 0.5 * diff_tau * diff_tau * inv_tau_s2, dim = 2L)
    neg_f <- -(pt$ll_out + lp_tau_prior + torch::torch_sum(ll_cn, dim = 2L))
    if (!need_g) return(list(neg_f = neg_f))

    pi_cqn <- torch::nnf_softmax(ll_cqn, dim = 2L) # [C, Q, n_unit]
    g_prior_neg <- diff_tau * inv_tau_s2

    if (!need_h) {
      if (is_diag_tau) {
        g_u_cn <- torch::torch_zeros(c(C_b, n_unit), dtype = f64, device = dev)
        for (oi in seq_along(compiled_obs)) {
          co <- compiled_obs[[oi]]
          if (co$M_tau == 0L) next
          oc <- pre$obs_cache[[oi]]
          od <- obs_derivs[[oi]]
          e1_bar <- torch::torch_sum(
            pi_cqn$unsqueeze(4L) * od$ell1$view(c(C_b, Q, n_unit, co$L_u)),
            dim = 2L
          )$reshape(c(C_b, co$n_r)) # [C, n_pad]
          for (sl in seq_len(co$M_tau)) {
            g_u_cn <- g_u_cn + (oc$w_sl[[sl]] * e1_bar)$view(c(C_b, n_unit, co$L_u))$sum(dim = 3L)
          }
        }
        g_data_ck <- scatter_unit_to_k(g_u_cn)
      } else {
        g_data_ck <- torch::torch_zeros(c(C_b, K), dtype = f64, device = dev)
        for (oi in seq_along(compiled_obs)) {
          co <- compiled_obs[[oi]]
          if (co$M_tau == 0L) next
          oc <- pre$obs_cache[[oi]]
          od <- obs_derivs[[oi]]
          e1_bar <- torch::torch_sum(
            pi_cqn$unsqueeze(4L) * od$ell1$view(c(C_b, Q, n_unit, co$L_u)),
            dim = 2L
          )$reshape(c(C_b, co$n_r)) # [C, n_pad]
          for (sl in seq_len(co$M_tau)) {
            tsl <- co$tau_slots[[sl]]
            g_data_ck <- g_data_ck + torch::torch_matmul(oc$w_sl[[sl]] * e1_bar, tsl$E_k_t$t())
          }
        }
      }
      return(list(neg_f = neg_f, g = -g_data_ck + g_prior_neg))
    }

    if (is_diag_tau) {
      d_cqn <- torch::torch_zeros(c(C_b, Q, n_unit), dtype = f64, device = dev)
      negB_cn <- torch::torch_zeros(c(C_b, n_unit), dtype = f64, device = dev)
      for (oi in seq_along(compiled_obs)) {
        co <- compiled_obs[[oi]]
        if (co$M_tau == 0L) next
        oc <- pre$obs_cache[[oi]]
        od <- obs_derivs[[oi]]
        w_neg_e2 <- torch::torch_sum(
          pi_cqn$unsqueeze(4L) * od$neg_ell2$view(c(C_b, Q, n_unit, co$L_u)),
          dim = 2L
        )$reshape(c(C_b, co$n_r)) # [C, n_pad]
        w_sum_r <- oc$w_sl[[1L]]
        if (co$M_tau > 1L) {
          for (sl in 2L:co$M_tau) w_sum_r <- w_sum_r + oc$w_sl[[sl]]
        }
        d_cqn <- d_cqn + (w_sum_r$unsqueeze(2L) * od$ell1)$view(c(C_b, Q, n_unit, co$L_u))$sum(dim = 4L)
        negB_cn <- negB_cn + (w_neg_e2 * w_sum_r * w_sum_r)$view(c(C_b, n_unit, co$L_u))$sum(dim = 3L)
      }
      g_bar_cn <- torch::torch_sum(pi_cqn * d_cqn, dim = 2L) # [C, n_unit]
      var_cn <- torch::torch_sum(pi_cqn * (d_cqn - g_bar_cn$unsqueeze(2L))^2, dim = 2L) # [C, n_unit]
      g_data_ck <- scatter_unit_to_k(g_bar_cn)
      C_diag <- scatter_unit_to_k(var_cn)
      negB_diag <- scatter_unit_to_k(negB_cn)
      g_neg <- -g_data_ck + g_prior_neg
      H_diag <- inv_tau_s2 + negB_diag - C_diag
      return(list(neg_f = neg_f, g = g_neg, H = H_diag))
    }

    d_cqnk <- torch::torch_zeros(c(C_b, Q, n_unit, K), dtype = f64, device = dev)
    negB_flat <- torch::torch_zeros(c(C_b, K * K), dtype = f64, device = dev)

    for (oi in seq_along(compiled_obs)) {
      co <- compiled_obs[[oi]]
      if (co$M_tau == 0L) next
      oc <- pre$obs_cache[[oi]]
      od <- obs_derivs[[oi]]
      w_neg_e2 <- torch::torch_sum(
        pi_cqn$unsqueeze(4L) * od$neg_ell2$view(c(C_b, Q, n_unit, co$L_u)),
        dim = 2L
      )$reshape(c(C_b, co$n_r)) # [C, n_pad]

      for (sl in seq_len(co$M_tau)) {
        tsl <- co$tau_slots[[sl]]
        g_sl_nl <- (oc$w_sl[[sl]]$unsqueeze(2L) * od$ell1)$view(c(C_b * Q, n_unit, co$L_u))$transpose(1L, 2L)$contiguous() # [n_unit, C_b*Q, L_u]
        d_ncqk <- torch::torch_matmul(g_sl_nl, tsl$M_uk_t) # [n_unit, C_b*Q, K]
        d_cqnk <- d_cqnk + d_ncqk$transpose(1L, 2L)$contiguous()$view(c(C_b, Q, n_unit, K))
      }
      for (kp in co$kk_pairs) {
        b_pair <- w_neg_e2 * oc$w_sl[[kp$s1]] * oc$w_sl[[kp$s2]] # [C, n_pad]
        negB_flat <- negB_flat + torch::torch_matmul(b_pair, kp$M_kk_t)
      }
    }

    g_bar_cnk <- torch::torch_sum(pi_cqn$unsqueeze(4L) * d_cqnk, dim = 2L) # [C, n_unit, K]
    g_data_ck <- torch::torch_sum(g_bar_cnk, dim = 2L) # [C, K]

    w_sqrt <- torch::torch_sqrt(torch::torch_clamp(pi_cqn, min = 0.0))$unsqueeze(4L)
    dm <- ((d_cqnk - g_bar_cnk$unsqueeze(2L)) * w_sqrt)$reshape(c(C_b, Q * n_unit, K))
    C_mat <- torch::torch_matmul(dm$transpose(2L, 3L), dm) # [C, K, K]

    H_prior_neg <- torch::torch_diag_embed(inv_tau_s2)
    negB_mat <- negB_flat$view(c(C_b, K, K))

    g_neg <- -g_data_ck + g_prior_neg
    H_neg <- H_prior_neg + negB_mat - C_mat
    H_neg <- 0.5 * (H_neg + H_neg$transpose(2L, 3L))
    list(neg_f = neg_f, g = g_neg, H = H_neg)
  }

  # 以 MAP 處的 τ̂ 作為純決定性起點（不跨輪快取，嚴格確保 (lp, grad) 為 φ 的純函數並維持 MCMC 詳細平衡！）
  st_map <- li$state(par_hat)
  tau_map_dev <- li$unpack(st_map$u)$to(dtype = f64, device = dev)$clone()$reshape(c(1L, K))

  batched_solve_tau <- function(pt_det, pre_det) {
    C_b <- pt_det$v_mat$shape[1L]
    tau <- tau_map_dev$expand(c(C_b, K))$clone()

    # 嚴格決定性求解：上限 18 步、tol_nw = 1e-8、收斂判準 < 1e-6，後續再走 1 步可微 IFT 壓至機器精度
    tol_nw <- 1e-8
    max_g_chain <- torch::torch_full(c(C_b), Inf, dtype = f64, device = dev)
    all_conv <- FALSE
    ev <- NULL
    for (it in seq_len(18L)) {
      ev <- inner_fgh(pt_det, pre_det, tau, mode = "fgh")
      max_g_chain <- torch::torch_amax(torch::torch_abs(ev$g), dim = 2L)
      if (isTRUE(as.logical((max_g_chain < tol_nw)$all()$item()))) {
        all_conv <- TRUE
        break
      }

      if (is_diag_tau) {
        h_safe <- torch::torch_where(ev$H > 1e-6, ev$H, torch::torch_clamp(torch::torch_abs(ev$H), min = 1.0))
        step <- torch::torch_where(
          torch::torch_isfinite(ev$g) & torch::torch_isfinite(h_safe),
          -ev$g / h_safe,
          torch::torch_zeros_like(ev$g)
        )
      } else {
        H_arr <- as.array(ev$H$detach()$to(device = "cpu"))
        g_mat_c <- as.matrix(ev$g$detach()$to(device = "cpu"))
        step_mat <- matrix(0.0, nrow = C_b, ncol = K)
        for (cc in seq_len(C_b)) {
          Hc <- matrix(H_arr[cc, , ], K, K)
          gc <- g_mat_c[cc, ]
          if (all(is.finite(Hc)) && all(is.finite(gc))) {
            Hc <- 0.5 * (Hc + t(Hc))
            solved <- FALSE
            for (lam in c(0, 1e-6, 1e-4, 1e-2, 1.0, 100.0)) {
              Hc_l <- if (lam == 0) Hc else (Hc + diag(lam, K))
              R_ch <- tryCatch(chol(Hc_l), error = function(e) NULL)
              if (!is.null(R_ch)) {
                step_mat[cc, ] <- backsolve(R_ch, forwardsolve(t(R_ch), -gc))
                solved <- TRUE
                break
              }
            }
            if (!solved) step_mat[cc, ] <- -gc
          }
        }
        step <- own_t(step_mat)
      }

      tau_next <- tau
      f_cur <- ev$neg_f
      done_c <- max_g_chain < tol_nw
      alpha <- 1.0
      for (ls in seq_len(8L)) {
        tau_cand <- tau + step * alpha
        f_cand <- inner_fgh(pt_det, pre_det, tau_cand, mode = "f")$neg_f
        imp <- (!done_c) & torch::torch_isfinite(f_cand) & (f_cand <= f_cur + 1e-10)
        tau_next <- torch::torch_where(imp$unsqueeze(2L), tau_cand, tau_next)
        f_cur <- torch::torch_where(imp, f_cand, f_cur)
        done_c <- done_c | imp
        if (isTRUE(as.logical(done_c$all()$item()))) break
        alpha <- alpha * 0.5
      }
      max_step <- as.numeric(torch::torch_max(torch::torch_abs(tau_next - tau))$item())
      tau <- tau_next
      if (is.finite(max_step) && max_step < 1e-10) break
    }
    ev_end <- if (all_conv) ev else inner_fgh(pt_det, pre_det, tau, mode = "fgh")
    max_g_end <- torch::torch_amax(torch::torch_abs(ev_end$g), dim = 2L)
    ok_conv <- torch::torch_isfinite(max_g_end) & (max_g_end < 1e-6)
    list(tau = tau$detach(), H = ev_end$H$detach(), ok = ok_conv)
  }

  par_hat_num <- unname(as.numeric(par_hat))
  lo_box <- as.numeric(obj$lower %||% rep(-Inf, length(par_hat_num)))
  hi_box <- as.numeric(obj$upper %||% rep(Inf, length(par_hat_num)))
  n_pad_max <- max(vapply(compiled_obs, \(co) co$n_r, integer(1)))
  elems_per_chain <- max(
    as.numeric(Q) * as.numeric(n_pad_max),
    if (is_diag_tau) as.numeric(Q) * as.numeric(n_unit) else as.numeric(Q) * as.numeric(n_unit) * as.numeric(K)
  )
  c_chunk_max <- max(1L, min(16L, as.integer(floor(6e6 / max(1.0, elems_per_chain)))))
  gc_period <- if (elems_per_chain > 2e5) 2L else 8L

  # 單一裝置（預設純 CPU）單次反向傳播：u_req [C_b, d] -> unpack -> 1 步 IFT -> lp_all -> 單次 autograd_grad！
  # 既有 16 位精確梯度（確保外層預條件 Hessian P_fd 零差分雜訊放大），又省去 2*d 倍擾動重複展開。
  val_grad_chunk <- function(u_mat_num) {
    C_b <- nrow(u_mat_num)
    d_col <- ncol(u_mat_num)
    in_box_r <- apply(u_mat_num, 1L, \(r) {
      all(is.finite(r)) &&
        (is.null(is_tr) || !any(is_tr & abs(r) > 15.0)) &&
        !any(is.finite(lo_box) & (r <= lo_box)) &&
        !any(is.finite(hi_box) & (r >= hi_box))
    })
    if (!any(in_box_r)) {
      return(list(lp = rep(-Inf, C_b), grad = matrix(0.0, nrow = C_b, ncol = d_col)))
    }
    u_safe_m <- u_mat_num
    if (!all(in_box_r)) {
      u_safe_m[!in_box_r, ] <- matrix(rep(par_hat_num, each = sum(!in_box_r)), nrow = sum(!in_box_r), ncol = d_col)
    }

    u_cpu_req <- own_t(u_safe_m, device = "cpu", requires_grad = TRUE)
    pt_cpu <- unpack_chains_cpu(u_cpu_req)
    same_cpu <- identical(dev$type, "cpu")
    pt_dev <- if (same_cpu) {
      pt_cpu
    } else {
      lapply(pt_cpu, \(t) t$detach()$to(dtype = f64, device = dev)$clone()$requires_grad_(TRUE))
    }

    sol <- torch::with_no_grad({
      pt_d <- detach_parts(pt_dev)
      pre_d <- prep_obs_for_phi(pt_d)
      s0 <- batched_solve_tau(pt_d, pre_d)
      if (is_diag_tau) {
        ok1 <- s0$ok & (torch::torch_isfinite(s0$H) & (s0$H > 1e-12))$all(dim = 2L)
        H1_safe <- torch::torch_where(ok1$unsqueeze(2L), s0$H, torch::torch_ones_like(s0$H))
        list(tau = s0$tau, H1_inv = 1.0 / H1_safe, ok1 = ok1)
      } else {
        chk1 <- cpu_pd_check_and_inv(s0$H, want_inv = TRUE)
        ok1 <- s0$ok & own_t(chk1$ok, dtype = torch::torch_bool())
        list(tau = s0$tau, H1_inv = chk1$inv_dev, ok1 = ok1)
      }
    })

    pre <- prep_obs_for_phi(pt_dev)
    ev1 <- inner_fgh(pt_dev, pre, sol$tau, mode = "fg")
    in_box_dev <- own_t(in_box_r, dtype = torch::torch_bool())
    g1_safe <- torch::torch_where(sol$ok1$unsqueeze(2L) & torch::torch_isfinite(ev1$g), ev1$g, torch::torch_zeros_like(ev1$g))
    tau_1 <- if (is_diag_tau) {
      sol$tau - sol$H1_inv * g1_safe
    } else {
      sol$tau - torch::torch_matmul(sol$H1_inv, g1_safe$unsqueeze(3L))$squeeze(3L)
    }

    ev2 <- inner_fgh(pt_dev, pre, tau_1, mode = "fgh")
    if (is_diag_tau) {
      ok_c <- in_box_dev & sol$ok1 & (torch::torch_isfinite(ev2$H) & (ev2$H > 1e-12))$all(dim = 2L)
      H2_safe <- torch::torch_where(ok_c$unsqueeze(2L), ev2$H, torch::torch_ones_like(ev2$H))
      hld <- 0.5 * torch::torch_sum(torch::torch_log(H2_safe), dim = 2L)
    } else {
      chk2 <- cpu_pd_check_and_inv(ev2$H, want_inv = FALSE)
      ok_c <- in_box_dev & sol$ok1 & own_t(chk2$ok, dtype = torch::torch_bool())
      H2_safe <- torch::torch_where(ok_c$view(c(C_b, 1L, 1L)), ev2$H, eye_K_dev$expand(c(C_b, K, K)))
      hld <- if (same_cpu) {
        0.5 * torch::linalg_slogdet(H2_safe)[[2L]]
      } else {
        pure_hld_and_inv(H2_safe, need_inv = FALSE)$hld
      }
    }

    lp_all <- -(ev2$neg_f + hld - half_K_log2pi_t)
    ok_c <- ok_c & torch::torch_isfinite(lp_all)
    lp_for_grad <- torch::torch_where(ok_c, lp_all, torch::torch_zeros_like(lp_all))

    if (same_cpu) {
      g_u <- torch::autograd_grad(lp_for_grad$sum(), u_cpu_req)[[1L]]
      grad_m <- as.matrix(g_u$detach())
    } else {
      g_pt_dev <- torch::autograd_grad(lp_for_grad$sum(), pt_dev, allow_unused = TRUE)
      s_terms <- list()
      for (ii in seq_along(pt_cpu)) {
        gi <- g_pt_dev[[ii]]
        if (!is_undefined_tensor(gi)) {
          s_terms[[length(s_terms) + 1L]] <- torch::torch_sum(pt_cpu[[ii]] * gi$detach()$to(device = "cpu")$clone())
        }
      }
      grad_m <- if (length(s_terms) > 0L) {
        as.matrix(torch::autograd_grad(Reduce(`+`, s_terms), u_cpu_req)[[1L]]$detach())
      } else {
        matrix(0.0, nrow = C_b, ncol = d_col)
      }
    }

    lp_out <- as.numeric(torch::torch_where(ok_c, lp_all, torch::torch_full_like(lp_all, -Inf))$detach()$to(device = "cpu"))
    if (!all(in_box_r)) grad_m[!in_box_r, ] <- 0.0
    bad_g <- !apply(grad_m, 1L, \(r) all(is.finite(r)))
    if (any(bad_g)) {
      lp_out[bad_g] <- -Inf
      grad_m[bad_g, ] <- 0.0
    }
    list(lp = lp_out, grad = grad_m)
  }

  gc_cnt <- 0L
  val_grad_fn <- function(u_mat_num) {
    gc_cnt <<- gc_cnt + 1L
    if (gc_cnt %% gc_period == 0L) gc(FALSE)
    if (!is.matrix(u_mat_num)) u_mat_num <- matrix(as.numeric(u_mat_num), nrow = 1L)
    C_tot <- nrow(u_mat_num)
    if (C_tot <= c_chunk_max) {
      return(val_grad_chunk(u_mat_num))
    }
    n_ch <- ceiling(C_tot / c_chunk_max)
    lp_res <- numeric(C_tot)
    gr_res <- matrix(0.0, nrow = C_tot, ncol = ncol(u_mat_num))
    for (ci in seq_len(n_ch)) {
      i1 <- (ci - 1L) * c_chunk_max + 1L
      i2 <- min(C_tot, ci * c_chunk_max)
      idx_c <- i1:i2
      rc <- val_grad_chunk(u_mat_num[idx_c, , drop = FALSE])
      lp_res[idx_c] <- rc$lp
      gr_res[idx_c, ] <- rc$grad
      if (n_ch > 1L) gc(FALSE)
    }
    list(lp = lp_res, grad = gr_res)
  }

  # ---- 5. 編譯期終極對帳：在 par_hat 與微擾點驗證 (fn, gr) 與原 obj 完全一致 ----
  p1 <- par_hat_num
  d_p <- length(p1)
  raw_step <- if (d_p == 1L) 0.02 else seq(-0.03, 0.03, length.out = d_p)
  for (jj in seq_len(d_p)) {
    if (raw_step[jj] == 0) raw_step[jj] <- 0.015
    if (is.finite(lo_box[jj]) && (p1[jj] + raw_step[jj] <= lo_box[jj] + 1e-6)) {
      raw_step[jj] <- abs(raw_step[jj])
    }
    if (is.finite(hi_box[jj]) && (p1[jj] + raw_step[jj] >= hi_box[jj] - 1e-6)) {
      raw_step[jj] <- -abs(raw_step[jj])
      if (is.finite(lo_box[jj]) && (p1[jj] + raw_step[jj] <= lo_box[jj] + 1e-6)) {
        raw_step[jj] <- 0.5 * (hi_box[jj] - p1[jj])
      }
    }
    if (!is.null(is_tr) && isTRUE(is_tr[jj]) && abs(p1[jj] + raw_step[jj]) > 14.9) {
      raw_step[jj] <- -sign(p1[jj]) * abs(raw_step[jj])
    }
  }
  p2 <- p1 + raw_step
  vg_test <- tryCatch(val_grad_fn(rbind(p1, p2)), error = function(e) {
    if (isTRUE(getOption("jaba.lq_trace"))) cat("\nlq_batch vg_test err:", conditionMessage(e), "\n")
    NULL
  })
  if (is.null(vg_test) || any(!is.finite(vg_test$lp))) return(NULL)

  for (ii in 1:2) {
    pi_v <- if (ii == 1L) p1 else p2
    fn_ref <- -as.numeric(obj$fn(pi_v))
    gr_ref <- -as.numeric(obj$gr(pi_v))
    rel_f <- abs(vg_test$lp[ii] - fn_ref) / (1 + abs(fn_ref))
    rel_g <- max(abs(vg_test$grad[ii, ] - gr_ref)) / (1 + max(abs(gr_ref)))
    if (!is.finite(rel_f) || !is.finite(rel_g) || rel_f > 1e-8 || rel_g > 1e-6) {
      return(NULL)
    }
  }
  list(val_grad_fn = val_grad_fn, device = dev, is_diag_tau = is_diag_tau)
}
