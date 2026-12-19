# exp-advb：外層參數的 Preconditioned Batched MALA / ChEES-HMC 抽樣（2026-12-20）
#
# 接 lumos::lumos_batched_mala() 或 lumos::lumos_chees_hmc()：
#   1. 以 advb_fit(se = TRUE) 的外層參數估計值為起點、vcov 為預條件矩陣（Cholesky 白化）。
#   2. 每條鏈各自維護獨立的引擎與眾數快取（避免多條鏈互相覆蓋 Comp::u 與 ψ 層暖啟動起點）。
#   3. 引擎最小化負對數目標 f，傳給 MALA 時取反為對數後驗 lp = -f、梯度 grad = -g；跨出 lower/upper 邊界時回傳 -Inf 拒絕。
#   4. 單位層若需抽樣（units = TRUE），在抽出的外層參數上以現成節點權重做一次重要性重抽樣（SIR），不對每個單位跑 MCMC。

advb_mala <- function(fit, sampler = c("mala", "chees_hmc"), n_chains = 16L, n_warmup = 100L, n_samples = 100L,
                      step_size = 0.25, target_accept = NULL, precond = NULL, init_sd = 0.2,
                      seed = 1L, threads = NULL, natural = TRUE, units = FALSE, unit_draws = 100L, trace = FALSE,
                      space = c("marginal", "joint"), ...) {
  if (!inherits(fit, "advb_fit")) stop("advb_mala: `fit` must be an advb_fit object from advb_fit()", call. = FALSE)
  sampler <- match.arg(sampler)
  space <- match.arg(space)
  sampler_fn <- if (sampler == "mala") lumos::lumos_batched_mala else lumos::lumos_chees_hmc
  spec <- fit$spec
  psi <- spec$psi
  th <- setdiff(names(fit$par), psi)
  x0_full <- advb_pack(fit$par[th])
  n_full <- length(x0_full)
  free_mask <- if (!is.null(fit$records$fixed_mask) && length(fit$records$fixed_mask) == n_full) {
    !as.logical(fit$records$fixed_mask)
  } else {
    rep(TRUE, n_full)
  }
  i_free <- which(free_mask)
  D <- length(i_free)
  if (D == 0L) stop("advb_mala: no free outer parameters to sample", call. = FALSE)
  x0 <- x0_full[i_free]
  full_x <- function(zf) replace(x0_full, i_free, zf)

  # 取出模式與資料，並重建與 fit 相同節點設定的獨立每鏈引擎
  if (advb_is_fun_model(spec$module)) {
    lj <- spec$module$lj
    prior <- spec$module$prior
    data <- spec$module$data
    lo <- spec$module$lower
    hi <- spec$module$upper
  } else {
    m <- fit$module
    lj <- advb_functional(m)
    prior <- advb_functional_prior(m)
    data <- fit$data
    lo <- NULL
    hi <- NULL
  }
  if (is.null(data) && spec$d > 0L) stop("advb_mala: `fit` does not retain `data`; refit with a current advb_fit()", call. = FALSE)
  if (is.null(prior) && spec$d > 0L) warning("advb_mala: the model has no prior(); sampling the likelihood under a flat prior", call. = FALSE)
  data <- if (length(data) > 0L) lapply(data, \(x) if (inherits(x, "torch_tensor")) x else advb_t(x)) else list()
  n <- if (length(data) > 0L) data[[1L]]$shape[1L] else as.integer(spec$module$n_unit %||% 0L)
  threads <- as.integer(threads %||% advb_cores())
  chunk <- fit$chunk %||% 1000L
  if (threads > 1L && n > 0L) chunk <- max(1L, min(chunk, as.integer(ceiling(n / threads))))

  if (spec$d == 0L) {
    nd <- list(M = 1L, K = 1L, d = 0L)
  } else {
    node_kind <- if (spec$nodes != "auto") spec$nodes else if (spec$d >= 4L && !isTRUE(spec$points_given)) "halton" else "grid"
    halton_mml <- node_kind == "halton" && spec$objective == "mml"
    K_used <- if (!is.null(fit$records$nodes_auto)) as.integer(fit$records$nodes_auto$K) else as.integer(spec$K %||% (if (halton_mml) 256L else 1L))
    nd <- if (halton_mml) {
      tmp <- advb_nodes(spec$d, "iwae", K = K_used, M = 1L, seed = spec$seed, per_unit = n, kind = "halton", scale = spec$node_scale %||% 1.3)
      tmp$objective <- "mml"
      tmp
    } else {
      advb_nodes(spec$d, spec$objective, points = spec$points, K = K_used, M = spec$M, seed = spec$seed)
    }
  }

  # 預條件矩陣：預設取 fit$vcov 的自由外層參數區塊（Cholesky 白化）
  pc <- precond
  if (is.null(pc) && !is.null(fit$vcov)) {
    pc <- fit$vcov[i_free, i_free, drop = FALSE]
  } else if (!is.null(pc) && nrow(pc) == n_full && ncol(pc) == n_full && D < n_full) {
    pc <- pc[i_free, i_free, drop = FALSE]
  }
  par_names <- unlist(lapply(th, \(nm) {
    k <- fit$par[[nm]]$numel()
    if (k == 1L) nm else sprintf("%s[%d]", nm, seq_len(k))
  }))[i_free]
  n_chains <- as.integer(n_chains)

  # 每條鏈獨立引擎：各自持有 Comp::u 與 ψ 層暖啟動起點，互不干擾
  # 僅在鏈數足夠填滿多核時啟用跨鏈平行，少鏈時改由單鏈內切塊平行
  use_batch <- spec$d > 0L && identical(fit$backend, "cpp") && n_chains > 1L && threads > 1L &&
    n_chains >= max(2L, as.integer(ceiling(threads / 2))) &&
    exists("lumos_unit_marginal_batch", envir = asNamespace("lumos"), inherits = FALSE)
  make_one <- function() {
    if (spec$d == 0L) {
      eng <- advb_engine_d0(lj = lj, data = data, prior = prior, n_unit = n)
      if (length(psi)) return(advb_psi(eng, psi, hess = "exact"))
      return(list(eval = function(par, grad = TRUE) {
        r <- eng$eval(par, grad = grad)
        list(f = r$f, g = if (grad) advb_pack(r$g_par))
      }))
    }
    if (identical(fit$backend, "cpp")) {
      # 跨鏈平行時，每條鏈內部用單執行緒與連續大塊（用未被 threads 切碎的 chunk_orig），並對所有 d >= 1 套用單位×節點記憶體上限
      ck <- if (use_batch) min(max(fit$chunk_orig %||% 2000L, 1L), n) else chunk
      thr_one <- if (use_batch) 1L else threads
      if (spec$d > 0L && !is.null(nd$K) && !is.null(nd$M)) {
        cell_cap <- if (isTRUE(nd$per_unit)) {
          if (thr_one > 1L) 32768L else 65536L
        } else {
          if (thr_one > 1L) 65536L else 131072L
        }
        ck <- max(1L, min(ck, as.integer(cell_cap %/% max(1L, as.integer(nd$K * nd$M)))))
      }
      e <- tryCatch(advb_engine_cpp(lj, data, spec$d, nd, fit$par, psi = psi, chunk = ck, prior = prior, threads = thr_one), error = \(e) NULL)
      if (!is.null(e)) return(e)
    }
    eng <- advb_engine(lj, data, n, spec$d, nd, chunk = chunk, prior = prior)
    if (length(psi)) return(advb_psi(eng, psi))
    list(eval = function(par, grad = TRUE) {
      r <- eng$eval(par, grad = grad)
      list(f = r$f, g = if (grad) advb_pack(r$g_par))
    })
  }
  chain_eng <- lapply(seq_len(n_chains), \(i) make_one())
  chain_par <- lapply(seq_len(n_chains), \(i) lapply(fit$par, \(t) t$detach()$clone()))
  if (use_batch && !all(vapply(chain_eng, \(e) is.function(e$um_fn), logical(1)))) use_batch <- FALSE

  # 邊界（只對自由外層參數檢查）
  lo_v <- if (!is.null(lo) && length(lo) == n_full) as.numeric(lo)[i_free] else rep(-Inf, D)
  hi_v <- if (!is.null(hi) && length(hi) == n_full) as.numeric(hi)[i_free] else rep(Inf, D)

  # 聯合空間 (phi, psi, u) 抽樣：無內層 Newton 與求積迴圈，直接透過 C++ mode "joint_fg" 跨鏈平行
  if (identical(space, "joint")) {
    if (spec$d == 0L) stop("advb_mala: space = \"joint\" requires unit-level integrate() variables (d >= 1)", call. = FALSE)
    if (!is.function(lj)) stop("advb_mala: space = \"joint\" is not available with latent classes yet", call. = FALSE)
    if (!identical(fit$backend, "cpp") || !exists("lumos_unit_marginal_batch", envir = asNamespace("lumos"), inherits = FALSE)) {
      stop("advb_mala: space = \"joint\" requires the lumos C++ backend (lumos >= 0.6.3)", call. = FALSE)
    }
    nd_lap <- advb_nodes(spec$d, "laplace")
    ck_u <- min(max(fit$chunk_orig %||% 2000L, 1L), n)
    u_eb <- advb_units(lj, fit$par, data, spec$d, nd_lap, chunk = ck_u)
    u0 <- as.numeric(u_eb$mean$reshape(-1L))
    sd_u <- pmax(as.numeric(u_eb$sd$reshape(-1L)), 1e-3)
    s0 <- if (length(psi)) advb_pack(fit$par[psi]) else numeric(0)
    q_psi <- length(s0)
    D_u <- as.integer(n * spec$d)
    D_tot <- D + q_psi + D_u
    z0_j <- c(x0, s0, u0)
    sd_phi <- if (!is.null(fit$vcov)) sqrt(pmax(diag(fit$vcov)[i_free], 1e-8)) else rep(0.2, D)
    sd_psi <- if (q_psi > 0L && !is.null(fit$vcov) && nrow(fit$vcov) >= n_full + q_psi) {
      sqrt(pmax(diag(fit$vcov)[n_full + seq_len(q_psi)], 1e-8))
    } else if (q_psi > 0L) {
      rep(0.2, q_psi)
    } else {
      numeric(0)
    }
    pc_j <- if (!is.null(precond)) precond else c(sd_phi, sd_psi, sd_u)
    eng_j <- lapply(seq_len(n_chains), \(i) advb_engine_cpp(lj, data, spec$d, nd_lap, fit$par, psi = psi, chunk = n, prior = prior, threads = 1L))
    um_fns_j <- lapply(eng_j, `[[`, "um_fn")
    psi_nm_j <- if (q_psi > 0L) unlist(lapply(psi, \(nm) {
      k <- fit$par[[nm]]$numel()
      if (k == 1L) nm else sprintf("%s[%d]", nm, seq_len(k))
    })) else character(0)
    par_names_j <- c(par_names, psi_nm_j, paste0("u[", seq_len(D_u), "]"))
    idx_phi <- seq_len(D)
    idx_psi <- if (q_psi > 0L) D + seq_len(q_psi) else integer(0)
    idx_u <- D + q_psi + seq_len(D_u)
    num_t <- function(t) as.numeric(t$detach())
    val_grad_j <- function(z_mat) {
      C <- nrow(z_mat)
      lp <- rep(-Inf, C)
      gr <- matrix(0, C, D_tot)
      valid <- rep(FALSE, C)
      for (c in seq_len(C)) {
        zc <- z_mat[c, ]
        zp <- zc[idx_phi]
        if (any(!is.finite(zc)) || any(zp < lo_v) || any(zp > hi_v)) next
        valid[c] <- TRUE
      }
      idx <- which(valid)
      if (length(idx) == 0L) return(list(lp = lp, grad = gr))
      z_t <- torch_tensor(z_mat, dtype = dt64())$clone()
      p_list <- if (D == n_full) {
        lapply(idx, \(c) z_t[c, idx_phi])
      } else {
        lapply(idx, \(c) torch_tensor(full_x(z_mat[c, idx_phi]), dtype = dt64())$clone())
      }
      psi_list <- if (q_psi > 0L) lapply(idx, \(c) z_t[c, idx_psi]) else NULL
      u_list <- lapply(idx, \(c) z_t[c, idx_u]$reshape(c(n, spec$d)))
      res_b <- lumos::lumos_unit_marginal_batch(um_fns_j[idx], "joint_fg", p_list, psi_list, M_list = u_list, threads = threads)
      for (k in seq_along(idx)) {
        c <- idx[k]
        rk <- res_b[[k]]
        if (is.null(rk) || length(rk) < 4L) next
        fv <- num_t(rk[[1L]])
        gp <- num_t(rk[[2L]])
        gpsi <- if (q_psi > 0L) num_t(rk[[3L]]) else numeric(0)
        gu <- num_t(rk[[4L]]$reshape(-1L))
        if (!is.finite(fv) || any(!is.finite(gp[i_free])) || any(!is.finite(gpsi)) || any(!is.finite(gu))) next
        lp[c] <- fv
        gr[c, ] <- c(gp[i_free], gpsi, gu)
      }
      list(lp = lp, grad = gr)
    }
    old_rng <- torch::torch_get_rng_state()
    on.exit(torch::torch_set_rng_state(old_rng), add = TRUE)
    args_j <- list(
      log_prob_fn = NULL,
      init = z0_j,
      n_chains = n_chains,
      n_warmup = as.integer(n_warmup),
      n_samples = as.integer(n_samples),
      step_size = step_size,
      precond = pc_j,
      init_sd = init_sd,
      par_names = par_names_j,
      seed = as.integer(seed),
      val_grad_fn = val_grad_j,
      trace = trace
    )
    if (!is.null(target_accept)) args_j$target_accept <- target_accept
    extra_dots <- list(...)
    if (length(extra_dots) > 0L) args_j <- utils::modifyList(args_j, extra_dots)
    res_j <- do.call(sampler_fn, args_j)
    draws_out <- res_j$draws[, , idx_phi, drop = FALSE]
    summ_out <- res_j$summary[idx_phi, , drop = FALSE]
    nat_out <- NULL
    if (isTRUE(natural) && advb_is_fun_model(spec$module) && is.function(spec$module$natural)) {
      nat_fn <- spec$module$natural
      S_j <- dim(draws_out)[1L]
      C_j <- dim(draws_out)[2L]
      first_p <- fit$par
      first_p[th] <- advb_unpack(full_x(draws_out[1L, 1L, ]), fit$par[th])
      y1 <- torch::with_no_grad(torch_cat(lapply(unname(nat_fn(first_p)), \(t) t$reshape(-1L))))
      K_nat <- y1$numel()
      nat_draws <- array(NA_real_, dim = c(S_j, C_j, K_nat))
      torch::with_no_grad({
        for (s_i in seq_len(S_j)) {
          for (c_i in seq_len(C_j)) {
            cur <- fit$par
            cur[th] <- advb_unpack(full_x(draws_out[s_i, c_i, ]), fit$par[th])
            y <- torch_cat(lapply(unname(nat_fn(cur)), \(t) t$reshape(-1L)))
            nat_draws[s_i, c_i, ] <- as.numeric(y$cpu())
          }
        }
      })
      nm_nat <- if (length(spec$module$natural_names) == K_nat) spec$module$natural_names else paste0("nat", seq_len(K_nat))
      flat <- matrix(nat_draws, nrow = S_j * C_j, ncol = K_nat)
      nat_out <- list(
        draws = nat_draws,
        summary = data.frame(
          par = nm_nat,
          mean = colMeans(flat),
          sd = apply(flat, 2L, stats::sd),
          q025 = apply(flat, 2L, stats::quantile, probs = 0.025, names = FALSE),
          q500 = apply(flat, 2L, stats::quantile, probs = 0.500, names = FALSE),
          q975 = apply(flat, 2L, stats::quantile, probs = 0.975, names = FALSE)
        )
      )
    }
    unit_out <- NULL
    if (isTRUE(units)) {
      S_j <- dim(res_j$draws)[1L]
      C_j <- dim(res_j$draws)[2L]
      u_flat <- matrix(res_j$draws[, , idx_u, drop = FALSE], nrow = S_j * C_j, ncol = D_u)
      u_arr <- array(u_flat, dim = c(S_j * C_j, n, spec$d))
      unit_out <- list(
        draws = u_arr,
        mean = apply(u_arr, c(2L, 3L), mean),
        sd = apply(u_arr, c(2L, 3L), stats::sd)
      )
    }
    return(structure(list(
      mcmc = res_j,
      draws = draws_out,
      summary = summ_out,
      natural = nat_out,
      units = unit_out,
      accept_rate = res_j$accept_rate,
      step_size = res_j$step_size,
      elapsed = res_j$elapsed,
      sampler = sampler,
      space = "joint",
      par_names = par_names
    ), class = "advb_mala"))
  }

  if (use_batch) {
    um_fns <- lapply(chain_eng, `[[`, "um_fn")
    vec_fn <- chain_eng[[1L]]$vec
    like_s <- chain_eng[[1L]]$like_s
    q_psi <- length(advb_pack(like_s))
    # 零解包（zero-unpack）快路徑：直接在向量張量上操作，避免每步每鏈重複 advb_unpack + torch_cat
    s_cache <- if (q_psi > 0L) {
      s0_t <- vec_fn(fit$par[psi])$detach()
      lapply(seq_len(n_chains), \(c) s0_t)
    }
    p_fixed_t <- if (D < n_full) torch_tensor(x0_full, dtype = dt64()) else NULL
    num_t <- function(t) as.numeric(t$detach())
    val_grad_fn <- function(z_mat) {
      C <- nrow(z_mat)
      lp <- rep(-Inf, C)
      gr <- matrix(0, C, D)
      valid <- rep(FALSE, C)
      for (c in seq_len(C)) {
        zc <- z_mat[c, ]
        if (any(!is.finite(zc)) || any(zc < lo_v) || any(zc > hi_v)) next
        valid[c] <- TRUE
      }
      idx <- which(valid)
      if (length(idx) == 0L) return(list(lp = lp, grad = gr))

      if (is.null(p_fixed_t)) {
        z_t <- torch_tensor(z_mat, dtype = dt64())$clone()
        p_list <- lapply(idx, \(c) z_t[c, ])
      } else {
        p_list <- lapply(idx, \(c) torch_tensor(full_x(z_mat[c, ]), dtype = dt64())$clone())
      }

      if (q_psi == 0L) {
        res_b <- lumos::lumos_unit_marginal_batch(um_fns[idx], "fgp", p_list, threads = threads)
        for (k in seq_along(idx)) {
          c <- idx[k]
          rk <- res_b[[k]]
          if (is.null(rk) || length(rk) < 2L) next
          fv <- num_t(rk[[1L]])
          gv <- num_t(rk[[2L]])
          if (!is.finite(fv) || any(!is.finite(gv[i_free]))) next
          lp[c] <- -fv
          gr[c, ] <- -gv[i_free]
        }
        return(list(lp = lp, grad = gr))
      }

      # ψ 層：每條鏈在 C++ 獨立完成阻尼 Newton + 回溯線搜尋 + outer + cross（零解包、無 R 鎖步等待）
      s_list <- s_cache[idx]
      res_b <- lumos::lumos_unit_marginal_batch(um_fns[idx], "laplace_psi", p_list, s_list, threads = threads)
      for (k in seq_along(idx)) {
        c <- idx[k]
        rk <- res_b[[k]]
        if (is.null(rk) || length(rk) < 3L) next
        fv <- num_t(rk[[1L]])
        gv <- num_t(rk[[2L]])
        if (!is.finite(fv) || any(!is.finite(gv[i_free]))) next
        lp[c] <- -fv
        gr[c, ] <- -gv[i_free]
        s_cache[[c]] <- rk[[3L]]$detach()
      }
      list(lp = lp, grad = gr)
    }
  } else {
    val_grad_fn <- function(z_mat) {
      C <- nrow(z_mat)
      lp <- rep(-Inf, C)
      gr <- matrix(0, C, D)
      for (c in seq_len(C)) {
        zc <- as.numeric(z_mat[c, ])
        if (any(!is.finite(zc)) || any(zc < lo_v) || any(zc > hi_v)) next
        cur <- chain_par[[c]]
        cur[th] <- advb_unpack(full_x(zc), fit$par[th])
        r <- tryCatch(chain_eng[[c]]$eval(cur, grad = TRUE), error = \(e) NULL)
        if (is.null(r) || !is.finite(r$f) || any(!is.finite(r$g[i_free]))) next
        lp[c] <- -as.numeric(r$f)
        gr[c, ] <- -as.numeric(r$g)[i_free]
        if (!is.null(r$par)) chain_par[[c]] <- r$par else chain_par[[c]] <- cur
      }
      list(lp = lp, grad = gr)
    }
  }

  old_rng <- torch::torch_get_rng_state()
  on.exit(torch::torch_set_rng_state(old_rng), add = TRUE)
  args <- list(
    log_prob_fn = NULL,
    init = x0,
    n_chains = n_chains,
    n_warmup = as.integer(n_warmup),
    n_samples = as.integer(n_samples),
    step_size = step_size,
    precond = pc,
    init_sd = init_sd,
    par_names = par_names,
    seed = as.integer(seed),
    val_grad_fn = val_grad_fn,
    trace = trace
  )
  if (!is.null(target_accept)) args$target_accept <- target_accept
  extra_dots <- list(...)
  if (length(extra_dots) > 0L) args <- utils::modifyList(args, extra_dots)
  res <- do.call(sampler_fn, args)

  # 自然尺度轉換（若有 natural(par)）
  nat_out <- NULL
  if (isTRUE(natural) && advb_is_fun_model(spec$module) && is.function(spec$module$natural)) {
    nat_fn <- spec$module$natural
    S <- dim(res$draws)[1L]
    C <- dim(res$draws)[2L]
    first_p <- fit$par
    first_p[th] <- advb_unpack(full_x(res$draws[1L, 1L, ]), fit$par[th])
    y1 <- torch::with_no_grad(torch_cat(lapply(unname(nat_fn(first_p)), \(t) t$reshape(-1L))))
    K_nat <- y1$numel()
    nat_draws <- array(NA_real_, dim = c(S, C, K_nat))
    torch::with_no_grad({
      for (s in seq_len(S)) {
        for (c in seq_len(C)) {
          cur <- fit$par
          cur[th] <- advb_unpack(full_x(res$draws[s, c, ]), fit$par[th])
          y <- torch_cat(lapply(unname(nat_fn(cur)), \(t) t$reshape(-1L)))
          nat_draws[s, c, ] <- as.numeric(y$cpu())
        }
      }
    })
    nm_nat <- if (length(spec$module$natural_names) == K_nat) spec$module$natural_names else paste0("nat", seq_len(K_nat))
    flat <- matrix(nat_draws, nrow = S * C, ncol = K_nat)
    nat_out <- list(
      draws = nat_draws,
      summary = data.frame(
        par = nm_nat,
        mean = colMeans(flat),
        sd = apply(flat, 2L, stats::sd),
        q025 = apply(flat, 2L, stats::quantile, probs = 0.025, names = FALSE),
        q500 = apply(flat, 2L, stats::quantile, probs = 0.500, names = FALSE),
        q975 = apply(flat, 2L, stats::quantile, probs = 0.975, names = FALSE)
      )
    )
  }

  # 單位層後驗抽樣（SIR：在抽出的外層參數上依節點權重做一次重抽樣）
  unit_out <- NULL
  if (isTRUE(units)) {
    if (spec$d == 0L) stop("advb_mala: units = TRUE requires unit-level integrate() variables (d >= 1)", call. = FALSE)
    if (!is.function(lj)) stop("advb_mala: units = TRUE is not available with latent classes yet", call. = FALSE)
    if (length(psi) > 0L) stop("advb_mala: units = TRUE with a psi layer is not implemented yet", call. = FALSE)
    if (nd$M != 1L) stop("advb_mala: units = TRUE needs one node set (M = 1)", call. = FALSE)
    S <- dim(res$draws)[1L]
    C <- dim(res$draws)[2L]
    flat <- matrix(res$draws, nrow = S * C, ncol = D)
    M_u <- min(as.integer(unit_draws), nrow(flat))
    pick <- unique(as.integer(round(seq(1, nrow(flat), length.out = M_u))))
    M_u <- length(pick)
    u_draws <- array(NA_real_, dim = c(M_u, n, spec$d))
    pu <- isTRUE(nd$per_unit)
    z_g <- if (!pu) nd$z$reshape(c(nd$K, spec$d))
    lw_g <- if (!pu) nd$logw$reshape(-1L)
    advb_with_seed(as.integer(seed) + 777L, {
      torch::torch_manual_seed(as.integer(seed) + 777L)
      for (idx_m in seq_len(M_u)) {
        cur <- fit$par
        cur[th] <- advb_unpack(full_x(flat[pick[idx_m], ]), fit$par[th])
        for (a in seq(1L, n, by = chunk)) {
          len <- min(chunk, n - a + 1L)
          dat_c <- lapply(data, \(t) t$narrow(1L, a, len))
          e <- with_enable_grad(advb_solve(lj, cur, torch_zeros(c(len, spec$d), dtype = dt64()), dat_c, k = 0L))
          torch::with_no_grad({
            if (pu) {
              ndc <- if (isTRUE(nd$lazy)) advb_nodes_at(nd, a:(a + len - 1L)) else list(z = nd$z$narrow(1L, a, len), logw = nd$logw$narrow(1L, a, len))
              x <- e$c$detach()$unsqueeze(2L) + torch_einsum("nsj,nkj->nsk", list(ndc$z$reshape(c(len, nd$K, spec$d)), e$A$detach()))
              lw <- ndc$logw$reshape(c(len, nd$K))
            } else {
              x <- e$c$detach()$unsqueeze(2L) + torch_einsum("sj,nkj->nsk", list(z_g, e$A$detach()))
              lw <- lw_g
            }
            w <- nnf_softmax(lj(cur, x, dat_c) + lw, dim = 2L)
            # 逐單位依權重抽 1 個節點（SIR）
            cdf <- w$cumsum(dim = 2L)
            u_r <- torch_rand(c(len, 1L), dtype = dt64())
            chosen <- (cdf < u_r)$to(dtype = torch_long())$sum(dim = 2L)$clamp(max = nd$K - 1L) + 1L
            idx_g <- chosen$unsqueeze(2L)$unsqueeze(3L)$expand(c(len, 1L, spec$d))
            u_draws[idx_m, a:(a + len - 1L), ] <- as.matrix(x$gather(2L, idx_g)$squeeze(2L)$cpu())
          })
        }
      }
    })
    unit_out <- list(
      draws = u_draws,
      mean = apply(u_draws, c(2L, 3L), mean),
      sd = apply(u_draws, c(2L, 3L), stats::sd)
    )
  }

  structure(list(
    mcmc = res,
    draws = res$draws,
    summary = res$summary,
    natural = nat_out,
    units = unit_out,
    accept_rate = res$accept_rate,
    step_size = res$step_size,
    elapsed = res$elapsed,
    sampler = sampler,
    par_names = par_names
  ), class = "advb_mala")
}

print.advb_mala <- function(x, digits = 3L, ...) {
  cat(sprintf("advb_mala (%s): %d chains x %d draws | accept %.2f | step %.4g | %.2f s\n",
    x$sampler, dim(x$draws)[2L], dim(x$draws)[1L], x$accept_rate, x$step_size, x$elapsed))
  tab <- if (!is.null(x$natural)) x$natural$summary else x$summary
  print(tab, digits = digits, row.names = FALSE)
  invisible(x)
}

summary.advb_mala <- function(object, natural = TRUE, ...) {
  if (isTRUE(natural) && !is.null(object$natural)) object$natural$summary else object$summary
}
