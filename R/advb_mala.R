# exp-advb：外層參數的 Preconditioned Batched MALA / ChEES-HMC 抽樣（2026-12-20）
#
# 接 lumos::lumos_batched_mala() 或 lumos::lumos_chees_hmc()：
#   1. 以 advb_fit(se = TRUE) 的外層參數估計值為起點、vcov 為預條件矩陣（Cholesky 白化）。
#   2. 每條鏈各自維護獨立的引擎與眾數快取（避免多條鏈互相覆蓋 Comp::u 與 ψ 層暖啟動起點）。
#   3. 引擎最小化負對數目標 f，傳給 MALA 時取反為對數後驗 lp = -f、梯度 grad = -g；跨出 lower/upper 邊界時回傳 -Inf 拒絕。
#   4. 單位層若需抽樣（units = TRUE），在抽出的外層參數上以現成節點權重做一次重要性重抽樣（SIR），不對每個單位跑 MCMC。

advb_mala <- function(fit, sampler = c("mala", "chees_hmc"), n_chains = 16L, n_warmup = 100L, n_samples = 100L,
                      step_size = 0.25, target_accept = NULL, precond = NULL, init_sd = 0.2,
                      seed = 1L, threads = NULL, natural = TRUE, units = FALSE, unit_draws = 100L, trace = FALSE, ...) {
  if (!inherits(fit, "advb_fit")) stop("advb_mala: `fit` must be an advb_fit object from advb_fit()", call. = FALSE)
  sampler <- match.arg(sampler)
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
  use_batch <- spec$d > 0L && identical(fit$backend, "cpp") && n_chains > 1L && threads > 1L &&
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
      # 跨鏈平行時，每條鏈內部用單執行緒與連續大塊，避免內層反覆切執行緒
      ck <- if (use_batch) min(max(fit$chunk %||% 2000L, 1L), n) else chunk
      thr_one <- if (use_batch) 1L else threads
      if (isTRUE(nd$per_unit)) ck <- max(1L, min(ck, (if (thr_one > 1L) 32768L else 65536L) %/% as.integer(nd$K * nd$M)))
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

  if (use_batch) {
    um_fns <- lapply(chain_eng, `[[`, "um_fn")
    vec_fn <- chain_eng[[1L]]$vec
    like_s <- chain_eng[[1L]]$like_s
    q_psi <- length(advb_pack(like_s))
    num_t <- function(t) as.numeric(t$detach())
    val_grad_fn <- function(z_mat) {
      C <- nrow(z_mat)
      lp <- rep(-Inf, C)
      gr <- matrix(0, C, D)
      valid <- rep(FALSE, C)
      p_list <- vector("list", C)
      cur_list <- vector("list", C)
      for (c in seq_len(C)) {
        zc <- as.numeric(z_mat[c, ])
        if (any(!is.finite(zc)) || any(zc < lo_v) || any(zc > hi_v)) next
        cur <- chain_par[[c]]
        cur[th] <- advb_unpack(full_x(zc), fit$par[th])
        cur_list[[c]] <- cur
        p_list[[c]] <- vec_fn(cur[th])
        valid[c] <- TRUE
      }
      idx <- which(valid)
      if (length(idx) == 0L) return(list(lp = lp, grad = gr))

      if (q_psi == 0L) {
        res_b <- lumos::lumos_unit_marginal_batch(um_fns[idx], "fgp", p_list[idx], threads = threads)
        for (k in seq_along(idx)) {
          c <- idx[k]
          rk <- res_b[[k]]
          if (is.null(rk) || length(rk) < 2L) next
          fv <- num_t(rk[[1L]])
          gv <- num_t(rk[[2L]])
          if (!is.finite(fv) || any(!is.finite(gv[i_free]))) next
          lp[c] <- -fv
          gr[c, ] <- -gv[i_free]
          chain_par[[c]] <- cur_list[[c]]
        }
        return(list(lp = lp, grad = gr))
      }

      # ψ 層：所有活躍鏈同步進行鎖步（lock-step）Newton 求解與平行回溯線搜尋
      s_list <- lapply(seq_len(C), \(c) if (valid[c]) vec_fn(cur_list[[c]][psi]) else NULL)
      r_list <- vector("list", C)
      active <- valid
      r_init <- lumos::lumos_unit_marginal_batch(um_fns[idx], "fgh", p_list[idx], s_list[idx], threads = threads)
      for (k in seq_along(idx)) {
        c <- idx[k]
        rk <- r_init[[k]]
        if (is.null(rk) || length(rk) < 3L || !is.finite(num_t(rk[[1L]])) ||
            any(!is.finite(num_t(rk[[2L]]))) || any(!is.finite(num_t(rk[[3L]])))) {
          active[c] <- FALSE
        } else {
          r_list[[c]] <- rk
        }
      }
      converged <- rep(FALSE, C)
      for (it in seq_len(50L)) {
        act_idx <- which(active)
        if (length(act_idx) == 0L) break
        step_list <- vector("list", C)
        f_old <- rep(NA_real_, C)
        for (c in act_idx) {
          rk <- r_list[[c]]
          f_old[c] <- num_t(rk[[1L]])
          H <- 0.5 * (rk[[3L]] + rk[[3L]]$t())
          ch <- linalg_cholesky_ex(H)
          step_c <- if (as.integer(ch$info$item()) == 0L) {
            -torch_cholesky_solve(rk[[2L]]$unsqueeze(2L), ch$L)$squeeze(2L)
          } else {
            eg <- linalg_eigh(H)
            lam <- eg[[1L]]$abs()$clamp(min = 1e-6)
            -torch_matmul(eg[[2L]], torch_matmul(eg[[2L]]$t(), rk[[2L]]$unsqueeze(2L)) / lam$unsqueeze(2L))$squeeze(2L)
          }
          step_list[[c]] <- step_c
        }
        # 平行回溯線搜尋：所有尚未接受試探步的鏈同時呼叫 C++ batch
        ls_need <- active
        al <- rep(1, C)
        accepted <- rep(FALSE, C)
        for (ls_it in seq_len(21L)) {
          ls_idx <- which(ls_need)
          if (length(ls_idx) == 0L) break
          s_try <- lapply(ls_idx, \(c) s_list[[c]] + al[c] * step_list[[c]])
          rc_b <- lumos::lumos_unit_marginal_batch(um_fns[ls_idx], "fgh", p_list[ls_idx], s_try, threads = threads)
          for (k in seq_along(ls_idx)) {
            c <- ls_idx[k]
            rc <- rc_b[[k]]
            if (!is.null(rc) && length(rc) >= 3L && is.finite(num_t(rc[[1L]])) &&
                all(is.finite(num_t(rc[[2L]]))) && all(is.finite(num_t(rc[[3L]]))) &&
                num_t(rc[[1L]]) <= f_old[c] + 1e-10) {
              s_list[[c]] <- s_try[[k]]
              r_list[[c]] <- rc
              ls_need[c] <- FALSE
              accepted[c] <- TRUE
            } else {
              al[c] <- al[c] * 0.5
              if (al[c] < 1e-6) {
                ls_need[c] <- FALSE
                active[c] <- FALSE
              }
            }
          }
        }
        for (c in act_idx) {
          if (!accepted[c]) {
            active[c] <- FALSE
            next
          }
          if (max(abs(num_t(step_list[[c]])) * al[c]) < 1e-8) {
            active[c] <- FALSE
            converged[c] <- TRUE
          }
        }
      }
      # 檢查收斂與 Hessian 正定，再分別做一次平行 outer 與 cross 批次求值
      conv_idx <- which(converged)
      if (length(conv_idx) == 0L) return(list(lp = lp, grad = gr))
      pd_ok <- rep(FALSE, C)
      f_lap <- rep(NA_real_, C)
      W_list <- vector("list", C)
      for (c in conv_idx) {
        rk <- r_list[[c]]
        g_end <- max(abs(num_t(rk[[2L]])))
        h_sc <- 1 + max(abs(num_t(rk[[3L]])))
        if (!is.finite(g_end) || g_end > 1e-4 * h_sc) next
        H <- 0.5 * (rk[[3L]] + rk[[3L]]$t())
        ch <- linalg_cholesky_ex(H)
        if (as.integer(ch$info$item()) != 0L) next
        L <- ch$L
        f_lap[c] <- num_t(rk[[1L]]) + num_t(L$diag()$log()$sum()) - 0.5 * q_psi * log(2 * pi)
        W_list[[c]] <- torch_cholesky_inverse(L)
        pd_ok[c] <- TRUE
      }
      ok_idx <- which(pd_ok)
      if (length(ok_idx) == 0L) return(list(lp = lp, grad = gr))
      out_b <- lumos::lumos_unit_marginal_batch(um_fns[ok_idx], "outer", p_list[ok_idx], s_list[ok_idx], M_list = W_list[ok_idx], threads = threads)
      v_list <- vector("list", length(ok_idx))
      keep_cr <- rep(FALSE, length(ok_idx))
      for (k in seq_along(ok_idx)) {
        c <- ok_idx[k]
        ok_o <- out_b[[k]]
        if (!is.null(ok_o) && length(ok_o) >= 2L) {
          v_list[[k]] <- torch_matmul(W_list[[c]], ok_o[[2L]])
          keep_cr[k] <- TRUE
        }
      }
      cr_pos <- which(keep_cr)
      if (length(cr_pos) == 0L) return(list(lp = lp, grad = gr))
      cr_idx <- ok_idx[cr_pos]
      cr_b <- lumos::lumos_unit_marginal_batch(um_fns[cr_idx], "cross", p_list[cr_idx], s_list[cr_idx], M_list = v_list[cr_pos], threads = threads)
      for (m in seq_along(cr_pos)) {
        k <- cr_pos[m]
        c <- cr_idx[m]
        cb <- cr_b[[m]]
        if (is.null(cb) || length(cb) < 1L) next
        gv <- num_t(out_b[[k]][[1L]] - cb[[1L]])
        if (!is.finite(f_lap[c]) || any(!is.finite(gv[i_free]))) next
        lp[c] <- -f_lap[c]
        gr[c, ] <- -gv[i_free]
        cur <- cur_list[[c]]
        cur[psi] <- advb_unpack(num_t(s_list[[c]]), like_s)
        chain_par[[c]] <- cur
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
