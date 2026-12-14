# M3: 純 torch 內層 Laplace 引擎（|> laplace()）
# 支援：
#   - 1D / 多維分組隨機效果（自動依 unit_labels 偵測區塊對角結構，批次求導與 Cholesky）
#   - 交叉隨機效果 / 巢套隨機效果（一般稠密 K x K Hessian + Cholesky）
# 內層以阻尼牛頓 + 回溯線搜尋找眾數 û(ψ)，外層以隱函數定理（IFT）單次 VJP 精確計梯度。

#' Build a pure-torch Laplace objective {par, fn, gr, he, report, scores, env}
#' @noRd
torch_laplace_prog_obj <- function(prog, he_mode = "none", max_iter = 60L, tol = 1e-10,
                                   eval_joint_fn = NULL, refresh_inner_fn = NULL,
                                   eval_louis_fn = NULL) {
  ir <- prog$meta$ir
  rnd_vars <- ir$layer$vars$random
  if (length(rnd_vars) == 0L) {
    stop("torch_laplace_obj: the model has no `random` (|> laplace()) variable", call. = FALSE)
  }
  if (is.null(eval_joint_fn) &&
      (length(ir$layer$vars$sr) > 0L || length(ir$layer$vars$marginalize) > 0L)) {
    stop("torch_laplace_obj: combined |> laplace() with |> integrate() or |> enumerate() is not supported yet",
      call. = FALSE)
  }
  joint_fn <- eval_joint_fn %||% prog$eval_total

  # 整理所有 random 變數的扁平化配置與散射資訊
  rnd_specs <- list()
  off <- 0L
  for (v in rnd_vars) {
    idx_v <- as.integer(ir$layer$idx[[v]])
    n_v <- length(idx_v)
    val0 <- as.numeric(ir$values[[v]])
    n_tot <- length(val0)
    dims <- ir$vars[[v]]$dims %||% n_tot
    sl_pos <- off + seq_len(n_v)
    rem <- setdiff(seq_len(n_tot), idx_v)
    rnd_specs[[v]] <- list(
      n_v = n_v,
      n_tot = n_tot,
      dims = dims,
      idx_v = idx_v,
      sl_pos_t = tl(sl_pos),
      full = (n_v == n_tot && identical(idx_v, seq_len(n_tot))),
      rem = rem,
      rem_t = if (length(rem) > 0L) tt(val0[rem]) else NULL,
      ord_t = if (length(rem) > 0L) tl(order(c(idx_v, rem))) else NULL
    )
    off <- off + n_v
  }
  K <- off

  split_u <- function(u_flat) {
    out <- vector("list", length(rnd_vars))
    names(out) <- rnd_vars
    for (v in rnd_vars) {
      sp <- rnd_specs[[v]]
      u_v <- if (length(rnd_vars) == 1L && sp$full) u_flat else u_flat$index_select(1L, sp$sl_pos_t)
      if (!sp$full) {
        if (length(sp$rem) > 0L) {
          u_v <- torch::torch_cat(list(u_v, sp$rem_t), dim = 1L)$index_select(1L, sp$ord_t)
        } else {
          u_v <- u_v$index_select(1L, tl(order(sp$idx_v)))
        }
      }
      out[[v]] <- u_v
    }
    out
  }

  # 偵測區塊對角結構（unit_labels；支援等維區塊與異質維度區塊 d_max <= 16 之精確單位補齊！）
  ul <- unit_labels(ir, rnd_vars, character(), ir$layer$idx[rnd_vars])
  counts <- tabulate(ul$elem_unit, nbins = ul$n_unit)
  is_block <- ul$n_unit > 1L && !anyNA(ul$elem_unit) && all(counts >= 1L) && max(counts) <= 16L
  if (is_block && length(ir$layer$vars$sr) > 0L) {
    all_lat <- c(rnd_vars, ir$layer$vars$sr)
    ul_all <- unit_labels(ir, all_lat, character(), ir$layer$idx[all_lat])
    is_block <- identical(ul_all$n_unit, ul$n_unit)
  }

  has_pad <- FALSE
  active_pad_pos_t <- NULL
  pad_pos_t <- NULL
  if (is_block) {
    n_unit <- ul$n_unit
    d_u <- as.integer(max(counts))
    has_pad <- length(unique(counts)) > 1L
    perm <- order(ul$elem_unit)
    inv_perm_t <- tl(order(perm))
    u_shape <- if (d_u == 1L) c(n_unit) else c(n_unit, d_u)
    if (has_pad) {
      # 建立 (n_unit, d_u) row-major 攤平位置表：活躍位置抽回 u_flat，補齊位置加 0.5 * u_pad^2（H_pad = 1, log(1) = 0！）
      act_pos <- integer(K)
      pad_pos <- integer(n_unit * d_u - K)
      a_k <- 0L
      p_k <- 0L
      for (uu in seq_len(n_unit)) {
        cu <- counts[uu]
        base_u <- (uu - 1L) * d_u
        if (cu > 0L) {
          act_pos[a_k + seq_len(cu)] <- base_u + seq_len(cu)
          a_k <- a_k + cu
        }
        if (cu < d_u) {
          rem_u <- d_u - cu
          pad_pos[p_k + seq_len(rem_u)] <- base_u + cu + seq_len(rem_u)
          p_k <- p_k + rem_u
        }
      }
      active_pad_pos_t <- tl(act_pos)
      pad_pos_t <- tl(pad_pos)
    }
    unpack_block_u <- function(u_t) {
      u_flat <- if (d_u == 1L) u_t else u_t$reshape(c(-1L))
      if (has_pad) u_flat <- u_flat$index_select(1L, active_pad_pos_t)
      if (!identical(perm, seq_len(K))) u_flat <- u_flat$index_select(1L, inv_perm_t)
      u_flat
    }
    eval_joint <- function(p_t, u_t) {
      val <- joint_fn(p_t, split_u(unpack_block_u(u_t)))
      if (has_pad) {
        u_pad_vals <- u_t$reshape(c(-1L))$index_select(1L, pad_pos_t)
        val <- val + ts(0.5) * torch::torch_sum(u_pad_vals * u_pad_vals)
      }
      val
    }
  } else {
    n_unit <- 1L
    d_u <- K
    u_shape <- c(K)
    unpack_block_u <- function(u_t) u_t
    eval_joint <- function(p_t, u_t) {
      joint_fn(p_t, split_u(u_t))
    }
  }

  # 供 eval_louis_fn 先驗區塊著色用（利用 ul 的區塊對角結構，最多 max(counts) 次反傳）
  ul_info <- NULL
  if (!is_block && !is.null(eval_louis_fn) && ul$n_unit > 1L && !anyNA(ul$elem_unit) &&
      all(counts >= 1L) && max(counts) <= 16L) {
    max_blk <- as.integer(max(counts))
    if (max_blk == 1L) {
      ul_info <- list(max_blk = 1L)
    } else {
      blk_members <- split(seq_len(K), ul$elem_unit)
      colors <- vector("list", max_blk)
      for (cid in seq_len(max_blk)) {
        col_k <- integer(0)
        row_k <- integer(0)
        flat_k <- integer(0)
        for (mem in blk_members) {
          if (cid <= length(mem)) {
            kc <- mem[cid]
            col_k <- c(col_k, kc)
            row_k <- c(row_k, mem)
            flat_k <- c(flat_k, (kc - 1L) * K + mem)
          }
        }
        colors[[cid]] <- list(idx_t = tl(col_k), row_idx_t = tl(row_k), flat_idx_t = tl(flat_k))
      }
      ul_info <- list(max_blk = max_blk, colors = colors)
    }
  }
  louis_ok <- !is_block && !is.null(eval_louis_fn)

  # ---- 計算 (f, g_u) 與 (f, g_u, H_uu) 與對數行列式 / 線性求解 ----
  compute_fg <- function(p_t, u_t) {
    f_val <- eval_joint(p_t, u_t)
    g_u <- torch::autograd_grad(f_val, u_t, create_graph = FALSE)[[1L]]
    list(f = f_val, g = g_u)
  }

  compute_fgh <- function(p_t, u_t, create_graph = FALSE) {
    if (louis_ok) {
      res_l <- eval_louis_fn(p_t, split_u(u_t), u_t, rnd_specs, K, ul_info = ul_info, create_graph = create_graph)
      if (!is.null(res_l)) {
        g_u <- torch::autograd_grad(res_l$f, u_t, create_graph = create_graph, retain_graph = create_graph)[[1L]]
        return(list(f = res_l$f, g = g_u, H = res_l$H))
      }
      louis_ok <<- FALSE
    }
    f_val <- eval_joint(p_t, u_t)
    g_u <- torch::autograd_grad(f_val, u_t, create_graph = TRUE)[[1L]]
    if (is_block && d_u == 1L) {
      h_diag <- torch::autograd_grad(torch::torch_sum(g_u), u_t,
        create_graph = create_graph, retain_graph = create_graph)[[1L]]
      return(list(f = f_val, g = g_u, H = h_diag))
    }
    if (is_block && d_u > 1L) {
      cols <- lapply(seq_len(d_u), \(j) {
        torch::autograd_grad(torch::torch_sum(g_u[, j]), u_t,
          create_graph = create_graph, retain_graph = (j < d_u || create_graph))[[1L]]
      })
      H <- torch::torch_stack(cols, dim = 3L)
      H <- tt(0.5) * (H + H$transpose(2L, 3L))
      return(list(f = f_val, g = g_u, H = H))
    }
    # 一般稠密 K x K
    cols <- lapply(seq_len(K), \(j) {
      torch::autograd_grad(g_u[j], u_t,
        create_graph = create_graph, retain_graph = (j < K || create_graph))[[1L]]
    })
    H <- torch::torch_stack(cols, dim = 2L)
    H <- tt(0.5) * (H + H$t())
    list(f = f_val, g = g_u, H = H)
  }

  # 帶 Levenberg-Marquardt 阻尼的 Cholesky / 正定分解（牛頓階段使用，不進計算圖）
  factor_hessian <- function(H_det) {
    if (is_block && d_u == 1L) {
      h_safe <- torch::torch_clamp(H_det, min = 1e-8)
      return(list(h_diag = h_safe))
    }
    eye <- if (is_block) {
      torch::torch_eye(d_u, dtype = dt64())$unsqueeze(1L)
    } else {
      torch::torch_eye(K, dtype = dt64())
    }
    ridges <- c(0, 1e-6, 1e-4, 1e-2, 1, 100, 1e4)
    for (lam in ridges) {
      H_try <- if (lam == 0) H_det else H_det + lam * eye
      L_try <- tryCatch(torch::linalg_cholesky(H_try), error = function(e) NULL)
      if (!is.null(L_try)) {
        return(list(L = L_try))
      }
    }
    stop("torch_laplace_obj: inner Hessian is not positive definite even after damping", call. = FALSE)
  }

  solve_hessian <- function(fac, rhs) {
    if (is_block && d_u == 1L) {
      return(rhs / fac$h_diag)
    }
    if (is_block && d_u > 1L) {
      return(torch::torch_cholesky_solve(rhs$unsqueeze(3L), fac$L)$squeeze(3L))
    }
    torch::torch_cholesky_solve(rhs$unsqueeze(2L), fac$L)$squeeze(2L)
  }

  # 可微分的 0.5 * log|H|（供外層 fn 與 IFT gr 使用；非正定時回傳 Inf 讓外層線搜尋回退，絕不靜默夾成 1e-12）
  half_logdet <- function(H) {
    if (is_block && d_u == 1L) {
      bad <- H <= ts(0)
      if (isTRUE(as.logical(bad$any()$item()))) return(ts(Inf))
      return(torch::torch_sum(torch::torch_log(H)) * ts(0.5))
    }
    ch <- torch::linalg_cholesky_ex(H)
    if (max(as.integer(ch$info$to(device = "cpu"))) > 0L) return(ts(Inf))
    L <- ch$L
    if (is_block && d_u > 1L) {
      diag_L <- torch::torch_diagonal(L, dim1 = 2L, dim2 = 3L)
      return(torch::torch_sum(torch::torch_log(diag_L)))
    }
    torch::torch_sum(torch::torch_log(torch::torch_diagonal(L)))
  }

  # 隱函數定理（IFT）精確無阻尼線性求解 H v = rhs（只有在 H 奇異時才發警告並加極小數值保護）
  solve_exact_hessian <- function(H_det, rhs) {
    if (is_block && d_u == 1L) {
      if (isTRUE(as.logical((H_det <= ts(0))$any()$item()))) {
        warning("torch_laplace_obj: inner 1D Hessian is non-positive at mode during IFT gradient", call. = FALSE)
        return(rhs / torch::torch_clamp(H_det, min = 1e-8))
      }
      return(rhs / H_det)
    }
    ch <- torch::linalg_cholesky_ex(H_det)
    if (max(as.integer(ch$info$to(device = "cpu"))) == 0L) {
      if (is_block && d_u > 1L) {
        return(torch::torch_cholesky_solve(rhs$unsqueeze(3L), ch$L)$squeeze(3L))
      }
      return(torch::torch_cholesky_solve(rhs$unsqueeze(2L), ch$L)$squeeze(2L))
    }
    warning("torch_laplace_obj: inner Hessian is not positive definite at mode during IFT gradient; applying ridge fallback",
      call. = FALSE)
    solve_hessian(factor_hessian(H_det), rhs)
  }

  # ---- 內層阻尼牛頓 + 回溯線搜尋（熱啟動快取 + 弦牛頓沿用 H + fn/gr 同點 memo 快取） ----
  cache <- new.env(parent = emptyenv())
  cache$u <- torch::torch_zeros(u_shape, dtype = dt64())
  cache$last_p <- NULL
  cache$last_max_g <- 0
  cache$f_hat <- NULL
  cache$H_hat <- NULL
  cache$last_fac <- NULL

  refresh_inner <- function(p_det, u_det) {
    if (!is.null(refresh_inner_fn)) {
      u_flat <- if (is_block && d_u > 1L) u_det$reshape(c(-1L)) else u_det
      if (is_block && !identical(perm, seq_len(K))) u_flat <- u_flat$index_select(1L, inv_perm_t)
      refresh_inner_fn(p_det, split_u(u_flat))
    }
  }

  # need_H = FALSE（TE88）：收斂後不另外在眾數重算 f 與 H（cache$H_hat 設為 NULL）。給 gr 用：gr 自己會在眾數用 Louis
  # 算 f 與 H，再回填快取
  find_mode <- function(p_t, need_H = TRUE) {
    p_det <- p_t$detach()
    p_key <- as.numeric(p_det$to(device = "cpu"))
    if (!is.null(cache$last_p) && identical(p_key, cache$last_p) && !is.null(cache$H_hat) &&
        cache$last_max_g < sqrt(tol)) {
      return(cache$u)
    }
    u_cur <- cache$u$detach()
    used_warm <- TRUE
    u_zero <- torch::torch_zeros(u_shape, dtype = dt64())
    f0 <- as.numeric(torch::with_no_grad(eval_joint(p_det, u_zero)$item()))
    fc <- tryCatch(as.numeric(torch::with_no_grad(eval_joint(p_det, u_cur)$item())), error = function(e) Inf)
    if (!is.finite(fc) || (is.finite(f0) && f0 < fc)) {
      u_cur <- u_zero
      used_warm <- FALSE
    }

    fac <- if (used_warm) cache$last_fac else NULL
    H_cur <- NULL
    H_fresh <- FALSE
    f_cur_t <- NULL
    max_g <- Inf
    prev_max_g <- Inf

    for (it in seq_len(max_iter)) {
      u_req <- u_cur$detach()$requires_grad_(TRUE)
      # 若已有先前分解，先只算 (f, g)（1 次反傳而非 K 次）；要不要重算 H 由下面算出新梯度之後的檢查決定。
      # 原本這裡另外用上一步的 max_g 與 prev_max_g 判斷，但兩者在上一步結束時相同，從第 2 步起永遠重算 H（TE88）
      need_h <- is.null(fac)
      if (need_h) {
        fgh <- torch::with_enable_grad(compute_fgh(p_det, u_req, create_graph = FALSE))
        f_cur_t <- fgh$f$detach()
        f_val <- as.numeric(f_cur_t$item())
        g_det <- fgh$g$detach()
        H_cur <- fgh$H$detach()
        fac <- factor_hessian(H_cur)
        H_fresh <- TRUE
      } else {
        fg <- torch::with_enable_grad(compute_fg(p_det, u_req))
        f_cur_t <- fg$f$detach()
        f_val <- as.numeric(f_cur_t$item())
        g_det <- fg$g$detach()
      }
      max_g <- as.numeric(torch::torch_max(torch::torch_abs(g_det))$item())
      if (is.finite(max_g) && max_g < tol) break

      # 沿用舊 H 時若梯度未收斂足夠快，立即重算精確 H
      if (!H_fresh && it > 1L && max_g > 0.2 * prev_max_g) {
        fgh <- torch::with_enable_grad(compute_fgh(p_det, u_req, create_graph = FALSE))
        H_cur <- fgh$H$detach()
        fac <- factor_hessian(H_cur)
        H_fresh <- TRUE
      }

      step <- solve_hessian(fac, -g_det)
      slope <- as.numeric(torch::torch_sum(g_det * step)$item())
      if (!is.finite(slope) || slope >= 0) {
        if (!H_fresh) {
          fgh <- torch::with_enable_grad(compute_fgh(p_det, u_req, create_graph = FALSE))
          H_cur <- fgh$H$detach()
          fac <- factor_hessian(H_cur)
          H_fresh <- TRUE
          step <- solve_hessian(fac, -g_det)
          slope <- as.numeric(torch::torch_sum(g_det * step)$item())
        }
        if (!is.finite(slope) || slope >= 0) {
          step <- -g_det
          slope <- -as.numeric(torch::torch_sum(g_det * g_det)$item())
        }
      }

      alpha <- 1.0
      accepted <- FALSE
      for (ls in seq_len(12L)) {
        u_try <- u_req$detach() + step * ts(alpha)
        f_try <- tryCatch(
          as.numeric(torch::with_no_grad(eval_joint(p_det, u_try)$item())),
          error = function(e) Inf
        )
        if (is.finite(f_try) && f_try <= f_val + 1e-4 * alpha * slope) {
          u_cur <- u_try
          accepted <- TRUE
          break
        }
        alpha <- alpha * 0.5
      }
      if (!accepted) {
        if (!H_fresh) {
          fgh <- torch::with_enable_grad(compute_fgh(p_det, u_req, create_graph = FALSE))
          H_cur <- fgh$H$detach()
          fac <- factor_hessian(H_cur)
          H_fresh <- TRUE
          next
        }
        break
      }
      prev_max_g <- max_g
      H_fresh <- FALSE
      max_step <- as.numeric(torch::torch_max(torch::torch_abs(step * ts(alpha)))$item())
      if (is.finite(max_step) && max_step < tol && max_g < sqrt(tol)) break
    }

    # 確保最終收斂點 u_cur 上有精確的 f_hat 與 H_hat 供 eval_fn() 與 gr() 共用
    skip_H <- !need_H && !H_fresh && !is.null(f_cur_t) && is.finite(max_g) && max_g < sqrt(tol)
    if (skip_H) H_cur <- NULL
    if (!skip_H && (!H_fresh || is.null(H_cur) || is.null(f_cur_t))) {
      u_req <- u_cur$detach()$requires_grad_(TRUE)
      fgh <- torch::with_enable_grad(compute_fgh(p_det, u_req, create_graph = FALSE))
      f_cur_t <- fgh$f$detach()
      H_cur <- fgh$H$detach()
      fac <- tryCatch(factor_hessian(H_cur), error = function(e) fac)
      max_g <- as.numeric(torch::torch_max(torch::torch_abs(fgh$g$detach()))$item())
    }

    cache$u <- u_cur$detach()
    cache$last_p <- p_key
    cache$last_max_g <- max_g
    cache$f_hat <- f_cur_t
    cache$H_hat <- H_cur
    if (is.finite(max_g) && max_g < sqrt(tol)) cache$last_fac <- fac
    cache$u
  }

  # ---- Laplace 目標函數 fn(p) 與 IFT 精確梯度 gr(p) ----
  const_log2pi <- tt(0.5 * K * log(2 * pi))

  eval_fn <- function(p_t) {
    find_mode(p_t)
    hld <- half_logdet(cache$H_hat)
    if (!isTRUE(as.logical(torch::torch_isfinite(hld)$all()$item()))) return(ts(Inf))
    cache$f_hat + hld - const_log2pi
  }

  obj <- torch_make_obj(prog, eval_fn = eval_fn, he_mode = "none")
  if (!is.null(refresh_inner_fn)) {
    obj$refresh_centers <- function(p_num = obj$par) {
      p_det <- tt(unname(as.numeric(p_num)))
      u_hat <- find_mode(p_det)
      u_flat <- unpack_block_u(u_hat)
      sh <- refresh_inner_fn(p_det, split_u(u_flat))
      cache$last_p <- NULL
      cache$f_hat <- NULL
      cache$H_hat <- NULL
      cache$last_fac <- NULL
      find_mode(p_det)
      sh
    }
  }

  # 內層眾數的讀取與設定起點（scaled_hessian 的 inner =，TE88）。設定後下一次 find_mode 從這裡出發
  obj$inner_u <- list(
    get = function() cache$u$detach()$clone(),
    set = function(u) {
      cache$u <- u$detach()
      cache$last_p <- NULL
    }
  )

  # 覆寫 gr：使用隱函數定理（IFT）單次 VJP 精確計算外層梯度（含三階導數項，使用無阻尼精確 H^{-1}）
  obj$gr <- function(p = obj$par) {
    torch_state$used <- TRUE
    p_num <- unname(as.numeric(p))
    obj$env$last.par <- stats::setNames(p_num, names(obj$par))
    p_t <- tt(p_num)$requires_grad_(TRUE)
    u_hat <- find_mode(p_t, need_H = !louis_ok)
    if (!is.finite(cache$last_max_g) || cache$last_max_g > 1e-3) {
      warning(sprintf("torch_laplace_obj: inner Laplace Newton did not converge (max |g_u| = %.3g); outer gradient may be inaccurate",
        cache$last_max_g), call. = FALSE)
    }
    u_t <- u_hat$detach()$requires_grad_(TRUE)

    # 優先使用 Louis 結構化 Hessian（僅需 1 + max_slot 次反傳，遠少於稠密 K 次且峰值記憶體極低）
    if (louis_ok) {
      res_l <- eval_louis_fn(p_t, split_u(u_t), u_t, rnd_specs, K, ul_info = ul_info, create_graph = TRUE)
      if (!is.null(res_l)) {
        if (is.null(cache$H_hat)) {
          cache$H_hat <- res_l$H$detach()
          cache$f_hat <- res_l$f$detach()
        }
        H_det <- cache$H_hat
        ch <- torch::linalg_cholesky_ex(H_det)
        if (max(as.integer(ch$info$to(device = "cpu"))) == 0L) {
          W_det <- torch::torch_cholesky_inverse(ch$L)$detach()
          s_lap <- res_l$f + ts(0.5) * torch::torch_sum(W_det * res_l$H)
          grads <- torch::autograd_grad(s_lap, list(p_t, u_t), retain_graph = TRUE, allow_unused = TRUE)
          grad_p <- undef0(grads[[1L]], p_t)$detach()
          grad_u <- undef0(grads[[2L]], u_t)$detach()
          v <- torch::torch_cholesky_solve(grad_u$unsqueeze(2L), ch$L)$squeeze(2L)$detach()
          g_u <- torch::autograd_grad(res_l$f, u_t, create_graph = TRUE)[[1L]]
          vjp_p <- torch::autograd_grad(torch::torch_sum(v * g_u), p_t, allow_unused = TRUE)[[1L]]
          return(as.numeric((grad_p - undef0(vjp_p, p_t))$to(device = "cpu")))
        }
      } else {
        louis_ok <<- FALSE
      }
    }
    if (is.null(cache$H_hat)) u_hat <- find_mode(p_t)

    # 稠密 K > 8 時改以 W = H^{-1} 逐欄收縮 0.5 * tr(W dH)，峰值記憶體由 O(K * graph) 降至 O(1 * graph)
    if (!is_block && K > 8L && !is.null(cache$H_hat)) {
      H_det <- cache$H_hat
      ch <- torch::linalg_cholesky_ex(H_det)
      if (max(as.integer(ch$info$to(device = "cpu"))) == 0L) {
        W_det <- torch::torch_cholesky_inverse(ch$L)$detach()
        f_val <- eval_joint(p_t, u_t)
        g_u <- torch::autograd_grad(f_val, u_t, create_graph = TRUE)[[1L]]
        gf <- torch::autograd_grad(f_val, list(p_t, u_t), retain_graph = TRUE, allow_unused = TRUE)
        grad_p <- undef0(gf[[1L]], p_t)$detach()
        grad_u <- undef0(gf[[2L]], u_t)$detach()
        half_s <- ts(0.5)
        for (j in seq_len(K)) {
          h_j <- torch::autograd_grad(g_u[j], u_t, create_graph = TRUE, retain_graph = TRUE)[[1L]]
          s_j <- half_s * torch::torch_sum(W_det[, j] * h_j)
          gj <- torch::autograd_grad(s_j, list(p_t, u_t), retain_graph = TRUE, allow_unused = TRUE)
          if (!is_undefined_tensor(gj[[1L]])) grad_p <- grad_p + gj[[1L]]$detach()
          if (!is_undefined_tensor(gj[[2L]])) grad_u <- grad_u + gj[[2L]]$detach()
        }
        v <- torch::torch_cholesky_solve(grad_u$unsqueeze(2L), ch$L)$squeeze(2L)$detach()
        vjp_p <- torch::autograd_grad(torch::torch_sum(v * g_u), p_t, allow_unused = TRUE)[[1L]]
        return(as.numeric((grad_p - undef0(vjp_p, p_t))$to(device = "cpu")))
      }
    }

    fgh <- compute_fgh(p_t, u_t, create_graph = TRUE)
    lap_val <- fgh$f + half_logdet(fgh$H)

    grads <- torch::autograd_grad(lap_val, list(p_t, u_t), retain_graph = TRUE)
    grad_p_direct <- grads[[1L]]
    grad_u_L <- grads[[2L]]$detach()

    v <- solve_exact_hessian(fgh$H$detach(), grad_u_L)$detach()
    vjp_p <- torch::autograd_grad(torch::torch_sum(v * fgh$g), p_t)[[1L]]

    as.numeric((grad_p_direct - vjp_p)$to(device = "cpu"))
  }

  # 覆寫 report：回傳外層參數 + 潛在變數後驗眾數、條件標準差與三階 TMC 偏誤修正後驗平均
  obj$report <- function(p = obj$env$last.par) {
    p_num <- unname(as.numeric(p))
    p_t <- tt(p_num)
    u_hat <- find_mode(p_t)
    u_req <- u_hat$detach()$requires_grad_(TRUE)
    fgh <- torch::with_enable_grad(compute_fgh(p_t, u_req, create_graph = TRUE))
    H_det <- fgh$H$detach()
    hld_g <- tryCatch(
      torch::with_enable_grad(torch::autograd_grad(half_logdet(fgh$H), u_req)[[1L]]$detach()),
      error = function(e) NULL
    )
    tmc_v <- if (!is.null(hld_g)) {
      tryCatch(solve_exact_hessian(H_det, hld_g)$detach(), error = function(e) NULL)
    } else {
      NULL
    }

    sd_t <- if (is_block && d_u == 1L) {
      1 / torch::torch_sqrt(torch::torch_clamp(H_det, min = 1e-12))
    } else if (is_block && d_u > 1L) {
      L <- torch::linalg_cholesky(H_det)
      inv_H <- torch::torch_cholesky_inverse(L)
      torch::torch_sqrt(torch::torch_clamp(torch::torch_diagonal(inv_H, dim1 = 2L, dim2 = 3L), min = 1e-12))
    } else {
      L <- torch::linalg_cholesky(H_det)
      inv_H <- torch::torch_cholesky_inverse(L)
      torch::torch_sqrt(torch::torch_clamp(torch::torch_diagonal(inv_H), min = 1e-12))
    }

    u_flat <- unpack_block_u(u_hat)
    sd_flat <- unpack_block_u(sd_t)
    tmc_flat <- if (!is.null(tmc_v)) unpack_block_u(u_hat - tmc_v) else u_flat

    mode_list <- lapply(split_u(u_flat), \(t) as.numeric(t$to(device = "cpu")))
    sd_list <- lapply(split_u(sd_flat), \(t) as.numeric(t$to(device = "cpu")))
    tmc_list <- lapply(split_u(tmc_flat), \(t) as.numeric(t$to(device = "cpu")))
    c(prog$par_list(p), list(mode = mode_list, sd = sd_list, tmc_mean = tmc_list))
  }

  # 內層狀態（torch_laplace_quad 的逐單位對數概似與 Laplace IS 檢查用）：
  # 給定外層參數的眾數 û 與 Hessian H（打包形狀：稠密 K、區塊 [n_unit] 或 [n_unit, d_u, d_u]）
  obj$laplace_inner <- list(
    state = function(p_num) {
      p_det <- tt(unname(as.numeric(p_num)))
      find_mode(p_det)
      list(u = cache$u, H = cache$H_hat, f = cache$f_hat, max_g = cache$last_max_g)
    },
    unpack = unpack_block_u, split = split_u, is_block = is_block, d_u = d_u, n_unit = n_unit, K = K,
    has_pad = has_pad, pad_pos_t = pad_pos_t, eval_joint = eval_joint, half_logdet = half_logdet,
    const_log2pi = 0.5 * K * log(2 * pi)
  )

  # 區塊對角 Laplace（且無額外 sr 內層時）：提供逐單位邊際對數概似 unit_ll_t（含 1 步可微 Newton 以支援精確 IFT scores）
  if (is_block && length(ir$layer$vars$sr) == 0L) {
    ru_lap <- ir_lat_row_units(ir, rnd_vars, ul)
    row_unit_lap <- ru_lap$row_unit
    child_lap <- ir_adjacency(ir, "down")
    front_lap <- ru_lap$lat_rows
    while (length(front_lap) > 0L) {
      to_l <- unlist(child_lap[front_lap], use.names = FALSE)
      fr_l <- rep(front_lap, lengths(child_lap[front_lap]))
      nw_l <- is.na(row_unit_lap[to_l])
      if (any(nw_l)) {
        row_unit_lap[to_l[nw_l]] <- row_unit_lap[fr_l[nw_l]]
        front_lap <- unique(to_l[nw_l])
      } else {
        front_lap <- integer(0)
      }
    }
    in_lap <- !is.na(row_unit_lap)
    need_det_lap <- ir$layer$need_det | in_lap
    lap_decls <- unique(ir$row_decl[in_lap])
    outer_lap_k <- ir$order[!ir$order %in% lap_decls]
    block_lap_k <- ir$order[ir$order %in% lap_decls]
    outer_det_steps <- Filter(Negate(is.null), lapply(outer_lap_k, \(k) {
      dk <- ir$decls[[k]]
      if (dk$type != "determ") return(NULL)
      torch_prog_compile_decl(dk, ir, k, ir$layer$row_in_obj, need_det_lap)
    }))
    lap_unit_steps <- Filter(Negate(is.null), lapply(block_lap_k, \(k) {
      dk <- ir$decls[[k]]
      in_k <- if (identical(dk$type, "stoch") && isTRUE(ir$vars[[dk$target]]$data) && !identical(dk$dist, "dinterval")) {
        in_lap & ir$row_obs
      } else {
        in_lap
      }
      sp <- torch_prog_compile_decl(dk, ir, k, in_k, need_det_lap)
      if (is.null(sp)) return(NULL)
      if (sp$type %in% c("stoch", "censor")) {
        rk <- ir_decl_rows(ir, k)
        ak <- which(in_k[rk])
        sp$u_idx_t <- tl(row_unit_lap[rk[ak]])
      }
      sp
    }))

    eval_unit_joint_lap <- function(p_t, u_t) {
      u_flat <- unpack_block_u(u_t)
      u_list <- split_u(u_flat)
      up <- prog$unpack(p_t)
      ve <- new.env(parent = prog$meta$static_parent)
      for (v in names(up$ph)) ve[[v]] <- jtp_arr(up$ph[[v]], ir$vars[[v]]$dims %||% length(ir$values[[v]]))
      for (v in names(u_list)) ve[[v]] <- jtp_arr(u_list[[v]], ir$vars[[v]]$dims %||% length(ir$values[[v]]))
      for (sp in outer_det_steps) torch_prog_eval_step(sp, ve, prog$meta$dists, ir)
      lp_u <- torch::torch_zeros(n_unit, dtype = dt64())
      for (sp in lap_unit_steps) {
        lp_r <- torch_prog_eval_step(sp, ve, prog$meta$dists, ir)
        if (!is.null(lp_r)) lp_u <- lp_u$index_add(1L, sp$u_idx_t, lp_r)
      }
      if (has_pad) {
        # 補齊槽位在眾數為 0，對 1 步可微 Newton 加上對應每單位 0.5 * u_pad^2
        u_mat <- u_t$reshape(c(n_unit, d_u))
        pad_mask <- torch::torch_ones(c(n_unit, d_u), dtype = dt64())
        pad_mask$reshape(c(-1L))$index_fill_(1L, active_pad_pos_t, 0.0)
        lp_u <- lp_u - ts(0.5) * torch::torch_sum(pad_mask * u_mat * u_mat, dim = 2L)
      }
      -lp_u
    }

    const_u_2pi <- tt(0.5 * as.numeric(counts) * log(2 * pi))
    obj$env$unit_ll_t <- function(p_t) {
      u_det <- find_mode(p_t$detach())
      need_g <- is_t(p_t) && isTRUE(p_t$requires_grad)
      if (need_g) {
        # 1 步可微 Newton u_1 = u_det - H_det^{-1} g_u(p_t, u_det)，自動帶出完整三階 IFT 隱微分！
        u_0 <- u_det$detach()$requires_grad_(TRUE)
        fgh_0 <- compute_fgh(p_t, u_0, create_graph = TRUE)
        H_det <- fgh_0$H$detach()
        u_1 <- u_0 - solve_exact_hessian(H_det, fgh_0$g)
        f_u <- eval_unit_joint_lap(p_t, u_1)
        fgh_1 <- compute_fgh(p_t, u_1, create_graph = TRUE)
        hld_u <- if (d_u == 1L) {
          torch::torch_log(fgh_1$H) * ts(0.5)
        } else {
          L_u <- torch::linalg_cholesky(fgh_1$H)
          torch::torch_sum(torch::torch_log(torch::torch_diagonal(L_u, dim1 = 2L, dim2 = 3L)), dim = 2L)
        }
        return(-(f_u + hld_u - const_u_2pi))
      }
      u_req <- u_det$detach()$requires_grad_(TRUE)
      fgh <- torch::with_enable_grad(compute_fgh(p_t$detach(), u_req, create_graph = FALSE))
      f_u <- torch::with_no_grad(eval_unit_joint_lap(p_t$detach(), u_det))
      H_d <- fgh$H$detach()
      hld_u <- if (d_u == 1L) {
        torch::torch_log(H_d) * ts(0.5)
      } else {
        L_u <- torch::linalg_cholesky(H_d)
        torch::torch_sum(torch::torch_log(torch::torch_diagonal(L_u, dim1 = 2L, dim2 = 3L)), dim = 2L)
      }
      -(f_u + hld_u - const_u_2pi)
    }
  }

  obj
}
