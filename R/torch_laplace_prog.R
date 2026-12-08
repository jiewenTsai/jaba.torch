# M3: 純 torch 內層 Laplace 引擎（|> laplace()）
# 支援：
#   - 1D / 多維分組隨機效果（自動依 unit_labels 偵測區塊對角結構，批次求導與 Cholesky）
#   - 交叉隨機效果 / 巢套隨機效果（一般稠密 K x K Hessian + Cholesky）
# 內層以阻尼牛頓 + 回溯線搜尋找眾數 û(ψ)，外層以隱函數定理（IFT）單次 VJP 精確計梯度。

#' Build a pure-torch Laplace objective {par, fn, gr, he, report, scores, env}
#' @noRd
torch_laplace_prog_obj <- function(prog, he_mode = "none", max_iter = 30L, tol = 1e-10,
                                   eval_joint_fn = NULL) {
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

  # 偵測區塊對角結構（unit_labels）
  ul <- unit_labels(ir, rnd_vars, character(), ir$layer$idx[rnd_vars])
  counts <- tabulate(ul$elem_unit, nbins = ul$n_unit)
  is_block <- ul$n_unit > 1L && length(unique(counts)) == 1L && !anyNA(ul$elem_unit)
  if (is_block && length(ir$layer$vars$sr) > 0L) {
    all_lat <- c(rnd_vars, ir$layer$vars$sr)
    ul_all <- unit_labels(ir, all_lat, character(), ir$layer$idx[all_lat])
    is_block <- identical(ul_all$n_unit, ul$n_unit)
  }

  if (is_block) {
    n_unit <- ul$n_unit
    d_u <- as.integer(counts[1L])
    perm <- order(ul$elem_unit)
    inv_perm_t <- tl(order(perm))
    u_shape <- if (d_u == 1L) c(n_unit) else c(n_unit, d_u)
    eval_joint <- function(p_t, u_t) {
      u_flat <- if (d_u == 1L) u_t else u_t$reshape(c(-1L))
      if (!identical(perm, seq_len(K))) {
        u_flat <- u_flat$index_select(1L, inv_perm_t)
      }
      joint_fn(p_t, split_u(u_flat))
    }
  } else {
    n_unit <- 1L
    d_u <- K
    u_shape <- c(K)
    eval_joint <- function(p_t, u_t) {
      joint_fn(p_t, split_u(u_t))
    }
  }

  # ---- 計算 (f, g_u, H_uu) 與對數行列式 / 線性求解 ----
  compute_fgh <- function(p_t, u_t, create_graph = FALSE) {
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

  # 可微分的 0.5 * log|H|（供外層 fn 與 IFT gr 使用）
  half_logdet <- function(H) {
    if (is_block && d_u == 1L) {
      return(tt(0.5) * torch::torch_sum(torch::torch_log(torch::torch_clamp(H, min = 1e-12))))
    }
    L <- torch::linalg_cholesky(H)
    if (is_block && d_u > 1L) {
      diag_L <- torch::torch_diagonal(L, dim1 = 2L, dim2 = 3L)
      return(torch::torch_sum(torch::torch_log(diag_L)))
    }
    torch::torch_sum(torch::torch_log(torch::torch_diagonal(L)))
  }

  # ---- 內層阻尼牛頓 + 回溯線搜尋（熱啟動快取） ----
  cache <- new.env(parent = emptyenv())
  cache$u <- torch::torch_zeros(u_shape, dtype = dt64())

  find_mode <- function(p_t) {
    p_det <- p_t$detach()
    u_cur <- cache$u$detach()
    f0 <- as.numeric(torch::with_no_grad(eval_joint(p_det, torch::torch_zeros(u_shape, dtype = dt64()))$item()))
    fc <- tryCatch(as.numeric(torch::with_no_grad(eval_joint(p_det, u_cur)$item())), error = function(e) Inf)
    if (!is.finite(fc) || (is.finite(f0) && f0 < fc)) {
      u_cur <- torch::torch_zeros(u_shape, dtype = dt64())
    }

    for (it in seq_len(max_iter)) {
      u_req <- u_cur$detach()$requires_grad_(TRUE)
      fgh <- torch::with_enable_grad(compute_fgh(p_det, u_req, create_graph = FALSE))
      f_val <- as.numeric(fgh$f$detach()$item())
      g_det <- fgh$g$detach()
      max_g <- as.numeric(torch::torch_max(torch::torch_abs(g_det))$item())
      if (is.finite(max_g) && max_g < tol) break

      fac <- factor_hessian(fgh$H$detach())
      step <- solve_hessian(fac, -g_det)
      slope <- as.numeric(torch::torch_sum(g_det * step)$item())
      if (!is.finite(slope) || slope >= 0) {
        step <- -g_det
        slope <- -as.numeric(torch::torch_sum(g_det * g_det)$item())
      }

      alpha <- 1.0
      accepted <- FALSE
      for (ls in seq_len(12L)) {
        u_try <- u_req$detach() + alpha * step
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
      if (!accepted) break
      max_step <- as.numeric(torch::torch_max(torch::torch_abs(alpha * step))$item())
      if (is.finite(max_step) && max_step < tol) break
    }
    cache$u <- u_cur$detach()
    cache$u
  }

  # ---- Laplace 目標函數 fn(p) 與 IFT 精確梯度 gr(p) ----
  const_log2pi <- tt(0.5 * K * log(2 * pi))

  eval_fn <- function(p_t) {
    u_hat <- find_mode(p_t)
    u_req <- u_hat$detach()$requires_grad_(TRUE)
    fgh <- torch::with_enable_grad(compute_fgh(p_t, u_req, create_graph = FALSE))
    fgh$f + half_logdet(fgh$H) - const_log2pi
  }

  obj <- torch_make_obj(prog, eval_fn = eval_fn, he_mode = "none")

  # 覆寫 gr：使用隱函數定理（IFT）單次 VJP 精確計算外層梯度（含三階導數項）
  obj$gr <- function(p = obj$par) {
    torch_state$used <- TRUE
    p_num <- unname(as.numeric(p))
    obj$env$last.par <- stats::setNames(p_num, names(obj$par))
    p_t <- tt(p_num)$requires_grad_(TRUE)
    u_hat <- find_mode(p_t)
    u_t <- u_hat$detach()$requires_grad_(TRUE)

    fgh <- compute_fgh(p_t, u_t, create_graph = TRUE)
    lap_val <- fgh$f + half_logdet(fgh$H)

    grads <- torch::autograd_grad(lap_val, list(p_t, u_t), retain_graph = TRUE)
    grad_p_direct <- grads[[1L]]
    grad_u_L <- grads[[2L]]$detach()

    fac <- factor_hessian(fgh$H$detach())
    v <- solve_hessian(fac, grad_u_L)$detach()
    vjp_p <- torch::autograd_grad(torch::torch_sum(v * fgh$g), p_t)[[1L]]

    as.numeric((grad_p_direct - vjp_p)$to(device = "cpu"))
  }

  # 覆寫 report：回傳外層參數 + 潛在變數後驗眾數與條件標準差
  obj$report <- function(p = obj$env$last.par) {
    p_num <- unname(as.numeric(p))
    p_t <- tt(p_num)
    u_hat <- find_mode(p_t)
    u_req <- u_hat$detach()$requires_grad_(TRUE)
    fgh <- torch::with_enable_grad(compute_fgh(p_t, u_req, create_graph = FALSE))
    H_det <- fgh$H$detach()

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

    u_flat <- if (is_block && d_u > 1L) u_hat$reshape(c(-1L)) else u_hat
    sd_flat <- if (is_block && d_u > 1L) sd_t$reshape(c(-1L)) else sd_t
    if (is_block && !identical(perm, seq_len(K))) {
      u_flat <- u_flat$index_select(1L, inv_perm_t)
      sd_flat <- sd_flat$index_select(1L, inv_perm_t)
    }

    mode_list <- lapply(split_u(u_flat), \(t) as.numeric(t$to(device = "cpu")))
    sd_list <- lapply(split_u(sd_flat), \(t) as.numeric(t$to(device = "cpu")))
    c(prog$par_list(p), list(mode = mode_list, sd = sd_list))
  }

  obj
}
