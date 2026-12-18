# M3: 純 torch 內層 Laplace 引擎（|> laplace()）
# 支援：
#   - 1D / 多維分組隨機效果（自動依 unit_labels 偵測區塊對角結構，批次求導與 Cholesky）
#   - 交叉隨機效果 / 巢套隨機效果（一般稠密 K x K Hessian + Cholesky）
# 內層以阻尼牛頓 + 回溯線搜尋找眾數 û(ψ)，外層以隱函數定理（IFT）單次 VJP 精確計梯度。

#' Build a pure-torch Laplace objective {par, fn, gr, he, report, scores, env}
#' @noRd
torch_laplace_prog_obj <- function(prog, he_mode = "none", max_iter = 60L, tol = 1e-10,
                                   eval_joint_fn = NULL, refresh_inner_fn = NULL,
                                   eval_louis_fn = NULL, linpred = NULL, outer_grad = NULL) {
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
  u_start <- numeric()
  for (v in rnd_vars) {
    idx_v <- as.integer(ir$layer$idx[[v]])
    n_v <- length(idx_v)
    val0 <- as.numeric(ir$values[[v]])
    u_start <- c(u_start, val0[idx_v])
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
  # options(jaba.torch.laplace_dense = TRUE)：不用塊對角與交叉結構（加速器），一律稠密 K × K（參照答案，測試用）
  force_dense <- isTRUE(getOption("jaba.torch.laplace_dense", FALSE))
  is_block <- !force_dense && ul$n_unit > 1L && !anyNA(ul$elem_unit) && all(counts >= 1L) && max(counts) <= 16L
  if (is_block && length(ir$layer$vars$sr) > 0L) {
    all_lat <- c(rnd_vars, ir$layer$vars$sr)
    ul_all <- unit_labels(ir, all_lat, character(), ir$layer$idx[all_lat])
    is_block <- identical(ul_all$n_unit, ul$n_unit)
    # 通用 AD 路徑逐塊累加稠密的 H，每一欄一次反傳：ψ 不多時（例如學校效果）用它，多的時候留給塊對角的算法
    if (!is.null(outer_grad) && K <= getOption("jaba.torch.sead_max_psi", 100L)) is_block <- FALSE
  }

  # 交叉結構（TE94，P2）：沒有塊對角、也沒有 θ 求積時，在 ψ 變數的子集裡找 p 側（自成小塊，例如每人的 θ）
  # 與 q 側（少量交叉元素，例如題目），H 用一次批次反傳得到 p 側的塊與 q 側的整欄，Newton 步與 log det 用 Schur 補數
  sch <- if (!is_block && length(ir$layer$vars$sr) == 0L && length(ir$layer$vars$marginalize) == 0L &&
    !force_dense && isTRUE(getOption("jaba.torch.laplace_schur", TRUE))) {
    torch_laplace_schur_split(ir, rnd_vars, rnd_specs, max_q = getOption("jaba.torch.schur_max_q", 500L))
  }
  is_schur <- !is.null(sch)
  # 純 Laplace 沒有結構時是稠密 K × K：超過上限停下，夠大時提示（P4a）
  if (!is_block && !is_schur && is.null(eval_joint_fn)) dense_laplace_notice(K)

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
      # 一次批次反傳（TE94）：第 j 組餘切向量是所有單位的第 j 個座標，得 H[, , j]
      E <- torch::torch_zeros(c(d_u, u_t$shape), dtype = u_t$dtype, device = u_t$device)
      for (j in seq_len(d_u)) E[j, , j] <- 1
      H <- lumos::lumos_batched_grad(g_u, u_t, E, retain_graph = TRUE, create_graph = create_graph)$permute(c(2L, 3L, 1L))
      H <- tt(0.5) * (H + H$transpose(2L, 3L))
      return(list(f = f_val, g = g_u, H = H))
    }
    if (is_schur) {
      R <- lumos::lumos_batched_grad(g_u, u_t, sch$E, retain_graph = TRUE, create_graph = create_graph)
      return(list(f = f_val, g = g_u, H = schur_pack(R)))
    }
    # 一般稠密 K x K
    # 一次批次反傳（TE94）：K 個 one-hot 餘切向量得 H 的 K 列
    E <- torch::torch_eye(K, dtype = u_t$dtype, device = u_t$device)
    H <- lumos::lumos_batched_grad(g_u, u_t, E, retain_graph = TRUE, create_graph = create_graph)$t()
    H <- tt(0.5) * (H + H$t())
    list(f = f_val, g = g_u, H = H)
  }

  # ---- Schur 結構（is_schur）：H = list(B = p 側各單位的塊 [n_u, d_p, d_p]，C = H_pq [n_u, d_p, n_q]，D = H_qq) ----
  if (is_schur) {
    schur_pack <- function(R) {
      d_p <- sch$d_p
      Rp <- R[seq_len(d_p), , drop = FALSE]$index_select(2L, sch$p_t)$t()        # [K_p, d_p]：H[m, 第 c 個]
      B <- torch::torch_zeros(c(sch$n_u * d_p, d_p), dtype = R$dtype)$index_add(1L, sch$pad_t, Rp)$reshape(c(sch$n_u, d_p, d_p))
      B <- (B + B$transpose(2L, 3L)) * 0.5 + sch$pad_eye
      Rq <- R[(d_p + 1L):(d_p + sch$n_q), , drop = FALSE]                        # [n_q, K]
      C <- torch::torch_zeros(c(sch$n_u * d_p, sch$n_q), dtype = R$dtype)$index_add(1L, sch$pad_t,
        Rq$index_select(2L, sch$p_t)$t())$reshape(c(sch$n_u, d_p, sch$n_q))
      D <- Rq$index_select(2L, sch$q_t)
      list(B = B, C = C, D = (D + D$t()) * 0.5)
    }
    schur_factor <- function(H, lam = 0) {
      B <- if (lam == 0) H$B else H$B + sch$eye_p * lam
      cb <- torch::linalg_cholesky_ex(B)
      if (max(as.integer(cb$info$to(device = "cpu"))) > 0L) return(NULL)
      W <- torch::torch_cholesky_solve(H$C, cb$L)                                   # B⁻¹ C
      # Σ_U C_Uᵀ W_U 攤平成一次 [n_u d_p, n_q]ᵀ [n_u d_p, n_q] 乘法；逐單位 matmul 再加總會先做出 [n_u, n_q, n_q]，
      # n_u = 1000、n_q = 450 時峰值記憶體 7 GB（工程組審查）
      S <- H$D - torch::torch_matmul(H$C$reshape(c(-1L, sch$n_q))$t(), W$reshape(c(-1L, sch$n_q)))
      S <- (S + S$t()) * 0.5
      if (lam != 0) S <- S + sch$eye_q * lam
      cs <- torch::linalg_cholesky_ex(S)
      if (max(as.integer(cs$info$to(device = "cpu"))) > 0L) return(NULL)
      list(LB = cb$L, LS = cs$L, W = W)
    }
    schur_solve <- function(fac, rhs) {
      rp <- torch::torch_zeros(sch$n_u * sch$d_p, dtype = rhs$dtype)$index_add(1L, sch$pad_t,
        rhs$index_select(1L, sch$p_t))$reshape(c(sch$n_u, sch$d_p, 1L))
      rq <- rhs$index_select(1L, sch$q_t)
      yp <- torch::torch_cholesky_solve(rp, fac$LB)
      # Σ_U Cᵀ B⁻¹ r_p = Σ_U Wᵀ r_p
      xq <- torch::torch_cholesky_solve((rq - torch::torch_sum(fac$W * rp, dim = c(1L, 2L)))$unsqueeze(2L), fac$LS)$squeeze(2L)
      xp <- yp - torch::torch_matmul(fac$W, xq$unsqueeze(2L))
      xp_flat <- xp$reshape(c(-1L))$index_select(1L, sch$pad_t)
      torch::torch_cat(list(xp_flat, xq))$index_select(1L, sch$inv_t)
    }
    schur_half_logdet <- function(fac) {
      torch::torch_sum(torch::torch_log(torch::torch_diagonal(fac$LB, dim1 = 2L, dim2 = 3L))) +
        torch::torch_sum(torch::torch_log(torch::torch_diagonal(fac$LS)))
    }
  }
  det_H <- function(H) if (is_schur) lapply(H, \(x) x$detach()) else H$detach()

  # 帶 Levenberg-Marquardt 阻尼的 Cholesky / 正定分解（牛頓階段使用，不進計算圖）
  factor_hessian <- function(H_det) {
    if (is_schur) {
      for (lam in c(0, 1e-6, 1e-4, 1e-2, 1, 100, 1e4)) {
        fac <- schur_factor(H_det, lam)
        if (!is.null(fac)) return(fac)
      }
      stop("torch_laplace_obj: inner Hessian is not positive definite even after damping", call. = FALSE)
    }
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
    if (is_schur) return(schur_solve(fac, rhs))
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
    if (is_schur) {
      fac <- schur_factor(H)
      return(if (is.null(fac)) ts(Inf) else schur_half_logdet(fac))
    }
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
    if (is_schur) {
      fac <- schur_factor(H_det)
      if (!is.null(fac)) return(schur_solve(fac, rhs))
      warning("torch_laplace_obj: inner Hessian is not positive definite at mode during IFT gradient; applying ridge fallback",
        call. = FALSE)
      return(schur_solve(factor_hessian(H_det), rhs))
    }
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
  # 內層起點用模式的起始值（inits 給了就是 inits，否則是 0）。ordered_logistic 的 cut 進 ψ 時，全 0 的 cut 讓中間類別
  # 機率為 0、f 不是有限值，Newton 第一步就壞（TE141）
  cache$u <- torch::torch_zeros(u_shape, dtype = dt64())
  # Schur 結構的 u 也是同一個長度 K 的向量，一樣用起始值（TE227：grm 的 θ 與 cut 都 laplace() 時目標值是 Inf）
  # 沒給起始值的變數（例如 θ）在 ir$values 是 NA：那些元素從 0 開始，其餘照起始值
  u_start[!is.finite(u_start)] <- 0
  if (!is_block && length(u_start) == K && any(u_start != 0)) {
    cache$u <- torch::torch_tensor(u_start, dtype = dt64())$reshape(u_shape)
  }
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
    # lumos_linpred 融合核心（TE124、TE125）：這個 φ 點可用時，f、(f, g)、(f, g, H) 改由 C++ 核心算，
    # H 便宜，所以和塊對角一樣每步重算 H（完整 Newton）。不可用時照舊走 torch
    # 核心只差自適應中心還沒凍結時，先在 ψ 起點凍結中心（TE145），這次求眾數就能整個走核心
    if (!is.null(linpred) && !is_block && !is_schur && !is.null(refresh_inner_fn) &&
        is.function(linpred$needs_centres) && isTRUE(linpred$needs_centres())) {
      refresh_inner_fn(p_det, split_u(cache$u$detach()))
    }
    lp_on <- !is.null(linpred) && !is_block && !is_schur &&
      isTRUE(linpred$prep(p_det, cache$u$detach(), split_u, rnd_specs, K, ul_info))
    if (lp_on) {
      eval_joint <- function(p_t, u_t) linpred$eval(p_t, u_t, split_u, 0L)$f
      compute_fg <- function(p_t, u_t) linpred$eval(p_t, u_t, split_u, 1L, ul_info)
      compute_fgh <- function(p_t, u_t, create_graph = FALSE) linpred$eval(p_t, u_t, split_u, 2L, ul_info)
    }
    u_cur <- cache$u$detach()
    used_warm <- TRUE
    u_zero <- torch::torch_zeros(u_shape, dtype = dt64())
    pre <- NULL
    pre_fg <- NULL
    # 融合核心且上一次已收斂時（TE137）：不另外比零點與暖啟動點的 f，直接在暖啟動點算 (f, g, H)，
    # 當 Newton 第一步用；不是有限值才退回零點。省下兩次只算 f 的核心呼叫
    warm_direct <- lp_on && !isTRUE(linpred$costly_H) && !is.null(cache$last_max_g) && is.finite(cache$last_max_g) && cache$last_max_g < sqrt(tol) &&
      isTRUE(getOption("jaba.torch.linpred_warm_direct", TRUE))
    if (warm_direct) {
      pre <- tryCatch(linpred$eval(p_det, u_cur, split_u, 2L, ul_info), error = function(e) NULL)
      if (is.null(pre) || !is.finite(as.numeric(pre$f$item())) || !all(is.finite(as.numeric(pre$g)))) {
        pre <- NULL
        u_cur <- u_zero
        used_warm <- FALSE
      }
    } else if (lp_on && isTRUE(linpred$costly_H) && !is.null(cache$last_fac) && isTRUE(cache$last_max_g < sqrt(tol)) &&
      !is.null(pre_fg <- tryCatch({
        r <- compute_fg(p_det, u_cur)
        if (is.finite(as.numeric(r$f$item())) && all(is.finite(as.numeric(r$g)))) r
      }, error = function(e) NULL))) {
      # 上次已收斂：直接從上次的眾數開始，(f, g) 留給第一步用，不比零點
    } else {
      f0 <- as.numeric(torch::with_no_grad(eval_joint(p_det, u_zero)$item()))
      fc <- tryCatch(as.numeric(torch::with_no_grad(eval_joint(p_det, u_cur)$item())), error = function(e) Inf)
      if (!is.finite(fc) || (is.finite(f0) && f0 < fc)) {
        u_cur <- u_zero
        used_warm <- FALSE
      }
    }

    fac <- if (used_warm) cache$last_fac else NULL
    H_cur <- NULL
    H_fresh <- FALSE
    f_cur_t <- NULL
    max_g <- Inf
    prev_max_g <- Inf

    # H 便宜（塊對角、Schur：一次批次反傳）時每步都重算 H（完整 Newton，二次收斂），線搜尋的第一次試步直接算
    # (f, g, H)，被接受時下一步沿用，不再重算同一點（TE94）
    # 通用 AD 路徑（torch_sead.R）的 H 一次約 10 個梯度，不算便宜：沿用舊的分解，收斂後才重算一次
    # costly：線搜尋的第一次試步直接算 (f, g)，被接受時下一步沿用；沿用的舊 H 用 BFGS 兩迴圈遞迴補上曲率變化
    costly <- lp_on && isTRUE(linpred$costly_H)
    pairs <- list()
    last_ug <- NULL
    bfgs_solve <- function(fac, r) {
      al <- numeric(length(pairs))
      for (i in rev(seq_along(pairs))) {
        al[i] <- as.numeric((pairs[[i]]$s * r)$sum()$item()) / pairs[[i]]$sy
        r <- r - pairs[[i]]$y * al[i]
      }
      r <- solve_hessian(fac, r)
      for (i in seq_along(pairs)) r <- r + pairs[[i]]$s * (al[i] - as.numeric((pairs[[i]]$y * r)$sum()$item()) / pairs[[i]]$sy)
      r
    }
    cheap_H <- is_block || is_schur || (lp_on && !isTRUE(linpred$costly_H))
    for (it in seq_len(max_iter)) {
      u_req <- u_cur$detach()$requires_grad_(TRUE)
      if (cheap_H) fac <- NULL
      # 若已有先前分解，先只算 (f, g)（1 次反傳而非 K 次）；要不要重算 H 由下面算出新梯度之後的檢查決定。
      # 原本這裡另外用上一步的 max_g 與 prev_max_g 判斷，但兩者在上一步結束時相同，從第 2 步起永遠重算 H（TE88）
      need_h <- is.null(fac)
      if (need_h) {
        fgh <- if (!is.null(pre)) pre else torch::with_enable_grad(compute_fgh(p_det, u_req, create_graph = FALSE))
        pre <- NULL
        f_cur_t <- fgh$f$detach()
        f_val <- as.numeric(f_cur_t$item())
        g_det <- fgh$g$detach()
        H_cur <- det_H(fgh$H)
        # 起點的 f 不是有限值時，Hessian 分解失敗多半是起點本身的問題（例如 ordered_logistic 的 cut 全 0）：錯誤訊息補上提示。
        # 起點不是有限值但能分解時照舊（外層試探到極端 φ 時要回 Inf，不能報錯）
        fac <- if (it == 1L && !is.finite(f_val)) {
          tryCatch(factor_hessian(H_cur), error = function(e) stop(paste0(conditionMessage(e),
            "; the joint log density is not finite at the inner start value of the |> laplace() variables (",
            paste(rnd_vars, collapse = ", "), "): give inits for them (for ordered_logistic cutpoints, increasing values such as -1, 0, 1)"),
            call. = FALSE))
        } else {
          factor_hessian(H_cur)
        }
        H_fresh <- TRUE
      } else {
        fg <- pre_fg %||% torch::with_enable_grad(compute_fg(p_det, u_req))
        pre_fg <- NULL
        f_cur_t <- fg$f$detach()
        f_val <- as.numeric(f_cur_t$item())
        g_det <- fg$g$detach()
      }
      max_g <- as.numeric(torch::torch_max(torch::torch_abs(g_det))$item())
      if (is.finite(max_g) && max_g < tol) break

      # 沿用舊 H 時若梯度未收斂足夠快，立即重算精確 H
      if (!H_fresh && it > 1L && max_g > 0.2 * prev_max_g) {
        fgh <- torch::with_enable_grad(compute_fgh(p_det, u_req, create_graph = FALSE))
        H_cur <- det_H(fgh$H)
        fac <- factor_hessian(H_cur)
        H_fresh <- TRUE
      }

      if (costly) {
        if (H_fresh) {
          pairs <- list()
        } else if (!is.null(last_ug)) {
          s_p <- u_req$detach() - last_ug$u
          y_p <- g_det - last_ug$g
          sy <- as.numeric((s_p * y_p)$sum()$item())
          if (is.finite(sy) && sy > 0) pairs <- c(pairs, list(list(s = s_p, y = y_p, sy = sy)))
        }
        last_ug <- list(u = u_req$detach(), g = g_det)
      }
      step <- if (length(pairs) > 0L) bfgs_solve(fac, -g_det) else solve_hessian(fac, -g_det)
      slope <- as.numeric(torch::torch_sum(g_det * step)$item())
      if (!is.finite(slope) || slope >= 0) {
        if (!H_fresh) {
          fgh <- torch::with_enable_grad(compute_fgh(p_det, u_req, create_graph = FALSE))
          H_cur <- det_H(fgh$H)
          fac <- factor_hessian(H_cur)
          H_fresh <- TRUE
          pairs <- list()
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
        if (cheap_H && ls == 1L) {
          pre <- tryCatch(torch::with_enable_grad(compute_fgh(p_det, u_try$requires_grad_(TRUE), create_graph = FALSE)),
            error = function(e) NULL)
          f_try <- if (is.null(pre)) Inf else as.numeric(pre$f$detach()$item())
          if (!is.finite(f_try)) pre <- NULL
          u_try <- u_try$detach()
        } else if (costly && ls == 1L) {
          pre_fg <- tryCatch(compute_fg(p_det, u_try), error = function(e) NULL)
          f_try <- if (is.null(pre_fg)) Inf else as.numeric(pre_fg$f$item())
        } else {
          pre <- NULL
          pre_fg <- NULL
          f_try <- tryCatch(
            as.numeric(torch::with_no_grad(eval_joint(p_det, u_try)$item())),
            error = function(e) Inf
          )
        }
        # 捨入容許量：接近眾數時 f 的下降小於 f 本身的捨入誤差（f ~ 1e4 時 ~1e-12 * |f|），不加的話 Armijo 永遠不成立（TE94）
        if (is.finite(f_try) && f_try <= f_val + 1e-4 * alpha * slope + 1e-12 * (1 + abs(f_val))) {
          u_cur <- u_try
          accepted <- TRUE
          break
        }
        alpha <- alpha * 0.5
      }
      if (!accepted) {
        if (!H_fresh) {
          fgh <- torch::with_enable_grad(compute_fgh(p_det, u_req, create_graph = FALSE))
          H_cur <- det_H(fgh$H)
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
      fgh <- if (!is.null(pre)) pre else torch::with_enable_grad(compute_fgh(p_det, u_req, create_graph = FALSE))
      f_cur_t <- fgh$f$detach()
      H_cur <- det_H(fgh$H)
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
    # 中心是不動點：ψ 的眾數依賴目前凍結的 θ 中心，θ 中心又在 ψ 的眾數上找。只換一次的話，結果依賴上一次的
    # 中心（求值歷史），ELGM 的平行工作行程（新建物件）和主行程會差約 1e-5（TE110）。所以反覆換到中心不再動
    # （最多 max_it 次），回傳第一次的位移給 lumos_recentre_loop 判斷收斂
    obj$refresh_centers <- function(p_num = obj$par, max_it = getOption("jaba.torch.centre_fixpoint_it", 8L)) {
      p_det <- tt(unname(as.numeric(p_num)))
      sh_first <- NULL
      for (it in seq_len(max(1L, max_it))) {
        u_hat <- find_mode(p_det)
        u_flat <- unpack_block_u(u_hat)
        sh <- refresh_inner_fn(p_det, split_u(u_flat))
        cache$last_p <- NULL
        cache$f_hat <- NULL
        cache$H_hat <- NULL
        cache$last_fac <- NULL
        if (is.null(sh_first)) sh_first <- sh
        if (is.finite(sh) && sh < 1e-10) break
      }
      find_mode(p_det)
      sh_first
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
    # 聯合對數密度本身不是有限值（例如 multi_normal 的共變異不正定，fn 是 Inf）時 Newton 本來就收斂不了，
    # 這時不警告：最佳化器會因為 fn = Inf 退回這一步
    f_ok <- is.null(cache$f_hat) || isTRUE(all(is.finite(as.numeric(cache$f_hat$detach()$cpu()))))
    if (f_ok && (!is.finite(cache$last_max_g) || cache$last_max_g > 1e-3)) {
      warning(sprintf("torch_laplace_obj: inner Laplace Newton did not converge (max |g_u| = %.3g); outer gradient may be inaccurate",
        cache$last_max_g), call. = FALSE)
    }
    u_t <- u_hat$detach()$requires_grad_(TRUE)
    # 通用 AD 路徑：逐塊累加的外層梯度（torch_sead.R）
    if (!is.null(outer_grad) && !is_block && !is.null(cache$H_hat)) return(outer_grad(p_t, u_t, cache$H_hat, split_u))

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
    if (!is_block && !is_schur && K > 8L && !is.null(cache$H_hat)) {
      H_det <- cache$H_hat
      ch <- torch::linalg_cholesky_ex(H_det)
      if (max(as.integer(ch$info$to(device = "cpu"))) == 0L) {
        W_det <- torch::torch_cholesky_inverse(ch$L)$detach()
        f_val <- eval_joint(p_t, u_t)
        g_u <- torch::autograd_grad(f_val, u_t, create_graph = TRUE)[[1L]]
        gf <- torch::autograd_grad(f_val, list(p_t, u_t), retain_graph = TRUE, allow_unused = TRUE)
        grad_p <- undef0(gf[[1L]], p_t)$detach()
        grad_u <- undef0(gf[[2L]], u_t)$detach()
        # 0.5 tr(W dH)：H 用一次批次反傳（create_graph，TE94），再對 (p, u) 反傳一次
        H_g <- lumos::lumos_batched_grad(g_u, u_t, torch::torch_eye(K, dtype = u_t$dtype, device = u_t$device),
          retain_graph = TRUE, create_graph = TRUE)
        s_h <- torch::torch_sum(W_det$t() * H_g) * 0.5
        gj <- torch::autograd_grad(s_h, list(p_t, u_t), retain_graph = TRUE, allow_unused = TRUE)
        if (!is_undefined_tensor(gj[[1L]])) grad_p <- grad_p + gj[[1L]]$detach()
        if (!is_undefined_tensor(gj[[2L]])) grad_u <- grad_u + gj[[2L]]$detach()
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

    v <- solve_exact_hessian(det_H(fgh$H), grad_u_L)$detach()
    vjp_p <- torch::autograd_grad(torch::torch_sum(v * fgh$g), p_t)[[1L]]

    as.numeric((grad_p_direct - vjp_p)$to(device = "cpu"))
  }

  # 覆寫 report：回傳外層參數 + 潛在變數後驗眾數、條件標準差與三階 TMC 偏誤修正後驗平均
  obj$report <- function(p = obj$env$last.par) {
    p_num <- unname(as.numeric(p))
    p_t <- tt(p_num)
    u_hat <- find_mode(p_t)
    # linpred 開、外層對 ψ 為二次：H、sd 與三階 TMC 修正都由 lumos 核心算（∇½logdet H = −tr/2），不跑 torch
    lp_rep <- if (!is.null(linpred) && !is_block && !is_schur &&
      isTRUE(getOption("jaba.torch.linpred_report", TRUE)) &&
      isTRUE(tryCatch(linpred$prep(p_t$detach(), u_hat$detach(), split_u, rnd_specs, K, ul_info), error = function(e) FALSE))) {
      tryCatch(linpred$tmc(p_t, u_hat), error = function(e) NULL)
    }
    if (!is.null(lp_rep)) {
      tmc_flat <- u_hat$detach() - tt(as.numeric(lp_rep$Ainv %*% (-0.5 * lp_rep$tr)))$reshape(u_hat$shape)
      sd_flat <- tt(sqrt(pmax(diag(lp_rep$Ainv), 1e-24)))$reshape(u_hat$shape)
      u_flat <- u_hat$detach()
      mode_list <- lapply(split_u(u_flat), \(t) as.numeric(t$to(device = "cpu")))
      sd_list <- lapply(split_u(sd_flat), \(t) as.numeric(t$to(device = "cpu")))
      tmc_list <- lapply(split_u(tmc_flat), \(t) as.numeric(t$to(device = "cpu")))
      return(c(prog$par_list(p), list(mode = mode_list, sd = sd_list, tmc_mean = tmc_list)))
    }
    u_req <- u_hat$detach()$requires_grad_(TRUE)
    fgh <- torch::with_enable_grad(compute_fgh(p_t, u_req, create_graph = TRUE))
    H_det <- det_H(fgh$H)
    hld_g <- tryCatch(
      torch::with_enable_grad(torch::autograd_grad(half_logdet(fgh$H), u_req)[[1L]]$detach()),
      error = function(e) NULL
    )
    tmc_v <- if (!is.null(hld_g)) {
      tryCatch(solve_exact_hessian(H_det, hld_g)$detach(), error = function(e) NULL)
    } else {
      NULL
    }

    sd_t <- if (is_schur) {
      # diag(H⁻¹)：q 側 diag(S⁻¹)；p 側 diag(B⁻¹) + diag(W S⁻¹ Wᵀ)，W = B⁻¹ C
      fac <- schur_factor(H_det)
      S_inv <- torch::torch_cholesky_inverse(fac$LS)
      dB <- torch::torch_diagonal(torch::torch_cholesky_solve(sch$eye_p, fac$LB), dim1 = 2L, dim2 = 3L)
      dp <- dB + torch::torch_sum(torch::torch_matmul(fac$W, S_inv) * fac$W, dim = 3L)
      v_all <- torch::torch_cat(list(dp$reshape(c(-1L))$index_select(1L, sch$pad_t), torch::torch_diagonal(S_inv)))
      torch::torch_sqrt(torch::torch_clamp(v_all$index_select(1L, sch$inv_t), min = 1e-12))
    } else if (is_block && d_u == 1L) {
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

  # 交叉結構的共用側（q 側）邊際：v ~ N(v̂, S⁻¹)，S 是 Schur 補數。給 jaba_log_lik() 與 jaba_laplace_check()
  # （lq_schur_unit_ll()、lq_schur_is_check()）用；draw = FALSE 回傳眾數。half_ld_s = ½ log|S|，n_i = q 側元素數
  if (is_schur) {
    obj$laplace_schur <- list(p_vars = sch$p_vars, q_vars = sch$q_vars, d_p = sch$d_p,
      draw_random = function(p = obj$par, draw = TRUE) {
        p_t <- tt(unname(as.numeric(p)))
        u_hat <- find_mode(p_t)
        fac <- schur_factor(cache$H_hat %||% {
          u_r <- u_hat$detach()$requires_grad_(TRUE)
          det_H(torch::with_enable_grad(compute_fgh(p_t, u_r, create_graph = FALSE))$H)
        })
        u_new <- u_hat$detach()$clone()
        torch::with_no_grad({
          LS_inv <- torch::linalg_solve_triangular(fac$LS, sch$eye_q, upper = FALSE)     # L⁻¹；S⁻¹ = L⁻ᵀ L⁻¹
          sd_q <- torch::torch_sqrt(torch::torch_sum(LS_inv^2, dim = 1L))
          if (isTRUE(draw)) {
            z <- tt(stats::rnorm(sch$n_q))
            q_new <- u_new$index_select(1L, sch$q_t) + torch::torch_matmul(LS_inv$t(), z)
            u_new <- u_new$index_put(list(sch$q_t), q_new)
          }
          sd_flat <- torch::torch_zeros(K, dtype = dt64())$index_put(list(sch$q_t), sd_q)
        })
        to_full <- function(x) lapply(split_u(x), \(t) as.numeric(t$to(device = "cpu")))
        sd_l <- lapply(rnd_specs, \(sp) {
          v <- numeric(sp$n_tot)
          v[sp$idx_v] <- as.numeric(sd_flat$index_select(1L, sp$sl_pos_t)$to(device = "cpu"))
          v
        })
        list(values = to_full(u_new), sd = sd_l,
          half_ld_s = as.numeric(torch::torch_sum(torch::torch_log(torch::torch_diagonal(fac$LS)))), n_i = sch$n_q)
      })
  }

  # 內層狀態（torch_laplace_quad 的逐單位對數概似與 Laplace IS 檢查用）：
  # 給定外層參數的眾數 û 與 Hessian H（打包形狀：稠密 K、區塊 [n_unit] 或 [n_unit, d_u, d_u]）
  obj$laplace_inner <- list(
    state = function(p_num) {
      p_det <- tt(unname(as.numeric(p_num)))
      find_mode(p_det)
      list(u = cache$u, H = cache$H_hat, f = cache$f_hat, max_g = cache$last_max_g)
    },
    unpack = unpack_block_u, split = split_u, is_block = is_block, is_schur = is_schur, d_u = d_u, n_unit = n_unit, K = K,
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
      in_k <- unit_obj_rows(ir, dk, in_lap, ru_lap$lat_rows)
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
    # 通用 AD 路徑（torch_sead.R）用的零件：Laplace 是只有 1 個節點的求積
    obj$unit_api <- function() {
      outer_steps <- outer_prog_steps(ir, block_lap_k, in_lap, need_det_lap)
      list(n_unit = n_unit, d_u = d_u, logw = const_u_2pi, eval_one = \(p_t, u_t) -eval_unit_joint_lap(p_t, u_t$reshape(u_shape)),
        outer = function(p_t) {
          up <- prog$unpack(p_t)
          ve <- new.env(parent = prog$meta$static_parent)
          for (v in names(up$ph)) ve[[v]] <- jtp_arr(up$ph[[v]], ir$vars[[v]]$dims %||% length(ir$values[[v]]))
          ll <- up$jac_t %||% tt(0)
          for (sp in outer_steps) {
            lp <- torch_prog_eval_step(sp, ve, prog$meta$dists, ir)
            if (!is.null(lp)) ll <- ll + torch::torch_sum(lp) + ts(sp$trunc_add)
          }
          -ll
        })
    }

    # 內層 Laplace 的逐單位重要性抽樣檢查（從 elgm 樣板移過來，P4）。在外層值 p、每個單位 u：
    #   z_s = ẑ_u + L_u⁻ᵀ ε_s，ε_s 來自提案（"defensive_t6"：N(0, I) 與 t_6 各半；"gaussian"：N(0, I)），各單位獨立抽，
    #   log w_{s,u} = log p(y_u, z_s | θ) − log q_u(z_s)，Δ_u = log mean_s w_{s,u} − Laplace_u。
    # 權重矩陣 S × U 交給 jaba_psis()，每個單位一個 k̂。補空的維度不抽（ε 在那些維度設 0）
    obj$is_check <- function(p = obj$par, S = 200L, proposal = c("defensive_t6", "gaussian"), seed = 20261213L) {
      proposal <- match.arg(proposal)
      p_t <- tt(unname(as.numeric(p)))
      u_hat <- find_mode(p_t)
      H <- cache$H_hat
      if (is.null(H)) {
        u_r <- u_hat$detach()$requires_grad_(TRUE)
        H <- det_H(torch::with_enable_grad(compute_fgh(p_t, u_r, create_graph = FALSE))$H)
      }
      d <- d_u
      Hm <- if (d == 1L) H$reshape(c(n_unit, 1L, 1L)) else H
      zh <- u_hat$reshape(c(n_unit, d))
      S <- as.integer(S)
      local_seed(seed)
      eps <- array(stats::rnorm(n_unit * d * S), c(n_unit, d, S))
      nu <- 6
      if (proposal == "defensive_t6") {
        is_t6 <- seq_len(S) > S %/% 2L
        sc <- matrix(1, n_unit, S)
        sc[, is_t6] <- 1 / sqrt(stats::rchisq(n_unit * sum(is_t6), nu) / nu)
        for (j in seq_len(d)) eps[, j, ] <- eps[, j, ] * sc
      }
      act <- matrix(1, n_unit, d)
      if (has_pad) for (uu in seq_len(n_unit)) if (counts[uu] < d) act[uu, (counts[uu] + 1L):d] <- 0
      eps <- eps * array(act, c(n_unit, d, S))
      torch::with_no_grad({
        lt <- torch::linalg_cholesky(Hm)
        off <- torch::linalg_solve_triangular(lt$transpose(2L, 3L), tt(eps), upper = TRUE)   # [U, d, S]
        # S 個抽樣用 vmap 併批求值（每批 ≤ 256）；vmap 不支援時退回逐個求值
        Z <- zh$unsqueeze(1L) + off$permute(c(3L, 1L, 2L))                                  # [S, U, d]
        if (d == 1L) Z <- Z$reshape(c(S, n_unit))
        f_m <- tryCatch(
          as.matrix(lumos::lumos_vmap(function(z) eval_unit_joint_lap(p_t, z), chunk_size = 256L)(Z)$to(device = "cpu")),
          error = function(e) NULL)
        if (is.null(f_m)) {
          f_m <- matrix(0, S, n_unit)
          for (s_i in seq_len(S)) f_m[s_i, ] <- as.numeric(eval_unit_joint_lap(p_t, Z[s_i, ..]))
        }
        half_ld <- as.numeric(torch::torch_sum(torch::torch_log(torch::torch_diagonal(lt, dim1 = 2L, dim2 = 3L)), dim = 2L))
        f_hat <- as.numeric(eval_unit_joint_lap(p_t, u_hat))
      })
      dims_u <- rowSums(act)
      l_u <- f_hat + half_ld - 0.5 * dims_u * log(2 * pi)
      q2 <- t(apply(eps^2, c(1L, 3L), sum))
      if (n_unit == 1L) q2 <- matrix(q2, S, 1L)
      lg <- -0.5 * q2 - outer(rep(1, S), dims_u) * (0.5 * log(2 * pi))
      if (proposal == "defensive_t6") {
        lt6 <- outer(rep(1, S), lgamma(0.5 * (nu + dims_u)) - lgamma(0.5 * nu) - 0.5 * dims_u * log(nu * pi)) -
          0.5 * outer(rep(1, S), nu + dims_u) * log1p(q2 / nu)
        top <- pmax(lg, lt6)
        lq_std <- top + log(0.5 * exp(lg - top) + 0.5 * exp(lt6 - top))
      } else {
        lq_std <- lg
      }
      lr <- -f_m - sweep(lq_std, 2L, half_ld, `+`)
      ps <- jaba_psis(lr)
      lme <- apply(lr, 2L, \(l) {
        top <- max(l)
        top + log(mean(exp(l - top)))
      })
      delta_u <- lme + l_u
      w <- exp(sweep(lr, 2L, apply(lr, 2L, max), `-`))
      var_c <- apply(w, 2L, stats::var) / S / colMeans(w)^2
      list(delta = sum(delta_u), delta_se = sqrt(sum(var_c)), delta_unit = delta_u, pareto_k = ps$pareto_k,
        n_eff = ps$n_eff, k_threshold = ps$k_threshold, S = S, proposal = proposal, engine = ps$engine)
    }
    # 不屬於任何單位的觀測列數，jaba_log_lik() 用它拒絕漏算（和求積路徑相同）
    obj$env$n_outer_obs <- sum(ir$row_obs & ir$layer$row_in_obj & !in_lap)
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
      H_d <- det_H(fgh$H)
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

# 交叉 Laplace 的切分（TE94，P2）：在 ψ 變數的子集裡挑 p 側，條件是 p 側自成小塊（unit_labels 只把 p 側當潛在變數，
# q 側的隨機節點不往下傳，所以交叉的列不會把單位連起來；每塊 ≤ 16 個元素），q 側元素 ≤ max_q。挑 p 側元素最多的那組。
# 回傳批次反傳的餘切向量 E（前 d_p 列：各單位第 c 個 p 元素的著色；後 n_q 列：q 元素的 one-hot）與排列索引；不適用時 NULL
torch_laplace_schur_split <- function(ir, rnd_vars, rnd_specs, max_q = 500L) {
  n_v <- length(rnd_vars)
  if (n_v < 2L) return(NULL)
  K <- sum(vapply(rnd_specs, \(sp) sp$n_v, integer(1)))
  best <- NULL
  for (code in seq_len(2L^n_v - 2L)) {
    in_p <- bitwAnd(code, 2L^(seq_len(n_v) - 1L)) > 0L
    p_vars <- rnd_vars[in_p]
    q_vars <- rnd_vars[!in_p]
    n_q <- sum(vapply(rnd_specs[q_vars], \(sp) sp$n_v, integer(1)))
    K_p <- K - n_q
    if (n_q > max_q || (!is.null(best) && K_p <= best$K_p)) next
    ul <- unit_labels(ir, p_vars, character(), ir$layer$idx[p_vars])
    if (ul$n_unit < 2L || anyNA(ul$elem_unit)) next
    cnt <- tabulate(ul$elem_unit, nbins = ul$n_unit)
    if (any(cnt < 1L) || max(cnt) > 16L) next
    best <- list(p_vars = p_vars, q_vars = q_vars, ul = ul, cnt = cnt, n_q = n_q, K_p = K_p)
  }
  if (is.null(best)) return(NULL)
  p_flat <- unlist(lapply(best$p_vars, \(v) as.integer(rnd_specs[[v]]$sl_pos_t$to(device = "cpu"))))
  q_flat <- unlist(lapply(best$q_vars, \(v) as.integer(rnd_specs[[v]]$sl_pos_t$to(device = "cpu"))))
  eu <- best$ul$elem_unit
  ord <- order(eu, seq_along(eu))
  p_flat <- p_flat[ord]
  eu <- eu[ord]
  pos <- stats::ave(seq_along(eu), eu, FUN = seq_along)
  n_u <- best$ul$n_unit
  d_p <- as.integer(max(best$cnt))
  E <- matrix(0, d_p + best$n_q, K)
  E[cbind(pos, p_flat)] <- 1
  E[cbind(d_p + seq_len(best$n_q), q_flat)] <- 1
  pad_eye <- array(0, c(n_u, d_p, d_p))
  for (u in which(best$cnt < d_p)) for (c in (best$cnt[u] + 1L):d_p) pad_eye[u, c, c] <- 1
  eye_p <- array(0, c(n_u, d_p, d_p))
  for (c in seq_len(d_p)) eye_p[, c, c] <- 1
  list(p_vars = best$p_vars, q_vars = best$q_vars, n_u = n_u, d_p = d_p, n_q = best$n_q, K = K,
    p_t = tl(p_flat), q_t = tl(q_flat), pad_t = tl((eu - 1L) * d_p + pos),
    inv_t = tl(order(c(p_flat, q_flat))), E = tt(E), pad_eye = tt(pad_eye), eye_p = tt(eye_p),
    eye_q = torch::torch_eye(best$n_q, dtype = dt64()))
}
