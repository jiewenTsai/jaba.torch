# jaba.torch：結構化 Laplace（louis）的 torch 版（從 lab/jaba_torch/jt_louis.R 搬來，2026-12-07），介面和 jaba 的 louis_obj() 相同，
# 所以 jaba 的 adaptive_ml()、jaba_ml()、louis_warmup()、summary() 不用改。
# 演算法同 research/s2/louis_auto.R（Newton + Louis Hessian、log det、伴隨梯度加交叉項），
# 加上 E53 的按單位分批：概似、ψ 梯度、Louis Hessian 各批相加；log det 的導數固定 W = H⁻¹，
# 每批只對 j_c + ½ tr(W H_c) 反傳。和 E53 不同：外層 φ 可以出現在單位行（例如 GRM 的 cut），
# 交叉項 ∂(∇_ψ J · v)/∂φ 也逐批算（第一次 gr 時偵測，φ 不在單位行就只算全域行）。

# 一個求值器的散佈索引（第一次求值後才有 meta）
torch_scatter <- function(ev, n_k) {
  m <- ev$meta()
  lines <- ev$lines
  per_line <- lapply(seq_along(lines), \(li) {
    ent <- which(m$line == li)
    if (length(ent) == 0) return(NULL)
    ent <- ent[order(m$slot[ent])]
    pos <- m$pos[ent]
    cc <- length(ent)
    b_idx <- unlist(lapply(seq_len(cc), \(c1) unlist(lapply(seq_len(cc), \(c2) (pos[[c1]] - 1L) * n_k + pos[[c2]]))))
    out <- list(ent = ent, glob = lines[[li]]$glob, b_idx = tl(b_idx), n = ev$n_rows[li])
    if (!out$glob) {
      unit <- ev$unit_loc[[li]]
      out$d_idx <- tl(unlist(lapply(seq_len(cc), \(c1) (unit - 1L) * n_k + pos[[c1]])))
      out$unit_t <- ev$unit_t[[li]]
    }
    out
  })
  list(m = m, lines = Filter(Negate(is.null), per_line), n_pass = if (length(m$slot) > 0) max(m$slot) else 0L)
}

undef0 <- function(g, ref_t) if (is_undefined_tensor(g)) torch_zeros_like(ref_t) else g

# 一個求值器的二階部分：單位批次回傳 −B − C（Louis），全域回傳 −B。未對稱化
torch_hess_part <- function(out, sc, n_k, n_p, base_pt, graph) {
  reg <- out$reg
  m <- sc$m
  unit <- !is.null(out$ll_pt)
  target <- if (unit) torch_sum(out$ll_pt) else out$glob
  g <- autograd_grad(target, reg, create_graph = TRUE)
  s_cols <- vector("list", sc$n_pass)
  for (cc in seq_len(sc$n_pass)) {
    sel <- which(m$slot == cc)
    inp <- which(m$line %in% unique(m$line[sel]))
    tot <- Reduce(`+`, lapply(sel, \(e) torch_sum(g[[e]])))
    hv <- autograd_grad(tot, reg[inp], create_graph = graph, retain_graph = TRUE, allow_unused = TRUE)
    col <- vector("list", length(reg))
    for (qq in seq_along(inp)) col[[inp[qq]]] <- undef0(hv[[qq]], reg[[inp[qq]]])
    s_cols[[cc]] <- col
  }
  bb <- torch_zeros(n_k * n_k, dtype = dt64())
  if (unit) {
    a_pt <- out$ll_pt + base_pt
    pi_pt <- nnf_softmax(a_pt, dim = 2L)
    pi_tn <- pi_pt$t()
    n_t <- pi_pt$shape[2]
    dd <- torch_zeros(c(n_p * n_k, n_t), dtype = dt64())
  }
  for (pl in sc$lines) {
    ent <- pl$ent
    cc <- length(ent)
    s_l <- torch_stack(lapply(seq_len(cc), \(c1) torch_stack(lapply(ent, \(e) s_cols[[c1]][[e]]), dim = 1L)), dim = 1L)
    if (pl$glob) {
      bb <- bb$index_add(1L, pl$b_idx, s_l$reshape(-1L))
    } else {
      w <- pi_tn$index_select(2L, pl$unit_t)
      bb <- bb$index_add(1L, pl$b_idx, torch_einsum("cdtn,tn->cdn", list(s_l, w))$reshape(-1L))
      d_l <- torch_stack(g[ent], dim = 1L)$permute(c(1L, 3L, 2L))$reshape(c(cc * pl$n, n_t))
      dd <- dd$index_add(1L, pl$d_idx, d_l)
    }
  }
  b_mat <- bb$view(c(n_k, n_k))
  if (!unit) return(-b_mat)
  d_full <- dd$view(c(n_p, n_k, n_t))
  g_bar <- torch_einsum("pt,pkt->pk", list(pi_pt, d_full))
  d_c <- d_full - g_bar$unsqueeze(3L)
  d_mat <- d_c$permute(c(1L, 3L, 2L))$reshape(c(n_p * n_t, n_k))
  w <- pi_pt$reshape(c(n_p * n_t, 1L))
  c_mat <- torch_matmul((d_mat * w)$t(), d_mat)
  -b_mat - c_mat
}

torch_louis_obj <- function(model, par, q, lap, lp, hess, start, pos, mode,
                            n_chunk = model$torch_control$chunks) {
  t_build <- proc.time()[[3]]
  n_threads <- model$torch_control$threads
  torch_local_threads(n_threads)
  # jaba 的共用格點（實驗選項）原型沒有做：照做會默默用每單位適應格點，函數值和 RTMB 不同（研究組 Q1）
  if (isTRUE(getOption("jaba.louis_shared"))) stop("jaba.torch: options(jaba.louis_shared = TRUE) is not supported")
  prep <- torch_prepare(model)
  lay <- torch_layout(prep)
  ul <- prep$ul
  n_unit <- prep$n_unit
  k <- lay$k
  par_names <- names(par)
  fixed_vars <- unique(par_names)
  rnd <- lay$rnd
  cur <- eng_par_list(lap, par, lp)
  psi_build <- unlist(lapply(rnd, \(v) as.vector(cur[[v]])[model$idx[[v]]]), use.names = FALSE)
  stats <- new.env()
  stats$n_fn <- 0L
  stats$n_gr <- 0L
  stats$n_inner <- 0L
  stats$n_newton <- 0L
  stats$n_hess <- 0L
  stats$n_stall_stop <- 0L
  stats$sec_fn <- 0
  stats$sec_gr <- 0

  shared <- new.env()
  ch_all <- torch_chunks(prep, lay, shared, n_chunk, n_t = q, k_dense = k)
  chunks <- ch_all$chunks
  gl <- ch_all$glob
  scat <- new.env()
  q_req <- q
  n_t <- NULL
  cur_centre <- NULL
  apply_centre <- function(mode_new, h_new) {
    uq <- unit_quadrature(mode_new, h_new, ul$elem_unit, n_unit, q)
    if (!is.null(n_t) && uq$n_t != n_t) stop("jaba.torch: the number of quadrature points changed")
    if (length(uq$log_det) != n_unit) stop("jaba.torch: only one-dimensional units in this prototype")
    n_t <<- uq$n_t
    shared$u_mat <- uq$u_mat
    shared$u_t <- tt(t(uq$u_mat))
    shared$log_c <- uq$log_c
    for (cc in seq_along(chunks)) {
      u <- chunks[[cc]]$units
      chunks[[cc]]$base_pt <<- tt(uq$log_c[u, , drop = FALSE])
      chunks[[cc]]$log_det_u <<- tt(uq$log_det[u])
    }
    invisible(uq$n_fallback)
  }
  n_fallback <- apply_centre(mode, hess[pos, pos])
  cur_centre <- list(mode = mode, h = hess[pos, pos])

  phi_t <- function(p, grad = FALSE) {
    lapply(stats::setNames(nm = fixed_vars), \(v) tt(unname(p[par_names == v]))$requires_grad_(grad))
  }
  psi_t <- function(psi) tt(psi)$requires_grad_(TRUE)
  chunk_j <- function(ch, out) -torch_sum(ch$log_det_u + torch_logsumexp(out$ll_pt + ch$base_pt, dim = 2L))
  sc_of <- function(key, ev) {
    if (is.null(scat[[key]])) scat[[key]] <- torch_scatter(ev, k)
    scat[[key]]
  }
  # J 與 ∂J/∂ψ（各批反傳後就丟掉計算圖）
  grad_psi <- function(psi, ph) {
    g <- numeric(k)
    j <- 0
    for (ch in chunks) {
      ps <- psi_t(psi)
      jc <- chunk_j(ch, ch$ev$eval(ps, ph))
      g <- g + as.numeric(autograd_grad(jc, list(ps))[[1]])
      j <- j + as.numeric(jc)
    }
    if (!is.null(gl)) {
      ps <- psi_t(psi)
      jg <- -gl$eval(ps, ph)$glob
      g <- g + as.numeric(undef0(autograd_grad(jg, list(ps), allow_unused = TRUE)[[1]], ps))
      j <- j + as.numeric(jg)
    }
    list(g = g, j = j)
  }
  hess_total <- function(psi, ph) {
    stats$n_hess <- stats$n_hess + 1L
    hh <- torch_zeros(c(k, k), dtype = dt64())
    for (cc in seq_along(chunks)) {
      ch <- chunks[[cc]]
      ps <- psi_t(psi)
      out <- ch$ev$eval(ps, ph)
      hh <- hh + torch_hess_part(out, sc_of(paste0("c", cc), ch$ev), k, ch$n_p, ch$base_pt, FALSE)$detach()
    }
    if (!is.null(gl)) {
      ps <- psi_t(psi)
      out <- gl$eval(ps, ph)
      if (length(out$reg) > 0) hh <- hh + torch_hess_part(out, sc_of("g", gl), k, 0L, NULL, FALSE)$detach()
    }
    hh <- as.matrix(hh)
    (hh + t(hh)) / 2
  }

  memo <- new.env(parent = emptyenv())
  memo$psi <- psi_build
  memo$h_ok <- NULL
  memo$key <- NULL
  inner_tol <- 1e-8
  # 阻尼的尺度：逐元素 max(|H_ii|, 1)（Marquardt 的對角縮放）。共同尺度 max|H_ii| 在 SD 在下界時（某些 H_ii ≈ 1e16）
  # 把一般方向的步長壓到 1e-8 倍，Newton 退化成極慢的梯度法（dbg_stall_torch.log）。jaba 58f9b7d 已改成逐元素。
  # 退路（同 jaba 58f9b7d 之後的 newton_step()）：逐元素 12 次都失敗時（H 不正定、對角小、非對角大），
  # 退回共同尺度再試一輪。options(jaba.torch_ridge = "max") 只用共同尺度（舊行為），"diag_only" 不要退路，
  # "max_abs" 是研究組 TE06 的變體（阻尼 = τ，從絕對 1e-8 起，最多 40 次）；這三個只給比較與測試用
  newton_dir <- function(hh, g, tau = 0) {
    abs_diag <- abs(diag(hh))
    ridge <- getOption("jaba.torch_ridge", "diag")
    n_try <- if (ridge == "max_abs") 40L else 12L
    scales <- switch(ridge,
      max = list(max = max(abs_diag, 1)),
      max_abs = list(abs = 1),
      diag_only = list(diag = pmax(abs_diag, 1)),
      list(diag = pmax(abs_diag, 1), max = max(abs_diag, 1))
    )
    for (sk in names(scales)) {
      scale <- scales[[sk]]
      tau_try <- tau
      for (attempt in seq_len(n_try)) {
        h_try <- if (tau_try > 0) hh + diag(tau_try * scale, k) else hh
        r <- tryCatch(chol(h_try), error = function(e) NULL)
        if (!is.null(r)) {
          step <- backsolve(r, forwardsolve(t(r), g))
          if (all(is.finite(step)) && sum(step * g) > 0) return(list(step = step, tau = tau_try, scale = sk))
        }
        tau_try <- if (tau_try == 0) 1e-8 else tau_try * 10
      }
    }
    NULL
  }
  torch_fail <- function(why) {
    if (isTRUE(getOption("jaba.torch_debug"))) message("jaba.torch inner: ", why)
    list(ok = FALSE, why = why)
  }
  # 內層 Newton，照 jaba R/louis.R 的 inner_newton()（2026-12-07 louis-engine 分支）：
  # - Hessian 沿用，上一步 |g| 沒降到十分之一才重算（jaba 的 g_prev 判準）；
  # - 剛重算的 Hessian 仍走不下去時，對角加阻尼 tau 逐次放大（Levenberg 式），不直接判失敗；
  # - 浮點極限停止：Newton 減量的一半小於 J 的浮點解析度、|g| 沒降到一半，連續兩次就算收斂
  #   （外層把變異數試到下界時，|g| 停在 0.5 左右降不到 1e-8；原型原本走滿 200 步 × 3 個起點才失敗）。
  # gj 是起點的 J 與梯度（inner() 已經算過）。回傳的 h 是收斂點的 Hessian（fresh 時直接沿用）
  # h0：上一個收斂點的 Hessian（外層的上一個 φ）。給了就先沿用它走第一步，等於 jaba predict_psi() 的
  # 一階外推（ψ̂ 處 g_old = 0，所以 −H_old⁻¹ g_new(ψ̂) ≈ −H⁻¹ J_ψφ Δφ），省一次 Hessian；
  # 沒降到十分之一或步長失敗，照常重算
  inner_newton <- function(psi, gj, ph, h0 = NULL) {
    if (is.null(h0)) {
      hh <- hess_total(psi, ph)
      fresh <- TRUE
    } else {
      hh <- h0
      fresh <- FALSE
    }
    tau <- 0
    g_prev <- Inf
    n_stall <- 0L
    # options(jaba.torch_inner_tol) 只給比較用（每次呼叫時讀），預設 1e-8 同 jaba
    inner_tol <- getOption("jaba.torch_inner_tol", inner_tol)
    for (it in seq_len(200)) {
      g_max <- max(abs(gj$g))
      if (isTRUE(getOption("jaba.torch_trace"))) stats$gtrace <- c(stats$gtrace, g_max)
      if (g_max < inner_tol) {
        if (!fresh) hh <- hess_total(psi, ph)
        return(list(ok = TRUE, psi = psi, j = gj$j, h = hh, it = it - 1L))
      }
      if (!fresh && g_max > 0.1 * g_prev) {
        hh <- hess_total(psi, ph)
        fresh <- TRUE
      }
      ns <- newton_dir(hh, gj$g, tau)
      if (is.null(ns)) return(torch_fail(sprintf("no descent step (|g| %.3g)", g_max)))
      dec <- sum(ns$step * gj$g)
      if (isTRUE(getOption("jaba.torch_debug_inner"))) {
        message(sprintf("jt inner it %d |g| %.3g dec %.3g J %.12g fresh %s tau %.2g", it, g_max, dec, gj$j,
          fresh, ns$tau))
      }
      stalled <- fresh && ns$tau == 0 && dec / 2 < 64 * .Machine$double.eps * max(1, abs(gj$j)) &&
        g_max > 0.5 * g_prev
      n_stall <- if (stalled) n_stall + 1L else 0L
      if (n_stall >= 2L) {
        stats$n_stall_stop <- stats$n_stall_stop + 1L
        return(list(ok = TRUE, psi = psi, j = gj$j, h = hh, it = it - 1L, floor = TRUE, g_max = g_max))
      }
      a <- 1
      acc <- NULL
      for (h in seq_len(30)) {
        psi_new <- psi - a * ns$step
        gj_new <- grad_psi(psi_new, ph)
        if (is.finite(gj_new$j) && all(is.finite(gj_new$g)) && gj_new$j <= gj$j + 1e-10 * abs(gj$j)) {
          acc <- gj_new
          break
        }
        a <- a / 2
      }
      stats$n_newton <- stats$n_newton + 1L
      if (is.null(acc)) {
        if (!fresh) {
          hh <- hess_total(psi, ph)
          fresh <- TRUE
          next
        }
        tau <- if (ns$tau == 0) 1e-4 else ns$tau * 100
        if (tau > 1e8) return(torch_fail(sprintf("the line search failed (|g| %.3g)", g_max)))
        next
      }
      tau <- if (ns$tau > 0) ns$tau / 100 else 0
      if (tau < 1e-8) tau <- 0
      g_prev <- g_max
      psi <- psi_new
      gj <- acc
      fresh <- FALSE
    }
    torch_fail(sprintf("no convergence in 200 steps (|g| %.3g)", max(abs(gj$g))))
  }
  # 起點：上一個收斂的 ψ̂，再 ψ_build，再 0；換起點只在 J 或梯度不是有限值時（同 jaba）。
  # 第一個起點另外沿用上一個 Hessian（h0），見 inner_newton()
  inner <- function(p) {
    key <- as.numeric(p)
    if (!is.null(memo$key) && identical(memo$key, key)) return(memo$st)
    stats$n_inner <- stats$n_inner + 1L
    ph <- phi_t(p)
    n_new0 <- stats$n_newton
    n_try <- 0L
    gj <- NULL
    for (psi0 in list(memo$psi, psi_build, numeric(k))) {
      n_try <- n_try + 1L
      gj <- grad_psi(psi0, ph)
      if (is.finite(gj$j) && all(is.finite(gj$g))) break
    }
    st <- if (!is.finite(gj$j) || !all(is.finite(gj$g))) {
      torch_fail("the objective is not finite at any starting point")
    } else {
      h0 <- if (n_try == 1L && isTRUE(getOption("jaba.torch_warm_h", FALSE))) memo$h_ok
      inner_newton(psi0, gj, ph, h0)
    }
    if (isTRUE(getOption("jaba.torch_trace"))) {
      stats$itrace <- rbind(stats$itrace, c(steps = stats$n_newton - n_new0, tries = n_try, ok = st$ok,
        floor = isTRUE(st$floor), g_floor = st$g_max %||% NA, p))
      stats$gtrace <- c(stats$gtrace, NA)
    }
    # 浮點極限停止的 ψ（遠端點，|g| 停在 1e-1 到 1e2）不當下一次的暖啟動：2000 × 20 的 ML 裡，下一次求解
    # 從它起步，起點 |g| 370 對 2.79，步數 5 → 14（研究組 TE06 §3.2）。options(jaba.torch_memo_floor = TRUE) 回到舊行為（比較用）
    if (st$ok && (!isTRUE(st$floor) || isTRUE(getOption("jaba.torch_memo_floor")))) {
      memo$psi <- st$psi
      memo$h_ok <- st$h
    }
    memo$key <- key
    memo$st <- st
    st
  }
  fn <- function(p = par) {
    torch_local_threads(n_threads)
    stats$threads_in <- torch_get_num_threads()
    t0 <- proc.time()[[3]]
    on.exit(stats$sec_fn <- stats$sec_fn + proc.time()[[3]] - t0, add = TRUE)
    stats$n_fn <- stats$n_fn + 1L
    st <- inner(p)
    if (!st$ok) return(NaN)
    ld <- determinant(st$h, logarithm = TRUE)
    if (ld$sign <= 0) return(NaN)
    st$j + 0.5 * as.numeric(ld$modulus) - k / 2 * log(2 * pi)
  }
  phi_units <- NA
  gr <- function(p = par) {
    torch_local_threads(n_threads)
    t0 <- proc.time()[[3]]
    on.exit(stats$sec_gr <- stats$sec_gr + proc.time()[[3]] - t0, add = TRUE)
    stats$n_gr <- stats$n_gr + 1L
    st <- inner(p)
    if (!st$ok) return(matrix(NaN, 1, length(p)))
    w_mat <- tt(solve(st$h))
    l_psi <- numeric(k)
    l_phi <- lapply(stats::setNames(nm = fixed_vars), \(v) numeric(sum(par_names == v)))
    add_phi <- function(acc, grads, ph) {
      for (qq in seq_along(fixed_vars)) acc[[qq]] <- acc[[qq]] + as.numeric(undef0(grads[[qq]], ph[[qq]]))
      acc
    }
    used_units <- FALSE
    for (cc in seq_along(chunks)) {
      ch <- chunks[[cc]]
      ps <- psi_t(st$psi)
      ph <- phi_t(p, grad = TRUE)
      out <- ch$ev$eval(ps, ph)
      s_c <- chunk_j(ch, out) + tt(0.5) *
        torch_sum(w_mat * torch_hess_part(out, sc_of(paste0("c", cc), ch$ev), k, ch$n_p, ch$base_pt, TRUE))
      gg <- autograd_grad(s_c, c(list(ps), unname(ph)), allow_unused = TRUE)
      l_psi <- l_psi + as.numeric(gg[[1]])
      if (any(!vapply(gg[-1], is_undefined_tensor, logical(1)))) used_units <- TRUE
      l_phi <- add_phi(l_phi, gg[-1], ph)
    }
    if (is.na(phi_units)) phi_units <<- used_units
    if (!is.null(gl)) {
      ps <- psi_t(st$psi)
      ph <- phi_t(p, grad = TRUE)
      out <- gl$eval(ps, ph)
      s_g <- -out$glob
      if (length(out$reg) > 0) {
        s_g <- s_g + tt(0.5) * torch_sum(w_mat * torch_hess_part(out, sc_of("g", gl), k, 0L, NULL, TRUE))
      }
      gg <- autograd_grad(s_g, c(list(ps), unname(ph)), allow_unused = TRUE)
      l_psi <- l_psi + as.numeric(undef0(gg[[1]], ps))
      l_phi <- add_phi(l_phi, gg[-1], ph)
    }
    # v = H⁻¹ ∂ψ[J + ½ tr(W H)]。jaba 的 louis.R 不含 ∂ψ J（眾數上為 0）；options(jaba.torch_v_noJ = TRUE) 照 jaba
    # （只給 eng_response_TD05 的比較用）
    if (isTRUE(getOption("jaba.torch_v_noJ"))) l_psi <- l_psi - grad_psi(st$psi, phi_t(p))$g
    v <- tt(solve(st$h, l_psi))
    # 交叉項 ∂/∂φ (∇_ψ J · v)
    c_phi <- lapply(l_phi, \(x) x * 0)
    cross_one <- function(make_j) {
      ps <- psi_t(st$psi)
      ph <- phi_t(p, grad = TRUE)
      jj <- make_j(ps, ph)
      g2 <- autograd_grad(jj, list(ps), create_graph = TRUE, allow_unused = TRUE)[[1]]
      if (is_undefined_tensor(g2)) return(NULL)
      cr <- autograd_grad(torch_sum(g2 * v), unname(ph), allow_unused = TRUE)
      c_phi <<- add_phi(c_phi, cr, ph)
    }
    if (isTRUE(phi_units)) {
      for (ch in chunks) cross_one(\(ps, ph) chunk_j(ch, ch$ev$eval(ps, ph)))
    }
    if (!is.null(gl)) cross_one(\(ps, ph) -gl$eval(ps, ph)$glob)
    g_par <- numeric(length(par_names))
    for (qq in seq_along(fixed_vars)) g_par[par_names == fixed_vars[qq]] <- l_phi[[qq]] - c_phi[[qq]]
    matrix(g_par, 1)
  }

  set_centre <- function(mode_new, h_new) {
    torch_local_threads(n_threads)
    apply_centre(mode_new, h_new)
    cur_centre <<- list(mode = mode_new, h = h_new)
    memo$key <- NULL
    memo$st <- NULL
    invisible(0L)
  }
  with_centre <- function(mode_new, h_new, f) {
    torch_local_threads(n_threads)
    saved <- list(cur = cur_centre, key = memo$key, st = memo$st)
    on.exit({
      apply_centre(saved$cur$mode, saved$cur$h)
      cur_centre <<- saved$cur
      memo$key <- saved$key
      memo$st <- saved$st
    }, add = TRUE, after = FALSE)
    set_centre(mode_new, h_new)
    f()
  }
  # 動差中心：ψ̂ 下每個單位 θ 的後驗平均與變異（jaba 的 moment_centre() 同一個算法）
  moment_centre <- function(p, iters = 2L) {
    torch_local_threads(n_threads)
    eu <- ul$elem_unit
    if (any(tabulate(eu, n_unit) != 1)) return(invisible(FALSE))
    for (it in seq_len(iters)) {
      st <- inner(p)
      if (!st$ok) return(invisible(FALSE))
      ph <- phi_t(p)
      pi_u <- matrix(0, n_unit, n_t)
      with_no_grad({
        for (ch in chunks) {
          out <- ch$ev$eval(tt(st$psi), ph)
          pi_u[ch$units, ] <- as.matrix(nnf_softmax(out$ll_pt + ch$base_pt, dim = 2L))
        }
      })
      pw <- pi_u[eu, , drop = FALSE]
      u_mat <- shared$u_mat
      m <- rowSums(pw * u_mat)
      vv <- rowSums(pw * (u_mat - m)^2)
      ok <- is.finite(m) & is.finite(vv) & vv > 0
      m[!ok] <- cur_centre$mode[!ok]
      h_new <- ifelse(ok, 1 / vv, as.vector(Matrix::diag(cur_centre$h)))
      set_centre(m, Matrix::Diagonal(x = h_new))
    }
    invisible(TRUE)
  }
  with_moments <- function(p, f) {
    torch_local_threads(n_threads)
    if (any(tabulate(ul$elem_unit, n_unit) != 1)) return(NULL)
    with_centre(cur_centre$mode, cur_centre$h, function() {
      if (!moment_centre(p)) return(NULL)
      list(value = f())
    })
  }
  # 外層的起點：ψ 固定在 ψ̂，只對外層最大化全域行（ψ 的分布）
  hyper_fit <- function(p, lower = -Inf, upper = Inf) {
    torch_local_threads(n_threads)
    if (is.null(gl)) return(NULL)
    st <- inner(p)
    if (!st$ok) return(NULL)
    psi_hat <- tt(st$psi)
    f <- function(qv) -as.numeric(with_no_grad(gl$eval(psi_hat, phi_t(qv))$glob))
    g <- function(qv) {
      ph <- phi_t(qv, grad = TRUE)
      gg <- autograd_grad(-gl$eval(psi_hat, ph)$glob, unname(ph), allow_unused = TRUE)
      out <- numeric(length(qv))
      for (qq in seq_along(fixed_vars)) out[par_names == fixed_vars[qq]] <- as.numeric(undef0(gg[[qq]], ph[[qq]]))
      out
    }
    opt <- tryCatch(stats::nlminb(as.numeric(p), f, g, lower = lower, upper = upper), error = function(e) NULL)
    if (is.null(opt) || !is.finite(opt$objective) || !all(is.finite(opt$par))) return(NULL)
    stats::setNames(opt$par, names(p))
  }
  env <- new.env()
  env$map <- list()
  env$random <- integer(0)
  env$parList <- function(x = par, par = NULL) {
    torch_local_threads(n_threads)
    st <- inner(x)
    pl <- start[c(fixed_vars, rnd)]
    for (v in fixed_vars) pl[[v]][] <- x[par_names == v]
    if (isTRUE(st$ok)) {
      off <- 0L
      for (v in rnd) {
        n_v <- length(model$idx[[v]])
        pl[[v]][model$idx[[v]]] <- st$psi[off + seq_len(n_v)]
        off <- off + n_v
      }
    }
    pl
  }
  stats$sec_build <- proc.time()[[3]] - t_build
  obj <- list(par = par, fn = fn, gr = gr, env = env, n_fallback = n_fallback, jaba_laplace = TRUE,
    jaba_hess_compress = FALSE, with_centre = with_centre,
    is_corr = function(...) stop("jaba.torch: laplace_is is not supported"), hyper_fit = hyper_fit,
    moment_centre = moment_centre, with_moments = with_moments, q_req = q_req,
    centre = function() cur_centre, set_centre = set_centre, torch_stats = stats,
    caps = list(laplace_is = FALSE, shared = FALSE, casewise = FALSE),
    jaba_louis = list(n_block = 1L, block_size = k, k = k, n_outer_in_blocks = 0L, n_row_units = n_unit,
      n_tape_rows = NA_integer_, shared_q = NULL, backend = "torch", n_chunk = length(chunks)))
  obj$fn(par)
  obj
}

# control = list(torch = list(chunks = , threads = ))：torch 引擎的設定（使用者決定放在 control，不用 options，
# 這樣 ELGM、cut 會跟著模式傳下去）。chunks：按單位分幾批（批數越多尖峰記憶體越小；沒寫 = NULL，建物件時依
# 記憶體估計自動決定，torch_auto_chunks()，任務 Z1）；
# threads：torch 的執行緒數（NULL = 不動）
torch_control <- function(x) {
  if (is.null(x)) x <- list()
  if (!is.list(x) || (length(x) > 0 && is.null(names(x)))) {
    stop("control$torch must be a named list, e.g. list(chunks = 8, threads = 1)", call. = FALSE)
  }
  bad <- setdiff(names(x), c("chunks", "threads", "elgm"))
  if (length(bad) > 0) {
    stop("control$torch: unknown element ", paste(bad, collapse = ", "), " (use chunks, threads and elgm)", call. = FALSE)
  }
  is_count <- function(v) is.numeric(v) && length(v) == 1 && is.finite(v) && v >= 1 && v == round(v)
  for (nm in c("chunks", "threads")) {
    if (!is.null(x[[nm]]) && !is_count(x[[nm]])) stop("control$torch$", nm, " must be a positive integer", call. = FALSE)
  }
  # 任務 Z7：elgm = TRUE 時純 Laplace 的模式先試單一 ELGM 樣板（R/torch_elgm.R），建不起來時退回 D1
  if (!is.null(x$elgm) && !(is.logical(x$elgm) && length(x$elgm) == 1 && !is.na(x$elgm))) {
    stop("control$torch$elgm must be TRUE or FALSE", call. = FALSE)
  }
  list(chunks = if (!is.null(x$chunks)) as.integer(x$chunks), threads = if (!is.null(x$threads)) as.integer(x$threads),
    elgm = isTRUE(x$elgm))
}

# louis_dispatch() 在 laplace_engine = "torch" 時呼叫。明確指定就不退回 TMB：做不到就報錯並說明原因。
# 沒有 Laplace 層（只有求積，例如 2PL）時沒有 Laplace 引擎可選，回 NULL 照原路走，結果和 RTMB 逐位相同
# （研究組 P-T2a-9 的層 C；jaba 的 "louis" 在這裡報錯，torch 不跟）
torch_dispatch <- function(model, par, q, lap, lp, hess, start, pos, mode) {
  fail <- function(why) stop("jaba: laplace_engine = \"torch\" cannot be used here: ", why, call. = FALSE)
  if (length(model$layers$random) == 0) return(NULL)
  if (isTRUE(getOption("jaba.louis_shared"))) fail("options(jaba.louis_shared = TRUE) is not supported")
  if (!torch::torch_is_installed()) fail("libtorch is not installed (see torch::install_torch())")
  # ψ 的 Hessian 積掉 θ 之後不稠密（C1：每人一塊）：稠密的 torch 版比 TMB 的稀疏 Laplace 慢 6 倍以上，
  # N 1000 時 12 分鐘沒跑完、TMB 18 秒（工程組 TD05 第 3 條）。等 T1b 的批次區塊版
  idx <- setdiff(seq_len(nrow(hess)), pos)
  if (length(idx) >= 10 && !eng_dense_block(hess, idx, pos)) {
    fail(paste0("the Laplace layer is block-diagonal (about one block per unit); the dense torch engine is ",
      "much slower than TMB here, use laplace_engine = \"tmb\""))
  }
  torch_state$used <- TRUE
  obj <- tryCatch(torch_louis_obj(model, par, q, lap, lp, hess, start, pos, mode),
    error = function(e) fail(sub("^jaba\\.torch: ", "", conditionMessage(e))))
  # options(jaba.torch_trace = TRUE)：記下這個行程建過的每個物件的統計（ELGM 會建好幾個），給檢核用
  if (isTRUE(getOption("jaba.torch_trace"))) torch_state$stats <- c(torch_state$stats, list(obj$torch_stats))
  obj
}

# 有 Laplace 層、但沒有適應性求積的模式（純 Laplace，或固定格點）的 Laplace 層在 jaba() 建模時就交給 TMB，
# louis_dispatch() 碰不到。指定 torch 時報錯，不默默用 TMB（D1：建模時另開掛鉤，排在 T1b 之後）。
# adaptive_ml() 內部每輪的固定格點估計（skip_grid_check = TRUE）不算：那裡的 Laplace 層已經是 torch 物件。
# 沒有 Laplace 層的模式（例如 eight schools）不報錯：沒有 Laplace 引擎可選。
# weights：加權配適（weighted_ml()）用自己的 RTMB 逐單位函數，不經過 louis_dispatch()，torch 接不上，一律報錯。
# ml_one() 在最前面呼叫，任何提早 return 的分支（weights、blavaan 的兩步起點）之前就檢查（研究組 TE18 B 點：
# 以前排在 weights 之後，加權配適默默用 TMB 算完）
# 引擎：control 有給用 control，沒給用模式上記的（從 torch 的 fit$model 重新估計時沿用 torch，同 adaptive_ml()）
torch_needs_quadrature <- function(model, control, caller, weights = NULL) {
  engine <- control$laplace_engine %||% model$laplace_engine
  if (!identical(engine, "torch") || length(model$layers$random) == 0) return(invisible(TRUE))
  if (!is.null(weights)) {
    stop(caller, ": laplace_engine = \"torch\" does not support `weights` yet (weighted fits evaluate the ",
      "Laplace layer with their own RTMB functions); use laplace_engine = \"tmb\" or \"louis\"", call. = FALSE)
  }
  # blavaan 來源、有殘差共變的模式：ml_one() 走 blavaan_two_stage()（兩步起點與配適都用 TMB）。
  # 專門的分支（研究組 U3 §3.2）：D1 讓純 Laplace 的模式能用 torch 之後，下面的通用錯誤就擋不到它
  if (identical(model$source$type, "blavaan") && length(model$source$rho_tab) > 0) {
    stop(caller, ": laplace_engine = \"torch\" does not support blavaan models with residual covariances yet ",
      "(their two-stage start and fit evaluate the model with TMB); use laplace_engine = \"tmb\"", call. = FALSE)
  }
  if (is.null(model$sr_adaptive) && !isTRUE(model$skip_grid_check)) {
    # D1 / T2a-2：純 Laplace 的模式於 jaba_ml() 與 jaba_elgm() 走 torch；MCMC 尚不支援
    if (!(caller %in% c("jaba_ml", "jaba_elgm"))) {
      stop(caller, ": laplace_engine = \"torch\" on a model without adaptive quadrature() is available in ",
        "jaba_ml() and jaba_elgm() only for now (MCMC on it comes later); use laplace_engine = \"tmb\"", call. = FALSE)
    }
    if (length(model$layers$sr) > 0) {
      stop(caller, ": laplace_engine = \"torch\" does not support a fixed quadrature grid next to a Laplace layer; ",
        "use quadrature() with adaptive points, or laplace_engine = \"tmb\"", call. = FALSE)
    }
    why <- torch_laplace_why(model)
    if (!is.null(why)) {
      stop(caller, ": laplace_engine = \"torch\" cannot be used here: ", why, "; use laplace_engine = \"tmb\"",
        call. = FALSE)
    }
  }
  invisible(TRUE)
}
