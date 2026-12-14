# 外層最佳化（2026-12-13，perf/outer-optimizer）
#
# 問題：Huang & Cai (2023) 條件 1 的 GRM 交叉模型（44 個外層參數），每次 fn + gr 約 0.3 秒，梯度和中央差分一致，
# 但 nlminb 要 199 次迭代（41 秒）。Hessian 條件數約 1.5e3，不算差：慢在 PORT 擬牛頓從單位矩陣起步，要很多步
# 才把 44 維的曲率學起來。
# 做法：起點用一次前向差分 Hessian（d 次梯度）當 BFGS 的初始矩陣，之後用 BFGS 更新和 Armijo 回溯。
# 同一份資料：7.7 秒（7 次 fn、51 次 gr），目標值比 nlminb 低 4.5e-7。
# 有界：步長截到界內 95%；估計值貼在界上時交回 nlminb（它會處理作用中的界）。失敗時也交回 nlminb。

# 前向差分 Hessian（對解析梯度差分），對稱化
outer_fd_hessian <- function(gr, p, g0, lower = -Inf, upper = Inf) {
  d <- length(p)
  H <- matrix(0, d, d)
  for (j in seq_len(d)) {
    h <- 1e-4 * max(1, abs(p[j]))
    if (p[j] + h > upper[j]) h <- -h
    e <- numeric(d)
    e[j] <- h
    H[, j] <- (as.numeric(gr(p + e)) - g0) / h
  }
  (H + t(H)) / 2
}

# 把對稱矩陣修成正定：特徵值取絕對值並設下限
outer_make_pd <- function(H) {
  e <- eigen(H, symmetric = TRUE)
  v <- abs(e$values)
  v <- pmax(v, 1e-6 * max(1, max(v)))
  e$vectors %*% (t(e$vectors) / v) # 直接回傳 H 的反矩陣
}

#' @noRd
outer_qn <- function(par, fn, gr, lower = -Inf, upper = Inf, maxit = 200L, rel_tol = 1e-12, gtol = 1e-8, B0 = NULL) {
  d <- length(par)
  lower <- rep_len(lower, d)
  upper <- rep_len(upper, d)
  n_f <- 0L
  n_g <- 0L
  f_ <- function(p) {
    n_f <<- n_f + 1L
    v <- tryCatch(as.numeric(fn(p)), error = function(e) NaN)
    if (length(v) != 1L) NaN else v
  }
  g_ <- function(p) {
    n_g <<- n_g + 1L
    as.numeric(gr(p))
  }
  out <- function(p, f, it, conv, msg) {
    list(par = p, objective = f, convergence = conv, iterations = it,
      evaluations = c("function" = n_f, gradient = n_g), message = msg, optimizer = "qn", B_inv = B)
  }
  B <- NULL
  p <- pmin(pmax(as.numeric(par), lower), upper)
  f <- f_(p)
  if (!is.finite(f)) return(out(p, f, 0L, 1L, "non-finite objective at start"))
  g <- g_(p)
  if (any(!is.finite(g))) return(out(p, f, 0L, 1L, "non-finite gradient at start"))
  # 起點的逆 Hessian：有上一輪（同一個問題、中心更新後）留下的 BFGS 矩陣就沿用，省掉 d 次梯度（TE86）
  B <- if (is.matrix(B0) && all(dim(B0) == d) && all(is.finite(B0))) B0 else outer_make_pd(outer_fd_hessian(g_, p, g, lower, upper))
  small_df <- 0L
  restarted <- FALSE
  for (it in seq_len(maxit)) {
    if (max(abs(g) * pmax(1, abs(p))) <= gtol * max(1, abs(f))) {
      return(out(p, f, it - 1L, 0L, "gradient convergence"))
    }
    s_dir <- -as.numeric(B %*% g)
    if (sum(s_dir * g) >= 0) {
      B <- outer_make_pd(outer_fd_hessian(g_, p, g, lower, upper))
      s_dir <- -as.numeric(B %*% g)
    }
    # 截到界內
    a_max <- 1
    up <- s_dir > 0 & is.finite(upper)
    dn <- s_dir < 0 & is.finite(lower)
    if (any(up)) a_max <- min(a_max, min((upper[up] - p[up]) / s_dir[up]))
    if (any(dn)) a_max <- min(a_max, min((lower[dn] - p[dn]) / s_dir[dn]))
    # 整步會出界時先縮到界內 95%；已經貼在界上（可走的步長幾乎是 0）才交回 nlminb
    if (a_max < 1e-8) {
      return(out(p, f, it - 1L, 2L, "bound is active"))
    }
    a <- min(1, 0.95 * a_max)
    ok <- FALSE
    slope <- sum(g * s_dir)
    for (ls in 1:30) {
      pn <- p + a * s_dir
      fnw <- f_(pn)
      if (is.finite(fnw) && fnw <= f + 1e-4 * a * slope) {
        ok <- TRUE
        break
      }
      a <- a / 2
    }
    if (!ok) {
      if (restarted) return(out(p, f, it - 1L, 0L, "line search cannot improve (converged to noise level)"))
      B <- outer_make_pd(outer_fd_hessian(g_, p, g, lower, upper))
      restarted <- TRUE
      next
    }
    restarted <- FALSE
    gn <- g_(pn)
    if (any(!is.finite(gn))) return(out(p, f, it, 1L, "non-finite gradient"))
    s <- pn - p
    y <- gn - g
    sy <- sum(s * y)
    if (sy > 1e-12 * sqrt(sum(s^2) * sum(y^2))) {
      Bs <- as.numeric(B %*% y)
      B <- B + ((sy + sum(y * Bs)) / sy^2) * (s %o% s) - (Bs %o% s + s %o% Bs) / sy
    }
    df <- f - fnw
    p <- pn
    f <- fnw
    g <- gn
    small_df <- if (df <= rel_tol * max(1, abs(f))) small_df + 1L else 0L
    if (small_df >= 2L) return(out(p, f, it, 0L, "relative function convergence"))
  }
  out(p, f, maxit, 1L, "iteration limit reached")
}

# jaba_fit 用的外層最佳化入口。control$optimizer（或 options(jaba.torch.optimizer)）：
#   "auto"（預設）：2 ≤ d ≤ 200 用 qn，否則 nlminb；qn 沒有收斂或碰界時，從 qn 的點交給 nlminb
#   "qn"、"nlminb"：強制指定
# 回傳和 nlminb 同樣的欄位，另加 optimizer（實際用了哪一個）。
#' @noRd
outer_optimize <- function(par, fn, gr, lower, upper, control = list()) {
  choice <- control$optimizer %||% getOption("jaba.torch.optimizer", "auto")
  control$optimizer <- NULL
  choice <- match.arg(choice, c("auto", "qn", "nlminb"))
  d <- length(par)
  use_qn <- switch(choice, qn = TRUE, nlminb = FALSE, auto = d >= 2L && d <= 200L)
  run_nlminb <- function(p0, tag = "nlminb") {
    o <- stats::nlminb(p0, fn, gr, lower = lower, upper = upper, control = control)
    o$optimizer <- tag
    o
  }
  if (!use_qn) return(run_nlminb(par))
  B0 <- control$B0
  control$B0 <- NULL
  o <- outer_qn(par, fn, gr, lower = lower, upper = upper,
    maxit = control$iter.max %||% 200L, B0 = B0)
  if (o$convergence == 0L) return(o)
  o2 <- run_nlminb(o$par, tag = paste0("qn+nlminb (", o$message, ")"))
  o2$evaluations <- o2$evaluations + o$evaluations
  o2
}
