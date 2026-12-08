# proto_fast.R：純 torch GVAQ 加速版（2026-12-09，通用策略，不依賴 MGRM 解析二階導數）
# 原理：單輪箭頭 Newton 有 91% 時間花在 n_psi 次反傳（組 A、C）。
# 改用聯合 (psi, Phi) 的 L-BFGS-B（每次只需 1 次 fwd+grad，~20–30 ms），收斂到 pgtol = 1e-6 後，
# 只需算 1 次完整箭頭形 Hessian 即可求 Schur 補數 SE（若 maxgrad 仍 >= tol，才補做最多 5 步箭頭 Newton 收尾）。
source("../gvaq_torch/proto.R")

# ---- 收尾箭頭形 Newton（若未達 tol）＋ Schur 補數 SE ----
arrow_polish_and_se <- function(va, psi, Phi, rule, t0, tol = 1e-6, polish_iter = 5L) {
  iter_polish <- 0L
  for (p in seq_len(polish_iter + 1L)) {
    d <- arrow_derivs(va, psi, Phi, hessian = TRUE)
    gmax <- max(abs(c(d$g_psi, d$g_Phi)))
    if (gmax < tol || p > polish_iter) break
    lam <- 0
    repeat {
      st <- arrow_solve(d, lam)
      if (!is.null(st) && sum(st$psi * d$g_psi) + sum(st$Phi * d$g_Phi) > 0) break
      lam <- max(2 * lam, 1e-3)
      if (lam > 1e12) break
    }
    if (is.null(st) || lam > 1e12) break
    t_step <- 1
    repeat {
      f_new <- arrow_derivs(va, psi - t_step * st$psi, Phi - t_step * st$Phi, hessian = FALSE)$f
      if (isTRUE(f_new <= d$f) || t_step < 1e-8) break
      t_step <- t_step / 2
    }
    psi <- psi - t_step * st$psi
    Phi <- Phi - t_step * st$Phi
    iter_polish <- iter_polish + 1L
  }
  st0 <- arrow_solve(d, 0)
  if (is.null(st0)) {
    return(list(rule = rule, a = exp(psi[1:va$J]), se_a = rep(NA_real_, va$J), objective = -d$f, maxgrad = gmax,
                iter = iter_polish, polish_iter = iter_polish, min_eig = NA_real_, max_eig = NA_real_,
                seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")), psi = psi,
                x_hat = list(psi = psi, Phi = Phi)))
  }
  P <- st0$schur
  ev <- eigen((P + t(P)) / 2, symmetric = TRUE, only.values = TRUE)$values
  V <- if (min(ev) > 1e-8 * max(ev)) solve(P) else matrix(NA_real_, va$n_psi, va$n_psi)
  a <- exp(psi[1:va$J])
  list(rule = rule, a = a, se_a = a * sqrt(diag(V)[1:va$J]), objective = -d$f, maxgrad = gmax,
       iter = iter_polish, polish_iter = iter_polish, min_eig = min(ev), max_eig = max(ev),
       seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")), psi = psi,
       x_hat = list(psi = psi, Phi = Phi))
}

# ---- 聯合 L-BFGS-B + 單次箭頭 Hessian Schur SE（未達 tol 才補箭頭 Newton）----
fit_torch_va_lbfgs <- function(dat, rule = "gvaq", x0 = start_x(dat), tol = 1e-6, maxit = 600L, lmm = 20L) {
  va <- make_torch_va(dat, rule)
  n_psi <- va$n_psi
  n_phi <- va$n_phi
  N <- va$N
  t0 <- Sys.time()

  cache_x <- NULL
  cache_val <- NULL
  eval_fg <- function(x) {
    if (!is.null(cache_x) && identical(x, cache_x)) return(cache_val)
    psi <- x[1:n_psi]
    Phi <- t(matrix(x[-(1:n_psi)], n_phi, N))
    d <- arrow_derivs(va, psi, Phi, hessian = FALSE)
    g <- c(d$g_psi, as.vector(t(d$g_Phi)))
    if (!is.finite(d$f) || any(!is.finite(g))) {
      return(list(f = 1e30, g = rep(0, length(x))))
    }
    cache_x <<- x
    cache_val <<- list(f = d$f, g = g)
    cache_val
  }
  fn <- function(x) eval_fg(x)$f
  gr <- function(x) eval_fg(x)$g

  opt <- stats::optim(x0, fn, gr, method = "L-BFGS-B",
                      control = list(maxit = maxit, factr = 10, pgtol = tol, lmm = lmm))
  t_opt <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  psi <- opt$par[1:n_psi]
  Phi <- t(matrix(opt$par[-(1:n_psi)], n_phi, N))
  out <- arrow_polish_and_se(va, psi, Phi, rule, t0, tol = tol)
  out$opt_sec <- t_opt
  out$opt_counts <- opt$counts
  out
}
