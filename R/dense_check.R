# 求積的獨立檢查：在估計值上，每個單位的積分用另一種格點再算一次。
# 加點數的檢查（lumos 的 quad_check）用同一個中心、同一種格點，節點只蓋住一個峰時加 2 點也看不出來
# （theta^2 的模式：61 點差 6.4，加 2 點只變 0.0015）。
#   1 維：從很寬的格點開始找出每個單位有質量的範圍，再用 sinh 間距的梯形法（不靠解眾數，兩個峰、折角都算得到）
#   2、3 維：以眾數為中心、sinh 間距的乘積格點，蓋到約 25 個後驗 SD
#   4 維以上：從每一維的兩側重新找眾數，看有沒有第二個峰
# 這個細格點比擬合本身還貴，所以先用小格點（dense_quick()）看每個單位：只有一個峰、節點減半答案不變，就用小格點的值。
# 其他的單位才用細格點；總和差到 0.1 時全部用細格點，警告一律來自細格點

# 一塊單位在節點 u [n, S, d] 上的 log 聯合密度（有類別時加總），R 的矩陣
dense_eval <- function(ljs, par, dat, u) {
  v <- lapply(ljs, \(f) torch::with_no_grad(f(par, u, dat)))
  v <- if (length(v) > 1L) torch::torch_stack(v, dim = 3L)$logsumexp(3L) else v[[1L]]
  out <- matrix(as.numeric(v$cpu()), nrow = u$shape[1L], byrow = FALSE)
  out[!is.finite(out)] <- -Inf
  out
}
# sum_i log sum_s exp(log 聯合密度 + 權重) 對參數的梯度（節點固定）。parts：每個成分的 list(lj, u, lw)
dense_grad <- function(parts, par, dat) {
  p <- lapply(par, \(t) t$detach()$clone()$requires_grad_(TRUE))
  v <- lapply(parts, \(z) (z$lj(p, z$u, dat) + z$lw)$logsumexp(2L))
  v <- if (length(v) > 1L) torch::torch_stack(v, dim = 2L)$logsumexp(2L) else v[[1L]]
  g <- torch::autograd_grad(v$sum(), p, allow_unused = TRUE)
  unlist(lapply(seq_along(p), \(j) {
    if (is.null(g[[j]]) || inherits(g[[j]], "torch_tensor") && !g[[j]]$numel()) numeric(p[[j]]$numel()) else as.numeric(g[[j]]$reshape(-1L)$cpu())
  }))
}
dense_logsum <- function(x) {
  m <- apply(x, 1L, max)
  m + log(rowSums(exp(x - m)))
}
# 1 維，一塊單位。回傳 list(value, half, peaks)：half 是只用一半節點的值（格點自己的誤差）
dense_unit_1d <- function(ljs, par, dat, n, drop = 40, fine = 1201L, want_grad = TRUE) {
  f <- function(g) dense_eval(ljs, par, dat, tt(array(g, c(n, ncol(g), 1L))))
  g <- 10^seq(-5, 5, length.out = 400L)
  g <- matrix(c(-rev(g), 0, g), n, 801L, byrow = TRUE)
  rows <- seq_len(n)
  for (it in 1:4) {
    v <- f(g)
    top <- max.col(v, ties.method = "first")
    m <- v[cbind(rows, top)]
    S <- ncol(g)
    on <- v > m - drop
    a <- pmax(max.col(on, ties.method = "first") - 1L, 1L)
    b <- pmin(max.col(on, ties.method = "last") + 1L, S)
    lo <- g[cbind(rows, a)]
    hi <- g[cbind(rows, b)]
    ctr <- g[cbind(rows, top)]
    # 最高點附近 2 以內的半寬：sinh 間距的尺度
    near <- v > m - 2
    s <- (g[cbind(rows, pmin(max.col(near, ties.method = "last") + 1L, S))] - g[cbind(rows, pmax(max.col(near, ties.method = "first") - 1L, 1L))]) / 4
    S2 <- if (it == 4L) fine else 401L
    t1 <- asinh((lo - ctr) / s)
    t2 <- asinh((hi - ctr) / s)
    h <- (t2 - t1) / (S2 - 1L)
    tm <- t1 + outer(h, seq_len(S2) - 1L)
    g <- ctr + s * sinh(tm)
  }
  v <- f(g)
  lw <- v + log(s * cosh(tm)) + log(h)
  half <- dense_logsum(lw[, seq(1L, S2, by = 2L), drop = FALSE]) + log(2)
  # 第二個峰：比最高點低不到 7，中間的谷比它低 0.1 以上
  peaks <- vapply(rows, \(i) {
    y <- v[i, ]
    d <- diff(y)
    k <- which(c(TRUE, d > 0) & c(d <= 0, TRUE) & y > max(y) - 7)
    if (length(k) < 2L) return(1L)
    p <- which.max(y)
    sum(vapply(k, \(j) j == p || min(y[min(j, p):max(j, p)]) < y[j] - 0.1, logical(1)))
  }, integer(1))
  # 梯度用一半的節點
  k <- seq(1L, S2, by = 2L)
  u <- tt(array(g[, k], c(n, length(k), 1L)))
  l2 <- tt((log(s * cosh(tm)) + log(2 * h))[, k, drop = FALSE])
  grad <- if (want_grad) tryCatch(dense_grad(lapply(ljs, \(f) list(lj = f, u = u, lw = l2)), par, dat), error = \(e) NULL)
  list(value = dense_logsum(lw), half = half, peaks = peaks, grad = grad)
}
# 2、3 維
dense_unit_nd <- function(ljs, par, dat, n, d, q, want_grad = TRUE) {
  solve_mode <- getFromNamespace("um_solve", "lumos")
  tm <- seq(-4, 4, length.out = q)
  one <- sinh(tm)
  lw1 <- log(cosh(tm)) + log(tm[2L] - tm[1L])
  z <- as.matrix(expand.grid(rep(list(one), d)))
  lw <- rowSums(as.matrix(expand.grid(rep(list(lw1), d))))
  odd <- rowSums(as.matrix(expand.grid(rep(list(seq_len(q) %% 2L), d)))) == d
  zt <- tt(z)
  nodes <- list()
  vals <- lapply(seq_along(ljs), function(j) {
    lj <- ljs[[j]]
    e <- solve_mode(lj, par, torch::torch_zeros(c(n, d), dtype = dt64()), dat, k = 0L)
    u <- e$u_hat$unsqueeze(2L) + torch::torch_einsum("sj,nkj->nsk", list(zt, e$A))
    logdet <- as.numeric(e$logdet$cpu())
    if (want_grad) {
      nodes[[j]] <<- list(lj = lj, u = u[, tl(which(odd)), , drop = FALSE],
        lw = tt(outer(logdet, lw[odd] + d * log(2), `+`)))
    }
    dense_eval(list(lj), par, dat, u) + rep(lw, each = n) + logdet
  })
  grad <- if (want_grad) tryCatch(dense_grad(nodes, par, dat), error = \(e) NULL)
  both <- function(pick, add) {
    parts <- vapply(vals, \(v) dense_logsum(v[, pick, drop = FALSE]) + add, numeric(n))
    dense_logsum(matrix(parts, n))
  }
  list(value = both(rep(TRUE, length(lw)), 0), half = both(odd, d * log(2)), peaks = rep(NA_integer_, n), grad = grad)
}

# 小格點：以眾數為中心、曲率的 SD 為尺度，sinh 間距的梯形法。回傳 list(value, ok)，眾數找不到時是 NULL。
# 只要格點上除了眾數還有任何一點比每一軸的鄰點高（不管多低），就當成可能有第二個峰
dense_quick <- function(ljs, par, dat, n, d, bends = FALSE) {
  reach <- c(7, 3.2, 3.2)[d]
  q <- c(101L, 25L, 17L)[d]
  # 節點減半的差：平滑的函數，全部節點的誤差大約是它的平方；折角只小 4 倍
  tol <- if (bends) 1e-5 else c(1e-5, 1e-3, 0.03)[d]
  solve_mode <- getFromNamespace("um_solve", "lumos")
  tm <- seq(-reach, reach, length.out = q)
  z <- tt(as.matrix(expand.grid(rep(list(sinh(tm)), d))))
  lw <- rowSums(as.matrix(expand.grid(rep(list(log(cosh(tm)) + log(tm[2L] - tm[1L])), d))))
  at <- as.matrix(expand.grid(rep(list(seq_len(q)), d)))
  odd <- rowSums(at %% 2L) == d
  mid <- (q^d + 1L) / 2L
  ok <- rep(TRUE, n)
  parts <- tryCatch(lapply(ljs, function(lj) {
    e <- solve_mode(lj, par, torch::torch_zeros(c(n, d), dtype = dt64()), dat, k = 0L)
    v <- dense_eval(list(lj), par, dat, e$u_hat$unsqueeze(2L) + torch::torch_einsum("sj,nkj->nsk", list(z, e$A)))
    top <- v > -Inf
    top[, mid] <- FALSE
    for (j in seq_len(d)) for (by in c(-1L, 1L)) {
      inside <- which(at[, j] + by >= 1L & at[, j] + by <= q)
      top[, inside] <- top[, inside] & v[, inside] >= v[, inside + by * q^(j - 1L)]
    }
    ok <<- ok & rowSums(top) == 0L
    v + rep(lw, each = n) + as.numeric(e$logdet$cpu())
  }), error = \(e) NULL)
  if (is.null(parts)) return(NULL)
  both <- function(pick, add) dense_logsum(matrix(vapply(parts, \(v) dense_logsum(v[, pick, drop = FALSE]) + add, numeric(n)), n))
  value <- both(rep(TRUE, length(lw)), 0)
  gap <- abs(value - both(odd, d * log(2)))
  list(value = value, ok = ok & is.finite(gap) & gap < tol)
}

# 擬合的對數概似，不含先驗（同 logLik()）。沒有時是 NULL
dense_loglik <- function(fit) {
  ll <- fit$loglik %||% if (!isTRUE(fit$spec$module$bayes) && !is.null(fit$value)) -as.numeric(fit$value)
  if (length(ll) == 1L && is.finite(ll)) as.numeric(ll)
}

# fit：lumos_fit。估計值、資料與模式都從 fit 拿。cells：最多算多少個（單位 x 節點 x 列），超過時等距抽單位
jaba_dense_check <- function(fit, method = "map", warn = TRUE, caller = "jaba_fit", cells = 2e8) {
  sp <- fit$spec
  md <- sp$module
  d <- as.integer(sp$d)
  if (d < 1L || identical(sp$psi_method, "cvi") || is.null(md$lj)) return(fit)
  latent <- unique(unlist(md$graph_plan$buckets[c("quadrature", "laplace")]))
  latent <- setdiff(latent, c(md$psi, md$graph_plan$elim_tree$folded_spec))
  latent <- if (length(latent)) paste(sprintf("`%s`", latent), collapse = ", ") else "the latent variable"
  ljs <- if (is.function(md$lj)) list(md$lj) else md$lj
  par <- lapply(fit$par, \(t) t$detach())
  n_all <- fit$data[[1L]]$shape[1L]
  if (d >= 4L) return(jaba_mode_check(fit, latent, warn, caller))
  S <- if (d == 1L) 3203 else if (d == 2L) 61^2 else 27^3
  width <- max(vapply(fit$data, \(t) t$numel() / n_all, numeric(1)))
  m <- max(min(n_all, ceiling(cells / (S * width * length(ljs)))), min(n_all, 20L))
  idx <- unique(round(seq(1, n_all, length.out = m)))
  pick <- function(idx) if (length(idx) == n_all) fit$data else lapply(fit$data, \(t) t$index_select(1L, tl(idx)))
  # 適應式求積的值與梯度（目標是 -log 概似）：psi 當成已知的參數，不加先驗
  again <- function(dat) {
    m2 <- md
    m2$psi <- character()
    m2["prior"] <- m2["lower"] <- m2["upper"] <- m2["psi_nz_pattern"] <- m2["psi_chol_pattern"] <- list(NULL)
    m2$par <- par
    m2$data <- dat
    s2 <- lumos_setup(m2, points = if (method == "laplace") 1L else sp$points, nodes = "grid")
    # maxit = 0 的擬合只用來建引擎；它的 value 可能已經走了一步，所以在估計值上重算
    tryCatch(suppressWarnings(lumos_fit(s2, data = dat, maxit = 0L, threads = 1L))$engine$eval(par), error = \(e) NULL)
  }
  dat <- pick(idx)
  fast <- again(dat)
  V <- if (!length(md$psi)) fit$vcov
  if (!is.null(V) && nrow(V) != length(fast$g)) V <- NULL
  n <- length(idx)
  blocks <- function(rows, nodes) split(rows, ceiling(seq_along(rows) / max(1L, floor(9e6 / (nodes * width)))))
  take <- function(r) if (length(r) == n) dat else lapply(dat, \(t) t$index_select(1L, tl(r)))
  fine <- function(rows, want_grad) {
    out <- lapply(blocks(rows, S), function(r) {
      if (d == 1L) dense_unit_1d(ljs, par, take(r), length(r), want_grad = want_grad) else
        dense_unit_nd(ljs, par, take(r), length(r), d, if (d == 2L) 61L else 27L, want_grad = want_grad)
    })
    c(lapply(stats::setNames(nm = c("value", "half", "peaks")), \(k) unlist(lapply(out, `[[`, k), use.names = FALSE)),
      list(grad = if (want_grad) Reduce(`+`, lapply(out, `[[`, "grad"))))
  }
  # 小格點看不準的單位才用細格點。太多單位看不準時是 NULL
  quick <- function() {
    out <- lapply(blocks(seq_len(n), c(101, 25^2, 17^3)[d]), \(r) dense_quick(ljs, par, take(r), length(r), d, bends = length(md$bends) > 0L))
    if (any(vapply(out, is.null, logical(1)))) return(NULL)
    v <- unlist(lapply(out, `[[`, "value"), use.names = FALSE)
    bad <- which(!unlist(lapply(out, `[[`, "ok"), use.names = FALSE))
    if (length(bad) > n / 2) return(NULL)
    z <- list(value = v, half = v, peaks = rep(if (d == 1L) 1L else NA_integer_, n))
    if (length(bad)) {
      r <- fine(bad, FALSE)
      for (k in names(z)) z[[k]][bad] <- r[[k]]
    }
    z
  }
  res <- if (!is.null(fast)) tryCatch({
    z <- quick()
    if (is.null(z) || !isTRUE(abs(-fast$f - sum(z$value)) * n_all / n <= 0.1)) fine(seq_len(n), !is.null(V)) else z
  }, error = \(e) NULL)
  if (is.null(res)) {
    fit$records$dense_check <- list(done = FALSE)
    return(fit)
  }
  scale <- n_all / n
  fast_ll <- -fast$f
  diff <- (fast_ll - sum(res$value)) * scale
  own <- abs(sum(res$value) - sum(res$half)) * scale
  two <- sum(res$peaks > 1L)
  # 換成細格點，估計值大約會移動多少個 SE（一步牛頓法）
  move <- NA_real_
  if (!is.null(V) && length(res$grad) == nrow(V) && all(is.finite(res$grad))) {
    se <- sqrt(pmax(diag(V), 0))
    step <- as.numeric(V %*% (res$grad + fast$g)) * scale
    move <- if (any(se > 0)) max(abs(step[se > 0]) / se[se > 0]) else 0
  }
  # 印出來的是整個擬合的對數概似（同 logLik()）：這裡的積分不含能力固定的人的作答，也不含 psi 層的那一項
  ll <- dense_loglik(fit) %||% (fast_ll * scale)
  rec <- list(done = TRUE, units = length(idx), value = ll, dense = ll - diff, difference = diff, shift_se = move,
    grid_error = own, two_peaks = two, warned = FALSE)
  # 樣本大時，總和差 0.3 可能只是每人 0.0003，估計值不受影響：要看移動幾個 SE 和每個單位差多少
  wrong <- abs(diff) > max(0.1, 2 * own) && (isTRUE(move > 0.1) || abs(diff) > min(1, 0.001 * n_all))
  if (method == "laplace") wrong <- wrong && isTRUE(two > 0)
  if (wrong) {
    rec$warned <- TRUE
    part <- if (scale > 1) sprintf(" (from %d of %d units)", length(idx), n_all) else ""
    why <- if (isTRUE(two > 0)) sprintf("The posterior of %s has two peaks for %d of %d units. ", latent, two, length(idx)) else ""
    bend <- if (length(md$bends)) md$bends[[1L]]
    if (!is.null(bend)) why <- paste0(why, sprintf("The function `%s` has a bend. ", bend$call))
    # 有 fix() 的變數不能標記，點數寫在 jaba_fit() 的引數裡
    how <- function(k) if ("quadrature" %in% md$held_how) sprintf("`points = %d` in %s()", k, caller) else sprintf("`|> quadrature(points = %d)`", k)
    what <- if (method == "laplace") sprintf("Use method = \"map\" or \"mml\" with %s", how(61L)) else {
      sprintf("Refit with more points (%s) until this warning is gone, or use jaba::cond_ecm()", how(as.integer(if (d == 1L) 2L * sp$points + 1L else sp$points + 6L)))
    }
    if (warn) {
      warning(sprintf(paste0("%s: the integral over %s is wrong at the estimates. The log-likelihood is %.2f with %s and %.2f on a fine grid%s. ",
        "%sThe estimates and standard errors rest on this integral. %s"), caller, latent, rec$value,
        if (method == "laplace") "the Laplace approximation" else sprintf("%d adaptive points", as.integer(sp$points)), rec$dense, part, why, what), call. = FALSE)
    }
  }
  fit$records$dense_check <- rec
  fit
}

# 外層參數在 max()、abs() 裡：最佳化可能卡在折角上（其他參數還沒到最佳的位置），或者最佳點就在折角上。
# 兩種情形梯度都不是 0，在折角上的曲率也不是 SE
# 折角上自動微分給的梯度可能是 0（abs() 在 0）：每個參數往兩邊各走一小步，看目標是不是直線地變、有沒有變小
# 目標與梯度：eval(par, grad)。CVI 的擬合裡引擎算的是 Laplace 的目標，在 CVI 的估計值上梯度不是 0。
# 這裡把 q（平均數、精度、抽樣點）固定在擬合的結果：對外層參數的梯度和 CVI 的目標相同（包絡定理），而且值不會比它小，
# 所以往某個方向變小就是真的變小
bend_objective <- function(fit) {
  if (!identical(fit$spec$psi_method, "cvi")) return(fit$engine$eval)
  cv <- fit$records$cvi
  cp <- cv$pattern
  fn <- \(f) getFromNamespace(f, "lumos")
  Z <- fn("cvi_antithetic_Z")(length(cv$mu_perm), cv$S, seed = cv$seed)
  X <- (cv$mu_perm + fn("cvi_tri_fwd")(as.integer(cp$col_ptr), as.integer(cp$li - 1L), cv$L_val, Z))[cp$inv_perm, , drop = FALSE]
  function(par, grad = TRUE) {
    p <- tt(lumos_pack(par[setdiff(names(par), fit$spec$psi)]))
    r <- lapply(seq_len(ncol(X)), \(s) fit$engine$um_fn("fg_both", p, tt(X[, s])))
    list(f = mean(vapply(r, \(z) as.numeric(z[[1L]]), 0)), g = Reduce(`+`, lapply(r, \(z) as.numeric(z[[2L]]))) / length(r))
  }
}
bend_at_estimate <- function(fit, V, k, eval = fit$engine$eval) {
  md <- fit$spec$module
  th <- if (identical(fit$spec$psi_method, "cvi")) setdiff(names(fit$par), fit$spec$psi) else names(fit$par)
  x <- lumos_pack(fit$par[th])
  if (length(x) != k) return(FALSE)
  skip <- fit$records$fixed_mask %||% rep(FALSE, k)
  h <- if (!is.null(V) && nrow(V) == k) 0.01 * sqrt(pmax(diag(V), 0)) else rep(0.01, k)
  f <- function(y) tryCatch(eval(lumos_unpack(y, fit$par[th]), grad = FALSE)$f, error = \(e) NA_real_)
  f0 <- f(x)
  on_bend <- FALSE
  for (j in which(!skip & h > 0)) {
    if (length(md$lower) == k && (x[j] - h[j] <= md$lower[j] || x[j] + h[j] >= md$upper[j])) next
    d <- vapply(c(-1, 1, -0.5, 0.5), \(s) f(replace(x, j, x[j] + s * h[j])) - f0, numeric(1))
    if (anyNA(d)) next
    eps <- 1e-7 * max(1, abs(f0))
    if (min(d) < -eps) return("better")
    # 平滑的函數步長減半時差剩 1/4，折角剩 1/2
    if (d[1L] + d[2L] > 10 * eps && (d[1L] + d[2L]) / (d[3L] + d[4L]) < 3) on_bend <- TRUE
  }
  on_bend
}
jaba_bend_check <- function(fit, warn = TRUE, caller = "jaba_fit") {
  b <- fit$spec$module$bends_outer
  if (!length(b)) return(fit)
  eval <- tryCatch(bend_objective(fit), error = \(e) NULL)
  g <- tryCatch(eval(fit$par)$g, error = \(e) NULL)
  if (is.null(g)) return(fit)
  V <- fit$vcov
  # CVI：共變異數也含共用層
  if (identical(fit$spec$psi_method, "cvi") && !is.null(V)) V <- V[seq_along(g), seq_along(g), drop = FALSE]
  move <- if (!is.null(V) && nrow(V) == length(g)) {
    v <- diag(V)
    if (any(v > 0)) max(abs(g[v > 0]) * sqrt(v[v > 0])) else 0
  } else max(abs(g))
  hit <- !is.finite(move) || move > 0.01
  side <- if (length(g) <= 100L) bend_at_estimate(fit, V, length(g), eval) else FALSE
  # 還有更好的方向：沒有收斂
  better <- identical(side, "better")
  hit <- hit || !identical(side, FALSE)
  if (better) fit$convergence <- 1L
  fit$records$bend_check <- list(gradient_se = move, warned = hit)
  if (hit && warn) {
    warning(sprintf(paste0("%s: the optimizer stopped at a bend of `%s`. %s, and ",
      "the standard errors are not valid there. Write a smooth function, for example log(1 + exp(5 * x)) / 5 for max(x, 0), or use jaba::cond_gibbs()"),
      caller, b[1L], if (better) "The estimates are not at the maximum: the objective still gets better in one direction (try other `inits`)" else
        "The estimates may not be the best ones"), call. = FALSE)
  }
  fit
}

# 4 維以上：lumos 的多起點檢查，最多 200 個單位
jaba_mode_check <- function(fit, latent, warn, caller) {
  md <- fit$spec$module
  if (!is.function(md$lj)) return(fit)
  n_all <- fit$data[[1L]]$shape[1L]
  idx <- unique(round(seq(1, n_all, length.out = min(n_all, 200L))))
  ctx <- new.env(parent = emptyenv())
  ctx$lj <- md$lj
  ctx$spec <- list(d = fit$spec$d, embedding = "solved")
  ctx$fit <- fit
  ctx$data <- lapply(fit$data, \(t) t$index_select(1L, tl(idx)))
  ctx$n_unit <- length(idx)
  ctx$records <- list()
  r <- tryCatch({
    lumos_callback_mode_check()$hooks$on_fit_end(ctx)
    ctx$records$mode_check
  }, error = \(e) NULL)
  if (is.null(r)) {
    fit$records$dense_check <- list(done = FALSE)
    return(fit)
  }
  hit <- r$n_flag > 0L && r$max_ratio > 0.01
  fit$records$dense_check <- list(done = TRUE, units = length(idx), two_peaks = r$n_flag, max_ratio = r$max_ratio, warned = hit)
  if (hit && warn) {
    warning(sprintf(paste0("%s: the posterior of %s has more than one peak for %d of %d units, and the nodes are placed around one of them. ",
      "The log-likelihood, the estimates and the standard errors can be wrong. Compare them with jaba::cond_gibbs()"),
      caller, latent, r$n_flag, length(idx)), call. = FALSE)
  }
  fit
}
