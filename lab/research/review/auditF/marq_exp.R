# 審查 F 題 2：阻尼尺度 max vs 逐元素（Marquardt）vs max 但 tau 從絕對 1e-8 起（max_abs）
# 內層迴圈照抄 lab/jaba_torch/jt_louis.R（t1final 版）的 newton_dir() 與 inner_newton() 的控制流程，
# 只把 grad_psi / hess_total 換成一般的 R 函數；不依賴 torch，不碰工程組檔案。
suppressPackageStartupMessages(library(tidyverse))

newton_dir <- function(hh, g, tau = 0, ridge = "diag") {
  k <- length(g)
  scale <- switch(ridge,
    max = max(abs(diag(hh)), 1),
    diag = pmax(abs(diag(hh)), 1),
    max_abs = 1
  )
  n_att <- if (ridge == "max_abs") 40 else 12
  for (attempt in seq_len(n_att)) {
    h_try <- if (tau > 0) hh + diag(tau * scale, k) else hh
    r <- tryCatch(chol(h_try), error = function(e) NULL)
    if (!is.null(r)) {
      step <- backsolve(r, forwardsolve(t(r), g))
      if (all(is.finite(step)) && sum(step * g) > 0) return(list(step = step, tau = tau))
    }
    tau <- if (tau == 0) 1e-8 else tau * 10
  }
  NULL
}

inner_newton <- function(prob, psi, ridge, inner_tol = 1e-8) {
  cnt <- c(steps = 0, n_grad = 1, n_hess = 1)
  gj <- prob$gj(psi)
  hh <- prob$hess(psi)
  fresh <- TRUE
  tau <- 0
  g_prev <- Inf
  n_stall <- 0L
  done <- function(ok, why) list(ok = ok, why = why, j = gj$j, gmax = max(abs(gj$g)), cnt = cnt)
  for (it in seq_len(200)) {
    g_max <- max(abs(gj$g))
    if (g_max < inner_tol) return(done(TRUE, "tol"))
    if (!fresh && g_max > 0.1 * g_prev) {
      hh <- prob$hess(psi)
      cnt["n_hess"] <- cnt["n_hess"] + 1
      fresh <- TRUE
    }
    ns <- newton_dir(hh, gj$g, tau, ridge)
    if (is.null(ns)) return(done(FALSE, "no_descent"))
    dec <- sum(ns$step * gj$g)
    stalled <- fresh && ns$tau == 0 && dec / 2 < 64 * .Machine$double.eps * max(1, abs(gj$j)) &&
      g_max > 0.5 * g_prev
    n_stall <- if (stalled) n_stall + 1L else 0L
    if (n_stall >= 2L) return(done(TRUE, "stall"))
    a <- 1
    acc <- NULL
    for (h in seq_len(30)) {
      psi_new <- psi - a * ns$step
      gj_new <- prob$gj(psi_new)
      cnt["n_grad"] <- cnt["n_grad"] + 1
      if (is.finite(gj_new$j) && all(is.finite(gj_new$g)) && gj_new$j <= gj$j + 1e-10 * abs(gj$j)) {
        acc <- gj_new
        break
      }
      a <- a / 2
    }
    cnt["steps"] <- cnt["steps"] + 1
    if (is.null(acc)) {
      if (!fresh) {
        hh <- prob$hess(psi)
        cnt["n_hess"] <- cnt["n_hess"] + 1
        fresh <- TRUE
        next
      }
      tau <- if (ns$tau == 0) 1e-4 else ns$tau * 100
      if (tau > 1e8) return(done(FALSE, "ls_fail"))
      next
    }
    tau <- if (ns$tau > 0) ns$tau / 100 else 0
    if (tau < 1e-8) tau <- 0
    g_prev <- g_max
    psi <- psi_new
    gj <- acc
    fresh <- FALSE
  }
  done(FALSE, "max_iter")
}

# 非凸的 J：Cauchy 迴歸 + 常態先驗。r = y - X psi，J = sum log(1 + r^2) + 1/2 sum prec_i psi_i^2
# 遠離眾數時 Hessian 不正定（|r| > 1 的觀測曲率為負），和 Louis Hessian 遠端不正定的情況同型。
make_cauchy <- function(x, y, prec) {
  list(
    gj = function(psi) {
      r <- as.vector(y - x %*% psi)
      list(j = sum(log1p(r^2)) + 0.5 * sum(prec * psi^2),
        g = as.vector(-crossprod(x, 2 * r / (1 + r^2))) + prec * psi)
    },
    hess = function(psi) {
      r <- as.vector(y - x %*% psi)
      w <- 2 * (1 - r^2) / (1 + r^2)^2
      crossprod(x, w * x) + diag(prec, length(psi))
    }
  )
}

# 四種情境，每種 100 組隨機資料 × 起點
# A 邊界：前 2 個座標先驗精度 1e16（SD 在下界），其他 1；X 一般
# B 病態但沒有邊界（相關）：X 欄位高度相關（共同因子），精度全 1，對角差不多大
# C 病態但沒有邊界（尺度）：X 欄位尺度 10^U(0,3)，精度全 1
# D 反例候選：C 再乘一個隨機正交旋轉（病態來自非對角，對角混在一起）+ 一個尺度很小、非線性很強的方向
gen <- function(scn, seed, k = 8, n = 60) {
  set.seed(seed)
  x <- matrix(rnorm(n * k), n, k)
  prec <- rep(1, k)
  if (scn == "A") prec[1:2] <- 1e16
  if (scn == "B") x <- matrix(rnorm(n), n, k) * 3 + x * 0.01
  if (scn == "C") x <- sweep(x, 2, 10^runif(k, 0, 3), `*`)
  if (scn == "D") {
    x <- sweep(x, 2, 10^runif(k, 0, 3), `*`)
    q <- qr.Q(qr(matrix(rnorm(k * k), k, k)))
    x <- x %*% q
  }
  psi_true <- rnorm(k) / sqrt(colSums(x^2) / n)
  if (scn == "A") psi_true[1:2] <- 0
  y <- as.vector(x %*% psi_true) + rt(n, df = 1)
  psi0 <- psi_true + rnorm(k) * 5 / sqrt(pmax(colSums(x^2) / n, 1e-12))
  if (scn == "A") psi0[1:2] <- rnorm(2) * 1e-3
  list(prob = make_cauchy(x, y, prec), psi0 = psi0)
}

grid <- expand_grid(scn = c("A", "B", "C", "D"), seed = 1:100, ridge = c("max", "diag", "max_abs"))
res <- pmap(grid, \(scn, seed, ridge) {
  g <- gen(scn, seed)
  out <- inner_newton(g$prob, g$psi0, ridge)
  tibble(scn = scn, seed = seed, ridge = ridge, ok = out$ok, why = out$why, j = out$j, gmax = out$gmax,
    steps = out$cnt[["steps"]], n_grad = out$cnt[["n_grad"]], n_hess = out$cnt[["n_hess"]])
}) |> list_rbind()

# 同一組資料與起點，三種阻尼停在同一個 J 嗎（非凸：可能落到不同局部眾數）
best <- res |> group_by(scn, seed) |> mutate(j_gap = j - min(j)) |> ungroup()
summ <- best |> group_by(scn, ridge) |>
  summarise(fail = sum(!ok), stall = sum(why == "stall"), steps_med = median(steps), steps_p90 = quantile(steps, 0.9),
    grad_med = median(n_grad), grad_p90 = quantile(n_grad, 0.9), hess_med = median(n_hess),
    worse_j = sum(j_gap > 1e-6), .groups = "drop")
print(as.data.frame(summ))
# 配對：diag 比 max 多花的 grad 次數（含線搜尋），看有沒有 diag 明顯較差的個案
pair <- res |> select(scn, seed, ridge, n_grad, ok, j) |>
  pivot_wider(names_from = ridge, values_from = c(n_grad, ok, j))
cat("\n配對：diag 的 grad 次數 > 1.5 × max 而且兩者都成功的個案數\n")
print(pair |> group_by(scn) |> summarise(n_diag_worse = sum(ok_diag & ok_max & n_grad_diag > 1.5 * n_grad_max),
  n_max_worse = sum(ok_diag & ok_max & n_grad_max > 1.5 * n_grad_diag),
  diag_only_fail = sum(!ok_diag & ok_max), max_only_fail = sum(ok_diag & !ok_max), .groups = "drop"))
saveRDS(res, "marq_exp.rds")
