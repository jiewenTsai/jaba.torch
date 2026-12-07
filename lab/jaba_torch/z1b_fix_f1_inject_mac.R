# 任務 Z1b-fix F1（Mac mini）：驗證浮點底保護（R/torch_laplace.R）的兩個情境
# 1. 複現 audit_Z1b.md §1b 的 2PL（N=3000, J=8, tol=1e-12）壞方向注入
# 2. 明確測試情境 A（gmax > sqrt(tol) 拒收，回傳 NaN 且無靜默收斂）
#    與情境 B（1e3 * tol < gmax <= sqrt(tol) 接受並發出警告）
root <- Sys.getenv("JABA_SRC", getwd())
suppressMessages(pkgload::load_all(root, quiet = TRUE))
torch::torch_set_num_threads(1L)

ns <- environment(jaba)
tt_orig <- ns$tt
set_tt <- function(f) {
  unlockBinding("tt", ns)
  assign("tt", f, envir = ns)
  lockBinding("tt", ns)
}
on.exit(set_tt(tt_orig), add = TRUE)

# 建立與 audit_Z1b.md §1b 相同的合成 2PL（N=3000, J=8）
set.seed(7)
n <- 3000L
J <- 8L
th <- rnorm(n)
gg <- expand.grid(person = seq_len(n), item = seq_len(J))
a0 <- exp(rnorm(J, 0, 0.3))
d0 <- rnorm(J)
y <- rbinom(nrow(gg), 1, plogis(a0[gg$item] * th[gg$person] + d0[gg$item]))
dat <- list(y = y, person = gg$person, item = gg$item, n = n, J = J)
m2pl <- suppressMessages(jaba(jaba_model({
  a ~ normal(1, 1, dim = J)
  d ~ normal(0, 3, dim = J)
  theta ~ normal(0, 1, dim = n) |> laplace()
  y ~ bernoulli(logit = a[item] * theta[person] + d[item])
}), data = dat))

pts <- lapply(1:15, \(i) {
  m2pl$obj$par * (1 + 0.02 * sin(i)) + 0.02 * cos(i * seq_along(m2pl$obj$par))
})

make_bad_tt <- function(prob, kind) {
  f <- function(x) {
    t <- torch::torch_tensor(x, dtype = dt64())$clone()
    if (is.matrix(x) && min(dim(x)) == 1L && max(dim(x)) >= 2L) {
      if (runif(1) < prob) {
        v <- switch(
          kind,
          tiny = rep(4e-309, length(x)),
          rand = rnorm(length(x), 0, 1e3),
          neg = -abs(as.vector(x)) * 7
        )
        t <- torch::torch_tensor(array(v, dim(x)), dtype = dt64())$clone()
      }
    }
    t
  }
  en <- new.env(parent = ns)
  en$prob <- prob
  en$kind <- kind
  environment(f) <- en
  f
}

cat("=== Part 1: Replicate audit_Z1b §1b injection (2PL N=3000, tol=1e-12) ===\n")
options(jaba.torch_inner_tol = 1e-12)
o_clean <- torch_laplace_obj(m2pl, m2pl$obj$par)
clean_f <- vapply(pts, \(p) as.numeric(o_clean$fn(p)), numeric(1))
clean_g <- lapply(pts, \(p) as.numeric(o_clean$gr(p)))

for (s in c(3L, 5L, 7L, 9L)) {
  for (kind in c("tiny", "rand")) {
    set.seed(s)
    set_tt(make_bad_tt(0.2, kind))
    o_bad <- torch_laplace_obj(m2pl, m2pl$obj$par)
    e_bad <- environment(o_bad$fn)
    warns <- character()
    res_f <- numeric(length(pts))
    res_g <- vector("list", length(pts))
    for (i in seq_along(pts)) {
      withCallingHandlers(
        {
          res_f[i] <- as.numeric(o_bad$fn(pts[[i]]))
          res_g[[i]] <- as.numeric(o_bad$gr(pts[[i]]))
        },
        warning = function(w) {
          warns <<- c(warns, conditionMessage(w))
          invokeRestart("muffleWarning")
        }
      )
    }
    set_tt(tt_orig)
    tr <- do.call(rbind, e_bad$stats$itrace)
    n_nan <- sum(is.nan(res_f))
    fin <- is.finite(res_f)
    max_f_rel <- if (any(fin)) max(abs(res_f[fin] - clean_f[fin]) / pmax(1, abs(clean_f[fin]))) else NA_real_
    max_g_rel <- if (any(fin)) {
      max(vapply(which(fin), \(i) {
        max(abs(res_g[[i]] - clean_g[[i]])) / max(1, max(abs(clean_g[[i]])))
      }, numeric(1)))
    } else {
      NA_real_
    }
    max_gmax_ok <- if (any(tr[, "ok"] == 1)) max(tr[tr[, "ok"] == 1, "gmax"], na.rm = TRUE) else NA_real_
    cat(sprintf(
      "seed %d %-4s | ok=%d/%d nan=%d | warns=%d | stall_stops=%d | max_gmax_ok=%.2e | max_f_rel=%.2e | max_g_rel=%.2e\n",
      s, kind, sum(tr[, "ok"] == 1), nrow(tr), n_nan, length(warns),
      e_bad$stats$n_stall_stop, max_gmax_ok, max_f_rel, max_g_rel
    ))
    if (length(warns) > 0) {
      cat("  sample warn:", warns[1], "\n")
    }
  }
}

cat("\n=== Part 2: Controlled unit tests for both thresholds (tol = 1e-12) ===\n")
# 建一個小 2PL 模式（N=100, J=6）做精確可控的單步/連續浮點底觸發測試
set.seed(11)
n_s <- 100L
J_s <- 6L
th_s <- rnorm(n_s)
gs <- expand.grid(person = seq_len(n_s), item = seq_len(J_s))
a_s <- exp(rnorm(J_s, 0, 0.3))
d_s <- rnorm(J_s)
y_s <- rbinom(nrow(gs), 1, plogis(a_s[gs$item] * th_s[gs$person] + d_s[gs$item]))
dat_s <- list(y = y_s, person = gs$person, item = gs$item, n = n_s, J = J_s)
ms <- suppressMessages(jaba(jaba_model({
  a ~ normal(1, 1, dim = J)
  d ~ normal(0, 3, dim = J)
  theta ~ normal(0, 1, dim = n) |> laplace()
  y ~ bernoulli(logit = a[item] * theta[person] + d[item])
}), data = dat_s))

p_test <- ms$obj$par + 0.05

# 情境 A：gmax > sqrt(tol) = 1e-6 -> 每次 newton_dir_batch 回傳極小步長 1e-30（tau = 0）使 dec_u/2 < 64*eps*f 且 gmax 不降
# 從初始點 b0 開始 gmax 約 O(1) >> 1e-6，連兩輪 stall 必觸發 gmax > sqrt(tol) 拒收，3 個起點都拒收 -> fn 回 NaN
o_a <- torch_laplace_obj(ms, ms$obj$par)
e_a <- environment(o_a$fn)
orig_nd <- e_a$newton_dir_batch
e_a$newton_dir_batch <- function(h, g_mat, tau0) {
  n_d <- nrow(g_mat)
  d <- ncol(g_mat)
  # 保留正確符號但縮放到 1e-30，讓 dec_u = sum(step * g_mat) > 0 且遠小於浮點解析度，且 b 不動
  step <- sign(g_mat) * 1e-30
  list(step = step, tau = numeric(n_d), ok = rep(TRUE, n_d))
}
warns_a <- character()
f_a <- withCallingHandlers(
  o_a$with_tol(1e-12, o_a$fn(p_test)),
  warning = function(w) {
    warns_a <<- c(warns_a, conditionMessage(w))
    invokeRestart("muffleWarning")
  }
)
g_a <- o_a$with_tol(1e-12, o_a$gr(p_test))
# 直接呼叫一次 inner_chunk 確認回傳的 why 訊息
ph_a <- e_a$phi_t(p_test)$ph
ic_a <- e_a$inner_chunk(e_a$chunks[[1]], e_a$psi_build, ph_a, 1e-12)
cat(sprintf(
  "Scenario A (gmax > sqrt(tol)): fn=%s all_gr_nan=%s warns=%d inner_chunk_ok=%s why='%s'\n",
  as.character(f_a), as.character(all(is.nan(g_a))), length(warns_a),
  as.character(ic_a$ok), ic_a$why %||% ""
))

# 情境 B：1e3 * tol < gmax <= sqrt(tol)（對 tol=1e-12 即 (1e-9, 1e-6]）
# 先收斂到乾淨眾數 b_hat，再將第 1 個單位擾動讓其 |g| 落在 ~1e-7（界於 1e-9 與 1e-6 之間），
# 接著令 newton_dir_batch 對 gmax <= 1e-6 的單位給極小步長 1e-30，強制走浮點底停止路徑
o_b <- torch_laplace_obj(ms, ms$obj$par)
e_b <- environment(o_b$fn)
f_clean_s <- o_b$with_tol(1e-14, o_b$fn(p_test))
b_hat <- e_b$memo$b

# 用精確梯度確認擾動量讓 unit 1 的 |g| ~ 1e-7
ph_b <- e_b$phi_t(p_test)$ph
ev0 <- e_b$chunk_fgh(e_b$chunks[[1]], b_hat, ph_b)
h11 <- as.numeric(ev0$hs[[1]][1, 1, 1])
b_pert <- b_hat
b_pert[1] <- b_hat[1] + 2e-7 / h11
ev1 <- e_b$chunk_fgh(e_b$chunks[[1]], b_pert, ph_b)
g1_pert <- abs(ev1$g[1])
cat(sprintf("Scenario B setup: perturbed unit 1 |g| = %.3e (target in (1e-9, 1e-6])\n", g1_pert))

# 重設 memo 讓起點直接從 b_pert 開始，並只在 |g| <= 1e-6 時縮放步長為 1e-30 模擬浮點底
o_b2 <- torch_laplace_obj(ms, ms$obj$par)
e_b2 <- environment(o_b2$fn)
e_b2$memo$b <- b_pert
orig_nd_b <- e_b2$newton_dir_batch
e_b2$newton_dir_batch <- function(h, g_mat, tau0) {
  out <- orig_nd_b(h, g_mat, tau0)
  small <- apply(abs(g_mat), 1, max) <= 1e-6
  if (any(small)) {
    out$step[small, ] <- sign(g_mat[small, , drop = FALSE]) * 1e-30
    out$tau[small] <- 0
  }
  out
}
warns_b <- character()
f_b <- withCallingHandlers(
  o_b2$with_tol(1e-12, o_b2$fn(p_test)),
  warning = function(w) {
    warns_b <<- c(warns_b, conditionMessage(w))
    invokeRestart("muffleWarning")
  }
)
tr_b <- e_b2$stats$itrace[[1]]
cat(sprintf(
  "Scenario B (1e3*tol < gmax <= sqrt(tol)): fn=%.6f finite=%s ok=%s n_floor=%d gmax=%.3e warns=%d\n",
  f_b, as.character(is.finite(f_b)), as.character(tr_b[["ok"]] == 1),
  as.integer(tr_b[["n_floor"]]), tr_b[["gmax"]], length(warns_b)
))
if (length(warns_b) > 0) {
  cat("  warn msg:", warns_b[1], "\n")
}
cat("F1INJECTDONE\n")
