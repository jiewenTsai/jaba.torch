# TE80：代表性心理計量模型上，Laplace 的參數偏誤有多大（以 SE 為單位）（exp/iwae，2026-12-14）
#
# 每個模型：
#   1. jaba_fit(method = "ml")：塊對角 torch Laplace（backend torch_elgm）→ φ̂_L
#   2. 參照：同一結構 torch_elgm_obj(quad_points = q)（逐單位 AGHQ，q^d 點）→ nlminb → φ̂_Q、Hessian SE
#   3. 偏誤 = (φ̂_L − φ̂_Q) / SE_Q（工作尺度，即 f$par 的尺度）
#   4. jaba_laplace_check(S = 1000)：Δ、SE(Δ)、k̂ > 0.7 的比例
# 用法：Rscript laplace_bias_scan.R <model_id> [seed]
#
# 需要 repo 版 jaba.torch（pkgload::load_all）。

suppressMessages({
  pkgload::load_all(Sys.getenv("JT_SRC", "/home/jw/Documents/ClaudePlayUbuntu/lab20261214/repos/jaba.torch"),
                    quiet = TRUE, export_all = TRUE)
})
torch::torch_set_num_threads(2L)
args <- commandArgs(TRUE)
mid <- args[1]
seed <- if (length(args) >= 2) as.integer(args[2]) else 1L
set.seed(100 + seed)

long <- function(N, J) expand.grid(person = seq_len(N), item = seq_len(J))
sim_2pl <- function(th, a, b, dim_of = rep(1L, length(a))) {
  th <- as.matrix(th); N <- nrow(th); J <- length(a); g <- long(N, J)
  eta <- a[g$item] * th[cbind(g$person, dim_of[g$item])] - b[g$item]
  list(g = g, y = rbinom(nrow(g), 1, plogis(eta)))
}

spec <- switch(mid,
  # 1. 短測驗 2PL（5 題）
  twopl_J5 = {
    N <- 1000L; J <- 5L; s <- sim_2pl(rnorm(N), seq(1.5, 2.5, length.out = J), seq(-1, 1, length.out = J))
    list(d = 1L, q = 25L, dat = list(y = s$y, person = s$g$person, item = s$g$item, N = N, J = J),
      m = jaba({
        a ~ lognormal(0, 1, dim = J)
        b ~ normal(0, 3, dim = J)
        theta ~ normal(0, 1, dim = N) |> laplace()
        y ~ bernoulli(logit = a[item] * theta[person] - b[item])
      }))
  },
  # 2. 長測驗 2PL（20 題）：Laplace 應該很準（對照組）
  twopl_J20 = {
    N <- 1000L; J <- 20L; s <- sim_2pl(rnorm(N), rep(c(1, 1.5, 2, 2.5), 5), seq(-1.5, 1.5, length.out = J))
    list(d = 1L, q = 25L, dat = list(y = s$y, person = s$g$person, item = s$g$item, N = N, J = J),
      m = jaba({
        a ~ lognormal(0, 1, dim = J)
        b ~ normal(0, 3, dim = J)
        theta ~ normal(0, 1, dim = N) |> laplace()
        y ~ bernoulli(logit = a[item] * theta[person] - b[item])
      }))
  },
  # 3. Rasch 加估計能力 SD（5 題，σ = 2）：對照 TE79 rasch5
  rasch_sd_J5 = {
    N <- 1000L; J <- 5L; s <- sim_2pl(rnorm(N, 0, 2), rep(1, J), seq(-1, 1, length.out = J))
    list(d = 1L, q = 25L, dat = list(y = s$y, person = s$g$person, item = s$g$item, N = N, J = J),
      m = jaba({
        sd_th ~ half_normal(3)
        b ~ normal(0, 3, dim = J)
        theta ~ normal(0, sd_th, dim = N) |> laplace()
        y ~ bernoulli(logit = theta[person] - b[item])
      }))
  },
  # 4. GRM 短測驗（5 題、4 類）
  grm_J5 = {
    N <- 1000L; J <- 5L; K <- 4L; th <- rnorm(N); g <- long(N, J)
    a <- seq(1.2, 2.2, length.out = J); ct <- t(apply(matrix(rnorm(J * (K - 1), 0, 1), J), 1, sort))
    eta <- a[g$item] * th[g$person]
    y <- 1L + rowSums(sapply(1:(K - 1), \(k) runif(nrow(g)) < 0) )  # placeholder, replaced below
    u <- runif(nrow(g)); pgt <- sapply(1:(K - 1), \(k) plogis(eta - ct[g$item, k]))
    y <- 1L + rowSums(pgt > u)
    list(d = 1L, q = 25L, dat = list(y = y, person = g$person, item = g$item, N = N, J = J),
      m = jaba({
        a ~ lognormal(0, 1, dim = J)
        cut ~ normal(0, 3, dim = c(J, 3))
        theta ~ normal(0, 1, dim = N) |> laplace()
        y ~ ordered_logistic(a[item] * theta[person], cut[item, ])
      }))
  },
  # 5. 多層 logistic：每群 4 人、群 SD 1.5（稀疏二元）
  ri_logit_n4 = {
    G <- 300L; n <- 4L; gg <- rep(seq_len(G), each = n); u <- rnorm(G, 0, 1.5)
    x <- rnorm(G * n); y <- rbinom(G * n, 1, plogis(-0.5 + 0.8 * x + u[gg]))
    list(d = 1L, q = 25L, dat = list(y = y, x = x, g = gg, G = G),
      m = jaba({
        s ~ half_normal(3)
        b0 ~ normal(0, 5)
        b1 ~ normal(0, 5)
        u ~ normal(0, s, dim = G) |> laplace()
        y ~ bernoulli(logit = b0 + b1 * x + u[g])
      }))
  },
  # 6. 二維 MIRT（簡單結構，各 5 題，相關 0.5）
  mirt2_J10 = {
    N <- 1000L; J <- 10L; K <- 2L; R <- matrix(c(1, .5, .5, 1), 2)
    th <- matrix(rnorm(N * K), N, K) %*% chol(R); dim_of <- rep(1:2, each = 5L)
    s <- sim_2pl(th, rep(seq(1.5, 2.5, length.out = 5), 2), rep(seq(-1, 1, length.out = 5), 2), dim_of)
    list(d = 2L, q = 15L, dat = list(y = s$y, person = s$g$person, item = s$g$item, dim_of = dim_of,
                                     N = N, J = J, K = K, zero = rep(0, K)),
      m = jaba({
        R ~ lkj_corr(eta = 2, dim = K)
        a ~ lognormal(0, 1, dim = J)
        b ~ normal(0, 3, dim = J)
        theta ~ multi_normal(zero, cov = R, dim = N) |> laplace()
        y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item])
      }))
  },
  stop("unknown model id ", mid)
)

t0 <- proc.time()[3]
f <- suppressWarnings(jaba_fit(spec$m, spec$dat, method = "ml"))
t_lap <- proc.time()[3] - t0
stopifnot(identical(f$backend, "torch_elgm"))
pL <- as.numeric(f$par)

# 參照：逐單位 AGHQ（q^d 點）
t0 <- proc.time()[3]
obq <- torch_elgm_obj(f$objective$env$f_mod, par = f$par, quad_points = spec$q, check = FALSE)
oq <- stats::nlminb(pL, obq$fn, obq$gr, control = list(iter.max = 500, eval.max = 1000, rel.tol = 1e-12))
Hq <- stats::optimHess(oq$par, obq$fn, obq$gr)
se_q <- sqrt(diag(solve(Hq)))
t_ref <- proc.time()[3] - t0
z <- (pL - oq$par) / se_q

# Laplace 的 IS 檢查（在 φ̂_L）
lc <- tryCatch(jaba_laplace_check(f, S = 1000L), error = function(e) NULL)

nm <- names(f$par) %||% paste0("p", seq_along(pL))
cat(sprintf("RESULT,%s,%d,%d,%d,%.1f,%.1f,%.4f,%.3f,%.3f,%s,%s,%s\n",
  mid, seed, spec$d, length(pL), t_lap, t_ref,
  (-oq$objective) - (-obq$fn(pL)),          # 參照 log-lik 在 φ̂_Q 比 φ̂_L 高多少
  max(abs(z)), mean(abs(z)), nm[which.max(abs(z))],
  if (is.null(lc)) "NA" else sprintf("%.3f(%.3f)", lc$delta, lc$delta_se),
  if (is.null(lc)) "NA" else sprintf("%.3f", mean(lc$pareto_k > lc$k_threshold, na.rm = TRUE))))
cat("Z", mid, seed, paste(sprintf("%s=%.2f", nm, z), collapse = " "), "\n")
