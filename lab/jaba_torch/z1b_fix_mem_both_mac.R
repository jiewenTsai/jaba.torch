# 任務 Z1b-fix F2（Mac mini）：同時量測兩種記憶體增量口徑
# - mode = "base"：建好 jaba() 模式 + gc() 後印 rss0_kb 退出（外層 /usr/bin/time -l 讀 M0）
# - mode = "single"：同行程於 jaba() + gc() 後以 ps -o rss= 記 rss0_kb，
#   再跑 torch_laplace_obj(..., n_chunk = 1L) + 2 次 fn+gr，記 rss1_kb（外層 /usr/bin/time -l 讀 peak = M1）
# 用法：Rscript z1b_fix_mem_both_mac.R <base|single> <sem|twopl|mirt2|pcm|grm> <N> [K]
args <- commandArgs(trailingOnly = TRUE)
mode <- args[1]
kind <- args[2]
n <- as.integer(args[3])
k_cat <- if (length(args) >= 4) as.integer(args[4]) else 5L

root <- Sys.getenv("JABA_SRC", getwd())
suppressMessages(pkgload::load_all(root, quiet = TRUE))
torch::torch_set_num_threads(1L)

get_rss_bytes <- function() {
  as.numeric(ps::ps_memory_info()[["rss"]])
}

set.seed(1)
J <- 6
th <- rnorm(n)
g <- expand.grid(person = seq_len(n), item = seq_len(J))

if (kind == "sem") {
  lam <- c(1, 0.8, 0.9, 1, 0.7, 0.8)
  f1 <- c(1, 1, 1, 0, 0, 0)
  eta2 <- 0.4 * th + rnorm(n)
  y <- lam[g$item] * (f1[g$item] * th[g$person] + (1 - f1[g$item]) * eta2[g$person]) + rnorm(nrow(g), 0, 0.6)
  dat <- list(y = y, person = g$person, ind = g$item, f1 = f1, f2 = 1 - f1, n = n, n_ind = J)
  m <- jaba_model({
    nu ~ normal(0, 10, dim = n_ind)
    lambda ~ normal(0, 10, dim = n_ind)
    sigma ~ half_normal(10, dim = n_ind)
    beta ~ normal(0, 10)
    eta1 ~ normal(0, 1, dim = n) |> laplace()
    eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
  })
} else if (kind == "twopl") {
  a0 <- exp(rnorm(J, 0, 0.3))
  y <- rbinom(nrow(g), 1, plogis(a0[g$item] * th[g$person] - rnorm(J)[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, n = n, J = J)
  m <- jaba_model({
    a ~ normal(1, 1, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
} else if (kind == "mirt2") {
  th2 <- 0.5 * th + rnorm(n, 0, sqrt(0.75))
  a1 <- exp(rnorm(J, 0, 0.3))
  a2 <- exp(rnorm(J, 0, 0.3))
  y <- rbinom(nrow(g), 1, plogis(a1[g$item] * th[g$person] + a2[g$item] * th2[g$person] - rnorm(J)[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, n = n, J = J)
  m <- jaba_model({
    a1 ~ normal(1, 1, dim = J)
    a2 ~ normal(1, 1, dim = J)
    d ~ normal(0, 3, dim = J)
    t1 ~ normal(0, 1, dim = n) |> laplace()
    t2 ~ normal(0, 1, dim = n) |> laplace()
    y ~ bernoulli(logit = a1[item] * t1[person] + a2[item] * t2[person] + d[item])
  })
} else if (kind == "pcm") {
  dl <- matrix(rnorm(J * (k_cat - 1)), J)
  y <- vapply(seq_len(nrow(g)), \(r) {
    s <- c(0, cumsum(th[g$person[r]] - dl[g$item[r], ]))
    sample.int(k_cat, 1, prob = exp(s - max(s)))
  }, integer(1))
  dat <- list(y = y, person = g$person, item = g$item, n = n, J = J, K = k_cat)
  m <- jaba_model({
    delta ~ normal(0, 3, dim = c(J, K - 1))
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ partial_credit(theta[person], delta[item, ])
  })
} else {
  ct <- t(apply(matrix(rnorm(J * (k_cat - 1)), J), 1, sort))
  eta <- th[g$person]
  y <- vapply(seq_len(nrow(g)), \(r) {
    p <- diff(c(0, plogis(ct[g$item[r], ] - eta[r]), 1))
    sample.int(k_cat, 1, prob = p)
  }, integer(1))
  y <- (k_cat + 1L) - y
  dat <- list(y = y, person = g$person, item = g$item, n = n, J = J, K = k_cat)
  m <- jaba_model({
    cut ~ normal(0, 3, dim = c(J, K - 1))
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ ordered_logistic(theta[person], cut[item, ])
  })
}

b <- suppressMessages(if (kind == "grm") jaba(m, data = dat, inits = list(cut = ct)) else jaba(m, data = dat))
p <- b$obj$par
invisible(gc())
rss0_bytes <- get_rss_bytes()

if (mode == "base") {
  cat(sprintf("MODE=base RSS0_BYTES=%.0f\n", rss0_bytes))
} else {
  ul <- unit_labels(b$ir, b$layers$random, character(), b$idx)
  d_max <- max(tabulate(ul$elem_unit, ul$n_unit))
  prep <- torch_prepare(b, ul)
  est <- torch_mem_estimate(prep, d = d_max)
  o <- torch_laplace_obj(b, p, n_chunk = 1L)
  rss_build_bytes <- get_rss_bytes()
  for (i in 1:2) {
    o$fn(p + 0.001 * i)
    o$gr(p + 0.001 * i)
  }
  rss1_bytes <- get_rss_bytes()
  st <- environment(o$fn)$stats
  cat(sprintf(
    "MODE=single RSS0_BYTES=%.0f RSS_BUILD_BYTES=%.0f RSS1_BYTES=%.0f EST_BYTES=%.0f AUTO_CHUNKS=%d BUDGET_GB=%.2f N_NEWTON=%d N_HESS=%d N_SUB=%d\n",
    rss0_bytes, rss_build_bytes, rss1_bytes,
    est$per_unit + est$fixed, torch_auto_chunks(prep, d = d_max), torch_mem_budget() / 1e9,
    st$n_newton, st$n_hess, st$n_sub
  ))
}
