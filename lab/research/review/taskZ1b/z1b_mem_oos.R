# 研究組 Z1b 稽核第 2 項：從工程組 lab/jaba_torch/z1b_mem_rows.R 複製，量法不變，加上沒配過係數的模式（mirt2、pcm、grm 大 K）。原註：任務 Z1b-2（eng_Z1b §3）：從研究組 lab/research/review/taskZ1/z1_mem_rows.R 複製，量法不變，另印
# torch_mem_estimate() 的估計、比值與 torch_mem_budget()。用法：Rscript z1b_mem_rows.R <sem|twopl|grm> <N> [K，grm 的類別數，預設 5]
# 任務 Z1 審查第 2 項：torch 純 Laplace 物件（1 批）每列的峰值記憶體，換不同的模式。
# 做法：TMB 模式建好後 gc，clear_refs 重設峰值（寫 5），記下目前 RSS；建 torch 物件、做 2 次 fn + gr，再讀峰值。
# 增量 / 列數 = 每列位元組，對照 torch_auto_chunks() 用的 8000。用法：Rscript z1_mem_rows.R <model> <N>
args <- commandArgs(trailingOnly = TRUE)
kind <- args[1]
n <- as.integer(args[2])
suppressMessages(pkgload::load_all("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch", quiet = TRUE))
torch::torch_set_num_threads(1L)
kb <- function(key) as.numeric(gsub("[^0-9]", "", grep(paste0("^", key, ":"), readLines("/proc/self/status"), value = TRUE)))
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
  K <- if (length(args) >= 3) as.integer(args[3]) else 5L
  dl <- matrix(rnorm(J * (K - 1)), J)
  y <- vapply(seq_len(nrow(g)), \(r) {
    s <- c(0, cumsum(th[g$person[r]] - dl[g$item[r], ]))
    sample.int(K, 1, prob = exp(s - max(s)))
  }, integer(1))
  dat <- list(y = y, person = g$person, item = g$item, n = n, J = J, K = K)
  m <- jaba_model({
    delta ~ normal(0, 3, dim = c(J, K - 1))
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ partial_credit(theta[person], delta[item, ])
  })
} else {
  K <- if (length(args) >= 3) as.integer(args[3]) else 5L
  ct <- t(apply(matrix(rnorm(J * (K - 1)), J), 1, sort))
  eta <- th[g$person]
  y <- vapply(seq_len(nrow(g)), \(r) {
    p <- diff(c(0, plogis(ct[g$item[r], ] - eta[r]), 1))
    sample.int(K, 1, prob = p)
  }, integer(1))
  y <- (K + 1L) - y
  dat <- list(y = y, person = g$person, item = g$item, n = n, J = J, K = K)
  m <- jaba_model({
    cut ~ normal(0, 3, dim = c(J, K - 1))
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ ordered_logistic(theta[person], cut[item, ])
  })
}
b <- suppressMessages(if (kind == "grm") jaba(m, data = dat, inits = list(cut = ct)) else jaba(m, data = dat))
p <- b$obj$par
rows <- nrow(g)
invisible(gc())
writeLines("5", "/proc/self/clear_refs")
rss0 <- kb("VmRSS")
t0 <- proc.time()[[3]]
o <- torch_laplace_obj(b, p, n_chunk = 1L)
for (i in 1:2) { o$fn(p + 0.001 * i); o$gr(p + 0.001 * i) }
sec <- proc.time()[[3]] - t0
hwm <- kb("VmHWM")
d_bytes <- (hwm - rss0) * 1024
prep <- torch_prepare(b, unit_labels(b$ir, b$layers$random, character(), b$idx))
cat("line widths:", vapply(prep$lines, \(l) torch_line_width(l$dens), 0), " rows:", vapply(prep$lines, \(l) l$n, 0), "\n")
est <- torch_mem_estimate(prep)
cat(sprintf("Z1b %s%s N %d | measured %.0f MB, estimate %.0f MB, ratio est/measured %.2f | budget %.2f GB, auto chunks %d\n",
  kind, if (kind %in% c("grm", "pcm")) paste0(" K=", K) else "", n, d_bytes / 1e6, (est$per_unit + est$fixed) / 1e6, (est$per_unit + est$fixed) / d_bytes, torch_mem_budget() / 1e9,
  torch_auto_chunks(prep)))
cat(sprintf("%s N %d rows %d k %d | RSS before %.3f GB, peak %.3f GB, increase %.3f GB = %.0f bytes/row | auto estimate %.3f GB (%d batch) | %.1f s | fn %.6f TMB %.6f\n",
  kind, n, rows, length(b$obj$env$random), rss0 / 1e6, hwm / 1e6, d_bytes / 1e9, d_bytes / rows,
  rows * 8000 / 1e9, as.integer(max(1, ceiling(rows * 8000 / 4e9))), sec, as.numeric(o$fn(p)), as.numeric(b$obj$fn(p))))
