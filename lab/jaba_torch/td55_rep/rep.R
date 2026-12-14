# TD55 第 3 項：MNLFA 與型 c CCREM 的重複模擬（判斷 TE84 單次結果偏低是不是偏誤）
# 用法：Rscript rep.R <mnlfa|c> <rep_from> <rep_to> <outdir> [N]
# 每個重複存一個 rds：par、se（無約束尺度）、summary（原尺度）、生成時的實現值、時間
suppressMessages({ library(jaba.torch); library(torch) })
torch_set_num_threads(as.integer(Sys.getenv("NT", "2")))
a <- commandArgs(TRUE); case <- a[1]; r_from <- as.integer(a[2]); r_to <- as.integer(a[3]); outdir <- a[4]
N <- if (length(a) > 4) as.integer(a[5]) else if (case == "mnlfa") 1000L else 300L
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

gen_mnlfa <- function(N) {
  J <- 10L; x <- rnorm(N)
  th <- rnorm(N, 0.5 * x, exp(0.5 * 0.4 * x))
  a_t <- runif(J, 1, 2); b_t <- seq(-1, 1, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  d1 <- as.numeric(g$item == 1); d2 <- as.numeric(g$item == 2)
  la <- a_t[g$item] * exp(0.3 * d2 * x[g$person])
  y <- rbinom(nrow(g), 1, plogis(la * th[g$person] - b_t[g$item] - 0.6 * d1 * x[g$person]))
  list(dat = list(y = y, person = g$person, item = g$item, x = x, d1 = d1, d2 = d2, N = N, J = J),
       real = c(a_t = a_t, b_t = b_t))
}
m_mnlfa <- jaba({
  a ~ pc_sd(2, 0.01, dim = J)
  b ~ normal(0, 3, dim = J)
  gm ~ normal(0, 3)
  gv ~ normal(0, 3)
  dif_b ~ normal(0, 3)
  dif_a ~ normal(0, 3)
  theta ~ normal(gm * x, exp(0.5 * gv * x), dim = N) |> integrate(points = 15)
  y ~ bernoulli(logit = a[item] * exp(dif_a * d2 * x[person]) * theta[person] - b[item] - dif_b * d1 * x[person])
})

gen_c <- function(N) {
  J <- 6L; Tt <- 6L; tt <- (seq_len(Tt) - 1) / (Tt - 1)
  Sg <- matrix(c(1, 0.3 * 0.5, 0.3 * 0.5, 0.25), 2); eta <- matrix(rnorm(N * 2), N) %*% chol(Sg)
  tau_true <- rnorm(Tt, 0, 0.4); b_true <- seq(-1, 1, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J), occ = seq_len(Tt))
  y <- rbinom(nrow(g), 1, plogis(eta[g$person, 1] + eta[g$person, 2] * tt[g$occ] + 0.5 * tt[g$occ] + tau_true[g$occ] - b_true[g$item]))
  # 實現值：τ 的樣本 SD、τ 對時間的迴歸斜率（會被 gam 吸收）、η 的樣本 SD 與相關
  list(dat = list(y = y, person = g$person, item = g$item, occ = g$occ, tt = tt, N = N, J = J, Tt = Tt, K = 2L, zero = c(0, 0)),
       real = c(sd_tau = sd(tau_true), tau_slope = unname(coef(lm(tau_true ~ tt))[2]),
                sd_eta1 = sd(eta[, 1]), sd_eta2 = sd(eta[, 2]), r_eta = cor(eta[, 1], eta[, 2])))
}
m_c <- jaba({
  S ~ lkj_corr(eta = 2, dim = K)
  sd_eta ~ pc_sd(2, 0.01, dim = K)
  gam ~ normal(0, 3)
  b ~ normal(0, 3, dim = J)
  sd_t ~ pc_sd(2, 0.01)
  tau ~ normal(0, sd_t, dim = Tt) |> laplace()
  eta ~ multi_normal(zero, cov = S, dim = N) |> integrate(points = 5)
  y ~ bernoulli(logit = sd_eta[1] * eta[person, 1] + sd_eta[2] * eta[person, 2] * tt[occ] + gam * tt[occ] + tau[occ] - b[item])
})

for (r in r_from:r_to) {
  fn <- file.path(outdir, sprintf("%s_N%d_r%03d.rds", case, N, r))
  if (file.exists(fn)) next
  set.seed(20261214L + 1000L * r)
  gd <- if (case == "mnlfa") gen_mnlfa(N) else gen_c(N)
  m <- if (case == "mnlfa") m_mnlfa else m_c
  t0 <- proc.time()[3]
  f <- tryCatch(m |> fit(gd$dat, method = "ml", se = TRUE), error = function(e) conditionMessage(e))
  el <- proc.time()[3] - t0
  res <- if (is.character(f)) list(error = f) else
    list(par = f$par, se = sqrt(pmax(diag(f$vcov %||% matrix(NA, 1, 1)), 0)), summary = f$summary,
         report = f$report[intersect(names(f$report), c("S", "S_cpc", "sd_eta", "sd_t", "gam", "gm", "gv", "dif_a", "dif_b"))],
         conv = f$convergence, max_grad = f$max_grad, nll = f$nll, backend = f$backend)
  res$real <- gd$real; res$time <- el; res$rep <- r
  saveRDS(res, fn)
  cat(sprintf("%s r%03d %.1f s %s\n", case, r, el, if (is.null(res$error)) "" else res$error))
}
