# 任務 Z7-2（eng_Z7 §2–§3）：合成 N = 10000 三模式（SEM 2 維、2PL、GRM K = 5），D1 對 ELGM 樣板
# 每次求值（fn + gr）時間，p0 + 1e-4 * i（i = 1..5）依序呼叫取中位數；1 批、預設內層 tol = 1e-8、單執行緒。
# 另驗 1e-12 下的 fn 與 gr 相對差，以及每個模式的建立時間。
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC", "."), quiet = TRUE))
torch::torch_set_num_threads(1L)

bench_one <- function(label, m, dat, inits = NULL) {
  b <- suppressMessages(if (is.null(inits)) jaba(m, data = dat) else jaba(m, data = dat, inits = inits))
  p0 <- b$obj$par
  t_b1 <- system.time(o1 <- torch_laplace_obj(b, p0, n_chunk = 1L))[["elapsed"]]
  t_b2 <- system.time(oe <- torch_elgm_obj(b, p0, check = FALSE))[["elapsed"]]
  # 暖機 1 次（p0），接著依序量 5 個新點（暖啟動、不命中 memo）
  tm <- function(o) {
    o$fn(p0)
    o$gr(p0)
    vapply(1:5, \(i) {
      q <- p0 + 1e-4 * i
      system.time({
        o$fn(q)
        o$gr(q)
      })[["elapsed"]]
    }, numeric(1))
  }
  s1 <- tm(o1)
  s2 <- tm(oe)
  # 另確認精度一致（1e-12）
  q_chk <- p0 + 0.01
  f1 <- o1$with_tol(1e-12, o1$fn(q_chk))
  f2 <- oe$with_tol(1e-12, oe$fn(q_chk))
  g1 <- o1$with_tol(1e-12, as.numeric(o1$gr(q_chk)))
  g2 <- oe$with_tol(1e-12, as.numeric(oe$gr(q_chk)))
  fn_rel <- abs(f1 - f2) / max(1, abs(f1))
  gr_rel <- max(abs(g1 - g2)) / max(1, max(abs(g1)))
  m1 <- stats::median(s1)
  m2 <- stats::median(s2)
  cat(sprintf("%-10s | build D1 %.2fs elgm %.2fs | med fn+gr D1 %.4fs elgm %.4fs | speedup %.2fx | fn_rel %.2e gr_rel %.2e\n",
    label, t_b1, t_b2, m1, m2, m1 / m2, fn_rel, gr_rel))
  data.frame(
    model = label,
    n = 10000L,
    build_d1 = t_b1,
    build_elgm = t_b2,
    med_d1 = m1,
    med_elgm = m2,
    speedup = m1 / m2,
    fn_rel = fn_rel,
    gr_rel = gr_rel,
    stringsAsFactors = FALSE
  )
}

set.seed(1)
n <- 10000L
J <- 6L
th <- rnorm(n)
g <- expand.grid(person = seq_len(n), item = seq_len(J))

# 1. SEM（每人 2 維）
lam <- c(1, 0.8, 0.9, 1, 0.7, 0.8)
f1 <- c(1, 1, 1, 0, 0, 0)
eta2 <- 0.4 * th + rnorm(n)
y_sem <- lam[g$item] * (f1[g$item] * th[g$person] + (1 - f1[g$item]) * eta2[g$person]) + rnorm(nrow(g), 0, 0.6)
dat_sem <- list(y = y_sem, person = g$person, ind = g$item, f1 = f1, f2 = 1 - f1, n = n, n_ind = J)
m_sem <- jaba_model({
  nu ~ normal(0, 10, dim = n_ind)
  lambda ~ normal(0, 10, dim = n_ind)
  sigma ~ half_normal(10, dim = n_ind)
  beta ~ normal(0, 10)
  eta1 ~ normal(0, 1, dim = n) |> laplace()
  eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
  y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
})

# 2. 2PL
a0 <- exp(rnorm(J, 0, 0.3))
y_2pl <- rbinom(nrow(g), 1, plogis(a0[g$item] * th[g$person] - rnorm(J)[g$item]))
dat_2pl <- list(y = y_2pl, person = g$person, item = g$item, n = n, J = J)
m_2pl <- jaba_model({
  a ~ normal(1, 1, dim = J)
  d ~ normal(0, 3, dim = J)
  theta ~ normal(0, 1, dim = n) |> laplace()
  y ~ bernoulli(logit = a[item] * theta[person] + d[item])
})

# 3. GRM (K = 5)
K <- 5L
ct <- t(apply(matrix(rnorm(J * (K - 1)), J), 1, sort))
y_grm <- vapply(seq_len(nrow(g)), \(r) {
  p <- diff(c(0, plogis(ct[g$item[r], ] - th[g$person[r]]), 1))
  sample.int(K, 1, prob = p)
}, integer(1))
y_grm <- (K + 1L) - y_grm
dat_grm <- list(y = y_grm, person = g$person, item = g$item, n = n, J = J, K = K)
m_grm <- jaba_model({
  cut ~ normal(0, 3, dim = c(J, K - 1))
  theta ~ normal(0, 1, dim = n) |> laplace()
  y ~ ordered_logistic(theta[person], cut[item, ])
})

res <- do.call(rbind, list(
  bench_one("sem_10k", m_sem, dat_sem),
  bench_one("twopl_10k", m_2pl, dat_2pl),
  bench_one("grm_k5_10k", m_grm, dat_grm, inits = list(cut = ct))
))
utils::write.csv(res, "lab/jaba_torch/z7_synth_time.csv", row.names = FALSE)
