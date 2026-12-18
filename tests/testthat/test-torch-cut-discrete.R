# cut() 的模組 1 有離散潛在變項（LCA 的二步法，Bakk & Kuha 2018；規格見 plans/science/cut_discrete_spec.md）
# 參考值：手算第一步（Σ_i log Σ_c π_c Π_j P(Y_ij | c)）與第二步（固定 ψ̂），SE 用 numDeriv 組 naive、corrected、sandwich

lca_gen <- function(N = 500L, J = 6L, hi = 0.85, distal = FALSE, seed = 1L) {
  set.seed(seed)
  K <- 3L
  Z <- rnorm(N)
  P <- exp(outer(Z, c(0, 1, -1)) + matrix(c(0, 0.3, -0.3), N, K, byrow = TRUE))
  P <- P / rowSums(P)
  X <- apply(P, 1, function(p) sample.int(K, 1, prob = p))
  prof <- rbind(rep(hi, J), rep(1 - hi, J), rep(c(hi, 1 - hi), length.out = J))
  Y <- matrix(rbinom(N * J, 1, prof[X, ]), N, J)
  long <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(y = Y[cbind(long$person, long$item)], person = long$person, item = long$item, Z = Z, N = N, J = J, K = K)
  if (distal) dat$D <- rnorm(N, c(0, 1, 2)[X], 1)
  list(dat = dat, Y = Y, X = X, a0 = qlogis(t(prof)))
}

lca_lse <- function(L) {
  mx <- apply(L, 1, max)
  mx + log(rowSums(exp(L - mx)))
}
lca_lc <- function(Y, a) {
  sapply(seq_len(ncol(a)), function(c) Y %*% plogis(a[, c], log.p = TRUE) + (1 - Y) %*% plogis(a[, c], log.p = TRUE, lower.tail = FALSE))
}

# 手算二步法：第一步 (a, log π 比)，第二步 th2 由 ll2_i(th2, a) 給，回傳點估計與三種 SE（以 th2 的尺度）
lca_hand <- function(g, ll2_i, th2_start, nat = identity) {
  Y <- g$Y
  N <- nrow(Y)
  J <- ncol(Y)
  K <- 3L
  ia <- seq_len(J * K)
  ll1_i <- function(th) {
    a <- matrix(th[ia], J, K)
    pi <- exp(c(0, th[J * K + 1:2]))
    lca_lse(lca_lc(Y, a) + matrix(log(pi / sum(pi)), N, K, byrow = TRUE))
  }
  o1 <- stats::optim(c(g$a0, 0, 0), function(th) -sum(ll1_i(th)), method = "BFGS", control = list(reltol = 1e-15, maxit = 5000))
  a_hat <- matrix(o1$par[ia], J, K)
  S11 <- solve(numDeriv::hessian(function(th) -sum(ll1_i(th)), o1$par))
  S1 <- numDeriv::jacobian(ll1_i, o1$par)
  f2 <- function(b, a) -sum(ll2_i(b, a))
  o2 <- stats::optim(th2_start, f2, a = a_hat, method = "BFGS", control = list(reltol = 1e-15, maxit = 5000))
  b <- o2$par
  V2 <- solve(numDeriv::hessian(f2, b, a = a_hat))
  H21 <- numDeriv::jacobian(function(av) numDeriv::grad(f2, b, a = matrix(av, J, K)), c(a_hat))
  S2 <- numDeriv::jacobian(function(bb) ll2_i(bb, a_hat), b)
  # Murphy & Topel (1985) 含兩步分數的交叉項（兩步用同一批人）
  C21 <- crossprod(S2, (S1 %*% S11)[, ia])
  Vc <- V2 + V2 %*% (H21 %*% S11[ia, ia] %*% t(H21) - C21 %*% t(H21) - H21 %*% t(C21)) %*% V2
  IF <- (S2 - (S1 %*% S11)[, ia] %*% t(H21)) %*% V2
  list(a_hat = a_hat, b = b, naive = sqrt(diag(V2)), corrected = sqrt(diag(Vc)), sandwich = sqrt(diag(crossprod(IF))))
}

test_that("cut() with a latent class covariate model matches the hand two-step estimator (Bakk & Kuha)", {
  skip_if_no_torch()
  skip_if_not_installed("numDeriv")
  torch::torch_set_num_threads(1L)
  g <- lca_gen()
  Z <- g$dat$Z
  N <- g$dat$N
  ll2_i <- function(gm, a) {
    lp <- outer(Z, c(0, gm[3:4])) + matrix(c(0, gm[1:2]), N, 3L, byrow = TRUE)
    lca_lse(lca_lc(g$Y, a) + lp - lca_lse(lp))
  }
  h <- lca_hand(g, ll2_i, c(0.3, -0.3, 1, -1))
  mk <- function(se) {
    eval(substitute(jaba_model({
      g0 ~ normal(0, 5, dim = K) |> fix(c(0, NA, NA))
      g1 ~ normal(0, 5, dim = K) |> fix(c(0, NA, NA))
      a ~ normal(0, 5, dim = c(J, K)) |> cut(se = SE)
      cls ~ categorical(logit = g0 + g1 * Z, dim = N) |> enumerate()
      y ~ bernoulli(logit = a[item, cls[person]])
    }), list(SE = se)))
  }
  mods <- cut_modules(mk("naive"), g$dat)
  m1_txt <- paste(deparse(mods$m1$expr), collapse = " ")
  expect_match(m1_txt, "categorical(cut_pi_cls, dim = N)", fixed = TRUE)
  expect_match(m1_txt, "cut_pi_cls ~ dirichlet(cut_alpha_cls)", fixed = TRUE)
  expect_false(grepl("g0|g1", m1_txt))
  expect_identical(mods$data1_extra$cut_alpha_cls, rep(1, 3))
  inits <- list(a = g$a0, g0 = c(0, 0.3, -0.3), g1 = c(0, 1, -1))
  for (se in c("naive", "corrected", "sandwich")) {
    f <- jaba_fit(mk(se), g$dat, method = "ml", inits = inits)
    expect_identical(f$modular$se, se)
    expect_lt(max(abs(matrix(f$modular$psi_hat$a, 6L, 3L) - h$a_hat)), 1e-4)
    expect_lt(max(abs(f$summary$mean - h$b)), 1e-4)
    expect_lt(max(abs(f$summary$sd / h[[se]] - 1)), 0.01)
  }
  # 標籤：第二步的類別定義沿用第一步（ψ 固定），第二步的眾數類別和第一步的交叉表以對角線為主
  post1 <- jaba_lca_classify(f)$post
  lp <- outer(Z, c(0, f$summary$mean[3:4])) + matrix(c(0, f$summary$mean[1:2]), N, 3L, byrow = TRUE)
  L2 <- lca_lc(g$Y, h$a_hat) + lp - lca_lse(lp)
  tab <- table(factor(max.col(post1), 1:3), factor(max.col(L2), 1:3))
  expect_true(all(apply(tab, 1, which.max) == 1:3))
  # 第二步隱含的類別比例和第一步的 π̂ 相差在 2 個 SE 以內（SE 用第一步 vcov 的 delta 法；review_r3b §3）
  f1 <- f$modular$stage1
  pi1 <- as.numeric(f1$report$cut_pi_cls)
  Jpi <- numDeriv::jacobian(function(p) as.numeric(f1$objective$env$program$par_list(p)$cut_pi_cls), as.numeric(f1$par))
  se_pi <- sqrt(diag(Jpi %*% f1$vcov %*% t(Jpi)))
  pi2 <- colMeans(exp(lp - lca_lse(lp)))
  expect_true(all(abs(pi2 - pi1) < 2 * se_pi))
  expect_gt(f$modular$entropy_r2, 0.6)
})

test_that("cut() with free class proportions and a distal outcome matches the hand two-step estimator", {
  skip_if_no_torch()
  skip_if_not_installed("numDeriv")
  torch::torch_set_num_threads(1L)
  g <- lca_gen(distal = TRUE, seed = 2L)
  g$dat$alpha_p <- rep(1, 3)
  D <- g$dat$D
  N <- g$dat$N
  # 第二步參數（自然尺度）：(log π2/π1, log π3/π1, mu1, mu2, mu3, s)
  ll2_i <- function(b, a) {
    pi <- exp(c(0, b[1:2]))
    lp <- matrix(log(pi / sum(pi)), N, 3L, byrow = TRUE)
    lca_lse(lca_lc(g$Y, a) + lp + sapply(1:3, function(c) dnorm(D, b[2 + c], abs(b[6]), log = TRUE)))
  }
  h <- lca_hand(g, ll2_i, c(0, 0, 0, 1, 2, 1))
  m <- jaba_model({
    p ~ dirichlet(alpha_p)
    a ~ normal(0, 5, dim = c(J, K)) |> cut(se = "corrected")
    mu ~ normal(0, 5, dim = K)
    s ~ half_normal(2)
    cls ~ categorical(p, dim = N) |> enumerate()
    y ~ bernoulli(logit = a[item, cls[person]])
    D ~ normal(mu[cls], s)
  })
  # p 已經是自由比例，模組 1 不換
  mods <- cut_modules(m, g$dat)
  expect_null(mods$data1_extra)
  expect_match(paste(deparse(mods$m1$expr), collapse = " "), "categorical(p, dim = N)", fixed = TRUE)
  f <- jaba_fit(m, g$dat, method = "ml", inits = list(a = g$a0, p = rep(1 / 3, 3), mu = c(0, 1, 2), s = 1))
  sm <- f$summary
  est <- sm$mean[sm$par %in% c("mu", "s")]
  expect_lt(max(abs(est - h$b[3:6])), 1e-4)
  expect_lt(max(abs(sm$sd[sm$par %in% c("mu", "s")] / h$corrected[3:6] - 1)), 0.01)
})

test_that("jaba_lca_classify gives the three-step ML (Vermunt 2010) inputs", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  g <- lca_gen(N = 400L, seed = 3L)
  g$dat$alpha_p <- rep(1, 3)
  m1 <- jaba_model({
    p ~ dirichlet(alpha_p)
    a ~ normal(0, 5, dim = c(J, K))
    cls ~ categorical(p, dim = N) |> enumerate()
    y ~ bernoulli(logit = a[item, cls[person]])
  })
  f1 <- jaba_fit(m1, g$dat, method = "ml", inits = list(a = g$a0, p = rep(1 / 3, 3)))
  cl <- jaba_lca_classify(f1)
  expect_length(cl$W, 400L)
  expect_equal(rowSums(cl$dmat), rep(1, 3), tolerance = 1e-12)
  expect_equal(cl$dmat, crossprod(cl$post, outer(cl$W, 1:3, "==") * 1) / colSums(cl$post), tolerance = 1e-12)
  d3 <- list(W = cl$W, dmat = cl$dmat, Z = g$dat$Z, N = 400L, K = 3L, pid = seq_len(400L))
  m3 <- jaba_model({
    g0 ~ normal(0, 5, dim = K) |> fix(c(0, NA, NA))
    g1 ~ normal(0, 5, dim = K) |> fix(c(0, NA, NA))
    cls ~ categorical(logit = g0 + g1 * Z, dim = N) |> enumerate()
    W ~ categorical(dmat[cls[pid], ])
  })
  f3 <- jaba_fit(m3, d3, method = "ml", inits = list(g0 = c(0, 0.3, -0.3), g1 = c(0, 1, -1)))
  Z <- g$dat$Z
  ll3 <- function(gm) {
    lp <- outer(Z, c(0, gm[3:4])) + matrix(c(0, gm[1:2]), 400L, 3L, byrow = TRUE)
    sum(lca_lse(lp - lca_lse(lp) + log(t(cl$dmat[, cl$W]))))
  }
  o3 <- stats::optim(c(0.3, -0.3, 1, -1), function(gm) -ll3(gm), method = "BFGS", control = list(reltol = 1e-15))
  expect_lt(max(abs(f3$summary$mean - o3$par)), 1e-4)
})

test_that("cut() with discrete latent variables gives clear errors for unsupported models", {
  dat <- list(y = rbinom(40, 1, 0.5), person = rep(1:20, 2), item = rep(1:2, each = 20), Z = rnorm(20), N = 20L, J = 2L, K = 2L)
  two <- jaba_model({
    a ~ normal(0, 5, dim = c(J, K)) |> cut()
    b ~ normal(0, 5, dim = c(J, K))
    g1 ~ normal(0, 5, dim = K)
    c1 ~ categorical(logit = g1 * Z, dim = N) |> enumerate()
    c2 ~ categorical(logit = g1 * Z, dim = N) |> enumerate()
    y ~ bernoulli(logit = a[item, c1[person]] + b[item, c2[person]])
  })
  expect_error(cut_modules(two, dat), "one discrete latent variable")
  in_prior <- jaba_model({
    a ~ normal(0, 5, dim = c(J, K)) |> cut()
    g1 ~ normal(0, 5, dim = K)
    cls ~ categorical(logit = g1 * Z + a[1, ], dim = N) |> enumerate()
    y ~ bernoulli(logit = a[item, cls[person]])
  })
  expect_error(cut_modules(in_prior, dat), "used in the distribution of `cls`")
})
