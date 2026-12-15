# 第九輪（plans/science/spec_B.md）：ELGM 外層稀疏格點的層級 k 與 log_ml 的誤差估計（B 格，LSAT7 2PL 貝氏，外層 10 維）。
# 參考值是科學組第三輪的 IS（t5 提議，20 萬次，Pareto k 0.369）：log_ml -2682.1147（MCSE 0.0021），a 的後驗平均與 SD。
# 區間照 spec_B §4.3：k = 1 到 3 的誤差和 Laplace 同階（Bilodeau, Stringer & Tang, JASA, Theorem 1），
# 所以 k = 3 用區間而不是單邊門檻，誤差突然變了也會被抓到
test_that("ELGM level 3 and 4 on LSAT7 match the IS reference within the frozen intervals", {
  # 這條測的是固定外層形狀下的機制（後端標籤、格點層級、點數警告），不是分層，所以關掉 ELGM 的 INLA 慣例（TD68）
  withr::local_options(jaba.torch.auto_psi = FALSE)
  skip_if_no_torch()
  skip_on_cran()
  skip_if_not_installed("mirt")
  Y <- mirt::expand.table(mirt::LSAT7)
  N <- nrow(Y); J <- ncol(Y)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, J = J, person = g$person, item = g$item, y = as.vector(as.matrix(Y)))
  m <- jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    d ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  is_lml <- -2682.1147
  is_mean <- c(1.00160, 1.06905, 1.60886, 0.79229, 0.75987)
  is_sd <- c(0.17231, 0.16588, 0.28581, 0.13190, 0.14281)
  a_rows <- function(f) f$summary_orig[seq_len(J), ]
  f3 <- suppressWarnings(jaba_fit(m, dat, method = "elgm", control = list(elgm_check = TRUE)))
  expect_identical(f3$elgm_diag$k, 3L)  # 外層 10 維，預設維持 3
  d3 <- f3$log_normconst - is_lml
  expect_gt(d3, -0.030); expect_lt(d3, -0.010)
  r3 <- a_rows(f3)$sd / is_sd
  expect_true(all(r3 > 0.93 & r3 < 0.97))
  expect_lt(max(abs(a_rows(f3)$mean - is_mean) / is_sd), 0.1)
  # k = 3 對 k = 4 的差：第三輪量到 -9.256e-3，科學組重算 -0.0092
  expect_gt(f3$elgm_diag$log_ml_check, -0.015); expect_lt(f3$elgm_diag$log_ml_check, -0.004)
  f4 <- suppressWarnings(jaba_fit(m, dat, method = "elgm", k = 4L))
  d4 <- f4$log_normconst - is_lml
  expect_gt(d4, -0.015); expect_lt(d4, -0.004)
  r4 <- a_rows(f4)$sd / is_sd
  expect_true(all(r4 > 0.95 & r4 < 1.02))
  expect_lt(max(abs(a_rows(f4)$mean - is_mean) / is_sd), 0.05)
  expect_true(is.na(f4$elgm_diag$log_ml_check))
})

test_that("ELGM uses level 3 by default, also with at most 6 outer parameters", {
  # 這條測的是固定外層形狀下的機制（後端標籤、格點層級、點數警告），不是分層，所以關掉 ELGM 的 INLA 慣例（TD68）
  withr::local_options(jaba.torch.auto_psi = FALSE)
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  Y <- mirt::expand.table(mirt::LSAT7)[, 1:3]
  N <- nrow(Y); J <- 3L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, J = J, person = g$person, item = g$item, y = as.vector(as.matrix(Y)))
  m <- jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    d ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  f <- suppressWarnings(jaba_fit(m, dat, method = "elgm"))
  # 第十輪使用者決定（plans/science/results_D2_k3.md）：J = 3 時 k = 4 沒有比 k = 3 準，預設回到 k = 3（73 點）
  expect_identical(f$elgm_diag$k, 3L)
  expect_identical(f$elgm_diag$n_nodes, 73L)
  expect_output(print(f), "k = 3 was too low by 0.022 on average at N = 300 and 0.041 at N = 1000")
})
