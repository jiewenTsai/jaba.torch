# Louis 的閉式局部導數（dbern_logit、dtppcm）。TE88、TE90 兩次出現同一個錯：閉式路徑從未觸發，結果仍對
# （退回一般路徑），測試看不出來。所以這裡每一條都同時驗兩件事：(1) 走到（或刻意不走）閉式路徑，用 jit_debug
# 的訊息判斷 (2) Louis 和穿過 θ 求積的 AD 批次 Hessian（jaba.torch.louis = FALSE）的 fn、gr 一致（TE106 後補）

louis_paths <- function(m, dat, points = 3L, adaptive = FALSE, jit = FALSE) {
  mk <- function(louis) {
    withr::local_options(jaba.torch.louis = louis, jaba.torch.jit = jit)
    as_objective(m, dat, points = points, adaptive = adaptive, he_mode = "none")
  }
  o_l <- mk(TRUE)
  o_a <- mk(FALSE)
  p <- o_l$par + seq(-0.05, 0.05, length.out = length(o_l$par))
  msgs <- character()
  ev <- function(o, louis) {
    withr::local_options(jaba.torch.louis = louis, jaba.torch.jit = jit, jaba.torch.jit_debug = louis)
    withCallingHandlers(list(f = o$fn(p), g = as.numeric(o$gr(p))), message = function(cm) {
      if (louis) msgs <<- c(msgs, conditionMessage(cm))
      invokeRestart("muffleMessage")
    })
  }
  l <- ev(o_l, TRUE)
  a <- ev(o_a, FALSE)
  list(dfn = abs(l$f - a$f), dgr = max(abs(l$g - a$g)), msgs = msgs, f = l$f, g = l$g)
}
n_closed <- function(msgs, dist) sum(grepl(paste0("louis: ", dist, " closed form"), msgs))

test_that("dbern_logit closed form is taken and agrees with AD (eta = rest - u[idx])", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(11)
  N <- 40L; J <- 4L; Rr <- 6L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  g$rater <- sample.int(Rr, nrow(g), replace = TRUE)
  y <- rbinom(nrow(g), 1, plogis(rnorm(N)[g$person] - rnorm(J)[g$item] - rnorm(Rr, 0, 0.5)[g$rater]))
  dat <- list(y = y, person = g$person, item = g$item, rater = g$rater, N = N, J = J, Rr = Rr)
  m <- jaba({
    b ~ normal(0, 3, dim = J)
    sd_r ~ pc_sd(2, 0.01)
    s ~ normal(0, sd_r, dim = Rr) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] - b[item] - s[rater])
  })
  o <- louis_paths(m, dat)
  expect_gt(n_closed(o$msgs, "dbern_logit"), 0L)
  expect_lt(o$dfn, 1e-8)
  expect_lt(o$dgr, 1e-7)
})

test_that("dbern_logit closed form is taken when u enters with + (eta linear in every laplace() access)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(12)
  N <- 40L; J <- 4L; Tt <- 5L
  g <- expand.grid(person = seq_len(N), item = seq_len(J), occ = seq_len(Tt))
  y <- rbinom(nrow(g), 1, plogis(rnorm(N)[g$person] + rnorm(Tt, 0, 0.4)[g$occ] - rnorm(J)[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, occ = g$occ, N = N, J = J, Tt = Tt)
  # 型 c 的寫法：tau 以加號進入、不在最後一項。TE116 前閉式只接 eta = 其餘 − u[idx]，這裡會退回一般路徑；
  # 推廣到 eta 對每筆取值線性之後要走閉式
  m <- jaba({
    b ~ normal(0, 3, dim = J)
    sd_t ~ pc_sd(2, 0.01)
    tau ~ normal(0, sd_t, dim = Tt) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] + tau[occ] - b[item])
  })
  o <- louis_paths(m, dat)
  expect_gt(n_closed(o$msgs, "dbern_logit"), 0L)
  expect_lt(o$dfn, 1e-8)
  expect_lt(o$dgr, 1e-7)
})

test_that("dbern_logit closed form with two laplace() effects in the leading part (the TE88 case)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(13)
  N <- 40L; J <- 4L; Rr <- 6L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  g$rater <- sample.int(Rr, nrow(g), replace = TRUE)
  y <- rbinom(nrow(g), 1, plogis(rnorm(N)[g$person] - rnorm(J)[g$item] - rnorm(Rr, 0, 0.5)[g$rater]))
  dat <- list(y = y, person = g$person, item = g$item, rater = g$rater, N = N, J = J, Rr = Rr)
  # 兩個 laplace() 效果：TE88 的錯是舊閉式只算最後一筆取值。推廣後每筆取值各有係數（−1、−1），要走閉式且和 AD 一致
  m <- jaba({
    sd_b ~ pc_sd(2, 0.01)
    sd_r ~ pc_sd(2, 0.01)
    b ~ normal(0, sd_b, dim = J) |> laplace()
    s ~ normal(0, sd_r, dim = Rr) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] - b[item] - s[rater])
  })
  o <- louis_paths(m, dat)
  expect_gt(n_closed(o$msgs, "dbern_logit"), 0L)
  expect_lt(o$dfn, 1e-8)
  expect_lt(o$dgr, 1e-7)
})

test_that("dtppcm closed form (cut and disc = exp(.) random) is taken and agrees with AD", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(14)
  n_person <- 60L; n_item <- 4L
  log_a0 <- matrix(rnorm(n_item * 3, 0, 0.3), n_item, 3)
  b0 <- matrix(rnorm(n_item * 3, rep(c(-1, 0, 1), each = n_item), 0.5), n_item, 3)
  theta0 <- rnorm(n_person)
  person <- rep(seq_len(n_person), times = n_item)
  item <- rep(seq_len(n_item), each = n_person)
  y <- vapply(seq_along(person), \(r) {
    lg <- c(0, cumsum(exp(log_a0[item[r], ]) * (theta0[person[r]] - b0[item[r], ])))
    sample.int(4, 1, prob = exp(lg - max(lg)))
  }, integer(1))
  dat <- list(y = y, person = person, item = item, n_person = n_person, n_item = n_item)
  m <- jaba_model({
    mu_a ~ normal(0, 1)
    sigma_a ~ half_normal(1)
    mu_b ~ normal(0, 3, dim = 3)
    sigma_b ~ half_normal(2)
    log_a ~ normal(mu_a, sigma_a, dim = c(n_item, 3)) |> laplace()
    b ~ normal(mu_b, sigma_b, dim = c(n_item, 3)) |> laplace()
    theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 3)
    y ~ partial_credit(theta[person], b[item, ], disc = exp(log_a[item, ]))
  })
  o <- louis_paths(m, dat)
  expect_gt(n_closed(o$msgs, "dtppcm"), 0L)
  expect_lt(o$dfn, 1e-8)
  expect_lt(o$dgr, 1e-7)
})

test_that("Louis under the lumos tape matches eager Louis, with adaptive (frozen) centres", {
  skip_if_no_torch()
  skip_if_not(exists("lumos_tape", asNamespace("lumos")), "lumos has no tape")
  torch::torch_set_num_threads(1L)
  set.seed(15)
  N <- 40L; J <- 4L; Rr <- 6L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  g$rater <- sample.int(Rr, nrow(g), replace = TRUE)
  y <- rbinom(nrow(g), 1, plogis(rnorm(N)[g$person] - rnorm(J)[g$item] - rnorm(Rr, 0, 0.5)[g$rater]))
  dat <- list(y = y, person = g$person, item = g$item, rater = g$rater, N = N, J = J, Rr = Rr)
  m <- jaba({
    b ~ normal(0, 3, dim = J)
    sd_r ~ pc_sd(2, 0.01)
    s ~ normal(0, sd_r, dim = Rr) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] - b[item] - s[rater])
  })
  e <- louis_paths(m, dat, adaptive = TRUE, jit = FALSE)
  t <- louis_paths(m, dat, adaptive = TRUE, jit = "tape")
  expect_true(any(grepl("jaba.torch tape: .* check TRUE", t$msgs)))
  expect_lt(abs(e$f - t$f), 1e-8)
  expect_lt(max(abs(e$g - t$g)), 1e-7)
  # tape 下 Louis 和 AD 也一致
  expect_lt(t$dfn, 1e-8)
  expect_lt(t$dgr, 1e-7)
})

test_that("dbern_logit closed form with a scalar laplace() effect, data and theta coefficients (type c shape)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(16)
  N <- 40L; J <- 4L; Tt <- 4L
  g <- expand.grid(person = seq_len(N), item = seq_len(J), occ = seq_len(Tt))
  tt <- (seq_len(Tt) - 1) / (Tt - 1)
  y <- rbinom(nrow(g), 1, plogis(rnorm(N)[g$person] * (1 + 0.5 * tt[g$occ]) + 0.8 * tt[g$occ] +
    rnorm(Tt, 0, 0.3)[g$occ] - rnorm(J)[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, occ = g$occ, tt = tt, N = N, J = J, Tt = Tt)
  # gam 是純量、只以名字出現（TE116 前 Louis 遇到它就整個放棄）；係數 tt[occ] 是資料；c 乘在 θ 上，留在外層
  m <- jaba({
    c1 ~ normal(0, 1)
    sd_t ~ pc_sd(2, 0.01)
    gam ~ normal(0, 3) |> laplace()
    b ~ normal(0, 3, dim = J) |> laplace()
    tau ~ normal(0, sd_t, dim = Tt) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] + c1 * theta[person] * tt[occ] + gam * tt[occ] + tau[occ] - b[item])
  })
  o <- louis_paths(m, dat)
  expect_gt(n_closed(o$msgs, "dbern_logit"), 0L)
  expect_lt(o$dfn, 1e-8)
  expect_lt(o$dgr, 1e-7)
  o2 <- louis_paths(m, dat, adaptive = TRUE, jit = "tape")
  expect_lt(o2$dfn, 1e-8)
  expect_lt(o2$dgr, 1e-7)
})

test_that("dbern_logit closed form is refused when a laplace() effect enters nonlinearly", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(17)
  N <- 40L; J <- 4L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1, plogis(exp(rnorm(J, 0, 0.3))[g$item] * rnorm(N)[g$person] - rnorm(J)[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, N = N, J = J)
  # la 進 exp()：不是線性，要走一般 Louis 路徑，結果仍和 AD 一致
  m <- jaba({
    sd_a ~ pc_sd(1, 0.01)
    la ~ normal(0, sd_a, dim = J) |> laplace()
    b ~ normal(0, 3, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = exp(la[item]) * theta[person] - b[item])
  })
  o <- louis_paths(m, dat)
  expect_equal(n_closed(o$msgs, "dbern_logit"), 0L)
  expect_lt(o$dfn, 1e-8)
  expect_lt(o$dgr, 1e-7)
})
