# cut(from =)（jaba.torch 任務 2，TD28；jaba 沒有）：模組 1 只用 from 指定的觀測與列
# lab/jaba_torch/eng_U1_cut_from.md；完整驗證在 lab/jaba_torch/u1_from_check.R
from_data <- function() {
  set.seed(7)
  j_op <- 4
  n_cal <- 120
  n <- 2 * n_cal
  a0 <- exp(rnorm(j_op, 0, 0.25))
  d0 <- rnorm(j_op)
  th <- rnorm(n)
  g <- expand.grid(person = seq_len(n), item = seq_len(j_op))
  y_op <- rbinom(nrow(g), 1, plogis(a0[g$item] * th[g$person] + d0[g$item]))
  pp <- n_cal + seq_len(n_cal)
  list(y_op = y_op, person = g$person, item = g$item, y_pi = rbinom(n_cal, 1, plogis(1.5 * th[pp] - 1)), pp = pp,
    n = n, j_op = j_op, cohort = ifelse(g$person <= n_cal, 1, 2))
}

test_that("cut(from = y[rows]) estimates the cut parameters from those rows only", {
  dat <- from_data()
  m_from <- jaba_model({
    a ~ lognormal(0, 1, dim = j_op) |> cut(se = "corrected", from = y_op[cohort == 1])
    d ~ normal(0, 3, dim = j_op) |> cut()
    aj ~ lognormal(0, 1)
    dj ~ normal(0, 3)
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y_op ~ bernoulli(logit = a[item] * theta[person] + d[item])
    y_pi ~ bernoulli(logit = aj * theta[pp] + dj)
  })
  m_2pl <- jaba_model({
    a ~ lognormal(0, 1, dim = j_op)
    d ~ normal(0, 3, dim = j_op)
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y_op ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  keep <- dat$cohort == 1
  dat_cal <- list(y_op = dat$y_op[keep], person = dat$person[keep], item = dat$item[keep], n = 120, j_op = dat$j_op)
  fit <- suppressMessages(jaba(m_from, data = dat, method = "ml"))
  fit_cal <- suppressMessages(jaba(m_2pl, data = dat_cal, method = "ml"))
  pick <- function(p) p[grepl("^(a|d)(\\[|$)", names(p))]
  expect_lt(max(abs(pick(fit$modular$stage1$par) - pick(fit_cal$par))), 1e-6)
  expect_equal(fit$modular$from$sources$n_rows, sum(keep))
  out <- utils::capture.output(print(fit))
  expect_true(any(grepl("module 1 uses only: y_op\\[cohort == 1\\]", out)))
})

test_that("cut(from =) stops on sources that cannot estimate the cut parameters", {
  dat <- from_data()
  base <- quote({
    a ~ lognormal(0, 1, dim = j_op) |> cut(se = "naive", from = FROM)
    d ~ normal(0, 3, dim = j_op) |> cut()
    aj ~ lognormal(0, 1)
    dj ~ normal(0, 3)
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y_op ~ bernoulli(logit = a[item] * theta[person] + d[item])
    y_pi ~ bernoulli(logit = aj * theta[pp] + dj)
  })
  with_from <- function(f) {
    structure(list(expr = do.call(substitute, list(base, list(FROM = f))), env = globalenv()), class = "jaba_dsl")
  }
  expect_error(jaba(with_from(quote(y_pi)), data = dat, method = "ml"), "does not use the cut")
  expect_error(jaba(with_from(quote(y_op[cohort == 3])), data = dat, method = "ml"), "at least one TRUE")
  expect_error(jaba(with_from(quote(y_zz)), data = dat, method = "ml"), "not in `data`")
})
