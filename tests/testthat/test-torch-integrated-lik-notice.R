# method = "ml" 時 laplace() 變數的分配沒有外層參數：結果是 integrated likelihood，發訊息（12-15 工程組交叉審查）。
# 標準化的 normal(0, 1)（非中心化隨機效果）與依賴外層 SD 的隨機效果不發；method = "map" 不發
test_that("ml with a fixed-distribution laplace() variable says it is an integrated likelihood", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(1)
  N <- 60L
  J <- 5L
  g <- expand.grid(p = seq_len(N), i = seq_len(J))
  dat <- list(y = rbinom(nrow(g), 1, 0.5), p = g$p, i = g$i, N = N, J = J)
  m1 <- jaba_model({
    mu ~ normal(0, 5)
    s ~ pc_sd(1, 0.01)
    b ~ normal(0, 3, dim = J) |> laplace()
    z ~ normal(0, 1, dim = N) |> laplace()
    y ~ bernoulli(logit = mu + s * z[p] + b[i])
  })
  m2 <- jaba_model({
    mu ~ normal(0, 5)
    s ~ pc_sd(1, 0.01)
    u ~ normal(0, s, dim = N) |> laplace()
    y ~ bernoulli(logit = mu + u[p])
  })
  msgs <- function(expr) {
    out <- character()
    withCallingHandlers(suppressWarnings(expr), message = function(e) {
      out <<- c(out, conditionMessage(e))
      invokeRestart("muffleMessage")
    })
    out
  }
  m_ml <- msgs(jaba_fit(m1, dat, method = "ml"))
  hit <- grep("integrated likelihood", m_ml, value = TRUE)
  expect_length(hit, 1L)
  expect_match(hit, "`b`")
  expect_false(grepl("`z`", hit))
  expect_false(any(grepl("integrated likelihood", msgs(jaba_fit(m2, dat, method = "ml")))))
  expect_false(any(grepl("integrated likelihood", msgs(jaba_fit(m1, dat, method = "map")))))
})
