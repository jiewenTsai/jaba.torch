# 不屬於任何單位的資料（潛在變數已知的人的反應、直接讀外層參數的觀測值）也是三明治標準誤的一項。常態模式，手算對照

mvn_rows <- function(Y, M, V) {
  R <- chol(V)
  -(sum(log(diag(R))) + ncol(Y) / 2 * log(2 * pi)) - 0.5 * colSums(backsolve(R, t(Y - M), transpose = TRUE)^2)
}
num_scores <- function(f, x, h = 1e-4) {
  vapply(seq_along(x), \(k) { e <- replace(numeric(length(x)), k, h); (f(x + e) - f(x - e)) / (2 * h) }, numeric(length(f(x))))
}
hand_sandwich <- function(per, x) {
  H <- solve(optimHess(x, \(p) -sum(per(p)), control = list(ndeps = rep(1e-4, length(x)))))
  sqrt(diag(H %*% crossprod(num_scores(per, x)) %*% H))
}
quiet_fit <- function(...) suppressMessages(jaba_fit(..., threads = 1L))

test_that("method = \"laplace\": the responses of persons held by fix() count in the standard errors", {
  skip_if_not_installed("lumos")
  set.seed(5)
  N <- 120
  J <- 4
  id <- rep(1:N, J)
  th <- rnorm(N, 0, 1.2)
  y <- 1 + th[id] + rnorm(N * J, 0, 0.9)
  Y <- matrix(y, N)
  held <- 1:60
  m <- jaba_model({
    m ~ normal(0, 50); s ~ half_normal(50); e ~ half_normal(50)
    theta ~ normal(0, s, dim = N) |> fix(v)
    y ~ normal(m + theta[id], e, observed = TRUE)
  })
  per <- \(p) c(mvn_rows(Y[-held, ], p[1], exp(2 * p[2]) + diag(exp(2 * p[3]), J)), dnorm(Y[held, ], p[1] + th[held], exp(p[3]), log = TRUE))
  f <- quiet_fit(m, list(N = N, id = id, y = y, v = replace(rep(NA_real_, N), held, th[held])), method = "laplace")
  p <- lumos::lumos_pack(f$par)
  expect_lt(max(abs(colSums(num_scores(per, p)))), 0.05)
  expect_equal(unname(f$se), hand_sandwich(per, p), tolerance = 1e-3)
  # as_data = TRUE：固定值也是 s 的資料，每個值一項
  m$expr[[5L]][[3L]]$as_data <- TRUE
  per2 <- \(p) c(per(p), dnorm(th[held], 0, exp(p[2]), log = TRUE))
  f <- quiet_fit(m, list(N = N, id = id, y = y, v = replace(rep(NA_real_, N), held, th[held])), method = "laplace")
  p <- lumos::lumos_pack(f$par)
  expect_lt(max(abs(colSums(num_scores(per2, p)))), 0.05)
  expect_equal(unname(f$se), hand_sandwich(per2, p), tolerance = 1e-3)
})

test_that("method = \"laplace\": observations that read outer parameters only count in the standard errors", {
  skip_if_not_installed("lumos")
  set.seed(6)
  N <- 80
  J <- 4
  id <- rep(1:N, J)
  y <- 1 + rnorm(N, 0, 1.2)[id] + rnorm(N * J, 0, 0.9)
  z <- rnorm(150, 1, 0.9)
  X <- matrix(rnorm(80, 1), 40, 2)
  X[, 2] <- 0.6 * X[, 1] + 0.8 * X[, 2]
  Y <- matrix(y, N)
  S <- matrix(c(1, 0.5, 0.5, 1.5), 2)
  m <- jaba_model({
    m ~ normal(0, 50); s ~ half_normal(50); e ~ half_normal(50)
    theta ~ normal(0, s, dim = N) |> quadrature()
    y ~ normal(m + theta[id], e, observed = TRUE)
    z ~ normal(m, e, observed = TRUE)
    mu ~ normal(0, 50, dim = 2)
    X ~ multi_normal(mu, cov = S, dim = 40, observed = TRUE)
  })
  per <- \(p) c(mvn_rows(Y, p[1], exp(2 * p[2]) + diag(exp(2 * p[3]), J)), dnorm(z, p[1], exp(p[3]), log = TRUE), mvn_rows(X, rep(p[4:5], each = 40), S))
  f <- quiet_fit(m, list(N = N, id = id, y = y, z = z, X = X, S = S), method = "laplace")
  p <- lumos::lumos_pack(f$par)
  expect_lt(max(abs(colSums(num_scores(per, p)))), 0.05)
  expect_equal(unname(f$se), hand_sandwich(per, p), tolerance = 1e-3)
  # 每個單位的分數：這些列另外列出，全部加起來是 0
  g <- quiet_fit(m, list(N = N, id = id, y = y, z = z, X = X, S = S), method = "mml")
  cw <- jaba_casewise(g)
  expect_identical(nrow(cw$scores_outside), 190L)
  expect_true(all(c("z[1]", "z[150]", "X[40]") %in% rownames(cw$scores_outside)))
  expect_lt(max(abs(colSums(cw$scores) + colSums(cw$scores_outside))), 0.05)
  expect_gt(abs(sum(cw$scores[, 1])), 1)
  expect_equal(colSums(cw$scores_centred), 0 * colSums(cw$scores), tolerance = 1e-8)
})

test_that("jaba_cut(se = \"sandwich\") counts observations that belong to no unit, in one or both stages", {
  skip_if_not_installed("lumos")
  set.seed(31)
  N <- 200
  J <- 3
  p <- rep(1:N, J)
  i <- rep(1:J, each = N)
  x <- rnorm(N)
  y <- (0.6 * x + rnorm(N, 0, 0.9))[p] + c(-0.5, 0.2, 0.6)[i] + rnorm(N * J, 0, 0.7)
  z <- rnorm(60, 0.6, 1)       # 只在第二步
  k <- rnorm(90)
  w <- rnorm(90, 0.2 + 0.4 * k, 1.3)   # 讀切斷的 b[2] 與沒有切斷的 h：兩步都有
  Y <- matrix(y, N)
  zero <- numeric(60)
  # w 讀 b[2] 而不讀潛在變數，所以它定住原點，第一步的平均數自由
  # 第一步：b、ds、潛在變數的 SD、h 與平均數；第二步：b0、g、sw、h，b 與 ds 固定。w 的兩個模組用同一個殘差 SD（1）
  one <- \(v) c(mvn_rows(Y, matrix(v[J + 4] + v[1:J], N, J, byrow = TRUE), exp(2 * v[J + 2]) + diag(exp(2 * v[J + 1]), J)), zero,
    dnorm(w, v[2] + v[J + 3] * k, 1, log = TRUE))
  two <- \(q, v) c(mvn_rows(Y, outer(q[1] + q[2] * x, v[1:J], `+`), exp(2 * q[3]) + diag(exp(2 * v[J + 1]), J)), dnorm(z, q[2], 1, log = TRUE),
    dnorm(w, v[2] + q[4] * k, 1, log = TRUE))
  fit <- \(f, x0) optim(x0, \(v) -sum(f(v)), method = "L-BFGS-B", lower = -3, upper = 3, control = list(factr = 10, maxit = 999))$par
  v <- fit(one, c(colMeans(Y), 0, 0, 0, 0))
  q <- fit(\(q) two(q, v), c(0, 0.5, 0, 0))
  V1 <- solve(optimHess(v, \(v) -sum(one(v))))
  V2 <- solve(optimHess(q, \(q) -sum(two(q, v))))
  h <- 1e-3
  C <- vapply(seq_along(v), \(j) { e <- replace(0 * v, j, h)
    colSums(num_scores(\(q) two(q, v + e), q) - num_scores(\(q) two(q, v - e), q)) / (2 * h) }, 0 * q)
  if1 <- num_scores(one, v) %*% V1
  hand <- sqrt(colSums(((num_scores(\(q) two(q, v), q) + if1 %*% t(C)) %*% V2)^2))
  m <- jaba_model({
    b ~ normal(0, 50, dim = J) |> cut()
    ds ~ half_normal(50) |> cut()
    b0 ~ normal(0, 50); g ~ normal(0, 50); sw ~ half_normal(50); h ~ normal(0, 50)
    theta ~ normal(b0 + g * x, sw, dim = N) |> quadrature()
    y ~ normal(b[i] + theta[p], ds, observed = TRUE)
    z ~ normal(g, 1, observed = TRUE)
    w ~ normal(b[2] + h * k, 1, observed = TRUE)
  })
  d <- list(N = N, J = J, p = p, i = i, x = x, y = y, z = z, w = w, k = k)
  f <- suppressMessages(jaba_cut(m, d, se = "sandwich", threads = 1L))
  expect_equal(unname(lumos::lumos_pack(f$stage2$par)), q, tolerance = 1e-3)
  expect_equal(unname(f$se), hand, tolerance = 5e-3)
  expect_setequal(f$outside, c("z", "w"))
  expect_match(paste(capture.output(print(f)), collapse = " "), "`w`.*which belong to no unit")
  # cut(from = ) 選到 w 的全部的列：第一步的 w 換了名稱，結果相同
  m$expr[[2L]] <- quote(b ~ normal(0, 50, dim = J) |> cut(from = c(y, w[k > -99])))
  g <- suppressMessages(jaba_cut(m, d, se = "sandwich", threads = 1L))
  expect_equal(g$se, f$se, tolerance = 1e-6)
})

test_that("rows chosen by cut(from = y[condition]) are matched with their rows in stage 2", {
  c1 <- list(scores = matrix(1, 2, 1), scores_outside = matrix(2:3, dimnames = list(c("w_from[1]", "w_from[2]"), NULL)), bayes = FALSE)
  c2 <- list(scores = matrix(5, 2, 1), scores_outside = matrix(6:8, dimnames = list(c("w[1]", "w[2]", "w[3]"), NULL)), bayes = FALSE)
  s <- jaba.torch:::cut_scores(c1, c2, list(w_from = c("w[1]", "w[3]")))
  at <- match(c("w[1]", "w[2]", "w[3]"), rownames(s$s1))
  expect_equal(s$s1[at, 1], c(2, 0, 3), ignore_attr = TRUE)
  expect_equal(s$s2[at, 1], c(6, 7, 8), ignore_attr = TRUE)
  expect_identical(s$outside, "w")
})
