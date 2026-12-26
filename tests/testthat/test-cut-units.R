# jaba_cut()：兩步之間的原點與單位（R/cut_units.R）
#   1. 逐列的對數密度（cut_logdens）對照 jaba.ir 的 ir_logjoint()
#   2. 對照手算的兩步估計與修正的標準誤
#   3. 32 個模式對照 jaba.rtmb（96923b3）的估計、標準誤與加的參數
#   4. 停下來的情形與印出來的說明

test_that("the row densities that find the origin and the unit agree with ir_logjoint()", {
  set.seed(1)
  N <- 12
  z <- rnorm(N)
  d <- list(N = N, z = z, id = 1:N, yn = rnorm(N), yp = rexp(N) + 0.1, y01 = rep(0:1, 6), yk = rep(1:4, 3), yc = rpois(N, 2) * rep(0:1, 6),
    yu = runif(N, 0.1, 0.9), y5 = rep(0:5, 2), ym = matrix(rnorm(2 * N), N), S0 = diag(2), wa = rep(1, 4))
  m <- jaba_model({
    s ~ half_normal(2)
    b ~ normal(0, 2)
    k ~ normal(0, 2, dim = c(2, 3)) |> ordered(axis = 2)
    th ~ normal(b * z, s, dim = N)
    tt ~ normal(b, 1, lower = -1, upper = 4)
    M ~ normal(0, 1, dim = c(N, 2))
    W ~ dirichlet(wa, dim = N)
    S ~ inv_wishart(5, S0)
    eta <- th[id] * b + 0.1 * tt
    yn ~ normal(eta, s, observed = TRUE)
    yn1 ~ student_t(4, eta, s, observed = TRUE)
    yn2 ~ logistic(eta, s, observed = TRUE)
    yp ~ lognormal(eta, s, observed = TRUE)
    yp1 ~ gamma(s, 2 / exp(eta), observed = TRUE)
    yp2 ~ exponential(exp(eta), observed = TRUE)
    yp3 ~ weibull(s, exp(eta), observed = TRUE)
    yp4 ~ inv_gamma(s, exp(eta), observed = TRUE)
    yu ~ beta(exp(eta), s, observed = TRUE)
    y01 ~ bernoulli(logit = eta, observed = TRUE)
    y02 ~ bernoulli(pnorm(eta), observed = TRUE)
    y03 ~ bernoulli(0.1 + 0.9 * plogis(eta), observed = TRUE)
    y5 ~ binomial(5, logit = eta, observed = TRUE)
    y6 ~ binomial(5, plogis(eta) * 0.9, observed = TRUE)
    yc ~ poisson(log = eta, observed = TRUE)
    yc1 ~ poisson(s + exp(eta), observed = TRUE)
    yc2 ~ negative_binomial(mu = exp(eta), phi = s, observed = TRUE)
    yc3 ~ zero_inflated_poisson(mu = exp(eta), zi = 0.2, observed = TRUE)
    yk ~ ordered_logistic(eta, k[1, ], observed = TRUE)
    yk1 ~ ordered_probit(eta, k[2, ], observed = TRUE)
    yk2 ~ partial_credit(eta, k[1, ], disc = s, observed = TRUE)
    ya ~ shash(eta, s, 0.3, 1.2, observed = TRUE)
    yb ~ double_exponential(eta, s, observed = TRUE)
    yd ~ asymmetric_laplace(eta, s, 0.3, observed = TRUE)
    yv ~ beta_proportion(plogis(eta), s, observed = TRUE)
    ye ~ loglik(-eta^2 * s, observed = TRUE)
    yg ~ categorical(W[id, ], observed = TRUE)
    ym ~ multi_normal(M[id, ], S, observed = TRUE)
  })
  for (v in c("yn1", "yn2", "ya", "yb", "yd", "ye")) d[[v]] <- d$yn
  for (v in c("yp1", "yp2", "yp3", "yp4")) d[[v]] <- d$yp
  d$y02 <- d$y03 <- d$y01
  d$y6 <- d$y5
  d$yc1 <- d$yc2 <- d$yc3 <- d$yc
  d$yk1 <- d$yk2 <- d$yg <- d$yk
  d$yv <- d$yu
  d <- d[names(d) %in% all.vars(m$expr)]
  ir <- jaba.ir::ir_compile(jaba.ir::dsl_translate(m, d)$code, d)
  dist <- vapply(ir$decls, \(e) if (e$type == "stoch") e$dist else "", "")[ir$row_decl]
  rows <- which(ir$row_stoch)
  # 沒有收錄的分配（只當外層參數的先驗）不比
  other <- setdiff(dist[rows], names(cut_logdens))
  expect_setequal(other, c("ddirch", "dinvwish"))
  known <- !dist[rows] %in% other
  pr <- list(ir = ir, eval = cut_eval_plan(ir, rows))
  # 省略的常數項在相減時消掉
  one <- list(s = 0.8, b = 0.5, k = rbind(c(-1, 0, 0.7), c(-2, 0.1, 1.5)), M = cbind(z, 1), W = matrix(0.25, N, 4), S = diag(2) + 0.4, th = z, tt = 0.4)
  two <- list(s = 1.7, b = -0.9, k = rbind(c(-0.4, 0.3, 2), c(-1, -0.2, 0.4)), M = cbind(1, z / 2), W = cbind(rep(0.1, N), 0.2, 0.3, 0.4), S = 2 * diag(2) - 0.6, th = 0.5 - z, tt = 3)
  full <- \(v) utils::modifyList(ir$values, v)
  mine <- cut_eval(pr, full(one))[rows] - cut_eval(pr, full(two))[rows]
  ref <- jaba.ir::ir_logjoint(ir, one, by = "row")
  off <- mine - (ref$logdens - jaba.ir::ir_logjoint(ir, two, by = "row")$logdens)
  expect_lt(max(abs(off[known])), 1e-8)
  expect_gt(length(unique(dist[rows][known])), 20)
})

# ---- 手算的兩步估計 ----
cu_hand <- local({
  set.seed(6)
  N <- 250
  J <- 5
  d <- list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N), x = rnorm(N))
  th <- 0.6 * d$x + rnorm(N)
  d$y <- rbinom(N * J, 1, plogis(th[d$p] - c(-1, -0.4, 0, 0.5, 1)[d$i]))
  yw <- matrix(d$y, N)
  tg <- seq(-9, 9, 0.05)
  # 對數概似：斜率 a、截距 -b，theta 的平均數 m 與 SD s
  ll <- function(a, b, m, s, keep = seq_len(N)) {
    e <- sweep(outer(tg, a), 2, b)
    p <- yw %*% t(plogis(e, log.p = TRUE)) + (1 - yw) %*% t(plogis(-e, log.p = TRUE))
    sum(log(rowSums(exp(p) * t(dnorm(outer(tg, rep_len(m, N), "-"), 0, s))) * 0.05)[keep])
  }
  best <- function(p, f) {
    for (k in 1:2) p <- optim(p, f, method = "BFGS", control = list(reltol = 1e-14, maxit = 500))$par
    p
  }
  # n1、n2 是兩步的負對數概似；cut：第一步的參數裡第二步要用的。回傳估計與修正的標準誤
  two <- function(n1, start1, n2, start2, cut) {
    s1 <- best(start1, n1)
    s2 <- best(start2, \(v) n2(v, s1[cut]))
    q <- seq_along(s2)
    h1 <- solve(optimHess(s1, n1))[cut, cut]
    h2 <- optimHess(c(s2, s1[cut]), \(v) n2(v[q], v[-q]))
    v2 <- solve(h2[q, q])
    cross <- v2 %*% h2[q, -q]
    list(cut = s1[cut], est = s2, se = sqrt(diag(v2 + cross %*% h1 %*% t(cross))))
  }
  list(d = d, ll = ll, two = two)
})
cu_model <- function(...) eval(bquote(jaba_model({ ..(as.list(substitute(list(...)))[-1]) }), splice = TRUE))
cu_fit <- function(m, d, ...) suppressMessages(jaba_cut(m, d, threads = 1L, ...))
# 估計與標準誤，SD 與倍數在 log 尺度
cu_est <- \(f) unname(lumos::lumos_pack(f$stage2$par))

test_that("fixed or known difficulties set the origin: estimates and corrected SEs equal the hand two-step", {
  skip_if_no_torch()
  h <- cu_hand
  x <- h$d$x
  one <- rep(1, 5)
  for (fixed in list(c(0, NA, NA, NA, NA), c(0.5, 1, NA, NA, NA))) {
    free <- which(is.na(fixed))
    k <- length(free)
    b_of <- \(v) replace(fixed, free, v[seq_len(k)])
    hand <- h$two(\(v) -h$ll(one, b_of(v), v[k + 1], exp(v[k + 2])), numeric(k + 2),
      \(v, b) -h$ll(one, b_of(b), v[1] + v[2] * x, exp(v[3])), numeric(3), seq_len(k))
    f <- cu_fit(cu_model(b ~ normal(0, 5, dim = J) |> fix(known) |> cut(), b0 ~ normal(0, 5), g ~ normal(0, 5), sw ~ half_normal(2),
      theta ~ normal(b0 + g * x, sw, dim = N) |> quadrature(points = 31), y ~ bernoulli(logit = theta[p] - b[i], observed = TRUE)), c(h$d, list(known = fixed)))
    expect_equal(as.vector(f$cut_values$b), b_of(hand$cut), tolerance = 1e-3)
    expect_equal(cu_est(f), hand$est, tolerance = 1e-3)
    expect_equal(unname(f$se), hand$se, tolerance = 5e-3)
    expect_length(f$added, 0)
  }
  # 難度在資料裡，鑑別度自由：平均數與 SD 都由資料定
  bs <- c(-1, -0.4, 0, 0.5, 1)
  hand <- h$two(\(v) -h$ll(exp(v[1:5]), exp(v[1:5]) * bs, v[6], exp(v[7])), numeric(7),
    \(v, a) -h$ll(exp(a), exp(a) * bs, v[1] * x, exp(v[2])), numeric(2), 1:5)
  f <- cu_fit(cu_model(a ~ lognormal(0, 1, dim = J) |> cut(), g ~ normal(0, 5), sw ~ half_normal(2), theta ~ normal(g * x, sw, dim = N) |> quadrature(points = 31),
    y ~ bernoulli(logit = a[i] * (theta[p] - bs[i]), observed = TRUE)), c(h$d, list(bs = bs)))
  expect_equal(as.vector(f$cut_values$a), exp(hand$cut), tolerance = 2e-3)
  expect_equal(cu_est(f), hand$est, tolerance = 2e-3)
  expect_equal(unname(f$se), hand$se, tolerance = 5e-3)
  expect_length(f$added, 0)
})

test_that("one difficulty fixed at a nonzero value with free slopes: the measurement part reads the converted theta", {
  skip_if_no_torch()
  h <- cu_hand
  x <- h$d$x
  # 在 theta = 1 不動的伸縮沒有定住：測量式讀 1 + cut_scale * (theta - 1)
  b_of <- \(v) c(v[6:9], 1)
  hand <- h$two(\(v) -h$ll(exp(v[1:5]), exp(v[1:5]) * b_of(v), v[10], 1), numeric(10), \(v, q) {
    a <- exp(q[1:5] + v[1])
    -h$ll(a, exp(q[1:5]) * (b_of(q) - 1) + a, v[2] * x, exp(v[3]))
  }, numeric(3), 1:9)
  f <- cu_fit(cu_model(a ~ lognormal(0, 1, dim = J) |> cut(), b ~ normal(0, 5, dim = J) |> fix(known) |> cut(), g ~ normal(0, 5), sw ~ half_normal(2),
    theta ~ normal(g * x, sw, dim = N) |> quadrature(points = 31), y ~ bernoulli(logit = a[i] * (theta[p] - b[i]), observed = TRUE)),
  c(h$d, list(known = c(NA, NA, NA, NA, 1))))
  expect_identical(names(f$stage2$par), c("cut_scale_theta", "g", "sw"))
  expect_equal(unlist(lapply(f$cut_values[c("a", "b")], as.vector), use.names = FALSE), c(exp(hand$cut[1:5]), b_of(hand$cut)), tolerance = 0.01)
  expect_equal(cu_est(f), hand$est, tolerance = 0.01)
  expect_equal(unname(f$se), hand$se, tolerance = 0.01)
  expect_identical(unname(f$added), "cut_scale_theta")
  expect_identical(f$mapped, "theta")
  out <- paste(capture.output(print(f)), collapse = " ")
  expect_match(gsub(" +", " ", out), "added by jaba for the origin and the scale set in stage 1: cut_scale_theta")
  expect_match(gsub(" +", " ", out), "theta: converted inside the measurement part only; structural parameters are in the units of your model")
})

test_that("free steps with free slopes: estimates and corrected SEs equal the hand two-step", {
  skip_if_no_torch()
  x <- cu_hand$d$x + 1
  N <- cu_hand$d$N
  J <- 4
  p <- rep(1:N, J)
  i <- rep(1:J, each = N)
  set.seed(3)
  th <- (0.7 * x + rnorm(N))[p]
  a <- c(1, 1.5, 0.8, 1.2)[i]
  y <- max.col(cbind(0, a * (th + 0.5), a * (2 * th - 0.3)) - log(rexp(N * J * 3)))
  yw <- matrix(y, N)
  tg <- seq(-9, 9, 0.06)
  ll <- function(a, k, m, s) {
    lp <- 0
    for (j in 1:J) {
      e <- cbind(0, a[j] * (tg - k[j, 1]), a[j] * (2 * tg - k[j, 1] - k[j, 2]))
      e <- e - pmax(e[, 1], e[, 2], e[, 3])
      lp <- lp + t(e - log(rowSums(exp(e))))[yw[, j], ]
    }
    sum(log(rowSums(exp(lp) * dnorm(outer(-rep_len(m, N), tg, "+"), 0, s)) * 0.06))
  }
  # 結構部分沒有截距，步驟全部自由：第二步要加位置。k 先寫、a 後寫，共變異數的順序也要對
  hand <- cu_hand$two(\(v) -ll(exp(v[9:12]), matrix(v[1:8], J), 0, 1), numeric(12),
    \(v, q) -ll(exp(q[9:12]), matrix(q[1:8], J), v[1] + v[3] * x, exp(v[2])), numeric(3), 1:12)
  f <- cu_fit(cu_model(k ~ normal(0, 5, dim = c(J, 2)) |> cut(), a ~ lognormal(0, 1, dim = J) |> cut(), g ~ normal(0, 5), theta ~ normal(g * x, 1, dim = N) |> quadrature(points = 31),
    y ~ partial_credit(theta[p], k[i, ], disc = a[i], observed = TRUE)), list(N = N, J = J, p = p, i = i, x = x, y = y))
  expect_identical(names(f$stage2$par), c("cut_loc_theta", "cut_scale_theta", "g"))
  expect_equal(as.vector(f$cut_values$k), hand$cut[1:8], tolerance = 0.01)
  expect_equal(cu_est(f), hand$est, tolerance = 5e-3)
  expect_equal(unname(f$se), hand$se, tolerance = 5e-3)
})

test_that("cut(from = ) and a prior with unknown parameters follow the same rule", {
  skip_if_no_torch()
  h <- cu_hand
  x <- h$d$x
  one <- rep(1, 5)
  keep <- which(x < 0.5)
  # 第一步只用一部分的人。第二步有自由的截距：不加位置
  hand <- h$two(\(v) -h$ll(one, v[1:5], 0, exp(v[6]), keep), numeric(6), \(v, b) -h$ll(one, b, v[1] + v[2] * x, exp(v[3])), numeric(3), 1:5)
  f <- cu_fit(cu_model(b ~ normal(0, 5, dim = J) |> cut(from = y[x[p] < 0.5]), b0 ~ normal(0, 5), g ~ normal(0, 5), sw ~ half_normal(2),
    theta ~ normal(b0 + g * x, sw, dim = N) |> quadrature(points = 31), y ~ bernoulli(logit = theta[p] - b[i], observed = TRUE)), h$d)
  expect_equal(as.vector(f$cut_values$b), hand$cut, tolerance = 1e-3)
  expect_equal(cu_est(f), hand$est, tolerance = 2e-3)
  expect_equal(unname(f$se), hand$se, tolerance = 5e-3)
  expect_length(f$added, 0)
  # 只在第二步的資料直接讀 b：b 的原點是第一步定的，換算不過去
  expect_error(cu_fit(cu_model(b ~ normal(0, 5, dim = J) |> cut(from = y), g ~ normal(0, 5), theta ~ normal(g * x, 1, dim = N) |> quadrature(),
    y ~ bernoulli(logit = theta[p] - b[i], observed = TRUE), w ~ normal(b[1], 1, observed = TRUE)), c(h$d, list(w = c(-1, -0.8)))), "cannot carry this over")
  # 先驗的平均數不定原點：第一步的 theta 平均數仍然是 0
  mods <- cut_modules(cu_model(mb ~ normal(0, 5), sb ~ half_normal(1), b ~ normal(mb, sb, dim = J) |> laplace() |> cut(), g ~ normal(0, 5),
    theta ~ normal(g * x, 1, dim = N) |> quadrature(), y ~ bernoulli(logit = theta[p] - b[i], observed = TRUE)), h$d)
  expect_identical(unname(mods$added), "cut_loc_theta")
  expect_no_match(paste(deparse(mods$m1$expr), collapse = " "), "cut_mean_theta")
})

# ---- 起始值附近、預測變項的關聯、先驗有未知數的難度 ----

test_that("predictors with large values: the origin and the unit are found, also with exp() links", {
  skip_if_no_torch()
  set.seed(12)
  N <- 400
  J <- 4
  inc <- rnorm(N)
  d <- list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N), x = inc)
  th <- 0.6 * inc + rnorm(N, 0, 0.7)
  d$y <- rpois(N * J, exp(th[d$p] - c(-0.5, 0, 0.3, 0.6)[d$i]))
  m <- cu_model(b ~ normal(0, 5, dim = J) |> cut(), g ~ normal(0, 5), sw ~ half_normal(2), theta ~ normal(g * x, sw, dim = N) |> quadrature(points = 15),
    y ~ poisson(log = theta[p] - b[i], observed = TRUE))
  small <- cut_modules(m, d)
  for (times in c(1e4, 1e8)) {
    big <- cut_modules(m, utils::modifyList(d, list(x = times * inc)))
    expect_identical(big$added, small$added)
    expect_identical(deparse(big$m1$expr), deparse(small$m1$expr))
  }
})

test_that("a relation between the predictors and what the elements read is found for groups, for two predictors and for schools", {
  skip_if_no_torch()
  N <- 1500
  J <- 4
  set.seed(41)
  near <- \(x, r) r * as.vector(scale(x)) + sqrt(1 - r^2) * rnorm(length(x))
  see <- function(mu, z, extra, data) {
    d <- c(list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N)), data)
    d$zi <- (d$i == 2) * z[d$p]
    d$y <- rbinom(N * J, 1, 0.5)
    m <- eval(bquote(jaba_model({
      b ~ normal(0, 5, dim = J) |> cut()
      dd ~ normal(0, 5) |> cut()
      ..(extra)
      sw ~ half_normal(2)
      theta ~ normal(.(mu), sw, dim = N) |> quadrature()
      y ~ bernoulli(logit = theta[p] - b[i] - dd * zi, observed = TRUE)
    }), splice = TRUE))
    tryCatch(cut_modules(m, d)$notes, error = conditionMessage)
  }
  r2 <- \(note) as.numeric(sub(".*R\\^2 = ([0-9.e-]+)\\. .*", "\\1", note))
  one <- list(quote(g ~ normal(0, 5)))
  two <- list(quote(g ~ normal(0, 5, dim = 2)))
  stopped <- "read different parameters or covariates"
  # 兩組、五個等級：以前 theta 的平均數只有 2 或 5 個不同的值，看不出來
  grp <- rbinom(N, 1, 0.5)
  lev <- sample(5, N, TRUE)
  expect_match(see(quote(g * x), near(grp, 0.5), one, list(x = grp)), stopped)
  expect_match(see(quote(g * x), near(lev, 0.5), one, list(x = lev)), stopped)
  z <- near(grp, 0.2)
  expect_equal(r2(see(quote(g * x), z, one, list(x = grp))), cor(z, grp)^2, tolerance = 0.05)
  # 數字大的另一個預測變項不會把它蓋掉，印出來的 R^2 是兩個預測變項的迴歸的
  x <- rnorm(N)
  inc <- 40 + 15 * rnorm(N)
  expect_match(see(quote(g[1] * x + g[2] * inc), near(x, 0.5), two, list(x = x, inc = inc)), stopped)
  z <- near(x, 0.25)
  expect_equal(r2(see(quote(g[1] * x + g[2] * inc), z, two, list(x = x, inc = inc))), summary(lm(z ~ x + inc))$r.squared, tolerance = 0.05)
  # 學校的變數：60 所學校就是 60 個值；和它無關的不說話
  school <- rep_len(1:60, N)
  w <- rnorm(60)
  expect_match(see(quote(g * w[s]), near(w[school], 0.6), one, list(w = w, s = school)), stopped)
  expect_null(see(quote(g * w[s]), rnorm(N), one, list(w = w, s = school)))
  expect_null(see(quote(g * w[s]), near(residuals(lm(rnorm(60) ~ w)), 1)[school], one, list(w = w, s = school)))
  expect_null(see(quote(g * x), rnorm(N), one, list(x = grp)))
})

test_that("booklets given by a group with other probabilities stop", {
  skip_if_no_torch()
  set.seed(8)
  N <- 1500
  J <- 6
  p <- rep(1:N, J)
  i <- rep(1:J, each = N)
  x <- rbinom(N, 1, 0.5)
  book <- ifelse(runif(N) < ifelse(x == 1, 0.8, 0.2), 1, 3)
  keep <- (i - 1) %/% 2 + 1 == 2 | (i - 1) %/% 2 + 1 == book[p]
  d <- list(N = N, J = J, p = p[keep], i = i[keep], x = x, y = rbinom(sum(keep), 1, 0.5))
  m <- cu_model(b ~ normal(0, 5, dim = J) |> cut(), g ~ normal(0, 5), sw ~ half_normal(2), theta ~ normal(g * x, sw, dim = N) |> quadrature(),
    y ~ bernoulli(logit = theta[p] - b[i], observed = TRUE))
  expect_error(cut_modules(m, d), "read different parameters or covariates")
})

test_that("DIF cut alone stops also when the difficulties have a prior with unknown parameters", {
  skip_if_no_torch()
  set.seed(5)
  H <- 100
  J <- 4
  d <- list(H = H, J = J, q = rep(1:H, J), k = rep(1:J, each = H), o3 = c(0, 0, 0, NA), y1 = rbinom(H * J, 1, 0.5), y2 = rbinom(H * J, 1, 0.5))
  m <- function(...) eval(bquote(jaba_model({
    ..(as.list(substitute(list(...)))[-1])
    dif ~ normal(0, 5, dim = J) |> fix(o3) |> cut()
    m2 ~ normal(0, 5)
    s1 ~ half_normal(2); s2 ~ half_normal(2)
    th1 ~ normal(0, s1, dim = H) |> quadrature()
    th2 ~ normal(m2, s2, dim = H) |> quadrature()
    y1 ~ bernoulli(logit = th1[q] - b[k], observed = TRUE)
    y2 ~ bernoulli(logit = th2[q] - b[k] - dif[k], observed = TRUE)
  }), splice = TRUE))
  hier <- m(mb ~ normal(0, 5), sb ~ half_normal(2), b ~ normal(mb, sb, dim = J) |> laplace())
  expect_error(jaba_cut(hier, d, threads = 1L), "only the prior of `b` tells `dif` and `b` apart")
  # 難度也切斷就可以
  both <- m(b ~ normal(0, 5, dim = J) |> cut())
  expect_null(cut_modules(both, d)$loose)
})
