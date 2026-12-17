# 共變量部分缺失：缺失的 x 是潛在變數，觀測到的 x 是資料。都是常態，所以有封閉解。
# 2026-12-18 以前，integrate() 與 GVA 漏掉缺失元素的先驗列和有觀測到 x 的人，-logLik 錯而沒有警告
mis_data <- function() {
  set.seed(3)
  N <- 60L
  x <- stats::rnorm(N, 0.5, 1.2)
  y <- 1 + 0.8 * x + stats::rnorm(N, 0, 0.7)
  x[c(1:10, 33, 47)] <- NA
  list(x = x, y = y, N = N)
}

mis_nll <- function(d, b0, b1, mx, s, sx) {
  m <- is.na(d$x)
  -sum(stats::dnorm(d$x[!m], mx, sx, log = TRUE)) - sum(stats::dnorm(d$y[!m], b0 + b1 * d$x[!m], s, log = TRUE)) -
    sum(stats::dnorm(d$y[m], b0 + b1 * mx, sqrt(s^2 + b1^2 * sx^2), log = TRUE))
}

mis_model <- function(layer, determ) {
  latent <- if (layer == "integrate") quote(x ~ normal(mx, sx, dim = N) |> integrate()) else quote(x ~ normal(mx, sx, dim = N) |> laplace())
  obs <- if (determ) list(quote(eta <- b0 + b1 * x), quote(y ~ normal(eta, s))) else list(quote(y ~ normal(b0 + b1 * x, s)))
  prior <- list(quote(b0 ~ normal(0, 5)), quote(b1 ~ normal(0, 5)), quote(mx ~ normal(0, 5)), quote(s ~ lognormal(0, 1)), quote(sx ~ lognormal(0, 1)))
  do.call(jaba_model, list(as.call(c(list(as.name("{")), prior, list(latent), obs))))
}

mis_ini <- list(b0 = 0.9, b1 = 0.7, mx = 0.4, s = 0.8, sx = 1.1)

test_that("a partly missing covariate gives the closed-form likelihood with integrate() and laplace(), on both paths", {
  skip_if_not(torch::torch_is_installed())
  d <- mis_data()
  for (layer in c("integrate", "laplace")) {
    for (determ in c(FALSE, TRUE)) {
      for (sead in c(FALSE, TRUE)) {
        withr::local_options(jaba.torch.sead = sead)
        o <- suppressMessages(as_objective(mis_model(layer, determ), d, inits = mis_ini, bayes = FALSE))
        # 參數是 (b0, b1, mx, log s, log sx)
        f <- \(v) mis_nll(d, v[1], v[2], v[3], exp(v[4]), exp(v[5]))
        v <- as.numeric(o$par) + c(0.1, -0.2, 0.1, 0.1, -0.1)
        if (is.function(o$refresh_centers)) o$refresh_centers(v)
        lab <- paste(layer, determ, sead)
        expect_equal(o$fn(v), f(v), tolerance = 1e-9, label = lab)
        fd <- vapply(1:5, \(k) (f(replace(v, k, v[k] + 1e-5)) - f(replace(v, k, v[k] - 1e-5))) / 2e-5, 1)
        expect_equal(as.numeric(o$gr(v)), fd, tolerance = 1e-6, label = lab)
        if (sead) expect_identical(o$env$sead_state$engine, "cpp", label = lab)
      }
    }
  }
})

test_that("ML and GVA fits with a partly missing covariate match the closed-form estimates and SEs", {
  skip_if_not(torch::torch_is_installed())
  d <- mis_data()
  ref <- stats::optim(c(0.9, 0.7, 0.4, log(0.8), log(1.1)), \(v) mis_nll(d, v[1], v[2], v[3], exp(v[4]), exp(v[5])),
    method = "BFGS", control = list(reltol = 1e-15), hessian = TRUE)
  se <- sqrt(diag(solve(ref$hessian)))
  for (layer in c("integrate", "laplace")) {
    for (method in c("ml", "gva")) {
      fit <- suppressMessages(jaba_fit(mis_model(layer, TRUE), d, method = method, inits = mis_ini))
      lab <- paste(layer, method)
      expect_equal(as.numeric(logLik(fit)), -ref$value, tolerance = 1e-7, label = lab)
      expect_lt(max(abs(unname(coef(fit)) - ref$par) / se), 1e-3, label = lab)
      expect_equal(unname(sqrt(diag(vcov(fit)))), se, tolerance = 1e-3, label = lab)
    }
    # 有觀測到 x 的人不在任何單位裡，逐單位對數概似要拒絕，不能默默漏掉
    fit <- suppressMessages(jaba_fit(mis_model(layer, FALSE), d, method = "ml", inits = mis_ini))
    expect_error(jaba_log_lik(fit, S = 2L), sprintf("not inside any %s() unit", layer), fixed = TRUE)
  }
})
