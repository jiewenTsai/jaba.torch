suppressMessages({ library(jaba.torch); library(torch) })
torch_set_num_threads(as.integer(Sys.getenv("NT","3")))
a <- commandArgs(TRUE); variant <- a[1]; method <- a[2]; N <- as.integer(a[3])
set.seed(20261214)
R_true <- matrix(c(1, 0.5, 0.5, 1), 2); th <- matrix(rnorm(N * 2), N) %*% chol(R_true)
J <- 8L; dim_of <- rep(1:2, each = 4L); Rr <- 20L
a_true <- runif(J, 1, 2); b_true <- seq(-1, 1, length.out = J); s_true <- rnorm(Rr, 0, 0.6)
g <- expand.grid(person = seq_len(N), item = seq_len(J), k = 1:2)
g$rater <- sample.int(Rr, nrow(g), replace = TRUE)
y <- rbinom(nrow(g), 1, plogis(a_true[g$item] * th[cbind(g$person, dim_of[g$item])] - b_true[g$item] - s_true[g$rater]))
dat <- list(y = y, person = g$person, item = g$item, rater = g$rater, dim_of = dim_of, N = N, J = J, Rr = Rr, K = 2L, zero = c(0, 0))
m <- switch(variant,
 orig = jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J)
    sd_r ~ pc_sd(2, 0.01)
    s ~ normal(0, sd_r, dim = Rr) |> laplace()
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item] - s[rater])
  }),
 b_in = jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J) |> laplace()
    sd_r ~ pc_sd(2, 0.01)
    s ~ normal(0, sd_r, dim = Rr) |> laplace()
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item] - s[rater])
  }),
 ab_in = jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ lognormal(0, 0.5, dim = J) |> laplace()
    b ~ normal(0, 3, dim = J) |> laplace()
    sd_r ~ pc_sd(2, 0.01)
    s ~ normal(0, sd_r, dim = Rr) |> laplace()
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item] - s[rater])
  }),
 la_in = jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    la ~ normal(0, 1, dim = J) |> laplace()
    b ~ normal(0, 3, dim = J) |> laplace()
    sd_r ~ pc_sd(2, 0.01)
    s ~ normal(0, sd_r, dim = Rr) |> laplace()
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = exp(la[item]) * theta[person, dim_of[item]] - b[item] - s[rater])
  }))
t0 <- proc.time()[3]
f <- tryCatch(m |> fit(dat, method = method), error = function(e) { cat("FIT ERROR:", conditionMessage(e), "\n"); NULL })
cat(sprintf("== %s %s N=%d time %.1f s\n", variant, method, N, proc.time()[3] - t0))
if (!is.null(f)) { cat("conv", f$convergence, " backend", f$objective$env$backend %||% NA, " logLik", tryCatch(as.numeric(logLik(f)), error=function(e) NA), "\n"); print(coef(f)); if (!is.null(f$report)) print(f$report[intersect(names(f$report), c("R_cpc","R","sd_r"))]); if (!is.null(f$summary)) print(head(f$summary, 12)); cat("truth s sd 0.6 r 0.5; sd(s_true)=", sd(s_true), "\n") }
