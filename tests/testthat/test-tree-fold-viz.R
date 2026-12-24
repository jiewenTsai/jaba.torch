test_that("multi-specific bifactor 1D GH folding compiles to d = 1 and matches exact 3D marginal", {
  skip_if_not(lumos::lumos_ad_available())
  set.seed(101)
  N <- 25L
  p1 <- rep(seq_len(N), each = 2L)
  p2 <- rep(seq_len(N), each = 2L)
  g_true <- rnorm(N)
  s1_true <- rnorm(N)
  s2_true <- rnorm(N)
  y1 <- rbinom(length(p1), 1L, plogis(0.8 * g_true[p1] + 0.7 * s1_true[p1] - 0.2))
  y2 <- rbinom(length(p2), 1L, plogis(0.9 * g_true[p2] + 0.6 * s2_true[p2] + 0.3))
  dat <- list(y1 = y1, y2 = y2, p1 = p1, p2 = p2, N = N)

  m <- jaba_model({
    g ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    s1 ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    s2 ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    b1 ~ normal(0, 2)
    b2 ~ normal(0, 2)
    y1 ~ bernoulli(logit = 0.8 * g[p1] + 0.7 * s1[p1] + b1, observed = TRUE)
    y2 ~ bernoulli(logit = 0.9 * g[p2] + 0.6 * s2[p2] + b2, observed = TRUE)
  })
  chk <- jaba_check(m, dat)
  expect_identical(chk$d, 1L)
  expect_identical(chk$gen$graph_plan$elim_tree$kind, "bifactor_multi")
  expect_setequal(chk$gen$graph_plan$elim_tree$folded_spec, c("s1", "s2"))

  # Verify lj value against independent manual 1D GH folding at (b1 = 0.1, b2 = -0.2, g = 0.5)
  gh <- lumos::lumos_ghq_1d(7L)
  gm <- chk$gen
  par_t <- list(b1 = torch::torch_tensor(0.1, dtype = torch::torch_float64()),
                b2 = torch::torch_tensor(-0.2, dtype = torch::torch_float64()))
  u_t <- torch::torch_full(c(N, 1L, 1L), 0.5, dtype = torch::torch_float64())
  got <- as.numeric(torch::with_no_grad(gm$lj(par_t, u_t, gm$data))$squeeze(2L))

  ref <- vapply(seq_len(N), function(i) {
    idx1 <- which(p1 == i)
    idx2 <- which(p2 == i)
    l1 <- vapply(gh$nodes, \(s) sum(stats::dbinom(y1[idx1], 1L, stats::plogis(0.8 * 0.5 + 0.7 * s + 0.1), log = TRUE)), numeric(1))
    l2 <- vapply(gh$nodes, \(s) sum(stats::dbinom(y2[idx2], 1L, stats::plogis(0.9 * 0.5 + 0.6 * s - 0.2), log = TRUE)), numeric(1))
    lse <- function(v) { mx <- max(v); mx + log(sum(exp(v - mx))) }
    stats::dnorm(0.5, 0, 1, log = TRUE) + lse(l1 + gh$log_weights) + lse(l2 + gh$log_weights)
  }, numeric(1))
  expect_equal(got, ref, tolerance = 1e-10)
})

test_that("UX guards catch typos, 1/2 binary coding, missing quadrature(), and variational() CVI works with units = TRUE", {
  skip_if_not(lumos::lumos_ad_available())
  set.seed(202)
  N <- 40L; J <- 5L
  person <- rep(seq_len(N), each = J)
  item <- rep(seq_len(J), times = N)
  y01 <- rbinom(N * J, 1L, plogis(rnorm(N)[person] - seq(-1, 1, length.out = J)[item]))

  m_rasch <- jaba_model({
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    b ~ normal(0, 2, dim = J)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  # 1. Unknown argument typo
  expect_error(jaba_fit(m_rasch, list(N = N, J = J, person = person, item = item, y = y01), mehtod = "mml"),
    "did you mean `method`")
  expect_error(jaba_fit(m_rasch, list(N = N, J = J, person = person, item = item, y = y01), S = 32),
    "cvi = list")
  # 2. 1/2 coded binary data
  expect_error(jaba_check(m_rasch, list(N = N, J = J, person = person, item = item, y = y01 + 1L)),
    "expected 0/1")
  # 3. Forgotten |> quadrature() warns
  m_forgot <- jaba_model({
    theta ~ normal(0, 1, dim = N)
    b ~ normal(0, 2, dim = J)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  expect_warning(suppressWarnings(jaba_fit(m_forgot, list(N = N, J = J, person = person, item = item, y = y01),
    se = FALSE, maxit = 50L), classes = "lumos_nonconv"), "quadrature\\(\\)")

  # 4. variational() + CVI + units = TRUE + psi SDs in summary + logLik warning + print label + graph viz
  m_cvi <- jaba_model({
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    sd_b ~ half_normal(1)
    b ~ normal(0, sd_b, dim = J) |> variational(S = 8)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  dat <- list(N = N, J = J, person = person, item = item, y = y01)
  chk <- jaba_check(m_cvi, dat)
  out_chk <- capture.output(print(chk))
  expect_true(any(grepl("Integrated latents", out_chk)))
  expect_true(any(grepl("Observed responses", out_chk)))

  fit <- jaba_fit(m_cvi, dat, method = "map", se = TRUE, units = TRUE, checks = FALSE,
                  cvi = list(max_rounds = 4L), threads = 1L)
  expect_false(is.null(fit$units))
  tab <- summary(fit)
  expect_true(any(tab$layer == "psi" & is.finite(tab$se) & tab$se > 0))
  hdr <- capture.output(print(fit))[1L]
  expect_true(grepl("map", hdr) && grepl("cvi", hdr))
  expect_warning(logLik(fit), "variational bound")

  # 5. Graph visualization wrappers work directly on fit and dsl
  mm <- jaba_mermaid(fit, view = "plan")
  expect_true(grepl("flowchart TD", mm) && grepl("n_theta", mm))
  dt <- jaba_dot(m_cvi, dat, view = "moral")
  expect_true(grepl("digraph jaba_ir", dt))
  tf <- tempfile(fileext = ".png")
  on.exit(unlink(tf), add = TRUE)
  grDevices::png(tf, width = 480, height = 360)
  on.exit(grDevices::dev.off(), add = TRUE)
  gd <- jaba_plot_graph(fit)
  expect_true(is.list(gd) && nrow(gd$nodes) >= 4L)
})
