# Z8 (lab/jaba_torch/eng_Z8.md): Schur-complement exact Laplace (R/torch_schur.R)
# L1: schur_partition() detection, >2-block rejection, auto-side selection (rev_30x300)
# L2: gradient vs central finite differences
# L4: g338 / g330 vs TMB R1, multi-component G > 1 nested normal, near-collinear sigma = 50 mode gate

test_that("L1: schur_partition detects bipartite crossed structure, rejects >2 blocks, and auto-selects p-side", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  # 1) Small 2-block crossed model: N_p = 12, N_i = 6
  set.seed(101L)
  n_p <- 12L
  n_i <- 6L
  p_idx <- rep(seq_len(n_p), each = n_i)
  i_idx <- rep(seq_len(n_i), times = n_p)
  y_c <- rbinom(length(p_idx), 1L, plogis(0.2 + rnorm(n_p, 0, 0.7)[p_idx] + rnorm(n_i, 0, 0.5)[i_idx]))
  m_c <- jaba(jaba_model({
    mu ~ normal(0, 5)
    sp ~ half_normal(2)
    si ~ half_normal(2)
    theta ~ laplace(normal(0, sp, dim = n_p))
    b ~ laplace(normal(0, si, dim = n_i))
    y ~ bernoulli(logit = mu + theta[person] + b[item])
  }), list(y = y_c, person = p_idx, item = i_idx, n_p = n_p, n_i = n_i))

  sp_c <- schur_partition(m_c)
  expect_true(sp_c$ok)
  expect_identical(sp_c$n_comp, 1L)
  expect_identical(sp_c$n_p, n_p)
  expect_identical(sp_c$n_i, n_i)
  expect_identical(sp_c$d_p, 1L)
  expect_identical(sp_c$d_i, 1L)

  # 2) Reversed dimensions (N_p = 10, N_i = 40): auto-side selection puts larger count on p-side
  n_p_rev <- 10L
  n_i_rev <- 40L
  p_rev <- rep(seq_len(n_p_rev), each = 8L)
  i_rev <- sample.int(n_i_rev, length(p_rev), replace = TRUE)
  y_rev <- rbinom(length(p_rev), 1L, plogis(0.1 + rnorm(n_p_rev, 0, 0.6)[p_rev] + rnorm(n_i_rev, 0, 0.5)[i_rev]))
  m_rev <- jaba(jaba_model({
    mu ~ normal(0, 5)
    sp ~ half_normal(2)
    si ~ half_normal(2)
    theta ~ laplace(normal(0, sp, dim = n_p))
    b ~ laplace(normal(0, si, dim = n_i))
    y ~ bernoulli(logit = mu + theta[person] + b[item])
  }), list(y = y_rev, person = p_rev, item = i_rev, n_p = n_p_rev, n_i = n_i_rev))

  sp_rev <- schur_partition(m_rev)
  expect_true(sp_rev$ok)
  expect_identical(sp_rev$n_p, n_i_rev)
  expect_identical(sp_rev$n_i, n_p_rev)

  # 3) >2-block crossed model (a[i] + b[j] + c[k]) must be rejected by schur_partition()
  m_3way <- jaba(jaba_model({
    mu ~ normal(0, 5)
    sa ~ half_normal(2)
    sb ~ half_normal(2)
    sc ~ half_normal(2)
    a ~ laplace(normal(0, sa, dim = 4))
    b ~ laplace(normal(0, sb, dim = 4))
    c ~ laplace(normal(0, sc, dim = 4))
    y ~ normal(mu + a[ia] + b[ib] + c[ic], 1)
  }), list(
    y = rnorm(24),
    ia = rep(1:4, length.out = 24),
    ib = rep(1:4, each = 2, length.out = 24),
    ic = rep(1:4, each = 3, length.out = 24)
  ))

  sp_3way <- schur_partition(m_3way)
  expect_false(sp_3way$ok)
})

test_that("L2: torch_schur_obj gradient matches central finite differences", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(202L)
  n_p <- 15L
  n_i <- 5L
  p_idx <- rep(seq_len(n_p), each = n_i)
  i_idx <- rep(seq_len(n_i), times = n_p)
  y_c <- rbinom(length(p_idx), 1L, plogis(-0.2 + rnorm(n_p, 0, 0.8)[p_idx] + rnorm(n_i, 0, 0.6)[i_idx]))
  m <- jaba(jaba_model({
    mu ~ normal(0, 5)
    sp ~ half_normal(2)
    si ~ half_normal(2)
    theta ~ laplace(normal(0, sp, dim = n_p))
    b ~ laplace(normal(0, si, dim = n_i))
    y ~ bernoulli(logit = mu + theta[person] + b[item])
  }), list(y = y_c, person = p_idx, item = i_idx, n_p = n_p, n_i = n_i))

  obj <- torch_laplace_obj(m)
  expect_s3_class(obj, "jaba_torch_laplace")
  expect_identical(obj$jaba_torch_laplace$backend, "torch_schur")

  par0 <- m$obj$par + 0.1
  g_ag <- obj$with_tol(1e-12, as.numeric(obj$gr(par0)))
  expect_true(all(is.finite(g_ag)))

  h <- 1e-5
  g_fd <- numeric(length(par0))
  for (k in seq_along(par0)) {
    ep <- par0
    em <- par0
    ep[k] <- ep[k] + h
    em[k] <- em[k] - h
    g_fd[k] <- obj$with_tol(1e-12, (as.numeric(obj$fn(ep)) - as.numeric(obj$fn(em))) / (2 * h))
  }
  rel_err <- max(abs(g_ag - g_fd) / pmax(abs(g_fd), 1e-8))
  expect_lt(rel_err, 1e-6)
})

test_that("L4: multi-component G > 1 nested normal and near-collinear sigma = 50 match TMB R1", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  # 1) Multi-component G = 3 two-level nested normal (disjoint components)
  set.seed(303L)
  n_grp <- 3L
  n_sub <- 12L
  n_obs <- 60L
  sub_to_grp <- rep(1:n_grp, each = 4L)
  obs_sub <- sample.int(n_sub, n_obs, replace = TRUE)
  obs_grp <- sub_to_grp[obs_sub]
  y_n <- 1.0 + rnorm(n_grp, 0, 0.7)[obs_grp] + rnorm(n_sub, 0, 0.5)[obs_sub] + rnorm(n_obs, 0, 0.4)
  m_nest <- jaba(jaba_model({
    mu ~ normal(0, 5)
    sg ~ half_normal(2)
    ss ~ half_normal(2)
    se ~ half_normal(2)
    u_g ~ laplace(normal(0, sg, dim = n_grp))
    u_s ~ laplace(normal(0, ss, dim = n_sub))
    y ~ normal(mu + u_g[grp] + u_s[sub], se)
  }), list(y = y_n, grp = obs_grp, sub = obs_sub, n_grp = n_grp, n_sub = n_sub))

  sp_nest <- schur_partition(m_nest)
  expect_true(sp_nest$ok)
  expect_identical(sp_nest$n_comp, n_grp)

  obj_nest <- torch_schur_obj(m_nest)
  expect_identical(obj_nest$jaba_torch_laplace$backend, "torch_schur")
  par_n <- m_nest$obj$par + c(0.1, -0.05, 0.05, -0.05)
  c1_n <- abs(as.numeric(obj_nest$fn(par_n)) - as.numeric(m_nest$obj$fn(par_n))) /
    max(1, abs(as.numeric(m_nest$obj$fn(par_n))))
  c2_n <- max(abs(as.numeric(obj_nest$gr(par_n)) - as.numeric(m_nest$obj$gr(par_n))))
  expect_lte(c1_n, 1e-10)
  expect_lte(c2_n, 1e-6)

  # 2) Near-collinear theta[p] + b[i] with sigma = 50 and tight mode gate with_tol(1e-12)
  set.seed(404L)
  n_p_col <- 15L
  n_i_col <- 5L
  p_col <- rep(seq_len(n_p_col), each = n_i_col)
  i_col <- rep(seq_len(n_i_col), times = n_p_col)
  y_col <- rbinom(length(p_col), 1L, plogis(rnorm(n_p_col, 0, 0.5)[p_col] + rnorm(n_i_col, 0, 0.5)[i_col]))
  m_col <- jaba(jaba_model({
    mu ~ normal(0, 5)
    theta ~ laplace(normal(0, 50, dim = n_p))
    b ~ laplace(normal(0, 50, dim = n_i))
    y ~ bernoulli(logit = mu + theta[person] + b[item])
  }), list(y = y_col, person = p_col, item = i_col, n_p = n_p_col, n_i = n_i_col))

  obj_col <- torch_laplace_obj(m_col)
  f_col_tmb <- as.numeric(m_col$obj$fn(m_col$obj$par))
  f_col_sch <- obj_col$with_tol(1e-12, as.numeric(obj_col$fn(m_col$obj$par)))
  expect_true(is.finite(f_col_sch))
  c1_col <- abs(f_col_sch - f_col_tmb) / max(1, abs(f_col_tmb))
  expect_lte(c1_col, 1e-10)
})

test_that("L4: golden crossed pure-Laplace cases g338 and g330 match TMB R1", {
  skip_if_no_torch()
  # golden 檢核在 jaba-golden repo（2026-12-15 從 checks/ 搬出）；JABA_GOLDEN_DIR 指向它的 golden/ 資料夾
  gold_dir <- Sys.getenv("JABA_GOLDEN_DIR", "")
  skip_if(!nzchar(gold_dir), "JABA_GOLDEN_DIR not set (golden suite lives in the jaba-golden repo)")
  reg_path <- file.path(gold_dir, "registry.csv")
  skip_if_not(file.exists(reg_path), "golden registry not present")
  torch::torch_set_num_threads(1L)

  reg <- read.csv(reg_path, stringsAsFactors = FALSE)
  ns_fork <- environment(jaba)
  build_formals <- names(formals(jaba_build_code))
  guard_path <- file.path(gold_dir, "tools", "guard_jaba_ns.R")
  if (file.exists(guard_path)) source(guard_path, local = TRUE)

  for (id in c("g338", "g330")) {
    rrow <- reg[reg$id == id, , drop = FALSE]
    cs <- read_case(file.path(gold_dir, rrow$path), id, ns_fork)
    a <- cs$args
    if (!is.null(cs$seed)) withr::with_seed(1L, NULL)
    keep <- intersect(names(a), setdiff(build_formals, c("method", "control", "...")))
    nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
    b <- c(a[which(nms == "" | is.na(nms))], a[keep])
    b$method <- NULL
    b$control <- NULL
    m <- do.call(jaba_build_code, b)

    obj <- torch_laplace_obj(m)
    expect_identical(obj$jaba_torch_laplace$backend, "torch_schur")
    par0 <- m$obj$par
    c1 <- abs(as.numeric(obj$fn(par0)) - as.numeric(m$obj$fn(par0))) /
      max(1, abs(as.numeric(m$obj$fn(par0))))
    c2 <- max(abs(as.numeric(obj$gr(par0)) - as.numeric(m$obj$gr(par0))))
    expect_lte(c1, 1e-10)
    expect_lte(c2, 1e-6)
  }
})

test_that("L5: Neural-GLMM seam (surrogate_from_cg) backprops exact Laplace gradients to nn_linear", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(505L)
  torch::torch_manual_seed(505L)
  n_p <- 15L
  n_i <- 6L
  p_idx <- rep(seq_len(n_p), each = n_i)
  i_idx <- rep(seq_len(n_i), times = n_p)
  n_obs <- length(p_idx)
  x_mat <- matrix(rnorm(n_obs * 3L), n_obs, 3L)
  eta_true <- as.numeric(x_mat %*% c(0.6, -0.4, 0.3)) +
    rnorm(n_p, 0, 0.7)[p_idx] + rnorm(n_i, 0, 0.5)[i_idx]
  y_c <- rbinom(n_obs, 1L, plogis(eta_true))

  m <- jaba(jaba_model({
    mu ~ normal(0, 5)
    sp ~ half_normal(2)
    si ~ half_normal(2)
    theta ~ laplace(normal(0, sp, dim = n_p))
    b ~ laplace(normal(0, si, dim = n_i))
    y ~ bernoulli(logit = mu + theta[person] + b[item])
  }), list(y = y_c, person = p_idx, item = i_idx, n_p = n_p, n_i = n_i))

  obj <- torch_laplace_obj(m)
  expect_identical(obj$jaba_torch_laplace$backend, "torch_schur")

  base_cg <- obj$env$eval_cg(m$obj$par, grad = FALSE)
  obs_idx <- which(vapply(base_cg, \(x) length(as.numeric(x$c)) == n_obs, logical(1)))
  expect_length(obs_idx, 1L)

  x_t <- torch::torch_tensor(x_mat, dtype = torch::torch_float64())
  net <- torch::nn_linear(3L, 2L)$to(dtype = torch::torch_float64())

  make_cg <- function() {
    out <- net(x_t)
    cg <- base_cg
    cg[[obs_idx]]$c <- out[, 1]
    cg[[obs_idx]]$g_p <- torch::nnf_softplus(out[, 2])$unsqueeze(2L)
    cg
  }

  # 1) Forward + backward through crossed Schur Laplace
  net$zero_grad()
  res <- obj$env$surrogate_from_cg(make_cg(), tol = 1e-12)
  expect_true(res$ok)
  expect_equal(as.numeric(res$loss), res$nll, tolerance = 1e-12)
  expect_length(res$tmc_shift, n_p + n_i)
  expect_true(all(is.finite(res$tmc_shift)))

  res$loss$backward()
  g_ag <- c(as.numeric(net$weight$grad), as.numeric(net$bias$grad))
  expect_true(all(is.finite(g_ag)))

  # 2) Compare against central finite differences of exact Laplace NLL
  eps <- 1e-5
  eval_nll <- function() {
    torch::with_no_grad(obj$env$surrogate_from_cg(make_cg(), tol = 1e-12)$nll)
  }
  w_orig <- as.numeric(net$weight$detach())
  b_orig <- as.numeric(net$bias$detach())
  g_fd <- numeric(length(g_ag))
  for (j in seq_along(w_orig)) {
    w_p <- w_orig; w_p[j] <- w_p[j] + eps
    w_m <- w_orig; w_m[j] <- w_m[j] - eps
    torch::with_no_grad(net$weight$copy_(torch::torch_tensor(matrix(w_p, 2L, 3L), dtype = torch::torch_float64())))
    fp <- eval_nll()
    torch::with_no_grad(net$weight$copy_(torch::torch_tensor(matrix(w_m, 2L, 3L), dtype = torch::torch_float64())))
    fm <- eval_nll()
    g_fd[j] <- (fp - fm) / (2 * eps)
  }
  torch::with_no_grad(net$weight$copy_(torch::torch_tensor(matrix(w_orig, 2L, 3L), dtype = torch::torch_float64())))
  for (j in seq_along(b_orig)) {
    b_p <- b_orig; b_p[j] <- b_p[j] + eps
    b_m <- b_orig; b_m[j] <- b_m[j] - eps
    torch::with_no_grad(net$bias$copy_(torch::torch_tensor(b_p, dtype = torch::torch_float64())))
    fp <- eval_nll()
    torch::with_no_grad(net$bias$copy_(torch::torch_tensor(b_m, dtype = torch::torch_float64())))
    fm <- eval_nll()
    g_fd[length(w_orig) + j] <- (fp - fm) / (2 * eps)
  }
  torch::with_no_grad(net$bias$copy_(torch::torch_tensor(b_orig, dtype = torch::torch_float64())))

  expect_lte(max(abs(g_ag - g_fd)), 1e-6)

  # 3) End-to-end Adam optimization strictly lowers crossed Laplace NLL
  opt <- torch::optim_adam(net$parameters, lr = 0.05)
  nll_hist <- numeric(6L)
  for (step in seq_len(6L)) {
    opt$zero_grad()
    r_step <- obj$env$surrogate_from_cg(make_cg(), tol = 1e-10)
    r_step$loss$backward()
    opt$step()
    nll_hist[step] <- r_step$nll
  }
  expect_lt(nll_hist[6L], nll_hist[1L])
})
