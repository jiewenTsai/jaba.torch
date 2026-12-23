# Tests for Block 1: d >= 1 psi_nz_pattern (moral graph after unit elimination)
# and psi_chol_pattern (AMD fill-reducing permutation + exact symbolic Cholesky).

skip_if_not_installed("jaba.ir")

test_that("d >= 1 Ring crossed design yields exact sparse ring moral graph and symbolic Cholesky", {
  skip_if_no_torch()
  skip_if_not_installed("Matrix")
  torch::torch_set_num_threads(1L)

  set.seed(101)
  N <- 20L
  R <- 20L
  # Each person i is rated by adjacent raters i and (i %% R) + 1 -> exact cycle graph C_20
  person <- rep(seq_len(N), each = 2L)
  rater <- as.integer(rbind(seq_len(N), (seq_len(N) %% R) + 1L))
  y <- rbinom(length(person), 1L, 0.5)
  dat <- list(N = N, R = R, person = person, rater = rater, y = y)

  mod <- jaba.ir::jaba_model({
    beta0 ~ normal(0, 5)
    sd_th ~ half_normal(1)
    sd_r ~ half_normal(1)
    theta ~ normal(0, sd_th, dim = N) |> quadrature(points = 5)
    u ~ normal(0, sd_r, dim = R) |> laplace()
    y ~ bernoulli(logit = beta0 + theta[person] + u[rater], observed = TRUE)
  })

  gm <- jaba.torch:::gen_model(mod, dat, bayes = FALSE)
  expect_true(jaba.torch:::gen_ok(gm))
  expect_equal(gm$d, 1L)
  expect_false(is.null(gm$psi_nz_pattern))
  expect_equal(gm$psi_nz_pattern$q, R)
  # Ring graph C_20 has exactly 20 off-diagonal edges
  expect_equal(length(gm$psi_nz_pattern$i), R)

  cp <- gm$psi_chol_pattern
  expect_false(is.null(cp))
  expect_equal(cp$q, R)
  expect_false(cp$dense)
  expect_equal(cp$n_edges, R)
  # Exact symbolic Cholesky of cycle C_20 has nnz << dense q*(q+1)/2 = 210
  expect_true(cp$nnz < R * (R + 1L) / 2L)
  expect_equal(cp$inv_perm[cp$perm], seq_len(R))
  expect_true(all(cp$li >= cp$lj))
  expect_equal(length(cp$diag_pos), R)
  expect_equal(cp$li[cp$diag_pos], seq_len(R))
  expect_equal(cp$lj[cp$diag_pos], seq_len(R))
  expect_equal(length(cp$col_ptr), R + 1L)
  expect_equal(cp$col_ptr[1L], 0L)
  expect_equal(cp$col_ptr[R + 1L], cp$nnz)

  # Verify P A P^T = L L^T has ZERO non-zeros outside (li, lj)
  deg <- tabulate(c(gm$psi_nz_pattern$i, gm$psi_nz_pattern$j), nbins = R)
  A <- Matrix::sparseMatrix(
    i = c(seq_len(R), gm$psi_nz_pattern$i),
    j = c(seq_len(R), gm$psi_nz_pattern$j),
    x = c(deg + 2, rep(-1, R)),
    dims = c(R, R), symmetric = TRUE
  )
  A_perm <- as.matrix(A[cp$perm, cp$perm])
  L_true <- t(chol(A_perm))
  mask <- matrix(FALSE, R, R)
  mask[cbind(cp$li, cp$lj)] <- TRUE
  expect_lt(max(abs(L_true[!mask])), 1e-12)
})

test_that("Salamander-like crossed moral graph matches empirical Hessian non-zero pattern", {
  skip_if_no_torch()
  skip_if_not_installed("Matrix")
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)

  set.seed(202)
  NF <- 12L
  NM <- 12L
  # Each female mates with 4 males (incomplete crossed design)
  fem <- rep(seq_len(NF), each = 4L)
  mal <- as.integer(unlist(lapply(seq_len(NF), \(i) sort(sample.int(NM, 4L)))))
  y <- rbinom(length(fem), 1L, 0.5)
  dat <- list(NF = NF, NM = NM, fem = fem, mal = mal, y = y)

  mod <- jaba.ir::jaba_model({
    beta0 ~ normal(0, 5)
    sd_f ~ half_normal(1)
    sd_m ~ half_normal(1)
    uf ~ normal(0, sd_f, dim = NF) |> quadrature(points = 5)
    um ~ normal(0, sd_m, dim = NM) |> laplace()
    y ~ bernoulli(logit = beta0 + uf[fem] + um[mal], observed = TRUE)
  })

  gm <- jaba.torch:::gen_model(mod, dat, bayes = FALSE)
  expect_true(jaba.torch:::gen_ok(gm))
  expect_false(is.null(gm$psi_nz_pattern))
  expect_false(is.null(gm$psi_chol_pattern))

  # Compute exact Hessian of sum_i log m_i(psi, p) w.r.t. psi via lumos
  eng <- lumos::lumos_um_engine(
    gm$lj, gm$data, gm$d, lumos::lumos_nodes(gm$d, points = gm$points),
    gm$par, psi = gm$psi, prior = gm$prior, threads = 1L
  )
  p0 <- eng$vec(gm$par[setdiff(names(gm$par), gm$psi)])
  psi0 <- lumos::lumos_tensor(seq(-0.3, 0.3, length.out = NM))
  H <- as.matrix(eng$um_fn("fgh", p0, psi0)[[3L]]$cpu())

  # Every significant off-diagonal entry in H must be present in psi_nz_pattern
  nz_mat <- matrix(FALSE, NM, NM)
  diag(nz_mat) <- TRUE
  nz_mat[cbind(gm$psi_nz_pattern$i, gm$psi_nz_pattern$j)] <- TRUE
  nz_mat[cbind(gm$psi_nz_pattern$j, gm$psi_nz_pattern$i)] <- TRUE
  expect_lt(max(abs(H[!nz_mat])), 1e-12)
})

test_that("2PL random-item dense moral graph, nested diagonal psi, and q = 1 psi_chol_pattern", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  # 1) Dense 2PL random-item (N = 30 persons each answering all J = 6 items)
  set.seed(303)
  N <- 30L
  J <- 6L
  person <- rep(seq_len(N), times = J)
  item <- rep(seq_len(J), each = N)
  y <- rbinom(N * J, 1L, 0.5)
  dat_2pl <- list(N = N, J = J, person = person, item = item, y = y)

  mod_2pl <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    sd_b ~ half_normal(1)
    b ~ normal(0, sd_b, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 5)
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  })

  gm_2pl <- jaba.torch:::gen_model(mod_2pl, dat_2pl, bayes = FALSE)
  expect_true(jaba.torch:::gen_ok(gm_2pl))
  expect_false(is.null(gm_2pl$psi_chol_pattern))
  expect_true(gm_2pl$psi_chol_pattern$dense)
  expect_equal(gm_2pl$psi_chol_pattern$nnz, J * (J + 1L) / 2L)

  # 2) Nested clusters (each person belongs to 1 cluster -> diagonal precision, 0 edges)
  G <- 8L
  grp_p <- rep(seq_len(G), length.out = N)
  person_n <- rep(seq_len(N), each = 3L)
  grp_obs <- grp_p[person_n]
  y_n <- rbinom(length(person_n), 1L, 0.5)
  dat_nest <- list(N = N, G = G, person = person_n, grp = grp_obs, y = y_n)

  mod_nest <- jaba.ir::jaba_model({
    beta0 ~ normal(0, 5)
    sd_g ~ half_normal(1)
    ug ~ normal(0, sd_g, dim = G) |> laplace()
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 5)
    y ~ bernoulli(logit = beta0 + theta[person] + ug[grp], observed = TRUE)
  })

  gm_nest <- jaba.torch:::gen_model(mod_nest, dat_nest, bayes = FALSE)
  expect_true(jaba.torch:::gen_ok(gm_nest))
  expect_equal(gm_nest$psi_chol_pattern$n_edges, 0L)
  expect_equal(gm_nest$psi_chol_pattern$nnz, G)
  expect_equal(gm_nest$psi_chol_pattern$fill_in, 0L)
  expect_false(gm_nest$psi_chol_pattern$dense)

  # 3) Single-element psi (q = 1)
  cp1 <- jaba.torch:::gen_psi_chol_pattern(NULL, 1L)
  expect_equal(cp1$q, 1L)
  expect_equal(cp1$nnz, 1L)
  expect_equal(cp1$diag_pos, 1L)
})


test_that("Block 4 syntax: theta |> quadrature() + psi |> vi() routes to CVI and jaba_fit(psi = 'cvi') works", {
  skip_if_no_torch()
  skip_if_not_installed("Matrix")
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)

  set.seed(4040)
  N <- 40L
  R <- 12L
  person <- rep(seq_len(N), each = 2L)
  br <- ((seq_len(N) - 1L) %% R) + 1L
  rater <- as.integer(rbind(br, (br %% R) + 1L))
  y <- rbinom(length(person), 1L, plogis(0.2 + rnorm(N, 0, 1.0)[person] + rnorm(R, 0, 1.0)[rater]))
  dat <- list(N = N, R = R, person = person, rater = rater, y = y)

  # 1) Zero-new-keyword CVI syntax: theta |> quadrature() + u |> vi(S = 12)
  m_cvi <- jaba.ir::jaba_model({
    b0 ~ normal(0, 5)
    sd_th ~ half_normal(2.5)
    sd_r ~ half_normal(2.5)
    theta ~ normal(0, sd_th, dim = N) |> quadrature(points = 5)
    u ~ normal(0, sd_r, dim = R) |> vi(S = 12)
    y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
  })
  gm_cvi <- jaba.torch:::gen_model(m_cvi, dat, bayes = TRUE)
  expect_identical(gm_cvi$psi, "u")
  expect_identical(gm_cvi$psi_method, "cvi")
  expect_identical(gm_cvi$cvi_psi_vars, "u")
  expect_length(gm_cvi$vi_vars, 0L)
  expect_identical(gm_cvi$graph_plan$elim_tree$kind, "independent_1d")

  fit_cvi <- jaba_fit(m_cvi, dat, se = TRUE, checks = TRUE, threads = 2L, seed = 7L)
  expect_s3_class(fit_cvi, "lumos_fit")
  expect_identical(fit_cvi$spec$psi_method, "cvi")
  expect_equal(fit_cvi$records$cvi$S, 12L)
  expect_identical(fit_cvi$records$se_kind, "CVI profiled linear response")
  expect_false(is.null(fit_cvi$records$psi_check))
  expect_identical(fit_cvi$records$psi_check$mode, "cvi_double_S")
  expect_true(is.null(fit_cvi$records$quad_check))
  expect_false(is.null(fit_cvi$vcov))
  expect_true(all(diag(fit_cvi$vcov) > 0))

  # 2) Explicit jaba_fit(..., psi = "cvi") on a model written with |> laplace()
  m_lap <- jaba.ir::jaba_model({
    b0 ~ normal(0, 5)
    sd_th ~ half_normal(2.5)
    sd_r ~ half_normal(2.5)
    theta ~ normal(0, sd_th, dim = N) |> quadrature(points = 5)
    u ~ normal(0, sd_r, dim = R) |> laplace()
    y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
  })
  fit_ov <- jaba_fit(m_lap, dat, psi = "cvi", se = TRUE, checks = FALSE, threads = 2L, seed = 7L, cvi = list(S = 12L))
  expect_identical(fit_ov$spec$psi_method, "cvi")
  expect_equal(coef(fit_ov), coef(fit_cvi), tolerance = 1e-6)

  # 3) Auto-layered crossed model (no explicit annotations) + psi = "cvi"
  m_auto <- jaba.ir::jaba_model({
    b0 ~ normal(0, 5)
    sd_th ~ half_normal(2.5)
    sd_r ~ half_normal(2.5)
    theta ~ normal(0, sd_th, dim = N)
    u ~ normal(0, sd_r, dim = R)
    y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
  })
  fit_auto <- jaba_fit(m_auto, dat, psi = "cvi", se = FALSE, checks = FALSE, threads = 2L, seed = 7L)
  expect_identical(fit_auto$spec$psi_method, "cvi")
  expect_identical(fit_auto$spec$psi, "u")
})
