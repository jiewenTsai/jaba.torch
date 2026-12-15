test_that("M1 torch_enum_obj matches RTMB and poLCA on real LCA (poLCA::carcinoma)", {
  skip_if_no_torch()
  skip_if_not_installed("poLCA")
  torch::torch_set_num_threads(1L)

  data("carcinoma", package = "poLCA")
  Y <- as.matrix(carcinoma) - 1L
  n <- nrow(Y)
  J <- ncol(Y)
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  dat <- list(
    y = as.integer(Y[cbind(g$person, g$item)]),
    person = g$person,
    item = g$item,
    n = n,
    J = J,
    alpha_p = c(1, 1)
  )
  dsl <- jaba_model({
    p ~ dirichlet(alpha_p)
    lp ~ normal(0, 2, dim = c(J, 2))
    cls ~ categorical(p, dim = n) |> enumerate()
    y ~ bernoulli(logit = lp[item, cls[person]])
  })

  for (bayes in c(FALSE, TRUE)) {
    m_rtmb <- rtmb_proxy(paste0("enum_lca_b", bayes), jaba_rtmb_build(dsl, data = dat, bayes = bayes))
    prog <- jaba_torch_program(dsl, data = dat, bayes = bayes)
    obj <- torch_enum_obj(prog)

    p1 <- m_rtmb$obj$par + seq(-0.1, 0.1, length.out = length(m_rtmb$obj$par))
    expect_lt(abs(obj$fn(p1) - m_rtmb$obj$fn(p1)), 1e-10)
    expect_lt(max(abs(obj$gr(p1) - as.numeric(m_rtmb$obj$gr(p1)))), 1e-9)

    pc_torch <- obj$report(p1)$post_class
    pc_rtmb <- m_rtmb$obj$report(p1)$post_class
    expect_lt(max(abs(pc_torch - pc_rtmb)), 1e-10)
  }

  # ML optimization matches poLCA::poLCA() (break class symmetry in starting values)
  prog_ml <- jaba_torch_program(dsl, data = dat, inits = list(lp = cbind(rep(-1, J), rep(1, J))), bayes = FALSE)
  obj_ml <- torch_enum_obj(prog_ml, he_mode = "none")
  opt <- nlminb(obj_ml$par, obj_ml$fn, obj_ml$gr, lower = -15, upper = 15)
  ref <- poLCA::poLCA(cbind(A, B, C, D, E, F, G) ~ 1, carcinoma, nclass = 2, nrep = 5, verbose = FALSE)
  expect_lt(abs(-opt$objective - ref$llik), 1e-4)
})

test_that("M1 torch_enum_obj matches RTMB on real DINA (CDM::data.ecpe)", {
  skip_if_no_torch()
  skip_if_not_installed("CDM")
  torch::torch_set_num_threads(1L)

  data("data.ecpe", package = "CDM")
  Y <- as.matrix(data.ecpe$data[, -1])
  Q <- as.matrix(data.ecpe$q.matrix)
  n <- nrow(Y)
  J <- ncol(Y)
  K <- ncol(Q)
  profiles <- as.matrix(expand.grid(replicate(K, 0:1, simplify = FALSE)))
  M <- nrow(profiles)
  eta_mat <- matrix(1, J, M)
  for (j in seq_len(J)) {
    req <- which(Q[j, ] == 1)
    for (m in seq_len(M)) eta_mat[j, m] <- prod(profiles[m, req])
  }
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  dat <- list(
    y = as.integer(Y[cbind(g$person, g$item)]),
    person = g$person,
    item = g$item,
    eta_mat = eta_mat,
    n = n,
    J = J,
    alpha_p = rep(1, M)
  )
  dsl <- jaba_model({
    p ~ dirichlet(alpha_p)
    g ~ beta(1, 1, dim = J)
    s ~ beta(1, 1, dim = J)
    cls ~ categorical(p, dim = n) |> enumerate()
    p_y <- (1 - s[item]) * eta_mat[item, cls[person]] + g[item] * (1 - eta_mat[item, cls[person]])
    y ~ bernoulli(p = p_y)
  })
  inits <- list(g = rep(0.2, J), s = rep(0.2, J))

  m_rtmb <- rtmb_proxy("enum_dina", jaba_rtmb_build(dsl, data = dat, inits = inits))
  prog <- jaba_torch_program(dsl, data = dat, inits = inits)
  obj <- torch_enum_obj(prog, he_mode = "none")

  p1 <- m_rtmb$obj$par + 0.05
  expect_lt(abs(obj$fn(p1) - m_rtmb$obj$fn(p1)), 1e-8)
  expect_lt(max(abs(obj$gr(p1) - as.numeric(m_rtmb$obj$gr(p1)))), 1e-7)
  expect_lt(max(abs(obj$report(p1)$post_class - m_rtmb$obj$report(p1)$post_class)), 1e-10)
})

test_that("M1 torch_enum_obj matches RTMB on native multi-attribute DINA (alpha[person, ]^Q[item, ])", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(505)
  n <- 80L
  J <- 6L
  K <- 3L
  Q <- matrix(c(
    1, 0, 0,
    0, 1, 0,
    0, 0, 1,
    1, 1, 0,
    1, 0, 1,
    0, 1, 1
  ), nrow = J, ncol = K, byrow = TRUE)
  alpha_true <- matrix(rbinom(n * K, 1L, 0.5), n, K)
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  eta_true <- vapply(seq_len(nrow(g)), \(r) prod(alpha_true[g$person[r], ]^Q[g$item[r], ]), numeric(1))
  y <- rbinom(nrow(g), 1L, ifelse(eta_true == 1, 0.85, 0.15))
  dat <- list(y = y, person = g$person, item = g$item, Q = Q, n = n, J = J, K = K)

  dsl <- jaba_model({
    pk ~ beta(2, 2, dim = K)
    guess ~ beta(1, 1, dim = J)
    slip ~ beta(1, 1, dim = J)
    alpha ~ bernoulli(pk, dim = c(n, K)) |> enumerate()
    eta <- prod(alpha[person, ]^Q[item, ])
    p_y <- (1 - slip[item]) * eta + guess[item] * (1 - eta)
    y ~ bernoulli(p = p_y)
  })
  inits <- list(pk = rep(0.5, K), guess = rep(0.2, J), slip = rep(0.2, J))

  m_rtmb <- rtmb_proxy("enum_dina_multi", jaba_rtmb_build(dsl, data = dat, inits = inits, bayes = TRUE))
  prog <- jaba_torch_program(dsl, data = dat, inits = inits, bayes = TRUE)
  obj <- torch_enum_obj(prog, he_mode = "none")

  p1 <- m_rtmb$obj$par + 0.08
  expect_lt(abs(obj$fn(p1) - m_rtmb$obj$fn(p1)), 1e-10)
  expect_lt(max(abs(obj$gr(p1) - as.numeric(m_rtmb$obj$gr(p1)))), 1e-9)
  expect_lt(max(abs(obj$report(p1)$post_class - m_rtmb$obj$report(p1)$post_class)), 1e-10)
})

test_that("M1 torch_enum_obj matches RTMB on Gaussian Mixture Model (GMM)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(606)
  n <- 100L
  z_true <- sample(1:2, n, replace = TRUE, prob = c(0.4, 0.6))
  y <- rnorm(n, mean = c(-1.5, 2.0)[z_true], sd = c(0.7, 0.9)[z_true])
  dat <- list(y = y, n = n, alpha_p = c(1, 1))

  dsl <- jaba_model({
    p ~ dirichlet(alpha_p)
    mu ~ normal(0, 5, dim = 2)
    sd ~ half_normal(2, dim = 2)
    cls ~ categorical(p, dim = n) |> enumerate()
    y ~ normal(mu[cls], sd[cls])
  })
  inits <- list(p = c(0.5, 0.5), mu = c(-1, 1), sd = c(1, 1))

  m_rtmb <- rtmb_proxy("enum_gmm", jaba_rtmb_build(dsl, data = dat, inits = inits))
  prog <- jaba_torch_program(dsl, data = dat, inits = inits)
  obj <- torch_enum_obj(prog)

  p1 <- m_rtmb$obj$par + c(0.1, -0.2, 0.2, -0.1, 0.1)
  expect_lt(abs(obj$fn(p1) - m_rtmb$obj$fn(p1)), 1e-10)
  expect_lt(max(abs(obj$gr(p1) - as.numeric(m_rtmb$obj$gr(p1)))), 1e-9)
  expect_lt(max(abs(obj$report(p1)$post_class - m_rtmb$obj$report(p1)$post_class)), 1e-10)
})
