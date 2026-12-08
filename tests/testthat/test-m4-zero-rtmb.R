test_that("M4: DESCRIPTION does not import RTMB or TMB, and M0-M3 run with zero RTMB/TMB loaded", {
  skip_if_no_torch()

  desc_path <- testthat::test_path("..", "..", "DESCRIPTION")
  skip_if_not(file.exists(desc_path))
  dcf <- read.dcf(desc_path)
  imp <- trimws(unlist(strsplit(dcf[1, "Imports"], ",")))
  sug <- trimws(unlist(strsplit(dcf[1, "Suggests"], ",")))
  expect_false(any(grepl("^RTMB$|^TMB$", imp)))
  expect_true("RTMB" %in% sug)
  expect_true("TMB" %in% sug)

  # 在乾淨子行程跑完 M0 (outer)、M1 (enumerate)、M2 (integrate)、M3 (laplace)，驗證全程未載入 RTMB / TMB
  pkg_root <- normalizePath(testthat::test_path("..", ".."))
  script <- c(
    "suppressPackageStartupMessages({",
    sprintf("  pkgload::load_all(%s, quiet = TRUE)", deparse(pkg_root)),
    "  torch::torch_set_num_threads(1L)",
    "})",
    "set.seed(404)",
    "# M0: outer-only linear regression",
    "m0 <- jaba_model({ b0 ~ normal(0, 5); b1 ~ normal(0, 5); s ~ pc_sd(2, 0.01); y ~ normal(b0 + b1 * x, s) })",
    "f0 <- jaba_fit(m0, data = list(y = 1 + 2 * (1:10) + rnorm(10, 0, 0.3), x = 1:10), method = 'ml')",
    "# M1: enumerate (2-class GMM)",
    "m1 <- jaba_model({ p ~ dirichlet(a); mu ~ normal(0, 5, dim = 2); s ~ pc_sd(2, 0.01, dim = 2); z ~ categorical(p, dim = n) |> enumerate(); y ~ normal(mu[z], s[z]) })",
    "y1 <- c(rnorm(20, -1.5, 0.5), rnorm(20, 1.5, 0.5))",
    "f1 <- jaba_fit(m1, data = list(y = y1, n = 40L, a = c(2, 2)), method = 'ml', inits = list(p = c(0.45, 0.55), mu = c(-1, 1), s = c(0.6, 0.6)))",
    "# M2: integrate (1D random intercept)",
    "m2 <- jaba_model({ mu ~ normal(0, 5); su ~ pc_sd(2, 0.01); se ~ pc_sd(2, 0.01); u ~ normal(0, su, dim = G) |> integrate(points = 9); y ~ normal(mu + u[g], se) })",
    "f2 <- jaba_fit(m2, data = list(y = rnorm(30, rep(rnorm(10), each = 3), 0.5), g = rep(1:10, each = 3), G = 10L), method = 'ml')",
    "# M3: laplace (1D Gaussian LMM)",
    "m3 <- jaba_model({ mu ~ normal(0, 5); su ~ pc_sd(2, 0.01); se ~ pc_sd(2, 0.01); u ~ normal(0, su, dim = G) |> laplace(); y ~ normal(mu + u[g], se) })",
    "f3 <- jaba_fit(m3, data = list(y = rnorm(30, rep(rnorm(10), each = 3), 0.5), g = rep(1:10, each = 3), G = 10L), method = 'elgm', k = 2L)",
    "cat('CONVS:', f0$convergence, f1$convergence, f2$convergence, f3$convergence, '\\n')",
    "cat('RTMB_LOADED:', 'RTMB' %in% loadedNamespaces(), 'TMB_LOADED:', 'TMB' %in% loadedNamespaces(), '\\n')"
  )
  tf <- tempfile(fileext = ".R")
  on.exit(unlink(tf), add = TRUE)
  writeLines(script, tf)

  out <- withr::with_envvar(c(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1"), {
    system2(file.path(R.home("bin"), "Rscript"), tf, stdout = TRUE, stderr = TRUE)
  })
  txt <- paste(out, collapse = "\n")
  expect_match(txt, "CONVS: 0 0 0 0", info = txt)
  expect_match(txt, "RTMB_LOADED: FALSE TMB_LOADED: FALSE", info = txt)
})

test_that("luz-style jaba({ ... }) |> fit(data) and jaba() |> jaba_check(data) |> fit() work cleanly", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  expect_identical(fit, generics::fit)

  set.seed(405)
  dat <- list(y = 1 + 2 * (1:12) + rnorm(12, 0, 0.25), x = 1:12)

  f_direct <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    s ~ pc_sd(2, 0.01)
    y ~ normal(b0 + b1 * x, s)
  }) |> fit(dat, method = "ml")

  f_checked <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    s ~ pc_sd(2, 0.01)
    y ~ normal(b0 + b1 * x, s)
  }) |>
    jaba_check(dat) |>
    fit(method = "ml")

  expect_s3_class(f_direct, "jaba_torch_fit")
  expect_equal(f_direct$convergence, 0L)
  expect_equal(as.numeric(logLik(f_direct)), as.numeric(logLik(f_checked)), tolerance = 1e-10)
  expect_equal(coef(f_direct), coef(f_checked), tolerance = 1e-10)
})
