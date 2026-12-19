# Carbon 審查修補項目的回歸檢查（2026-12-20）
# 用法（在 exp-advb 資料夾）：Rscript tests/check_audit_fixes.R [lumos library] [jaba.torch library]
a <- commandArgs(TRUE)
.libPaths(c(if (length(a) >= 1L && nzchar(a[1])) a[1] else Sys.getenv("ADVB_LIB"),
            if (length(a) >= 2L && nzchar(a[2])) a[2] else Sys.getenv("ADVB_REF_LIB"), .libPaths()))
suppressMessages(library(jaba.torch))
for (f in c("engine", "psi", "post", "tape", "cpp", "iwvi", "flow", "gen", "cut")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")

# 1) gen.R G1: 平衡資料且所有列為同一常數時，finish() 不可漏乘 R 倍
local({
  N <- 4L
  R <- 3L
  person <- rep(seq_len(N), each = R)
  dat <- list(N = N, M = N * R, person = person, y = rep(1L, N * R))
  m <- jaba({
    b ~ normal(0, 2)
    th ~ normal(0, 1, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = th[person] - b)
  })
  g <- advb_from_jaba(m, dat)
  lp <- as.numeric(g$lj(g$par, torch_zeros(c(N, 1L, 1L), dtype = advb_dt), g$data))
  truth <- R * log(0.5) - 0.5 * log(2 * pi)
  ok("G1: balanced constant rows are multiplied by R", max(abs(lp - truth)) < 1e-12, sprintf("got %.6f vs %.6f", lp[1], truth))
})

# 2) gen.R G2: 有界參數 lower = 0 在 MML 與 MAP 皆遵守邊界
local({
  N <- 30L
  J <- 3L
  person <- rep(seq_len(N), times = J)
  dat <- list(N = N, J = J, person = person, y = rep(0L, N * J))
  m <- jaba({
    mu ~ normal(0, 2, lower = 0)
    th ~ normal(mu, 1, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = th[person])
  })
  f_ml <- suppressWarnings(advb_from_jaba(m, dat, bayes = FALSE) |> advb_setup() |> advb_fit(threads = 1L))
  f_map <- suppressWarnings(advb_from_jaba(m, dat, bayes = TRUE) |> advb_setup() |> advb_fit(threads = 1L))
  ok("G2: truncated outer parameter lower = 0 respected under MML and MAP",
     as.numeric(f_ml$par$mu) >= 0 && as.numeric(f_map$par$mu) >= 0 && is.finite(f_map$value),
     sprintf("ml %.3e | map %.3e", as.numeric(f_ml$par$mu), as.numeric(f_map$par$mu)))
})

# 3) gen.R G4: 閉包環境不再留住大型 ir / child / row_unit / ctxs / prog
local({
  N <- 200L
  J <- 10L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, J = J, person = g$person, item = g$item, y = rbinom(nrow(g), 1L, 0.5))
  m <- jaba({
    b ~ normal(0, 2, dim = J)
    th ~ normal(0, 1, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = th[person] - b[item])
  })
  gm <- advb_from_jaba(m, dat)
  leaked <- intersect(c("prog", "ir", "child", "row_unit", "ctxs", "static_env", "store"), ls(parent.env(environment(gm$lj))))
  ok("G4: gen.R closure drops large IR / prog objects", length(leaked) == 0L && is.null(gm$prog),
     sprintf("leaked: %s", if (length(leaked)) paste(leaked, collapse = ",") else "none"))
})

# 4) gen.R G5: ord_logit 解析端點在 |eta| = 1500 時不因硬編碼 ±1000 出錯
local({
  N <- 4L
  J <- 2L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, J = J, person = g$person, item = g$item, y = rep(3L, nrow(g)))
  m <- jaba({
    cut ~ normal(0, 2, dim = c(J, 2))
    th ~ normal(0, 1, dim = N) |> integrate(points = 5)
    y ~ ordered_logistic(th[person], cutpoints = cut[item, ])
  })
  gm <- advb_from_jaba(m, dat, inits = list(cut = matrix(c(-1, -1, 1, 1), J, 2)))
  u_big <- torch_full(c(N, 1L, 1L), 1500, dtype = advb_dt)
  lp <- as.numeric(gm$lj(gm$par, u_big, gm$data))[1L]
  # 兩題都是最高類別 y = 3，eta = 1500 時對數概似應趨近 0，僅剩先驗 -0.5 * 1500^2 - 0.5 * log(2*pi)
  prior_u <- -0.5 * 1500^2 - 0.5 * log(2 * pi)
  ok("G5: ord_logit analytic endpoint accurate at eta = 1500", abs(lp - prior_u) < 1e-8,
     sprintf("diff %.2e", abs(lp - prior_u)))
})

# 5) post.R N4: objective = "laplace" + units = TRUE 回傳正確非零插件標準差
local({
  set.seed(1)
  N <- 60L
  J <- 6L
  th_tr <- rnorm(N)
  y <- matrix(rbinom(N * J, 1L, plogis(outer(th_tr, rep(1.2, J)) - rep(seq(-1, 1, length.out = J), each = N))), N, J)
  lj1 <- function(par, u, dat) {
    eta <- u * par$a$exp() - par$b
    (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
  }
  m1 <- list(d = 1L, par = list(a = advb_t(rep(0, J)), b = advb_t(rep(0, J))), data = list(y = advb_t(y)), lj = lj1)
  fl <- suppressWarnings(m1 |> advb_setup(objective = "laplace") |> advb_fit(se = TRUE, units = TRUE, threads = 1L))
  sdp <- as.numeric(fl$units$sd_plugin)
  ok("N4: laplace units = TRUE returns positive curvature sd_plugin", length(sdp) == N && all(is.finite(sdp)) && min(sdp) > 0.1 && max(sdp) < 1.0,
     sprintf("len=%d range [%.3f, %.3f]", length(sdp), min(sdp), max(sdp)))
})

# 6) cut.R N2: 2D 矩陣切斷參數保持 2D 形狀不崩潰
local({
  set.seed(1)
  N <- 40L
  J <- 3L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  g$grp <- rep(1:2, length.out = nrow(g))
  dat <- list(N = N, J = J, person = g$person, item = g$item, grp = g$grp, y = rbinom(nrow(g), 1L, 0.5))
  m_2d <- jaba({
    b_mat ~ normal(0, 2, dim = c(J, 2)) |> cut(se = "corrected")
    mu_s ~ normal(0, 2)
    theta ~ normal(mu_s, 1, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = theta[person] - b_mat[item, grp])
  })
  r <- tryCatch(advb_cut(m_2d, dat, threads = 1L), error = \(e) e)
  ok("N2: advb_cut handles 2D matrix cut parameter", inherits(r, "advb_cut") && identical(dim(r$cut_values$b_mat), c(J, 2L)) && all(is.finite(r$se)),
     if (inherits(r, "error")) conditionMessage(r) else sprintf("dim %s | se %.4f", paste(dim(r$cut_values$b_mat), collapse = "x"), r$se[1]))
})

# 7) flow.R N5 & N7: learned+mml 在 4 維也直接擋下；learned units=TRUE 不再靜默 NULL；advb_report 逐列單調轉換區間
local({
  set.seed(2)
  N <- 80L
  J <- 5L
  th_tr <- rnorm(N)
  y <- matrix(rbinom(N * J, 1L, plogis(outer(th_tr, rep(1.1, J)) - rep(seq(-1, 1, length.out = J), each = N))), N, J)
  lj1 <- function(par, u, dat) {
    eta <- u * par$a$exp() - par$b
    (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
  }
  m1 <- list(d = 1L, par = list(a = advb_t(rep(0, J)), b = advb_t(rep(0, J))), data = list(y = advb_t(y)), lj = lj1)
  err_d4 <- tryCatch({
    list(d = 4L, par = list(a = advb_t(0)), data = list(y = advb_t(y)), lj = \(p, u, d) u$sum(3L) * p$a) |>
      advb_setup(embedding = "learned", objective = "mml") |> advb_fit(threads = 1L)
    FALSE
  }, error = \(e) grepl("cannot use objective = \"mml\"", conditionMessage(e)))
  f_elbo <- suppressWarnings(m1 |> advb_setup(embedding = "learned", objective = "elbo", points = 5L) |> advb_fit(units = TRUE, threads = 1L))
  # N7: 混合一個單變數 exp 轉換與一個雙變數轉換（b[1] + b[2]），前者仍應保持正下界端點轉換
  m_rep <- list(d = 1L, par = list(a = advb_t(rep(0, J)), b = advb_t(rep(0, J))), data = list(y = advb_t(y)), lj = lj1,
    natural = function(par) list(a = par$a$exp(), s = par$b[1L] + par$b[2L]))
  f_rep <- suppressWarnings(m_rep |> advb_setup(points = 7L) |> advb_fit(se = TRUE, threads = 1L))
  rp <- advb_report(f_rep)
  ok("N5 & N7: learned+mml rejected at d=4, learned units non-NULL, per-row exp CI positive",
     isTRUE(err_d4) && !is.null(f_elbo$units) && all(rp$lower[1:J] > 0),
     sprintf("d4_err=%s | units=%s | min_exp_lo=%.4f", err_d4, !is.null(f_elbo$units), min(rp$lower[1:J])))
})

# 8) iwvi.R N9 & Item 2: seed = 20261220 不溢位；6 維 IWVI 直接起步無 Laplace Heywood 中毒
local({
  set.seed(20261219)
  d <- 6L
  n <- 400L
  j <- 5L * d
  dim_of <- rep(seq_len(d), each = 5L)
  y <- matrix(rbinom(n * j, 1L, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 2)), 2, rnorm(j)))), n)
  load_t <- advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
  lj6 <- function(par, u, dat) {
    eta <- torch_matmul(u, load_t$t()) * par$a$exp() - par$b
    (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
  }
  m6 <- list(d = d, par = list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j))), data = list(y = advb_t(y)), lj = lj6)
  f6 <- m6 |> advb_setup(embedding = "learned", objective = "iwae", K = 16L, seed = 20261220L,
    iwvi = list(batch = 200L, steps = 600L, k_mle = 256L)) |> advb_fit(se = TRUE, threads = 2L)
  ok("N9 & Item 2: 6D IWVI with seed=20261220 succeeds without fallback or overflow",
     is.null(f6$records$iwvi$fallback) && !is.null(f6$se) && max(abs(as.numeric(f6$par$a))) < 2.0,
     sprintf("se_kind=%s | max|a|=%.3f | left=%.4f", f6$records$se_kind, max(abs(as.numeric(f6$par$a))), f6$records$iwvi$left))
})

# 9) C++ solve_mode Newton decrement (6.4) & C++ thread/RNG safety (C1, C3, 1-5)
local({
  set.seed(7)
  n <- 30L
  j <- 6L
  a_hi <- seq(1000, 1800, length.out = j)
  b_hi <- seq(-1.5, 1.5, length.out = j)
  u_tr <- rnorm(n)
  y <- matrix(rbinom(n * j, 1L, plogis(outer(u_tr, a_hi) - rep(b_hi, each = n))), n, j)
  # 刻意放全對與全錯的單位
  y[1L, ] <- 1L
  y[2L, ] <- 0L
  lj_hi <- function(par, u, dat) {
    eta <- u * par$a - par$b
    (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
  }
  par_hi <- list(a = advb_t(a_hi), b = advb_t(b_hi))
  nd <- advb_nodes(1L, "mml", points = 15L)
  # 順便測試 data 帶 requires_grad = TRUE + threads = 2 與 RNG 狀態保存
  set.seed(12345L)
  r_before <- .Random.seed
  torch_manual_seed(999L)
  t_ref <- as.numeric(torch_randn(3L))
  torch_manual_seed(999L)
  dat_rg <- list(y = advb_t(y)$requires_grad_(TRUE))
  er <- advb_engine(lj_hi, list(y = advb_t(y)), n, 1L, nd, chunk = 15L)
  ec <- advb_engine_cpp(lj_hi, dat_rg, 1L, nd, par_hi, chunk = 15L, threads = 2L)
  t_after <- as.numeric(torch_randn(3L))
  fr <- er$eval(par_hi, grad = FALSE)$f
  fc <- ec$eval(par_hi, grad = FALSE)$f
  rel_diff <- abs(fc - fr) / (1 + abs(fr))
  err_ck0 <- tryCatch({
    utils::getFromNamespace("lumos_unit_marginal_data", "lumos")(
      \(p, s, u, y) (y$unsqueeze(2L) * (u$permute(c(2L, 1L, 3L)) * p) - nnf_softplus(u$permute(c(2L, 1L, 3L)) * p))$sum(3L) - 0.5 * u$permute(c(2L, 1L, 3L))$pow(2)$sum(3L),
      list(advb_t(y)), advb_t(matrix(0, 1L, 1L)), advb_t(0), advb_t(rep(1, j)), chunk = 0L)
    FALSE
  }, error = \(e) grepl("chunk must be at least 1", conditionMessage(e)))
  ok("6.4 & C1/C3/RNG: extreme a=1500 C++ matches R, data requires_grad safe, RNG preserved, chunk=0 rejected",
     rel_diff < 1e-4 && identical(.Random.seed, r_before) && max(abs(t_after - t_ref)) == 0 && isTRUE(err_ck0),
     sprintf("rel_diff=%.2e | rng_r=%s | rng_torch=%s | ck0=%s", rel_diff, identical(.Random.seed, r_before), max(abs(t_after - t_ref)) == 0, err_ck0))
})
