# 外層參數 batched-MALA 抽樣介面檢查（R/mala.R，2026-12-20）
# 用法（在 exp-advb 資料夾）：Rscript tests/check_mala.R [lumos library] [jaba.torch library]
a <- commandArgs(TRUE)
.libPaths(c(if (length(a) >= 1L && nzchar(a[1])) a[1] else Sys.getenv("ADVB_LIB"),
            if (length(a) >= 2L && nzchar(a[2])) a[2] else Sys.getenv("ADVB_REF_LIB"), .libPaths()))
suppressMessages(library(jaba.torch))
for (f in c("engine", "psi", "post", "tape", "cpp", "iwvi", "flow", "gen", "mala")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")

# 1) 精確常態階層模式：外層 mu 的真實後驗為解析常態，比對 advb_mala() 抽樣平均與 SD
local({
  set.seed(101)
  N <- 40L
  K <- 4L
  mu_true <- 0.8
  sig_u <- 0.7
  sig_e <- 1.0
  u <- rnorm(N, mu_true, sig_u)
  y <- matrix(rnorm(N * K, u, sig_e), N, K)
  # 每個單位邊際變異數為 sig_u^2 + sig_e^2 / K；先驗 mu ~ N(0, 2^2)
  v_i <- sig_u^2 + sig_e^2 / K
  ybar <- rowMeans(y)
  prec_post <- 1 / 4 + N / v_i
  post_sd <- sqrt(1 / prec_post)
  post_mean <- (sum(ybar) / v_i) / prec_post

  lj <- function(par, u, dat) {
    ll_y <- -0.5 * ((dat$y$unsqueeze(2L) - u) / sig_e)$pow(2)$sum(dim = 3L) - 0.5 * K * log(2 * pi * sig_e^2)
    ll_u <- -0.5 * ((u$squeeze(3L) - par$mu) / sig_u)$pow(2) - 0.5 * log(2 * pi * sig_u^2)
    ll_y + ll_u
  }
  prior <- function(par) 0.5 * (par$mu / 2)$pow(2)$sum() + 0.5 * log(2 * pi * 4)
  mod <- list(d = 1L, par = list(mu = advb_t(0)), data = list(y = advb_t(y)), lj = lj, prior = prior)
  fit <- mod |> advb_setup(points = 9L) |> advb_fit(se = TRUE, threads = 2L)
  torch_manual_seed(42L)
  ref_r <- as.numeric(torch_randn(3L))
  torch_manual_seed(42L)
  dr <- advb_mala(fit, n_chains = 8L, n_warmup = 80L, n_samples = 120L, seed = 7L, threads = 2L, units = TRUE, unit_draws = 40L)
  after_r <- as.numeric(torch_randn(3L))
  s <- dr$summary
  ok("1) conjugate normal hierarchy: MALA posterior mean & SD match analytic truth",
     abs(s$mean[1] - post_mean) < 0.15 * post_sd && abs(s$sd[1] / post_sd - 1) < 0.20 && s$rhat[1] < 1.05 && s$ess[1] > 100,
     sprintf("mean %.4f vs %.4f | sd %.4f vs %.4f | rhat %.3f | ess %.0f | acc %.2f",
             s$mean[1], post_mean, s$sd[1], post_sd, s$rhat[1], s$ess[1], dr$accept_rate))
  ok("1b) SIR unit draws & global Torch RNG preservation",
     !is.null(dr$units) && identical(dim(dr$units$draws), c(40L, N, 1L)) && all(is.finite(dr$units$mean)) && max(abs(after_r - ref_r)) == 0,
     sprintf("unit mean cor with ybar %.3f", cor(as.numeric(dr$units$mean), ybar)))
})

# 2) jaba.ir 產生的 1PL 模式（含自然尺度轉換與偏態變異數成分）：確認 natural 摘要與邊界檢查正常
local({
  set.seed(202)
  N <- 40L
  J <- 5L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  u <- rnorm(N, 0, 1.2)
  b_tr <- seq(-1, 1, length.out = J)
  dat <- list(N = N, J = J, person = g$person, item = g$item,
              y = rbinom(nrow(g), 1L, plogis(u[g$person] - b_tr[g$item])))
  m <- jaba({
    sd_th ~ lognormal(0, 0.5)
    b ~ normal(0, 2, dim = J)
    th ~ normal(0, sd_th, dim = N) |> integrate(points = 9)
    y ~ bernoulli(logit = th[person] - b[item])
  })
  gm <- advb_from_jaba(m, dat, bayes = TRUE)
  fit <- gm |> advb_setup() |> advb_fit(se = TRUE, threads = 2L)
  dr <- advb_mala(fit, n_chains = 8L, n_warmup = 60L, n_samples = 80L, seed = 9L, threads = 2L, natural = TRUE)
  ok("2) jaba.ir 1PL with lognormal sd_th: MALA runs and produces positive natural-scale draws",
     !is.null(dr$natural) && all(dr$natural$draws[, , 1L] > 0) && all(is.finite(dr$summary$mean)) && max(dr$summary$rhat) < 1.15,
     sprintf("sd_th post mean %.3f (sd %.3f) | max rhat %.3f | acc %.2f",
             dr$natural$summary$mean[1], dr$natural$summary$sd[1], max(dr$summary$rhat), dr$accept_rate))
})
