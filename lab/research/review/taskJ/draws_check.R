# 任務 J1：外層 φ 的三種抽樣（格點原子、SIR、眾數高斯）對格點動差，eight schools（乘積格點）與 GLMM（稀疏格點）
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
suppressMessages(pkgload::load_all("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/checks/golden/jaba_a5f2cd6", quiet = TRUE))
snap <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/checks/golden/jaba_a5f2cd6"
old <- setwd(snap)
source("bench/elgm/common.R")
eight <- bench_eight()$model
setwd(old)
glmm <- bench_glmm()$model
one <- function(label, model, n = 20000) {
  set.seed(11)
  fit <- suppressMessages(jaba_elgm(model))
  nd <- quad_nodes(fit$quad, length(fit$mode_u))
  tr <- outer_transform(fit$model$lower, fit$model$upper)
  x_nodes <- t(apply(nd$u, 1, tr$to_x))
  cat(sprintf("\n== %s: %s; %d nodes, %d negative weights (sum of negative %.3g)\n", label, fit$method, length(nd$w),
    sum(nd$w < 0), sum(nd$w[nd$w < 0])))
  s <- fit$summary
  atom <- if (all(nd$w >= 0)) {
    set.seed(1)
    x_nodes[sample.int(length(nd$w), n, replace = TRUE, prob = nd$w), , drop = FALSE]
  } else NULL
  sir <- jaba_draws(fit, n = 4000, method = "sir")
  gau <- jaba_draws(fit, n = n, method = "gaussian")
  for (j in seq_len(nrow(s))) {
    row <- function(dr, nm) {
      if (is.null(dr)) return(sprintf("  %-9s not possible (negative weights)", nm))
      v <- dr[, j]
      sprintf("  %-9s mean %+.4f (d/sd %+.3f, MCSE/sd %.3f)  sd ratio %.3f  q025 %.4f q975 %.4f  distinct %d", nm,
        mean(v), (mean(v) - s$mean[j]) / s$sd[j], sd(v) / sqrt(length(v)) / s$sd[j], sd(v) / s$sd[j],
        quantile(v, 0.025), quantile(v, 0.975), length(unique(v)))
    }
    cat(sprintf(" %s: grid mean %.4f sd %.4f q025 %.4f q975 %.4f\n", s$par[j], s$mean[j], s$sd[j], s$q025[j], s$q975[j]))
    cat(row(atom, "atom"), row(sir, "sir"), row(gau, "gaussian"), sep = "\n")
  }
  invisible(fit)
}
one("eight schools", eight)
one("GLMM", glmm)
