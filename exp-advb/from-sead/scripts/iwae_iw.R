# TD226 實驗：grm（題目參數在外層），同一組資料。臂：sead（解的中心，MML）、elbo（學的中心，ELBO）、iwae（學的中心，重要性加權）
# 用法：BN=<N> Rscript iw.R <arm> <points>
.libPaths(c("<scratch>/os/lib36", .libPaths()))
suppressMessages(library(jaba.torch))
torch::torch_set_num_threads(1L)
setwd("<scratch>/b6")
source("models.R")
a <- commandArgs(TRUE)
arm <- a[1]
Q <- as.integer(a[2])
N <- Sys.getenv("BN")
txt <- gsub("THETA", sprintf("|> integrate(points = %d)", Q), model_text$grm, fixed = TRUE)
txt <- gsub(" PSI", "", txt, fixed = TRUE)
m <- eval(parse(text = sprintf("jaba(%s)", txt)))
dat <- make_data("grm")$dat
ini <- model_inits("grm", dat)
t <- system.time({
  if (arm == "sead") {
    options(jaba.torch.sead = TRUE)
    fit <- suppressWarnings(suppressMessages(jaba_fit(m, dat, method = "map", inits = ini)))
  } else {
    options(jaba.torch.gva_iwae = arm == "iwae")
    fit <- suppressWarnings(suppressMessages(jaba_gva(m, dat, inits = ini, bayes = TRUE, rule = Sys.getenv("RULE", "gh"), gh_points = Q, n_mc = Q, max_iter = 200L)))
  }
})[["elapsed"]]
se <- tryCatch(sqrt(diag(fit$vcov)), error = \(e) rep(NA_real_, length(fit$par)))
it <- if (!is.null(fit$elbo_trace)) length(fit$elbo_trace) else NA
gap <- unlist(fit)[grep("is_gap", names(unlist(fit)))][1]
sd_q <- if (!is.null(fit$variational)) tryCatch(range(fit$variational$sd), error = \(e) c(NA, NA)) else c(NA, NA)
cat(sprintf("RESULT %s Q %d N %s | time %.1f s | obj %.6f | conv %s | max_grad %s | iters %s | isgap %s | q sd %.3f to %.3f\n", arm, Q, N, t,
  fit$nll %||% NA, fit$convergence %||% NA, format(fit$max_grad %||% NA, digits = 3), it, format(unname(gap) %||% NA, digits = 8), sd_q[1], sd_q[2]))
saveRDS(list(par = fit$par, se = se, time = t, nll = fit$nll, mu = fit$variational$mu, sd = fit$variational$sd),
  sprintf("<scratch>/iw/out/%s%s_Q%d_N%s.rds", arm, Sys.getenv("RULE", ""), Q, N))
