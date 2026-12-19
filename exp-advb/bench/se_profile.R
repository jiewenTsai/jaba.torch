# 標準誤那一段的時間花在哪（ψ 層：對梯度做中央差分，每次求值裡有 ψ 的內層解）
# 用法：BN=<N> Rscript bench/se_profile.R <model> <threads> <lumos library> <jaba.torch library>
args <- commandArgs(TRUE)
.libPaths(c(args[3], args[4], .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
for (f in c("engine", "psi", "post", "cpp", "tape", "flow", "gen")) source(sprintf("R/%s.R", f))
source("from-sead/scripts/bench_models.R")
torch_set_num_threads(1L)
mod <- args[1]
threads <- as.integer(args[2])
dat <- (if (mod == "c") make_data_c() else make_data(mod))$dat
jm <- eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
m <- advb_from_jaba(jm, dat, inits = model_inits(mod, dat))
eng <- advb_engine_cpp(m$lj, m$data, m$d, advb_nodes(m$d, "mml", points = m$points), m$par, psi = m$psi, chunk = 2000L, prior = m$prior, threads = threads)
t0 <- proc.time()[[3]]
fit <- advb_optim_cpp(eng, m$par)
t_fit <- proc.time()[[3]] - t0
th <- setdiff(names(m$par), m$psi)
# 把引擎的 C++ 呼叫包起來計時
f0 <- environment(eng$eval)$f
tm <- new.env()
tm$t <- list()
tm$n <- list()
environment(eng$eval)$f <- function(mode, ...) {
  a <- proc.time()[[3]]
  r <- f0(mode, ...)
  tm$t[[mode]] <- (tm$t[[mode]] %||% 0) + proc.time()[[3]] - a
  tm$n[[mode]] <- (tm$n[[mode]] %||% 0L) + 1L
  r
}
t0 <- proc.time()[[3]]
s <- advb_psi_se(eng, fit$par, th, m$psi)
t_se <- proc.time()[[3]] - t0
t0 <- proc.time()[[3]]
s1 <- advb_psi_se(eng, fit$par, th, m$psi, side = "forward")
cat(sprintf("    forward differences: %.1f s, %d evals | max rel diff of se: outer %.2e, psi %.2e | max diff of psi estimates in SE %.2e | asymmetry %.1e (central %.1e)\n", proc.time()[[3]] - t0, s1$n_eval,
  max(abs(s1$se_th / s$se_th - 1)), max(abs(s1$se_psi / s$se_psi - 1)), max(abs(advb_pack(s1$par[m$psi]) - advb_pack(s$par[m$psi])) / s$se_psi), s1$asym, s$asym))
cat(sprintf("SEPROF %s N %s threads %d | fit %.1f s (%d evals, %.2f s each) | se %.1f s, %d layer evals (%.2f s each) | outer parameters %d, psi %d\n", mod, Sys.getenv("BN"), threads, t_fit, fit$counts[[1]],
  t_fit / fit$counts[[1]], t_se, s$n_eval, t_se / s$n_eval, length(advb_pack(fit$par[th])), length(advb_pack(fit$par[m$psi]))))
for (k in names(tm$t)) cat(sprintf("    C++ mode %-6s %4d calls, %.1f s (%.3f s each)\n", k, tm$n[[k]], tm$t[[k]], tm$t[[k]] / tm$n[[k]]))
