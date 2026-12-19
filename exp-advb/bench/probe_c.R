# 模式 c 為什麼每次求值比較慢：逐列算法有沒有用上、內層解幾次、資料的形狀
# 用法：BN=<N> Rscript bench/probe_c.R <model> <lumos library> <jaba.torch library>
args <- commandArgs(TRUE)
.libPaths(c(args[2], args[3], .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
torch::torch_set_num_threads(1L)
source("from-sead/scripts/bench_models.R")
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow", "gen")) source(sprintf("R/%s.R", f))
mod <- args[1]
dat <- (if (mod == "c") make_data_c() else make_data(mod))$dat
jm <- eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
m <- advb_from_jaba(jm, dat, inits = model_inits(mod, dat))
cat(sprintf("PROBE %s | data %s | d %d | points %d | psi %s\n", mod, paste(sprintf("%s[%s]", names(m$data), vapply(m$data, \(t) paste(t$shape, collapse = "x"), "")), collapse = ", "), m$d, m$points,
  paste(sprintf("%s[%d]", m$psi, vapply(m$par[m$psi], \(t) t$numel(), 1)), collapse = ", ")))
nd <- advb_nodes(m$d, "mml", points = m$points)
par <- lapply(m$par, \(t) t$detach()$to(dtype = advb_dt)$clone())
for (rows in c(TRUE, FALSE)) {
  t0 <- proc.time()[[3]]
  e <- advb_engine_cpp(m$lj, m$data, m$d, nd, par, psi = m$psi, chunk = 2000L, prior = m$prior, rows = rows)
  t1 <- proc.time()[[3]]
  r <- e$eval(par)
  t2 <- proc.time()[[3]]
  r2 <- e$eval(r$par)
  t3 <- proc.time()[[3]]
  cat(sprintf("PROBE %s rows %s | make %.1f s | first eval %.2f s (%d inner) | second eval %.2f s (%d inner) | f %.4f\n", mod, rows, t1 - t0, t2 - t1, r$inner_iter, t3 - t2, r2$inner_iter, r2$f))
}
