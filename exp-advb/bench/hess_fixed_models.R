# 「節點固定、逐列」的外層 Hessian 能不能涵蓋五個基準模式（全部參數放外層，不用 ψ 層）
# 用法：BN=<N> Rscript bench/hess_fixed_models.R <lumos library> <threads> <model...>
args <- commandArgs(TRUE)
.libPaths(c(args[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
source("from-sead/scripts/bench_models.R")
source("bench/models.R")
torch_set_num_threads(1L)
thr <- as.integer(args[2])
now <- function() proc.time()[[3]]
se <- \(H) sqrt(diag(solve(H)))
for (mod in args[-(1:2)]) {
  r <- tryCatch({
    dat <- if (mod == "c") make_data_c() else make_data(mod)$dat
    m <- advb_model(mod, dat)
    n <- m$data[[1L]]$shape[1L]
    eng <- advb_engine_cpp(m$lj, m$data, m$d, advb_nodes(m$d, "mml", points = m$points), m$par, chunk = ceiling(n / thr), prior = m$prior, threads = thr)
    t0 <- now()
    fit <- advb_optim_cpp(eng, m$par)
    t1 <- now()
    H <- as.matrix(eng$hess(fit$par))
    t2 <- now()
    Sys.setenv(LUMOS_UM_ROWS_INFO = "1")
    Hf <- as.matrix(eng$hess(fit$par, fixed = TRUE))
    Sys.unsetenv("LUMOS_UM_ROWS_INFO")
    t3 <- now()
    sprintf("HFM %s N %d | %d parameters | fit %.1f s | Hessian general %.2f s, fixed %.2f s | H max abs rel diff %.2e | se max (median) rel diff %.4f (%.4f)", mod, n, nrow(H), t1 - t0, t2 - t1, t3 - t2,
      max(abs(Hf - H)) / max(abs(H)), max(abs(se(Hf) / se(H) - 1)), median(abs(se(Hf) / se(H) - 1)))
  }, error = \(e) sprintf("HFM %s error: %s", mod, conditionMessage(e)))
  cat(r, "\n")
}
